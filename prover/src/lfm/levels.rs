//! ★ The block's recursion as LEVELS: each level one W-LFM proof of one LFM
//! program, proved by the block's own prover ([`super::wlfm`]).
//!
//! - **Level 1** verifies the whole base block in one program
//!   ([`WhirBlockPlan::closed_block_program`]): the leaf walk over every group,
//!   the bus closed in-program, the top's words published.
//! - **Level k + 1** verifies level k's proof in-guest (the W-leg,
//!   [`super::wlfm_leg`]) and republishes its words in order, so every level
//!   publishes the top's words and [`top_claims`] reads the last one's.
//! - The chain's length is a verifier constant, [`LevelStop`]: by default
//!   [`LevelStop::DEFAULT`], two levels (the base verified, then that proof
//!   verified once: a file of a few megabytes, the size the uncompressed block
//!   ships today); deeper chains stop at a group count instead, for the
//!   compression modes. The level count follows from the shapes alone.
//!
//! The pinned chain uses one program per level. The opt-in range cluster
//! uses several level-1 programs and a level-2 join ([`super::cluster_levels`]).
//!
//! # Never from a proof
//!
//! Every level's program and artifacts come from the plan (the trusted ELF and
//! the statement) and the level below's artifacts ([`derive_levels_last`]): a
//! verifier derives them all, with every prepared stack committed on the host,
//! and checks only the last proof ([`verify_levels`]); each level below is
//! checked by the one above it, in-guest. A proof is read only to fill the next
//! level's arena — the witness.
//!
//! Level 1's instruction columns are bound one of two ways, a verifier
//! constant ([`Level1Binding`]; the default block's is
//! [`DEFAULT_BLOCK_BINDING`]): in prepared stacks whose roots level 2's
//! program holds (the verifier then commits the columns to derive the
//! roots), or by evaluation: level 2 publishes a digest of level 1's tables'
//! points and claimed prefix values, the last level's file carries the
//! points, and the verifier evaluates its own derived columns there and
//! compares ([`verify_levels_digested`]), committing nothing.
//!
//! # The format is a constant
//!
//! Every level proves at [`LEVEL_RATE`] under today's levers and the family the
//! caller names, a verifier constant: [`WlfmFamily::P1`] over the block
//! family's Poseidon1 base, or [`WlfmFamily::B3`] over the 7-round BLAKE3 base
//! (`BaseFormat::B3_WHIR`), whose levels hash with the lean tables' rows. The
//! plan's hash, the base's and the levels' are one ([`level_plan`],
//! [`check_base`]) — one hash end to end.

use super::LfmWord;
use super::compiler::LfmProgram;
use super::edsl::WrapHash;
use super::last_level::{LastLevel, MiddleLevel, ProofCompression};
use super::merkle_cap::CapMux;
use super::verify_stamps::{self, Lap};
use super::whir_block::{WhirBlockPlan, block_leaf_arena, top_claims};
use super::wlfm::{
    StackPlace, WlfmArtifacts, WlfmBuild, WlfmFamily, WlfmLevers, WlfmPrebuild, WlfmPrep,
    WlfmProof, WlfmProving, WlfmRate, prepare_wlfm_rounds, prove_wlfm_traces_as, verify_wlfm,
};
use super::wlfm_leg::{
    WlfmChild, levels_leg_program, levels_leg_program_marked, wlfm_leg_arena, wlfm_wrap_hash,
};
use crate::block_whir::BlockWhirProof;
use crate::block_whir::cluster::stages::Clock;
use crate::hash_pin::{BlockFamily, ProofFamily};
use crate::zf_format::ZfFormat;
use multilinear::whir_chain::GroupFold;
use stark::proof::options::BaseFormat;
use std::sync::{
    Mutex,
    atomic::{AtomicBool, Ordering},
    mpsc,
};

/// The rate every level proves at: the base's, blowup 2.
pub const LEVEL_RATE: WlfmRate = WlfmRate::Two;

/// Tests only: every level this process builds at blowup 4, where
/// [`LEVEL_RATE`] is 2. A prover-side change for the default verifier's
/// refusal tests, set in a prover's process of its own: its verifier runs in
/// another process, at [`LEVEL_RATE`].
#[cfg(test)]
pub(crate) static LEVEL_RATE_FOUR_FOR_TEST: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// [`LEVEL_RATE`], or under a test's override blowup 4.
fn level_rate() -> WlfmRate {
    #[cfg(test)]
    if LEVEL_RATE_FOUR_FOR_TEST.load(std::sync::atomic::Ordering::Relaxed) {
        return WlfmRate::Four;
    }
    LEVEL_RATE
}

/// `LAMBDA_VM_LEVELS_PREFIX_CHECK=1`: the levels' prover checks each table's
/// preprocessed prefix against the program's before it commits, in a release
/// build too ([`prefix_check`]).
pub const PREFIX_CHECK_ENV: &str = "LAMBDA_VM_LEVELS_PREFIX_CHECK";

/// Whether the levels' prover runs its prefix self-check: in a debug build, or
/// when [`PREFIX_CHECK_ENV`] says so; not in a release prove. It is the
/// prover checking itself and nothing more. The verifier binds every table's
/// preprocessed prefix itself: through the prepared openings under
/// [`Level1Binding::Prepared`], through its host comparison of level 1's
/// columns at their points ([`super::wlfm::check_digested`]) and its
/// evaluation of the last level's own under [`Level1Binding::Evaluated`]. So a
/// prefix the check would have caught only makes a proof the verifier
/// rejects, never one it accepts. Off, a release prove saves the check's pass
/// over every prefix; under the evaluation binding the prover still checks
/// level 1's claimed prefix values against its own columns at their points,
/// beside level 2 ([`super::wlfm::check_claims_against_columns`]).
pub fn prefix_check() -> bool {
    if cfg!(debug_assertions) {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var(PREFIX_CHECK_ENV).is_ok_and(|v| v.trim() == "1"))
}

/// Where a chain stops: a verifier constant, named by both sides.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LevelStop {
    /// Exactly this many levels (at least one).
    Levels(usize),
    /// At the first level whose proof has at most this many groups.
    Groups(usize),
    /// At the first level above L1 whose final layout is one group of at
    /// most this many polynomials.
    Wrap { polys: usize },
}

impl LevelStop {
    /// Two levels: level 1 over the base, level 2 over level 1.
    pub const DEFAULT: Self = LevelStop::Levels(2);
}

/// ★ How a chain binds level 1's instruction columns: a verifier constant,
/// named by both sides, never read from a proof or the environment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Level1Binding {
    /// Level 1's columns committed in prepared stacks and opened in-guest by
    /// level 2 against the roots its program holds as constants, which the
    /// host recomputes by committing the columns itself.
    Prepared,
    /// Level 1 commits no prepared stack ([`WlfmPrep::Digested`]); its
    /// instruction columns are still committed, as the leading columns of
    /// each table's trace, and opened in-guest by level 2 with the rest of the
    /// trace. Level 2 publishes a digest of each level-1 table's reduced point
    /// and its prefix's claimed values after the block's words, the last
    /// level's file carries the points, and the host evaluates its own derived
    /// columns at them and compares ([`super::wlfm::check_digested`]). Two
    /// levels ([`LevelStop::DEFAULT`]) under BLAKE3 alone ([`check_binding`]).
    Evaluated,
}

/// ★ The binding the default block's entries name
/// ([`prove_blake3_block_levels`], [`verify_blake3_block_levels_file`], the
/// file [`blake3_block_last_level_file`] writes): the one place that selects
/// it. Level 1 bound by evaluation: the default verifier commits no prepared
/// stack of its own, and reads a version-4 last-level file
/// ([`super::last_level::LAST_FILE_VERSION_POINTS`]).
pub const DEFAULT_BLOCK_BINDING: Level1Binding = Level1Binding::Evaluated;

/// Where `binding` is taken: [`Level1Binding::Evaluated`] under BLAKE3 at the
/// default stop alone (its last level is the one publishing the digest, and
/// the digest is BLAKE3's); the prepared binding everywhere. A refusal costs
/// completeness only.
pub fn check_binding(
    binding: Level1Binding,
    family: WlfmFamily,
    stop: LevelStop,
) -> Result<(), String> {
    match binding {
        Level1Binding::Prepared => Ok(()),
        Level1Binding::Evaluated if family != WlfmFamily::B3 => Err(format!(
            "level 1 bound by evaluation is the BLAKE3 levels' alone, not {family:?}'s"
        )),
        Level1Binding::Evaluated
            if !matches!(
                stop,
                LevelStop::Levels(2..=MAX_LEVELS) | LevelStop::Wrap { polys: 1.. }
            ) =>
        {
            Err(format!(
                "level 1 bound by evaluation needs 2..={MAX_LEVELS} levels or a wrap: {stop:?}"
            ))
        }
        Level1Binding::Evaluated => Ok(()),
    }
}

/// The statement level 1 is bound to under `binding`: the plan's id under
/// [`Level1Binding::Evaluated`], `None` under the prepared binding.
fn bound_of(binding: Level1Binding, plan: &WhirBlockPlan) -> Option<[u8; 32]> {
    (binding == Level1Binding::Evaluated).then(|| *plan.id())
}

/// The BLAKE3 levels' base code and commitment layout, shared with the
/// timing harness. The remaining fields come from the caller's WHIR format.
pub const fn blake3_levels_zf(zf: ZfFormat) -> ZfFormat {
    ZfFormat {
        base: BaseFormat::B3_WHIR,
        whir_blowup: 2,
        whir_leaves: crate::zf_format::LeafOrder::Coset,
        whir_trees: crate::zf_format::Round0Trees::One,
        ..zf
    }
}

/// The most levels a chain may take: a [`LevelStop::Groups`] chain that does
/// not shrink to its count by then is refused rather than proved without end.
pub const MAX_LEVELS: usize = 8;

/// One level: its program and its build (the artifacts, and for a prover the
/// prepared stacks' openings).
pub struct Level {
    pub program: LfmProgram,
    pub build: WlfmBuild,
}

/// The levers every level proves under.
pub fn level_levers(family: WlfmFamily) -> WlfmLevers {
    WlfmLevers::with_family(family)
}

/// The levers level `index` (from 1) proves under: every level's, or the
/// last level's own ([`LastLevel::levers`]) when it is the last.
pub fn levers_for(family: WlfmFamily, last: LastLevel, is_last: bool) -> WlfmLevers {
    if is_last {
        last.levers(family)
    } else {
        level_levers(family)
    }
}

/// Whether level `index` (from 1) is the chain's last under `stop`, its
/// group count `groups`: the derivation's and the driver's one rule (a
/// [`LevelStop::Groups`] chain stops at [`MAX_LEVELS`] at the latest).
pub fn is_last_level(stop: LevelStop, index: usize, groups: usize) -> bool {
    match stop {
        LevelStop::Levels(n) => index >= n.clamp(1, MAX_LEVELS),
        LevelStop::Groups(g) => groups <= g || index >= MAX_LEVELS,
        LevelStop::Wrap { .. } => false,
    }
}

/// Only a format proved end to end is taken ([`LastLevel::is_tested`]:
/// every lever off, every lever on, or one lever alone).
///
/// The last level's own format is the BLAKE3 levels' alone: every lever of
/// it is tested there (the lean tables, the binary trees); under
/// [`WlfmFamily::P1`] (4-ary trees) any lever on ([`LastLevel::OFF`] is
/// the only format there) is refused rather than proved untested.
pub fn check_last_level_family(last: LastLevel, family: WlfmFamily) -> Result<(), String> {
    if !last.is_tested() {
        return Err(format!(
            "the last level's format ({last}) has not been proved end to end: every lever off, \
             every lever on or one lever alone"
        ));
    }
    if family == WlfmFamily::P1 && !last.is_off() {
        return Err(format!(
            "the last level's own format ({last}) is the BLAKE3 levels' alone, not {family:?}'s"
        ));
    }
    Ok(())
}

/// Whether level `index` is known to be the last before it is prepared:
/// under [`LevelStop::Levels`] by its index; under [`LevelStop::Groups`] not
/// until its group count is known ([`prepare_as_level_bound`]).
fn known_last(stop: LevelStop, index: usize) -> bool {
    match stop {
        LevelStop::Levels(_) => is_last_level(stop, index, usize::MAX),
        LevelStop::Groups(_) => index >= MAX_LEVELS,
        LevelStop::Wrap { .. } => false,
    }
}

/// The levers level `index` proves under, the last when `is_last`, when its
/// chain is bound to a statement (`bound`, [`Level1Binding::Evaluated`]):
/// level 1, when it is not the last, every level's levers with its columns
/// digested ([`WlfmPrep::Digested`]); the last, evaluated, its identity bound
/// in place of its columns ([`WlfmPrep::EvaluatedBound`]); otherwise
/// [`levers_for`]'s. Unbound, [`levers_for`]'s.
pub(crate) fn levers_bound(
    family: WlfmFamily,
    last: LastLevel,
    bound: bool,
    _index: usize,
    is_last: bool,
) -> WlfmLevers {
    if bound && !is_last {
        return WlfmLevers {
            prep: WlfmPrep::Digested,
            ..level_levers(family)
        };
    }
    let levers = levers_for(family, last, is_last);
    match levers.prep {
        // The last level of a digested chain: the host evaluates its
        // columns, and its identity is bound to the same statement.
        WlfmPrep::Evaluated if bound && is_last => WlfmLevers {
            prep: WlfmPrep::EvaluatedBound,
            ..levers
        },
        _ => levers,
    }
}

/// Tests only: [`prepare_as_level_bound`] with no statement (the prepared
/// binding).
#[cfg(test)]
pub(crate) fn prepare_as_level(
    stop: LevelStop,
    index: usize,
    last: LastLevel,
    family: WlfmFamily,
    prepare: impl Fn(WlfmLevers) -> Result<WlfmPrebuild, String>,
) -> Result<WlfmPrebuild, String> {
    prepare_as_level_bound(stop, index, last, family, None, |_, levers| prepare(levers))
}

/// Level `index`'s prebuild by `prepare` under the levers it proves at: as
/// the last level when it is known to be ([`known_last`]), else every
/// level's, prepared again under the last level's when its group count makes
/// it the last ([`LevelStop::Groups`]; a group count does not depend on the
/// levers, `block_groups` reads the shapes and the stack alone). Under
/// [`LastLevel::OFF`] every level's levers are one, and nothing is
/// prepared twice.
///
/// When `bound` names a statement (the plan's id, under
/// [`Level1Binding::Evaluated`]): level 1, when it is not the last, proves
/// under every level's levers with its columns digested
/// ([`WlfmPrep::Digested`]), and the last level, evaluated, has its identity
/// bound to the statement in place of its columns
/// ([`WlfmPrep::EvaluatedBound`]); each such prebuild is bound to `bound`
/// ([`WlfmPrebuild::bind`]). With no statement, every level as the prepared
/// binding proves it.
pub(crate) fn prepare_as_level_bound(
    stop: LevelStop,
    index: usize,
    last: LastLevel,
    family: WlfmFamily,
    bound: Option<[u8; 32]>,
    prepare: impl Fn(WlfmRate, WlfmLevers) -> Result<WlfmPrebuild, String>,
) -> Result<WlfmPrebuild, String> {
    check_last_level_family(last, family)?;
    let format_at = |is_last: bool| {
        let mut levers = levers_bound(family, last, bound.is_some(), index, is_last);
        let rate = if is_last && last.rate != LEVEL_RATE {
            last.rate
        } else if !is_last && index == 2 && last.middle != MiddleLevel::Ordinary {
            levers.shrink = (last.middle == MiddleLevel::FourShrinkTwo).then_some(2);
            WlfmRate::FourRound
        } else {
            level_rate()
        };
        (rate, levers)
    };
    let (rate, levers) = format_at(known_last(stop, index));
    let pre = prepare(rate, levers)?;
    let a = pre.artifacts();
    let is_last = match stop {
        LevelStop::Wrap { polys } => {
            if bound.is_none() || !last.evaluated {
                return Err(
                    "a wrap needs evaluated binding and a host-evaluated last level".into(),
                );
            }
            let fits = index >= 2 && fits_wrap(a, last.rate, polys)?;
            if !fits && index >= MAX_LEVELS {
                return Err(format!(
                    "no wrap of at most {polys} polynomials in {MAX_LEVELS} levels"
                ));
            }
            fits
        }
        _ => is_last_level(stop, index, a.sizes.len()),
    };
    let (want_rate, want_levers) = format_at(is_last);
    let mut pre = if (a.rate, a.levers()) == (want_rate, want_levers) {
        pre
    } else {
        prepare(want_rate, want_levers)?
    };
    if pre.artifacts().prep.is_bound() {
        pre.bind(bound.ok_or("a bound level is bound to a statement")?)?;
    }
    Ok(pre)
}

/// Size the candidate with the final rate's stack cap. In particular,
/// blowup 16 uses 26-variable stacks while the ordinary level uses 27.
fn fits_wrap(a: &WlfmArtifacts, rate: WlfmRate, max_polys: usize) -> Result<bool, String> {
    use stark::multilinear_table::global_layout;
    let shapes = a.shapes(&a.airs());
    let stack = super::wlfm::wlfm_config(rate, &shapes).format.stack;
    let max_polys = max_polys.min(super::wlfm::wlfm_group_polys());
    let groups = stark::multilinear_block::block_groups(&shapes, stack, max_polys)
        .map_err(|e| format!("wrap groups: {e:?}"))?;
    Ok(groups.as_slice() == [shapes.len()]
        && global_layout(&shapes, stack)
            .map_err(|e| format!("wrap layout: {e:?}"))?
            .num_polys()
            <= max_polys)
}

/// The levels' family against the hash the plan's programs replay: one hash
/// end to end, so a plan hashing otherwise than `family` is refused.
pub(crate) fn check_hash(wrap: WrapHash, family: WlfmFamily) -> Result<(), String> {
    if wlfm_wrap_hash(family) != wrap {
        return Err(format!(
            "the levels prove under {family:?} and the plan's programs hash under {wrap:?}: one \
             hash end to end"
        ));
    }
    Ok(())
}

fn check_family(plan: &WhirBlockPlan, family: WlfmFamily) -> Result<(), String> {
    check_hash(plan.wrap_hash(), family)
}

/// The base a family's levels verify: the block family's Poseidon1 base
/// under [`WlfmFamily::P1`], the 7-round BLAKE3 base under
/// [`WlfmFamily::B3`]. Any other pairing is refused before anything is
/// proved or derived.
pub fn check_base(base: &BaseFormat, family: WlfmFamily) -> Result<(), String> {
    let ok = match family {
        WlfmFamily::P1 => crate::block_whir::checked_base(base).is_ok(),
        WlfmFamily::B3 => *base == BaseFormat::B3_WHIR,
    };
    if !ok {
        return Err(format!(
            "{family:?} levels verify their own hash's base, not {:?} (4-ary cap {:?})",
            base.hash, base.arity4_cap
        ));
    }
    Ok(())
}

/// ★ Level 1's plan: one leaf over every group, under `family`'s derivation
/// (the block family's for [`WlfmFamily::P1`],
/// [`WhirBlockPlan::derive_blake3`] for [`WlfmFamily::B3`]). The prover hands
/// its prepared roots in; a verifier passes `None` and commits them on the
/// host. A prover's plan skips the chip rows' measuring under
/// [`PLAN_LEAN_ENV`] ([`level_plan_measured`]).
pub fn level_plan(
    elf: &[u8],
    proof_options: &crate::ProofOptions,
    format: &crate::block_whir::BlockFormat,
    statement: crate::block_whir::BlockStatement<'_>,
    family: WlfmFamily,
    prepared_roots: Option<&[(usize, Vec<multilinear::whir_commit::Commitment>)]>,
) -> Result<WhirBlockPlan, String> {
    let measure = !(plan_lean() && prepared_roots.is_some());
    level_plan_measured(
        elf,
        proof_options,
        format,
        statement,
        family,
        prepared_roots,
        measure,
    )
}

/// [`level_plan`] with the measuring named: `measure` false skips each
/// group's chip rows measured by emission, which a level's fixed leaf count
/// never reads ([`WhirBlockPlan::chip_loads`] is then empty). The same
/// programs either way.
pub(crate) fn level_plan_measured(
    elf: &[u8],
    proof_options: &crate::ProofOptions,
    format: &crate::block_whir::BlockFormat,
    statement: crate::block_whir::BlockStatement<'_>,
    family: WlfmFamily,
    prepared_roots: Option<&[(usize, Vec<multilinear::whir_commit::Commitment>)]>,
    measure: bool,
) -> Result<WhirBlockPlan, String> {
    level_plan_with(
        elf,
        proof_options,
        format,
        statement,
        family,
        prepared_roots,
        super::whir_block::share_inverse(),
        None,
        measure,
    )
}

/// [`level_plan`] with the leaves' share form named (`share_inverse`,
/// `whir_block::emit_share`) rather than the process's knob, and the
/// programs' cap check named (`cap_mux`; `None` reads the process's knob)
/// before the derivation emits anything; `measure` as
/// [`level_plan_measured`]'s (a verifier never measures).
#[allow(clippy::too_many_arguments)]
fn level_plan_with(
    elf: &[u8],
    proof_options: &crate::ProofOptions,
    format: &crate::block_whir::BlockFormat,
    statement: crate::block_whir::BlockStatement<'_>,
    family: WlfmFamily,
    prepared_roots: Option<&[(usize, Vec<multilinear::whir_commit::Commitment>)]>,
    share_inverse: bool,
    cap_mux: Option<CapMux>,
    measure: bool,
) -> Result<WhirBlockPlan, String> {
    crate::base_only::refuse_recursion()?;
    check_base(&format.zf.base, family)?;
    let plan = match family {
        WlfmFamily::P1 => WhirBlockPlan::derive_full(
            elf,
            proof_options,
            format,
            statement,
            Some(1),
            super::whir_block::BLOCK_FAN_IN,
            prepared_roots,
            super::whir_block::LEAF_P1_CAP,
            measure,
            share_inverse,
            cap_mux,
        )?,
        WlfmFamily::B3 => WhirBlockPlan::derive_blake3_with_share(
            elf,
            proof_options,
            format,
            statement,
            1,
            prepared_roots,
            measure,
            share_inverse,
            cap_mux,
        )?,
    };
    check_family(&plan, family)?;
    Ok(plan)
}

/// Card bytes a level's prepared stacks take committed there, per prepared
/// cell: their codewords at blowup 2 and their trees (a 2^20-compression level
/// probe: ≈ 250 M prepared cells, 4.98 GiB promised at its prove's start).
const STACK_CARD_BYTES_PER_CELL: u64 = 20;

/// Minimum working room above the prepared stacks, from the levels probe
/// (8.05 → 23.45 GiB through its first group's commit).
const GROUP_COMMIT_ROOM: u64 = 19 << 30;

/// `LAMBDA_VM_LEVELS_STACKS`: where the levels' prover commits each level's
/// prepared stacks. `auto` (unset or empty, the default): on the card, held
/// through the prove where the card holds them beside a group's commit, else
/// committed and let go at once and revived at each group's opening
/// ([`StackPlace::CardRetired`]); `held`, `retired`: that, on the card,
/// whatever the room; `host`: encoded and hashed on the host (a measurement's
/// control). Without a card, the host whatever it says. The same roots in
/// every place, so the same proofs: a prover's choice, never a format.
pub const STACKS_ENV: &str = "LAMBDA_VM_LEVELS_STACKS";

/// `LAMBDA_VM_LEVELS_COMMITS_BY_CARD` (unset, empty or `1`: on): under the levels' split
/// (`LAMBDA_VM_TWO_CARD_LEVELS`, its second card ready), each level's phase A
/// commits its groups on two cards. With stacks by card, it uses the stack
/// assignment. Otherwise the first free lane takes the next group. The
/// lanes' results are put back by group index
/// ([`stark::multilinear_block::BlockCommitted::commit_on_lanes`]). The roots
/// block is absorbed once, in group order, in phase B: the same proofs.
/// `0`: off (one lane). Read once a process. A test override applies
/// to the process because level 2 proves on a thread of its own.
pub const COMMITS_BY_CARD_ENV: &str = "LAMBDA_VM_LEVELS_COMMITS_BY_CARD";

/// What [`COMMITS_BY_CARD_ENV`] says: on or off; any other word is an error.
pub fn parse_commits_by_card(value: Option<&str>) -> Result<bool, String> {
    match value.map(str::trim) {
        None | Some("" | "1") => Ok(true),
        Some("0") => Ok(false),
        Some(v) => Err(format!("{COMMITS_BY_CARD_ENV} must be 0 or 1, got `{v}`")),
    }
}

/// A test's phase-A lanes for every level's prove, process wide
/// ([`set_commits_by_card_for_test`]); `None`: the knob.
static LANES_FOR_TEST: std::sync::Mutex<Option<stark::multilinear_block::PhaseALanes>> =
    std::sync::Mutex::new(None);

/// Tests only: every level's phase-A lanes for the process, whatever the
/// knob says (`None` restores the knob).
#[doc(hidden)]
pub fn set_commits_by_card_for_test(lanes: Option<stark::multilinear_block::PhaseALanes>) {
    *LANES_FOR_TEST.lock().unwrap_or_else(|e| e.into_inner()) = lanes;
}

thread_local! {
    /// A test's phase-A lanes for the levels proved on this thread
    /// ([`set_commits_by_card_on_thread_for_test`]), before the process's.
    static LANES_ON_THREAD: std::cell::RefCell<Option<stark::multilinear_block::PhaseALanes>> =
        const { std::cell::RefCell::new(None) };
}

/// Tests only: the phase-A lanes of every level proved on this thread
/// (`None` restores the process's).
#[doc(hidden)]
pub fn set_commits_by_card_on_thread_for_test(
    lanes: Option<stark::multilinear_block::PhaseALanes>,
) {
    LANES_ON_THREAD.with(|cell| *cell.borrow_mut() = lanes);
}

/// A level's phase-A lanes: the levels' knob asked for when
/// [`COMMITS_BY_CARD_ENV`] is on (it acts only with the levels' split on and
/// its second card ready), else one lane, nothing asked; a test's lanes
/// first (this thread's, then the process's).
pub(crate) fn phase_a_lanes() -> Result<stark::multilinear_block::PhaseALanes, String> {
    if let Some(lanes) = LANES_ON_THREAD.with(|cell| cell.borrow().clone()) {
        return Ok(lanes);
    }
    if let Some(lanes) = LANES_FOR_TEST
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
    {
        return Ok(lanes);
    }
    static ON: std::sync::OnceLock<Result<bool, String>> = std::sync::OnceLock::new();
    let on = ON
        .get_or_init(|| parse_commits_by_card(std::env::var(COMMITS_BY_CARD_ENV).ok().as_deref()))
        .clone()?;
    Ok(match on {
        true => stark::multilinear_block::PhaseALanes {
            knob: Some(stark::multilinear_block::TwoCardKnob::Levels),
            ..Default::default()
        },
        false => stark::multilinear_block::PhaseALanes::default(),
    })
}

/// Whether the levels' commits by card act: asked for, the levels' split on
/// and its second card ready.
fn commits_by_card_acts() -> bool {
    phase_a_lanes().is_ok_and(|lanes| lanes.knob.is_some())
        && multilinear::gpu::two_card_levels_on()
        && multilinear::gpu::two_card_split_ready()
}

/// What [`STACKS_ENV`] says: `None` for `auto`; nonsense is an error.
pub fn parse_stacks(value: Option<&str>) -> Result<Option<StackPlace>, String> {
    match value.map(str::trim) {
        None | Some("" | "auto") => Ok(None),
        Some("held") => Ok(Some(StackPlace::Card)),
        Some("retired") => Ok(Some(StackPlace::CardRetired)),
        Some("host") => Ok(Some(StackPlace::Host)),
        Some(v) => Err(format!(
            "{STACKS_ENV} must be auto, held, retired or host, got `{v}`"
        )),
    }
}

/// Where level `level`'s `cells` prepared cells are committed: `forced` when
/// given, else on the card, held when the card's ledger budget, read now,
/// holds them beside the groups' working room and retired when it does not; the host
/// only when there is no card. Printed.
pub(super) fn stack_place(
    pre: &WlfmPrebuild,
    level: usize,
    forced: Option<StackPlace>,
    budget: u64,
) -> Result<StackPlace, String> {
    let cells = pre.prepared_cells();
    let need = cells.saturating_mul(STACK_CARD_BYTES_PER_CELL);
    let budget = budget.saturating_sub(levels_pad_held());
    let room = if budget > 0 && forced.is_none() {
        pre.group_card_room()?.max(GROUP_COMMIT_ROOM)
    } else {
        0
    };
    let place = if budget == 0 {
        StackPlace::Host
    } else if let Some(place) = forced {
        place
    } else if need > budget.saturating_sub(room) {
        StackPlace::CardRetired
    } else {
        StackPlace::Card
    };
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    eprintln!(
        "LEVELS STACKS level {level}: {cells} prepared cells · ≈ {:.2} GiB on the card · budget \
         {:.2} GiB · group room {:.2} GiB · committed on the {}",
        gib(need),
        gib(budget),
        gib(room),
        match place {
            StackPlace::Host => "host",
            StackPlace::Card => "card, held",
            StackPlace::CardRetired => "card, retired",
        }
    );
    Ok(place)
}

/// The place [`STACKS_ENV`] forces, read once a process (a test's
/// [`set_stacks_for_test`] first).
fn stacks_forced() -> Result<Option<StackPlace>, String> {
    #[cfg(test)]
    if let Some(place) = *STACKS_FOR_TEST.lock().unwrap_or_else(|e| e.into_inner()) {
        return Ok(place);
    }
    static FORCED: std::sync::OnceLock<Result<Option<StackPlace>, String>> =
        std::sync::OnceLock::new();
    FORCED
        .get_or_init(|| parse_stacks(std::env::var(STACKS_ENV).ok().as_deref()))
        .clone()
}

/// A test's placement, for every thread of the process (the driver commits
/// on threads of its own): `Some(p)` as [`STACKS_ENV`] would say `p`.
#[cfg(test)]
static STACKS_FOR_TEST: std::sync::Mutex<Option<Option<StackPlace>>> = std::sync::Mutex::new(None);

/// Test only: the real-block harness's memory-keeping probe
/// (`RTA_KEEP_MEMORY=1`). When set, [`prove_block_levels`] keeps what the
/// process already holds before its clock starts: it skips the allocator's
/// purge and the card pool's trim, so a second block reuses the first's pages
/// and the pool's blocks. A production build has no such switch.
#[cfg(test)]
pub(crate) static KEEP_MEMORY_FOR_TEST: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[cfg(test)]
fn keep_memory() -> bool {
    KEEP_MEMORY_FOR_TEST.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(not(test))]
const fn keep_memory() -> bool {
    false
}

/// Sets [`STACKS_FOR_TEST`] until the guard drops.
#[cfg(test)]
pub(crate) fn set_stacks_for_test(place: Option<StackPlace>) -> StacksForTest {
    let before = STACKS_FOR_TEST
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .replace(place);
    StacksForTest(before)
}

#[cfg(test)]
pub(crate) struct StacksForTest(Option<Option<StackPlace>>);

#[cfg(test)]
impl Drop for StacksForTest {
    fn drop(&mut self) {
        *STACKS_FOR_TEST.lock().unwrap_or_else(|e| e.into_inner()) = self.0;
    }
}

/// `LAMBDA_VM_LEVELS_PROGRAM_FAST`: level 1's program is ready sooner, so
/// more of its execution runs beside the base's phase B. The driver compiles
/// it in parallel ([`super::compiler::compile_parallel`], the same program
/// row for row) and does not validate it before executing: the admission
/// validator runs on a thread of its own beside the execution, and level 1
/// is refused before anything is filled or proved when the program is not
/// admissible. On by default; `0` (and only `0`) turns it off, and the
/// program is then compiled and validated before the execution. The same
/// program and the same proofs either way; a verifier derives its own copy,
/// compiled and validated as before.
pub const PROGRAM_FAST_ENV: &str = "LAMBDA_VM_LEVELS_PROGRAM_FAST";

/// Whether the driver makes level 1's program the fast way:
/// [`PROGRAM_FAST_ENV`], or a test's override.
pub fn program_fast() -> bool {
    #[cfg(test)]
    if let Some(on) = *PROGRAM_FAST_FOR_TEST
        .lock()
        .unwrap_or_else(|e| e.into_inner())
    {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !super::wlfm_knobs::knob_word_off(std::env::var(PROGRAM_FAST_ENV).ok().as_deref())
    })
}

#[cfg(test)]
static PROGRAM_FAST_FOR_TEST: std::sync::Mutex<Option<bool>> = std::sync::Mutex::new(None);

/// `LAMBDA_VM_LEVELS_PROGRAM_POOL=<threads>`: run level 1's parallel host
/// work beside the base on a dedicated pool of this size. Unset or empty
/// uses six threads. `0` restores the shared pool scheduling. The base and
/// the later levels keep their own scheduling.
pub const PROGRAM_POOL_ENV: &str = "LAMBDA_VM_LEVELS_PROGRAM_POOL";

fn parse_program_pool(word: Option<&str>) -> Result<usize, String> {
    match word.map(str::trim) {
        None | Some("") => Ok(6),
        Some(word) => word.parse().map_err(|_| {
            format!("{PROGRAM_POOL_ENV}={word:?}: expected a thread count (0 or greater)")
        }),
    }
}

#[cfg(test)]
std::thread_local! {
    pub(crate) static PROGRAM_POOL_FOR_TEST: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

fn program_pool() -> Result<Option<rayon::ThreadPool>, String> {
    #[cfg(test)]
    let threads = PROGRAM_POOL_FOR_TEST
        .get()
        .map_or_else(|| knob_word(PROGRAM_POOL_ENV, parse_program_pool), Ok)?;
    #[cfg(not(test))]
    let threads = knob_word(PROGRAM_POOL_ENV, parse_program_pool)?;
    if threads == 0 {
        return Ok(None);
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(|i| format!("levels-program-{i}"))
        .build()
        .map(Some)
        .map_err(|e| format!("{PROGRAM_POOL_ENV}={threads}: {e}"))
}

fn on_program_pool<R: Send>(
    pool: Option<&rayon::ThreadPool>,
    work: impl FnOnce() -> R + Send,
) -> R {
    match pool {
        Some(pool) => pool.install(work),
        None => work(),
    }
}

/// `LAMBDA_VM_LEVELS_BESIDE_NICE=1`: the host work the driver runs beside the
/// base's phase B that level 1's execution does not wait for (its stacks'
/// columns prepared on the host, [`prepare_level`], and the validator beside
/// the execution) runs below the prover's threads: the prepare on a pool of
/// its own whose threads are lowered to [`BESIDE_NICE`] (Linux), the
/// validator's thread lowered too. Phase B's host work is then scheduled
/// first and the prepare takes the cycles it leaves; on a real median the
/// prepare had ≈ 2.2 s to spare before level 1's prove needed its stacks and
/// the validator ≈ 4.3 s before the execution's end, while the two cost the
/// base's phase B ≈ 1 s on the prover's pool. Off by default (and for any word
/// but `1`). The order of the work changes, never its result.
pub const BESIDE_NICE_ENV: &str = "LAMBDA_VM_LEVELS_BESIDE_NICE";

/// The nice value [`BESIDE_NICE_ENV`]'s threads run at on Linux.
pub const BESIDE_NICE: i32 = 10;

/// `LAMBDA_VM_LEVELS_BUCKET_WAVES`: level 1's streamed execution buckets its
/// instructions by the groups each waits for, and each landed piece's wave
/// walks only the buckets that landing completes
/// ([`super::executor::StreamedExecution::new_pieced_bucketed`]). Today each
/// wave filters the whole program: on a real median, 48 M instructions, ≈ 0.1 s
/// a wave before its own work, 27 waves after the base's end; bucketed, the
/// median's recursion took 1.56 s less and the large's 5.8 s less. The same
/// instructions run in the same order each wave: the same execution and the
/// same proofs. On by default; `0` (and only `0`) turns it off.
pub const BUCKET_WAVES_ENV: &str = "LAMBDA_VM_LEVELS_BUCKET_WAVES";

/// Whether level 1's execution buckets its waves ([`BUCKET_WAVES_ENV`]).
pub fn bucket_waves() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !super::wlfm_knobs::knob_word_off(std::env::var(BUCKET_WAVES_ENV).ok().as_deref())
    })
}

/// `LAMBDA_VM_LEVELS_SETUP_FAST`: level 1's streamed execution makes its
/// setup the fast way ([`super::executor::StreamedExecution::new_pieced_setup`]):
/// the level schedule on a thread of its own beside the need pass, and the
/// wave buckets found from each instruction's neighbour when they share
/// their groups. On a real median the setup took ≈ 2.5 s after the program,
/// and level 1's waves wait for it. The same schedule, needs and buckets:
/// the same execution and proofs. On by default; only `0` turns it off.
pub const SETUP_FAST_ENV: &str = "LAMBDA_VM_LEVELS_SETUP_FAST";

/// `LAMBDA_VM_LEVELS_FILL_BESIDE`: level 1's fill (its traces filled from
/// its execution) runs on level 1's own thread as soon as the execution ends,
/// beside the stacks' commit on the card at the base's end, where it otherwise
/// runs after that commit. Level 1's prove then starts at the later of the two
/// rather than after both. The same fill, so the same proofs. On by default;
/// only `0` turns it off. Read once a process.
pub const FILL_BESIDE_ENV: &str = "LAMBDA_VM_LEVELS_FILL_BESIDE";

std::thread_local! {
    /// A test's [`fill_beside`] on this thread.
    static FILL_BESIDE_FOR_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Tests only: [`fill_beside`] forced on this thread (`None` restores the
/// knob). The driver reads it on its own thread.
#[doc(hidden)]
pub fn set_fill_beside_for_test(on: Option<bool>) {
    FILL_BESIDE_FOR_TEST.with(|c| c.set(on));
}

/// Whether [`FILL_BESIDE_ENV`] is on (or this thread's test override).
pub fn fill_beside() -> bool {
    if let Some(on) = FILL_BESIDE_FOR_TEST.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !super::wlfm_knobs::knob_word_off(std::env::var(FILL_BESIDE_ENV).ok().as_deref())
    })
}

/// `LAMBDA_VM_LEVELS_FILL_PARTS=1`: each level's fill runs its three parts at
/// once (the chips' traces, the lean BLAKE3 tables, the one-output selects'
/// and cap tables), each on a thread of its own, where they otherwise run one
/// after another ([`super::proof::lfm_fill_executed_parts`]). The same tables
/// from the same records, so the same proofs. `0` off; unset (or any other
/// word), on exactly where the process proves over two cards
/// ([`super::wlfm_knobs::two_cards`]), the default. The word is read once a
/// process, on the driver's thread.
pub const FILL_PARTS_ENV: &str = "LAMBDA_VM_LEVELS_FILL_PARTS";

std::thread_local! {
    /// A test's [`fill_parts`] on this thread.
    static FILL_PARTS_FOR_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Tests only: [`fill_parts`] forced on this thread (`None` restores the
/// knob). The driver reads it on its own thread.
#[doc(hidden)]
pub fn set_fill_parts_for_test(on: Option<bool>) {
    FILL_PARTS_FOR_TEST.with(|c| c.set(on));
}

/// Whether [`FILL_PARTS_ENV`] is on (or this thread's test override).
pub fn fill_parts() -> bool {
    if let Some(on) = FILL_PARTS_FOR_TEST.with(std::cell::Cell::get) {
        return on;
    }
    static WORD: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    WORD.get_or_init(|| {
        super::wlfm_knobs::knob_word_two_card(std::env::var(FILL_PARTS_ENV).ok().as_deref())
    })
    .unwrap_or(true)
}

/// `LAMBDA_VM_LEVELS_COMMIT_NEXT_EARLY=1`: when level 2 executes beside level
/// 1's prove ([`stream_next`]), its prepared stacks are committed on the card
/// the moment level 1's prove returns, beside the end of level 2's execution
/// and its fill on the host, where they are otherwise committed after that
/// fill. The same commit of the same columns, earlier: the same proofs. `0`
/// off; unset (or any other word), on exactly where the process proves over
/// two cards ([`super::wlfm_knobs::two_cards`]), the default. The word is read
/// once a process, on the driver's thread.
pub const COMMIT_NEXT_EARLY_ENV: &str = "LAMBDA_VM_LEVELS_COMMIT_NEXT_EARLY";

std::thread_local! {
    /// A test's [`commit_next_early`] on this thread.
    static COMMIT_NEXT_EARLY_FOR_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Tests only: [`commit_next_early`] forced on this thread (`None` restores
/// the knob). The driver reads it on its own thread.
#[doc(hidden)]
pub fn set_commit_next_early_for_test(on: Option<bool>) {
    COMMIT_NEXT_EARLY_FOR_TEST.with(|c| c.set(on));
}

/// Whether [`COMMIT_NEXT_EARLY_ENV`] is on (or this thread's test override).
pub fn commit_next_early() -> bool {
    if let Some(on) = COMMIT_NEXT_EARLY_FOR_TEST.with(std::cell::Cell::get) {
        return on;
    }
    static WORD: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    WORD.get_or_init(|| {
        super::wlfm_knobs::knob_word_two_card(std::env::var(COMMIT_NEXT_EARLY_ENV).ok().as_deref())
    })
    .unwrap_or(true)
}

/// `LAMBDA_VM_LEVELS_PLAN_LEAN`: level 1's plan, made by the prover from its
/// own prepared roots, skips measuring each group's chip rows by emitting it
/// alone ([`WhirBlockPlan::chip_loads`]): a level's leaf count is fixed at
/// one, so nothing reads them. The program is emitted once, over every
/// group, either way: the same proofs. A verifier's plan always measures.
/// On by default, `0` turns it off. Read once a process, on the driver's thread.
pub const PLAN_LEAN_ENV: &str = "LAMBDA_VM_LEVELS_PLAN_LEAN";

std::thread_local! {
    /// A test's [`plan_lean`] on this thread.
    static PLAN_LEAN_FOR_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Tests only: [`plan_lean`] forced on this thread (`None` restores the
/// knob). The driver reads it on its own thread.
#[doc(hidden)]
pub fn set_plan_lean_for_test(on: Option<bool>) {
    PLAN_LEAN_FOR_TEST.with(|c| c.set(on));
}

/// Whether [`PLAN_LEAN_ENV`] is on (or this thread's test override).
pub fn plan_lean() -> bool {
    if let Some(on) = PLAN_LEAN_FOR_TEST.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !super::wlfm_knobs::knob_word_off(std::env::var(PLAN_LEAN_ENV).ok().as_deref())
    })
}

/// `LAMBDA_VM_LEVELS_STATEMENT_EARLY`: the base predicts its statement
/// once every table's shape is known, before its last commits
/// (`block_whir::prove_block_whir_local_observed_early`), and level 1 makes
/// its plan and program from the prediction while phase A ends. They are used
/// only if the final statement equals the prediction in every field and the
/// prepared roots are equal; else they are made again from the final
/// statement, as without the knob. Nothing of level 1 is published before.
/// The same program from an equal statement: the same proofs. Acts only
/// where level 1 runs beside the base with its program validated beside its
/// execution. On by default, `0` turns it off. Read once a process, on the
/// driver's thread.
pub const STATEMENT_EARLY_ENV: &str = "LAMBDA_VM_LEVELS_STATEMENT_EARLY";

std::thread_local! {
    /// A test's [`statement_early`] on this thread.
    static STATEMENT_EARLY_FOR_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Tests only: [`statement_early`] forced on this thread (`None` restores the
/// knob). The driver reads it on its own thread.
#[doc(hidden)]
pub fn set_statement_early_for_test(on: Option<bool>) {
    STATEMENT_EARLY_FOR_TEST.with(|c| c.set(on));
}

/// Whether [`STATEMENT_EARLY_ENV`] is on (or this thread's test override).
pub fn statement_early() -> bool {
    if let Some(on) = STATEMENT_EARLY_FOR_TEST.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !super::wlfm_knobs::knob_word_off(std::env::var(STATEMENT_EARLY_ENV).ok().as_deref())
    })
}

/// A statement and its prepared roots, as the base hands them to level 1.
type StatementWithRoots = (
    crate::block_whir::OwnedBlockStatement,
    Vec<crate::block_whir::PreparedRoots>,
);

/// What reaches level 1's thread from the base: the predicted statement
/// (with the driver's clock when it came), then the final one; or the final
/// one alone.
enum Stated {
    Early(StatementWithRoots, f64),
    Final(StatementWithRoots),
}

/// Level 1's plan and program, and their stamps, made from one statement.
struct Made {
    plan: WhirBlockPlan,
    planned: f64,
    plan_split: Option<[f64; 6]>,
    program: LfmProgram,
    marks: Vec<u32>,
    walk: f64,
    compiled: f64,
    compile_split: Option<[f64; 3]>,
}

/// What level 1 made of the base's early statement, on the driver's clock:
/// when the statement came, when its plan and program were made, when the
/// final statement came and how long level 1 waited for it, and whether the
/// early program was used.
#[derive(Clone, Copy, Debug, Default)]
pub struct EarlyNote {
    pub stated_at: f64,
    pub made_at: f64,
    pub confirmed_at: f64,
    pub waited: f64,
    pub used: bool,
}

/// Early statements level 1 could not use, since the process started.
static EARLY_MISMATCHES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// [`EARLY_MISMATCHES`]' count.
pub fn early_mismatches() -> usize {
    EARLY_MISMATCHES.load(std::sync::atomic::Ordering::Relaxed)
}

/// `LAMBDA_VM_LEVELS_WAVES_IN_ORDER=1`: level 1's and level 2's streamed
/// executions run each wave's instructions in program order on the wave's own
/// thread, hashing inline ([`super::executor::StreamedExecution::new_pieced_in_order`]),
/// where each wave otherwise walks the whole program's level schedule with its
/// hashes on the shared pool. The same instructions a wave, in an order that
/// respects every dependency, so the same executions and proofs. Acts only on
/// bucketed waves ([`bucket_waves`], on by default). `0` off; unset (or any
/// other word), on exactly where the process proves over two cards
/// ([`super::wlfm_knobs::two_cards`]), the default. The word is read once a
/// process, on the driver's thread.
pub const WAVES_IN_ORDER_ENV: &str = "LAMBDA_VM_LEVELS_WAVES_IN_ORDER";

std::thread_local! {
    /// A test's [`waves_in_order`] on this thread.
    static WAVES_IN_ORDER_FOR_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Tests only: [`waves_in_order`] forced on this thread (`None` restores the
/// knob). The driver reads it on its own thread.
#[doc(hidden)]
pub fn set_waves_in_order_for_test(on: Option<bool>) {
    WAVES_IN_ORDER_FOR_TEST.with(|c| c.set(on));
}

/// Whether [`WAVES_IN_ORDER_ENV`] is on (or this thread's test override).
pub fn waves_in_order() -> bool {
    if let Some(on) = WAVES_IN_ORDER_FOR_TEST.with(std::cell::Cell::get) {
        return on;
    }
    static WORD: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    WORD.get_or_init(|| {
        super::wlfm_knobs::knob_word_two_card(std::env::var(WAVES_IN_ORDER_ENV).ok().as_deref())
    })
    .unwrap_or(true)
}

/// How level 2's streamed execution runs, as the driver read its knobs: its
/// fill's parts at once ([`fill_parts`]), its waves in program order
/// ([`waves_in_order`]).
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct StreamOpts {
    pub(super) fill_parts: bool,
    pub(super) in_order: bool,
}

/// Level 1's execution as its thread hands it on: executed, for the driver to
/// fill after the stacks' commit, or already filled beside it
/// ([`fill_beside`]).
#[allow(clippy::large_enum_variant)] // moved once, from level 1's thread to the driver
enum Level1Out {
    Executed(
        super::executor::LfmExecution,
        Option<(
            Result<super::b3l_tables::LeanPrefilled, String>,
            super::b3l_tables::LeanBesideStats,
            f64,
        )>,
    ),
    Filled {
        filled: super::proof::LfmFilled,
        split: super::executor::ExecSplit,
        lean: Option<(super::b3l_tables::LeanBesideStats, f64)>,
        lean_prefilled: bool,
        fill_split: (f64, f64),
        lean_parts: (f64, f64),
        /// The fill's seconds and when it ended (the driver's clock).
        fill: f64,
        done: f64,
    },
}

/// Level 1's execution as the driver takes it after the base: to fill, or
/// filled ([`Level1Out`]).
#[allow(clippy::large_enum_variant)] // moved once, from level 1's thread to the driver
enum Level1Ready {
    Executed(
        super::executor::LfmExecution,
        Option<super::b3l_tables::LeanPrefilled>,
    ),
    Filled(super::proof::LfmFilled, f64),
}

/// Whether level 1's execution makes its setup the fast way ([`SETUP_FAST_ENV`]).
pub fn setup_fast() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !super::wlfm_knobs::knob_word_off(std::env::var(SETUP_FAST_ENV).ok().as_deref())
    })
}

/// How level 1's streamed execution met the base's groups, on the driver's
/// clock: what it ran before any group (its setup and first wave), when the
/// front landed and its wave, when each group's share arrived from phase B,
/// and when each piece landed with its wave's seconds. A report: nothing reads
/// it but the harness.
#[derive(Clone, Debug, Default)]
pub struct Level1Landing {
    /// Seconds from the execution's start to its setup's end (the first wave,
    /// the instructions that read no arena, included).
    pub setup: f64,
    /// When the front landed, and its wave's seconds.
    pub front: (f64, f64),
    /// When each group's share arrived, in arrival order: `(group, at)`.
    pub arrivals: Vec<(usize, f64)>,
    /// When each piece landed, in landing order: `(piece, at, wave seconds)`.
    pub landed: Vec<(usize, f64, f64)>,
    /// The groups whose arena words the landing thread made, and the seconds
    /// it took ([`super::whir_block::group_arena_words`]).
    pub words: (usize, f64),
    /// Where the execution ran, under `LAMBDA_VM_LEVELS_PLACEMENT`.
    pub placement: Option<super::placement::Placement>,
}

/// Whether the driver lowers its beside work ([`BESIDE_NICE_ENV`]), or a
/// test's override.
pub fn beside_nice() -> bool {
    #[cfg(test)]
    if let Some(on) = *BESIDE_NICE_FOR_TEST
        .lock()
        .unwrap_or_else(|e| e.into_inner())
    {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        super::wlfm_knobs::knob_word_on(std::env::var(BESIDE_NICE_ENV).ok().as_deref())
    })
}

#[cfg(test)]
static BESIDE_NICE_FOR_TEST: std::sync::Mutex<Option<bool>> = std::sync::Mutex::new(None);

/// A test's [`beside_nice`] for every thread until the guard drops.
#[cfg(test)]
pub(crate) fn set_beside_nice_for_test(on: bool) -> BesideNiceForTest {
    let before = BESIDE_NICE_FOR_TEST
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .replace(on);
    BesideNiceForTest(before)
}

#[cfg(test)]
pub(crate) struct BesideNiceForTest(Option<bool>);

#[cfg(test)]
impl Drop for BesideNiceForTest {
    fn drop(&mut self) {
        *BESIDE_NICE_FOR_TEST
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = self.0;
    }
}

/// The beside work's own pool ([`BESIDE_NICE_ENV`]): as many threads as the
/// prover's pool, each lowered to [`BESIDE_NICE`]. Built once a process;
/// `None` if it cannot be (the work then runs on the prover's pool).
fn beside_pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: std::sync::OnceLock<Option<rayon::ThreadPool>> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(rayon::current_num_threads())
            .thread_name(|i| format!("levels-beside-{i}"))
            .start_handler(|_| super::whir_block_tree::lower_this_threads_priority(BESIDE_NICE))
            .build()
            .ok()
    })
    .as_ref()
}

/// [`prepare_level`] as the driver runs it beside the base: on the beside pool
/// under [`beside_nice`], on the prover's pool otherwise. The same prebuild.
/// The driver calls [`prepare_level_watching`]; tests call this.
#[cfg(test)]
pub(crate) fn prepare_level_beside(
    program: &LfmProgram,
    family: WlfmFamily,
    rounds: Option<u8>,
) -> Result<WlfmPrebuild, String> {
    prepare_level_beside_as(program, level_levers(family), rounds)
}

/// A level's host part as the driver runs it beside the base, under
/// `levers`: on the beside pool under [`beside_nice`], on the prover's pool
/// otherwise. The same prebuild.
#[cfg(test)]
pub(crate) fn prepare_level_beside_as(
    program: &LfmProgram,
    levers: WlfmLevers,
    rounds: Option<u8>,
) -> Result<WlfmPrebuild, String> {
    prepare_level_watching(program, level_rate(), levers, rounds, None, None).map(|(pre, _)| pre)
}

/// [`prepare_level_beside_as`], watching `base_returned` when given
/// ([`super::wlfm::BUILDER_WHOLE_POOL_ENV`]): raised, the columns not yet
/// made and the packs go to the whole pool. The same prebuild, and what the
/// watch did.
fn prepare_level_watching(
    program: &LfmProgram,
    rate: WlfmRate,
    levers: WlfmLevers,
    rounds: Option<u8>,
    base_returned: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    program_pool: Option<&rayon::ThreadPool>,
) -> Result<(WlfmPrebuild, Option<super::wlfm::WholePoolNote>), String> {
    // On the thread that runs the prepare (a pool's worker under the beside
    // pool): the watch and its note are that thread's.
    let run = move || {
        let _watch = base_returned.map(super::wlfm::watch_base);
        let _ = super::wlfm::take_whole_pool_note();
        let pre = prepare_level_packs_as(
            program,
            rate,
            levers,
            rounds,
            packs_beside(),
            program_pool.is_some(),
        )?;
        Ok((pre, super::wlfm::take_whole_pool_note()))
    };
    let pool = program_pool.or_else(|| beside_nice().then(beside_pool).flatten());
    on_program_pool(pool, run)
}

/// A test's [`program_fast`] for every thread until the guard drops.
#[cfg(test)]
pub(crate) fn set_program_fast_for_test(on: bool) -> ProgramFastForTest {
    let before = PROGRAM_FAST_FOR_TEST
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .replace(on);
    ProgramFastForTest(before)
}

#[cfg(test)]
pub(crate) struct ProgramFastForTest(Option<bool>);

#[cfg(test)]
impl Drop for ProgramFastForTest {
    fn drop(&mut self) {
        *PROGRAM_FAST_FOR_TEST
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = self.0;
    }
}

/// `LAMBDA_VM_LEVELS_VALIDATE_AT_ONCE=1`: level 1's admission validator runs
/// its five checks at once, each on a thread of its own
/// ([`super::validator::validate_at_once`]), where they otherwise run one
/// after another on one thread. The same checks, the same verdict (of several
/// failures, the earliest check's). Off by default (and for any word but `1`).
/// Read once a process.
pub const VALIDATE_AT_ONCE_ENV: &str = "LAMBDA_VM_LEVELS_VALIDATE_AT_ONCE";

/// A test's [`validate_at_once`], process wide (0 the knob, 1 off, 2 on).
static VALIDATE_AT_ONCE_FOR_TEST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Tests only: [`validate_at_once`] forced for the process (`None` restores
/// the knob).
#[doc(hidden)]
pub fn set_validate_at_once_for_test(on: Option<bool>) {
    let v = match on {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    VALIDATE_AT_ONCE_FOR_TEST.store(v, std::sync::atomic::Ordering::Relaxed);
}

/// Whether [`VALIDATE_AT_ONCE_ENV`] is on (or a test's override).
pub fn validate_at_once() -> bool {
    match VALIDATE_AT_ONCE_FOR_TEST.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        super::wlfm_knobs::knob_word_on(std::env::var(VALIDATE_AT_ONCE_ENV).ok().as_deref())
    })
}

/// `LAMBDA_VM_LEVELS_VALIDATE_AFTER_FILL=1`: level 1's admission validator,
/// run beside the execution ([`program_fast`]), is joined after level 1's
/// fill beside the base ([`fill_beside`]) instead of before it, so the fill
/// no longer waits for the verdict. The verdict is still read on level 1's
/// thread before it hands anything to the prove: an inadmissible program is
/// refused before a byte of level 1 is proved. Without [`program_fast`] or
/// [`fill_beside`] it does nothing. Off by default (and for any word but
/// `1`). Read once a process.
pub const VALIDATE_AFTER_FILL_ENV: &str = "LAMBDA_VM_LEVELS_VALIDATE_AFTER_FILL";

/// A test's [`validate_after_fill`], process wide (0 the knob, 1 off, 2 on).
static VALIDATE_AFTER_FILL_FOR_TEST: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0);

/// Tests only: [`validate_after_fill`] forced for the process (`None`
/// restores the knob).
#[doc(hidden)]
pub fn set_validate_after_fill_for_test(on: Option<bool>) {
    let v = match on {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    VALIDATE_AFTER_FILL_FOR_TEST.store(v, std::sync::atomic::Ordering::Relaxed);
}

/// Whether [`VALIDATE_AFTER_FILL_ENV`] is on (or a test's override).
pub fn validate_after_fill() -> bool {
    match VALIDATE_AFTER_FILL_FOR_TEST.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        super::wlfm_knobs::knob_word_on(std::env::var(VALIDATE_AFTER_FILL_ENV).ok().as_deref())
    })
}

/// A test's fault in level 1's emitted program (process wide): a constant's
/// count raised by one, which the admission validator refuses
/// ([`set_level1_program_fault_for_test`]).
#[cfg(test)]
static LEVEL1_PROGRAM_FAULT_FOR_TEST: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Tests only: level 1's emitted program gets a constant's count raised by
/// one (`false` restores today's), so its admission must refuse it.
#[cfg(test)]
pub(crate) fn set_level1_program_fault_for_test(on: bool) {
    LEVEL1_PROGRAM_FAULT_FOR_TEST.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// `program`, faulted when a test asked ([`set_level1_program_fault_for_test`]).
#[cfg(test)]
fn level1_program_fault_for_test(mut program: LfmProgram) -> LfmProgram {
    if LEVEL1_PROGRAM_FAULT_FOR_TEST.load(std::sync::atomic::Ordering::Relaxed)
        && let Some(super::instr::Instr::Const { mult, .. }) = program
            .instrs
            .iter_mut()
            .find(|i| matches!(i, super::instr::Instr::Const { .. }))
    {
        *mult += 1;
    }
    program
}

/// Tests only: what a test changes in the levels' prover and verifier, set
/// on the test's own thread, never process wide. The verifier reads it on
/// the thread that calls it ([`verify_levels_digested`]); the prover reads it
/// once at its entry, on its caller's thread, and carries it by value onto
/// the driver's threads that emit and forge its levels
/// ([`test_hooks::Carried`]), with the leg's digest fault
/// ([`super::wlfm_leg::faults`]). So a test that sets one moves no other
/// test's prove or verification, threaded or not.
#[cfg(test)]
pub(crate) mod test_hooks {
    use super::super::wlfm_leg::faults::{self, DigestFault, DigestGuard};
    use std::cell::Cell;

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(crate) struct Hooks {
        /// Level `n`'s emitted program forged (1 or 2): its first
        /// zero-divisor assertion a multiply ([`super::forged_for_test`]).
        pub(crate) forge_level: Option<usize>,
        /// The verifier's host check of level 1's columns left out
        /// ([`super::verify_levels_digested`]).
        pub(crate) skip_digested_check: bool,
        /// One cell of the prover's own level-1 columns changed before its
        /// check of level 1's claims against them
        /// ([`super::super::wlfm::check_claims_against_columns`]): the
        /// prover's columns and its trace's prefix disagree, as under a fill
        /// fault.
        pub(crate) fault_level1_columns: bool,
        /// A fault in the verifier's derivation of level 1 in pieces
        /// ([`super::level1_in_pieces`]).
        pub(crate) pieces: PiecesFault,
    }

    /// A fault in the derivation of level 1 in pieces, each the mutant of
    /// one of its rules.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(crate) enum PiecesFault {
        #[default]
        None,
        /// The count pass's addresses of the first group one more.
        CountOff,
        /// The first group's first declared cell left out.
        DeclaredLeftOut,
        /// One read from outside dropped from the tail's output.
        OutsideReadDropped,
        /// The first group's first declared cell's count read a row down.
        CountMoved,
        /// A panic while a piece is checked.
        PanicInPiece,
    }

    std::thread_local! {
        static HOOKS: Cell<Hooks> = const {
            Cell::new(Hooks {
                forge_level: None,
                skip_digested_check: false,
                fault_level1_columns: false,
                pieces: PiecesFault::None,
            })
        };
    }

    /// This thread's hooks.
    pub(crate) fn get() -> Hooks {
        HOOKS.with(Cell::get)
    }

    /// Restores this thread's earlier hooks when dropped.
    pub(crate) struct Guard(Hooks);

    impl Drop for Guard {
        fn drop(&mut self) {
            HOOKS.with(|c| c.set(self.0));
        }
    }

    fn set(hooks: Hooks) -> Guard {
        Guard(HOOKS.with(|c| c.replace(hooks)))
    }

    /// Level `level`'s emitted program forged by the prover this thread
    /// calls, until the guard drops.
    pub(crate) fn forge_level(level: usize) -> Guard {
        set(Hooks {
            forge_level: Some(level),
            ..get()
        })
    }

    /// The host's check of level 1's columns left out of the verifier this
    /// thread calls, until the guard drops.
    pub(crate) fn skip_digested_check() -> Guard {
        set(Hooks {
            skip_digested_check: true,
            ..get()
        })
    }

    /// One cell of level 1's columns changed in the prover this thread
    /// calls, after level 1's prove and before the prover checks its claims
    /// against them, until the guard drops.
    pub(crate) fn fault_level1_columns() -> Guard {
        set(Hooks {
            fault_level1_columns: true,
            ..get()
        })
    }

    /// `fault` in the derivation of level 1 in pieces this thread calls,
    /// until the guard drops.
    pub(crate) fn pieces_fault(fault: PiecesFault) -> Guard {
        set(Hooks {
            pieces: fault,
            ..get()
        })
    }

    /// What the levels' prover carries from its caller's thread onto its
    /// own: the caller's hooks and its leg digest fault.
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Carried {
        hooks: Hooks,
        digest: DigestFault,
    }

    impl Carried {
        /// The calling thread's, read once.
        pub(crate) fn capture() -> Self {
            Self {
                hooks: get(),
                digest: faults::get_digest(),
            }
        }

        /// Whether level `level`'s program is forged.
        pub(crate) fn forges(&self, level: usize) -> bool {
            self.hooks.forge_level == Some(level)
        }

        /// Whether the caller faulted the leg's columns digest.
        pub(crate) fn faults_the_digest(&self) -> bool {
            self.digest != DigestFault::None
        }

        /// Whether the caller faulted the prover's own level-1 columns.
        pub(crate) fn faults_level1_columns(&self) -> bool {
            self.hooks.fault_level1_columns
        }

        /// Installed on the current thread (a driver's) until both guards
        /// drop.
        pub(crate) fn install(self) -> (Guard, DigestGuard) {
            (set(self.hooks), faults::set_digest(self.digest))
        }
    }
}

/// Tests only: the first cell of the first non-empty column of `columns`
/// moved by one.
#[cfg(test)]
fn corrupt_a_cell_for_test(
    columns: &mut [Vec<multilinear::mle::Mle<crate::tables::types::GoldilocksField>>],
) {
    if let Some(column) = columns.iter_mut().flatten().next() {
        let mut cells = column.evals().to_vec();
        cells[0] += crate::tables::types::FE::one();
        *column = multilinear::mle::Mle::new(cells).expect("a column of the same length");
    }
}

/// Tests only: `program` with its first assertion against a zero constant (a
/// divide by zero, base field first, then extension) turned into a multiply,
/// which every input satisfies, and compiled again so its columns are the
/// forged instruction's. One instruction changed, the shape unchanged, the
/// program still admissible: a program that checks less. `program` itself
/// when it has no such assertion.
#[cfg(test)]
pub(crate) fn forged_for_test(program: LfmProgram) -> LfmProgram {
    use super::instr::{BaseOp, ExtOp, Instr};
    let zeros: std::collections::BTreeSet<u64> = program
        .instrs
        .iter()
        .filter_map(|i| match i {
            Instr::Const { out, value, .. }
                if value.iter().all(|v| *v == crate::tables::types::FE::zero()) =>
            {
                Some(out.0)
            }
            _ => None,
        })
        .collect();
    let mut instrs = program.instrs.clone();
    let base = instrs.iter().position(
        |i| matches!(i, Instr::BaseAlu { op: BaseOp::Div, b, .. } if zeros.contains(&b.0)),
    );
    let ext = instrs
        .iter()
        .position(|i| matches!(i, Instr::ExtAlu { op: ExtOp::Div, b, .. } if zeros.contains(&b.0)));
    match base.or(ext).map(|at| &mut instrs[at]) {
        Some(Instr::BaseAlu { op, .. }) => *op = BaseOp::Mul,
        Some(Instr::ExtAlu { op, .. }) => *op = ExtOp::Mul,
        _ => return program,
    }
    let mut read_counts = vec![0u64; program.num_addrs as usize];
    let mut reads = Vec::new();
    for i in &instrs {
        reads.clear();
        i.reads_into(&mut reads);
        for a in &reads {
            read_counts[a.0 as usize] += 1;
        }
    }
    let mut forged = super::compiler::compile(super::builder::LfmProgramSource {
        instrs,
        num_addrs: program.num_addrs,
        read_counts,
        arena_schema: program.arena_schema.clone(),
        public_len: program.public_len,
    });
    forged.chunking = program.chunking;
    forged.blake3_chunking = program.blake3_chunking;
    forged.hash_chunking = program.hash_chunking;
    forged
}

/// Level 1's admission validator over `program`: its five checks in series,
/// or at once under [`VALIDATE_AT_ONCE_ENV`].
fn validate_level(program: &LfmProgram) -> Result<(), super::validator::LfmViolation> {
    if validate_at_once() {
        super::validator::validate_at_once(program)
    } else {
        super::validator::validate(program)
    }
}

/// The admission validator over `program` on a thread of `scope`'s: its
/// seconds, or why the program is not admissible.
pub(crate) fn spawn_validation<'scope, 'env>(
    scope: &'scope std::thread::Scope<'scope, 'env>,
    program: &'env LfmProgram,
) -> std::thread::ScopedJoinHandle<'scope, Result<f64, String>> {
    scope.spawn(move || {
        if beside_nice() {
            super::whir_block_tree::lower_this_threads_priority(BESIDE_NICE);
        }
        let t = std::time::Instant::now();
        validate_level(program)
            .map_err(|e| format!("level 1's program is not admissible: {e:?}"))?;
        Ok(t.elapsed().as_secs_f64())
    })
}

/// [`spawn_validation`]'s verdict: its seconds, or the refusal.
pub(crate) fn joined_validation(
    handle: std::thread::ScopedJoinHandle<'_, Result<f64, String>>,
) -> Result<f64, String> {
    handle
        .join()
        .map_err(|_| "level 1's validator panicked".to_string())?
}

/// A level's host part ([`prepare_wlfm`]), its chip prefixes packed with it
/// when it holds its chips as records: nothing here waits for the card.
#[cfg(test)]
pub(crate) fn prepare_level(
    program: &LfmProgram,
    family: WlfmFamily,
    rounds: Option<u8>,
) -> Result<WlfmPrebuild, String> {
    prepare_level_as(program, level_rate(), level_levers(family), rounds)
}

/// A level's host part ([`prepare_wlfm`]) under `levers` (every level's, or
/// the last level's own, [`levers_for`]), its chip prefixes packed with it
/// when it holds its chips as records: nothing here waits for the card.
fn prepare_level_as(
    program: &LfmProgram,
    rate: WlfmRate,
    levers: WlfmLevers,
    rounds: Option<u8>,
) -> Result<WlfmPrebuild, String> {
    prepare_level_packs_as(program, rate, levers, rounds, packs_beside(), false)
}

/// [`prepare_level`] with its two packs made at once under `beside`
/// ([`PACKS_BESIDE_ENV`]), every level's levers.
#[cfg(test)]
pub(crate) fn prepare_level_packs(
    program: &LfmProgram,
    family: WlfmFamily,
    rounds: Option<u8>,
    beside: bool,
) -> Result<WlfmPrebuild, String> {
    prepare_level_packs_as(
        program,
        level_rate(),
        level_levers(family),
        rounds,
        beside,
        false,
    )
}

/// [`prepare_level_as`] with its two packs made at once under `beside`
/// ([`PACKS_BESIDE_ENV`]): the chip prefixes on this thread, the narrow packs
/// on their pool from a thread of their own, both read the stacks' columns
/// and write nothing the other reads; then both installed. The same
/// prebuild. Only when both are made; otherwise as today.
fn prepare_level_packs_as(
    program: &LfmProgram,
    rate: WlfmRate,
    levers: WlfmLevers,
    rounds: Option<u8>,
    beside: bool,
    on_dedicated_pool: bool,
) -> Result<WlfmPrebuild, String> {
    let hasher = program.hasher(<BlockFamily as ProofFamily>::SOCKET);
    let mut pre = prepare_wlfm_rounds(program, hasher, rate, levers, rounds)?;
    // Under `LAMBDA_VM_LEVELS_BUILDER_WHOLE_POOL`, once the base has
    // returned, the narrow packs leave their two threads for the caller's
    // pool (the same packs).
    let packs_whole = super::wlfm::base_returned_seen();
    let pack_pool = || (!packs_whole).then(narrow_pack_pool).flatten();
    if super::wlfm::narrow_commit() && super::wlfm::base_watched() {
        super::wlfm::note_whole_pool_packs(packs_whole);
    }
    if beside && super::wlfm::chip_records() && super::wlfm::narrow_commit() {
        let (prefixes, packs) = if on_dedicated_pool && pack_pool().is_none() {
            // A fresh std thread would send these packs to the global pool.
            rayon::join(|| pre.chip_prefixes_made(), || pre.narrow_packs_made())
        } else {
            std::thread::scope(|scope| {
                let pre = &pre;
                let packs =
                    scope.spawn(move || on_program_pool(pack_pool(), || pre.narrow_packs_made()));
                let prefixes = pre.chip_prefixes_made();
                let packs = packs
                    .join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
                (prefixes, packs)
            })
        };
        pre.install_chip_prefixes(prefixes?);
        pre.install_narrow_packs(packs);
        return Ok(pre);
    }
    if super::wlfm::chip_records() {
        pre.hold_chip_prefixes()?;
    }
    if super::wlfm::narrow_commit() {
        match pack_pool() {
            Some(pool) => pool.install(|| pre.hold_narrow_packs()),
            None => pre.hold_narrow_packs(),
        }
    }
    Ok(pre)
}

/// `LAMBDA_VM_LEVELS_PACKS_BESIDE=1`: a level's host part makes its chip
/// prefixes and its stacks' narrow packs at once ([`prepare_level_packs`]),
/// where it otherwise makes the prefixes, then the packs. The same packs. Off
/// by default (and for any word but `1`); read once a process.
pub const PACKS_BESIDE_ENV: &str = "LAMBDA_VM_LEVELS_PACKS_BESIDE";

/// A test's [`packs_beside`], process wide (0 the knob, 1 off, 2 on).
static PACKS_BESIDE_FOR_TEST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Tests only: [`packs_beside`] forced for the whole process (`None` restores
/// the knob): a level's prepare runs on threads of the driver's own. A test
/// that sets it runs alone.
#[doc(hidden)]
pub fn set_packs_beside_for_test(on: Option<bool>) {
    let v = match on {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    PACKS_BESIDE_FOR_TEST.store(v, std::sync::atomic::Ordering::Relaxed);
}

/// Whether [`PACKS_BESIDE_ENV`] is on (or a test's override).
pub fn packs_beside() -> bool {
    match PACKS_BESIDE_FOR_TEST.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !super::wlfm_knobs::knob_word_off(std::env::var(PACKS_BESIDE_ENV).ok().as_deref())
    })
}

/// The threads a level's host part packs its prepared stacks narrow on
/// ([`super::wlfm::WlfmPrebuild::hold_narrow_packs`]), beside the base's
/// phase B: two, not the shared pool, which phase B binds (a pooled gather
/// there cost phase B about one for one).
const NARROW_PACK_THREADS: usize = 2;

/// [`NARROW_PACK_THREADS`]' pool, made once; `None` if it cannot be (the
/// pack then runs on the caller's pool).
fn narrow_pack_pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: std::sync::OnceLock<Option<rayon::ThreadPool>> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(NARROW_PACK_THREADS)
            .thread_name(|k| format!("narrow-pack-{k}"))
            .build()
            .ok()
    })
    .as_ref()
}

/// A prepared level committed where [`stack_place`] puts it; under
/// [`STACKS_BY_CARD_ENV`] (with the levels' split ready and the stacks on a
/// card) each group's stack on the card its group is assigned to
/// ([`stark::phase_b_split::assign_cards`] of [`WlfmPrebuild::group_prices`]).
pub(crate) fn commit_level(pre: WlfmPrebuild, level: usize) -> Result<WlfmBuild, String> {
    commit_level_staged(pre, level, Clock::default())
}

pub(super) fn commit_level_staged(
    pre: WlfmPrebuild,
    level: usize,
    clock: Clock,
) -> Result<WlfmBuild, String> {
    use multilinear::gpu;

    let forced = stacks_forced()?;
    let budget = match gpu::indexed_cards()? {
        Some(cards) => {
            // Apply the fit check conservatively across heterogeneous cards.
            cards
                .iter()
                .map(|&card| gpu::in_indexed_card(card, gpu::reserve_budget))
                .min()
                .unwrap_or(0)
        }
        None => gpu::reserve_budget(),
    };
    let place = stack_place(&pre, level, forced, budget)?;
    clock.mark("leaf-prepare-done");
    if gpu::has_indexed_cards() {
        return pre.commit(place);
    }
    let cards = (place != StackPlace::Host && stacks_by_card_acts())
        .then(|| stark::phase_b_split::assign_cards(&pre.group_prices(), &[]))
        .filter(|cards| cards.contains(&1));
    if let Some(cards) = &cards {
        let cells = pre.prepared_cells_by_group();
        let mut by_card = [(0u64, 0usize); 2];
        for (g, &c) in cards.iter().enumerate() {
            let at = &mut by_card[usize::from(c)];
            let cells = cells.get(g).copied().unwrap_or(0);
            at.0 += cells.saturating_mul(STACK_CARD_BYTES_PER_CELL);
            at.1 += usize::from(cells > 0);
        }
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        eprintln!(
            "LEVELS STACKS level {level} by card (LAMBDA_VM_LEVELS_STACKS_BY_CARD): card 0 {:.2} GiB in \
             {} stacks · card 1 {:.2} GiB in {} stacks · {}",
            gib(by_card[0].0),
            by_card[0].1,
            gib(by_card[1].0),
            by_card[1].1,
            match place {
                StackPlace::Card => "held",
                _ => "retired",
            }
        );
    }
    pre.commit_on(place, cards)
}

/// `LAMBDA_VM_LEVELS_STACKS_BY_CARD`: under the levels' split
/// (`LAMBDA_VM_TWO_CARD_LEVELS`, its second card ready), a level's groups are
/// assigned to the two cards before its prepared stacks are committed, each
/// stack is committed on its group's card (both cards at once), and phase B
/// argues and opens each group whose stack is held on the card that holds it.
/// Where a held stack otherwise pins its group to card 0, a level whose stacks
/// are all held then splits too. The same roots on either card: the same
/// proofs. On by default, `0` turns it off. Read once a process;
/// a test's override is the process's (level 2's commit runs on a thread of
/// its own).
pub const STACKS_BY_CARD_ENV: &str = "LAMBDA_VM_LEVELS_STACKS_BY_CARD";

/// A test's [`stacks_by_card`], process wide (0 the knob, 1 off, 2 on).
static STACKS_BY_CARD_FOR_TEST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Tests only: [`stacks_by_card`] forced for the process (`None` restores the
/// knob).
#[doc(hidden)]
pub fn set_stacks_by_card_for_test(on: Option<bool>) {
    let v = match on {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    STACKS_BY_CARD_FOR_TEST.store(v, std::sync::atomic::Ordering::Relaxed);
}

/// Whether [`STACKS_BY_CARD_ENV`] is on (or a test's override).
pub fn stacks_by_card() -> bool {
    match STACKS_BY_CARD_FOR_TEST.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !super::wlfm_knobs::knob_word_off(std::env::var(STACKS_BY_CARD_ENV).ok().as_deref())
    })
}

/// Whether [`stacks_by_card`] uses the legacy split's two backends.
fn stacks_by_card_acts() -> bool {
    stacks_by_card()
        && !multilinear::gpu::has_indexed_cards()
        && multilinear::gpu::two_card_levels_on()
        && multilinear::gpu::two_card_split_ready()
}

/// Whether a chain whose last level (its `count`-th) built `last` goes on.
fn level_more(stop: LevelStop, count: usize, last: &WlfmBuild) -> bool {
    match stop {
        LevelStop::Levels(n) => count < n.clamp(1, MAX_LEVELS),
        LevelStop::Groups(g) => count < MAX_LEVELS && last.artifacts.sizes.len() > g,
        LevelStop::Wrap { .. } => last.artifacts.prep == WlfmPrep::Digested,
    }
}

/// The level after `child`'s, prepared on the host: its program (the W-leg
/// over `child`), where its arena's pieces end (the front, then each of the
/// child's groups), and its stacks' columns, uncommitted, its chains under the
/// child's round form (every level's is the base's, [`level_rounds`]).
fn prepare_next(
    child: WlfmChild,
    family: WlfmFamily,
    stop: LevelStop,
    index: usize,
    last: LastLevel,
    greedy_lean_tail: bool,
) -> Result<PreparedNext, String> {
    let (program, marks) = next_program(&child, greedy_lean_tail)?;
    let rounds = child.artifacts.rounds;
    // A digested child's statement binds the next level's identity too.
    let bound = child.artifacts.bound;
    let pre = prepare_as_level_bound(stop, index, last, family, bound, |rate, levers| {
        prepare_level_as(&program, rate, levers, rounds)
    })?;
    Ok((program, pre, marks))
}

/// The level after `child`'s: its program and where its arena's pieces end.
fn next_program(
    child: &WlfmChild,
    greedy_lean_tail: bool,
) -> Result<(LfmProgram, Vec<u32>), String> {
    let (program, marks) = levels_leg_program_marked(child)?;
    // A test's forgery of level 2, on the thread its prover's hooks were
    // carried to.
    #[cfg(test)]
    let program = match test_hooks::get().forge_level {
        Some(2) => forged_for_test(program),
        _ => program,
    };
    Ok((program.with_greedy_lean_tail(greedy_lean_tail), marks))
}

/// `LAMBDA_VM_LEVELS_NEXT_BESIDE=1`: when level 2 executes beside level 1's
/// prove ([`stream_next`]), its execution is set up and streamed as soon as
/// its program exists, its host preparation (columns, stacks, packs) on a
/// thread of its own beside it ([`stream_next_level_beside`]), where today the
/// execution waits for that preparation. The same program, prebuild and
/// execution: the same proofs. `0` off; unset (or any other word), on exactly
/// where the process proves over two cards
/// ([`super::wlfm_knobs::two_cards`]), the default. The word is read once a
/// process, on the driver's thread.
pub const NEXT_BESIDE_ENV: &str = "LAMBDA_VM_LEVELS_NEXT_BESIDE";

std::thread_local! {
    /// A test's [`next_beside`] on this thread.
    static NEXT_BESIDE_FOR_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Tests only: [`next_beside`] forced on this thread (`None` restores the
/// knob). The driver reads it on its own thread.
#[doc(hidden)]
pub fn set_next_beside_for_test(on: Option<bool>) {
    NEXT_BESIDE_FOR_TEST.with(|c| c.set(on));
}

/// Whether [`NEXT_BESIDE_ENV`] is on (or this thread's test override).
pub fn next_beside() -> bool {
    if let Some(on) = NEXT_BESIDE_FOR_TEST.with(std::cell::Cell::get) {
        return on;
    }
    static WORD: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    WORD.get_or_init(|| {
        super::wlfm_knobs::knob_word_two_card(std::env::var(NEXT_BESIDE_ENV).ok().as_deref())
    })
    .unwrap_or(true)
}

/// [`prepare_next`]'s level: its program, its prebuild and its arena's marks.
type PreparedNext = (LfmProgram, WlfmPrebuild, Vec<u32>);

/// `LAMBDA_VM_LEVELS_STREAM_NEXT`: level 2's execution streams over level 1's
/// prove, beside it: the arena's front lands as soon as level 1 has opened its
/// first group, each group's words as level 1 opens that group
/// ([`super::wlfm::prove_wlfm_traces_observed`],
/// [`super::wlfm_leg::wlfm_leg_group`]), each running the instructions that
/// read it; level 2 fills at its last piece. Without it, level 2 executes over
/// the arena written from level 1's whole proof once that proof is done. The
/// same words, so the same execution and proofs. On by default; only `0` turns
/// it off. Read once a process.
pub const STREAM_NEXT_ENV: &str = "LAMBDA_VM_LEVELS_STREAM_NEXT";

std::thread_local! {
    /// A test's [`stream_next`] on this thread.
    static STREAM_NEXT_FOR_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Tests only: [`stream_next`] forced on this thread (`None` restores the
/// knob). The driver reads it on its own thread.
#[doc(hidden)]
pub fn set_stream_next_for_test(on: Option<bool>) {
    STREAM_NEXT_FOR_TEST.with(|c| c.set(on));
}

/// Whether [`STREAM_NEXT_ENV`] is on (or this thread's test override).
pub fn stream_next() -> bool {
    if let Some(on) = STREAM_NEXT_FOR_TEST.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !super::wlfm_knobs::knob_word_off(std::env::var(STREAM_NEXT_ENV).ok().as_deref())
    })
}

/// Level 2's program and prebuild, and its execution filled beside level 1's
/// prove when it streamed ([`stream_next`]). No prebuild when it was handed
/// on to be committed early ([`commit_next_early`]).
pub(super) type StreamedNext = (
    LfmProgram,
    Option<WlfmPrebuild>,
    Option<(super::proof::LfmFilled, NextStream)>,
);

/// When level 2's streamed execution ran (the driver's clock): its start, its
/// first and last pieces' landing, its end, and its fill's seconds; and its
/// pieces.
#[derive(Clone, Copy, Debug, Default)]
pub struct NextStream {
    pub pieces: usize,
    pub from: f64,
    /// When the execution was set up, before its first piece landed.
    pub setup: f64,
    pub first: f64,
    pub last: f64,
    pub executed: f64,
    pub fill: f64,
    /// Under [`next_beside`], when its prebuild was made beside the execution
    /// (`None` on today's path, where it was made before the execution).
    pub prebuilt: Option<f64>,
}

/// When level 2's stacks' commit started (the driver's clock), whether early
/// ([`commit_next_early`]: as level 1's prove returned), and when the driver
/// joined level 2's streamed execution (`None` when it did not stream).
#[derive(Clone, Copy, Debug, Default)]
pub struct NextCommit {
    pub from: f64,
    pub early: bool,
    pub joined: Option<f64>,
}

/// Starts this process's peak resident set again from its current resident
/// set (Linux `/proc/self/clear_refs` 5), so a block proved after another
/// reads its own peak, not the earlier block's levels': the base's memory
/// guard reads the peak. Best effort: `false` where it cannot.
pub(crate) fn reset_peak_rss() -> bool {
    std::fs::write("/proc/self/clear_refs", "5").is_ok()
}

/// `LAMBDA_VM_LEVELS_CARD_PAD_MB=<MiB>`: while the levels prove, the card
/// ledger promises at most its budget less this many MiB: the driver holds a
/// promise of that size from the base's end to its own (one the card never
/// allocates), so the levels' commits, openings and revives together stay
/// that far under the budget while the base keeps all of it. Unset or 0 (the
/// default): no pad. Read once a process; nonsense is refused.
pub const CARD_PAD_ENV: &str = "LAMBDA_VM_LEVELS_CARD_PAD_MB";

/// What [`CARD_PAD_ENV`] says, in bytes.
pub fn parse_card_pad(value: Option<&str>) -> Result<u64, String> {
    match value.map(str::trim) {
        None | Some("") => Ok(0),
        Some(v) => v
            .parse::<u64>()
            .map(|mb| mb << 20)
            .map_err(|_| format!("{CARD_PAD_ENV} must be a whole number of MiB, got `{v}`")),
    }
}

fn card_pad_bytes() -> Result<u64, String> {
    static PAD: std::sync::OnceLock<Result<u64, String>> = std::sync::OnceLock::new();
    PAD.get_or_init(|| parse_card_pad(std::env::var(CARD_PAD_ENV).ok().as_deref()))
        .clone()
}

/// The levels' pad, while the driver holds it, and its size.
static LEVELS_PAD: std::sync::Mutex<Option<(multilinear::gpu::DeviceRoom, u64)>> =
    std::sync::Mutex::new(None);

/// The bytes of the levels' pad held now (0 when none).
fn levels_pad_held() -> u64 {
    if multilinear::gpu::has_indexed_cards() {
        return INDEXED_MAIN_PAD_BYTES.load(std::sync::atomic::Ordering::Relaxed);
    }
    LEVELS_PAD
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or(0, |(_, b)| *b)
}

/// Takes the levels' pad ([`CARD_PAD_ENV`]): the bytes held, 0 when there is
/// none to take or no card, or the ledger would not promise it.
fn take_levels_pad() -> Result<u64, String> {
    let bytes = card_pad_bytes()?;
    if bytes == 0 {
        return Ok(0);
    }
    let held = multilinear::gpu::reserve_room(bytes).map(|room| (room, bytes));
    let got = held.as_ref().map_or(0, |(_, b)| *b);
    *LEVELS_PAD.lock().unwrap_or_else(|e| e.into_inner()) = held;
    // Under the levels' split (`LAMBDA_VM_TWO_CARD_LEVELS`) the levels prove
    // on the second card too: the same pad there, promised in the second
    // role so it is that card's ledger's (and goes back to it when dropped).
    // A pad the second ledger refuses is not held there; the bytes returned
    // stay card 0's.
    if multilinear::gpu::two_card_levels_on() && multilinear::gpu::two_card_split_ready() {
        let second = multilinear::gpu::in_second_role(|| multilinear::gpu::reserve_room(bytes))
            .map(|room| (room, bytes));
        *SECOND_LEVELS_PAD.lock().unwrap_or_else(|e| e.into_inner()) = second;
    }
    Ok(got)
}

/// The levels' pad on the second card, under the levels' split, while the
/// driver holds it ([`take_levels_pad`]).
static SECOND_LEVELS_PAD: std::sync::Mutex<Option<(multilinear::gpu::DeviceRoom, u64)>> =
    std::sync::Mutex::new(None);

/// Gives the levels' pad back, on both cards.
fn release_levels_pad() {
    *LEVELS_PAD.lock().unwrap_or_else(|e| e.into_inner()) = None;
    *SECOND_LEVELS_PAD.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

/// Gives the levels' pad back when the driver returns, by any path.
struct PadRelease;

impl Drop for PadRelease {
    fn drop(&mut self) {
        release_levels_pad();
    }
}

// Indexed overrides span the base's end through the last level, including
// scoped commit threads. Legacy callers retain their original ledger path.
static LEVELS_LEDGER_EXCLUSIVE: std::sync::Mutex<()> = std::sync::Mutex::new(());
static INDEXED_MAIN_PAD_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `LAMBDA_VM_LEVELS_CARD_BUDGET_PCT=<percent>`: from the base's end to the
/// driver's return, the card ledger's budget is this share of the card's
/// memory instead of the base's (80 %, or `LAMBDA_VM_VRAM_BUDGET_MB`); the
/// base's comes back when the driver returns, by any path. The base runs
/// beside its own pools, staging and caches; after it the driver settles the
/// card (every stream drained, the pool trimmed), and the levels' one table
/// of 2^29 cells on a large block needs its GKR trees on the card at once: at
/// 80 % its argue was refused a 1.73 GiB tree with 0.86 GiB of room and built
/// on the host (13.4 s). At 85 % the card's real peak through every argue is
/// read beside the ledger (`card at the argue`, phase B's card windows).
/// Unset or empty: [`LEVELS_CARD_BUDGET_DEFAULT_PCT`]. A whole number from 50
/// to 95 overrides it (80 gives the levels the base's default share);
/// anything else is refused. A prover's choice, never the proof's: a refused
/// promise has a host path.
pub const CARD_BUDGET_ENV: &str = "LAMBDA_VM_LEVELS_CARD_BUDGET_PCT";

/// The levels' share of the card when [`CARD_BUDGET_ENV`] says nothing.
pub const LEVELS_CARD_BUDGET_DEFAULT_PCT: u64 = 85;

/// What [`CARD_BUDGET_ENV`] says: the percent ([`LEVELS_CARD_BUDGET_DEFAULT_PCT`]
/// when unset or empty).
pub fn parse_card_budget(value: Option<&str>) -> Result<Option<u64>, String> {
    match value.map(str::trim) {
        None | Some("") => Ok(Some(LEVELS_CARD_BUDGET_DEFAULT_PCT)),
        Some(v) => match v.parse::<u64>() {
            Ok(pct) if (50..=95).contains(&pct) => Ok(Some(pct)),
            _ => Err(format!(
                "{CARD_BUDGET_ENV} must be a whole percent from 50 to 95, got `{v}`"
            )),
        },
    }
}

/// The levels' share of the card: [`CARD_BUDGET_ENV`], or its default; `None`
/// (the base's budget kept) when the knob says nothing and the process set
/// its whole card budget itself (`LAMBDA_VM_VRAM_BUDGET_MB`, a test's
/// throttle).
fn card_budget_pct() -> Result<Option<u64>, String> {
    static PCT: std::sync::OnceLock<Result<Option<u64>, String>> = std::sync::OnceLock::new();
    PCT.get_or_init(|| {
        let word = std::env::var(CARD_BUDGET_ENV).ok();
        let silent = word.as_deref().is_none_or(|w| w.trim().is_empty());
        if silent && std::env::var_os("LAMBDA_VM_VRAM_BUDGET_MB").is_some() {
            return Ok(None);
        }
        parse_card_budget(word.as_deref())
    })
    .clone()
}

/// The base's budget while the levels' own is in force ([`CARD_BUDGET_ENV`]).
static BASE_BUDGET: std::sync::Mutex<Option<u64>> = std::sync::Mutex::new(None);

/// Under the levels' split (`LAMBDA_VM_TWO_CARD_LEVELS`): the second card's
/// budget before the levels' was put in force there too.
static SECOND_BASE_BUDGET: std::sync::Mutex<Option<u64>> = std::sync::Mutex::new(None);

/// Puts the levels' budget in force ([`CARD_BUDGET_ENV`], 85 % by default) on
/// a card of `total` bytes: the budget now (unchanged without a card, or when
/// the process set its own card budget and the knob says nothing).
fn take_levels_budget(total: Option<u64>) -> Result<u64, String> {
    let (Some(pct), Some(total)) = (card_budget_pct()?, total) else {
        return Ok(multilinear::gpu::reserve_budget());
    };
    // The levels' split (`LAMBDA_VM_TWO_CARD_LEVELS`) argues and opens on the
    // second card as well: the same share there (the cards are alike), its own
    // budget back at the return; two backends on one card (forced, one card)
    // get half each, as at the second backend's start. Asked only with the
    // levels' knob on; ready makes the second backend if the prove's set-up
    // has not yet.
    let split = multilinear::gpu::two_card_levels_on() && multilinear::gpu::two_card_split_ready();
    let bytes = match split && multilinear::gpu::second_shares_card_0() {
        true => total / 100 * pct / 2,
        false => total / 100 * pct,
    };
    let base = multilinear::gpu::set_reserve_budget(bytes);
    let mut held = BASE_BUDGET.lock().unwrap_or_else(|e| e.into_inner());
    if held.is_none() {
        *held = Some(base);
    }
    if split && let Some(second) = multilinear::gpu::set_second_reserve_budget(bytes) {
        let mut held2 = SECOND_BASE_BUDGET.lock().unwrap_or_else(|e| e.into_inner());
        if held2.is_none() {
            *held2 = Some(second);
        }
        eprintln!(
            "LEVELS CARD budget on the second card: {:.2} GiB (LAMBDA_VM_TWO_CARD_LEVELS), its {:.2} GiB \
             back at the driver's return",
            bytes as f64 / (1u64 << 30) as f64,
            held2.unwrap_or(second) as f64 / (1u64 << 30) as f64
        );
    }
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    eprintln!(
        "LEVELS CARD budget: {:.2} GiB ({pct} % of {:.2}) for the levels, the base's {:.2} GiB back at \
         the driver's return",
        gib(bytes),
        gib(total),
        gib(held.unwrap_or(base))
    );
    Ok(bytes)
}

/// Puts the base's budget back, if the levels' was in force.
fn release_levels_budget() {
    if let Some(base) = BASE_BUDGET.lock().unwrap_or_else(|e| e.into_inner()).take() {
        multilinear::gpu::set_reserve_budget(base);
    }
    if let Some(second) = SECOND_BASE_BUDGET
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
    {
        multilinear::gpu::set_second_reserve_budget(second);
    }
}

/// Puts the base's budget back when the driver returns, by any path.
struct BudgetRelease;

impl Drop for BudgetRelease {
    fn drop(&mut self) {
        release_levels_budget();
    }
}

#[derive(Default)]
struct IndexedLevelsMemory {
    pads: Vec<multilinear::gpu::DeviceRoom>,
    budgets: Vec<multilinear::gpu::CardBudget>,
}

impl IndexedLevelsMemory {
    fn activate(&mut self, leaf: Option<usize>) -> Result<(), String> {
        use multilinear::gpu;

        let pct = card_budget_pct()?;
        let pad = card_pad_bytes()?;
        let cards = gpu::indexed_cards()?.expect("explicit card list");
        let mut physical = std::collections::BTreeSet::new();
        for card in cards {
            let available =
                leaf.and_then(|leaf| gpu::in_indexed_card(card, || range_leaf_card(leaf, card)));
            if let (Some(pct), Some((ordinal, total))) = (pct, gpu::card_memory(card))
                && (leaf.is_none() || available.is_some())
            {
                let usable = available.unwrap_or(total).min(total);
                let bytes = usable / 100 * pct;
                if let Some(budget) = gpu::override_card_budget(
                    card,
                    bytes,
                    physical.insert(ordinal).then_some(bytes),
                ) {
                    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
                    if card == 0 {
                        eprintln!(
                            "LEVELS CARD budget: {:.2} GiB ({pct} % of {:.2}) for the levels, the base's {:.2} GiB back at the driver's return",
                            gib(bytes),
                            gib(usable),
                            gib(budget.previous),
                        );
                    } else {
                        eprintln!(
                            "LEVELS CARD budget on card {card}: {:.2} GiB, {:.2} GiB back at the driver's return",
                            gib(bytes),
                            gib(budget.previous),
                        );
                    }
                    self.budgets.push(budget);
                }
            }
            if pad != 0 {
                let room = if card == 0 {
                    gpu::reserve_room(pad)
                } else {
                    gpu::in_indexed_card(card, || gpu::reserve_room(pad))
                };
                if let Some(room) = room {
                    if card == 0 {
                        INDEXED_MAIN_PAD_BYTES.store(pad, std::sync::atomic::Ordering::Relaxed);
                    }
                    self.pads.push(room);
                }
            }
        }
        Ok(())
    }
}

impl Drop for IndexedLevelsMemory {
    fn drop(&mut self) {
        self.pads.clear();
        INDEXED_MAIN_PAD_BYTES.store(0, std::sync::atomic::Ordering::Relaxed);
        while let Some(budget) = self.budgets.pop() {
            drop(budget);
        }
    }
}

fn activate_levels_memory(
    memory: &mut Option<IndexedLevelsMemory>,
    total: Option<u64>,
) -> Result<(), String> {
    if let Some(memory) = memory {
        memory.activate(None)
    } else {
        take_levels_budget(total)?;
        take_levels_pad()?;
        Ok(())
    }
}

/// Settle and measure the card after the range's base openings have released
/// their stores. The scoped budget can promise a share of the memory available
/// to this prover, including promises it already holds.
fn range_leaf_card(leaf: usize, card: usize) -> Option<u64> {
    use multilinear::gpu;

    let (_, _, free, total) = gpu::settle_card()?;
    let reserved = gpu::ledger_reserved();
    let gib = |b| b as f64 / (1u64 << 30) as f64;
    eprintln!(
        "RANGE LEAF {leaf} card {card} entry: free {:.2} GiB · used {:.2} GiB · total {:.2} GiB · ledger {:.2} GiB promised",
        gib(free),
        gib(total.saturating_sub(free)),
        gib(total),
        gib(reserved),
    );
    Some(free.saturating_add(reserved).min(total))
}

/// Keep the local driver's levels budget and pad through the leaf's build and
/// proof. Range TCP uses one indexed card per process. The reference may also
/// use the legacy driver.
pub(super) fn with_range_leaf_memory<T>(
    leaf: usize,
    clock: Clock,
    prove: impl FnOnce() -> Result<T, String>,
) -> Result<(T, f64), String> {
    clock.mark("leaf-card-request");
    let exclusive = LEVELS_LEDGER_EXCLUSIVE
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let result;
    let release;
    if multilinear::gpu::has_indexed_cards() {
        let mut memory = IndexedLevelsMemory::default();
        memory.activate(Some(leaf))?;
        clock.mark("leaf-card-acquired");
        result = prove();
        release = std::time::Instant::now();
        drop(memory);
    } else {
        let (pad, budget) = (PadRelease, BudgetRelease);
        activate_levels_memory(&mut None, range_leaf_card(leaf, 0))?;
        clock.mark("leaf-card-acquired");
        result = prove();
        release = std::time::Instant::now();
        drop(budget);
        drop(pad);
    }
    drop(exclusive);
    result.map(|value| (value, release.elapsed().as_secs_f64()))
}

/// Drop level 1's filled program on the thread that hands the execution's
/// memory back beside the prove. Set `LAMBDA_VM_LEVELS_FREE_BESIDE=0` to drop
/// it on the driver's thread before proving. The prove never reads it.
/// Read once a process, with surrounding spaces ignored.
pub const FREE_BESIDE_ENV: &str = "LAMBDA_VM_LEVELS_FREE_BESIDE";

/// A test's [`free_beside`], process wide (0 the knob, 1 off, 2 on).
static FREE_BESIDE_FOR_TEST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Tests only: [`free_beside`] forced for the process (`None` restores the
/// knob).
#[doc(hidden)]
pub fn set_free_beside_for_test(on: Option<bool>) {
    let v = match on {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    FREE_BESIDE_FOR_TEST.store(v, std::sync::atomic::Ordering::Relaxed);
}

/// Whether [`FREE_BESIDE_ENV`] is on (or a test's override).
pub fn free_beside() -> bool {
    match FREE_BESIDE_FOR_TEST.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !super::wlfm_knobs::knob_word_off(super::wlfm_knobs::env_word(FREE_BESIDE_ENV).as_deref())
    })
}

/// Drop level 2's filled program on a scoped thread beside the prove.
pub const FREE_L2_BESIDE_ENV: &str = "LAMBDA_VM_LEVELS_FREE_L2_BESIDE";

fn free_l2_beside() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        super::wlfm_knobs::knob_word_on(super::wlfm_knobs::env_word(FREE_L2_BESIDE_ENV).as_deref())
    })
}

/// What [`take_program`] took out of a program: dropped wherever it goes.
pub(crate) struct TakenProgram {
    _instrs: Vec<super::instr::Instr>,
    _columns: Vec<Vec<crate::tables::types::FE>>,
}

/// A filled level's program let go: its instructions and instruction
/// columns (their counts kept in `sizes`). The prove reads the build and the
/// filled traces, never the program; the heights stay.
fn release_program(p: &mut LfmProgram, sizes: &mut Vec<(usize, usize)>) {
    drop(take_program(p, sizes));
}

/// Tests only: [`release_program`].
#[cfg(test)]
pub(crate) fn release_program_for_test(p: &mut LfmProgram, sizes: &mut Vec<(usize, usize)>) {
    release_program(p, sizes);
}

impl TakenProgram {
    /// Tests only: the instructions taken.
    #[cfg(test)]
    pub(crate) fn instrs_len(&self) -> usize {
        self._instrs.len()
    }
}

/// [`release_program`]'s taking without the freeing: the program left as
/// [`release_program`] leaves it, what it held handed back.
pub(crate) fn take_program(p: &mut LfmProgram, sizes: &mut Vec<(usize, usize)>) -> TakenProgram {
    sizes.push((p.instrs.len(), p.groups.b3l.real_rows));
    let instrs = std::mem::take(&mut p.instrs);
    let mut columns = Vec::with_capacity(15);
    let g = &mut p.groups;
    for group in [
        &mut g.const_,
        &mut g.balu,
        &mut g.xalu,
        &mut g.select,
        &mut g.bitdec,
        &mut g.hash,
        &mut g.keccak,
        &mut g.blake3,
        &mut g.lanes,
        &mut g.hint,
        &mut g.public,
        &mut g.b3l,
        &mut g.mux,
        &mut g.cap,
        &mut g.cap_read,
    ] {
        columns.push(std::mem::take(&mut group.data));
    }
    TakenProgram {
        _instrs: instrs,
        _columns: columns,
    }
}

/// The card at a point of the driver, after every stream's pending frees
/// landed and the memory pool handed back what it holds unused
/// (`math_cuda::device::drain_and_trim`): the pool's bytes in use and its
/// peak since the last reading, and the device's free and total bytes. A
/// pool holds freed blocks, and a block freed on one stream is not free to
/// another until that stream reaches the free: without this, a level's first
/// group commit can find the card full of what the stacks' commits or the
/// base let go. `None` without a card.
#[derive(Clone, Copy, Debug, Default)]
pub struct CardReading {
    pub pool_used: u64,
    pub pool_peak: u64,
    pub free: u64,
    pub total: u64,
}

/// [`CardReading`] now, the card drained and trimmed first, its pool's peak
/// started again.
pub(crate) fn card_settle(at: &str) -> Option<CardReading> {
    card_settle_on(at, true)
}

/// A card reading inside the levels: trimmed as today, or under
/// [`super::wlfm_knobs::levels_untrimmed`] untrimmed ([`card_settle_on`]).
fn card_settle_levels(at: &str) -> Option<CardReading> {
    let trim = !super::wlfm_knobs::levels_untrimmed();
    multilinear::gpu::settle_peer_cards(trim);
    card_settle_on(at, trim)
}

/// Card readings this process took without a trim ([`card_settle_on`]).
static UNTRIMMED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// [`UNTRIMMED`] so far.
pub fn untrimmed_readings() -> u64 {
    UNTRIMMED.load(std::sync::atomic::Ordering::Relaxed)
}

/// [`card_settle`], trimming the pool only when `trim`: untrimmed, the pool
/// keeps the pages it holds for the next allocations.
fn card_settle_on(at: &str, trim: bool) -> Option<CardReading> {
    if !trim {
        UNTRIMMED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let reading = if trim {
        multilinear::gpu::settle_card()
    } else {
        multilinear::gpu::settle_card_untrimmed()
    };
    // Both commit paths share one drain and ledger reading per backend.
    if stacks_by_card_acts() || commits_by_card_acts() {
        second_card_settle(at, trim);
    }
    let (pool_used, pool_peak, free, total) = reading?;
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    // Said as it happens, so a run that fails later still shows it.
    eprintln!(
        "LEVELS CARD {at}: pool {:.2} GiB (peak before {:.2}) · free {:.2} of {:.2} GiB · ledger \
         {:.2} of {:.2} GiB promised",
        gib(pool_used),
        gib(pool_peak),
        gib(free),
        gib(total),
        gib(multilinear::gpu::ledger_reserved()),
        gib(multilinear::gpu::reserve_budget())
    );
    Some(CardReading {
        pool_used,
        pool_peak,
        free,
        total,
    })
}

/// [`card_settle_on`] on the second card, in its role: drained (trimmed when
/// `trim`) and read, under a distinct marker for ledger readers.
fn second_card_settle(at: &str, trim: bool) {
    multilinear::gpu::in_second_role(|| {
        let reading = if trim {
            multilinear::gpu::settle_card()
        } else {
            multilinear::gpu::settle_card_untrimmed()
        };
        if let Some((pool_used, pool_peak, free, total)) = reading {
            let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
            eprintln!(
                "LEVELS SECOND CARD {at}: pool {:.2} GiB (peak before {:.2}) · free {:.2} of {:.2} \
                 GiB · ledger {:.2} of {:.2} GiB promised",
                gib(pool_used),
                gib(pool_peak),
                gib(free),
                gib(total),
                gib(multilinear::gpu::ledger_reserved()),
                gib(multilinear::gpu::reserve_budget())
            );
        }
    });
}

/// `LAMBDA_VM_LEVELS_SETTLE_LATE=1`: at the base's end the driver reads the
/// card after draining it but WITHOUT trimming its pool, and commits level 1's
/// stacks at once on the pages the pool still holds; the trim comes at the
/// next reading, once level 1 is committed. Today's reading trims the base's
/// pool first (≈ 0.08–0.14 s on a real block, in level 1's tail). Every
/// allocation is the pool's and retries after a trim when it fails
/// (`math_cuda::device::alloc_or_trim`); the levels' budget reads only the
/// card's total. Off by default (and for any word but `1`). The order of the
/// work changes, never its bytes. Read once a process.
pub const SETTLE_LATE_ENV: &str = "LAMBDA_VM_LEVELS_SETTLE_LATE";

thread_local! {
    /// A test's [`settle_late`] on this thread.
    static SETTLE_LATE_FOR_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Tests only: [`settle_late`] forced on this thread (`None` restores the
/// knob).
#[doc(hidden)]
pub fn set_settle_late_for_test(on: Option<bool>) {
    SETTLE_LATE_FOR_TEST.with(|c| c.set(on));
}

/// [`SETTLE_LATE_ENV`]'s word: on only for `1`.
pub fn settle_late_word(word: Option<&str>) -> bool {
    super::wlfm_knobs::knob_word_on(word)
}

/// Whether [`SETTLE_LATE_ENV`] is on (or this thread's test override).
pub fn settle_late() -> bool {
    if let Some(on) = SETTLE_LATE_FOR_TEST.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| settle_late_word(super::wlfm_knobs::env_word(SETTLE_LATE_ENV).as_deref()))
}

/// The card read at the base's end, before level 1's stacks are committed:
/// trimmed as today, or under [`settle_late`] untrimmed. Its seconds and
/// whether it trimmed, for the times.
fn settle_base_end(late: bool) -> (Option<CardReading>, f64, bool) {
    let t = std::time::Instant::now();
    multilinear::gpu::settle_peer_cards(!late);
    let reading = card_settle_on("base end", !late);
    (reading, t.elapsed().as_secs_f64(), !late)
}

#[cfg(all(test, feature = "cuda"))]
#[test]
#[ignore = "card: legacy split ready, run once per tail setting"]
fn legacy_levels_preserve_primary_budget_and_settle_counts() {
    use math_cuda::device;
    use multilinear::gpu;

    assert!(!gpu::has_indexed_cards());
    assert!(gpu::two_card_levels_on() && gpu::two_card_split_ready());
    assert_eq!(card_budget_pct(), Ok(Some(85)));
    let original = || {
        (
            gpu::reserve_budget(),
            gpu::in_second_role(gpu::reserve_budget),
        )
    };
    let base_budgets = original();
    // e2bb5f79f used the base-end reading from the primary for both
    // budgets, regardless of the secondary's actual total VRAM.
    let second_total =
        gpu::in_second_role(|| device::backend().unwrap().device_mem_info().unwrap().1);
    let primary_total = if second_total == 24 << 30 {
        48 << 30
    } else {
        24 << 30
    };
    {
        let _restore = BudgetRelease;
        let _pad = PadRelease;
        activate_levels_memory(&mut None, Some(primary_total)).unwrap();
        let bytes = 85 * (primary_total / 100);
        let expected = if gpu::second_shares_card_0() {
            bytes / 2
        } else {
            bytes
        };
        assert_eq!(original(), (expected, expected));
    }
    assert_eq!(original(), base_budgets);

    let untrimmed = super::wlfm_knobs::levels_untrimmed();
    let drains_per_settle = if stacks_by_card() { 2 } else { 1 };
    let drains = device::trims();
    let readings = untrimmed_readings();
    let (reading, _, trimmed) = settle_base_end(untrimmed);
    assert!(reading.is_some());
    assert_eq!(trimmed, !untrimmed);
    assert_eq!(device::trims() - drains, drains_per_settle);
    assert!(card_settle_levels("level 1 committed").is_some());
    assert_eq!(device::trims() - drains, 2 * drains_per_settle);
    assert!(card_settle_levels("level 1 proved").is_some());
    assert_eq!(device::trims() - drains, 3 * drains_per_settle);
    assert_eq!(
        untrimmed_readings() - readings,
        if untrimmed { 3 } else { 0 }
    );
}

/// This process's resident set, in bytes (Linux; `None` elsewhere).
pub(crate) fn resident_now() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    status
        .lines()
        .find_map(|l| l.strip_prefix("VmRSS:"))
        .and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<u64>().ok())
        .map(|kib| kib << 10)
}

/// ★ The round form every level's chains take: the base's own
/// (`Some(shrink)` when the plan's block chains run the WHIR round form,
/// `None` under today's), so one format runs end to end. A function of the
/// plan, which a verifier derives from its own format: never read from a
/// proof.
pub fn level_rounds(plan: &WhirBlockPlan) -> Option<u8> {
    let (_, n_stack) = plan.group_stack(0);
    match plan.chain_shape(n_stack).form {
        multilinear::whir_chain::RoundForm::Fri => None,
        multilinear::whir_chain::RoundForm::Whir(w) => u8::try_from(w.shrink()).ok(),
    }
}

/// One level built from its program at [`LEVEL_RATE`], its chains under
/// `rounds` ([`level_rounds`]), its prepared stacks committed on the host
/// when `on_host`: level `at.1` of a chain stopping at `at.0`, under every
/// level's levers, or `last`'s when it is the last ([`prepare_as_level_bound`]).
/// On the host (a verifier's derivation) its columns are built as
/// [`super::wlfm::ColumnBuild::VERIFIER`] says, whatever the process's
/// scheduling words; on the card as the process's words say. The same
/// columns either way.
pub(crate) fn build_level(
    program: LfmProgram,
    family: WlfmFamily,
    rounds: Option<u8>,
    on_host: bool,
    at: (LevelStop, usize),
    last: LastLevel,
) -> Result<Level, String> {
    build_level_bound(program, family, rounds, on_host, at, last, None)
}

/// [`build_level`], level 1 digested and bound to `bound` when it names a
/// statement ([`prepare_as_level_bound`]).
pub(crate) fn build_level_bound(
    program: LfmProgram,
    family: WlfmFamily,
    rounds: Option<u8>,
    on_host: bool,
    at: (LevelStop, usize),
    last: LastLevel,
    bound: Option<[u8; 32]>,
) -> Result<Level, String> {
    let hasher = program.hasher(<BlockFamily as ProofFamily>::SOCKET);
    let (place, columns) = if on_host {
        (StackPlace::Host, super::wlfm::ColumnBuild::VERIFIER)
    } else {
        (StackPlace::Card, super::wlfm::ColumnBuild::process())
    };
    let build = prepare_as_level_bound(at.0, at.1, last, family, bound, |rate, levers| {
        super::wlfm::prepare_wlfm_built(&program, hasher, rate, levers, rounds, columns)
    })?
    .commit(place)?;
    Ok(Level { program, build })
}

/// [`build_level_bound`] from a bound level's program rows alone
/// ([`super::wlfm::prepare_wlfm_shape`]): the same artifacts without their
/// columns, and the same identity, which holds no column. Refused for a level
/// that is not bound.
pub(crate) fn build_level_shape(
    rows: &super::wlfm::ProgramRows,
    family: WlfmFamily,
    rounds: Option<u8>,
    at: (LevelStop, usize),
    last: LastLevel,
    bound: Option<[u8; 32]>,
) -> Result<WlfmBuild, String> {
    let hasher = rows.hasher(<BlockFamily as ProofFamily>::SOCKET);
    prepare_as_level_bound(at.0, at.1, last, family, bound, |rate, levers| {
        super::wlfm::prepare_wlfm_shape(rows, hasher, rate, levers, rounds)
    })?
    .commit(StackPlace::Host)
}

/// A level's prebuild by its program, bound to `bound` when it names a
/// statement ([`prepare_as_level_bound`]): the range cluster's leaves.
pub(super) fn prepare_level_program(
    program: &LfmProgram,
    family: WlfmFamily,
    rounds: Option<u8>,
    at: (LevelStop, usize),
    last: LastLevel,
    bound: Option<[u8; 32]>,
) -> Result<WlfmPrebuild, String> {
    let hasher = program.hasher(<BlockFamily as ProofFamily>::SOCKET);
    prepare_as_level_bound(at.0, at.1, last, family, bound, |rate, levers| {
        prepare_wlfm_rounds(program, hasher, rate, levers, rounds)
    })
}

/// Level `k + 1`'s view of level `k`: its artifacts and the top's word count.
/// The most pieces a streamed execution lands (one bit a piece).
pub(super) const MAX_STREAM_PIECES: usize = 64;

/// Level 2 beside level 1's prove ([`stream_next`]): its program and prebuild
/// from `prepared` (joined here), and its execution streamed over the pieces
/// `pieces` hands on ([`stream_level_over_pieces_parts`]); `None` for the execution
/// when its arena has more pieces than a streamed execution lands (level 2
/// then executes after level 1's prove, as without the knob).
///
/// With `early` ([`commit_next_early`]), the prebuild is handed on there the
/// moment it is joined, before the execution streams, for the driver to
/// commit as soon as level 1's prove returns; it comes back here only if the
/// driver has stopped taking it. Its fill runs its parts at once under
/// `fill_parts` ([`fill_parts`]).
fn stream_next_level(
    prepared: std::thread::ScopedJoinHandle<'_, Result<PreparedNext, String>>,
    pieces: mpsc::Receiver<(usize, Vec<LfmWord>)>,
    t0: std::time::Instant,
    opts: StreamOpts,
    early: Option<mpsc::SyncSender<WlfmPrebuild>>,
) -> Result<StreamedNext, String> {
    let (program, pre, marks) = prepared
        .join()
        .map_err(|_| "level 2's preparation panicked".to_string())??;
    let pre = match early {
        Some(tx) => tx.send(pre).err().map(|mpsc::SendError(pre)| pre),
        None => Some(pre),
    };
    if marks.len() > MAX_STREAM_PIECES {
        return Ok((program, pre, None));
    }
    let hasher = program.hasher(<BlockFamily as ProofFamily>::SOCKET);
    let streamed = stream_level_over_pieces_parts(&program, &marks, hasher, pieces, t0, opts)?;
    Ok((program, pre, Some(streamed)))
}

/// Pieces emitted by a child proof and consumed by the parent's executor.
#[derive(Default)]
pub(super) struct LevelPieces {
    front_sent: AtomicBool,
    failure: Mutex<Option<String>>,
}

impl LevelPieces {
    pub(super) fn send(
        &self,
        child: &WlfmChild,
        public: &[(u32, LfmWord)],
        tx: &mpsc::Sender<(usize, Vec<LfmWord>)>,
        opened: stark::multilinear_block::GroupOpened<
            '_,
            crate::tables::types::GoldilocksField,
            crate::tables::types::GoldilocksExtension,
        >,
    ) {
        let send = || -> Result<(), String> {
            if !self.front_sent.swap(true, Ordering::Relaxed) {
                let front = super::wlfm_leg::wlfm_leg_front(
                    child,
                    public,
                    opened.roots,
                    opened.commit_ood,
                )?;
                let _ = tx.send((0, front));
            }
            let argue = opened.argue.ok_or("a streamed level argues batched")?;
            let words = super::wlfm_leg::wlfm_leg_group(
                child,
                opened.group,
                argue,
                opened.opening,
                opened.prepared,
            )?;
            let _ = tx.send((opened.group + 1, words));
            Ok(())
        };
        if let Err(error) = send() {
            self.failure
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get_or_insert(error);
        }
    }

    pub(super) fn finish(self, parent_index: usize) -> Result<(), String> {
        match self.failure.into_inner().unwrap_or_else(|e| e.into_inner()) {
            Some(error) => Err(format!("level {parent_index}'s streamed arena: {error}")),
            None => Ok(()),
        }
    }
}

/// [`stream_next_level`] with level 2's preparation beside its execution
/// ([`next_beside`]): the program is made here, then the prebuild on a thread
/// of its own while this one streams the execution ([`prepare_and_stream`]).
/// The same program, prebuild and execution. Level `index` is prepared under
/// the levers it proves at ([`prepare_as_level_bound`]), as [`prepare_next`] does.
#[allow(clippy::too_many_arguments)]
pub(super) fn stream_next_level_beside(
    child: WlfmChild,
    family: WlfmFamily,
    stop: LevelStop,
    index: usize,
    last: LastLevel,
    pieces: mpsc::Receiver<(usize, Vec<LfmWord>)>,
    t0: std::time::Instant,
    opts: StreamOpts,
    early: Option<mpsc::SyncSender<WlfmPrebuild>>,
    greedy_lean_tail: bool,
) -> Result<StreamedNext, String> {
    let (program, marks) = next_program(&child, greedy_lean_tail)?;
    let rounds = child.artifacts.rounds;
    // A digested child's statement binds the next level's identity too.
    let bound = child.artifacts.bound;
    let prepare = || {
        prepare_as_level_bound(stop, index, last, family, bound, |rate, levers| {
            prepare_level_as(&program, rate, levers, rounds)
        })
    };
    let (pre, streamed) = prepare_and_stream(&program, &marks, prepare, pieces, t0, opts, early)?;
    Ok((program, pre, streamed))
}

/// [`prepare_and_stream`]'s level: its prebuild (`None` when handed on) and
/// its execution streamed and filled (`None` when it does not stream).
type PreparedBeside = (
    Option<WlfmPrebuild>,
    Option<(super::proof::LfmFilled, NextStream)>,
);

/// `program`'s prebuild (`prepare`) on a scoped thread of its own,
/// handed on to `early` the moment it exists (it comes back only if `early`
/// has stopped taking it), beside its execution streamed over `pieces` on
/// this thread ([`stream_level_over_pieces_parts`]; none when its arena has
/// more pieces than a streamed execution lands). A failed or panicking
/// preparation is refused after the execution has ended; its sender is
/// dropped as it ends, so a receiver on `early` never waits for it.
pub(super) fn prepare_and_stream(
    program: &LfmProgram,
    marks: &[u32],
    prepare: impl FnOnce() -> Result<WlfmPrebuild, String> + Send,
    pieces: mpsc::Receiver<(usize, Vec<LfmWord>)>,
    t0: std::time::Instant,
    opts: StreamOpts,
    early: Option<mpsc::SyncSender<WlfmPrebuild>>,
) -> Result<PreparedBeside, String> {
    let hasher = program.hasher(<BlockFamily as ProofFamily>::SOCKET);
    std::thread::scope(|inner| {
        let prepare = inner.spawn(move || -> Result<(Option<WlfmPrebuild>, f64), String> {
            let pre = prepare()?;
            let at = t0.elapsed().as_secs_f64();
            let pre = match early {
                Some(tx) => tx.send(pre).err().map(|mpsc::SendError(pre)| pre),
                None => Some(pre),
            };
            Ok((pre, at))
        });
        let streamed = (marks.len() <= MAX_STREAM_PIECES)
            .then(|| stream_level_over_pieces_parts(program, marks, hasher, pieces, t0, opts));
        let (pre, at) = prepare
            .join()
            .map_err(|_| "level 2's preparation panicked".to_string())??;
        let streamed = streamed.transpose()?.map(|(filled, mut times)| {
            times.prebuilt = Some(at);
            (filled, times)
        });
        Ok((pre, streamed))
    })
}

/// `program`'s execution over one arena cut at `marks` (each piece's end:
/// the front is piece 0, a child's group `g` is piece `g + 1`), each piece
/// landed as `pieces` hands it on, in any order, and filled once the last has
/// landed: [`super::wlfm::execute_and_fill_unmerged`]'s traces over the
/// pieces joined. The channel closing before every piece came refuses.
#[cfg(test)]
pub(super) fn stream_level_over_pieces(
    program: &LfmProgram,
    marks: &[u32],
    hasher: super::HasherKind,
    pieces: mpsc::Receiver<(usize, Vec<LfmWord>)>,
    t0: std::time::Instant,
) -> Result<(super::proof::LfmFilled, NextStream), String> {
    stream_level_over_pieces_parts(program, marks, hasher, pieces, t0, StreamOpts::default())
}

/// [`stream_level_over_pieces`] with its fill's parts at once and its waves
/// in program order as `opts` says ([`fill_parts`], [`waves_in_order`]).
fn stream_level_over_pieces_parts(
    program: &LfmProgram,
    marks: &[u32],
    hasher: super::HasherKind,
    pieces: mpsc::Receiver<(usize, Vec<LfmWord>)>,
    t0: std::time::Instant,
    opts: StreamOpts,
) -> Result<(super::proof::LfmFilled, NextStream), String> {
    let arena_pieces = arena_pieces_from_marks(marks)?;
    stream_level_over_arenas(
        program,
        arena_pieces,
        hasher,
        pieces.into_iter().map(Ok),
        t0,
        opts,
        |_| {},
    )
}

pub(super) fn arena_pieces_from_marks(
    marks: &[u32],
) -> Result<Vec<super::executor::ArenaPiece>, String> {
    let mut start = 0u32;
    marks
        .iter()
        .enumerate()
        .map(|(group, &end)| {
            let len = end
                .checked_sub(start)
                .ok_or("the arena's marks go backwards")?;
            let piece = super::executor::ArenaPiece {
                arena: 0,
                start,
                len,
                group,
            };
            start = end;
            Ok(piece)
        })
        .collect()
}

/// A level streamed over its arena's pieces as they arrive, executed as
/// `opts` says, then filled; `landed_piece(i)` is told as piece `i` lands.
pub(super) fn stream_level_over_arenas(
    program: &LfmProgram,
    arena_pieces: Vec<super::executor::ArenaPiece>,
    hasher: super::HasherKind,
    pieces: impl IntoIterator<Item = Result<(usize, Vec<LfmWord>), String>>,
    t0: std::time::Instant,
    opts: StreamOpts,
    mut landed_piece: impl FnMut(usize),
) -> Result<(super::proof::LfmFilled, NextStream), String> {
    use super::executor::StreamedExecution;

    let now = || t0.elapsed().as_secs_f64();
    let from = now();
    if arena_pieces.is_empty() || arena_pieces.len() > MAX_STREAM_PIECES {
        return Err(format!("{} pieces do not stream", arena_pieces.len()));
    }
    let npieces = arena_pieces.len();
    let held: Vec<std::cell::OnceCell<Vec<LfmWord>>> =
        (0..npieces).map(|_| std::cell::OnceCell::new()).collect();
    let mut times = NextStream {
        pieces: npieces,
        from,
        ..NextStream::default()
    };
    let execution = {
        let mut ex = StreamedExecution::new_pieced_in_order(
            program,
            arena_pieces,
            &hasher,
            false,
            bucket_waves(),
            setup_fast(),
            opts.in_order,
        )
        .map_err(|e| format!("the streamed execution: {e:?}"))?;
        times.setup = now();
        let mut landed = 0usize;
        for piece in pieces {
            let (i, words) = piece?;
            let slot = held.get(i).ok_or("a piece the arena does not have")?;
            slot.set(words)
                .map_err(|_| "a piece landed twice".to_string())?;
            let words = slot.get().ok_or("the piece")?;
            ex.land_piece(i, words)
                .map_err(|e| format!("piece {i}: {e:?}"))?;
            landed_piece(i);
            landed += 1;
            if landed == 1 {
                times.first = now();
            }
            times.last = now();
            if landed == npieces {
                break;
            }
        }
        if landed != npieces {
            return Err(format!("the pieces stopped at {landed} of {npieces}"));
        }
        ex.finish().map_err(|e| format!("the execution: {e:?}"))?
    };
    times.executed = now();
    let t = std::time::Instant::now();
    let filled = super::proof::lfm_fill_executed_parts(
        program,
        execution,
        hasher,
        times.executed - from,
        &Vec::new(),
        super::wlfm::chip_records(),
        None,
        opts.fill_parts,
    );
    times.fill = t.elapsed().as_secs_f64();
    Ok((filled, times))
}

pub fn child_of(plan: &WhirBlockPlan, level: &Level) -> WlfmChild {
    child_of_build(plan, &level.build, 1)
}

fn child_of_build(plan: &WhirBlockPlan, build: &WlfmBuild, index: usize) -> WlfmChild {
    let carried = if build.artifacts.prep == WlfmPrep::Digested {
        (index - 1) * super::wlfm_leg::DIGEST_PUBLIC_WORDS
    } else {
        0
    };
    WlfmChild {
        // The shape, never the columns: a digested level's would be a copy of
        // every instruction value, and its parent reads none.
        artifacts: build.artifacts.without_columns(),
        num_public_words: plan.top_layout().total() + carried,
        cap_mux: plan.cap_mux(),
    }
}

/// Every level of `plan`'s chain under the default stop, the last level
/// under the process's last-level format: the tests' derivation (the
/// verifier derives through [`derive_levels_last`] under its named format).
/// `on_host = false` commits the prepared stacks on the card. `plan` must be
/// one leaf over every group.
#[cfg(test)]
pub(crate) fn derive_levels(
    plan: &WhirBlockPlan,
    family: WlfmFamily,
    on_host: bool,
) -> Result<Vec<Level>, String> {
    derive_levels_to(plan, family, LevelStop::DEFAULT, on_host)
}

/// [`derive_levels`] under the chain stop `stop`, the last level under the
/// process's last-level format ([`super::last_level::last_level`]); test
/// only.
#[cfg(test)]
pub(crate) fn derive_levels_to(
    plan: &WhirBlockPlan,
    family: WlfmFamily,
    stop: LevelStop,
    on_host: bool,
) -> Result<Vec<Level>, String> {
    let last = super::last_level::last_level(family)?;
    derive_levels_last(plan, family, stop, last, on_host)
}

/// ★ Every level of `plan`'s chain, its programs emitted and built, the last
/// level under the NAMED format `last`: ONE derivation for the prover
/// (`on_host = false`: prepared commits on the card) and the verifier
/// (`on_host = true`). It reads no knob. `plan` must be one leaf over every
/// group.
pub fn derive_levels_last(
    plan: &WhirBlockPlan,
    family: WlfmFamily,
    stop: LevelStop,
    last: LastLevel,
    on_host: bool,
) -> Result<Vec<Level>, String> {
    check_family(plan, family)?;
    let more = |levels: &[Level]| -> Result<bool, String> {
        let groups = levels.last().expect("a level").build.artifacts.sizes.len();
        match stop {
            LevelStop::Levels(0) => Err("a chain has at least one level".into()),
            LevelStop::Levels(n) => Ok(levels.len() < n.min(MAX_LEVELS)),
            LevelStop::Groups(g) if groups <= g => Ok(false),
            LevelStop::Groups(_) if levels.len() == MAX_LEVELS => Err(format!(
                "{MAX_LEVELS} levels and the last still has {groups} groups"
            )),
            LevelStop::Groups(_) => Ok(true),
            LevelStop::Wrap { .. } => Err("a wrap needs evaluated binding".into()),
        }
    };
    if let LevelStop::Levels(0) = stop {
        return Err("a chain has at least one level".into());
    }
    let rounds = level_rounds(plan);
    let mut lap = Lap::start();
    let program = plan.closed_block_program()?;
    stamp_program(1, &mut lap);
    let level = build_level(program, family, rounds, on_host, (stop, 1), last)?;
    stamp_build(1, &level.build, &mut lap);
    let mut levels = vec![level];
    while more(&levels)? {
        let child = child_of(plan, levels.last().expect("a level"));
        let rounds = child.artifacts.rounds;
        let index = levels.len() + 1;
        let program = levels_leg_program(&child)?.with_greedy_lean_tail(plan.greedy_lean_tail);
        stamp_program(index, &mut lap);
        let level = build_level(program, family, rounds, on_host, (stop, index), last)?;
        stamp_build(index, &level.build, &mut lap);
        levels.push(level);
    }
    Ok(levels)
}

/// Tests only: [`derive_levels_last`] under `binding`: under
/// [`Level1Binding::Evaluated`] (two levels, BLAKE3, [`check_binding`]) level
/// 1 digested and bound to the plan's id, level 2 over its shape; under the
/// prepared binding [`derive_levels_last`] itself. ⛔ Not an entry: it hands
/// out a digested chain's level 2 (the levels' leg program) with nothing that
/// compares its digest words, so it exists in tests alone. The verifier
/// derives its own and frees level 1 before level 2
/// ([`verify_levels_digested`]).
#[cfg(test)]
pub(crate) fn derive_levels_bound(
    plan: &WhirBlockPlan,
    family: WlfmFamily,
    stop: LevelStop,
    last: LastLevel,
    on_host: bool,
    binding: Level1Binding,
) -> Result<Vec<Level>, String> {
    if binding == Level1Binding::Prepared {
        return derive_levels_last(plan, family, stop, last, on_host);
    }
    check_family(plan, family)?;
    check_binding(binding, family, stop)?;
    let level1 = build_level_bound(
        plan.closed_block_program()?,
        family,
        level_rounds(plan),
        on_host,
        (stop, 1),
        last,
        bound_of(binding, plan),
    )?;
    let mut levels = vec![level1];
    while level_more(stop, levels.len(), &levels.last().expect("a level").build) {
        let child = child_of_build(plan, &levels.last().expect("a level").build, levels.len());
        levels.push(build_level_bound(
            levels_leg_program(&child)?,
            family,
            child.artifacts.rounds,
            on_host,
            (stop, levels.len() + 1),
            last,
            child.artifacts.bound,
        )?);
    }
    Ok(levels)
}

/// Level `index`'s program, just finished, stamped by part: its emission (the
/// lap's seconds less the rest), its compile and its admission check
/// ([`verify_stamps::take_finish`]).
fn stamp_program(index: usize, lap: &mut Lap) {
    let total = lap.take();
    let [compile, validate] = verify_stamps::take_finish().unwrap_or_default();
    verify_stamps::stamp_part(
        &format!("level {index} emit"),
        (total - compile - validate).max(0.0),
    );
    verify_stamps::stamp_part(&format!("level {index} compile"), compile);
    verify_stamps::stamp(&format!("level {index} validate"), validate);
}

/// Level `index`'s build, just made, stamped by part: its host part's tables,
/// columns and stacks (or, evaluated, identity), the rest of the host part,
/// and its commit with the identity over its roots
/// ([`super::wlfm::WlfmBuild::prepare_split`]). The parts are the build's own
/// split, read once it returns, so the memory read after the whole build is
/// on its last part alone.
fn stamp_build(index: usize, build: &WlfmBuild, lap: &mut Lap) {
    lap.take();
    let (prepare, commit) = build.secs();
    let [tables, columns, third] = build.prepare_split();
    let third_name = match build.artifacts.prep {
        WlfmPrep::Stacked => "stacks",
        WlfmPrep::Evaluated | WlfmPrep::Digested | WlfmPrep::EvaluatedBound => "identity",
    };
    verify_stamps::stamp_part(&format!("level {index} tables"), tables);
    verify_stamps::stamp_part(&format!("level {index} columns"), columns);
    verify_stamps::stamp_part(&format!("level {index} {third_name}"), third);
    verify_stamps::stamp_part(
        &format!("level {index} prepare rest"),
        (prepare - tables - columns - third).max(0.0),
    );
    verify_stamps::stamp(&format!("level {index} commit"), commit);
}

/// One level's seconds, by part, as its prover measured them.
#[derive(Clone, Copy, Debug, Default)]
pub struct LevelSecs {
    pub arena: f64,
    pub prove: f64,
}

/// ★ Proves every level over `base`: level 1 over the base proof's witness,
/// each next level over the previous level's proof. Returns every level's
/// proof, the last first-class (the one a verifier checks).
pub fn prove_levels<L: crate::block_whir::LocalPart>(
    plan: &WhirBlockPlan,
    levels: &[Level],
    base: &BlockWhirProof<L>,
) -> Result<(Vec<WlfmProof>, Vec<LevelSecs>), String> {
    let mut proofs: Vec<WlfmProof> = Vec::with_capacity(levels.len());
    let mut secs = Vec::with_capacity(levels.len());
    for (k, level) in levels.iter().enumerate() {
        let t = std::time::Instant::now();
        let arenas = if k == 0 {
            block_leaf_arena(plan, base, 0)?
        } else {
            let child = child_of_build(plan, &levels[k - 1].build, k);
            vec![wlfm_leg_arena(&child, &proofs[k - 1])?]
        };
        let arena = t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        let filled = super::wlfm::execute_and_fill_unmerged(
            &level.program,
            &arenas,
            level.build.artifacts.hasher,
        )?;
        let proof =
            prove_wlfm_traces_as(&level.build, filled, prefix_check(), WlfmProving::Streamed)
                .map_err(|e| format!("level {}: {e}", k + 1))?;
        secs.push(LevelSecs {
            arena,
            prove: t.elapsed().as_secs_f64(),
        });
        proofs.push(proof);
    }
    Ok((proofs, secs))
}

/// ★ The block's public verifier over its last level, at the pinned format:
/// [`verify_block_levels_at`] with every named choice at its pinned value —
/// [`BlockFormat::pinned_with`](crate::block_whir::BlockFormat::pinned_with)
/// `Indexed`'s blowup, leaf order, round-0 trees, leaf scale, leaf query, GKR
/// packing, memory format and page runs; the BLAKE3 base's FRI round form;
/// the packed cap check — the default chain stop and the family's pinned
/// last level ([`LastLevel::pinned`]: every lever on under BLAKE3, every
/// lever off under Poseidon1).
pub fn verify_block_levels(
    elf: &[u8],
    statement: crate::block_whir::BlockStatement<'_>,
    family: WlfmFamily,
    last: &WlfmProof,
) -> Result<(), String> {
    let format = pin_family(
        crate::block_whir::BlockFormat::pinned_with(GroupFold::Indexed),
        family,
        crate::block_whir::B3Rounds::Fri,
    )?;
    verify_block_levels_pinned(
        elf,
        &format,
        statement,
        family,
        LevelStop::DEFAULT,
        LastLevel::pinned(family),
        CapMux::Packed,
        last,
    )
}

/// ★ [`verify_block_levels`] over the last level's FILE
/// ([`super::last_level::last_level_file`]): the file is read for the
/// family's pinned last level ([`LastLevel::pinned`]), so a file of another
/// version or made in another last-level format is refused by name before
/// anything is decoded ([`super::last_level::read_last_level_file`]), and the
/// proof it holds is verified in full by [`verify_block_levels`].
pub fn verify_block_levels_file(
    elf: &[u8],
    statement: crate::block_whir::BlockStatement<'_>,
    family: WlfmFamily,
    file: &[u8],
) -> Result<(), String> {
    let last = super::last_level::read_last_level_file(file, LastLevel::pinned(family))?;
    verify_block_levels(elf, statement, family, &last)
}

const DEFAULT_BLOCK_FAMILY: WlfmFamily = WlfmFamily::B3;
/// The last-level format of the CLI's BLAKE3 block proof.
pub const DEFAULT_BLOCK_LAST: LastLevel = LastLevel::pinned(DEFAULT_BLOCK_FAMILY);

/// The default block's last-level format, with only the measurement
/// knobs allowed to vary. The legacy knobs are still checked separately.
fn block_last_level_format() -> Result<LastLevel, String> {
    let selected = super::last_level::last_level(DEFAULT_BLOCK_FAMILY)?;
    let last = LastLevel {
        rate: selected.rate,
        shrink: selected.shrink,
        ..DEFAULT_BLOCK_LAST
    };
    check_last_level_family(last, DEFAULT_BLOCK_FAMILY)?;
    Ok(last)
}

/// The format the CLI's BLAKE3 prover and verifier both name.
pub(crate) fn blake3_block_format() -> Result<crate::block_whir::BlockFormat, String> {
    use crate::block_whir::{B3Rounds, BlockFormat};
    use crate::tables::fused_memory::MemoryFormat;

    let format = BlockFormat {
        zf: blake3_levels_zf(ZfFormat::DEFAULT),
        memory: MemoryFormat::Words,
        ..BlockFormat::pinned_with(GroupFold::Indexed)
    };
    pin_family(format, DEFAULT_BLOCK_FAMILY, B3Rounds::WHIR3)
}

/// The format words the default block reads nowhere, so refuses in its
/// environment as the tree pipeline refuses its own: every `LAMBDA_VM_ZF_*`
/// word ([`crate::zf_format::ENV_KNOBS`]), the block format's words of the
/// harness (`LAMBDA_VM_WHIR_GROUP`, the format's `BLOCK_WHIR_*` words), the
/// leaves' scale and query words, and the BLAKE3 base's group size, round
/// form and GKR ladder. Each selects another format for
/// `BlockFormat::production`; the default entries name
/// [`blake3_block_format`] instead, so a word set here would otherwise be
/// ignored without a word. The words the default path does read are refused
/// off their pinned values instead ([`check_process_format`]).
pub fn default_block_refused_words() -> Vec<&'static str> {
    crate::zf_format::ENV_KNOBS
        .iter()
        .copied()
        .chain([
            "LAMBDA_VM_WHIR_GROUP",
            "BLOCK_WHIR_ARGUE",
            "BLOCK_WHIR_ARGUE_CAP",
            "BLOCK_WHIR_ARGUE_PACK",
            "BLOCK_WHIR_KECCAK_RND",
            "BLOCK_WHIR_MEMW_A",
            "BLOCK_WHIR_ECDAS",
            "BLOCK_WHIR_REGISTERS",
            "BLOCK_WHIR_MEMORY",
            "BLOCK_WHIR_PAGE_RUN",
            super::whir_block::LEAF_DOUBLE_FROM_ENV,
            super::whir_block::LEAF_QUERY_ENV,
            crate::block_whir::B3_BASE_GROUP_ENV,
            crate::block_whir::B3_BASE_ROUNDS_ENV,
            crate::block_whir::B3_BASE_GKR_ENV,
        ])
        .collect()
}

/// The refusal of the first of [`default_block_refused_words`] that `set`
/// says is set, or `None`.
pub fn refused_default_block_word(set: impl Fn(&str) -> bool) -> Option<String> {
    default_block_refused_words()
        .into_iter()
        .find(|word| set(word))
        .map(|word| {
            format!(
                "{word} is set: the default block pins its format and reads no such word; \
                 unset it, or prove and verify with --pipeline tree"
            )
        })
}

/// Refuses a process whose environment sets one of
/// [`default_block_refused_words`]; both default entries call it first.
pub fn check_default_block_words() -> Result<(), String> {
    match refused_default_block_word(|word| std::env::var_os(word).is_some()) {
        Some(refusal) => Err(refusal),
        None => Ok(()),
    }
}

/// Verify the default BLAKE3 block's last-level file against the trusted ELF
/// and the claimed statement, level 1 bound as the default block binds it
/// ([`DEFAULT_BLOCK_BINDING`]).
pub fn verify_blake3_block_levels_file(
    elf: &[u8],
    statement: crate::block_whir::BlockStatement<'_>,
    file: &[u8],
) -> Result<(), String> {
    verify_blake3_block_levels_file_as(elf, statement, file, DEFAULT_BLOCK_BINDING)
}

/// [`verify_blake3_block_levels_file`] with level 1 bound per `binding`, a
/// verifier constant: the prepared binding reads a version-1 file, the
/// evaluation binding a version-4 file and its points
/// ([`super::last_level::read_last_level_file_with_points`]); each refuses
/// the other's file by name before anything is derived.
pub fn verify_blake3_block_levels_file_as(
    elf: &[u8],
    statement: crate::block_whir::BlockStatement<'_>,
    file: &[u8],
    binding: Level1Binding,
) -> Result<(), String> {
    check_default_block_words()?;
    let last_format = block_last_level_format()?;
    let mut lap = Lap::start();
    match binding {
        Level1Binding::Prepared => {
            let last = super::last_level::read_last_level_file(file, last_format)?;
            lap.stamp("decode last level");
            verify_block_levels_pinned(
                elf,
                &blake3_block_format()?,
                statement,
                DEFAULT_BLOCK_FAMILY,
                LevelStop::DEFAULT,
                last_format,
                CapMux::Packed,
                &last,
            )
        }
        Level1Binding::Evaluated => {
            let (last, points) =
                super::last_level::read_last_level_file_with_points(file, last_format)?;
            lap.stamp("decode last level");
            verify_block_levels_pinned_digested(
                elf,
                &blake3_block_format()?,
                statement,
                DEFAULT_BLOCK_FAMILY,
                LevelStop::DEFAULT,
                last_format,
                CapMux::Packed,
                &last,
                &points,
            )
        }
    }
}

/// Verify a version-5 file under the profile named by its header.
pub fn verify_blake3_block_compression(
    elf: &[u8],
    statement: crate::block_whir::BlockStatement<'_>,
    file: &[u8],
    compression: ProofCompression,
) -> Result<(), String> {
    use super::last_level::{
        LAST_FILE_VERSION_COMPRESSION, compression_file_parts, take_group_point_sets,
    };

    check_default_block_words()?;
    check_process_format(DEFAULT_BLOCK_FAMILY, DEFAULT_BLOCK_LAST)?;
    let mut lap = Lap::start();
    let body = compression_file_parts(file, compression, LAST_FILE_VERSION_COMPRESSION)?;
    let (sets, body) = take_group_point_sets(body, 1, MAX_LEVELS - 1)?;
    lap.stamp("decode group points");
    let points: Vec<_> = sets.iter().map(Vec::as_slice).collect();
    let format = blake3_block_format()?;
    let last = compression.last();
    check_last_level_family(last, DEFAULT_BLOCK_FAMILY)?;
    refuse_a_panic(|| {
        let plan = verifier_level_plan(
            elf,
            &format,
            statement,
            DEFAULT_BLOCK_FAMILY,
            CapMux::Packed,
        )?;
        stamp_plan(lap.take());
        let verdict = verify_levels_with_points(
            &plan,
            DEFAULT_BLOCK_FAMILY,
            compression.stop(),
            last,
            LastProof::Tight(body),
            &points,
            true,
        );
        lap.take();
        drop(plan);
        lap.stamp("free plan");
        verdict
    })
}

/// The default block's last-level file for `run`, as `prove-block` writes it:
/// in the default block's binding's version ([`DEFAULT_BLOCK_BINDING`],
/// [`block_last_level_file`]).
pub fn blake3_block_last_level_file(run: &LevelsRun) -> Result<Vec<u8>, String> {
    block_last_level_file(run, DEFAULT_BLOCK_BINDING)
}

/// `run`'s last level's file in the default block's last-level format and
/// encoding, for a verifier of `binding`: version 1 under the prepared
/// binding, version 4 with level 1's points under the evaluation binding
/// (refused when the run carries none).
pub fn block_last_level_file(run: &LevelsRun, binding: Level1Binding) -> Result<Vec<u8>, String> {
    use super::last_level::{LAST_WIRE_DEFAULT, last_level_file, last_level_file_with_points};
    let last = run.proofs.last().ok_or("Block proof has no last level")?;
    let artifacts = &run
        .levels
        .last()
        .ok_or("Block proof has no last level")?
        .build
        .artifacts;
    let last_format = LastLevel {
        rate: artifacts.rate,
        shrink: artifacts.shrink,
        ..DEFAULT_BLOCK_LAST
    };
    match (binding, run.level1_points.as_deref()) {
        (Level1Binding::Prepared, None) => last_level_file(last, last_format, LAST_WIRE_DEFAULT),
        (Level1Binding::Evaluated, Some(points)) => {
            last_level_file_with_points(last, points, last_format, LAST_WIRE_DEFAULT)
        }
        (binding, points) => Err(format!(
            "a file for level 1 bound {binding:?} from a run with {} level-1 points",
            points.map_or_else(|| "no".to_string(), |p| p.len().to_string())
        )),
    }
}

/// ★ The block's public verifier over its last level, at the pinned format
/// with the caller's NAMED choices (as the block tree's
/// `whir_block::verify_block_tree_at` takes them), plus the BLAKE3 base's
/// round form, the cap check, the chain stop and the last level's own format
/// (`last_level`, [`super::last_level`]). Every one is the verifier's
/// constant: the proof carries none of them, the format's tag is in the
/// statement, and a caller cannot hand in a format, proof options or a plan.
/// Then level 1's plan is derived here ([`verify_block_levels_pinned`]): its
/// prepared roots committed on the host, the base's options under the
/// format's own WHIR format, the leaves' share form `p · (1/q)` — never
/// `LFM_WHIR_SHARE_INVERSE` — and the named cap check — never
/// `LAMBDA_VM_LFM_CAP_MUX`, named before the derivation emits a program. The
/// format knobs the derivation still reads (the BLAKE3 base's cap and final
/// polynomial, the `LFM_HASH` split) are refused off their pinned values
/// ([`check_process_format`]).
#[allow(clippy::too_many_arguments)]
pub fn verify_block_levels_at(
    elf: &[u8],
    statement: crate::block_whir::BlockStatement<'_>,
    family: WlfmFamily,
    stop: LevelStop,
    last_level: LastLevel,
    last: &WlfmProof,
    group: GroupFold,
    blowup: crate::zf_format::WhirBlowup,
    leaves: multilinear::whir_chain::LeafOrder,
    trees: multilinear::whir_chain::Round0Trees,
    leaf_scale: super::whir_block::LeafScale,
    leaf_query: super::whir_chain::LeafQuery,
    pack: multilinear::whir_chain::GkrPack,
    memory: crate::tables::fused_memory::MemoryFormat,
    page_run_log2: u8,
    rounds: crate::block_whir::B3Rounds,
    cap_mux: CapMux,
) -> Result<(), String> {
    let presets = super::whir_block::verifier_presets_at(
        group,
        blowup,
        leaves,
        trees,
        leaf_scale,
        leaf_query,
        pack,
        memory,
        page_run_log2,
    )?;
    let format = pin_family(presets.format, family, rounds)?;
    verify_block_levels_pinned(
        elf, &format, statement, family, stop, last_level, cap_mux, last,
    )
}

/// A pinned block format moved onto `family`'s base: unchanged for
/// [`WlfmFamily::P1`] (whose chains take no round form), and for
/// [`WlfmFamily::B3`] the 7-round BLAKE3 base with its own constants — its
/// group size ([`crate::block_whir::B3_BASE_GROUP_POLYS`]), its GKR ladder
/// ([`crate::block_whir::B3_BASE_GKR_DEFAULT`]), KECCAK_RND's form (its byte
/// lookups argued per group, [`crate::block_whir::B3_BASE_KECCAK_RND`]) and
/// the round form `rounds` — never their environment knobs. The leaf order and round-0 trees are
/// re-checked against the new base.
pub fn pin_family(
    mut format: crate::block_whir::BlockFormat,
    family: WlfmFamily,
    rounds: crate::block_whir::B3Rounds,
) -> Result<crate::block_whir::BlockFormat, String> {
    match family {
        WlfmFamily::P1 => {
            if rounds != crate::block_whir::B3Rounds::Fri {
                return Err(format!(
                    "the round form {rounds:?} is the BLAKE3 base's alone"
                ));
            }
        }
        WlfmFamily::B3 => {
            if let crate::block_whir::B3Rounds::Whir { shrink, .. } = rounds
                && !(1..=3).contains(&shrink)
            {
                return Err(format!("the round form's shrink is 1 to 3, not {shrink}"));
            }
            format.zf.base = BaseFormat::B3_WHIR;
            format.group_polys = crate::block_whir::B3_BASE_GROUP_POLYS;
            format.b3_rounds = rounds;
            format.argue = format
                .argue
                .with_ladder(crate::block_whir::B3_BASE_GKR_DEFAULT);
            format.keccak_rnd = crate::block_whir::B3_BASE_KECCAK_RND;
        }
    }
    format.zf.check_leaves()?;
    format.zf.check_trees()?;
    check_base(&format.zf.base, family)?;
    Ok(format)
}

/// The levels verifier's plan under `format`: level 1's plan with its
/// prepared roots committed on the host (`None`), the base's options under
/// `format.zf` (never the process's), the share form `p · (1/q)` and the cap
/// check `cap_mux`, named before any program is emitted. Neither the share
/// form nor the cap check is read from the environment; the knobs that
/// remain are refused by [`check_process_format`] in the public entries.
pub(crate) fn verifier_level_plan(
    elf: &[u8],
    format: &crate::block_whir::BlockFormat,
    statement: crate::block_whir::BlockStatement<'_>,
    family: WlfmFamily,
    cap_mux: CapMux,
) -> Result<WhirBlockPlan, String> {
    #[cfg(test)]
    if DERIVATION_PANICS_FOR_TEST.with(std::cell::Cell::get) {
        panic!("a test's derivation panic");
    }
    let options = super::proof::block_base_options_under(&format.zf);
    verifier_level_plan_with(elf, &options, format, statement, family, cap_mux)
}

/// Tests only: a BLAKE3 verifier's level plan under the fixture's proof
/// options and the process's cap check ([`verifier_level_plan_with`]).
#[cfg(test)]
pub(crate) fn verifier_level_plan_for_test(
    elf: &[u8],
    proof_options: &crate::ProofOptions,
    format: &crate::block_whir::BlockFormat,
    statement: crate::block_whir::BlockStatement<'_>,
) -> Result<WhirBlockPlan, String> {
    verifier_level_plan_with(
        elf,
        proof_options,
        format,
        statement,
        WlfmFamily::B3,
        super::merkle_cap::cap_mux(),
    )
}

/// [`verifier_level_plan`] under the caller's proof options: the fixture
/// options a test proves its base under. The plan is derived without
/// measuring each group's chip rows: one leaf over every group bounds no
/// chip, so nothing on the verifier's path reads them, and the programs are
/// the measured plan's (`a_lean_level_plan_emits_the_measured_plans_program`).
fn verifier_level_plan_with(
    elf: &[u8],
    proof_options: &crate::ProofOptions,
    format: &crate::block_whir::BlockFormat,
    statement: crate::block_whir::BlockStatement<'_>,
    family: WlfmFamily,
    cap_mux: CapMux,
) -> Result<WhirBlockPlan, String> {
    level_plan_with(
        elf,
        proof_options,
        format,
        statement,
        family,
        None,
        true,
        Some(cap_mux),
        false,
    )
}

/// The verifier body under a pinned `format`: [`verifier_level_plan`], then
/// [`verify_levels_to`] with the last level under the named `last_level`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_block_levels_pinned(
    elf: &[u8],
    format: &crate::block_whir::BlockFormat,
    statement: crate::block_whir::BlockStatement<'_>,
    family: WlfmFamily,
    stop: LevelStop,
    last_level: LastLevel,
    cap_mux: CapMux,
    last: &WlfmProof,
) -> Result<(), String> {
    let mut lap = Lap::start();
    check_process_format(family, last_level)?;
    check_last_level_family(last_level, family)?;
    lap.stamp("format check");
    // The derivation runs on the claimed statement before any proof byte is
    // checked: a statement that makes an emitter panic is refused, not a
    // crash of the verifier.
    refuse_a_panic(|| {
        let plan = verifier_level_plan(elf, format, statement, family, cap_mux)?;
        stamp_plan(lap.take());
        let verdict = verify_levels_to(&plan, family, stop, last_level, last);
        lap.take();
        drop(plan);
        lap.stamp("free plan");
        verdict
    })
}

/// `derive`'s verdict, or a refusal naming its panic: what the public
/// verifier answers for a statement on which a part of its derivation (a
/// frame check, an emitter, a column build) panics.
pub(super) fn refuse_a_panic(derive: impl FnOnce() -> Result<(), String>) -> Result<(), String> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(derive)) {
        Ok(verdict) => verdict,
        Err(panic) => {
            let why = panic
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| panic.downcast_ref::<&str>().copied())
                .unwrap_or("no message");
            Err(format!(
                "the verifier's derivation panicked on this statement ({why}): refused"
            ))
        }
    }
}

#[cfg(test)]
thread_local! {
    /// Tests only: the fold pass's worker count on this thread, when an
    /// instrument sets it ([`level1_in_pieces`]).
    pub(crate) static FOLD_WORKERS_FOR_TEST: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
thread_local! {
    /// Tests only: on this thread, the verifier's plan panics at its start,
    /// as an emitter would on a hostile statement ([`refuse_a_panic`]'s
    /// test).
    pub(crate) static DERIVATION_PANICS_FOR_TEST: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// [`verify_block_levels_pinned`] with level 1 bound by evaluation: the same
/// refusals and the same plan, then [`verify_levels_digested`] over the
/// file's `points`.
#[allow(clippy::too_many_arguments)]
fn verify_block_levels_pinned_digested(
    elf: &[u8],
    format: &crate::block_whir::BlockFormat,
    statement: crate::block_whir::BlockStatement<'_>,
    family: WlfmFamily,
    stop: LevelStop,
    last_level: LastLevel,
    cap_mux: CapMux,
    last: &WlfmProof,
    points: &[Vec<crate::tables::types::FEE>],
) -> Result<(), String> {
    let mut lap = Lap::start();
    check_process_format(family, last_level)?;
    check_last_level_family(last_level, family)?;
    check_binding(Level1Binding::Evaluated, family, stop)?;
    lap.stamp("format check");
    // As the prepared binding's body: a statement that makes the derivation
    // panic is refused, not a crash of the verifier.
    refuse_a_panic(|| {
        let plan = verifier_level_plan(elf, format, statement, family, cap_mux)?;
        stamp_plan(lap.take());
        let verdict = verify_levels_digested(&plan, family, stop, last_level, last, points);
        lap.take();
        drop(plan);
        lap.stamp("free plan");
        verdict
    })
}

/// The verifier's level plan, just derived in `secs`, stamped by part
/// ([`super::whir_block::take_plan_split`]): its frame, its local lookups'
/// plan, the base's fixed columns committed, its groups' costs, its local
/// receivers' check, its chip-row probes, and the rest (the partition).
fn stamp_plan(secs: f64) {
    let split = super::whir_block::take_plan_split().unwrap_or_default();
    // The parts are the plan's own split, read once it returns: the memory
    // is read after the whole plan, on its last part. (A verifier's plan
    // measures no chip rows, so the split's sixth part is in the rest.)
    for (name, part) in [
        "plan frame",
        "plan local lookups",
        "plan base fixed columns",
        "plan group costs",
        "plan local receivers",
    ]
    .iter()
    .zip(split)
    {
        verify_stamps::stamp_part(name, part);
    }
    verify_stamps::stamp(
        "plan rest",
        (secs - split[..5].iter().sum::<f64>()).max(0.0),
    );
}

/// One binary, one format: the public entries refuse a process whose knobs
/// would select another honest configuration than the pinned one —
/// under the BLAKE3 base its cap height and final polynomial
/// (`LAMBDA_VM_B3_BASE_CAP`, `LAMBDA_VM_B3_BASE_FINAL`, which the base's
/// chains and its statement tag read) and its local lookups
/// (`LAMBDA_VM_B3_BASE_LOCAL` off, which the prover's format reads; a word
/// asking for them is refused under Poseidon1, whose format aborts on it),
/// and under either base the `LFM_HASH` split (`LAMBDA_VM_LFM_HASH_SPLIT`,
/// which every level program's compiler reads). Under BLAKE3 a lean program
/// has no hash row for the split to cut, but that is pinned at one format
/// only, so the split is refused there too rather than argued inert.
///
/// The last level's own format (`LAMBDA_VM_LAST_LEVEL_EVALUATED`,
/// `LAMBDA_VM_LAST_LEVEL_FIRST_FOLD`, `LAMBDA_VM_LAST_LEVEL_FINAL`,
/// [`super::last_level`]) must be the verifier's named one (`last_level`;
/// the family's pinned one, [`LastLevel::pinned`], at
/// [`verify_block_levels`]): a process whose knobs resolve to another is
/// refused ([`check_last_level_knobs`]).
///
/// Each knob's word is parsed first, from the environment, by the knob's own
/// refusing parser: a malformed word, under either family, is an `Err` here,
/// never the abort or panic of the process-wide reader. Only then are the
/// process-wide cells read — the values the derivation will use — and only
/// the family's own: a Poseidon1 verification reads no BLAKE3 cell.
pub(crate) fn check_process_format(
    family: WlfmFamily,
    last_level: LastLevel,
) -> Result<(), String> {
    check_last_level_knobs(super::last_level::last_level(family)?, last_level)?;
    let cap = knob_word(
        crate::block_whir::B3_BASE_CAP_ENV,
        crate::block_whir::b3_base_cap_setting,
    )?;
    let final_poly = knob_word(
        crate::block_whir::B3_BASE_FINAL_ENV,
        crate::block_whir::b3_base_final_setting,
    )?;
    // Parsed for its refusal alone: the comparison below reads the cell.
    knob_word(super::chunking::HASH_SPLIT_ENV, hash_split_word)?;
    let local = knob_word(
        crate::block_whir::B3_BASE_LOCAL_ENV,
        crate::block_whir::b3_base_local_setting,
    )?;
    // The words above are parsed first, so a malformed one is an `Err` and
    // the cells below never abort; the hash split is then compared on the
    // cell the compiler reads (`chunking::hash_split_enabled`) under either
    // family, not on the word.
    let (cap, final_poly, hash_split, local) = match family {
        WlfmFamily::B3 => (
            crate::block_whir::b3_base_cap(),
            crate::block_whir::b3_base_final(),
            super::chunking::hash_split_enabled(),
            crate::block_whir::b3_base_local(),
        ),
        WlfmFamily::P1 => (
            cap,
            final_poly,
            super::chunking::hash_split_enabled(),
            local,
        ),
    };
    check_format_knobs(family, cap, final_poly, hash_split, local)
}

/// A knob's word in this process, through its own refusing parser: unset is
/// the parser's `None`, and a word that is not Unicode is refused by name.
fn knob_word<T>(name: &str, parse: fn(Option<&str>) -> Result<T, String>) -> Result<T, String> {
    match std::env::var(name) {
        Ok(word) => parse(Some(&word)),
        Err(std::env::VarError::NotPresent) => parse(None),
        Err(std::env::VarError::NotUnicode(word)) => Err(format!("{name}={word:?}: not a word")),
    }
}

/// `LAMBDA_VM_LFM_HASH_SPLIT`'s word as `chunking::hash_split_setting` reads
/// it, refused rather than panicked on when it is not `0` or `1`.
fn hash_split_word(raw: Option<&str>) -> Result<bool, String> {
    match raw.map(str::trim) {
        None | Some("") => Ok(super::chunking::HASH_SPLIT_DEFAULT),
        Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => Err(format!(
            "{} must be 0 or 1, got {other:?}",
            super::chunking::HASH_SPLIT_ENV
        )),
    }
}

/// [`check_process_format`] at the family's pinned last level (the one
/// [`verify_block_levels`] names), for the tests that run it in a process of
/// their own.
#[cfg(test)]
pub(crate) fn check_process_format_for_tests(family: WlfmFamily) -> Result<(), String> {
    check_process_format(family, LastLevel::pinned(family))
}

/// One binary, one format, for the last level: the process's last-level
/// knobs (`process`, [`super::last_level::last_level`]) must name the
/// verifier's own `named` format. The derivation takes `named`, never the
/// process's; a process that would prove another last level is refused.
pub(crate) fn check_last_level_knobs(process: LastLevel, named: LastLevel) -> Result<(), String> {
    if process != named {
        return Err(format!(
            "the process asks for the last level {process:?}: the levels verifier checks \
             {named:?}"
        ));
    }
    Ok(())
}

/// [`check_process_format`] on given values; `local` is the local-lookups
/// knob's word (`None` unset).
pub(crate) fn check_format_knobs(
    family: WlfmFamily,
    cap: u8,
    final_poly: multilinear::whir_chain::FinalPoly,
    hash_split: bool,
    local: Option<bool>,
) -> Result<(), String> {
    match family {
        WlfmFamily::B3 => {
            if local.unwrap_or(crate::block_whir::B3_BASE_LOCAL_DEFAULT)
                != crate::block_whir::B3_BASE_LOCAL_DEFAULT
            {
                return Err(format!(
                    "{} turns local lookups off: the levels verifier checks the pinned \
                     KECCAK_RND form, its byte lookups argued per group",
                    crate::block_whir::B3_BASE_LOCAL_ENV
                ));
            }
            let pinned_cap = crate::block_whir::b3_base_cap_setting(None)?;
            if cap != pinned_cap {
                return Err(format!(
                    "{} asks for a cap of height {cap}: the levels verifier checks the pinned \
                     {pinned_cap}",
                    crate::block_whir::B3_BASE_CAP_ENV
                ));
            }
            let pinned_final = crate::block_whir::b3_base_final_setting(None)?;
            if final_poly != pinned_final {
                return Err(format!(
                    "{} asks for {final_poly:?}: the levels verifier checks the pinned \
                     {pinned_final:?}",
                    crate::block_whir::B3_BASE_FINAL_ENV
                ));
            }
            if hash_split != super::chunking::HASH_SPLIT_DEFAULT {
                return Err(format!(
                    "{} asks for another LFM_HASH split: the levels verifier checks the \
                     pinned one",
                    super::chunking::HASH_SPLIT_ENV
                ));
            }
        }
        WlfmFamily::P1 => {
            if local == Some(true) {
                return Err(format!(
                    "{} asks for local lookups: they are the BLAKE3 base's alone",
                    crate::block_whir::B3_BASE_LOCAL_ENV
                ));
            }
            if hash_split != super::chunking::HASH_SPLIT_DEFAULT {
                return Err(format!(
                    "{} asks for another LFM_HASH split: the levels verifier checks the \
                     pinned one",
                    super::chunking::HASH_SPLIT_ENV
                ));
            }
        }
    }
    Ok(())
}

/// [`verify_block_levels`] under a format and proof options of the caller's:
/// the fixture formats and options the tests prove at, and the process's cap
/// check. The plan is still derived here (prepared roots on the host, the
/// inverse share form). Test-only.
#[cfg(test)]
pub(crate) fn verify_block_levels_under(
    elf: &[u8],
    proof_options: &crate::ProofOptions,
    format: &crate::block_whir::BlockFormat,
    statement: crate::block_whir::BlockStatement<'_>,
    family: WlfmFamily,
    stop: LevelStop,
    last: &WlfmProof,
) -> Result<(), String> {
    let plan = verifier_level_plan_with(
        elf,
        proof_options,
        format,
        statement,
        family,
        super::merkle_cap::cap_mux(),
    )?;
    verify_levels_to(
        &plan,
        family,
        stop,
        super::last_level::last_level(family)?,
        last,
    )
}

/// The block's verifier over its last level, against a plan the caller
/// derived: every level derived on the host from `plan` ([`derive_levels`]),
/// `last` verified against the last level's artifacts, and its words claiming
/// the block. It trusts `plan`, its prepared roots included, so it is not a
/// public entry: [`verify_block_levels`] derives the plan itself.
#[cfg(test)]
pub(crate) fn verify_levels(
    plan: &WhirBlockPlan,
    family: WlfmFamily,
    last: &WlfmProof,
) -> Result<(), String> {
    verify_levels_to(
        plan,
        family,
        LevelStop::DEFAULT,
        super::last_level::last_level(family)?,
        last,
    )
}

/// [`verify_levels`] under the chain stop `stop` and the last level's format
/// `last_level` (the verifier's constants).
pub(crate) fn verify_levels_to(
    plan: &WhirBlockPlan,
    family: WlfmFamily,
    stop: LevelStop,
    last_level: LastLevel,
    last: &WlfmProof,
) -> Result<(), String> {
    let levels = derive_levels_last(plan, family, stop, last_level, true)?;
    let top = levels.last().expect("a level");
    verify_derived_level(plan, last_level, last, &top.build.artifacts)?;
    let mut lap = Lap::start();
    drop(levels);
    lap.stamp("free levels");
    Ok(())
}

pub(super) fn verify_derived_level(
    plan: &WhirBlockPlan,
    last_level: LastLevel,
    last: &WlfmProof,
    artifacts: &WlfmArtifacts,
) -> Result<(), String> {
    let mut lap = Lap::start();
    verify_wlfm(artifacts, last, &last.public_words).map_err(|e| {
        format!(
            "the last level does not verify (this verifier checks the last level's format: \
             {last_level}; a proof made in another is refused): {e}"
        )
    })?;
    lap.stamp("last proof");
    if !top_claims(plan, &last.public_words) {
        return Err("the last level does not claim this block".to_string());
    }
    lap.stamp("claims");
    Ok(())
}

/// ★ The block's verifier over its last level with level 1 bound by
/// evaluation ([`Level1Binding::Evaluated`]), against a plan the caller
/// derived: level 1 derived on the host with its columns (and no prepared
/// stack committed), the last proof's words cut into the block's and the
/// columns digest, the digest checked against level 1's columns at the
/// file's `points` ([`super::wlfm::check_digested`]), level 1 freed, then
/// level 2 derived from level 1's shape, `last` verified against it and its
/// words claiming the block. It trusts `plan`, so it is not a public entry.
///
/// ⚠ The order of the refusals: the comparison runs first, so that level 1's
/// columns are freed before level 2 is derived. Level 1's identity holds the
/// statement's id, so a file whose statement is not the proved one is
/// refused by the comparison ("the published columns digest differs"),
/// before the last proof's check or the claim check would see it; its text
/// names both causes.
pub(crate) fn verify_levels_digested(
    plan: &WhirBlockPlan,
    family: WlfmFamily,
    stop: LevelStop,
    last_level: LastLevel,
    last: &WlfmProof,
    points: &[Vec<crate::tables::types::FEE>],
) -> Result<(), String> {
    verify_levels_with_digests(plan, family, stop, last_level, last, &[points])
}

type TablePoints = Vec<Vec<crate::tables::types::FEE>>;

/// Derive and pay every ordinary level's column digest before verifying the
/// final proof. The stopping rule is applied to derived layouts.
pub(crate) fn verify_levels_with_digests(
    plan: &WhirBlockPlan,
    family: WlfmFamily,
    stop: LevelStop,
    last_level: LastLevel,
    last: &WlfmProof,
    points: &[&[Vec<crate::tables::types::FEE>]],
) -> Result<(), String> {
    verify_levels_with_points(
        plan,
        family,
        stop,
        last_level,
        LastProof::Legacy(last),
        points,
        false,
    )
}

enum LastProof<'a> {
    Legacy(&'a WlfmProof),
    Tight(&'a [u8]),
}

fn verify_levels_with_points(
    plan: &WhirBlockPlan,
    family: WlfmFamily,
    stop: LevelStop,
    last_level: LastLevel,
    last: LastProof<'_>,
    points: &[&[Vec<crate::tables::types::FEE>]],
    grouped: bool,
) -> Result<(), String> {
    check_family(plan, family)?;
    check_binding(Level1Binding::Evaluated, family, stop)?;
    let top = plan.top_layout().total();
    let digest_words = super::wlfm_leg::DIGEST_PUBLIC_WORDS;
    if !(1..MAX_LEVELS).contains(&points.len()) {
        return Err("invalid digested level count".into());
    }
    if let LastProof::Legacy(proof) = last
        && proof.public_words.len() != top + digest_words * points.len()
    {
        return Err(format!(
            "the last level publishes {} words; with level 1 bound by evaluation it publishes the block's {top} and the columns digests' {}",
            proof.public_words.len(),
            digest_words * points.len()
        ));
    }
    let published = |proof: &WlfmProof, index: usize| {
        let from = top + digest_words * (index - 1);
        proof.public_words[from..from + digest_words]
            .iter()
            .map(|(_, w)| *w)
            .collect::<Vec<_>>()
    };
    let mut digests = Vec::with_capacity(points.len() * digest_words);
    let mut lap = Lap::start();
    let ((level1, tables, values), level1_points) =
        level1_with_points(plan, family, stop, last_level, points[0], grouped, &mut lap)?;
    #[cfg(test)]
    let skip = test_hooks::get().skip_digested_check;
    #[cfg(not(test))]
    let skip = false;
    match last {
        LastProof::Legacy(proof) if !skip => super::wlfm::compare_digested(
            &level1.artifacts,
            &tables,
            &level1_points,
            &values,
            &published(proof, 1),
        )?,
        LastProof::Tight(_) => digests.extend(super::wlfm::digest_of_values(
            &level1.artifacts,
            &tables,
            &level1_points,
            &values,
        )?),
        LastProof::Legacy(_) => {}
    }
    lap.stamp("level 1 digested check");
    let mut child = child_of_build(plan, &level1, 1);
    drop(level1);
    lap.stamp("free level 1");
    let _ = verify_stamps::take_part_ends();
    for index in 2..=MAX_LEVELS {
        let program = levels_leg_program(&child)?.with_greedy_lean_tail(plan.greedy_lean_tail);
        stamp_program(index, &mut lap);
        verify_stamps::census_program(index, &program);
        let level = build_level_bound(
            program,
            family,
            child.artifacts.rounds,
            true,
            (stop, index),
            last_level,
            child.artifacts.bound,
        )?;
        stamp_build(index, &level.build, &mut lap);
        let Level { program, build } = level;
        drop(program);
        lap.stamp(&format!("free level {index}'s program"));
        if !level_more(stop, index, &build) {
            if points.len() != index - 1 {
                return Err(format!(
                    "the chain has {} digested levels, file carries {}",
                    index - 1,
                    points.len()
                ));
            }
            let decoded;
            let last = match last {
                LastProof::Legacy(proof) => proof,
                LastProof::Tight(body) => {
                    let shape = super::wire::TightShape::of(&build.artifacts)?;
                    let (words, state) = super::whir_block::tight_public_words(plan, &digests);
                    decoded = super::wire::decode_tight(body, &shape, words, state)?;
                    &decoded
                }
            };
            verify_wlfm(&build.artifacts, last, &last.public_words).map_err(|e| {
                format!(
                    "the last level does not verify (this verifier checks the last level's format: \
                     {last_level}, level 1 bound by evaluation; a proof made in another is refused): {e}"
                )
            })?;
            lap.stamp("last proof");
            if !top_claims(plan, &last.public_words[..top]) {
                return Err("the last level does not claim this block".into());
            }
            lap.stamp("claims");
            drop(build);
            lap.stamp("free levels");
            return Ok(());
        }
        let at = points
            .get(index - 1)
            .ok_or_else(|| format!("the file carries no points for digested level {index}"))?;
        let at = points_for_tables(&build.artifacts, at, grouped)?;
        match last {
            LastProof::Legacy(proof) => {
                super::wlfm::check_digested(&build.artifacts, &at, &published(proof, index))
                    .map_err(|e| format!("level {index} digested check: {e}"))?
            }
            LastProof::Tight(_) => {
                digests.extend(super::wlfm::derive_digest_words(&build.artifacts, &at)?)
            }
        }
        lap.stamp(&format!("level {index} digested check"));
        child = child_of_build(plan, &build, index);
    }
    Err("the evaluation-bound chain did not reach its last level".into())
}

/// Level 1 derived in pieces ([`level1_in_pieces`]): its shape-only build,
/// its tables with instruction columns and each one's column values at its
/// point.
pub(crate) type Level1Pieces = (
    WlfmBuild,
    Vec<(usize, u8, usize)>,
    Vec<Vec<crate::tables::types::FEE>>,
);

/// The threads that count level 1's parts at most.
#[cfg_attr(test, allow(dead_code))]
const COUNT_WORKERS: usize = 8;
/// The threads that check and fold level 1's pieces, and the pieces that
/// may wait for one: what bounds the pieces in flight.
const PIECE_WORKERS: usize = 4;
const PIECES_WAITING: usize = 2;

/// ★ Level 1 derived in pieces, for the verifier under the evaluation
/// binding: never the whole program, never its columns.
/// 1. The count pass ([`WhirBlockPlan::count_closed_block_parts`],
///    [`super::pieces::plan_pieces`]): each part's addresses and rows, so
///    the whole program's rows by chip, its shape and its identity
///    ([`build_level_shape`], the same function of the rows the whole
///    build takes its shape from), and each piece's start.
/// 2. The file's points checked against the shape
///    ([`super::wlfm::check_digested_points`]) before anything is folded.
/// 3. The fold pass: the program emitted once more on one builder, sealed
///    after the front, each group and the tail
///    ([`WhirBlockPlan::emit_closed_block_parts`]); each piece held to its
///    predicted addresses and rows, checked and folded at the points on a
///    worker ([`super::pieces::consume`]), then the join
///    ([`super::pieces::Joiner`]) with the front finished last.
///
/// Returns level 1's shape-only build, its tables with instruction columns
/// and each one's column values at its point, in table order. Every refusal
/// is an error.
#[cfg(test)]
pub(crate) fn level1_in_pieces(
    plan: &WhirBlockPlan,
    family: WlfmFamily,
    stop: LevelStop,
    last_level: LastLevel,
    points: &[Vec<crate::tables::types::FEE>],
    lap: &mut Lap,
) -> Result<Level1Pieces, String> {
    level1_with_points(plan, family, stop, last_level, points, false, lap).map(|(pieces, _)| pieces)
}

type PointsForTables<'a> = std::borrow::Cow<'a, [Vec<crate::tables::types::FEE>]>;

fn points_for_tables<'a>(
    artifacts: &super::wlfm::WlfmArtifacts,
    points: &'a [Vec<crate::tables::types::FEE>],
    grouped: bool,
) -> Result<PointsForTables<'a>, String> {
    if grouped {
        Ok(std::borrow::Cow::Owned(super::wlfm::expand_group_points(
            artifacts, points,
        )?))
    } else {
        Ok(std::borrow::Cow::Borrowed(points))
    }
}

fn level1_with_points<'a>(
    plan: &WhirBlockPlan,
    family: WlfmFamily,
    stop: LevelStop,
    last_level: LastLevel,
    points: &'a [Vec<crate::tables::types::FEE>],
    grouped: bool,
    lap: &mut Lap,
) -> Result<(Level1Pieces, PointsForTables<'a>), String> {
    use super::pieces::{Joiner, LevelFrame, consume, plan_pieces};
    #[cfg(test)]
    let fault = test_hooks::get().pieces;
    let machine = std::thread::available_parallelism().map_or(1, |n| n.get());
    // Under tests the count pass runs on the caller's thread, which holds a
    // test's emitter faults (thread-local); the counts are the same on any
    // number of threads (`the_count_pass_is_the_same_on_any_number_of_threads`).
    #[cfg(test)]
    let count_workers = 1;
    #[cfg(not(test))]
    let count_workers = machine.min(COUNT_WORKERS);
    let counts = plan.count_closed_block_parts(count_workers)?;
    let b3_lean = plan.closed_block_builder().b3_lean();
    #[allow(unused_mut)]
    let mut pieces = plan_pieces(&counts, b3_lean)?;
    let (count_stats, tail_held) = (counts.stats, counts.tail_held);
    #[cfg(test)]
    if fault == test_hooks::PiecesFault::CountOff
        && let Some(first) = pieces.first_addrs.get_mut(2)
    {
        *first += 1;
    }
    lap.stamp("level 1 count pass");
    let widths = super::compiler::emit_rows(&[], 0, 0)
        .into_array()
        .map(|b| b.width);
    let rows = super::wlfm::ProgramRows {
        greedy_lean_tail: false,
        real: pieces.totals,
        width: widths,
        hash_chunking: super::chunking::HashChunking::for_process(
            pieces.totals[super::compiler::chip::HASH],
        ),
        hash16: pieces.hash16,
    };
    let build = build_level_shape(
        &rows,
        family,
        level_rounds(plan),
        (stop, 1),
        last_level,
        bound_of(Level1Binding::Evaluated, plan),
    )?;
    let points = points_for_tables(&build.artifacts, points, grouped)?;
    let tables = super::wlfm::check_digested_points(&build.artifacts, &points)?;
    let frame = LevelFrame::new(
        super::wlfm::table_rows(&rows, super::wlfm::wlfm_chunk_log()).0,
        &build.artifacts.counts,
        &points,
        pieces.totals,
        pieces.hash16,
        b3_lean,
    )
    .map_err(|r| r.text())?;
    verify_stamps::census(|| {
        format!(
            "level 1 pieces: {} · {} addresses · rows by chip {:?} · first addresses {:?}",
            pieces.rows.len(),
            pieces.num_addrs,
            pieces.totals,
            pieces.first_addrs
        )
    });
    lap.stamp("level 1 shape");

    // The fold pass.
    type Job = (usize, super::pieces::SealedPiece, Vec<u64>);
    type Done = (usize, Result<super::pieces::PieceOut, String>);
    let (to_workers, jobs) = std::sync::mpsc::sync_channel::<Job>(PIECES_WAITING);
    let jobs = std::sync::Arc::new(std::sync::Mutex::new(jobs));
    let (done_tx, done_rx) = std::sync::mpsc::channel::<Done>();
    let workers = machine.saturating_sub(1).clamp(1, PIECE_WORKERS);
    // A test instrument's worker count, set on this thread (never read
    // from the environment by the verifier).
    #[cfg(test)]
    let workers = FOLD_WORKERS_FOR_TEST
        .with(std::cell::Cell::get)
        .unwrap_or(workers);
    // The report below is made only while a recorder is armed
    // (`verify-block --time`): unarmed, nothing is timed.
    let armed = verify_stamps::armed();
    let mut front = None;
    let mut sent = 0usize;
    // A report only (`verify-block --time`): each piece's worker seconds,
    // waiting for it and checking it, and the emitter's seconds emitting and
    // blocked on a full queue.
    let worked = std::sync::Mutex::new(Vec::<(usize, f64, f64)>::new());
    let (mut emit_secs, mut blocked_secs) = (0.0f64, 0.0f64);
    let emitted: Result<(u64, Vec<u32>), String> = std::thread::scope(|scope| {
        for _ in 0..workers {
            let jobs = std::sync::Arc::clone(&jobs);
            let done = done_tx.clone();
            let (pieces, frame, worked) = (&pieces, &frame, &worked);
            scope.spawn(move || {
                loop {
                    let waited = armed.then(std::time::Instant::now);
                    let job = match jobs.lock() {
                        Ok(rx) => rx.recv(),
                        Err(_) => return,
                    };
                    let Ok((k, piece, declared)) = job else {
                        return;
                    };
                    let wait = waited.map_or(0.0, |t| t.elapsed().as_secs_f64());
                    let busy = armed.then(std::time::Instant::now);
                    // A panic while the piece is checked is a refusal that
                    // names the piece, as the derivation's own panics are.
                    let checked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        #[cfg(test)]
                        if fault == test_hooks::PiecesFault::PanicInPiece {
                            panic!("a test's panic while a piece is checked");
                        }
                        consume(piece, &pieces.starts[k], frame, &declared, &[])
                    }));
                    let out = match checked {
                        Ok(out) => out.map_err(|r| r.text()),
                        Err(panic) => Err(format!(
                            "the verifier's derivation panicked on this statement (piece {k}: \
                             {}): refused",
                            panic
                                .downcast_ref::<String>()
                                .map(String::as_str)
                                .or_else(|| panic.downcast_ref::<&str>().copied())
                                .unwrap_or("no message")
                        )),
                    };
                    if let Some(busy) = busy
                        && let Ok(mut w) = worked.lock()
                    {
                        w.push((k, wait, busy.elapsed().as_secs_f64()));
                    }
                    let out = out.and_then(|out| {
                        if out.rows == pieces.rows[k] {
                            Ok(out)
                        } else {
                            Err(format!(
                                "not admissible (level 1 in pieces): piece {k} has rows \
                                     {:?} and the count pass counted {:?}",
                                out.rows, pieces.rows[k]
                            ))
                        }
                    });
                    if done.send((k, out)).is_err() {
                        return;
                    }
                }
            });
        }
        drop(jobs);
        drop(done_tx);
        let mut b = plan.closed_block_builder();
        let mut k = 0usize;
        let mut part_from = armed.then(std::time::Instant::now);
        plan.emit_closed_block_parts(&mut b, |b, part| {
            let piece = b.seal();
            emit_secs += part_from.map_or(0.0, |t| t.elapsed().as_secs_f64());
            let want = pieces.first_addrs.get(k).copied();
            let end = pieces
                .first_addrs
                .get(k + 1)
                .copied()
                .unwrap_or(pieces.num_addrs);
            if want != Some(piece.first_addr) || piece.end_addr != end {
                return Err(format!(
                    "not admissible (level 1 in pieces): piece {k} holds addresses {}..{} and \
                     the count pass counted {want:?}..{end}",
                    piece.first_addr, piece.end_addr
                ));
            }
            #[allow(unused_mut)]
            let mut declared: Vec<u64> = match part {
                super::whir_block::ClosedPart::Group { outputs } => outputs
                    .iter()
                    .flat_map(|(p, q)| [p.addr().0, q.addr().0])
                    .collect(),
                _ => Vec::new(),
            };
            #[cfg(test)]
            if fault == test_hooks::PiecesFault::DeclaredLeftOut && k == 1 {
                declared.remove(0);
            }
            match part {
                super::whir_block::ClosedPart::Front => front = Some(piece),
                _ => {
                    let t = armed.then(std::time::Instant::now);
                    to_workers
                        .send((k, piece, declared))
                        .map_err(|_| "the pieces' workers stopped".to_string())?;
                    blocked_secs += t.map_or(0.0, |t| t.elapsed().as_secs_f64());
                    sent += 1;
                }
            }
            k += 1;
            part_from = armed.then(std::time::Instant::now);
            Ok(())
        })?;
        drop(to_workers);
        Ok((b.next_addr(), b.arena_schema().lens.clone()))
    });
    let (num_addrs, arena_lens) = emitted?;
    lap.stamp("level 1 pieces");
    verify_stamps::census(|| {
        let mut w = worked.lock().map(|w| w.clone()).unwrap_or_default();
        w.sort_by(|a, b| a.2.total_cmp(&b.2));
        let busy: f64 = w.iter().map(|x| x.2).sum();
        let wait: f64 = w.iter().map(|x| x.1).sum();
        let at = |q: usize| w.get(q).map_or(0.0, |x| x.2);
        format!(
            "level 1 fold pass: {workers} workers · emission {emit_secs:.3}s, blocked on a full \
             queue {blocked_secs:.3}s · workers checking {busy:.3}s, waiting {wait:.3}s · a \
             piece's check min {:.3}s median {:.3}s max {:.3}s",
            at(0),
            at(w.len() / 2),
            at(w.len().saturating_sub(1))
        )
    });
    verify_stamps::census(|| {
        let stats = &count_stats;
        let mut secs: Vec<f64> = stats.iter().map(|s| s.secs).collect();
        secs.sort_by(f64::total_cmp);
        let held = stats
            .iter()
            .map(|s| s.instrs)
            .chain([tail_held])
            .max()
            .unwrap_or(0);
        format!(
            "level 1 count pass: {count_workers} workers · {} groups counted in {:.3}s of their \
             threads (min {:.3}s median {:.3}s max {:.3}s) · the largest builder held {held} \
             instructions ({} B of instructions) and {} addresses",
            stats.len(),
            secs.iter().sum::<f64>(),
            secs.first().copied().unwrap_or(0.0),
            secs.get(secs.len() / 2).copied().unwrap_or(0.0),
            secs.last().copied().unwrap_or(0.0),
            held * std::mem::size_of::<super::instr::Instr>(),
            stats.iter().map(|s| s.addrs).max().unwrap_or(0)
        )
    });
    let mut outs: Vec<Done> = done_rx.into_iter().collect();
    if outs.len() != sent {
        return Err(format!("{} of {sent} pieces were checked", outs.len()));
    }
    outs.sort_by_key(|(k, _)| *k);
    let mut join = Joiner::new();
    for (k, out) in outs {
        #[allow(unused_mut)]
        let mut out = out?;
        #[cfg(test)]
        match fault {
            test_hooks::PiecesFault::OutsideReadDropped if k + 1 == pieces.rows.len() => {
                out.outside.pop();
            }
            test_hooks::PiecesFault::CountMoved if k == 1 => {
                if let Some((at, _)) = out.declared.values_mut().next() {
                    at.row += 1;
                }
            }
            _ => {}
        }
        join.add(out, &pieces.starts[k]).map_err(|r| r.text())?;
    }
    let front = front.ok_or("the fold pass sealed no front")?;
    let sums = join
        .finish(front, &pieces.starts[0], &frame, num_addrs, &arena_lens)
        .map_err(|r| r.text())?;
    if num_addrs != pieces.num_addrs {
        return Err(format!(
            "not admissible (level 1 in pieces): {num_addrs} addresses and the count pass \
             counted {}",
            pieces.num_addrs
        ));
    }
    let values = tables.iter().map(|&(t, _, _)| sums[t].clone()).collect();
    lap.stamp("level 1 join");
    Ok(((build, tables, values), points))
}

// ============================ the block's driver ===========================

/// The seconds of one level, on the driver's clock (seconds since it
/// started).
#[derive(Clone, Copy, Debug, Default)]
pub struct LevelClock {
    /// When its execute could start, and when it ended (level 1: the last
    /// streamed wave, after the base's end).
    pub execute_from: f64,
    pub executed: f64,
    /// Its fill's seconds and its prove's (the W-LFM prove, card held).
    pub fill: f64,
    pub prove: f64,
    pub end: f64,
}

/// What the thread beside level 2 hands back under
/// [`Level1Binding::Evaluated`]: level 1's reduced claims, checked against the
/// prover's own columns, and on the driver's clock when the replay started,
/// when it ended and when the columns check ended.
type Level1Claims = (
    Result<Vec<super::wlfm::ReducedPrefix>, String>,
    f64,
    f64,
    f64,
);

/// Under [`Level1Binding::Evaluated`], on the driver's clock: when the replay
/// of level 1's proof that reads its points ran (beside level 2's prove),
/// when the prover's check of its claims against its own level-1 columns
/// that follows it on the same thread ended
/// ([`super::wlfm::check_claims_against_columns`]), when level 2 ended, and
/// the seconds of the prover's own check of the digest (after level 2, off
/// the proving clock).
#[derive(Clone, Copy, Debug, Default)]
pub struct Level1PointsTimes {
    pub replay_from: f64,
    pub replay_to: f64,
    pub columns_to: f64,
    pub level2_end: f64,
    pub check: f64,
}

impl Level1PointsTimes {
    /// The line the driver prints: each duration, and whether the replay and
    /// the columns check ended inside level 2's prove or past it (then on the
    /// run's wall).
    pub fn line(&self) -> String {
        let past = self.columns_to - self.level2_end;
        format!(
            "LEVELS LEVEL 1 POINTS: replay {:.3}s (from {:.3}s to {:.3}s) · own columns at the \
             points {:.3}s (to {:.3}s) · level 2 ended at {:.3}s · replay and columns check {} · \
             digest self-check {:.4}s after level 2 (off the proving clock)",
            self.replay_to - self.replay_from,
            self.replay_from,
            self.replay_to,
            self.columns_to - self.replay_to,
            self.columns_to,
            self.level2_end,
            if past <= 0.0 {
                format!("ended {:.3}s inside level 2", -past)
            } else {
                format!("ended {past:.3}s PAST level 2's end")
            },
            self.check
        )
    }
}

/// What a levels run measured.
#[derive(Clone, Debug, Default)]
pub struct LevelsTimes {
    /// Under [`Level1Binding::Evaluated`]: level 1's points' replay and the
    /// prover's own digest check ([`Level1PointsTimes`]).
    pub level1_points: Option<Level1PointsTimes>,
    /// Under [`STATEMENT_EARLY_ENV`], when the base's early statement came
    /// and what level 1 made of it ([`EarlyNote`]); `None` when none came.
    pub early: Option<EarlyNote>,
    /// Under `LAMBDA_VM_LEVELS_BUILDER_WHOLE_POOL`, what level 1's builder
    /// did once the base returned ([`super::wlfm::WholePoolNote`]).
    pub builder_whole_pool: Option<super::wlfm::WholePoolNote>,
    /// Whether level 1's validator was joined after its fill
    /// ([`VALIDATE_AFTER_FILL_ENV`]), and the seconds that join waited.
    pub validated_after_fill: Option<f64>,
    /// Level 1's program let go on the driver's thread before its prove: the
    /// seconds there, and whether it went to the purge's thread instead
    /// ([`FREE_BESIDE_ENV`]).
    pub release: (f64, bool),
    /// Level 2's release time on the driver and, when offloaded, on the worker.
    pub release_l2: Option<(f64, Option<f64>)>,
    /// The base proof's end, the plan's derivation, level 1's program emitted
    /// and every level built.
    pub base: f64,
    pub planned: f64,
    pub emitted: f64,
    pub built: f64,
    /// Level 1's streamed execution: its pieces, the waves landed before the
    /// base ended and their seconds, the seconds after it.
    pub pieces: usize,
    pub waves_before_base: usize,
    pub wave_secs_before_base: f64,
    /// How level 1's pieces landed ([`Level1Landing`]).
    pub landing: Level1Landing,
    /// Level 1's execution split ([`super::executor::ExecSplit`]): its
    /// schedule, setup, hashing (on the pool and on the driver's thread),
    /// applying and the rest. `None` before level 1 executes.
    pub level1_exec: Option<super::executor::ExecSplit>,
    pub execute_tail: f64,
    /// Under [`PROGRAM_FAST_ENV`] (the default), level 1's validator beside
    /// its execution: its seconds, and when the execution's end found it done
    /// (the driver's clock). `None` when off.
    pub validated_beside: Option<(f64, f64)>,
    /// Level 1's program: its walk's, its compile's and (off the knob) its
    /// validation's seconds before its execution could start.
    pub emit_split: (f64, f64, f64),
    /// Level 1's plan by part ([`super::whir_block::take_plan_split`]): frame,
    /// local lookups, prepared tables, costs, receivers' check, probes.
    pub plan_split: [f64; 6],
    /// Level 1's parallel compile by part
    /// ([`super::compiler::take_compile_split`]): multiplicities, rows, join.
    pub compile_split: [f64; 3],
    /// When the builder's thread ended, its prepare and packs done (the
    /// driver's clock); `None` when level 1 was prepared after the base.
    pub builder_end: Option<f64>,
    /// Level 1's lean round tables filled beside its execution
    /// (`LAMBDA_VM_WLFM_LEAN_BESIDE`): what the fill did, and the seconds
    /// level 1's thread waited for it once the execution had ended. `None`
    /// when off.
    pub lean_beside: Option<(super::b3l_tables::LeanBesideStats, f64)>,
    /// Whether level 1's fill took that prefill, and its split: the chips'
    /// seconds, the lean part's; and the lean part's own: the lean BLAKE3
    /// tables', the one-output selects' and cap tables'.
    pub lean_prefilled: bool,
    pub fill_split: (f64, f64),
    pub lean_parts: (f64, f64),
    /// Under [`STREAM_NEXT_ENV`], level 2's execution streamed over level 1's
    /// prove; `None` when it ran after it.
    pub next_stream: Option<NextStream>,
    /// Level 3's execution streamed behind level 2, when selected.
    pub wrap_stream: Option<NextStream>,
    /// When level 2's stacks' commit started, early or not
    /// ([`COMMIT_NEXT_EARLY_ENV`]); `None` without a level 2.
    pub next_commit: Option<NextCommit>,
    /// Under [`FILL_BESIDE_ENV`], level 1's fill on its own thread beside the
    /// stacks' commit: its seconds and when it ended (the driver's clock).
    /// `None` when the driver filled after the commit.
    pub fill_beside: Option<(f64, f64)>,
    /// The card's reading at the base's end ([`settle_base_end`]): its
    /// seconds, and whether it trimmed the pool.
    pub settle_base_end: Option<(f64, bool)>,
    pub levels: Vec<LevelClock>,
    /// Each level's prove stamps ([`super::wlfm::take_wlfm_stamps`]): its
    /// host preparation, phases and groups.
    pub stamps: Vec<super::wlfm::WlfmStamps>,
    /// Each level's build: where its stacks went, its host part's and its
    /// commits' seconds, its prepared cells, and when its commits ended (the
    /// driver's clock).
    pub builds: Vec<LevelBuild>,
    /// Each level's instructions and lean compressions (its program is let
    /// go once the level is proved).
    pub sizes: Vec<(usize, usize)>,
    /// Whether the process's peak resident set was started again before the
    /// base ([`reset_peak_rss`]).
    pub peak_reset: bool,
    /// The allocator purges: at the base's end, on a thread beside level 1;
    /// after the last level, before the driver returns; after level 1's fill,
    /// on a thread beside its prove; at the driver's start, before its clock.
    /// Each its seconds and jemalloc's resident bytes before and after.
    pub purges: [Option<crate::alloc_purge::Purge>; 4],
    /// The process's resident set at named points (bytes; Linux).
    pub resident: Vec<(&'static str, u64)>,
    /// The card at named points, each after a drain and a trim
    /// ([`card_settle`]).
    pub card: Vec<(String, CardReading)>,
    /// The levels' card pad held ([`CARD_PAD_ENV`]), in bytes.
    pub card_pad: u64,
}

/// One level's build, as the driver ran it.
#[derive(Clone, Copy, Debug)]
pub struct LevelBuild {
    pub place: StackPlace,
    pub prepare: f64,
    /// The prepare's seconds by part: `[groups, columns, stacks]`.
    pub prepare_split: [f64; 3],
    pub commit: f64,
    pub prefix: f64,
    pub cells: u64,
    pub committed: f64,
}

/// A block proved to its last level.
pub struct LevelsRun {
    /// The base proof, of either kind (`None` local argues in today's format).
    pub base_proof: crate::block_whir::AnyBlockWhirProof,
    pub base_stamps: crate::block_whir::BlockStamps,
    pub plan: WhirBlockPlan,
    pub levels: Vec<Level>,
    pub proofs: Vec<WlfmProof>,
    pub times: LevelsTimes,
    /// Under [`Level1Binding::Evaluated`]: each level-1 table's reduced
    /// point, one a table with instruction columns in table order, the points
    /// the last level's file carries ([`block_last_level_file`]). `None`
    /// under the prepared binding.
    pub level1_points: Option<TablePoints>,
    /// Reduced points of the digested levels in order, one per table with
    /// instruction columns.
    pub digested_points: Vec<TablePoints>,
}

/// Tests only: the environment word a test process carries when a parent
/// test started it on one child test (`default_block_tests::child`). The
/// default prover installs the process format, so a test calls it only in
/// such a process, never in the shared test process
/// ([`prove_blake3_block_levels`] refuses by name otherwise).
#[cfg(test)]
pub(crate) const DEFAULT_BLOCK_CHILD_ENV: &str = "DEFAULT_BLOCK_CHILD";

/// Prove a block in the CLI's BLAKE3 format, with level 1's execution and
/// preparation beside phase B and both levels on the default chain.
pub fn prove_blake3_block_levels(elf: &[u8], input: &[u8]) -> Result<LevelsRun, String> {
    prove_blake3_block_levels_as(elf, input, DEFAULT_BLOCK_BINDING)
}

/// [`prove_blake3_block_levels`] with level 1 bound per `binding`
/// ([`prove_block_levels_bound`]): the default block's format, levers and
/// refusals, and the binding the caller names.
pub fn prove_blake3_block_levels_as(
    elf: &[u8],
    input: &[u8],
    binding: Level1Binding,
) -> Result<LevelsRun, String> {
    use crate::block_whir::BlockOptions;

    // In the lib's tests, only a process of its own may install the process
    // format: in the shared test process it would refuse or move every later
    // test onto the BLAKE3 base.
    #[cfg(test)]
    if std::env::var_os(DEFAULT_BLOCK_CHILD_ENV).is_none() {
        return Err(format!(
            "prove_blake3_block_levels installs the process format: a test calls it in a \
             process of its own ({DEFAULT_BLOCK_CHILD_ENV} set, default_block_tests::child), \
             never in the shared test process"
        ));
    }

    check_default_block_words()?;
    let format = blake3_block_format()?;
    check_process_format(DEFAULT_BLOCK_FAMILY, block_last_level_format()?)?;
    let cap_mux = knob_word(
        super::merkle_cap::CAP_MUX_ENV,
        super::merkle_cap::cap_mux_setting,
    )?;
    if cap_mux != CapMux::Packed {
        return Err("the default block requires the packed cap check".into());
    }
    if !super::whir_block::share_inverse() {
        return Err("the default block requires LFM_WHIR_SHARE_INVERSE=1".into());
    }
    ZfFormat::install(format.zf)?;
    prove_block_levels_bound(
        elf,
        input,
        &super::proof::block_base_options_under(&format.zf),
        &format,
        &BlockOptions::production(),
        DEFAULT_BLOCK_FAMILY,
        LevelStop::DEFAULT,
        true,
        true,
        binding,
    )
}

/// Prove a block under a fixed compression profile. The streaming choice
/// changes when the wrap executes and leaves its proof format unchanged.
pub fn prove_blake3_block_compression(
    elf: &[u8],
    input: &[u8],
    compression: ProofCompression,
    stream_wrap: bool,
) -> Result<LevelsRun, String> {
    #[cfg(test)]
    if std::env::var_os(DEFAULT_BLOCK_CHILD_ENV).is_none() {
        return Err(format!(
            "block compression proving requires a test subprocess with {DEFAULT_BLOCK_CHILD_ENV}"
        ));
    }
    check_default_block_words()?;
    let format = blake3_block_format()?;
    check_process_format(DEFAULT_BLOCK_FAMILY, DEFAULT_BLOCK_LAST)?;
    if knob_word(
        super::merkle_cap::CAP_MUX_ENV,
        super::merkle_cap::cap_mux_setting,
    )? != CapMux::Packed
    {
        return Err("block compression requires the packed cap check".into());
    }
    if !super::whir_block::share_inverse() {
        return Err("block compression requires LFM_WHIR_SHARE_INVERSE=1".into());
    }
    ZfFormat::install(format.zf)?;
    prove_block_levels_format(
        elf,
        input,
        &super::proof::block_base_options_under(&format.zf),
        &format,
        &crate::block_whir::BlockOptions::production(),
        DEFAULT_BLOCK_FAMILY,
        compression.stop(),
        true,
        true,
        Level1Binding::Evaluated,
        false,
        compression.last(),
        stream_wrap,
    )
}

/// The arena pieces level 1's streamed execution lands: the front, then the
/// groups in group order, at most 63 pieces of consecutive groups (the
/// streamed execution's 64). Returns each piece's arena range and its groups.
pub(crate) fn level1_pieces(marks: &[u32]) -> Vec<(std::ops::Range<u32>, std::ops::Range<usize>)> {
    let groups = marks.len() - 1;
    let per = groups.div_ceil(63).max(1);
    let mut out = vec![(0..marks[0], 0..0)];
    let mut g = 0usize;
    while g < groups {
        let hi = (g + per).min(groups);
        out.push((marks[g]..marks[hi], g..hi));
        g = hi;
    }
    out
}

/// The compressions level 1's waves wrote since the last call, handed to the
/// lean fill beside the execution (`to`, when it runs).
fn hand_on_lean<H: super::hash::LfmHasher + Sync>(
    ex: &mut super::executor::StreamedExecution<'_, '_, H>,
    to: Option<&std::sync::mpsc::Sender<Vec<(u32, super::b3l::B3lValues)>>>,
) {
    if let Some(to) = to {
        let wave = ex.take_lean_tap();
        if !wave.is_empty() {
            // A closed receiver is the fill's thread gone: its join says why.
            let _ = to.send(wave);
        }
    }
}

/// ★ A block proved to the end of its level chain: the base proof
/// (`base_options`, `format`, `options`), the plan derived the moment its
/// statement is final (one leaf over every group), level 1's program emitted
/// and EXECUTED BESIDE PHASE B (its arena's pieces landed as phase B finishes
/// each group, [`StreamedExecution::new_pieced`]), then level 1 filled and
/// proved, and each next level executed over the one below and proved. The
/// proofs are the ones [`prove_levels`] makes over the finished base; only
/// when the work runs moves. `beside = false` is the control: level 1's
/// groups land only once the base has ended.
///
/// A level's prepared stacks are its program's instruction columns,
/// gigabytes at a level's size. They are committed on the CARD, never on the
/// host while there is one ([`stack_place`]): held through the prove where
/// they fit beside a group's commit, else committed and let go at once and
/// revived at each group's opening. Level 1's are committed the moment the
/// base ends, while level 1's execution finishes on the host; each later
/// level's program and columns are prepared on the host while the level
/// below proves, and its stacks committed while its own execution runs.
/// `build_beside` prepares level 1's columns on a thread of its own the
/// moment its program is emitted, beside phase B; `false` prepares them
/// after the base. The same roots in every place, so the same proofs.
///
/// Memory: the process's peak resident set is started again before the base
/// ([`reset_peak_rss`]), the allocator's freed pages are handed back at the
/// base's end (beside level 1) and after the last level, each level's
/// program is let go once it is filled and its prover-side stacks once it is
/// proved. The card is drained and its pool trimmed ([`card_settle`]) before
/// and after level 1's stacks are committed and after each level's prove, so
/// a level's group commits find the card's memory, not the pool's leftovers.
///
/// Under [`WlfmFamily::B3`] the base is the 7-round BLAKE3 base
/// (`format.zf.base` must be `BaseFormat::B3_WHIR`, [`check_base`]), admitted
/// for this prove alone because its levels are BLAKE3 too
/// ([`crate::base_only::with_blake3_levels`]).
///
/// [`StreamedExecution::new_pieced`]: super::executor::StreamedExecution::new_pieced
#[allow(clippy::too_many_arguments)]
pub fn prove_block_levels(
    elf: &[u8],
    input: &[u8],
    base_options: &crate::ProofOptions,
    format: &crate::block_whir::BlockFormat,
    options: &crate::block_whir::BlockOptions,
    family: WlfmFamily,
    stop: LevelStop,
    beside: bool,
    build_beside: bool,
) -> Result<LevelsRun, String> {
    prove_block_levels_bound(
        elf,
        input,
        base_options,
        format,
        options,
        family,
        stop,
        beside,
        build_beside,
        Level1Binding::Prepared,
    )
}

/// [`prove_block_levels`] with level 1 bound per `binding`: under
/// [`Level1Binding::Evaluated`] level 1 commits no prepared stack (its
/// instruction columns are still committed and opened as part of each
/// table's trace), its program's identity is bound to the plan's id, level 2
/// publishes its columns digest after the block's words, and the run carries
/// level 1's points ([`LevelsRun::level1_points`]), read from its proof
/// beside level 2's prove ([`super::wlfm::wlfm_reduced_claims`]), its claims
/// checked there against the prover's own level-1 columns
/// ([`super::wlfm::check_claims_against_columns`]), and the claims' digest
/// checked against the one level 2 published before the run is returned
/// ([`level1_points_checked`]).
#[allow(clippy::too_many_arguments)]
pub fn prove_block_levels_bound(
    elf: &[u8],
    input: &[u8],
    base_options: &crate::ProofOptions,
    format: &crate::block_whir::BlockFormat,
    options: &crate::block_whir::BlockOptions,
    family: WlfmFamily,
    stop: LevelStop,
    beside: bool,
    build_beside: bool,
    binding: Level1Binding,
) -> Result<LevelsRun, String> {
    prove_block_levels_with(
        elf,
        input,
        base_options,
        format,
        options,
        family,
        stop,
        beside,
        build_beside,
        binding,
        false,
    )
}

/// The levels driver for the head and the range reference's mapless chain.
#[allow(clippy::too_many_arguments)]
pub(super) fn prove_block_levels_with(
    elf: &[u8],
    input: &[u8],
    base_options: &crate::ProofOptions,
    format: &crate::block_whir::BlockFormat,
    options: &crate::block_whir::BlockOptions,
    family: WlfmFamily,
    stop: LevelStop,
    beside: bool,
    build_beside: bool,
    binding: Level1Binding,
    greedy_lean_tail: bool,
) -> Result<LevelsRun, String> {
    let last = super::last_level::last_level(family)?;
    prove_block_levels_format(
        elf,
        input,
        base_options,
        format,
        options,
        family,
        stop,
        beside,
        build_beside,
        binding,
        greedy_lean_tail,
        last,
        true,
    )
}

/// The levels driver under an explicitly selected final format.
#[allow(clippy::too_many_arguments)]
pub(super) fn prove_block_levels_format(
    elf: &[u8],
    input: &[u8],
    base_options: &crate::ProofOptions,
    format: &crate::block_whir::BlockFormat,
    options: &crate::block_whir::BlockOptions,
    family: WlfmFamily,
    stop: LevelStop,
    beside: bool,
    build_beside: bool,
    binding: Level1Binding,
    greedy_lean_tail: bool,
    last: LastLevel,
    stream_wrap: bool,
) -> Result<LevelsRun, String> {
    use super::executor::{ArenaPiece, StreamedExecution};
    use super::word::LfmWord;

    #[cfg(not(test))]
    if crate::block_whir::cluster_tcp::range_coordinator_selected() {
        return Err("range topologies require prove_cluster_block_levels".into());
    }
    crate::base_only::refuse_recursion()?;
    check_base(&format.zf.base, family)?;
    check_binding(binding, family, stop)?;
    // A test's hooks, read on the caller's thread and carried by value onto
    // the driver's threads ([`test_hooks`]).
    #[cfg(test)]
    let carried = test_hooks::Carried::capture();
    check_last_level_family(last, family)?;
    // Level 1's groups arrive as a streamed base's phase B opens them; the
    // whole-run base prover opens them without telling anyone.
    if options.window_log2.is_none() {
        return Err(
            "the levels driver lands level 1's groups as a streamed base opens them: the block \
             options must stream (window_log2)"
                .into(),
        );
    }
    let pool = program_pool()?;
    let pool = pool.as_ref();
    // What the process freed before this block (an earlier block, its
    // verification) goes back to the OS first, so the peak this block's base
    // reads starts from what is live, not from pages the allocator keeps.
    let keep = keep_memory();
    if keep {
        eprintln!(
            "LEVELS KEEP MEMORY: the purge and the card trim before the clock skipped (a test probe)"
        );
    }
    let purge_at_start = if keep {
        None
    } else {
        crate::alloc_purge::purge_now()
    };
    card_pad_bytes()?;
    card_budget_pct()?;
    let lanes = phase_a_lanes()?;
    eprintln!(
        "LEVELS COMMITS BY CARD ({COMMITS_BY_CARD_ENV}): {}",
        match (lanes.knob.is_some(), lanes.on_host) {
            (_, true) => "on, two lanes on the host (a test)",
            (true, false) => "on (acts with the levels' split on and its second card ready)",
            (false, false) => "off",
        }
    );
    let indexed = multilinear::gpu::has_indexed_cards();
    let _memory_exclusive = indexed.then(|| {
        LEVELS_LEDGER_EXCLUSIVE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    });
    let (_pad, _budget) = if indexed {
        (None, None)
    } else {
        (Some(PadRelease), Some(BudgetRelease))
    };
    let mut levels_memory = indexed.then(IndexedLevelsMemory::default);
    let peak_reset = reset_peak_rss();
    // What an earlier block left in the card's pool goes back too.
    let at_start = if keep { None } else { card_settle("start") };
    let t0 = std::time::Instant::now();
    let now = || t0.elapsed().as_secs_f64();
    let (stx, srx) = mpsc::channel::<Stated>();
    let stx = std::sync::Mutex::new(Some(stx));
    let plan_cell: std::sync::OnceLock<WhirBlockPlan> = std::sync::OnceLock::new();
    let observe = |statement: crate::block_whir::BlockStatement<'_>,
                   roots: &[crate::block_whir::PreparedRoots]| {
        if let Some(tx) = stx.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            let _ = tx.send(Stated::Final((statement.to_owned(), roots.to_vec())));
        }
    };
    // The base's predicted statement (`LAMBDA_VM_LEVELS_STATEMENT_EARLY`),
    // stamped with the driver's clock.
    let observe_early = |statement: crate::block_whir::BlockStatement<'_>,
                         roots: &[crate::block_whir::PreparedRoots]| {
        if let Some(tx) = stx.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            let _ = tx.send(Stated::Early((statement.to_owned(), roots.to_vec()), now()));
        }
    };
    let early_note: std::sync::OnceLock<EarlyNote> = std::sync::OnceLock::new();
    let early_note_ref = &early_note;
    // A group's words need the plan; a group that finishes before it is
    // derived waits in the channel as its parts, here as its words once it is.
    type Parts = (
        usize,
        Vec<multilinear::whir_commit::Commitment>,
        Vec<crate::tables::types::FEE>,
        Vec<stark::multilinear_table::TableProof<crate::tables::types::GoldilocksExtension>>,
        Option<stark::multilinear_table::BatchedArgue<crate::tables::types::GoldilocksExtension>>,
        Option<
            stark::multilinear_table::batched::LocalArgue<
                crate::tables::types::GoldilocksExtension,
            >,
        >,
        multilinear::stacked_eval::StackedProof<
            crate::tables::types::GoldilocksField,
            crate::tables::types::GoldilocksExtension,
        >,
        Option<
            multilinear::stacked_eval::StackedProof<
                crate::tables::types::GoldilocksField,
                crate::tables::types::GoldilocksExtension,
            >,
        >,
    );
    let (ptx, prx) = mpsc::channel::<Parts>();
    let ptx = std::sync::Mutex::new(Some(ptx));
    let on_group = |opened: stark::multilinear_block::GroupOpened<'_, _, _>| {
        if let Some(tx) = ptx.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            let _ = tx.send((
                opened.group,
                opened.roots.to_vec(),
                opened.commit_ood.to_vec(),
                opened.tables.to_vec(),
                opened.argue.cloned(),
                opened.local.cloned(),
                opened.opening.clone(),
                opened.prepared.cloned(),
            ));
        }
    };
    let (elf_ref, opts_ref, format_ref) = (elf, base_options, format);
    let plan_ref = &plan_cell;
    let mut times = LevelsTimes::default();
    // What level 1's thread hands back: when the plan and the program were
    // ready, its execution (with the lean fill beside it), or the execution
    // filled ([`Level1Out`]), when it could start and when it ended, and its
    // waves before the base ended.
    type Level1 = (
        f64,
        f64,
        Level1Out,
        f64,
        f64,
        usize,
        usize,
        f64,
        Option<(f64, f64)>,
        (f64, f64, f64),
        Level1Landing,
        (Option<[f64; 6]>, Option<[f64; 3]>),
    );
    // Read on the driver's thread (a test's override is that thread's).
    let fill_beside_on = fill_beside();
    let fill_parts_on = fill_parts();
    let commit_next_early_on = commit_next_early();
    let plan_lean_on = plan_lean();
    // The early statement: only where level 1 runs beside the base and
    // validates its program beside its execution.
    let statement_early_on = statement_early() && beside && program_fast();
    let next_beside_on = next_beside();
    let waves_in_order_on = waves_in_order();
    // The validator joined after the fill: only where it runs beside the
    // execution and the fill is level 1's thread's.
    let validate_after_fill_on = validate_after_fill() && fill_beside_on;
    // The builder's columns and packs on the whole pool from the base's
    // return (`LAMBDA_VM_LEVELS_BUILDER_WHOLE_POOL`): the driver raises this
    // as the base returns; the builder reads it between tables.
    let base_returned = super::wlfm::builder_whole_pool()
        .then(|| std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)));
    let base_returned_ref = &base_returned;
    let whole_pool_note: std::sync::OnceLock<Option<super::wlfm::WholePoolNote>> =
        std::sync::OnceLock::new();
    let whole_pool_note_ref = &whole_pool_note;
    // Under the validator after the fill: the seconds its join waited.
    let after_fill_wait: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    let after_fill_wait_ref = &after_fill_wait;
    let stream_opts = StreamOpts {
        fill_parts: fill_parts_on,
        in_order: waves_in_order_on,
    };
    let late = settle_late() || super::wlfm_knobs::levels_untrimmed();
    // Level 1's lean round tables filled beside its execution: under the
    // knob, and only where they are held as their records.
    let lean_beside = super::wlfm::lean_beside()
        && super::b3l_tables::fill_hold() == super::b3l_tables::B3lHold::Records;
    let base_end: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    let base_end_ref = &base_end;
    // When the builder's thread ended (the driver's clock), under `build_beside`.
    let builder_end: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    let builder_end_ref = &builder_end;
    // Level 1's program, emitted by its thread and read by the builder's.
    let program_cell: std::sync::OnceLock<LfmProgram> = std::sync::OnceLock::new();
    let program_ref = &program_cell;
    let (btx, brx) = mpsc::channel::<()>();
    let result = std::thread::scope(|scope| {
        // The builder's thread (`build_beside`): level 1's stacks' columns,
        // on the host, as soon as its program exists. The card is the base's
        // until it ends: nothing is committed here.
        let builder = build_beside.then(|| {
            scope.spawn(move || -> Result<(WlfmPrebuild, f64), String> {
                brx.recv()
                    .map_err(|_| "level 1's program was never emitted")?;
                let program = program_ref.get().ok_or("the program is set")?;
                let plan = plan_ref.get().ok_or("the plan is set")?;
                let rounds = level_rounds(plan);
                // The whole-pool watch's note of the prebuild kept.
                let note = std::cell::Cell::new(None);
                let pre = prepare_as_level_bound(
                    stop,
                    1,
                    last,
                    family,
                    bound_of(binding, plan),
                    |rate, levers| {
                        let (pre, n) = prepare_level_watching(
                            program,
                            rate,
                            levers,
                            rounds,
                            base_returned_ref.clone(),
                            pool,
                        )?;
                        note.set(n);
                        Ok(pre)
                    },
                )?;
                let _ = whole_pool_note_ref.set(note.into_inner());
                Ok((pre, now()))
            })
        });
        // Level 1's thread: the plan, the program, then its execute, a piece
        // landed as soon as phase B has finished its groups.
        let level1 = scope.spawn(move || -> Result<Level1, String> {
            let beside_check = program_fast();
            // The plan and the program from a statement and its roots.
            let make = |statement: &crate::block_whir::OwnedBlockStatement,
                        roots: &[crate::block_whir::PreparedRoots]| {
                on_program_pool(pool, || -> Result<Made, String> {
                    let mut plan = level_plan_measured(
                        elf_ref,
                        opts_ref,
                        format_ref,
                        statement.view(),
                        family,
                        Some(roots),
                        !plan_lean_on,
                    )?;
                    plan.greedy_lean_tail = greedy_lean_tail;
                    let planned = now();
                    let plan_split = super::whir_block::take_plan_split();
                    let (program, marks, (walk, compiled)) =
                        plan.closed_block_program_marked_timed(beside_check)?;
                    let compile_split = super::compiler::take_compile_split();
                    Ok(Made {
                        plan,
                        planned,
                        plan_split,
                        program,
                        marks,
                        walk,
                        compiled,
                        compile_split,
                    })
                })
            };
            let first = srx.recv().map_err(|_| "the prover never stated")?;
            let made = match first {
                Stated::Final((statement, roots)) => make(&statement, &roots)?,
                // ★ The early statement (`LAMBDA_VM_LEVELS_STATEMENT_EARLY`):
                // the plan and the program made from it while phase A ends,
                // used only if the final statement is the same in every field
                // with the same roots; else made again from the final one, as
                // without the knob. Nothing is published before.
                Stated::Early((early, early_roots), stated_at) => {
                    let made_early = make(&early, &early_roots);
                    let made_at = now();
                    let t = std::time::Instant::now();
                    let Stated::Final((statement, roots)) =
                        srx.recv().map_err(|_| "the prover never stated")?
                    else {
                        return Err("the prover stated early twice".into());
                    };
                    let waited = t.elapsed().as_secs_f64();
                    let confirmed_at = now();
                    let difference = crate::block_whir::early_differs(
                        early.view(),
                        &early_roots,
                        statement.view(),
                        &roots,
                    );
                    let (made, why) = match (difference, made_early) {
                        (None, Ok(made)) => (made, None),
                        (None, Err(e)) | (Some(e), _) => (make(&statement, &roots)?, Some(e)),
                    };
                    if let Some(why) = &why {
                        EARLY_MISMATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        eprintln!(
                            "LEVELS EARLY STATEMENT: not used ({why}); made from the final one"
                        );
                    }
                    let _ = early_note_ref.set(EarlyNote {
                        stated_at,
                        made_at,
                        confirmed_at,
                        waited,
                        used: why.is_none(),
                    });
                    made
                }
            };
            let Made {
                plan,
                planned,
                plan_split,
                program,
                marks,
                walk,
                compiled,
                compile_split,
            } = made;
            #[cfg(test)]
            let program = match level1_program_fault_for_test(program) {
                program if carried.forges(1) => forged_for_test(program),
                program => program,
            };
            // Off the knob, validated before the execution, as always.
            let t = std::time::Instant::now();
            if !beside_check {
                validate_level(&program)
                    .map_err(|e| format!("level 1's program is not admissible: {e:?}"))?;
            }
            let emit_split = (walk, compiled, t.elapsed().as_secs_f64());
            let emitted = now();
            let _ = plan_ref.set(plan);
            let plan = plan_ref.get().ok_or("the plan is set")?;
            let _ = program_ref.set(program);
            let program = program_ref.get().ok_or("the program is set")?;
            let _ = btx.send(());
            // Under the knob, the admission validator runs beside the
            // execution; level 1 is refused at the execution's end if it fails.
            let checker = beside_check.then(|| spawn_validation(scope, program));
            let pieces = level1_pieces(&marks);
            let npieces = pieces.len();
            let hasher = program.hasher(<BlockFamily as ProofFamily>::SOCKET);
            let arena_pieces: Vec<ArenaPiece> = pieces
                .iter()
                .enumerate()
                .map(|(i, (range, _))| ArenaPiece {
                    arena: 0,
                    start: range.start,
                    len: range.end - range.start,
                    group: i,
                })
                .collect();
            let held: Vec<std::cell::OnceCell<Vec<LfmWord>>> =
                (0..npieces).map(|_| std::cell::OnceCell::new()).collect();
            let mut by_group: Vec<Option<Vec<LfmWord>>> = vec![None; marks.len() - 1];
            let placing = super::placement::placement();
            let usage_from = placing.then(|| {
                (
                    super::placement::thread_usage(),
                    super::placement::process_usage(),
                )
            });
            if placing {
                let _ = super::placement::take_jobs();
                super::placement::count_jobs(true);
            }
            let mut placed = super::placement::Placement::default();
            let execute_from = now();
            // The driver and lean fill keep their channel waits off the
            // workers. Only active work is installed in the pool.
            let mut ex = on_program_pool(pool, || {
                StreamedExecution::new_pieced_in_order(
                    program,
                    arena_pieces,
                    &hasher,
                    lean_beside,
                    bucket_waves(),
                    setup_fast(),
                    waves_in_order_on,
                )
            })
            .map_err(|e| format!("level 1's streamed execution: {e:?}"))?;
            let mut landing = Level1Landing {
                setup: now() - execute_from,
                ..Level1Landing::default()
            };
            // Under the knob, each wave's compressions go to a thread of their
            // own that makes the round records and counts as they come.
            let (lean_tx, lean_fill) = if lean_beside {
                let (tx, rx) = mpsc::channel::<Vec<(u32, super::b3l::B3lValues)>>();
                let fill = scope.spawn(move || {
                    let mut fill = super::b3l_tables::LeanFillBeside::new(program);
                    for wave in rx {
                        on_program_pool(pool, || fill.feed(&wave));
                    }
                    let stats = fill.stats();
                    (fill.finish(), stats)
                });
                (Some(tx), Some(fill))
            } else {
                (None, None)
            };
            hand_on_lean(&mut ex, lean_tx.as_ref());
            let mut landed = vec![false; npieces];
            let (mut waves_before, mut wave_secs_before) = (0usize, 0.0f64);
            // Beside phase B, each group as it comes; otherwise (the control)
            // every group once the base has ended.
            let parts: Box<dyn Iterator<Item = Parts>> = if beside {
                Box::new(prx.iter())
            } else {
                Box::new(prx.iter().collect::<Vec<_>>().into_iter())
            };
            for (g, roots, answers, tables, argue, local, opening, prepared) in parts {
                landing.arrivals.push((g, now()));
                if !landed[0] {
                    let front = super::whir_block::leaf_arena_under(
                        &roots,
                        &answers,
                        Vec::new(),
                        plan.wrap_hash(),
                    )
                    .into_iter()
                    .next()
                    .ok_or("no front")?;
                    held[0].set(front).map_err(|_| "the front landed twice")?;
                    let at = now();
                    let words = held[0].get().ok_or("the front")?;
                    on_program_pool(pool, || ex.land_piece(0, words))
                        .map_err(|e| format!("level 1's front: {e:?}"))?;
                    landing.front = (at, now() - at);
                    hand_on_lean(&mut ex, lean_tx.as_ref());
                    landed[0] = true;
                }
                let t_words = std::time::Instant::now();
                let words = super::whir_block::group_arena_words(
                    plan,
                    g,
                    &tables,
                    argue.as_ref(),
                    local.as_ref(),
                    &opening,
                    prepared.as_ref(),
                )?;
                landing.words.0 += 1;
                landing.words.1 += t_words.elapsed().as_secs_f64();
                *by_group
                    .get_mut(g)
                    .ok_or("a group the plan does not hold")? = Some(words);
                for (i, (_, groups)) in pieces.iter().enumerate().skip(1) {
                    if landed[i] || !groups.clone().all(|h| by_group[h].is_some()) {
                        continue;
                    }
                    let words: Vec<LfmWord> = groups
                        .clone()
                        .flat_map(|h| by_group[h].take().unwrap_or_default())
                        .collect();
                    held[i].set(words).map_err(|_| "a piece landed twice")?;
                    let cpu = placing.then(super::placement::this_cpu).flatten();
                    if placing {
                        let _ = super::placement::take_jobs();
                    }
                    let t = std::time::Instant::now();
                    let words = held[i].get().ok_or("a piece")?;
                    on_program_pool(pool, || ex.land_piece(i, words))
                        .map_err(|e| format!("level 1's piece {i}: {e:?}"))?;
                    hand_on_lean(&mut ex, lean_tx.as_ref());
                    if base_end_ref.get().is_none() {
                        waves_before += 1;
                        wave_secs_before += t.elapsed().as_secs_f64();
                    }
                    let secs = t.elapsed().as_secs_f64();
                    if placing {
                        placed.waves.push((cpu, super::placement::take_jobs()));
                    }
                    landing.landed.push((i, now() - secs, secs));
                    landed[i] = true;
                }
            }
            if !landed.iter().all(|&l| l) {
                return Err("phase B ended before level 1 had every group".into());
            }
            let execution = ex
                .finish()
                .map_err(|e| format!("level 1's execution: {e:?}"))?;
            let executed = now();
            if let Some((thread_from, process_from)) = usage_from {
                super::placement::count_jobs(false);
                placed.thread = thread_from
                    .zip(super::placement::thread_usage())
                    .map(|(a, b)| super::placement::usage_delta(a, b));
                placed.process = process_from
                    .zip(super::placement::process_usage())
                    .map(|(a, b)| super::placement::usage_delta(a, b));
                landing.placement = Some(placed);
            }
            // Under `LAMBDA_VM_LEVELS_VALIDATE_AFTER_FILL` the verdict is read
            // after the fill below, still before level 1 is handed on.
            let (validated, checker) = match checker {
                Some(handle) if !validate_after_fill_on => {
                    (Some((joined_validation(handle)?, now())), None)
                }
                other => (None, other),
            };
            drop(lean_tx);
            let lean = match lean_fill {
                Some(fill) => {
                    let (prefilled, stats) = fill
                        .join()
                        .map_err(|_| "level 1's lean fill thread panicked")?;
                    Some((prefilled, stats, now()))
                }
                None => None,
            };
            // Under the knob, level 1 filled here, beside the stacks' commit
            // the driver makes at the base's end. Phase B has closed the
            // parts channel, so this final fill can use the global pool.
            let execution = if fill_beside_on {
                let split = execution.split;
                let (prefilled, lean) = match lean {
                    Some((prefilled, stats, done)) => (
                        Some(prefilled.map_err(|e| format!("level 1: {e}"))?),
                        Some((stats, done)),
                    ),
                    None => (None, None),
                };
                let t = std::time::Instant::now();
                let filled = super::proof::lfm_fill_executed_parts(
                    program,
                    execution,
                    hasher,
                    executed - execute_from,
                    &Vec::new(),
                    super::wlfm::chip_records(),
                    prefilled,
                    fill_parts_on,
                );
                let fill = t.elapsed().as_secs_f64();
                Level1Out::Filled {
                    lean_prefilled: filled.lean_prefilled(),
                    fill_split: super::proof::take_fill_split().unwrap_or_default(),
                    lean_parts: super::proof::take_lean_parts().unwrap_or_default(),
                    filled,
                    split,
                    lean,
                    fill,
                    done: now(),
                }
            } else {
                Level1Out::Executed(execution, lean)
            };
            // The verdict, when it waited for the fill: read here, before
            // level 1 leaves this thread, so an inadmissible program is
            // refused before anything of it is proved.
            let validated = match checker {
                Some(handle) => {
                    let t = std::time::Instant::now();
                    let secs = joined_validation(handle)?;
                    let _ = after_fill_wait_ref.set(t.elapsed().as_secs_f64());
                    Some((secs, now()))
                }
                None => validated,
            };
            Ok((
                planned,
                emitted,
                execution,
                execute_from,
                executed,
                npieces,
                waves_before,
                wave_secs_before,
                validated,
                emit_split,
                landing,
                (plan_split, compile_split),
            ))
        });
        // A format that argues local lookups proves a proof of its own kind
        // (it carries every group's local argue), held as either kind.
        let prove_base = || {
            let early: Option<crate::block_whir::StatementObserver<'_>> =
                statement_early_on.then_some(&observe_early);
            if format.local_lookups() {
                crate::block_whir::prove_block_whir_local_observed_early(
                    elf,
                    input,
                    base_options,
                    format,
                    options,
                    &observe,
                    early,
                    &on_group,
                    None,
                )
                .map(|(mut proof, stamps)| {
                    let local = std::mem::take(&mut proof.local);
                    (proof.with_local(Some(local)), stamps)
                })
            } else {
                crate::block_whir::prove_block_whir_observed_early(
                    elf,
                    input,
                    base_options,
                    format,
                    options,
                    &observe,
                    early,
                    &on_group,
                )
                .map(|(proof, stamps)| (proof.with_local(None), stamps))
            }
        };
        // A BLAKE3 base is admitted for its own levels' prove alone: the
        // recursion over it is BLAKE3 too.
        let proved = match family {
            WlfmFamily::P1 => prove_base(),
            WlfmFamily::B3 => crate::base_only::with_blake3_levels(prove_base),
        };
        let _ = base_end_ref.set(now());
        let base_spilled = multilinear::pinned::stats().map_or(0, |p| p.spilled_bytes);
        if let Some(flag) = base_returned_ref {
            flag.store(true, std::sync::atomic::Ordering::Release);
        }
        let at_base = resident_now();
        *stx.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *ptx.lock().unwrap_or_else(|e| e.into_inner()) = None;
        // The base's freed pages back to the OS, on a thread of their own
        // beside level 1: the levels' threads would not reuse them.
        let purge = proved
            .is_ok()
            .then(|| scope.spawn(crate::alloc_purge::purge_now));
        // The card is free: level 1's stacks are committed on it now, while
        // level 1's execution finishes on the host.
        let first = match builder {
            Some(b) => {
                let pre = b
                    .join()
                    .map_err(|_| "the builder's thread panicked".to_string());
                Some(pre.and_then(|pre| {
                    let (pre, builder_end) = pre?;
                    let _ = builder_end_ref.set(builder_end);
                    let prepare = (pre.secs(), pre.prepare_split());
                    let cells = pre.prepared_cells();
                    if proved.is_err() {
                        return Err("the base did not prove".to_string());
                    }
                    let (settled, settle_secs, trimmed) = settle_base_end(late);
                    activate_levels_memory(&mut levels_memory, settled.map(|c| c.total))?;
                    let build = commit_level(pre, 1)?;
                    let committed = card_settle_levels("level 1 committed");
                    Ok((
                        build,
                        prepare,
                        cells,
                        now(),
                        [settled, committed],
                        (settle_secs, trimmed),
                    ))
                }))
            }
            None => None,
        };
        let level1 = level1.join();
        let purge = purge.and_then(|p| p.join().ok().flatten());
        (proved, level1, first, purge, at_base, base_spilled)
    });
    let (proved, level1, built_beside, purge, at_base, base_spilled) = result;
    times.peak_reset = peak_reset;
    times.purges[3] = purge_at_start;
    if let Some(card) = at_start {
        times.card.push(("start".to_string(), card));
    }
    times.purges[0] = purge;
    if let Some(r) = at_base {
        times.resident.push(("base end", r));
    }
    let (base_proof, base_stamps) = proved.map_err(|e| format!("the block proves: {e}"))?;
    let stamp_uploads = |level, before: Vec<(&str, u64, u64)>, values| {
        let uploads = multilinear::pinned::upload_sources()
            .into_iter()
            .zip(before)
            .filter_map(|((name, bytes, pool), (_, old_bytes, old_pool))| {
                let bytes = bytes.saturating_sub(old_bytes);
                let pool = pool.saturating_sub(old_pool);
                (bytes > 0).then(|| {
                    format!(
                        "{name} pool {pool} B pageable {} B",
                        bytes.saturating_sub(pool)
                    )
                })
            })
            .collect::<Vec<_>>()
            .join(", ");
        let phase_a = base_stamps.pinned.map_or(0, |p| p.spilled_bytes);
        let now = multilinear::pinned::stats().map_or(0, |p| p.spilled_bytes);
        eprintln!(
            "RTA LEVEL {level} UPLOADS: sources [{uploads}] · values [{values}] · \
             spilled bytes at base phase A {phase_a} · base end {base_spilled} · now {now}"
        );
    };
    times.base = base_end.get().copied().unwrap_or_else(now);
    times.builder_end = builder_end.get().copied();
    times.builder_whole_pool = whole_pool_note.get().copied().flatten();
    times.validated_after_fill = after_fill_wait.get().copied();
    times.early = early_note.get().copied();
    let (
        planned,
        emitted,
        execution,
        execute_from,
        executed,
        npieces,
        waves,
        wave_secs,
        validated,
        emit_split,
        landing,
        (plan_split, compile_split),
    ) = level1.map_err(|_| "level 1's thread panicked")??;
    times.landing = landing;
    times.plan_split = plan_split.unwrap_or_default();
    times.compile_split = compile_split.unwrap_or_default();
    times.validated_beside = validated;
    times.emit_split = emit_split;
    // A lean fill beside that was fed a compression twice, or missed one, is
    // refused here (or on level 1's thread, filled beside): never a wrong
    // count handed to the prove.
    let execution = match execution {
        Level1Out::Executed(execution, lean) => {
            times.level1_exec = Some(execution.split);
            let lean = match lean {
                Some((prefilled, stats, done)) => {
                    let prefilled = prefilled.map_err(|e| format!("level 1: {e}"))?;
                    times.lean_beside = Some((stats, (done - executed).max(0.0)));
                    Some(prefilled)
                }
                None => None,
            };
            Level1Ready::Executed(execution, lean)
        }
        Level1Out::Filled {
            filled,
            split,
            lean,
            lean_prefilled,
            fill_split,
            lean_parts,
            fill,
            done,
        } => {
            times.level1_exec = Some(split);
            if let Some((stats, lean_done)) = lean {
                times.lean_beside = Some((stats, (lean_done - executed).max(0.0)));
            }
            times.lean_prefilled = lean_prefilled;
            times.fill_split = fill_split;
            times.lean_parts = lean_parts;
            times.fill_beside = Some((fill, done));
            Level1Ready::Filled(filled, fill)
        }
    };
    let program = program_cell.into_inner().ok_or("no level 1 program")?;
    times.planned = planned;
    times.emitted = emitted;
    times.pieces = npieces;
    times.waves_before_base = waves;
    times.wave_secs_before_base = wave_secs;
    times.execute_tail = (executed - times.base).max(0.0);
    let plan = plan_cell.into_inner().ok_or("no plan")?;

    // Level 1's build: its stacks committed on the card at the base's end
    // (prepared beside phase B under `build_beside`), or prepared and
    // committed now.
    let (first, prepare, cells, committed, cards, settle) = match built_beside {
        Some(built) => built?,
        None => {
            let rounds = level_rounds(&plan);
            let pre = prepare_as_level_bound(
                stop,
                1,
                last,
                family,
                bound_of(binding, &plan),
                |rate, levers| prepare_level_as(&program, rate, levers, rounds),
            )?;
            let (prepare, cells) = ((pre.secs(), pre.prepare_split()), pre.prepared_cells());
            let (settled, settle_secs, trimmed) =
                settle_base_end(settle_late() || super::wlfm_knobs::levels_untrimmed());
            activate_levels_memory(&mut levels_memory, settled.map(|c| c.total))?;
            let build = commit_level(pre, 1)?;
            let committed = card_settle_levels("level 1 committed");
            (
                build,
                prepare,
                cells,
                now(),
                [settled, committed],
                (settle_secs, trimmed),
            )
        }
    };
    times.settle_base_end = Some(settle);
    times.card_pad = levels_pad_held();
    for (at, card) in ["base end", "level 1 committed"].into_iter().zip(cards) {
        if let Some(card) = card {
            times.card.push((at.to_string(), card));
        }
    }
    times.built = committed;
    times.builds.push(LevelBuild {
        place: first.place(),
        prepare: prepare.0,
        prepare_split: prepare.1,
        commit: first.secs().1,
        prefix: first.chip_prefix_secs(),
        cells,
        committed,
    });
    if let Some(r) = resident_now() {
        times.resident.push(("level 1 built", r));
    }
    let mut levels = vec![Level {
        program,
        build: first,
    }];

    // Level 1: fill and prove; then each level over the one below, its
    // program and columns prepared while the one below proves, its stacks
    // committed on the card while its own execution runs.
    let mut proofs: Vec<WlfmProof> = Vec::with_capacity(2);
    // Under the evaluation binding: each level-1 table's reduced claim, read
    // from level 1's proof beside level 2's prove.
    let mut level1_claims: Option<Level1Claims> = None;
    let mut deeper_claims = Vec::new();
    // Read on the driver's thread (a test's override is that thread's).
    let stream_next_on = stream_next();
    std::thread::scope(|scope| -> Result<(), String> {
        let spawn_next = |build: &WlfmBuild, count: usize| {
            let child = child_of_build(&plan, build, count);
            level_more(stop, count, build).then(|| {
                scope.spawn(move || {
                    #[cfg(test)]
                    let _hooks = carried.install();
                    prepare_next(child, family, stop, count + 1, last, greedy_lean_tail)
                })
            })
        };
        // Level `k + 1`'s stacks committed on a thread of their own: the build,
        // when the commit ended, and the card read after it.
        let spawn_commit = |pre: WlfmPrebuild, k: usize| {
            scope.spawn(move || {
                commit_level(pre, k + 1).map(|build| {
                    (
                        build,
                        now(),
                        card_settle_levels(&format!("level {} committed", k + 1)),
                    )
                })
            })
        };
        // Under the knob, level 2 executes beside level 1's prove, its arena
        // landing piece by piece as level 1 opens its groups.
        let mut streamed: Option<std::thread::ScopedJoinHandle<'_, Result<StreamedNext, String>>> =
            None;
        let (piece_tx, piece_rx) = mpsc::channel::<(usize, Vec<LfmWord>)>();
        let mut piece_rx = Some(piece_rx);
        // Under [`commit_next_early`], level 2's prebuild comes back on its
        // own as soon as it exists, to be committed when level 1's prove
        // returns rather than after level 2's fill.
        let mut early_rx: Option<mpsc::Receiver<WlfmPrebuild>> = None;
        let mut early_channel = || {
            commit_next_early_on.then(|| {
                let (tx, rx) = mpsc::sync_channel::<WlfmPrebuild>(1);
                early_rx = Some(rx);
                tx
            })
        };
        // Under [`next_beside`], level 2's thread starts here with its program
        // alone and prepares beside its execution; otherwise its program and
        // preparation run here and its stream waits for both.
        let beside = next_beside_on && stream_next_on && level_more(stop, 1, &levels[0].build);
        let mut next = if beside {
            let child = child_of_build(&plan, &levels[0].build, 1);
            let early_tx = early_channel();
            let rx = piece_rx.take().ok_or("level 2's pieces")?;
            streamed = Some(scope.spawn(move || {
                #[cfg(test)]
                let _hooks = carried.install();
                stream_next_level_beside(
                    child,
                    family,
                    stop,
                    2,
                    last,
                    rx,
                    t0,
                    stream_opts,
                    early_tx,
                    greedy_lean_tail,
                )
            }));
            None
        } else {
            spawn_next(&levels[0].build, 1)
        };
        let (filled, fill) = match execution {
            Level1Ready::Executed(execution, lean) => {
                let t = std::time::Instant::now();
                let filled = super::proof::lfm_fill_executed_parts(
                    &levels[0].program,
                    execution,
                    levels[0].build.artifacts.hasher,
                    executed - execute_from,
                    &Vec::new(),
                    super::wlfm::chip_records(),
                    lean,
                    fill_parts_on,
                );
                let fill = t.elapsed().as_secs_f64();
                times.lean_prefilled = filled.lean_prefilled();
                times.fill_split = super::proof::take_fill_split().unwrap_or_default();
                times.lean_parts = super::proof::take_lean_parts().unwrap_or_default();
                (filled, fill)
            }
            Level1Ready::Filled(filled, fill) => (filled, fill),
        };
        // Level 1's program let go: here, or under the knob on the purge's
        // thread below, beside the prove.
        let t_release = std::time::Instant::now();
        let free_beside_on = free_beside();
        let taken = take_program(&mut levels[0].program, &mut times.sizes);
        let taken = match free_beside_on {
            true => Some(taken),
            false => {
                drop(taken);
                None
            }
        };
        times.release = (t_release.elapsed().as_secs_f64(), free_beside_on);
        // What the execution and the program held, back to the OS on a
        // thread of its own beside the prove.
        let purge_filled = scope.spawn(move || {
            drop(taken);
            crate::alloc_purge::purge_now()
        });
        if let Some(r) = resident_now() {
            times.resident.push(("level 1 filled", r));
        }
        let _ = super::wlfm::take_wlfm_stamps();
        if !beside {
            if stream_next_on
                && let Some(prepared) = next.take()
                && let Some(rx) = piece_rx.take()
            {
                let early_tx = early_channel();
                streamed = Some(
                    scope.spawn(move || stream_next_level(prepared, rx, t0, stream_opts, early_tx)),
                );
            } else {
                drop(piece_rx.take());
            }
        }
        let streaming = streamed.is_some();
        let child = child_of(&plan, &levels[0]);
        let public = filled.public_words().to_vec();
        let pieces = LevelPieces::default();
        let observe = |opened: stark::multilinear_block::GroupOpened<'_, _, _>| {
            if streaming {
                pieces.send(&child, &public, &piece_tx, opened);
            }
        };
        let values = filled
            .chips()
            .map(|chips| chips.upload_values())
            .unwrap_or_default();
        let uploads = multilinear::pinned::upload_sources();
        let t = std::time::Instant::now();
        let proved = super::wlfm::prove_wlfm_traces_observed(
            &levels[0].build,
            filled,
            prefix_check(),
            WlfmProving::Streamed,
            &observe,
        )
        .map_err(|e| format!("level 1: {e}"));
        let level1_proved = now();
        drop(piece_tx);
        let proved = proved?;
        // The points the file carries: level 1's proof replayed against its
        // shape, then its claims against the prover's own level-1 columns at
        // their points, on a thread of its own beside level 2. The columns
        // are moved there (level 1 is proved, and its release drops them)
        // and dropped when the check ends.
        let claims = (binding == Level1Binding::Evaluated).then(|| {
            let shape = levels[0].build.artifacts.without_columns();
            let columns = std::mem::take(&mut levels[0].build.artifacts.evaluated);
            // A test's fault in the prover's own columns, which the check
            // must refuse.
            #[cfg(test)]
            let columns = match columns {
                mut columns if carried.faults_level1_columns() => {
                    corrupt_a_cell_for_test(&mut columns);
                    columns
                }
                columns => columns,
            };
            let proof = proved.clone();
            scope.spawn(move || {
                let from = t0.elapsed().as_secs_f64();
                let claims = super::wlfm::wlfm_reduced_claims(&shape, &proof);
                let replayed = t0.elapsed().as_secs_f64();
                let claims = claims.and_then(|claims| {
                    super::wlfm::check_claims_against_columns(&shape, &columns, &claims)
                        .map(|()| claims)
                });
                drop(columns);
                (claims, from, replayed, t0.elapsed().as_secs_f64())
            })
        });
        proofs.push(proved);
        times.levels.push(LevelClock {
            execute_from,
            executed,
            fill,
            prove: t.elapsed().as_secs_f64(),
            end: level1_proved,
        });
        stamp_uploads(1, uploads, values);
        pieces.finish(2)?;
        // Level 1's card is let go here, then level 2's stacks committed at
        // once ([`commit_next_early`]), beside the end of its execution and
        // its fill; or both after its execution, as without the knob.
        let settled_early = early_rx.is_some();
        let mut early_commit = None;
        if let Some(rx) = early_rx.take() {
            levels[0].build.release_prover_half();
            if let Some(card) = card_settle_levels("level 1 proved") {
                times.card.push(("level 1 proved".to_string(), card));
            }
            // A closed channel is the streamed thread gone without its
            // prebuild: its join below says why.
            if let Ok(pre) = rx.recv() {
                let stats = (pre.secs(), pre.prepare_split(), pre.prepared_cells());
                times.next_commit = Some(NextCommit {
                    from: now(),
                    early: true,
                    joined: None,
                });
                early_commit = Some((spawn_commit(pre, 1), stats));
            }
        }
        let mut streamed_next = match streamed {
            Some(handle) => Some(
                handle
                    .join()
                    .map_err(|_| "level 2's streamed execution panicked".to_string())?
                    .map_err(|e| format!("level 2 streamed: {e}"))?,
            ),
            None => None,
        };
        if streaming {
            let joined = now();
            let next = times.next_commit.get_or_insert_with(NextCommit::default);
            next.joined = Some(joined);
        }
        times
            .stamps
            .push(super::wlfm::take_wlfm_stamps().unwrap_or_default());
        if !settled_early {
            levels[0].build.release_prover_half();
        }
        times.purges[2] = purge_filled.join().ok().flatten();
        if !settled_early && let Some(card) = card_settle_levels("level 1 proved") {
            times.card.push(("level 1 proved".to_string(), card));
        }
        if let Some(r) = resident_now() {
            times.resident.push(("level 1 proved", r));
        }
        let mut k = 1usize;
        let mut prior_claims = None;
        loop {
            let (program, pre, done) = match (streamed_next.take(), next.take()) {
                (Some((program, pre, done)), _) => (program, pre, done),
                (None, Some(handle)) => {
                    let (program, pre, _marks) = handle
                        .join()
                        .map_err(|_| format!("level {}'s preparation panicked", k + 1))??;
                    (program, Some(pre), None)
                }
                (None, None) => break,
            };
            let execute_from = done.as_ref().map_or_else(now, |(_, t)| t.from);
            // Its stacks on the card while its execution runs on the host:
            // committed already ([`commit_next_early`]), or from here.
            let (committer, (prepare, prepare_split, cells)) = match (early_commit.take(), pre) {
                (Some(early), _) => early,
                (None, Some(pre)) => {
                    let stats = (pre.secs(), pre.prepare_split(), pre.prepared_cells());
                    if k == 1 {
                        let next = times.next_commit.get_or_insert_with(NextCommit::default);
                        next.from = now();
                    }
                    (spawn_commit(pre, k), stats)
                }
                (None, None) => {
                    return Err(format!(
                        "level {}'s prebuild was handed on and never committed",
                        k + 1
                    ));
                }
            };
            let (filled, executed, fill) = match done {
                Some((filled, stream)) => {
                    if k == 1 {
                        times.next_stream = Some(stream);
                    } else {
                        times.wrap_stream = Some(stream);
                    }
                    (filled, stream.executed, stream.fill)
                }
                None => {
                    let child = child_of_build(&plan, &levels[k - 1].build, k);
                    let arena = wlfm_leg_arena(&child, &proofs[k - 1])?;
                    let hasher = program.hasher(<BlockFamily as ProofFamily>::SOCKET);
                    let filled =
                        super::wlfm::execute_and_fill_unmerged(&program, &[arena], hasher)?;
                    let (_, fill) = filled.execute_and_fill_secs();
                    (filled, now() - fill, fill)
                }
            };
            let mut program = program;
            let t_release = std::time::Instant::now();
            let release_worker = if k == 1 && free_l2_beside() {
                let taken = take_program(&mut program, &mut times.sizes);
                Some(scope.spawn(move || {
                    let t = std::time::Instant::now();
                    drop(taken);
                    t.elapsed().as_secs_f64()
                }))
            } else {
                release_program(&mut program, &mut times.sizes);
                None
            };
            let release_driver = t_release.elapsed().as_secs_f64();
            let (build, committed, card) = committer
                .join()
                .map_err(|_| format!("level {}'s commit panicked", k + 1))??;
            if let Some(card) = card {
                times
                    .card
                    .push((format!("level {} committed", k + 1), card));
            }
            times.builds.push(LevelBuild {
                place: build.place(),
                prepare,
                prepare_split,
                commit: build.secs().1,
                prefix: build.chip_prefix_secs(),
                cells,
                committed,
            });
            let (stream, sender) = if k == 1 && stream_wrap && level_more(stop, k + 1, &build) {
                let child = child_of_build(&plan, &build, k + 1);
                let (tx, rx) = mpsc::channel();
                let task = scope.spawn(move || {
                    #[cfg(test)]
                    let _hooks = carried.install();
                    stream_next_level_beside(
                        child,
                        family,
                        stop,
                        3,
                        last,
                        rx,
                        t0,
                        stream_opts,
                        None,
                        greedy_lean_tail,
                    )
                });
                (Some(task), Some(tx))
            } else {
                next = spawn_next(&build, k + 1);
                (None, None)
            };
            let values = filled
                .chips()
                .map(|chips| chips.upload_values())
                .unwrap_or_default();
            let uploads = multilinear::pinned::upload_sources();
            let t = std::time::Instant::now();
            let proof = if let Some(tx) = sender {
                let child = child_of_build(&plan, &build, k + 1);
                let public = filled.public_words().to_vec();
                let pieces = LevelPieces::default();
                let proof = super::wlfm::prove_wlfm_traces_observed(
                    &build,
                    filled,
                    prefix_check(),
                    WlfmProving::Streamed,
                    &|opened| pieces.send(&child, &public, &tx, opened),
                );
                drop(tx);
                pieces.finish(k + 2)?;
                proof
            } else {
                super::wlfm::prove_wlfm_traces_as(
                    &build,
                    filled,
                    prefix_check(),
                    WlfmProving::Streamed,
                )
            };
            proofs.push(proof.map_err(|e| format!("level {}: {e}", k + 1))?);
            times.levels.push(LevelClock {
                execute_from,
                executed,
                fill,
                prove: t.elapsed().as_secs_f64(),
                end: now(),
            });
            stamp_uploads(k + 1, uploads, values);
            if k == 1 {
                let worker = release_worker
                    .map(|worker| worker.join().map_err(|_| "level 2's program drop panicked"))
                    .transpose()?;
                times.release_l2 = Some((release_driver, worker));
            }
            times
                .stamps
                .push(super::wlfm::take_wlfm_stamps().unwrap_or_default());
            if let Some(handle) = prior_claims.take() {
                join_level_claims(handle, &mut deeper_claims)?;
            }
            let mut build = build;
            if build.artifacts.prep == WlfmPrep::Digested {
                let shape = build.artifacts.without_columns();
                let columns = std::mem::take(&mut build.artifacts.evaluated);
                let proof = proofs[k].clone();
                prior_claims = Some(scope.spawn(move || {
                    let claims = super::wlfm::wlfm_reduced_claims(&shape, &proof)?;
                    super::wlfm::check_claims_against_columns(&shape, &columns, &claims)?;
                    Ok(claims)
                }));
            }
            levels.push(Level { program, build });
            levels[k].build.release_prover_half();
            if let Some(card) = card_settle_levels(&format!("level {} proved", k + 1)) {
                times.card.push((format!("level {} proved", k + 1), card));
            }
            if let Some(task) = stream {
                streamed_next = Some(
                    task.join()
                        .map_err(|_| "level 3's streamed execution panicked")??,
                );
            }
            k += 1;
        }
        if let Some(handle) = prior_claims {
            join_level_claims(handle, &mut deeper_claims)?;
        }
        if let Some(handle) = claims {
            level1_claims = Some(
                handle
                    .join()
                    .map_err(|_| "level 1's claims' replay panicked".to_string())?,
            );
        }
        Ok(())
    })?;
    let level1_points = match level1_claims {
        None => None,
        Some((claims, from, replayed, checked)) => {
            // After level 2's prove, off the proving clock: the prover's own
            // digest of the replayed claims (checked already against its own
            // columns, beside level 2) against level 2's words.
            let t = std::time::Instant::now();
            let claims = claims.map_err(|e| format!("level 1's claims: {e}"))?;
            // A test's leg digest fault makes level 2's digest wrong on
            // purpose: then the self-check is left out, on the log, so the
            // file reaches the verifier.
            #[cfg(test)]
            let digest_checked = !carried.faults_the_digest();
            #[cfg(not(test))]
            let digest_checked = true;
            let points = if digest_checked {
                level1_points_checked(
                    &levels[0].build.artifacts,
                    claims,
                    proofs.last().ok_or("no last level")?,
                    plan.top_layout().total(),
                )?
            } else {
                eprintln!(
                    "LEVELS LEVEL 1 POINTS: the digest self-check left out (a test's leg digest \
                     fault)"
                );
                claims.into_iter().map(|(point, _)| point).collect()
            };
            let stamp = Level1PointsTimes {
                replay_from: from,
                replay_to: replayed,
                columns_to: checked,
                level2_end: times.levels.get(1).map_or(0.0, |l| l.end),
                check: t.elapsed().as_secs_f64(),
            };
            eprintln!("{}", stamp.line());
            times.level1_points = Some(stamp);
            Some(points)
        }
    };
    let mut digested_points: Vec<_> = level1_points.iter().cloned().collect();
    for (offset, claims) in deeper_claims.into_iter().enumerate() {
        let index = offset + 2;
        let from = plan.top_layout().total() + (index - 1) * super::wlfm_leg::DIGEST_PUBLIC_WORDS;
        digested_points.push(
            level1_points_checked(
                &levels[index - 1].build.artifacts,
                claims,
                proofs.last().ok_or("no last level")?,
                from,
            )
            .map_err(|e| format!("level {index}: {e}"))?,
        );
    }
    if let Some(r) = resident_now() {
        times.resident.push(("levels proved", r));
    }
    // Each level's chains' round form, as built: the base's under the round
    // form, today's otherwise ([`level_rounds`]).
    eprintln!(
        "LEVELS ROUNDS: {:?}",
        levels
            .iter()
            .map(|l| l.build.artifacts.rounds)
            .collect::<Vec<_>>()
    );
    // What the levels freed, back to the OS before the next block's base.
    times.purges[1] = crate::alloc_purge::purge_now();
    Ok(LevelsRun {
        base_proof,
        base_stamps,
        plan,
        levels,
        proofs,
        times,
        level1_points,
        digested_points,
    })
}

fn join_level_claims(
    handle: std::thread::ScopedJoinHandle<'_, Result<Vec<super::wlfm::ReducedPrefix>, String>>,
    claims: &mut Vec<Vec<super::wlfm::ReducedPrefix>>,
) -> Result<(), String> {
    claims.push(handle.join().map_err(|_| "digested replay panicked")??);
    Ok(())
}

/// Level 1's points for the file, from its tables' reduced claims
/// ([`super::wlfm::wlfm_reduced_claims`]), once the prover's own columns
/// digest of those claims ([`super::wlfm::digested_columns_digest`]) is the
/// one the last level published after the block's `top` words: a prover
/// whose two halves disagree refuses before it writes a file.
fn level1_points_checked(
    level1: &super::wlfm::WlfmArtifacts,
    claims: Vec<super::wlfm::ReducedPrefix>,
    last: &WlfmProof,
    top: usize,
) -> Result<Vec<Vec<crate::tables::types::FEE>>, String> {
    let tables = level1.digested_tables();
    if claims.len() != tables.len() {
        return Err(format!(
            "level 1's replay settled {} claims for {} tables",
            claims.len(),
            tables.len()
        ));
    }
    let entries: Vec<super::wlfm::DigestedTable<'_>> = tables
        .iter()
        .zip(&claims)
        .map(
            |(&(table, num_vars, _), (point, values))| super::wlfm::DigestedTable {
                table,
                num_vars,
                point,
                values,
            },
        )
        .collect();
    let digest = super::wlfm::digested_columns_digest(level1.family, &level1.program_id, &entries)?;
    let published: Vec<LfmWord> = last
        .public_words
        .get(top..top + super::wlfm_leg::DIGEST_PUBLIC_WORDS)
        .ok_or("the last level publishes no columns digest")?
        .iter()
        .map(|(_, w)| *w)
        .collect();
    if super::wlfm::digest_words(&digest) != published {
        return Err(
            "the last level's columns digest is not the one level 1's proof gives: the file \
             would be refused"
                .into(),
        );
    }
    Ok(claims.into_iter().map(|(point, _)| point).collect())
}
