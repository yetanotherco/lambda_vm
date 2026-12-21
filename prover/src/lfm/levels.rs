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
//! the statement) and the level below's artifacts: a verifier derives them
//! all and checks only the last proof
//! ([`verify_blake3_block_compression`]); each level below is checked by the
//! one above it, in-guest. A proof is read only to fill the next level's
//! arena — the witness.
//!
//! Level 1's instruction columns are bound by evaluation ([`check_stop`]):
//! level 2 publishes a digest of level 1's tables' points and claimed prefix
//! values, the file carries the points, and the verifier evaluates its own
//! derived columns there and feeds their digest to the last proof as its
//! public input, committing nothing.
//!
//! # The format is a constant
//!
//! Every level proves at [`LEVEL_RATE`] with BLAKE3. The in-guest verifier
//! replays BLAKE3 using the lean tables and the original W-LFM file geometry.

use super::LfmWord;
use super::compiler::LfmProgram;
use super::last_level::{LastLevel, ProofCompression};
use super::merkle_cap::CapMux;
use super::verifier_key::KeyMode;
use super::verify_stamps::{self, Lap};
use super::whir_block::{PreparedRootsFrom, WhirBlockPlan, top_claims};
use super::wlfm::{
    StackPlace, WlfmArtifacts, WlfmBuild, WlfmLevers, WlfmPrebuild, WlfmPrep, WlfmProof,
    WlfmProving, WlfmRate, prepare_wlfm_rounds, verify_wlfm,
};
#[cfg(test)]
use super::wlfm_leg::levels_leg_program;
use super::wlfm_leg::{WlfmChild, levels_leg_program_marked, wlfm_leg_arena};
use crate::block_whir::cluster::stages::Clock;
use crate::zf_format::ZfFormat;
use stark::proof::options::BaseFormat;
use std::sync::{
    Mutex,
    atomic::{AtomicBool, Ordering},
    mpsc,
};
#[cfg(test)]
use {
    super::whir_block::block_leaf_arena, super::wlfm::prove_wlfm_traces_as,
    crate::block_whir::BlockWhirProof,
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

/// Whether the levels' prover runs its prefix self-check: in a debug build, or
/// when `LAMBDA_VM_TRACE` lists `prefix-check`; not in a release prove. It is the
/// prover checking itself and nothing more. The verifier binds every table's
/// preprocessed prefix itself: level 1's through the digest of its own
/// derived columns at the file's points, the last proof's public input, and
/// the last level's by evaluating its own. So a prefix the check would have
/// caught only makes a proof the verifier rejects, never one it accepts.
/// Off, a release prove saves the check's pass over every prefix; the prover
/// still checks level 1's claimed prefix values against its own columns at
/// their points, beside level 2 ([`super::wlfm::check_claims_against_columns`]).
pub fn prefix_check() -> bool {
    if cfg!(debug_assertions) {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| math::trace::on("prefix-check"))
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

/// ★ Level 1's instruction columns are bound by evaluation: level 1 commits
/// no prepared stack ([`WlfmPrep::Digested`]); its instruction columns are
/// still committed, as the leading columns of each table's trace, and opened
/// in-guest by level 2 with the rest of the trace. Each digested level's
/// parent publishes a digest of its tables' reduced points and its prefixes'
/// claimed values after the block's words, the file carries the points, and
/// the verifier evaluates its own derived columns there and takes their
/// digest as the last proof's public input. The chain needs a level above
/// level 1 to publish the digest: two to [`MAX_LEVELS`] levels, or a wrap. A
/// refusal costs completeness only.
pub fn check_stop(stop: LevelStop) -> Result<(), String> {
    if !matches!(
        stop,
        LevelStop::Levels(2..=MAX_LEVELS) | LevelStop::Wrap { polys: 1.. }
    ) {
        return Err(format!(
            "level 1 bound by evaluation needs 2..={MAX_LEVELS} levels or a wrap: {stop:?}"
        ));
    }
    Ok(())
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
pub fn level_levers() -> WlfmLevers {
    WlfmLevers::DEFAULT
}

/// The levers level `index` (from 1) proves under: every level's, or the
/// last level's own ([`LastLevel::levers`]) when it is the last.
pub fn levers_for(last: LastLevel, is_last: bool) -> WlfmLevers {
    if is_last {
        last.levers()
    } else {
        level_levers()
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

/// Checks the last-level settings against the supported formats.
pub fn check_last_level_format(last: LastLevel) -> Result<(), String> {
    if !last.is_tested() {
        return Err(format!(
            "the last level's format ({last}) has not been proved end to end: every lever off, \
             every lever on or one lever alone"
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

/// ★ A level chain's KIND (design `D-ROUTE2-CLOSING-fable` D-b): what binds each level and which
/// keyed cuts it takes. A verifier constant of the chain: level 1's from the plan (and, for the
/// fixed chain, the key), each later level's from its child's artifacts ([`Self::after`]); never
/// read from the environment or a proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ChainKind {
    /// Today's chain, bound to the statement `id`: every non-last level digested
    /// ([`WlfmPrep::Digested`]), the last evaluated with its identity bound
    /// ([`WlfmPrep::EvaluatedBound`]); the keyed cuts ([`level_cuts`]).
    Bound(multilinear::whir_commit::Commitment),
    /// Route 2's fixed chain: every non-last level on one closing stack ([`WlfmPrep::Closing`]:
    /// its identity holds its own roots, no statement), the last evaluated
    /// ([`WlfmPrep::Evaluated`]); the keyed cuts ([`level_cuts`]). The statement is bound only
    /// through the published words (ruling D-a).
    FixedClosing,
    /// The same inner chain with a separate opening of the final instruction prefix.
    FixedClosingHost,
    /// ★ Design B change U ([`super::designb_tier`], feature `tier-key`): the levels above a
    /// digested level 1. Every non-last level on one closing stack ([`WlfmPrep::Closing`]), the
    /// last host-verified on its closing roots ([`WlfmPrep::ClosingHost`]); the keyed cuts and
    /// today's chain's lean tails and wrap rule; level 1's identity reaches them as published
    /// cells, so each level is a function of level 1's tier alone.
    TierClosing,
    /// The tests' unbound chain: [`levers_for`]'s, no cut.
    Unbound,
}

impl ChainKind {
    fn is_fixed(self) -> bool {
        matches!(self, Self::FixedClosing | Self::FixedClosingHost)
    }

    fn with_committed_final(self, committed: bool) -> Self {
        if committed && self.is_fixed() {
            Self::FixedClosingHost
        } else {
            self
        }
    }

    /// The statement a bound chain's levels are bound to.
    pub(crate) fn statement(self) -> Option<multilinear::whir_commit::Commitment> {
        match self {
            Self::Bound(id) => Some(id),
            Self::FixedClosing | Self::FixedClosingHost | Self::TierClosing | Self::Unbound => None,
        }
    }

    /// The kind of the level above a level whose artifacts are `child`: bound to the child's
    /// statement when it is bound; the fixed chain when the child is on a closing stack (only the
    /// fixed chain prepares one, [`levers_bound`]); otherwise unbound.
    ///
    /// Under design B change U ([`super::designb_tier::TIER_KEY`]) the level above a digested level
    /// and above a closing level is [`Self::TierClosing`]: route 2's fixed chain is refused in
    /// such a build ([`fixed_statement_decision`]), so a closing level is a tier chain's.
    pub(crate) fn after(child: &super::wlfm::WlfmArtifacts) -> Self {
        if super::designb_tier::TIER_KEY
            && matches!(child.prep, WlfmPrep::Digested | WlfmPrep::Closing)
        {
            return Self::TierClosing;
        }
        match child.bound {
            Some(id) => Self::Bound(id),
            None if child.prep == WlfmPrep::Closing => Self::FixedClosing,
            None => Self::Unbound,
        }
    }
}

impl From<Option<multilinear::whir_commit::Commitment>> for ChainKind {
    /// A statement's id: today's chain; none: the unbound chain.
    fn from(bound: Option<multilinear::whir_commit::Commitment>) -> Self {
        bound.map_or(Self::Unbound, Self::Bound)
    }
}

/// Level 1's chain kind for `plan`: route 2's fixed chain when the plan's level 1 is the fixed
/// leaf ([`WhirBlockPlan::r2_fixed`]), else today's chain, bound to the plan's statement. The leaf
/// and the chain follow ONE decision ([`fixed_plan_decision`]): the file version follows the run's
/// chain ([`LevelsRun::is_fixed`]).
pub(crate) fn level1_kind(plan: &WhirBlockPlan) -> ChainKind {
    if plan.r2_fixed() {
        ChainKind::FixedClosing
    } else {
        ChainKind::Bound(*plan.id())
    }
}

/// Whether a block proof is asked for on route 2's fixed chain: an explicit request of the
/// caller (`cli prove --fixed`, [`prove_blake3_block_compression_fixed`]), never an environment
/// word.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FixedRequest {
    /// Today's chain and file (version [`super::last_level::LAST_FILE_VERSION_COMPRESSION`]).
    #[default]
    Off,
    /// The fixed chain and file when the statement is eligible, else today's, with one line
    /// saying why.
    Prefer,
    /// The fixed chain and file, or an error before level 1 when the statement is not eligible.
    Require,
    /// Require route 2 with a separate final prefix opening.
    RequireCommitted,
}

/// The fixed route's eligibility of a plan derived for it ([`PreparedRootsFrom::GivenFixed`]):
/// route 2 governs the statement in the fixed leaf mode (its rules, the output pin and the call
/// kinds among them), the statement is within the fixed file's cap and its output is the fixed
/// output's size. ONE decision, made before level 1, selects the leaf, the chain and the file.
pub(crate) fn fixed_plan_decision(
    plan: &WhirBlockPlan,
    statement: crate::block_whir::BlockStatement<'_>,
) -> Result<(), String> {
    fixed_statement_decision(plan.r2_fixed(), statement)
}

/// [`fixed_plan_decision`] once governance has answered (`governed`: the plan's level 1 is the
/// fixed leaf).
pub(crate) fn fixed_statement_decision(
    governed: bool,
    statement: crate::block_whir::BlockStatement<'_>,
) -> Result<(), String> {
    if super::designb_tier::TIER_KEY {
        return Err(
            "route 2's fixed chain is not in a design B change U build (feature tier-key): \
             its closing levels would read as a tier chain's"
                .into(),
        );
    }
    if !governed {
        return Err("route 2 does not govern this statement (its reason is above)".into());
    }
    if statement.public_output.len() != FIXED_OUTPUT_BYTES {
        return Err(format!(
            "the output is {} bytes, the fixed route's is {FIXED_OUTPUT_BYTES}",
            statement.public_output.len()
        ));
    }
    for &[id, _] in statement.call_tables {
        let has_record = crate::call_tables::CallTable::from_id(id)
            .is_some_and(|kind| crate::block_whir::slot_plan::RECORD_KINDS.contains(&kind.name()));
        if !has_record {
            return Err(format!("call kind {id} has no slot in the fixed key"));
        }
    }
    super::levels_file::fixed_statement_capped(&statement.to_owned())
}

/// Route 2 pair, piece 5: the FIXED level-1 plan of a pair's merged statement ([`fixed_level_plan`]
/// under [`FixedRequest::Require`], the coordinator's one decision); the worker makes its groups'
/// words under it.
pub(crate) fn pair_fixed_plan(
    program: crate::block_whir::BlockProgram<'_>,
    opts: &crate::ProofOptions,
    format: &crate::block_whir::BlockFormat,
    statement: crate::block_whir::BlockStatement<'_>,
    roots: &[crate::block_whir::PreparedRoots],
) -> Result<WhirBlockPlan, String> {
    fixed_level_plan(
        program,
        opts,
        format,
        statement,
        roots,
        FixedRequest::Require,
    )
    .map_err(|why| format!("route 2 pair: {why}"))
}

/// The fixed route's output size (the ethrex guest's block output).
pub(crate) const FIXED_OUTPUT_BYTES: usize = 192;

#[cfg(test)]
thread_local! {
    /// Piece 1's mutant: on this thread, the keyed cuts follow today's rule (a statement-bound
    /// chain only), so the fixed chain takes none.
    pub(crate) static CUTS_ON_STATEMENT_ONLY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The levers level `index` proves under, the last when `is_last`, in a chain of kind `kind`
/// ([`ChainKind`]): its binding ([`levers_bound_uncut`]) and its keyed cuts, [`level_cuts`] for
/// today's chain and the fixed chain alike (D-b: cost only; the identity folds the shape), none
/// for the unbound chain.
pub(crate) fn levers_bound(
    last: LastLevel,
    kind: impl Into<ChainKind>,
    index: usize,
    is_last: bool,
) -> WlfmLevers {
    let kind = kind.into();
    let levers = levers_bound_uncut(last, kind, is_last);
    // Design B1: today's chain's digested level 1 takes its send counts as witness.
    let witness_mult = level1_witness_mult(kind, index, is_last, levers.prep);
    #[cfg(test)]
    let statement_only = CUTS_ON_STATEMENT_ONLY.with(std::cell::Cell::get);
    #[cfg(not(test))]
    let statement_only = false;
    let cut = match kind {
        ChainKind::Bound(_) | ChainKind::TierClosing => true,
        ChainKind::FixedClosing | ChainKind::FixedClosingHost => !statement_only,
        ChainKind::Unbound => false,
    };
    WlfmLevers {
        cuts: if cut {
            level_cuts(index)
        } else {
            super::wlfm::ChipCuts::NONE
        },
        witness_mult,
        ..levers
    }
}

/// ★ Design B1: every level of today's (statement-bound, evaluated) chain takes every `LfmMem`
/// send count as the prover's committed column ([`super::wlfm::WlfmLevers::witness_mult`]): level
/// 1, the upper levels, the join and the last level alike ([`level1_witness_mult`]). A verifier
/// constant of the format; `false` is the format before design B, byte for byte. Every builder of
/// such a level reserves the sink under the same rule (the leaf, the legs, the cluster join).
/// Under the BLAKE2b features only in design B's 160-bit build ([`SEC160_WITNESS_MULT`]), whose
/// `B2L_HEAD` send slots the validator counts (`validator::send_slots`); `blake2b-256` and the
/// 160-bit build without design B keep their send counts as program text.
pub(crate) const LEVEL1_WITNESS_MULT: bool =
    !cfg!(any(feature = "blake2b-256", feature = "blake2b-320")) || SEC160_WITNESS_MULT;

/// ★ FORMAT: whether the 160-bit suite (`blake2b-320`) takes witness multiplicities: in design B's
/// build (`canon-tiers`) alone, where the release key's level-1 bodies leave the counts out, so the
/// columns digest must too. A verifier constant; its files take versions of their own
/// ([`super::last_level::LAST_FILE_VERSION_SEC160_WM`]) and refuse the ones before by name.
pub(crate) const SEC160_WITNESS_MULT: bool =
    cfg!(all(feature = "blake2b-320", feature = "canon-tiers"));

/// Whether today's chain's level 1 is under witness multiplicities ([`LEVEL1_WITNESS_MULT`]).
pub(crate) const fn level1_witness_mult_on() -> bool {
    LEVEL1_WITNESS_MULT
}

/// The witness-multiplicity lever of level `index` of a chain of `kind` bound per `prep`: on for
/// EVERY level of a statement-bound chain whose columns the verifier evaluates (`Evaluated`,
/// `Digested`, `EvaluatedBound`: level 1, every upper level, the join and the last level; `index`
/// and `is_last` do not enter), in a build where [`level1_witness_mult_on`]; off for the fixed
/// chain, the unbound chain and a prepared-stack binding.
fn level1_witness_mult(kind: ChainKind, index: usize, is_last: bool, prep: WlfmPrep) -> bool {
    // PoC (review B2): every level of today's chain, the last included.
    let _ = (index, is_last);
    matches!(kind, ChainKind::Bound(_)) && prep.is_evaluated() && level1_witness_mult_on()
}

/// The keyed per-family cuts of a bound (block) chain's level `index` (from 1): route 2's
/// ([`super::wlfm::ChipCuts::route2_level`]) under its slot groups
/// ([`crate::block_whir::ROUTE2_SLOT_GROUPS`]), else none. A verifier constant of the level.
pub(crate) fn level_cuts(index: usize) -> super::wlfm::ChipCuts {
    if crate::block_whir::ROUTE2_SLOT_GROUPS {
        super::wlfm::ChipCuts::route2_level(index)
    } else {
        super::wlfm::ChipCuts::NONE
    }
}

/// The lean tail log of a block chain's level `index` (from 1): route 2's level 1 consolidates each
/// lean family's remainder below 2^[`super::b3l_tables::ROUTE2_L1_TAIL_LOG`] ([`super::b3l_tables::B3lShape`]),
/// else the format's. Every program of level 1 takes it from here: the block plan's leaf and
/// closed-block programs (the prover's and the verifier's) and the pieces' derivation.
pub(crate) fn level_lean_tail(index: usize) -> Option<u32> {
    (crate::block_whir::ROUTE2_SLOT_GROUPS && index == 1)
        .then_some(super::b3l_tables::ROUTE2_L1_TAIL_LOG)
}

/// ★ The lean tail log of level `index` (from 1) of a chain of `kind`, a verifier constant of the
/// level: route 2's fixed chain ([`ChainKind::FixedClosing`]) cuts every level from
/// [`FIXED_DEPTH3_LEVEL`] on at [`super::b3l_tables::ROUTE2_FIXED_UPPER_TAIL_LOG`] (each lean
/// family's remainder below 2^16 in one padded chunk: fewer tables in the final, 24 B a column of
/// each); every other level takes [`level_lean_tail`] (today's chain and the fixed chain's levels 1
/// and 2 unchanged). ONE function: [`next_program`] applies it to every level program above level
/// 1, so the prover's chain driver, the key build and the key loader's re-derivation
/// ([`fixed_chain`]) make the same program, and the depth-3 guard ([`fixed_depth3_fits`]) reads
/// the level prepared from that program: the layout it bounds is the one the proof has.
///
/// The fixed chain's rule does not read the slot grouping ([`crate::block_whir::ROUTE2_SLOT_GROUPS`],
/// a level-1 matter, off under `blake2b-320` until the 160-bit leaf is ported): a closing chain's
/// upper levels are leg programs, the same under either grouping.
pub(crate) fn chain_lean_tail(kind: ChainKind, index: usize) -> Option<u32> {
    match kind {
        kind if kind.is_fixed() && index >= FIXED_DEPTH3_LEVEL => {
            Some(super::b3l_tables::ROUTE2_FIXED_UPPER_TAIL_LOG)
        }
        // PoC (design B full): today's chain's upper levels keep level_lean_tail. The 2^16 tail
        // (int2-poc) together with canon-tiers pushed the two-card level 3 past the c4 wrap
        // bound (4 levels, +0.5-0.8 s); either alone keeps 3 levels, canon-tiers alone is faster.
        _ => level_lean_tail(index),
    }
}

/// Closing chain piece 0 (plan only): level 1's table heights (variables) and group sizes under
/// the fixed chain's levers ([`ChainKind::FixedClosing`]), from `plan`'s closed program alone (no
/// column, no proof): the shape a level-2 class is keyed by.
#[cfg(test)]
pub(crate) fn fixed_level1_shape(plan: &WhirBlockPlan) -> Result<(Vec<u8>, Vec<usize>), String> {
    let program = plan.closed_block_program()?;
    let levers = levers_bound(DEFAULT_BLOCK_LAST, ChainKind::FixedClosing, 1, false);
    let shape = super::wlfm::wlfm_shape(
        &super::wlfm::ProgramRows::of(&program),
        level_rate(),
        &levers,
        level_rounds(plan),
        super::wlfm::chunk_log(),
    )?;
    Ok((shape.table_num_vars, shape.sizes))
}

/// [`levers_bound`] before its keyed cuts.
fn levers_bound_uncut(last: LastLevel, kind: ChainKind, is_last: bool) -> WlfmLevers {
    // Compression 3's own query grind is design W's ([`super::last_level::W_LAST_GRIND`]): the
    // fixed chain of the same profile keeps the format's.
    let last = LastLevel {
        grind: last.grind.filter(|_| !kind.is_fixed()),
        ..last
    };
    match kind {
        // Design B change U: one closing stack a level, the last host-verified on its roots.
        ChainKind::TierClosing if !is_last => WlfmLevers {
            prep: WlfmPrep::Closing,
            ..level_levers()
        },
        // Feature `tier-eval`: the last level as the format's last (evaluated by the host, its
        // identity its program's: no statement is bound).
        ChainKind::TierClosing if super::designb_tier::TIER_LAST_EVALUATED => {
            levers_for(last, true)
        }
        ChainKind::TierClosing => WlfmLevers {
            prep: WlfmPrep::ClosingHost,
            ..levers_for(last, true)
        },
        ChainKind::Bound(_) if !is_last => WlfmLevers {
            prep: WlfmPrep::Digested,
            ..level_levers()
        },
        // The fixed chain's non-last levels on ONE closing stack each (the G2 form).
        kind if kind.is_fixed() && !is_last => WlfmLevers {
            prep: WlfmPrep::Closing,
            ..levers_for(last, is_last)
        },
        // Lane 125 (160-bit suite): the fixed chain's LAST level commits its instruction prefix on
        // one closing stack too, verified by the host against the key's closing roots
        // ([`WlfmPrep::ClosingHost`]): the verifier holds no column and derives none.
        ChainKind::FixedClosingHost => WlfmLevers {
            prep: WlfmPrep::ClosingHost,
            ..levers_for(last, is_last)
        },
        _ => {
            let levers = levers_for(last, is_last);
            match levers.prep {
                // The last level of a digested chain: the host evaluates its
                // columns, and its identity is bound to the same statement.
                WlfmPrep::Evaluated if matches!(kind, ChainKind::Bound(_)) => WlfmLevers {
                    prep: WlfmPrep::EvaluatedBound,
                    ..levers
                },
                _ => levers,
            }
        }
    }
}

/// PoC only (G2, never merged): `ZF_POC_PLAN=1`: the chain's level plans
/// derived from level 1's build, each next level's program emitted over the
/// one below's shape and built with its stacks committed on the host, no
/// proof: per level its binding, rows, groups, polynomials per group and
/// whether it takes the wrap.
fn poc_plan_chain(
    plan: &WhirBlockPlan,
    level1: &WlfmBuild,
    stop: LevelStop,
    last: LastLevel,
    greedy_lean_tail: bool,
) -> Result<(), String> {
    let print = |index: usize, a: &WlfmArtifacts| -> Result<(), String> {
        let rows: u64 = a.table_num_vars.iter().map(|&v| 1u64 << v).sum();
        let shapes = a.stacked_shapes(&a.airs())?;
        let layouts = crate::multilinear_prove::stacks(&shapes, &a.sizes, &a.config)
            .map_err(|e| format!("{e:?}"))?
            .0;
        let polys: Vec<usize> = layouts.iter().map(|l| l.num_polys()).collect();
        let stack_polys: Vec<usize> = a.stacks.iter().map(|s| s.layout.num_polys()).collect();
        let (wrap2, wrap4) = (
            fits_wrap(a, last.rate, 2).unwrap_or(false),
            fits_wrap(a, last.rate, 4).unwrap_or(false),
        );
        println!(
            "G2 PLAN level {index}: prep {:?} rows {rows} tables {} groups {} polys {polys:?} prepared stacks {stack_polys:?} fits_wrap(2) {wrap2} fits_wrap(4) {wrap4}",
            a.prep,
            a.table_num_vars.len(),
            a.sizes.len(),
        );
        Ok(())
    };
    print(1, &level1.artifacts)?;
    let mut child = child_of_build(plan, level1, 1);
    for index in 2..=MAX_LEVELS {
        let (program, _) = next_program(&child, index, greedy_lean_tail)?;
        let rounds = child.artifacts.rounds;
        let bound = ChainKind::after(&child.artifacts);
        let _canon =
            super::wlfm::canon_tiers::level_rows(super::wlfm::ProgramRows::of(&program), rounds);
        let pre = prepare_as_level_bound(stop, index, last, bound, |rate, levers| {
            prepare_level_as(&program, rate, levers, rounds)
        })?;
        let build = pre.commit(StackPlace::Host)?;
        print(index, &build.artifacts)?;
        if !level_more(stop, index, &build) {
            println!("G2 PLAN levels {index}");
            return Ok(());
        }
        child = child_of_build(plan, &build, index);
    }
    Err(format!("G2 PLAN: no last level in {MAX_LEVELS}"))
}

/// Closing chain piece 6 (a): route 2's fixed chain of one statement, derived as the key builder
/// and the key's loader derive it. Level 1's plan in the route-2 leaf mode by argument
/// ([`PreparedRootsFrom::KeyBuild`]: no environment word selects it), level 1 under the
/// [`ChainKind::FixedClosing`] kind (not [`level1_kind`], which follows the plan's leaf), every
/// level's stacks committed on the host, each next level emitted over the one below to the wrap
/// of `compression`'s stop. No proof.
pub(crate) struct FixedChain {
    /// The compression the chain ended in ([`chain_compression`]: compression 5 or, selected at
    /// level 4, [`ProofCompression::FiveWide`]).
    pub compression: ProofCompression,
    pub plan: WhirBlockPlan,
    /// Each level's identity and its closing (prepared) roots, from level 1.
    pub levels: Vec<(
        multilinear::whir_commit::Commitment,
        Vec<multilinear::whir_commit::Commitment>,
    )>,
    /// The last level's artifacts (its columns held: the host evaluates them).
    pub last: WlfmArtifacts,
    /// Lane 125: the level below the last, shape only ([`WlfmArtifacts::without_columns`]): what
    /// the last level's program is emitted over ([`fixed_last_from_prev`]).
    pub prev: Option<WlfmArtifacts>,
}

/// ★ Lane 125: the fixed chain's LAST level (level `index`) from the level below it alone, as
/// [`fixed_chain`] builds it: the W-leg over `prev` (a closing level's shape-only artifacts, its
/// stated public word count and cap check), prepared under the chain's own stop and levers at
/// `compression`. No lower level is derived. `Err` when the level so built is not the chain's last.
pub(crate) fn fixed_last_from_prev(
    prev: WlfmArtifacts,
    num_public_words: usize,
    cap_mux: Option<super::merkle_cap::CapMux>,
    index: usize,
    compression: ProofCompression,
) -> Result<WlfmArtifacts, String> {
    if prev.prep != WlfmPrep::Closing || ChainKind::after(&prev) != ChainKind::FixedClosing {
        return Err("the fixed chain's last level is emitted over a closing level".into());
    }
    let (stop, last) = (compression.stop(), compression.last());
    let rounds = prev.rounds;
    let child = WlfmChild {
        artifacts: prev,
        num_public_words,
        cap_mux,
    };
    let (program, _) = next_program(&child, index, false)?;
    let _canon =
        super::wlfm::canon_tiers::level_rows(super::wlfm::ProgramRows::of(&program), rounds);
    let pre = prepare_as_level_bound(
        stop,
        index,
        last,
        ChainKind::FixedClosing,
        |rate, levers| prepare_level_packs_as(&program, rate, levers, rounds, false, false),
    )?;
    let build = pre.commit(StackPlace::Host)?;
    if level_more(stop, index, &build) {
        return Err(format!("the fixed chain's level {index} is not its last"));
    }
    Ok(build.artifacts)
}

#[cfg(test)]
pub(crate) fn fixed_chain(
    elf: &[u8],
    format: &crate::block_whir::BlockFormat,
    statement: crate::block_whir::BlockStatement<'_>,
    compression: ProofCompression,
) -> Result<FixedChain, String> {
    fixed_chain_with_final(elf, format, statement, compression, false)
}

pub(crate) fn fixed_chain_with_final(
    elf: &[u8],
    format: &crate::block_whir::BlockFormat,
    statement: crate::block_whir::BlockStatement<'_>,
    compression: ProofCompression,
    committed: bool,
) -> Result<FixedChain, String> {
    let options = super::proof::block_base_options_under(&format.zf);
    let plan = level_plan_with(
        elf.into(),
        &options,
        format,
        statement,
        PreparedRootsFrom::KeyBuild,
        None,
        false,
    )?;
    if !plan.has_route2_leaf() {
        return Err("the fixed chain: route 2 does not govern this statement".into());
    }
    let (program, _, _) = plan.closed_block_program_marked_timed(true)?;
    // A test's inadmissible level 1 (the validator's load-bearing test).
    #[cfg(test)]
    let program = if FIXED_L1_INADMISSIBLE_FOR_TEST.with(std::cell::Cell::get) {
        inadmissible_for_test(program)
    } else {
        program
    };
    fixed_level1_admitted(&program)?;
    let (stop, last) = (compression.stop(), compression.last());
    let record = |b: &WlfmBuild| {
        (
            b.artifacts.program_id,
            b.artifacts
                .stacks
                .iter()
                .flat_map(|s| s.roots.iter().copied())
                .collect::<Vec<_>>(),
        )
    };
    let rounds = level_rounds(&plan);
    let _canon =
        super::wlfm::canon_tiers::level_rows(super::wlfm::ProgramRows::of(&program), rounds);
    let pre = prepare_as_level_bound(stop, 1, last, ChainKind::FixedClosing, |rate, levers| {
        prepare_level_packs_as(&program, rate, levers, rounds, false, false)
    })?;
    let mut build = pre.commit(StackPlace::Host)?;
    let mut levels = vec![record(&build)];
    for index in 2..=MAX_LEVELS {
        let child = child_of_build(&plan, &build, index - 1);
        let (program, _) = next_program(&child, index, false)?;
        let rounds = child.artifacts.rounds;
        let kind = ChainKind::after(&child.artifacts);
        if kind != ChainKind::FixedClosing {
            return Err(format!(
                "the fixed chain: level {} is not a closing level",
                index - 1
            ));
        }
        let kind = kind.with_committed_final(committed);
        let _canon =
            super::wlfm::canon_tiers::level_rows(super::wlfm::ProgramRows::of(&program), rounds);
        let pre = prepare_as_level_bound(stop, index, last, kind, |rate, levers| {
            prepare_level_packs_as(&program, rate, levers, rounds, false, false)
        })?;
        let prev = child.artifacts;
        build = pre.commit(StackPlace::Host)?;
        levels.push(record(&build));
        if !level_more(stop, index, &build) {
            return Ok(FixedChain {
                compression: chain_compression(compression, &build.artifacts),
                plan,
                levels,
                last: build.artifacts,
                prev: Some(prev),
            });
        }
    }
    Err(format!("the fixed chain: no last level in {MAX_LEVELS}"))
}

/// Tests only (F4): the fixed chain's level-1 artifacts for `statement`, built as
/// [`fixed_chain`] builds them (the same plan, program, rounds and levers; the closing stack
/// committed on the host).
#[cfg(test)]
pub(crate) fn fixed_level1_artifacts(
    elf: &[u8],
    format: &crate::block_whir::BlockFormat,
    statement: crate::block_whir::BlockStatement<'_>,
    compression: ProofCompression,
) -> Result<WlfmArtifacts, String> {
    let options = super::proof::block_base_options_under(&format.zf);
    let plan = level_plan_with(
        elf.into(),
        &options,
        format,
        statement,
        PreparedRootsFrom::KeyBuild,
        None,
        false,
    )?;
    let (program, _, _) = plan.closed_block_program_marked_timed(true)?;
    let (stop, last) = (compression.stop(), compression.last());
    let rounds = level_rounds(&plan);
    let _canon =
        super::wlfm::canon_tiers::level_rows(super::wlfm::ProgramRows::of(&program), rounds);
    let pre = prepare_as_level_bound(stop, 1, last, ChainKind::FixedClosing, |rate, levers| {
        prepare_level_packs_as(&program, rate, levers, rounds, false, false)
    })?;
    Ok(pre.commit(StackPlace::Host)?.artifacts)
}

/// Route 2's fixed chain, final reviews M1 (Fable): level 1's program through the admission
/// validator (write-once, read-after-write, acyclicity, bounded multiplicities, arenas, groups), as
/// today's verifier validates every level. Levels 2 on are validated where they are emitted
/// (`next_program` ends in `finish_program`); level 1 comes unvalidated from
/// `closed_block_program_marked_timed`, a prover's call, so the fixed chain validates it here: at
/// the key build and at every load, before anything is committed from it.
pub(crate) fn fixed_level1_admitted(program: &LfmProgram) -> Result<(), String> {
    super::validator::validate_at_once(program)
        .map_err(|e| format!("the fixed chain: level 1's program is not admissible: {e:?}"))
}

#[cfg(test)]
thread_local! {
    /// Tests only: on this thread, [`fixed_chain`]'s level 1 is replaced by an inadmissible one
    /// ([`inadmissible_for_test`]) before the validator.
    pub(crate) static FIXED_L1_INADMISSIBLE_FOR_TEST: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// Tests only: `program` compiled again with the first read address's write multiplicity one more
/// than its reads (the validator's check 4), its instructions and shape unchanged: a program the
/// admission validator refuses.
#[cfg(test)]
pub(crate) fn inadmissible_for_test(program: LfmProgram) -> LfmProgram {
    let mut read_counts = vec![0u64; program.num_addrs as usize];
    let mut reads = Vec::new();
    for i in &program.instrs {
        reads.clear();
        i.reads_into(&mut reads);
        for a in &reads {
            read_counts[a.0 as usize] += 1;
        }
    }
    if let Some(count) = read_counts.iter_mut().find(|c| **c > 0) {
        *count += 1;
    }
    super::compiler::compile(super::builder::LfmProgramSource {
        instrs: program.instrs.clone(),
        num_addrs: program.num_addrs,
        read_counts,
        arena_schema: program.arena_schema.clone(),
        public_len: program.public_len,
    })
}

/// N6 (D-ROUTE2-FIXED-ADMISSION section 4, the file line): the first level that may take the
/// wrap, a verifier constant of the chain kind: level 2 for today's chain (unchanged), level 3 for
/// route 2's fixed chain (its level 2 is a closing level). The fixed chain wraps at level 3 only
/// under the depth-3 guard ([`fixed_depth3_fits`]); otherwise at level 4, as before.
pub(crate) fn wrap_min_level(kind: ChainKind) -> usize {
    match kind {
        ChainKind::FixedClosing | ChainKind::FixedClosingHost => FIXED_DEPTH3_LEVEL,
        ChainKind::Bound(_) | ChainKind::TierClosing | ChainKind::Unbound => 2,
    }
}

/// D-ROUTE2-DEPTH3-GUARD: the guarded level of route 2's fixed chain (a wrap there must pass
/// [`fixed_depth3_fits`]; a wrap at a later level is not guarded).
pub(crate) const FIXED_DEPTH3_LEVEL: usize = 3;

/// The level at which route 2's fixed chain may take [`ProofCompression::FiveWide`]'s final
/// (the 160-bit build): where compression 5's two-polynomial final does not fit and a fifth level
/// would follow.
pub(crate) const FIXED_WIDE_LEVEL: usize = 4;

/// ★ The c5w3 selector, ONE rule for the prover's chain, the key build and `--check-key`: a
/// fixed chain asked for compression 5 (`stop`, `last` its) whose level-4 candidate `a` misses
/// compression 5's two-polynomial final takes [`ProofCompression::FiveWide`]'s there when it fits
/// that final's three polynomials. `Some(FiveWide)` then; `None` keeps compression 5 (and the
/// chain goes on). A function of the candidate's shapes and verifier constants; a fixed tuple's
/// chain is one program per level, so the choice is the tuple's (the key records it).
pub(crate) fn fixed_wide_final(
    stop: LevelStop,
    last: LastLevel,
    kind: ChainKind,
    index: usize,
    a: &WlfmArtifacts,
) -> Result<Option<ProofCompression>, String> {
    let Some(wide) = ProofCompression::WIDE else {
        return Ok(None);
    };
    let five = ProofCompression::Five;
    let LevelStop::Wrap { polys: five_polys } = five.stop() else {
        return Ok(None);
    };
    if !kind.is_fixed()
        || index != FIXED_WIDE_LEVEL
        || stop != five.stop()
        || last != five.last()
        || fits_wrap(a, last.rate, five_polys)?
    {
        return Ok(None);
    }
    let LevelStop::Wrap { polys } = wide.stop() else {
        return Ok(None);
    };
    Ok(fits_wrap(a, wide.last().rate, polys)?.then_some(wide))
}

/// The compression a chain asked for `requested` ended in, from its last level's artifacts:
/// [`ProofCompression::FiveWide`] when compression 5's chain took that final (its last level
/// argues in the default bin, compression 5's in one 2^30 bin), `requested` otherwise.
pub(crate) fn chain_compression(
    requested: ProofCompression,
    last: &WlfmArtifacts,
) -> ProofCompression {
    match ProofCompression::WIDE {
        Some(wide)
            if requested == ProofCompression::Five
                && last.levers().argue_bin == wide.last().argue_bin
                && last.levers().argue_bin != ProofCompression::Five.last().argue_bin =>
        {
            wide
        }
        _ => requested,
    }
}

/// D-ROUTE2-DEPTH3-GUARD: the fixed file's size line (300 KiB), a prover-side target that decides
/// the depth; the verifier refuses only past [`super::levels_file::MAX_PUBLISHED_BYTES`]. Under
/// `security-160` (PoC, D-160-FASTVERIFY section 3): the c5 candidate line, 600 KiB, priced beside
/// the actual files before it is pinned (160-bit ordinary c5 files are 540-569 kB, so the 128 line
/// would send every 160 chain to level 4).
#[cfg(not(feature = "security-160"))]
pub(crate) const FIXED_FILE_LINE: usize = 307_200;
#[cfg(feature = "security-160")]
pub(crate) const FIXED_FILE_LINE: usize = 614_400;

/// The fixed file's bytes outside the statement and the tight body: the outer header (`LVBLOCK3`
/// magic 8, version 1, compression 1) and the last level's (`LVLF` magic 4, version, compression and
/// wire code 3, the point-set count `varint(0)` 1).
pub(crate) const FIXED_FILE_FRAME: usize = 8 + 2 + 4 + 3 + 1;

#[cfg(test)]
thread_local! {
    /// Tests only (the guard's mutant): on this thread, [`fixed_depth3_fits`]'s verdict is flipped.
    pub(crate) static DEPTH3_GUARD_FLIPPED_FOR_TEST: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// The depth-3 line in bytes: whether `frame + statement cap + bound` is at or under `line`.
/// Pure arithmetic, so the boundary has its own test.
pub(crate) fn fits_under(bound: usize, line: usize) -> bool {
    FIXED_FILE_FRAME + super::levels_file::FIXED_STATEMENT_CAP + bound <= line
}

/// The depth-3 guard's body bound ([`fixed_depth3_fits`]): [`super::wire::tight_bytes_max`] of
/// `last`'s tight shape, its tables (and so its lean tail, [`chain_lean_tail`]) the prepared
/// level's own. Shape only.
pub(crate) fn fixed_depth3_body_bound(last: &WlfmArtifacts) -> Result<usize, String> {
    let shape = super::wire::TightShape::of(last)?;
    let zeros = super::wire::known_zero_factors(last)?;
    let state = super::whir_block::FixedWordsShape::of_fixed_leaf().state_words;
    let parts = super::wire::tight_bytes_max(&shape, state, Some(&zeros))?;
    let named: Vec<String> = parts
        .named()
        .iter()
        .filter(|(_, b)| *b != 0)
        .map(|(n, b)| format!("{n} {b}"))
        .collect();
    eprintln!(
        "R2 DEPTH3 BOUND parts: {} | tables {} groups {} tables/group {:?}",
        named.join(" · "),
        last.table_num_vars.len(),
        last.sizes.len(),
        last.sizes,
    );
    Ok(parts.total())
}

/// ★ D-ROUTE2-DEPTH3-GUARD: whether route 2's fixed chain takes the wrap at level 3, given level
/// 3's artifacts prepared as the last level. The file's most bytes, from the shape alone: the frame,
/// the statement cap and [`super::wire::tight_bytes_max`] of the last level's tight shape (every
/// per-proof choice at its most expensive, values the verifier pins to zero charged as zero), at or
/// under [`FIXED_FILE_LINE`]. A pure function of the artifacts and verifier constants: no
/// environment word, no proof, no file. ONE function for the prover's chain driver, the key build
/// and the loader's re-derivation ([`prepare_as_level_bound`]).
pub(crate) fn fixed_depth3_fits(last: &WlfmArtifacts) -> Result<bool, String> {
    let t = std::time::Instant::now();
    let bound = fixed_depth3_body_bound(last)?;
    let fits = fits_under(bound, FIXED_FILE_LINE);
    #[cfg(test)]
    let fits = fits != DEPTH3_GUARD_FLIPPED_FOR_TEST.with(std::cell::Cell::get);
    eprintln!(
        "R2 DEPTH3 GUARD bound {} B (frame {FIXED_FILE_FRAME} + statement cap {} + body {bound}) \
         line {FIXED_FILE_LINE}: wrap at level {} ({:.1} ms)",
        FIXED_FILE_FRAME + super::levels_file::FIXED_STATEMENT_CAP + bound,
        super::levels_file::FIXED_STATEMENT_CAP,
        if fits { 3 } else { 4 },
        t.elapsed().as_secs_f64() * 1e3
    );
    Ok(fits)
}

/// Closing chain piece 3: route 2's fixed chain proves on ONE card only (the G2 path: its closing
/// stacks are committed and opened on the one card; the closing binding was never built for indexed
/// cards, the levels' two-card split or the cluster's levels, which bind today's chain). Refused by
/// name when either card mode is on.
///
/// The one environment read left on the fixed verifier's load (final reviews M3 / M2, kept on
/// purpose): in a cuda build the two card modes come from the card words
/// (`multilinear::gpu::has_indexed_cards`, `levels_split_acts`); a set word can only make the load
/// refuse by this name, never change the derived chain. A cuda-less build (the published verifier)
/// answers both with constants.
pub(crate) fn fixed_on_one_card(
    kind: ChainKind,
    indexed_cards: bool,
    two_card_split: bool,
) -> Result<(), String> {
    if kind.is_fixed() && (indexed_cards || two_card_split) {
        return Err(format!(
            "route 2's fixed chain proves on one card only (indexed cards {indexed_cards}, the \
             levels' two-card split {two_card_split})"
        ));
    }
    Ok(())
}

/// Whether this process names more than one card (`LAMBDA_VM_CARDS`). Route 2 pair, piece 5: a
/// cluster process names its ONE card there, which is one card for the fixed chain. A cuda-less
/// build (the published verifier) has no indexed card.
fn several_explicit_cards() -> bool {
    multilinear::gpu::has_indexed_cards()
        && std::env::var("LAMBDA_VM_CARDS").map_or(true, |cards| cards.contains(','))
}

/// Tests only: [`prepare_as_level_bound`] with no statement (the unbound
/// chain).
#[cfg(test)]
pub(crate) fn prepare_as_level(
    stop: LevelStop,
    index: usize,
    last: LastLevel,
    prepare: impl Fn(WlfmLevers) -> Result<WlfmPrebuild, String>,
) -> Result<WlfmPrebuild, String> {
    prepare_as_level_bound(stop, index, last, None, |_, levers| prepare(levers))
}

/// The covering rule ([`super::wlfm::canon_tiers`]): level `index`'s tier, a pure function of
/// the level's program rows and round form (named at the call site,
/// [`super::wlfm::canon_tiers::level_rows`]). Each tier's shape is derived from the rows alone
/// ([`super::wlfm::prepare_wlfm_shape`]: the table list and its groups, no column, no commit), on
/// this thread; the first that keeps the natural layout's group count, at level 1 at most two
/// polynomials more, and does not go on past a level the natural layout ends at, is fixed for
/// those rows; none passing, the total fallback: the least tier by (goes on past the natural
/// layout's last level, groups, polynomials, order). The prover and the verifier run the same
/// arithmetic on the same rows.
fn canon_choose(
    stop: LevelStop,
    index: usize,
    last: LastLevel,
    kind: ChainKind,
    rate: WlfmRate,
    levers: WlfmLevers,
) -> Result<(), String> {
    use super::wlfm::canon_tiers::{self as ct, Mode};
    let Some((rows, rounds)) = ct::level() else {
        return Ok(());
    };
    // The choice reads every one of these: the cache is keyed by all of them.
    let config = canon_config(stop, index, last, kind, rate, levers, rounds, &rows);
    // This thread's shape reads of the level take this configuration's choice (not another
    // level's of equal rows, chosen at once under another configuration).
    ct::bind_config(&rows, &config);
    if ct::chosen_mode(&rows, &config).is_some() {
        return Ok(());
    }
    let t0 = std::time::Instant::now();
    // (groups, polys, last) of the level's shape under `m`: arithmetic on the rows and each
    // AIR kind's width ([`super::wlfm::wlfm_shape_facts`]), no table's AIR built.
    let facts = |m: Mode| -> Result<(usize, usize, bool), String> {
        let f = ct::trial(m, || {
            super::wlfm::wlfm_shape_facts(&rows, rate, &levers, rounds)
        })?;
        let stacked = super::wlfm::stacked_shapes(levers.prep, &f.shapes, &f.counts)?;
        let (layouts, _) = crate::multilinear_prove::stacks(&stacked, &f.sizes, &f.config)
            .map_err(|e| format!("canon stacks: {e:?}"))?;
        let polys = layouts.iter().map(|l| l.num_polys()).sum();
        let is_last = match stop {
            LevelStop::Wrap { polys } => {
                index >= wrap_min_level(kind) && fits_wrap_shapes(&f.shapes, last.rate, polys)?
            }
            _ => is_last_level(stop, index, f.sizes.len()),
        };
        // `CANON_TIERS_CHECK=1` (PoC check): the same facts through the AIR-building prebuild.
        if std::env::var("CANON_TIERS_CHECK").is_ok_and(|v| v == "1") {
            let hasher = rows.hasher(crate::hash_pin::LEVELS_HASH_SOCKET);
            let pre = ct::trial(m, || {
                super::wlfm::prepare_wlfm_shape(&rows, hasher, rate, levers, rounds)
            })?;
            let a = pre.artifacts();
            let stacked = a.stacked_shapes(&a.airs())?;
            let (layouts, _) = crate::multilinear_prove::stacks(&stacked, &a.sizes, &a.config)
                .map_err(|e| format!("canon stacks: {e:?}"))?;
            let slow_polys: usize = layouts.iter().map(|l| l.num_polys()).sum();
            let slow_last = match stop {
                LevelStop::Wrap { polys } => {
                    index >= wrap_min_level(kind) && fits_wrap(a, last.rate, polys)?
                }
                _ => is_last_level(stop, index, a.sizes.len()),
            };
            let (fast, slow) = (
                (f.sizes.clone(), polys, is_last),
                (a.sizes.clone(), slow_polys, slow_last),
            );
            if fast != slow {
                return Err(format!(
                    "CANON-TIERS CHECK level {index} {m:?}: fast {fast:?} != slow {slow:?}"
                ));
            }
        }
        Ok((f.sizes.len(), polys, is_last))
    };
    let (ng, np, nl) = facts(Mode::Natural)?;
    let mut chosen = None;
    // The least refused tier, keyed (goes on past the natural last level, groups, polys, order).
    let mut least: Option<(bool, usize, usize, usize)> = None;
    for i in 0..ct::RULE.len() {
        let (g, p, l) = facts(Mode::Tier(i))?;
        if g > ng || (index == 1 && p > np + 2) || (nl && !l) {
            let key = (nl && !l, g, p, i);
            if least.is_none_or(|k| key < k) {
                least = Some(key);
            }
            continue;
        }
        chosen = Some(i);
        break;
    }
    let (i, fallback) = match chosen {
        Some(i) => (i, None),
        None => {
            let k = least.expect("the rule has tiers");
            (k.3, Some(k))
        }
    };
    // Design B change U: level 1 on a covered tier, else padded to the least covering one. On two
    // cards the range join (level 2, the only level 2 bound to a statement: a one-card level 2
    // under U is `TierClosing`) likewise, on the range tier file, unless the join is the last
    // level (its natural layout ends the chain, and so does every tier the rule may choose for
    // it): no level above it is looked up, so it takes no entry and is never padded.
    let m = match (super::designb_tier::TIER_KEY, index, kind) {
        // A range leaf (two cards) is level 1 bound by evaluation too, but it is derived by the
        // verifier itself and keyed by no tier file: never padded to a one-card tier, so a
        // two-card release can name the one-card file for its one-range blocks.
        (true, 1, ChainKind::Bound(_)) if !is_range_leaf_format(last) => {
            tier_cover(&rows, &levers, rounds, i)?
        }
        // Design W: a range leaf on the W list's tier, else padded to its least covering entry.
        (true, 1, ChainKind::Bound(_)) if super::cluster_levels::w_on() => {
            w_leaf_cover(&rows, &levers, rounds, i)?
        }
        (true, 2, ChainKind::Bound(_)) if !nl => range_join_cover(&rows, &levers, rounds, i)?,
        _ => Mode::Tier(i),
    };
    // Design B: a level that ends a tier chain is proved with its lean tables recut. Decided here,
    // from the tier the stop decision reads, so the recut never enters that decision.
    let recut = if kind == ChainKind::TierClosing && facts(m)?.2 {
        let (lfm, b3l) = super::wlfm::chunks_under(m, &rows, &levers.cuts)?;
        super::designb_tier::last_recut(&lfm, &b3l, last, index, rounds)
            .map(|b3l| Mode::Stated(ct::register_stated(ct::Stated { lfm, b3l })))
    } else {
        None
    };
    match recut {
        Some(recut) => ct::record_recut(&rows, &config, m, recut),
        None => ct::record_mode(&rows, config, m),
    }
    eprintln!(
        "CANON-TIERS level {index}: {}{} (natural groups {ng} polys {np} last {nl}; chosen in {:.1} ms)",
        ct::RULE[i].tag,
        fallback.map_or(String::new(), |(past, g, p, _)| format!(
            " FALLBACK groups {g} polys {p} past-last {past}"
        )),
        t0.elapsed().as_secs_f64() * 1e3
    );
    Ok(())
}

/// ★ Design B change U on two cards: whether a level-1 build under `last` is a range leaf. Range
/// leaves are built under the pinned last-level format on the prover and the verifier alike
/// ([`super::cluster_levels`]'s leaf format, the verifier's pieces level); a one-card level 1 is
/// built under its compression profile's last level, which is never the pinned one (unit test
/// `no_compression_profile_takes_the_range_leaf_format`).
pub(crate) fn is_range_leaf_format(last: LastLevel) -> bool {
    last == LastLevel::pinned()
}

/// ★ Design B change U: level 1's mode on the release's tier file. Its tier under the canonical
/// rule's choice `i` when the file has it (or when no file is set: the release's builder reads
/// natural tiers); else the least entry whose chunks hold every LFM group's and every lean
/// family's rows under the same round form ([`super::designb_tier::TierFile::cover`]), as a stated
/// shape: the prover pads, and the verifier, deriving the same rows, makes the same choice. A
/// block no entry covers is refused by name (the release must add a ceiling tier above it).
fn tier_cover(
    rows: &super::wlfm::ProgramRows,
    levers: &WlfmLevers,
    rounds: Option<u8>,
    i: usize,
) -> Result<super::wlfm::canon_tiers::Mode, String> {
    let Some(file) = super::designb_tier::release_tiers()? else {
        return Ok(super::wlfm::canon_tiers::Mode::Tier(i));
    };
    cover_in(file, "level 1", rows, levers, rounds, i)
}

/// ★ Design B change U on two cards: the range join's mode on the release's RANGE tier file
/// (`LAMBDA_DESIGNB_RANGE_TIERS`), by [`tier_cover`]'s rule: its tier when the file has it (or no
/// file is set: the release's range builder reads natural join tiers), else the least covering
/// entry as a stated shape, else refused by name. The verifier derives the same join rows and
/// makes the same choice, so the padded tier is a function of the block, not the prover's pick.
fn range_join_cover(
    rows: &super::wlfm::ProgramRows,
    levers: &WlfmLevers,
    rounds: Option<u8>,
    i: usize,
) -> Result<super::wlfm::canon_tiers::Mode, String> {
    let Some(file) = super::designb_tier::release_range_tiers()? else {
        return Ok(super::wlfm::canon_tiers::Mode::Tier(i));
    };
    cover_in(file, "range join", rows, levers, rounds, i)
}

/// ★ Design W: a range leaf's mode on the release's W list (each entry a leaf tier and its wrap),
/// by [`tier_cover`]'s rule: its tier when the list has it, else the least covering entry as a
/// stated shape (the prover pads; the verifier, deriving the same rows, makes the same choice, so
/// the padded tier is a function of the block), else refused by name. A W release build before its
/// list reads natural tiers.
fn w_leaf_cover(
    rows: &super::wlfm::ProgramRows,
    levers: &WlfmLevers,
    rounds: Option<u8>,
    i: usize,
) -> Result<super::wlfm::canon_tiers::Mode, String> {
    match super::cluster_levels::w_list_file()? {
        None => Ok(super::wlfm::canon_tiers::Mode::Tier(i)),
        Some(file) => cover_in(file, "range leaf", rows, levers, rounds, i),
    }
}

/// [`tier_cover`]'s rule on `file` for the level named `what`.
fn cover_in(
    file: &super::designb_tier::TierFile,
    what: &str,
    rows: &super::wlfm::ProgramRows,
    levers: &WlfmLevers,
    rounds: Option<u8>,
    i: usize,
) -> Result<super::wlfm::canon_tiers::Mode, String> {
    use super::compiler::chip;
    use super::designb_tier::{TierNeeds, tier_bytes};
    use super::wlfm::canon_tiers::{self as ct, Mode};
    let (lfm, b3l) = super::wlfm::chunks_under(Mode::Tier(i), rows, &levers.cuts)?;
    let v = |x: &[usize]| x.iter().map(|&n| n as u32).collect::<Vec<u32>>();
    let tier = super::route2_key::LastShape {
        lfm_chunks: lfm.iter().map(|c| v(c)).collect(),
        b3l: [
            v(&b3l.rounds),
            v(&b3l.heads),
            v(&b3l.muxes),
            v(&b3l.caps),
            v(&b3l.cap_reads),
            v(b3l.b2l_rounds()),
            v(b3l.b2l_heads()),
        ],
        rounds,
    };
    if file.lookup(&tier).is_ok() {
        return Ok(Mode::Tier(i));
    }
    // What a covering tier must hold: each LFM group's rows (the range group's natural chunks)
    // and each lean family's (the round rows as the natural shape cuts them).
    let (natural_lfm, natural_b3l) = super::wlfm::chunks_under(Mode::Natural, rows, &levers.cuts)?;
    let groups = [
        Some(chip::CONST),
        Some(chip::BALU),
        Some(chip::XALU),
        Some(chip::SELECT),
        Some(chip::BITDEC),
        Some(chip::LANES),
        Some(chip::HINT),
        Some(chip::PUBLIC),
        None,
    ];
    if natural_lfm.len() != groups.len() {
        return Err(format!(
            "a {what} program of {} LFM groups, the tier rule's {}",
            natural_lfm.len(),
            groups.len()
        ));
    }
    let sum = |l: &[usize]| l.iter().map(|&n| n as u64).sum::<u64>();
    let needs = TierNeeds {
        lfm: groups
            .iter()
            .zip(&natural_lfm)
            .map(|(c, natural)| c.map_or_else(|| sum(natural), |c| rows.real[c] as u64))
            .collect(),
        lean: [
            sum(&natural_b3l.rounds),
            rows.real[chip::B3L] as u64,
            rows.real[chip::MUX] as u64,
            rows.real[chip::CAP] as u64,
            rows.real[chip::CAP_READ] as u64,
            sum(natural_b3l.b2l_rounds()),
            sum(natural_b3l.b2l_heads()),
        ],
        rounds,
    };
    // TEST FAULT (feature `r2-fault`, prototype only; must not exist in any PR): the range join
    // (or, design W, a range leaf) padded to the largest covering entry (the mutation test of the
    // least-cover rule).
    #[cfg(feature = "r2-fault")]
    let larger = match super::route2_open::r2_fault_word().as_deref() {
        Some("range-join-pad-larger") => what == "range join",
        Some("range-leaf-pad-larger") => what == "range leaf",
        _ => false,
    };
    #[cfg(not(feature = "r2-fault"))]
    let larger = false;
    let entry = if larger {
        eprintln!("R2FAULT pad-larger: the prover pads the {what} to the largest cover");
        file.entries
            .iter()
            .filter(|e| needs.fits(&e.l1))
            .max_by_key(|e| (super::designb_tier::tier_rows(&e.l1), tier_bytes(&e.l1)))
    } else {
        file.cover(&needs)
    };
    let entry = entry.ok_or_else(|| {
        format!(
            "{what}'s tier is not in the release's tier file and no entry covers its rows \
             ({} entries; tier rows {}): refused, the release needs a ceiling tier above it",
            file.entries.len(),
            super::designb_tier::tier_rows(&tier)
        )
    })?;
    let u = |l: &[u32]| l.iter().map(|&n| n as usize).collect::<Vec<usize>>();
    // The BLAKE2b suites' shape has two more fields (empty here).
    #[cfg_attr(
        not(any(feature = "blake2b-256", feature = "blake2b-320")),
        allow(clippy::needless_update)
    )]
    let stated = ct::Stated {
        lfm: entry.l1.lfm_chunks.iter().map(|c| u(c)).collect(),
        b3l: super::b3l_tables::B3lShape {
            rounds: u(&entry.l1.b3l[0]),
            heads: u(&entry.l1.b3l[1]),
            muxes: u(&entry.l1.b3l[2]),
            caps: u(&entry.l1.b3l[3]),
            cap_reads: u(&entry.l1.b3l[4]),
            ..Default::default()
        },
    };
    eprintln!(
        "DESIGNB TIER PAD {what}: tier rows {} not in the file; padded to an entry of {} rows \
         (tier {:02x?})",
        super::designb_tier::tier_rows(&tier),
        super::designb_tier::tier_rows(&entry.l1),
        &blake3::hash(&tier_bytes(&entry.l1)).as_bytes()[..6]
    );
    Ok(Mode::Stated(ct::register_stated(stated)))
}

/// Level `index`'s prebuild by `prepare` under the levers it proves at: as
/// the last level when it is known to be ([`known_last`]), else every
/// level's, prepared again under the last level's when its group count makes
/// it the last ([`LevelStop::Groups`]; a group count does not depend on the
/// levers, `block_groups` reads the shapes and the stack alone). Under
/// [`LastLevel::OFF`] every level's levers are one, and nothing is
/// prepared twice.
///
/// When `bound` names a statement (the plan's id, level 1 bound by
/// evaluation): level 1, when it is not the last, proves
/// under every level's levers with its columns digested
/// ([`WlfmPrep::Digested`]), and the last level, evaluated, has its identity
/// bound to the statement in place of its columns
/// ([`WlfmPrep::EvaluatedBound`]); each such prebuild is bound to `bound`
/// ([`WlfmPrebuild::bind`]). With no statement (the tests' unbound chain,
/// level 1's columns in prepared stacks), [`levers_for`]'s.
/// A level's rate and levers as [`prepare_as_level_bound`] first takes them (`is_last`: known to
/// be the last level).
fn level_format(
    index: usize,
    last: LastLevel,
    kind: ChainKind,
    is_last: bool,
) -> (WlfmRate, WlfmLevers) {
    let levers = levers_bound(last, kind, index, is_last);
    let rate = if is_last && last.rate != LEVEL_RATE {
        last.rate
    } else {
        level_rate()
    };
    (rate, levers)
}

/// Design B: `program`'s canonical tier at level `at` chosen and published now, as
/// [`prepare_level_program`] would choose it, before any shape-dependent fill of the program
/// starts on another thread (that preparation then finds it).
pub(crate) fn publish_canon_tier(
    program: &LfmProgram,
    rounds: Option<u8>,
    at: (LevelStop, usize),
    last: LastLevel,
    bound: impl Into<ChainKind>,
) -> Result<(), String> {
    use super::wlfm::canon_tiers as ct;
    if !ct::CANON_TIERS || ct::in_trial() {
        return Ok(());
    }
    let kind: ChainKind = bound.into();
    let _canon = ct::level_rows(super::wlfm::ProgramRows::of(program), rounds);
    let (rate, levers) = level_format(at.1, last, kind, known_last(at.0, at.1));
    canon_choose(at.0, at.1, last, kind, rate, levers)
}

/// Tests only: the canonical tier [`prepare_as_level_bound`] takes for a level of `rows` (the
/// process's cache as it stands).
#[cfg(all(test, feature = "canon-tiers"))]
pub(crate) fn canon_tier_for_test(
    rows: super::wlfm::ProgramRows,
    rounds: Option<u8>,
    at: (LevelStop, usize),
    last: LastLevel,
    kind: ChainKind,
) -> Result<usize, String> {
    use super::wlfm::canon_tiers as ct;
    let _canon = ct::level_rows(rows, rounds);
    let (rate, levers) = level_format(at.1, last, kind, known_last(at.0, at.1));
    canon_choose(at.0, at.1, last, kind, rate, levers)?;
    let config = canon_config(at.0, at.1, last, kind, rate, levers, rounds, &rows);
    ct::chosen(&rows, &config).ok_or_else(|| "no tier recorded".into())
}

/// Everything [`canon_choose`] reads besides the rows' counts: its cache key.
#[allow(clippy::too_many_arguments)]
fn canon_config(
    stop: LevelStop,
    index: usize,
    last: LastLevel,
    kind: ChainKind,
    rate: WlfmRate,
    levers: WlfmLevers,
    rounds: Option<u8>,
    rows: &super::wlfm::ProgramRows,
) -> String {
    format!(
        "{stop:?} {index} {last:?} {kind:?} {rate:?} {levers:?} {rounds:?} {:?} {}",
        rows.lean_tail, rows.greedy_lean_tail
    )
}

pub(crate) fn prepare_as_level_bound(
    stop: LevelStop,
    index: usize,
    last: LastLevel,
    kind: impl Into<ChainKind>,
    prepare: impl Fn(WlfmRate, WlfmLevers) -> Result<WlfmPrebuild, String>,
) -> Result<WlfmPrebuild, String> {
    let kind: ChainKind = kind.into();
    let bound = kind.statement();
    fixed_on_one_card(kind, several_explicit_cards(), levels_split_acts())?;
    check_last_level_format(last)?;
    let format_at = |last: LastLevel, is_last: bool| level_format(index, last, kind, is_last);
    let (rate, levers) = format_at(last, known_last(stop, index));
    if super::wlfm::canon_tiers::CANON_TIERS && !super::wlfm::canon_tiers::in_trial() {
        canon_choose(stop, index, last, kind, rate, levers)?;
    }

    let pre = prepare(rate, levers)?;
    let a = pre.artifacts();
    // The polynomial bound a wrap was taken under (the stop's).
    let mut wrap_polys = None;
    // The final this level takes when it is the last: the chain's, or the c5w3 selector's.
    let mut final_last = last;
    let is_last = match stop {
        LevelStop::Wrap { polys } => {
            if kind == ChainKind::Unbound || !last.evaluated {
                return Err(
                    "a wrap needs evaluated binding and a host-evaluated last level".into(),
                );
            }
            // c5w3's own wrap is taken from level 4 on only (where the selector takes it).
            let wide_own = ProofCompression::WIDE.is_some_and(|w| last == w.last());
            let min = if wide_own {
                wrap_min_level(kind).max(FIXED_WIDE_LEVEL)
            } else {
                wrap_min_level(kind)
            };
            let mut fits = index >= min && fits_wrap(a, last.rate, polys)?;
            if fits {
                wrap_polys = Some(polys);
            } else if let Some(wide) = fixed_wide_final(stop, last, kind, index, a)? {
                fits = true;
                final_last = wide.last();
                wrap_polys = Some(match wide.stop() {
                    LevelStop::Wrap { polys } => polys,
                    _ => polys,
                });
            }
            if !fits && index >= MAX_LEVELS {
                return Err(format!(
                    "no wrap of at most {polys} polynomials in {MAX_LEVELS} levels"
                ));
            }
            fits
        }
        _ => is_last_level(stop, index, a.sizes.len()),
    };
    if final_last != last {
        check_last_level_format(final_last)?;
    }
    // Design B: the recut last level's shape, only now that the level is known to be the last.
    let recut = super::wlfm::canon_tiers::CANON_TIERS
        && !super::wlfm::canon_tiers::in_trial()
        && super::wlfm::canon_tiers::has_recut();
    if recut {
        if !is_last {
            return Err(format!(
                "level {index} was published as a recut last level and is not the last"
            ));
        }
        super::wlfm::canon_tiers::bind_recut();
    }
    let (want_rate, want_levers) = format_at(final_last, is_last);
    let finish = |mut pre: WlfmPrebuild| -> Result<WlfmPrebuild, String> {
        if pre.artifacts().prep.is_bound() {
            pre.bind(bound.ok_or("a bound level is bound to a statement")?)?;
        }
        if is_last && last_path_form(kind) == multilinear::whir_chain::PathForm::Frontier {
            pre = pre.with_frontier()?;
            // Before this level is proved, not only when its file is written.
            if !super::wlfm::canon_tiers::in_trial() {
                check_frontier_chains(pre.artifacts())?;
            }
        }
        Ok(pre)
    };
    // The depth-3 guard: route 2's fixed chain wraps at level 3 only when the file is bounded
    // under the line; otherwise this level is not the last (the prebuild under every level's
    // levers, `pre`, which is never prepared as the last: `known_last` is false under a wrap stop),
    // and the chain goes on to level 4, as before the guard.
    let guarded = is_last && kind.is_fixed() && index == FIXED_DEPTH3_LEVEL;
    if !recut && (a.rate, a.levers()) == (want_rate, want_levers) {
        if guarded && !fixed_depth3_fits(pre.artifacts())? {
            // Unreachable in production (the last level is evaluated, every other closing): a
            // level 3 whose last prebuild is its every-level one cannot go on to level 4.
            return Err(
                "the fixed chain: level 3 is over the depth-3 line and has no non-last \
                        prebuild"
                    .into(),
            );
        }
        if let Some(p) = wrap_polys {
            check_wrap_shape(pre.artifacts(), p)?;
        }
        return finish(pre);
    }
    let last_pre = prepare(want_rate, want_levers)?;
    if guarded && !fixed_depth3_fits(last_pre.artifacts())? {
        return finish(pre);
    }
    if let Some(p) = wrap_polys {
        check_wrap_shape(last_pre.artifacts(), p)?;
    }
    finish(last_pre)
}

/// [`super::wire::check_one_frontier_chain`] of the last level `a`, from its shape alone.
pub(crate) fn check_frontier_chains(a: &WlfmArtifacts) -> Result<(), String> {
    let stacked = a.stacked_shapes(&a.airs())?;
    let format = &a.config.format;
    let layouts = stark::multilinear_table::global_layouts(&stacked, &a.sizes, format.stack)
        .map_err(|e| format!("the last level's layouts: {e:?}"))?;
    let chains = |polys| multilinear::stacked_eval::index_chains(polys, format.group).len();
    super::wire::check_one_frontier_chain(layouts.iter().map(|l| chains(l.num_polys())).sum())
}

/// ★ How the last level of a chain of `kind` sends its authentication nodes: each tree's canonical
/// frontier ([`super::wlfm::WlfmArtifacts::with_frontier`]) where the proof is design B's
/// published file's, paths elsewhere. A constant of the build and the kind, which both sides
/// derive; a file version has ONE form ([`super::last_level::check_block_form`]).
pub(crate) fn last_path_form(kind: ChainKind) -> multilinear::whir_chain::PathForm {
    use super::designb_tier::{TIER_KEY, TIER_LAST_EVALUATED};
    use multilinear::whir_chain::PathForm;
    match kind {
        // Feature `tier-eval`: files of its own versions, with paths.
        _ if TIER_LAST_EVALUATED => PathForm::Capped,
        ChainKind::TierClosing => PathForm::Frontier,
        // Two cards: the range join, when it is the last level.
        ChainKind::Bound(_) if TIER_KEY => PathForm::Frontier,
        ChainKind::Bound(_)
        | ChainKind::FixedClosing
        | ChainKind::FixedClosingHost
        | ChainKind::Unbound => PathForm::Capped,
    }
}

/// Size the candidate with the final rate's stack cap. In particular,
/// blowup 16 uses 26-variable stacks while the ordinary level uses 27.
pub(crate) fn fits_wrap(
    a: &WlfmArtifacts,
    rate: WlfmRate,
    max_polys: usize,
) -> Result<bool, String> {
    // The FULL shapes, on purpose: the level this decides about is the last one, evaluated,
    // and an evaluated level stacks every column. `a` may be the closing prebuild, whose groups
    // leave the instruction prefix out (`stacked_shapes`); deciding on those would let a last
    // level wider than the wrap through ([`check_wrap_shape`] refuses that by name).
    fits_wrap_shapes(&a.shapes(&a.airs()), rate, max_polys)
}

/// [`fits_wrap`] over a level's full table shapes.
pub(crate) fn fits_wrap_shapes(
    shapes: &[(usize, usize)],
    rate: WlfmRate,
    max_polys: usize,
) -> Result<bool, String> {
    use stark::multilinear_table::global_layout;
    let shapes = shapes.to_vec();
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

/// The wrap's post-condition (`LevelStop::Wrap`'s contract): the level taken as the last one is
/// one group whose stacked layout is at most `max_polys` polynomials. Refused by name otherwise.
pub(crate) fn check_wrap_shape(a: &WlfmArtifacts, max_polys: usize) -> Result<(), String> {
    use stark::multilinear_table::global_layout;
    let shapes = a.stacked_shapes(&a.airs())?;
    let polys = global_layout(&shapes, a.config.format.stack)
        .map_err(|e| format!("wrap layout: {e:?}"))?
        .num_polys();
    let max_polys = max_polys.min(super::wlfm::wlfm_group_polys());
    #[cfg(test)]
    println!(
        "WRAP SHAPE last level: {} group(s), {polys} polynomials (at most {max_polys})",
        a.sizes.len()
    );
    if a.sizes.len() != 1 || polys > max_polys {
        return Err(format!(
            "the wrap's last level is {} groups of {polys} polynomials, not one group of at most \
             {max_polys}",
            a.sizes.len()
        ));
    }
    Ok(())
}

/// Require the BLAKE3 block base.
pub fn check_base(base: &BaseFormat) -> Result<(), String> {
    let ok = *base == BaseFormat::B3_WHIR;
    if !ok {
        return Err(format!(
            "BLAKE3 levels verify their own hash's base, not {:?}",
            base.hash
        ));
    }
    Ok(())
}

/// Level 1's plan has one leaf over every group. The prover hands
/// its prepared roots in; a verifier passes `None` and commits them on the
/// host. A prover's plan, its prepared roots in, skips measuring the chip
/// rows ([`level_plan_measured`]): a level's leaf count is fixed at one, so
/// nothing reads them, and the program is the same.
pub fn level_plan(
    elf: &[u8],
    proof_options: &crate::ProofOptions,
    format: &crate::block_whir::BlockFormat,
    statement: crate::block_whir::BlockStatement<'_>,
    prepared_roots: Option<&[(usize, Vec<multilinear::whir_commit::Commitment>)]>,
) -> Result<WhirBlockPlan, String> {
    let measure = prepared_roots.is_none();
    level_plan_measured(
        elf,
        proof_options,
        format,
        statement,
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
    prepared_roots: Option<&[(usize, Vec<multilinear::whir_commit::Commitment>)]>,
    measure: bool,
) -> Result<WhirBlockPlan, String> {
    level_plan_with(
        elf.into(),
        proof_options,
        format,
        statement,
        prepared_roots.into(),
        None,
        measure,
    )
}

/// [`level_plan`] with the programs' cap check named (`cap_mux`;
/// `None` is [`CapMux::Packed`])
/// before the derivation emits anything; `measure` as
/// [`level_plan_measured`]'s (a verifier never measures).
#[allow(clippy::too_many_arguments)]
pub(crate) fn level_plan_with(
    program: crate::block_whir::BlockProgram<'_>,
    proof_options: &crate::ProofOptions,
    format: &crate::block_whir::BlockFormat,
    statement: crate::block_whir::BlockStatement<'_>,
    prepared_roots: PreparedRootsFrom<'_>,
    cap_mux: Option<CapMux>,
    measure: bool,
) -> Result<WhirBlockPlan, String> {
    crate::base_only::refuse_recursion()?;
    check_base(&format.zf.base)?;
    let plan = WhirBlockPlan::derive_blake3_with_share_from(
        program,
        proof_options,
        format,
        statement,
        1,
        prepared_roots,
        measure,
        cap_mux,
    )?;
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
/// commits its groups on two cards. A level with no prepared stack uses its
/// groups' price assignment ([`commit_level`]). Otherwise the first free
/// lane takes the next group. The lanes' results are put back by group index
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
    } else if pre.artifacts().prep.is_closing() {
        // PoC (G2): a closing stack is opened once, after every group: let go
        // at once and revived then over its narrow store (measured faster
        // than held: 0.08 vs 0.19 s on 250 M cells).
        StackPlace::CardRetired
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

/// Route 2 pair: the level-1 column builder's own pool, as many threads as the program pool
/// ([`program_pool`]); `None` when that pool is off.
fn builder_pool() -> Result<Option<rayon::ThreadPool>, String> {
    let threads = knob_word(PROGRAM_POOL_ENV, parse_program_pool)?;
    if threads == 0 {
        return Ok(None);
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(|i| format!("levels-builder-{i}"))
        .build()
        .map(Some)
        .map_err(|e| format!("the level-1 builder's pool ({threads} threads): {e}"))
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

std::thread_local! {
    /// A test's [`fill_parts`] on this thread.
    static FILL_PARTS_FOR_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Tests only: [`fill_parts`] forced on this thread (`None` restores the
/// default). The driver reads it on its own thread.
#[doc(hidden)]
pub fn set_fill_parts_for_test(on: Option<bool>) {
    FILL_PARTS_FOR_TEST.with(|c| c.set(on));
}

/// Whether each level's fill runs its three parts at once (the chips' traces,
/// the lean BLAKE3 tables, the one-output selects' and cap tables), each on a
/// thread of its own, where they otherwise run one after another
/// ([`super::proof::lfm_fill_executed_parts`]). The same tables from the same
/// records, so the same proofs. Always, outside a test that forces it off on
/// the driver's thread.
pub fn fill_parts() -> bool {
    FILL_PARTS_FOR_TEST
        .with(std::cell::Cell::get)
        .unwrap_or(true)
}

std::thread_local! {
    /// A test's [`commit_next_early`] on this thread.
    static COMMIT_NEXT_EARLY_FOR_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Tests only: [`commit_next_early`] forced on this thread (`None` restores
/// the default). The driver reads it on its own thread.
#[doc(hidden)]
pub fn set_commit_next_early_for_test(on: Option<bool>) {
    COMMIT_NEXT_EARLY_FOR_TEST.with(|c| c.set(on));
}

/// Whether, when level 2 executes beside level 1's prove, its prepared stacks
/// are committed on the card the moment level 1's prove returns, beside the
/// end of level 2's execution and its fill on the host, where they are
/// otherwise committed after that fill. The same commit of the same columns,
/// earlier: the same proofs. Always, outside a test that forces it off on the
/// driver's thread.
pub fn commit_next_early() -> bool {
    COMMIT_NEXT_EARLY_FOR_TEST
        .with(std::cell::Cell::get)
        .unwrap_or(true)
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

/// Level 1's plan made from a statement: the plan, when it was ready and its split.
type Planned = (WhirBlockPlan, f64, Option<[f64; 6]>);
/// Level 1's program compiled from its plan: the program, its marks, the walk and compile seconds
/// and the compile's split.
type Programmed = (
    LfmProgram,
    Vec<u32>,
    f64,
    f64,
    Option<[f64; 3]>,
    Option<super::executor::PiecedSetup>,
);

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

std::thread_local! {
    /// A test's [`waves_in_order`] on this thread.
    static WAVES_IN_ORDER_FOR_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Tests only: [`waves_in_order`] forced on this thread (`None` restores the
/// default). The driver reads it on its own thread.
#[doc(hidden)]
pub fn set_waves_in_order_for_test(on: Option<bool>) {
    WAVES_IN_ORDER_FOR_TEST.with(|c| c.set(on));
}

/// Whether level 1's and level 2's streamed executions run each wave's
/// instructions in program order on the wave's own thread, hashing inline
/// ([`super::executor::StreamedExecution::new_pieced_in_order`]), where each
/// wave otherwise walks the whole program's level schedule with its hashes on
/// the shared pool. The same instructions a wave, in an order that respects
/// every dependency, so the same executions and proofs. Acts only on level 1's
/// bucketed waves. Always, outside a test that forces it off on the driver's
/// thread.
pub fn waves_in_order() -> bool {
    WAVES_IN_ORDER_FOR_TEST
        .with(std::cell::Cell::get)
        .unwrap_or(true)
}

/// How level 2's streamed execution runs, as the driver read its knobs: its
/// fill's parts at once ([`fill_parts`]), its waves in program order
/// ([`waves_in_order`]).
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct StreamOpts {
    pub(super) fill_parts: bool,
    pub(super) in_order: bool,
    /// PoC (design B piece 5 on two cards): gather the records by a paged range leaf's order.
    pub(super) paged: bool,
}

/// Level 1's execution as its thread hands it on: already filled, beside the
/// stacks' commit.
enum Level1Out {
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

/// Level 1's execution as the driver takes it after the base: filled
/// ([`Level1Out`]).
enum Level1Ready {
    Filled(super::proof::LfmFilled, f64),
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
    /// Where the execution ran, under `LAMBDA_VM_TRACE=placement`.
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
    *ON.get_or_init(|| math::env_word::switch_or(BESIDE_NICE_ENV, false))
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
            .start_handler(|_| super::block_settings::lower_this_threads_priority(BESIDE_NICE))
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
    rounds: Option<u8>,
) -> Result<WlfmPrebuild, String> {
    prepare_level_beside_as(program, level_levers(), rounds)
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
    let called = std::time::Instant::now();
    let run = move || {
        let queued = called.elapsed().as_secs_f64();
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
        eprintln!(
            "R2T BUILD queued={queued:.4} run={:.4}",
            called.elapsed().as_secs_f64() - queued
        );
        Ok((pre, super::wlfm::take_whole_pool_note()))
    };
    let pool = program_pool.or_else(|| beside_nice().then(beside_pool).flatten());
    on_program_pool(pool, run)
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
    *ON.get_or_init(|| math::env_word::switch_or(VALIDATE_AT_ONCE_ENV, false))
}

/// `LAMBDA_VM_LEVELS_VALIDATE_AFTER_FILL=1`: level 1's admission validator,
/// run beside the execution (level 1's program validated beside its execution), is joined after level 1's
/// fill beside the base (level 1 filled beside the stacks' commit) instead of before it, so the fill
/// no longer waits for the verdict. The verdict is still read on level 1's
/// thread before it hands anything to the prove: an inadmissible program is
/// refused before a byte of level 1 is proved. Without level 1's program validated beside its execution or
/// level 1's fill beside the stacks' commit it does nothing. Off by default (and for any word but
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
    *ON.get_or_init(|| math::env_word::switch_or(VALIDATE_AFTER_FILL_ENV, false))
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
pub(crate) mod test_hooks;

#[cfg(all(test, not(feature = "test-security")))]
mod base_feed_tests;

#[cfg(all(test, feature = "parallel"))]
mod poc_b_census;

#[cfg(all(test, feature = "parallel"))]
mod canon_census;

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
    super::compiler::compile(super::builder::LfmProgramSource {
        instrs,
        num_addrs: program.num_addrs,
        read_counts,
        arena_schema: program.arena_schema.clone(),
        public_len: program.public_len,
    })
    // The lean tables' cut is the program's maker's, so part of its shape.
    .with_greedy_lean_tail(program.greedy_lean_tail)
    .with_lean_tail(program.lean_tail)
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
            super::block_settings::lower_this_threads_priority(BESIDE_NICE);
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
    rounds: Option<u8>,
) -> Result<WlfmPrebuild, String> {
    prepare_level_as(program, level_rate(), level_levers(), rounds)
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
    rounds: Option<u8>,
    beside: bool,
) -> Result<WlfmPrebuild, String> {
    prepare_level_packs_as(program, level_rate(), level_levers(), rounds, beside, false)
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
    let hasher = program.hasher(crate::hash_pin::LEVELS_HASH_SOCKET);
    let t_rounds = std::time::Instant::now();
    let mut pre = prepare_wlfm_rounds(program, hasher, rate, levers, rounds)?;
    let rounds_secs = t_rounds.elapsed().as_secs_f64();
    let t_packs = std::time::Instant::now();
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
                let packs = scope.spawn(move || {
                    let t = std::time::Instant::now();
                    let p = on_program_pool(pack_pool(), || pre.narrow_packs_made());
                    eprintln!("R2T BUILD packs={:.4}", t.elapsed().as_secs_f64());
                    p
                });
                let t = std::time::Instant::now();
                let prefixes = pre.chip_prefixes_made();
                eprintln!("R2T BUILD prefixes={:.4}", t.elapsed().as_secs_f64());
                let packs = packs
                    .join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
                (prefixes, packs)
            })
        };
        pre.install_chip_prefixes(prefixes?);
        pre.install_narrow_packs(packs);
        eprintln!(
            "R2T BUILD rounds={rounds_secs:.4} prefixes_packs={:.4} (beside)",
            t_packs.elapsed().as_secs_f64()
        );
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
    eprintln!(
        "R2T BUILD rounds={rounds_secs:.4} prefixes_packs={:.4}",
        t_packs.elapsed().as_secs_f64()
    );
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
    *ON.get_or_init(|| math::env_word::switch_or(PACKS_BESIDE_ENV, true))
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

/// A prepared level committed where [`stack_place`] puts it; under the
/// levels' split ([`levels_split_acts`]) a level with no prepared stack
/// carries each group's card ([`stark::phase_b_split::assign_cards`] of
/// [`WlfmPrebuild::group_prices`]) for its phase-A commits and phase B.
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
    // Under the levels' split, a level without a prepared stack (every
    // bound level) commits and argues each group on the card its price
    // assigns it; a stack pins its group to card 0 instead.
    let cards = (place != StackPlace::Host && pre.prepared_cells() == 0 && levels_split_acts())
        .then(|| stark::phase_b_split::assign_cards(&pre.group_prices(), &[]));
    pre.commit_on(place, cards)
}

/// Whether the legacy levels' split acts: no explicit card list, the levels'
/// split on and its second card ready.
fn levels_split_acts() -> bool {
    !multilinear::gpu::has_indexed_cards()
        && multilinear::gpu::two_card_levels_on()
        && multilinear::gpu::two_card_split_ready()
}

/// Whether a chain whose last level (its `count`-th) built `last` goes on.
fn level_more(stop: LevelStop, count: usize, last: &WlfmBuild) -> bool {
    match stop {
        LevelStop::Levels(n) => count < n.clamp(1, MAX_LEVELS),
        LevelStop::Groups(g) => count < MAX_LEVELS && last.artifacts.sizes.len() > g,
        // Today's chain goes on past a digested level, the fixed chain past a closing one
        // ([`ChainKind`]); the unbound chain's stacked levels never take the wrap.
        LevelStop::Wrap { .. } => {
            matches!(last.artifacts.prep, WlfmPrep::Digested | WlfmPrep::Closing)
        }
    }
}

/// The level after `child`'s, prepared on the host: its program (the W-leg
/// over `child`), where its arena's pieces end (the front, then each of the
/// child's groups), and its stacks' columns, uncommitted, its chains under the
/// child's round form (every level's is the base's, [`level_rounds`]).
fn prepare_next(
    child: WlfmChild,
    stop: LevelStop,
    index: usize,
    last: LastLevel,
    greedy_lean_tail: bool,
    committed: bool,
) -> Result<PreparedNext, String> {
    let (program, marks) = next_program(&child, index, greedy_lean_tail)?;
    let rounds = child.artifacts.rounds;
    // A digested child's statement binds the next level's identity too.
    let bound = ChainKind::after(&child.artifacts).with_committed_final(committed);
    let _canon =
        super::wlfm::canon_tiers::level_rows(super::wlfm::ProgramRows::of(&program), rounds);
    let pre = prepare_as_level_bound(stop, index, last, bound, |rate, levers| {
        prepare_level_as(&program, rate, levers, rounds)
    })?;
    Ok((program, pre, marks))
}

/// The level after `child`'s, level `index`: its program and where its arena's pieces end. Its
/// lean tail is the chain's ([`chain_lean_tail`] of the kind above `child`, [`ChainKind::after`]).
pub(super) fn next_program(
    child: &WlfmChild,
    index: usize,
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
    let tail = chain_lean_tail(ChainKind::after(&child.artifacts), index);
    Ok((
        program
            .with_greedy_lean_tail(greedy_lean_tail)
            .with_lean_tail(tail),
        marks,
    ))
}

std::thread_local! {
    /// A test's [`next_beside`] on this thread.
    static NEXT_BESIDE_FOR_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Tests only: [`next_beside`] forced on this thread (`None` restores the
/// default). The driver reads it on its own thread.
#[doc(hidden)]
pub fn set_next_beside_for_test(on: Option<bool>) {
    NEXT_BESIDE_FOR_TEST.with(|c| c.set(on));
}

/// Whether, when level 2 executes beside level 1's prove, its execution is
/// set up and streamed as soon as its program exists, its host preparation
/// (columns, stacks, packs) on a thread of its own beside it
/// ([`stream_next_level_beside`]), where the execution otherwise waits for
/// that preparation. The same program, prebuild and execution: the same
/// proofs. Always, outside a test that forces it off on the driver's thread.
pub fn next_beside() -> bool {
    NEXT_BESIDE_FOR_TEST
        .with(std::cell::Cell::get)
        .unwrap_or(true)
}

/// [`prepare_next`]'s level: its program, its prebuild and its arena's marks.
type PreparedNext = (LfmProgram, WlfmPrebuild, Vec<u32>);

/// Level 2's program and prebuild, and its execution filled beside level 1's
/// prove when it streamed (level 2 streamed over level 1's prove). No prebuild when it was handed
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

/// The last level's share of the card while it proves, when the levels' share is the default
/// (PoC, lane 121): 90 % under the 160-bit suite (`blake2b-320`), none elsewhere. The 160 fixed
/// chain's last level argues every table in one c5 2^30-cells bin, whose GKR trees needed about
/// 0.6 GB more than 85 % gave them, and one was built on the host (+0.7 s a proof). At 88 % the
/// fixed chain's Evaluated last level still built its last one or two small trees (25 MB promises,
/// 11-17 MB left in the ledger) on the host, about 0.05 s each; at 90 % none, the pool's peak
/// 0.04 GiB higher (Box C, lane 118). Only the last level: 88 % for every level made level 1 about
/// 1 s slower on the two large blocks (Box E). A prover's choice, never the proof's.
pub const LAST_LEVEL_CARD_BUDGET_PCT: Option<u64> = if cfg!(feature = "blake2b-320") {
    Some(90)
} else {
    None
};

/// [`LAST_LEVEL_CARD_BUDGET_PCT`] in force while a last level proves; the levels' budget back when
/// dropped. Nothing under a set [`CARD_BUDGET_ENV`], the levels' split or a host build.
struct LastLevelBudget(Option<u64>);

impl LastLevelBudget {
    fn raise(prep: WlfmPrep) -> Self {
        let Some(last_pct) = LAST_LEVEL_CARD_BUDGET_PCT else {
            return Self(None);
        };
        if !matches!(
            prep,
            WlfmPrep::Evaluated | WlfmPrep::EvaluatedBound | WlfmPrep::ClosingHost
        ) || levels_split_acts()
            || card_budget_pct() != Ok(Some(LEVELS_CARD_BUDGET_DEFAULT_PCT))
            || std::env::var(CARD_BUDGET_ENV).is_ok_and(|w| !w.trim().is_empty())
        {
            return Self(None);
        }
        let now = multilinear::gpu::reserve_budget();
        if now == 0 || now == u64::MAX {
            return Self(None);
        }
        let raised = now / LEVELS_CARD_BUDGET_DEFAULT_PCT * last_pct;
        let before = multilinear::gpu::set_reserve_budget(raised);
        eprintln!(
            "LEVELS CARD last level budget: {:.2} GiB ({last_pct} %), {:.2} GiB back after its prove",
            raised as f64 / (1u64 << 30) as f64,
            before as f64 / (1u64 << 30) as f64
        );
        Self(Some(before))
    }
}

impl Drop for LastLevelBudget {
    fn drop(&mut self) {
        if let Some(before) = self.0.take() {
            multilinear::gpu::set_reserve_budget(before);
        }
    }
}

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
/// to this prover, including promises it already holds. The pool keeps its
/// pages for the leaf, which allocates again at once: no trim, and the pages
/// it holds idle count as free ([`multilinear::gpu::settle_card_keeping_pool`]).
fn range_leaf_card(leaf: usize, card: usize) -> Option<u64> {
    use multilinear::gpu;

    let (_, _, free, total) = gpu::settle_card_keeping_pool()?;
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
    *ON.get_or_init(|| math::env_word::switch_or(FREE_BESIDE_ENV, true))
}

/// Drop level 2's filled program on a scoped thread beside the prove.
pub const FREE_L2_BESIDE_ENV: &str = "LAMBDA_VM_LEVELS_FREE_L2_BESIDE";

fn free_l2_beside() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| math::env_word::switch_or(FREE_L2_BESIDE_ENV, false))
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

/// The program moved out whole (for the level-1 program cache), `p` left as [`take_program`]
/// leaves it: no instructions, no column data, every height and schema kept.
fn take_whole_program(p: &mut LfmProgram, sizes: &mut Vec<(usize, usize)>) -> LfmProgram {
    use super::compiler::{ColumnGroup, LfmColumnGroups};
    sizes.push((p.instrs.len(), p.groups.b3l.real_rows));
    let shell_groups = p.groups.as_array().map(|g| ColumnGroup {
        width: g.width,
        real_rows: g.real_rows,
        padded_rows: g.padded_rows,
        data: Vec::new(),
    });
    let shell = LfmProgram {
        page: p.page.clone(),
        instrs: Vec::new(),
        num_addrs: p.num_addrs,
        arena_schema: p.arena_schema.clone(),
        public_len: p.public_len,
        groups: LfmColumnGroups::from_array(shell_groups),
        greedy_lean_tail: p.greedy_lean_tail,
        lean_tail: p.lean_tail,
    };
    std::mem::replace(p, shell)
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
    // The levels' split and its commits share one drain and ledger reading
    // per backend.
    if levels_split_acts() || commits_by_card_acts() {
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

/// Whether [`SETTLE_LATE_ENV`] is on (or this thread's test override).
pub fn settle_late() -> bool {
    if let Some(on) = SETTLE_LATE_FOR_TEST.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| math::env_word::switch_or(SETTLE_LATE_ENV, false))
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
    // A settle drains the second card too whenever the levels' split or its
    // commits place work there, as `card_settle_on` decides.
    let drains_per_settle = if levels_split_acts() || commits_by_card_acts() {
        2
    } else {
        1
    };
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
/// `None` with no round form), so one format runs end to end. A function of the
/// plan, which a verifier derives from its own format: never read from a
/// proof.
pub fn level_rounds(plan: &WhirBlockPlan) -> Option<u8> {
    let (_, n_stack) = plan.group_stack(0);
    match plan.chain_shape(n_stack).form {
        multilinear::whir_chain::RoundForm::Unset => None,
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
/// columns either way. Test-only: the unbound chain's level.
#[cfg(test)]
pub(crate) fn build_level(
    program: LfmProgram,
    rounds: Option<u8>,
    on_host: bool,
    at: (LevelStop, usize),
    last: LastLevel,
) -> Result<Level, String> {
    build_level_bound(program, rounds, on_host, at, last, None)
}

/// [`build_level`], level 1 digested and bound to `bound` when it names a
/// statement ([`prepare_as_level_bound`]).
pub(crate) fn build_level_bound(
    program: LfmProgram,
    rounds: Option<u8>,
    on_host: bool,
    at: (LevelStop, usize),
    last: LastLevel,
    bound: impl Into<ChainKind>,
) -> Result<Level, String> {
    let build = build_of_program(&program, rounds, on_host, at, last, bound)?;
    Ok(Level { program, build })
}

/// [`build_level_bound`]'s build, the program borrowed.
fn build_of_program(
    program: &LfmProgram,
    rounds: Option<u8>,
    on_host: bool,
    at: (LevelStop, usize),
    last: LastLevel,
    bound: impl Into<ChainKind>,
) -> Result<WlfmBuild, String> {
    let hasher = program.hasher(crate::hash_pin::LEVELS_HASH_SOCKET);
    let (place, columns) = if on_host {
        (StackPlace::Host, super::wlfm::ColumnBuild::VERIFIER)
    } else {
        (StackPlace::Card, super::wlfm::ColumnBuild::process())
    };
    let _canon =
        super::wlfm::canon_tiers::level_rows(super::wlfm::ProgramRows::of(program), rounds);
    prepare_as_level_bound(at.0, at.1, last, bound, |rate, levers| {
        super::wlfm::prepare_wlfm_built(program, hasher, rate, levers, rounds, columns)
    })?
    .commit(place)
}

/// The verifier's level `at` derived from its unadmitted program
/// ([`super::wlfm_leg::levels_leg_program_unadmitted`]): its
/// admission (the validator's checks at once,
/// [`super::validator::validate_at_once`]) beside its build, and the program
/// refused unless admitted, before its build is read.
pub(crate) fn build_level_admitting(
    program: LfmProgram,
    rounds: Option<u8>,
    at: (LevelStop, usize),
    last: LastLevel,
    bound: impl Into<ChainKind>,
) -> Result<Level, String> {
    let (build, admitted) = std::thread::scope(|scope| {
        let admitted = scope.spawn(|| {
            let t = std::time::Instant::now();
            let verdict = super::validator::validate_at_once(&program);
            (verdict, t.elapsed().as_secs_f64())
        });
        let build = build_of_program(&program, rounds, true, at, last, bound);
        (build, admitted.join())
    });
    let (verdict, secs) =
        admitted.map_err(|_| "the verifier's admission check panicked on this program: refused")?;
    verdict.map_err(|e| format!("not admissible: {e:?}"))?;
    verify_stamps::census(|| format!("level {} admitted beside its build in {secs:.3}s", at.1));
    Ok(Level {
        program,
        build: build?,
    })
}

/// [`build_level_bound`] from a bound level's program rows alone
/// ([`super::wlfm::prepare_wlfm_shape`]): the same artifacts without their
/// columns, and the same identity, which holds no column. Refused for a level
/// that is not bound.
pub(crate) fn build_level_shape(
    rows: &super::wlfm::ProgramRows,
    rounds: Option<u8>,
    at: (LevelStop, usize),
    last: LastLevel,
    bound: impl Into<ChainKind>,
) -> Result<WlfmBuild, String> {
    let hasher = rows.hasher(crate::hash_pin::LEVELS_HASH_SOCKET);
    let _canon = super::wlfm::canon_tiers::level_rows(*rows, rounds);
    prepare_as_level_bound(at.0, at.1, last, bound, |rate, levers| {
        super::wlfm::prepare_wlfm_shape(rows, hasher, rate, levers, rounds)
    })?
    .commit(StackPlace::Host)
}

/// A level's prebuild by its program, bound to `bound` when it names a
/// statement ([`prepare_as_level_bound`]): the range cluster's leaves.
pub(super) fn prepare_level_program(
    program: &LfmProgram,
    rounds: Option<u8>,
    at: (LevelStop, usize),
    last: LastLevel,
    bound: impl Into<ChainKind>,
) -> Result<WlfmPrebuild, String> {
    let hasher = program.hasher(crate::hash_pin::LEVELS_HASH_SOCKET);
    let _canon =
        super::wlfm::canon_tiers::level_rows(super::wlfm::ProgramRows::of(program), rounds);
    prepare_as_level_bound(at.0, at.1, last, bound, |rate, levers| {
        prepare_wlfm_rounds(program, hasher, rate, levers, rounds)
    })
}

/// Design B: level 1's records put in its program's page order
/// ([`super::designb_host::page_records`]).
fn page_records(
    records: &mut super::executor::LfmRecords,
    page: Option<&std::sync::Arc<super::compiler::PageOrder>>,
) -> Result<f64, String> {
    super::designb_host::page_records(records, page)
}

/// Level `k + 1`'s view of level `k`: its artifacts and the top's word count.
/// The most pieces a streamed execution lands (one bit a piece).
pub(super) const MAX_STREAM_PIECES: usize = 64;

/// Level 2 beside level 1's prove (level 2 streamed over level 1's prove): its program and prebuild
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
    let hasher = program.hasher(crate::hash_pin::LEVELS_HASH_SOCKET);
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
            // PoC (G2): a closing child's closing opening, its last piece.
            if child.artifacts.prep == WlfmPrep::Closing
                && opened.group == child.artifacts.sizes.len()
            {
                let opening = opened.prepared.ok_or("the closing piece's opening")?;
                let words = super::wlfm_leg::wlfm_leg_closing(child, opening)?;
                let _ = tx.send((opened.group + 1, words));
                return Ok(());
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
    stop: LevelStop,
    index: usize,
    last: LastLevel,
    pieces: mpsc::Receiver<(usize, Vec<LfmWord>)>,
    t0: std::time::Instant,
    opts: StreamOpts,
    early: Option<mpsc::SyncSender<WlfmPrebuild>>,
    greedy_lean_tail: bool,
    committed: bool,
) -> Result<StreamedNext, String> {
    let (program, marks) = next_program(&child, index, greedy_lean_tail)?;
    let rounds = child.artifacts.rounds;
    // A digested child's statement binds the next level's identity too.
    let bound = ChainKind::after(&child.artifacts).with_committed_final(committed);
    let prepare = || {
        let _canon =
            super::wlfm::canon_tiers::level_rows(super::wlfm::ProgramRows::of(&program), rounds);
        prepare_as_level_bound(stop, index, last, bound, |rate, levers| {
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
    let hasher = program.hasher(crate::hash_pin::LEVELS_HASH_SOCKET);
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
    landed_piece: impl FnMut(usize),
) -> Result<(super::proof::LfmFilled, NextStream), String> {
    stream_level_over_arenas_filled_by(
        program,
        || Ok(program),
        arena_pieces,
        hasher,
        pieces,
        t0,
        opts,
        landed_piece,
    )
}

/// [`stream_level_over_arenas`] with the trace filled from `fill_program()` (taken once the
/// execution ends): PoC (two cards), a leaf executed in emission order and filled paged.
#[allow(clippy::too_many_arguments)]
pub(super) fn stream_level_over_arenas_filled_by<'p>(
    program: &'p LfmProgram,
    fill_program: impl FnOnce() -> Result<&'p LfmProgram, String>,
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
    let lens: Vec<u32> = arena_pieces.iter().map(|piece| piece.len).collect();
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
            false,
            // Bucketed waves and the fast setup: the same execution and proofs.
            true,
            true,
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
            let want = lens[i];
            if words.len() != want as usize {
                return Err(format!(
                    "piece {i} has {} words, its mark {want}",
                    words.len()
                ));
            }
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
    let t_wait = std::time::Instant::now();
    let fill_program = fill_program()?;
    if opts.paged {
        eprintln!(
            "PAGED LEAF: waited {:.3}s for the paged program after the execution",
            t_wait.elapsed().as_secs_f64()
        );
    }
    // PoC (design B piece 5 on two cards): a paged range leaf's records gathered by its order.
    #[cfg(feature = "parallel")]
    let execution = {
        let mut execution = execution;
        let paged_s = if opts.paged {
            super::designb_host::page_records(&mut execution.records, fill_program.page.as_ref())?
        } else {
            0.0
        };
        if paged_s > 0.0 {
            eprintln!("PAGED LEAF: records gathered in {paged_s:.3}s");
        }
        execution
    };
    times.executed = now();
    let t = std::time::Instant::now();
    let filled = super::proof::lfm_fill_executed_parts(
        fill_program,
        execution,
        hasher,
        times.executed - from,
        super::wlfm::chip_records(),
        None,
        opts.fill_parts,
    );
    times.fill = t.elapsed().as_secs_f64();
    Ok((filled, times))
}

/// [`stream_level_over_arenas_filled_by`] over whole arenas: `program` executed as it is, its
/// records gathered by the page order of `fill_program` (the same program paged) and its traces
/// filled from that program.
pub(super) fn execute_level_filled_by<'p>(
    program: &LfmProgram,
    fill_program: impl FnOnce() -> Result<&'p LfmProgram, String>,
    arenas: &[Vec<LfmWord>],
    hasher: super::HasherKind,
) -> Result<super::proof::LfmFilled, String> {
    let t = std::time::Instant::now();
    #[allow(unused_mut)]
    let mut execution = super::executor::execute(program, arenas)
        .map_err(|e| format!("the program does not execute: {e:?}"))?;
    let fill_program = fill_program()?;
    #[cfg(feature = "parallel")]
    super::designb_host::page_records(&mut execution.records, fill_program.page.as_ref())?;
    Ok(super::proof::lfm_fill_executed_holding(
        fill_program,
        execution,
        hasher,
        t.elapsed().as_secs_f64(),
        super::wlfm::chip_records(),
    ))
}

pub fn child_of(plan: &WhirBlockPlan, level: &Level) -> WlfmChild {
    child_of_build(plan, &level.build, 1)
}

fn child_of_build(plan: &WhirBlockPlan, build: &WlfmBuild, index: usize) -> WlfmChild {
    let carried = if build.artifacts.prep == WlfmPrep::Digested {
        (index - 1) * super::wlfm_leg::DIGEST_PUBLIC_WORDS
    } else if super::designb_tier::TIER_KEY && index >= 2 && build.artifacts.prep.is_closing() {
        // Design B change U: every level above level 1 republishes level 1's columns digest and
        // its identity ([`super::wlfm_leg::wlfm_leg_words`]).
        super::wlfm_leg::DIGEST_PUBLIC_WORDS + super::designb_tier::ID_WORDS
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
pub(crate) fn derive_levels(plan: &WhirBlockPlan, on_host: bool) -> Result<Vec<Level>, String> {
    derive_levels_to(plan, LevelStop::DEFAULT, on_host)
}

/// [`derive_levels`] under the chain stop `stop`, the last level under the
/// process's last-level format ([`super::last_level::last_level`]); test
/// only.
#[cfg(test)]
pub(crate) fn derive_levels_to(
    plan: &WhirBlockPlan,
    stop: LevelStop,
    on_host: bool,
) -> Result<Vec<Level>, String> {
    let last = super::last_level::last_level()?;
    derive_levels_last(plan, stop, last, on_host)
}

/// Every level of `plan`'s unbound chain (level 1's columns in prepared
/// stacks), its programs emitted and built, the last level under the NAMED
/// format `last`: `on_host = false` commits the prepared stacks on the card.
/// It reads no knob. `plan` must be one leaf over every group. Test-only:
/// the tests' reference chain ([`prove_levels`], [`verify_levels`]).
#[cfg(test)]
pub(crate) fn derive_levels_last(
    plan: &WhirBlockPlan,
    stop: LevelStop,
    last: LastLevel,
    on_host: bool,
) -> Result<Vec<Level>, String> {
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
    let level = build_level(program, rounds, on_host, (stop, 1), last)?;
    stamp_build(1, &level.build, &mut lap);
    let mut levels = vec![level];
    while more(&levels)? {
        let child = child_of(plan, levels.last().expect("a level"));
        let rounds = child.artifacts.rounds;
        let index = levels.len() + 1;
        let program = levels_leg_program(&child)?.with_greedy_lean_tail(plan.greedy_lean_tail);
        stamp_program(index, &mut lap);
        let level = build_level(program, rounds, on_host, (stop, index), last)?;
        stamp_build(index, &level.build, &mut lap);
        levels.push(level);
    }
    Ok(levels)
}

/// Tests only: every level of `plan`'s chain bound by evaluation
/// ([`check_stop`]): level 1 digested and bound to the plan's id, each next
/// level over the one below's shape. ⛔ Not an entry: it hands
/// out a digested chain's level 2 (the levels' leg program) with nothing that
/// compares its digest words, so it exists in tests alone. The verifier
/// derives its own and frees level 1 before level 2
/// ([`verify_levels_digested`]).
#[cfg(test)]
pub(crate) fn derive_levels_bound(
    plan: &WhirBlockPlan,
    stop: LevelStop,
    last: LastLevel,
    on_host: bool,
) -> Result<Vec<Level>, String> {
    check_stop(stop)?;
    let level1 = build_level_bound(
        plan.closed_block_program()?,
        level_rounds(plan),
        on_host,
        (stop, 1),
        last,
        Some(*plan.id()),
    )?;
    let mut levels = vec![level1];
    while level_more(stop, levels.len(), &levels.last().expect("a level").build) {
        let child = child_of_build(plan, &levels.last().expect("a level").build, levels.len());
        levels.push(build_level_bound(
            levels_leg_program(&child)?,
            child.artifacts.rounds,
            on_host,
            (stop, levels.len() + 1),
            last,
            ChainKind::after(&child.artifacts),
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
        WlfmPrep::Stacked | WlfmPrep::Closing | WlfmPrep::ClosingHost => "stacks",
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
#[cfg(test)]
pub(crate) fn prove_levels(
    plan: &WhirBlockPlan,
    levels: &[Level],
    base: &BlockWhirProof,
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
        let filled =
            super::wlfm::execute_and_fill(&level.program, &arenas, level.build.artifacts.hasher)?;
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

/// The last-level format of the CLI's BLAKE3 block proof.
pub const DEFAULT_BLOCK_LAST: LastLevel = LastLevel::pinned();

/// Verify a version-9 file under the profile named by its header.
///
/// Proof only: no chain configuration policy is applied. For the ethrex
/// guest, [`super::levels_file::BlockLevelsFile::verify_compression_ethrex`]
/// checks the chain configuration before the proof.
pub(crate) fn verify_blake3_block_compression(
    elf: &[u8],
    statement: crate::block_whir::BlockStatement<'_>,
    file: &[u8],
    compression: ProofCompression,
) -> Result<(), String> {
    verify_blake3_block_compression_using(elf, statement, file, compression, KeyMode::Host)
}

pub(super) fn verify_blake3_block_compression_using(
    elf: &[u8],
    statement: crate::block_whir::BlockStatement<'_>,
    file: &[u8],
    compression: ProofCompression,
    key: KeyMode<'_>,
) -> Result<(), String> {
    use super::last_level::{block_file_version, compression_file_parts, take_group_point_sets};

    let mut lap = Lap::start();
    let body = compression_file_parts(file, compression, block_file_version(compression))?;
    let (sets, body) = take_group_point_sets(body, 1, MAX_LEVELS - 1)?;
    lap.stamp("decode group points");
    let points: Vec<_> = sets.iter().map(Vec::as_slice).collect();
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let last = compression.last();
    check_last_level_format(last)?;
    refuse_a_panic(|| {
        // Design B's release macros are taken only under a verifier key that pins them.
        #[cfg(any(not(feature = "blake2b-320"), feature = "canon-tiers"))]
        super::designb_host::verify::check_macros_pin(key.verifier_key())?;
        // The level-1 ROM likewise (the digest of the bytes parsed).
        #[cfg(any(not(feature = "blake2b-320"), feature = "canon-tiers"))]
        super::designb_host::verify::check_rom_pin(key.verifier_key())?;
        // The K / C bundle likewise (a version-7 key; the walk's shadow mode).
        // Its pin travels down to the walk (`level1_schedule`): review R-KCREPLAY-RO C2.
        #[cfg(any(not(feature = "blake2b-320"), feature = "canon-tiers"))]
        let kc = Some(super::designb_host::verify::check_kc_pin(
            key.verifier_key(),
        )?);
        #[cfg(all(feature = "blake2b-320", not(feature = "canon-tiers")))]
        super::release_files::refuse_key_files()?;
        #[cfg(all(feature = "blake2b-320", not(feature = "canon-tiers")))]
        let kc = None;
        // Design B change U: the tier file likewise.
        super::designb_tier::check_tiers_pin(key.verifier_key())?;
        lap.stamp("release files read and held to the key");
        // Design B with the release key: the plan's lean parts and the walk read the release
        // shape table of the ELF (built once a process).
        let release = match level1_key(LastProof::Tight(body))? {
            #[cfg(any(not(feature = "blake2b-320"), feature = "canon-tiers"))]
            Some(_) => Some(super::whir_block::lean_plan::release_table(elf)?),
            _ => None,
        };
        lap.stamp("release shape table");
        let mut plan =
            verifier_level_plan_using(elf, &format, statement, CapMux::Packed, key, release)?;
        stamp_plan(lap.take());
        // The process never returns freed pages on its own (the prover's
        // allocator posture). Pages kept across blocks are reused by the next
        // plan and level 1 without faulting them in again, so hand them back
        // only past a cap on the process's resident memory: a resident
        // verifier then purges every few blocks, not on every one, and its
        // resident set stays bounded.
        if resident_bytes().is_none_or(|r| r > VERIFY_PURGE_CAP) {
            let _ = crate::alloc_purge::purge_now();
        }
        lap.stamp("purge after the plan");
        let verdict = verify_levels_with_points(
            &plan,
            compression.stop(),
            last,
            LastProof::Tight(body),
            &points,
            true,
            kc,
        );
        lap.take();
        if verdict.is_ok() {
            plan.keep_verified_roots();
        }
        drop(plan);
        lap.stamp("free plan");
        verdict
    })
}

/// Apply the pinned BLAKE3 base parameters, including the
/// group size ([`crate::block_whir::B3_BASE_GROUP_POLYS`]), its GKR ladder
/// ([`crate::block_whir::B3_BASE_GKR_DEFAULT`]), KECCAK_RND's form (its byte
/// lookups argued per group, [`crate::block_whir::B3_BASE_KECCAK_RND`]) and
/// the round form `rounds` — never their environment knobs. The leaf order and round-0 trees are
/// re-checked against the new base. Test-only: the tests' formats on the
/// BLAKE3 base ([`crate::block_whir::BlockFormat::DEFAULT`] is the product's).
#[cfg(test)]
pub fn pin_family(
    mut format: crate::block_whir::BlockFormat,
    rounds: crate::block_whir::B3Rounds,
) -> Result<crate::block_whir::BlockFormat, String> {
    let crate::block_whir::B3Rounds::Whir { shrink, .. } = rounds;
    if !(1..=3).contains(&shrink) {
        return Err(format!("the round form's shrink is 1 to 3, not {shrink}"));
    }
    format.zf.base = BaseFormat::B3_WHIR;
    format.group_polys = crate::block_whir::B3_BASE_GROUP_POLYS;
    format.b3_rounds = rounds;
    format.argue = format
        .argue
        .with_ladder(crate::block_whir::B3_BASE_GKR_DEFAULT);
    format.keccak_rnd = crate::block_whir::B3_BASE_KECCAK_RND;

    format.zf.check_leaves()?;
    format.zf.check_trees()?;
    check_base(&format.zf.base)?;
    Ok(format)
}

/// The levels verifier's plan under `format`: level 1's plan with its
/// prepared roots committed on the host, the base's options under
/// `format.zf` (never the process's), the share form `p · (1/q)` and the cap
/// check `cap_mux`, named before any program is emitted. Neither the share
/// form nor the cap check is read from the environment.
#[cfg(test)]
pub(crate) fn verifier_level_plan(
    elf: &[u8],
    format: &crate::block_whir::BlockFormat,
    statement: crate::block_whir::BlockStatement<'_>,
    cap_mux: CapMux,
) -> Result<WhirBlockPlan, String> {
    verifier_level_plan_using(elf, format, statement, cap_mux, KeyMode::Host, None)
}

/// The verifier's plan; under design B's release key (`release`: the ELF's release shape
/// table) with the plan's lean parts ([`PreparedRootsFrom::VerifierLean`]).
fn verifier_level_plan_using(
    elf: &[u8],
    format: &crate::block_whir::BlockFormat,
    statement: crate::block_whir::BlockStatement<'_>,
    cap_mux: CapMux,
    key: KeyMode<'_>,
    release: Option<&'static super::whir_block::lean_plan::ShapeTable>,
) -> Result<WhirBlockPlan, String> {
    #[cfg(test)]
    if DERIVATION_PANICS_FOR_TEST.with(std::cell::Cell::get) {
        panic!("a test's derivation panic");
    }
    let options = super::proof::block_base_options_under(&format.zf);
    verifier_level_plan_with(elf, &options, format, statement, cap_mux, key, release)
}

/// Tests only: a BLAKE3 verifier's level plan under the fixture's proof
/// options and the packed cap check ([`verifier_level_plan_with`]).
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
        CapMux::Packed,
        KeyMode::Host,
        None,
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
    cap_mux: CapMux,
    key: KeyMode<'_>,
    release: Option<&'static super::whir_block::lean_plan::ShapeTable>,
) -> Result<WhirBlockPlan, String> {
    let roots = match release {
        Some(table) => PreparedRootsFrom::VerifierLean(key, table),
        None => PreparedRootsFrom::Verifier(key),
    };
    let parsed = parsed_elf(elf).map_err(|e| format!("statement: {e:?}"))?;
    level_plan_with(
        crate::block_whir::BlockProgram::loaded(elf, &parsed),
        proof_options,
        format,
        statement,
        roots,
        Some(cap_mux),
        false,
    )
}

/// The verifier's resident cap: past it, after a block's plan, the allocator hands back its
/// free pages ([`verify_blake3_block_compression_using`]); below it they are kept for the next
/// block. 3 GiB: a resident verifier at one thread then purges about every 12 blocks and peaks
/// at the cap plus one block's growth (measured 3.1 GiB at one thread, 3.35 at 12).
const VERIFY_PURGE_CAP: u64 = 3 << 30;

/// The process's resident set (Linux `VmRSS`), `None` where it cannot be read (then the
/// verifier purges every block, as before the cap).
fn resident_bytes() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    status
        .lines()
        .find_map(|l| l.strip_prefix("VmRSS:"))
        .and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<u64>().ok())
        .map(|kib| kib << 10)
}

/// The ELF parsed once a process for the verifier's plans: kept with its bytes, and parsed
/// again only when a call's bytes differ (another guest). The parse of the same bytes is the
/// same program; a block's plan otherwise parses the ELF anew (about 5 ms at one thread).
pub(super) fn parsed_elf(elf: &[u8]) -> Result<std::sync::Arc<executor::elf::Elf>, crate::Error> {
    use std::sync::{Arc, Mutex};
    static KEPT: Mutex<Option<(Vec<u8>, Arc<executor::elf::Elf>)>> = Mutex::new(None);
    let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((bytes, parsed)) = kept.as_ref()
        && bytes.as_slice() == elf
    {
        return Ok(Arc::clone(parsed));
    }
    let parsed =
        Arc::new(executor::elf::Elf::load(elf).map_err(|e| crate::Error::ElfLoad(e.to_string()))?);
    *kept = Some((elf.to_vec(), Arc::clone(&parsed)));
    Ok(parsed)
}

#[cfg(test)]
mod resident_cap_tests {
    /// The resident set the purge cap is held against is read where the process can read it
    /// (Linux): a positive size, below the cap for a test process.
    #[test]
    fn the_resident_set_is_read_on_linux() {
        let r = super::resident_bytes();
        if cfg!(target_os = "linux") {
            let r = r.expect("VmRSS on Linux");
            assert!(r > 0 && r < super::VERIFY_PURGE_CAP);
        } else {
            assert!(r.is_none());
        }
    }
}

#[cfg(test)]
mod parsed_elf_tests {
    /// The kept parse is the same bytes' parse: a second call with the same bytes returns the
    /// kept program, other bytes are parsed anew (and kept), bytes that are no ELF are refused
    /// as the plan refused them (an ELF load error) and leave the kept program alone.
    #[test]
    fn the_kept_elf_is_the_same_bytes_parse() {
        let a: &[u8] = include_bytes!("testdata/basic-program.elf");
        let b: &[u8] = include_bytes!("testdata/poc_rodata_commit.elf");
        let first = super::parsed_elf(a).unwrap();
        let again = super::parsed_elf(a).unwrap();
        assert!(std::sync::Arc::ptr_eq(&first, &again));
        let same = |x: &executor::elf::Elf, y: &executor::elf::Elf| {
            x.entry_point == y.entry_point
                && x.data.len() == y.data.len()
                && x.data
                    .iter()
                    .zip(&y.data)
                    .all(|(s, t)| format!("{s:?}") == format!("{t:?}"))
        };
        assert!(same(&first, &executor::elf::Elf::load(a).unwrap()));
        let other = super::parsed_elf(b).unwrap();
        assert!(!std::sync::Arc::ptr_eq(&first, &other));
        assert!(same(&other, &executor::elf::Elf::load(b).unwrap()));
        assert!(matches!(
            super::parsed_elf(b"not an elf"),
            Err(crate::Error::ElfLoad(_))
        ));
        assert!(std::sync::Arc::ptr_eq(
            &other,
            &super::parsed_elf(b).unwrap()
        ));
    }
}

/// `derive`'s verdict, or a refusal naming its panic: what the public
/// verifier answers for a statement on which a part of its derivation (a
/// frame check, an emitter, a column build) panics.
pub(super) fn refuse_a_panic<T>(derive: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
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

    // Use production count parallelism and record seed timings in the ignored benchmark.
    pub(super) static MEASURE_SEEDS_FOR_TEST: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

#[cfg(test)]
thread_local! {
    /// Tests only: on this thread, the fold pass's groups run on its
    /// workers, as outside the tests ([`fold_on_workers`]).
    pub(crate) static FOLD_ON_WORKERS_FOR_TEST: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// Whether the fold pass's groups run on its workers: always, but under the
/// tests unless a test asks ([`FOLD_ON_WORKERS_FOR_TEST`]), where they run
/// on the caller's thread, the one that holds a test's emitter faults.
fn fold_on_workers() -> bool {
    #[cfg(test)]
    {
        FOLD_ON_WORKERS_FOR_TEST.with(std::cell::Cell::get)
    }
    #[cfg(not(test))]
    {
        true
    }
}

#[cfg(test)]
thread_local! {
    /// Tests only: on this thread, the verifier's plan panics at its start,
    /// as an emitter would on a hostile statement ([`refuse_a_panic`]'s
    /// test).
    pub(crate) static DERIVATION_PANICS_FOR_TEST: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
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

/// A knob's word in this process, through its own refusing parser: unset is
/// the parser's `None`, and a word that is not Unicode is refused by name.
fn knob_word<T>(name: &str, parse: fn(Option<&str>) -> Result<T, String>) -> Result<T, String> {
    match std::env::var(name) {
        Ok(word) => parse(Some(&word)),
        Err(std::env::VarError::NotPresent) => parse(None),
        Err(std::env::VarError::NotUnicode(word)) => Err(format!("{name}={word:?}: not a word")),
    }
}

/// The levels' verifier under a format and proof options of the caller's:
/// the fixture formats and options the tests prove at, the packed cap check
/// and the process's last level. The plan is still derived here, then each digested
/// level checked at its `points` (the run's, [`LevelsRun::digested_points`])
/// and the last proof verified ([`verify_levels_with_digests`]). Test-only.
#[cfg(test)]
pub(crate) fn verify_block_levels_under(
    elf: &[u8],
    proof_options: &crate::ProofOptions,
    format: &crate::block_whir::BlockFormat,
    statement: crate::block_whir::BlockStatement<'_>,
    stop: LevelStop,
    last: &WlfmProof,
    points: &[TablePoints],
) -> Result<(), String> {
    let mut plan = verifier_level_plan_with(
        elf,
        proof_options,
        format,
        statement,
        CapMux::Packed,
        KeyMode::Host,
        None,
    )?;
    let points: Vec<_> = points.iter().map(Vec::as_slice).collect();
    verify_levels_with_digests(&plan, stop, super::last_level::last_level()?, last, &points)?;
    plan.keep_verified_roots();
    Ok(())
}

/// The block's verifier over its last level, against a plan the caller
/// derived: every level derived on the host from `plan` ([`derive_levels`]),
/// `last` verified against the last level's artifacts, and its words claiming
/// the block. It trusts `plan`, its prepared roots included: the tests'
/// reference over the unbound chain.
#[cfg(test)]
pub(crate) fn verify_levels(plan: &WhirBlockPlan, last: &WlfmProof) -> Result<(), String> {
    verify_levels_to(
        plan,
        LevelStop::DEFAULT,
        super::last_level::last_level()?,
        last,
    )
}

/// [`verify_levels`] under the chain stop `stop` and the last level's format
/// `last_level`. Test-only: the unbound chain's verifier.
#[cfg(test)]
pub(crate) fn verify_levels_to(
    plan: &WhirBlockPlan,
    stop: LevelStop,
    last_level: LastLevel,
    last: &WlfmProof,
) -> Result<(), String> {
    let levels = derive_levels_last(plan, stop, last_level, true)?;
    let top = levels.last().expect("a level");
    verify_derived_level(plan, last_level, last, &top.build.artifacts)?;
    let mut lap = Lap::start();
    drop(levels);
    lap.stamp("free levels");
    Ok(())
}

#[cfg(test)]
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
/// evaluation, against a plan the caller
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
/// names both causes. Tests only: the published file's verifier reads the
/// tight final proof ([`verify_blake3_block_compression`]).
#[cfg(test)]
pub(crate) fn verify_levels_digested(
    plan: &WhirBlockPlan,
    stop: LevelStop,
    last_level: LastLevel,
    last: &WlfmProof,
    points: &[Vec<crate::tables::types::FEE>],
) -> Result<(), String> {
    verify_levels_with_digests(plan, stop, last_level, last, &[points])
}

type TablePoints = Vec<Vec<crate::tables::types::FEE>>;

/// Derive and pay every ordinary level's column digest before verifying the
/// final proof. The stopping rule is applied to derived layouts. Tests only:
/// the published file's last proof is tight ([`LastProof::Tight`]).
#[cfg(test)]
pub(crate) fn verify_levels_with_digests(
    plan: &WhirBlockPlan,

    stop: LevelStop,
    last_level: LastLevel,
    last: &WlfmProof,
    points: &[&[Vec<crate::tables::types::FEE>]],
) -> Result<(), String> {
    verify_levels_with_points(
        plan,
        stop,
        last_level,
        LastProof::Legacy(last),
        points,
        false,
        None,
    )
}

/// The last proof as the verifier reads it: the published file's tight body
/// (its block words and digests derived, not carried), or, in tests, a whole
/// proof whose published digests are compared with the derived ones.
#[derive(Clone, Copy)]
enum LastProof<'a> {
    #[cfg(test)]
    Legacy(&'a WlfmProof),
    Tight(&'a [u8]),
}

fn verify_levels_with_points(
    plan: &WhirBlockPlan,
    stop: LevelStop,
    last_level: LastLevel,
    last: LastProof<'_>,
    points: &[&[Vec<crate::tables::types::FEE>]],
    grouped: bool,
    kc: Option<KcPin>,
) -> Result<(), String> {
    check_stop(stop)?;
    let top = plan.top_layout().total();
    let digest_words = super::wlfm_leg::DIGEST_PUBLIC_WORDS;
    if !(1..MAX_LEVELS).contains(&points.len()) {
        return Err("invalid digested level count".into());
    }
    #[cfg(test)]
    if let LastProof::Legacy(proof) = last
        && proof.public_words.len() != top + digest_words * points.len()
    {
        return Err(format!(
            "the last level publishes {} words; with level 1 bound by evaluation it publishes the block's {top} and the columns digests' {}",
            proof.public_words.len(),
            digest_words * points.len()
        ));
    }
    #[cfg(test)]
    let published = |proof: &WlfmProof, index: usize| {
        let from = top + digest_words * (index - 1);
        proof.public_words[from..from + digest_words]
            .iter()
            .map(|(_, w)| *w)
            .collect::<Vec<_>>()
    };
    let mut digests = Vec::with_capacity(points.len() * digest_words);
    let mut lap = Lap::start();
    let level = PiecesLevel {
        of: super::whir_block::PartsOf::Closed,
        name: "level 1",
        at: (stop, 1),
        last: last_level,
        bound: *plan.id(),
    };
    // Design B with the release key: level 1's schedule first (the walk), its shape from the
    // schedule's rows by chip ([`keyed_shape`]); else from the count pass ([`shape_in_pieces`]).
    let key = level1_key(last)?;
    let shape = level1_shape(plan, key, level, points[0], grouped, &mut lap, kc)?;
    // Levels 2 on read level 1's shape and identity alone, never its
    // columns: they are derived beside level 1's fold pass (tests: after
    // it, on this thread, which holds a test's faults).
    let child = child_of_build(plan, shape.build(), 1);
    // Design B change U ([`super::designb_tier`]): levels 2 on looked up by level 1's tier in the
    // release's tier file, never derived; the last level's artifacts rebuilt from the entry.
    // Feature `tier-eval`: the last level's program derived beside level 1 (the upper closure).
    let tier_last = if super::designb_tier::TIER_KEY && !super::designb_tier::TIER_LAST_EVALUATED {
        Some(tier_last_level(
            plan,
            &child,
            stop,
            last_level,
            points.len(),
        )?)
    } else {
        None
    };
    lap.stamp("tier lookup");
    // Design B with the release key: level 1 from the key (the memory premises on its schedule,
    // its digest at the file's points) in place of the pieces fold, beside levels 2 on.
    let level1 = |shape, lap: &mut Lap| level1_check(plan, key, stop, last_level, shape, lap);
    let upper = |lap: &mut Lap| {
        if super::designb_tier::TIER_LAST_EVALUATED {
            let tier = tier_last_level(plan, &child, stop, last_level, points.len());
            lap.stamp("tier lookup and last level derived");
            tier
        } else {
            upper_levels(plan, stop, last_level, last, points, grouped, child, lap)
        }
    };
    let (folded, upper) = if let Some(tier) = tier_last {
        // Every thread on level 1: nothing above it is derived.
        (level1(shape, &mut lap), (Ok(tier), Vec::new(), Vec::new()))
    } else if derive_beside() {
        let armed = verify_stamps::armed();
        std::thread::scope(|scope| {
            let beside = scope.spawn(move || {
                let mut lap = Lap::start();
                if armed {
                    verify_stamps::record_with_census(|| upper(&mut lap))
                } else {
                    (upper(&mut lap), Vec::new(), Vec::new())
                }
            });
            let folded = level1(shape, &mut lap);
            let upper = beside.join().unwrap_or_else(|panic| {
                (
                    Err(format!(
                        "the verifier's derivation panicked on this statement (levels 2 on: \
                         {}): refused",
                        panic
                            .downcast_ref::<String>()
                            .map(String::as_str)
                            .or_else(|| panic.downcast_ref::<&str>().copied())
                            .unwrap_or("no message")
                    )),
                    Vec::new(),
                    Vec::new(),
                )
            });
            (folded, upper)
        })
    } else {
        let folded = level1(shape, &mut lap);
        let upper = match folded {
            Ok(_) => upper(&mut lap),
            Err(_) => Err(String::new()),
        };
        (folded, (upper, Vec::new(), Vec::new()))
    };
    let ((level1, tables, values), level1_points, keyed) = folded?;
    let (upper, stamps, census) = upper;
    match last {
        #[cfg(test)]
        LastProof::Legacy(proof) if !test_hooks::get().skip_digested_check => {
            super::wlfm::compare_digested(
                &level1.artifacts,
                &tables,
                &level1_points,
                &values,
                &published(proof, 1),
            )?
        }
        #[cfg(test)]
        LastProof::Legacy(_) => {}
        LastProof::Tight(_) => {
            // Design B: level 1's digest from the release key's bodies and the block's schedule,
            // at the file's points, when a key is given ([`level1_from_key`], run in place of
            // the pieces fold above); else from the whole paged program.
            let _ = (&tables, &values);
            match keyed {
                Some(words) => digests.extend(words),
                None => {
                    // PoC (design B piece 5): level 1's digest from the whole PAGED program; the
                    // pieces fold above still runs (its values are in emission order) and is
                    // unused.
                    let t = std::time::Instant::now();
                    digests.extend(paged_level1_digest(plan, stop, last_level, &level1_points)?);
                    eprintln!(
                        "PAGED L1 VERIFY: whole paged level 1 derived in {:.3}s",
                        t.elapsed().as_secs_f64()
                    );
                }
            }
        }
    }
    lap.stamp("level 1 digested check");
    drop(level1);
    verify_stamps::replay(stamps, census);
    let UpperLevels {
        last: final_artifacts,
        digests: upper_digests,
    } = upper?;
    digests.extend(upper_digests);
    let decoded;
    let last = match last {
        #[cfg(test)]
        LastProof::Legacy(proof) => proof,
        LastProof::Tight(body) => {
            super::last_level::check_block_form(&final_artifacts)?;
            let shape = super::wire::TightShape::of(&final_artifacts)?;
            let (words, state) = super::whir_block::tight_public_words(plan, &digests);
            decoded = super::wire::decode_tight(body, &shape, words, state)?;
            lap.stamp("decode final proof");
            &decoded
        }
    };
    verify_wlfm(&final_artifacts, last, &last.public_words).map_err(|e| {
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
    drop(final_artifacts);
    lap.stamp("free levels");
    Ok(())
}

/// ★ Design B change U: the chain above level 1 (`child`, level 1's shape and identity) from the
/// release's tier file: its entry by level 1's tier (refused by name when absent), the last
/// level's artifacts rebuilt from the entry's stated shape and closing roots under this verifier's
/// own levers ([`ChainKind::TierClosing`]), their identity recomputed and held to the entry's, and
/// level 1's identity as the words the final proof publishes after level 1's columns digest. The
/// file must carry exactly one point set (level 1's): no level above it is digested.
fn tier_last_level(
    plan: &WhirBlockPlan,
    child: &WlfmChild,
    stop: LevelStop,
    last_level: LastLevel,
    point_sets: usize,
) -> Result<UpperLevels, String> {
    if point_sets != 1 {
        return Err(format!(
            "a tier chain's file carries level 1's points alone, not {point_sets} sets"
        ));
    }
    let file = super::designb_tier::required_tiers()?;
    let last = tier_upper_last(
        plan,
        child,
        TierBase {
            file,
            rule: super::designb_tier::TierFile::rule(stop, last_level),
            greedy_lean_tail: plan.greedy_lean_tail,
        },
        stop,
        last_level,
    )?;
    #[cfg_attr(not(feature = "r2-fault"), allow(unused_mut))]
    let mut id = child.artifacts.program_id;
    // TEST FAULT (feature `r2-fault`, prototype only; must not exist in any PR): the expected
    // level-1 identity with one bit flipped (the refusal test of the id words' binding).
    #[cfg(feature = "r2-fault")]
    if super::route2_open::r2_fault_word().as_deref() == Some("tier-id-flip") {
        id[0] ^= 1;
        eprintln!("R2FAULT tier-id-flip: the verifier expects a flipped level-1 identity");
    }
    Ok(UpperLevels {
        last,
        digests: super::designb_tier::id_words(&id),
    })
}

/// ★ Design B change U: where a tier chain stands. `file` is keyed by the base level
/// ([`super::designb_tier::TierFile::first`]: level 1 on one card, the range join on two) and must
/// state `rule`, the verifier's own; the chain's programs are cut with `greedy_lean_tail` as the
/// prover cuts them above that base.
pub(crate) struct TierBase<'a> {
    pub(crate) file: &'a super::designb_tier::TierFile,
    pub(crate) rule: Vec<u8>,
    pub(crate) greedy_lean_tail: bool,
}

/// ★ Design B change U: the last level of the tier chain above `base` (level 1's child on one
/// card, the range join's on two; its index is `tiers.file.first`): the entry by `base`'s tier
/// (refused by name when absent, or when the file's rule is not `tiers.rule`), the last level's
/// artifacts rebuilt from the entry (closing-host) or its program derived from it (`tier-eval`).
pub(crate) fn tier_upper_last(
    plan: &WhirBlockPlan,
    base: &WlfmChild,
    tiers: TierBase<'_>,
    stop: LevelStop,
    last_level: LastLevel,
) -> Result<WlfmArtifacts, String> {
    super::last_level::refuse_w_before_grind(last_level)?;
    if tiers.file.rule != tiers.rule {
        return Err(
            "the tier file was built under another chain rule (compression, stop, last level, \
             levers, tier rule or range join): refused"
                .into(),
        );
    }
    let entry = tiers
        .file
        .lookup(&super::designb_tier::level1_tier(&base.artifacts))?;
    if super::designb_tier::TIER_LAST_EVALUATED {
        tier_evaluated_last(
            plan,
            base,
            usize::from(tiers.file.first),
            tiers.greedy_lean_tail,
            entry,
            stop,
            last_level,
        )
    } else {
        tier_last_artifacts(entry, last_level)
    }
}

/// Feature `tier-eval`: the last level of a tier entry evaluated by the host. The level below it
/// rebuilt from the entry's stated shape and closing roots under this verifier's own levers (its
/// identity recomputed and held to the entry's), the last level's program emitted over it as the
/// prover emits it ([`next_program`]), admitted and built with its columns
/// ([`build_level_admitting`]), its identity held to the entry's last. A two-level chain's last
/// level stands on level 1 (`level1`, the verifier's own derivation): the entry states no level
/// below it, and the last program is emitted over level 1's shape.
///
/// On two cards the chain stands on the range join (`first` 2, `level1` the join's child): a
/// three-level range chain's last stands on the join as a two-level chain's on level 1.
fn tier_evaluated_last(
    plan: &WhirBlockPlan,
    level1: &WlfmChild,
    first: usize,
    greedy_lean_tail: bool,
    entry: &super::designb_tier::TierEntry,
    stop: LevelStop,
    last_level: LastLevel,
) -> Result<WlfmArtifacts, String> {
    let index = usize::from(entry.levels);
    let derive_last = |child: &WlfmChild| -> Result<WlfmArtifacts, String> {
        let (program, _) = next_program(child, index, greedy_lean_tail)?;
        let Level { program, build } = build_level_admitting(
            program,
            child.artifacts.rounds,
            (stop, index),
            last_level,
            ChainKind::after(&child.artifacts),
        )?;
        drop(program);
        if build.artifacts.program_id != entry.last_id()? {
            return Err(
                "the tier entry's last identity is not the one its derived program gives: refused"
                    .into(),
            );
        }
        Ok(build.artifacts)
    };
    if index == first + 1 {
        if !entry.last.lfm_chunks.is_empty()
            || entry.last.b3l.iter().any(|c| !c.is_empty())
            || entry.last.rounds.is_some()
            || !entry.last_roots.is_empty()
        {
            return Err("a two-level evaluated tier entry states a level below its last".into());
        }
        return derive_last(level1);
    }
    if index < first + 2 {
        return Err("an evaluated tier chain states a closing level below its last".into());
    }
    let below =
        tier_closing_artifacts(&entry.last, entry.last_roots.clone(), last_level, index - 1)?;
    if below.program_id != entry.upper_ids[index - first - 2] {
        return Err(
            "the tier entry's level below the last is not the one its shape and roots give: \
             refused"
                .into(),
        );
    }
    // The level below the last republishes the base's words and the base's columns digest and
    // identity (one card: the block's words and level 1's; two cards: the join's and the join's).
    let child = WlfmChild {
        artifacts: below,
        num_public_words: level1.num_public_words
            + super::wlfm_leg::DIGEST_PUBLIC_WORDS
            + super::designb_tier::ID_WORDS,
        cap_mux: plan.cap_mux(),
    };
    derive_last(&child)
}

/// A non-last tier-closing level `index`'s artifacts in a chain ending in `last_level`, from its
/// stated shape `s` and closing roots `roots` under this verifier's own levers at the levels' rate
/// (the level's identity recomputed from them; the caller holds it to the one it was told).
pub(crate) fn tier_closing_artifacts(
    s: &super::route2_key::LastShape,
    roots: Vec<multilinear::whir_commit::Commitment>,
    last_level: LastLevel,
    index: usize,
) -> Result<WlfmArtifacts, String> {
    let levers = levers_bound(last_level, ChainKind::TierClosing, index, false);
    let u = |l: &[u32]| l.iter().map(|&n| n as usize).collect::<Vec<usize>>();
    // A build without the BLAKE2b tables cannot state them: refused, never dropped.
    #[cfg(not(any(feature = "blake2b-256", feature = "blake2b-320")))]
    if !s.b3l[5].is_empty() || !s.b3l[6].is_empty() {
        return Err("a tier entry states BLAKE2b tables: refused".into());
    }
    let b3l = stated_b3l(&s.b3l);
    super::wlfm::closing_artifacts_from_shape(
        s.lfm_chunks.iter().map(|c| u(c)).collect(),
        b3l,
        level_rate(),
        levers,
        s.rounds,
        roots,
    )
}

/// ★ A build without the BLAKE2b tables refuses a tier that states them (`B2L_ROUND`, `B2L_HEAD`),
/// never drops them: a 128-bit verifier would otherwise build a closing level without the tables
/// the prover committed. (Under a BLAKE2b hash they are read, [`stated_b3l`].)
#[cfg(all(test, not(any(feature = "blake2b-256", feature = "blake2b-320"))))]
mod blake2b_tier_tests {
    #[test]
    fn a_blake3_build_refuses_a_tier_stating_blake2b_tables() {
        for at in [5, 6] {
            let mut s = super::super::route2_key::LastShape {
                lfm_chunks: Vec::new(),
                b3l: Default::default(),
                rounds: Some(2),
            };
            s.b3l[at] = vec![1];
            let last = super::ProofCompression::Three.last();
            let e = super::tier_closing_artifacts(&s, Vec::new(), last, 2).unwrap_err();
            assert!(e.contains("states BLAKE2b tables"), "{e}");
        }
    }
}

/// The lean tables' shape a tier states (`LastShape::b3l`: BLAKE3's rounds, heads, muxes, caps
/// and cap reads, then under a BLAKE2b hash `B2L_ROUND` and `B2L_HEAD`, as
/// [`super::designb_tier::level1_tier`] writes them).
fn stated_b3l(b: &[Vec<u32>; 7]) -> super::b3l_tables::B3lShape {
    let u = |l: &[u32]| l.iter().map(|&n| n as usize).collect::<Vec<usize>>();
    // The BLAKE2b suites' shape has two more fields.
    #[cfg_attr(
        not(any(feature = "blake2b-256", feature = "blake2b-320")),
        allow(clippy::needless_update)
    )]
    super::b3l_tables::B3lShape {
        rounds: u(&b[0]),
        heads: u(&b[1]),
        muxes: u(&b[2]),
        caps: u(&b[3]),
        cap_reads: u(&b[4]),
        #[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
        b2l_rounds: u(&b[5]),
        #[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
        b2l_heads: u(&b[6]),
        ..Default::default()
    }
}

/// The last level of a tier entry: its stated shape and closing roots under this verifier's own
/// levers for the last level of a `levels`-level tier chain, the identity recomputed and compared.
pub(crate) fn tier_last_artifacts(
    entry: &super::designb_tier::TierEntry,
    last_level: LastLevel,
) -> Result<WlfmArtifacts, String> {
    let index = usize::from(entry.levels);
    let levers = levers_bound(last_level, ChainKind::TierClosing, index, true);
    let s = &entry.last;
    if let Some(shrink) = levers.shrink
        && s.rounds != Some(shrink)
    {
        return Err(format!(
            "the tier entry's last round form is not its shrink {shrink}: refused"
        ));
    }
    let u = |l: &[u32]| l.iter().map(|&n| n as usize).collect::<Vec<usize>>();
    // A build without the BLAKE2b tables cannot state them: refused, never dropped.
    #[cfg(not(any(feature = "blake2b-256", feature = "blake2b-320")))]
    if !s.b3l[5].is_empty() || !s.b3l[6].is_empty() {
        return Err("a tier entry states BLAKE2b tables: refused".into());
    }
    let b3l = stated_b3l(&s.b3l);
    let a = super::wlfm::closing_artifacts_from_shape(
        s.lfm_chunks.iter().map(|c| u(c)).collect(),
        b3l,
        last_level.rate,
        levers,
        s.rounds,
        entry.last_roots.clone(),
    )?;
    if a.program_id != entry.last_id()? {
        return Err(
            "the tier entry's last identity is not the one its shape and roots give: refused"
                .into(),
        );
    }
    if super::designb_tier::last_recut(&a.lfm_chunks, &a.b3l, last_level, index, s.rounds).is_some()
    {
        return Err(
            "the tier entry's last level is not recut (its heads, selects and rounds are cut as \
             in the format before the recut): refused"
                .into(),
        );
    }
    // The prover's own rule: a build whose last level the host evaluates keeps paths.
    if last_path_form(ChainKind::TierClosing) == multilinear::whir_chain::PathForm::Frontier {
        a.with_frontier()
    } else {
        Ok(a)
    }
}

/// PoC (design B piece 5): level 1's columns digest at `points` from the WHOLE program, paged as
/// the prover pages it (the census on for its walk, so the compile joins in page order).
fn paged_level1_digest(
    plan: &WhirBlockPlan,
    stop: LevelStop,
    last_level: LastLevel,
    points: &[Vec<crate::tables::types::FEE>],
) -> Result<Vec<super::LfmWord>, String> {
    use super::builder::census_hook as hook;
    hook::ON.with(|o| o.set(true));
    hook::N.with(|n| n.set(0));
    hook::MARKS.with(|m| m.borrow_mut().clear());
    let made = super::compiler::paging::with_v3_cuts(
        plan,
        super::compiler::paging::PagedBy::Verifier,
        || plan.closed_block_program_marked_timed(true),
    );
    hook::ON.with(|o| o.set(false));
    // The verifier's paged program owns its page order; nothing process-wide to clear.
    let (program, _, _) = made?;
    super::validator::validate(&program).map_err(|e| format!("not admissible: {e:?}"))?;
    let level = build_level_bound(
        program,
        level_rounds(plan),
        true,
        (stop, 1),
        last_level,
        Some(*plan.id()),
    )?;
    super::wlfm::derive_digest_words(&level.build.artifacts, points)
}

/// Design B: level 1's columns digest from the release key ([`super::designb_host::verify`]):
/// the memory premises on the block's schedule (walked before the shape: [`keyed_shape`]), the
/// key's bodies laid out as the prover pages them, each digested table's columns at its point.
#[cfg(any(not(feature = "blake2b-320"), feature = "canon-tiers"))]
fn level1_from_key(
    plan: &WhirBlockPlan,
    key: &super::designb_host::verify::ReleaseKey,
    stop: LevelStop,
    last_level: LastLevel,
    keyed: &KeyedShape<'_>,
    lap: &mut Lap,
) -> Result<Vec<super::LfmWord>, String> {
    use super::designb_host::verify;
    let KeyedShape {
        build,
        points,
        tables,
        rows,
        sched,
        sched_s,
    } = keyed;
    let (artifacts, sched_s) = (&build.artifacts, *sched_s);
    let t = std::time::Instant::now();
    let one_by_one = verify::check_premises(key, sched)?;
    lap.stamp("level 1 key: memory premises");
    let (mine, st) = verify::level1_values(
        key,
        sched,
        artifacts,
        rows,
        plan.closed_block_builder().b3_lean(),
        tables,
        points,
    )?;
    if std::env::var("DBV_CROSS").is_ok_and(|v| v == "1") {
        cross_check_level1(plan, stop, last_level, tables, points, &mine)?;
    }
    let [e0, e1, e2] = verify::take_v3_eval_ms();
    let words = super::wlfm::digest_of_values(artifacts, tables, points, &mine)?;
    lap.stamp("level 1 key: evaluation + digest");
    eprintln!(
        "DBV L1 VERIFY: level 1 from the release key in {:.3}s (schedule {sched_s:.3}s over {} \
         leaves in {} entries; premises {one_by_one} reads one by one; runs {:.3}s (checks \
         {:.3}s) layout {:.3}s paged tables {:.3}s (point {e0:.1} templates {e1:.1} pages {e2:.1} \
         CPU ms) B3L {:.3}s fixed {:.3}s)",
        sched_s + t.elapsed().as_secs_f64(),
        sched.leaves,
        sched.entries.len(),
        st.runs,
        st.checks,
        st.layout,
        st.paged,
        st.b3l,
        st.fixed
    );
    Ok(words)
}

/// What level 1's check hands on: the pieces (its shape's build, its digested tables, the
/// fold's values: none on the key path), its points, and its digest when the key made it.
type Level1Checked<'a> = (
    Level1Pieces,
    PointsForTables<'a>,
    Option<Vec<super::LfmWord>>,
);

/// The design B release key a Tight proof's level 1 is checked from, if one is given.
#[cfg(any(not(feature = "blake2b-320"), feature = "canon-tiers"))]
type Level1Key = Option<&'static super::designb_host::verify::ReleaseKey>;
#[cfg(all(feature = "blake2b-320", not(feature = "canon-tiers")))]
type Level1Key = Option<std::convert::Infallible>;

/// The K / C pin a verify entry hands down to its walk; a BLAKE2b-320 build has no walk.
#[cfg(any(not(feature = "blake2b-320"), feature = "canon-tiers"))]
use super::designb_host::verify::KcPin;
#[cfg(all(feature = "blake2b-320", not(feature = "canon-tiers")))]
type KcPin = std::convert::Infallible;

#[cfg(any(not(feature = "blake2b-320"), feature = "canon-tiers"))]
fn level1_key(last: LastProof<'_>) -> Result<Level1Key, String> {
    match last {
        LastProof::Tight(_) => super::designb_host::verify::release_key(),
        #[cfg(test)]
        LastProof::Legacy(_) => Ok(None),
    }
}

#[cfg(all(feature = "blake2b-320", not(feature = "canon-tiers")))]
fn level1_key(_: LastProof<'_>) -> Result<Level1Key, String> {
    Ok(None)
}

/// Level 1's check: from the release key when one is given ([`level1_from_key`]: no pieces
/// fold; the schedule, shape and points from [`keyed_shape`]), else the pieces fold.
fn level1_check<'a>(
    plan: &WhirBlockPlan,
    key: Level1Key,
    stop: LevelStop,
    last_level: LastLevel,
    shape: Level1Shape<'a>,
    lap: &mut Lap,
) -> Result<Level1Checked<'a>, String> {
    match (key, shape) {
        #[cfg(any(not(feature = "blake2b-320"), feature = "canon-tiers"))]
        (Some(key), Level1Shape::Keyed(keyed)) => {
            let words = level1_from_key(plan, key, stop, last_level, &keyed, lap)?;
            let KeyedShape {
                build,
                points,
                tables,
                ..
            } = *keyed;
            Ok(((build, tables, Vec::new()), points, Some(words)))
        }
        (None, Level1Shape::Pieces(shape)) => {
            #[cfg(all(feature = "blake2b-320", not(feature = "canon-tiers")))]
            let _ = (stop, last_level);
            let (pieces, points) = fold_in_pieces(plan, *shape, lap)?;
            Ok((pieces, points, None))
        }
        _ => Err("level 1's shape is not its check's (the release key's or the pieces')".into()),
    }
}

/// Level 1's shape as its check derives it: under the release key from the walk's schedule
/// ([`keyed_shape`]), else from the count pass ([`shape_in_pieces`]).
enum Level1Shape<'a> {
    Pieces(Box<PiecesShape<'a>>),
    #[cfg(any(not(feature = "blake2b-320"), feature = "canon-tiers"))]
    Keyed(Box<KeyedShape<'a>>),
}

impl Level1Shape<'_> {
    fn build(&self) -> &WlfmBuild {
        match self {
            Self::Pieces(shape) => &shape.build,
            #[cfg(any(not(feature = "blake2b-320"), feature = "canon-tiers"))]
            Self::Keyed(shape) => &shape.build,
        }
    }
}

/// Design B: level 1's schedule (the walk, [`super::designb_host::verify::level1_schedule`]),
/// its shape from the schedule's rows by chip (each leaf's body's rows, the key's) and the file's
/// points checked against it. The schedule is the verifier's derivation of level 1's program, so
/// its rows are the program's: no count pass emits the program a second time.
#[cfg(any(not(feature = "blake2b-320"), feature = "canon-tiers"))]
pub(crate) struct KeyedShape<'a> {
    pub(crate) build: WlfmBuild,
    pub(crate) points: PointsForTables<'a>,
    pub(crate) tables: Vec<(usize, u8, usize)>,
    pub(crate) rows: super::wlfm::ProgramRows,
    pub(crate) sched: super::designb_host::verify::EntrySchedule,
    /// The walk's seconds (a report).
    pub(crate) sched_s: f64,
}

/// [`Level1Shape`] of `level` under `key`.
fn level1_shape<'a>(
    plan: &WhirBlockPlan,
    key: Level1Key,
    level: PiecesLevel<'_>,
    points: &'a [Vec<crate::tables::types::FEE>],
    grouped: bool,
    lap: &mut Lap,
    kc: Option<KcPin>,
) -> Result<Level1Shape<'a>, String> {
    #[cfg(all(feature = "blake2b-320", not(feature = "canon-tiers")))]
    let _ = kc;
    match key {
        #[cfg(any(not(feature = "blake2b-320"), feature = "canon-tiers"))]
        Some(key) => keyed_shape(plan, key, level, points, grouped, lap, kc)
            .map(|shape| Level1Shape::Keyed(Box::new(shape))),
        #[cfg(all(feature = "blake2b-320", not(feature = "canon-tiers")))]
        Some(never) => match never {},
        None => shape_in_pieces(plan, level, points, grouped, lap)
            .map(|shape| Level1Shape::Pieces(Box::new(shape))),
    }
}

/// [`KeyedShape`]: the walk, the shape of its rows by chip, the points checked.
#[cfg(any(not(feature = "blake2b-320"), feature = "canon-tiers"))]
pub(crate) fn keyed_shape<'a>(
    plan: &WhirBlockPlan,
    key: &super::designb_host::verify::ReleaseKey,
    level: PiecesLevel<'_>,
    points: &'a [Vec<crate::tables::types::FEE>],
    grouped: bool,
    lap: &mut Lap,
    kc: Option<KcPin>,
) -> Result<KeyedShape<'a>, String> {
    let PiecesLevel {
        of,
        name,
        at,
        last,
        bound,
    } = level;
    let t = std::time::Instant::now();
    let sched = super::designb_host::verify::level1_schedule(plan, of, key, kc)?;
    let sched_s = t.elapsed().as_secs_f64();
    lap.stamp(&format!("{name} key: schedule"));
    let totals = sched.totals(key)?;
    let (rows, build) = level_shape_of_totals(plan, totals, at, last, bound)?;
    let points = points_for_tables(&build.artifacts, points, grouped)?;
    let tables = super::wlfm::check_digested_points(&build.artifacts, &points)?;
    verify_stamps::census(|| format!("{name} rows by chip (the schedule's): {totals:?}"));
    lap.stamp(&format!("{name} shape"));
    Ok(KeyedShape {
        build,
        points,
        tables,
        rows,
        sched,
        sched_s,
    })
}

/// Diagnostic (`DBV_CROSS=1`): each digested table's values from the key against the whole
/// paged program's, at the same points; prints the tables and columns that differ.
#[cfg(any(not(feature = "blake2b-320"), feature = "canon-tiers"))]
fn cross_check_level1(
    plan: &WhirBlockPlan,
    stop: LevelStop,
    last_level: LastLevel,
    tables: &[(usize, u8, usize)],
    points: &[Vec<crate::tables::types::FEE>],
    mine: &[Vec<crate::tables::types::FEE>],
) -> Result<(), String> {
    use super::builder::census_hook as hook;
    hook::ON.with(|o| o.set(true));
    hook::N.with(|n| n.set(0));
    hook::MARKS.with(|m| m.borrow_mut().clear());
    let made = super::compiler::paging::with_v3_cuts(
        plan,
        super::compiler::paging::PagedBy::Verifier,
        || plan.closed_block_program_marked_timed(true),
    );
    hook::ON.with(|o| o.set(false));
    let (program, _, _) = made?;
    let level = build_level_bound(
        program,
        level_rounds(plan),
        true,
        (stop, 1),
        last_level,
        Some(*plan.id()),
    )?;
    cross_check_tables("level 1", &level.build.artifacts, tables, points, mine)
}

/// [`cross_check_level1`]'s comparison, also a two-card range leaf's: `a` the artifacts of program
/// `name` built whole, `mine` the values the verifier computed.
#[cfg(any(not(feature = "blake2b-320"), feature = "canon-tiers"))]
pub(crate) fn cross_check_tables(
    name: &str,
    a: &WlfmArtifacts,
    tables: &[(usize, u8, usize)],
    points: &[Vec<crate::tables::types::FEE>],
    mine: &[Vec<crate::tables::types::FEE>],
) -> Result<(), String> {
    // The columns the verifier computes: the digest's own rule (under witness multiplicities a
    // table's send counts are the prover's witness and leave the digest, `digested_columns`).
    let airs = a.airs();
    let refs = airs.air_refs();
    let (mut bad, mut free_differ) = (0usize, 0usize);
    for (k, &(t, _, count)) in tables.iter().enumerate() {
        let theirs = super::wlfm::evaluate_columns_at(&a.evaluated[t], &points[k])?;
        let air = refs
            .get(t)
            .ok_or_else(|| format!("DBV CROSS: table {t} has no AIR"))?;
        let kept = super::wlfm::digested_columns(a.witness_mult, air.bus_interactions(), count)?;
        let (cols, free): (Vec<usize>, Vec<usize>) = (0..theirs.len())
            .filter(|&c| mine[k].get(c) != Some(&theirs[c]))
            .partition(|c| kept.contains(c));
        free_differ += free.len();
        if !cols.is_empty() {
            bad += 1;
            if bad <= 12 {
                eprintln!("DBV CROSS: {name} table {t} columns differ: {cols:?}");
            }
        }
    }
    eprintln!(
        "DBV CROSS: {bad} of {} tables differ in the columns the verifier computes ({free_differ} \
         witness multiplicity columns, out of the digest, differ) ({name})",
        tables.len()
    );
    if bad > 0 {
        return Err(format!(
            "design B verify: {name} from the key and the paged program differ in {bad} of {} \
             tables",
            tables.len()
        ));
    }
    Ok(())
}

/// Levels 2 on, as the verifier derives them: the last level's build, and
/// each digested level's columns digest at the file's points (tests: each
/// compared with the last proof's published one).
struct UpperLevels {
    last: WlfmArtifacts,
    digests: Vec<super::LfmWord>,
}

/// Whether levels 2 on are derived beside level 1's fold pass: always, but
/// under the tests, where they follow it on the caller's thread.
fn derive_beside() -> bool {
    cfg!(not(test))
}

/// Levels 2 on, from level 1's shape (`child`): each level's program, its
/// admission and build; each digested level's digest at its points; up to
/// the last level, whose build is returned. The stop rule reads the derived
/// layouts.
#[allow(clippy::too_many_arguments)]
fn upper_levels(
    plan: &WhirBlockPlan,
    stop: LevelStop,
    last_level: LastLevel,
    #[cfg_attr(not(test), allow(unused_variables))] last: LastProof<'_>,
    points: &[&[Vec<crate::tables::types::FEE>]],
    grouped: bool,
    mut child: WlfmChild,
    lap: &mut Lap,
) -> Result<UpperLevels, String> {
    #[cfg(test)]
    let published = |proof: &WlfmProof, index: usize| {
        let top = plan.top_layout().total();
        let digest_words = super::wlfm_leg::DIGEST_PUBLIC_WORDS;
        let from = top + digest_words * (index - 1);
        proof.public_words[from..from + digest_words]
            .iter()
            .map(|(_, w)| *w)
            .collect::<Vec<_>>()
    };
    let mut digests = Vec::new();
    let _ = verify_stamps::take_part_ends();
    for index in 2..=MAX_LEVELS {
        let program = super::wlfm_leg::levels_leg_program_unadmitted(&child)?
            .with_greedy_lean_tail(plan.greedy_lean_tail);
        stamp_program(index, lap);
        verify_stamps::census_program(index, &program);
        let level = build_level_admitting(
            program,
            child.artifacts.rounds,
            (stop, index),
            last_level,
            ChainKind::after(&child.artifacts),
        )?;
        stamp_build(index, &level.build, lap);
        let Level { program, build } = level;
        drop(program);
        // Hand back the program's pages (level 2's is the largest freed block).
        let _ = crate::alloc_purge::purge_now();
        lap.stamp(&format!("free level {index}'s program"));
        if !level_more(stop, index, &build) {
            if points.len() != index - 1 {
                return Err(format!(
                    "the chain has {} digested levels, file carries {}",
                    index - 1,
                    points.len()
                ));
            }
            return Ok(UpperLevels {
                last: build.artifacts,
                digests,
            });
        }
        let at = points
            .get(index - 1)
            .ok_or_else(|| format!("the file carries no points for digested level {index}"))?;
        let at = points_for_tables(&build.artifacts, at, grouped)?;
        match last {
            #[cfg(test)]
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
const COUNT_WORKERS: usize = 12;
/// The threads that emit, check and fold level 1's group pieces, a chunk of
/// each at a time.
const PIECE_WORKERS: usize = 12;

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
/// and each one's column values at its point, in table order, and the
/// points a table (`points` are one a group when `grouped`, as the
/// published file carries them). Every refusal is an error.
#[cfg(test)]
pub(crate) fn level1_in_pieces(
    plan: &WhirBlockPlan,
    stop: LevelStop,
    last_level: LastLevel,
    points: &[Vec<crate::tables::types::FEE>],
    grouped: bool,
    lap: &mut Lap,
) -> Result<(Level1Pieces, TablePoints), String> {
    level1_with_points(plan, stop, last_level, points, grouped, lap)
        .map(|(pieces, points)| (pieces, points.into_owned()))
}

pub(crate) type PointsForTables<'a> = std::borrow::Cow<'a, [Vec<crate::tables::types::FEE>]>;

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

#[cfg(test)]
fn level1_with_points<'a>(
    plan: &WhirBlockPlan,
    stop: LevelStop,
    last_level: LastLevel,
    points: &'a [Vec<crate::tables::types::FEE>],
    grouped: bool,
    lap: &mut Lap,
) -> Result<(Level1Pieces, PointsForTables<'a>), String> {
    level_in_pieces(
        plan,
        PiecesLevel {
            of: super::whir_block::PartsOf::Closed,
            name: "level 1",
            at: (stop, 1),
            last: last_level,
            bound: *plan.id(),
        },
        points,
        grouped,
        lap,
    )
}

/// A level derived in pieces ([`level_in_pieces`]): the program (the closed
/// block program, level 1, or a range leaf), its name in the stamps, its
/// place in the chain and the last level's format it is shaped under, and
/// the statement its identity is bound to.
pub(crate) struct PiecesLevel<'n> {
    pub(crate) of: super::whir_block::PartsOf,
    pub(crate) name: &'n str,
    pub(crate) at: (LevelStop, usize),
    pub(crate) last: LastLevel,
    pub(crate) bound: multilinear::whir_commit::Commitment,
}

fn pieces_level_shape(
    plan: &WhirBlockPlan,
    pieces: &super::pieces::PiecesPlan,
    at: (LevelStop, usize),
    last: LastLevel,
    bound: multilinear::whir_commit::Commitment,
) -> Result<(super::wlfm::ProgramRows, WlfmBuild), String> {
    level_shape_of_totals(plan, pieces.totals, at, last, bound)
}

/// A level's shape-only build from its program's rows by chip (`totals`): the count pass's
/// ([`pieces_level_shape`]) or design B's schedule's ([`keyed_shape`]).
fn level_shape_of_totals(
    plan: &WhirBlockPlan,
    totals: [usize; super::compiler::NUM_CHIPS],
    at: (LevelStop, usize),
    last: LastLevel,
    bound: multilinear::whir_commit::Commitment,
) -> Result<(super::wlfm::ProgramRows, WlfmBuild), String> {
    let width = super::compiler::emit_rows(&[], 0, 0)
        .into_array()
        .map(|b| b.width);
    let rows = super::wlfm::ProgramRows {
        greedy_lean_tail: false,
        lean_tail: level_lean_tail(at.1),
        real: totals,
        width,
    };
    let build = build_level_shape(&rows, level_rounds(plan), at, last, Some(bound))?;
    Ok((rows, build))
}

/// Design B change U census: the tier key of `plan`'s level 1 with rows by chip `totals` (the
/// level-2 child, the shape everything level 2's program is a function of, with level 1's
/// identity and bound statement cleared) and level 1's identity. With `level2`, level 2's
/// instructions too (the same-tier diff).
pub fn designb_tier_key(
    plan: &WhirBlockPlan,
    totals: [usize; super::compiler::NUM_CHIPS],
    level2: bool,
) -> Result<
    (
        String,
        multilinear::whir_commit::Commitment,
        Option<Vec<super::instr::Instr>>,
    ),
    String,
> {
    let (_rows, build) = level_shape_of_totals(
        plan,
        totals,
        (LevelStop::DEFAULT, 1),
        DEFAULT_BLOCK_LAST,
        *plan.id(),
    )?;
    let child = child_of_build(plan, &build, 1);
    let id = child.artifacts.program_id;
    let instrs = if level2 {
        Some(super::wlfm_leg::levels_leg_program(&child)?.instrs)
    } else {
        None
    };
    let mut a = child.artifacts;
    a.program_id = [0; std::mem::size_of::<multilinear::whir_commit::Commitment>()];
    a.bound = None;
    Ok((
        format!(
            "{a:?} | words {} | cap {:?}",
            child.num_public_words, child.cap_mux
        ),
        id,
        instrs,
    ))
}

/// Design B change U: level 1's shape-only build from its rows by chip `totals` under
/// `compression` (the verifier's key path's [`level_shape_of_totals`]).
pub(crate) fn level1_shape_for_tiers(
    plan: &WhirBlockPlan,
    totals: [usize; super::compiler::NUM_CHIPS],
    compression: ProofCompression,
) -> Result<(super::wlfm::ProgramRows, WlfmBuild), String> {
    level_shape_of_totals(
        plan,
        totals,
        (compression.stop(), 1),
        compression.last(),
        *plan.id(),
    )
}

/// ★ Design B change U, the release ([`super::designb_tier`]): the tier entry of `plan`'s level 1
/// with rows by chip `totals` (its shape-only build, as the verifier's key path derives it) under
/// `compression`: the chain above it derived, admitted and committed on the host.
pub(crate) fn designb_tier_entry(
    plan: &WhirBlockPlan,
    totals: [usize; super::compiler::NUM_CHIPS],
    compression: ProofCompression,
) -> Result<super::designb_tier::TierEntry, String> {
    let (stop, last) = (compression.stop(), compression.last());
    let (_rows, build) = level_shape_of_totals(plan, totals, (stop, 1), last, *plan.id())?;
    tier_chain(plan, child_of_build(plan, &build, 1), stop, last)
}

/// Design B change U, the release: the chain above the level-1 tier of entry `old` (its chunks
/// stated), built as [`designb_tier_entry`] builds a statement's and held to that entry
/// ([`holds_old_last`]): the upper levels are a function of the tier alone. `plan` gives the round
/// form and the word layout.
pub(crate) fn tier_entry_of_shape(
    plan: &WhirBlockPlan,
    old: super::designb_tier::OldEntry<'_>,
    compression: ProofCompression,
) -> Result<super::designb_tier::TierEntry, String> {
    let (stop, last) = (compression.stop(), compression.last());
    let build = stated_level(plan, &old.entry.l1, (stop, 1), last)?;
    let child = child_of_build(plan, &build, 1);
    tier_chain_from(plan, child, 1, plan.greedy_lean_tail, stop, last, Some(old))
}

/// The shape-only build of a digested base level at `at` (1: level 1; 2: the range join) from its
/// tier `l1` alone, its chunks stated, bound to `plan`'s identity: which statement binds a base
/// level enters no level above it under change U.
pub(crate) fn stated_level(
    plan: &WhirBlockPlan,
    l1: &super::route2_key::LastShape,
    at: (LevelStop, usize),
    last: LastLevel,
) -> Result<WlfmBuild, String> {
    use super::compiler::chip;
    use super::wlfm::canon_tiers::{self as ct, Mode};
    // A build without the BLAKE2b tables cannot state them: refused, never dropped.
    #[cfg(not(any(feature = "blake2b-256", feature = "blake2b-320")))]
    if !l1.b3l[5].is_empty() || !l1.b3l[6].is_empty() {
        return Err("a base level's tier states BLAKE2b tables: refused".into());
    }
    let u = |l: &[u32]| l.iter().map(|&n| n as usize).collect::<Vec<usize>>();
    let b3l = stated_b3l(&l1.b3l);
    // Every table of the tier filled: which rows are real is no part of a level's shape.
    let mut totals = [0usize; super::compiler::NUM_CHIPS];
    let groups = [
        chip::CONST,
        chip::BALU,
        chip::XALU,
        chip::SELECT,
        chip::BITDEC,
        chip::LANES,
        chip::HINT,
        chip::PUBLIC,
    ];
    for (c, chunks) in groups.into_iter().zip(&l1.lfm_chunks) {
        totals[c] = u(chunks).iter().sum();
    }
    for (c, chunks) in [
        (chip::B3L, &b3l.heads),
        (chip::MUX, &b3l.muxes),
        (chip::CAP, &b3l.caps),
        (chip::CAP_READ, &b3l.cap_reads),
    ] {
        totals[c] = chunks.iter().sum();
    }
    // A compression has a row in the heads and seven in the rounds: as many as both hold.
    let rounds = b3l.rounds.iter().sum::<usize>() / super::blake3_lean::ROUNDS;
    totals[chip::B3L] = totals[chip::B3L].min(rounds);
    // BLAKE2b's likewise: a row in its heads and twelve in its rounds.
    totals[chip::B2L] = b3l
        .b2l_heads()
        .iter()
        .sum::<usize>()
        .min(b3l.b2l_rounds().iter().sum::<usize>() / super::blake2b_lean::ROUNDS);
    let stated = ct::Stated {
        lfm: l1.lfm_chunks.iter().map(|c| u(c)).collect(),
        b3l,
    };
    let mode = Mode::Stated(ct::register_stated(stated));
    let (_rows, build) = ct::trial(mode, || {
        level_shape_of_totals(plan, totals, at, last, *plan.id())
    })?;
    if super::designb_tier::level1_tier(&build.artifacts) != *l1 {
        return Err("the stated tier is not the shape it builds".into());
    }
    Ok(build)
}

/// Design B change U, the chain recount: a level's WHIR opening chains as its verifier cuts them
/// ([`multilinear::stacked_eval::index_chains`]): each group's stack, then each prepared or
/// closing stack (a host-verified closing stack, [`WlfmPrep::ClosingHost`], shares the main
/// stack's chain: listed, not counted).
pub(crate) fn chain_census(a: &WlfmArtifacts) -> Result<String, String> {
    let group = a.config.format.group;
    let shapes = a.stacked_shapes(&a.airs())?;
    let (layouts, _) = crate::multilinear_prove::stacks(&shapes, &a.sizes, &a.config)
        .map_err(|e| format!("{e:?}"))?;
    let groups: Vec<usize> = layouts
        .iter()
        .map(|l| multilinear::stacked_eval::index_chains(l.num_polys(), group).len())
        .collect();
    let stacks: Vec<usize> = a
        .stacks
        .iter()
        .map(|s| multilinear::stacked_eval::index_chains(s.layout.num_polys(), group).len())
        .collect();
    let counted = groups.iter().sum::<usize>()
        + if a.prep == WlfmPrep::ClosingHost {
            0
        } else {
            stacks.iter().sum::<usize>()
        };
    Ok(format!(
        "prep {:?} chains {counted} (groups {groups:?}, stacks {stacks:?}, polys {:?})",
        a.prep,
        layouts.iter().map(|l| l.num_polys()).collect::<Vec<_>>()
    ))
}

/// ★ Design B change U: the tier chain above level 1's shape-only `child`, each level emitted as
/// the prover emits it ([`next_program`]), admitted and built on the host as the verifier built
/// it ([`build_level_admitting`]), to the last (host-verified, [`WlfmPrep::ClosingHost`]).
pub(crate) fn tier_chain(
    plan: &WhirBlockPlan,
    child: WlfmChild,
    stop: LevelStop,
    last: LastLevel,
) -> Result<super::designb_tier::TierEntry, String> {
    tier_chain_from(plan, child, 1, plan.greedy_lean_tail, stop, last, None)
}

/// A rebuilt chain's last level held to the entry `old` it is rebuilt from: `program` (its last
/// level's, of `levels` levels) proved at the entry's stated tables must give the entry's closing
/// roots and identity. The roots commit to every instruction of the program, whose constants are
/// the level below's identity and roots, so this anchors the whole chain, one with no level between
/// the base and the last included: only the cut of the last level can then differ, and its query
/// grind where the entry's rule is the one before it (the entry is held at its own rule's).
pub(crate) fn holds_old_last(
    program: &LfmProgram,
    rounds: Option<u8>,
    at: (LevelStop, usize),
    kind: ChainKind,
    old: super::designb_tier::OldEntry<'_>,
) -> Result<(), String> {
    use super::wlfm::canon_tiers::{self as ct, Mode};
    let super::designb_tier::OldEntry { entry: old, last } = old;
    if at.1 != usize::from(old.levels) {
        return Err(format!(
            "the rebuilt chain has {} levels and the entry {}: refused",
            at.1, old.levels
        ));
    }
    let u = |l: &[u32]| l.iter().map(|&n| n as usize).collect::<Vec<usize>>();
    let s = &old.last;
    // The BLAKE2b suites' shape has two more fields (empty here).
    #[cfg_attr(
        not(any(feature = "blake2b-256", feature = "blake2b-320")),
        allow(clippy::needless_update)
    )]
    let b3l = super::b3l_tables::B3lShape {
        rounds: u(&s.b3l[0]),
        heads: u(&s.b3l[1]),
        muxes: u(&s.b3l[2]),
        caps: u(&s.b3l[3]),
        cap_reads: u(&s.b3l[4]),
        ..Default::default()
    };
    let lfm = s.lfm_chunks.iter().map(|c| u(c)).collect();
    let mode = Mode::Stated(ct::register_stated(ct::Stated { lfm, b3l }));
    // Built as the level known to be the last. The chain takes its stop decision before the last
    // level is recut, and an entry that is recut already states the shape after it: read through
    // the wrap's stop, its padded tables may not fit the wrap, and the level would be built as one
    // that has another above it, with other levers and so another root.
    let at = (LevelStop::Levels(at.1), at.1);
    let a = ct::trial(mode, || {
        build_of_program(program, rounds, true, at, last, kind)
    })?
    .artifacts;
    let roots: Vec<_> = a
        .stacks
        .iter()
        .flat_map(|s| s.roots.iter().copied())
        .collect();
    if super::route2_key::LastShape::of(&a) != old.last
        || roots != old.last_roots
        || a.program_id != old.last_id()?
    {
        return Err(
            "the rebuilt chain's last level, cut as the entry states it, has another root or \
             identity than the entry's: refused"
                .into(),
        );
    }
    Ok(())
}

/// ★ [`tier_chain`] above a digested base level `first` (1: level 1; 2: the range join, its
/// programs cut with `greedy_lean_tail` as the range wrap cuts them), keyed by the base's tier.
/// With `old`, a rebuild of that entry: its last level is held to it ([`holds_old_last`]).
pub(crate) fn tier_chain_from(
    plan: &WhirBlockPlan,
    mut child: WlfmChild,
    first: usize,
    greedy_lean_tail: bool,
    stop: LevelStop,
    last: LastLevel,
    old: Option<super::designb_tier::OldEntry<'_>>,
) -> Result<super::designb_tier::TierEntry, String> {
    if !super::designb_tier::id_as_cells(&child.artifacts) {
        return Err("a tier chain stands on a digested base level under change U".into());
    }
    let carried = child.num_public_words
        + super::wlfm_leg::DIGEST_PUBLIC_WORDS
        + super::designb_tier::ID_WORDS;
    let l1 = super::designb_tier::level1_tier(&child.artifacts);
    eprintln!(
        "TIER CHAINS level {first}: {}",
        chain_census(&child.artifacts)?
    );
    let mut upper_ids = Vec::new();
    // The level below the current one (feature `tier-eval`: the entry states it).
    let mut below: Option<WlfmArtifacts> = None;
    for index in first + 1..=MAX_LEVELS {
        let (program, _) = next_program(&child, index, greedy_lean_tail)?;
        let level = build_level_admitting(
            program,
            child.artifacts.rounds,
            (stop, index),
            last,
            ChainKind::after(&child.artifacts),
        )?;
        let Level { program, build } = level;
        upper_ids.push(build.artifacts.program_id);
        eprintln!(
            "TIER CHAINS level {index}: {}",
            chain_census(&build.artifacts)?
        );
        if !level_more(stop, index, &build) {
            if let Some(old) = old {
                let kind = ChainKind::after(&child.artifacts);
                let rounds = child.artifacts.rounds;
                holds_old_last(&program, rounds, (stop, index), kind, old)?;
            }
            let stated = if super::designb_tier::TIER_LAST_EVALUATED {
                if !build.artifacts.prep.is_evaluated() {
                    return Err(format!(
                        "the tier chain's last level is under {:?}, not evaluated by the host",
                        build.artifacts.prep
                    ));
                }
                // A two-level chain: the last level stands on level 1 (on two cards: the join),
                // which the verifier derives itself; the entry states no level below it.
                if index == first + 1 {
                    if below.is_some() {
                        return Err("a two-level tier chain with a closing level below".into());
                    }
                    return Ok(super::designb_tier::TierEntry {
                        l1,
                        levels: u8::try_from(index).map_err(|_| "levels")?,
                        upper_ids,
                        last: super::route2_key::LastShape {
                            lfm_chunks: Vec::new(),
                            b3l: Default::default(),
                            rounds: None,
                        },
                        last_roots: Vec::new(),
                    });
                }
                below
                    .take()
                    .ok_or("an evaluated last level states the level below it: none")?
            } else {
                if build.artifacts.prep != WlfmPrep::ClosingHost {
                    return Err(format!(
                        "the tier chain's last level is under {:?}, not host-verified on its roots",
                        build.artifacts.prep
                    ));
                }
                build.artifacts.without_columns()
            };
            return Ok(super::designb_tier::TierEntry {
                l1,
                levels: u8::try_from(index).map_err(|_| "levels")?,
                upper_ids,
                last: super::route2_key::LastShape::of(&stated),
                last_roots: stated
                    .stacks
                    .iter()
                    .flat_map(|s| s.roots.iter().copied())
                    .collect(),
            });
        }
        below = Some(build.artifacts.without_columns());
        // Every closing level republishes the base's words, the base's columns digest and its
        // identity (one card: [`child_of_build`]'s count; two cards: the join's words on).
        child = WlfmChild {
            artifacts: build.artifacts.without_columns(),
            num_public_words: carried,
            cap_mux: plan.cap_mux(),
        };
    }
    Err(format!("the tier chain has no last level in {MAX_LEVELS}"))
}

/// Route-2 pricing: level 1's shape-only build from program rows `rows`, as
/// [`pieces_level_shape`] builds it for the closed block program.
#[cfg(test)]
pub(crate) fn level1_shape_of_rows(
    plan: &WhirBlockPlan,
    rows: &super::wlfm::ProgramRows,
) -> Result<WlfmBuild, String> {
    build_level_shape(
        rows,
        level_rounds(plan),
        (LevelStop::DEFAULT, 1),
        DEFAULT_BLOCK_LAST,
        Some(*plan.id()),
    )
}

/// Route-2 pricing: the parent of `child` (level `index`'s build) as the
/// chain derives it: the levels' leg program over the child's shape, its
/// rows and its shape-only build, its LFM chips cut per `cuts` (`None`: the
/// format's cut).
#[cfg(test)]
pub(crate) fn parent_of_shape(
    plan: &WhirBlockPlan,
    child: &WlfmBuild,
    index: usize,
    cuts: [Option<u32>; super::compiler::NUM_CHIPS],
) -> Result<(super::wlfm::ProgramRows, WlfmBuild), String> {
    let child = child_of_build(plan, child, index);
    let program = levels_leg_program(&child)?.with_greedy_lean_tail(plan.greedy_lean_tail);
    let rows = super::wlfm::ProgramRows::of(&program);
    // The parent's own keyed cuts lay out its tables only, after its program is compiled.
    let _cuts = super::wlfm::test_format::set_chip_cuts(cuts);
    let build = build_level_shape(
        &rows,
        child.artifacts.rounds,
        (LevelStop::DEFAULT, index + 1),
        DEFAULT_BLOCK_LAST,
        ChainKind::after(&child.artifacts),
    )?;
    Ok((rows, build))
}

/// The heights of level 1's points, in the order the ungrouped verifier takes them.
#[cfg(test)]
pub(super) fn level1_piece_point_heights(plan: &WhirBlockPlan) -> Result<Vec<u8>, String> {
    let counts = plan.count_closed_block_parts(1)?;
    let pieces = super::pieces::plan_pieces(&counts, plan.closed_block_builder().b3_lean())?;
    let (_, build) = pieces_level_shape(
        plan,
        &pieces,
        (LevelStop::DEFAULT, 1),
        DEFAULT_BLOCK_LAST,
        *plan.id(),
    )?;
    Ok(build
        .artifacts
        .digested_tables()
        .into_iter()
        .map(|(_, height, _)| height)
        .collect())
}

/// [`level1_in_pieces`]'s derivation for the program `level` names: level
/// 1's closed block program, or a range leaf's (shaped and bound as
/// [`super::cluster_levels`] builds it whole). Tests: the verifiers call
/// [`shape_in_pieces`] and [`fold_in_pieces`] apart.
#[cfg(test)]
pub(crate) fn level_in_pieces<'a>(
    plan: &WhirBlockPlan,
    level: PiecesLevel<'_>,
    points: &'a [Vec<crate::tables::types::FEE>],
    grouped: bool,
    lap: &mut Lap,
) -> Result<(Level1Pieces, PointsForTables<'a>), String> {
    let shape = shape_in_pieces(plan, level, points, grouped, lap)?;
    fold_in_pieces(plan, shape, lap)
}

/// A level derived in pieces up to its shape ([`shape_in_pieces`]): what
/// its fold pass needs ([`fold_in_pieces`]), and its shape-only build, which
/// is all the next level reads of it.
pub(crate) struct PiecesShape<'a> {
    of: super::whir_block::PartsOf,
    name: String,
    counts: super::pieces::ClosedCounts,
    pieces: super::pieces::PiecesPlan,
    count_stats: Vec<super::pieces::PartStats>,
    tail_held: usize,
    count_workers: usize,
    pub(crate) build: WlfmBuild,
    pub(crate) points: PointsForTables<'a>,
    pub(crate) tables: Vec<(usize, u8, usize)>,
    frame: super::pieces::LevelFrame,
}

/// [`level_in_pieces`]'s first half: the count pass, the shape and its
/// build, and the file's points checked against the shape.
pub(crate) fn shape_in_pieces<'a>(
    plan: &WhirBlockPlan,
    level: PiecesLevel<'_>,
    points: &'a [Vec<crate::tables::types::FEE>],
    grouped: bool,
    lap: &mut Lap,
) -> Result<PiecesShape<'a>, String> {
    use super::pieces::{LevelFrame, plan_pieces};
    let PiecesLevel {
        of,
        name,
        at: (stop, index),
        last: last_level,
        bound,
    } = level;
    #[cfg(test)]
    let fault = test_hooks::get().pieces;
    // Tests with emitter faults need the caller's thread. The seed benchmark
    // uses the verifier's count parallelism.
    let count_workers = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(COUNT_WORKERS);
    #[cfg(test)]
    let count_workers = if MEASURE_SEEDS_FOR_TEST.get() {
        count_workers
    } else {
        1
    };
    let mut counts = plan.count_parts(of, count_workers)?;
    let b3_lean = plan.closed_block_builder().b3_lean();
    #[allow(unused_mut)]
    let mut pieces = plan_pieces(&counts, b3_lean)?;
    let (count_stats, tail_held) = (std::mem::take(&mut counts.stats), counts.tail_held);
    #[cfg(test)]
    if fault == test_hooks::PiecesFault::CountOff
        && let Some(first) = pieces.first_addrs.get_mut(2)
    {
        *first += 1;
    }
    lap.stamp(&format!("{name} count pass"));
    let (rows, build) = pieces_level_shape(plan, &pieces, (stop, index), last_level, bound)?;
    let points = points_for_tables(&build.artifacts, points, grouped)?;
    let tables = super::wlfm::check_digested_points(&build.artifacts, &points)?;
    let frame = LevelFrame::new(
        super::wlfm::table_rows(&rows, super::wlfm::wlfm_chunk_log(), &build.artifacts.cuts)?.0,
        &build.artifacts.counts,
        &points,
        pieces.totals,
        b3_lean,
    )
    .map_err(|r| r.text())?;
    verify_stamps::census(|| {
        format!(
            "{name} pieces: {} · {} addresses · rows by chip {:?} · first addresses {:?}",
            pieces.rows.len(),
            pieces.num_addrs,
            pieces.totals,
            pieces.first_addrs
        )
    });
    lap.stamp(&format!("{name} shape"));
    Ok(PiecesShape {
        of,
        name: name.to_string(),
        counts,
        pieces,
        count_stats,
        tail_held,
        count_workers,
        build,
        points,
        tables,
        frame,
    })
}

/// [`level_in_pieces`]'s second half: the fold pass and the join over the
/// shape [`shape_in_pieces`] derived.
pub(crate) fn fold_in_pieces<'a>(
    plan: &WhirBlockPlan,
    shape: PiecesShape<'a>,
    lap: &mut Lap,
) -> Result<(Level1Pieces, PointsForTables<'a>), String> {
    use super::pieces::{Joiner, consume};
    let PiecesShape {
        of,
        name,
        counts,
        pieces,
        count_stats,
        tail_held,
        count_workers,
        build,
        points,
        tables,
        frame,
    } = shape;
    #[cfg(test)]
    let fault = test_hooks::get().pieces;
    let machine = std::thread::available_parallelism().map_or(1, |n| n.get());

    // The fold pass: each part emitted on a builder of its own, where the
    // count places it (its first address, its cap tables, the constants each
    // earlier part made at their addresses, its arena position:
    // `emit_part_alone`); each group checked and folded as it is emitted, a
    // chunk at a time (`PartFolder`: `consume`'s checks and fold, streamed),
    // held to its addresses, to the constants the count placed in it
    // (`check_made`: the parts together are the one builder's program) and
    // to its rows; the groups on the workers, the tail once every group's
    // bus fractions are known, the front last (the join).
    use super::pieces::{FOLD_CHUNK, MadeConsts, PartFolder, check_made, const_seats, made_of};
    use super::whir_block::PartAlone;
    let frame = std::sync::Arc::new(frame);
    let seats = const_seats(&counts, &pieces)?;
    let groups = plan.parts_of(of)?.0.to_vec();
    if counts.groups.len() != groups.len() || seats.len() != groups.len() + 2 {
        return Err(format!(
            "the count pass counted {} groups of {}",
            counts.groups.len(),
            groups.len()
        ));
    }
    // Part `k`'s builder takes `taken[..ends[k]]`: the constants of every
    // part before it (the front's it makes itself).
    let tail_index = groups.len() + 1;
    let seed_seats = &seats[..tail_index];
    #[allow(unused_mut)]
    let mut taken: Vec<([u64; 4], u64)> = seed_seats.iter().flatten().copied().collect();
    let ends: Vec<usize> = std::iter::once(0)
        .chain(seed_seats.iter().scan(0usize, |n, s| {
            *n += s.len();
            Some(*n)
        }))
        .collect();
    #[cfg(test)]
    if fault == test_hooks::PiecesFault::SeedMoved && taken.len() > 1 {
        let last = taken.len() - 1;
        taken[last].1 = taken[0].1;
    }
    let (front, front_at) = plan.emit_front_alone(of)?;
    // Every constant the parts make, as emitted and checked: each seed a
    // later part was handed is held to it (`MadeConsts::check_seeds`).
    let mut made = MadeConsts::default();
    made.add(0, &made_of(&front)).map_err(|r| r.text())?;
    let end_of = |k: usize| {
        pieces
            .first_addrs
            .get(k + 1)
            .copied()
            .unwrap_or(pieces.num_addrs)
    };
    let piece_at = |k: usize, piece: &super::pieces::SealedPiece| -> Result<(), String> {
        let want = pieces.first_addrs.get(k).copied();
        let end = end_of(k);
        if want != Some(piece.first_addr) || piece.end_addr != end {
            return Err(format!(
                "not admissible (level 1 in pieces): piece {k} holds addresses {}..{} and \
                 the count pass counted {want:?}..{end}",
                piece.first_addr, piece.end_addr
            ));
        }
        Ok(())
    };
    piece_at(0, &front)?;
    // Each later part's first arena word: the front's, then each group's
    // words in order.
    let mut ats = Vec::with_capacity(groups.len() + 1);
    let mut at = front_at;
    for g in &counts.groups {
        ats.push(at);
        at = at
            .checked_add(g.arena_words)
            .ok_or("the arena's words overflow")?;
    }
    ats.push(at);
    type Fractions = Vec<(super::builder::Ext, super::builder::Ext)>;
    // Group `i` (part `k = i + 1`) emitted, checked and folded.
    type Made = Vec<([u64; 4], u64)>;
    #[cfg(test)]
    let seed_inserts = std::sync::atomic::AtomicU64::new(0);
    #[cfg(test)]
    let note_seed_inserts = {
        let measure = MEASURE_SEEDS_FOR_TEST.get();
        let total = &seed_inserts;
        move || {
            if measure {
                let nanos = super::builder::SEED_INSERT_TIME.get().as_nanos() as u64;
                total.fetch_add(nanos, std::sync::atomic::Ordering::Relaxed);
            }
        }
    };
    let fold_group = |i: usize| -> Result<(super::pieces::PieceOut, Fractions, Made, f64), String> {
        let t = std::time::Instant::now();
        let k = i + 1;
        let first = *pieces
            .first_addrs
            .get(k)
            .ok_or_else(|| format!("the count pass counted no piece {k}"))?;
        let folder = PartFolder::new(
            std::sync::Arc::clone(&frame),
            pieces.starts[k],
            first,
            end_of(k),
            FOLD_CHUNK,
        );
        let out = plan.emit_part_alone(
            of,
            PartAlone::Group(groups[i]),
            &front,
            first,
            pieces.starts[k].cap_tables,
            &taken[..ends[k]],
            ats[i],
            Some(Box::new(folder)),
        )?;
        #[cfg(test)]
        note_seed_inserts();
        piece_at(k, &out.piece)?;
        let folder = out.folder.ok_or("the group's folder")?;
        let made = folder.made().to_vec();
        let publishes = folder.publishes();
        #[allow(unused_mut)]
        let mut declared: Vec<u64> = out
            .outputs
            .iter()
            .flat_map(|(p, q)| [p.addr().0, q.addr().0])
            .collect();
        #[cfg(test)]
        if fault == test_hooks::PiecesFault::DeclaredLeftOut && k == 1 {
            declared.remove(0);
        }
        #[cfg(test)]
        if fault == test_hooks::PiecesFault::PanicInPiece {
            panic!("a test's panic while a piece is checked");
        }
        let checked = folder
            .finish(&out.piece.reads, &out.piece.outside, &declared, &[])
            .map_err(|r| r.text())?;
        check_made(first, &made, &seats[k]).map_err(|r| r.text())?;
        if publishes {
            return Err(format!(
                "not admissible (level 1 in pieces): group piece {k} publishes"
            ));
        }
        if checked.rows != pieces.rows[k] {
            return Err(format!(
                "not admissible (level 1 in pieces): piece {k} has rows {:?} and the count \
                 pass counted {:?}",
                checked.rows, pieces.rows[k]
            ));
        }
        Ok((checked, out.outputs, made, t.elapsed().as_secs_f64()))
    };
    let panicked = |k: usize, panic: Box<dyn std::any::Any + Send>| {
        format!(
            "the verifier's derivation panicked on this statement (piece {k}: {}): refused",
            panic
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| panic.downcast_ref::<&str>().copied())
                .unwrap_or("no message")
        )
    };
    let fold_caught = |i: usize| {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| fold_group(i)))
            .unwrap_or_else(|panic| Err(panicked(i + 1, panic)))
    };
    let workers = machine.saturating_sub(1).clamp(1, PIECE_WORKERS);
    // A test instrument's worker count, set on this thread (never read
    // from the environment by the verifier).
    #[cfg(test)]
    let workers = FOLD_WORKERS_FOR_TEST
        .with(std::cell::Cell::get)
        .unwrap_or(workers);
    // The groups on the workers; under the tests on this thread, which holds
    // a test's emitter faults (thread-local), unless a test asks for the
    // workers.
    type Folded = Result<(super::pieces::PieceOut, Fractions, Made, f64), String>;
    let mut done: Vec<Option<Folded>> = (0..groups.len()).map(|_| None).collect();
    if fold_on_workers() && workers > 1 {
        // Only dispatch order changes. The join reads the original group slots.
        let mut order: Vec<usize> = (0..groups.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(counts.groups[i].instrs));
        let next = std::sync::atomic::AtomicUsize::new(0);
        let results = std::sync::Mutex::new(&mut done);
        std::thread::scope(|scope| {
            for _ in 0..workers.min(groups.len()) {
                scope.spawn(|| {
                    loop {
                        let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(&i) = order.get(k) else {
                            return;
                        };
                        let r = fold_caught(i);
                        let failed = r.is_err();
                        if let Ok(mut results) = results.lock() {
                            results[i] = Some(r);
                        }
                        if failed {
                            // Later groups are not needed: the verdict is a
                            // refusal.
                            next.fetch_add(groups.len(), std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                });
            }
        });
    } else {
        for (i, slot) in done.iter_mut().enumerate() {
            let r = fold_caught(i);
            let failed = r.is_err();
            *slot = Some(r);
            if failed {
                break;
            }
        }
    }
    let mut join = Joiner::new();
    let mut outputs = Vec::new();
    let mut busy = Vec::with_capacity(groups.len());
    for (i, r) in done.into_iter().enumerate() {
        let k = i + 1;
        let Some(r) = r else {
            continue;
        };
        #[allow(unused_mut)]
        let (mut out, fractions, group_made, secs) = r?;
        made.add(k, &group_made).map_err(|r| r.text())?;
        busy.push(secs);
        outputs.extend(fractions);
        #[cfg(test)]
        if fault == test_hooks::PiecesFault::CountMoved
            && k == 1
            && let Some((at, _)) = out.declared.values_mut().next()
        {
            at.row += 1;
        }
        join.add(out, &pieces.starts[k]).map_err(|r| r.text())?;
    }
    if busy.len() != groups.len() {
        return Err(format!(
            "{} of {} pieces were checked",
            busy.len(),
            groups.len()
        ));
    }
    #[cfg(test)]
    let seed_check_start = std::time::Instant::now();
    // Every group takes a prefix ending before its own seats. The tail takes
    // the whole list. Matching each slice to its owner checks all prefixes.
    for (owner, range) in ends.windows(2).enumerate() {
        made.check_seeds(owner, &taken[range[0]..range[1]])
            .map_err(|r| r.text())?;
    }
    #[cfg(test)]
    let seed_check = seed_check_start.elapsed();
    // The tail, over every group's bus fractions.
    let k = tail_index;
    let tail = plan.emit_part_alone(
        of,
        PartAlone::Tail(&outputs),
        &front,
        pieces.first_addrs[k],
        pieces.starts[k].cap_tables,
        &taken,
        ats[groups.len()],
        None,
    )?;
    #[cfg(test)]
    note_seed_inserts();
    piece_at(k, &tail.piece)?;
    super::pieces::check_seats(&tail.piece, &seats[k]).map_err(|r| r.text())?;
    #[cfg(test)]
    if MEASURE_SEEDS_FOR_TEST.get() {
        let inserts = std::time::Duration::from_nanos(
            seed_inserts.load(std::sync::atomic::Ordering::Relaxed),
        );
        verify_stamps::stamp_part(
            "resume_at seed inserts (sum across builders)",
            inserts.as_secs_f64(),
        );
        verify_stamps::stamp_part("check_seeds", seed_check.as_secs_f64());
        verify_stamps::census(|| format!("G={} C={}", groups.len(), taken.len()));
    }

    let (num_addrs, arena_lens) = (tail.num_addrs, tail.arena_lens);
    let checked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        #[cfg(test)]
        if fault == test_hooks::PiecesFault::PanicInPiece {
            panic!("a test's panic while a piece is checked");
        }
        consume(tail.piece, &pieces.starts[k], &frame, &[], &[]).map_err(|r| r.text())
    }));
    #[allow(unused_mut)]
    let mut tail_out = checked.unwrap_or_else(|panic| Err(panicked(k, panic)))?;
    if tail_out.rows != pieces.rows[k] {
        return Err(format!(
            "not admissible (level 1 in pieces): piece {k} has rows {:?} and the count pass \
             counted {:?}",
            tail_out.rows, pieces.rows[k]
        ));
    }
    #[cfg(test)]
    if fault == test_hooks::PiecesFault::OutsideReadDropped {
        tail_out.outside.pop();
    }
    join.add(tail_out, &pieces.starts[k])
        .map_err(|r| r.text())?;
    lap.stamp(&format!("{name} pieces"));
    verify_stamps::census(|| {
        let mut b = busy.clone();
        b.sort_by(f64::total_cmp);
        format!(
            "{name} fold pass: {workers} workers · groups emitted, checked and folded in \
             {:.3}s of their threads (min {:.3}s median {:.3}s max {:.3}s)",
            b.iter().sum::<f64>(),
            b.first().copied().unwrap_or(0.0),
            b.get(b.len() / 2).copied().unwrap_or(0.0),
            b.last().copied().unwrap_or(0.0)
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
            "{name} count pass: {count_workers} workers · {} groups counted in {:.3}s of their \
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
    // Design B1 (`SOUNDNESS.md` section 8): under witness multiplicities the front must leave the
    // sink, address 0, unwritten, and the lever never meets a fixed-chain plan (whose leaf
    // reserves no sink).
    if build.artifacts.witness_mult {
        if plan.r2_fixed() {
            return Err(
                "not admissible (level 1 in pieces): witness multiplicities on a fixed-chain \
                 plan"
                    .into(),
            );
        }
        join.require_sink();
    }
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
    lap.stamp(&format!("{name} join"));
    Ok(((build, tables, values), points))
}

/// Tests only: level 1 derived as the verifier derived it before its parts
/// were emitted alone: every part on one builder in order, each sealed as it
/// ends and held to the count pass's addresses, each later part checked by
/// [`super::pieces::consume`], the front by the join. The oracle's reference
/// for [`level1_in_pieces`]; the same shape ([`shape_in_pieces`]).
#[cfg(test)]
pub(super) fn level1_on_one_builder(
    plan: &WhirBlockPlan,
    points: &[Vec<crate::tables::types::FEE>],
) -> Result<Vec<Vec<crate::tables::types::FEE>>, String> {
    use super::pieces::{Joiner, consume};
    use super::whir_block::{ClosedPart, PartsOf};
    let shape = shape_in_pieces(
        plan,
        PiecesLevel {
            of: PartsOf::Closed,
            name: "level 1 on one builder",
            at: (LevelStop::DEFAULT, 1),
            last: DEFAULT_BLOCK_LAST,
            bound: *plan.id(),
        },
        points,
        false,
        &mut Lap::start(),
    )?;
    let PiecesShape {
        of,
        pieces,
        frame,
        tables,
        ..
    } = shape;
    let mut b = plan.closed_block_builder();
    let mut sealed = Vec::new();
    plan.emit_parts(of, &mut b, |b, part| {
        let declared: Vec<u64> = match part {
            ClosedPart::Group { outputs } => outputs
                .iter()
                .flat_map(|(p, q)| [p.addr().0, q.addr().0])
                .collect(),
            _ => Vec::new(),
        };
        sealed.push((b.seal(), declared));
        Ok(())
    })?;
    let (num_addrs, arena_lens) = (b.next_addr(), b.arena_schema().lens.clone());
    if sealed.len() != pieces.rows.len() || num_addrs != pieces.num_addrs {
        return Err(format!(
            "one builder: {} parts and {num_addrs} addresses, the count pass {} and {}",
            sealed.len(),
            pieces.rows.len(),
            pieces.num_addrs
        ));
    }
    let mut join = Joiner::new();
    let mut parts = sealed.into_iter().enumerate();
    let (_, (front, _)) = parts.next().ok_or("one builder sealed no front")?;
    for (k, (piece, declared)) in parts {
        let end = pieces
            .first_addrs
            .get(k + 1)
            .copied()
            .unwrap_or(pieces.num_addrs);
        if (piece.first_addr, piece.end_addr) != (pieces.first_addrs[k], end) {
            return Err(format!("one builder: piece {k}'s addresses"));
        }
        let out =
            consume(piece, &pieces.starts[k], &frame, &declared, &[]).map_err(|r| r.text())?;
        if out.rows != pieces.rows[k] {
            return Err(format!("one builder: piece {k}'s rows"));
        }
        join.add(out, &pieces.starts[k]).map_err(|r| r.text())?;
    }
    let sums = join
        .finish(front, &pieces.starts[0], &frame, num_addrs, &arena_lens)
        .map_err(|r| r.text())?;
    Ok(tables.iter().map(|&(t, _, _)| sums[t].clone()).collect())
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

/// What the thread beside level 2 hands back: level 1's reduced claims,
/// checked against the
/// prover's own columns, and on the driver's clock when the replay started,
/// when it ended and when the columns check ended.
type Level1Claims = (
    Result<Vec<super::wlfm::ReducedPrefix>, String>,
    f64,
    f64,
    f64,
);

/// On the driver's clock: when the replay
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
    /// Level 1's points' replay and the prover's own digest check
    /// ([`Level1PointsTimes`]).
    pub level1_points: Option<Level1PointsTimes>,
    /// When the base's early statement came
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
    /// level 1's validator beside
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
    /// level 2's execution streamed over level 1's
    /// prove; `None` when it ran after it.
    pub next_stream: Option<NextStream>,
    /// Level 3's execution streamed behind level 2, when selected.
    pub wrap_stream: Option<NextStream>,
    /// When level 2's stacks' commit started, early or not
    /// ([`commit_next_early`]); `None` without a level 2.
    pub next_commit: Option<NextCommit>,
    /// level 1's fill on its own thread beside the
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
pub struct LevelsRun<B = crate::block_whir::BlockWhirProof> {
    /// The base proof (no local argues under a format without local lookups); a pair
    /// coordinator's run holds the merged statement instead ([`prove_pair_fixed_levels`]).
    pub base_proof: B,
    pub base_stamps: crate::block_whir::BlockStamps,
    pub plan: WhirBlockPlan,
    pub levels: Vec<Level>,
    pub proofs: Vec<WlfmProof>,
    pub times: LevelsTimes,
    /// Reduced points of the digested levels in order (level 1's first), one
    /// per table with instruction columns.
    pub digested_points: Vec<TablePoints>,
}

impl<B> LevelsRun<B> {
    /// Whether this run proved on route 2's fixed chain (its level 1 the fixed leaf, its levels
    /// closing): its file is the fixed file (version [`super::last_level::FIXED_FILE_VERSION`]),
    /// else today's. The same decision as the run's leaf and chain ([`fixed_plan_decision`]).
    pub fn is_fixed(&self) -> bool {
        self.plan.r2_fixed()
    }

    /// The levels clock when the final proof is in memory.
    pub fn proving_seconds(&self) -> f64 {
        self.times
            .levels
            .last()
            .map_or(self.times.base, |level| level.end)
    }
}

impl LevelsRun {
    /// Padded rows committed in the base proof for crypto calls, summed by table kind.
    pub fn call_table_rows(&self) -> Vec<(&'static str, usize)> {
        use crate::call_tables::CallTable;
        use crate::tables::{ecrec_w, keccak_w};

        let names = self.plan.table_names();
        let call_kinds = self
            .base_proof
            .call_tables
            .iter()
            .filter_map(|&[id, _]| CallTable::from_id(id))
            .map(CallTable::name);
        [ecrec_w::NAME, keccak_w::NAME, "KECCAK_RND"]
            .into_iter()
            .chain(call_kinds)
            .filter_map(|family| {
                let rows = names
                    .iter()
                    .zip(&self.base_proof.table_num_vars)
                    .filter(|(name, _)| {
                        name.split_once('[').is_some_and(|(name, _)| name == family)
                    })
                    .map(|(_, &log_rows)| 1usize << log_rows)
                    .sum::<usize>();
                (rows > 0).then_some((family, rows))
            })
            .collect()
    }
}

/// Tests only: the environment word a test process carries when a parent
/// test started it on one child test (`default_block_tests::child`). The
/// default prover installs the process format, so a test calls it only in
/// such a process, never in the shared test process
/// ([`prove_blake3_block_compression`] refuses by name otherwise).
#[cfg(test)]
pub(crate) const DEFAULT_BLOCK_CHILD_ENV: &str = "DEFAULT_BLOCK_CHILD";

/// Prove a block under a fixed compression profile. The streaming choice
/// changes when the wrap executes and leaves its proof format unchanged.
pub fn prove_blake3_block_compression(
    elf: &[u8],
    input: &[u8],
    compression: ProofCompression,
    stream_wrap: bool,
) -> Result<LevelsRun, String> {
    prove_blake3_block_compression_fixed(elf, input, compression, stream_wrap, FixedRequest::Off)
}

/// [`prove_blake3_block_compression`] under the caller's fixed-route request (`fixed`): an
/// eligible statement proves on route 2's fixed chain ([`LevelsRun::is_fixed`]), any other on
/// today's chain (or, under [`FixedRequest::Require`], is refused before level 1).
pub fn prove_blake3_block_compression_fixed(
    elf: &[u8],
    input: &[u8],
    compression: ProofCompression,
    stream_wrap: bool,
    fixed: FixedRequest,
) -> Result<LevelsRun, String> {
    #[cfg(test)]
    if std::env::var_os(DEFAULT_BLOCK_CHILD_ENV).is_none() {
        return Err(format!(
            "block compression proving requires a test subprocess with {DEFAULT_BLOCK_CHILD_ENV}"
        ));
    }
    super::release_files::refuse_without_bundle()?;
    let format = crate::block_whir::BlockFormat::DEFAULT;
    ZfFormat::install(format.zf)?;
    crate::base_only::refuse_recursion()?;
    let run = prove_block_levels_routed(
        elf.into(),
        input,
        &super::proof::block_base_options_under(&format.zf),
        &format,
        &crate::block_whir::BlockOptions::production(),
        compression.stop(),
        true,
        true,
        false,
        compression.last(),
        stream_wrap,
        fixed,
    )?;
    // Layout v3: no proof leaves before its level 1 passed the full leaf check.
    super::designb_host::join_v3_checks()?;
    Ok(run)
}

/// The default block's base as `cli prove` proves it, for `cli prove-base`,
/// which times that base alone: the default format
/// ([`crate::block_whir::BlockFormat::DEFAULT`], installed as the process
/// format), the base's proof options under it and the production block
/// options.
pub fn default_block_base() -> Result<
    (
        crate::block_whir::BlockFormat,
        crate::ProofOptions,
        crate::block_whir::BlockOptions,
    ),
    String,
> {
    let format = crate::block_whir::BlockFormat::DEFAULT;
    ZfFormat::install(format.zf)?;
    let opts = super::proof::block_base_options_under(&format.zf);
    Ok((format, opts, crate::block_whir::BlockOptions::production()))
}

/// The arena pieces level 1's streamed execution lands: the front, then the
/// groups in group order, at most 63 pieces of consecutive groups (the
/// streamed execution's 64). Returns each piece's arena range and its groups.
/// [`level1_pieces`] as the streamed execution's pieces: arena 0's spans, piece `i` landing as
/// group `i`.
fn level1_arena_pieces(marks: &[u32]) -> Vec<super::executor::ArenaPiece> {
    level1_pieces(marks)
        .iter()
        .enumerate()
        .map(|(i, (range, _))| super::executor::ArenaPiece {
            arena: 0,
            start: range.start,
            len: range.end - range.start,
            group: i,
        })
        .collect()
}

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

/// Level 1's plan for `statement` under the caller's fixed-route request (`fixed`), its prepared
/// roots the prover's own (`roots`): the fixed route's ONE decision, before level 1. It selects the
/// leaf, the chain ([`level1_kind`]) and the file ([`LevelsRun::is_fixed`]) together. The one-machine
/// driver and a pair's coordinator (over the merged statement) both derive level 1's plan here.
pub(crate) fn fixed_level_plan(
    program: crate::block_whir::BlockProgram<'_>,
    base_options: &crate::ProofOptions,
    format: &crate::block_whir::BlockFormat,
    statement: crate::block_whir::BlockStatement<'_>,
    roots: &[crate::block_whir::PreparedRoots],
    fixed: FixedRequest,
) -> Result<WhirBlockPlan, String> {
    let derive = |from: PreparedRootsFrom<'_>| {
        level_plan_with(program, base_options, format, statement, from, None, false)
    };
    Ok(match fixed {
        FixedRequest::Off => derive(Some(roots).into())?,
        FixedRequest::Prefer | FixedRequest::Require | FixedRequest::RequireCommitted => {
            let plan = derive(PreparedRootsFrom::GivenFixed(roots))?;
            if let Some(line) = plan.r2_plan_line() {
                eprintln!("{line}");
            }
            match fixed_plan_decision(&plan, statement) {
                Ok(()) => plan,
                Err(why) if fixed != FixedRequest::Prefer => {
                    return Err(format!("the fixed route was required: {why}"));
                }
                Err(why) => {
                    eprintln!("R2 FIXED not taken: {why}; proving today's chain");
                    derive(Some(roots).into())?
                }
            }
        }
    })
}

/// Level 1's program compiled from its plan (one leaf over every group), with the executor's
/// setup for its pieces ([`level1_arena_pieces`]) made beside the compile's rows and join: it
/// reads only the instructions, which the first pass leaves. The same program whichever path
/// lands its arena.
fn level1_program(plan: &WhirBlockPlan) -> Result<Programmed, String> {
    use super::builder::census_hook as hook;
    // PoC (design B piece 5): the walk records its census scopes, and the program is paged.
    hook::ON.with(|o| o.set(true));
    hook::N.with(|n| n.set(0));
    hook::MARKS.with(|m| m.borrow_mut().clear());
    super::compiler::note_split();
    let made = super::compiler::paging::with_v3_cuts(
        plan,
        super::compiler::paging::PagedBy::Prover,
        || {
            plan.closed_block_program_marked_beside(
                true,
                Some(|instrs: &[super::instr::Instr], n: u64, marks: &[u32]| {
                    super::executor::pieced_setup(instrs, n, level1_arena_pieces(marks))
                }),
            )
        },
    );
    hook::ON.with(|o| o.set(false));
    let ((program, marks, (walk, compiled)), setup) = made?;
    eprintln!("PAGED L1: walk {walk:.3}s compile (paged join) {compiled:.3}s");
    Ok((
        program,
        marks,
        walk,
        compiled,
        super::compiler::take_compile_split(),
        setup,
    ))
}

type LeanWave = Vec<(u32, super::b3l::B3lValues)>;
type LeanFillOutcome = (
    Result<super::b3l_tables::LeanPrefilled, String>,
    super::b3l_tables::LeanBesideStats,
);

/// Fill each wave's lean records while the next base groups land.
fn spawn_level1_lean_fill<'scope, 'env>(
    scope: &'scope std::thread::Scope<'scope, 'env>,
    program: &'env LfmProgram,
    pool: Option<&'env rayon::ThreadPool>,
    enabled: bool,
) -> (
    Option<mpsc::Sender<LeanWave>>,
    Option<std::thread::ScopedJoinHandle<'scope, LeanFillOutcome>>,
) {
    if !enabled || program.groups.b3l.real_rows == 0 {
        return (None, None);
    }
    let (tx, rx) = mpsc::channel::<LeanWave>();
    let worker = scope.spawn(move || {
        let mut fill = super::b3l_tables::LeanFillBeside::new(program);
        for wave in rx {
            on_program_pool(pool, || fill.feed(&wave));
        }
        let stats = fill.stats();
        (fill.finish(), stats)
    });
    (Some(tx), Some(worker))
}

/// The compressions level 1's waves wrote since the last call, handed to the
/// lean fill beside the execution (`to`, when it runs).
fn hand_on_lean(
    ex: &mut super::executor::StreamedExecution<'_, '_>,
    to: Option<&mpsc::Sender<LeanWave>>,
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
/// The base uses seven-round BLAKE3 ([`check_base`]).
///
/// [`StreamedExecution::new_pieced`]: super::executor::StreamedExecution::new_pieced
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(crate) fn prove_block_levels(
    elf: &[u8],
    input: &[u8],
    base_options: &crate::ProofOptions,
    format: &crate::block_whir::BlockFormat,
    options: &crate::block_whir::BlockOptions,
    stop: LevelStop,
    beside: bool,
    build_beside: bool,
) -> Result<LevelsRun, String> {
    prove_block_levels_with(
        elf,
        input,
        base_options,
        format,
        options,
        stop,
        beside,
        build_beside,
        false,
    )
}

/// The levels driver at the process's last level (tests): level 1 commits no
/// prepared stack (its instruction columns are still committed and opened as
/// part of each table's trace), its program's identity is bound to the
/// plan's id, level 2 publishes its columns digest after the block's words,
/// and the run carries each digested level's points
/// ([`LevelsRun::digested_points`]), read from its proof beside its parent's
/// prove ([`super::wlfm::wlfm_reduced_claims`]), its claims checked there
/// against the prover's own columns
/// ([`super::wlfm::check_claims_against_columns`]), and the claims' digest
/// checked against the one its parent published before the run is returned
/// ([`level1_points_checked`]).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn prove_block_levels_with(
    elf: &[u8],
    input: &[u8],
    base_options: &crate::ProofOptions,
    format: &crate::block_whir::BlockFormat,
    options: &crate::block_whir::BlockOptions,
    stop: LevelStop,
    beside: bool,
    build_beside: bool,
    greedy_lean_tail: bool,
) -> Result<LevelsRun, String> {
    let last = super::last_level::last_level()?;
    prove_block_levels_format(
        elf,
        input,
        base_options,
        format,
        options,
        stop,
        beside,
        build_beside,
        greedy_lean_tail,
        last,
        true,
    )
}

/// The levels driver under an explicitly selected final format (tests; the default prover is
/// [`prove_blake3_block_compression_fixed`]).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn prove_block_levels_format(
    elf: &[u8],
    input: &[u8],
    base_options: &crate::ProofOptions,
    format: &crate::block_whir::BlockFormat,
    options: &crate::block_whir::BlockOptions,

    stop: LevelStop,
    beside: bool,
    build_beside: bool,
    greedy_lean_tail: bool,
    last: LastLevel,
    stream_wrap: bool,
) -> Result<LevelsRun, String> {
    crate::base_only::refuse_recursion()?;
    prove_block_levels_program(
        elf.into(),
        input,
        base_options,
        format,
        options,
        stop,
        beside,
        build_beside,
        greedy_lean_tail,
        last,
        stream_wrap,
    )
}

/// The levels driver with an optional preloaded guest.
#[allow(clippy::too_many_arguments)]
pub(super) fn prove_block_levels_program(
    program: crate::block_whir::BlockProgram<'_>,
    input: &[u8],
    base_options: &crate::ProofOptions,
    format: &crate::block_whir::BlockFormat,
    options: &crate::block_whir::BlockOptions,

    stop: LevelStop,
    beside: bool,
    build_beside: bool,
    greedy_lean_tail: bool,
    last: LastLevel,
    stream_wrap: bool,
) -> Result<LevelsRun, String> {
    prove_block_levels_routed(
        program,
        input,
        base_options,
        format,
        options,
        stop,
        beside,
        build_beside,
        greedy_lean_tail,
        last,
        stream_wrap,
        FixedRequest::Off,
    )
}

/// [`prove_block_levels_program`] under the caller's fixed-route request (`fixed`): the levels
/// driver ([`prove_levels_with_base`]) over this machine's own base, proved here
/// ([`one_machine_base`]).
#[allow(clippy::too_many_arguments)]
pub(super) fn prove_block_levels_routed(
    program: crate::block_whir::BlockProgram<'_>,
    input: &[u8],
    base_options: &crate::ProofOptions,
    format: &crate::block_whir::BlockFormat,
    options: &crate::block_whir::BlockOptions,

    stop: LevelStop,
    beside: bool,
    build_beside: bool,
    greedy_lean_tail: bool,
    last: LastLevel,
    stream_wrap: bool,
    fixed: FixedRequest,
) -> Result<LevelsRun, String> {
    // The job ends with this call, however it leaves: the cycles it saw
    // reset ([`crate::alloc_purge::JobEnd`]). A pair's job goes on past its
    // levels, so its driver holds no such guard: it ends in
    // [`crate::alloc_purge::purge_resident_job`].
    let _job_end = crate::alloc_purge::JobEnd::job();
    // Level 1's groups arrive as a streamed base's phase B opens them; the
    // whole-run base prover opens them without telling anyone.
    if options.window_log2.is_none() {
        return Err(
            "the levels driver lands level 1's groups as a streamed base opens them: the block \
             options must stream (window_log2)"
                .into(),
        );
    }
    let over = prove_levels_with_base(
        program,
        base_options,
        format,
        LevelsSteps {
            stop,
            beside,
            build_beside,
            greedy_lean_tail,
            last,
            stream_wrap,
            fixed,
        },
        |sinks| one_machine_base(program, input, base_options, format, options, sinks),
    )?;
    let (base_proof, base_stamps) = over.base;
    Ok(LevelsRun {
        base_proof,
        base_stamps,
        plan: over.plan,
        levels: over.levels,
        proofs: over.proofs,
        times: over.times,
        digested_points: over.digested_points,
    })
}

/// This machine's base for the levels driver: the block proved here, its statement stated
/// (early, when the driver asks for it, and final) and each group handed on as phase B opens it.
/// A format that argues local lookups is proved by its own entry point (its proof carries every
/// group's local argue). It hands nothing to [`BaseSinks::feed`]: it opens every group itself.
fn one_machine_base(
    program: crate::block_whir::BlockProgram<'_>,
    input: &[u8],
    base_options: &crate::ProofOptions,
    format: &crate::block_whir::BlockFormat,
    options: &crate::block_whir::BlockOptions,
    sinks: BaseSinks<'_>,
) -> Result<
    BaseDone<(
        crate::block_whir::BlockWhirProof,
        crate::block_whir::BlockStamps,
    )>,
    String,
> {
    let proved = if format.local_lookups() {
        crate::block_whir::prove_block_whir_local_observed_early(
            program,
            input,
            base_options,
            format,
            options,
            sinks.observe,
            sinks.observe_early,
            sinks.on_group,
        )
    } else {
        crate::block_whir::prove_block_whir_observed_early(
            program,
            input,
            base_options,
            format,
            options,
            sinks.observe,
            sinks.observe_early,
            sinks.on_group,
        )
    }
    .map_err(|e| format!("{e}"))?;
    let phase_a_spilled = proved.1.pinned.map_or(0, |p| p.spilled_bytes);
    Ok(BaseDone {
        base: proved,
        phase_a_spilled,
    })
}

/// What a pair coordinator's base is handed ([`prove_pair_fixed_levels`]): where it states the
/// merged statement (`observe`, once, as soon as its prepared roots exist), hands each of its own
/// opened groups (`on_group`), and feeds the worker's groups' words and the block's front
/// (`feed`, [`Level1Feed`]: words under another plan id are refused).
pub(crate) struct BaseHooks<'h> {
    pub observe: crate::block_whir::StatementObserver<'h>,
    pub on_group: crate::block_whir::GroupObserver<'h>,
    pub feed: &'h Level1Feed,
}

/// Route 2 pair, piece 5: the coordinator's fixed chain over the merged statement, on the ONE
/// levels driver ([`prove_levels_with_base_pair`]). `prove_base` is the pair's base (the
/// coordinator's commits, the seal and Bind, its own openings and the worker's words,
/// [`BaseHooks`]); it returns the merged statement. Level 1 is the fixed leaf
/// and `split` proves it on both machines. The requested final is built by the same driver as
/// the solo route. The run's `base_proof` is the statement the file states.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_pair_fixed_levels(
    program: crate::block_whir::BlockProgram<'_>,
    base_options: &crate::ProofOptions,
    format: &crate::block_whir::BlockFormat,
    _options: &crate::block_whir::BlockOptions,
    compression: ProofCompression,
    stream_wrap: bool,
    committed_final: bool,
    split: Option<Level1Split<'_>>,
    prove_base: impl FnOnce(
        BaseHooks<'_>,
    ) -> Result<
        (
            crate::block_whir::OwnedBlockStatement,
            crate::block_whir::BlockStamps,
        ),
        String,
    >,
) -> Result<LevelsRun<crate::block_whir::OwnedBlockStatement>, String> {
    let over = prove_levels_with_base_pair(
        program,
        base_options,
        format,
        LevelsSteps {
            stop: compression.stop(),
            beside: true,
            build_beside: true,
            greedy_lean_tail: false,
            last: compression.last(),
            stream_wrap,
            fixed: if committed_final {
                FixedRequest::RequireCommitted
            } else {
                FixedRequest::Require
            },
        },
        true,
        split,
        |sinks| {
            let base = prove_base(BaseHooks {
                observe: sinks.observe,
                on_group: sinks.on_group,
                feed: sinks.feed,
            })?;
            Ok(BaseDone {
                base,
                phase_a_spilled: 0,
            })
        },
    )?;
    let (base_proof, base_stamps) = over.base;
    Ok(LevelsRun {
        base_proof,
        base_stamps,
        plan: over.plan,
        levels: over.levels,
        proofs: over.proofs,
        times: over.times,
        digested_points: over.digested_points,
    })
}

/// Route 2 pair, stage 2: what a pair coordinator's driver needs to prove level 1 split with its
/// worker ([`super::wlfm::prove_wlfm_traces_split`]).
pub(crate) struct Level1Split<'s> {
    /// A resident pair's job: under the committed final, level 1's records come from the pinned
    /// pool, whose pages are already faulted.
    pub(crate) resident: bool,
    /// Each of this machine's base groups' level-1 words, as the driver makes them: the worker
    /// fills the whole level 1 from them and its own.
    pub on_words: &'s (dyn Fn(usize, &[super::word::LfmWord]) + Sync),
    /// The exchange with the worker for level 1's groups.
    pub exchange: &'s mut dyn super::wlfm::GroupExchange,
}

/// Route 2 pair, stage 2: the worker's level-1 program, made from the fixed level-1 plan
/// ([`pair_fixed_plan`]) beside its base openings, with the streamed execution's setup.
pub(crate) struct Level1Program {
    pub(crate) program: LfmProgram,
    pub(crate) marks: Vec<u32>,
    pub(crate) setup: Option<super::executor::PiecedSetup>,
}

/// [`Level1Program`] for `plan`.
pub(crate) fn level1_share_program(plan: &WhirBlockPlan) -> Result<Level1Program, String> {
    let ((program, marks, _), setup) = plan.closed_block_program_marked_beside(
        true,
        Some(|instrs: &[super::instr::Instr], n: u64, marks: &[u32]| {
            super::executor::pieced_setup(instrs, n, level1_arena_pieces(marks))
        }),
    )?;
    Ok(Level1Program {
        program,
        marks,
        setup,
    })
}

/// The worker's level-1 build prepared on the host from its program. Level 1 is never the
/// fixed chain's last level, so its build does not depend on the compression.
pub(crate) fn level1_share_prebuild(
    plan: &WhirBlockPlan,
    program: &LfmProgram,
    cached: &mut Option<std::sync::Arc<WlfmPrebuild>>,
    cache_on: bool,
) -> Result<WlfmPrebuild, String> {
    let compression = ProofCompression::DEFAULT;
    let rounds = level_rounds(plan);
    prepare_pair_level1(
        plan,
        compression.stop(),
        compression.last(),
        cached,
        cache_on,
        |rate, levers| prepare_level_as(program, rate, levers, rounds),
    )
}

/// Reuse the Pair program's host preparation under the usual admission and
/// build checks. Keep the uncommitted columns and packs with the compiled program.
fn prepare_pair_level1(
    plan: &WhirBlockPlan,
    stop: LevelStop,
    last: LastLevel,
    cached: &mut Option<std::sync::Arc<WlfmPrebuild>>,
    cache_on: bool,
    prepare: impl Fn(WlfmRate, WlfmLevers) -> Result<WlfmPrebuild, String>,
) -> Result<WlfmPrebuild, String> {
    let kind = level1_kind(plan);
    let hit = std::cell::Cell::new(false);
    let mut pre = prepare_as_level_bound(stop, 1, last, kind, |rate, levers| {
        if let Some(pre) = cached.as_ref()
            && (pre.artifacts().rate, pre.artifacts().levers()) == (rate, levers)
        {
            hit.set(true);
            return Ok(pre.copy_closing_prebuild());
        }
        prepare(rate, levers)
    })?;
    if cache_on && pre.artifacts().prep == WlfmPrep::Closing {
        eprintln!("L1 PREBUILD {}", if hit.get() { "hit" } else { "miss" });
        if !hit.get() {
            pre.share_retired_closing_stacks();
            *cached = Some(std::sync::Arc::new(pre.copy_closing_prebuild()));
        }
    }
    Ok(pre)
}

/// The worker's level 1 executed as its arena lands, beside its base openings: the front from
/// Bind's roots and answers first, then every base group's words in any order (its own as it
/// opens them, the coordinator's as they arrive), then filled. `Ok(None)` when `abort` says so
/// between pieces (the coordinator will not split level 1). The seconds: the first words, the
/// last landing, the execution's end and the fill's.
#[allow(clippy::too_many_arguments)]
pub(crate) fn level1_share_fill(
    plan: &WhirBlockPlan,
    program: &LfmProgram,
    marks: &[u32],
    setup: Option<super::executor::PiecedSetup>,
    hasher: super::hash::HasherKind,
    roots: &[multilinear::whir_commit::Commitment],
    answers: &[crate::tables::types::FEE],
    words: impl IntoIterator<Item = Result<(usize, Vec<super::word::LfmWord>), String>>,
    abort: &dyn Fn() -> bool,
    pinned_records: bool,
) -> Result<Option<(super::proof::LfmFilled, [f64; 4])>, String> {
    std::thread::scope(|scope| {
        use super::executor::StreamedExecution;
        use super::word::LfmWord;
        let pieces = level1_pieces(marks);
        let npieces = pieces.len();
        let held: Vec<std::cell::OnceCell<Vec<LfmWord>>> =
            (0..npieces).map(|_| std::cell::OnceCell::new()).collect();
        let mut by_group: Vec<Option<Vec<LfmWord>>> = vec![None; marks.len() - 1];
        let front = super::whir_block::leaf_arena_under(
            roots,
            &plan.r2_front_answers(answers)?,
            plan.r2_descriptor_words(),
            Vec::new(),
            plan.wrap_hash(),
        )
        .into_iter()
        .next()
        .ok_or("no front")?;
        let t = std::time::Instant::now();
        let lean_beside = super::b3l_tables::fill_hold() == super::b3l_tables::B3lHold::Records;
        let (lean_tx, lean_fill) = spawn_level1_lean_fill(scope, program, None, lean_beside);
        let mut ex = StreamedExecution::new_pieced_in_order_beside(
            program,
            level1_arena_pieces(marks),
            lean_tx.is_some(),
            true,
            true,
            waves_in_order(),
            setup,
            pinned_records,
        )
        .map_err(|e| format!("level 1's streamed execution: {e:?}"))?;
        hand_on_lean(&mut ex, lean_tx.as_ref());
        held[0].set(front).map_err(|_| "the front landed twice")?;
        ex.land_piece(0, held[0].get().ok_or("the front")?)
            .map_err(|e| format!("level 1's front: {e:?}"))?;
        hand_on_lean(&mut ex, lean_tx.as_ref());
        let mut landed = vec![false; npieces];
        landed[0] = true;
        let mut first_word = None;
        let mut came = vec![false; marks.len() - 1];
        for item in words {
            if abort() {
                return Ok(None);
            }
            let (g, w) = item?;
            first_word.get_or_insert_with(|| t.elapsed().as_secs_f64());
            let seen = came
                .get_mut(g)
                .ok_or_else(|| format!("words for group {g}, not the plan's"))?;
            if std::mem::replace(seen, true) {
                return Err(format!("group {g}'s words landed twice"));
            }
            by_group[g] = Some(w);
            for (i, (_, groups)) in pieces.iter().enumerate().skip(1) {
                if landed[i] || !groups.clone().all(|h| by_group[h].is_some()) {
                    continue;
                }
                let words: Vec<LfmWord> = groups
                    .clone()
                    .flat_map(|h| by_group[h].take().unwrap_or_default())
                    .collect();
                held[i].set(words).map_err(|_| "a piece landed twice")?;
                ex.land_piece(i, held[i].get().ok_or("a piece")?)
                    .map_err(|e| format!("level 1's piece {i}: {e:?}"))?;
                hand_on_lean(&mut ex, lean_tx.as_ref());
                landed[i] = true;
            }
            if landed.iter().all(|&l| l) {
                break;
            }
        }
        if !landed.iter().all(|&l| l) {
            return Err("the base ended before level 1 had every group".into());
        }
        let landed_at = t.elapsed().as_secs_f64();
        let execution = ex
            .finish()
            .map_err(|e| format!("level 1's execution: {e:?}"))?;
        let executed = t.elapsed().as_secs_f64();
        drop(lean_tx);
        let prefilled = lean_fill
            .map(|worker| {
                let (prefilled, stats) = worker
                    .join()
                    .map_err(|_| "the worker's level-1 lean fill panicked")?;
                eprintln!(
                    "LEVEL1 SHARE lean fill: {} waves, {} compressions in {:.3} s",
                    stats.waves, stats.compressions, stats.secs
                );
                prefilled
            })
            .transpose()?;
        let mut execution = execution;
        let paged_s = page_records(&mut execution.records, program.page.as_ref())
            .map_err(|e| format!("level 1: {e}"))?;
        eprintln!("PAGED L1: records gathered in {paged_s:.3}s");
        let filled = super::proof::lfm_fill_executed_parts(
            program,
            execution,
            hasher,
            executed,
            super::wlfm::chip_records(),
            prefilled,
            fill_parts(),
        );
        let filled_at = t.elapsed().as_secs_f64();
        Ok(Some((
            filled,
            [
                first_word.unwrap_or(f64::NAN),
                landed_at,
                executed,
                filled_at,
            ],
        )))
    })
}

/// The worker's level-1 build committed on its card, and the worker's level-1 groups
/// ([`super::wlfm::split_worker_groups`], empty when the level does not split).
pub(crate) fn level1_share_commit(pre: WlfmPrebuild) -> Result<(WlfmBuild, Vec<usize>), String> {
    let build = commit_level(pre, 1)?;
    let worker = super::wlfm::split_worker_groups(&build.artifacts);
    Ok((build, worker))
}

/// The worker's level-1 groups proved through `exchange`, which the coordinator assembles.
pub(crate) fn level1_share_prove(
    build: &WlfmBuild,
    worker: &[usize],
    filled: super::proof::LfmFilled,
    exchange: &mut dyn super::wlfm::GroupExchange,
) -> Result<(), String> {
    exchange.assign(worker);
    super::wlfm::prove_wlfm_traces_split(build, filled, exchange, &|_| {})?;
    Ok(())
}

/// How the levels driver runs ([`prove_levels_with_base`]): where the chain stops, whether level
/// 1 lands beside the base (`beside`; `false` is the control, every group once the base has
/// ended) and prepares its stacks beside it (`build_beside`), the lean tail rule, the last
/// level's format, whether the wrap streams, and the caller's fixed-route request.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LevelsSteps {
    pub(crate) stop: LevelStop,
    pub(crate) beside: bool,
    pub(crate) build_beside: bool,
    pub(crate) greedy_lean_tail: bool,
    pub(crate) last: LastLevel,
    pub(crate) stream_wrap: bool,
    pub(crate) fixed: FixedRequest,
}

/// ★ The levels driver over a PLUGGABLE base. `base` proves (or assembles) the block's base on
/// the driver's thread and hands level 1 what it needs through its [`BaseSinks`]: the final
/// statement and its prepared roots (`observe`, once; level 1's plan, program and build start
/// there, beside the rest of the base), each group it opens itself (`on_group`, its level-1 words
/// made here from the plan), and what it did not open (`feed`: another machine's groups' words,
/// made there under the same plan, and the block's front). Level 1's arena lands piece by piece
/// as its groups' words come, whichever way they came; level 1 and each level above it are then
/// proved by [`prove_levels_from_level1`]. Returns what `base` returned, the plan, every level,
/// every level's proof, the digested levels' points and the clock.
///
/// One machine ([`prove_block_levels_routed`]) hands in its own base ([`one_machine_base`]); a
/// pair's coordinator hands in its half of the merged statement's base with the worker's groups'
/// words fed in.
pub(crate) fn prove_levels_with_base<T>(
    program: crate::block_whir::BlockProgram<'_>,
    base_options: &crate::ProofOptions,
    format: &crate::block_whir::BlockFormat,
    steps: LevelsSteps,
    base: impl FnOnce(BaseSinks<'_>) -> Result<BaseDone<T>, String>,
) -> Result<LevelsOver<T>, String> {
    prove_levels_with_base_pair(program, base_options, format, steps, false, None, base)
}

/// [`prove_levels_with_base`] for a pair's coordinator (`pair`): its base starts mid-attempt (its
/// own commits running), so the start purge and card settle are skipped, and level 1's column
/// builder runs on a pool of its own; `split` (stage 2) hands this machine's level-1 words to the
/// worker as they are made and proves level 1 split through its exchange.
pub(crate) fn prove_levels_with_base_pair<T>(
    program: crate::block_whir::BlockProgram<'_>,
    base_options: &crate::ProofOptions,
    format: &crate::block_whir::BlockFormat,
    steps: LevelsSteps,
    pair: bool,
    split: Option<Level1Split<'_>>,
    base: impl FnOnce(BaseSinks<'_>) -> Result<BaseDone<T>, String>,
) -> Result<LevelsOver<T>, String> {
    // Route 2 pair, stage 2: this machine's level-1 words go to the worker as the driver makes
    // them; level 1's groups are proved split through the exchange.
    let (on_words, split_exchange, resident) = match split {
        Some(Level1Split {
            on_words,
            exchange,
            resident,
        }) => (Some(on_words), Some(exchange), resident),
        None => (None, None, false),
    };
    use super::executor::StreamedExecution;
    use super::word::LfmWord;

    let LevelsSteps {
        stop,
        beside,
        build_beside,
        greedy_lean_tail,
        last,
        stream_wrap,
        fixed,
    } = steps;
    let committed_final = fixed == FixedRequest::RequireCommitted;
    let pinned_records = resident && committed_final;
    if committed_final && !super::route2_fixed::INTEGRATED_FIXED_SUITE {
        return Err("the committed final requires a supported fixed-key suite".into());
    }
    crate::base_only::refuse_recursion()?;
    check_base(&format.zf.base)?;
    check_stop(stop)?;
    // A test's hooks, read on the caller's thread and carried by value onto
    // the driver's threads ([`test_hooks`]).
    #[cfg(test)]
    let carried = test_hooks::Carried::capture();
    check_last_level_format(last)?;
    let pool = program_pool()?;
    let pool = pool.as_ref();
    // Route 2 pair (fix 2 of the hit's tail): level 1's column builder on a pool of its own, so
    // its prepare does not hold the program pool the execution's waves land on (one machine
    // keeps the one pool). The same columns either way.
    let builder_pool = if pair { builder_pool()? } else { None };
    let builder_pool = builder_pool.as_ref().or(pool);
    // What the process freed before this block (an earlier block, its
    // verification) goes back to the OS first, unless the process keeps it
    // for this block's faults ([`crate::alloc_purge::purge_unless_retained`]).
    let keep = keep_memory() || pair;
    if keep && !pair {
        eprintln!(
            "LEVELS KEEP MEMORY: the purge and the card trim before the clock skipped (a test probe)"
        );
    }
    let purge_at_start = if keep {
        None
    } else {
        crate::alloc_purge::purge_unless_retained()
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
    // Lane 134, step 1: a ceiling target's level-1 program is prebuilt with its key, before any
    // block's clock (a resident prover loads it once), and cached under the key the program step
    // reads.
    if let Some(t) = super::route2_ceiling::target() {
        let tp = std::time::Instant::now();
        let plan_t = t.plan(program, base_options, format)?;
        let plan_s = tp.elapsed().as_secs_f64();
        if let Some(key) = plan_t.r2_fixed_program_key(
            "route2-fixed-level1",
            &[
                format!("{format:?}").as_bytes(),
                format!("{base_options:?}").as_bytes(),
                format!("{last:?}").as_bytes(),
            ],
        ) {
            match super::program_cache::check_out(&key) {
                Some(cached) => super::program_cache::check_in(key, cached),
                None => {
                    let te = std::time::Instant::now();
                    let (program, marks, _, _, _, setup) = level1_program(plan_t)?;
                    eprintln!(
                        "CEILING PREBUILT level 1 {}: {} instrs | plan {plan_s:.2} s | emit {:.2} s (outside the block clock)",
                        key.short(),
                        program.instrs.len(),
                        te.elapsed().as_secs_f64()
                    );
                    super::program_cache::check_in(
                        key,
                        super::program_cache::CachedProgram {
                            program,
                            marks,
                            setup,
                            pair_prebuild: None,
                        },
                    );
                }
            }
        }
    }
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
    // The base's predicted statement (the early statement),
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
    // derived waits in the channel as its share, here as its words once it is.
    let (ptx, prx) = mpsc::channel::<GroupShare>();
    let (wtx, wrx) = mpsc::channel::<Result<Worded, String>>();
    // Raised once level 1's plan is confirmed and published.
    let (wsig_tx, wsig_rx) = mpsc::channel::<()>();
    let feed = Level1Feed {
        tx: std::sync::Mutex::new(Some(ptx)),
    };
    let on_group = |opened: stark::multilinear_block::GroupOpened<'_, _, _>| {
        feed.send(GroupShare::Opened(Box::new((
            opened.group,
            opened.roots.to_vec(),
            opened.commit_ood.to_vec(),
            opened.argue.cloned(),
            opened.local.cloned(),
            opened.opening.clone(),
            opened.prepared.cloned(),
        ))));
    };
    let (elf_ref, opts_ref, format_ref) = (program, base_options, format);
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
    let fill_parts_on = fill_parts();
    let commit_next_early_on = commit_next_early();
    // The early statement: only where level 1 runs beside the base and
    // validates its program beside its execution.
    let statement_early_on = beside;
    let next_beside_on = next_beside();
    let waves_in_order_on = waves_in_order();
    // The validator joined after the fill: only where it runs beside the
    // execution and the fill is level 1's thread's.
    let validate_after_fill_on = validate_after_fill();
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
        paged: false,
    };
    let late = settle_late() || super::wlfm_knobs::levels_untrimmed();
    // Level 1's lean round tables filled beside its execution: under the
    // knob, and only where they are held as their records.
    let lean_beside = (pair || super::wlfm::lean_beside())
        && super::b3l_tables::fill_hold() == super::b3l_tables::B3lHold::Records;
    let base_end: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    let base_end_ref = &base_end;
    // When the builder's thread ended (the driver's clock), under `build_beside`.
    let builder_end: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    let builder_end_ref = &builder_end;
    // Level 1's program, emitted by its thread and read by the builder's.
    let program_cell: std::sync::OnceLock<LfmProgram> = std::sync::OnceLock::new();
    let program_ref = &program_cell;
    // Route 2's fixed level 1 (stage 2a): the program cache's key, the program's marks and its
    // executor setup, set by the program step (the last one made is the one used), read where
    // level 1 lets its program go: checked back into the cache there ([`super::program_cache`]).
    let l1_cache: std::sync::Mutex<Option<L1Cached>> = std::sync::Mutex::new(None);
    let l1_cache_ref = &l1_cache;
    let (btx, brx) = mpsc::channel::<()>();
    let result = std::thread::scope(|scope| {
        // The builder's thread (`build_beside`): level 1's stacks' columns,
        // on the host, as soon as its program exists. The card is the base's
        // until it ends: nothing is committed here.
        let builder = build_beside.then(|| {
            scope.spawn(move || -> Result<(WlfmPrebuild, f64), String> {
                brx.recv()
                    .map_err(|_| "level 1's program was never emitted")?;
                let b_recv = now();
                let program = program_ref.get().ok_or("the program is set")?;
                let plan = plan_ref.get().ok_or("the plan is set")?;
                let rounds = level_rounds(plan);
                // The whole-pool watch's note of the prebuild kept.
                let note = std::cell::Cell::new(None);
                let prepare = |rate, levers| {
                    let (pre, n) = prepare_level_watching(
                        program,
                        rate,
                        levers,
                        rounds,
                        base_returned_ref.clone(),
                        builder_pool,
                    )?;
                    note.set(n);
                    Ok(pre)
                };
                let _canon = super::wlfm::canon_tiers::level_rows(
                    super::wlfm::ProgramRows::of(program),
                    rounds,
                );
                let cache = l1_cache_ref
                    .lock()
                    .ok()
                    .and_then(|mut slot| slot.as_mut().map(|(_, _, _, pre)| pre.take()));
                let pre = if let Some(mut cached) = cache.filter(|_| pair && !cfg!(test)) {
                    let pre = prepare_pair_level1(plan, stop, last, &mut cached, true, prepare)?;
                    if let Ok(mut slot) = l1_cache_ref.lock()
                        && let Some((_, _, _, saved)) = slot.as_mut()
                    {
                        *saved = cached;
                    }
                    pre
                } else {
                    prepare_as_level_bound(stop, 1, last, level1_kind(plan), prepare)?
                };
                let _ = whole_pool_note_ref.set(note.into_inner());
                let b_end = now();
                eprintln!(
                    "R2T BUILDER recv={b_recv:.4} end={b_end:.4} secs={:.4}",
                    b_end - b_recv
                );
                Ok((pre, b_end))
            })
        });
        // The words' thread: each group's words from the confirmed plan, as
        // phase B hands the group over, off level 1's landing thread (one
        // thread, not the program pool).
        let _worder = scope.spawn(move || {
            if wsig_rx.recv().is_err() {
                return;
            }
            let Some(plan) = plan_ref.get() else {
                return;
            };
            for share in prx.iter() {
                let arrived = now();
                let worded = match share {
                    GroupShare::Opened(opened) => {
                        let (g, roots, answers, argue, local, opening, prepared) = *opened;
                        let t = std::time::Instant::now();
                        super::whir_block::group_arena_words(
                            plan,
                            g,
                            argue.as_ref(),
                            local.as_ref(),
                            &opening,
                            prepared.as_ref(),
                        )
                        .inspect(|words| {
                            if let Some(on_words) = on_words {
                                on_words(g, words);
                            }
                        })
                        .map(|words| Worded {
                            group: Some(g),
                            front: Some((roots, answers)),
                            words,
                            secs: t.elapsed().as_secs_f64(),
                            done: now(),
                            arrived,
                        })
                    }
                    // Words made elsewhere are taken under this plan alone.
                    GroupShare::Words {
                        plan: id,
                        group,
                        words,
                    } if id == *plan.id() => Ok(Worded {
                        group: Some(group),
                        front: None,
                        words,
                        secs: 0.0,
                        done: arrived,
                        arrived,
                    }),
                    GroupShare::Words {
                        plan: id, group, ..
                    } => Err(format!(
                        "group {group}'s level-1 words were made under plan {}, level 1's is {}",
                        short_hex(&id),
                        short_hex(plan.id())
                    )),
                    GroupShare::Front { roots, answers } => Ok(Worded {
                        group: None,
                        front: Some((roots, answers)),
                        words: Vec::new(),
                        secs: 0.0,
                        done: arrived,
                        arrived,
                    }),
                };
                let failed = worded.is_err();
                if wtx.send(worded).is_err() || failed {
                    return;
                }
            }
        });
        // Level 1's thread: the plan, the program, then its execute, a piece
        // landed as soon as phase B has finished its groups.
        let level1 = scope.spawn(move || -> Result<Level1, String> {
            // The plan, then the program, from a statement and its roots. The
            // plan is published (to the words' thread) once it is confirmed,
            // before its program is compiled.
            let plan_step = |statement: &crate::block_whir::OwnedBlockStatement,
                             roots: &[crate::block_whir::PreparedRoots]| {
                on_program_pool(pool, || -> Result<Planned, String> {
                    let mut plan = fixed_level_plan(
                        elf_ref,
                        opts_ref,
                        format_ref,
                        statement.view(),
                        roots,
                        fixed,
                    )?;
                    plan.greedy_lean_tail = greedy_lean_tail;
                    // Lane 134: under a ceiling target the plan's descriptor is its ceiling lift
                    // (the words the final is checked against are the ceiling verifier's).
                    if let Some(t) = super::route2_ceiling::target() {
                        let plan_t = t.plan(elf_ref, opts_ref, format_ref)?;
                        let classes_t = plan_t.r2_classes().ok_or("the ceiling has no leaf")?;
                        plan.set_ceiling_descriptor(classes_t)?;
                    }
                    let planned = now();
                    Ok((plan, planned, super::whir_block::take_plan_split()))
                })
            };
            let program_step = |plan: &WhirBlockPlan| -> Result<Programmed, String> {
                // Lane 134: under a ceiling target, level 1 is the ceiling's program, emitted from
                // the ceiling plan and cached under its key like any fixed level 1.
                let ceiling_target = super::route2_ceiling::target();
                let plan = match &ceiling_target {
                    Some(t) => {
                        let plan_t = t.plan(elf_ref, opts_ref, format_ref)?;
                        eprintln!(
                            "CEILING level 1: the ceiling program {} for B {}",
                            plan_t.r2_classes().unwrap_or("?"),
                            plan.r2_classes().unwrap_or("?")
                        );
                        plan_t
                    }
                    None => plan,
                };
                let key = plan.r2_fixed_program_key(
                    "route2-fixed-level1",
                    &[
                        format!("{format_ref:?}").as_bytes(),
                        format!("{opts_ref:?}").as_bytes(),
                        format!("{last:?}").as_bytes(),
                    ],
                );
                if let Some(key) = key {
                    if let Some(cached) = super::program_cache::check_out(&key) {
                        // The executor's setup with it (fix 1 of the hit's tail): a copy for this
                        // proof, the cached one kept for the check-in.
                        let t = std::time::Instant::now();
                        let setup = cached.setup.clone();
                        eprintln!(
                            "L1CACHE hit {} (hits {}): level 1's program from the cache, setup {} \
                             (copied in {:.3}s)",
                            key.short(),
                            super::program_cache::hits(&key),
                            if setup.is_some() { "cached" } else { "absent" },
                            t.elapsed().as_secs_f64()
                        );
                        if let Ok(mut c) = l1_cache_ref.lock() {
                            *c = Some((
                                key,
                                cached.marks.clone(),
                                cached.setup,
                                cached.pair_prebuild,
                            ));
                        }
                        return Ok((cached.program, cached.marks, 0.0, 0.0, None, setup));
                    }
                    eprintln!("L1CACHE miss {}: level 1's program emitted", key.short());
                }
                let made = on_program_pool(pool, || level1_program(plan))?;
                if let (Some(key), Ok(mut c)) = (key, l1_cache_ref.lock()) {
                    *c = Some((key, made.1.clone(), made.5.clone(), None));
                }
                Ok(made)
            };
            // A confirmed plan: set once, and the words' thread told.
            let publish = |plan: WhirBlockPlan| -> Result<&WhirBlockPlan, String> {
                plan_ref
                    .set(plan)
                    .map_err(|_| "level 1's plan was published twice")?;
                let _ = wsig_tx.send(());
                plan_ref.get().ok_or_else(|| "the plan is set".to_string())
            };
            let from_final = |statement: &crate::block_whir::OwnedBlockStatement,
                              roots: &[crate::block_whir::PreparedRoots]|
             -> Result<(f64, Option<[f64; 6]>, Programmed), String> {
                let (plan, planned, plan_split) = plan_step(statement, roots)?;
                let plan = publish(plan)?;
                Ok((planned, plan_split, program_step(plan)?))
            };
            let first = srx.recv().map_err(|_| "the prover never stated")?;
            let (planned, plan_split, (program, marks, walk, compiled, compile_split, setup)) =
                match first {
                    Stated::Final((statement, roots)) => from_final(&statement, &roots)?,
                    // ★ The early statement: its plan is made while phase A
                    // ends and is used only if the final statement is the
                    // same in every field with the same roots; else made
                    // again from the final one, as without the knob. Nothing
                    // is published before the final statement confirmed it:
                    // when that statement is already in once the plan is
                    // made, it is confirmed (and published) before the
                    // compile; else the early program is compiled meanwhile.
                    Stated::Early((early, early_roots), stated_at) => {
                        let early_plan = plan_step(&early, &early_roots);
                        let polled = match srx.try_recv() {
                            Ok(stated) => Some(stated),
                            Err(mpsc::TryRecvError::Empty) => None,
                            Err(mpsc::TryRecvError::Disconnected) => {
                                return Err("the prover never stated".into());
                            }
                        };
                        let early_program = match (&polled, &early_plan) {
                            (None, Ok((plan, _, _))) => Some(program_step(plan)),
                            _ => None,
                        };
                        let made_at = now();
                        let t = std::time::Instant::now();
                        let stated = match polled {
                            Some(stated) => stated,
                            None => srx.recv().map_err(|_| "the prover never stated")?,
                        };
                        let Stated::Final((statement, roots)) = stated else {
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
                        let (made, why) = match (difference, early_plan, early_program) {
                            (None, Ok((plan, planned, split)), None) => {
                                let plan = publish(plan)?;
                                ((planned, split, program_step(plan)?), None)
                            }
                            (None, Ok((plan, planned, split)), Some(Ok(programmed))) => {
                                publish(plan)?;
                                ((planned, split, programmed), None)
                            }
                            (None, Ok(_), Some(Err(e))) | (None, Err(e), _) | (Some(e), _, _) => {
                                (from_final(&statement, &roots)?, Some(e))
                            }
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
            #[cfg(test)]
            let program = match level1_program_fault_for_test(program) {
                program if carried.forges(1) => forged_for_test(program),
                program => program,
            };
            let t = std::time::Instant::now();
            let emit_split = (walk, compiled, t.elapsed().as_secs_f64());
            let emitted = now();
            let plan = plan_ref.get().ok_or("the plan is set")?;
            let _ = program_ref.set(program);
            let program = program_ref.get().ok_or("the program is set")?;
            let _ = btx.send(());
            // The admission validator runs beside the execution; level 1 is
            // refused at the execution's end if it fails.
            let checker = Some(spawn_validation(scope, program));
            let pieces = level1_pieces(&marks);
            let npieces = pieces.len();
            let hasher = program.hasher(crate::hash_pin::LEVELS_HASH_SOCKET);
            let arena_pieces = level1_arena_pieces(&marks);
            let held: Vec<std::cell::OnceCell<Vec<LfmWord>>> =
                (0..npieces).map(|_| std::cell::OnceCell::new()).collect();
            let mut by_group: Vec<Option<Vec<LfmWord>>> = vec![None; marks.len() - 1];
            // Lane 134: under a ceiling target, B's groups placed on the ceiling's positions
            // (the host's placement and lifted descriptor), absent positions all zero words.
            let ceiling_target = super::route2_ceiling::target();
            let ceiling = match &ceiling_target {
                Some(t) => {
                    let plan_t = t.plan(elf_ref, opts_ref, format_ref)?;
                    let classes_t = plan_t.r2_classes().ok_or("the ceiling has no leaf")?;
                    let (host, placement) = plan.ceiling_host(classes_t, None)?;
                    for (p, slot) in by_group.iter_mut().enumerate() {
                        if !placement.presence[p] {
                            *slot = Some(super::route2_ceiling::absent_words(&marks, p));
                        }
                    }
                    eprintln!(
                        "CEILING placement {:?} absent {}",
                        placement.pos_of,
                        placement.presence.iter().filter(|&&x| !x).count()
                    );
                    Some((plan_t, host, placement))
                }
                None => None,
            };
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
                StreamedExecution::new_pieced_in_order_beside(
                    program,
                    arena_pieces,
                    lean_beside,
                    true,
                    true,
                    waves_in_order_on,
                    setup,
                    pinned_records,
                )
            })
            .map_err(|e| format!("level 1's streamed execution: {e:?}"))?;
            {
                let x = ex.split();
                eprintln!(
                    "R2T SETUP schedule={:.4} need={:.4} buckets={:.4} memory={:.4} first_wave={:.4} total={:.4}",
                    x.depth_pass,
                    x.need_pass,
                    x.bucket_build,
                    x.setup,
                    x.first_wave,
                    now() - execute_from
                );
            }
            let mut landing = Level1Landing {
                setup: now() - execute_from,
                ..Level1Landing::default()
            };
            let (lean_tx, lean_fill) = spawn_level1_lean_fill(scope, program, pool, lean_beside);
            hand_on_lean(&mut ex, lean_tx.as_ref());
            let mut landed = vec![false; npieces];
            let (mut waves_before, mut wave_secs_before) = (0usize, 0.0f64);
            // Beside phase B, each group as it comes; otherwise (the control)
            // every group once the base has ended.
            let parts: Box<dyn Iterator<Item = Result<Worded, String>>> = if beside {
                Box::new(wrx.iter())
            } else {
                Box::new(wrx.iter().collect::<Vec<_>>().into_iter())
            };
            // Which groups' words came: each group's words come once.
            let mut came = vec![false; marks.len() - 1];
            if let Some((_, _, placement)) = &ceiling {
                for (p, c) in came.iter_mut().enumerate() {
                    *c = !placement.presence[p];
                }
            }
            for worded in parts {
                let Worded {
                    group,
                    front,
                    words,
                    secs: words_secs,
                    done: words_done,
                    arrived,
                } = worded?;
                let group = match (&ceiling, group) {
                    (Some((_, _, placement)), Some(g)) => Some(
                        *placement
                            .pos_of
                            .get(g)
                            .ok_or("route 2 ceiling: a group past the placement")?,
                    ),
                    (_, g) => g,
                };
                if let Some(g) = group {
                    landing.arrivals.push((g, arrived));
                }
                // The front lands from the first share that carries the block's roots and
                // answers (a group opened here, or the base's own front).
                if !landed[0]
                    && let Some((roots, answers)) = &front
                {
                    let front = match &ceiling {
                        Some((plan_t, host, placement)) => super::route2_ceiling::ceiling_front(
                            plan_t,
                            plan,
                            roots,
                            &plan.r2_front_answers(answers)?,
                            placement,
                            {
                                if plan.r2_descriptor_words() != host.arena.as_slice() {
                                    return Err("route 2 ceiling: the plan's descriptor is not the lift".into());
                                }
                                &host.arena
                            },
                        )?,
                        None => super::whir_block::leaf_arena_under(
                            roots,
                            &plan.r2_front_answers(answers)?,
                            plan.r2_descriptor_words(),
                            Vec::new(),
                            plan.wrap_hash(),
                        )
                        .into_iter()
                        .next()
                        .ok_or("no front")?,
                    };
                    held[0].set(front).map_err(|_| "the front landed twice")?;
                    let at = now();
                    let words = held[0].get().ok_or("the front")?;
                    on_program_pool(pool, || ex.land_piece(0, words))
                        .map_err(|e| level1_refusal(program, "front", &e))?;
                    landing.front = (at, now() - at);
                    hand_on_lean(&mut ex, lean_tx.as_ref());
                    landed[0] = true;
                }
                if let Some(g) = group {
                    landing.words.0 += 1;
                    landing.words.1 += words_secs;
                    eprintln!(
                        "R2T GROUP g={g} arrived={arrived:.4} words_secs={words_secs:.4} done={words_done:.4} taken={:.4}",
                        now()
                    );
                    let seen = came.get_mut(g).ok_or("a group the plan does not hold")?;
                    if std::mem::replace(seen, true) {
                        return Err(format!("group {g}'s level-1 words came twice"));
                    }
                    *by_group
                        .get_mut(g)
                        .ok_or("a group the plan does not hold")? = Some(words);
                }
                // A group's piece lands only after the front.
                if !landed[0] {
                    continue;
                }
                for (i, (_, groups)) in pieces.iter().enumerate().skip(1) {
                    if landed[i] || !groups.clone().all(|h| by_group[h].is_some()) {
                        continue;
                    }
                    let words = if groups.len() == 1 {
                        by_group[groups.start]
                            .take()
                            .ok_or("a ready group has no words")?
                    } else {
                        groups
                            .clone()
                            .flat_map(|h| by_group[h].take().unwrap_or_default())
                            .collect()
                    };
                    held[i].set(words).map_err(|_| "a piece landed twice")?;
                    let cpu = placing.then(super::placement::this_cpu).flatten();
                    if placing {
                        let _ = super::placement::take_jobs();
                    }
                    let t = std::time::Instant::now();
                    let words = held[i].get().ok_or("a piece")?;
                    let mut in_pool = 0.0f64;
                    on_program_pool(pool, || {
                        in_pool = t.elapsed().as_secs_f64();
                        ex.land_piece(i, words)
                    })
                    .map_err(|e| level1_refusal(program, &format!("piece {i}"), &e))?;
                    eprintln!("R2T WAVEQ piece={i} pool_wait={in_pool:.4}");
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
                    eprintln!("R2T WAVE piece={i} start={:.4} secs={secs:.4}", now() - secs);
                    landed[i] = true;
                }
            }
            if !landed.iter().all(|&l| l) {
                return Err("phase B ended before level 1 had every group".into());
            }
            // Tests only (route 2 pair stage 2 probe): level 1's arena kept whole.
            #[cfg(test)]
            super::level_split_probe::keep_arena(|| {
                held.iter()
                    .flat_map(|piece| piece.get().into_iter().flatten().copied())
                    .collect()
            });
            let execution = ex
                .finish()
                .map_err(|e| format!("level 1's execution: {e:?}"))?;
            // TEST FAULT (feature `r2-fault`, B7a prototype only): level 1's public output, for the
            // tail-poison differential's comparison of two proofs.
            #[cfg(feature = "r2-fault")]
            if std::env::var("ZF_R2_FAULT").is_ok() {
                use math::field::traits::IsPrimeField;
                let mut bytes = Vec::new();
                for (i, w) in &execution.public_words {
                    bytes.extend_from_slice(&i.to_le_bytes());
                    for x in w {
                        bytes.extend_from_slice(
                            &crate::tables::types::GoldilocksField::canonical(x.value())
                                .to_le_bytes(),
                        );
                    }
                }
                let d = crypto::hash::blake3::blake3_chain(&bytes);
                println!(
                    "R2FAULT L1 PUBLICS {} words {}",
                    execution.public_words.len(),
                    d.iter().map(|b| format!("{b:02x}")).collect::<String>()
                );
            }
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
            // Level 1 filled here, beside the stacks' commit
            // the driver makes at the base's end. Phase B has closed the
            // parts channel, so this final fill can use the global pool.
            let execution = {
                let split = execution.split;
                let (prefilled, lean) = match lean {
                    Some((prefilled, stats, done)) => (
                        Some(prefilled.map_err(|e| format!("level 1: {e}"))?),
                        Some((stats, done)),
                    ),
                    None => (None, None),
                };
                let t = std::time::Instant::now();
                let mut execution = execution;
                let paged_s = page_records(&mut execution.records, program.page.as_ref())
                .map_err(|e| format!("level 1: {e}"))?;
                eprintln!("PAGED L1: records gathered in {paged_s:.3}s");
                let filled = super::proof::lfm_fill_executed_parts(
                    program,
                    execution,
                    hasher,
                    executed - execute_from,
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
        // The base, on the driver's thread: whatever proves it states the statement and hands
        // its groups on ([`BaseSinks`]).
        let early: Option<crate::block_whir::StatementObserver<'_>> =
            statement_early_on.then_some(&observe_early);
        // A BLAKE3 base is admitted for its own levels' prove alone: the
        // recursion over it is BLAKE3 too.
        let proved = base(BaseSinks {
            observe: &observe,
            observe_early: early,
            on_group: &on_group,
            feed: &feed,
        });
        let _ = base_end_ref.set(now());
        let base_spilled = multilinear::pinned::stats().map_or(0, |p| p.spilled_bytes);
        if let Some(flag) = base_returned_ref {
            flag.store(true, std::sync::atomic::Ordering::Release);
        }
        let at_base = resident_now();
        *stx.lock().unwrap_or_else(|e| e.into_inner()) = None;
        feed.close();
        // The base's freed pages back to the OS, on a thread of their own
        // beside level 1, unless the process keeps them
        // ([`crate::alloc_purge::purge_unless_retained`]).
        let purge = proved
            .is_ok()
            .then(|| scope.spawn(crate::alloc_purge::purge_unless_retained));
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
    let BaseDone {
        base: base_out,
        phase_a_spilled,
    } = proved.map_err(|e| format!("the block proves: {e}"))?;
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
            let _canon = super::wlfm::canon_tiers::level_rows(
                super::wlfm::ProgramRows::of(&program),
                rounds,
            );
            let pre = prepare_as_level_bound(stop, 1, last, level1_kind(&plan), |rate, levers| {
                prepare_level_as(&program, rate, levers, rounds)
            })?;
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
    let levels = vec![Level {
        program,
        build: first,
    }];
    let l1_cached = l1_cache.into_inner().ok().flatten();
    let (levels, proofs, digested_points) = prove_levels_from_level1(
        &plan,
        levels,
        execution,
        (execute_from, executed),
        &mut times,
        t0,
        l1_cached,
        split_exchange,
        UpperOpts {
            stop,
            last,
            greedy_lean_tail,
            stream_wrap,
            stream: stream_opts,
            commit_next_early: commit_next_early_on,
            next_beside: next_beside_on,
            spilled: (phase_a_spilled, base_spilled),
            purge_at_end: !pair,
            committed_final,
        },
        #[cfg(test)]
        carried,
    )?;
    Ok(LevelsOver {
        base: base_out,
        plan,
        levels,
        proofs,
        times,
        digested_points,
    })
}

/// What a base hands the levels driver ([`prove_levels_with_base`]), on the driver's thread while
/// it proves.
pub(crate) struct BaseSinks<'a> {
    /// The final statement and the prover's prepared roots, ONCE, as soon as both are final:
    /// level 1's plan (the fixed route's decision among it, [`fixed_level_plan`]), program and
    /// build start here.
    pub(crate) observe: crate::block_whir::StatementObserver<'a>,
    /// The base's predicted statement (one machine's early statement), when the driver asks for
    /// it (`None` otherwise); a base that has none never calls it.
    pub(crate) observe_early: Option<crate::block_whir::StatementObserver<'a>>,
    /// Each group this process opened, as its opening ends: its level-1 words are made here.
    pub(crate) on_group: crate::block_whir::GroupObserver<'a>,
    /// What this process did not open ([`Level1Feed`]).
    // Read by a pair's coordinator's base and the tests; the one-machine base opens every group.
    #[allow(dead_code)]
    pub(crate) feed: &'a Level1Feed,
}

/// Where a base hands level 1 what it did not open itself ([`BaseSinks::feed`]): another
/// machine's groups' level-1 words and the block's front. Open while the base runs, closed when
/// it returns: level 1 then needs every group's words, else the run fails.
pub(crate) struct Level1Feed {
    tx: std::sync::Mutex<Option<mpsc::Sender<GroupShare>>>,
}

// A pair's coordinator's base and the tests feed it; the one-machine base opens every group.
#[allow(dead_code)]
impl Level1Feed {
    /// Group `group`'s level-1 words ([`super::whir_block::group_arena_words`] over its opening),
    /// made elsewhere under the level-1 plan whose id is `plan` ([`WhirBlockPlan::id`]). Level 1
    /// refuses them (the run fails) unless `plan` is its own plan's id, `group` is one of its
    /// plan's groups and no words came for that group before.
    pub(crate) fn words(
        &self,
        plan: multilinear::whir_commit::Commitment,
        group: usize,
        words: Vec<super::word::LfmWord>,
    ) {
        self.send(GroupShare::Words { plan, group, words });
    }

    /// The block's roots and commit-time answers, every group's, in the order the proof carries
    /// them: level 1's front. Optional for a base that opens a group itself (each opened group
    /// carries them); the first that comes is used. A base whose own openings may come after
    /// another machine's words hands it in as soon as it has it, so those words land at once.
    pub(crate) fn front(
        &self,
        roots: Vec<multilinear::whir_commit::Commitment>,
        answers: Vec<crate::tables::types::FEE>,
    ) {
        self.send(GroupShare::Front { roots, answers });
    }

    fn send(&self, share: GroupShare) {
        if let Some(tx) = self.tx.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            // A closed receiver is level 1's words' thread gone: its join says why.
            let _ = tx.send(share);
        }
    }

    fn close(&self) {
        *self.tx.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

/// What a base returns to the levels driver: its own result (`base`) and the pinned bytes it
/// spilled at its phase A (a log line's; 0 when it has none).
pub(crate) struct BaseDone<T> {
    pub(crate) base: T,
    pub(crate) phase_a_spilled: u64,
}

/// A block proved to its last level over a pluggable base ([`prove_levels_with_base`]).
pub(crate) struct LevelsOver<T> {
    pub(crate) base: T,
    pub(crate) plan: WhirBlockPlan,
    pub(crate) levels: Vec<Level>,
    pub(crate) proofs: Vec<WlfmProof>,
    pub(crate) times: LevelsTimes,
    pub(crate) digested_points: Vec<TablePoints>,
}

/// A group this process opened, as phase B hands it over: its index, every root, every
/// commit-time answer, its batched and local argues, its opening and its prepared opening.
type OpenedGroup = (
    usize,
    Vec<multilinear::whir_commit::Commitment>,
    Vec<crate::tables::types::FEE>,
    Option<stark::multilinear_table::BatchedArgue<crate::tables::types::GoldilocksExtension>>,
    Option<
        stark::multilinear_table::batched::LocalArgue<crate::tables::types::GoldilocksExtension>,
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

/// One share of level 1's arena as a base hands it on ([`BaseSinks`]).
#[allow(dead_code)]
enum GroupShare {
    /// A group opened here: its words made from the plan on the words' thread.
    Opened(Box<OpenedGroup>),
    /// A group's words made elsewhere under the plan whose id is `plan`.
    Words {
        plan: multilinear::whir_commit::Commitment,
        group: usize,
        words: Vec<super::word::LfmWord>,
    },
    /// The block's roots and commit-time answers (level 1's front).
    Front {
        roots: Vec<multilinear::whir_commit::Commitment>,
        answers: Vec<crate::tables::types::FEE>,
    },
}

/// A share's words, made on the words' thread from the confirmed plan (or taken as made
/// elsewhere): its group (`None` for the front alone), the block's roots and answers when it
/// carries them, the words, the seconds they took, when they were done and when the share came.
struct Worded {
    group: Option<usize>,
    front: Option<(
        Vec<multilinear::whir_commit::Commitment>,
        Vec<crate::tables::types::FEE>,
    )>,
    words: Vec<super::word::LfmWord>,
    secs: f64,
    done: f64,
    arrived: f64,
}

/// The first eight bytes of an id, in hex (a refusal's text).
fn short_hex(id: &[u8]) -> String {
    id[..8].iter().map(|b| format!("{b:02x}")).collect()
}

/// Route 2's fixed file of a fixed chain's levels (`levels`, `proofs`: every level closing but
/// the last) over `statement`: the published header and statement, the fixed last-level header
/// with no digested points, the tight last proof; read back before it is handed on. The
/// one-machine run ([`super::pinned_poc::pinned_poc_report`]) and a pair's coordinator (over the
/// merged statement, [`prove_levels_with_base`]) both write it here.
pub fn fixed_file_of(
    plan: &WhirBlockPlan,
    statement: &crate::block_whir::OwnedBlockStatement,
    levels: &[Level],
    proofs: &[WlfmProof],
    compression: ProofCompression,
) -> Result<Vec<u8>, String> {
    let preps: Vec<WlfmPrep> = levels.iter().map(|l| l.build.artifacts.prep).collect();
    if levels.len() < 2
        || levels[..levels.len() - 1]
            .iter()
            .any(|l| l.build.artifacts.prep != WlfmPrep::Closing)
    {
        return Err(format!(
            "a fixed file over levels that are not all closing but the last: {preps:?}"
        ));
    }
    let final_level = &levels.last().ok_or("no last level")?.build.artifacts;
    let final_proof = proofs.last().ok_or("no last proof")?;
    let top = plan.top_layout().total();
    if final_proof.public_words.len() != top {
        return Err(format!(
            "the last proof publishes {} words, the block's are {top}",
            final_proof.public_words.len()
        ));
    }
    let body = super::last_level::encode_wrap(plan, final_level, final_proof, &[])?;
    let file = super::levels_file::BlockLevelsFile {
        statement: statement.clone(),
        last_level: super::last_level::fixed_file_with_final(
            compression,
            &body,
            final_level.prep == WlfmPrep::ClosingHost,
        )?,
    };
    let bytes = file.to_fixed_published_bytes(compression)?;
    super::levels_file::BlockLevelsFile::from_fixed_published(&bytes, Some(compression))?;
    Ok(bytes)
}

/// How the levels above level 1 run, as the driver read its knobs on its own thread
/// ([`prove_levels_from_level1`]).
#[derive(Clone, Copy, Debug)]
struct UpperOpts {
    stop: LevelStop,
    last: LastLevel,
    greedy_lean_tail: bool,
    stream_wrap: bool,
    stream: StreamOpts,
    commit_next_early: bool,
    next_beside: bool,
    /// Pinned bytes spilled at the base's phase A and at its end (the uploads' log line).
    spilled: (u64, u64),
    /// Whether the levels' freed pages go back to the OS before returning. A pair's coordinator
    /// does not wait for it: its file is not out yet, and its resident series purges after the
    /// block anyway.
    purge_at_end: bool,
    committed_final: bool,
}

/// Every level, every level's proof and the digested levels' points ([`prove_levels_from_level1`]).
type UpperProved = (Vec<Level>, Vec<WlfmProof>, Vec<TablePoints>);

/// ★ Level 1 proved, then each level above it, from level 1 executed, filled and built
/// (`levels` holds level 1 alone), whatever base level 1 was landed from
/// ([`prove_levels_with_base`]: one machine's own, or a pair's merged base). Level 2 streams
/// beside level 1's prove, the wrap beside level 2's, under the same knobs. Returns every level,
/// every level's proof and the digested levels' points; `times` gets each level's clock.
#[allow(clippy::too_many_arguments)]
/// Route 2's fixed level 1 kept for the cache's check-in: its key, marks and executor setup.
type L1Cached = (
    super::program_cache::ProgramKey,
    Vec<u32>,
    Option<super::executor::PiecedSetup>,
    Option<std::sync::Arc<WlfmPrebuild>>,
);

#[allow(clippy::too_many_arguments)]
fn prove_levels_from_level1(
    plan: &WhirBlockPlan,
    mut levels: Vec<Level>,
    execution: Level1Ready,
    (execute_from, executed): (f64, f64),
    times: &mut LevelsTimes,
    t0: std::time::Instant,
    l1_cached: Option<L1Cached>,
    mut split_exchange: Option<&mut dyn super::wlfm::GroupExchange>,
    upper: UpperOpts,
    #[cfg(test)] carried: test_hooks::Carried,
) -> Result<UpperProved, String> {
    let UpperOpts {
        stop,
        last,
        greedy_lean_tail,
        stream_wrap,
        stream: stream_opts,
        commit_next_early: commit_next_early_on,
        next_beside: next_beside_on,
        spilled: (phase_a_spilled, base_spilled),
        purge_at_end,
        committed_final,
    } = upper;
    let now = || t0.elapsed().as_secs_f64();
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
        let phase_a = phase_a_spilled;
        let now = multilinear::pinned::stats().map_or(0, |p| p.spilled_bytes);
        eprintln!(
            "RTA LEVEL {level} UPLOADS: sources [{uploads}] · values [{values}] · \
             spilled bytes at base phase A {phase_a} · base end {base_spilled} · now {now}"
        );
    };
    // Design B change U: level 1's tier must be the release's (the canonical choice padded it to
    // the least covering entry when its own is absent), or the verifier refuses the file.
    // The file's chain rule is this run's (a compression-4 file under compression 3 is refused
    // here, before level 1 proves, as the verifier would refuse the file).
    if super::designb_tier::TIER_KEY {
        let file = super::designb_tier::required_tiers()?;
        super::last_level::refuse_w_before_grind(last)
            .and_then(|()| file.check_rule(stop, last))
            .map_err(|e| format!("level 1 (design B change U): {e}"))?;
        file.lookup(&super::designb_tier::level1_tier(
            &levels[0].build.artifacts,
        ))
        .map_err(|e| format!("level 1 (design B change U): {e}"))?;
    }
    if std::env::var("ZF_POC_PLAN").is_ok_and(|v| v == "1") {
        poc_plan_chain(plan, &levels[0].build, stop, last, greedy_lean_tail)?;
        return Err("ZF_POC_PLAN: plan only, nothing proved".into());
    }

    // Level 1: fill and prove; then each level over the one below, its
    // program and columns prepared while the one below proves, its stacks
    // committed on the card while its own execution runs.
    let mut proofs: Vec<WlfmProof> = Vec::with_capacity(2);
    // Under the evaluation binding: each level-1 table's reduced claim, read
    // from level 1's proof beside level 2's prove.
    let mut level1_claims: Option<Level1Claims> = None;
    let mut deeper_claims = Vec::new();
    // Read on the driver's thread (a test's override is that thread's).
    std::thread::scope(|scope| -> Result<(), String> {
        let spawn_next = |build: &WlfmBuild, count: usize| {
            let child = child_of_build(plan, build, count);
            level_more(stop, count, build).then(|| {
                scope.spawn(move || {
                    #[cfg(test)]
                    let _hooks = carried.install();
                    prepare_next(
                        child,
                        stop,
                        count + 1,
                        last,
                        greedy_lean_tail,
                        committed_final,
                    )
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
        let beside = next_beside_on && level_more(stop, 1, &levels[0].build);
        let mut next = if beside {
            let child = child_of_build(plan, &levels[0].build, 1);
            let early_tx = early_channel();
            let rx = piece_rx.take().ok_or("level 2's pieces")?;
            streamed = Some(scope.spawn(move || {
                #[cfg(test)]
                let _hooks = carried.install();
                stream_next_level_beside(
                    child,
                    stop,
                    2,
                    last,
                    rx,
                    t0,
                    stream_opts,
                    early_tx,
                    greedy_lean_tail,
                    committed_final,
                )
            }));
            None
        } else {
            spawn_next(&levels[0].build, 1)
        };
        let (filled, fill) = match execution {
            Level1Ready::Filled(filled, fill) => (filled, fill),
        };
        // Level 1's program let go: here, or under the knob on the purge's
        // thread below, beside the prove.
        let t_release = std::time::Instant::now();
        let free_beside_on = free_beside();
        // Route 2's fixed level 1 (stage 2a): the program back into the cache, whole (nothing
        // freed).
        let taken = match l1_cached {
            Some((key, marks, setup, pair_prebuild)) => {
                let id = levels[0].build.artifacts.program_id;
                super::program_cache::record_level1_id(&key, &id);
                let program = take_whole_program(&mut levels[0].program, &mut times.sizes);
                let cols: usize = program.groups.as_array().iter().map(|g| g.data.len()).sum();
                eprintln!(
                    "L1CACHE check-in {} instrs {} column felts {cols}",
                    key.short(),
                    program.instrs.len()
                );
                super::program_cache::check_in(
                    key,
                    super::program_cache::CachedProgram {
                        program,
                        marks,
                        setup,
                        pair_prebuild,
                    },
                );
                TakenProgram {
                    _instrs: Vec::new(),
                    _columns: Vec::new(),
                }
            }
            None => take_program(&mut levels[0].program, &mut times.sizes),
        };
        let taken = match free_beside_on {
            true => Some(taken),
            false => {
                drop(taken);
                None
            }
        };
        times.release = (t_release.elapsed().as_secs_f64(), free_beside_on);
        // What the execution and the program held, back to the OS on a
        // thread of its own beside the prove, unless the process keeps it.
        let purge_filled = scope.spawn(move || {
            drop(taken);
            crate::alloc_purge::purge_unless_retained()
        });
        if let Some(r) = resident_now() {
            times.resident.push(("level 1 filled", r));
        }
        let _ = super::wlfm::take_wlfm_stamps();
        if !beside {
            if let Some(prepared) = next.take()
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
        let child = child_of(plan, &levels[0]);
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
        // Tests only (route 2 pair stage 2 probe): level 1 proved split
        // between two owners on this card before the whole prove.
        #[cfg(test)]
        super::level_split_probe::before_level1(plan, &levels[0].build);
        let uploads = multilinear::pinned::upload_sources();
        let t = std::time::Instant::now();
        // Route 2 pair, stage 2: level 1's groups proved by both machines when the level splits
        // (both derive the worker's groups from this build); a speculative check the worker's
        // parts failed after level 2 saw them fails the attempt.
        let split = split_exchange.take().and_then(|exchange| {
            let worker = super::wlfm::split_worker_groups(&levels[0].build.artifacts);
            exchange.go(&worker).then_some((exchange, worker))
        });
        let proved = match split {
            Some((exchange, worker)) => {
                exchange.assign(&worker);
                super::wlfm::prove_wlfm_traces_split(&levels[0].build, filled, exchange, &observe)
                    .and_then(|proved| proved.ok_or_else(|| "no assembled proof".to_string()))
                    .and_then(|proved| {
                        if proved.restream {
                            Err(
                                "the worker's level-1 parts were refused after level 2 read them"
                                    .to_string(),
                            )
                        } else {
                            Ok(proved.proof)
                        }
                    })
            }
            _ => super::wlfm::prove_wlfm_traces_observed(
                &levels[0].build,
                filled,
                prefix_check(),
                WlfmProving::Streamed,
                &observe,
            ),
        }
        .map_err(|e| format!("level 1: {e}"));
        let level1_proved = now();
        drop(piece_tx);
        let proved = proved?;
        // The points the file carries: level 1's proof replayed against its
        // shape, then its claims against the prover's own level-1 columns at
        // their points, on a thread of its own beside level 2. The columns
        // are moved there (level 1 is proved, and its release drops them)
        // and dropped when the check ends.
        let claims = {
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
            let stacked = matches!(shape.prep, WlfmPrep::Stacked | WlfmPrep::Closing);
            scope.spawn(move || {
                if stacked {
                    // PoC pinned chain: level 1's columns are bound by its
                    // prepared stacks in level 2, no digest to replay.
                    return (Ok(Vec::new()), 0.0, 0.0, 0.0);
                }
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
        };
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
                    let child = child_of_build(plan, &levels[k - 1].build, k);
                    let arena = wlfm_leg_arena(&child, &proofs[k - 1])?;
                    let hasher = program.hasher(crate::hash_pin::LEVELS_HASH_SOCKET);
                    let filled = super::wlfm::execute_and_fill(&program, &[arena], hasher)?;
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
                let child = child_of_build(plan, &build, k + 1);
                let (tx, rx) = mpsc::channel();
                let task = scope.spawn(move || {
                    #[cfg(test)]
                    let _hooks = carried.install();
                    stream_next_level_beside(
                        child,
                        stop,
                        3,
                        last,
                        rx,
                        t0,
                        stream_opts,
                        None,
                        greedy_lean_tail,
                        committed_final,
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
            let last_budget = LastLevelBudget::raise(build.artifacts.prep);
            let t = std::time::Instant::now();
            let proof = if let Some(tx) = sender {
                let child = child_of_build(plan, &build, k + 1);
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
            drop(last_budget);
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
        level1_claims = Some(
            claims
                .join()
                .map_err(|_| "level 1's claims' replay panicked".to_string())?,
        );
        Ok(())
    })?;
    let (claims, from, replayed, checked) = level1_claims.ok_or("level 1 has no claims")?;
    // After level 2's prove, off the proving clock: the prover's own digest
    // of the replayed claims (checked already against its own columns,
    // beside level 2) against level 2's words.
    let t = std::time::Instant::now();
    let claims = claims.map_err(|e| format!("level 1's claims: {e}"))?;
    // A test's leg digest fault makes level 2's digest wrong on purpose: then
    // the self-check is left out, on the log, so the file reaches the
    // verifier.
    #[cfg(test)]
    let digest_checked = !carried.faults_the_digest();
    #[cfg(not(test))]
    let digest_checked = true;
    let pinned_chain = matches!(
        levels[0].build.artifacts.prep,
        WlfmPrep::Stacked | WlfmPrep::Closing
    );
    let level1_points = if pinned_chain {
        Vec::new()
    } else if digest_checked {
        level1_points_checked(
            &levels[0].build.artifacts,
            claims,
            proofs.last().ok_or("no last level")?,
            plan.top_layout().total(),
        )?
    } else {
        eprintln!(
            "LEVELS LEVEL 1 POINTS: the digest self-check left out (a test's leg digest fault)"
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
    let mut digested_points = if pinned_chain {
        Vec::new()
    } else {
        vec![level1_points]
    };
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
    // What the levels freed, back to the OS before the next block's base,
    // unless the process keeps it for that block (under the retention bound).
    // A pair's coordinator does it after its file is out, in its series.
    if purge_at_end {
        times.purges[1] = crate::alloc_purge::purge_unless_retained();
    }
    Ok((levels, proofs, digested_points))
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
    // The host's digest rule (`digest_of_values`: under witness multiplicities the send counts
    // left out, as the parent's leg leaves them out).
    let (points, values): (Vec<_>, Vec<_>) = claims.iter().cloned().unzip();
    let derived = super::wlfm::digest_of_values(level1, &tables, &points, &values)?;
    let published: Vec<LfmWord> = last
        .public_words
        .get(top..top + super::wlfm_leg::DIGEST_PUBLIC_WORDS)
        .ok_or("the last level publishes no columns digest")?
        .iter()
        .map(|(_, w)| *w)
        .collect();
    if derived != published {
        return Err(
            "the last level's columns digest is not the one level 1's proof gives: the file \
             would be refused"
                .into(),
        );
    }
    Ok(claims.into_iter().map(|(point, _)| point).collect())
}

/// A level-1 refusal's message; a failed assert (`DivByZero`) also names the
/// instruction that wrote its address and its neighbours on stderr, so a
/// box log maps the refusal to the emitting check without a rebuild.
fn level1_refusal(program: &LfmProgram, what: &str, e: &super::executor::LfmExecError) -> String {
    if let super::executor::LfmExecError::DivByZero { addr } = e {
        eprintln!(
            "LEVEL1 REFUSAL {what}: {}",
            super::executor::locate_addr(program, *addr)
        );
    }
    format!("level 1's {what}: {e:?}")
}

#[cfg(all(test, feature = "parallel", feature = "test-security"))]
mod fixed_decision_tests {
    use super::*;

    /// Review feedback (one fixed-route decision): the basic program's statement (no output),
    /// derived for the fixed route as the prover asks for it, is not governed; the decision refuses
    /// it, and its level 1 is today's leaf on today's chain (bound to the statement), so its proof
    /// is today's file, which the ordinary verifier reads (the shipped fixture of this statement).
    #[test]
    fn a_statement_route_2_does_not_govern_takes_todays_leaf_and_chain() {
        use super::super::levels_file::BlockLevelsFile;
        let elf = include_bytes!("testdata/basic-program.elf");
        let bytes = include_bytes!("testdata/basic-program-levels-v14.wproof");
        let (_, file) = BlockLevelsFile::from_published(bytes, None).expect("the fixture");
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let options = super::super::proof::block_base_options_under(&format.zf);
        let plan = level_plan_with(
            elf[..].into(),
            &options,
            &format,
            file.statement.view(),
            PreparedRootsFrom::KeyBuild,
            None,
            false,
        )
        .expect("the plan");
        let e = fixed_plan_decision(&plan, file.statement.view()).expect_err("not eligible");
        assert!(e.contains("does not govern"), "{e}");
        assert!(matches!(level1_kind(&plan), ChainKind::Bound(id) if id == *plan.id()));
    }
}

#[path = "giant_leaf.rs"]
pub(super) mod giant_leaf;

#[cfg(all(
    test,
    feature = "parallel",
    any(not(feature = "blake2b-320"), feature = "route2-160")
))]
#[path = "giant_leaf_poc.rs"]
mod giant_leaf_poc;

#[cfg(all(
    test,
    feature = "parallel",
    feature = "tiled-p2",
    not(feature = "blake2b-320")
))]
#[path = "tiled_p3.rs"]
mod tiled_p3;

/// The canonical tier choice depends on the whole level configuration, not on the rows alone.
#[cfg(all(test, feature = "canon-tiers"))]
mod canon_choice_tests {
    use super::super::last_level::ProofCompression;
    use super::super::wlfm::{ProgramRows, canon_tiers as ct};
    use super::*;

    fn rows(real: [usize; super::super::compiler::NUM_CHIPS], tail: Option<u32>) -> ProgramRows {
        ProgramRows {
            real,
            width: super::super::compiler::emit_rows(&[], 0, 0)
                .into_array()
                .map(|b| b.width),
            greedy_lean_tail: false,
            lean_tail: tail,
        }
    }

    /// Compression 1 then compression 2 in one process picks, at every level and row count,
    /// the tier a fresh process picks for compression 2 (and back again).
    #[test]
    fn compression_one_then_two_picks_fresh_tiers() {
        let kind =
            ChainKind::Bound([0; std::mem::size_of::<multilinear::whir_commit::Commitment>()]);
        // The WHIR round form the block chains use (its default shrink).
        let rounds = u8::try_from(multilinear::whir_chain::DEFAULT_SHRINK).ok();
        let (c1, c2) = (ProofCompression::One, ProofCompression::Two);
        let mut cases = Vec::new();
        for (index, base, tail) in [
            (
                1,
                [
                    9658, 1010382, 3218352, 147386, 589217, 1056928, 1079444, 52, 295464, 1341045,
                    0, 0, 0,
                ],
                Some(13),
            ),
            (
                2,
                [
                    249, 186507, 444221, 42972, 50614, 144520, 212709, 54, 54900, 75663, 0, 0, 0,
                ],
                None,
            ),
            (
                3,
                [
                    249, 58797, 144129, 14324, 25065, 48777, 52638, 56, 16724, 24659, 0, 0, 0,
                ],
                None,
            ),
        ] {
            for f in [0.3, 0.5, 0.8, 1.0, 1.3, 1.7, 2.2, 3.1, 4.5, 7.0] {
                let mut real = base;
                for (c, rows) in real.iter_mut().enumerate().skip(1) {
                    if c != super::super::compiler::chip::PUBLIC {
                        *rows = (*rows as f64 * f) as usize;
                    }
                }
                cases.push((index, rows(real, tail)));
            }
        }
        let mut differ = 0;
        for (index, r) in &cases {
            let at = |c: ProofCompression| (c.stop(), *index);
            let pick = |c: ProofCompression| {
                canon_tier_for_test(*r, rounds, at(c), c.last(), kind).expect("a tier")
            };
            ct::forget(r);
            let fresh2 = pick(c2);
            ct::forget(r);
            let fresh1 = pick(c1);
            // Same process: compression 1 is cached, then compression 2, then 1 again.
            assert_eq!(pick(c2), fresh2, "level {index} rows {:?}", r.real);
            assert_eq!(pick(c1), fresh1, "level {index} rows {:?}", r.real);
            differ += usize::from(fresh1 != fresh2);
        }
        eprintln!(
            "CANON CHOICE TEST: {} cases, {differ} where compression 1 and 2 differ",
            cases.len()
        );
    }
}
