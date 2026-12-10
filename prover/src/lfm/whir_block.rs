//! Block recursion plans, first-level programs and their witness arenas.
//!
//! A block proof ([`crate::block_whir`]) is ONE multilinear proof: the
//! statement and the partition, every group's roots and every prepared table's
//! derived roots, then `(z, α, β)`, then each group on its own fork `S_post ‖ g`
//! — its tables' arguments, its stacked opening, its prepared openings. The
//! recursion splits the GROUPS across leaves: a group's opening covers all its
//! tables, so a group is the smallest unit a leaf can verify alone.
//!
//! # What a leaf does
//!
//! 1. The statement, as program constants (`block_whir::block_statement_calls`), then the
//!    roots block over EVERY root of the block — the groups' (arena) and the
//!    prepared tables' (constants the plan derived) — then EVERY carried
//!    polynomial's commit-time answer (arena), then `z, α, β` and the
//!    transcript's state digest. Every leaf replays the same front, so every leaf
//!    forks from the same `S_post`.
//! 2. Per group of its own: its commit-time point, drawn from a fresh sponge
//!    over its own roots — the front's cells — and refused in its domain
//!    ([`emit_commit_ood_point`]); the fork, the group's batched argue with
//!    each table's preprocessed leg, the group's opening with its
//!    answers carried — the front's cells again ([`emit_group_walk_chains`]),
//!    each prepared table's opening — #1010's epoch legs, on the fork.
//! 3. Publishes the block layout ([`BlockLayout::child`]): the block's id, the
//!    state, the public output's halves, and `Σ p/q` over its tables — minus the
//!    COMMIT-bus target on the leaf that carries it ([`CARRIER`]).
//!
//! The cluster join checks the child claims and closes the bus. In a
//! single-range block, the first level closes the bus itself. The verifier
//! derives both programs from the statement and the trusted guest.
//!
//! # Never from a proof
//!
//! [`WhirBlockPlan`] takes the statement's fields through the host
//! verifier's own checks ([`crate::block_whir::block_frame`]); every shape comes
//! from the AIR at the stated height, every count a leaf hints from that shape,
//! every derived root from the program; the leaf
//! partition and its carrier are the plan's. The proof is read only to fill a
//! leaf's arena — the witness.

use std::borrow::Cow;
use std::collections::VecDeque;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex, Weak};

use math::field::traits::IsPrimeField;
use multilinear::mle::Mle;
use multilinear::stacking::StackedLayout;
use multilinear::whir::Domain;
use multilinear::whir_chain::ChainConfig;
#[cfg(test)]
use multilinear::whir_chain::GroupFold;
use multilinear::whir_commit::Commitment;
use stark::multilinear_logup::InteractionShape;
use stark::multilinear_table::TableLayout;

use crate::block_whir::cluster::stages::Clock;
use crate::block_whir::{
    BlockFormat, BlockFrame, BlockStatement, BlockWhirProof, PreparedGroup, TableInput,
    block_frame_laps, block_statement_bytes, block_statement_calls_with_digest, first_page_index,
    group_prepared, prepared_table_list,
};
use crate::tables::types::{FE, FEE, GoldilocksExtension, GoldilocksField};

use super::block_node::BlockLayout;
use super::builder::{Cell, Ext, LfmBuilder};
use super::compiler::{LfmProgram, compile};
use super::verifier_key::KeyMode;
use super::whir_chain::{ChainShape, ChipRows, LeafQuery};
use super::whir_epoch::{
    BITWISE_NAME, DECODE_NAME, GroupChainWires, KECCAK_RC_NAME, PreprocessedPlan,
    PreprocessedRoute, REGISTER_NAME, emit_absorb_roots, emit_expected, emit_group_walk_chains,
    group_columns, hint_group_chains_shaped,
};
use super::whir_stacked::{
    OodWires, StackedChainWires, stacked_verify_cost, stacked_verify_cost_ood,
};
use super::whir_table::TableShape;
use super::whir_transcript::{SpongeEntry, WhirTranscript};
use super::word::{LfmWord, base_word};

/// The leaf that subtracts the COMMIT-bus target.
pub const CARRIER: usize = 0;

/// One table's share `p/q` of the block's bus sum, as `p · ediv(1, q)`:
/// `q · inv = 1` has no assignment for any `q = 0`, whatever `p` is — the
/// host's `contribution() = None` refusal. Never `ediv(p, q)`: XALU division
/// constrains `q · out = p`, which leaves `out` free at `p = q = 0`.
pub fn emit_share(b: &mut LfmBuilder, p: Ext, q: Ext) -> Ext {
    let one = b.ext_const(&FEE::one());
    let inv = b.ediv(one, q);
    b.emul(p, inv)
}

/// Which groups each leaf verifies: lists of group indices that together cover
/// `0..num_groups` exactly once. (The no-epoch STARK block's `BlockPartition`,
/// over groups.)
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockPartition {
    leaves: Vec<Vec<usize>>,
    num_units: usize,
}

impl BlockPartition {
    /// Validate and sort each list. Refuses an empty leaf, an index out of
    /// range, an index in two leaves (or twice in one), and a unit in none.
    pub fn new(leaves: Vec<Vec<usize>>, num_units: usize) -> Result<Self, String> {
        let mut seen = vec![None::<usize>; num_units];
        let mut sorted = Vec::with_capacity(leaves.len());
        for (k, mut list) in leaves.into_iter().enumerate() {
            if list.is_empty() {
                return Err(format!("leaf {k} verifies nothing"));
            }
            list.sort_unstable();
            for &i in &list {
                let slot = seen
                    .get_mut(i)
                    .ok_or_else(|| format!("leaf {k}: {i} is out of range 0..{num_units}"))?;
                if let Some(other) = slot.replace(k) {
                    return Err(format!("{i} is in leaf {other} and leaf {k}"));
                }
            }
            sorted.push(list);
        }
        if let Some(i) = seen.iter().position(Option::is_none) {
            return Err(format!("{i} is in no leaf"));
        }
        Ok(Self {
            leaves: sorted,
            num_units,
        })
    }

    /// Lists taken as given, with none of [`Self::new`]'s checks: what an
    /// adversarial prover may emit leaves over. Only the tests that show such a
    /// tree is refused at the final check build one.
    #[cfg(all(test, feature = "test-security"))]
    pub(crate) fn unvalidated(leaves: Vec<Vec<usize>>, num_units: usize) -> Self {
        Self { leaves, num_units }
    }

    pub fn num_leaves(&self) -> usize {
        self.leaves.len()
    }

    pub fn num_units(&self) -> usize {
        self.num_units
    }

    /// Leaf `k`'s units, ascending.
    pub fn leaf(&self, k: usize) -> &[usize] {
        &self.leaves[k]
    }

    pub fn leaves(&self) -> &[Vec<usize>] {
        &self.leaves
    }
}

/// The groups over `num_leaves` leaves: heaviest first, each onto the leaf with
/// the least load so far (ties: the lower group, then the lower leaf). Pure —
/// every emitter derives the same partition from the same costs — and never
/// more leaves than groups.
pub fn partition_groups(costs: &[usize], num_leaves: usize) -> BlockPartition {
    let k = num_leaves.clamp(1, costs.len().max(1));
    let mut order: Vec<usize> = (0..costs.len()).collect();
    order.sort_by_key(|&g| (std::cmp::Reverse(costs[g]), g));
    let mut leaves: Vec<Vec<usize>> = vec![Vec::new(); k];
    let mut load = vec![0usize; k];
    for g in order {
        let leaf = (0..k)
            .min_by_key(|&l| (load[l], l))
            .expect("at least one leaf");
        leaves[leaf].push(g);
        load[leaf] += costs[g];
    }
    BlockPartition::new(leaves, costs.len())
        .expect("the rule places every group exactly once by construction")
}

const PROBE_WORKERS: usize = 16;

/// ★ Each group's rows in every chip, and the per-leaf front's, measured by
/// emission — exact by construction, whatever the walk, the opening or the
/// fold emit (a closed form would be a second derivation to drift). Group `g`
/// is emitted alone as a leaf: its rows are the instructions between the front
/// and the tail (its walk, opening, prepared stack and bus shares), plus the
/// one `eadd` that joins its shares to a leaf's running sum. The front's are a
/// carrier leaf of no group's (the front, the COMMIT-bus target and the
/// publishes), less that one `eadd`. The builder emits each group on its own
/// fork and interns nothing but constants, so a leaf's rows are the front's
/// plus its groups' — exactly the carrier's, a non-carrier's less the target's
/// — and its distinct constants at most that sum. Each probe's front is held
/// to the others'. On plain threads: a prover derives beside phase B's pool.
pub(crate) fn chip_loads_by_emission(
    plan: &WhirBlockPlan,
) -> Result<(Vec<ChipRows>, ChipRows), String> {
    let probe = |groups: &[usize], carrier: bool| -> Result<[ChipRows; 3], String> {
        let mut b = plan.leaf_builder();
        let mut marks = LeafMarks::default();
        emit_leaf_over(
            &mut b,
            plan,
            groups,
            carrier,
            false,
            LeafChecks::ALL,
            Some(&mut marks),
        )?;
        let instrs = b.instrs();
        Ok([
            ChipRows::of_instrs(&instrs[..marks.front]),
            ChipRows::of_instrs(&instrs[marks.front..marks.shares]),
            ChipRows::of_instrs(&instrs[marks.shares..]),
        ])
    };
    let n = plan.groups.len();
    let [front, _, tail] = probe(&[], true)?;
    let workers = std::thread::available_parallelism()
        .map_or(1, |p| p.get())
        .min(PROBE_WORKERS)
        .min(n)
        .max(1);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let measured: Vec<(usize, Result<[ChipRows; 3], String>)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| {
                    let mut out = Vec::new();
                    loop {
                        let g = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if g >= n {
                            return out;
                        }
                        out.push((g, probe(&[g], false)));
                    }
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap_or_default())
            .collect()
    });
    let mut loads = vec![None; n];
    for (g, parts) in measured {
        let [probe_front, rows, _] = parts?;
        if probe_front != front {
            return Err(format!(
                "group {g}'s probe leaf has another front: {probe_front:?} against {front:?}"
            ));
        }
        loads[g] = Some(ChipRows {
            xalu: rows.xalu + 1,
            ..rows
        });
    }
    let loads = loads
        .into_iter()
        .enumerate()
        .map(|(g, l)| l.ok_or_else(|| format!("group {g}'s probe never ran")))
        .collect::<Result<Vec<_>, _>>()?;
    let front = front.plus(tail);
    Ok((
        loads,
        ChipRows {
            xalu: front.xalu.saturating_sub(1),
            ..front
        },
    ))
}

// ================================= the plan ===============================

/// One group's prepared stack, as the plan derived it.
pub struct PlannedPrepared {
    pub group: usize,
    /// `(slot in the group's table order, AIR index, prefix length)`, in stack
    /// order.
    pub tables: Vec<(usize, usize, usize)>,
    /// Each table's prepared columns' height in variables, in `tables`' order.
    pub vars: Vec<usize>,
    /// Derived from the program and the partition, never read from a proof.
    pub roots: Vec<Commitment>,
    pub layout: StackedLayout,
    pub domain: Domain<GoldilocksField>,
}

impl PlannedPrepared {
    /// The prefix the stack settles of table `air`, when it holds it.
    pub fn settles(&self, air: usize) -> Option<usize> {
        self.tables
            .iter()
            .find(|&&(_, table, _)| table == air)
            .map(|&(_, _, n)| n)
    }

    /// The prefix the stack settles of table `air` and its columns' height in
    /// variables, when it holds it.
    pub fn settles_at(&self, air: usize) -> Option<(usize, usize)> {
        self.tables
            .iter()
            .zip(&self.vars)
            .find(|((_, table, _), _)| *table == air)
            .map(|(&(_, _, n), &vars)| (n, vars))
    }
}

/// The height that the BLAKE3 base's round form was sized for. The round
/// count can stay the same as the height increases, so the chain's union
/// check cannot enforce this bound.
fn check_round_form_height(what: std::fmt::Arguments<'_>, num_vars: usize) -> Result<(), String> {
    let bound = crate::block_whir::B3_ROUND_FORM_STACK_BOUND;
    if num_vars > bound {
        return Err(format!(
            "{what} is over {num_vars} variables; the round form's counts are charged a stack of \
             {bound} at most"
        ));
    }
    Ok(())
}

/// The inputs and derived shapes for a closed first level or range leaves.
pub struct WhirBlockPlan {
    frame: BlockFrame,
    /// The statement's `append_bytes` calls replayed by the leaves.
    statement_calls: Vec<Vec<u8>>,
    pub(crate) greedy_lean_tail: bool,
    /// The cap check its programs' BLAKE3 openings take, when the deriver
    /// named it; `None` takes [`super::merkle_cap::CapMux::Packed`].
    cap_mux: Option<super::merkle_cap::CapMux>,
    public_output: Vec<u8>,
    /// The statement's groups: AIR indices in each group's order.
    groups: Vec<Vec<usize>>,
    /// The prepared tables, in the proof's table order (the order their roots
    /// are absorbed and their openings carried).
    prepared: Vec<PlannedPrepared>,
    /// Fresh entries and hits to apply only after proof acceptance.
    pending_roots: KeptRootEntries,
    recent_roots: Vec<Weak<KeptRoots>>,
    /// Each group's in-guest cost, in permutations.
    costs: Vec<usize>,
    /// Each group's cost by part: its tables' argue, its opening (with the
    /// commit-time point), its prepared stack's opening. They sum to `costs`.
    cost_parts: Vec<[usize; 3]>,
    /// Each group's rows in every bounded chip, and the per-leaf front's
    /// measured by emission.
    loads: Vec<ChipRows>,
    front: ChipRows,
    partition: BlockPartition,
    /// Each group's label in its commit-time transcript
    /// (`multilinear_block::group_label`) under a range map: its leaf and its
    /// index among that leaf's groups ([`Self::with_cluster_leaf_map`]).
    /// `None`: each group's label is its index, as for a block of one prover,
    /// whatever the partition its leaves are cut by.
    commit_labels: Option<Vec<usize>>,
    /// How the leaves check each chain's queries: the format's.
    leaf_query: LeafQuery,
    /// A digest of the statement, published by each range leaf or closed level.
    id: [u8; 32],
    /// Local lookups ([`BlockFormat::local_lookups`]), the deriver's own: the
    /// format's local buses and every table's digest, or `None` for a format
    /// without them. The leaf's format is the deriver's, never the proof's.
    local: Option<PlanLocal>,
    /// PoC closed ranges: the first EDGE group (its commit-time point under
    /// the shared EDGE label), from the frame under the range's header.
    closedr_edge_from: Option<usize>,
    /// PoC closed ranges: the COMMIT index the range's output starts at.
    commit_start: u64,
}

/// Whether the test fault `local_faults::Fault::$name` is on: never outside
/// the tests.
macro_rules! local_fault {
    ($name:ident) => {{
        #[cfg(test)]
        let on = local_faults::get() == local_faults::Fault::$name;
        #[cfg(not(test))]
        let on = false;
        on
    }};
}

/// Whether a local group's fork absorbs its local state right after the
/// group index: always, but under a test's mutant.
fn local_state_first() -> bool {
    #[cfg(test)]
    {
        !matches!(
            local_faults::get(),
            local_faults::Fault::NoLocalState | local_faults::Fault::LocalStateLast
        )
    }
    #[cfg(not(test))]
    {
        true
    }
}

/// A plan's local lookups: the format's local buses
/// (`tables::local_bytes::LOCAL_BUSES`) and every table's digest
/// (`stark::multilinear_block::table_digest`), in the proof's table order —
/// computed by the deriver from its own AIRs at the stated heights
/// (`block_whir::local_digests`; the host verifier computes the same words
/// from its statements, `multilinear_block::statement_digests`), never read
/// from a proof. A leaf absorbs them as program constants, as it does the
/// commit-time prefix.
struct PlanLocal {
    buses: Vec<u64>,
    digests: Vec<[u8; 32]>,
    /// Each group's two LogUp classes ([`Shapes::classes`]), `None` for a
    /// group that argues no local lookup: split once at derive, shared by
    /// groups of one definition, and read by the cost, the emission and the
    /// arena words.
    classes: Vec<Option<std::sync::Arc<GroupClasses>>>,
}

/// What a group's class split is a function of, table by table: the table's
/// digest (its height, width, preprocessed count and every interaction), its
/// AIR family (the name before its index: one family, one constraint set),
/// and its constraints' degree and factor count. Two groups with one key
/// split alike. A class plan's `shifted` flag is not in the key: it follows
/// from the family's constraints, and no reader of a shared class plan reads
/// it (the reductions take it from the group's own whole plan). The digest
/// keeps groups of one family list at different heights apart; it is real
/// (not zero) for every local group because the frame admits LOCAL_BYTES
/// only in a group with a local sender.
type ClassKey = Vec<([u8; 32], String, usize, usize)>;

/// A marked level program and the seconds of its walk and its compile
/// ([`WhirBlockPlan::closed_block_program_marked_timed`]).
pub type TimedProgram = (LfmProgram, Vec<u32>, (f64, f64));

std::thread_local! {
    /// The last plan derivation's split on this thread ([`take_plan_split`]).
    static LAST_PLAN_SPLIT: std::cell::Cell<Option<[f64; 6]>> =
        const { std::cell::Cell::new(None) };
}

/// Take the most recent plan derivation's split ON THIS THREAD, clearing it:
/// the seconds of its frame, its local lookups' plan, its prepared tables, its
/// groups' costs, its local receivers' check and its measuring probes
/// ([`chip_loads_by_emission`]). `None` when no plan was derived here since
/// the last take. A report: nothing reads it but the levels' stamps.
pub fn take_plan_split() -> Option<[f64; 6]> {
    LAST_PLAN_SPLIT.with(std::cell::Cell::take)
}

/// Tests only: plan derivations that measured their groups' chip rows
/// ([`chip_loads_by_emission`]), since the process started. A lap of the
/// probes' stamp is never exactly zero (the clock's own read), so a test asks
/// this count whether the probes ran.
#[cfg(test)]
static PLAN_PROBES_FOR_TEST: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Tests only: [`PLAN_PROBES_FOR_TEST`]'s count.
#[cfg(test)]
pub(crate) fn plan_probes_for_test() -> usize {
    PLAN_PROBES_FOR_TEST.load(std::sync::atomic::Ordering::Relaxed)
}

impl WhirBlockPlan {
    #[cfg(test)]
    pub(crate) fn derive(
        elf_bytes: &[u8],
        proof_options: &crate::ProofOptions,
        format: &BlockFormat,
        statement: BlockStatement<'_>,
        num_leaves: Option<usize>,
    ) -> Result<Self, String> {
        Self::derive_blake3_with_share(
            elf_bytes,
            proof_options,
            format,
            statement,
            num_leaves.unwrap_or(1),
            None,
            true,
            None,
        )
    }

    /// ★ The plan over a block whose base is the 7-round BLAKE3 base
    /// (`BaseFormat::B3_WHIR`, `whir_hash`): its programs replay the base's
    /// `Blake3Std` transcript, hash its leaves and binary paths with
    /// `Blake3Std` (the joint leaf from its prefix's midstate), carry every
    /// root as two words, and take the lean tables' compressions. The
    /// prepared roots are committed under `whir_hash` on the host, or are
    /// the prover's own (`prepared_roots`).
    ///
    /// Programs only: what proves or verifies them, and whether a process may,
    /// is the caller's (a base-only process still refuses recursion at its
    /// own entry points). A BLAKE3 leaf's compressions are the lean tables'
    /// rows, which the block prover cuts into chunks of its own.
    pub fn derive_blake3(
        elf_bytes: &[u8],
        proof_options: &crate::ProofOptions,
        format: &BlockFormat,
        statement: BlockStatement<'_>,
        num_leaves: usize,
        prepared_roots: Option<&[(usize, Vec<Commitment>)]>,
    ) -> Result<Self, String> {
        Self::derive_blake3_with_share(
            elf_bytes,
            proof_options,
            format,
            statement,
            num_leaves,
            prepared_roots,
            true,
            None,
        )
    }

    /// [`Self::derive_blake3`] with the programs' cap check named (`cap_mux`):
    /// the pinned levels verifier's derivation. `measure` as the emitted
    /// program's measurement switch.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn derive_blake3_with_share(
        elf_bytes: &[u8],
        proof_options: &crate::ProofOptions,
        format: &BlockFormat,
        statement: BlockStatement<'_>,
        num_leaves: usize,
        prepared_roots: Option<&[(usize, Vec<Commitment>)]>,
        measure: bool,
        cap_mux: Option<super::merkle_cap::CapMux>,
    ) -> Result<Self, String> {
        Self::derive_blake3_with_share_from(
            elf_bytes.into(),
            proof_options,
            format,
            statement,
            num_leaves,
            prepared_roots.into(),
            measure,
            cap_mux,
        )
    }

    /// [`Self::derive_blake3_with_share`], its prepared roots from
    /// `prepared_roots` ([`PreparedRootsFrom`]).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn derive_blake3_with_share_from(
        program: crate::block_whir::BlockProgram<'_>,
        proof_options: &crate::ProofOptions,
        format: &BlockFormat,
        statement: BlockStatement<'_>,
        num_leaves: usize,
        prepared_roots: PreparedRootsFrom<'_>,
        measure: bool,
        cap_mux: Option<super::merkle_cap::CapMux>,
    ) -> Result<Self, String> {
        if format.zf.base != stark::proof::options::BaseFormat::B3_WHIR {
            return Err(format!(
                "a BLAKE3 plan is over the 7-round BLAKE3 base, not {:?}",
                format.zf.base
            ));
        }
        Self::derive_under(
            program,
            proof_options,
            format,
            statement,
            num_leaves,
            prepared_roots,
            measure,
            cap_mux,
        )
    }

    /// The derivation's body once the base and the wrap hash are settled.
    /// Its split by part is left for [`take_plan_split`] on this thread. Each
    /// group's chip rows are measured by emission ([`chip_loads_by_emission`])
    /// when `measure` asks. Otherwise,
    /// [`Self::chip_loads`] is empty: nothing else reads them, and the
    /// programs are emitted the same either way.
    #[allow(clippy::too_many_arguments)]
    fn derive_under(
        program: crate::block_whir::BlockProgram<'_>,
        proof_options: &crate::ProofOptions,
        format: &BlockFormat,
        statement: BlockStatement<'_>,
        num_leaves: usize,
        prepared_roots: PreparedRootsFrom<'_>,
        measure: bool,
        cap_mux: Option<super::merkle_cap::CapMux>,
    ) -> Result<Self, String> {
        let wrap_hash = super::edsl::WrapHash::Blake3;
        // The derivation's seconds by part, for the levels' stamps
        // ([`take_plan_split`]).
        let mut split = [0.0f64; 6];
        let mut t = std::time::Instant::now();
        let mut lap = |part: usize| {
            split[part] = t.elapsed().as_secs_f64();
            t = std::time::Instant::now();
        };
        for (table, &num_vars) in statement.table_num_vars.iter().enumerate() {
            check_round_form_height(format_args!("table {table}"), usize::from(num_vars))?;
        }
        let frame = block_frame_laps(statement, program, proof_options, format, None)
            .map_err(|e| format!("statement: {e:?}"))?;
        let closedr_edge_from = crate::closedr::within_verifier(|| {
            crate::closedr::edge_from(
                statement.groups,
                frame.shapes.len(),
                crate::closedr::edge_count(),
                frame.airs.local_bytes.len(),
            )
        })
        .map_err(|e| format!("closedr: {e}"))?;
        let commit_start = crate::closedr::within_verifier(crate::closedr::commit_start);
        lap(0);
        // Refused before anything else is derived: the leaves argue batched.
        let planning = batched_cap(&frame.config)?;
        let round_form = matches!(
            frame.config.format.rounds,
            multilinear::whir_chain::RoundForm::Whir(_)
        );
        if round_form {
            for (group, layout) in frame.stack_layouts.iter().enumerate() {
                check_round_form_height(format_args!("group {group}'s stack"), layout.n_stack())?;
            }
        }
        // Local lookups by the deriver's format: the static receiver check
        // (every receiver of a local bus reads fixed columns only), then every
        // table's digest from the deriver's own AIRs.
        let mut local = if format.local_lookups() {
            Some(plan_local(&frame, statement.groups)?)
        } else {
            None
        };
        lap(1);
        let elf_digest = frame.decoded.elf_digest();
        let tag = &frame.tag;
        let statement_bytes = block_statement_bytes(statement, tag, elf_digest, &frame.config);
        let statement_calls =
            block_statement_calls_with_digest(statement, tag, elf_digest, &frame.config)?;
        let groups: Vec<Vec<usize>> = statement
            .groups
            .iter()
            .map(|g| g.iter().map(|&t| t as usize).collect())
            .collect();

        // The prepared tables: their layouts and domains from their shapes,
        // their roots committed here (or the prover's own, see
        // [`Self::derive_with`]).
        if !format.prepared {
            return Err(
                "the block's recursion needs the prepared openings (BlockFormat::prepared)"
                    .to_string(),
            );
        }
        let prepared_tables = prepared_table_list(&frame.airs, &frame.page_configs, format)
            .map_err(|e| format!("prepared tables: {e:?}"))?;
        let config = &frame.config;
        let stacks = group_prepared(prepared_tables, statement.groups)
            .map_err(|e| format!("prepared stacks: {e:?}"))?;
        let (given, mut key) = match prepared_roots {
            PreparedRootsFrom::Commit => (None, KeyMode::Host),
            PreparedRootsFrom::Verifier(key) => (None, key),
            PreparedRootsFrom::Given(roots) => (Some(roots), KeyMode::Host),
        };
        if let Some(roots) = given
            && roots
                .iter()
                .map(|(g, _)| *g)
                .ne(stacks.iter().map(|s| s.group))
        {
            return Err("the supplied prepared roots are for other groups".to_string());
        }
        let mut prepared = Vec::with_capacity(stacks.len());
        let mut pending_roots = KeptRootEntries::default();
        let mut recent_roots = Vec::new();
        // A report only (`verify --time`): the stacks whose roots the process
        // kept ([`KeptRoots`]).
        let mut kept = 0usize;
        let mut from_key = 0usize;
        let decode_num_vars = frame.decoded.num_vars();
        for (index, stack) in stacks.into_iter().enumerate() {
            let group = stack.group;
            let start = groups[..group].iter().map(Vec::len).sum::<usize>();
            let shapes: Vec<_> = stack
                .tables
                .iter()
                .map(|(_, _, table)| table.shape(decode_num_vars))
                .collect();
            let tables: Vec<_> = stack
                .tables
                .iter()
                .zip(&shapes)
                .map(|(&(position, air, _), &(n, _))| (position - start, air, n))
                .collect();
            let vars: Vec<_> = shapes.iter().map(|&(_, v)| v).collect();
            let layout = stark::multilinear_table::global_layout(&shapes, config.format.stack)
                .map_err(|e| format!("prepared group {group}: {e:?}"))?;
            if round_form {
                check_round_form_height(
                    format_args!("prepared group {group}'s stack"),
                    layout.n_stack(),
                )?;
            }
            let domain = Domain::<GoldilocksField>::new(layout.n_stack() + config.log_blowup)
                .map_err(|e| format!("prepared group {group}: {e:?}"))?;
            let roots = match given {
                Some(roots) => roots[index].1.clone(),
                None => {
                    let (roots, pending) = commit_prepared(stack, &shapes, &frame, &mut key)
                        .map_err(|e| format!("prepared group {group}: {e:?}"))?;
                    match pending {
                        Some(PendingRoot::Hit(hit)) => {
                            kept += 1;
                            recent_roots.push(hit);
                        }
                        Some(PendingRoot::Fresh(entry)) => {
                            pending_roots.insert(&entry, KEPT_BYTES);
                        }
                        Some(PendingRoot::Key) => from_key += 1,
                        None => {}
                    }
                    roots
                }
            };
            let trees = multilinear::stacked_eval::round0_trees(layout.num_polys(), config).len();
            if roots.len() != trees {
                return Err(format!(
                    "prepared group {group}: {} roots for {} round-0 trees",
                    roots.len(),
                    trees
                ));
            }
            prepared.push(PlannedPrepared {
                group,
                tables,
                vars,
                roots,
                layout,
                domain,
            });
        }
        super::verify_stamps::census(|| {
            format!(
                "plan prepared stacks: {} ({kept} kept by the process, {from_key} from the verifier key)",
                prepared.len()
            )
        });
        lap(2);

        // Each group's cost in socket rows: its tables' legs, its opening, its
        // prepared ones.
        let refs = frame.airs.air_refs();
        let mut costs = Vec::with_capacity(groups.len());
        let mut cost_parts = Vec::with_capacity(groups.len());
        // Each group's shapes and, for a group that argues local lookups (any
        // of its tables has an interaction on a local bus: the host's
        // `group_is_local`, read off the AIRs), its class key; then each
        // distinct key's class split once. Each group's work is its own, so
        // it runs on the plan's threads (tests: on this thread, which holds a
        // test's faults); the splits are the same on any number of threads.
        let starts: Vec<usize> = groups
            .iter()
            .scan(0usize, |at, list| {
                let start = *at;
                *at += list.len();
                Some(start)
            })
            .collect();
        let build_group = |g: usize| -> Result<(Shapes<'_>, Option<ClassKey>), String> {
            let list = &groups[g];
            let owned = Shapes::build(&refs, &frame.shapes, list)?;
            let key = match &local {
                Some(local)
                    if list.iter().any(|&t| {
                        refs[t]
                            .bus_interactions()
                            .iter()
                            .any(|i| local.buses.contains(&i.bus_id))
                    }) =>
                {
                    Some(class_key(
                        list,
                        &refs,
                        &owned,
                        &local.digests[starts[g]..starts[g] + list.len()],
                    ))
                }
                _ => None,
            };
            Ok((owned, key))
        };
        let built: Vec<(Shapes<'_>, Option<ClassKey>)> =
            on_plan_threads(groups.len(), build_group)?;
        // Each distinct key, at the first group that has it.
        let mut firsts: Vec<usize> = Vec::new();
        let first_of: Vec<Option<usize>> = built
            .iter()
            .enumerate()
            .map(|(g, (_, key))| {
                key.as_ref().map(|key| {
                    match firsts
                        .iter()
                        .position(|&f| built[f].1.as_ref() == Some(key))
                    {
                        Some(k) => k,
                        None => {
                            firsts.push(g);
                            firsts.len() - 1
                        }
                    }
                })
            })
            .collect();
        let splits: Vec<std::sync::Arc<GroupClasses>> = match &local {
            Some(local) => on_plan_threads(firsts.len(), |k| {
                built[firsts[k]]
                    .0
                    .classes(&local.buses, planning)
                    .map(std::sync::Arc::new)
            })?,
            None => Vec::new(),
        };
        let mut group_classes: Vec<Option<std::sync::Arc<GroupClasses>>> =
            Vec::with_capacity(groups.len());
        for (g, list) in groups.iter().enumerate() {
            let owned = &built[g].0;
            let shapes = owned.table_shapes();
            let entry = SpongeEntry::fresh_for(wrap_hash);
            let local_group = first_of[g].and(local.as_ref());
            let classes = first_of[g].map(|k| splits[k].clone());
            group_classes.push(classes.clone());
            let (tables, local_perms): (usize, Option<usize>) = match local_group {
                None => (
                    super::whir_batch::batched_argue_cost(
                        &shapes,
                        &owned.argue_plan(planning),
                        planning.ladder(),
                        entry,
                    )
                    .perms(),
                    None,
                ),
                Some(local) => {
                    let classes = classes.as_ref().expect("a local group's classes");
                    let start = groups[..g].iter().map(Vec::len).sum::<usize>();
                    let layout = &frame.stack_layouts[g];
                    let own = local_transcript_perms(
                        multilinear::stacked_eval::round0_trees(layout.num_polys(), config).len(),
                        layout.num_polys(),
                        local.digests[start..start + list.len()].len(),
                        &classes.local.plan,
                        planning.ladder(),
                    );
                    (
                        super::whir_batch::batched_argue_cost_classed(
                            &shapes,
                            &owned.argue_plan(planning),
                            &classes.global.plan,
                            &classes.cost_pairs(),
                            planning.ladder(),
                            entry,
                        )
                        .perms(),
                        Some(own),
                    )
                }
            };
            let group_shapes: Vec<(usize, usize)> = list.iter().map(|&t| frame.shapes[t]).collect();
            let (_, group_of) = group_columns(&group_shapes);
            let layout = &frame.stack_layouts[g];
            let chain = ChainShape {
                query: format.leaf_query,
                ..ChainShape::for_hash(config, layout.n_stack(), wrap_hash)
            };
            // A local group's commit-time transcript is continued by its local
            // argue: its cost is the whole local transcript's.
            let opening = stacked_verify_cost_ood(layout, &group_of, &chain, entry, true).perms()
                + local_perms.unwrap_or_else(|| {
                    commit_ood_point_perms(
                        multilinear::stacked_eval::round0_trees(layout.num_polys(), config).len(),
                    )
                });
            let prepared_perms: usize = prepared
                .iter()
                .filter(|p| p.group == g)
                .map(|p| {
                    let group_of: Vec<usize> = p
                        .tables
                        .iter()
                        .enumerate()
                        .flat_map(|(k, &(_, _, n))| std::iter::repeat_n(k, n))
                        .collect();
                    let chain = ChainShape {
                        query: format.leaf_query,
                        ..ChainShape::for_hash(config, p.layout.n_stack(), wrap_hash)
                    };
                    stacked_verify_cost(&p.layout, &group_of, &chain, entry).perms()
                })
                .sum();
            costs.push(tables + opening + prepared_perms);
            cost_parts.push([tables, opening, prepared_perms]);
        }
        drop(refs);
        lap(3);
        if let Some(local) = &mut local {
            local.classes = group_classes;
        }
        let id = crate::statement::elf_digest(&statement_bytes);
        // The partition comes after the rows are measured, over a plan whose
        // partition the measuring never reads.
        let partition = partition_groups(&costs, 1);
        let mut plan = Self {
            frame,
            statement_calls,
            greedy_lean_tail: false,
            // Named here, before the measuring probes below emit any program,
            // so a verifier that names it reads no knob on its derivation.
            cap_mux,
            public_output: statement.public_output.to_vec(),
            groups,
            prepared,
            pending_roots,
            recent_roots,
            costs,
            cost_parts,
            loads: Vec::new(),
            front: ChipRows::default(),
            partition,
            commit_labels: None,
            leaf_query: format.leaf_query,
            id,
            local,
            closedr_edge_from,
            commit_start,
        };
        // Under local lookups, the static receiver check over every group, by
        // the routes the leaves check the fixed columns with.
        if let Some(local) = &plan.local {
            let refs = plan.frame.airs.air_refs();
            let first_page = first_page_index(&plan.frame.airs).map_err(|e| format!("{e:?}"))?;
            for (g, list) in plan.groups.iter().enumerate() {
                // The check reads local receivers alone: a table with none
                // passes it whatever its route, so only the tables with one
                // are routed.
                let receiving: Vec<usize> = list
                    .iter()
                    .copied()
                    .filter(|&t| {
                        refs[t]
                            .bus_interactions()
                            .iter()
                            .any(|i| !i.is_sender && local.buses.contains(&i.bus_id))
                    })
                    .collect();
                if receiving.is_empty() {
                    continue;
                }
                let owned = Shapes::build(&refs, &plan.frame.shapes, &receiving)?;
                let checked: Vec<usize> = receiving
                    .iter()
                    .map(|&t| route_of(&plan, refs[t], t, first_page).map(|r| r.columns_checked()))
                    .collect::<Result<_, _>>()?;
                owned
                    .check_local_receivers(&checked, &local.buses)
                    .map_err(|e| format!("group {g}: {e}"))?;
            }
        }
        lap(4);
        // Measure each group's emitted rows when the caller asks.
        if measure {
            #[cfg(test)]
            PLAN_PROBES_FOR_TEST.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            (plan.loads, plan.front) = chip_loads_by_emission(&plan)?;
        }
        lap(5);
        LAST_PLAN_SPLIT.with(|c| c.set(Some(split)));
        plan.partition = partition_groups(&plan.costs, num_leaves);
        Ok(plan)
    }

    pub fn partition(&self) -> &BlockPartition {
        &self.partition
    }

    /// Refresh hits and admit fresh roots after the verifier accepts the proof.
    pub(super) fn keep_verified_roots(&mut self) {
        let hits = std::mem::take(&mut self.recent_roots);
        let pending = std::mem::take(&mut self.pending_roots);
        with_kept_roots(|cache| {
            for entry in hits.into_iter().filter_map(|hit| hit.upgrade()) {
                cache.refresh(&entry);
            }
            for entry in pending.lru {
                cache.keep(&entry);
            }
        });
    }

    /// Each group's in-guest cost, in socket rows.
    pub fn costs(&self) -> &[usize] {
        &self.costs
    }

    /// Each group's cost by part, `[argue, opening, prepared opening]`, in the
    /// same unit as [`Self::costs`], which they sum to.
    pub fn cost_parts(&self) -> &[[usize; 3]] {
        &self.cost_parts
    }

    /// Each group's rows in every bounded chip, and the per-leaf front's —
    /// what the partition admitted each leaf by. Empty (no group, a zero
    /// front) under a plan derived without measuring
    /// ([`Self::derive_under`]'s `measure`).
    pub fn chip_loads(&self) -> (&[ChipRows], ChipRows) {
        (&self.loads, self.front)
    }

    /// The hash used to replay the base's transcript.
    pub const fn wrap_hash(&self) -> super::edsl::WrapHash {
        super::edsl::WrapHash::Blake3
    }

    /// A leaf's builder: the tree's wrap hash (and under BLAKE3 the plan's
    /// compression rows).
    fn leaf_builder(&self) -> LfmBuilder {
        let b = LfmBuilder::new()
            .with_wrap_hash(self.wrap_hash())
            .with_b3_lean(true);
        match self.cap_mux {
            Some(mode) => b.with_cap_mux(mode),
            None => b,
        }
    }

    /// The cap check the deriver named (`derive_full`'s or
    /// `derive_blake3_with_share`'s `cap_mux`), if any.
    pub(crate) fn cap_mux(&self) -> Option<super::merkle_cap::CapMux> {
        self.cap_mux
    }

    /// Group `g`'s two LogUp classes under local lookups, `None` for a group
    /// that argues no local lookup or a plan without them.
    fn local_classes(&self, g: usize) -> Option<&std::sync::Arc<GroupClasses>> {
        self.local
            .as_ref()
            .and_then(|local| local.classes.get(g))
            .and_then(Option::as_ref)
    }

    /// The chain shape of a stack of `n_stack` variables, at the base's tree
    /// arity and digest width.
    pub fn chain_shape(&self, n_stack: usize) -> ChainShape {
        ChainShape {
            query: self.leaf_query,
            ..ChainShape::for_hash(&self.frame.config, n_stack, self.wrap_hash())
        }
    }

    /// Group `g`'s stack: its polynomials and its variables.
    pub fn group_stack(&self, g: usize) -> (usize, usize) {
        let layout = &self.frame.stack_layouts[g];
        (layout.num_polys(), layout.n_stack())
    }

    /// Words a BLAKE3 commitment occupies in a leaf's arena and publishes.
    pub fn digest_words(&self) -> usize {
        super::proof_arena::words_per_root_for(self.wrap_hash())
    }

    pub fn carrier(&self) -> usize {
        CARRIER
    }

    pub fn num_groups(&self) -> usize {
        self.groups.len()
    }

    /// Each table's AIR name, in the statement's table order (the
    /// indices a group lists).
    pub(crate) fn table_names(&self) -> Vec<String> {
        self.frame
            .airs
            .air_refs()
            .iter()
            .map(|air| air.name().to_string())
            .collect()
    }

    /// The prepared tables, in the proof's table order.
    pub fn prepared(&self) -> &[PlannedPrepared] {
        &self.prepared
    }

    /// The block's identity: a digest of the statement run.
    /// The block's (or range's) output, as its statement holds it.
    pub(crate) fn public_output(&self) -> &[u8] {
        &self.public_output
    }

    pub fn id(&self) -> &[u8; 32] {
        &self.id
    }

    /// What a leaf and a non-top node publish.
    pub fn child_layout(&self) -> BlockLayout {
        BlockLayout::child(self.digest_words(), out_halves(&self.public_output).len())
    }

    /// What the top node publishes.
    pub fn top_layout(&self) -> BlockLayout {
        BlockLayout::top(self.digest_words(), out_halves(&self.public_output).len())
    }

    /// ★ The whole block verified by ONE program (the recursion's level 1): the
    /// leaf walk over every group, as the carrier, with the bus closed
    /// in-program — the sum of every table's share, less the COMMIT-bus
    /// target, asserted zero, as the top node asserts its children's — and the
    /// top's layout published ([`Self::top_layout`]), so [`top_claims`] reads
    /// its words. Its arena is [`block_leaf_arena`]'s for leaf 0. Refused
    /// unless the plan is one leaf over every group.
    pub fn closed_block_program(&self) -> Result<LfmProgram, String> {
        self.closed_block_program_staged(Clock::default())
    }

    pub(crate) fn closed_block_program_staged(&self, clock: Clock) -> Result<LfmProgram, String> {
        let (program, _) = self.closed_block_program_for_leaf(clock, false, true)?;
        clock.mark("leaf-validate-done");
        Ok(program)
    }

    pub(super) fn closed_block_program_for_leaf(
        &self,
        clock: Clock,
        marked: bool,
        validate: bool,
    ) -> Result<(LfmProgram, Vec<u32>), String> {
        if self.partition.num_leaves() != 1 {
            return Err(format!(
                "a closed block program covers every group in one leaf; the plan has {} leaves",
                self.partition.num_leaves()
            ));
        }
        let mut b = self.leaf_builder();
        let mut marks = LeafMarks::default();
        emit_leaf_over(
            &mut b,
            self,
            self.partition.leaf(0),
            true,
            true,
            LeafChecks::ALL,
            marked.then_some(&mut marks),
        )?;
        let program =
            finish_leaf_program(b, clock, validate)?.with_greedy_lean_tail(self.greedy_lean_tail);
        Ok((program, marks.arena_ends))
    }

    /// PoC closed ranges: the EDGE groups, the trailing groups under the
    /// shared EDGE label (`closedr::edge_from`); empty for a block.
    pub(crate) fn edge_groups(&self) -> std::ops::Range<usize> {
        self.closedr_edge_from.map_or(0..0, |first| {
            first.min(self.num_groups())..self.num_groups()
        })
    }

    /// The EDGE words a closed range's leaf publishes after the top's
    /// ([`Self::closed_range_program`]): per EDGE group, its round-0 roots
    /// ([`Self::digest_words`] each), its commit-time point's first
    /// coordinate, its commit-time answers.
    pub(crate) fn edge_word_count(&self) -> usize {
        self.edge_words().len()
    }

    /// The kind of each EDGE word, in publish order.
    pub(crate) fn edge_words(&self) -> Vec<EdgeWord> {
        let mut words = Vec::new();
        for g in self.edge_groups() {
            let layout = &self.frame.stack_layouts[g];
            let roots = self.digest_words() * self.trees(layout).len();
            words.extend(std::iter::repeat_n(EdgeWord::Root, roots));
            words.push(EdgeWord::Point);
            words.extend(std::iter::repeat_n(EdgeWord::Answer, layout.num_polys()));
        }
        words
    }

    /// The EDGE words a closed range's leaf publishes after its tail, from
    /// its front's cells ([`Self::closed_range_program`]).
    #[cfg_attr(not(test), allow(unused_variables))]
    fn emit_edge_tail(&self, b: &mut LfmBuilder, front: &LeafFront, checks: LeafChecks) {
        let config = &self.frame.config;
        let dw = self.digest_words();
        // Test only: the EDGE word (by position) a weakened leaf lies on.
        #[cfg(test)]
        let lies = |at: usize| checks.edge_lie == Some(at);
        #[cfg(not(test))]
        let lies = |_: usize| false;
        let mut at = 0usize;
        for g in self.edge_groups() {
            let layout = &self.frame.stack_layouts[g];
            let root_at = self.root_start(g);
            let roots =
                &front.front.carried[dw * root_at..dw * (root_at + self.trees(layout).len())];
            let point = emit_commit_ood_point(
                b,
                &stark::multilinear_block::commit_ood_prefix(self.commit_label(g), layout, config),
                roots,
                layout.n_stack(),
                layout.n_stack() + config.log_blowup,
            );
            for (k, &cell) in roots.iter().enumerate() {
                let cell = if lies(at + k) {
                    b.digest_const([FE::one(); 4]).as_cell()
                } else {
                    cell
                };
                b.public(cell);
            }
            at += roots.len();
            let mut point = point[0];
            if lies(at) {
                let one = b.ext_const(&FEE::one());
                point = b.eadd(point, one);
            }
            b.public(point.as_cell());
            at += 1;
            let answer_at = self.answer_start(g);
            let answers = &front.front.answers[answer_at..answer_at + layout.num_polys()];
            for (k, &answer) in answers.iter().enumerate() {
                let mut answer = answer;
                if lies(at + k) {
                    let one = b.ext_const(&FEE::one());
                    answer = b.eadd(answer, one);
                }
                b.public(answer.as_cell());
            }
            at += answers.len();
        }
    }

    /// ★ PoC closed ranges: a range's leaf, the join's child. The closed
    /// block program (every group, the range's bus closed, the top's words
    /// published), then its EDGE words ([`Self::edge_word_count`]): per EDGE
    /// group the front's root cells, the commit-time point the leaf opened
    /// that group at (drawn again from the same prefix and root cells: the
    /// same value) and the front's answer cells. The leaf opened each EDGE
    /// group against exactly these cells, so the join, asserting two ranges'
    /// EDGE words equal, holds both to one codeword per EDGE stack. `checks`
    /// other than [`LeafChecks::ALL`]: a test's weakened leaf. Refused
    /// unless the plan is one leaf over every group with EDGE groups.
    pub(crate) fn closed_range_program(
        &self,
        clock: Clock,
        validate: bool,
    ) -> Result<(LfmProgram, Vec<u32>), String> {
        self.closed_range_program_checked(clock, LeafChecks::ALL, validate)
    }

    /// [`Self::closed_range_program`] under a test's weakened `checks`.
    #[cfg(test)]
    pub(crate) fn closed_range_program_with(
        &self,
        clock: Clock,
        checks: LeafChecks,
    ) -> Result<(LfmProgram, Vec<u32>), String> {
        self.closed_range_program_checked(clock, checks, false)
    }

    fn closed_range_program_checked(
        &self,
        clock: Clock,
        checks: LeafChecks,
        validate: bool,
    ) -> Result<(LfmProgram, Vec<u32>), String> {
        if self.partition.num_leaves() != 1 {
            return Err(format!(
                "a closed range's leaf covers every group; the plan has {} leaves",
                self.partition.num_leaves()
            ));
        }
        if self.edge_groups().is_empty() {
            return Err("a closed range's leaf needs EDGE groups".to_string());
        }
        let mut b = self.leaf_builder();
        let mut marks = LeafMarks::default();
        let front = emit_leaf_body(
            &mut b,
            self,
            self.partition.leaf(0),
            true,
            true,
            checks,
            Some(&mut marks),
        )?;
        self.emit_edge_tail(&mut b, &front, checks);
        let program =
            finish_leaf_program(b, clock, validate)?.with_greedy_lean_tail(self.greedy_lean_tail);
        Ok((program, marks.arena_ends))
    }

    /// ★ [`Self::closed_block_program`]'s instructions emitted on `b` (a
    /// builder of [`Self::closed_block_builder`]) part by part, the same
    /// stream: `part` is called on the builder after the front, after each
    /// group (with the cells its bus fractions sit in, the only cells of the
    /// group a later part reads besides its constants), and after the tail.
    /// The builder is not finished. Refused unless the plan is one leaf over
    /// every group.
    #[cfg(test)]
    pub(crate) fn emit_closed_block_parts(
        &self,
        b: &mut LfmBuilder,
        part: impl FnMut(&mut LfmBuilder, ClosedPart<'_>) -> Result<(), String>,
    ) -> Result<(), String> {
        self.emit_parts(PartsOf::Closed, b, part)
    }

    /// [`Self::emit_closed_block_parts`] for the program `of` names: the
    /// closed block program, or range leaf `k`'s
    /// ([`Self::leaf_program`], the same stream).
    #[cfg(test)]
    pub(crate) fn emit_parts(
        &self,
        of: PartsOf,
        b: &mut LfmBuilder,
        mut part: impl FnMut(&mut LfmBuilder, ClosedPart<'_>) -> Result<(), String>,
    ) -> Result<(), String> {
        let (groups, carrier, closed) = self.parts_of(of)?;
        let mut at = 0u32;
        let front = emit_leaf_front(b, self, &mut at)?;
        part(b, ClosedPart::Front)?;
        let mut outputs: Vec<(Ext, Ext)> = Vec::new();
        for &g in groups {
            let group = emit_leaf_group(b, self, &front, g, LeafChecks::ALL, &mut at)?;
            part(b, ClosedPart::Group { outputs: &group })?;
            outputs.extend(group);
        }
        emit_leaf_tail(
            b,
            self,
            &front,
            &outputs,
            carrier,
            closed,
            LeafChecks::ALL,
            at,
            None,
        );
        part(b, ClosedPart::Tail)
    }

    /// The program `of`'s front alone, sealed: the piece the one builder of
    /// [`Self::emit_parts`] seals first, and the arena words it hints.
    pub(crate) fn emit_front_alone(
        &self,
        of: PartsOf,
    ) -> Result<(super::pieces::SealedPiece, u32), String> {
        self.parts_of(of)?;
        let mut b = self.leaf_builder();
        let mut at = 0u32;
        emit_leaf_front(&mut b, self, &mut at)?;
        Ok((b.seal(), at))
    }

    /// ★ One later part of the program `of` (a group, or the tail over the
    /// groups' bus fractions) emitted on a builder of its own, as
    /// [`Self::emit_parts`] emits it on its one builder: the front made and
    /// set aside, the builder moved to the part's first address `first`, its
    /// cap tables before `cap_tables` and the constants each earlier part
    /// made `consts` ([`super::pieces::const_seats`],
    /// [`super::builder::LfmBuilder::resume_at`]), its hints from `at`. The
    /// emitters carry nothing from one part to the next but those (the count
    /// pass's own rule, [`Self::count_parts`]). With `folder`, the part is
    /// folded as it is emitted ([`super::builder::LfmBuilder::fold_from_here`])
    /// and its sealed piece holds no instruction. The builder's own opening
    /// part must be `reference`, the one the join checks
    /// ([`Self::emit_front_alone`]): the same addresses, instructions and
    /// reads. Returns the sealed part, the folder, a group's bus fractions,
    /// and the addresses and arena lengths at its end.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_part_alone(
        &self,
        of: PartsOf,
        part: PartAlone<'_>,
        reference: &super::pieces::SealedPiece,
        first: u64,
        cap_tables: u64,
        consts: &[([u64; 4], u64)],
        mut at: u32,
        folder: Option<super::builder::BuilderFolder>,
    ) -> Result<PartAloneOut, String> {
        let (_, carrier, closed) = self.parts_of(of)?;
        let mut b = self.leaf_builder();
        let mut front_at = 0u32;
        let front = emit_leaf_front(&mut b, self, &mut front_at)?;
        let copy = b.seal();
        if (copy.first_addr, copy.end_addr) != (reference.first_addr, reference.end_addr)
            || copy.instrs != reference.instrs
            || copy.reads != reference.reads
            || copy.outside != reference.outside
        {
            return Err(
                "not admissible (level 1 in pieces): a part's opening part is not the one the \
                 join checks"
                    .into(),
            );
        }
        drop(copy);
        b.resume_at(first, cap_tables, consts)?;
        let folding = folder.is_some();
        if let Some(folder) = folder {
            b.fold_from_here(folder)?;
        }
        let outputs = match part {
            PartAlone::Group(g) => {
                emit_leaf_group(&mut b, self, &front, g, LeafChecks::ALL, &mut at)?
            }
            PartAlone::Tail(outputs) => {
                emit_leaf_tail(
                    &mut b,
                    self,
                    &front,
                    outputs,
                    carrier,
                    closed,
                    LeafChecks::ALL,
                    at,
                    None,
                );
                Vec::new()
            }
        };
        let (folder, piece) = if folding {
            let (folder, piece) = b.finish_folding().ok_or("the part's folder")?;
            (Some(folder), piece)
        } else {
            (None, b.seal())
        };
        Ok(PartAloneOut {
            piece,
            folder,
            outputs,
            num_addrs: b.next_addr(),
            arena_lens: b.arena_schema().lens.clone(),
        })
    }

    /// The groups of the program `of` names, in emission order, and its
    /// tail's flags: whether it carries the COMMIT-bus target and whether it
    /// closes the bus. The closed block program is one leaf over every group,
    /// the carrier, closed; range leaf `k` is the plan's leaf `k`, the
    /// carrier when it is [`CARRIER`], open.
    pub(crate) fn parts_of(&self, of: PartsOf) -> Result<(&[usize], bool, bool), String> {
        let leaves = self.partition.num_leaves();
        match of {
            PartsOf::Closed if leaves == 1 => Ok((self.partition.leaf(0), true, true)),
            PartsOf::Closed => Err(format!(
                "a closed block program covers every group in one leaf; the plan has {leaves} \
                 leaves"
            )),
            PartsOf::Leaf(k) if k < leaves => Ok((self.partition.leaf(k), k == CARRIER, false)),
            PartsOf::Leaf(k) => Err(format!("no leaf {k} of {leaves}")),
        }
    }

    /// ★ The count pass: each part of [`Self::closed_block_program`] counted
    /// by emitting it alone after the front, on a builder of its own (the
    /// front, then group `g`; the front, then the tail over stand-in bus
    /// fractions), on up to `workers` threads (one: on this thread). What
    /// each part allocates, its rows, the constants it uses, its arena words
    /// and its reads of the front's cells ([`super::pieces::PartCount`]).
    /// The emitters carry nothing from one group to the next but the
    /// builder's addresses, its constants and its arena position, so a
    /// part's count alone is its count in the whole program once the
    /// constants an earlier part made are taken out
    /// ([`super::pieces::plan_pieces`]); each piece is held to it as it is
    /// folded.
    #[cfg(test)]
    pub(crate) fn count_closed_block_parts(
        &self,
        workers: usize,
    ) -> Result<super::pieces::ClosedCounts, String> {
        self.count_parts(PartsOf::Closed, workers)
    }

    /// [`Self::count_closed_block_parts`] for the program `of` names.
    pub(crate) fn count_parts(
        &self,
        of: PartsOf,
        workers: usize,
    ) -> Result<super::pieces::ClosedCounts, String> {
        self.count_parts_chunked(of, workers, Some(COUNT_CHUNK))
    }

    /// [`Self::count_closed_block_parts`] with each group and the tail
    /// counted as they are emitted, a chunk of `chunk` instructions at a
    /// time ([`super::pieces::ChunkCounter`]), or held whole and counted at
    /// the end (`None`): the same counts either way. The verifier always
    /// passes a chunk; the held count is kept as the tests' oracle.
    #[cfg(test)]
    pub(crate) fn count_closed_block_parts_chunked(
        &self,
        workers: usize,
        chunk: Option<usize>,
    ) -> Result<super::pieces::ClosedCounts, String> {
        self.count_parts_chunked(PartsOf::Closed, workers, chunk)
    }

    /// [`Self::count_closed_block_parts_chunked`] for the program `of`
    /// names.
    pub(crate) fn count_parts_chunked(
        &self,
        of: PartsOf,
        workers: usize,
        chunk: Option<usize>,
    ) -> Result<super::pieces::ClosedCounts, String> {
        use super::pieces::{ClosedCounts, GroupCount, PartCount, PartStats};
        // Each group's report is timed only while the caller's recorder is
        // armed (`verify --time`) or a test asks.
        let report = cfg!(test) || super::verify_stamps::armed();
        let (groups, carrier, closed) = self.parts_of(of)?;
        // The front alone: its own reads of its cells, and its selects.
        let front_only = || -> Result<(LfmBuilder, LeafFront, u32), String> {
            let mut b = self.leaf_builder();
            let mut at = 0u32;
            let front = emit_leaf_front(&mut b, self, &mut at)?;
            Ok((b, front, at))
        };
        let (b, _, front_at) = front_only()?;
        let front_end = b.next_addr();
        let front_instrs = b.instrs();
        let front = PartCount {
            instrs: front_instrs.len(),
            allocs: front_end,
            rows: {
                let mut rows = [0usize; super::compiler::NUM_CHIPS];
                for instr in front_instrs {
                    let (c, n) = super::compiler::chip_rows_of(instr);
                    rows[c] += n;
                }
                rows
            },
            arena_words: front_at,
            cap_tables: b
                .instrs()
                .iter()
                .filter(|i| matches!(i, super::instr::Instr::CapTable(_)))
                .count() as u64,
            front_reads: b.read_counts().to_vec(),
            selects: b
                .instrs()
                .iter()
                .filter_map(|i| match i {
                    super::instr::Instr::Select { out_l, out_r, .. } => Some((out_l.0, out_r.0)),
                    _ => None,
                })
                .collect(),
            ..PartCount::default()
        };
        drop(b);
        let count_group = |g: usize| -> Result<GroupCount, String> {
            let t = report.then(std::time::Instant::now);
            let (mut b, front, mut at) = front_only()?;
            let (count, held) = match chunk {
                Some(every) => {
                    // The front sealed and dropped (counted apart), then the
                    // group counted a chunk at a time.
                    b.count_from_here(every, front_end);
                    let outputs =
                        emit_leaf_group(&mut b, self, &front, g, LeafChecks::ALL, &mut at)?;
                    let counter = b.finish_counting().ok_or("the count pass's counter")?;
                    counter.finish(at - front_at, outputs.len())
                }
                None => {
                    let from = b.instrs().len();
                    let before = b.read_counts().to_vec();
                    let outputs =
                        emit_leaf_group(&mut b, self, &front, g, LeafChecks::ALL, &mut at)?;
                    let count =
                        held_part_count(&b, from, front_end, &before, at - front_at, outputs.len());
                    (count, b.instrs().len())
                }
            };
            let stats = PartStats {
                secs: t.map_or(0.0, |t| t.elapsed().as_secs_f64()),
                instrs: held,
                addrs: b.next_addr(),
            };
            Ok((count, stats))
        };
        let counted: Vec<Result<GroupCount, String>> = if workers <= 1 {
            groups.iter().map(|&g| count_group(g)).collect()
        } else {
            // Schedule by the plan's estimated cost, keeping each group's original index.
            let mut order: Vec<usize> = (0..groups.len()).collect();
            order.sort_by_key(|&k| std::cmp::Reverse(self.costs[groups[k]]));
            let next = std::sync::atomic::AtomicUsize::new(0);
            let mut out: Vec<(usize, Result<GroupCount, String>)> = std::thread::scope(|scope| {
                let handles: Vec<_> = (0..workers.min(groups.len()).max(1))
                    .map(|_| {
                        scope.spawn(|| {
                            let mut out = Vec::new();
                            loop {
                                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                let Some(&k) = order.get(i) else {
                                    return out;
                                };
                                out.push((k, count_group(groups[k])));
                            }
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .flat_map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                    .collect()
            });
            out.sort_by_key(|(k, _)| *k);
            if out.len() != groups.len() {
                return Err(format!(
                    "the count pass counted {} of {} groups",
                    out.len(),
                    groups.len()
                ));
            }
            out.into_iter().map(|(_, c)| c).collect()
        };
        let (groups, stats): (Vec<PartCount>, Vec<PartStats>) = counted
            .into_iter()
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .unzip();
        // The tail over stand-in fractions, after every group's words.
        let (mut b, leaf_front, _) = front_only()?;
        let outputs: usize = groups.iter().map(|g| g.outputs).sum();
        let scratch = b.declare_arena(0);
        let stand_ins: Vec<(Ext, Ext)> = (0..outputs as u32)
            .map(|k| {
                (
                    b.hint_word(scratch, 2 * k).as_ext(),
                    b.hint_word(scratch, 2 * k + 1).as_ext(),
                )
            })
            .collect();
        let at = groups
            .iter()
            .try_fold(front_at, |at, g| at.checked_add(g.arena_words))
            .ok_or("the arena's words overflow")?;
        let tail = match chunk {
            Some(every) => {
                b.count_from_here(every, front_end);
                emit_leaf_tail(
                    &mut b,
                    self,
                    &leaf_front,
                    &stand_ins,
                    carrier,
                    closed,
                    LeafChecks::ALL,
                    at,
                    None,
                );
                let counter = b.finish_counting().ok_or("the count pass's counter")?;
                counter.finish(0, 0)
            }
            None => {
                let (from, from_addr) = (b.instrs().len(), b.next_addr());
                let before = b.read_counts()[..front_end as usize].to_vec();
                emit_leaf_tail(
                    &mut b,
                    self,
                    &leaf_front,
                    &stand_ins,
                    carrier,
                    closed,
                    LeafChecks::ALL,
                    at,
                    None,
                );
                let mut tail = held_part_count(&b, from, from_addr, &before, 0, 0);
                tail.front_reads.truncate(front_end as usize);
                (tail, b.instrs().len())
            }
        };
        let (tail, tail_held) = tail;
        Ok(ClosedCounts {
            front,
            groups,
            tail,
            stats,
            tail_held,
        })
    }

    /// The builder [`Self::closed_block_program`] emits on.
    pub(crate) fn closed_block_builder(&self) -> LfmBuilder {
        self.leaf_builder()
    }

    /// [`Self::closed_block_program`] with where its arena's parts end: the
    /// front, then each group's words in group order ([`block_leaf_arena`]'s
    /// layout for leaf 0), so a caller can land them as phase B finishes the
    /// groups. The last mark is the arena's length.
    pub fn closed_block_program_marked(&self) -> Result<(LfmProgram, Vec<u32>), String> {
        let (program, marks, _) = self.closed_block_program_marked_timed(false)?;
        super::validator::validate(&program).map_err(|e| format!("not admissible: {e:?}"))?;
        Ok((program, marks))
    }

    /// [`Self::closed_block_program_marked`] NOT yet checked by the admission
    /// validator, compiled in parallel when `parallel`
    /// ([`super::compiler::compile_parallel`], the same program row for row),
    /// with the seconds of its walk and its compile: for a prover that
    /// validates the program itself, before or beside its execution, and
    /// refuses before it proves (`levels::program_fast`). A verifier derives
    /// it compiled and validated as before ([`Self::closed_block_program`]).
    pub fn closed_block_program_marked_timed(
        &self,
        parallel: bool,
    ) -> Result<TimedProgram, String> {
        self.closed_program_marked_timed(parallel, false)
    }

    /// PoC closed ranges: [`Self::closed_block_program_marked_timed`] of a
    /// range's leaf: its EDGE words published after the tail
    /// ([`Self::closed_range_program`]'s program, the levels driver's level 1).
    pub(crate) fn closed_range_program_marked_timed(
        &self,
        parallel: bool,
    ) -> Result<TimedProgram, String> {
        if self.edge_groups().is_empty() {
            return Err("a closed range's leaf needs EDGE groups".to_string());
        }
        self.closed_program_marked_timed(parallel, true)
    }

    fn closed_program_marked_timed(
        &self,
        parallel: bool,
        edge: bool,
    ) -> Result<TimedProgram, String> {
        let t = std::time::Instant::now();
        if self.partition.num_leaves() != 1 {
            return Err(format!(
                "a closed block program covers every group in one leaf; the plan has {} leaves",
                self.partition.num_leaves()
            ));
        }
        let mut b = self.leaf_builder();
        let mut marks = LeafMarks::default();
        let front = emit_leaf_body(
            &mut b,
            self,
            self.partition.leaf(0),
            true,
            true,
            LeafChecks::ALL,
            Some(&mut marks),
        )?;
        if edge {
            self.emit_edge_tail(&mut b, &front, LeafChecks::ALL);
        }
        let source = b.finish();
        let walk = t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        let program = if parallel {
            super::compiler::compile_parallel(source)
        } else {
            compile(source)
        };
        let program = program.with_greedy_lean_tail(self.greedy_lean_tail);
        let compiled = t.elapsed().as_secs_f64();
        if marks.arena_ends.len() != self.partition.leaf(0).len() + 1
            || marks.arena_ends.last().copied() != program.arena_schema.lens.first().copied()
        {
            return Err(format!(
                "the closed program's arena marks {:?} are not its front, its groups and its \
                 length {:?}",
                marks.arena_ends, program.arena_schema.lens
            ));
        }
        Ok((program, marks.arena_ends, (walk, compiled)))
    }

    /// [`Self::closed_block_program`] under `checks`, with its bus assert
    /// kept or not (`closed = false` publishes the sum instead): a test's
    /// mutation, to show the assert is what refuses a block whose bus does not
    /// close.
    #[cfg(test)]
    pub(crate) fn closed_block_program_with(
        &self,
        checks: LeafChecks,
        closed: bool,
    ) -> Result<LfmProgram, String> {
        let mut b = self.leaf_builder();
        emit_leaf_over(
            &mut b,
            self,
            self.partition.leaf(0),
            true,
            closed,
            checks,
            None,
        )?;
        finish(b)
    }

    /// Test only, a measurement's program: level 1 over the FIRST `k` groups
    /// of a one-leaf plan. The leaf walk over groups `0..k`, the COMMIT-bus
    /// target left out, the bus left open: it publishes the groups' sum of
    /// `p/q` as a non-carrier leaf does instead of asserting a closure it
    /// cannot see. No verifier derives it; it sizes level 1's prove at a
    /// chosen number of base groups. Returns its arena's marks as
    /// [`Self::closed_block_program_marked`] does; its arena is
    /// [`first_groups_arena`]'s.
    #[cfg(test)]
    pub(crate) fn first_groups_program_marked(
        &self,
        k: usize,
    ) -> Result<(LfmProgram, Vec<u32>), String> {
        let groups = self.first_groups(k)?;
        let mut b = self.leaf_builder();
        let mut marks = LeafMarks::default();
        emit_leaf_over(
            &mut b,
            self,
            groups,
            false,
            false,
            LeafChecks::ALL,
            Some(&mut marks),
        )?;
        let program = finish(b)?;
        if marks.arena_ends.len() != k + 1
            || marks.arena_ends.last().copied() != program.arena_schema.lens.first().copied()
        {
            return Err(format!(
                "the first {k} groups' program: its arena's marks {:?} are not its front, its \
                 groups and its length {:?}",
                marks.arena_ends, program.arena_schema.lens
            ));
        }
        Ok((program, marks.arena_ends))
    }

    /// The first `k` groups of a one-leaf plan, in its order; refused for
    /// `k = 0`, more groups than the plan has, or a plan of several leaves.
    #[cfg(test)]
    fn first_groups(&self, k: usize) -> Result<&[usize], String> {
        if self.partition.num_leaves() != 1 {
            return Err(format!(
                "the first groups of a one-leaf plan; the plan has {} leaves",
                self.partition.num_leaves()
            ));
        }
        let all = self.partition.leaf(0);
        if k == 0 || k > all.len() {
            return Err(format!(
                "the first {k} groups of a plan of {} groups",
                all.len()
            ));
        }
        Ok(&all[..k])
    }

    /// Leaf `k`, emitted and validated.
    pub fn leaf_program(&self, k: usize) -> Result<LfmProgram, String> {
        self.leaf_program_marked(k).map(|(program, _)| program)
    }

    /// [`Self::leaf_program`], with where its arena's parts end: the front
    /// (the roots and their commit-time answers), then each of its groups'
    /// words, in the leaf's group order — [`block_leaf_arena`]'s layout, so a
    /// streamed leaf can land each group's words as its own piece. The last end
    /// is the arena's length.
    pub fn leaf_program_marked(&self, k: usize) -> Result<(LfmProgram, Vec<u32>), String> {
        self.leaf_program_marked_staged(k, Clock::default())
    }

    pub(crate) fn leaf_program_marked_staged(
        &self,
        k: usize,
        clock: Clock,
    ) -> Result<(LfmProgram, Vec<u32>), String> {
        let result = self.leaf_program_for_prover(k, clock, true)?;
        clock.mark("leaf-validate-done");
        Ok(result)
    }

    pub(super) fn leaf_program_for_prover(
        &self,
        k: usize,
        clock: Clock,
        validate: bool,
    ) -> Result<(LfmProgram, Vec<u32>), String> {
        if k >= self.partition.num_leaves() {
            return Err(format!("no leaf {k}"));
        }
        let mut b = self.leaf_builder();
        let mut marks = LeafMarks::default();
        emit_leaf_over(
            &mut b,
            self,
            self.partition.leaf(k),
            k == CARRIER,
            false,
            LeafChecks::ALL,
            Some(&mut marks),
        )?;
        let program =
            finish_leaf_program(b, clock, validate)?.with_greedy_lean_tail(self.greedy_lean_tail);
        if marks.arena_ends.len() != self.partition.leaf(k).len() + 1
            || marks.arena_ends.last().copied() != program.arena_schema.lens.first().copied()
        {
            return Err(format!(
                "leaf {k}: its arena's marks {:?} are not its front, its groups and its length {:?}",
                marks.arena_ends, program.arena_schema.lens
            ));
        }
        Ok((program, marks.arena_ends))
    }

    /// The range assignment is a statement input to the cluster levels: the
    /// map's leaves, and each group's commit-time label from the map and the
    /// group's place ([`range_labels`]).
    pub(crate) fn with_cluster_leaf_map(
        mut self,
        map: &super::cluster_levels::LeafMap,
    ) -> Result<Self, String> {
        self.partition = map.partition(self.groups.len())?;
        self.commit_labels = Some(range_labels(Some(map), self.groups.len())?);
        Ok(self)
    }

    /// Group `g`'s label in its commit-time transcript
    /// (`multilinear_block::group_label`): under a range map its leaf and its
    /// index among that leaf's groups, otherwise its index. The leaves absorb
    /// it as a program constant.
    pub(crate) fn commit_label(&self, g: usize) -> usize {
        let label = self.commit_labels.as_ref().map_or(g, |labels| labels[g]);
        stark::multilinear_block::ood_label(label, self.closedr_edge_from)
    }

    /// Test only: the plan with each group's label replaced, for the
    /// programs of a prover that committed under other labels.
    #[cfg(all(test, feature = "test-security"))]
    pub(crate) fn with_commit_labels(mut self, labels: Vec<usize>) -> Self {
        assert_eq!(labels.len(), self.groups.len());
        self.commit_labels = Some(labels);
        self
    }

    /// Replace the range partition for a verifier refusal test.
    #[cfg(all(test, feature = "test-security"))]
    pub(crate) fn with_partition(mut self, partition: BlockPartition) -> Self {
        assert_eq!(partition.num_units(), self.groups.len());
        self.partition = partition;
        self
    }

    /// Where group `g`'s first table sits in the proof's table order.
    fn group_start(&self, g: usize) -> usize {
        self.groups[..g].iter().map(Vec::len).sum()
    }

    /// Where group `g`'s first root sits among the proof's roots: one a
    /// round-0 tree of every group before it.
    pub(super) fn root_start(&self, g: usize) -> usize {
        self.frame.stack_layouts[..g]
            .iter()
            .map(|layout| self.trees(layout).len())
            .sum()
    }

    /// Where group `g`'s first commit-time answer sits: one a stacked
    /// polynomial of every group before it.
    fn answer_start(&self, g: usize) -> usize {
        self.frame.stack_layouts[..g]
            .iter()
            .map(StackedLayout::num_polys)
            .sum()
    }

    /// A stack's round-0 trees under the block's config, each a range of its
    /// polynomials (`stacked_eval::round0_trees`).
    fn trees(&self, layout: &StackedLayout) -> Vec<std::ops::Range<usize>> {
        multilinear::stacked_eval::round0_trees(layout.num_polys(), &self.frame.config)
    }
}

/// ★ Each of a block's `groups` groups' commit-time label
/// (`multilinear_block::group_label`), derived from its range map alone:
/// group `g` of leaf `map[g]` is that leaf's `k`-th group, `k` the count of
/// groups before `g` in the same leaf. The map is the statement's input the
/// leaf and join statements are bound to (`cluster_levels::cluster_bounds`);
/// nothing else a prover sends enters a label. Only a decoded map is read
/// ([`super::cluster_levels::LeafMap::decode`]: each leaf's groups one run),
/// so every (leaf, k) pair is one group's and no two groups of a block share
/// a label; a range with no group has no leaf in the map and no label. One
/// leaf has no map: each group's label is its index.
pub(crate) fn range_labels(
    map: Option<&super::cluster_levels::LeafMap>,
    groups: usize,
) -> Result<Vec<usize>, String> {
    let Some(map) = map else {
        return Ok((0..groups).collect());
    };
    let bytes = map.as_bytes();
    if bytes.len() != groups {
        return Err("leaf map length disagrees with the statement".into());
    }
    let mut counts = [0usize; 256];
    bytes
        .iter()
        .map(|&leaf| {
            let local = &mut counts[usize::from(leaf)];
            let label = stark::multilinear_block::group_label(usize::from(leaf), *local);
            *local += 1;
            label.ok_or_else(|| "a range group's label overflows".to_string())
        })
        .collect()
}

/// The round-0 trees a run of polynomials (`run`) is committed under, as a
/// range of the stack's `trees` (`stacked_eval::round0_trees`): one a
/// polynomial, or a joint run's one.
pub(crate) fn run_trees(
    trees: &[std::ops::Range<usize>],
    run: &std::ops::Range<usize>,
) -> std::ops::Range<usize> {
    let first = trees
        .iter()
        .position(|tree| tree.start == run.start)
        .expect("a run starts a round-0 tree");
    let last = trees
        .iter()
        .position(|tree| tree.end == run.end)
        .expect("a run ends a round-0 tree");
    first..last + 1
}

/// The public output as the statement's 32-bit halves, little-endian, the last
/// one zero-padded.
pub fn out_halves(bytes: &[u8]) -> Vec<FE> {
    super::keccak_host::pack_stream(bytes)
}

/// The two published words of the block's id: its eight little-endian `u32`
/// halves, four to a word.
pub fn id_words(id: &[u8; 32]) -> [LfmWord; 2] {
    let halves = super::keccak_host::pack_stream(id);
    [
        [halves[0], halves[1], halves[2], halves[3]],
        [halves[4], halves[5], halves[6], halves[7]],
    ]
}

fn finish(b: LfmBuilder) -> Result<LfmProgram, String> {
    finish_leaf(b, Clock::default())
}

fn finish_leaf(b: LfmBuilder, clock: Clock) -> Result<LfmProgram, String> {
    finish_leaf_program(b, clock, true)
}

fn finish_leaf_program(b: LfmBuilder, clock: Clock, validate: bool) -> Result<LfmProgram, String> {
    let source = b.finish();
    clock.mark("leaf-emit-done");
    let t = std::time::Instant::now();
    let program = compile(source);
    let compiled = t.elapsed().as_secs_f64();
    clock.mark("leaf-compile-done");
    if !validate {
        return Ok(program);
    }
    let t = std::time::Instant::now();
    let admitted =
        super::validator::validate(&program).map_err(|e| format!("not admissible: {e:?}"));
    super::verify_stamps::note_finish(compiled, t.elapsed().as_secs_f64());
    admitted?;
    Ok(program)
}

/// Compile and validate a recursion program.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) fn finish_program(b: LfmBuilder) -> Result<LfmProgram, String> {
    finish(b)
}

/// [`finish_program`] compiled and NOT admitted: for a verifier that admits
/// it itself, beside its columns ([`super::levels`]). Its compile seconds are
/// noted for the stamps.
pub(crate) fn finish_program_unadmitted(b: LfmBuilder) -> LfmProgram {
    let source = b.finish();
    let t = std::time::Instant::now();
    let program = compile(source);
    super::verify_stamps::note_finish(t.elapsed().as_secs_f64(), 0.0);
    program
}

/// Whether `words`, a top proof's published words, claim the block: the plan's
/// id and the public output, in the top layout. The state is bound across the
/// children by the nodes.
pub fn top_claims(plan: &WhirBlockPlan, words: &[(u32, LfmWord)]) -> bool {
    let layout = plan.top_layout();
    if words.len() != layout.total()
        || words
            .iter()
            .enumerate()
            .any(|(i, (at, _))| *at as usize != i)
    {
        return false;
    }
    let id = id_words(&plan.id);
    (0..2).all(|h| words[layout.id(h)].1 == id[h])
        && out_halves(&plan.public_output)
            .iter()
            .enumerate()
            .all(|(i, v)| words[layout.out_half(i)].1 == base_word(*v))
}

/// The final proof's public statement with placeholders for its state. The
/// block id and output follow the same derivation as `top_claims`, and the
/// caller supplies the instruction-column digests computed from its points.
pub(crate) fn tight_public_words(
    plan: &WhirBlockPlan,
    digests: &[LfmWord],
) -> (Vec<LfmWord>, std::ops::Range<usize>) {
    let layout = plan.top_layout();
    let mut words = Vec::with_capacity(layout.total() + digests.len());
    words.extend(id_words(plan.id()));
    let state = layout.state(0)..layout.state(layout.state_words);
    words.resize(state.end, base_word(FE::zero()));
    words.extend(out_halves(&plan.public_output).into_iter().map(base_word));
    words.extend_from_slice(digests);
    (words, state)
}

/// The levels verifier's presets: [`BlockFormat::pinned_with`] `group`
/// with the named choices set (the GKR packing through
/// [`BlockFormat::with_pack`], the page runs through
/// [`BlockFormat::with_page_run`]), the coset order refused under a base whose
/// trees do not take it and one tree a run refused under the natural order
/// ([`crate::zf_format::ZfFormat::check_trees`]), whatever the two were set to.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn verifier_presets_at(
    group: GroupFold,
    blowup: crate::zf_format::WhirBlowup,
    leaves: multilinear::whir_chain::LeafOrder,
    trees: multilinear::whir_chain::Round0Trees,
    leaf_query: LeafQuery,
    pack: multilinear::whir_chain::GkrPack,
    page_run_log2: u8,
) -> Result<VerifierPresets, String> {
    let mut format = BlockFormat::pinned_with(group)
        .with_pack(pack)
        .with_page_run(page_run_log2);
    format.zf.whir_blowup = blowup.factor();
    format.zf.whir_leaves = leaves;
    format.zf.whir_trees = trees;
    format.leaf_query = leaf_query;
    format.zf.check_leaves()?;
    format.zf.check_trees()?;
    Ok(verifier_presets(format))
}

/// What the public block verifiers check a top against, every field a constant
/// of the code ([`verifier_presets`]): the block format, the base's and the
/// tree's proof options under its WHIR format, and the leaves' share form.
#[cfg(test)]
pub(crate) struct VerifierPresets {
    pub(crate) format: BlockFormat,
    #[cfg(test)]
    pub(crate) base_options: crate::ProofOptions,
    #[cfg(test)]
    pub(crate) wrap_options: crate::ProofOptions,
}

/// The presets for a verifier that checks under `format`: the options under
/// `format.zf` (never the process's format).
#[cfg(test)]
pub(crate) fn verifier_presets(format: BlockFormat) -> VerifierPresets {
    VerifierPresets {
        #[cfg(test)]
        base_options: super::proof::block_base_options_under(&format.zf),
        #[cfg(test)]
        wrap_options: super::proof::aggregation_wrap_options_under(&format.zf),
        format,
    }
}

/// The pinned presets with the given group opening.
#[cfg(test)]
pub(crate) fn pinned_verifier_presets(group: GroupFold) -> VerifierPresets {
    verifier_presets(BlockFormat::pinned_with(group))
}

/// Derive the closed level plan under the verifier's fixed settings.
#[cfg(test)]
pub(crate) fn verifier_plan(
    elf_bytes: &[u8],
    statement: BlockStatement<'_>,
    presets: &VerifierPresets,
) -> Result<WhirBlockPlan, String> {
    WhirBlockPlan::derive_blake3_with_share(
        elf_bytes,
        &presets.base_options,
        &presets.format,
        statement,
        1,
        None,
        true,
        None,
    )
}

// ================================ the leaf ================================

/// Some tables' layouts and buses, owned, for [`TableShape`]s to borrow.
pub(crate) struct Shapes<'a> {
    pub(crate) layouts: Vec<TableLayout<'a, GoldilocksField, GoldilocksExtension>>,
    buses: Vec<Vec<InteractionShape<GoldilocksExtension>>>,
}

type DynAir<'a> = dyn stark::traits::AIR<
        Field = GoldilocksField,
        FieldExtension = GoldilocksExtension,
        PublicInputs = (),
    > + 'a;

impl<'a> Shapes<'a> {
    /// The layouts of `tables` (AIR indices) at their stated shapes.
    pub(crate) fn build(
        refs: &[&'a DynAir<'a>],
        shapes: &[(usize, usize)],
        tables: &[usize],
    ) -> Result<Self, String> {
        let mut layouts = Vec::with_capacity(tables.len());
        let mut buses = Vec::with_capacity(tables.len());
        for &t in tables {
            let air = refs[t];
            let (width, num_vars) = shapes[t];
            let layout = crate::multilinear_prove::layout_of(air, width, num_vars)
                .map_err(|e| format!("{}: {e:?}", air.name()))?;
            let slots = layout.slot_of().to_vec();
            let bus = stark::multilinear_logup::interaction_shapes(
                air.bus_interactions(),
                slots.len(),
                |column| {
                    slots
                        .get(column)
                        .copied()
                        .ok_or(multilinear::Error::UnknownPolynomial {
                            index: column,
                            len: slots.len(),
                        })
                },
            )
            .map_err(|e| format!("{}: bus: {e:?}", air.name()))?;
            layouts.push(layout);
            buses.push(bus);
        }
        Ok(Self { layouts, buses })
    }

    pub(crate) fn table_shapes(&self) -> Vec<TableShape<'_>> {
        self.layouts
            .iter()
            .zip(&self.buses)
            .map(|(layout, bus)| TableShape {
                ir: layout.shape(),
                bus,
                kinds: layout.kinds(),
                num_columns: layout.num_columns(),
                num_vars: layout.num_vars(),
            })
            .collect()
    }

    /// The batched argue's plan over these tables, the host's own
    /// [`stark::multilinear_table::argue_plan`] at the format's cap: the bins
    /// are part of the transcript, so the leaf never restates them.
    pub(crate) fn argue_plan(
        &self,
        planning: BatchedPlanning,
    ) -> stark::multilinear_table::ArguePlan {
        let shapes: Vec<stark::multilinear_table::ArgueShape> = self
            .layouts
            .iter()
            .map(|layout| stark::multilinear_table::ArgueShape::of(&layout.statement()))
            .collect();
        stark::multilinear_table::argue_plan_packed(&shapes, planning.bin_log_cells, planning.pack)
    }

    /// The tables' statements, as their layouts state them.
    fn statements(
        &self,
    ) -> Vec<stark::multilinear_table::TableStatement<'_, GoldilocksField, GoldilocksExtension>>
    {
        self.layouts.iter().map(TableLayout::statement).collect()
    }

    /// THE SOUNDNESS-BEARING STATIC CHECK of local lookups, over these
    /// tables: every receiver of a local bus reads its values from columns
    /// the leaf fixes only — the first `checked[t]` of table `t`'s, the
    /// columns its route checks ([`Route::columns_checked`]), since in a leaf
    /// a column is fixed by its route — else a group's own challenges could
    /// argue a lookup into a committed column. The host's
    /// `check_local_receivers`, called, over statements stating those
    /// counts. The groups partition the tables, so over every group it is
    /// the host verifier's check over the AIR set.
    pub(crate) fn check_local_receivers(
        &self,
        checked: &[usize],
        buses: &[u64],
    ) -> Result<(), String> {
        if local_fault!(NoReceiverCheck) {
            return Ok(());
        }
        if checked.len() != self.layouts.len() {
            return Err(format!(
                "{} route counts for {} tables",
                checked.len(),
                self.layouts.len()
            ));
        }
        let statements: Vec<_> = self
            .layouts
            .iter()
            .zip(checked)
            .map(
                |(layout, &checked)| stark::multilinear_table::TableStatement {
                    num_preprocessed: checked,
                    ..layout.statement()
                },
            )
            .collect();
        stark::multilinear_table::batched::check_local_receivers(&statements, buses)
            .map_err(|e| format!("local lookups: {e:?}"))
    }

    /// The tables' two LogUp classes under `buses` — the host's
    /// `ClassTables::split`, called — each with its members' interactions in
    /// it as the leg reads them and its plan, the host's `argue_plan_packed`
    /// over the members' class statements at the format's cap and packing.
    pub(crate) fn classes(
        &self,
        buses: &[u64],
        planning: BatchedPlanning,
    ) -> Result<GroupClasses, String> {
        let statements = self.statements();
        let class = |local: bool| -> Result<super::whir_batch::ClassShapes, String> {
            let split =
                stark::multilinear_table::batched::ClassTables::split(&statements, buses, local);
            let class_statements = split
                .statements(&statements)
                .map_err(|e| format!("a class's statements: {e:?}"))?;
            let shapes: Vec<stark::multilinear_table::ArgueShape> = class_statements
                .iter()
                .map(stark::multilinear_table::ArgueShape::of)
                .collect();
            let plan = stark::multilinear_table::argue_plan_packed(
                &shapes,
                planning.bin_log_cells,
                planning.pack,
            );
            let buses = split
                .members
                .iter()
                .zip(&split.buses)
                .map(|(&t, interactions)| {
                    let slots = self.layouts[t].slot_of();
                    stark::multilinear_logup::interaction_shapes(
                        interactions,
                        slots.len(),
                        |column| {
                            slots.get(column).copied().ok_or(
                                multilinear::Error::UnknownPolynomial {
                                    index: column,
                                    len: slots.len(),
                                },
                            )
                        },
                    )
                    .map_err(|e| format!("a class's bus: {e:?}"))
                })
                .collect::<Result<_, _>>()?;
            Ok(super::whir_batch::ClassShapes {
                members: split.members,
                buses,
                plan,
            })
        };
        Ok(GroupClasses {
            tables: self.layouts.len(),
            global: class(false)?,
            local: class(true)?,
        })
    }
}

/// A local group's two LogUp classes ([`Shapes::classes`]).
pub(crate) struct GroupClasses {
    tables: usize,
    pub(crate) global: super::whir_batch::ClassShapes,
    pub(crate) local: super::whir_batch::ClassShapes,
}

impl GroupClasses {
    /// Each table's pairs, as the cost reads them.
    pub(crate) fn cost_pairs(&self) -> Vec<super::whir_batch::CostPairs<'_>> {
        (0..self.tables)
            .map(|t| super::whir_batch::CostPairs {
                global: self
                    .global
                    .member(t)
                    .map(|k| self.global.buses[k].as_slice()),
                local: self.local.member(t).map(|k| self.local.buses[k].as_slice()),
            })
            .collect()
    }
}

/// Group `list`'s [`ClassKey`]: its tables' digests (`digests`, in `list`'s
/// order), AIR families, constraint degrees and factor counts (`owned`'s
/// layouts over `list`).
fn class_key(
    list: &[usize],
    refs: &[&DynAir<'_>],
    owned: &Shapes<'_>,
    digests: &[[u8; 32]],
) -> ClassKey {
    list.iter()
        .zip(&owned.layouts)
        .zip(digests)
        .map(|((&t, layout), digest)| {
            let name = refs[t].name();
            let family = name.split('[').next().unwrap_or(name).to_string();
            let digest = if local_fault!(KeyWithoutDigest) {
                [0; 32]
            } else {
                *digest
            };
            (
                digest,
                family,
                layout.shape().degree(),
                layout.kinds().len(),
            )
        })
        .collect()
}

/// The plan's local lookups over `frame` and the statement's `groups`
/// ([`PlanLocal`]): every table's digest (`block_whir::local_digests`),
/// under the base's transcript hash. The static receiver check is the
/// group's ([`Shapes::check_local_receivers`], over every group once the
/// plan's routes exist).
fn plan_local(frame: &BlockFrame, groups: &[Vec<u32>]) -> Result<PlanLocal, String> {
    let refs = frame.airs.air_refs();
    let buses = crate::tables::local_bytes::LOCAL_BUSES.to_vec();
    let air_of = |i: usize| refs.get(i).copied();
    let digests = crate::block_whir::local_digests::<multilinear::whir_hash::WhirSponge>(
        groups,
        &frame.shapes,
        air_of,
    )
    .map_err(|e| format!("local digests: {e:?}"))?;
    if digests.len() != frame.order.len() {
        return Err(format!(
            "{} digests for {} tables",
            digests.len(),
            frame.order.len()
        ));
    }
    Ok(PlanLocal {
        buses,
        digests,
        classes: Vec::new(),
    })
}

/// PERMUTATIONS a local group's own transcript costs: the commit-time
/// transcript ([`commit_ood_point_perms`]: the prefix, `roots` roots, `z0`),
/// continued by `answers` answers, the label and `digests` digests (one
/// `append_bytes` each), `(z_g, α_g)`, the local ladders over `plan`, and the
/// state the fork absorbs.
fn local_transcript_perms(
    roots: usize,
    answers: usize,
    digests: usize,
    plan: &stark::multilinear_table::ArguePlan,
    ladder: multilinear::whir_chain::GkrLadder,
) -> usize {
    let mut schedule = super::whir_transcript::SpongeSchedule::new(SpongeEntry::fresh_for(
        super::edsl::WrapHash::Blake3,
    ));
    schedule.absorb(COMMIT_OOD_PREFIX_BYTES / 8);
    for _ in 0..roots {
        schedule.absorb_root();
    }
    schedule.draw_ext();
    for _ in 0..answers {
        schedule.absorb(super::whir_transcript::COORDINATES_PER_EXT);
    }
    for _ in 0..1 + digests {
        // The label and each digest: 32 bytes, one `append_bytes`.
        schedule.absorb_root();
    }
    schedule.draw_ext();
    schedule.draw_ext();
    let mut cost = super::whir_batch::local_ladders_cost(plan, ladder, schedule);
    cost.schedule.state();
    cost.perms()
}

/// The batched argue's planning constants: its bin cap, its GKR packing and
/// its GKR ladder, all the format's. The in-guest verifier argues each group
/// batched; a per-table format is refused here, so no leaf or level plan
/// derives under it.
pub(crate) fn batched_cap(
    config: &multilinear::whir_chain::ChainConfig,
) -> Result<BatchedPlanning, String> {
    use multilinear::whir_chain::ArgueFormat;
    match config.format.argue {
        ArgueFormat::Batched {
            bin_log_cells,
            pack,
            ladder,
        } => Ok(BatchedPlanning {
            bin_log_cells,
            pack,
            ladder,
        }),
        ArgueFormat::PerTable => Err(PER_TABLE_REFUSED.to_string()),
    }
}

/// [`batched_cap`]'s refusal of a format that argues each table alone.
pub(crate) const PER_TABLE_REFUSED: &str =
    "the in-guest verifier argues each group batched: ArgueFormat::PerTable is refused";

/// What plans a batched group, the format's three constants: the bin cap and
/// how a table's interactions are laid into trees (the host's
/// `argue_plan_packed`, called, never restated), and how many tree layers a
/// ladder step proves (the host's `ladder_steps`, called by the leg).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BatchedPlanning {
    bin_log_cells: u8,
    pack: multilinear::whir_chain::GkrPack,
    ladder: multilinear::whir_chain::GkrLadder,
}

impl BatchedPlanning {
    /// The format's GKR ladder.
    pub(crate) fn ladder(&self) -> multilinear::whir_chain::GkrLadder {
        self.ladder
    }
}

/// How a table's preprocessed columns are discharged in a leaf: the epoch's
/// routes by name, the page route for a page table, and nothing left for a
/// prepared table, whose opening settles every one of them. A table with
/// preprocessed columns and no route is refused, never skipped.
enum Route {
    None,
    Bitwise,
    ConstMle(Vec<Vec<FE>>),
    Page(Vec<Vec<FE>>),
    /// The prefix a prepared opening settles, and the height in variables of
    /// the columns it opens.
    Prepared {
        settled: usize,
        num_vars: usize,
    },
    /// A CPU table's TIMESTAMP, by its closed form.
    Timestamp,
    /// A LOCAL_BYTES table's four columns, by their closed form.
    LocalBytes,
    /// A JUMPDEST_STEP table's four columns, by their closed form.
    JumpdestStep,
}

impl Route {
    /// How many of the table's preprocessed columns this route checks: every
    /// column of its family's own, or the prefix a prepared opening settles.
    fn columns_checked(&self) -> usize {
        match self {
            Route::None => 0,
            Route::Bitwise => crate::tables::bitwise::NUM_PRECOMPUTED_COLS,
            Route::ConstMle(columns) | Route::Page(columns) => columns.len(),
            Route::Prepared { settled, .. } => *settled,
            Route::Timestamp => crate::tables::cpu::NUM_PRECOMPUTED_COLS,
            Route::LocalBytes => crate::tables::local_bytes::NUM_PRECOMPUTED_COLS,
            Route::JumpdestStep => crate::tables::jumpdest_step::NUM_PRECOMPUTED_COLS,
        }
    }

    /// The columns the route folds, borrowed (none for a closed form or an
    /// opening).
    fn view(&self) -> Vec<&[FE]> {
        match self {
            Route::ConstMle(columns) | Route::Page(columns) => {
                columns.iter().map(Vec::as_slice).collect()
            }
            _ => Vec::new(),
        }
    }
}

/// Whether the test fault `Fault::$name` of [`route_faults`] is on: never
/// outside the tests.
macro_rules! route_fault {
    ($name:ident) => {{
        #[cfg(test)]
        let on = route_faults::on(route_faults::Fault::$name);
        #[cfg(not(test))]
        let on = false;
        on
    }};
}

/// A page table's preprocessed columns, as the leaf checks them: PAGE_W's
/// (OFFSET and the initial word's four 16-bit halves, a word a row, `2^15`
/// rows); OFFSET alone on a private-input page, whose INIT is committed.
///
/// The table's name must be PAGE_W's, which the frame built, so a page table
/// of another family is a plan nobody derived and is refused, never emitted.
fn page_columns(
    config: &crate::tables::page::PageConfig,
    name: &str,
) -> Result<Vec<Vec<FE>>, String> {
    let private = config.is_private_input != route_fault!(PrivateRouteSwapped);
    let prefix = crate::tables::page_w::NAME_PREFIX;
    if !name.starts_with(prefix) {
        return Err(format!(
            "page table {name} under the Words memory format: its pages are {prefix} tables"
        ));
    }
    Ok(if private {
        vec![crate::tables::page_w::offset_column()]
    } else {
        crate::tables::page_w::preprocessed_columns(config)
    })
}

/// A page table's preprocessed columns, as the leaf checks them: a page's
/// ([`page_columns`] of its config), or under page runs a block's, `OFFSET`
/// alone at the block's height (a zero block has no `INIT`; a private block's
/// is committed). A block's table must be named for its class, base and
/// pages, as the frame cut it, so a route never takes another table's block.
fn page_table_columns(
    page: &crate::tables::page_w::PageTable,
    configs: &[crate::tables::page::PageConfig],
    name: &str,
) -> Result<Vec<Vec<FE>>, String> {
    use crate::tables::page_w::{self, PageTableKind};
    if page.kind == PageTableKind::Page {
        let config = configs
            .get(page.first)
            .ok_or_else(|| format!("page table {name} is past the page list"))?;
        return page_columns(config, name);
    }
    if name != page.name() && !route_fault!(OtherPageKind) {
        return Err(format!(
            "page table {name}: the verifier's page table here is {}",
            page.name()
        ));
    }
    page_w::page_table_preprocessed_columns(page, configs)
}

/// The SHA-256 constant table's name in a block: its kind's only table.
const SHA256_K_NAME: &str = "SHA256_K[0]";

/// Whether `name` is a JUMPDEST_STEP table's: `JUMPDEST_STEP[i]`.
fn is_jumpdest_step(name: &str) -> bool {
    name.strip_prefix(crate::tables::jumpdest_step::NAME)
        .and_then(|rest| rest.strip_prefix('['))
        .and_then(|rest| rest.strip_suffix(']'))
        .is_some_and(|index| index.parse::<usize>().is_ok())
}

/// Table `table`'s route ([`route_for`]), held to the AIR
/// ([`check_route_columns`]): the route checks exactly as many preprocessed
/// columns as the table declares. A route that checked fewer would leave a
/// column nobody checks; one that checked more, a column the table does not
/// have.
fn route_of(
    plan: &WhirBlockPlan,
    air: &DynAir<'_>,
    table: usize,
    first_page: usize,
) -> Result<Route, String> {
    let route = route_for(plan, air, table, first_page)?;
    check_route_columns(
        &route,
        air.num_precomputed_columns(),
        plan.frame.shapes[table].1,
        air.name(),
        table,
    )?;
    Ok(route)
}

/// The checks of [`route_of`]: the route checks `declared` columns, and the
/// columns a route folds are as tall as the table's stated `num_vars` — a
/// page of the other family is not (PAGE's are `2^18` rows, PAGE_W's
/// `2^15`), nor a fixed table (KECCAK_RC, REGISTER) a statement states at
/// another height than its columns', nor a prepared table whose opened
/// columns are another height. The legs would otherwise assert at emit time;
/// a statement is refused by an error, never a panic.
fn check_route_columns(
    route: &Route,
    declared: usize,
    num_vars: usize,
    name: &str,
    table: usize,
) -> Result<(), String> {
    let checked = route.columns_checked();
    if checked != declared && !route_fault!(NoCountCheck) {
        return Err(format!(
            "table {table} ({name}) declares {declared} preprocessed columns and its route \
             checks {checked}"
        ));
    }
    if let Route::Page(columns) | Route::ConstMle(columns) = route
        && !route_fault!(NoHeightCheck)
        && let Some(column) = columns
            .iter()
            .find(|c| Some(c.len()) != 1usize.checked_shl(num_vars as u32))
    {
        return Err(format!(
            "table {table} ({name}) states 2^{num_vars} rows and its route's columns are {} rows",
            column.len()
        ));
    }
    if let Route::Prepared {
        num_vars: opened, ..
    } = route
        && *opened != num_vars
        && !route_fault!(NoHeightCheck)
    {
        return Err(format!(
            "table {table} ({name}) states 2^{num_vars} rows and its prepared columns are \
             2^{opened} rows"
        ));
    }
    Ok(())
}

/// Table `table`'s route, before [`route_of`]'s checks: a prepared opening's
/// prefix, the page route, the CPU's TIMESTAMP, or the epoch's routes by name.
fn route_for(
    plan: &WhirBlockPlan,
    air: &DynAir<'_>,
    table: usize,
    first_page: usize,
) -> Result<Route, String> {
    if let Some((n, num_vars)) = plan.prepared.iter().find_map(|p| p.settles_at(table)) {
        let settled = if route_fault!(SettleOneFewer) {
            n.saturating_sub(1)
        } else {
            n
        };
        return Ok(Route::Prepared { settled, num_vars });
    }
    let pages = first_page..first_page + plan.frame.page_tables.len();
    if pages.contains(&table) {
        if route_fault!(NoPageLeg) {
            return Ok(Route::None);
        }
        let page = &plan.frame.page_tables[table - first_page];
        return page_table_columns(page, &plan.frame.page_configs, air.name()).map(Route::Page);
    }
    // A LOCAL_BYTES table — every table from the frame's local base on, which
    // the frame holds to LOCAL_BYTES at 2^16 rows — by its closed form, by
    // place: never materialised.
    if let Some(base) = plan.frame.local_base
        && table >= base
    {
        return Ok(Route::LocalBytes);
    }
    // A CPU table's TIMESTAMP is checked by its closed form, by name and with its
    // AIR's one preprocessed column: never materialised (2^21 rows a table).
    if air.name().starts_with(super::whir_epoch::CPU_NAME_PREFIX)
        && air.num_precomputed_columns() == crate::tables::cpu::NUM_PRECOMPUTED_COLS
    {
        return Ok(Route::Timestamp);
    }
    let columns = air.precomputed_columns();
    if columns.is_empty() {
        return Ok(Route::None);
    }
    // PoC closed ranges: an EDGE table's one preprocessed column is a page's
    // OFFSET ramp (the AIR from the verifier's header).
    if air
        .name()
        .starts_with(crate::tables::page_w::edge::NAME_PREFIX)
    {
        return Ok(Route::Page(vec![crate::tables::page_w::offset_column()]));
    }
    match air.name() {
        BITWISE_NAME => Ok(Route::Bitwise),
        KECCAK_RC_NAME | REGISTER_NAME => Ok(Route::ConstMle(columns)),
        // SHA-256's round constants: one table a block at most (its cap), so
        // its only name is the first.
        SHA256_K_NAME => Ok(Route::ConstMle(columns)),
        // The JUMPDEST walk's step table: one a range that makes calls, each
        // `JUMPDEST_STEP[i]`, every one the same four verifier columns, by
        // their closed form (`2^14` rows is past the folded route's cap).
        name if is_jumpdest_step(name) => Ok(Route::JumpdestStep),
        DECODE_NAME => Err("DECODE is not prepared".to_string()),
        other => Err(format!(
            "table {table} ({other}) carries {} preprocessed columns and no route covers them",
            columns.len()
        )),
    }
}

/// The leg's plan for a table on `route`, over `view` (the route's columns,
/// borrowed: OFFSET first on a page) and the table's `num_vars`.
fn preprocessed_plan<'a>(
    route: &Route,
    view: &'a [&'a [FE]],
    num_vars: usize,
) -> PreprocessedPlan<'a> {
    match route {
        Route::None => PreprocessedPlan {
            settled: 0,
            route: PreprocessedRoute::None,
        },
        Route::Bitwise => PreprocessedPlan {
            settled: 0,
            route: PreprocessedRoute::Bitwise,
        },
        Route::ConstMle(_) => PreprocessedPlan {
            settled: 0,
            route: PreprocessedRoute::ConstMle(view),
        },
        Route::Page(_) => PreprocessedPlan {
            settled: 0,
            route: PreprocessedRoute::Page {
                offset: view[0],
                init: &view[1..],
            },
        },
        Route::Prepared { settled, .. } => PreprocessedPlan {
            settled: *settled,
            route: PreprocessedRoute::None,
        },
        Route::Timestamp => PreprocessedPlan {
            settled: 0,
            route: PreprocessedRoute::Timestamp { num_vars },
        },
        Route::JumpdestStep => PreprocessedPlan {
            settled: 0,
            route: PreprocessedRoute::JumpdestStep,
        },
        Route::LocalBytes => PreprocessedPlan {
            settled: 0,
            route: PreprocessedRoute::LocalBytes,
        },
    }
}

/// What every leaf's front leaves: the carried roots and their commit-time
/// answers, the transcript after the draws, the challenges and the state
/// digest.
struct Front {
    /// Every group's roots, [`WhirBlockPlan::digest_words`] cells each.
    carried: Vec<Cell>,
    answers: Vec<Ext>,
    transcript: WhirTranscript,
    z: Ext,
    alpha: Ext,
    beta: Ext,
    state: super::edsl::WrapDigest,
}

/// The front every leaf replays: every group's roots and every carried
/// polynomial's commit-time answer (hinted, in that order), the statement
/// (constants), the roots block with the derived prepared roots and then the
/// answers (`multilinear_block::absorb_roots_answers_and_challenge`),
/// `z, α, β`, and the state digest (which does not advance the transcript).
fn emit_front(
    b: &mut LfmBuilder,
    plan: &WhirBlockPlan,
    arena: super::instr::ArenaId,
    at: &mut u32,
) -> Front {
    let num_roots: usize = plan
        .frame
        .stack_layouts
        .iter()
        .map(|layout| plan.trees(layout).len())
        .sum();
    let num_answers: usize = plan
        .frame
        .stack_layouts
        .iter()
        .map(StackedLayout::num_polys)
        .sum();
    // A root is the plan's digest width in words: one under Poseidon1, two
    // under BLAKE3.
    let carried: Vec<Cell> = (0..num_roots * plan.digest_words())
        .map(|_| {
            let cell = b.hint_word(arena, *at);
            *at += 1;
            cell
        })
        .collect();
    let answers: Vec<Ext> = (0..num_answers)
        .map(|_| {
            let cell = b.hint_word(arena, *at);
            *at += 1;
            cell.as_ext()
        })
        .collect();
    let mut transcript = WhirTranscript::for_builder(b);
    // ZisK's sponge binds each call's length: the statement call by call.
    for call in &plan.statement_calls {
        transcript.absorb_const_bytes(call);
    }
    let derived: Vec<LfmWord> = plan
        .prepared
        .iter()
        .flat_map(|p| {
            p.roots
                .iter()
                .flat_map(|root| super::proof_arena::commitment_words_for(root, plan.wrap_hash()))
        })
        .collect();
    emit_absorb_roots(b, &mut transcript, &carried, &derived);
    #[cfg(test)]
    let late = ood_faults::get() == ood_faults::Fault::AnswersAfterDraws;
    #[cfg(not(test))]
    let late = false;
    #[cfg(test)]
    let skipped = match ood_faults::get() {
        ood_faults::Fault::SkipFirstGroupsAnswers => plan
            .frame
            .stack_layouts
            .first()
            .map_or(0, StackedLayout::num_polys),
        _ => 0,
    };
    #[cfg(not(test))]
    let skipped = 0;
    if !late {
        for answer in &answers[skipped..] {
            transcript.absorb_ext(b, *answer);
        }
    }
    let z = transcript.sample_ext(b);
    let alpha = transcript.sample_ext(b);
    let beta = transcript.sample_ext(b);
    if late {
        for answer in &answers {
            transcript.absorb_ext(b, *answer);
        }
    }
    let state = transcript.state_digest(b);
    Front {
        carried,
        answers,
        transcript,
        z,
        alpha,
        beta,
        state,
    }
}

/// The front alone, publishing `z, α, β` and then group `g`'s fork's first
/// draw — what a test compares against the host's transcript.
#[cfg(test)]
pub(crate) fn front_program(plan: &WhirBlockPlan, g: usize) -> LfmProgram {
    let mut b = plan.leaf_builder();
    let arena = b.declare_arena(0);
    let mut at = 0u32;
    let front = emit_front(&mut b, plan, arena, &mut at);
    for e in [front.z, front.alpha, front.beta] {
        b.public(e.as_cell());
    }
    let mut fork = front.transcript.clone();
    fork.absorb_const_bytes(&(g as u64).to_le_bytes());
    let first = fork.sample_ext(&mut b);
    b.public(first.as_cell());
    // Group `g`'s commit-time point, from the front's root cells.
    let layout = &plan.frame.stack_layouts[g];
    let dw = plan.digest_words();
    let root_at = plan.root_start(g);
    let point = emit_commit_ood_point(
        &mut b,
        &stark::multilinear_block::commit_ood_prefix(
            plan.commit_label(g),
            layout,
            &plan.frame.config,
        ),
        &front.carried[dw * root_at..dw * (root_at + plan.trees(layout).len())],
        layout.n_stack(),
        layout.n_stack() + plan.frame.config.log_blowup,
    );
    b.public(point[0].as_cell());
    b.set_arena_len(arena, at);
    compile(b.finish())
}

/// ★ `multilinear_block::commit_ood_point`, emitted: a fresh sponge over the
/// group's prefix (program constants, ONE `append_bytes`) and its roots (the
/// front's cells, the builder's digest width each), one draw `z0`, refused
/// inside the group's domain of
/// `2^log_size` points; returns the point over the stack, `z0^(2^j)` for
/// `j < n_stack`. One squaring chain serves both: the point takes its first
/// `n_stack` entries and the domain check its last.
pub(crate) fn emit_commit_ood_point(
    b: &mut LfmBuilder,
    prefix: &[u8],
    roots: &[Cell],
    n_stack: usize,
    log_size: usize,
) -> Vec<Ext> {
    emit_commit_ood_transcript(b, prefix, roots, n_stack, log_size).0
}

/// [`emit_commit_ood_point`] and the sponge it was drawn from, which a group's
/// local transcript continues (`multilinear_block::commit_ood_transcript`).
pub(crate) fn emit_commit_ood_transcript(
    b: &mut LfmBuilder,
    prefix: &[u8],
    roots: &[Cell],
    n_stack: usize,
    log_size: usize,
) -> (Vec<Ext>, WhirTranscript) {
    assert!(n_stack <= log_size, "the stack lies inside its domain");
    let mut transcript = WhirTranscript::for_builder(b);
    transcript.absorb_const_bytes(prefix);
    let dw = super::edsl::digest_words(b) as usize;
    for root in roots.chunks(dw) {
        transcript.absorb_root(b, super::edsl::WrapDigest::from_cells(root));
    }
    let z0 = transcript.sample_ext(b);
    let mut powers = Vec::with_capacity(log_size + 1);
    powers.push(z0);
    for j in 0..log_size {
        let squared = b.emul(powers[j], powers[j]);
        powers.push(squared);
    }
    let one = b.ext_const(&FEE::one());
    super::whir_chain::emit_require_out_of_domain(b, powers[log_size], one);
    powers.truncate(n_stack);
    (powers, transcript)
}

/// A group's local challenges, emitted ([`emit_local_challenges`]): its
/// commit-time point, its local transcript after the draws, and
/// `(z_g, α_g)`.
struct LocalChallenges {
    point: Vec<Ext>,
    own: WhirTranscript,
    z: Ext,
    alpha: Ext,
}

/// ★ `multilinear_block::local_challenges`, emitted: group `g`'s commit-time
/// transcript ([`emit_commit_ood_transcript`]: the prefix, its `roots` — the
/// front's cells — and `z0`, refused in the domain) continued by its
/// commit-time `answers` (the front's cells, polynomial order),
/// [`LOCAL_LOGUP_LABEL`] and every table's digest (the plan's constants, one
/// `append_bytes` each), then `z_g` and `α_g` — after the roots, the answers
/// and the digests, so a prover fixes every committed word and every table
/// definition before it learns the challenges.
///
/// [`LOCAL_LOGUP_LABEL`]: stark::multilinear_block::LOCAL_LOGUP_LABEL
fn emit_local_challenges(
    b: &mut LfmBuilder,
    plan: &WhirBlockPlan,
    g: usize,
    local: &PlanLocal,
    roots: &[Cell],
    answers: &[Ext],
) -> LocalChallenges {
    let config = &plan.frame.config;
    let layout = &plan.frame.stack_layouts[g];
    let prefix = stark::multilinear_block::commit_ood_prefix(plan.commit_label(g), layout, config);
    let (point, mut own) = emit_commit_ood_transcript(
        b,
        &prefix,
        roots,
        layout.n_stack(),
        layout.n_stack() + config.log_blowup,
    );
    if local_fault!(NoLocalRoots) {
        own = WhirTranscript::for_builder(b);
        own.absorb_const_bytes(&prefix);
        let _ = own.sample_ext(b);
    }
    let start = plan.group_start(g);
    let digests = &local.digests[start..start + plan.groups[g].len()];
    let early = local_fault!(LocalDrawsFirst).then(|| (own.sample_ext(b), own.sample_ext(b)));
    if !local_fault!(NoLocalAnswers) {
        for answer in answers {
            own.absorb_ext(b, *answer);
        }
    }
    if !local_fault!(NoLocalDigests) {
        own.absorb_const_bytes(stark::multilinear_block::LOCAL_LOGUP_LABEL);
        for digest in digests {
            own.absorb_const_bytes(digest);
        }
    }
    let (z, alpha) = match early {
        Some(drawn) => drawn,
        None => {
            let z = own.sample_ext(b);
            let alpha = own.sample_ext(b);
            (z, alpha)
        }
    };
    LocalChallenges {
        point,
        own,
        z,
        alpha,
    }
}

/// Test only: the front, then group `g`'s local challenges, publishing
/// `(z_g, α_g)` — what a test compares against the host's
/// `local_challenges`. Its arena is the front's alone (every root, then
/// every commit-time answer). Refused for a group that argues no local
/// lookup.
#[cfg(test)]
pub(crate) fn local_challenges_program(
    plan: &WhirBlockPlan,
    g: usize,
) -> Result<LfmProgram, String> {
    let local = plan.local.as_ref().ok_or("a plan without local lookups")?;
    if plan.local_classes(g).is_none() {
        return Err(format!("group {g} argues no local lookup"));
    }
    let mut b = plan.leaf_builder();
    let arena = b.declare_arena(0);
    let mut at = 0u32;
    let front = emit_front(&mut b, plan, arena, &mut at);
    let layout = &plan.frame.stack_layouts[g];
    let dw = plan.digest_words();
    let root_at = plan.root_start(g);
    let answer_at = plan.answer_start(g);
    let roots = &front.carried[dw * root_at..dw * (root_at + plan.trees(layout).len())];
    let answers = &front.answers[answer_at..answer_at + layout.num_polys()];
    let drawn = emit_local_challenges(&mut b, plan, g, local, roots, answers);
    for e in [drawn.z, drawn.alpha] {
        b.public(e.as_cell());
    }
    b.set_arena_len(arena, at);
    Ok(compile(b.finish()))
}

/// What a group's local argue leaves the rest of its walk
/// ([`emit_local_argue`]).
struct LocalLeaf {
    /// The group's commit-time point, for its opening.
    point: Vec<Ext>,
    /// The local transcript's state, which the fork absorbs first.
    state: super::edsl::WrapDigest,
    /// `(z_g, α_g)`.
    z: Ext,
    alpha: Ext,
    /// Per table, its local claim (`None` off the local class).
    claims: Vec<Option<(Vec<Ext>, Ext, Ext)>>,
    classes: std::sync::Arc<GroupClasses>,
}

/// ★ `multilinear_block::local_challenges` and `batched::verify_local`,
/// emitted, for group `g` under local lookups: the group's commit-time
/// transcript ([`emit_commit_ood_transcript`]: the prefix, its roots — the
/// front's cells — and `z0`, refused in the domain) continued by its
/// commit-time answers (the front's cells), [`LOCAL_LOGUP_LABEL`] and every
/// table's digest (the plan's constants), then `z_g` and `α_g`; the local
/// class's ladders on that transcript (its plan the host's); and THE LOCAL
/// BALANCE — `Σ p/q` over every local tree asserted zero here, in the leaf
/// that holds the group (the host's `LocalImbalance`): no other check sees a
/// local lookup the group's fixed table does not hold. Returns the point, the
/// transcript's state for the fork, `(z_g, α_g)` and every table's local
/// claim. The local argue's words are hinted first in the group's arena.
///
/// [`LOCAL_LOGUP_LABEL`]: stark::multilinear_block::LOCAL_LOGUP_LABEL
#[allow(clippy::too_many_arguments)]
fn emit_local_argue(
    b: &mut LfmBuilder,
    plan: &WhirBlockPlan,
    g: usize,
    local: &PlanLocal,
    classes: std::sync::Arc<GroupClasses>,
    planning: BatchedPlanning,
    roots: &[Cell],
    answers: &[Ext],
    arena: super::instr::ArenaId,
    at: &mut u32,
) -> Result<LocalLeaf, String> {
    // A test's mutant reads the local transcript's roots and answers from
    // hints of its own instead of the front's cells.
    #[cfg(test)]
    let hinted: Option<(Vec<Cell>, Vec<Ext>)> = local_fault!(HintedLocalCells).then(|| {
        let mut take = || {
            let cell = b.hint_word(arena, *at);
            *at += 1;
            cell
        };
        let roots: Vec<Cell> = (0..roots.len()).map(|_| take()).collect();
        let answers: Vec<Ext> = (0..answers.len()).map(|_| take().as_ext()).collect();
        (roots, answers)
    });
    #[cfg(test)]
    let (roots, answers): (&[Cell], &[Ext]) = match &hinted {
        Some((r, a)) => (r, a),
        None => (roots, answers),
    };
    let LocalChallenges {
        point,
        mut own,
        z,
        alpha,
    } = emit_local_challenges(b, plan, g, local, roots, answers);
    let store =
        super::whir_batch::hint_local_shaped(b, arena, at, &classes.local.plan, planning.ladder());
    let (member_claims, _) = super::whir_batch::emit_ladders(
        b,
        &mut own,
        &store.bus_outputs,
        &store.gkr,
        &classes.local.plan,
        planning.ladder(),
    );
    // The local balance, over every local tree's output (a cut table's chunks
    // each), as the host sums them, in an accumulator of its own (never the
    // leaf's published share). Each share is `p · (1/q)` ([`emit_share`]).
    let mut sum: Option<Ext> = None;
    for (p, q) in &store.bus_outputs {
        let share = emit_share(b, *p, *q);
        sum = Some(match sum {
            None => share,
            Some(running) => b.eadd(running, share),
        });
    }
    let sum = sum.ok_or_else(|| format!("group {g} argues local lookups with no local tree"))?;
    if !local_fault!(NoLocalBalance) {
        let zero = b.ext_const(&FEE::zero());
        b.assert_eq_ext(sum, zero);
    }
    let state = own.state_digest(b);
    let mut claims: Vec<Option<(Vec<Ext>, Ext, Ext)>> = vec![None; plan.groups[g].len()];
    for (&t, claim) in classes.local.members.iter().zip(member_claims) {
        claims[t] = Some(claim);
    }
    Ok(LocalLeaf {
        point,
        state,
        z,
        alpha,
        claims,
        classes,
    })
}

/// PERMUTATIONS [`emit_commit_ood_point`] costs a group of `polys` roots: its
/// own sponge over the prefix, the roots, and one draw.
fn commit_ood_point_perms(polys: usize) -> usize {
    let mut schedule = super::whir_transcript::SpongeSchedule::new(SpongeEntry::fresh_for(
        super::edsl::WrapHash::Blake3,
    ));
    schedule.absorb(COMMIT_OOD_PREFIX_BYTES / 8);
    for _ in 0..polys {
        schedule.absorb_root();
    }
    schedule.draw_ext();
    schedule.perms()
}

/// [`stark::multilinear_block::commit_ood_prefix`]'s length: the label and
/// five words.
const COMMIT_OOD_PREFIX_BYTES: usize = 32 + 5 * 8;

/// Which of a leaf's own checks it emits. Production emits all of them
/// ([`LeafChecks::ALL`]); a weakened set exists so a negative test can show the
/// check it names is the one refusing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LeafChecks {
    /// The prepared openings (their chains are hinted either way, so the arena
    /// does not move).
    pub(crate) prepared: bool,
    /// Whether the carrier subtracts the COMMIT-bus target.
    pub(crate) target: bool,
    #[cfg(test)]
    pub(crate) opening: bool,
    /// Test only: a closed range's leaf publishes its EDGE word at this
    /// position (among its EDGE words) other than the one it checked, so a
    /// test shows the join's assert on that word is the one refusing.
    #[cfg(test)]
    pub(crate) edge_lie: Option<usize>,
}

impl LeafChecks {
    pub const ALL: Self = Self {
        prepared: true,
        target: true,
        #[cfg(test)]
        opening: true,
        #[cfg(test)]
        edge_lie: None,
    };
}

/// PoC closed ranges: the kind of each EDGE word a closed range's leaf
/// publishes ([`WhirBlockPlan::closed_range_program`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EdgeWord {
    /// A cell of a round-0 root.
    Root,
    /// The commit-time point's first coordinate.
    Point,
    /// A commit-time answer.
    Answer,
}

/// ★ Emit block leaf `k`: the shared front, then its groups on their forks,
/// then its share of the bus and the block layout's publishes.
pub fn emit_block_leaf(b: &mut LfmBuilder, plan: &WhirBlockPlan, k: usize) -> Result<(), String> {
    emit_leaf(b, plan, k, LeafChecks::ALL)
}

/// [`emit_block_leaf`] under a weakened check set — a mutation, test-only.
#[cfg(test)]
pub(crate) fn leaf_program_with(
    plan: &WhirBlockPlan,
    k: usize,
    checks: LeafChecks,
) -> Result<LfmProgram, String> {
    let mut b = plan.leaf_builder();
    emit_leaf(&mut b, plan, k, checks)?;
    Ok(finish(b)?.with_greedy_lean_tail(plan.greedy_lean_tail))
}

/// Mutant carrier assignment for the cluster join's binding tests.
#[cfg(all(test, feature = "test-security"))]
pub(crate) fn leaf_program_as_carrier(
    plan: &WhirBlockPlan,
    k: usize,
    carrier: bool,
) -> Result<LfmProgram, String> {
    let mut b = plan.leaf_builder();
    emit_leaf_over(
        &mut b,
        plan,
        plan.partition.leaf(k),
        carrier,
        false,
        LeafChecks::ALL,
        None,
    )?;
    Ok(finish(b)?.with_greedy_lean_tail(plan.greedy_lean_tail))
}

fn emit_leaf(
    b: &mut LfmBuilder,
    plan: &WhirBlockPlan,
    k: usize,
    checks: LeafChecks,
) -> Result<(), String> {
    emit_leaf_over(
        b,
        plan,
        plan.partition.leaf(k),
        k == CARRIER,
        false,
        checks,
        None,
    )
}

/// Where a leaf's parts end among its instructions: the front, and its
/// groups' walks with their bus shares; the rest is the carrier's target and
/// the publishes ([`chip_loads_by_emission`]).
#[derive(Default)]
struct LeafMarks {
    front: usize,
    shares: usize,
    /// The arena's position where the front ends, then where each group's
    /// words end.
    arena_ends: Vec<u32>,
}

/// The part emitted on `b` since instruction `from`, address `from_addr`,
/// with `arena_words` arena words and `outputs` bus fractions, counted from
/// the instructions held, against the front's reads `before` (its first
/// addresses): the count pass's held count
/// ([`WhirBlockPlan::count_closed_block_parts_chunked`]).
pub(crate) fn held_part_count(
    b: &LfmBuilder,
    from: usize,
    from_addr: u64,
    before: &[u64],
    arena_words: u32,
    outputs: usize,
) -> super::pieces::PartCount {
    let instrs = &b.instrs()[from..];
    let mut count = super::pieces::PartCount {
        instrs: instrs.len(),
        allocs: b.next_addr() - from_addr,
        arena_words,
        outputs,
        ..super::pieces::PartCount::default()
    };
    let reads = b.read_counts();
    let unread = |a: super::instr::Addr| reads.get(a.0 as usize).is_none_or(|&n| n == 0);
    for instr in instrs {
        let (c, n) = super::compiler::chip_rows_of(instr);
        count.rows[c] += n;
        match instr {
            super::instr::Instr::Const { out, value, .. } => {
                count.consts.push(core::array::from_fn(|i| {
                    <GoldilocksField as math::field::traits::IsPrimeField>::canonical(
                        value[i].value(),
                    )
                }));
                count.const_at.push(out.0 - from_addr);
            }
            super::instr::Instr::Select { out_l, out_r, .. }
                if unread(*out_l) != unread(*out_r) =>
            {
                count.one_output_selects += 1;
            }
            super::instr::Instr::CapTable(_) => count.cap_tables += 1,
            _ => {}
        }
    }
    count.front_reads = before
        .iter()
        .zip(reads)
        .map(|(was, now)| now - was)
        .collect();
    count
}

/// The instructions a count-pass builder holds at most before it counts and
/// drops them ([`WhirBlockPlan::count_closed_block_parts`]).
const COUNT_CHUNK: usize = 1 << 13;

/// The program a pass over a plan's parts covers
/// ([`WhirBlockPlan::parts_of`]): the closed block program, one leaf over
/// every group with the bus closed, or range leaf `k`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PartsOf {
    Closed,
    Leaf(usize),
}

/// A later part of a program emitted alone ([`WhirBlockPlan::emit_part_alone`]).
#[derive(Clone, Copy)]
pub(crate) enum PartAlone<'a> {
    Group(usize),
    Tail(&'a [(Ext, Ext)]),
}

/// What [`WhirBlockPlan::emit_part_alone`] returns: the sealed part (no
/// instruction when folded), its folder, a group's bus fractions, and the
/// addresses and arena lengths at its end.
pub(crate) struct PartAloneOut {
    pub(crate) piece: super::pieces::SealedPiece,
    pub(crate) folder: Option<super::builder::BuilderFolder>,
    pub(crate) outputs: Vec<(Ext, Ext)>,
    pub(crate) num_addrs: u64,
    pub(crate) arena_lens: Vec<u32>,
}

/// A part of the closed block program ([`WhirBlockPlan::emit_closed_block_parts`]).
#[cfg(test)]
pub(crate) enum ClosedPart<'a> {
    /// The front: every group's roots and answers, the statement, `z, α, β`.
    Front,
    /// A group, with its bus fractions' cells.
    Group { outputs: &'a [(Ext, Ext)] },
    /// The shares, the closure and the publishes.
    Tail,
}

/// What a leaf's front leaves every group and the tail: its cells
/// ([`Front`]), the leaf's arena and the first page's index.
pub(crate) struct LeafFront {
    front: Front,
    arena: super::instr::ArenaId,
    first_page: usize,
}

/// A leaf over `groups`, the carrier when `carrier`: [`emit_leaf`]'s body, which
/// [`chip_loads_by_emission`] also runs over one group or none, marking where
/// the parts end. The front ([`emit_leaf_front`]), each group on its fork
/// ([`emit_leaf_group`]), then the tail ([`emit_leaf_tail`]).
fn emit_leaf_over(
    b: &mut LfmBuilder,
    plan: &WhirBlockPlan,
    groups: &[usize],
    carrier: bool,
    closed: bool,
    checks: LeafChecks,
    marks: Option<&mut LeafMarks>,
) -> Result<(), String> {
    emit_leaf_body(b, plan, groups, carrier, closed, checks, marks).map(drop)
}

/// [`emit_leaf_over`], returning the leaf's front (its root and answer
/// cells), which a closed range's leaf publishes from
/// ([`WhirBlockPlan::closed_range_program`]).
fn emit_leaf_body(
    b: &mut LfmBuilder,
    plan: &WhirBlockPlan,
    groups: &[usize],
    carrier: bool,
    closed: bool,
    checks: LeafChecks,
    mut marks: Option<&mut LeafMarks>,
) -> Result<LeafFront, String> {
    let mut at = 0u32;
    let front = emit_leaf_front(b, plan, &mut at)?;
    if let Some(m) = marks.as_deref_mut() {
        m.front = b.instrs().len();
        m.arena_ends.push(at);
    }
    super::verify_stamps::mark_part_end(b.emitted());
    let mut outputs: Vec<(Ext, Ext)> = Vec::new();
    for &g in groups {
        outputs.extend(emit_leaf_group(b, plan, &front, g, checks, &mut at)?);
        if let Some(m) = marks.as_deref_mut() {
            m.arena_ends.push(at);
        }
        super::verify_stamps::mark_part_end(b.emitted());
    }
    emit_leaf_tail(
        b, plan, &front, &outputs, carrier, closed, checks, at, marks,
    );
    Ok(front)
}

/// A leaf's front ([`emit_front`]) on the leaf's arena, its hints from `at`.
fn emit_leaf_front(
    b: &mut LfmBuilder,
    plan: &WhirBlockPlan,
    at: &mut u32,
) -> Result<LeafFront, String> {
    let first_page = first_page_index(&plan.frame.airs).map_err(|e| format!("{e:?}"))?;
    let arena = b.declare_arena(0);
    let front = emit_front(b, plan, arena, at);
    Ok(LeafFront {
        front,
        arena,
        first_page,
    })
}

/// Group `g` of a leaf, on its fork of the front's transcript: its challenge
/// powers, its local argue when it has one, its argue, its opening against
/// its own carried roots and its prepared stack's; its hints from `at`.
/// Returns its bus shares' fractions.
fn emit_leaf_group(
    b: &mut LfmBuilder,
    plan: &WhirBlockPlan,
    front: &LeafFront,
    g: usize,
    checks: LeafChecks,
    at: &mut u32,
) -> Result<Vec<(Ext, Ext)>, String> {
    let frame = &plan.frame;
    let config = &frame.config;
    let refs = frame.airs.air_refs();
    let first_page = front.first_page;
    let arena = front.arena;
    let Front {
        carried,
        answers,
        z,
        alpha,
        beta,
        ..
    } = &front.front;
    let (z, alpha, beta) = (*z, *alpha, *beta);
    let tables = &plan.groups[g];
    let owned = Shapes::build(&refs, &frame.shapes, tables)?;
    let shapes = owned.table_shapes();
    let routes: Vec<Route> = tables
        .iter()
        .map(|&t| route_of(plan, refs[t], t, first_page))
        .collect::<Result<_, _>>()?;
    // BITWISE's closed form ([`super::preprocessed::emit_bitwise_preprocessed`])
    // takes its fixed height alone. The frame refuses any other height
    // first (`block_whir::check_bitwise_height`); this keeps the leaf's
    // refusal an error, not the emitter's assertion, if that ever moves.
    if let Some(shape) = routes
        .iter()
        .zip(&shapes)
        .find(|(route, shape)| {
            matches!(route, Route::Bitwise) && shape.num_vars != crate::tables::bitwise::NUM_VARS
        })
        .map(|(_, shape)| shape)
    {
        return Err(format!(
            "group {g}: BITWISE at 2^{} rows — its table is 2^{}",
            shape.num_vars,
            crate::tables::bitwise::NUM_VARS
        ));
    }
    if let Some(shape) = routes
        .iter()
        .zip(&shapes)
        .find(|(route, shape)| {
            matches!(route, Route::JumpdestStep)
                && shape.num_vars != super::preprocessed::JUMPDEST_STEP_VARS
        })
        .map(|(_, shape)| shape)
    {
        return Err(format!(
            "group {g}: JUMPDEST_STEP at 2^{} rows — its table is 2^{}",
            shape.num_vars,
            super::preprocessed::JUMPDEST_STEP_VARS
        ));
    }
    if let Some(shape) = routes
        .iter()
        .zip(&shapes)
        .find(|(route, shape)| {
            matches!(route, Route::LocalBytes)
                && shape.num_vars != crate::tables::local_bytes::LOG_ROWS
        })
        .map(|(_, shape)| shape)
    {
        return Err(format!(
            "group {g}: LOCAL_BYTES at 2^{} rows — its table is 2^{}",
            shape.num_vars,
            crate::tables::local_bytes::LOG_ROWS
        ));
    }
    let views: Vec<Vec<&[FE]>> = routes.iter().map(Route::view).collect();
    let plans: Vec<PreprocessedPlan<'_>> = routes
        .iter()
        .zip(&views)
        .enumerate()
        .map(|(index, (route, view))| preprocessed_plan(route, view, shapes[index].num_vars))
        .collect();
    let slots: Vec<&[usize]> = owned.layouts.iter().map(|l| l.slot_of()).collect();
    let ladder_len = shapes
        .iter()
        .map(|shape| super::whir_bus::alpha_powers_read(shape.bus))
        .max()
        .unwrap_or(1);
    let ladder = super::whir_poly::emit_challenge_powers(b, alpha, ladder_len);

    let layout = &frame.stack_layouts[g];
    let dw = plan.digest_words();
    let root_at = plan.root_start(g);
    let answer_at = plan.answer_start(g);
    let trees = plan.trees(layout);
    let group_roots = &carried[dw * root_at..dw * (root_at + trees.len())];
    // A group under local lookups argues its local class first, on its
    // own transcript: its commit-time one, continued.
    let planning = batched_cap(config)?;
    let local = match (&plan.local, plan.local_classes(g)) {
        (Some(local), Some(classes)) => Some(emit_local_argue(
            b,
            plan,
            g,
            local,
            classes.clone(),
            planning,
            group_roots,
            &answers[answer_at..answer_at + layout.num_polys()],
            arena,
            at,
        )?),
        _ => None,
    };

    let mut fork = front.front.transcript.clone();
    fork.absorb_const_bytes(&(g as u64).to_le_bytes());
    // The local argue's state, before anything else on the fork: it binds
    // the local argue into the group's global one.
    let state_first = local_state_first();
    if let Some(local) = &local
        && state_first
    {
        fork.absorb_root(b, local.state);
    }
    let argue_plan = owned.argue_plan(planning);
    let walk = match &local {
        Some(local) => {
            let store = super::whir_batch::hint_batched_classed(
                b,
                arena,
                at,
                &shapes,
                &argue_plan,
                &local.classes.global.plan,
                planning.ladder(),
            );
            let alpha_powers = super::whir_poly::emit_challenge_powers(
                b,
                local.alpha,
                local
                    .classes
                    .local
                    .buses
                    .iter()
                    .map(|bus| super::whir_bus::alpha_powers_read(bus))
                    .max()
                    .unwrap_or(1),
            );
            super::whir_batch::emit_batched_walk_classed(
                b,
                &mut fork,
                &store,
                &shapes,
                &argue_plan,
                &local.classes.global,
                &super::whir_batch::LocalPairs {
                    claims: &local.claims,
                    class: &local.classes.local,
                    z: local.z,
                    alpha_powers: &alpha_powers,
                },
                planning.ladder(),
                &plans,
                &slots,
                z,
                &ladder,
                beta,
            )
        }
        // The group's tables in one batched argue, its bins the host's.
        None => {
            let store = super::whir_batch::hint_batched_shaped(
                b,
                arena,
                at,
                &shapes,
                &argue_plan,
                planning.ladder(),
            );
            super::whir_batch::emit_batched_walk(
                b,
                &mut fork,
                &store,
                &shapes,
                &argue_plan,
                planning.ladder(),
                &plans,
                &slots,
                z,
                &ladder,
                beta,
            )
        }
    };

    if let Some(local) = &local
        && local_fault!(LocalStateLast)
    {
        fork.absorb_root(b, local.state);
    }

    // The group's opening, against its own carried roots, its answers
    // carried at its own commit-time point — the front's root and answer
    // cells, never a second copy. A local group drew its point before its
    // local argue, from the same transcript.
    let point = match local {
        Some(local) => local.point,
        None => emit_commit_ood_point(
            b,
            &stark::multilinear_block::commit_ood_prefix(plan.commit_label(g), layout, config),
            group_roots,
            layout.n_stack(),
            layout.n_stack() + config.log_blowup,
        ),
    };
    #[cfg(test)]
    let fresh: Vec<Ext> = match ood_faults::get() {
        ood_faults::Fault::FreshAnswerHint => (0..layout.num_polys())
            .map(|_| {
                let cell = b.hint_word(arena, *at);
                *at += 1;
                cell.as_ext()
            })
            .collect(),
        _ => Vec::new(),
    };
    #[cfg(test)]
    let group_answers: &[Ext] = if fresh.is_empty() {
        &answers[answer_at..answer_at + layout.num_polys()]
    } else {
        &fresh
    };
    #[cfg(not(test))]
    let group_answers: &[Ext] = &answers[answer_at..answer_at + layout.num_polys()];
    let chain = plan.chain_shape(layout.n_stack());
    let held = hint_group_chains_shaped(b, arena, at, layout.num_polys(), &chain);
    let openings: Vec<_> = held
        .storage
        .iter()
        .map(super::whir_chain::RoundStorage::openings)
        .collect();
    let rounds: Vec<Vec<super::whir_chain::ChainRoundWires<'_>>> = held
        .storage
        .iter()
        .zip(&openings)
        .map(|(chain, (current, next))| chain.wires(current, next))
        .collect();
    // Each chain against its run's slice of the carried roots: tree `p` of
    // a run is checked against the root at `root_at` plus the tree's
    // index, a program constant — one root for a joint run.
    let chains: Vec<StackedChainWires<'_>> = held
        .runs
        .iter()
        .enumerate()
        .map(|(i, run)| {
            let at = run_trees(&trees, run);
            StackedChainWires {
                rounds: &rounds[i],
                roots: &carried[dw * (root_at + at.start)..dw * (root_at + at.end)],
                final_value: held.finals[i],
            }
        })
        .collect();
    #[cfg(test)]
    let verify_opening = checks.opening;
    #[cfg(not(test))]
    let verify_opening = true;
    if verify_opening {
        emit_group_walk_chains(
            b,
            &mut fork,
            &[GroupChainWires {
                layout,
                chains: &chains,
                shape: &chain,
                domain: &frame.domains[g],
                ood: Some(OodWires {
                    point: &point,
                    answers: group_answers,
                }),
            }],
            &[tables.len()],
            &walk,
        );
    }

    // Its prepared stack, against the derived roots: each table's block at
    // that table's point.
    for p in plan.prepared.iter().filter(|p| p.group == g) {
        let shape = plan.chain_shape(p.layout.n_stack());
        let held = hint_group_chains_shaped(b, arena, at, p.layout.num_polys(), &shape);
        let roots: Vec<Cell> = p
            .roots
            .iter()
            .flat_map(|root| super::proof_arena::commitment_words_for(root, plan.wrap_hash()))
            .map(|word| b.digest_const(word).as_cell())
            .collect();
        let openings: Vec<_> = held
            .storage
            .iter()
            .map(super::whir_chain::RoundStorage::openings)
            .collect();
        let rounds: Vec<Vec<super::whir_chain::ChainRoundWires<'_>>> = held
            .storage
            .iter()
            .zip(&openings)
            .map(|(chain, (current, next))| chain.wires(current, next))
            .collect();
        let prepared_trees = plan.trees(&p.layout);
        let chains: Vec<StackedChainWires<'_>> = held
            .runs
            .iter()
            .enumerate()
            .map(|(i, run)| {
                let at = run_trees(&prepared_trees, run);
                StackedChainWires {
                    rounds: &rounds[i],
                    roots: &roots[dw * at.start..dw * at.end],
                    final_value: held.finals[i],
                }
            })
            .collect();
        if !checks.prepared {
            continue;
        }
        let mut points: Vec<&[Ext]> = Vec::new();
        let mut values: Vec<Ext> = Vec::new();
        for &(slot, _, n) in &p.tables {
            let column_at = walk.column_at(slot);
            points.extend(std::iter::repeat_n(walk.points[slot].as_slice(), n));
            values.extend_from_slice(&walk.values[column_at..column_at + n]);
        }
        // Prepared roots carry no answers: the verifier derives them, so
        // each is a codeword.
        super::whir_stacked::emit_stacked_verify_chains(
            b, &mut fork, &p.layout, &chains, &points, &values, None, &shape, &p.domain,
        );
    }
    Ok(walk.outputs.to_vec())
}

/// A leaf's tail after its groups: the sum of its shares `p · (1/q)`, less the
/// COMMIT-bus target on the carrier, asserted zero when `closed`, then the
/// publishes in `BlockLayout::child`'s order; the arena's length `at`.
#[allow(clippy::too_many_arguments)]
fn emit_leaf_tail(
    b: &mut LfmBuilder,
    plan: &WhirBlockPlan,
    front: &LeafFront,
    outputs: &[(Ext, Ext)],
    carrier: bool,
    closed: bool,
    checks: LeafChecks,
    at: u32,
    marks: Option<&mut LeafMarks>,
) {
    let Front {
        z, alpha, state, ..
    } = &front.front;
    let (z, alpha) = (*z, *alpha);
    let arena = front.arena;
    // ---- 3. the leaf's share of the bus: Σ p/q, less the COMMIT-bus target on
    // the carrier (commits are indexed from 0 in a block).
    let mut sum: Option<Ext> = None;
    for (p, q) in outputs {
        let share = emit_share(b, *p, *q);
        sum = Some(match sum {
            None => share,
            Some(running) => b.eadd(running, share),
        });
    }
    if let Some(m) = marks {
        m.shares = b.instrs().len();
    }
    let mut sum = sum.unwrap_or_else(|| b.ext_const(&FEE::zero()));
    if carrier && checks.target {
        let target = emit_expected(b, &plan.public_output, plan.commit_start, z, alpha);
        sum = b.esub(sum, target);
    }
    // A closed leaf holds every table's share: the bus is closed here, as the
    // top asserts it over its children's.
    if closed {
        let zero = b.ext_const(&FEE::zero());
        b.assert_eq_ext(sum, zero);
    }

    // ---- the publishes, in `BlockLayout::child`'s order (the top's when
    // closed: no sum).
    for word in id_words(&plan.id) {
        let cell = b.digest_const(word).as_cell();
        b.public(cell);
    }
    for cell in state.iter() {
        b.public(*cell);
    }
    for half in out_halves(&plan.public_output) {
        let felt = b.felt_const(half);
        b.public(felt.as_cell());
    }
    if !closed {
        b.public(sum.as_cell());
    }
    b.set_arena_len(arena, at);
}

// ================================ the arena ===============================

/// Leaf `k`'s arena from the block proof — the witness — in the order
/// [`emit_block_leaf`] hints it. Refuses a proof whose argument does not have
/// the shapes the plan derived (a count the leaf would misread).
pub fn block_leaf_arena(
    plan: &WhirBlockPlan,
    proof: &BlockWhirProof,
    k: usize,
) -> Result<Vec<Vec<LfmWord>>, String> {
    let groups = block_leaf_groups(plan, proof, k)?;
    Ok(leaf_arena_under(
        &proof.proof.roots,
        &proof.commit_ood,
        groups,
        plan.wrap_hash(),
    ))
}

/// Leaf `k`'s groups' words from the block proof, in the leaf's group order
/// ([`group_arena_words`] each): [`block_leaf_arena`]'s arena is the roots and
/// their commit-time answers, then these. Refuses what it refuses.
pub fn block_leaf_groups(
    plan: &WhirBlockPlan,
    proof: &BlockWhirProof,
    k: usize,
) -> Result<Vec<Vec<LfmWord>>, String> {
    // The plan's format decides whether a proof carries local argues, never
    // the proof: the other kind is refused.
    let local = match (plan.local.is_some(), proof.local.as_slice()) {
        (true, argues) if argues.len() == plan.groups.len() => Some(argues),
        (false, []) => None,
        (true, other) => {
            return Err(format!(
                "a plan under local lookups over a proof carrying {} local argues for {} groups",
                other.len(),
                plan.groups.len()
            ));
        }
        (false, _) => {
            return Err("a proof carrying local argues under a plan without local lookups".into());
        }
    };
    let mut groups = Vec::with_capacity(plan.partition.leaf(k).len());
    for &g in plan.partition.leaf(k) {
        let prepared = match plan.prepared.iter().position(|p| p.group == g) {
            Some(index) => Some(
                proof
                    .prepared
                    .get(index)
                    .ok_or("the proof is short of prepared openings")?,
            ),
            None => None,
        };
        let opening = proof
            .proof
            .columns
            .get(g)
            .ok_or("the proof is short of openings")?;
        groups.push(group_arena_words(
            plan,
            g,
            proof.argues.get(g),
            local.map(|argues| &argues[g]),
            opening,
            prepared,
        )?);
    }
    let polys: usize = plan
        .frame
        .stack_layouts
        .iter()
        .map(StackedLayout::num_polys)
        .sum();
    if proof.commit_ood.len() != polys {
        return Err(format!(
            "the proof carries {} commit-time answers for {} stacked polynomials",
            proof.commit_ood.len(),
            polys
        ));
    }
    Ok(groups)
}

/// Test only: the arena of [`WhirBlockPlan::first_groups_program_marked`]'s
/// program over `k` groups: the front (every root and its commit-time
/// answers, as leaf 0's), then the first `k` groups' words.
#[cfg(test)]
pub(crate) fn first_groups_arena(
    plan: &WhirBlockPlan,
    proof: &BlockWhirProof,
    k: usize,
) -> Result<Vec<Vec<LfmWord>>, String> {
    plan.first_groups(k)?;
    let mut groups = block_leaf_groups(plan, proof, 0)?;
    groups.truncate(k);
    Ok(leaf_arena_under(
        &proof.proof.roots,
        &proof.commit_ood,
        groups,
        plan.wrap_hash(),
    ))
}

/// Test only: the host's sum of `p/q` over the first `k` groups' bus outputs,
/// read from the base proof as its verifier reads them (each batched argue's),
/// as one published word: what
/// [`WhirBlockPlan::first_groups_program_marked`]'s program publishes last.
#[cfg(test)]
pub(crate) fn first_groups_bus_sum(
    plan: &WhirBlockPlan,
    proof: &BlockWhirProof,
    k: usize,
) -> Result<LfmWord, String> {
    use stark::multilinear_table::contribution;
    let mut sum = FEE::zero();
    for &g in plan.first_groups(k)? {
        let outputs = &proof
            .argues
            .get(g)
            .ok_or("the proof is short of batched argues")?
            .bus_outputs;
        for output in outputs {
            sum += contribution(output).ok_or(format!("group {g}: a bus denominator is zero"))?;
        }
    }
    Ok(super::word::ext_word(&sum))
}

/// The block leaf arena under `hash`: each root its digest width in words
/// (`proof_arena::commitment_words_for`).
pub fn leaf_arena_under(
    roots: &[Commitment],
    answers: &[FEE],
    groups: Vec<Vec<LfmWord>>,
    hash: super::edsl::WrapHash,
) -> Vec<Vec<LfmWord>> {
    let mut words: Vec<LfmWord> = roots
        .iter()
        .flat_map(|root| super::proof_arena::commitment_words_for(root, hash))
        .collect();
    words.extend(answers.iter().map(super::word::ext_word));
    for group in groups {
        words.extend(group);
    }
    vec![words]
}

/// Group `g`'s words of a leaf's arena, from its share of the proof alone: its
/// local argue (under local lookups, a group that argues them) then its
/// batched argue, its opening and
/// its prepared opening. A group's words depend on nothing else, so a leaf can
/// be fed each group as phase B finishes it. Refuses the shapes the plan does
/// not derive, as [`block_leaf_arena`] does: under local lookups a local
/// group's local argue of the plan's shape, an empty one (or none, as phase B
/// hands a group over) for any other group; none at all without them.
pub fn group_arena_words(
    plan: &WhirBlockPlan,
    g: usize,
    argue: Option<&stark::multilinear_table::BatchedArgue<GoldilocksExtension>>,
    local: Option<&stark::multilinear_table::batched::LocalArgue<GoldilocksExtension>>,
    opening: &multilinear::stacked_eval::StackedProof<GoldilocksField, GoldilocksExtension>,
    prepared: Option<
        &multilinear::stacked_eval::StackedProof<GoldilocksField, GoldilocksExtension>,
    >,
) -> Result<Vec<LfmWord>, String> {
    let frame = &plan.frame;
    let refs = frame.airs.air_refs();
    let group_tables = plan.groups.get(g).ok_or("a group the plan does not hold")?;
    let owned = Shapes::build(&refs, &frame.shapes, group_tables)?;
    let mut words = Vec::new();
    let planning = batched_cap(&frame.config)?;
    let argue = argue.ok_or("the proof is short of batched argues")?;
    let shapes = owned.table_shapes();
    // A local group's local argue first, then its global class's
    // argue; any other group argues as today, with an empty local
    // argue under local lookups.
    let global_plan = match (&plan.local, local) {
        (None, None) => None,
        (None, Some(_)) => {
            return Err(format!(
                "group {g} carries a local argue under a plan without local lookups"
            ));
        }
        // A group's share as phase B hands it over carries no local
        // argue for a group that argues no local lookup.
        (Some(_), None) if plan.local_classes(g).is_none() => None,
        (Some(_), None) => {
            return Err(format!(
                "group {g} argues local lookups and carries no local argue"
            ));
        }
        (Some(_), Some(local)) if plan.local_classes(g).is_some() => {
            let classes = plan.local_classes(g).expect("a local group's classes");
            let expected = super::whir_batch::local_words(&classes.local.plan, planning.ladder());
            if local.bus_outputs.len() != classes.local.plan.trees()
                || local.gkr.len() != classes.local.plan.bins.len()
            {
                return Err(format!(
                    "group {g}'s local argue carries {} trees and {} ladders, its plan {} and {}",
                    local.bus_outputs.len(),
                    local.gkr.len(),
                    classes.local.plan.trees(),
                    classes.local.plan.bins.len()
                ));
            }
            super::whir_batch::push_local_words(&mut words, local);
            if words.len() != expected {
                return Err(format!(
                    "group {g}'s local argue carries {} words, its plan {expected}",
                    words.len()
                ));
            }
            Some(classes.global.plan.clone())
        }
        (Some(_), Some(local)) => {
            if !local.is_empty() {
                return Err(format!(
                    "group {g} argues no local lookup and carries a local argue"
                ));
            }
            None
        }
    };
    let before = words.len();
    let argue_plan = owned.argue_plan(planning);
    let expected = super::whir_batch::batched_words_classed(
        &shapes,
        &argue_plan,
        global_plan.as_ref().unwrap_or(&argue_plan),
        planning.ladder(),
    );
    super::whir_batch::push_batched_words(&mut words, argue);
    if words.len() - before != expected {
        return Err(format!(
            "group {g}'s batched argue carries {} words, its shapes {expected}",
            words.len() - before
        ));
    }
    let layout = &frame.stack_layouts[g];
    let chain = plan.chain_shape(layout.n_stack());
    push_chains(&mut words, opening, layout.num_polys(), &chain)?;
    let mut planned = plan.prepared.iter().filter(|p| p.group == g);
    match (planned.next(), prepared) {
        (Some(p), Some(opening)) => {
            let shape = plan.chain_shape(p.layout.n_stack());
            push_chains(&mut words, opening, p.layout.num_polys(), &shape)?;
        }
        (Some(_), None) => return Err("the proof is short of prepared openings".to_string()),
        (None, Some(_)) => return Err(format!("a prepared opening for group {g}, which has none")),
        (None, None) => {}
    }
    if planned.next().is_some() {
        return Err(format!("group {g} plans more than one prepared stack"));
    }
    Ok(words)
}

/// One opening's chains: per chain (a run of [`ChainShape::chains`]) its final
/// value, then its rounds at the run's shape.
pub(crate) fn push_chains(
    words: &mut Vec<LfmWord>,
    opening: &multilinear::stacked_eval::StackedProof<GoldilocksField, GoldilocksExtension>,
    polys: usize,
    shape: &ChainShape,
) -> Result<(), String> {
    let runs = shape.chains(polys);
    if opening.polys.len() != runs.len() {
        return Err(format!(
            "an opening of {} chains where the layout's {polys} polynomials take {}",
            opening.polys.len(),
            runs.len()
        ));
    }
    for (chain, run) in opening.polys.iter().zip(&runs) {
        let shape = shape.run(run.len());
        words.push(super::word::ext_word(&chain.final_value));
        let before = words.len();
        super::whir_chain::try_push_round_words(words, &shape, chain)?;
        if words.len() - before != super::whir_chain::RoundStorage::words(&shape) as usize {
            return Err("a chain whose rounds are not its shape's".to_string());
        }
    }
    Ok(())
}

/// Where a plan's prepared roots come from.
pub(crate) enum PreparedRootsFrom<'a> {
    /// Committed by the derivation itself, on the host ([`commit_prepared`]).
    Commit,
    /// Use or capture roots through the verifier's key path.
    Verifier(KeyMode<'a>),
    /// The prover's own.
    Given(&'a [(usize, Vec<Commitment>)]),
}

impl<'a> From<Option<&'a [(usize, Vec<Commitment>)]>> for PreparedRootsFrom<'a> {
    fn from(roots: Option<&'a [(usize, Vec<Commitment>)]>) -> Self {
        roots.map_or(Self::Commit, Self::Given)
    }
}

/// `work(0..n)`, in order: on the plan's threads (rayon, with the `parallel`
/// feature), or on this thread without it and under the tests, which hold a
/// test's thread-local faults.
fn on_plan_threads<T: Send>(
    n: usize,
    work: impl Fn(usize) -> Result<T, String> + Sync + Send,
) -> Result<Vec<T>, String> {
    #[cfg(any(test, not(feature = "parallel")))]
    {
        (0..n).map(work).collect()
    }
    #[cfg(all(not(test), feature = "parallel"))]
    {
        use rayon::prelude::*;
        (0..n).into_par_iter().map(work).collect()
    }
}

/// Where the roots came from, and cache changes pending acceptance.
enum PendingRoot {
    Hit(Weak<KeptRoots>),
    Fresh(Arc<KeptRoots>),
    Key,
}

/// Use a trusted key entry, reuse a fully matching cache entry, or commit
/// on the host. Only host-derived roots enter the process cache.
fn commit_prepared(
    stack: PreparedGroup<TableInput<'_>>,
    shapes: &[(usize, usize)],
    frame: &BlockFrame,
    key: &mut KeyMode<'_>,
) -> Result<(Vec<Commitment>, Option<PendingRoot>), crate::Error> {
    let inputs = StackInputs {
        tag: Cow::Borrowed(&frame.tag),
        config: frame.config,
        tables: stack
            .tables
            .iter()
            .map(|(_, _, table)| table.clone())
            .collect(),
    };
    let elf = frame.decoded.elf();
    let bytes = inputs.bytes(elf);
    let cacheable = keep_roots() && bytes <= KEPT_BYTES;
    let resident = || {
        if !cacheable {
            return None;
        }
        let entry = with_kept_roots(|cache| cache.find(elf, &inputs))?;
        Some((
            entry.roots.clone(),
            Some(PendingRoot::Hit(Arc::downgrade(&entry))),
        ))
    };
    if matches!(key, KeyMode::Host)
        && let Some(hit) = resident()
    {
        return Ok(hit);
    }

    let airs = frame.airs.air_refs();
    let stack = stack.into_stack(|air, input| input.columns(airs[air]))?;
    if stack.shapes() != shapes {
        return Err(crate::Error::Prover(
            "prepared column shapes differ from their inputs".into(),
        ));
    }

    // Key-file reads and captures need the legacy column digest. Reads give
    // the trusted file priority over resident roots.
    let digest = (!matches!(key, KeyMode::Host))
        .then(|| stack_digest(&inputs.config, shapes, &stack.columns));
    if let (KeyMode::Read(key), Some(digest)) = (&*key, digest) {
        if let Some(roots) = key.roots(&digest) {
            return Ok((roots.to_vec(), Some(PendingRoot::Key)));
        }
        if let Some(hit) = resident() {
            return Ok(hit);
        }
    }
    let roots = crate::block_whir::commit_group_on_host(stack, &inputs.config)?.roots;
    let pending = cacheable.then(|| {
        PendingRoot::Fresh(Arc::new(KeptRoots {
            elf: elf.clone(),
            inputs: inputs.into_owned(),
            roots: roots.clone(),
            bytes,
        }))
    });
    if let (KeyMode::Capture(entries), Some(digest)) = (key, digest) {
        entries.insert(*digest.as_bytes(), roots.clone());
    }
    Ok((roots, pending))
}

/// Hash the config and shapes structurally, then batch the canonical field
/// encodings. The Rust Hash encoding can differ by platform or toolchain.
/// Bind the native integer representation so another platform's encoding
/// can only miss the key lookup.
pub(super) fn stack_digest(
    config: &ChainConfig,
    shapes: &[(usize, usize)],
    columns: &[Mle<GoldilocksField>],
) -> blake3::Hash {
    struct Blake3Hasher(blake3::Hasher);

    impl Hasher for Blake3Hasher {
        fn write(&mut self, bytes: &[u8]) {
            self.0.update(bytes);
        }

        fn finish(&self) -> u64 {
            u64::from_le_bytes(*self.0.finalize().as_bytes().first_chunk::<8>().unwrap())
        }
    }

    let mut hash = Blake3Hasher(blake3::Hasher::new());
    hash.write(&[size_of::<usize>() as u8]);
    hash.write(&1u16.to_ne_bytes());
    config.hash(&mut hash);
    shapes.hash(&mut hash);
    columns.len().hash(&mut hash);
    let mut buffer = [0u8; 8192];
    for column in columns {
        column.num_vars().hash(&mut hash);
        column.len().hash(&mut hash);
        for values in column.evals().chunks(buffer.len() / size_of::<u64>()) {
            let bytes = &mut buffer[..std::mem::size_of_val(values)];
            for (out, value) in bytes.chunks_exact_mut(size_of::<u64>()).zip(values) {
                out.copy_from_slice(&GoldilocksField::canonical(value.value()).to_le_bytes());
            }
            hash.write(bytes);
        }
    }
    hash.0.finalize()
}

/// Everything besides the ELF that determines the host commitment. The
/// order and prefixes of these tables determine the layout of the columns.
#[derive(PartialEq, Eq)]
struct StackInputs<'a> {
    tag: Cow<'a, [u8]>,
    config: ChainConfig,
    tables: Vec<TableInput<'a>>,
}

impl StackInputs<'_> {
    fn bytes(&self, elf: &[u8]) -> usize {
        let pages: usize = self
            .tables
            .iter()
            .map(|table| match table {
                TableInput::Decode { .. } => 0,
                TableInput::Page { config, .. } => config.init_values.as_ref().map_or(0, Vec::len),
            })
            .sum();
        elf.len() + pages
    }

    fn into_owned(self) -> StackInputs<'static> {
        StackInputs {
            tag: Cow::Owned(self.tag.into_owned()),
            config: self.config,
            tables: self
                .tables
                .into_iter()
                .map(TableInput::into_owned)
                .collect(),
        }
    }
}

/// One prepared stack's host-committed roots and full inputs. The key compares
/// the format tag and the full ChainConfig used by the commitment. DECODE
/// reads only the ELF, and each prepared page reads only its PageConfig.
struct KeptRoots {
    elf: Arc<[u8]>,
    inputs: StackInputs<'static>,
    roots: Vec<Commitment>,
    bytes: usize,
}

impl KeptRoots {
    fn matches(&self, elf: &[u8], inputs: &StackInputs<'_>) -> bool {
        self.inputs == *inputs && self.elf.as_ref() == elf
    }
}

/// The stack count and total ELF and page bytes allowed in either the
/// process cache or one verifier plan's pending entries. Charge each entry
/// for the full ELF even when several stacks share it.
const KEPT_STACKS: usize = 32;
const KEPT_BYTES: usize = 1 << 30;

#[derive(Default)]
struct KeptRootEntries {
    lru: VecDeque<Arc<KeptRoots>>,
    bytes: usize,
}

impl KeptRootEntries {
    /// Return evicted entries so the caller can free them outside the lock.
    fn insert(&mut self, entry: &Arc<KeptRoots>, byte_limit: usize) -> Vec<Arc<KeptRoots>> {
        // Concurrent misses can offer the same stack for admission.
        if entry.bytes > byte_limit
            || self
                .lru
                .iter()
                .any(|kept| kept.matches(&entry.elf, &entry.inputs))
        {
            return Vec::new();
        }
        let mut evicted = Vec::new();
        while self.lru.len() >= KEPT_STACKS || self.bytes > byte_limit - entry.bytes {
            let oldest = self.lru.pop_front().expect("an entry to evict");
            self.bytes -= oldest.bytes;
            evicted.push(oldest);
        }
        self.bytes += entry.bytes;
        self.lru.push_back(entry.clone());
        evicted
    }
}

struct KeptRootsCache {
    entries: Mutex<KeptRootEntries>,
    byte_limit: usize,
}

impl KeptRootsCache {
    fn new(byte_limit: usize) -> Self {
        Self {
            entries: Mutex::new(KeptRootEntries::default()),
            byte_limit,
        }
    }

    fn find(&self, elf: &[u8], inputs: &StackInputs<'_>) -> Option<Arc<KeptRoots>> {
        // Pin the bounded set of candidates and compare the bytes outside the lock.
        let candidates = self.entries.lock().ok()?.lru.clone();
        candidates
            .into_iter()
            .rev()
            .find(|entry| entry.matches(elf, inputs))
    }

    fn refresh(&self, entry: &Arc<KeptRoots>) {
        if let Ok(mut kept) = self.entries.lock()
            && let Some(at) = kept
                .lru
                .iter()
                .position(|current| Arc::ptr_eq(current, entry))
        {
            let current = kept.lru.remove(at).expect("the entry's LRU position");
            kept.lru.push_back(current);
        }
    }

    fn keep(&self, entry: &Arc<KeptRoots>) {
        if entry.bytes > self.byte_limit {
            return;
        }
        let evicted = self
            .entries
            .lock()
            .ok()
            .map(|mut kept| kept.insert(entry, self.byte_limit));
        drop(evicted);
    }
}

#[cfg(not(test))]
static KEPT_ROOTS: std::sync::LazyLock<KeptRootsCache> =
    std::sync::LazyLock::new(|| KeptRootsCache::new(KEPT_BYTES));

fn with_kept_roots<T>(f: impl FnOnce(&KeptRootsCache) -> T) -> T {
    #[cfg(test)]
    {
        KEPT_ROOTS.with(f)
    }
    #[cfg(not(test))]
    {
        f(&KEPT_ROOTS)
    }
}

fn keep_roots() -> bool {
    #[cfg(test)]
    {
        KEEP_ROOTS_FOR_TEST.with(std::cell::Cell::get)
    }
    #[cfg(not(test))]
    {
        true
    }
}

#[cfg(test)]
thread_local! {
    static KEPT_ROOTS: KeptRootsCache = KeptRootsCache::new(KEPT_BYTES);
    /// Tests opt in to a cache private to this thread.
    pub(crate) static KEEP_ROOTS_FOR_TEST: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(crate) fn kept_roots_for_test() -> usize {
    with_kept_roots(|cache| cache.entries.lock().expect("the kept roots").lru.len())
}

#[cfg(test)]
pub(crate) const KEPT_STACKS_FOR_TEST: usize = KEPT_STACKS;

#[cfg(test)]
#[path = "whir_block_words_tests.rs"]
pub(crate) mod words_tests;

/// The route checks' mutants ([`route_of`]), each of which a test must
/// catch: thread-local, so a test that sets one moves no other test's
/// program.
#[cfg(test)]
pub(crate) mod route_faults {
    /// One mutant; several may be on at once.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Fault {
        /// The route's column count is not held to the table's.
        NoCountCheck = 1,
        /// A page route's column height is not held to the table's.
        NoHeightCheck = 2,
        /// A private-input page takes an ELF page's route, and the reverse.
        PrivateRouteSwapped = 4,
        /// A prepared opening settles one column fewer than it covers.
        SettleOneFewer = 16,
        /// A page table's columns are checked by nothing (its route checks
        /// none).
        NoPageLeg = 32,
        /// A page block's route is not held to its table's name: it takes
        /// whatever block the plan has at that place.
        OtherPageKind = 64,
    }

    std::thread_local! {
        static FAULTS: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    }

    /// Whether `fault` is on, on this thread.
    pub(crate) fn on(fault: Fault) -> bool {
        FAULTS.with(|c| c.get() & fault as u8 != 0)
    }

    /// Runs `f` with `fault` on beside those already on, restoring the set
    /// after.
    pub(crate) fn with<R>(fault: Fault, f: impl FnOnce() -> R) -> R {
        struct Restore(u8);
        impl Drop for Restore {
            fn drop(&mut self) {
                FAULTS.with(|c| c.set(self.0));
            }
        }
        let _restore = Restore(FAULTS.with(|c| c.replace(c.get() | fault as u8)));
        f()
    }
}

/// Test only: the leaf's mutations of its commit-time answers, one at a time,
/// each of which a test must catch. Thread-local, so a test that sets one
/// moves no other test's program.
#[cfg(test)]
pub(crate) mod ood_faults {
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(crate) enum Fault {
        #[default]
        None,
        /// The front absorbs the answers after `(z, α, β)`.
        AnswersAfterDraws,
        /// The front leaves the first group's answers out of the transcript.
        SkipFirstGroupsAnswers,
        /// Each group's walk reads its answers from a fresh hint, not the
        /// front's cells.
        FreshAnswerHint,
    }

    std::thread_local! {
        static FAULT: std::cell::Cell<Fault> = const { std::cell::Cell::new(Fault::None) };
    }

    pub(crate) fn get() -> Fault {
        FAULT.with(std::cell::Cell::get)
    }

    /// Runs `f` under `fault`, restoring the previous one after.
    pub(crate) fn with<R>(fault: Fault, f: impl FnOnce() -> R) -> R {
        struct Restore(Fault);
        impl Drop for Restore {
            fn drop(&mut self) {
                FAULT.with(|c| c.set(self.0));
            }
        }
        let _restore = Restore(FAULT.with(|c| c.replace(fault)));
        f()
    }
}

/// Test only: the leaf's mutations of a group's local argue, one at a time,
/// each of which a test must catch (or, for the forgeries, each of which must
/// accept what the real check refuses). Thread-local, as [`ood_faults`].
#[cfg(test)]
pub(crate) mod local_faults {
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(crate) enum Fault {
        #[default]
        None,
        /// The leaf asserts nothing of a group's local outputs' sum.
        NoLocalBalance,
        /// The local transcript skips the group's roots: the prefix, then
        /// `z0` drawn, then the rest (the host's binding without roots).
        NoLocalRoots,
        /// The local transcript skips the group's commit-time answers.
        NoLocalAnswers,
        /// The local transcript skips the label and the digests.
        NoLocalDigests,
        /// The local transcript draws `(z_g, α_g)` before the answers, the
        /// label and the digests, and absorbs them after.
        LocalDrawsFirst,
        /// The fork does not absorb the local transcript's state.
        NoLocalState,
        /// The fork absorbs the local state last: after the group's whole
        /// batched walk (ladders, constraint phase and reductions), not
        /// before it.
        LocalStateLast,
        /// A local group's tables weighed `λ^{3t}`, today's stride.
        TodaysWeights,
        /// LOCAL_BYTES' fixed columns checked by nothing.
        NoLocalBytesRoute,
        /// LOCAL_BYTES' closed form takes OR's column in XOR's place.
        LocalBytesXorAsOr,
        /// The plan derives without the static receiver check.
        NoReceiverCheck,
        /// The local transcript reads its roots and answers from hints of
        /// its own (the group's first words), not the front's cells.
        HintedLocalCells,
        /// The class split's key leaves out the tables' digests (their
        /// families, degrees and factor counts only), so groups of one
        /// family list at different heights share one split.
        KeyWithoutDigest,
    }

    std::thread_local! {
        static FAULT: std::cell::Cell<Fault> = const { std::cell::Cell::new(Fault::None) };
    }

    pub(crate) fn get() -> Fault {
        FAULT.with(std::cell::Cell::get)
    }

    /// Runs `f` under `fault`, restoring the previous one after.
    pub(crate) fn with<R>(fault: Fault, f: impl FnOnce() -> R) -> R {
        struct Restore(Fault);
        impl Drop for Restore {
            fn drop(&mut self) {
                FAULT.with(|c| c.set(self.0));
            }
        }
        let _restore = Restore(FAULT.with(|c| c.replace(fault)));
        f()
    }
}

#[cfg(test)]
mod pack_tests {
    use multilinear::whir_chain::{ArgueFormat, ChainConfig, ChainFormat, GkrPack, GrindBits};

    /// The recursion plans a batched group by the format's GKR ladder too:
    /// a two-layer ladder is carried to the leg, never read as one layer a
    /// step.
    #[test]
    fn the_recursion_plans_by_the_formats_ladder() {
        use multilinear::whir_chain::GkrLadder;
        for ladder in [GkrLadder::Single, GkrLadder::Double] {
            let planning = super::batched_cap(&config(ArgueFormat::BATCHED.with_ladder(ladder)))
                .expect("batched");
            assert_eq!(planning.ladder(), ladder);
        }
        assert_eq!(
            super::batched_cap(&config(ArgueFormat::BATCHED.with_ladder(GkrLadder::Single))),
            super::batched_cap(&config(ArgueFormat::BATCHED))
        );
    }

    fn config(argue: ArgueFormat) -> ChainConfig {
        ChainConfig {
            log_blowup: 1,
            log_folding: 1,
            num_queries: 1,
            grind: GrindBits::default(),
            format: ChainFormat {
                argue,
                ..ChainFormat::DEFAULT
            },
        }
    }

    /// ★ The in-guest verifier plans a batched group by the format's two
    /// constants — its cap and its packing — and reads no other; a per-table
    /// format is refused by name.
    #[test]
    fn the_recursion_plans_by_the_formats_cap_and_packing() {
        let production = super::batched_cap(&config(ArgueFormat::BATCHED)).expect("batched");
        assert_eq!(
            production,
            super::BatchedPlanning {
                bin_log_cells: 26,
                pack: GkrPack::PRODUCTION,
                ladder: multilinear::whir_chain::GkrLadder::Single,
            }
        );
        assert_eq!(
            super::batched_cap(&config(ArgueFormat::PerTable)),
            Err(super::PER_TABLE_REFUSED.to_string())
        );
        let pack = GkrPack::Off;
        let packed = ArgueFormat::Batched {
            bin_log_cells: 26,
            pack,
            ladder: multilinear::whir_chain::GkrLadder::Single,
        };
        assert_eq!(
            super::batched_cap(&config(packed)),
            Ok(super::BatchedPlanning {
                bin_log_cells: 26,
                pack,
                ladder: multilinear::whir_chain::GkrLadder::Single,
            })
        );
    }
}
