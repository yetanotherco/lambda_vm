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
#![allow(
    clippy::needless_range_loop,
    reason = "index loops mirror the spec and walk several arrays"
)]
#![allow(
    clippy::too_many_arguments,
    reason = "PoC emitters take the transcript pieces explicitly"
)]
#![allow(
    clippy::type_complexity,
    reason = "route-2 PoC: tuple shapes kept as written"
)]
#![allow(
    dead_code,
    reason = "route-2 PoC: items kept for the staged pieces and their tests"
)]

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
    PreprocessedRoute, REGISTER_NAME, emit_absorb_roots, emit_expected, group_columns,
    hint_group_chains_shaped,
};
use super::whir_stacked::{
    OodWires, StackedChainWires, stacked_verify_cost, stacked_verify_cost_ood,
};
use super::whir_table::TableShape;
use super::whir_transcript::{SpongeEntry, WhirTranscript};
use super::word::{LfmWord, base_word};

/// The leaf that subtracts the COMMIT-bus target.
pub const CARRIER: usize = 0;

/// Words the transcript's state digest is published as ([`WhirBlockPlan::state_words`]):
/// `edsl::wrap_hash_bytes_wide`'s node-width digest, words of four `u32` lanes. Two (32 bytes)
/// at 32-byte nodes; three under `blake2b-320`, the whole 40-byte BLAKE2b-320 state (a 32-byte
/// published state would cap collisions at 128 bits).
pub(crate) const STATE_WORDS: usize = super::edsl::NODE_WORDS;

/// One table's share `p/q` of the block's bus sum, as `p · ediv(1, q)`:
/// `q · inv = 1` has no assignment for any `q = 0`, whatever `p` is — the
/// host's `contribution() = None` refusal. Never `ediv(p, q)`: XALU division
/// constrains `q · out = p`, which leaves `out` free at `p = q = 0`.
/// The value-blind body's ([`kc_body::block::emit_share`]).
pub fn emit_share(b: &mut LfmBuilder, p: Ext, q: Ext) -> Ext {
    kc_body::block::emit_share(b, p, q)
}

/// Which groups each leaf verifies: lists of group indices that together cover
/// `0..num_groups` exactly once. (The no-epoch STARK block's `BlockPartition`,
/// over groups.)
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockPartition {
    leaves: Vec<Vec<usize>>,
    num_units: usize,
}

pub(super) fn fixed_leaf_partition(
    cuts: &[usize],
    group_count: usize,
) -> Result<BlockPartition, String> {
    validate_fixed_leaf_cuts(cuts, group_count)?;
    let leaves = cuts
        .windows(2)
        .map(|pair| (pair[0]..pair[1]).collect())
        .collect();
    BlockPartition::new(leaves, group_count)
}

pub(super) fn validate_fixed_leaf_cuts(cuts: &[usize], group_count: usize) -> Result<(), String> {
    if cuts.first() != Some(&0)
        || cuts.last() != Some(&group_count)
        || cuts.len() < 3
        || cuts.windows(2).any(|pair| pair[0] >= pair[1])
    {
        return Err("fixed leaf cuts must cover the original groups once, in order".into());
    }
    Ok(())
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
    /// Tests only: today's leaf with today's interned literals (no uniform form), for the
    /// pieces tests that need a constant one part interns and a later part reads.
    #[cfg(test)]
    pub(crate) interned_literals_for_test: bool,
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
    /// The single prepared stack's v2 digest for fixed level-1 cache lookup.
    stack_v2: Option<[u8; 32]>,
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
    /// A digest of the statement, published by each range leaf or closed level:
    /// one node wide ([`crate::b2h::bind_digest`]), 40 bytes under `blake2b-320`.
    id: Commitment,
    /// Local lookups ([`BlockFormat::local_lookups`]), the deriver's own: the
    /// format's local buses and every table's digest, or `None` for a format
    /// without them. The leaf's format is the deriver's, never the proof's.
    local: Option<PlanLocal>,
    /// Route 2 (prototype): each group's ladder step capacity under the bounded counted-step form
    /// (`route2_counts::ladder_caps`: F groups), derived from the admitted statement; empty when
    /// the form is off (today's straight ladders).
    ladder_caps: Vec<Option<usize>>,
    /// Route 2, B7a (prototype): each routed group's stream, when the leaf mode is on.
    route2_leaf: Option<Route2Leaf>,
}

/// A stacked layout's `Debug` text, written without the formatter.
#[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
fn layout_text(out: &mut String, l: &multilinear::stacking::StackedLayout) {
    fn num(out: &mut String, mut n: usize) {
        let mut d = [0u8; 20];
        let mut i = d.len();
        loop {
            i -= 1;
            d[i] = b'0' + (n % 10) as u8;
            n /= 10;
            if n == 0 {
                break;
            }
        }
        d[i..].iter().for_each(|&c| out.push(char::from(c)));
    }
    out.push_str("StackedLayout { n_stack: ");
    num(out, l.n_stack());
    out.push_str(", placements: [");
    for (i, p) in l.placements().iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        for (name, n) in [
            ("Placement { poly: ", p.poly),
            (", offset: ", p.offset),
            (", num_vars: ", p.num_vars),
            (", n_stack: ", p.n_stack),
        ] {
            out.push_str(name);
            num(out, n);
        }
        out.push_str(" }");
    }
    out.push_str("], num_polys: ");
    num(out, l.num_polys());
    out.push_str(" }");
}

impl WhirBlockPlan {
    /// The base proof's opening chains as census lines of the armed recorder, if any
    /// ([`super::verify_stamps::census`]): each group's main stack, then its prepared stack when
    /// it has one, under the leaf whose program verifies them ([`Self::partition`]), each cut as
    /// that leaf cuts it ([`super::levels::chain_line`]).
    pub(crate) fn census_chains(&self) {
        use super::verify_stamps::{armed, census};
        if !armed() {
            return;
        }
        let config = &self.frame.config;
        for (leaf, groups) in self.partition.leaves().iter().enumerate() {
            for &g in groups {
                let l = &self.frame.stack_layouts[g];
                census(|| {
                    let line = super::levels::chain_line(l.num_polys(), l.n_stack(), config).1;
                    format!("CHAINS base leaf {leaf} group {g} main stack: {line}")
                });
                for p in self.prepared.iter().filter(|p| p.group == g) {
                    let l = &p.layout;
                    census(|| {
                        let line = super::levels::chain_line(l.num_polys(), l.n_stack(), config).1;
                        format!("CHAINS base leaf {leaf} group {g} prepared stack: {line}")
                    });
                }
            }
        }
    }

    /// Route 2's slot plan in one line, for the 160-bit port (piece 2): the class sequence, each
    /// group's class, opening `(h, t)`, polynomials, prepared stack roots and carried capacity, the
    /// statement's absorbed bytes `S` (its `append_bytes` calls), the roots `r` absorbed before the
    /// first draw and the FRONT counter's absolute range `S + W·r + 32·a` for the answer counts
    /// `a` of the groups' opening envelopes (`W` the node width). `None` off route 2's leaf.
    pub(crate) fn r2_plan_line(&self) -> Option<String> {
        let l = self.route2_leaf.as_ref()?;
        let w = multilinear::whir_hash::WHIR_DIGEST_BYTES;
        let s_bytes: usize = self.statement_calls.iter().map(Vec::len).sum();
        let calls = self.statement_calls.len();
        let classes: Vec<char> = l.classes.chars().collect();
        let mut groups = String::new();
        let mut roots = 0usize;
        let (mut a_lo, mut a_hi) = (0usize, 0usize);
        for g in 0..self.groups.len() {
            let class = classes.get(g).copied().unwrap_or('?');
            let (h, t) = l.openings.get(g).copied().unwrap_or((0, 0));
            let polys = self.frame.stack_layouts.get(g).map_or(0, |x| x.num_polys());
            let prepared: usize = self
                .prepared
                .iter()
                .filter(|p| p.group == g)
                .map(|p| p.roots.len())
                .sum();
            let carried = l.carried.get(g).copied().flatten();
            roots += 1 + prepared;
            // An opening envelope of `t` polynomials answers `t` values at the commit-time
            // point; a variable group (F, W, the last K, P) answers between one and `t`.
            let variable = matches!(class, 'F' | 'W' | 'P');
            a_lo += if variable { 1 } else { polys };
            a_hi += polys.max(t);
            groups.push_str(&format!(
                " {g}:{class}(h={h},t={t},polys={polys},prep={prepared},carried={carried:?})"
            ));
        }
        Some(format!(
            "R2PLAN160 node={w}B classes={} groups={} S={s_bytes}B calls={calls} r={roots} \
             a={a_lo}..={a_hi} counter={}..={} replace={} chain={} |{groups}",
            l.classes,
            self.groups.len(),
            s_bytes + w * roots + 32 * a_lo,
            s_bytes + w * roots + 32 * a_hi,
            l.replace,
            l.chain,
        ))
    }

    /// Group `g`'s ladder step capacity under route 2's bounded form, `None` for straight.
    fn ladder_cap(&self, g: usize) -> Option<usize> {
        self.ladder_caps.get(g).copied().flatten()
    }

    /// Route 2, B7a: group `g`'s routed stream and its entry caps, when the leaf mode routes it.
    fn routed(&self, g: usize) -> Option<&RoutedGroup> {
        self.route2_leaf
            .as_ref()
            .and_then(|r| r.groups.get(g))
            .and_then(Option::as_ref)
    }
}

/// Route 2, B7a (prototype switch `ZF_R2_LEAF` = `rect` | `stair`, read by the deriver: prover and
/// verifier derive the same plan): each routed F / W group's phase G runs as the tuple program's
/// routed stream ([`super::route2_routing::emit_routed_stream`]) at the entry's caps (the rectangle
/// or the staircase), its wires packed by the real packer (canonical zeros); everything after
/// phase G stays per block. In this per-block program the group's routing cells are asserted equal
/// to the plan's constants; the tuple program binds the same cells through descriptor v2's digest.
#[derive(Clone)]
pub(crate) struct Route2Leaf {
    groups: Vec<Option<RoutedGroup>>,
    /// Piece 10's REPLACING mode (`ZF_R2_LEAF=rect-replace`): a replaced group's carried absorb
    /// from the phase-C tap produces `γ` AND the fork the native chains, `γ'` and the prepared
    /// opening run on; its native factor and column absorbs are not emitted. D8: only F, W, P and
    /// the last K are replaced ([`super::route2_open::replace_cap`]); a full K, C and E group keeps
    /// its native absorbs. Off = the differential (both absorbs, `γ` asserted equal, every group).
    pub(crate) replace: bool,
    /// Under `replace`, each group's carried capacity, or `None` where the native absorb is kept;
    /// admitted by [`super::route2_open::carried_caps`] from the frame, so prover and verifier
    /// derive one vector. Empty off `replace`.
    pub(crate) carried: Vec<Option<usize>>,
    /// D-ROUTE2-OPENINGS piece 10 in the leaf (`ZF_R2_LEAF=…-chain`): every variable-shape group
    /// (D6: F, W, the last K, P) verifies its chain with the composed data-shape chain at its class's
    /// envelope; with the differential the native chain runs too and the two are asserted equal.
    pub(crate) chain: bool,
    /// Per group, each member's record index in B1's kind-major slots (`SlotSchedule::
    /// member_slots`): phase C's typed bodies lay the members out as slots in this order.
    pub(crate) member_slots: Vec<Vec<usize>>,
    /// The entry's routing caps (`rect`: [`super::route2_routing::route_caps`], `stair`: the
    /// staircase at the statement's profile).
    caps_of: fn(char) -> Option<super::route2_routing::RouteCaps>,
    /// Piece 2: the statement's entry profile (the descriptor prefix's profile byte).
    pub(crate) profile: super::route2_routing::R2Profile,
    /// The tuple's class sequence (B1's).
    classes: String,
    /// Every group's opening `(h, t)` (the admitted layout's).
    openings: Vec<(usize, usize)>,
    /// Item 3: descriptor v4's arena words and digest, rebuilt from the admitted statement
    /// ([`super::route2_routing::descriptor_v4_with`]); set by [`Self::with_descriptor`] once the
    /// statement's calls exist. The leaf's front hints these words and binds their digest
    /// ([`super::route2_routing::bind_descriptor_v4`]).
    descriptor: Option<(Vec<u64>, super::route2_descriptor::DescDigest)>,
    /// Review R-ROUTE2-DESC-LEAF H1: per group, the opening `(h, t)` read back from the rebuilt
    /// descriptor's opening record (before any test fault; `None` for a pinned group): the
    /// emission check against the frame's layout.
    rebuilt_openings: Option<Vec<Option<(usize, usize)>>>,
    /// D10 (CPU): the canonical CPU AIR (`ts_base` 0) every typed CPU body compiles, and the same
    /// AIR at `ts_base` 1 (its bus constants differ by one exactly on the timestamp elements).
    cpu_d10: Option<std::sync::Arc<[crate::VmAir; 2]>>,
    /// D10 (REGISTER, piece B): the canonical REGISTER AIR (`final_pc_ts` 0) every typed REGISTER
    /// body compiles, and the same AIR at `final_pc_ts` 1 (one bus constant differs by one: the
    /// PC register's final-timestamp element). Its preprocessed columns are placeholders: the
    /// body reads only their count; the preprocessed leg stays per block (FINI's x254 =
    /// committed_bytes: a C-list row, BEFORE D2).
    register_d10: Option<std::sync::Arc<[crate::VmAir; 2]>>,
    /// D10 (PAGE_*, piece B; the lead's ruling, option (b)): per page kind, its canonical AIR at
    /// base 0 and the same at base 2^18 (`base_lo` moved by 2^18) and at base 2^32 (`base_hi`
    /// moved by one): the two instance parameters, each one bus constant at slope one.
    page_d10: Option<std::sync::Arc<std::collections::BTreeMap<&'static str, [crate::VmAir; 3]>>>,
    /// Route 2 piece A: every record kind's canonical AIR ([`canonical_kind_airs`]), each present
    /// table checked equal to its kind's ([`r2_check_kind_airs`]) when the leaf is derived.
    pub(crate) kinds: Option<Arc<KindAirs>>,
    /// Lane 134: a ceiling leaf ([`R2_CEILING`] at derivation).
    pub(crate) ceiling: bool,
}

thread_local! {
    /// Lane 134 (whole-group masks, PoC): a route-2 leaf derived on this thread while set is a
    /// CEILING leaf: its descriptor carries the PRESENCE record and every maskable position's
    /// verifier is gated by its presence cell. Set only by [`with_ceiling`] (the ceiling key
    /// build and the masked prover); never from the environment.
    static R2_CEILING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Lane 134: run `f` with [`R2_CEILING`] set on this thread (restored after).
pub(crate) fn with_ceiling<T>(f: impl FnOnce() -> T) -> T {
    struct Restore<'a>(&'a std::cell::Cell<bool>, bool);
    impl Drop for Restore<'_> {
        fn drop(&mut self) {
            self.0.set(self.1);
        }
    }
    R2_CEILING.with(|ceiling| {
        let _restore = Restore(ceiling, ceiling.replace(true));
        f()
    })
}

/// One routed group of [`Route2Leaf`]: its map and its caps (its routing cells are descriptor
/// v4's, hinted once in the leaf's front).
#[derive(Clone)]
pub(crate) struct RoutedGroup {
    route: super::route2_routing::StreamRoute,
    caps: super::route2_routing::RouteCaps,
}

/// D13 piece 4: descriptor v5's identity words (eight `u32` limbs; v4 had four `u64` words), what
/// the host arena's records are offset by.
#[cfg_attr(not(feature = "r2-fault"), allow(dead_code))]
const R2_V5_IDENTITY_WORDS: usize = super::route2_front::DIGEST_LIMBS;

/// D13 piece 4: the words descriptor v5 appends after v4's member record (FRONT, OUTPUT, ID).
/// The LABEL record (one word a group, `self.classes.len()`) sits between the member record and
/// these.
const R2_V5_TAIL_WORDS: usize = super::route2_front::FRONT_RECORD_WORDS;

/// D13 piece 6 (the lead's ruling): whether the route-2 leaf governs a statement with this public
/// output: exactly the entry's pinned length ([`super::route2_front::FRONT_OUTPUT_LEN`], 192
/// bytes). Any other length takes today's leaf (not a refusal). A verifier constant of the
/// admitted statement, the same at the prover's and the verifier's derivation.
pub(crate) fn route2_output_governed(output: &[u8]) -> bool {
    #[cfg(test)]
    if R2_OUTPUT_PIN_OFF_FOR_TEST.with(|c| c.get()) {
        return true;
    }
    output.len() == super::route2_front::FRONT_OUTPUT_LEN
}

/// What governance hands the derivation of a governed statement ([`r2_leaf_governs`]): the ladder
/// capacities its leaf's bounded ladders run at and the canonical kind AIRs its route-2 leaf reads.
pub(crate) struct R2Governed {
    pub(crate) ladder_caps: Vec<Option<usize>>,
    /// The canonical kind AIRs rule 8 checked (only in [`R2GovMode::Route2Leaf`]).
    pub(crate) kinds: Option<Arc<KindAirs>>,
}

/// ★ Route-2 GOVERNANCE (the lead's ruling D14): whether the route-2 leaf governs this admitted
/// statement. A pure function of the admitted statement (its frame, its public output), the ELF the
/// verifier holds and verifier constants (the format, the proof options); never of the proof, never
/// of an environment word. The prover's and the verifier's derivation call this one function (the
/// plan's `derive_under`, one call), and its one result decides BOTH the level-1 leaf's ladder form
/// (bounded at the returned capacities, else straight, main's) and, in the route-2 leaf mode, the
/// leaf (the route-2 leaf, else today's). A statement it refuses is not governed: today's leaf and
/// today's verifier, the reason printed; nothing is refused here. It runs every statement rule the
/// route-2 leaf's derivation and emission would otherwise refuse late (the C4 work list), so a
/// governed statement reaches no late refusal.
pub(crate) fn r2_leaf_governs(
    program: crate::block_whir::BlockProgram<'_>,
    frame: &BlockFrame,
    statement: &BlockStatement<'_>,
    format: &BlockFormat,
    proof_options: &crate::ProofOptions,
) -> Result<R2Governed, String> {
    r2_governs_in(
        R2GovMode::Route2Leaf,
        program,
        frame,
        statement,
        format,
        proof_options,
    )
}

/// [`r2_leaf_governs`] in a mode ([`R2GovMode`]): a pure function of (statement, mode); the
/// prover's and the verifier's derivation call it with the same mode.
pub(crate) fn r2_governs_in(
    mode: R2GovMode,
    program: crate::block_whir::BlockProgram<'_>,
    frame: &BlockFrame,
    statement: &BlockStatement<'_>,
    format: &BlockFormat,
    proof_options: &crate::ProofOptions,
) -> Result<R2Governed, String> {
    #[cfg(test)]
    let skip = R2_GOV_SKIP_FOR_TEST.with(std::cell::Cell::get);
    #[cfg(not(test))]
    let skip = 0u32;
    // Review R-ROUTE2-GOV (1): governance runs on the DEFAULT verifier's path, where a panic is a
    // refusal (`levels::refuse_a_panic`). A rule that panics on a statement (an index or an
    // unwrap on statement-derived values in the rules' helpers: stream routes, carried caps, the
    // member record, the kind AIRs, the route arenas) makes the statement NOT GOVERNED, by name,
    // never refused: the rules are the leaf's own helpers and auditing each for totality is not
    // cheap, so the guard is here, once. Deterministic: the same statement panics on both sides.
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        r2_leaf_governs_parts(mode, program, frame, statement, format, proof_options, skip)
    })) {
        Ok(verdict) => verdict,
        Err(panic) => {
            let why = panic
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| panic.downcast_ref::<&str>().copied())
                .unwrap_or("no message");
            Err(format!("governance: a rule panicked ({why})"))
        }
    }
}

/// Governance rules 0-2 (the format is route 2's, local lookups, the output pin): ONE function for
/// the deriver's governance and route 2's fixed-key verifier (`route2_fixed::fixed_route`).
/// `rule1` / `rule2`: tests' mutants leave one out (production passes `true`).
pub(crate) fn r2_rules_0_to_2(
    format: &BlockFormat,
    public_output: &[u8],
    rule1: bool,
    rule2: bool,
) -> Result<(), String> {
    if !crate::block_whir::ROUTE2_SLOT_GROUPS
        || !crate::block_whir::slot_plan::route2_governs(format)
    {
        return Err(format!("{}: the format is not route 2's", R2_GOV_RULES[0]));
    }
    if rule1 && !format.local_lookups() {
        return Err(format!(
            "{}: the format has no local lookups",
            R2_GOV_RULES[1]
        ));
    }
    if rule2 && !route2_output_governed(public_output) {
        return Err(format!(
            "{}: the public output is {} bytes, not the entry's {}",
            R2_GOV_RULES[2],
            public_output.len(),
            super::route2_front::FRONT_OUTPUT_LEN
        ));
    }
    Ok(())
}

/// The rules of [`r2_leaf_governs`] in order, by name ([`R2_GOV_RULES`]); `skip` (tests only: the
/// mutants) leaves out the rules whose bits it sets.
fn r2_leaf_governs_parts(
    mode: R2GovMode,
    program: crate::block_whir::BlockProgram<'_>,
    frame: &BlockFrame,
    statement: &BlockStatement<'_>,
    format: &BlockFormat,
    proof_options: &crate::ProofOptions,
    skip: u32,
) -> Result<R2Governed, String> {
    let on = |rule: usize| skip & (1 << rule) == 0;
    #[cfg(test)]
    if let Some(rule) = R2_GOV_PANIC_FOR_TEST.with(std::cell::Cell::get) {
        panic!("test panic in rule {rule}");
    }
    let named = |rule: usize| move |e: String| format!("{}: {e}", R2_GOV_RULES[rule]);
    // Piece 12 (tests only): each rule's seconds, when a measurement asks ([`R2_GOV_LAPS`]).
    #[cfg(test)]
    let mut lap_at = std::time::Instant::now();
    #[cfg(test)]
    let mut lap = |name: &'static str| {
        R2_GOV_LAPS.with(|l| {
            if let Some(v) = l.borrow_mut().as_mut() {
                v.push((name, lap_at.elapsed().as_secs_f64()));
            }
        });
        lap_at = std::time::Instant::now();
    };
    #[cfg(not(test))]
    let lap = |_: &'static str| {};
    r2_rules_0_to_2(format, statement.public_output, on(1), on(2))?;
    lap("rules 0-2 (format, local lookups, output pin)");
    // Rules 3, 4 and 5: ONE call of the admission core through its frame front end
    // (`route2_admit`, design N2): the schedule and the statement rules, the ladder caps, the
    // routes and every group's opening envelope (review R-ROUTE2-EMITINPUTS L3). D10's instance
    // check sits beside rule 8 (it compares AIRs). NESTED governance (design N2, base-format
    // change B9): in a mode that cannot select the route-2 leaf ([`R2GovMode::Ladders`]) rules
    // 0-4 decide the ladder form alone and rules 5-10 are not evaluated.
    let leaf = mode == R2GovMode::Route2Leaf;
    let desc = super::route2_admit::Desc::of_frame(frame)
        .map_err(named(3))?
        .with_pair(super::route2_routing::statement_pair(statement));
    let admitted = super::route2_admit::admit(
        &desc,
        super::route2_admit::Enforce {
            rule4: on(4),
            rule5: leaf && on(5),
        },
        None,
    )
    .map_err(|(rule, e)| named(rule)(e))?;
    lap("rules 3-5 admission core");
    if !leaf {
        return Ok(R2Governed {
            ladder_caps: admitted.caps,
            kinds: None,
        });
    }
    // Rules 6, 7, 9 and 10 by the same core (they read its layouts and routes); rule 8 between
    // them in name order only: its refusal is checked after theirs as before.
    super::route2_admit::admit_late(
        &desc,
        &admitted,
        super::route2_admit::EnforceLate {
            rule6: on(6),
            rule7: on(7),
            rule9: false,
            rule10: false,
        },
    )
    .map_err(|(rule, e)| named(rule)(e))?;
    lap("rules 6-7 carried caps, member record");
    let kinds =
        canonical_kind_airs(program, &frame.decoded, proof_options, format).map_err(named(8))?;
    lap("rule 8a canonical kind AIRs (per ELF; cached in process)");
    if on(8) {
        r2_check_kind_airs(frame, &kinds).map_err(named(8))?;
        // D10's instance check (moved here from rule 3, design N2): every CPU, REGISTER and
        // PAGE_* table = its canonical body plus the cell value B1 derives.
        r2_admit_d10_instances(frame, &admitted.schedule.member_slots, &frame.proof_options)
            .map_err(named(8))?;
    }
    lap("rule 8b every table's AIR against its kind's");
    super::route2_admit::admit_late(
        &desc,
        &admitted,
        super::route2_admit::EnforceLate {
            rule6: false,
            rule7: false,
            rule9: on(9),
            rule10: on(10),
        },
    )
    .map_err(|(rule, e)| named(rule)(e))?;
    lap("rules 9-10 route arenas, kind heights");
    Ok(R2Governed {
        ladder_caps: admitted.caps,
        kinds: Some(kinds),
    })
}

/// Governance's mode (nested governance, design N2 / B9): whether the deriver can select the
/// route-2 leaf. `Ladders`: rules 0-4 only (the ladder form). `Route2Leaf`: rules 0-10.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum R2GovMode {
    Ladders,
    Route2Leaf,
}

impl R2GovMode {
    /// The deriver's mode, a verifier-side constant: a VERIFIER deriver
    /// ([`PreparedRootsFrom::Verifier`]) always derives in [`Self::Ladders`], whatever the
    /// environment holds (the route-2 leaf is selected only by a caller holding the route, the
    /// fixed key of piece 9, or the prover asked for the fixed route,
    /// [`PreparedRootsFrom::GivenFixed`]). The mode never comes from the environment in a
    /// production build; a test build's box tests may name one ([`Route2Leaf::test_mode`]).
    pub(crate) fn of_deriver(prepared_roots: &PreparedRootsFrom<'_>) -> Self {
        match prepared_roots {
            PreparedRootsFrom::Verifier(_) | PreparedRootsFrom::VerifierLean(..) => Self::Ladders,
            PreparedRootsFrom::KeyBuild | PreparedRootsFrom::GivenFixed(_) => Self::Route2Leaf,
            PreparedRootsFrom::Commit | PreparedRootsFrom::Given(_) if Route2Leaf::selected() => {
                Self::Route2Leaf
            }
            PreparedRootsFrom::Commit | PreparedRootsFrom::Given(_) => Self::Ladders,
        }
    }
}

/// The record kinds whose height the fixed program pins (review R-ROUTE2-LEGS L1): their tables
/// sit at exactly this log height (their kind's capacity).
pub(crate) const R2_FIXED_HEIGHT_KINDS: [&str; 4] =
    ["KECCAK_RC", "SHA256_K", "REGISTER", "JUMPDEST_STEP"];

/// Governance's kind heights: every table's kind has a capacity
/// (`route2_phase_c::kind_capacity`, what the typed walk refuses past) and the table's log height
/// is at most it and at least its kind's floor (`route2_phase_c::kind_lo`: one row for HALT, two
/// for every other kind); a kind of [`R2_FIXED_HEIGHT_KINDS`] sits exactly at its capacity.
pub(crate) fn r2_check_kind_heights(frame: &BlockFrame) -> Result<(), String> {
    let refs = frame.airs.air_refs();
    // Review R-ROUTE2-EMITINPUTS M2: REGISTER present (the fixed program's REGISTER leg holds the
    // entry point and the committed bytes as constants; an absent REGISTER is not governed).
    if !frame
        .order
        .iter()
        .any(|&air| crate::block_whir::slot_plan::kind_of(refs[air].name()) == "REGISTER")
    {
        return Err("no REGISTER table: the fixed program's REGISTER leg needs one".into());
    }
    for &air in &frame.order {
        let kind = crate::block_whir::slot_plan::kind_of(refs[air].name());
        let h = frame.shapes[air].1;
        let cap = super::route2_phase_c::kind_capacity(&kind)
            .ok_or_else(|| format!("{}: kind {kind} has no capacity", refs[air].name()))?;
        if h > cap {
            return Err(format!(
                "{} at 2^{h} rows is above its kind's capacity 2^{cap}",
                refs[air].name()
            ));
        }
        let lo = super::route2_phase_c::kind_lo(&kind);
        if h < lo {
            return Err(format!(
                "{} at 2^{h} rows is below its kind's floor 2^{lo}",
                refs[air].name()
            ));
        }
        if R2_FIXED_HEIGHT_KINDS.contains(&kind.as_str()) && h != cap {
            return Err(format!(
                "{} at 2^{h} rows, not its kind's fixed height 2^{cap}",
                refs[air].name()
            ));
        }
    }
    Ok(())
}

/// The names of [`r2_leaf_governs`]' rules, in its order (a refusal's reason starts with one).
pub(crate) const R2_GOV_RULES: [&str; 11] = [
    "governance: format",
    "governance: local lookups",
    "governance: output pin",
    "governance: statement rules",
    "governance: ladder steps",
    "governance: stream routes",
    "governance: carried caps",
    "governance: member record",
    "governance: kind AIRs",
    "governance: route arenas",
    "governance: kind heights",
];

#[cfg(test)]
thread_local! {
    /// Piece 12's measurement: when `Some`, governance pushes each rule's seconds (by name).
    pub(crate) static R2_GOV_LAPS: std::cell::RefCell<Option<Vec<(&'static str, f64)>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
thread_local! {
    /// Governance's mutants: on this thread, the rules of [`R2_GOV_RULES`] whose bits are set
    /// left out.
    pub(crate) static R2_GOV_SKIP_FOR_TEST: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    /// The panic guard's test: on this thread, governance panics (as a rule would).
    pub(crate) static R2_GOV_PANIC_FOR_TEST: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
thread_local! {
    /// The pin's mutant: every output length governed (a non-192 output then reaches descriptor
    /// v5's plan-time refusal).
    pub(crate) static R2_OUTPUT_PIN_OFF_FOR_TEST: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// D13 piece 5: the descriptor digest's public words in the fixed mode: one node wide
/// ([`super::route2_descriptor::DescDigest`]), two words of four `u32` lanes at 32-byte nodes,
/// three under `blake2b-320` (the last `(h8, h9, 0, 0)`). A closed fixed block publishes
/// `ID_WORDS + STATE_WORDS + 48 + R2_DESC_PUBLIC_WORDS` words: 54 at 128 bits, 57 at 160.
pub(crate) const R2_DESC_PUBLIC_WORDS: usize = super::edsl::NODE_WORDS;

impl Route2Leaf {
    /// Tests only: the leaf mode a box test names for a prover-side deriver
    /// (`ZF_R2_LEAF`, read in the test build alone; a production build reads no leaf word: the
    /// fixed leaf is asked for by argument, [`PreparedRootsFrom::GivenFixed`]).
    #[cfg(test)]
    fn test_mode() -> Option<String> {
        std::env::var("ZF_R2_LEAF").ok()
    }

    #[cfg(not(test))]
    fn test_mode() -> Option<String> {
        None
    }

    /// Whether a test names a leaf mode for a prover-side deriver ([`Self::test_mode`]).
    fn selected() -> bool {
        Self::test_mode().is_some()
    }

    /// The leaf mode of [`PreparedRootsFrom::KeyBuild`] and [`PreparedRootsFrom::GivenFixed`]
    /// ([`R2_FIXED_LEAF_MODE`]), else a test's ([`Self::test_mode`]), else none.
    fn of_deriver(
        prepared_roots: &PreparedRootsFrom<'_>,
        frame: &BlockFrame,
        pair: bool,
    ) -> Result<Option<Self>, String> {
        match prepared_roots {
            PreparedRootsFrom::KeyBuild | PreparedRootsFrom::GivenFixed(_) => {
                Self::from_mode(frame, R2_FIXED_LEAF_MODE.to_string(), pair).map(Some)
            }
            _ => Self::test_mode()
                .map(|mode| Self::from_mode(frame, mode, pair))
                .transpose(),
        }
    }

    /// The leaf mode `mode` names (`ZF_R2_LEAF`'s words), over the admitted frame.
    /// `pair`: the statement is a pair statement ([`super::route2_routing::statement_pair`]).
    fn from_mode(frame: &BlockFrame, mode: String, pair: bool) -> Result<Self, String> {
        // `stair-replace` (review R-ROUTE2-REPLACE L3, built): the tree staircase AND D7's tight
        // F column caps, both entry data; `rect-replace` the rectangle and the single F cap.
        let (mode, chain) = match mode.strip_suffix("-chain") {
            Some(m) => (m.to_string(), true),
            None => (mode, false),
        };
        let (geometry, replace) = match mode.strip_suffix("-replace") {
            Some(g) => (g, true),
            None => (mode.as_str(), false),
        };
        if !matches!(geometry, "rect" | "stair") {
            return Err(format!(
                "ZF_R2_LEAF={geometry}: rect, stair, rect-replace or stair-replace (each optionally -chain)"
            ));
        }
        let schedule = crate::block_whir::slot_plan::slot_schedule(frame)?;
        // Piece 2: the staircase leaf takes the statement's profile (the admission core's
        // selection over the same routes); a rectangle test mode the tight one.
        let (routes, profile) = if geometry == "stair" {
            super::route2_routing::stream_routes_profiled(frame, &schedule, pair)?
        } else {
            (
                super::route2_routing::stream_routes(frame, &schedule)?,
                super::route2_routing::R2Profile::Tight,
            )
        };
        let caps_of = profile.caps(geometry == "stair");
        let mut groups = vec![None; frame.sizes.len()];
        for route in routes {
            let caps = caps_of(route.class).ok_or("a routed class has caps")?;
            let g = route.group;
            groups[g] = Some(RoutedGroup { route, caps });
        }
        let openings = super::route2_open::check_opening_shapes(frame)?;
        let carried = if replace {
            let classes = crate::block_whir::slot_plan::frame_classes(frame);
            let group_cols = super::route2_routing::frame_group_cols(frame);
            super::route2_open::carried_caps_at(&classes, &group_cols, profile)?
        } else {
            Vec::new()
        };
        Ok(Self {
            groups,
            replace,
            carried,
            profile,
            chain,
            member_slots: schedule.member_slots,
            caps_of,
            classes: schedule.classes,
            openings,
            descriptor: None,
            rebuilt_openings: None,
            cpu_d10: None,
            register_d10: None,
            page_d10: None,
            kinds: None,
            ceiling: R2_CEILING.with(std::cell::Cell::get),
        })
    }

    /// Review R-ROUTE2-DESC-LEAF H1: [`Self::rebuilt_openings`]'s record (after
    /// [`Self::with_descriptor`]).
    fn rebuilt_openings(&self) -> Result<&[Option<(usize, usize)>], String> {
        self.rebuilt_openings
            .as_deref()
            .ok_or_else(|| "route 2: the leaf's descriptor v4 is not derived".to_string())
    }

    /// Item 3: the descriptor rebuilt from the admitted statement (its bytes `statement_bytes`, its
    /// calls `statement_calls`, its public output; profile 0), as the verifier rebuilds it. D13
    /// piece 4: descriptor v5 ([`super::route2_front::descriptor_v5_with`]) REPLACES v4 in the
    /// route-2 leaf: the identity as eight limbs, v4's records, then FRONT (the transcript's state
    /// after the statement, [`super::route2_front::front_seed`]), OUTPUT and ID.
    fn with_descriptor(
        mut self,
        frame: &BlockFrame,
        statement_bytes: &[u8],
        statement_calls: &[Vec<u8>],
        public_output: &[u8],
        local_groups: &[bool],
        proof_options: &crate::ProofOptions,
    ) -> Result<Self, String> {
        let d10 = d10_bodies(proof_options)?;
        self.cpu_d10 = Some(d10.cpu);
        self.register_d10 = Some(d10.register);
        self.page_d10 = Some(d10.pages);
        #[cfg(not(feature = "r2-fault"))]
        let _ = local_groups;
        #[cfg_attr(not(feature = "r2-fault"), allow(unused_variables))]
        let R2V5Host {
            schedule,
            routes,
            members,
            seed,
            digest,
            arena,
        } = r2_v5_host(
            frame,
            statement_bytes,
            statement_calls,
            public_output,
            self.caps_of,
            self.profile,
            &self.openings,
            self.ceiling,
        )?;
        // The residues the gates cover (the reviewer's ask): L_S, the compressed blocks, the cursor.
        eprintln!(
            "R2FRONT L_S {} q {} cursor {} tuple {} profile {:?}",
            statement_bytes.len(),
            (statement_bytes.len() - 1) / 64,
            seed.cursor,
            self.classes,
            self.profile
        );
        // Review R-ROUTE2-DESC-LEAF H1: the opening record read back from the rebuilt words (v5:
        // the member record is followed by the FRONT, OUTPUT and ID records).
        let groups = super::route2_open::opening_groups(&self.classes);
        let at0 = arena
            .len()
            .checked_sub(
                members.len()
                    + 2 * groups.len()
                    + self.classes.len() * (1 + usize::from(self.ceiling))
                    + R2_V5_TAIL_WORDS,
            )
            .ok_or("route 2: the descriptor is shorter than its records")?;
        let mut rebuilt = vec![None; frame.sizes.len()];
        for (k, (g, ..)) in groups.iter().enumerate() {
            let (h, t) = (arena[at0 + 2 * k], arena[at0 + 2 * k + 1]);
            *rebuilt
                .get_mut(*g)
                .ok_or("route 2: an opening record past the groups")? =
                Some((h as usize, t as usize));
        }
        self.rebuilt_openings = Some(rebuilt);
        // TEST FAULT (feature `r2-fault`, prototype only; must not exist in any PR): `desc-open`
        // moves the first two-height group's opening h, `desc-height` the first present F slot's
        // B1 height, `desc-open-t` the first variable group's t (another of its envelope), in the
        // prover's words; the digest unchanged.
        #[cfg(feature = "r2-fault")]
        let arena = {
            let mut arena = arena;
            if super::route2_open::r2_fault_desc().0 {
                let groups = super::route2_open::opening_groups(&self.classes);
                let k = groups
                    .iter()
                    .position(|(g, _, hs, _)| {
                        hs.start() != hs.end() && super::route2_open::r2_fault_target(*g)
                    })
                    .ok_or("route 2 fault: no group of two heights")?;
                let (g, c, hs, _) = &groups[k];
                let at = arena.len()
                    - R2_V5_TAIL_WORDS
                    - self.classes.len()
                    - members.len()
                    - 2 * groups.len()
                    + 2 * k;
                let h = arena[at] as usize;
                if (h, arena[at + 1] as usize) != self.openings[*g] {
                    return Err(format!(
                        "route 2 fault: group {g}'s record word is not its opening"
                    ));
                }
                let moved = hs
                    .clone()
                    .find(|&x| x != h)
                    .ok_or("route 2 fault: one height")?;
                eprintln!("R2FAULT descriptor group {g} ({c}) opening h {h} -> {moved}");
                arena[at] = moved as u64;
            }
            if super::route2_open::r2_fault_desc_t() {
                // Prefer a group at an h with no optional round (the inert-optional chain).
                let groups = super::route2_open::opening_groups(&self.classes);
                let movable = |ts: &std::ops::RangeInclusive<usize>| ts.start() != ts.end();
                let inert = |g: usize| {
                    super::route2_open::chain_case(&frame.config, self.openings[g].0, 1)
                        .site_round(super::route2_open::Site::Optional)
                        .is_none()
                };
                let target = |g: usize| super::route2_open::r2_fault_target(g);
                let k = groups
                    .iter()
                    .position(|(g, _, _, ts)| movable(ts) && inert(*g) && target(*g))
                    .or_else(|| {
                        groups
                            .iter()
                            .position(|(g, _, _, ts)| movable(ts) && target(*g))
                    })
                    .ok_or("route 2 fault: no group of two polynomial counts")?;
                let (g, c, _, ts) = &groups[k];
                let at = arena.len()
                    - R2_V5_TAIL_WORDS
                    - self.classes.len()
                    - members.len()
                    - 2 * groups.len()
                    + 2 * k;
                let t = arena[at + 1] as usize;
                if (arena[at] as usize, t) != self.openings[*g] {
                    return Err(format!(
                        "route 2 fault: group {g}'s record word is not its opening"
                    ));
                }
                let moved = ts
                    .clone()
                    .find(|&x| x != t)
                    .ok_or("route 2 fault: one polynomial count")?;
                eprintln!("R2FAULT descriptor group {g} ({c}) opening t {t} -> {moved}");
                arena[at + 1] = moved as u64;
            }
            // Review R-ROUTE2-DESC-LEAF M1's arms: `routed-slot-move[-noassert|-notie]` moves the
            // first non-local routed group's member 0 slot word (+1), `routed-present-flip[...]`
            // marks its first unit with NO table present; `-noassert` drops the bind, `-notie`
            // the bind and the walk tie.
            if let Some(present) = super::route2_open::r2_fault_routed() {
                use super::route2_routing::{route_arena_at, route_member_word};
                let want_local = super::route2_open::r2_fault_routed_local();
                let want_class = super::route2_open::r2_fault_routed_class();
                let nslots = super::route2_descriptor::slots_of(&self.classes)?.len();
                let mut at =
                    R2_V5_IDENTITY_WORDS + nslots * super::route2_descriptor::SLOT_ARENA_WORDS;
                let mut done = false;
                for route in &routes {
                    let caps = (self.caps_of)(route.class).ok_or("route 2 fault: caps")?;
                    let len = route_arena_at(route, caps)?.0.len();
                    let tables: Vec<&super::route2_routing::Unit> =
                        route.units.iter().filter(|u| u.chunk == 0).collect();
                    let u = if present { tables.len() } else { 0 };
                    if !done
                        && local_groups.get(route.group).copied() == Some(want_local)
                        && want_class.is_none_or(|c| c == route.class)
                        && u < caps.units
                    {
                        let w = at + route_member_word(caps, u);
                        let want = if present {
                            (0, 0)
                        } else {
                            (1, tables[0].slot as u64)
                        };
                        if (arena[w], arena[w + 1]) != want {
                            return Err(format!(
                                "route 2 fault: group {}'s unit {u} words {:?}, expected {want:?}",
                                route.group,
                                (arena[w], arena[w + 1])
                            ));
                        }
                        if present {
                            arena[w] = 1;
                        } else {
                            arena[w + 1] += 1;
                        }
                        eprintln!(
                            "R2FAULT routed group {} unit {u} ({} tables): {}",
                            route.group,
                            tables.len(),
                            if present {
                                "present 0 -> 1"
                            } else {
                                "slot word +1"
                            }
                        );
                        done = true;
                    }
                    at += len;
                }
                if !done {
                    return Err(format!(
                        "route 2 fault: no routed group (local {want_local}) for the arm"
                    ));
                }
            }
            if super::route2_open::r2_fault_desc().1 {
                use super::route2_descriptor::{HEIGHT_CAP, RECORD_WORDS, SLOT_ARENA_WORDS};
                let slots = super::route2_descriptor::slots_of(&self.classes)?;
                let s = (0..slots.len())
                    .find(|&s| {
                        let at = R2_V5_IDENTITY_WORDS + s * SLOT_ARENA_WORDS;
                        slots[s].0 == 'F'
                            && arena[at + 1] == 1
                            && (arena[at + 2] as usize) < HEIGHT_CAP
                    })
                    .ok_or("route 2 fault: no present F slot below the cap")?;
                let at = R2_V5_IDENTITY_WORDS + s * SLOT_ARENA_WORDS;
                let h = arena[at + 2] as usize;
                eprintln!("R2FAULT descriptor B1 slot {s} height {h} -> {}", h + 1);
                arena[at + 2] = (h + 1) as u64;
                arena[at + RECORD_WORDS + h] = 1;
            }
            // D12.3b condition 4: the first local F group's LOCAL_BYTES slot made absent in the
            // prover's words (record words p, h, offset, aux and the unary bits zeroed).
            if super::route2_open::r2_fault_local_presence().0 {
                use super::route2_descriptor::{HEIGHT_CAP, RECORD_WORDS, SLOT_ARENA_WORDS};
                let slots = super::route2_descriptor::slots_of(&self.classes)?;
                let fclass = crate::block_whir::slot_plan::frame_classes(frame);
                let kind = |rec: usize| {
                    slots
                        .get(rec)
                        .map(|k| crate::block_whir::slot_plan::RECORD_KINDS[k.1 as usize])
                };
                let (g, s) = (0..fclass.len())
                    .filter(|&g| fclass[g] == Some('F') && local_groups.get(g) == Some(&true))
                    .find_map(|g| {
                        let recs = schedule.member_slots.get(g)?;
                        let s = recs
                            .iter()
                            .copied()
                            .find(|&r| kind(r) == Some("LOCAL_BYTES"))?;
                        Some((g, s))
                    })
                    .ok_or("route 2 fault: no local F group with a LOCAL_BYTES slot")?;
                let at = R2_V5_IDENTITY_WORDS + s * SLOT_ARENA_WORDS;
                if arena[at + 1] != 1 {
                    return Err(format!("route 2 fault: slot {s} is not present"));
                }
                eprintln!(
                    "R2FAULT local-presence-move: group {g} LOCAL_BYTES slot {s} presence 1 -> 0 \
                     (height {} offset {} aux {} cleared)",
                    arena[at + 2],
                    arena[at + 4],
                    arena[at + 5]
                );
                for i in [1, 2, 4, 5] {
                    arena[at + i] = 0;
                }
                for i in 0..HEIGHT_CAP {
                    arena[at + RECORD_WORDS + i] = 0;
                }
            }
            // D13 piece 5's tail arms, in the prover's words (the digest unchanged): the OUTPUT
            // record's byte 0 plus one (`out-byte-bump[-commitconst]`), the ID record's limbs 0
            // and 1 swapped (`id-limb-swap`). v5 ends with OUTPUT (192) then ID (8).
            match super::route2_open::r2_fault_word().as_deref() {
                Some("out-byte-bump" | "out-byte-bump-commitconst") => {
                    let at = arena.len()
                        - super::route2_front::ID_LIMBS
                        - super::route2_front::FRONT_OUTPUT_LEN;
                    eprintln!(
                        "R2FAULT out-byte-bump: output byte 0 {} -> {} (arena word {at})",
                        arena[at],
                        arena[at] + 1
                    );
                    arena[at] += 1;
                }
                Some("id-limb-swap") => {
                    let at = arena.len() - super::route2_front::ID_LIMBS;
                    if arena[at] == arena[at + 1] {
                        return Err("route 2 fault: id limbs 0 and 1 are equal".into());
                    }
                    eprintln!(
                        "R2FAULT id-limb-swap: limbs 0 / 1 {} / {} swapped (arena word {at})",
                        arena[at],
                        arena[at + 1]
                    );
                    arena.swap(at, at + 1);
                }
                _ => {}
            }
            // D13 piece 4's shadow seed: 25 words after the descriptor's (cv[0] + 1 under
            // `front-shadow-seed`, the honest seed under `-same`).
            if let Some(bump) = super::route2_open::r2_fault_front_shadow() {
                let mut words = seed.words().map(u64::from);
                if bump {
                    words[0] = (words[0] + 1) & 0xffff_ffff;
                }
                eprintln!(
                    "R2FAULT front-shadow-seed: shadow cv[0] {} -> {} (cursor {})",
                    seed.cv[0], words[0], seed.cursor
                );
                arena.extend_from_slice(&words);
            }
            arena
        };
        self.descriptor = Some((arena, digest));
        Ok(self)
    }

    /// Item 3: the leaf front's descriptor cells from `arena` words `*at..`, bound at the ONE site
    /// [`super::route2_routing::bind_descriptor_v4`] (a constant digest equality). D13 piece 4:
    /// descriptor v5 replaces v4 here (one descriptor, never both); its FRONT cells are the ones
    /// the main sponge starts from ([`super::route2_front::DescriptorV5Cells::front`]: the hashed
    /// cells themselves, never a second hint or a copy).
    fn emit_descriptor(
        &self,
        b: &mut LfmBuilder,
        arena: super::instr::ArenaId,
        at: &mut u32,
    ) -> Result<super::route2_front::DescriptorV5Cells, String> {
        let (words, digest) = self
            .descriptor
            .as_ref()
            .ok_or("route 2: the leaf's descriptor v5 is not derived")?;
        let cells = super::route2_front::emit_descriptor_v5_cells_ceiling(
            b,
            arena,
            *at,
            &self.classes,
            self.profile.byte(),
            self.caps_of,
            super::route2_front::V5Mutation::Honest,
            self.ceiling,
        )?;
        // TEST FAULT (`front-shadow-seed[-same]`): the host arena carries the shadow seed's words
        // after the descriptor's; the front hints them.
        #[cfg(feature = "r2-fault")]
        let shadow = if super::route2_open::r2_fault_front_shadow().is_some() {
            super::route2_front::FRONT_SEED_WORDS
        } else {
            0
        };
        #[cfg(not(feature = "r2-fault"))]
        let shadow = 0;
        // Emission-time count: the program hints exactly the host arena's words.
        if (cells.end - *at) as usize + shadow != words.len() {
            return Err(format!(
                "route 2: descriptor v5 hints {} words, the host arena has {}",
                cells.end - *at,
                words.len()
            ));
        }
        *at = cells.end;
        // The ONE bind site. D13 piece 5: in the fixed mode the digest is published by the tail
        // (after the output halves, `BlockLayout::desc`) and compared outside with the verifier's
        // rebuilt digest ([`top_claims`]); every other route-2 mode binds it to the constant.
        if !(self.chain && self.replace) {
            super::route2_routing::bind_descriptor_v4(b, cells.v4.v3.v2.digest, digest);
        }
        Ok(cells)
    }

    /// Descriptor v4's arena words (empty before [`Self::with_descriptor`]).
    fn descriptor_words(&self) -> &[u64] {
        self.descriptor.as_ref().map_or(&[], |(w, _)| w.as_slice())
    }
}

impl WhirBlockPlan {
    /// The leaf front's descriptor words (route 2's leaf modes; empty otherwise).
    pub(crate) fn r2_descriptor_words(&self) -> &[u64] {
        self.route2_leaf
            .as_ref()
            .map_or(&[], Route2Leaf::descriptor_words)
    }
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

/// Whether a test's local mutant is on (it keeps the pre-port local argue).
fn local_fault_any() -> bool {
    #[cfg(test)]
    {
        local_faults::get() != local_faults::Fault::None
    }
    #[cfg(not(test))]
    {
        false
    }
}

#[cfg(test)]
thread_local! {
    /// Test only (kcsound stage 2): the K / C path's ported pieces that dispatch take their
    /// pre-port form on this thread (the port tests' oracle).
    pub(crate) static KC_LEGACY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Test only (kcsound item 3): the classifier takes no cached digest on this thread (every
    /// digest computed from the shapes and the pool), the oracle of its caches.
    pub(crate) static KC_CACHE_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Test only (kcsound stage 2): each K / C arm's group and the rows its body took
    /// ([`KcRows`]), in emission order.
    pub(crate) static KC_ROWS_TAKEN: std::cell::RefCell<Vec<(usize, KcRows)>> =
        const { std::cell::RefCell::new(Vec::new()) };
    /// Test only (kcsound stage 2): the K / C arm flips its first DAG constant's row (a release
    /// row taken as fresh, a fresh one as row 0) on this thread: the body must be refused.
    pub(crate) static KC_ROW_FLIP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Test only (kcsound stage 2): the decoded arm flips one bit of its first table's keyed DAG
    /// digest on this thread: its table must be refused.
    pub(crate) static KC_IR_FLIP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Test only (kcsound stage 2): the decoded arm flips its first keyed affine term's unit flag
    /// on this thread: the body must follow the key, not the values.
    pub(crate) static KC_AFF_FLIP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Test only (kcsound9): [`KcRows::of`] takes its first code constant (1) or its first own bus
    /// id (2) as fresh on this thread, as if the closed prologue lacked it: the group must not be
    /// admitted; or moves its first code constant's row by one (3): its body must be refused
    /// (0: off).
    pub(crate) static KC_PROLOGUE_DROP: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    /// Test only (kcsound9): the decoded arm flips its key's prologue digest (1), its entry
    /// transcript's cursor (2) or its commit label (3) on this thread: refused (1, 2) or a moved
    /// body (3).
    pub(crate) static KC_ENTRY_FLIP: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

#[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
thread_local! {
    /// The K / C arm takes its format and frame inputs encoded into its key, decoded
    /// ([`kc::KcDecodedIn`]: head, tables, rows, config, buses) on this thread: the stage-2 tests'
    /// arm, and the walk's shadow run under a version-7 key ([`super::kc_bundle`]).
    pub(crate) static KC_DECODED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether this thread asks the pre-port forms ([`KC_LEGACY`]); never outside tests.
pub(crate) fn kc_legacy() -> bool {
    #[cfg(test)]
    {
        KC_LEGACY.with(std::cell::Cell::get)
    }
    #[cfg(not(test))]
    {
        false
    }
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
    digests: Vec<stark::multilinear_block::TableDigest>,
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
type ClassKey = Vec<(stark::multilinear_block::TableDigest, String, usize, usize)>;

/// A marked level program and the seconds of its walk and its compile
/// ([`WhirBlockPlan::closed_block_program_marked_timed`]).
pub type TimedProgram = (LfmProgram, Vec<u32>, (f64, f64));

std::thread_local! {
    /// The last plan derivation's split on this thread ([`take_plan_split`]).
    static LAST_PLAN_SPLIT: std::cell::Cell<Option<[f64; 6]>> =
        const { std::cell::Cell::new(None) };
    /// The group-costs part of the last split, finer ([`take_costs_split`]).
    static LAST_COSTS_SPLIT: std::cell::Cell<Option<[f64; 3]>> =
        const { std::cell::Cell::new(None) };
}

/// The last plan derivation's group-costs part on this thread, in seconds: each group's shapes
/// and local class key, the distinct keys' class splits, and the costs themselves (whose order
/// is the closed block's group order: [`partition_groups`]). A report.
pub fn take_costs_split() -> Option<[f64; 3]> {
    LAST_COSTS_SPLIT.with(std::cell::Cell::take)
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
        Self::derive_blake3_regime(
            program,
            proof_options,
            format,
            statement,
            num_leaves,
            prepared_roots,
            measure,
            cap_mux,
            LabelRegime::Block,
        )
    }

    /// [`Self::derive_blake3_with_share_from`] under `regime`: the block's (route-2 admission, the
    /// host verifier's labels) or a range map's (its labels replace them; no route-2 claim).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn derive_blake3_regime(
        program: crate::block_whir::BlockProgram<'_>,
        proof_options: &crate::ProofOptions,
        format: &BlockFormat,
        statement: BlockStatement<'_>,
        num_leaves: usize,
        prepared_roots: PreparedRootsFrom<'_>,
        measure: bool,
        cap_mux: Option<super::merkle_cap::CapMux>,
        regime: LabelRegime,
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
            regime,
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
        regime: LabelRegime,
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
        // Design B's key path: the release shape table the lean parts read (one leaf, the block's
        // labels; or a two-card range plan, whose partition its leaf map gives, so no cost is
        // read either); every other deriver derives every part.
        let lean = match &prepared_roots {
            PreparedRootsFrom::VerifierLean(_, table) if num_leaves == 1 => Some(*table),
            _ => None,
        };
        let frame = block_frame_laps(statement, program, proof_options, format, None)
            .map_err(|e| format!("statement: {e:?}"))?;
        // The lean parts stand on the release table being this derivation's: its options and
        // format, and every table's own interactions its entry's.
        if let Some(table) = lean {
            table.check_made_for(proof_options, format)?;
            table.check_airs(&frame.airs.air_refs(), &frame.shapes)?;
        }
        // Route 2: the host verifier's admission, the same fallible operation, before anything is
        // derived from the groups; the labels come from the admitted frame.
        let route2_labels = match regime {
            LabelRegime::Block if crate::block_whir::ROUTE2_SLOT_GROUPS => {
                Some(crate::block_whir::slot_plan::route2_admit(&frame, format)?)
            }
            LabelRegime::Block => None,
            // A range map's labels replace these ([`Self::with_cluster_leaf_map`]); a statement
            // never has two label sources.
            LabelRegime::RangeMap if frame.split.is_some() => {
                return Err("a range map's statement with a pair's split record".into());
            }
            LabelRegime::RangeMap => None,
        };
        // Route-2 GOVERNANCE (D14): ONE decision per statement, this call, the same at the
        // prover's and the verifier's derivation. A governed statement's leaf runs its F, W and P
        // ladders in the bounded counted-step form at the returned capacities and, in the route-2
        // leaf mode (the fixed route's derivers, `KeyBuild` and `GivenFixed`), is the route-2 leaf; a
        // statement it does not govern takes today's leaf with straight ladders (main's), the
        // reason printed. Nothing is refused here.
        // Nested governance (B9): the mode is whether this deriver can select the route-2 leaf
        // ([`R2GovMode::of_deriver`]: never on the default verifier); in `Ladders` rules 0-4 alone
        // decide the ladder form and no route-2 leaf is selected.
        let gov_mode = R2GovMode::of_deriver(&prepared_roots);
        let governed = match regime {
            LabelRegime::Block => {
                let verdict = match lean {
                    // Ladders mode (a verifier's): rules 0-4 over the statement's keyed descriptor.
                    Some(table) => lean_plan::lean_governs(table, &statement, format),
                    None => {
                        r2_governs_in(gov_mode, program, &frame, &statement, format, proof_options)
                    }
                };
                match verdict {
                    Ok(g) => Some(g),
                    Err(reason) => {
                        if crate::block_whir::slot_plan::route2_governs(format) {
                            eprintln!("R2GOV not governed: {reason}");
                        }
                        None
                    }
                }
            }
            LabelRegime::RangeMap => None,
        };
        let (ladder_caps, route2_leaf) = match governed {
            Some(g) => {
                // Route 2 piece A: the canonical kind AIRs governance checked every present table
                // against.
                let leaf = match g.kinds {
                    Some(kinds) if gov_mode == R2GovMode::Route2Leaf => Route2Leaf::of_deriver(
                        &prepared_roots,
                        &frame,
                        super::route2_routing::statement_pair(&statement),
                    )?
                    .map(|mut l| {
                        l.kinds = Some(kinds);
                        l
                    }),
                    _ => None,
                };
                (g.ladder_caps, leaf)
            }
            None => (Vec::new(), None),
        };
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
        let stack_v2 = match stacks.as_slice() {
            [stack] if route2_leaf.as_ref().is_some_and(|l| l.chain && l.replace) => {
                Some(super::route2_key::prepared_stack_v2(&frame, stack).1)
            }
            _ => None,
        };
        let (given, mut key) = match prepared_roots {
            PreparedRootsFrom::Commit | PreparedRootsFrom::KeyBuild => (None, KeyMode::Host),
            PreparedRootsFrom::Verifier(key) | PreparedRootsFrom::VerifierLean(key, _) => {
                (None, key)
            }
            PreparedRootsFrom::Given(roots) | PreparedRootsFrom::GivenFixed(roots) => {
                (Some(roots), KeyMode::Host)
            }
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
        let mut by_inputs = 0usize;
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
                        Some(PendingRoot::KeyInputs) => {
                            from_key += 1;
                            by_inputs += 1;
                        }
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
        super::verify_stamps::census(|| {
            format!("plan prepared stacks found by their inputs: {by_inputs}")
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
        // Schedule v2 (the design B walk): the shapes from the release shape table when one is
        // set on the deriving thread (the walk's own source), else built.
        // Design B's key path: the release table's shapes (the lean parts' table).
        #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
        let s2_table = lean.or_else(|| s2::SHAPES.with(|s| s.get()));
        let build_group = |g: usize| -> Result<(Shapes<'_>, Option<ClassKey>), String> {
            let list = &groups[g];
            let local_group = local.as_ref().is_some_and(|local| {
                list.iter().any(|&t| {
                    refs[t]
                        .bus_interactions()
                        .iter()
                        .any(|i| local.buses.contains(&i.bus_id))
                })
            });
            // Design B's key path: a group's shapes feed its cost and its class split alone; with
            // no cost derived, only a local group's are needed.
            if lean.is_some() && !local_group {
                return Ok((
                    Shapes {
                        layouts: Vec::new(),
                        buses: Vec::new(),
                    },
                    None,
                ));
            }
            #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
            let owned = match s2_table {
                Some(table) => table.shapes_for(&refs, &frame.shapes, list)?,
                None => Shapes::build(&refs, &frame.shapes, list)?,
            };
            #[cfg(not(all(feature = "parallel", any(test, feature = "canon-tiers"))))]
            let owned = Shapes::build(&refs, &frame.shapes, list)?;
            let key = match &local {
                Some(local) if local_group => Some(class_key(
                    list,
                    &refs,
                    &owned,
                    &local.digests[starts[g]..starts[g] + list.len()],
                )),
                _ => None,
            };
            Ok((owned, key))
        };
        let t_costs = std::time::Instant::now();
        let built: Vec<(Shapes<'_>, Option<ClassKey>)> =
            on_plan_threads(groups.len(), build_group)?;
        let built_s = t_costs.elapsed().as_secs_f64();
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
        // A split's bus source ([`ClassSrc`]): every table of its first group takes its bus from
        // its release entry ([`ClassSrc::of`]).
        #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
        let class_src = |list: &[usize], buses: &[u64]| {
            ClassSrc::of(s2_table, &refs, &frame.shapes, list, buses)
        };
        #[cfg(not(all(feature = "parallel", any(test, feature = "canon-tiers"))))]
        let class_src = |_: &[usize], _: &[u64]| -> Option<ClassSrc> { None };
        let splits: Vec<std::sync::Arc<GroupClasses>> = match &local {
            Some(local) => on_plan_threads(firsts.len(), |k| {
                built[firsts[k]]
                    .0
                    .classes(&local.buses, planning)
                    .map(|c| GroupClasses {
                        src: class_src(&groups[firsts[k]], &local.buses),
                        ..c
                    })
                    .map(std::sync::Arc::new)
            })?,
            None => Vec::new(),
        };
        let splits_s = t_costs.elapsed().as_secs_f64() - built_s;
        let mut group_classes: Vec<Option<std::sync::Arc<GroupClasses>>> =
            Vec::with_capacity(groups.len());
        for (g, list) in groups.iter().enumerate() {
            // Design B's key path: one leaf, whose partition reads no cost (every group, in
            // order): the costs are not derived (zero).
            if lean.is_some() {
                group_classes.push(first_of[g].map(|k| splits[k].clone()));
                costs.push(0);
                cost_parts.push([0; 3]);
                continue;
            }
            let owned = &built[g].0;
            let shapes = owned.table_shapes();
            let entry = SpongeEntry::fresh_for(wrap_hash);
            let local_group = first_of[g].and(local.as_ref());
            let classes = first_of[g].map(|k| splits[k].clone());
            group_classes.push(classes.clone());
            let (tables, local_perms): (usize, Option<usize>) = match local_group {
                None => (
                    super::whir_batch::batched_argue_cost_capped(
                        &shapes,
                        &owned.argue_plan(planning),
                        planning.ladder(),
                        entry,
                        ladder_caps.get(g).copied().flatten(),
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
                        ladder_caps.get(g).copied().flatten(),
                    );
                    (
                        super::whir_batch::batched_argue_cost_classed(
                            &shapes,
                            &owned.argue_plan(planning),
                            &classes.global.plan,
                            &classes.cost_pairs(),
                            planning.ladder(),
                            entry,
                            ladder_caps.get(g).copied().flatten(),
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
        let total_s = t_costs.elapsed().as_secs_f64();
        LAST_COSTS_SPLIT.with(|c| c.set(Some([built_s, splits_s, total_s - built_s - splits_s])));
        lap(3);
        if let Some(local) = &mut local {
            local.classes = group_classes;
        }
        // Route 2, item 3: descriptor v4 rebuilt from the admitted statement, once the groups'
        // local classes exist (the M1 test arms pick a non-local routed group).
        let route2_leaf = match route2_leaf {
            Some(l) => {
                let local_groups: Vec<bool> = local.as_ref().map_or_else(
                    || vec![false; frame.sizes.len()],
                    |l| l.classes.iter().map(Option::is_some).collect(),
                );
                Some(l.with_descriptor(
                    &frame,
                    &statement_bytes,
                    &statement_calls,
                    statement.public_output,
                    &local_groups,
                    proof_options,
                )?)
            }
            None => None,
        };
        let id = crate::b2h::bind_digest(&statement_bytes);
        // The partition comes after the rows are measured, over a plan whose
        // partition the measuring never reads.
        let partition = partition_groups(&costs, 1);
        // Route 2: each group's commit-time label from its class and rank, the
        // block verifier's derivation (a range map's labels replace these).
        let commit_labels = route2_labels;
        let mut plan = Self {
            frame,
            #[cfg(test)]
            interned_literals_for_test: false,
            statement_calls,
            greedy_lean_tail: false,
            // Named here, before the measuring probes below emit any program,
            // so a verifier that names it reads no knob on its derivation.
            cap_mux,
            public_output: statement.public_output.to_vec(),
            groups,
            prepared,
            stack_v2,
            pending_roots,
            recent_roots,
            costs,
            cost_parts,
            loads: Vec::new(),
            front: ChipRows::default(),
            partition,
            commit_labels,
            leaf_query: format.leaf_query,
            id,
            local,
            ladder_caps,
            route2_leaf,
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
        // Today's leaf (no route-2 leaf) emits per-instance values as fresh rows and interns the
        // release constants first, so its group bodies lay out the same on every block.
        let b = LfmBuilder::new()
            .with_wrap_hash(self.wrap_hash())
            .with_b3_lean(true)
            .with_uniform_literals(self.route2_leaf.is_none() && !self.interned_literals());
        let b = match self.cap_mux {
            Some(mode) => b.with_cap_mux(mode),
            None => b,
        };
        // Design B1: today's chain's level 1 (not the fixed leaf) reserves the sink, address 0,
        // for its send counts as witness (`levels::LEVEL1_WITNESS_MULT`). Last: the sink is the
        // first address, and the other choices refuse a builder that has one.
        if !self.r2_fixed() && super::levels::level1_witness_mult_on() {
            b.with_witness_mult()
        } else {
            b
        }
    }

    /// Tests only: whether this plan's leaf keeps today's interned literals.
    fn interned_literals(&self) -> bool {
        #[cfg(test)]
        return self.interned_literals_for_test;
        #[cfg(not(test))]
        false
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

    /// Words the transcript's state digest publishes: the node-width state
    /// (`edsl::wrap_hash_bytes_wide`), two words at 32-byte nodes and three
    /// under `blake2b-320`, as the local state a group's fork absorbs
    /// (`IsTranscript::binding_state`). The grinding seed stays the 32-byte
    /// `wrap_hash_bytes`.
    pub fn state_words(&self) -> usize {
        STATE_WORDS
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
    pub fn id(&self) -> &Commitment {
        &self.id
    }

    /// Whether this plan's level 1 is the route-2 leaf (the fixed chain's key build).
    pub(crate) fn has_route2_leaf(&self) -> bool {
        self.route2_leaf.is_some()
    }

    /// What a leaf and a non-top node publish.
    pub fn child_layout(&self) -> BlockLayout {
        BlockLayout::child(self.state_words(), out_halves(&self.public_output).len())
            .with_desc(self.r2_desc_public_words())
    }

    /// What the top node publishes.
    pub fn top_layout(&self) -> BlockLayout {
        BlockLayout::top(self.state_words(), out_halves(&self.public_output).len())
            .with_desc(self.r2_desc_public_words())
    }

    /// D13 piece 5: route 2's FIXED level-1 mode (`stair-replace-chain` / `rect-replace-chain`):
    /// the leaf publishes its descriptor v5 digest (2 words after the output halves) instead of
    /// binding it to a program constant; the verifier compares the published words with its own
    /// rebuilt digest ([`top_claims`]). 0 words in every other program.
    pub(crate) fn r2_desc_public_words(&self) -> usize {
        if self.r2_fixed() {
            R2_DESC_PUBLIC_WORDS
        } else {
            0
        }
    }

    /// Route 2's fixed level-1 mode: a `-chain` leaf in the replacing mode.
    pub(crate) fn r2_fixed(&self) -> bool {
        self.route2_leaf
            .as_ref()
            .is_some_and(|r| r.chain && r.replace)
    }

    /// Piece 2: the route-2 leaf's entry profile (tight without a leaf).
    pub(crate) fn r2_profile(&self) -> super::route2_routing::R2Profile {
        self.route2_leaf
            .as_ref()
            .map(|r| r.profile)
            .unwrap_or_default()
    }

    /// The fixed level-1 cache key covers the tuple, ELF and prepared stack. The caller supplies
    /// its cache domain and context (format, options and, on the coordinator, compression).
    /// Only fixed programs with the key entry's single-stack shape are cached.
    pub(crate) fn r2_fixed_program_key(
        &self,
        domain: &str,
        context: &[&[u8]],
    ) -> Option<super::program_cache::ProgramKey> {
        let l = self.route2_leaf.as_ref().filter(|_| self.r2_fixed())?;
        let stair =
            l.caps_of as usize == super::route2_routing::route_caps_stair as *const () as usize;
        let mut w = format!(
            "classes={}|profile={:?}|stair={stair}|pair={}|chain={}|replace={}|carried={:?}|greedy={}|tail={:?}|hash={:?}{}",
            l.classes,
            l.profile,
            self.frame.split.is_some(),
            l.chain,
            l.replace,
            l.carried,
            self.greedy_lean_tail,
            super::levels::level_lean_tail(1),
            self.wrap_hash(),
            // Lane 134: a ceiling program is another program (empty off the ceiling: today's key).
            if l.ceiling { "|ceiling" } else { "" },
        )
        .into_bytes();
        w.extend_from_slice(self.frame.decoded.elf_digest());
        Some(super::program_cache::ProgramKey::fixed_level1(
            domain,
            &w,
            self.stack_v2.as_ref()?,
            context,
        ))
    }

    /// The descriptor v5 digest the verifier rebuilt from the admitted statement (route-2 leaf
    /// modes; `None` otherwise).
    pub(crate) fn r2_descriptor_digest(&self) -> Option<&super::route2_descriptor::DescDigest> {
        self.route2_leaf
            .as_ref()
            .and_then(|l| l.descriptor.as_ref())
            .map(|(_, d)| d)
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
        let program = finish_leaf_program(b, clock, validate)?
            .with_greedy_lean_tail(self.greedy_lean_tail)
            .with_lean_tail(super::levels::level_lean_tail(1));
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

    /// Schedule v2 (test only): the leaf's front on `b` (release constants, then the front).
    #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
    pub(crate) fn s2_emit_front(
        &self,
        b: &mut LfmBuilder,
        at: &mut u32,
    ) -> Result<LeafFront, String> {
        self.s2_emit_front_of(PartsOf::Closed, b, at)
    }

    /// Schedule v2 (test only): [`Self::s2_emit_front`] for the program `of` names (a two-card
    /// range leaf's front is the closed block's: [`emit_leaf_over`]).
    #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
    pub(crate) fn s2_emit_front_of(
        &self,
        of: PartsOf,
        b: &mut LfmBuilder,
        at: &mut u32,
    ) -> Result<LeafFront, String> {
        self.parts_of(of)?;
        emit_leaf_front(b, self, at)
    }

    /// Schedule v2 (test only): group `g` on `b`, after the front `front`.
    #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
    pub(crate) fn s2_emit_group(
        &self,
        b: &mut LfmBuilder,
        front: &LeafFront,
        g: usize,
        at: &mut u32,
    ) -> Result<Vec<(Ext, Ext)>, String> {
        emit_leaf_group(b, self, front, g, LeafChecks::ALL, at)
    }

    /// Schedule v2 (test only): the closed block's tail over the groups' fractions.
    #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
    pub(crate) fn s2_emit_tail(
        &self,
        b: &mut LfmBuilder,
        front: &LeafFront,
        outputs: &[(Ext, Ext)],
        at: u32,
    ) -> Result<(), String> {
        self.s2_emit_tail_of(PartsOf::Closed, b, front, outputs, at)
    }

    /// Schedule v2 (test only): [`Self::s2_emit_tail`] for the program `of` names (a range leaf:
    /// its carrier flag, never closed).
    #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
    pub(crate) fn s2_emit_tail_of(
        &self,
        of: PartsOf,
        b: &mut LfmBuilder,
        front: &LeafFront,
        outputs: &[(Ext, Ext)],
        at: u32,
    ) -> Result<(), String> {
        let (_, carrier, closed) = self.parts_of(of)?;
        emit_leaf_tail(
            b,
            self,
            front,
            outputs,
            carrier,
            closed,
            LeafChecks::ALL,
            at,
            None,
        );
        Ok(())
    }

    /// Schedule v2 (test only): the closed block's groups, in emission order.
    #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
    pub(crate) fn s2_groups(&self) -> Result<Vec<usize>, String> {
        self.s2_groups_of(PartsOf::Closed)
    }

    /// Schedule v2 (test only): the groups of the program `of` names, in emission order.
    #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
    pub(crate) fn s2_groups_of(&self, of: PartsOf) -> Result<Vec<usize>, String> {
        Ok(self.parts_of(of)?.0.to_vec())
    }

    /// Schedule v2 (test only): group `g`'s declared front arguments: its carried roots' cells,
    /// its commit-time answers' cells, and where the front's hinted cells end (the cells after are
    /// the front's transcript: `z`, `alpha`, `beta` and the fork's state, read relative to the
    /// front's end). Only today's leaf (no route-2 cell).
    #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
    pub(crate) fn s2_group_args(
        &self,
        front: &LeafFront,
        g: usize,
    ) -> Result<(Vec<u64>, Vec<u64>, u64), String> {
        if front.r2_desc.is_some()
            || front.r2_labels.is_some()
            || front.r2_presence.is_some()
            || front.r2_ts.is_some()
            || front.r2_page.is_some()
        {
            return Err("schedule v2: a route-2 front".into());
        }
        let layout = &self.frame.stack_layouts[g];
        let dw = self.digest_words();
        let root_at = self.root_start(g);
        let trees = self.trees(layout).len();
        let carried: Vec<u64> = front.front.carried[dw * root_at..dw * (root_at + trees)]
            .iter()
            .map(|c| c.addr().0)
            .collect();
        let answer_at = self.answer_start(g);
        let answers: Vec<u64> = front.front.answers[answer_at..answer_at + self.answer_slots(g)]
            .iter()
            .map(|c| c.addr().0)
            .collect();
        let hinted_end = front
            .front
            .carried
            .iter()
            .map(|c| c.addr().0)
            .chain(front.front.answers.iter().map(|c| c.addr().0))
            .max()
            .map_or(0, |a| a + 1);
        Ok((carried, answers, hinted_end))
    }

    /// Schedule v2 (test only): group `g`'s shape projection, the memo key of its macro: every
    /// plan datum the group's emission branches on that is not a declared argument (its tables'
    /// kinds and shapes and page positions, its stack layout, trees, answers, ladder cap, commit
    /// label, local classes, prepared stacks, route-2 routing; whether its first CPU table's
    /// timestamp base is zero).
    #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
    pub(crate) fn s2_group_key(&self, g: usize) -> Result<String, String> {
        self.s2_group_key_by(g, true)
    }

    /// [`Self::s2_group_key`] (`quick`: the stacked layout's text written without the formatter and
    /// each release table's bus branch key taken once a process; the same string either way).
    #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
    pub(crate) fn s2_group_key_by(&self, g: usize, quick: bool) -> Result<String, String> {
        use std::fmt::Write as _;
        let refs = self.frame.airs.air_refs();
        let first_page = first_page_index(&self.frame.airs).map_err(|e| format!("{e:?}"))?;
        let mut k = String::new();
        let mut cpu_rows = 0u64;
        let mut first_cpu_ts: Option<u64> = None;
        let tables = &self.groups[g];
        for (t, air) in refs.iter().enumerate() {
            let name = air.name();
            if name.split('[').next() == Some("CPU") {
                if tables.contains(&t) && first_cpu_ts.is_none() {
                    first_cpu_ts = Some(cpu_rows);
                }
                cpu_rows += 1u64 << self.frame.shapes[t].1;
            }
        }
        for &t in tables {
            let name = refs[t].name();
            let fam = name.split(['[', ':']).next().unwrap_or(name);
            let page = t
                .checked_sub(first_page)
                .filter(|_| fam.starts_with("PAGE"));
            let _ = write!(k, "{fam}/{:?}/{:?};", self.frame.shapes[t], page);
        }
        let layout = &self.frame.stack_layouts[g];
        k.push_str("|L");
        if quick {
            layout_text(&mut k, layout);
        } else {
            let _ = write!(k, "{layout:?}");
        }
        let _ = write!(
            k,
            "|T{}|A{}|D{}|cap{:?}|cpu0{:?}|routed{}",
            self.trees(layout).len(),
            self.answer_slots(g),
            self.digest_words(),
            self.ladder_cap(g),
            first_cpu_ts.map(|x| x == 0),
            self.routed(g).is_some(),
        );
        match self.local_classes(g) {
            Some(c) => {
                for (n, cs) in [("g", &c.global), ("l", &c.local)] {
                    let lens: Vec<usize> = cs.buses.iter().map(Vec::len).collect();
                    let _ = write!(
                        k,
                        "|{n}{}:{:?}/{lens:?}/{:?}",
                        c.tables, cs.members, cs.plan
                    );
                }
            }
            None => k.push_str("|nolocal"),
        }
        for p in self.prepared.iter().filter(|p| p.group == g) {
            let slots: Vec<(usize, usize)> = p.tables.iter().map(|x| (x.0, x.2)).collect();
            let _ = write!(k, "|prep{slots:?}/{:?}", p.vars);
        }
        // Each table's bus emission branches that follow its values (a unit coefficient, a zero
        // constant, the interned bus id: `whir_bus::affine_branch_key`), from the shapes the
        // group is emitted with.
        let held = s2::SHAPES.with(|s| s.get());
        if quick && let Some(table) = held {
            k.push_str("|aff");
            for &t in tables {
                let key = table.branch_key_for(&refs, &self.frame.shapes, t, true)?;
                let _ = write!(k, "{key:x},");
            }
            return Ok(k);
        }
        let owned = match held {
            Some(table) => table.shapes_for(&refs, &self.frame.shapes, tables)?,
            None => Shapes::build(&refs, &self.frame.shapes, tables)?,
        };
        k.push_str("|aff");
        for bus in &owned.buses {
            let _ = write!(k, "{:x},", super::whir_bus::affine_branch_key(bus));
        }
        Ok(k)
    }

    /// fpwexp census (test only): group `g`'s tables in group order as
    /// (family, width, log height, page position, AIR index, first column's stack cell), the
    /// cell being `poly << n_stack | offset` when the layout's columns follow the tables' widths.
    #[cfg(all(test, feature = "parallel"))]
    #[allow(clippy::type_complexity)]
    pub(crate) fn fpwexp_tables(
        &self,
        g: usize,
    ) -> Result<Vec<(String, usize, usize, Option<usize>, usize, Option<u64>)>, String> {
        let refs = self.frame.airs.air_refs();
        let first_page = first_page_index(&self.frame.airs).map_err(|e| format!("{e:?}"))?;
        let place = self.frame.stack_layouts[g].placements();
        let widths: usize = self.groups[g].iter().map(|&t| self.frame.shapes[t].0).sum();
        let mut col = 0usize;
        Ok(self.groups[g]
            .iter()
            .map(|&t| {
                let name = refs[t].name();
                let fam = name.split(['[', ':']).next().unwrap_or(name).to_string();
                let page = t
                    .checked_sub(first_page)
                    .filter(|_| fam.starts_with("PAGE"));
                let (w, v) = self.frame.shapes[t];
                let cell = (widths == place.len())
                    .then(|| place[col])
                    .map(|p| ((p.poly as u64) << p.n_stack) | p.offset as u64);
                col += w;
                (fam, w, v, page, t, cell)
            })
            .collect())
    }

    /// kcreplay (test only): [`Self::s2_group_key`]'s string, its bus branch keys taken per
    /// table without cloning the shapes ([`lean_plan::ShapeTable::branch_key_for`]; `cache`: an
    /// entry's key cached per process). Laps (ns): tables, layout..routed, local classes,
    /// prepared, branch keys.
    #[cfg(all(test, feature = "parallel"))]
    pub(crate) fn s2_group_key_fast(
        &self,
        g: usize,
        cache: bool,
        laps: &mut [f64; 5],
    ) -> Result<String, String> {
        use std::fmt::Write as _;
        let t0 = std::time::Instant::now();
        let refs = self.frame.airs.air_refs();
        let first_page = first_page_index(&self.frame.airs).map_err(|e| format!("{e:?}"))?;
        let mut k = String::new();
        let mut cpu_rows = 0u64;
        let mut first_cpu_ts: Option<u64> = None;
        let tables = &self.groups[g];
        for (t, air) in refs.iter().enumerate() {
            let name = air.name();
            if name.split('[').next() == Some("CPU") {
                if tables.contains(&t) && first_cpu_ts.is_none() {
                    first_cpu_ts = Some(cpu_rows);
                }
                cpu_rows += 1u64 << self.frame.shapes[t].1;
            }
        }
        for &t in tables {
            let name = refs[t].name();
            let fam = name.split(['[', ':']).next().unwrap_or(name);
            let page = t
                .checked_sub(first_page)
                .filter(|_| fam.starts_with("PAGE"));
            let _ = write!(k, "{fam}/{:?}/{:?};", self.frame.shapes[t], page);
        }
        laps[0] += t0.elapsed().as_nanos() as f64;
        let t1 = std::time::Instant::now();
        let layout = &self.frame.stack_layouts[g];
        // With `cache`: the layout's Debug text from a process cache, found by equality of every
        // field the derived Debug prints (stack size, polynomial count, placements).
        type LKey = (usize, usize, Vec<multilinear::stacking::Placement>, String);
        static LCACHE: std::sync::OnceLock<std::sync::Mutex<Vec<LKey>>> =
            std::sync::OnceLock::new();
        let ltext = if cache {
            let c = LCACHE.get_or_init(|| std::sync::Mutex::new(Vec::new()));
            let mut c = c.lock().unwrap();
            let hit = c.iter().find(|e| {
                e.0 == layout.n_stack()
                    && e.1 == layout.num_polys()
                    && e.2.as_slice() == layout.placements()
            });
            match hit {
                Some(e) => e.3.clone(),
                None => {
                    let t = format!("{layout:?}");
                    c.push((
                        layout.n_stack(),
                        layout.num_polys(),
                        layout.placements().to_vec(),
                        t.clone(),
                    ));
                    t
                }
            }
        } else {
            format!("{layout:?}")
        };
        let _ = write!(
            k,
            "|L{ltext}|T{}|A{}|D{}|cap{:?}|cpu0{:?}|routed{}",
            self.trees(layout).len(),
            self.answer_slots(g),
            self.digest_words(),
            self.ladder_cap(g),
            first_cpu_ts.map(|x| x == 0),
            self.routed(g).is_some(),
        );
        laps[1] += t1.elapsed().as_nanos() as f64;
        let t2 = std::time::Instant::now();
        match self.local_classes(g) {
            Some(c) => {
                for (n, cs) in [("g", &c.global), ("l", &c.local)] {
                    let lens: Vec<usize> = cs.buses.iter().map(Vec::len).collect();
                    let _ = write!(
                        k,
                        "|{n}{}:{:?}/{lens:?}/{:?}",
                        c.tables, cs.members, cs.plan
                    );
                }
            }
            None => k.push_str("|nolocal"),
        }
        laps[2] += t2.elapsed().as_nanos() as f64;
        let t3 = std::time::Instant::now();
        for p in self.prepared.iter().filter(|p| p.group == g) {
            let slots: Vec<(usize, usize)> = p.tables.iter().map(|x| (x.0, x.2)).collect();
            let _ = write!(k, "|prep{slots:?}/{:?}", p.vars);
        }
        laps[3] += t3.elapsed().as_nanos() as f64;
        let t4 = std::time::Instant::now();
        let table = s2::SHAPES
            .with(|s| s.get())
            .ok_or("kcreplay: no release shape table")?;
        k.push_str("|aff");
        for &t in tables {
            let _ = write!(
                k,
                "{:x},",
                table.branch_key_for(&refs, &self.frame.shapes, t, cache)?
            );
        }
        laps[4] += t4.elapsed().as_nanos() as f64;
        Ok(k)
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
        self.closed_block_program_marked_beside(
            parallel,
            None::<fn(&[super::instr::Instr], u64, &[u32])>,
        )
        .map(|(timed, _)| timed)
    }

    /// [`Self::closed_block_program_marked_timed`] with `beside` run over the program's
    /// instructions, its address count and its arena marks beside the parallel compile's rows and
    /// join ([`super::compiler::compile_parallel_beside`]), or after a serial compile: the same
    /// program, and what `beside` returned.
    pub(crate) fn closed_block_program_marked_beside<T: Send>(
        &self,
        parallel: bool,
        beside: Option<impl FnOnce(&[super::instr::Instr], u64, &[u32]) -> T + Send>,
    ) -> Result<(TimedProgram, Option<T>), String> {
        let t = std::time::Instant::now();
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
            Some(&mut marks),
        )?;
        let source = b.finish();
        let walk = t.elapsed().as_secs_f64();
        // PoC (design B piece 5): a caller that turned the census on gets level 1 paged: the order
        // from this walk's scopes, the compile's join in that order.
        {
            use super::builder::census_hook as hook;
            if hook::ON.with(|o| o.get()) {
                hook::ON.with(|o| o.set(false));
                let census = hook::MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
                super::compiler::set_paged_marks(census);
            }
        }
        let t = std::time::Instant::now();
        let ends = &marks.arena_ends;
        let (program, beside) = if parallel {
            super::compiler::compile_parallel_beside(
                source,
                1 << 20,
                beside.map(|f| move |instrs: &[super::instr::Instr], n: u64| f(instrs, n, ends)),
            )
        } else {
            let program = compile(source);
            let beside = beside.map(|f| f(&program.instrs, program.num_addrs, ends));
            (program, beside)
        };
        let program = program
            .with_greedy_lean_tail(self.greedy_lean_tail)
            .with_lean_tail(super::levels::level_lean_tail(1));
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
        Ok(((program, marks.arena_ends, (walk, compiled)), beside))
    }

    /// The guest ELF the plan was derived from (the design B walk's release shape table).
    pub(crate) fn elf_bytes(&self) -> &[u8] {
        self.frame.decoded.elf()
    }

    /// Design B verifier, the schedule's stand-in ([`super::designb_host::verify`]): level 1's
    /// instructions as the prover's paged compile receives them (the closed block's walk, census
    /// marks on), its address count and the census marks. Not compiled: no row, no page order.
    #[cfg(all(feature = "parallel", not(feature = "blake2b-320")))]
    pub(crate) fn closed_block_source_marked(
        &self,
    ) -> Result<
        (
            Vec<super::instr::Instr>,
            u64,
            Vec<(usize, &'static str, bool)>,
        ),
        String,
    > {
        use super::builder::census_hook as hook;
        if self.partition.num_leaves() != 1 {
            return Err(format!(
                "a closed block program covers every group in one leaf; the plan has {} leaves",
                self.partition.num_leaves()
            ));
        }
        hook::ON.with(|o| o.set(true));
        hook::N.with(|n| n.set(0));
        hook::MARKS.with(|m| m.borrow_mut().clear());
        let mut b = self.leaf_builder();
        let mut marks = LeafMarks::default();
        let made = emit_leaf_over(
            &mut b,
            self,
            self.partition.leaf(0),
            true,
            true,
            LeafChecks::ALL,
            Some(&mut marks),
        );
        let source = made.map(|()| b.finish());
        hook::ON.with(|o| o.set(false));
        let census = hook::MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
        let source = source?;
        Ok((source.instrs, source.num_addrs, census))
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
        let program = finish_leaf_program(b, clock, validate)?
            .with_greedy_lean_tail(self.greedy_lean_tail)
            .with_lean_tail(super::levels::level_lean_tail(1));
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

    /// A partition of a base proof already committed under its original labels.
    pub(super) fn with_fixed_leaf_cuts(mut self, cuts: &[usize]) -> Result<Self, String> {
        if !self.r2_fixed() {
            return Err("a fixed leaf partition needs a fixed plan".into());
        }
        self.partition = fixed_leaf_partition(cuts, self.groups.len())?;
        Ok(self)
    }

    /// Group `g`'s label in its commit-time transcript
    /// (`multilinear_block::group_label`): under a range map its leaf and its
    /// index among that leaf's groups, otherwise its index. The leaves absorb
    /// it as a program constant.
    pub(crate) fn commit_label(&self, g: usize) -> usize {
        self.commit_labels.as_ref().map_or(g, |labels| labels[g])
    }

    /// Test only: each group's tables `(kind, log height)` of a one-leaf plan, in its emission
    /// order.
    #[cfg(all(
        test,
        feature = "parallel",
        feature = "tiled-p2",
        not(feature = "blake2b-320")
    ))]
    pub(crate) fn leaf_group_tables_for_test(&self) -> Vec<Vec<(String, usize)>> {
        let tables = crate::block_whir::slot_plan::frame_group_tables(&self.frame);
        self.partition
            .leaf(0)
            .iter()
            .map(|&g| tables[g].clone())
            .collect()
    }

    /// Test only: each group's class of a one-leaf plan, in its emission order
    /// ([`Self::emit_closed_block_parts`]), `'?'` for an unclassed group.
    #[cfg(any(test, feature = "canon-tiers"))]
    pub(crate) fn leaf_classes_for_test(&self) -> Vec<char> {
        let classes = crate::block_whir::slot_plan::frame_classes(&self.frame);
        self.partition
            .leaf(0)
            .iter()
            .map(|&g| classes[g].unwrap_or('?'))
            .collect()
    }

    /// Each of `groups`' class (`'?'` for an unclassed group), in that order: the walk's own
    /// groups (a range leaf's are not leaf 0's, [`Self::leaf_classes_for_test`]).
    #[cfg(any(test, feature = "canon-tiers"))]
    pub(crate) fn group_classes_of(&self, groups: &[usize]) -> Vec<char> {
        let classes = crate::block_whir::slot_plan::frame_classes(&self.frame);
        groups
            .iter()
            .map(|&g| classes.get(g).copied().flatten().unwrap_or('?'))
            .collect()
    }

    /// kcreplay (test only): group `g`'s CPU tables' timestamp bases, in its table order, from
    /// [`crate::tables::cpu::timestamp_bases`] over every CPU table's height in table order (the
    /// frame's own rule).
    #[cfg(test)]
    pub(crate) fn kc_cpu_ts_bases(&self, g: usize) -> Vec<u64> {
        let refs = self.frame.airs.air_refs();
        let cpu: Vec<usize> = (0..refs.len())
            .filter(|&t| refs[t].name().split('[').next() == Some("CPU"))
            .collect();
        let heights: Vec<usize> = cpu
            .iter()
            .map(|&t| 1usize << self.frame.shapes[t].1)
            .collect();
        let bases = crate::tables::cpu::timestamp_bases(&heights);
        self.groups[g]
            .iter()
            .filter_map(|t| cpu.iter().position(|c| c == t).map(|k| bases[k]))
            .collect()
    }

    /// kcreplay (test only): each group's label replaced, as a range map would label it.
    #[cfg(test)]
    pub(crate) fn kc_relabel(&mut self, labels: Vec<usize>) {
        assert_eq!(labels.len(), self.groups.len());
        self.commit_labels = Some(labels);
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
    /// Lane 134: group `g`'s carried root count and commit-time answer slots (the front's
    /// shape a group), and the route-2 leaf's class sequence.
    pub(crate) fn ceiling_front_shape(&self, g: usize) -> (usize, usize) {
        (
            self.trees(&self.frame.stack_layouts[g]).len(),
            self.answer_slots(g),
        )
    }

    pub(crate) fn r2_classes(&self) -> Option<&str> {
        self.route2_leaf.as_ref().map(|l| l.classes.as_str())
    }

    pub(super) fn root_start(&self, g: usize) -> usize {
        self.frame.stack_layouts[..g]
            .iter()
            .map(|layout| self.trees(layout).len())
            .sum()
    }

    /// Where group `g`'s first commit-time answer sits: one a stacked
    /// polynomial of every group before it (route 2's front at data shape:
    /// [`Self::answer_slots`] of every group before it).
    fn answer_start(&self, g: usize) -> usize {
        (0..g).map(|k| self.answer_slots(k)).sum()
    }

    /// Route 2, the front at data shape (H1-CLOSING; lane r2e2e-19): under a `-chain` leaf every
    /// group's commit-time answers sit in its class's `t_cap` slots (the opening envelope's widest
    /// `t`: 4 for F, the last K, C, E, W and a full K; 1 for P), its `t` answers first and zeros
    /// past them; otherwise one slot a stacked polynomial.
    pub(crate) fn r2_front(&self) -> bool {
        self.route2_leaf.as_ref().is_some_and(|r| r.chain)
    }

    /// Group `g`'s answer slots ([`Self::r2_front`]).
    fn answer_slots(&self, g: usize) -> usize {
        let t = self.frame.stack_layouts[g].num_polys();
        if !self.r2_front() {
            return t;
        }
        let classes = crate::block_whir::slot_plan::frame_classes(&self.frame);
        let last_k = crate::block_whir::slot_plan::last_k_of(&classes);
        // Review R-ROUTE2-EMITINPUTS L3: no fallback to the statement's `t`. Governance's stream
        // routes (rule 5) require an opening envelope for every group's class, so this is
        // unreachable for a governed statement; reached, the derivation fails closed (a panic on the
        // verifier's derivation is a refusal, `levels::refuse_a_panic`).
        classes[g]
            .and_then(|c| super::route2_open::opening_envelope(c, Some(g) == last_k))
            .map(|(_, ts)| *ts.end())
            .unwrap_or_else(|| panic!("route 2: group {g} has no opening envelope (not governed)"))
    }

    /// The front's commit-time answers in the arena's layout: the proof's (one a stacked
    /// polynomial, group by group) at [`Self::answer_slots`], zeros past each group's `t`. The
    /// identity off the route-2 `-chain` leaf.
    pub fn r2_front_answers(&self, flat: &[FEE]) -> Result<Vec<FEE>, String> {
        if !self.r2_front() {
            return Ok(flat.to_vec());
        }
        let mut out = Vec::new();
        let mut at = 0usize;
        for (g, layout) in self.frame.stack_layouts.iter().enumerate() {
            let t = layout.num_polys();
            let slots = self.answer_slots(g);
            let answers = flat
                .get(at..at + t)
                .ok_or("route 2: the proof is short of commit-time answers")?;
            if t > slots {
                return Err(format!(
                    "route 2: group {g} has {t} commit-time answers, over its {slots} slots"
                ));
            }
            out.extend_from_slice(answers);
            out.extend(std::iter::repeat_n(FEE::zero(), slots - t));
            at += t;
        }
        if at != flat.len() {
            return Err(format!(
                "route 2: {} commit-time answers, the layouts state {at}",
                flat.len()
            ));
        }
        Ok(out)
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

/// D13 piece 5: [`out_halves`] from the output's byte cells (descriptor v5's OUTPUT record: one
/// cell a byte, digest-bound): each half the little-endian `u32` of four bytes. The record has
/// exactly the entry's 192 bytes, so no half is padded.
fn emit_out_halves(
    b: &mut LfmBuilder,
    bytes: &[super::builder::Felt],
) -> Vec<super::builder::Felt> {
    let _cs = super::builder::census_hook::Scope::new("emit_out_halves");
    assert_eq!(bytes.len() % 4, 0, "the pinned output is whole halves");
    let radix = b.felt_const(FE::from(256u64));
    bytes
        .chunks_exact(4)
        .map(|c| {
            let hi = b.mul_add(c[3], radix, c[2]);
            let hi = b.mul_add(hi, radix, c[1]);
            b.mul_add(hi, radix, c[0])
        })
        .collect()
}

/// The public output's bytes as literal slots ([`super::builder::LfmBuilder::felt_lit`]), one a byte.
fn out_byte_lits(b: &mut LfmBuilder, bytes: &[u8]) -> Vec<super::builder::Felt> {
    let _cs = super::builder::census_hook::Scope::new("out_byte_lits");
    bytes
        .iter()
        .map(|v| b.felt_lit(FE::from(u64::from(*v))))
        .collect()
}

/// D13 piece 5: the COMMIT-bus target ([`super::whir_epoch::emit_expected`]) over the output's byte
/// cells instead of constant bytes: the same fingerprint `Σ 1 / (z − Commit − (start + i)·α −
/// byte_i·α²)`, each byte a cell.
fn emit_expected_cells(
    b: &mut LfmBuilder,
    bytes: &[super::builder::Felt],
    start_index: u64,
    z: Ext,
    alpha: Ext,
) -> Ext {
    let _cs = super::builder::census_hook::Scope::new("emit_expected_cells");
    if bytes.is_empty() {
        return b.ext_const(&FEE::zero());
    }
    let alpha_sq = b.emul(alpha, alpha);
    let bus_id = b.ext_const(&FEE::from(crate::tables::types::BusId::Commit as u64));
    let base = b.esub(z, bus_id);
    let one = b.ext_const(&FEE::one());
    let mut sum: Option<Ext> = None;
    for (offset, byte) in bytes.iter().enumerate() {
        let index = b.ext_const(&-FEE::from(start_index + offset as u64));
        let term = b.emul_add(index, alpha, base);
        let weighted = b.emul_base(alpha_sq, *byte);
        let term = b.esub(term, weighted);
        let inverse = b.ediv(one, term);
        sum = Some(match sum {
            None => inverse,
            Some(running) => b.eadd(running, inverse),
        });
    }
    sum.expect("a non-empty public output")
}

/// The published words of the block's id ([`super::block_node::ID_WORDS`]): its
/// little-endian `u32` halves, four to a word, the last word zero-padded: two
/// words of eight halves at 32-byte nodes, three under `blake2b-320` (ten
/// halves, the third word `(h8, h9, 0, 0)`).
pub fn id_words(id: &Commitment) -> [LfmWord; super::block_node::ID_WORDS] {
    let halves = super::keccak_host::pack_stream(id);
    core::array::from_fn(|w| {
        core::array::from_fn(|l| halves.get(4 * w + l).copied().unwrap_or(FE::zero()))
    })
}

fn finish(b: LfmBuilder) -> Result<LfmProgram, String> {
    finish_leaf(b, Clock::default())
}

fn finish_leaf(b: LfmBuilder, clock: Clock) -> Result<LfmProgram, String> {
    finish_leaf_program(b, clock, true)
}

#[cfg(all(feature = "parallel", not(feature = "blake2b-320")))]
std::thread_local! {
    /// PoC (two cards): a leaf compiled under the census keeps emission order and hands its
    /// census marks to [`LEAF_CENSUS`] (the caller pages it beside the execution).
    pub(crate) static DEFER_LEAF_PAGING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(crate) static LEAF_CENSUS: std::cell::RefCell<Option<Vec<(usize, &'static str, bool)>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
std::thread_local! {
    /// Census harnesses (tests only): a program emitted under the census keeps its marks for
    /// the census; [`finish_leaf_program`] does not take them to page the program.
    pub(crate) static CENSUS_KEEPS_MARKS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn finish_leaf_program(b: LfmBuilder, clock: Clock, validate: bool) -> Result<LfmProgram, String> {
    let source = b.finish();
    clock.mark("leaf-emit-done");
    let t = std::time::Instant::now();
    // PoC (design B piece 5 on two cards): a caller that turned the census on gets the leaf
    // paged as the one-card level 1 is: the order from this walk's scopes beside the parallel
    // compile's row pass, the join in that order, the order kept for the records gather.
    #[cfg(all(feature = "parallel", not(feature = "blake2b-320")))]
    let program = {
        use super::builder::census_hook as hook;
        #[cfg(test)]
        let census_keeps = CENSUS_KEEPS_MARKS.with(|c| c.get());
        #[cfg(not(test))]
        let census_keeps = false;
        if hook::ON.with(|o| o.get()) && !census_keeps {
            hook::ON.with(|o| o.set(false));
            let census = hook::MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
            if DEFER_LEAF_PAGING.with(|d| d.get()) {
                // Deferred: the rows in emission order now, by today's serial compile (the
                // parallel one queues behind the base's openings on the shared pool), paged by
                // the caller beside the execution (`cluster_levels::prepare_range_leaf`).
                LEAF_CENSUS.with(|c| *c.borrow_mut() = Some(census));
                compile(source)
            } else {
                super::compiler::set_paged_marks(census);
                super::compiler::compile_parallel(source)
            }
        } else {
            compile(source)
        }
    };
    #[cfg(not(all(feature = "parallel", not(feature = "blake2b-320"))))]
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
    claims_block(&layout, &plan.id, &plan.public_output, words)
        && r2_desc_claims(plan, &layout, words)
}

/// [`top_claims`] over its parts: whether `words`, in `layout`, publish the
/// block id `id` (every one of its [`super::block_node::ID_WORDS`] words) and
/// the output `output`.
pub(crate) fn claims_block(
    layout: &BlockLayout,
    id: &Commitment,
    output: &[u8],
    words: &[(u32, LfmWord)],
) -> bool {
    if words.len() != layout.total()
        || words
            .iter()
            .enumerate()
            .any(|(i, (at, _))| *at as usize != i)
    {
        return false;
    }
    let id = id_words(id);
    (0..super::block_node::ID_WORDS).all(|h| words[layout.id(h)].1 == id[h])
        && out_halves(output)
            .iter()
            .enumerate()
            .all(|(i, v)| words[layout.out_half(i)].1 == base_word(*v))
}

/// D13 piece 6: in route 2's fixed mode, the published descriptor-digest words equal the digest
/// the verifier rebuilt from the one admitted statement (descriptor v5: the statement identity,
/// the slot / route / opening / member records, the transcript's state after the statement, the
/// public output and the legacy id). The ONE load-bearing statement comparison of the fixed
/// program: its program has no per-statement constant, so every statement cell it reads is a
/// descriptor cell under this digest. Without desc words: nothing to compare. On the TIGHT wire
/// (production) the final proof's public words are not transmitted: the verifier supplies them
/// from [`tight_public_words`] (this digest included) to the last level's verification, which is
/// where the comparison bites; here it is restated over the decoded words.
fn r2_desc_claims(plan: &WhirBlockPlan, layout: &BlockLayout, words: &[(u32, LfmWord)]) -> bool {
    if layout.desc_words == 0 {
        return true;
    }
    let Some(digest) = plan.r2_descriptor_digest() else {
        return false;
    };
    // Every lane of every word: a 40-byte digest's last 8 bytes and its two spare (zero) lanes.
    let lanes = super::route2_descriptor::desc_lanes(digest);
    layout.desc_words == R2_DESC_PUBLIC_WORDS
        && (0..layout.desc_words)
            .all(|h| words[layout.desc(h)].1 == lanes[h].map(|l| FE::from(u64::from(l))))
}

/// Piece 8 (D-ROUTE2-CLOSING section 8): the HOST half of descriptor v5, split from the leaf's
/// emission-only parts ([`Route2Leaf::with_descriptor`] calls it; so does the fixed-key verifier's
/// word builder [`fixed_public_words`]). Everything is a function of the admitted statement (its
/// bytes and calls, its public output), the admitted frame and the leaf geometry's caps: no
/// program, no AIR body, no prepared root.
pub(crate) struct R2V5Host {
    pub(crate) schedule: crate::block_whir::slot_plan::SlotSchedule,
    pub(crate) routes: Vec<super::route2_routing::StreamRoute>,
    pub(crate) members: Vec<u64>,
    pub(crate) seed: super::route2_front::FrontSeed,
    pub(crate) digest: super::route2_descriptor::DescDigest,
    pub(crate) arena: Vec<u64>,
}

pub(crate) fn r2_v5_host(
    frame: &BlockFrame,
    statement_bytes: &[u8],
    statement_calls: &[Vec<u8>],
    public_output: &[u8],
    caps_of: fn(char) -> Option<super::route2_routing::RouteCaps>,
    profile: super::route2_routing::R2Profile,
    openings: &[(usize, usize)],
    ceiling: bool,
) -> Result<R2V5Host, String> {
    let split = frame.split;
    let schedule = crate::block_whir::slot_plan::slot_schedule(frame)?;
    let routes = super::route2_routing::stream_routes_of(frame, &schedule, profile)?;
    let members = super::route2_open::member_record(frame, &schedule)?;
    // Lane 134: a ceiling leaf's own statement is a full one: every position present.
    let presence = ceiling.then(|| vec![true; schedule.classes.len()]);
    r2_v5_host_from_presence(
        schedule,
        routes,
        members,
        statement_bytes,
        statement_calls,
        public_output,
        caps_of,
        profile,
        openings,
        split.as_ref(),
        presence.as_deref(),
        None,
    )
}

/// [`r2_v5_host`] from the schedule, the routes and the member record it would derive from the
/// frame (N5: the admission core's direct outputs give them).
#[allow(clippy::too_many_arguments)]
pub(crate) fn r2_v5_host_from(
    schedule: crate::block_whir::slot_plan::SlotSchedule,
    routes: Vec<super::route2_routing::StreamRoute>,
    members: Vec<u64>,
    statement_bytes: &[u8],
    statement_calls: &[Vec<u8>],
    public_output: &[u8],
    caps_of: fn(char) -> Option<super::route2_routing::RouteCaps>,
    profile: super::route2_routing::R2Profile,
    openings: &[(usize, usize)],
    split: Option<&crate::block_whir::slot_plan::Split>,
) -> Result<R2V5Host, String> {
    r2_v5_host_from_presence(
        schedule,
        routes,
        members,
        statement_bytes,
        statement_calls,
        public_output,
        caps_of,
        profile,
        openings,
        split,
        None,
        None,
    )
}

/// [`r2_v5_host_from`]; lane 134: `presence` (a ceiling descriptor's PRESENCE record) and
/// `labels` (the present groups' native labels, given by the lift; `None`: the schedule's own).
#[allow(clippy::too_many_arguments)]
pub(crate) fn r2_v5_host_from_presence(
    schedule: crate::block_whir::slot_plan::SlotSchedule,
    routes: Vec<super::route2_routing::StreamRoute>,
    members: Vec<u64>,
    statement_bytes: &[u8],
    statement_calls: &[Vec<u8>],
    public_output: &[u8],
    caps_of: fn(char) -> Option<super::route2_routing::RouteCaps>,
    profile: super::route2_routing::R2Profile,
    openings: &[(usize, usize)],
    split: Option<&crate::block_whir::slot_plan::Split>,
    presence: Option<&[bool]>,
    labels: Option<Vec<usize>>,
) -> Result<R2V5Host, String> {
    let id = super::route2_routing::statement_identity(statement_calls);
    if statement_calls.concat() != statement_bytes {
        return Err("route 2: the statement's bytes are not its calls".into());
    }
    let seed = super::route2_front::front_seed(statement_bytes)?;
    // TEST FAULT (feature `r2-fault`, prototype only; must not exist in any PR):
    // `front-seed-rehash` moves the FRONT record's cv[0] by one AND rebuilds the digest over
    // it (the bind passes): a seed that matches the digest but not the statement.
    #[cfg(feature = "r2-fault")]
    let seed = {
        let mut seed = seed;
        if super::route2_open::r2_fault_word().as_deref() == Some("front-seed-rehash") {
            let moved = seed.cv[0].wrapping_add(1);
            eprintln!(
                "R2FAULT front-seed-rehash: cv[0] {} -> {moved}, digest rebuilt over it",
                seed.cv[0]
            );
            seed.cv[0] = moved;
        }
        seed
    };
    let legacy_id = crate::statement::elf_digest(statement_bytes);
    // The LABEL record: every group's commit-time label, the one split-aware derivation.
    let labels = match labels {
        Some(l) => l,
        None => crate::block_whir::slot_plan::split_labels(
            &schedule.classes.chars().map(Some).collect::<Vec<_>>(),
            split,
        )?,
    };
    let (_, digest, arena) = super::route2_front::descriptor_v5_with_presence(
        &id,
        profile.byte(),
        &schedule,
        &routes,
        caps_of,
        openings,
        &members,
        &seed,
        public_output,
        &legacy_id,
        &labels,
        presence,
    )?;
    Ok(R2V5Host {
        schedule,
        routes,
        members,
        seed,
        digest,
        arena,
    })
}

/// Piece 8: what the fixed-key verifier takes from its key entry to build the words (the entry's
/// top layout and leaf geometry; never from the environment or the file: ruling D-a (i)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FixedWordsShape {
    /// The top layout's state words (the wrap hash's words per root).
    pub(crate) state_words: usize,
    /// The leaf geometry: the staircase (`stair-replace-chain`) or the rectangle.
    pub(crate) stair: bool,
    /// Piece 2: the key entry's profile (the statement's must be it).
    pub(crate) profile: super::route2_routing::R2Profile,
}

impl FixedWordsShape {
    /// The fixed chain's words' shape (final reviews L3): the BLAKE3 state words and the geometry
    /// of [`R2_FIXED_LEAF_MODE`], the one constant that names the fixed leaf (the load derives the
    /// leaf from it, the words follow it here), at the tight profile ([`Self::with_profile`]
    /// sets an entry's).
    pub(crate) fn of_fixed_leaf() -> Self {
        Self {
            state_words: super::proof_arena::words_per_root_for(super::edsl::WrapHash::Blake3),
            stair: leaf_geometry(R2_FIXED_LEAF_MODE) == "stair",
            profile: super::route2_routing::R2Profile::Tight,
        }
    }

    /// This shape at the key entry's profile.
    pub(crate) fn with_profile(self, profile: super::route2_routing::R2Profile) -> Self {
        Self { profile, ..self }
    }
}

/// A leaf mode's geometry word (`stair` or `rect`): `mode` without its `-chain` and `-replace`
/// suffixes, as [`Route2Leaf::from_mode`] reads it.
pub(crate) fn leaf_geometry(mode: &str) -> &str {
    let mode = mode.strip_suffix("-chain").unwrap_or(mode);
    mode.strip_suffix("-replace").unwrap_or(mode)
}

/// Piece 8: the fixed-key verifier's ONE word builder. The last level's public words from the
/// admitted statement S (its bytes and calls under the frame's tag, ELF digest and config), the
/// admitted frame and the key entry's [`FixedWordsShape`]: `Keccak256(S)`'s two id words, the
/// state placeholders, the output halves, the descriptor v5 digest's two words. Equal to
/// [`tight_public_words`] of the plan derived in the fixed mode, with no level-1 points (the fixed
/// chain writes none), without deriving that plan.
pub(crate) fn fixed_public_words(
    statement: BlockStatement<'_>,
    frame: &BlockFrame,
    shape: FixedWordsShape,
) -> Result<(Vec<LfmWord>, std::ops::Range<usize>), String> {
    let elf_digest = frame.decoded.elf_digest();
    let statement_bytes = block_statement_bytes(statement, &frame.tag, elf_digest, &frame.config);
    let statement_calls =
        block_statement_calls_with_digest(statement, &frame.tag, elf_digest, &frame.config)?;
    let caps_of = shape.profile.caps(shape.stair);
    let openings = super::route2_open::check_opening_shapes(frame)?;
    let host = r2_v5_host(
        frame,
        &statement_bytes,
        &statement_calls,
        statement.public_output,
        caps_of,
        shape.profile,
        &openings,
        false,
    )?;
    Ok(fixed_words_of(statement, &statement_bytes, &host, shape))
}

/// N5 (design D-ROUTE2-FIXED-ADMISSION section 2): [`fixed_public_words`] on the admission core's
/// DIRECT outputs (front end K: no frame, no AIR): the schedule and routes of
/// [`super::route2_admit::admit`], the member record of
/// [`super::route2_admit::admit_late`], the openings from the core's stacks (rule 5 checked their
/// envelopes), the statement bytes under the key's tag, ELF digest and the keyed frame's config.
/// Equal to [`tight_public_words`] of the fixed plan (the census test).
#[allow(clippy::too_many_arguments)]
pub(crate) fn fixed_public_words_direct(
    statement: BlockStatement<'_>,
    tag: &[u8],
    elf_digest: &Commitment,
    config: &multilinear::whir_chain::ChainConfig,
    admitted: &super::route2_admit::AdmitOut,
    members: Vec<u64>,
    shape: FixedWordsShape,
) -> Result<(Vec<LfmWord>, std::ops::Range<usize>), String> {
    let statement_bytes = block_statement_bytes(statement, tag, elf_digest, config);
    let statement_calls = block_statement_calls_with_digest(statement, tag, elf_digest, config)?;
    // Piece 2: the statement's profile (the admission core's selection) is the entry's.
    if admitted.profile != shape.profile {
        return Err(format!(
            "route 2: the statement's profile {:?} is not the entry's {:?}",
            admitted.profile, shape.profile
        ));
    }
    let caps_of = shape.profile.caps(shape.stair);
    let openings: Vec<(usize, usize)> = admitted
        .layouts
        .iter()
        .map(|l| (l.n_stack(), l.num_polys()))
        .collect();
    let host = r2_v5_host_from(
        admitted.schedule.clone(),
        admitted.routes.clone(),
        members,
        &statement_bytes,
        &statement_calls,
        statement.public_output,
        caps_of,
        shape.profile,
        &openings,
        statement.split.as_ref(),
    )?;
    Ok(fixed_words_of(statement, &statement_bytes, &host, shape))
}

impl WhirBlockPlan {
    /// ★ Lane 134: this (governed, fixed-mode) plan's statement lifted onto the ceiling class
    /// sequence `classes_t` ([`super::route2_ceiling::lift`]) and its ceiling descriptor host
    /// (presence from the placement; `forged`: a prover's other presence, tests only). The host's
    /// derivation, the same for the prover's arena and the verifier's digest.
    pub(crate) fn ceiling_host(
        &self,
        classes_t: &str,
        forged: Option<Vec<bool>>,
    ) -> Result<(R2V5Host, super::route2_ceiling::Placement), String> {
        let l = self
            .route2_leaf
            .as_ref()
            .ok_or("route 2 ceiling: the statement's plan has no route-2 leaf")?;
        let frame = &self.frame;
        let schedule = crate::block_whir::slot_plan::slot_schedule(frame)?;
        let routes = super::route2_routing::stream_routes_of(frame, &schedule, l.profile)?;
        let members = super::route2_open::member_record(frame, &schedule)?;
        let labels = crate::block_whir::slot_plan::split_labels(
            &schedule.classes.chars().map(Some).collect::<Vec<_>>(),
            frame.split.as_ref(),
        )?;
        let lifted = super::route2_ceiling::lift(
            classes_t,
            &schedule,
            &routes,
            &members,
            &l.openings,
            &labels,
        )?;
        let presence = forged.unwrap_or_else(|| lifted.placement.presence.clone());
        let bytes = self.statement_calls.concat();
        let host = r2_v5_host_from_presence(
            lifted.schedule,
            lifted.routes,
            lifted.members,
            &bytes,
            &self.statement_calls,
            &self.public_output,
            l.caps_of,
            l.profile,
            &lifted.openings,
            None,
            Some(&presence),
            Some(lifted.labels),
        )?;
        Ok((host, lifted.placement))
    }

    /// Lane 134 (the prover under a ceiling target): this plan's descriptor replaced by its
    /// ceiling lift onto `classes_t`, so the words the prover derives and checks its final
    /// against are the ceiling verifier's.
    pub(crate) fn set_ceiling_descriptor(&mut self, classes_t: &str) -> Result<(), String> {
        let (host, _) = self.ceiling_host(classes_t, None)?;
        let l = self
            .route2_leaf
            .as_mut()
            .ok_or("route 2 ceiling: no route-2 leaf")?;
        l.descriptor = Some((host.arena, host.digest));
        Ok(())
    }

    /// Lane 134: the fixed words a verifier expects of `statement` under `host` (a ceiling
    /// descriptor), at this plan's profile: [`fixed_public_words_direct`]'s words.
    pub(crate) fn ceiling_fixed_words(
        &self,
        statement: BlockStatement<'_>,
        host: &R2V5Host,
    ) -> Result<(Vec<LfmWord>, std::ops::Range<usize>), String> {
        let l = self.route2_leaf.as_ref().ok_or("no route-2 leaf")?;
        let shape = FixedWordsShape::of_fixed_leaf().with_profile(l.profile);
        Ok(fixed_words_of(
            statement,
            &self.statement_calls.concat(),
            host,
            shape,
        ))
    }
}

/// ★ Lane 134: [`fixed_public_words_direct`] under a CEILING entry of class sequence
/// `classes_t`: the admission core's outputs lifted onto the ceiling
/// ([`super::route2_ceiling::lift`]), presence from the placement (the host's, from the admitted
/// statement alone), the statement's own labels on the present positions.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fixed_public_words_ceiling(
    statement: BlockStatement<'_>,
    tag: &[u8],
    elf_digest: &Commitment,
    config: &multilinear::whir_chain::ChainConfig,
    admitted: &super::route2_admit::AdmitOut,
    members: Vec<u64>,
    shape: FixedWordsShape,
    classes_t: &str,
) -> Result<(Vec<LfmWord>, std::ops::Range<usize>), String> {
    let statement_bytes = block_statement_bytes(statement, tag, elf_digest, config);
    let statement_calls = block_statement_calls_with_digest(statement, tag, elf_digest, config)?;
    if admitted.profile != shape.profile {
        return Err(format!(
            "route 2: the statement's profile {:?} is not the entry's {:?}",
            admitted.profile, shape.profile
        ));
    }
    let caps_of = shape.profile.caps(shape.stair);
    let openings: Vec<(usize, usize)> = admitted
        .layouts
        .iter()
        .map(|l| (l.n_stack(), l.num_polys()))
        .collect();
    let labels = crate::block_whir::slot_plan::split_labels(
        &admitted
            .schedule
            .classes
            .chars()
            .map(Some)
            .collect::<Vec<_>>(),
        statement.split.as_ref(),
    )?;
    let lifted = super::route2_ceiling::lift(
        classes_t,
        &admitted.schedule,
        &admitted.routes,
        &members,
        &openings,
        &labels,
    )?;
    let host = r2_v5_host_from_presence(
        lifted.schedule,
        lifted.routes,
        lifted.members,
        &statement_bytes,
        &statement_calls,
        statement.public_output,
        caps_of,
        shape.profile,
        &lifted.openings,
        None,
        Some(&lifted.placement.presence),
        Some(lifted.labels),
    )?;
    Ok(fixed_words_of(statement, &statement_bytes, &host, shape))
}

/// The words of [`fixed_public_words`] from the statement bytes and the descriptor host.
fn fixed_words_of(
    statement: BlockStatement<'_>,
    statement_bytes: &[u8],
    host: &R2V5Host,
    shape: FixedWordsShape,
) -> (Vec<LfmWord>, std::ops::Range<usize>) {
    let id = crate::statement::elf_digest(statement_bytes);
    let halves = out_halves(statement.public_output);
    let layout = BlockLayout::top(shape.state_words, halves.len()).with_desc(R2_DESC_PUBLIC_WORDS);
    let mut words = Vec::with_capacity(layout.total());
    words.extend(id_words(&id));
    let state = layout.state(0)..layout.state(layout.state_words);
    words.resize(state.end, base_word(FE::zero()));
    words.extend(halves.into_iter().map(base_word));
    let lanes = super::route2_descriptor::desc_lanes(&host.digest);
    words.extend(lanes.map(|w| w.map(|l| FE::from(u64::from(l)))));
    (words, state)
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
    if layout.desc_words > 0 {
        let digest = plan
            .r2_descriptor_digest()
            .expect("route 2's fixed mode has its descriptor");
        let lanes = super::route2_descriptor::desc_lanes(digest);
        // TEST FAULT (feature `r2-fault`, prototype only; must not exist in any PR):
        // `verify-desc-zero`: the verifier expects zero descriptor words (an honest proof must
        // then be refused: the published digest is part of the verified statement).
        #[cfg(feature = "r2-fault")]
        let zero = super::route2_open::r2_fault_word().as_deref() == Some("verify-desc-zero");
        #[cfg(not(feature = "r2-fault"))]
        let zero = false;
        words.extend((0..layout.desc_words).map(|h| {
            if zero {
                base_word(FE::zero())
            } else {
                lanes[h].map(|l| FE::from(u64::from(l)))
            }
        }));
    }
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
        #[cfg(test)]
        let _walk_timer = super::builder::census_hook::ShapesTimer::new();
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

    /// [`Self::build`] over every listed body (`refs[s]` at `shapes[s]`), each distinct
    /// `(body, width, variables)` derived once and cloned for its repeats: a class list holds many
    /// slots of one kind's body at one capacity. The same layouts and buses.
    pub(crate) fn build_dedup(
        refs: &[&'a DynAir<'a>],
        shapes: &[(usize, usize)],
    ) -> Result<Self, String> {
        let key = |s: usize| {
            (
                refs[s] as *const DynAir<'a> as *const () as usize,
                shapes[s],
            )
        };
        let mut first: Vec<usize> = Vec::with_capacity(refs.len());
        let mut distinct: Vec<usize> = Vec::new();
        for s in 0..refs.len() {
            match distinct.iter().position(|&d| key(d) == key(s)) {
                Some(i) => first.push(i),
                None => {
                    first.push(distinct.len());
                    distinct.push(s);
                }
            }
        }
        let built = Self::build(refs, shapes, &distinct)?;
        Ok(Self {
            layouts: first.iter().map(|&i| built.layouts[i].clone()).collect(),
            buses: first.iter().map(|&i| built.buses[i].clone()).collect(),
        })
    }

    /// Schedule v2 (test only): shapes assembled from a release table's layouts and buses.
    #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
    pub(crate) fn from_parts(
        layouts: Vec<TableLayout<'a, GoldilocksField, GoldilocksExtension>>,
        buses: Vec<Vec<InteractionShape<GoldilocksExtension>>>,
    ) -> Self {
        Self { layouts, buses }
    }

    pub(crate) fn table_shapes(&self) -> Vec<TableShape<'_>> {
        self.layouts
            .iter()
            .zip(&self.buses)
            .map(|(layout, bus)| Self::table_shape(layout, bus))
            .collect()
    }

    /// One table's [`TableShape`]: its layout's DAG, factors and sizes, and its bus.
    pub(crate) fn table_shape<'s>(
        layout: &'s TableLayout<'_, GoldilocksField, GoldilocksExtension>,
        bus: &'s [InteractionShape<GoldilocksExtension>],
    ) -> TableShape<'s> {
        TableShape {
            ir: layout.shape(),
            bus,
            kinds: layout.kinds(),
            num_columns: layout.num_columns(),
            num_vars: layout.num_vars(),
        }
    }

    /// Each table's bus, by reference.
    pub(crate) fn buses_ref(&self) -> Vec<&[InteractionShape<GoldilocksExtension>]> {
        self.buses.iter().map(Vec::as_slice).collect()
    }

    /// The batched argue's plan over these tables, the host's own
    /// [`stark::multilinear_table::argue_plan`] at the format's cap: the bins
    /// are part of the transcript, so the leaf never restates them.
    pub(crate) fn argue_plan(
        &self,
        planning: BatchedPlanning,
    ) -> stark::multilinear_table::ArguePlan {
        Self::argue_plan_of(self.layouts.iter(), planning)
    }

    /// [`Self::argue_plan`] over `layouts`.
    pub(crate) fn argue_plan_of<'l>(
        layouts: impl Iterator<Item = &'l TableLayout<'l, GoldilocksField, GoldilocksExtension>>,
        planning: BatchedPlanning,
    ) -> stark::multilinear_table::ArguePlan {
        let shapes: Vec<stark::multilinear_table::ArgueShape> = layouts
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
        let bus_of = |id: u64| math::field::element::FieldElement::<GoldilocksExtension>::from(id);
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
            // Each member's class interactions are its own laid out (`self.buses`, one shape an
            // interaction in its AIR's order: `interaction_shapes`) kept by the split's rule (a
            // local bus or not, order kept: `split_by_class`); never laid out again.
            let buses = split
                .members
                .iter()
                .map(|&t| {
                    let all = statements[t].interactions;
                    let laid = &self.buses[t];
                    if laid.len() != all.len()
                        || laid
                            .iter()
                            .zip(all)
                            .any(|(shape, i)| shape.bus_id != bus_of(i.bus_id))
                    {
                        return Err(format!(
                            "a class's bus: table {t}'s {} laid interactions are not its {}",
                            laid.len(),
                            all.len()
                        ));
                    }
                    Ok(laid
                        .iter()
                        .zip(all)
                        .filter(|(_, i)| buses.contains(&i.bus_id) == local)
                        .map(|(shape, _)| shape.clone())
                        .collect())
                })
                .collect::<Result<_, String>>()?;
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
            src: None,
        })
    }
}

/// A local group's two LogUp classes ([`Shapes::classes`]).
pub(crate) struct GroupClasses {
    tables: usize,
    pub(crate) global: super::whir_batch::ClassShapes,
    pub(crate) local: super::whir_batch::ClassShapes,
    /// Where the classes' buses come from, when that is release entries alone ([`ClassSrc`]);
    /// `None` otherwise (an instance kind's bus, a built shape): nothing is cached on it.
    pub(crate) src: Option<ClassSrc>,
}

/// The source of a split's buses when every table's bus is its release entry's (the release
/// shape table's `holds_bus`, the table taken by its process identity
/// [`lean_plan::ShapeTable::id`]): the shape table, each table's (kind, width, height)
/// entry in group order, and the local bus ids the split filters on. Each class's members, plan
/// and buses are a function of these alone (the members' statements and buses are the entries'),
/// so the classifier caches the classes' bus decisions on it.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ClassSrc {
    pub(crate) table: u64,
    pub(crate) entries: Vec<(String, usize, usize)>,
    pub(crate) buses: Vec<u64>,
}

impl ClassSrc {
    /// The bus source of a split over the tables `list` (AIR indices, group order) under the
    /// local bus ids `buses`: `Some` exactly when the shape table `table` (an identified one)
    /// gives every table its bus from its entry, [`lean_plan::ShapeTable::shapes_for`]'s
    /// rule (an entry it holds, of a kind that is not an instance kind: `holds_bus`); an instance
    /// kind's bus carries its own block's constants, so a split with one names no source.
    #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
    pub(crate) fn of(
        table: Option<&lean_plan::ShapeTable>,
        refs: &[&DynAir<'_>],
        shapes: &[(usize, usize)],
        list: &[usize],
        buses: &[u64],
    ) -> Option<Self> {
        let table = table.filter(|t| t.id() != 0)?;
        let entries = list
            .iter()
            .map(|&t| {
                let name = refs[t].name();
                let kind = name.split(['[', ':']).next().unwrap_or(name);
                let (w, h) = shapes[t];
                table
                    .holds_bus(kind, w, h)
                    .then(|| (kind.to_string(), w, h))
            })
            .collect::<Option<Vec<_>>>()?;
        Some(Self {
            table: table.id(),
            entries,
            buses: buses.to_vec(),
        })
    }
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
    digests: &[stark::multilinear_block::TableDigest],
) -> ClassKey {
    list.iter()
        .zip(&owned.layouts)
        .zip(digests)
        .map(|((&t, layout), digest)| {
            let name = refs[t].name();
            let family = name.split('[').next().unwrap_or(name).to_string();
            let digest = if local_fault!(KeyWithoutDigest) {
                [0; multilinear::whir_hash::WHIR_DIGEST_BYTES]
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
    cap: Option<usize>,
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
    let mut cost = super::whir_batch::local_ladders_cost(plan, ladder, schedule, cap);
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
pub(crate) enum Route {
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
    route_for_air(air, table)
}

/// [`route_for`]'s routes read from the AIR alone (its name and its preprocessed columns): the
/// CPU's TIMESTAMP, BITWISE, LOCAL_BYTES, the constant tables and JUMPDEST_STEP. Also the key build's grid
/// (`route2_key_build`, audit pin N4-8), which runs it on canonical kind AIRs outside a statement.
pub(crate) fn route_for_air(air: &DynAir<'_>, table: usize) -> Result<Route, String> {
    // A CPU table's TIMESTAMP is checked by its closed form, by name and with its
    // AIR's one preprocessed column: never materialised (2^21 rows a table).
    if air.name().starts_with(super::whir_epoch::CPU_NAME_PREFIX)
        && air.num_precomputed_columns() == crate::tables::cpu::NUM_PRECOMPUTED_COLS
    {
        return Ok(Route::Timestamp);
    }
    if crate::block_whir::slot_plan::kind_of(air.name()) == "LOCAL_BYTES"
        && air.num_precomputed_columns() == crate::tables::local_bytes::NUM_PRECOMPUTED_COLS
    {
        return Ok(Route::LocalBytes);
    }
    // BITWISE is checked by its closed form, by name and with its AIR's declared columns: never
    // materialised (2^20 rows of 11 columns, which the match below would only test for being
    // non-empty). The verifier builds the AIR, its columns with it (`lib.rs`).
    if air.name() == BITWISE_NAME
        && air.num_precomputed_columns() == crate::tables::bitwise::NUM_PRECOMPUTED_COLS
    {
        return Ok(Route::Bitwise);
    }
    let columns = air.precomputed_columns();
    if columns.is_empty() {
        return Ok(Route::None);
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
    let _cs = super::builder::census_hook::Scope::new("emit_front");
    let (carried, answers) = hint_front(b, plan, arena, at);
    front_transcript(b, plan, carried, answers, None, None, None)
}

/// The front's hinted cells: every round-0 root, then the commit-time answers
/// ([`WhirBlockPlan::answer_slots`] a group).
fn hint_front(
    b: &mut LfmBuilder,
    plan: &WhirBlockPlan,
    arena: super::instr::ArenaId,
    at: &mut u32,
) -> (Vec<Cell>, Vec<Ext>) {
    let num_roots: usize = plan
        .frame
        .stack_layouts
        .iter()
        .map(|layout| plan.trees(layout).len())
        .sum();
    let num_answers: usize = (0..plan.frame.stack_layouts.len())
        .map(|g| plan.answer_slots(g))
        .sum();
    // A root is the plan's digest width in words: one under Poseidon1, two
    // under BLAKE3.
    let carried: Vec<Cell> = (0..num_roots * plan.digest_words())
        .map(|_| {
            let _s = super::builder::census_hook::Scope::new("front_hint");
            let cell = b.hint_word(arena, *at);
            *at += 1;
            cell
        })
        .collect();
    let answers: Vec<Ext> = (0..num_answers)
        .map(|_| {
            let _s = super::builder::census_hook::Scope::new("front_hint");
            let cell = b.hint_word(arena, *at);
            *at += 1;
            cell.as_ext()
        })
        .collect();
    (carried, answers)
}

/// Lane 134: a ceiling front's carried roots, group by group (`groups[g]`: the group's first root
/// and root count; `carried`: the roots' cells, one digest width each). A maskable group's roots
/// are absorbed under its presence cell, every other group's always.
pub(crate) fn absorb_ceiling_roots(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    maskable: &[bool],
    presence: &[super::builder::Felt],
    groups: &[(usize, usize)],
    carried: &[Cell],
) {
    let dw = super::edsl::digest_words(b) as usize;
    for (g, &(at, n)) in groups.iter().enumerate() {
        for r in 0..n {
            let root = &carried[dw * (at + r)..dw * (at + r + 1)];
            let digest = super::edsl::WrapDigest::from_cells(root);
            if maskable[g] {
                transcript.absorb_root_if(b, presence[g], digest);
            } else {
                transcript.absorb_root(b, digest);
            }
        }
    }
}

/// The front's main transcript over the hinted cells: the statement, the roots, the commit-time
/// answers, then `z, α, β`. With `live` (route 2's front at data shape, one entry an answer
/// slot: `None` a slot live in every statement of the tuple, `Some([t > p])` a variable group's
/// slot from its descriptor opening cells) the live answers are compacted in group order
/// ([`super::route2_routing::emit_compact_exts`]) and absorbed as ONE bounded tail of `Σ t`
/// values before the draws: the native bytes in the native order.
///
/// With `seed` (D13 piece 4, route 2's `-chain` leaf; `live` is then `Some`) the sponge starts
/// from the seed's cells, the transcript's state after the statement: the statement is not
/// emitted; the roots are one fixed run; each answer slot is absorbed in slot order, by
/// `absorb_ext` when always live and by `absorb_exts_if` under its `[t > p]` bit otherwise (a
/// bounded tail after a seed is refused by name). Without a seed: today's front.
fn front_transcript(
    b: &mut LfmBuilder,
    plan: &WhirBlockPlan,
    carried: Vec<Cell>,
    answers: Vec<Ext>,
    live: Option<&[Option<super::builder::Felt>]>,
    seed: Option<super::route2_sponge::FrontSeedCells>,
    presence: Option<&[super::builder::Felt]>,
) -> Front {
    let seeded = seed.is_some();
    let mut transcript = match seed {
        Some(seed) => WhirTranscript::seeded(seed),
        None => {
            let mut transcript = WhirTranscript::for_builder(b);
            // ZisK's sponge binds each call's length: the statement call by call.
            for call in &plan.statement_calls {
                transcript.absorb_const_bytes(call);
            }
            transcript
        }
    };
    let derived: Vec<LfmWord> = plan
        .prepared
        .iter()
        .flat_map(|p| {
            p.roots.iter().flat_map(|root| {
                super::proof_arena::commitment_words_for(&root[..], plan.wrap_hash())
            })
        })
        .collect();
    match presence {
        // Lane 134: a ceiling front absorbs a maskable group's roots only when it is present
        // (`append_halves_if` under its presence cell): projected onto the present groups, the
        // byte stream is the statement's native one. The prepared roots (the page group's)
        // follow, always.
        Some(presence) => {
            assert!(seeded, "a ceiling front is the seeded one");
            let maskable = super::route2_front::maskable_groups(
                &plan.route2_leaf.as_ref().expect("a ceiling leaf").classes,
            );
            let groups: Vec<(usize, usize)> = (plan.frame.stack_layouts.iter().enumerate())
                .map(|(g, layout)| (plan.root_start(g), plan.trees(layout).len()))
                .collect();
            absorb_ceiling_roots(b, &mut transcript, &maskable, presence, &groups, &carried);
            emit_absorb_roots(b, &mut transcript, &[], &derived);
        }
        None => emit_absorb_roots(b, &mut transcript, &carried, &derived),
    }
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
    match live {
        Some(live) if seeded => {
            assert_eq!(live.len(), answers.len(), "a live bit an answer slot");
            for (answer, bit) in answers.iter().zip(live) {
                match bit {
                    None => transcript.absorb_ext(b, *answer),
                    Some(bit) => transcript.absorb_exts_if(b, *bit, &[*answer]),
                }
            }
        }
        Some(live) => emit_front_answer_tail(b, &mut transcript, &answers, live),
        None if !late => {
            for answer in &answers[skipped..] {
                let _s = super::builder::census_hook::Scope::new("front_answer");
                transcript.absorb_ext(b, *answer);
            }
        }
        None => {}
    }
    let z = transcript.sample_ext(b);
    let alpha = transcript.sample_ext(b);
    let beta = transcript.sample_ext(b);
    if late && live.is_none() {
        for answer in &answers {
            transcript.absorb_ext(b, *answer);
        }
    }
    let state = transcript.state_digest_wide(b);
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
    fork.absorb_const_bytes(&super::builder::census_hook::absorbed_fork(g as u64).to_le_bytes());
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
    // The 160-bit suite (BLAKE2b, three-word nodes) keeps the emitter's own form; the
    // value-blind body is BLAKE3's.
    #[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
    return legacy_emit_commit_ood_transcript(b, prefix, roots, n_stack, log_size);
    #[allow(unreachable_code)]
    {
        let mut transcript = WhirTranscript::for_builder(b);
        let point =
            kc_body::block::emit_commit_ood(b, &mut transcript, prefix, roots, n_stack, log_size);
        (point, transcript)
    }
}

/// The pre-port emitter: the 160-bit suite's (BLAKE2b) form, and the stage-2 test oracle.
#[cfg(any(test, feature = "blake2b-256", feature = "blake2b-320"))]
fn legacy_emit_commit_ood_transcript(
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

/// [`emit_commit_ood_transcript`] over group `g`'s prefix with its label as `label`: the constant
/// prefix ([`stark::multilinear_block::commit_ood_prefix`]) for a constant, else the same bytes
/// with the label's eight absorbed from its cell (route 2: the descriptor's LABEL cell).
pub(crate) fn emit_commit_ood_transcript_labelled(
    b: &mut LfmBuilder,
    label: super::route2_open::CommitLabel,
    layout: &multilinear::stacking::StackedLayout,
    config: &multilinear::whir_chain::ChainConfig,
    roots: &[Cell],
) -> (Vec<Ext>, WhirTranscript) {
    let (n_stack, log_size) = (layout.n_stack(), layout.n_stack() + config.log_blowup);
    // The value-blind body's ([`kc_body::block::emit_commit_ood_labelled`]) for a constant label;
    // a label cell (route 2) and the 160-bit suite (BLAKE2b) keep the form below.
    if !cfg!(any(feature = "blake2b-256", feature = "blake2b-320"))
        && !kc_legacy()
        && let super::route2_open::CommitLabel::Const(c) = label
    {
        let prefix = stark::multilinear_block::commit_ood_prefix(
            super::builder::census_hook::absorbed_label(c) as usize,
            layout,
            config,
        );
        let mut transcript = WhirTranscript::for_builder(b);
        let point = kc_body::block::emit_commit_ood_labelled(
            b,
            &mut transcript,
            &prefix,
            roots,
            n_stack,
            log_size,
        );
        return (point, transcript);
    }
    let _cs = super::builder::census_hook::Scope::new("emit_commit_ood_transcript_labelled");
    let super::route2_open::CommitLabel::Cell(_) = label else {
        let super::route2_open::CommitLabel::Const(c) = label else {
            unreachable!()
        };
        let prefix = stark::multilinear_block::commit_ood_prefix(
            super::builder::census_hook::absorbed_label(c) as usize,
            layout,
            config,
        );
        // KC_LEGACY: the pre-port emitter, the port test's oracle for the body's form above.
        #[cfg(test)]
        if kc_legacy() {
            return legacy_emit_commit_ood_transcript(b, &prefix, roots, n_stack, log_size);
        }
        return emit_commit_ood_transcript(b, &prefix, roots, n_stack, log_size);
    };
    assert!(n_stack <= log_size, "the stack lies inside its domain");
    let mut transcript = WhirTranscript::for_builder(b);
    label.absorb(b, &mut transcript);
    // The prefix's words after the label, as `commit_ood_prefix` writes them.
    let mut rest = Vec::with_capacity(32);
    for word in [
        layout.n_stack() as u64,
        layout.num_polys() as u64,
        config.log_blowup as u64,
        config.fold_word(),
    ] {
        rest.extend_from_slice(&word.to_le_bytes());
    }
    transcript.absorb_const_bytes(&rest);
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

/// Group `g`'s commit-time label in level 1: the descriptor's LABEL cell in a route-2 leaf (the
/// cell the bound digest hashes), else the plan's constant.
fn group_commit_label(
    plan: &WhirBlockPlan,
    front: Option<&LeafFront>,
    g: usize,
) -> Result<super::route2_open::CommitLabel, String> {
    match front.and_then(|f| f.r2_labels.as_ref()) {
        Some(cells) => cells
            .get(g)
            .copied()
            .map(super::route2_open::CommitLabel::Cell)
            .ok_or_else(|| format!("group {g}: no LABEL cell in the descriptor")),
        None => Ok(super::route2_open::CommitLabel::Const(
            plan.commit_label(g) as u64
        )),
    }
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

/// Route 2, the front at data shape (H1-CLOSING M1): a bounded local group's continuation
/// `answers[..t] ‖ suffix` (the label and the table digests, constants) as ONE bounded tail of
/// the local sponge's segment: each reachable `t`'s byte string built from the answer slots'
/// halves and the suffix's, the strings muxed by `t`'s one-hot (`(t, bit)` pairs, the
/// descriptor's opening cells), the length `24·t + |suffix|` the same one-hot's sum. A dead slot
/// enters no candidate (the answer share holds it zero).
pub(crate) fn emit_r2_local_tail(
    b: &mut LfmBuilder,
    own: &mut WhirTranscript,
    answers: &[Ext],
    suffix: &[u8],
    t_onehot: &[(usize, super::builder::Felt)],
) -> Result<(), String> {
    use super::transcript_replay::felt_be_halves;
    const PER_EXT: usize = 24;
    if !suffix.len().is_multiple_of(4) {
        return Err(format!(
            "route 2: the local continuation's suffix of {} bytes is not whole halves",
            suffix.len()
        ));
    }
    let t_max = t_onehot.iter().map(|x| x.0).max().unwrap_or(0);
    if t_max > answers.len() || t_onehot.iter().any(|x| x.0 == 0) {
        return Err(format!(
            "route 2: the local continuation's t one-hot over {:?}, {} answer slots",
            t_onehot.iter().map(|x| x.0).collect::<Vec<_>>(),
            answers.len()
        ));
    }
    let ans: Vec<Vec<super::builder::Felt>> = answers[..t_max]
        .iter()
        .map(|a| {
            let lanes = b.unpack(a.as_cell());
            lanes[..3]
                .iter()
                .flat_map(|&c| felt_be_halves(b, c))
                .collect()
        })
        .collect();
    let sfx: Vec<super::builder::Felt> = suffix
        .chunks_exact(4)
        .map(|c| {
            let v = u32::from_le_bytes(c.try_into().expect("four bytes"));
            b.felt_const(FE::from(u64::from(v)))
        })
        .collect();
    let total = ans.len() * PER_EXT / 4 + sfx.len();
    let zero = b.felt_const(FE::zero());
    let mut out: Vec<Option<super::builder::Felt>> = vec![None; total];
    let mut len = zero;
    let mut reachable = Vec::with_capacity(t_onehot.len());
    for &(t, bit) in t_onehot {
        let cand = ans[..t].iter().flatten().chain(&sfx);
        for (i, &h) in cand.enumerate() {
            let w = b.mul(bit, h);
            out[i] = Some(match out[i] {
                None => w,
                Some(acc) => b.add(acc, w),
            });
        }
        let bytes = PER_EXT * t + suffix.len();
        let c = b.felt_const(FE::from(bytes as u64));
        len = b.mul_add(bit, c, len);
        reachable.push(bytes);
    }
    let halves: Vec<super::builder::Felt> = out.into_iter().map(|h| h.unwrap_or(zero)).collect();
    own.absorb_halves_bounded(&halves, len, &reachable);
    Ok(())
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
/// [`LOCAL_LOGUP_LABEL`]: stark::multilinear_block::local_logup_label
fn emit_local_challenges(
    b: &mut LfmBuilder,
    plan: &WhirBlockPlan,
    g: usize,
    local: &PlanLocal,
    roots: &[Cell],
    answers: &[Ext],
    r2_entry: Option<&super::route2_open::OpeningCells>,
    r2_digests: Option<&R2LocalDigests>,
    label: super::route2_open::CommitLabel,
) -> Result<LocalChallenges, String> {
    let _cs = super::builder::census_hook::Scope::new("emit_local_challenges");
    let config = &plan.frame.config;
    let layout = &plan.frame.stack_layouts[g];
    // Review R-ROUTE2-DESC-LEAF H1: a bounded local group's entry at the descriptor's (h, t)
    // cells (the same sponge, continued below).
    let (point, mut own) = match r2_entry {
        Some(o) => emit_r2_commit_ood_entry(b, label, o, roots, config, plan.digest_words())?,
        None => emit_commit_ood_transcript_labelled(b, label, layout, config, roots),
    };
    if local_fault!(NoLocalRoots) {
        let prefix =
            stark::multilinear_block::commit_ood_prefix(plan.commit_label(g), layout, config);
        own = WhirTranscript::for_builder(b);
        own.absorb_const_bytes(&prefix);
        let _ = own.sample_ext(b);
    }
    let start = plan.group_start(g);
    let digests = &local.digests[start..start + plan.groups[g].len()];
    let early = local_fault!(LocalDrawsFirst).then(|| (own.sample_ext(b), own.sample_ext(b)));
    // Route 2, the front at data shape (H1-CLOSING M1): a bounded local group's `answers` are its
    // t_cap answer SLOTS and its `t` is the descriptor's cell, so `answers[..t] ‖ label ‖ digests`
    // is ONE bounded tail of the segment, muxed over the envelope's `t` by `t`'s one-hot (the
    // entry's cells). Elsewhere the native absorb of the `t` answers (the slots' live prefix).
    #[allow(
        clippy::nonminimal_bool,
        reason = "fault macros fold to constants; one clause per fault"
    )]
    let r2_tail = r2_entry.filter(|_| {
        plan.r2_front()
            && !local_fault!(NoLocalAnswers)
            && !local_fault!(NoLocalDigests)
            && early.is_none()
    });
    // D12.2 (FRONT M1): the digest suffix at data shape; the differential's twin (its draws
    // asserted equal to the native ones below).
    let mut data_twin: Option<WhirTranscript> = None;
    if let Some(o) = r2_tail {
        let label = stark::multilinear_block::local_logup_label(config);
        let data = |b: &mut LfmBuilder, t: &mut WhirTranscript, d: &R2LocalDigests| {
            super::route2_digests::emit_local_digest_tail(
                b,
                t,
                answers,
                &o.t_onehot,
                label,
                &d.by_pos,
                &d.walk,
                &d.live,
            )
        };
        match r2_digests {
            Some(d) if d.hinted => data(b, &mut own, d)?,
            _ => {
                if let Some(d) = r2_digests {
                    let mut twin = own.clone();
                    data(b, &mut twin, d)?;
                    data_twin = Some(twin);
                }
                let mut suffix: Vec<u8> = label.to_vec();
                for digest in digests {
                    suffix.extend_from_slice(digest);
                }
                emit_r2_local_tail(b, &mut own, answers, &suffix, &o.t_onehot)?;
            }
        }
    } else {
        let t = layout.num_polys();
        let answers = &answers[..t.min(answers.len())];
        let label = stark::multilinear_block::local_logup_label(config);
        #[allow(
            clippy::nonminimal_bool,
            clippy::eq_op,
            reason = "fault macros fold to constants; one clause per fault"
        )]
        let mutant = local_fault!(NoLocalAnswers) || local_fault!(NoLocalDigests);
        if mutant {
            // A test's mutant keeps the pre-port form.
            if !local_fault!(NoLocalAnswers) {
                for answer in answers {
                    own.absorb_ext(b, *answer);
                }
            }
            if !local_fault!(NoLocalDigests) {
                own.absorb_const_bytes(label);
                for digest in digests {
                    own.absorb_const_bytes(digest);
                }
            }
        } else {
            // The value-blind body's ([`kc_body::block::emit_local_absorbs`]).
            kc_body::block::emit_local_absorbs(b, &mut own, answers, label, digests);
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
    if let Some(mut twin) = data_twin {
        let (zd, ad) = (twin.sample_ext(b), twin.sample_ext(b));
        // TEST FAULT (D12.2; must not exist in any PR): `local-digest-height-noassert` drops the
        // differential's equality (its twin `local-digest-height` must fail here).
        #[cfg(feature = "r2-fault")]
        let check =
            super::route2_open::r2_fault_word().as_deref() != Some("local-digest-height-noassert");
        #[cfg(not(feature = "r2-fault"))]
        let check = true;
        if check {
            b.assert_eq_ext(zd, z);
            b.assert_eq_ext(ad, alpha);
        }
    }
    Ok(LocalChallenges {
        point,
        own,
        z,
        alpha,
    })
}

/// Review R-ROUTE2-DESC-LEAF H1: group `g`'s descriptor opening cells when its opening is the
/// bounded chain's (`-chain`, a variable-shape group: F, P, the last K), else `None`. Emission
/// checks (each can fail): the host-rebuilt descriptor's opening record for `g` is the frame's
/// layout `(n_stack, num_polys)`; the group commits ONE round-0 tree (every `t` of the envelope
/// under `Round0Trees::One`, so the front's root offsets are tuple constants); the front's
/// answer offset is the sum of the rebuilt record's `t` (pinned groups at their pin) over the
/// groups before `g`. The answer slice's offset and the main transcript's absorb of those
/// answers stay Rust-shaped: the front at data shape owns them.
fn r2_chain_opening(
    plan: &WhirBlockPlan,
    front: &LeafFront,
    g: usize,
) -> Result<Option<super::route2_open::OpeningCells>, String> {
    let (Some(r), Some(desc)) = (
        plan.route2_leaf.as_ref().filter(|r| r.chain),
        front.r2_desc.as_ref(),
    ) else {
        return Ok(None);
    };
    let frame = &plan.frame;
    // The ONE variable-group predicate (the leaf's and the packer's).
    if !r2_variable_group(plan, g) {
        return Ok(None);
    }
    let classes = crate::block_whir::slot_plan::frame_classes(frame);
    let last_k = crate::block_whir::slot_plan::last_k_of(&classes);
    let o = desc
        .v3
        .openings
        .iter()
        .find(|o| o.group == g)
        .ok_or_else(|| format!("group {g}: no opening cells in the descriptor"))?;
    let layout = &frame.stack_layouts[g];
    let rebuilt = r.rebuilt_openings()?;
    if rebuilt.get(g).copied().flatten() != Some((layout.n_stack(), layout.num_polys())) {
        return Err(format!(
            "group {g}: the rebuilt descriptor's opening {:?} is not the layout's ({}, {})",
            rebuilt.get(g),
            layout.n_stack(),
            layout.num_polys()
        ));
    }
    if plan.trees(layout).len() != 1 {
        return Err(format!(
            "group {g}: a bounded group commits {} round-0 trees, not one",
            plan.trees(layout).len()
        ));
    }
    // The front at data shape: a group's answers sit at its class's t_cap slots, so its offset
    // is a tuple constant, the sum of the envelopes' widest t before it (no Rust count).
    let mut answers_before = 0usize;
    for (k, c) in classes.iter().enumerate().take(g) {
        let c = c.ok_or_else(|| format!("group {k}: no class"))?;
        let (_, ts) = super::route2_open::opening_envelope(c, Some(k) == last_k)
            .ok_or_else(|| format!("group {k}: no opening envelope"))?;
        answers_before += *ts.end();
    }
    if answers_before != plan.answer_start(g) {
        return Err(format!(
            "group {g}: the front's answer offset {} is not the envelopes' {answers_before}",
            plan.answer_start(g)
        ));
    }
    Ok(Some(o.clone()))
}

/// Review R-ROUTE2-DESC-LEAF H1: [`super::route2_open::emit_commit_ood_entry`] for a bounded
/// group: its label, the descriptor's `h` / `t` cells and `h`'s one-hot, the frame's blowup and
/// fold word, its ONE round-0 root (the front's cells).
fn emit_r2_commit_ood_entry(
    b: &mut LfmBuilder,
    label: super::route2_open::CommitLabel,
    o: &super::route2_open::OpeningCells,
    roots: &[Cell],
    config: &multilinear::whir_chain::ChainConfig,
    dw: usize,
) -> Result<(Vec<Ext>, WhirTranscript), String> {
    if roots.len() != dw {
        return Err(format!(
            "group {}: a bounded group's entry absorbs one root, not {} words",
            o.group,
            roots.len()
        ));
    }
    Ok(super::route2_open::emit_commit_ood_entry(
        b,
        label,
        o.h,
        &o.h_onehot,
        o.t,
        config.log_blowup,
        config.fold_word(),
        super::edsl::WrapDigest::from_cells(roots),
    ))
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
    let label = super::route2_open::CommitLabel::Const(plan.commit_label(g) as u64);
    let drawn = emit_local_challenges(&mut b, plan, g, local, roots, answers, None, None, label)?;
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
    /// Route 2, D12.1 (the route-2 leaf only): the native local argue's tap for the data-shape
    /// local stream's differential: the local transcript right after `z, α` (before the
    /// ladders), the hinted local wires and each local member's native claim (local member
    /// order).
    r2_tap: Option<(
        WhirTranscript,
        super::whir_batch::LocalStore,
        Vec<(Vec<Ext>, Ext, Ext)>,
    )>,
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
/// [`LOCAL_LOGUP_LABEL`]: stark::multilinear_block::local_logup_label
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
    r2_entry: Option<&super::route2_open::OpeningCells>,
    r2_digests: Option<&R2LocalDigests>,
    label: super::route2_open::CommitLabel,
) -> Result<LocalLeaf, String> {
    // The value-blind body's ([`kc_body::block::emit_local_argue`]): a constant label, no route-2
    // entry or digests, a local tree, BLAKE3; a test's mutant keeps the pre-port form.
    if let super::route2_open::CommitLabel::Const(c) = label
        && !cfg!(any(feature = "blake2b-256", feature = "blake2b-320"))
        && r2_entry.is_none()
        && r2_digests.is_none()
        && plan.route2_leaf.is_none()
        && classes.local.plan.trees() > 0
        && !local_fault_any()
        && !kc_legacy()
    {
        let config = &plan.frame.config;
        let layout = &plan.frame.stack_layouts[g];
        let ladder = planning.ladder();
        let local_plan = kc_body::block::LocalPlan {
            n_stack: layout.n_stack(),
            log_size: layout.n_stack() + config.log_blowup,
            answers: layout.num_polys(),
            trees: classes.local.plan.trees(),
            hints: super::whir_batch::ladder_words(&classes.local.plan, ladder),
            ladders: super::whir_batch::ladder_plan(
                &classes.local.plan,
                ladder,
                plan.ladder_cap(g),
            ),
            members: classes.local.members.clone(),
            tables: plan.groups[g].len(),
        };
        let prefix = stark::multilinear_block::commit_ood_prefix(
            super::builder::census_hook::absorbed_label(c) as usize,
            layout,
            config,
        );
        let start = plan.group_start(g);
        let digests = &local.digests[start..start + plan.groups[g].len()];
        let mut own = WhirTranscript::for_builder(b);
        let mut cur = super::kc_adapter::ArenaAt::new(arena, *at);
        let leaf = kc_body::block::emit_local_argue(
            b,
            &mut own,
            &mut cur,
            &local_plan,
            &prefix,
            stark::multilinear_block::local_logup_label(config),
            digests,
            roots,
            answers,
        );
        *at = cur.at;
        return Ok(LocalLeaf {
            point: leaf.point,
            state: leaf.state,
            z: leaf.z,
            alpha: leaf.alpha,
            claims: leaf.claims,
            classes,
            r2_tap: None,
        });
    }
    let _cs = super::builder::census_hook::Scope::new("emit_local_argue");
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
    } = emit_local_challenges(
        b, plan, g, local, roots, answers, r2_entry, r2_digests, label,
    )?;
    let store =
        super::whir_batch::hint_local_shaped(b, arena, at, &classes.local.plan, planning.ladder());
    let own_before = plan.route2_leaf.as_ref().map(|_| own.clone());
    let (member_claims, _) = super::whir_batch::emit_ladders(
        b,
        &mut own,
        &store.bus_outputs,
        &store.gkr,
        &classes.local.plan,
        planning.ladder(),
        plan.ladder_cap(g),
    );
    // The local balance, over every local tree's output (a cut table's chunks
    // each), as the host sums them, in an accumulator of its own (never the
    // leaf's published share). Each share is `p · (1/q)` ([`emit_share`]).
    if store.bus_outputs.is_empty() {
        return Err(format!("group {g} argues local lookups with no local tree"));
    }
    if local_fault!(NoLocalBalance) {
        // A test's mutant keeps the pre-port sum, unasserted.
        let mut sum: Option<Ext> = None;
        for (p, q) in &store.bus_outputs {
            let _s = super::builder::census_hook::Scope::new("local_share");
            let share = emit_share(b, *p, *q);
            sum = Some(match sum {
                None => share,
                Some(running) => b.eadd(running, share),
            });
        }
    } else {
        // The value-blind body's ([`kc_body::block::emit_local_balance`]).
        kc_body::block::emit_local_balance(b, &store.bus_outputs);
    }
    // The local argue's binding state, which the group's fork absorbs whole
    // (`own.binding_state()` on the host: 40 bytes under `blake2b-320`).
    let state = own.state_digest_wide(b);
    let r2_tap = own_before.map(|t| (t, store, member_claims.clone()));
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
        r2_tap,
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
}

impl LeafChecks {
    pub const ALL: Self = Self {
        prepared: true,
        target: true,
        #[cfg(test)]
        opening: true,
    };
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
    Ok(finish(b)?
        .with_greedy_lean_tail(plan.greedy_lean_tail)
        .with_lean_tail(super::levels::level_lean_tail(1)))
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
    Ok(finish(b)?
        .with_greedy_lean_tail(plan.greedy_lean_tail)
        .with_lean_tail(super::levels::level_lean_tail(1)))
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
    let fresh = b.fresh_addrs();
    for instr in instrs {
        let (c, n) = super::compiler::chip_rows_of(instr);
        count.rows[c] += n;
        match instr {
            // A fresh constant is not interned: no later part reuses it.
            super::instr::Instr::Const { out, .. } if fresh.binary_search(&out.0).is_ok() => {}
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
    /// Route 2, item 3: descriptor v4's cells (the leaf modes), hinted once after the front's
    /// words and bound by its digest; every routed group's routing cells and every variable
    /// group's opening cells are read from here.
    r2_desc: Option<super::route2_routing::DescriptorV4Cells>,
    /// D13: descriptor v5's OUTPUT byte cells and ID limb cells (hashed under the bound digest),
    /// what a `-chain` tail publishes and its COMMIT target reads (piece 5).
    r2_out: Option<(
        Vec<crate::lfm::builder::Felt>,
        [crate::lfm::builder::Felt; super::route2_front::ID_LIMBS],
    )>,
    /// D13 piece 5: in route 2's fixed mode, the descriptor v5 digest's cells, which the tail
    /// publishes after the output halves (the one bind site emits no constant bind there).
    r2_digest: Option<super::edsl::WrapDigest>,
    /// D10 (CPU): every CPU slot's `ts_base` cell, by B1 record (from the descriptor's cells).
    r2_ts: Option<Vec<Option<crate::lfm::builder::Felt>>>,
    /// D10 (PAGE_*): every page slot's base halves `(base_lo, base_hi)`, by B1 record, from its
    /// aux cell ([`super::route2_phase_c::emit_page_base_halves`]).
    r2_page: Option<Vec<Option<(crate::lfm::builder::Felt, crate::lfm::builder::Felt)>>>,
    /// Route 2: descriptor v5's LABEL cells, one a group (statement order), which every group's
    /// commit-time prefix absorbs ([`group_commit_label`]).
    r2_labels: Option<Vec<crate::lfm::builder::Felt>>,
    /// Lane 134: a ceiling leaf's PRESENCE cells, one a group (descriptor-bound).
    r2_presence: Option<Vec<crate::lfm::builder::Felt>>,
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
    mut marks: Option<&mut LeafMarks>,
) -> Result<(), String> {
    let mut at = 0u32;
    let front = emit_leaf_front(b, plan, &mut at)?;
    if let Some(m) = marks.as_deref_mut() {
        m.front = b.instrs().len();
        m.arena_ends.push(at);
    }
    super::verify_stamps::mark_part_end(b.emitted());
    let mut outputs: Vec<(Ext, Ext)> = Vec::new();
    let stamping = marks.is_some();
    for &g in groups {
        let t_g = std::time::Instant::now();
        let p0 = r2t_probe();
        let i0 = b.instrs().len();
        outputs.extend(emit_leaf_group(b, plan, &front, g, checks, &mut at)?);
        if stamping {
            let p1 = r2t_probe();
            eprintln!(
                "R2T WALK g={g} class={} secs={:.4} instrs={} in(typed,local,env)=[{:.4}, {:.4}, {:.4}]",
                crate::block_whir::slot_plan::frame_classes(&plan.frame)
                    .get(g)
                    .copied()
                    .flatten()
                    .unwrap_or('?'),
                t_g.elapsed().as_secs_f64(),
                b.instrs().len() - i0,
                p1[0] - p0[0],
                p1[1] - p0[1],
                p1[2] - p0[2]
            );
        }
        if let Some(m) = marks.as_deref_mut() {
            m.arena_ends.push(at);
        }
        super::verify_stamps::mark_part_end(b.emitted());
    }
    emit_leaf_tail(
        b, plan, &front, &outputs, carrier, closed, checks, at, marks,
    );
    Ok(())
}

/// Route 2, the front at data shape: the main transcript's absorb of the commit-time answers.
/// The live slots (`None` always, `Some(a)` the boolean `[t > p]`) are compacted in slot order
/// ([`super::route2_routing::emit_compact_exts`]) and absorbed as ONE bounded tail of `Σ live`
/// values, the segment's last piece before the draws: the native bytes (the live answers, group
/// by group, nothing between) in the native order. The tail's length is hashed into the sponge
/// (the bounded segment's length binding), so another count is another state.
pub(crate) fn emit_front_answer_tail(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    answers: &[Ext],
    live: &[Option<super::builder::Felt>],
) {
    assert_eq!(live.len(), answers.len(), "a live bit an answer slot");
    let items: Vec<(Ext, Option<super::builder::Felt>)> =
        answers.iter().copied().zip(live.iter().copied()).collect();
    let (packed, count) = super::route2_routing::emit_compact_exts(b, &items);
    let fixed = live.iter().filter(|l| l.is_none()).count();
    let reachable: Vec<usize> = (fixed..=live.len()).collect();
    transcript.absorb_exts_bounded(b, &packed, count, &reachable);
}

/// Route 2, the front at data shape: each answer slot's live bit, `None` for a slot live in every
/// statement of the tuple (a group whose `t` is a class constant, and slots below its envelope's
/// least `t`), else `[t > p]` from the group's descriptor opening cells (`t`'s one-hot: the SAME
/// cells the chain setup, the closing, the commit-OOD entry and the answer share read). Emission
/// check (each can fail): a group with no variable `t` holds exactly its `t_cap` answers.
fn r2_front_live(
    b: &mut LfmBuilder,
    plan: &WhirBlockPlan,
    desc: &super::route2_routing::DescriptorV4Cells,
) -> Result<Vec<Option<super::builder::Felt>>, String> {
    let frame = &plan.frame;
    let classes = crate::block_whir::slot_plan::frame_classes(frame);
    let last_k = crate::block_whir::slot_plan::last_k_of(&classes);
    #[cfg(feature = "r2-fault")]
    let constant = super::route2_open::r2_fault_t_front_constant();
    #[cfg(not(feature = "r2-fault"))]
    let constant = false;
    let mut live = Vec::new();
    for (g, layout) in frame.stack_layouts.iter().enumerate() {
        let slots = plan.answer_slots(g);
        let c = classes[g].ok_or_else(|| format!("group {g}: no class"))?;
        let (_, ts) = super::route2_open::opening_envelope(c, Some(g) == last_k)
            .ok_or_else(|| format!("group {g} (class {c}): no opening envelope"))?;
        if ts.start() == ts.end() {
            if layout.num_polys() != slots {
                return Err(format!(
                    "group {g} (class {c}): {} commit-time answers, its class's t is {slots}",
                    layout.num_polys()
                ));
            }
            live.extend(std::iter::repeat_n(None, slots));
            continue;
        }
        let o = desc
            .v3
            .openings
            .iter()
            .find(|o| o.group == g)
            .ok_or_else(|| format!("group {g}: no opening cells in the descriptor"))?;
        for p in 0..slots {
            if p < *ts.start() {
                live.push(None);
                continue;
            }
            // TEST FAULT (feature `r2-fault`): `desc-open-t-nofront` reads the layout's `t`.
            if constant {
                use crate::tables::types::FE;
                live.push(Some(
                    b.felt_const(FE::from(u64::from(layout.num_polys() > p))),
                ));
                continue;
            }
            let mut bit = None;
            for &(v, cell) in &o.t_onehot {
                if v > p {
                    bit = Some(match bit {
                        None => cell,
                        Some(acc) => b.add(acc, cell),
                    });
                }
            }
            live.push(Some(bit.ok_or_else(|| {
                format!("group {g}: slot {p} past every t of the envelope")
            })?));
        }
    }
    Ok(live)
}

/// Lane 134: a ceiling front's answer live bits: a maskable group's slot is live only when the
/// group is present (`p_g`, or `p_g · [t > p]` for a variable slot); the page group and the
/// true-last K keep their bits.
fn r2_ceiling_live(
    b: &mut LfmBuilder,
    plan: &WhirBlockPlan,
    classes: &str,
    presence: &[super::builder::Felt],
    live: Vec<Option<super::builder::Felt>>,
) -> Result<Vec<Option<super::builder::Felt>>, String> {
    let slots: Vec<usize> = (0..plan.frame.stack_layouts.len())
        .map(|g| plan.answer_slots(g))
        .collect();
    r2_ceiling_live_slots(b, &slots, classes, presence, live)
}

/// [`r2_ceiling_live`] over each group's answer slot count `slots[g]`.
pub(crate) fn r2_ceiling_live_slots(
    b: &mut LfmBuilder,
    slots: &[usize],
    classes: &str,
    presence: &[super::builder::Felt],
    live: Vec<Option<super::builder::Felt>>,
) -> Result<Vec<Option<super::builder::Felt>>, String> {
    let maskable = super::route2_front::maskable_groups(classes);
    let mut out = Vec::with_capacity(live.len());
    let mut it = live.into_iter();
    for (g, &n) in slots.iter().enumerate() {
        for _ in 0..n {
            let bit = it
                .next()
                .ok_or("route 2 ceiling: fewer live bits than answer slots")?;
            out.push(match (maskable[g], bit) {
                (false, bit) => bit,
                (true, None) => Some(presence[g]),
                (true, Some(l)) => Some(b.mul(l, presence[g])),
            });
        }
    }
    if it.next().is_some() {
        return Err("route 2 ceiling: more live bits than answer slots".into());
    }
    Ok(out)
}

/// Lane 134: a ceiling fork's native index of position `g`, its rank among the present positions
/// (`Σ_{q<g} p_q`, from `zero`).
pub(crate) fn ceiling_fork_rank(
    b: &mut LfmBuilder,
    presence: &[super::builder::Felt],
    g: usize,
    zero: super::builder::Felt,
) -> super::builder::Felt {
    let mut n = zero;
    for &p in &presence[..g] {
        n = b.add(n, p);
    }
    n
}

/// A leaf's front ([`emit_front`]) on the leaf's arena, its hints from `at`.
fn emit_leaf_front(
    b: &mut LfmBuilder,
    plan: &WhirBlockPlan,
    at: &mut u32,
) -> Result<LeafFront, String> {
    let _cs = super::builder::census_hook::Scope::new("emit_leaf_front");
    if b.uniform_literals() {
        b.intern_release(&super::l1_release::release_words());
        // The prepared roots are the guest ELF's (one per release): release constants too.
        let prepared: Vec<LfmWord> = plan
            .prepared
            .iter()
            .flat_map(|p| {
                p.roots.iter().flat_map(|root| {
                    super::proof_arena::commitment_words_for(&root[..], plan.wrap_hash())
                })
            })
            .collect();
        b.intern_release(&prepared);
        // Design B host (test only): where the release constants end, as a zero-length scope.
        super::builder::census_hook::mark("release_end", true);
        super::builder::census_hook::mark("release_end", false);
        // Rule 2: past here every constant is a release constant or a literal slot.
        b.close_pool();
    }
    let first_page = first_page_index(&plan.frame.airs).map_err(|e| format!("{e:?}"))?;
    let arena = b.declare_arena(0);
    // Route 2, the front at data shape (`-chain` leaves): the descriptor's cells right after the
    // front's hints (the arena order unchanged: roots, answers, descriptor), so the main
    // transcript's absorb of the answers reads each variable group's `t` from them.
    // D13 piece 4: the main sponge starts from descriptor v5's FRONT cells (the transcript's state
    // after the statement, hashed into the bound digest); no byte of the statement is emitted. The
    // differential (`-chain` without `-replace`) also runs today's constant-statement front and
    // asserts `z, α, β` and the state equal.
    let (front, r2_desc, r2_out, r2_digest, r2_labels, r2_presence) = match &plan.route2_leaf {
        Some(l) if plan.r2_front() => {
            let (carried, answers) = hint_front(b, plan, arena, at);
            let desc = l.emit_descriptor(b, arena, at)?;
            let live = r2_front_live(b, plan, &desc.v4)?;
            #[cfg(feature = "r2-fault")]
            let seed = match super::route2_open::r2_fault_front_shadow() {
                Some(_) => {
                    // TEST FAULT (`front-shadow-seed`): the sponge reads a second hinted seed
                    // (after the descriptor), not the hashed cells.
                    let mut hint = || {
                        *at += 1;
                        b.hint_felt(arena, *at - 1)
                    };
                    let cv = core::array::from_fn(|_| hint());
                    let pending = core::array::from_fn(|_| hint());
                    let cursor = hint();
                    eprintln!("R2FAULT front-shadow-seed: the sponge reads a second hinted seed");
                    super::route2_sponge::SeedCells {
                        cv,
                        pending,
                        cursor,
                    }
                }
                None => desc.front,
            };
            #[cfg(not(feature = "r2-fault"))]
            let seed = desc.front;
            // Lane 134: a ceiling front's answer slots are live only in a present group.
            let live = match &desc.presence {
                Some(presence) => r2_ceiling_live(b, plan, &l.classes, presence, live)?,
                None => live,
            };
            let front = front_transcript(
                b,
                plan,
                carried.clone(),
                answers.clone(),
                Some(&live),
                Some(seed),
                desc.presence.as_deref(),
            );
            if !l.replace {
                let native = front_transcript(b, plan, carried, answers, Some(&live), None, None);
                b.assert_eq_ext(front.z, native.z);
                b.assert_eq_ext(front.alpha, native.alpha);
                b.assert_eq_ext(front.beta, native.beta);
                for (x, y) in front.state.iter().zip(native.state.iter()) {
                    let lanes = b.unpack(*y);
                    super::edsl::assert_word_eq_lanes(b, *x, &lanes);
                }
            }
            let digest = plan.r2_fixed().then_some(desc.v4.v3.v2.digest);
            (
                front,
                Some(desc.v4),
                Some((desc.output, desc.legacy_id)),
                digest,
                Some(desc.labels),
                desc.presence,
            )
        }
        Some(l) => {
            let front = emit_front(b, plan, arena, at);
            let desc = l.emit_descriptor(b, arena, at)?;
            if desc.presence.is_some() {
                return Err("route 2: a ceiling leaf is the seeded fixed one".into());
            }
            (
                front,
                Some(desc.v4),
                Some((desc.output, desc.legacy_id)),
                None,
                Some(desc.labels),
                None,
            )
        }
        None => (emit_front(b, plan, arena, at), None, None, None, None, None),
    };
    let r2_ts = match (&plan.route2_leaf, &r2_desc) {
        (Some(l), Some(d)) => Some(super::route2_phase_c::emit_cpu_ts_bases(
            b,
            &l.classes,
            &d.v3.v2.slots,
        )?),
        _ => None,
    };
    let r2_page = match (&plan.route2_leaf, &r2_desc) {
        (Some(l), Some(d)) => {
            let kinds = super::route2_descriptor::slots_of(&l.classes)?;
            let slots = &d.v3.v2.slots;
            if kinds.len() != slots.len() {
                return Err("route 2 D10: page cells: slot count".into());
            }
            Some(
                kinds
                    .iter()
                    .zip(slots)
                    .map(|(k, c)| {
                        crate::block_whir::slot_plan::RECORD_KINDS[k.1 as usize]
                            .starts_with("PAGE_")
                            .then(|| super::route2_phase_c::emit_page_base_halves(b, c.aux))
                    })
                    .collect(),
            )
        }
        _ => None,
    };
    Ok(LeafFront {
        front,
        arena,
        first_page,
        r2_desc,
        r2_out,
        r2_digest,
        r2_ts,
        r2_page,
        r2_labels,
        r2_presence,
    })
}

/// Route 2, item 1 (b): a local group's per-table class cells for phase C at data shape: each
/// table's global member (its position in the global class, the routed stream's member order) and
/// global interactions, its local claim and local interactions, and the local class's `z` and `α`
/// powers (as the native classed walk draws them).
struct R2LocalParts<'a> {
    global_of: Vec<Option<usize>>,
    global_bus: Vec<Option<&'a [super::route2_phase_c::BusShape]>>,
    local: Vec<
        Option<(
            &'a (Vec<Ext>, Ext, Ext),
            &'a [super::route2_phase_c::BusShape],
        )>,
    >,
    z: Ext,
    alpha_powers: Vec<Ext>,
    /// D12.3b part 2: the group's `any_local` cell in the replacing mode (the stride mux).
    any: Option<crate::lfm::builder::Felt>,
    /// D12.4: the replacing mode's local pairs by list position (`None`: the per-table form).
    by_pos: Option<Vec<Option<super::route2_phase_c::LocalPos>>>,
}

impl R2LocalParts<'_> {
    fn view(&self) -> super::route2_phase_c::LocalPhaseC<'_> {
        super::route2_phase_c::LocalPhaseC {
            global_of: &self.global_of,
            global_bus: &self.global_bus,
            local: &self.local,
            z: self.z,
            alpha_powers: &self.alpha_powers,
            any: self.any,
            by_pos: self.by_pos.as_deref(),
        }
    }
}

/// ★ D12.4 (review R-ROUTE2-LOCALARGUE M1; the replacing mode): phase C's local form for EVERY
/// group that runs the data-shape local argue (a group with a local table and one without alike):
/// no per-table map. The global pairs' buses come by list position from the slot bodies' global
/// class; the local pairs by position from the stream's units (`by_pos`); `(z, α)` are the local
/// argue's (the same `emit_local_challenges` in both cases).
fn r2_stream_parts(
    b: &mut LfmBuilder,
    z: Ext,
    alpha: Ext,
    slot_powers: usize,
    any: crate::lfm::builder::Felt,
    by_pos: Vec<Option<super::route2_phase_c::LocalPos>>,
) -> R2LocalParts<'static> {
    R2LocalParts {
        global_of: Vec::new(),
        global_bus: Vec::new(),
        local: Vec::new(),
        z,
        alpha_powers: super::whir_poly::emit_challenge_powers(b, alpha, slot_powers.max(1)),
        any: Some(any),
        by_pos: Some(by_pos),
    }
}

/// D12.3b part 2: the `any_local` cell phase C's stride reads ([`super::route2_phase_c::
/// emit_group_stride`]): the speculative local argue's (`lu.any`, LOCAL_BYTES' presence).
/// TEST FAULT (feature `r2-fault`; must not exist in any PR): `phasec-stride-five` /
/// `phasec-stride-three` replace it by one / zero in every group (stride five on a group with no
/// local table, three on a local one: each must be refused where it changes the stride); the
/// `-noop` twins apply it only where it equals the honest value (must prove).
fn r2_stride_any(
    b: &mut LfmBuilder,
    plan: &WhirBlockPlan,
    g: usize,
    any: crate::lfm::builder::Felt,
) -> crate::lfm::builder::Felt {
    #[cfg(feature = "r2-fault")]
    {
        let host = plan.local_classes(g).is_some();
        let forced = match super::route2_open::r2_fault_word().as_deref() {
            Some("phasec-stride-five") => Some(true),
            Some("phasec-stride-five-noop") if host => Some(true),
            Some("phasec-stride-three") => Some(false),
            Some("phasec-stride-three-noop") if !host => Some(false),
            _ => None,
        };
        if let Some(one) = forced {
            eprintln!(
                "R2FAULT phasec-stride: group {g} stride {} (any_local {})",
                if one { 5 } else { 3 },
                u8::from(host)
            );
            return b.felt_const(FE::from(u64::from(one)));
        }
    }
    #[cfg(not(feature = "r2-fault"))]
    let _ = (b, plan, g);
    any
}

fn r2_local_parts<'a>(
    b: &mut LfmBuilder,
    local: &'a LocalLeaf,
    n: usize,
    cpu: Option<&'a R2CpuD10>,
    slot_powers: usize,
    any: Option<crate::lfm::builder::Felt>,
) -> Result<R2LocalParts<'a>, String> {
    if local.claims.len() != n {
        return Err(format!(
            "route 2: a local group's {} local claim slots for {n} tables",
            local.claims.len()
        ));
    }
    let classes: &'a GroupClasses = &local.classes;
    let alpha_powers = super::whir_poly::emit_challenge_powers(
        b,
        local.alpha,
        classes
            .local
            .buses
            .iter()
            .map(|bus| super::whir_bus::alpha_powers_read(bus))
            .max()
            .unwrap_or(1)
            // Review R-ROUTE2-SLOTS M1: over every slot body's local class too (an absent body
            // may read more powers than any present local table).
            .max(slot_powers),
    );
    let global_of: Vec<Option<usize>> = (0..n).map(|t| classes.global.member(t)).collect();
    // D10 (LOCALC M2): a CPU member's global pair reads the canonical body's global-class bus
    // (its `ts_base` enters as the extras), never the instance's.
    let canon = |t: usize| {
        cpu.and_then(|c| c.global_bus.get(t))
            .and_then(Option::as_ref)
    };
    let mut global_bus = Vec::with_capacity(n);
    for (t, k) in global_of.iter().enumerate() {
        global_bus.push(match (k, canon(t)) {
            (Some(k), Some(bus)) => {
                if bus.len() != classes.global.buses[*k].len() {
                    return Err(format!(
                        "route 2 D10: table {t}: {} canonical global interactions, {} the instance's",
                        bus.len(),
                        classes.global.buses[*k].len()
                    ));
                }
                Some(&bus[..])
            }
            (Some(k), None) => Some(&classes.global.buses[*k][..]),
            (None, Some(_)) => {
                return Err(format!("route 2 D10: CPU table {t} off the global class"));
            }
            (None, None) => None,
        });
    }
    let mut locals = Vec::with_capacity(n);
    for (t, c) in local.claims.iter().enumerate() {
        locals.push(match c {
            None => None,
            Some(c) => {
                let k = classes
                    .local
                    .member(t)
                    .ok_or_else(|| format!("route 2: table {t} has a local claim off the class"))?;
                Some((c, &classes.local.buses[k][..]))
            }
        });
    }
    Ok(R2LocalParts {
        global_of,
        global_bus,
        local: locals,
        z: local.z,
        alpha_powers,
        any,
        by_pos: None,
    })
}

/// Route 2, item 1 (a): a routed group's typed-body parts: each member's kind compiled at the
/// kind's capacity ([`super::route2_phase_c::kind_capacity`]; a member above it is a named
/// refusal), its floor ([`super::route2_phase_c::kind_lo`]) and its position among the group's
/// members in B1 record order (kind-major, `SlotSchedule::member_slots`).
/// Item 3 (b): group `g`'s descriptor v4 cells as phase C and the opening share read them (ONE
/// copy): its B1 slots and their kinds, each table's slot among them and each table's member
/// record (ordinal and pieces). `None` without the descriptor.
struct R2GroupCells {
    slots: Vec<super::route2_descriptor::SlotCells>,
    kinds: Vec<&'static str>,
    table_slot: Vec<usize>,
    ord0: Vec<crate::lfm::builder::Felt>,
    /// Piece A.2a: every slot of the class range's member-record first ordinal (absent ones
    /// included).
    ord0_all: Vec<crate::lfm::builder::Felt>,
    pieces: Vec<Vec<[crate::lfm::builder::Felt; 3]>>,
    /// SHARES H2 (lane r2e2e-25): every slot of the class range's member-record pieces (an absent
    /// slot's are zeros: `member_record`), for the opening's per-slot members.
    pieces_all: Vec<Vec<[crate::lfm::builder::Felt; 3]>>,
}

impl R2GroupCells {
    fn of(
        plan: &WhirBlockPlan,
        front: &LeafFront,
        g: usize,
        n: usize,
    ) -> Result<Option<Self>, String> {
        let (Some(desc), Some(leaf)) = (&front.r2_desc, &plan.route2_leaf) else {
            return Ok(None);
        };
        let range = super::route2_routing::group_slots(&leaf.classes, g)?;
        let kinds: Vec<&'static str> = super::route2_descriptor::slots_of(&leaf.classes)?
            [range.clone()]
        .iter()
        .map(|&(_, k)| crate::block_whir::slot_plan::RECORD_KINDS[k as usize])
        .collect();
        let records = leaf
            .member_slots
            .get(g)
            .ok_or("route 2: a group's member slots")?;
        // Emission-time counts: one record a table, each inside the group's slots.
        if records.len() != n || records.iter().any(|r| !range.contains(r)) {
            return Err(format!(
                "route 2: group {g}: member slots {records:?} for {n} tables in {range:?}"
            ));
        }
        if desc.v3.v2.slots.len() < range.end || desc.members.len() < range.end {
            return Err(format!(
                "route 2: group {g}: the descriptor's slots end early"
            ));
        }
        Ok(Some(Self {
            slots: desc.v3.v2.slots[range.clone()].to_vec(),
            kinds,
            table_slot: records.iter().map(|&r| r - range.start).collect(),
            ord0: records.iter().map(|&r| desc.members[r].ord0).collect(),
            ord0_all: range.clone().map(|r| desc.members[r].ord0).collect(),
            pieces: records
                .iter()
                .map(|&r| desc.members[r].pieces.clone())
                .collect(),
            pieces_all: range
                .clone()
                .map(|r| desc.members[r].pieces.clone())
                .collect(),
        }))
    }

    fn view(&self) -> super::route2_phase_c::GroupCells<'_> {
        super::route2_phase_c::GroupCells {
            slots: &self.slots,
            kinds: &self.kinds,
            table_slot: &self.table_slot,
            ord0: &self.ord0,
            ord0_all: &self.ord0_all,
        }
    }

    /// Table `t`'s B1 slot cells.
    fn slot(&self, t: usize) -> &super::route2_descriptor::SlotCells {
        &self.slots[self.table_slot[t]]
    }
}

/// Item 3 (c): a carried group's member-rank words, slot order: slot `s` holds the rank of the
/// table it lays out (`slot[m] = s`). TEST FAULT (feature `r2-fault`, prototype only; must not
/// exist in any PR): `phasec-rank-swap[-noassert]` exchanges two same-kind tables' rank words
/// (the pairing moved as data, the transcript intact).
fn push_rank_words(
    g: usize,
    words: &mut Vec<LfmWord>,
    refs: &[&DynAir<'_>],
    tables: &[usize],
    slot: &[usize],
    slots: usize,
) -> Result<(), String> {
    let n = slot.len();
    if tables.len() != n || n > slots {
        return Err(format!(
            "route 2: {} tables for {n} member slots of {slots}",
            tables.len()
        ));
    }
    // Piece A.2a: one word a SLOT of the list; an absent slot's rank is zero.
    let mut rank = vec![usize::MAX; slots];
    for (m, &s) in slot.iter().enumerate() {
        if s >= slots || rank[s] != usize::MAX {
            return Err(format!(
                "route 2: rank slots {slot:?} are not distinct slots of {slots}"
            ));
        }
        rank[s] = m;
    }
    for r in &mut rank {
        if *r == usize::MAX {
            *r = 0;
        }
    }
    #[cfg(feature = "r2-fault")]
    if super::route2_open::r2_fault_target(g)
        && matches!(
            super::route2_open::r2_fault_word().as_deref(),
            Some(
                "phasec-rank-swap"
                    | "phasec-rank-swap-noassert"
                    | "phasec-rank-swap-norebuilt"
                    | "phasec-rank-swap-bare"
            )
        )
    {
        let kind = |m: usize| crate::block_whir::slot_plan::kind_of(refs[tables[m]].name());
        let pair = (0..n).find_map(|a| (a + 1..n).find(|&c| kind(a) == kind(c)).map(|c| (a, c)));
        match pair {
            Some((a, c)) => {
                eprintln!(
                    "R2FAULT phasec-rank-swap: tables {a} and {c} ({}) exchange rank words",
                    kind(a)
                );
                rank.swap(slot[a], slot[c]);
            }
            None => eprintln!("R2FAULT phasec-rank-swap: no same-kind pair (vacuous)"),
        }
    }
    // TEST FAULT (piece A.2a; must not exist in any PR): `slot-absent-rank[-noassert]` sets the
    // first ABSENT slot's rank word to 1. The pair shows the rank assert `rho_s (1 - present_s)
    // = 0` is reached and that an absent slot's rank has no other effect (review R-ROUTE2-SLOTS
    // L2); it does NOT show the absent term gated: that term is not multiplied by presence (only
    // its column reads are); it stays out of the rebuilt sum because only live steps count and a
    // live step must visit a present slot (the partition).
    #[cfg(feature = "r2-fault")]
    if super::route2_open::r2_fault_target(g)
        && super::route2_open::r2_fault_word()
            .as_deref()
            .is_some_and(|w| w.starts_with("slot-absent-rank"))
    {
        match (0..slots).find(|s| !slot.contains(s)) {
            Some(s) => {
                eprintln!("R2FAULT slot-absent-rank: absent slot {s} of {slots} gets rank 1");
                rank[s] = 1;
            }
            None => eprintln!("R2FAULT slot-absent-rank: no absent slot (vacuous)"),
        }
    }
    #[cfg(not(feature = "r2-fault"))]
    let _ = (g, refs, tables);
    words.extend(rank.iter().map(|&m| base_word(FE::from(m as u64))));
    Ok(())
}

/// Review R-ROUTE2-DESC-LEAF H2: a carried routed group's partition-walk words after its rank
/// words: step `i` visits table `i`'s slot (`slot[i]`: the tables are in member order, so the
/// walk is in ordinal order), then each step's liveness (every table of a block is present: all
/// ones; the tuple program's absent slots are its dead suffix). TEST FAULT (feature `r2-fault`,
/// prototype only; must not exist in any PR): `phasec-walk-swap` exchanges the first two walk
/// words (the partition must refuse).
fn push_walk_words(words: &mut Vec<LfmWord>, slot: &[usize], slots: usize) {
    // Piece A.2a: one step a SLOT of the list: the members' slots in member order (live), then
    // the absent slots in list order (dead steps).
    #[cfg_attr(not(feature = "r2-fault"), allow(unused_mut))]
    let mut walk: Vec<usize> = slot
        .iter()
        .copied()
        .chain((0..slots).filter(|s| !slot.contains(s)))
        .collect();
    #[cfg(feature = "r2-fault")]
    if super::route2_open::r2_fault_word().is_some_and(|w| w.starts_with("phasec-walk-swap"))
        && walk.len() >= 2
    {
        eprintln!("R2FAULT phasec-walk-swap: walk words 0 and 1 exchanged");
        walk.swap(0, 1);
    }
    words.extend(walk.iter().map(|&s| base_word(FE::from(s as u64))));
    words.extend((0..slots).map(|i| {
        base_word(if i < slot.len() {
            FE::one()
        } else {
            FE::zero()
        })
    }));
}

/// Route 2, pieces A.2a / A.2b (8t A): the TUPLE SLOT ITERATION's scope: group `g`'s typed phase
/// C lays out EVERY slot of its class range (absent ones at their kind's canonical body,
/// [`canonical_kind_airs`]) when the leaf has the kind AIRs and the group is an F, W or (routed:
/// the last) K group, with or without a local argue. Otherwise (P: PAGE_* have no canonical AIR
/// until piece B) only its PRESENT slots, as before: named per block.
fn r2_slot_iteration(plan: &WhirBlockPlan, g: usize) -> bool {
    let Some(leaf) = plan.route2_leaf.as_ref() else {
        return false;
    };
    // Review R-ROUTE2-SLOTS L5: K only for THE last K (one notion, one function: `last_k_of`).
    let classes = crate::block_whir::slot_plan::frame_classes(&plan.frame);
    let last_k = crate::block_whir::slot_plan::last_k_of(&classes);
    // Piece B: P too (its absent REGISTER / PAGE_* slots take D10's canonical bodies).
    leaf.kinds.is_some()
        && match leaf.classes.chars().nth(g) {
            Some('F' | 'W' | 'P') => true,
            Some('K') => Some(g) == last_k,
            _ => false,
        }
}

/// [`r2_typed_parts`]' output: the group's SLOT LIST (every slot of its class range under the
/// slot iteration, [`r2_slot_iteration`]; its present slots otherwise), in record order.
struct R2SlotList<'a> {
    /// Per list position: its kind's body at the kind's capacity (a present table's own AIR,
    /// equal to its kind's canonical one by the emission check, or the canonical one; CPU: D10's).
    cap_owned: Shapes<'a>,
    /// Per list position: its kind's floor.
    lo: Vec<usize>,
    /// Per table (member order): its list position.
    slot: Vec<usize>,
    /// Per list position: its B1 record index.
    records: Vec<usize>,
    /// Per list position: its position in the group's class range (`records[s] - range.start`).
    positions: Vec<usize>,
    /// Piece A.2b: per list position, per interaction of its body (AIR order), whether it is on a
    /// local bus (`LOCAL_BUSES`; `ClassTables::split`'s rule): a KIND property of the body.
    on_local: Vec<Vec<bool>>,
    /// Per list position: its body's bus split into the global class and the local class (AIR
    /// order each), the absent slot's pairs in a local group.
    class_bus: Vec<(
        Vec<super::route2_phase_c::BusShape>,
        Vec<super::route2_phase_c::BusShape>,
    )>,
    /// Review R-ROUTE2-D10B L3: per list position, the body is a D10 canonical INSTANCE body (CPU,
    /// REGISTER, PAGE_*): its instance enters only through its D10 terms ([`r2_check_d10_terms`]).
    canon: Vec<bool>,
    /// M4: per list position, its record kind and its body's preprocessed column count.
    kind: Vec<&'static str>,
    npre: Vec<usize>,
}

/// Review R-ROUTE2-D10B L3, fail closed: a canonical instance body without its D10 terms would be
/// checked at its parameter 0 (`ts_base`, `final_pc_ts`, the page base); an emission error.
fn r2_check_d10_terms(
    canon: &[bool],
    terms: Option<&[Option<super::route2_phase_c::D10Terms>]>,
) -> Result<(), String> {
    for (s, &c) in canon.iter().enumerate() {
        if c && terms
            .and_then(|t| t.get(s))
            .and_then(Option::as_ref)
            .is_none_or(Vec::is_empty)
        {
            return Err(format!(
                "route 2 D10: slot {s} compiles a canonical instance body without its D10 terms"
            ));
        }
    }
    Ok(())
}

/// Piece A.2b: `air`'s interaction shapes over `layout`'s slots, restricted to the local class
/// (`local`: on `LOCAL_BUSES`) or the global class (off them), AIR order (`ClassTables::split`'s
/// rule), the same construction as [`Shapes::build`]'s.
fn r2_class_shapes(
    air: &DynAir<'_>,
    layout: &TableLayout<'_, GoldilocksField, GoldilocksExtension>,
    local: bool,
) -> Result<Vec<super::route2_phase_c::BusShape>, String> {
    let slots = layout.slot_of().to_vec();
    let kept: Vec<stark::lookup::BusInteraction> = air
        .bus_interactions()
        .iter()
        .filter(|i| crate::tables::local_bytes::LOCAL_BUSES.contains(&i.bus_id) == local)
        .cloned()
        .collect();
    stark::multilinear_logup::interaction_shapes(&kept, slots.len(), |column| {
        slots
            .get(column)
            .copied()
            .ok_or(multilinear::Error::UnknownPolynomial {
                index: column,
                len: slots.len(),
            })
    })
    .map_err(|e| format!("{}: class bus: {e:?}", air.name()))
}

/// Review R-ROUTE2-SLOTS M1: the local alpha powers every slot body's local class reads.
fn r2_local_slot_powers(list: &R2SlotList<'_>) -> usize {
    list.class_bus
        .iter()
        .map(|(_, l)| super::whir_bus::alpha_powers_read(l))
        .max()
        .unwrap_or(0)
}

impl R2SlotList<'_> {
    /// Per list position: the kind has a global pair (`gmark`) / a local pair (`lmark`).
    fn marks(&self) -> (Vec<bool>, Vec<bool>) {
        (
            self.on_local
                .iter()
                .map(|l| l.iter().any(|&x| !x))
                .collect(),
            self.on_local.iter().map(|l| l.iter().any(|&x| x)).collect(),
        )
    }
}

fn r2_typed_parts_inner<'a>(
    plan: &'a WhirBlockPlan,
    g: usize,
    refs: &[&'a DynAir<'a>],
    tables: &[usize],
) -> Result<R2SlotList<'a>, String> {
    let frame = &plan.frame;
    let leaf = plan
        .route2_leaf
        .as_ref()
        .ok_or("route 2: typed parts without the leaf")?;
    // D10 (CPU): every CPU body compiles the canonical CPU AIR (`ts_base` 0); the instance's
    // `ts_base` enters as a cell ([`r2_cpu_d10`]).
    let canonical: Option<&'a DynAir<'a>> = leaf.cpu_d10.as_ref().map(|a| &*a[0] as &DynAir<'a>);
    let is_cpu = |kind: &str| kind == "CPU";
    // D10 (REGISTER, piece B): every REGISTER body compiles the canonical REGISTER AIR
    // (`final_pc_ts` 0); the instance's `final_pc_ts` enters as a cell ([`r2_cpu_d10`]).
    let canonical_register: Option<&'a DynAir<'a>> =
        leaf.register_d10.as_ref().map(|a| &*a[0] as &DynAir<'a>);
    let records = leaf
        .member_slots
        .get(g)
        .ok_or("route 2: a group's member slots")?;
    if records.len() != tables.len() {
        return Err(format!(
            "route 2: group {g}: {} member slots for {} tables",
            records.len(),
            tables.len()
        ));
    }
    for (m, &air) in tables.iter().enumerate() {
        let kind = crate::block_whir::slot_plan::kind_of(refs[air].name());
        let cap = super::route2_phase_c::kind_capacity(&kind)
            .ok_or_else(|| format!("route 2: kind {kind} has no capacity"))?;
        if frame.shapes[air].1 > cap {
            return Err(format!(
                "route 2: group {g}: {} at 2^{} rows is above its kind's capacity 2^{cap} \
                 (the profile; C1)",
                refs[air].name(),
                frame.shapes[air].1
            ));
        }
        let _ = m;
    }
    let range = super::route2_routing::group_slots(&leaf.classes, g)?;
    // The list: every record of the class range, or the present tables' records sorted.
    let list: Vec<usize> = if r2_slot_iteration(plan, g) {
        range.clone().collect()
    } else {
        let mut r = records.clone();
        r.sort_unstable();
        r
    };
    if records.iter().any(|r| !range.contains(r)) || list.windows(2).any(|w| w[0] >= w[1]) {
        return Err(format!(
            "route 2: group {g}: member slots {records:?} outside {range:?} or repeated"
        ));
    }
    let slot: Vec<usize> = records
        .iter()
        .map(|r| {
            list.binary_search(r)
                .map_err(|_| "route 2: a member's record off the list")
        })
        .collect::<Result<_, _>>()?;
    let kinds_of_range = super::route2_descriptor::slots_of(&leaf.classes)?;
    let mut slot_refs: Vec<&'a DynAir<'a>> = Vec::with_capacity(list.len());
    let mut canon: Vec<bool> = Vec::with_capacity(list.len());
    let mut slot_kind: Vec<&'static str> = Vec::with_capacity(list.len());
    let mut dims = Vec::with_capacity(list.len());
    let mut lo = Vec::with_capacity(list.len());
    for (s, &rec) in list.iter().enumerate() {
        let kind = crate::block_whir::slot_plan::RECORD_KINDS[kinds_of_range
            .get(rec)
            .ok_or("route 2: a record past the slots")?
            .1 as usize];
        let table = slot.iter().position(|&x| x == s).map(|m| tables[m]);
        let air: &'a DynAir<'a> = match (table, is_cpu(kind), canonical) {
            (_, true, Some(c)) => c,
            _ if kind == "REGISTER" && canonical_register.is_some() => {
                canonical_register.expect("the canonical REGISTER body")
            }
            // D10 (PAGE_*, piece B): every page body compiles its kind's canonical AIR (base 0);
            // the base's halves enter as cells ([`r2_cpu_d10`]).
            _ if leaf.page_d10.as_ref().is_some_and(|p| p.contains_key(kind)) => {
                let p = leaf.page_d10.as_ref().expect("page bodies");
                &*p[kind][0] as &DynAir<'a>
            }
            // An instance kind without its D10 body: the present table's own AIR.
            (Some(t), _, _) if R2_INSTANCE_KINDS.contains(&kind) => refs[t],
            // Review R-ROUTE2-BYPOS M2: every other slot, present or absent, compiles its kind's
            // CANONICAL body (a present table's instance AIR equals it: `r2_check_kind_airs` at
            // the plan, a named refusal otherwise): one code path, so the list's bodies, marks,
            // local bits and capacities are the catalog's, never the block's.
            _ => leaf
                .kinds
                .as_ref()
                .ok_or_else(|| format!("route 2: group {g}: no kind AIRs"))?
                .get(kind)
                .map_err(|e| format!("route 2: group {g}: {e}"))?,
        };
        if let Some(t) = table {
            let own = crate::block_whir::slot_plan::kind_of(refs[t].name());
            if own != kind {
                return Err(format!(
                    "route 2: group {g}: table {t} ({own}) at a {kind} slot"
                ));
            }
        }
        let cap = super::route2_phase_c::kind_capacity(kind)
            .ok_or_else(|| format!("route 2: kind {kind} has no capacity"))?;
        // BYPOS M2: the body's own width (emission check: a present table's frame width is it).
        let width = stark::traits::AIR::trace_layout(air).0;
        if let Some(t) = table
            && frame.shapes[t].0 != width
        {
            return Err(format!(
                "route 2: group {g}: table {t} is {} columns wide, its {kind} body {width}",
                frame.shapes[t].0
            ));
        }
        canon.push(
            (is_cpu(kind) && canonical.is_some())
                || (kind == "REGISTER" && canonical_register.is_some())
                || leaf.page_d10.as_ref().is_some_and(|p| p.contains_key(kind)),
        );
        slot_refs.push(air);
        slot_kind.push(kind);
        dims.push((width, cap));
        lo.push(super::route2_phase_c::kind_lo(kind));
    }
    let npre: Vec<usize> = slot_refs
        .iter()
        .map(|a| a.num_precomputed_columns())
        .collect();
    let cap_owned = Shapes::build_dedup(&slot_refs, &dims)?;
    let on_local: Vec<Vec<bool>> = slot_refs
        .iter()
        .map(|a| {
            a.bus_interactions()
                .iter()
                .map(|i| crate::tables::local_bytes::LOCAL_BUSES.contains(&i.bus_id))
                .collect()
        })
        .collect();
    let mut class_bus: Vec<(
        Vec<super::route2_phase_c::BusShape>,
        Vec<super::route2_phase_c::BusShape>,
    )> = Vec::with_capacity(list.len());
    // A repeated (body, capacity) takes its first slot's class shapes (a function of the two).
    let class_key = |s: usize| {
        (
            slot_refs[s] as *const DynAir<'a> as *const () as usize,
            dims[s],
        )
    };
    for (s, ol) in on_local.iter().enumerate() {
        let bus = &cap_owned.buses[s];
        if bus.len() != ol.len() {
            return Err(format!(
                "route 2: group {g}: slot {s}'s body has {} interaction shapes for {} interactions",
                bus.len(),
                ol.len()
            ));
        }
        if let Some(d) = (0..s).find(|&d| class_key(d) == class_key(s)) {
            let same = class_bus[d].clone();
            class_bus.push(same);
            continue;
        }
        let layout = &cap_owned.layouts[s];
        class_bus.push((
            r2_class_shapes(slot_refs[s], layout, false)?,
            r2_class_shapes(slot_refs[s], layout, true)?,
        ));
    }
    Ok(R2SlotList {
        cap_owned,
        lo,
        slot,
        positions: list.iter().map(|&r| r - range.start).collect(),
        records: list,
        on_local,
        class_bus,
        canon,
        kind: slot_kind,
        npre,
    })
}

/// M4 (reviews R-ROUTE2-BYPOS M4, R-ROUTE2-D10B M2): every list position's preprocessed leg in
/// data form, by KIND ([`super::route2_phase_c::SlotLeg`]), with today's per-table routes
/// (`routes`, member order) kept as an EMISSION-TIME differential: a present slot's leg must
/// check exactly the columns its table's route checks (no instruction). The constants:
/// KECCAK_RC / SHA256_K the canonical kind AIR's (block-independent); REGISTER the skeleton of
/// the ELF's entry point (from the present REGISTER instance: ELF data, C1's catalog entry) with
/// ONE committed-bytes cell (`plan.public_output`'s length: a program constant today, the
/// statement's cell with the statement calls as cells, a C row); PAGE_W slot `i` the ELF's `i`-th
/// data page (`page_kind` = Page: a nonzero byte; fixed per ELF), its presence and aux pinned in
/// the program. Fail closed: a kind with preprocessed columns and no leg is an error.
/// M4: a kind's leg class, data-independent (what [`r2_slot_legs`] builds for a slot of it) and
/// the preprocessed columns that leg covers (all of them: a prepared kind's by its opening). ONE
/// function: the builder and the laptop test that every kind of every class list has its leg
/// (`kind_airs_tests::every_typed_kind_has_its_preprocessed_leg`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KindLeg {
    None,
    Prepared,
    Ramp,
    Timestamp,
    Bitwise,
    LocalBytes,
    JumpdestStep,
    /// KECCAK_RC / SHA256_K: the canonical body's constant columns.
    Const,
    Register,
    PageW,
}

pub(crate) fn kind_leg(kind: &str, npre: usize) -> Result<KindLeg, String> {
    let (leg, covers) = match kind {
        "PAGE_Z" | "PAGE_P" => (KindLeg::Ramp, 1),
        "CPU" => (KindLeg::Timestamp, crate::tables::cpu::NUM_PRECOMPUTED_COLS),
        "PAGE_W" => (KindLeg::PageW, crate::tables::page_w::NUM_PREPROCESSED_COLS),
        "BITWISE" => (
            KindLeg::Bitwise,
            crate::tables::bitwise::NUM_PRECOMPUTED_COLS,
        ),
        "LOCAL_BYTES" => (
            KindLeg::LocalBytes,
            crate::tables::local_bytes::NUM_PRECOMPUTED_COLS,
        ),
        "JUMPDEST_STEP" => (
            KindLeg::JumpdestStep,
            crate::tables::jumpdest_step::NUM_PRECOMPUTED_COLS,
        ),
        "KECCAK_RC" | "SHA256_K" => (KindLeg::Const, npre),
        "REGISTER" => (
            KindLeg::Register,
            crate::tables::register::inrow::NUM_PREPROCESSED_COLS,
        ),
        "DECODE" => (KindLeg::Prepared, npre),
        _ => (KindLeg::None, 0),
    };
    if covers != npre {
        return Err(format!(
            "route 2 M4: {kind}'s body declares {npre} preprocessed columns, its leg ({leg:?}) \
             covers {covers}"
        ));
    }
    Ok(leg)
}

fn r2_slot_legs(
    b: &mut LfmBuilder,
    plan: &WhirBlockPlan,
    g: usize,
    refs: &[&DynAir<'_>],
    tables: &[usize],
    list: &R2SlotList<'_>,
    routes: &[Route],
) -> Result<Vec<super::route2_phase_c::SlotLeg>, String> {
    use super::route2_phase_c::{FixedLeg, SlotLeg};
    use crate::tables::page_w::{PageTableKind, page_kind};
    let frame = &plan.frame;
    let leaf = plan
        .route2_leaf
        .as_ref()
        .ok_or("route 2 M4: legs without the leaf")?;
    let named = |s: usize, e: String| format!("route 2 M4: group {g} slot {s}: {e}");
    let ns = list.records.len();
    if list.kind.len() != ns || list.npre.len() != ns || routes.len() != tables.len() {
        return Err(format!(
            "route 2 M4: group {g}: list of {ns} slots, {} kinds",
            list.kind.len()
        ));
    }
    // The ELF's data pages (PAGE_W under page runs), in base order, each with whether the genesis
    // rule makes it DENSE (a prepared table: `prepared_table_list` over the same page list and
    // rule, when the format prepares). The dense set is a property of the ELF AND the page-count
    // band (the threshold follows the genesis page count); for ethrex_gp2 76c6eddb all 52 pages
    // are dense at every admissible count (measured: `route2_elf_density_margin`). The fixed
    // program takes it from the catalog entry, checked at admission (C1 / C4).
    let genesis =
        crate::genesis::genesis_stack_plan(&frame.page_configs, crate::tables::page_w::NUM_VARS);
    let prepares = !plan.prepared.is_empty();
    let elf_pages: Vec<(&crate::tables::page::PageConfig, bool)> = frame
        .page_configs
        .iter()
        .enumerate()
        .filter(|(_, c)| page_kind(c) == PageTableKind::Page)
        .map(|(k, c)| {
            (
                c,
                prepares && genesis.routes.get(k).is_some_and(|r| r.dense),
            )
        })
        .collect();
    let first_page = first_page_index(&frame.airs).map_err(|e| format!("{e:?}"))?;
    // D13 piece 5 (review R-ROUTE2-LEGS M3, the ruling's form): REGISTER's committed bytes are the
    // entry's pinned output length (192), a catalog constant, not a per-block value. Binding: the
    // OUTPUT record holds exactly that many byte cells under the compared digest (v5 cannot be built
    // for another length), and route 2 governs only statements of that output length (piece 6's
    // pin at admission), so the constant IS the statement's committed bytes.
    if plan.public_output.len() != super::route2_front::FRONT_OUTPUT_LEN {
        return Err(format!(
            "route 2 M4: a public output of {} bytes, not the entry's {}",
            plan.public_output.len(),
            super::route2_front::FRONT_OUTPUT_LEN
        ));
    }
    let committed = super::route2_front::FRONT_OUTPUT_LEN as u32;
    let mut committed_cell = None;
    let mut page_w_index = 0usize;
    let mut legs = Vec::with_capacity(ns);
    for s in 0..ns {
        let kind = list.kind[s];
        let npre = list.npre[s];
        let member = list.slot.iter().position(|&x| x == s);
        let table = member.map(|m| tables[m]);
        let layout = &list.cap_owned.layouts[s];
        let shape_kinds = list.cap_owned.table_shapes()[s].kinds;
        let targets = super::whir_epoch::preprocessed_targets(layout.slot_of(), shape_kinds, npre);
        if targets.iter().enumerate().any(|(c, &t)| c != t) {
            return Err(named(
                s,
                format!("{kind}'s preprocessed columns are not its first {npre}"),
            ));
        }
        let leg = match kind_leg(kind, npre).map_err(|e| named(s, e))? {
            KindLeg::Ramp => SlotLeg::Ramp,
            KindLeg::Timestamp => SlotLeg::Timestamp,
            KindLeg::PageW => {
                let i = page_w_index;
                page_w_index += 1;
                match elf_pages.get(i) {
                    None => SlotLeg::PinnedAbsent,
                    Some(&(config, dense)) => {
                        let cols = crate::tables::page_w::preprocessed_columns(config);
                        let aux = u64::from((config.page_base >> 12) as u32);
                        if let Some(t) = table {
                            let page = frame
                                .page_tables
                                .get(t.wrapping_sub(first_page))
                                .ok_or_else(|| named(s, "PAGE_W past the page tables".into()))?;
                            if page.base != config.page_base {
                                return Err(named(
                                    s,
                                    format!(
                                        "PAGE_W slot {i} holds the page at {:#x}, the ELF's data \
                                         page {i} is at {:#x}",
                                        page.base, config.page_base
                                    ),
                                ));
                            }
                        }
                        SlotLeg::Fixed {
                            vars: crate::tables::page_w::NUM_VARS,
                            form: if dense {
                                FixedLeg::PageWPrepared { aux }
                            } else {
                                FixedLeg::PageW {
                                    init: cols[1..].to_vec(),
                                    aux,
                                }
                            },
                        }
                    }
                }
            }
            leg @ (KindLeg::Bitwise
            | KindLeg::LocalBytes
            | KindLeg::JumpdestStep
            | KindLeg::Const) => {
                let kinds = leaf.kinds.as_ref().ok_or("route 2 M4: no kind AIRs");
                kind_fixed_leg(leg, kind, || kinds.map(Arc::clone).map_err(String::from))
                    .map_err(|e| named(s, e))?
            }
            KindLeg::Register => {
                use crate::tables::register::{self, inrow};
                let t = table.ok_or_else(|| {
                    named(
                        s,
                        "REGISTER absent: its entry point is the catalog's (C1)".into(),
                    )
                })?;
                let own = refs[t].precomputed_columns();
                let entry = own
                    .get(inrow::cols::INIT_0)
                    .zip(own.get(inrow::cols::INIT_1))
                    .and_then(|(lo, hi)| {
                        let row = register::PC_LO_INDEX / 2;
                        Some(lo.get(row)?.canonical() | (hi.get(row)?.canonical() << 32))
                    })
                    .ok_or_else(|| named(s, "REGISTER's INIT has no PC row".into()))?;
                let columns = inrow::preprocessed_columns(
                    &register::register_init_from_entry_point(entry),
                    &register::halted_fini(0),
                );
                let cell = *committed_cell
                    .get_or_insert_with(|| b.felt_const(FE::from(u64::from(committed))));
                SlotLeg::Fixed {
                    vars: inrow::NUM_ROWS.trailing_zeros() as usize,
                    form: FixedLeg::Register {
                        columns,
                        committed: cell,
                    },
                }
            }
            KindLeg::Prepared => SlotLeg::Prepared,
            KindLeg::None => SlotLeg::None,
        };
        let checked = leg.columns();
        let counted = match leg {
            SlotLeg::Prepared
            | SlotLeg::PinnedAbsent
            | SlotLeg::Fixed {
                form: FixedLeg::PageWPrepared { .. },
                ..
            } => npre,
            _ => checked,
        };
        if counted != npre {
            return Err(named(
                s,
                format!(
                    "{kind}'s body declares {npre} preprocessed columns, its leg checks {checked}"
                ),
            ));
        }
        if let SlotLeg::Fixed { vars, .. } = &leg
            && list.cap_owned.layouts[s].num_vars() != *vars
        {
            return Err(named(
                s,
                format!(
                    "{kind} fixed at 2^{vars} rows, its body at capacity 2^{}",
                    list.cap_owned.layouts[s].num_vars()
                ),
            ));
        }
        // The emission-time differential: a present slot's leg checks its table's route.
        if let Some(m) = member {
            let same = r2_leg_checks_route(&leg, &routes[m], npre, committed);
            if !same {
                return Err(named(
                    s,
                    format!("{kind}'s data-form leg is not its table's route"),
                ));
            }
        }
        legs.push(leg);
    }
    Ok(legs)
}

/// The data-form leg of a kind whose leg reads no statement and no ELF page: BITWISE,
/// LOCAL_BYTES, JUMPDEST_STEP at their fixed heights, and the constant tables (KECCAK_RC,
/// SHA256_K) from their canonical AIR (`kinds`). Moved out of [`r2_slot_legs`] unchanged, so the
/// key build's grid (audit pin N4-8) builds the same leg outside an emission.
pub(crate) fn kind_fixed_leg(
    leg: KindLeg,
    kind: &str,
    kinds: impl FnOnce() -> Result<Arc<KindAirs>, String>,
) -> Result<super::route2_phase_c::SlotLeg, String> {
    use super::route2_phase_c::{FixedLeg, SlotLeg};
    Ok(match leg {
        KindLeg::Bitwise => SlotLeg::Fixed {
            vars: crate::tables::bitwise::NUM_VARS,
            form: FixedLeg::Bitwise,
        },
        KindLeg::LocalBytes => SlotLeg::Fixed {
            vars: crate::tables::local_bytes::LOG_ROWS,
            form: FixedLeg::LocalBytes,
        },
        KindLeg::JumpdestStep => SlotLeg::Fixed {
            vars: super::preprocessed::JUMPDEST_STEP_VARS,
            form: FixedLeg::JumpdestStep,
        },
        KindLeg::Const => {
            let kinds = kinds()?;
            let canon = kinds.get(kind)?;
            let cols = canon.precomputed_columns();
            let vars = cols
                .first()
                .map_or(0, |c| c.len().trailing_zeros() as usize);
            SlotLeg::Fixed {
                vars,
                form: FixedLeg::Const(cols),
            }
        }
        other => return Err(format!("{kind}: the leg {other:?} is not a fixed kind's")),
    })
}

/// M4's emission-time differential, one slot: its data-form leg checks exactly what its present
/// table's per-table route checks (no instruction; a pure function, tested on the laptop:
/// `kind_airs_tests::a_slot_leg_checks_its_tables_route`).
pub(crate) fn r2_leg_checks_route(
    leg: &super::route2_phase_c::SlotLeg,
    route: &Route,
    npre: usize,
    committed: u32,
) -> bool {
    use super::route2_phase_c::{FixedLeg, SlotLeg};
    match (leg, route) {
        (SlotLeg::None, Route::None) => true,
        (SlotLeg::Prepared, Route::Prepared { settled, .. }) => *settled == npre,
        (SlotLeg::Ramp, Route::Page(cols)) => cols.len() == 1,
        // A dense ELF page: the prepared stack settles all five columns.
        (
            SlotLeg::Fixed {
                form: FixedLeg::PageWPrepared { .. },
                ..
            },
            Route::Prepared { settled, .. },
        ) => *settled == npre,
        (SlotLeg::Timestamp, Route::Timestamp) => true,
        (
            SlotLeg::Fixed {
                form: FixedLeg::PageW { init, .. },
                ..
            },
            Route::Page(cols),
        ) => cols.len() == 1 + init.len() && cols[1..] == init[..],
        (
            SlotLeg::Fixed {
                form: FixedLeg::Const(c),
                ..
            },
            Route::ConstMle(cols),
        ) => c == cols,
        (
            SlotLeg::Fixed {
                form: FixedLeg::Register { columns, .. },
                ..
            },
            Route::ConstMle(cols),
        ) => {
            let mut want = columns.clone();
            want[crate::tables::register::inrow::cols::FINI_0]
                [crate::tables::register::X254_INDEX / 2] = FE::from(u64::from(committed));
            &want == cols
        }
        (
            SlotLeg::Fixed {
                form: FixedLeg::Bitwise,
                ..
            },
            Route::Bitwise,
        )
        | (
            SlotLeg::Fixed {
                form: FixedLeg::LocalBytes,
                ..
            },
            Route::LocalBytes,
        )
        | (
            SlotLeg::Fixed {
                form: FixedLeg::JumpdestStep,
                ..
            },
            Route::JumpdestStep,
        ) => true,
        _ => false,
    }
}

/// Lane r2e2e-25 (the leaf tail): a typed group's constraint rounds are hinted (and packed) at
/// the DATA shape, `HEIGHT_CAP` slots of `D_cap` values: the replacing mode's carried routed groups
/// (exactly the groups that run phase C's typed bodies). ONE predicate for the leaf and the packer.
fn r2_rounds_at_data(plan: &WhirBlockPlan, g: usize) -> Option<(usize, usize)> {
    let carried = plan
        .route2_leaf
        .as_ref()
        .filter(|r| r.replace)
        .and_then(|r| r.carried.get(g).copied().flatten())
        .is_some();
    (carried && plan.routed(g).is_some()).then(|| {
        (
            super::route2_descriptor::HEIGHT_CAP,
            *super::route2_phase_c::REACHABLE_DEGREES
                .last()
                .expect("a degree"),
        )
    })
}

/// D10's canonical bodies ([`Route2Leaf`]'s `cpu_d10`, `register_d10`, `page_d10`): the CPU AIR at
/// `ts_base` 0 and 1, the REGISTER AIR at `final_pc_ts` 0 and 1, each page kind at bases 0, 2^18
/// and 2^32. ONE builder, the leaf's and admission's ([`r2_admit_d10_instances`]).
pub(crate) struct D10Bodies {
    cpu: std::sync::Arc<[crate::VmAir; 2]>,
    register: std::sync::Arc<[crate::VmAir; 2]>,
    pages: std::sync::Arc<std::collections::BTreeMap<&'static str, [crate::VmAir; 3]>>,
}

impl D10Bodies {
    /// The canonical AIR of instance kind `kind` (CPU, REGISTER, PAGE_W, PAGE_Z, PAGE_P) for the
    /// fixed key's kind RECORDS only (width, interactions, degree, local facts, preprocessed
    /// count; never a body): its first D10 body. `None` for any other kind.
    pub(crate) fn record_air(&self, kind: &str) -> Option<&DynAir<'static>> {
        match kind {
            "CPU" => Some(self.cpu[0].as_ref()),
            "REGISTER" => Some(self.register[0].as_ref()),
            _ => self.pages.get(kind).map(|airs| airs[0].as_ref()),
        }
    }
}

/// [`D10Bodies`] under `proof_options`.
pub(crate) fn d10_bodies(proof_options: &crate::ProofOptions) -> Result<D10Bodies, String> {
    let cpu_air = |ts: u64| -> crate::VmAir {
        Box::new(
            crate::table_airs::create_cpu_air(proof_options, ts)
                .with_name("CPU[canonical]")
                .with_preprocessed_columns(
                    crate::tables::cpu::NUM_PRECOMPUTED_COLS,
                    std::sync::Arc::new(|| vec![crate::tables::cpu::timestamp_column(4)]),
                ),
        )
    };
    let register_air = |fpts: u64| -> crate::VmAir {
        use crate::tables::register::inrow;
        Box::new(
            crate::table_airs::create_register_air(proof_options, fpts)
                .with_name("REGISTER")
                .with_preprocessed_columns(
                    inrow::NUM_PREPROCESSED_COLS,
                    std::sync::Arc::new(|| inrow::preprocessed_columns(&[], &[])),
                ),
        )
    };
    let page_air = |kind: &str, base: u64| -> Result<crate::VmAir, String> {
        use crate::tables::page::PageConfig;
        use crate::tables::page_w::{PageTable, PageTableKind};
        let table = |kind| PageTable {
            kind,
            base,
            log_pages: 0,
            first: 0,
        };
        match kind {
            "PAGE_W" => {
                crate::table_airs::create_page_w_air(proof_options, &PageConfig::zero_init(base))
            }
            "PAGE_Z" => crate::table_airs::create_page_table_air(
                proof_options,
                &table(PageTableKind::Zero),
                &[PageConfig::zero_init(base)],
            ),
            "PAGE_P" => crate::table_airs::create_page_table_air(
                proof_options,
                &table(PageTableKind::Private),
                &[PageConfig::with_private_input(base, Vec::new())],
            ),
            _ => Err(format!("route 2 D10: {kind} is not a page kind")),
        }
    };
    let mut pages = std::collections::BTreeMap::new();
    for kind in ["PAGE_W", "PAGE_Z", "PAGE_P"] {
        pages.insert(
            kind,
            [
                page_air(kind, 0)?,
                page_air(kind, 1 << 18)?,
                page_air(kind, 1 << 32)?,
            ],
        );
    }
    Ok(D10Bodies {
        cpu: std::sync::Arc::new([cpu_air(0), cpu_air(1)]),
        register: std::sync::Arc::new([register_air(0), register_air(1)]),
        pages: std::sync::Arc::new(pages),
    })
}

/// ★ Review R-ROUTE2-D10B M1 (a) (C4's admission list; a statement rule of
/// [`crate::block_whir::slot_plan::r2_statement_checks`], run by governance, D14): every CPU, REGISTER and PAGE_* table of the statement is
/// its kind's canonical D10 body ([`d10_bodies`]) plus its derived value times the kind's `δ`
/// ([`r2_instance_deltas`]: the compiled body, the interactions, every element constant), at the
/// values the fixed program's cells compute from B1: a CPU record's `ts_base` = 4·Σ rows of the
/// CPU records before it (B1 record order, `member_slots`), REGISTER's `final_pc_ts` = 4·Σ rows of
/// every CPU record + 1, a page's two halves of its base (the base admitted, [`crate::block_whir::
/// slot_plan::page_base_admitted`], and equal to its aux word's). The per-block emission check of
/// [`r2_cpu_d10`] as a statement check that survives the fixed program (a verifier that no longer
/// emits the leaf per block still runs it).
pub(crate) fn r2_admit_d10_instances(
    frame: &BlockFrame,
    member_slots: &[Vec<usize>],
    proof_options: &crate::ProofOptions,
) -> Result<(), String> {
    use crate::block_whir::slot_plan::{kind_of, page_base_admitted, page_base_of_aux};
    let refs = frame.airs.air_refs();
    if member_slots.len() != frame.sizes.len() {
        return Err(format!(
            "route 2 D10 admission: {} member slot lists for {} groups",
            member_slots.len(),
            frame.sizes.len()
        ));
    }
    // Each table's B1 record (group order, then member order).
    let mut record_of: std::collections::BTreeMap<usize, usize> = Default::default();
    let mut at = 0usize;
    for (g, &size) in frame.sizes.iter().enumerate() {
        let members = frame
            .order
            .get(at..at + size)
            .ok_or_else(|| format!("route 2 D10 admission: group {g} past the order"))?;
        if member_slots[g].len() != size {
            return Err(format!(
                "route 2 D10 admission: group {g}: {} slots for {size} members",
                member_slots[g].len()
            ));
        }
        for (m, &t) in members.iter().enumerate() {
            record_of.insert(t, member_slots[g][m]);
        }
        at += size;
    }
    let cpu_rows: std::collections::BTreeMap<usize, u64> = record_of
        .iter()
        .filter(|(t, _)| kind_of(refs[**t].name()) == "CPU")
        .map(|(&t, &rec)| (rec, 1u64 << frame.shapes[t].1))
        .collect();
    let fpts = crate::tables::cpu::TIMESTAMP_STRIDE * cpu_rows.values().sum::<u64>() + 1;
    let first_page =
        crate::block_whir::first_page_index(&frame.airs).map_err(|e| format!("{e:?}"))?;
    let bodies = d10_bodies(proof_options)?;
    for (&t, &rec) in &record_of {
        let kind = kind_of(refs[t].name());
        let (width, vars) = frame.shapes[t];
        let named =
            |e: String| format!("route 2 D10 admission: {kind} table {t} (record {rec}): {e}");
        if let Some(airs) = bodies.pages.get(kind.as_str()) {
            let base = t
                .checked_sub(first_page)
                .and_then(|i| frame.page_tables.get(i))
                .ok_or_else(|| named("not a page table".into()))?
                .base;
            page_base_admitted(base).map_err(named)?;
            if page_base_of_aux((base >> 12) as u32) != base {
                return Err(named(format!("base {base:#x} is not its aux word's")));
            }
            let (lo, hi) = crate::tables::word_memory::halves(base);
            r2_instance_deltas(
                &*airs[0],
                &[(&*airs[1], 1 << 18), (&*airs[2], 1)],
                refs[t],
                width,
                vars,
                &[u64::from(lo), u64::from(hi)],
            )
            .map_err(named)?;
        } else if kind == "REGISTER" {
            let reg = &bodies.register;
            r2_cpu_instance_delta(&*reg[0], &*reg[1], refs[t], width, vars, fpts).map_err(named)?;
        } else if kind == "CPU" {
            let ts = r2_cpu_ts_host(&cpu_rows, rec);
            let cpu = &bodies.cpu;
            r2_cpu_instance_delta(&*cpu[0], &*cpu[1], refs[t], width, vars, ts).map_err(named)?;
        }
    }
    Ok(())
}

/// D10 (CPU), host side: the rows of every PRESENT CPU record of the block, by B1 record.
fn r2_cpu_rows(
    plan: &WhirBlockPlan,
    refs: &[&DynAir<'_>],
) -> Result<std::collections::BTreeMap<usize, u64>, String> {
    let leaf = plan.route2_leaf.as_ref().ok_or("route 2 D10: no leaf")?;
    let mut cpu_rows: std::collections::BTreeMap<usize, u64> = Default::default();
    for (gg, group) in plan.groups.iter().enumerate() {
        let recs = leaf
            .member_slots
            .get(gg)
            .ok_or("route 2 D10: a group's member slots")?;
        for (m, &t) in group.iter().enumerate() {
            if crate::block_whir::slot_plan::kind_of(refs[t].name()) == "CPU" {
                cpu_rows.insert(recs[m], 1u64 << plan.frame.shapes[t].1);
            }
        }
    }
    Ok(cpu_rows)
}

/// D10 (CPU), host side: record `rec`'s `ts_base`, `4·Σ` rows of the present CPU records before
/// it (the value [`super::route2_phase_c::emit_cpu_ts_bases`] computes from B1's cells).
fn r2_cpu_ts_host(cpu_rows: &std::collections::BTreeMap<usize, u64>, rec: usize) -> u64 {
    crate::tables::cpu::TIMESTAMP_STRIDE * cpu_rows.range(..rec).map(|(_, &r)| r).sum::<u64>()
}

/// [`r2_cpu_d10`]'s output for one group.
struct R2CpuD10 {
    /// Per member: `None`, or its `ts_base` cell and, per interaction of the pair it serves (the
    /// canonical shape's; in a local group its global class), the elements carrying `ts_base`.
    pairs: Vec<Option<super::route2_phase_c::D10Terms>>,
    /// Per member of a LOCAL group: a CPU member's global-class interactions of the canonical
    /// body (its global pair's bus); `None` otherwise.
    global_bus: Vec<Option<Vec<super::route2_phase_c::BusShape>>>,
}

/// D10 (CPU): per member of group `g`, `None` or (its `ts_base` cell, per interaction of the
/// canonical CPU shape the elements carrying `ts_base`). In a LOCAL group (LOCALC M2) the
/// canonical body serves the global pair: `δ` and the bus over its global-class interactions
/// (the interactions off `LOCAL_BUSES`, in AIR order: `ClassTables::split`), and no local-class
/// interaction may carry `ts_base` (refused: the local pair reads the instance's local bus, which
/// is then the canonical's). The elements are found by comparing the
/// canonical AIR with the same AIR at `ts_base` 1 (constants differ by exactly one there, zero
/// elsewhere). Emission checks (each can fail, [`r2_cpu_instance_delta`]): every instance compiles
/// the canonical's constraint program, its bus has the canonical's terms and its constants are the
/// canonical's plus `ts·δ` for one `ts`, and that `ts` is `4·Σ 2^h` over the CPU records before the
/// member's (the value the cell computes from B1's cells).
fn r2_cpu_d10(
    plan: &WhirBlockPlan,
    front: &LeafFront,
    g: usize,
    refs: &[&DynAir<'_>],
    tables: &[usize],
    local: bool,
) -> Result<Option<R2CpuD10>, String> {
    // Review R-ROUTE2-D10 L1: fail closed. [`r2_typed_parts`] swaps in the canonical CPU body
    // exactly when `cpu_d10` is set; from there every CPU member needs its `ts_base` cell, so a
    // missing `r2_ts` is an error, never "no extras" (which would check every CPU instance at
    // `ts_base` 0).
    let Some(leaf) = plan.route2_leaf.as_ref() else {
        return Ok(None);
    };
    let Some(airs) = leaf.cpu_d10.as_ref() else {
        return Ok(None);
    };
    let ts_cells = front.r2_ts.as_ref().ok_or(
        "route 2 D10: the canonical CPU body is in use but the front has no ts_base cells",
    )?;
    let frame = &plan.frame;
    let records = leaf
        .member_slots
        .get(g)
        .ok_or("route 2 D10: a group's member slots")?;
    let cpu_rows = r2_cpu_rows(plan, refs)?;
    // Which canonical interactions sit on a local bus (the local class).
    let on_local: Vec<bool> = airs[0]
        .bus_interactions()
        .iter()
        .map(|i| crate::tables::local_bytes::LOCAL_BUSES.contains(&i.bus_id))
        .collect();
    let mut out = Vec::with_capacity(tables.len());
    let mut global_bus = Vec::with_capacity(tables.len());
    // D10 (REGISTER, piece B): `final_pc_ts` = 4·Σ rows of every present CPU record + 1
    // (`cpu.rs` `final_pc_timestamp`, `cpu_start` 0), the value
    // [`super::route2_phase_c::emit_cpu_ts_bases`] gives REGISTER's record from B1's cells.
    let fpts_host = crate::tables::cpu::TIMESTAMP_STRIDE * cpu_rows.values().sum::<u64>() + 1;
    let first_page =
        crate::block_whir::first_page_index(&frame.airs).map_err(|e| format!("{e:?}"))?;
    for (m, &t) in tables.iter().enumerate() {
        let kind = crate::block_whir::slot_plan::kind_of(refs[t].name());
        if let Some(airs) = leaf.page_d10.as_ref().and_then(|p| p.get(kind.as_str())) {
            // D10 (PAGE_*, piece B): the base's two halves as cells from B1's aux; the emission
            // check compares the instance's two constants with the halves of its base, and the
            // base with the one its aux word stands for under the admission rule.
            if local {
                return Err(format!(
                    "route 2 D10: page table {t} in a group with a local argue"
                ));
            }
            let base = t
                .checked_sub(first_page)
                .and_then(|i| frame.page_tables.get(i))
                .ok_or_else(|| format!("route 2 D10: {kind} table {t} is not a page table"))?
                .base;
            crate::block_whir::slot_plan::page_base_admitted(base)?;
            if crate::block_whir::slot_plan::page_base_of_aux((base >> 12) as u32) != base {
                return Err(format!(
                    "route 2 D10: page base {base:#x} is not its aux word's"
                ));
            }
            let (lo, hi) = crate::tables::word_memory::halves(base);
            let (width, vars) = frame.shapes[t];
            let rec = records[m];
            let (mut deltas, _) = r2_instance_deltas(
                &*airs[0],
                &[(&*airs[1], 1 << 18), (&*airs[2], 1)],
                refs[t],
                width,
                vars,
                &[u64::from(lo), u64::from(hi)],
            )
            .map_err(|e| format!("route 2 D10: {kind} table {t} (record {rec}): {e}"))?;
            let (dhi, dlo) = (deltas.pop().expect("hi"), deltas.pop().expect("lo"));
            let (clo, chi) = front
                .r2_page
                .as_ref()
                .and_then(|p| p.get(rec).copied().flatten())
                .ok_or_else(|| format!("route 2 D10: page record {rec} has no base cells"))?;
            out.push(Some(vec![(clo, dlo), (chi, dhi)]));
            global_bus.push(None);
            continue;
        }
        if kind == "REGISTER"
            && let Some(reg) = leaf.register_d10.as_ref()
        {
            if local {
                return Err(format!(
                    "route 2 D10: REGISTER table {t} in a group with a local argue"
                ));
            }
            let (width, vars) = frame.shapes[t];
            let rec = records[m];
            let (delta, _) =
                r2_cpu_instance_delta(&*reg[0], &*reg[1], refs[t], width, vars, fpts_host)
                    .map_err(|e| format!("route 2 D10: REGISTER table {t} (record {rec}): {e}"))?;
            let theta = ts_cells.get(rec).copied().flatten().ok_or_else(|| {
                format!("route 2 D10: REGISTER record {rec} has no final_pc_ts cell")
            })?;
            out.push(Some(vec![(theta, delta)]));
            global_bus.push(None);
            continue;
        }
        if kind != "CPU" {
            out.push(None);
            global_bus.push(None);
            continue;
        }
        let (width, vars) = frame.shapes[t];
        let rec = records[m];
        let ts = r2_cpu_ts_host(&cpu_rows, rec);
        let (delta, bus) = r2_cpu_instance_delta(&*airs[0], &*airs[1], refs[t], width, vars, ts)
            .map_err(|e| format!("route 2 D10: table {t} (record {rec}): {e}"))?;
        let delta = if local {
            let (delta, bus) = r2_cpu_global_class(&on_local, delta, bus)
                .map_err(|e| format!("route 2 D10: table {t}: {e}"))?;
            global_bus.push(Some(bus));
            delta
        } else {
            global_bus.push(None);
            delta
        };
        let theta = ts_cells
            .get(rec)
            .copied()
            .flatten()
            .ok_or_else(|| format!("route 2 D10: record {rec} has no ts_base cell"))?;
        // TEST FAULT (feature `r2-fault`, prototype only; must not exist in any PR): `d10-ts-swap`
        // gives the group's first CPU member the NEXT CPU record's ts_base cell.
        #[cfg(feature = "r2-fault")]
        let theta = if super::route2_open::r2_fault_word().as_deref() == Some("d10-ts-swap")
            && out.iter().all(Option::is_none)
        {
            match ts_cells.iter().skip(rec + 1).flatten().next() {
                Some(&next) => {
                    eprintln!(
                        "R2FAULT d10-ts-swap: group {g} (local {local}) record {rec} reads the next \
                         CPU record's ts_base"
                    );
                    next
                }
                None => theta,
            }
        } else {
            theta
        };
        out.push(Some(vec![(theta, delta)]));
    }
    // The lead's condition (1): the page emission check ran on low pages and on the top region.
    {
        let bases: Vec<u64> = tables
            .iter()
            .filter(|&&t| {
                leaf.page_d10.as_ref().is_some_and(|p| {
                    p.contains_key(crate::block_whir::slot_plan::kind_of(refs[t].name()).as_str())
                })
            })
            .filter_map(|&t| {
                t.checked_sub(first_page)
                    .and_then(|i| frame.page_tables.get(i))
            })
            .map(|p| p.base)
            .collect();
        if !bases.is_empty() {
            let top = bases.iter().filter(|&&b| b >> 43 != 0).count();
            eprintln!(
                "R2D10 group {g}: {} page tables checked against their aux halves, {} in the top \
                 region (max {:#x}), {} low (max {:#x})",
                bases.len(),
                top,
                bases
                    .iter()
                    .filter(|&&b| b >> 43 != 0)
                    .max()
                    .copied()
                    .unwrap_or(0),
                bases.len() - top,
                bases
                    .iter()
                    .filter(|&&b| b >> 43 == 0)
                    .max()
                    .copied()
                    .unwrap_or(0)
            );
        }
    }
    // TEST FAULT (feature `r2-fault`; must not exist in any PR): `d10-page-swap[-noassert]` gives
    // the group's first two page members of one kind each other's base cells (the transcript
    // intact; `-noassert` also drops phase C's rebuilt = residual).
    #[cfg(feature = "r2-fault")]
    if matches!(
        super::route2_open::r2_fault_word().as_deref(),
        Some("d10-page-swap" | "d10-page-swap-noassert")
    ) {
        let kinds: Vec<String> = tables
            .iter()
            .map(|&t| crate::block_whir::slot_plan::kind_of(refs[t].name()))
            .collect();
        let base_of = |m: usize| {
            tables[m]
                .checked_sub(first_page)
                .and_then(|i| frame.page_tables.get(i))
                .map_or(0, |p| p.base)
        };
        let pairs: Vec<(usize, usize)> = (0..tables.len())
            .flat_map(|a| (a + 1..tables.len()).map(move |c| (a, c)))
            .filter(|&(a, c)| {
                kinds[a] == kinds[c]
                    && kinds[a].starts_with("PAGE_")
                    && out[a].is_some()
                    && out[c].is_some()
            })
            .collect();
        // Prefer a pair whose bases differ in base_hi too (a top-region page with a low one).
        let pair = pairs
            .iter()
            .copied()
            .find(|&(a, c)| base_of(a) >> 32 != base_of(c) >> 32)
            .or_else(|| pairs.first().copied());
        if let Some((a, c)) = pair {
            eprintln!(
                "R2FAULT d10-page-swap: group {g} members {a} and {c} ({}) exchange base cells \
                 (bases {:#x} and {:#x}, base_hi {})",
                kinds[a],
                base_of(a),
                base_of(c),
                if base_of(a) >> 32 != base_of(c) >> 32 {
                    "differs"
                } else {
                    "equal"
                }
            );
            out.swap(a, c);
        }
    }
    Ok(Some(R2CpuD10 {
        pairs: out,
        global_bus,
    }))
}

/// Piece A.2a: D10's per-member pairs ([`r2_cpu_d10`]) by position of the group's slot list: a
/// member's position takes its pair; an ABSENT CPU slot takes its record's `ts_base` cell and the
/// canonical `δ` (the canonical against itself at `ts_base` 0: every instance's `δ`, checked by
/// [`r2_cpu_instance_delta`]); its term is gated by its zero presence. `None` without D10.
#[allow(clippy::type_complexity)]
fn r2_cpu_by_slot(
    plan: &WhirBlockPlan,
    front: &LeafFront,
    list: &R2SlotList<'_>,
    cpu: Option<&R2CpuD10>,
    local: bool,
) -> Result<Option<Vec<Option<super::route2_phase_c::D10Terms>>>, String> {
    let Some(cpu) = cpu else {
        return Ok(None);
    };
    let leaf = plan.route2_leaf.as_ref().ok_or("route 2 D10: no leaf")?;
    let airs = leaf
        .cpu_d10
        .as_ref()
        .ok_or("route 2 D10: no canonical CPU")?;
    let ts_cells = front
        .r2_ts
        .as_ref()
        .ok_or("route 2 D10: the front has no ts_base cells")?;
    if cpu.pairs.len() != list.slot.len() {
        return Err(format!(
            "route 2 D10: {} pairs for {} members",
            cpu.pairs.len(),
            list.slot.len()
        ));
    }
    let kinds = super::route2_descriptor::slots_of(&leaf.classes)?;
    let mut canon_delta: Option<Vec<Vec<bool>>> = None;
    let mut out = Vec::with_capacity(list.records.len());
    for (s, &rec) in list.records.iter().enumerate() {
        if let Some(m) = list.slot.iter().position(|&x| x == s) {
            out.push(cpu.pairs[m].clone());
            continue;
        }
        let kind = crate::block_whir::slot_plan::RECORD_KINDS[kinds
            .get(rec)
            .ok_or("route 2 D10: a record past the slots")?
            .1 as usize];
        if let Some(pa) = leaf.page_d10.as_ref().and_then(|p| p.get(kind)) {
            // D10 (PAGE_*): an ABSENT page slot takes its record's base cells (aux 0: both zero)
            // and the canonical deltas; its term is gated by its zero presence.
            let shape = &list.cap_owned.layouts[s];
            let (width, vars) = (shape.slot_of().len(), shape.num_vars());
            let (mut deltas, _) = r2_instance_deltas(
                &*pa[0],
                &[(&*pa[1], 1 << 18), (&*pa[2], 1)],
                &*pa[0],
                width,
                vars,
                &[0, 0],
            )
            .map_err(|e| format!("route 2 D10: the canonical {kind} deltas: {e}"))?;
            let (dhi, dlo) = (deltas.pop().expect("hi"), deltas.pop().expect("lo"));
            let (clo, chi) = front
                .r2_page
                .as_ref()
                .and_then(|p| p.get(rec).copied().flatten())
                .ok_or_else(|| format!("route 2 D10: page record {rec} has no base cells"))?;
            out.push(Some(vec![(clo, dlo), (chi, dhi)]));
            continue;
        }
        if kind == "REGISTER"
            && let Some(reg) = leaf.register_d10.as_ref()
        {
            // D10 (REGISTER): an ABSENT REGISTER slot takes its record's cell and the canonical
            // `δ`; its term is gated by its zero presence.
            let shape = &list.cap_owned.layouts[s];
            let (width, vars) = (shape.slot_of().len(), shape.num_vars());
            let (d, _) = r2_cpu_instance_delta(&*reg[0], &*reg[1], &*reg[0], width, vars, 0)
                .map_err(|e| format!("route 2 D10: the canonical REGISTER delta: {e}"))?;
            let theta = ts_cells
                .get(rec)
                .copied()
                .flatten()
                .ok_or_else(|| format!("route 2 D10: REGISTER record {rec} has no cell"))?;
            out.push(Some(vec![(theta, d)]));
            continue;
        }
        if kind != "CPU" {
            out.push(None);
            continue;
        }
        let delta = match &canon_delta {
            Some(d) => d.clone(),
            None => {
                let shape = &list.cap_owned.layouts[s];
                let (width, vars) = (shape.slot_of().len(), shape.num_vars());
                let (d, _) = r2_cpu_instance_delta(&*airs[0], &*airs[1], &*airs[0], width, vars, 0)
                    .map_err(|e| format!("route 2 D10: the canonical delta: {e}"))?;
                canon_delta = Some(d.clone());
                d
            }
        };
        // In a local group the CPU body serves its global pair: `δ` over the global class
        // (LOCALC M2, [`r2_cpu_global_class`]).
        let delta = if local {
            let layout = &list.cap_owned.layouts[s];
            let bus = r2_class_shapes(&*airs[0], layout, false)?;
            let all = r2_class_shapes(&*airs[0], layout, false)?
                .into_iter()
                .chain(r2_class_shapes(&*airs[0], layout, true)?)
                .collect::<Vec<_>>();
            if all.len() != list.on_local[s].len() || bus.len() > all.len() {
                return Err(format!("route 2 D10: absent CPU slot {s}: class shapes"));
            }
            // The canonical CPU has no local interaction today (the split is the identity):
            // fail closed otherwise, since `all` above is not in AIR order then.
            if list.on_local[s].iter().any(|&l| l) {
                return Err(format!(
                    "route 2 D10: absent CPU slot {s}: a local-class CPU interaction"
                ));
            }
            r2_cpu_global_class(&list.on_local[s], delta, all)
                .map_err(|e| format!("route 2 D10: absent CPU slot {s}: {e}"))?
                .0
        } else {
            delta
        };
        let theta = ts_cells
            .get(rec)
            .copied()
            .flatten()
            .ok_or_else(|| format!("route 2 D10: record {rec} has no ts_base cell"))?;
        out.push(Some(vec![(theta, delta)]));
    }
    Ok(Some(out))
}

/// D10 (CPU) in a LOCAL group: `δ` and the canonical bus restricted to the global class (the
/// interactions with `on_local` false, AIR order: `ClassTables::split`), refusing a local-class
/// interaction that carries `ts_base` (its pair reads the instance's local bus). Today the CPU AIR
/// has no interaction on `LOCAL_BUSES` (only KECCAK_RND's are rewritten onto them), so the filter
/// is the identity and the refusal unreachable; both are fail-closed guards for a later AIR.
fn r2_cpu_global_class(
    on_local: &[bool],
    delta: Vec<Vec<bool>>,
    bus: Vec<InteractionShape<GoldilocksExtension>>,
) -> Result<(Vec<Vec<bool>>, Vec<InteractionShape<GoldilocksExtension>>), String> {
    if on_local.len() != delta.len() || on_local.len() != bus.len() {
        return Err(format!(
            "{} interactions, {} shapes, {} classed",
            delta.len(),
            bus.len(),
            on_local.len()
        ));
    }
    if (0..delta.len()).any(|j| on_local[j] && delta[j].contains(&true)) {
        return Err("a local-class interaction carries ts_base".into());
    }
    fn keep<T>(v: Vec<T>, on_local: &[bool]) -> Vec<T> {
        v.into_iter()
            .zip(on_local)
            .filter(|(_, l)| !**l)
            .map(|(x, _)| x)
            .collect()
    }
    Ok((keep(delta, on_local), keep(bus, on_local)))
}

/// D10 (CPU), one instance against the canonical pair: `canon` (the CPU AIR at `ts_base` 0),
/// `unit` (the same at `ts_base` 1) and the instance `inst`, each laid out at (`width`, `vars`).
/// Checks, each can fail: the three compile one constraint program (review R-ROUTE2-D10 M2: the
/// compiled DAG, its roots' steps and selectors, the public selectors, the degree and height, the
/// factor kinds and slots, the column and preprocessed counts; so the canonical body's zerocheck is
/// the instance's); their buses have the same interactions, bus ids, numerators and element terms;
/// `ts_base` 1 moves an element's constant by 0 or 1 (`δ`); the instance's constants are the
/// canonical's plus `ts·δ`. Returns `δ` per interaction and the canonical's bus.
pub(crate) fn r2_cpu_instance_delta<'a>(
    canon: &'a DynAir<'a>,
    unit: &'a DynAir<'a>,
    inst: &'a DynAir<'a>,
    width: usize,
    vars: usize,
    ts: u64,
) -> Result<(Vec<Vec<bool>>, Vec<InteractionShape<GoldilocksExtension>>), String> {
    let (mut deltas, bus) = r2_instance_deltas(canon, &[(unit, 1)], inst, width, vars, &[ts])?;
    Ok((deltas.swap_remove(0), bus))
}

/// D10's emission check for an instance kind with one or more instance parameters (CPU's
/// `ts_base`, REGISTER's `final_pc_ts`: one; a page table's base halves: two). `units[k]` is the
/// canonical AIR with parameter `k` moved by `step_k` (the others at 0): every element constant
/// moves by 0 or `step_k`, and `δ_k` marks the latter (slope one in the parameter). The instance
/// must be the canonical body (constraint program, selectors, preprocessed count) and its every
/// element constant the canonical one plus `Σ_k values_k·δ_k`. Returns the `δ_k` and the
/// canonical bus shapes.
#[allow(clippy::type_complexity)]
pub(crate) fn r2_instance_deltas<'a>(
    canon: &'a DynAir<'a>,
    units: &[(&'a DynAir<'a>, u64)],
    inst: &'a DynAir<'a>,
    width: usize,
    vars: usize,
    values: &[u64],
) -> Result<
    (
        Vec<Vec<Vec<bool>>>,
        Vec<InteractionShape<GoldilocksExtension>>,
    ),
    String,
> {
    use crate::tables::types::FEE;
    if units.len() != values.len() {
        return Err("one value a parameter".into());
    }
    let built = |air: &'a DynAir<'a>| Shapes::build(&[air], &[(width, vars)], &[0]);
    let mut c = built(canon)?;
    let i = built(inst)?;
    let us = units
        .iter()
        .map(|&(u, _)| built(u))
        .collect::<Result<Vec<_>, _>>()?;
    if !r2_same_body(&c, &i) || us.iter().any(|u| !r2_same_body(&c, u)) {
        return Err("the instance's constraint program is not the canonical body's".into());
    }
    let (canon_b, inst_b) = (&c.buses[0], &i.buses[0]);
    if canon_b.len() != inst_b.len() || us.iter().any(|u| u.buses[0].len() != canon_b.len()) {
        return Err("interaction counts differ".into());
    }
    let mut deltas: Vec<Vec<Vec<bool>>> = vec![Vec::with_capacity(canon_b.len()); units.len()];
    for (j, (c, i)) in canon_b.iter().zip(inst_b).enumerate() {
        if c.elements.len() != i.elements.len()
            || c.bus_id != i.bus_id
            || c.numerator.terms() != i.numerator.terms()
            || c.numerator.constant_term() != i.numerator.constant_term()
        {
            return Err(format!("interaction {j}: shapes differ"));
        }
        let mut rows: Vec<Vec<bool>> = vec![Vec::with_capacity(c.elements.len()); units.len()];
        for (p, (ce, ie)) in c.elements.iter().zip(&i.elements).enumerate() {
            if ce.terms() != ie.terms() {
                return Err(format!("interaction {j} element {p}: terms differ"));
            }
            let mut want = FEE::zero();
            for (k, ((u, &(_, step)), &value)) in us.iter().zip(units).zip(values).enumerate() {
                let ue = u.buses[0][j]
                    .elements
                    .get(p)
                    .ok_or_else(|| format!("interaction {j} element {p}: a unit's shape"))?;
                if ue.terms() != ce.terms() {
                    return Err(format!("interaction {j} element {p}: terms differ"));
                }
                let du = *ue.constant_term() - *ce.constant_term();
                let on = du == FEE::from(step);
                if !on && du != FEE::zero() {
                    return Err(format!(
                        "interaction {j} element {p}: parameter {k} moved by {step} moves it by \
                         {du:?}"
                    ));
                }
                if on {
                    want += FEE::from(value);
                }
                rows[k].push(on);
            }
            let di = *ie.constant_term() - *ce.constant_term();
            if di != want {
                return Err(format!(
                    "interaction {j} element {p}: the instance's constant moves by {di:?}, \
                     {values:?} expected"
                ));
            }
        }
        for (k, r) in rows.into_iter().enumerate() {
            deltas[k].push(r);
        }
    }
    Ok((deltas, c.buses.swap_remove(0)))
}

/// The compiled body of a one-table [`Shapes`] (review R-ROUTE2-D10 M2): the compiled DAG, its
/// roots' steps and selectors, the public selectors, the degree and height, the factor kinds and
/// slots, the column and preprocessed counts. Two tables with equal bodies run one zerocheck.
/// ONE function for both emission checks ([`r2_cpu_instance_delta`], [`r2_kind_air_check`]).
fn r2_same_body(x: &Shapes<'_>, y: &Shapes<'_>) -> bool {
    let body = |s: &Shapes<'_>| {
        let l = &s.layouts[0];
        let ir = l.shape();
        // `Op` compares only through its operands (`PartialEq` on `Op<E>` needs the field type's).
        let ops: Vec<(
            u8,
            u32,
            u32,
            Option<math::field::element::FieldElement<GoldilocksExtension>>,
        )> = ir
            .steps_as_ops()
            .into_iter()
            .map(|op| {
                use multilinear::program::Op;
                match op {
                    Op::Fixed(c) => (0, 0, 0, Some(c)),
                    Op::Var(v) => (1, v, 0, None),
                    Op::Add(a, b) => (2, a, b, None),
                    Op::Sub(a, b) => (3, a, b, None),
                    Op::Mul(a, b) => (4, a, b, None),
                    Op::Neg(a) => (5, a, 0, None),
                }
            })
            .collect();
        (
            ops,
            ir.root_steps().to_vec(),
            ir.selector_of_root().to_vec(),
            ir.public_selectors().to_vec(),
            (ir.degree(), ir.num_vars()),
            l.kinds().to_vec(),
            l.slot_of().to_vec(),
            (l.num_columns(), l.preprocessed_count()),
        )
    };
    if x.layouts.len() != 1 || y.layouts.len() != 1 {
        return false;
    }
    #[cfg_attr(not(test), allow(unused_mut))]
    let mut by = body(y);
    // Test-only mutant (review R-ROUTE2-KINDAIRS (b)): one root's selector dropped on the
    // instance's side.
    #[cfg(test)]
    if R2_KIND_MUTANT.with(std::cell::Cell::get) == R2KindMutant::Selector {
        by.2.pop();
    }
    body(x) == by
}

/// Test-only deviations of [`r2_kind_air_check`] on the INSTANCE's side (review R-ROUTE2-KINDAIRS
/// (b): each compared field is load-bearing): a root's selector dropped, the preprocessed count
/// moved by one, the table digest taken one height up, the declared trace layout moved. `Honest`
/// outside tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum R2KindMutant {
    Honest,
    Selector,
    PreCount,
    DigestHeight,
    TraceLayout,
}

#[cfg(test)]
thread_local! {
    pub(crate) static R2_KIND_MUTANT: std::cell::Cell<R2KindMutant> =
        const { std::cell::Cell::new(R2KindMutant::Honest) };
}

/// Whether the test-only mutant `m` is set (never outside tests).
fn r2_kind_moved(m: R2KindMutant) -> bool {
    #[cfg(test)]
    return R2_KIND_MUTANT.with(std::cell::Cell::get) == m;
    #[cfg(not(test))]
    {
        let _ = m;
        false
    }
}

/// Route 2, piece A (8t A.1): every record kind's CANONICAL AIR, built by the verifier's own
/// builder ([`crate::block_airs`] + [`crate::VmAirs::with_word_memory_at`] + the call tables +
/// LOCAL_BYTES) at a CATALOG block: one table of every chunked, word and landed call kind, no
/// page (PAGE_* / REGISTER are piece B: their instance constants are per block). A kind's AIR
/// is the first AIR whose [`crate::block_whir::slot_plan::kind_of`] is the kind. What makes an
/// absent slot's body (compiled from it) trustworthy is not the census but the EMISSION CHECK
/// ([`r2_kind_air_check`]): every PRESENT table's AIR equals its kind's canonical one at the
/// table's shape.
pub(crate) struct KindAirs {
    airs: crate::VmAirs,
    by_kind: std::collections::BTreeMap<String, usize>,
}

impl KindAirs {
    /// Kind `kind`'s canonical AIR. Review R-ROUTE2-KINDAIRS M1: an INSTANCE kind
    /// ([`R2_INSTANCE_KINDS`]) is refused by name: the catalog's CPU and REGISTER carry the catalog
    /// block's own instance constants (CPU's body is D10's canonical one; REGISTER and PAGE_* are
    /// piece B). A kind the catalog does not hold is refused too.
    pub(crate) fn get(&self, kind: &str) -> Result<&DynAir<'_>, String> {
        if R2_INSTANCE_KINDS.contains(&kind) {
            return Err(format!(
                "route 2: {kind} is an instance kind: no catalog body (CPU: D10; REGISTER, PAGE_*: \
                 piece B)"
            ));
        }
        let &i = self
            .by_kind
            .get(kind)
            .ok_or_else(|| format!("route 2: kind {kind} has no canonical AIR"))?;
        self.airs
            .air_refs()
            .get(i)
            .copied()
            .ok_or_else(|| format!("route 2: kind {kind}'s catalog index"))
    }

    /// The catalog's kinds.
    pub(crate) fn kinds(&self) -> impl Iterator<Item = &str> {
        self.by_kind.keys().map(String::as_str)
    }
}

/// Kinds whose AIR carries a per-block INSTANCE constant, not checked by [`r2_kind_air_check`]:
/// CPU (`ts_base` in its bus constants: D10, [`r2_cpu_instance_delta`]), REGISTER
/// (`final_pc_ts` in its bus constants) and the page tables (base and size in the AIR's
/// constants): D10 for these is piece B (8t). Named so a fixed program refuses them by name.
pub(crate) const R2_INSTANCE_KINDS: [&str; 5] = ["CPU", "REGISTER", "PAGE_W", "PAGE_Z", "PAGE_P"];

/// The release shape table the group emitter takes its shapes from: set on the key path's walk,
/// in production.
#[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
pub(crate) mod s2 {
    thread_local! {
        pub(crate) static SHAPES: std::cell::Cell<Option<&'static super::lean_plan::ShapeTable>> =
            const { std::cell::Cell::new(None) };
    }
}

/// [`canonical_kind_airs`]' cache key: the options and the format (Debug renderings of two
/// verifier-side constants) and the ELF's digest.
type KindAirsKey = (String, String, Commitment);

static KIND_AIRS: std::sync::LazyLock<
    Mutex<std::collections::HashMap<KindAirsKey, Arc<KindAirs>>>,
> = std::sync::LazyLock::new(Default::default);

/// [`KindAirs`] for (`opts`, `format`, the ELF), cached per process on (options incl. format,
/// ELF digest). `decoded` is the frame's DECODE of `program` (its digest is the key's).
pub(crate) fn canonical_kind_airs(
    program: crate::block_whir::BlockProgram<'_>,
    decoded: &Arc<crate::tables::decode::Decoded>,
    opts: &crate::ProofOptions,
    format: &BlockFormat,
) -> Result<Arc<KindAirs>, String> {
    let key = (
        format!("{opts:?}"),
        format!("{format:?}"),
        *decoded.elf_digest(),
    );
    // Review R-ROUTE2-KINDAIRS L5: a test's thread-local AIR mutator is not in the key, so such
    // a catalog is neither read from nor written to the process cache.
    #[cfg(test)]
    let cacheable = crate::LOCAL_BYTES_INTERACTIONS_FOR_TEST.with(|c| c.borrow().is_none())
        && !crate::call_tables::CALL_TABLES_UNCHECKED.with(std::cell::Cell::get)
        && !crate::SHIFTED_HALT_FOR_TEST.with(std::cell::Cell::get);
    #[cfg(not(test))]
    let cacheable = true;
    // Review R-ROUTE2-GOV (panic guard, the lead's check 2): governance must be a pure function
    // of its inputs, never of process history, so a poisoned lock is recovered (its entries are
    // complete values, inserted whole; the lock is never held while a catalog is built).
    if cacheable
        && let Some(hit) = KIND_AIRS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key)
    {
        return Ok(hit.clone());
    }
    let airs = catalog_airs(program, decoded, opts, format, 1)?;
    let mut by_kind = std::collections::BTreeMap::new();
    for (i, air) in airs.air_refs().iter().enumerate() {
        by_kind
            .entry(crate::block_whir::slot_plan::kind_of(air.name()))
            .or_insert(i);
    }
    let kinds = Arc::new(KindAirs { airs, by_kind });
    if cacheable {
        // The first catalog cached for the key wins (two threads that missed together return the
        // same one).
        return Ok(KIND_AIRS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entry(key)
            .or_insert(kinds)
            .clone());
    }
    Ok(kinds)
}

/// The catalog block's AIRs at `n` tables of every chunked, word and landed call kind and of
/// LOCAL_BYTES (`n` = 1 for [`canonical_kind_airs`]; tests take `n` = 2 for instances), no page,
/// by the verifier's own builder.
fn catalog_airs(
    program: crate::block_whir::BlockProgram<'_>,
    decoded: &Arc<crate::tables::decode::Decoded>,
    opts: &crate::ProofOptions,
    format: &BlockFormat,
    n: usize,
) -> Result<crate::VmAirs, String> {
    let counts = crate::TableCounts {
        cpu: n,
        lt: n,
        memw: 0,
        memw_aligned: 0,
        load: 0,
        mul: n,
        dvrm: n,
        shift: n,
        branch: n,
        memw_register: n,
        eq: n,
        bytewise: n,
        store: 0,
        cpu32: n,
        keccak: n,
        keccak_rnd: n,
        ecsm: 0,
        ecdas: n,
        hint: 0,
        copy: n,
        blake3: 0,
        is_wh: 0,
        ecrec: n,
    };
    let parsed = program
        .parse()
        .map_err(|e| format!("route 2 kind AIRs: {e:?}"))?;
    let program = parsed.as_ref();
    let inputs = crate::BlockAirInputs::new(opts, program, vec![1 << SLOT_CPU_ROWS_LOG; n], &[])
        .map_err(|e| format!("route 2 kind AIRs: {e:?}"))?
        .with_decoded(decoded.clone());
    let mut airs = crate::block_airs(
        program,
        opts,
        &counts,
        &inputs,
        format.keccak_rnd,
        format.ecdas,
    );
    airs.with_word_memory_at(opts, [n; 7], &[], format.page_run_log2)
        .map_err(|e| format!("route 2 kind AIRs: {e:?}"))?;
    let calls: Vec<(crate::call_tables::CallTable, usize)> = crate::call_tables::CallTable::ALL
        .iter()
        .filter(|k| crate::call_tables::caps_of(**k).is_some())
        .map(|&k| (k, n))
        .collect();
    airs.with_call_tables(opts, &calls)
        .map_err(|e| format!("route 2 kind AIRs: {e:?}"))?;
    airs.with_local_bytes(opts, n);
    Ok(airs)
}

/// The catalog block's CPU height in rows (log): any admitted height; the canonical CPU body is
/// D10's (`ts_base` 0), never this table's.
const SLOT_CPU_ROWS_LOG: usize = crate::block_whir::slot_plan::SLOT_CPU_VARS;

/// Route 2, piece A (8t A.1), THE EMISSION CHECK: table `inst` at (`width`, `vars`) is its kind's
/// canonical AIR `canon` at the same shape: one compiled body ([`r2_same_body`]), the same bus
/// (interaction count, bus ids, numerators and elements, terms AND constants), the same
/// preprocessed count and the same table digest at the table's height
/// ([`stark::multilinear_block::table_digest`]: what the local lookups read of a table; FRONT M1
/// reads local digests per (kind, height) from this check). A named refusal otherwise.
pub(crate) fn r2_kind_air_check<'a>(
    canon: &'a DynAir<'a>,
    inst: &'a DynAir<'a>,
    width: usize,
    vars: usize,
) -> Result<(), String> {
    type T = crypto::fiat_shamir::default_transcript::DefaultTranscript<
        GoldilocksExtension,
        crypto::fiat_shamir::transcript_hash::Blake3StdTranscriptHash,
    >;
    let kind = crate::block_whir::slot_plan::kind_of(inst.name());
    let refuse = |what: &str| {
        Err(format!(
            "route 2: {} is not its kind {kind}'s canonical AIR ({what}; C4: refuse at admission)",
            inst.name()
        ))
    };
    if crate::block_whir::slot_plan::kind_of(canon.name()) != kind {
        return refuse("another kind");
    }
    let moved = r2_kind_moved;
    // Review R-ROUTE2-KINDAIRS (b): the declared trace layout (main width and the rest), not
    // only the frame's width both sides are built at.
    let mut inst_layout = stark::traits::AIR::trace_layout(inst);
    if moved(R2KindMutant::TraceLayout) {
        inst_layout.0 += 1;
    }
    if stark::traits::AIR::trace_layout(canon) != inst_layout {
        return refuse("trace layout");
    }
    let built = |air: &'a DynAir<'a>| Shapes::build(&[air], &[(width, vars)], &[0]);
    let (c, i) = (built(canon)?, built(inst)?);
    if !r2_same_body(&c, &i) {
        return refuse("constraint program");
    }
    // Review R-ROUTE2-KINDAIRS L2: the fixed program compiles the body at the kind's capacity:
    // equal there too.
    if let Some(cap) = super::route2_phase_c::kind_capacity(&kind).filter(|&cap| cap != vars) {
        let at_cap = |air: &'a DynAir<'a>| Shapes::build(&[air], &[(width, cap)], &[0]);
        if !r2_same_body(&at_cap(canon)?, &at_cap(inst)?) {
            return refuse("constraint program at the kind's capacity");
        }
    }
    let (cb, ib) = (&c.buses[0], &i.buses[0]);
    let same_affine = |x: &multilinear::logup::Affine<GoldilocksExtension>,
                       y: &multilinear::logup::Affine<GoldilocksExtension>| {
        x.terms() == y.terms() && x.constant_term() == y.constant_term()
    };
    if cb.len() != ib.len()
        || cb.iter().zip(ib).any(|(x, y)| {
            x.bus_id != y.bus_id
                || !same_affine(&x.numerator, &y.numerator)
                || x.elements.len() != y.elements.len()
                || x.elements
                    .iter()
                    .zip(&y.elements)
                    .any(|(a, b)| !same_affine(a, b))
        })
    {
        return refuse("bus interactions");
    }
    let pre = |a: &DynAir<'_>| {
        if a.is_preprocessed() {
            a.num_precomputed_columns()
        } else {
            0
        }
    };
    // Review R-ROUTE2-KINDAIRS L3: the body already compares the layout's preprocessed count;
    // kept as a named defence on the AIR's declared count (the table digest's input).
    if pre(canon) != pre(inst) + usize::from(moved(R2KindMutant::PreCount)) {
        return refuse("preprocessed count");
    }
    let digest = |a: &DynAir<'_>, vars: usize| {
        stark::multilinear_block::table_digest::<GoldilocksExtension, T>(
            vars,
            width,
            pre(a),
            a.bus_interactions(),
        )
    };
    let inst_vars = vars + usize::from(moved(R2KindMutant::DigestHeight));
    if digest(canon, vars) != digest(inst, inst_vars) {
        return refuse("table digest");
    }
    Ok(())
}

/// The emission check over a block: every table of the frame whose kind is not an instance kind
/// ([`R2_INSTANCE_KINDS`]) has a canonical AIR and is it ([`r2_kind_air_check`]).
///
/// The tables are checked on the plan's threads ([`on_plan_threads`]): each check reads only its
/// table and its kind's AIR, and the first refusal in table order is the one returned, so the
/// verdict and its reason are the serial loop's.
pub(crate) fn r2_check_kind_airs(frame: &BlockFrame, kinds: &KindAirs) -> Result<(), String> {
    let refs = frame.airs.air_refs();
    let check = |t: usize| -> Result<(), String> {
        let air = refs[t];
        let kind = crate::block_whir::slot_plan::kind_of(air.name());
        if R2_INSTANCE_KINDS.contains(&kind.as_str()) {
            return Ok(());
        }
        let canon = kinds
            .get(&kind)
            .map_err(|e| format!("{e} (table {t}; C4: refuse at admission)"))?;
        let (width, vars) = frame.shapes[t];
        r2_kind_air_check(canon, air, width, vars)
    };
    on_plan_threads(refs.len(), |t| Ok(check(t)))?
        .into_iter()
        .collect()
}

/// Route 2, D12.2 (review R-ROUTE2-FRONT M1): group `g`'s local digest suffix is at data shape
/// ([`super::route2_digests`]): a local group (F, the last K) of the bounded front under the slot
/// iteration. One predicate, the leaf's and the packer's.
fn r2_local_digest_scope(plan: &WhirBlockPlan, g: usize) -> bool {
    let replace = plan.route2_leaf.as_ref().is_some_and(|r| r.replace);
    plan.r2_front() && (plan.local_classes(g).is_some() || replace) && r2_local_capable(plan, g)
}

/// D12 / D12.3b: group `g` runs the local argue at data shape (every F group and the last K: the
/// variable groups under the slot iteration; W, P and the fixed classes do not).
fn r2_local_capable(plan: &WhirBlockPlan, g: usize) -> bool {
    // F and the last K only: P is a variable, slot-iterated group with no local slot.
    let class = plan
        .route2_leaf
        .as_ref()
        .and_then(|l| l.classes.chars().nth(g));
    matches!(class, Some('F' | 'K')) && r2_variable_group(plan, g) && r2_slot_iteration(plan, g)
}

/// D12.2: in the REPLACING mode the partition walk's cells (`walk`, `live`) are hinted before the
/// group's local argue (its digest suffix reads them; phase C reuses the same cells): the packer
/// writes them first. One predicate, the leaf's and the packer's.
fn r2_early_walk(plan: &WhirBlockPlan, g: usize) -> bool {
    r2_local_digest_scope(plan, g) && plan.route2_leaf.as_ref().is_some_and(|r| r.replace)
}

/// [`r2_local_digests`]' output: each slot position's digest halves and the walk that reads them.
struct R2LocalDigests {
    by_pos: Vec<[crate::lfm::builder::Felt; super::route2_digests::DIGEST_HALVES]>,
    walk: Vec<crate::lfm::builder::Felt>,
    live: Vec<crate::lfm::builder::Felt>,
    /// The replacing mode: `walk` / `live` are the partition walk's hinted cells (phase C reuses
    /// them) and the suffix replaces the native one. Otherwise (the differential) the plan's walk
    /// as constants, and the data-shape draws are asserted equal to the native ones.
    hinted: bool,
}

/// ★ Route 2, D12.2 (review R-ROUTE2-FRONT M1): group `g`'s local digests at data shape
/// ([`super::route2_digests`]), `None` off [`r2_local_digest_scope`]. Per slot position of the
/// group's slot list ([`r2_typed_parts`]): a non-CPU kind's digests per admitted height
/// (`kind_lo..=kind_capacity`) from its canonical AIR ([`canonical_kind_airs`], at the list's
/// width), selected by B1's height cells; CPU's in-circuit from D10's canonical AIR and the
/// slot's `ts_base` cell. The walk: hinted here in the replacing mode ([`r2_early_walk`];
/// `push_walk_words`' order), the plan's constants in the differential. Emission check (the
/// per-block consumer, fail closed): every member's native digest is its slot's selection at
/// its height (CPU: at its `ts_base`).
#[allow(clippy::too_many_arguments)]
fn r2_local_digests<'a>(
    b: &mut LfmBuilder,
    plan: &'a WhirBlockPlan,
    front: &LeafFront,
    g: usize,
    refs: &[&'a DynAir<'a>],
    tables: &[usize],
    arena: super::instr::ArenaId,
    at: &mut u32,
    list: &R2ListCell<'a>,
) -> Result<Option<R2LocalDigests>, String> {
    use super::route2_digests::{
        DigestMutation, DigestSlotCells, SlotDigest, cpu_digest_template, emit_slot_digest,
        slot_digest_host,
    };
    type T = multilinear::whir_hash::WhirSponge;
    if !r2_local_digest_scope(plan, g) {
        return Ok(None);
    }
    let leaf = plan.route2_leaf.as_ref().ok_or("route 2 D12.2: no leaf")?;
    let kinds = leaf.kinds.as_ref().ok_or("route 2 D12.2: no kind AIRs")?;
    let local = plan
        .local
        .as_ref()
        .ok_or("route 2 D12.2: a block without local lookups (C4: refuse at admission)")?;
    let list = r2_list_once(list, plan, g, refs, tables)?;
    let cells = R2GroupCells::of(plan, front, g, tables.len())?
        .ok_or("route 2 D12.2: no descriptor cells")?;
    let ns = list.records.len();
    let n = list.slot.len();
    if ns == 0 || n == 0 || n > ns || list.positions.len() != ns {
        return Err(format!(
            "route 2 D12.2: group {g}: {n} members over {ns} slots"
        ));
    }
    let hinted = leaf.replace;
    let (walk, live) = if hinted {
        if leaf.carried.get(g).copied().flatten().is_none() || plan.routed(g).is_none() {
            return Err(format!(
                "route 2 D12.2: group {g} is a local group of the replacing mode that is not \
                 carried and routed (its partition walk is the suffix's)"
            ));
        }
        let mut hint_n = |b: &mut LfmBuilder| -> Vec<crate::lfm::builder::Felt> {
            (0..ns)
                .map(|_| {
                    let c = b.hint_felt(arena, *at);
                    *at += 1;
                    c
                })
                .collect()
        };
        let walk = hint_n(b);
        let live = hint_n(b);
        (walk, live)
    } else {
        let order: Vec<usize> = list
            .slot
            .iter()
            .copied()
            .chain((0..ns).filter(|s| !list.slot.contains(s)))
            .collect();
        let walk = order
            .iter()
            .map(|&s| b.felt_const(FE::from(s as u64)))
            .collect();
        let live = (0..ns)
            .map(|i| b.felt_const(FE::from(u64::from(i < n))))
            .collect();
        (walk, live)
    };
    let kinds_of_range = super::route2_descriptor::slots_of(&leaf.classes)?;
    let pre = |a: &DynAir<'_>| {
        if a.is_preprocessed() {
            a.num_precomputed_columns()
        } else {
            0
        }
    };
    // TEST FAULT (feature `r2-fault`, prototype only; must not exist in any PR):
    // `local-digest-height[-noassert]`: the first member whose kind has two admitted heights
    // selects the next height's digest.
    #[cfg(feature = "r2-fault")]
    let fault_slot: Option<usize> = super::route2_open::r2_fault_word()
        .filter(|w| w.starts_with("local-digest-height"))
        .and_then(|_| {
            list.slot.iter().copied().find(|&s| {
                let kind = crate::block_whir::slot_plan::RECORD_KINDS
                    [kinds_of_range[list.records[s]].1 as usize];
                kind != "CPU"
                    && super::route2_phase_c::kind_capacity(kind)
                        .is_some_and(|c| c > super::route2_phase_c::kind_lo(kind))
            })
        });
    #[cfg(not(feature = "r2-fault"))]
    let fault_slot: Option<usize> = None;
    let mut memo: std::collections::HashMap<&'static str, SlotDigest> = Default::default();
    let mut sources: Vec<SlotDigest> = Vec::with_capacity(ns);
    let mut by_pos = Vec::with_capacity(ns);
    for s in 0..ns {
        let rec = list.records[s];
        let kind: &'static str = crate::block_whir::slot_plan::RECORD_KINDS[kinds_of_range
            .get(rec)
            .ok_or("route 2 D12.2: a record past the slots")?
            .1
            as usize];
        let width = list.cap_owned.layouts[s].slot_of().len();
        let d = match memo.get(kind) {
            Some(d) => d.clone(),
            None => {
                let d = if kind == "CPU" {
                    let airs = leaf
                        .cpu_d10
                        .as_ref()
                        .ok_or("route 2 D12.2: a CPU slot without D10's canonical CPU")?;
                    cpu_digest_template(
                        airs[0].bus_interactions(),
                        airs[1].bus_interactions(),
                        width,
                        pre(&*airs[0]),
                        crate::tables::cpu::TIMESTAMP_STRIDE,
                    )?
                } else {
                    let canon = kinds.get(kind)?;
                    let cap = super::route2_phase_c::kind_capacity(kind)
                        .ok_or_else(|| format!("route 2 D12.2: kind {kind} has no capacity"))?;
                    let lo = super::route2_phase_c::kind_lo(kind);
                    SlotDigest::ByHeight(
                        (lo..=cap)
                            .map(|h| {
                                (
                                    h,
                                    stark::multilinear_block::table_digest::<GoldilocksExtension, T>(
                                        h,
                                        width,
                                        pre(canon),
                                        canon.bus_interactions(),
                                    ),
                                )
                            })
                            .collect(),
                    )
                };
                memo.insert(kind, d.clone());
                d
            }
        };
        let sc = cells
            .slots
            .get(list.positions[s])
            .ok_or("route 2 D12.2: a slot position past the descriptor's")?;
        let ts = if kind == "CPU" {
            front
                .r2_ts
                .as_ref()
                .and_then(|t| t.get(rec).copied().flatten())
        } else {
            None
        };
        let mutation = if fault_slot == Some(s) {
            eprintln!(
                "R2FAULT local-digest-height: group {g} slot {s} ({kind}) reads the next height"
            );
            DigestMutation::OtherHeight
        } else {
            DigestMutation::Honest
        };
        by_pos.push(emit_slot_digest(
            b,
            &d,
            &DigestSlotCells {
                presence: sc.presence,
                height: sc.height,
                unary: &sc.unary,
                ts,
            },
            mutation,
        )?);
        sources.push(d);
    }
    // The per-block consumer: each member's native digest is its slot's selection (a group with
    // no local argue absorbs no digest natively: its speculative local transcript is discarded).
    let cpu_rows = r2_cpu_rows(plan, refs)?;
    let start = plan.group_start(g);
    let checked: &[usize] = if plan.local_classes(g).is_some() {
        tables
    } else {
        &[]
    };
    for (m, &t) in checked.iter().enumerate() {
        let s = list.slot[m];
        let h = plan.frame.shapes[t].1;
        let ts = r2_cpu_ts_host(&cpu_rows, list.records[s]);
        let want = local
            .digests
            .get(start + m)
            .ok_or("route 2 D12.2: a member past the plan's digests")?;
        if slot_digest_host::<T>(&sources[s], h, ts).as_ref() != Some(want) {
            return Err(format!(
                "route 2 D12.2: group {g} member {m} ({}) at 2^{h}: its digest is not its slot's \
                 kind's at that height (C4: refuse at admission)",
                refs[t].name()
            ));
        }
    }
    Ok(Some(R2LocalDigests {
        by_pos,
        walk,
        live,
        hinted,
    }))
}

/// Each local member has one tree. First-fit may place all of them in the same bin.
fn r2_local_caps(units: usize, k_cap: usize) -> super::route2_routing::RouteCaps {
    super::route2_routing::RouteCaps {
        units,
        bins: units,
        trees: units,
        draws: 1,
        coords: 0,
        chunks: 1,
        slots: k_cap,
        stair: None,
    }
}

/// The native local argue's outputs mapped to slots, followed by ladders in first-fit bin order.
fn push_r2_local_words(
    words: &mut Vec<LfmWord>,
    argue: Option<&stark::multilinear_table::batched::LocalArgue<GoldilocksExtension>>,
    shape: &R2LocalUnitShape,
) -> Result<(), String> {
    let u_cap = shape.lslots.len();
    let (outs, ladders) = argue.map_or((&[][..], &[][..]), |a| (&a.bus_outputs[..], &a.gkr[..]));
    if outs.len() != shape.unit_of.len() || ladders.len() != shape.native_bins {
        return Err(format!(
            "route 2 D12.3: the native local argue carries {} outputs and {} ladders for {} local \
             members",
            outs.len(),
            ladders.len(),
            shape.unit_of.len()
        ));
    }
    let mut outputs = vec![(FEE::zero(), FEE::zero()); u_cap];
    for (j, &u) in shape.unit_of.iter().enumerate() {
        outputs[u] = outs[j];
    }
    // TEST FAULT (D12.3a, feature `r2-fault`; must not exist in any PR):
    // `local-absent-output[-noassert|-nobalance]`: the first ABSENT unit's output p is one.
    #[cfg(feature = "r2-fault")]
    if super::route2_open::r2_fault_word().is_some_and(|w| w.starts_with("local-absent-output")) {
        match (0..u_cap).find(|u| !shape.unit_of.contains(u)) {
            Some(u) => {
                eprintln!("R2FAULT local-absent-output: absent local unit {u}'s output p is one");
                outputs[u].0 = FEE::one();
            }
            None => eprintln!("R2FAULT local-absent-output: every local unit present (vacuous)"),
        }
    }
    super::route2_routing::push_routed_words(
        words,
        &outputs,
        ladders,
        r2_local_caps(u_cap, shape.k_cap),
    )
}

/// ★ Route 2, D12.3a (the replacing mode): group `g`'s LOCAL ARGUE at data shape, replacing the
/// native local ladders on its local transcript `own` (right after `z_g, α_g`, D12.2): the
/// local units' wires hinted in [`push_r2_local_words`]' layout; an ABSENT unit's output asserted
/// zero (class (a): canonical dead data). First-fit over the authenticated slot heights
/// derives the native route. THE LOCAL BALANCE
/// `Σ_u p_u / (q_u + 1 − presence_u) = 0` (an absent unit's share `0 / 1`); the local state after
/// the stream (its dual state collapsed) for the fork. Returns that state, each table's local
/// claim (a local member's from its unit, its point cut at the native tree's variables: per
/// block, phase C's local split) and the unit count.
#[allow(clippy::too_many_arguments)]
fn emit_r2_local_stream(
    b: &mut LfmBuilder,
    plan: &WhirBlockPlan,
    g: usize,
    lu: &R2LocalUnits,
    own: &mut WhirTranscript,
    arena: super::instr::ArenaId,
    at: &mut u32,
) -> Result<R2LocalStreamOut, String> {
    use super::route2_routing::{RouteMutation, RoutedMember, emit_local_first_fit};
    // Review R-ROUTE2-BYPOS M2: ONE path for every local-capable group, with or without a local
    // table: nothing here reads the block's native local classes (the per-table claims and the
    // native member lists are gone; `unit_of` / `tree_vars` stay emission checks of
    // [`r2_local_unit_shape`] and feed no instruction).
    let u_cap = lu.presence.len();
    let k_cap = lu.k_cap;
    if u_cap == 0 {
        return Err(format!("route 2 D12.3: group {g}: no local unit"));
    }
    let zero = b.felt_const(FE::zero());
    let one = b.felt_const(FE::one());
    let zero_e = b.ext_const(&FEE::zero());
    let one_e = b.ext_const(&FEE::one());
    let caps = r2_local_caps(u_cap, k_cap);
    let bin_log_cells = batched_cap(&plan.frame.config)?.bin_log_cells;
    let (heads, leaf_at) = emit_local_first_fit(b, &lu.presence, &lu.unary, bin_log_cells, caps);
    let (outputs, bins) = super::route2_routing::hint_routed_wires(b, arena, at, heads, caps);
    #[cfg(feature = "r2-fault")]
    let word = super::route2_open::r2_fault_word();
    #[cfg(feature = "r2-fault")]
    let (canonical, balance) = (
        !matches!(
            word.as_deref(),
            Some("local-absent-output-noassert" | "local-absent-output-nobalance")
        ),
        word.as_deref() != Some("local-absent-output-nobalance"),
    );
    #[cfg(not(feature = "r2-fault"))]
    let (canonical, balance) = (true, true);
    let mut absent = Vec::with_capacity(u_cap);
    for u in 0..u_cap {
        let a = b.sub(one, lu.presence[u]);
        if canonical {
            for v in [outputs[u].0, outputs[u].1] {
                let d = b.emul_base(v, a);
                b.assert_eq_ext(d, zero_e);
            }
        }
        absent.push(a);
    }
    let members: Vec<RoutedMember> = (0..u_cap)
        .map(|u| RoutedMember {
            present: lu.presence[u],
            slot: b.felt_const(FE::from(lu.records[u] as u64)),
            chunks: vec![lu.presence[u]],
            leaf_at: vec![leaf_at[u]],
            draw_at: Vec::new(),
        })
        .collect();
    // D12.3b: bin 0 is live iff the group has a local table (`any_local`); with every unit absent
    // the stream executes and its transcript is discarded (the fork absorbs it iff `any_local`).
    let (claims_u, dual) = super::route2_routing::emit_routed_stream_entry(
        b,
        own,
        &outputs,
        &bins,
        &members,
        RouteMutation::Honest,
        &super::route2_routing::StreamEntry {
            first_live: Some(lu.any),
            prefix: None,
            positions_only: false,
        },
    );
    // The local balance over every unit (an absent unit's share is 0 / 1).
    let mut sum = zero_e;
    for (u, &(p, q)) in outputs.iter().enumerate() {
        let a = b.emul_base(one_e, absent[u]);
        let qa = b.eadd(q, a);
        let share = emit_share(b, p, qa);
        sum = b.eadd(sum, share);
    }
    if balance && !local_fault!(NoLocalBalance) {
        b.assert_eq_ext(sum, zero_e);
    }
    // The local argue's binding state, one node wide, as the group's fork absorbs it
    // (`own.binding_state()` on the host: 40 bytes under `blake2b-320`).
    let mut after = dual.collapse(b);
    let state = after.state_digest_wide(b);
    // D12.4: the local pairs BY LIST POSITION (no per-table map): unit u's claim at position
    // lslots[u], its interaction coordinates (the kind's bits) and its rows over the slot body's
    // capacity masked by the slot's height unary, every value times the unit's presence.
    #[cfg(feature = "r2-fault")]
    let any_print = u8::from(plan.local_classes(g).is_some());
    #[cfg(not(feature = "r2-fault"))]
    let any_print = 0u8;
    let by_pos = r2_local_pairs_by_pos(b, g, &claims_u, lu, (zero, one, zero_e, one_e), any_print)?;
    Ok(R2LocalStreamOut {
        state,
        units: u_cap,
        by_pos,
    })
}

/// D12.4: the local pairs BY LIST POSITION from the local stream's unit claims `claims_u` (one a
/// unit): unit `u`'s pair at position `lslots[u]`, its interaction coordinates (the kind's `bits`)
/// and its rows over the slot body's capacity masked by the slot's height unary, every value times
/// the unit's presence. ONE function: [`emit_r2_local_stream`] and the by-position fixture (review
/// R-ROUTE2-BYPOS M1). `consts` = the builder's (0, 1) felts and (0, 1) exts; `any_print` only
/// labels the test faults' lines.
fn r2_local_pairs_by_pos(
    b: &mut LfmBuilder,
    g: usize,
    claims_u: &[super::route2_routing::MemberClaim],
    lu: &R2LocalUnits,
    consts: (
        crate::lfm::builder::Felt,
        crate::lfm::builder::Felt,
        Ext,
        Ext,
    ),
    any_print: u8,
) -> Result<Vec<Option<super::route2_phase_c::LocalPos>>, String> {
    #[cfg(not(feature = "r2-fault"))]
    let _ = any_print;
    let (zero, one, zero_e, one_e) = consts;
    #[cfg(not(feature = "r2-fault"))]
    let _ = one_e;
    let u_cap = lu.presence.len();
    if [
        lu.lslots.len(),
        lu.bits.len(),
        lu.caps.len(),
        lu.row_unary.len(),
    ] != [u_cap; 4]
        || lu.lslots.iter().any(|&s| s >= lu.ns)
    {
        return Err(format!("route 2 D12.4: group {g}: local unit shapes"));
    }
    if claims_u.len() != u_cap {
        return Err(format!(
            "route 2 D12.4: group {g}: {} unit claims for {u_cap} units",
            claims_u.len()
        ));
    }
    let mut by_pos: Vec<Option<super::route2_phase_c::LocalPos>> = vec![None; lu.ns];
    for u in 0..u_cap {
        let c = &claims_u[u];
        let (kl, cap, pr) = (lu.bits[u], lu.caps[u], lu.presence[u]);
        if !c.combine.is_empty() || c.point.len() < kl + cap || lu.row_unary[u].len() != cap {
            return Err(format!(
                "route 2 D12.4: group {g}: unit {u}'s claim has {} coordinates for {kl} + {cap}",
                c.point.len()
            ));
        }
        // TEST FAULTS (feature `r2-fault`; must not exist in any PR; review R-ROUTE2-BYPOS M1 /
        // L1, the lead's condition (2)): on unit 0, `local-split-off-by-one` reads the interaction
        // coordinates one further on (`point[1..kl + 1]`, rows from `kl + 1`: lengths kept, the
        // coordinate past the point zero) and `local-rows-mask-short` masks the rows by `[h - 1 >
        // j]`: each changes a PRESENT unit's pair, level 1 must refuse (barrier: phase C's rebuilt
        // = residual; the `-noassert` twins drop that assert and must PROVE: it is the only
        // barrier). `local-rows-mask-long` masks by `[h + 1 > j]` (must PROVE: the claim's
        // rows past the height are zero, the long side of the mask is redundant).
        #[cfg(feature = "r2-fault")]
        let (shift, mask_shift): (usize, i64) = match super::route2_open::r2_fault_word().as_deref()
        {
            Some("local-split-off-by-one" | "local-split-off-by-one-noassert") if u == 0 => (1, 0),
            Some("local-rows-mask-short" | "local-rows-mask-short-noassert") if u == 0 => (0, 1),
            Some("local-rows-mask-long") if u == 0 => (0, -1),
            _ => (0, 0),
        };
        #[cfg(not(feature = "r2-fault"))]
        let (shift, mask_shift): (usize, i64) = (0, 0);
        #[cfg(feature = "r2-fault")]
        if (shift, mask_shift) != (0, 0) {
            eprintln!(
                "R2FAULT {}: group {g} local unit {u} (split at {}, mask [h {} > j]; any_local {}, \
                 present local units {})",
                super::route2_open::r2_fault_word().unwrap_or_default(),
                kl + shift,
                match mask_shift {
                    1 => "- 1",
                    -1 => "+ 1",
                    _ => "+ 0",
                },
                any_print,
                lu.unit_of.len()
            );
        }
        let coord = |i: usize| c.point.get(i).copied().unwrap_or(zero_e);
        let interaction: Vec<Ext> = (0..kl).map(|i| b.emul_base(coord(i + shift), pr)).collect();
        let mask = |j: usize| -> crate::lfm::builder::Felt {
            match mask_shift {
                0 => lu.row_unary[u][j],
                // [h - 1 > j] = [h > j + 1]
                1 => lu.row_unary[u].get(j + 1).copied().unwrap_or(zero),
                // [h + 1 > j] = [h > j - 1], and 1 at j = 0
                _ => j.checked_sub(1).map_or(one, |i| lu.row_unary[u][i]),
            }
        };
        let rows: Vec<Ext> = (0..cap)
            .map(|j| b.emul_base(coord(kl + shift + j), mask(j)))
            .collect();
        let p = b.emul_base(c.p, pr);
        let q = b.emul_base(c.q, pr);
        // TEST FAULT (feature `r2-fault`; must not exist in any PR; review R-ROUTE2-LOCALARGUE
        // L1): `local-stream-claim-bump` adds one to unit 0's stream claim p (a present unit in a
        // group with a local table) before phase C reads it: level 1 must refuse.
        #[cfg(feature = "r2-fault")]
        let p = if u == 0
            && super::route2_open::r2_fault_word().as_deref() == Some("local-stream-claim-bump")
        {
            eprintln!(
                "R2FAULT local-stream-claim-bump: group {g} local unit {u} p + 1 (any_local {})",
                any_print
            );
            let one = b.ext_const(&FEE::one());
            b.eadd(p, one)
        } else {
            p
        };
        by_pos[lu.lslots[u]] = Some(super::route2_phase_c::LocalPos {
            interaction,
            rows,
            p,
            q,
        });
    }
    // TEST FAULT (feature `r2-fault`; must not exist in any PR; review R-ROUTE2-BYPOS L1):
    // `local-absent-claim-nonzero` sets every ABSENT unit's by-position p to one (on the host's
    // knowledge of absence: the units no native local member sits at, `unit_of`; fault only): no
    // live step reads an absent position, so level 1 must PROVE. (Its first version took the
    // present units as a prefix and hit LOCAL_BYTES, present after an absent KECCAK_RND.)
    #[cfg(feature = "r2-fault")]
    if super::route2_open::r2_fault_word().as_deref() == Some("local-absent-claim-nonzero") {
        let absent: Vec<usize> = (0..u_cap).filter(|u| !lu.unit_of.contains(u)).collect();
        for &u in &absent {
            if let Some(lp) = by_pos[lu.lslots[u]].as_mut() {
                lp.p = one_e;
            }
        }
        if !absent.is_empty() {
            eprintln!(
                "R2FAULT local-absent-claim-nonzero: group {g} units {absent:?} absent of {u_cap}, \
                 their p set to one (any_local {}, present units {:?})",
                any_print, lu.unit_of
            );
        }
    }
    // TEST FAULT (feature `r2-fault`; must not exist in any PR; D12.4): `local-pos-swap` gives
    // units 0 and 1 (two present KECCAK_RND units of a group with a local table) each other's
    // position: phase C reads a pair at another slot than its unit's: level 1 must refuse.
    #[cfg(feature = "r2-fault")]
    if super::route2_open::r2_fault_word().as_deref() == Some("local-pos-swap")
        && lu.unit_of.len() >= 2
        && lu.unit_of[..2] == [0, 1]
    {
        eprintln!(
            "R2FAULT local-pos-swap: group {g} units 0 and 1 (positions {} and {}) exchanged",
            lu.lslots[0], lu.lslots[1]
        );
        by_pos.swap(lu.lslots[0], lu.lslots[1]);
    }
    Ok(by_pos)
}

/// [`emit_r2_local_stream`]'s output: the local state for the fork, the unit count, and the local
/// pairs by list position (D12.4).
struct R2LocalStreamOut {
    state: super::edsl::WrapDigest,
    units: usize,
    by_pos: Vec<Option<super::route2_phase_c::LocalPos>>,
}

/// D12.1 / D12.3: a local group's LOCAL UNITS over its slot list ([`r2_typed_parts`]): unit `u`
/// = the `u`-th position whose kind has a local pair (`lmark`: F's KECCAK_RND x3 and
/// LOCAL_BYTES, the last K's KECCAK_RND x5 and LOCAL_BYTES; D2: one unit a bin, B4a's dead-able
/// slots), its presence B1's cell, its tree height in unary `[h + b > i]` (`2·K_cap` cells) from
/// the slot's height cells and its kind's local interaction bits `b`, `K_cap = ceil((cap + b) /
/// 2)` over the units. Emission checks (named errors): the native local plan is one unit a bin in
/// local member order, every local member at a local slot in slot order (`unit_of`, increasing),
/// its tree `h + b` variables (`tree_vars`, the native local claim's length: per block).
struct R2LocalUnits {
    /// D12.3b (the lead's condition 1): `any_local` = LOCAL_BYTES' presence, with the structural
    /// facts asserted: the KECCAK_RND units fill as a prefix and LOCAL_BYTES is present iff the
    /// first KECCAK_RND is (so `any_local` is the OR of every local slot's presence).
    any: crate::lfm::builder::Felt,
    presence: Vec<crate::lfm::builder::Felt>,
    unary: Vec<Vec<crate::lfm::builder::Felt>>,
    /// Per unit: its B1 record.
    records: Vec<usize>,
    /// Per local member `j` (the native local class's member order): its unit.
    unit_of: Vec<usize>,
    /// Per local member `j`: its native tree's variables.
    tree_vars: Vec<usize>,
    k_cap: usize,
    /// D12.4: per unit its list position, its kind's local bits, its slot body's capacity and
    /// the slot's height unary `[h > j]` (B1's cells, `j < cap`); the list's length.
    lslots: Vec<usize>,
    bits: Vec<usize>,
    caps: Vec<usize>,
    row_unary: Vec<Vec<crate::lfm::builder::Felt>>,
    ns: usize,
}

#[allow(clippy::too_many_arguments)]
fn r2_local_units<'a>(
    b: &mut LfmBuilder,
    plan: &'a WhirBlockPlan,
    front: &LeafFront,
    g: usize,
    refs: &[&'a DynAir<'a>],
    tables: &[usize],
    classes: Option<&GroupClasses>,
    list: &R2ListCell<'a>,
) -> Result<R2LocalUnits, String> {
    let cells = R2GroupCells::of(plan, front, g, tables.len())?
        .ok_or("route 2 D12: no descriptor cells")?;
    let shape = r2_local_unit_shape(plan, g, refs, tables, classes, list)?;
    let zero = b.felt_const(FE::zero());
    let mut presence = Vec::with_capacity(shape.lslots.len());
    let mut unary = Vec::with_capacity(shape.lslots.len());
    let mut row_unary = Vec::with_capacity(shape.lslots.len());
    for (u, &pos) in shape.positions.iter().enumerate() {
        let slot_cells = cells
            .slots
            .get(pos)
            .ok_or("route 2 D12: a local unit past the descriptor's slots")?;
        if slot_cells.unary.len() < shape.caps[u] {
            return Err(format!(
                "route 2 D12.4: unit {u}'s height cells ({}) under its capacity {}",
                slot_cells.unary.len(),
                shape.caps[u]
            ));
        }
        row_unary.push(slot_cells.unary[..shape.caps[u]].to_vec());
        let p = slot_cells.presence;
        let bs = shape.bits[u];
        presence.push(p);
        unary.push(
            (0..2 * shape.k_cap)
                .map(|i| match i.checked_sub(bs) {
                    None => p,
                    Some(r) => slot_cells.unary.get(r).copied().unwrap_or(zero),
                })
                .collect(),
        );
    }
    let u_cap = presence.len();
    if u_cap < 2
        || shape.kinds[u_cap - 1] != "LOCAL_BYTES"
        || shape.kinds[..u_cap - 1].iter().any(|k| *k != "KECCAK_RND")
    {
        return Err(format!(
            "route 2 D12.3: group {g}'s local units are {:?}, not KECCAK_RND x n then LOCAL_BYTES",
            shape.kinds
        ));
    }
    // TEST FAULT (D12.3b condition 4; must not exist in any PR): `local-presence-move-nostruct`
    // drops the structural asserts.
    #[cfg(feature = "r2-fault")]
    let structural = !super::route2_open::r2_fault_local_presence().1;
    #[cfg(not(feature = "r2-fault"))]
    let structural = true;
    let any = emit_local_any(b, &presence, structural, structural);
    Ok(R2LocalUnits {
        any,
        presence,
        unary,
        records: shape.records,
        unit_of: shape.unit_of,
        tree_vars: shape.tree_vars,
        k_cap: shape.k_cap,
        lslots: shape.lslots,
        bits: shape.bits,
        caps: shape.caps,
        row_unary,
        ns: shape.ns,
    })
}

/// D12.3b (the lead's condition 1; review R-ROUTE2-LOCALARGUE M2): a group's `any_local` from its
/// local units' presences (`KECCAK_RND x (n - 1)` then LOCAL_BYTES, boolean B1 cells): LOCAL_BYTES'
/// presence, with `prefix` the KECCAK_RND presences asserted non-increasing (the one structural
/// check with its own effect: without it `[0, 1, 0, 0]` gives `any = 0` with a local table
/// present) and `tie` LOCAL_BYTES' presence asserted equal to the first KECCAK_RND's (REDUNDANT,
/// KEPT: the local stream asserts bin 0's liveness = `any`, `route2_routing.rs`
/// `emit_routed_stream_entry`). With both, `any` is the OR of every local presence.
fn emit_local_any(
    b: &mut LfmBuilder,
    presence: &[crate::lfm::builder::Felt],
    prefix: bool,
    tie: bool,
) -> crate::lfm::builder::Felt {
    let _cs = super::builder::census_hook::Scope::new("emit_local_any");
    let n = presence.len();
    assert!(n >= 2, "KECCAK_RND units then LOCAL_BYTES");
    let zero = b.felt_const(FE::zero());
    let one = b.felt_const(FE::one());
    if prefix {
        for u in 0..n - 2 {
            let gap = b.sub(one, presence[u]);
            let bad = b.mul(presence[u + 1], gap);
            b.assert_eq(bad, zero);
        }
    }
    let any = presence[n - 1];
    if tie {
        b.assert_eq(any, presence[0]);
    }
    any
}

/// [`R2LocalUnits`]' shape (the packer's and the leaf's: one function): per unit its list
/// position, its class-range position, its record and its local bits; `unit_of`, `tree_vars`,
/// `K_cap`.
struct R2LocalUnitShape {
    lslots: Vec<usize>,
    kinds: Vec<&'static str>,
    positions: Vec<usize>,
    records: Vec<usize>,
    bits: Vec<usize>,
    unit_of: Vec<usize>,
    native_bins: usize,
    tree_vars: Vec<usize>,
    k_cap: usize,
    caps: Vec<usize>,
    ns: usize,
}

fn r2_local_unit_shape_inner<'a>(
    plan: &'a WhirBlockPlan,
    g: usize,
    refs: &[&'a DynAir<'a>],
    tables: &[usize],
    classes: Option<&GroupClasses>,
    list: &R2ListCell<'a>,
) -> Result<R2LocalUnitShape, String> {
    let list = r2_list_once(list, plan, g, refs, tables)?;
    let (_, lmark) = list.marks();
    let lslots: Vec<usize> = (0..lmark.len()).filter(|&s| lmark[s]).collect();
    let u_cap = lslots.len();
    let leaf = plan.route2_leaf.as_ref().ok_or("route 2 D12: no leaf")?;
    let kinds_of_range = super::route2_descriptor::slots_of(&leaf.classes)?;
    let kinds: Vec<&'static str> = lslots
        .iter()
        .map(|&s| {
            kinds_of_range
                .get(list.records[s])
                .map(|k| crate::block_whir::slot_plan::RECORD_KINDS[k.1 as usize])
        })
        .collect::<Option<_>>()
        .ok_or("route 2 D12: a local unit's record past the slots")?;
    // A group with no local argue (D12.3b): no local member.
    let no_plan;
    let (lplan, lmembers): (Option<&stark::multilinear_table::ArguePlan>, &[usize]) = match classes
    {
        Some(c) => (Some(&c.local.plan), &c.local.members),
        None => {
            no_plan = Vec::new();
            (None, &no_plan)
        }
    };
    if u_cap == 0
        || lplan.is_some_and(|p| !super::route2_admit::local_plan_fits_leaf(p, lmembers.len()))
    {
        return Err(format!(
            "route 2 D12: group {g}'s native local plan is outside the one-tree-per-member route \
             ({} local slots, {} members, bins {:?})",
            u_cap,
            lmembers.len(),
            lplan.map(|p| &p.bins)
        ));
    }
    // Local member j (table lmembers[j]) at unit unit_of[j]; increasing (slot order = native).
    let unit_of: Vec<usize> = lmembers
        .iter()
        .map(|&t| {
            let s = *list.slot.get(t)?;
            lslots.iter().position(|&x| x == s)
        })
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| format!("route 2 D12: group {g}: a local member off the local slots"))?;
    if unit_of.windows(2).any(|w| w[0] >= w[1]) {
        return Err(format!(
            "route 2 D12: group {g}: local members at units {unit_of:?}, not in slot order"
        ));
    }
    let bits: Vec<usize> = lslots
        .iter()
        .map(|&s| super::whir_bus::claim_point_vars(list.class_bus[s].1.len(), 0))
        .collect();
    let mut tree_vars = Vec::with_capacity(unit_of.len());
    for (j, &u) in unit_of.iter().enumerate() {
        let lplan = lplan.ok_or("route 2 D12: a local member without a local plan")?;
        let t = lmembers[j];
        let h = plan.frame.shapes[tables[t]].1;
        if lplan.tree_vars(j) != h + bits[u] {
            return Err(format!(
                "route 2 D12: group {g}: local member {j}'s tree has {} variables, not {h} + {}",
                lplan.tree_vars(j),
                bits[u]
            ));
        }
        tree_vars.push(lplan.tree_vars(j));
    }
    let h_cap = lslots
        .iter()
        .zip(&bits)
        .map(|(&s, &bs)| list.cap_owned.layouts[s].num_vars() + bs)
        .max()
        .unwrap_or(0);
    Ok(R2LocalUnitShape {
        positions: lslots.iter().map(|&s| list.positions[s]).collect(),
        records: lslots.iter().map(|&s| list.records[s]).collect(),
        caps: lslots
            .iter()
            .map(|&s| list.cap_owned.layouts[s].num_vars())
            .collect(),
        ns: list.records.len(),
        lslots,
        kinds,
        bits,
        unit_of,
        native_bins: lplan.map_or(0, |plan| plan.bins.len()),
        tree_vars,
        k_cap: h_cap.div_ceil(2),
    })
}

/// ★ Route 2, D12.1 (the differential, `ZF_R2_LEAF` without `-replace`): group `g`'s LOCAL stream
/// at data shape at a FIXED route, beside the native local argue, from its real entry (the
/// native local transcript right after `z, α`). Unit / bin `u` = the `u`-th local slot of the
/// group's slot list (the positions whose kind has a local pair: F's KECCAK_RND x3 and
/// LOCAL_BYTES, the last K's KECCAK_RND x5 and LOCAL_BYTES; D2: one unit a bin, B4a's dead-able
/// slots), each bin's and position's live bit the slot's presence cell, its tree height in unary
/// `[h + b > i]` from the slot's height cells and its kind's local interaction bits `b`, one
/// chunk (no combine draw), through the reviewed [`super::route2_routing::emit_routed_stream`].
/// Asserts every present slot's claim (point, `p`, `q`) and the post-ladder transcript state equal
/// to native. Emission checks (named errors): the native local plan is one unit a bin in local
/// member order, every local member at a local slot in slot order, its tree height `h + b`, its
/// ladder inside the bin's `K_cap = ceil((cap + b) / 2)` slots. Returns the local slots checked.
fn emit_r2_local_stream_diff(
    b: &mut LfmBuilder,
    plan: &WhirBlockPlan,
    front: &LeafFront,
    g: usize,
    refs: &[&DynAir<'_>],
    tables: &[usize],
    local: &LocalLeaf,
) -> Result<Option<usize>, String> {
    use super::route2_bin::BinSlotWires;
    use super::route2_routing::{RouteMutation, RoutedBin, RoutedMember, RoutedPosition};
    let Some(leaf) = plan.route2_leaf.as_ref() else {
        return Ok(None);
    };
    if leaf.replace || !r2_slot_iteration(plan, g) || plan.routed(g).is_none() {
        return Ok(None);
    }
    let Some((own, store, native)) = local.r2_tap.as_ref() else {
        return Ok(None);
    };
    let lmembers = &local.classes.local.members;
    if store.bus_outputs.len() != lmembers.len()
        || store.gkr.len() != lmembers.len()
        || native.len() != lmembers.len()
    {
        return Err(format!(
            "route 2 D12: group {g}'s native local store is not one unit a member"
        ));
    }
    let lu = r2_local_units(
        b,
        plan,
        front,
        g,
        refs,
        tables,
        Some(&*local.classes),
        &R2ListCell::new(),
    )?;
    let (u_cap, k_cap, unit_of) = (lu.presence.len(), lu.k_cap, &lu.unit_of);
    let member_at = |u: usize| unit_of.iter().position(|&x| x == u);
    let zero = b.felt_const(FE::zero());
    let zero_e = b.ext_const(&FEE::zero());
    let width = 2 * k_cap + 2;
    #[cfg_attr(not(feature = "r2-fault"), allow(unused_mut))]
    let mut outputs = Vec::with_capacity(u_cap);
    let mut bins = Vec::with_capacity(u_cap);
    let mut members = Vec::with_capacity(u_cap);
    for u in 0..u_cap {
        let presence = lu.presence[u];
        let unary = lu.unary[u].clone();
        let j = member_at(u);
        outputs.push(j.map_or((zero_e, zero_e), |j| store.bus_outputs[j]));
        let steps = j.map_or(&[][..], |j| store.gkr[j].as_slice());
        if steps.len() > k_cap {
            return Err(format!(
                "route 2 D12: group {g}: unit {u}'s ladder has {} steps past {k_cap}",
                steps.len()
            ));
        }
        let mut slots = Vec::with_capacity(k_cap);
        for k in 0..k_cap {
            let step = steps.get(k);
            if let Some(st) = step
                && (st.sumcheck.len() != 2 * k
                    || st.sumcheck.iter().any(|r| r.len() > 5)
                    || st.halves.len() > 2)
            {
                return Err(format!(
                    "route 2 D12: group {g}: unit {u} step {k}: {} rounds, {} halves",
                    st.sumcheck.len(),
                    st.halves.len()
                ));
            }
            slots.push(BinSlotWires {
                rounds: (0..2 * k)
                    .map(|r| {
                        let vals = step.map_or(&[][..], |st| st.sumcheck[r].as_slice());
                        core::array::from_fn(|i| vals.get(i).copied().unwrap_or(zero_e))
                    })
                    .collect(),
                stream: (0..2)
                    .map(|h| {
                        step.and_then(|st| st.halves.get(h).copied())
                            .unwrap_or([zero_e; 4])
                    })
                    .collect(),
            });
        }
        bins.push(RoutedBin {
            live: presence,
            positions: vec![RoutedPosition {
                live: presence,
                id: b.felt_const(FE::from(u as u64)),
                unary,
            }],
            slots,
            draws: vec![zero],
        });
        members.push(RoutedMember {
            present: presence,
            slot: b.felt_const(FE::from(lu.records[u] as u64)),
            chunks: vec![presence],
            leaf_at: vec![b.felt_const(FE::from((u * width) as u64))],
            draw_at: Vec::new(),
        });
    }
    // TEST FAULT (D12.1; must not exist in any PR): `local-presence-swap[-noassert]` gives the
    // first ABSENT local unit's bin and position the first unit's presence cell.
    #[cfg(feature = "r2-fault")]
    let drop_asserts = {
        let w = super::route2_open::r2_fault_word();
        if w.as_deref()
            .is_some_and(|w| w.starts_with("local-presence-swap"))
        {
            match (0..u_cap).find(|&u| member_at(u).is_none()) {
                Some(u) => {
                    eprintln!(
                        "R2FAULT local-presence-swap: group {g} unit {u} of {u_cap} reads unit 0's \
                         presence"
                    );
                    let p0 = bins[0].live;
                    bins[u].live = p0;
                    bins[u].positions[0].live = p0;
                    members[u].present = p0;
                    members[u].chunks[0] = p0;
                    // A live tree on zero wires has no execution (a zero denominator, the first
                    // card's -noassert arm): unit 0's outputs, heights and ladder wires go along,
                    // so the bin executes and only the equality to native can refuse it.
                    outputs[u] = outputs[0];
                    bins[u].positions[0].unary = bins[0].positions[0].unary.clone();
                    bins[u].slots = bins[0].slots.clone();
                }
                None => eprintln!(
                    "R2FAULT local-presence-swap: group {g}: every local unit present (vacuous)"
                ),
            }
        }
        if w.as_deref()
            .is_some_and(|w| w.starts_with("local-output-bump"))
        {
            eprintln!(
                "R2FAULT local-output-bump: group {g} unit 0's output p plus one (data copy)"
            );
            let one_e = b.ext_const(&FEE::one());
            outputs[0].0 = b.eadd(outputs[0].0, one_e);
        }
        matches!(
            w.as_deref(),
            Some("local-presence-swap-noassert" | "local-output-bump-noassert")
        )
    };
    #[cfg(not(feature = "r2-fault"))]
    let drop_asserts = false;
    let mut t = own.clone();
    let (claims, dual) = super::route2_routing::emit_routed_stream(
        b,
        &mut t,
        &outputs,
        &bins,
        &members,
        RouteMutation::Honest,
    );
    // TEST FAULT (D12.1; must not exist in any PR): `local-claim-bump[-noassert]` moves the first
    // local member's data-shape claim p by one AFTER the stream (the ladder's own checks pass: the
    // pre-stream arms above are refused by them first), so only the equality to native refuses.
    #[cfg_attr(not(feature = "r2-fault"), allow(unused_mut))]
    let mut claims = claims;
    #[cfg(feature = "r2-fault")]
    if super::route2_open::r2_fault_word()
        .as_deref()
        .is_some_and(|w| w.starts_with("local-claim-bump"))
    {
        eprintln!(
            "R2FAULT local-claim-bump: group {g} unit {}'s claim p plus one",
            unit_of[0]
        );
        let one_e = b.ext_const(&FEE::one());
        let c = &mut claims[unit_of[0]];
        c.p = b.eadd(c.p, one_e);
    }
    #[cfg(feature = "r2-fault")]
    let drop_asserts = drop_asserts
        || super::route2_open::r2_fault_word().as_deref() == Some("local-claim-bump-noassert");
    if drop_asserts {
        return Ok(Some(u_cap));
    }
    for (j, (point, p, q)) in native.iter().enumerate() {
        let c = &claims[unit_of[j]];
        if !c.combine.is_empty() || c.point.len() < point.len() {
            return Err(format!(
                "route 2 D12: group {g}: unit {}'s claim shape",
                unit_of[j]
            ));
        }
        for (x, y) in c.point.iter().zip(point) {
            b.assert_eq_ext(*x, *y);
        }
        b.assert_eq_ext(c.p, *p);
        b.assert_eq_ext(c.q, *q);
    }
    let mut after = dual.collapse(b);
    let got = after.state_digest_wide(b);
    assert_eq!(got.len(), local.state.len(), "two node-width states");
    for (x, y) in got.cells().iter().zip(local.state.cells()) {
        super::edsl::assert_word_eq(b, *x, *y);
    }
    Ok(Some(u_cap))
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
    let _cs = super::builder::census_hook::Scope::new("emit_leaf_group");
    // Lane 134: a ceiling leaf's maskable position runs its verifier with every check gated by
    // the group's presence cell (descriptor-bound, derived by the host from the statement), and
    // its bus shares masked: `(p·n, p·d + 1 − p)`, zero over one when absent, unchanged when
    // present. The prover hints zeros for an absent position's words.
    let gate = match (&front.r2_presence, plan.route2_leaf.as_ref()) {
        (Some(presence), Some(l)) if super::route2_front::maskable_groups(&l.classes)[g] => {
            Some(presence[g])
        }
        _ => None,
    };
    let Some(p) = gate else {
        return emit_leaf_group_inner(b, plan, front, g, checks, at);
    };
    if b.gate().is_some() {
        return Err("route 2 ceiling: a gate inside a gate".into());
    }
    let publics = b.public_count();
    b.set_gate(Some(p));
    let outputs = emit_leaf_group_inner(b, plan, front, g, checks, at);
    b.set_gate(None);
    let outputs = outputs?;
    // Nothing computed at a gated position reaches acceptance but its masked shares: it
    // publishes no word (an emission-time guard).
    if b.public_count() != publics {
        return Err(format!(
            "route 2 ceiling: gated position {g} published a word"
        ));
    }
    Ok(mask_shares(b, p, outputs))
}

/// Lane 134: a gated position's bus shares leave as `(p·n, p·d + 1 − p)`: unchanged when present,
/// zero over one when absent, whatever the absent witness.
pub(crate) fn mask_shares(
    b: &mut LfmBuilder,
    p: super::builder::Felt,
    outputs: Vec<(Ext, Ext)>,
) -> Vec<(Ext, Ext)> {
    let one = b.felt_const(FE::one());
    let omp = b.sub(one, p);
    let ext_one = b.ext_const(&FEE::one());
    let eomp = b.emul_base(ext_one, omp);
    outputs
        .into_iter()
        .map(|(n, d)| {
            let n = b.emul_base(n, p);
            let d = b.emul_base(d, p);
            (n, b.eadd(d, eomp))
        })
        .collect()
}

/// The K / C body's stage marks ([`kc_body::block::BodyProbe`]): the test-only stage marks the
/// pre-port sequence takes after the ladder powers, the local argue, the walk and the commit-time
/// point.
struct KcStages;

impl kc_body::block::BodyProbe<LfmBuilder> for KcStages {
    #[inline(always)]
    fn routed(&mut self, _b: &LfmBuilder) {
        #[cfg(test)]
        stage_marks::mark("routed-cells", _b.emitted());
    }
    #[inline(always)]
    fn local_argued(&mut self, _b: &LfmBuilder) {
        #[cfg(test)]
        stage_marks::mark("local-argue", _b.emitted());
    }
    #[inline(always)]
    fn walked(&mut self, _b: &LfmBuilder) {
        #[cfg(test)]
        stage_marks::mark("walk", _b.emitted());
    }
    #[inline(always)]
    fn ood_point(&mut self, _b: &LfmBuilder) {
        #[cfg(test)]
        stage_marks::mark("ood-point", _b.emitted());
    }
}

/// ★ A K / C group's body inputs from the format and the frame, beyond its shapes, layout and
/// classes (key tag 11): the batched planning; the code's `log_blowup` and the chain's fold word
/// (with the label lane and the layout, every word of its commit prefix,
/// [`stark::multilinear_block::commit_ood_prefix_of`]); its chain shape, every field; its
/// evaluation domain (log size and generator); its round-0 trees' ranges; the local LogUp label
/// and, under local lookups, its tables' digests. The K / C arm ([`super::emit_kc_group`]) reads
/// the format and the frame through this alone, and the classifier writes all of it into the key
/// ([`kc::put_config_in`]), so two groups with equal keys take equal inputs.
#[derive(Clone, Debug)]
pub(crate) struct KcConfigIn {
    pub(crate) planning: BatchedPlanning,
    pub(crate) log_blowup: usize,
    pub(crate) fold_word: u64,
    pub(crate) chain: ChainShape,
    pub(crate) domain: Domain<GoldilocksField>,
    pub(crate) trees: Vec<std::ops::Range<usize>>,
    pub(crate) logup_label: [u8; 32],
    pub(crate) digests: Vec<stark::multilinear_block::TableDigest>,
}

impl WhirBlockPlan {
    /// Group `g`'s [`KcConfigIn`]. `Err` under a per-table argue (no batched planning).
    pub(crate) fn kc_config_in(&self, g: usize) -> Result<KcConfigIn, String> {
        let frame = &self.frame;
        let config = &frame.config;
        let layout = &frame.stack_layouts[g];
        let digests = match (&self.local, self.local_classes(g)) {
            (Some(local), Some(_)) => {
                let start = self.group_start(g);
                local.digests[start..start + self.groups[g].len()].to_vec()
            }
            _ => Vec::new(),
        };
        Ok(KcConfigIn {
            planning: batched_cap(config)?,
            log_blowup: config.log_blowup,
            fold_word: config.fold_word(),
            chain: self.chain_shape(layout.n_stack()),
            domain: frame.domains[g].clone(),
            trees: self.trees(layout),
            logup_label: *stark::multilinear_block::local_logup_label(config),
            digests,
        })
    }
}

/// A pooled request as its row says ([`KcRows`]): the closed prologue's row (`Release`) or a fresh
/// row (`Fresh`).
pub(crate) fn decided<L>(row: Option<u64>, value: L) -> kc_body::ConstUse<L> {
    match row {
        Some(addr) => kc_body::ConstUse::Release(addr, value),
        None => kc_body::ConstUse::Fresh(value),
    }
}

/// ★ A K / C group's pooled constant requests, each decided before its body runs over a closed
/// pool (key tag 13): every request's row in the closed pool (`Some`) or a fresh row (`None`), in
/// the order its body takes them. `fixed[t]`: table `t`'s DAG constants in step order; `own[t]`:
/// its own bus's ids; `global[k]` / `local[k]`: the local classes' buses' ids (empty off local
/// lookups); `chain`: the opening's chain constants run by run (each round's fold factors, slot
/// strides and point factors, then the run's `1`); `codes`: each code constant's word
/// ([`kc_code_words`]) and row. The body passes each as
/// [`kc_body::ConstUse::Release`] / [`kc_body::ConstUse::Fresh`] and the builder asserts the pool
/// agrees ([`super::kc_adapter`]); no request of the body is left to the pool. Under an open pool
/// there are no rows: such a group is not replay-eligible (the admission refuses it) and its
/// requests stay the pool's. A group is admitted only when the closed prologue holds every bus id
/// and every code constant ([`Self::admit`]); its DAG and chain constants may still take fresh
/// rows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct KcRows {
    pub(crate) fixed: Vec<Vec<Option<u64>>>,
    pub(crate) own: Vec<Vec<Option<u64>>>,
    pub(crate) global: Vec<Vec<Option<u64>>>,
    pub(crate) local: Vec<Vec<Option<u64>>>,
    pub(crate) chain: Vec<Option<u64>>,
    pub(crate) codes: Vec<([u64; 4], Option<u64>)>,
}

impl KcRows {
    /// The rows of a group's requests on `b`'s pool: its tables `shapes`, its local classes, its
    /// opening's runs (their constants still undecided) and its ladders' counted slot counts
    /// (`totals`, [`super::whir_batch::counted_totals`]). `None` under an open pool. Without
    /// `with_fixed` the tables' DAG constants are left out (`fixed` empty: the classifier keys
    /// them by digest, `kc::put_rows_keyed`).
    pub(crate) fn of(
        b: &LfmBuilder,
        shapes: &[TableShape<'_>],
        classes: Option<&GroupClasses>,
        runs: &[kc_body::stacked::RunPlan<FE>],
        totals: &[usize],
        with_fixed: bool,
    ) -> Option<Self> {
        use super::word::{base_word, ext_word};
        b.closed_row(base_word(FE::zero()))?;
        let row = |v: &FEE| b.closed_row(ext_word(v)).expect("a closed pool");
        let bus = |bus: &[stark::multilinear_logup::InteractionShape<GoldilocksExtension>]| {
            bus.iter().map(|s| row(&s.bus_id)).collect::<Vec<_>>()
        };
        // Tables of one DAG (same-kind slots) share their rows: compared value by value, cheaper
        // than a pool lookup per constant.
        let mut fixed: Vec<Vec<Option<u64>>> = Vec::with_capacity(shapes.len());
        for (t, shape) in shapes.iter().enumerate().filter(|_| with_fixed) {
            let same = (0..t).find(|&u| shapes[u].ir.fixed_values().eq(shape.ir.fixed_values()));
            let rows = match same {
                Some(u) => fixed[u].clone(),
                None => shape.ir.fixed_values().map(&row).collect(),
            };
            fixed.push(rows);
        }
        let (global, local) = classes.map_or((Vec::new(), Vec::new()), |c| {
            (
                c.global.buses.iter().map(|b| bus(b)).collect(),
                c.local.buses.iter().map(|b| bus(b)).collect(),
            )
        });
        let mut chain = Vec::new();
        for_each_chain_const(runs, |c| {
            let v = match *c {
                kc_body::ConstUse::Pool(v) => v,
                _ => panic!("an opening constant decided twice"),
            };
            chain.push(b.closed_row(base_word(v)).expect("a closed pool"));
        });
        let codes = kc_code_words(runs, totals)
            .into_iter()
            .map(|w| {
                let row = b.closed_row(core::array::from_fn(|i| FE::from(w[i])));
                (w, row.expect("a closed pool"))
            })
            .collect();
        #[allow(unused_mut, reason = "the prologue-drop test hook")]
        let mut rows = Self {
            fixed,
            own: shapes.iter().map(|s| bus(s.bus)).collect(),
            global,
            local,
            chain,
            codes,
        };
        #[cfg(test)]
        match KC_PROLOGUE_DROP.with(std::cell::Cell::get) {
            1 => rows.codes[0].1 = None,
            3 => rows.codes[0].1 = rows.codes[0].1.map(|r| r + 1),
            2 => {
                if let Some(id) = rows.own.iter_mut().flatten().next() {
                    *id = None;
                }
            }
            _ => {}
        }
        Some(rows)
    }

    /// ★ The replay admission's prologue fact: every bus id (own, global and local) and every
    /// code constant sits in the closed prologue, so no such request of the body is fresh.
    /// Otherwise the group is not replay-eligible and takes today's emission.
    pub(crate) fn admit(&self) -> Result<(), &'static str> {
        let held = |rows: &[Vec<Option<u64>>]| rows.iter().flatten().all(Option::is_some);
        if !(held(&self.own) && held(&self.global) && held(&self.local)) {
            return Err("a bus id outside the closed prologue");
        }
        if self.codes.iter().any(|(_, row)| row.is_none()) {
            return Err("a code constant outside the closed prologue");
        }
        Ok(())
    }

    /// An admitted group's code constants ([`Self::admit`]) as its body reads them: each word with
    /// its row, ascending by word.
    pub(crate) fn code_rows(&self) -> Vec<([u64; 4], u64)> {
        let mut rows: Vec<([u64; 4], u64)> = self
            .codes
            .iter()
            .map(|(w, r)| (*w, r.expect("an admitted group's code rows are held")))
            .collect();
        rows.sort_unstable();
        rows.dedup();
        rows
    }

    /// `runs`' constants as `self.chain` decides them, in its order (each must still be undecided).
    pub(crate) fn decide_runs(&self, runs: &mut [kc_body::stacked::RunPlan<FE>]) {
        let mut rows = self.chain.iter();
        for_each_chain_const_mut(runs, |c| {
            let kc_body::ConstUse::Pool(v) = *c else {
                panic!("an opening constant decided twice");
            };
            *c = decided(*rows.next().expect("a row per opening constant"), v);
        });
        assert!(rows.next().is_none(), "a row per opening constant");
    }
}

/// ★ Every code constant of a K / C body whose opening runs `runs` and whose ladders' counted
/// bins hold `totals` slots, as canonical words: the fixed catalog
/// ([`super::kc_adapter::kc_code_catalog`]); each run's joint leaf midstate (its two words); each
/// counted bin's slot-count bits (`2^i` below its bit length) and activity shifts
/// (`2^bits − 1 − j` for `j` up to its slot count, `kc_body::ladder::emit_active_bits`).
pub(crate) fn kc_code_words(
    runs: &[kc_body::stacked::RunPlan<FE>],
    totals: &[usize],
) -> Vec<[u64; 4]> {
    let mut words = super::kc_adapter::kc_code_catalog().to_vec();
    for run in runs {
        if let Some(joint) = &run.chain.joint {
            let cv = joint.midstate;
            words.extend((0..2).map(|w| core::array::from_fn(|l| u64::from(cv[4 * w + l]))));
        }
    }
    for &cap in totals {
        let bits = usize::BITS as usize - cap.leading_zeros() as usize;
        words.extend((0..bits).map(|i| [1u64 << i, 0, 0, 0]));
        words.extend((0..=cap).map(|j| [(1u64 << bits) - 1 - j as u64, 0, 0, 0]));
    }
    words
}

/// Every pooled constant of `runs`' chains, in [`KcRows::chain`]'s order.
fn for_each_chain_const(
    runs: &[kc_body::stacked::RunPlan<FE>],
    mut f: impl FnMut(&kc_body::ConstUse<FE>),
) {
    for run in runs {
        for consts in &run.chain.consts {
            consts
                .fold_factors
                .iter()
                .chain(&consts.fold_strides)
                .chain(&consts.point_factors)
                .for_each(&mut f);
        }
        f(&run.chain.one);
    }
}

/// [`for_each_chain_const`], each constant replaceable.
fn for_each_chain_const_mut(
    runs: &mut [kc_body::stacked::RunPlan<FE>],
    mut f: impl FnMut(&mut kc_body::ConstUse<FE>),
) {
    for run in runs {
        for consts in &mut run.chain.consts {
            consts
                .fold_factors
                .iter_mut()
                .chain(&mut consts.fold_strides)
                .chain(&mut consts.point_factors)
                .for_each(&mut f);
        }
        f(&mut run.chain.one);
    }
}

/// Test only (`lfm::kc_gates_tests`): `c` with one field changed, for each field (planning, blowup,
/// fold word, chain shape fields, domain, trees, label, digests), named.
#[cfg(all(test, feature = "parallel"))]
pub(crate) fn kc_config_variants(c: &KcConfigIn) -> Vec<(&'static str, KcConfigIn)> {
    use multilinear::whir_chain::{GkrLadder, GkrPack};
    let mut out = Vec::new();
    let mut with = |name: &'static str, f: &dyn Fn(&mut KcConfigIn)| {
        let mut v = c.clone();
        f(&mut v);
        out.push((name, v));
    };
    with("bin_log_cells", &|v| v.planning.bin_log_cells ^= 1);
    with("pack", &|v| {
        v.planning.pack = match v.planning.pack {
            GkrPack::Off => GkrPack::PRODUCTION,
            GkrPack::Chunks { .. } => GkrPack::Off,
        }
    });
    with("ladder", &|v| {
        v.planning.ladder = match v.planning.ladder {
            GkrLadder::Single => GkrLadder::Double,
            _ => GkrLadder::Single,
        }
    });
    with("log_blowup", &|v| v.log_blowup += 1);
    with("fold_word", &|v| v.fold_word ^= 1);
    with("query", &|v| {
        v.chain.query = match v.chain.query {
            LeafQuery::V1 => LeafQuery::Lean,
            LeafQuery::Lean => LeafQuery::V1,
        }
    });
    with("schedule", &|v| v.chain.schedule.push(1));
    with("domain_log", &|v| v.chain.domain_log.push(1));
    with("num_vars", &|v| v.chain.num_vars += 1);
    with("num_queries", &|v| v.chain.num_queries += 1);
    with("round_queries", &|v| v.chain.round_queries.push(1));
    with("grind", &|v| v.chain.grind.1 += 1);
    with("caps", &|v| v.chain.caps.push(1));
    with("trees", &|v| v.chain.trees += 1);
    with("digest_words", &|v| v.chain.digest_words += 1);
    with("final_at", &|v| {
        v.chain.final_at = match v.chain.final_at {
            None => Some((0, 0)),
            Some(_) => None,
        }
    });
    with("domain", &|v| {
        v.domain = Domain::new(v.domain.log_size() + 1).expect("a smaller two-adic domain");
    });
    with("tree_ranges", &|v| v.trees.push(0..1));
    with("logup_label", &|v| v.logup_label = [7; 32]);
    with("digests", &|v| v.digests.push([0; 32]));
    out
}

/// ★ A K / C group's body ([`super::whir_batch::emit_kc_body`]: the ladder powers, the local
/// argue, the fork's entry, the walk segment, the commit-time point and the opening, value-blind)
/// for a group with no route-2 piece of any kind (no route-2 leaf: no routing cells, no
/// slot-iterated ladder, no bounded opening entry, no data-shape local digests or local argue; no
/// presence fork), no prepared stack, a constant commit label, no test fault, not KC_LEGACY, a
/// local argue (if any) over a local tree, BLAKE3, every leg covered and a native opening
/// (`opening`). Decided before anything is emitted; `None` (nothing emitted) for any other group,
/// which keeps the pre-port sequence. Its outputs are the walk's.
#[allow(clippy::type_complexity)]
fn emit_kc_group(
    b: &mut LfmBuilder,
    plan: &WhirBlockPlan,
    front: &LeafFront,
    g: usize,
    at: &mut u32,
    opening: bool,
    (owned, shapes, plans, slots): (
        &Shapes,
        &[TableShape<'_>],
        &[PreprocessedPlan<'_>],
        &[&[usize]],
    ),
) -> Result<Option<Vec<(Ext, Ext)>>, String> {
    let layout = &plan.frame.stack_layouts[g];
    // The format and the frame, through the key's own inputs alone.
    let Ok(cfg) = plan.kc_config_in(g) else {
        return Ok(None);
    };
    let (dw, cap) = (plan.digest_words(), plan.ladder_cap(g));
    // Test only: the arm on its key's bytes, decoded (head, tables, rows, config); each table from
    // the release's AIR of its keyed kind, checked against its keyed DAG digest (else refused).
    #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
    let decoded = if KC_DECODED.with(std::cell::Cell::get) {
        let d = plan.kc_decoded_in(front, g, b)?;
        // The walk's shadow run reads whether its group took the decoded arm.
        super::kc_bundle::DECODED_TOOK.with(|t| t.set(d.is_some()));
        d
    } else {
        None
    };
    #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
    let rebuilt = decoded
        .as_ref()
        .map(|d| plan.kc_shapes_from_key(d))
        .transpose()?;
    // The bus values are ports (the key holds their decisions, the lanes their values): each
    // table keeps its own bus; its DAG, factors and dimensions are the release's.
    // The release generation (`census_hook::OVR_AFF`): each table's bus with its affine values
    // as markers, the body's structure (the key's decisions) unchanged.
    #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
    let marked: Option<
        Vec<Vec<stark::multilinear_logup::InteractionShape<GoldilocksExtension>>>,
    > = (rebuilt.is_some() && super::builder::census_hook::OVR_AFF.with(std::cell::Cell::get))
        .then(|| {
            shapes
                .iter()
                .enumerate()
                .map(|(t, s)| super::kc_shape::marked_bus(0, t as u32, s.bus))
                .collect()
        });
    #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
    let rebuilt_shapes = rebuilt.as_ref().map(|o| {
        o.table_shapes()
            .into_iter()
            .zip(shapes)
            .enumerate()
            .map(|(t, (mut r, s))| {
                r.bus = marked.as_ref().map_or(s.bus, |m| &m[t][..]);
                r
            })
            .collect::<Vec<_>>()
    });
    #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
    let (owned, shapes, layout, cfg, dw, cap) = match (&decoded, &rebuilt, &rebuilt_shapes) {
        (Some(d), Some(o), Some(s)) => (
            o,
            &s[..],
            &d.head.layout,
            d.config.clone(),
            d.head.digest_words,
            d.head.ladder_cap,
        ),
        _ => (owned, shapes, layout, cfg, dw, cap),
    };
    let chain = &cfg.chain;
    let local: Option<&GroupClasses> = plan.local_classes(g).map(|c| &**c);
    // Test only: the decoded arm's local classes (members and plans from the key, interaction
    // values the group's own) and its buses' decisions (tags 7 and 8).
    #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
    let decoded_classes = match &decoded {
        Some(d) => WhirBlockPlan::kc_classes_from_key(d, local)?,
        None => None,
    };
    #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
    let local = match &decoded {
        Some(_) => decoded_classes.as_ref(),
        None => local,
    };
    #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
    let keyed = decoded.as_ref().map(|d| super::whir_bus::KeyBuses {
        own: d.buses.own.clone(),
        global: d
            .buses
            .local
            .as_ref()
            .map_or(Vec::new(), |(_, global, _)| global.buses.clone()),
        local: d
            .buses
            .local
            .as_ref()
            .map_or(Vec::new(), |(_, _, local)| local.buses.clone()),
    });
    #[cfg(not(all(feature = "parallel", any(test, feature = "canon-tiers"))))]
    let keyed: Option<super::whir_bus::KeyBuses> = None;
    if front.r2_presence.is_some()
        || plan.route2_leaf.is_some()
        || plan.routed(g).is_some()
        || local_fault_any()
        || kc_legacy()
        || cfg!(any(feature = "blake2b-256", feature = "blake2b-320"))
        || plan.prepared.iter().any(|p| p.group == g)
        || local.is_some_and(|classes| classes.local.plan.trees() == 0)
        || !super::whir_epoch::opening_in_body(opening, chain)
    {
        return Ok(None);
    }
    // A label or cap the pre-port sequence would refuse is refused there.
    let Ok(super::route2_open::CommitLabel::Const(label)) =
        group_commit_label(plan, Some(front), g)
    else {
        return Ok(None);
    };
    // Test only: the decoded arm's label is its classifier's (the emitter's own function).
    #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
    let label = decoded.as_ref().map_or(label, |d| d.label);
    let planning = cfg.planning;
    let Some(legs) = super::whir_batch::segment_legs(true, plans, slots, shapes) else {
        return Ok(None);
    };
    // Test only: the decoded arm's legs from its keyed routes over its rebuilt tables.
    #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
    let legs = match (&decoded, &rebuilt) {
        (Some(d), Some(o)) => WhirBlockPlan::kc_legs_from_key(d, o, shapes)?,
        _ => legs,
    };
    let ladder_len = shapes
        .iter()
        .map(|shape| super::whir_bus::alpha_powers_read(shape.bus))
        .max()
        .unwrap_or(1);
    let argue_plan = owned.argue_plan(planning);
    let (keys, vars) = super::whir_stacked::point_keys(
        &argue_plan
            .shapes
            .iter()
            .map(|s| s.shifted)
            .collect::<Vec<_>>(),
        &shapes.iter().map(|s| s.num_vars).collect::<Vec<_>>(),
        &shapes.iter().map(|s| s.num_columns).collect::<Vec<_>>(),
    );
    let Front {
        carried,
        answers,
        transcript,
        z,
        alpha,
        beta,
        ..
    } = &front.front;
    let root_at = plan.root_start(g);
    let answer_at = plan.answer_start(g);
    let trees = &cfg.trees;
    let roots = &carried[dw * root_at..dw * (root_at + trees.len())];
    let answers = &answers[answer_at..answer_at + layout.num_polys()];
    let mut opening = super::whir_epoch::opening_plan(
        b,
        layout,
        chain,
        &cfg.domain,
        trees,
        roots.len(),
        (&keys, &vars),
    );
    // Every pooled request of the body, decided now over the closed pool (key tag 13); none
    // under an open pool, where the group is not replay-eligible and the pool resolves them.
    // Admitted only when the closed prologue holds every bus id and code constant
    // ([`KcRows::admit`]); otherwise the body takes today's emission (the pool's).
    let totals = super::whir_batch::counted_totals(
        &core::iter::once(local.map_or(&argue_plan, |c| &c.global.plan))
            .chain(local.map(|c| &c.local.plan))
            .collect::<Vec<_>>(),
        planning.ladder(),
        cap,
    );
    let rows = KcRows::of(b, shapes, local, &opening.stacked.runs, &totals, true)
        .filter(|r| r.admit().is_ok());
    #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
    let rows = match &decoded {
        Some(d) => Some(d.rows.clone()),
        None => rows,
    };
    #[cfg(test)]
    let rows = rows.map(|mut r| {
        if KC_ROW_FLIP.with(std::cell::Cell::get)
            && let Some(row) = r.fixed.iter_mut().flatten().next()
        {
            *row = match *row {
                Some(_) => None,
                None => Some(0),
            };
        }
        KC_ROWS_TAKEN.with(|t| t.borrow_mut().push((g, r.clone())));
        r
    });
    if let Some(r) = &rows {
        r.decide_runs(&mut opening.stacked.runs);
    }
    let prefix = stark::multilinear_block::commit_ood_prefix_of(
        super::builder::census_hook::absorbed_label(label) as usize,
        layout.n_stack(),
        layout.num_polys(),
        cfg.log_blowup,
        cfg.fold_word,
    );
    let log_size = layout.n_stack() + cfg.log_blowup;
    let ladder = planning.ladder();
    let local = local.map(|classes| super::whir_batch::KcLocalIn {
        global: &classes.global,
        local: &classes.local,
        plan: kc_body::block::LocalPlan {
            n_stack: layout.n_stack(),
            log_size,
            answers: layout.num_polys(),
            trees: classes.local.plan.trees(),
            hints: super::whir_batch::ladder_words(&classes.local.plan, ladder),
            ladders: super::whir_batch::ladder_plan(&classes.local.plan, ladder, cap),
            members: classes.local.members.clone(),
            tables: shapes.len(),
        },
        label: &cfg.logup_label,
        digests: &cfg.digests,
    });
    let mut fork = transcript.clone();
    let index = super::builder::census_hook::absorbed_fork(g as u64).to_le_bytes();
    // The body's code constants from its rows (none: the pool's).
    b.set_kc_codes(rows.as_ref().map(KcRows::code_rows).as_deref());
    let (walk, _gamma) = super::whir_batch::emit_kc_body(
        b,
        &mut fork,
        front.arena,
        at,
        shapes,
        &argue_plan,
        local,
        ladder,
        &legs,
        (*z, *alpha, *beta, ladder_len),
        cap,
        (&index, &prefix, layout.n_stack(), log_size),
        opening,
        (roots, answers),
        rows.as_ref(),
        keyed.as_ref(),
        &mut KcStages,
    );
    b.set_kc_codes(None);
    // The point keys' derivation, checked against the walk's claimed points (fail closed).
    super::whir_stacked::assert_point_keys(layout, &keys, &vars, &walk.column_points());
    #[cfg(test)]
    for stage in ["opening", "prepared", "carried-entry"] {
        stage_marks::mark(stage, b.emitted());
    }
    Ok(Some(walk.outputs))
}

fn emit_leaf_group_inner(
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
    let r2_list = R2ListCell::new();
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
    #[cfg(not(all(feature = "parallel", any(test, feature = "canon-tiers"))))]
    let owned = Shapes::build(&refs, &frame.shapes, tables)?;
    // The shapes from the release shape table when one is set (the key path's walk), checked
    // against the block's own AIRs when its plan was derived ([`ShapeTable::check_airs`]).
    #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
    let owned = match s2::SHAPES.with(|s| s.get()) {
        Some(table) => table.shapes_for(&refs, &frame.shapes, tables)?,
        None => Shapes::build(&refs, &frame.shapes, tables)?,
    };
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
    // ★ The K / C body ([`emit_kc_group`]), decided before anything is emitted.
    #[cfg(test)]
    let kc_opening = checks.opening && ood_faults::get() == ood_faults::Fault::None;
    #[cfg(not(test))]
    let kc_opening = true;
    if let Some(outputs) = emit_kc_group(
        b,
        plan,
        front,
        g,
        at,
        kc_opening,
        (&owned, &shapes, &plans, &slots),
    )? {
        return Ok(outputs);
    }
    let mut ladder_len = shapes
        .iter()
        .map(|shape| super::whir_bus::alpha_powers_read(shape.bus))
        .max()
        .unwrap_or(1);
    // Piece A.2a: a slot-iterated group's absent bodies read their kinds' buses too.
    if plan.routed(g).is_some() && r2_slot_iteration(plan, g) {
        let list = r2_list_once(&r2_list, plan, g, &refs, tables)?;
        ladder_len = ladder_len.max(
            list.cap_owned
                .buses
                .iter()
                .map(|bus| super::whir_bus::alpha_powers_read(bus))
                .max()
                .unwrap_or(1),
        );
    }
    let ladder = super::whir_poly::emit_challenge_powers(b, alpha, ladder_len);

    let layout = &frame.stack_layouts[g];
    let dw = plan.digest_words();
    let root_at = plan.root_start(g);
    let answer_at = plan.answer_start(g);
    let trees = plan.trees(layout);
    let group_roots = &carried[dw * root_at..dw * (root_at + trees.len())];
    // Route 2, item 3: a routed group's routing cells are descriptor v4's (hinted once in the
    // front, bound by its digest), no longer per-block constants.
    let routed_cells = match plan.routed(g) {
        Some(r) => {
            let desc = front
                .r2_desc
                .as_ref()
                .ok_or("route 2: a routed group without the descriptor")?;
            let k = desc
                .v3
                .v2
                .groups
                .iter()
                .position(|&(dg, _)| dg == g)
                .ok_or_else(|| format!("group {g}: routed, not in the descriptor's streams"))?;
            if desc.v3.v2.groups[k].1 != r.route.class {
                return Err(format!("group {g}: the descriptor's stream class differs"));
            }
            Some(desc.v3.v2.routes[k].clone())
        }
        None => None,
    };
    #[cfg(test)]
    stage_marks::mark("routed-cells", b.emitted());
    // A group under local lookups argues its local class first, on its
    // own transcript: its commit-time one, continued.
    let planning = batched_cap(config)?;
    // Review R-ROUTE2-DESC-LEAF H1: a bounded (variable-shape, `-chain`) group's opening cells,
    // read by its commit-OOD entry (local or not) and its chain.
    let r2_entry = r2_chain_opening(plan, front, g)?;
    // TEST FAULT (feature `r2-fault`, prototype only; must not exist in any PR): the t-only arm's
    // factorial (review R-ROUTE2-H1-CLOSING): `desc-open-t-noentry` = the entry reads the layout's
    // (h, t) as constants, `-entryonly` = the chain and the closing read them, `-none` = both (no
    // consumer reads the moved t: must prove).
    #[cfg(feature = "r2-fault")]
    let (r2_entry, r2_chain_cells) = {
        let (entry_const, chain_const) = super::route2_open::r2_fault_t_consumers();
        let layout = &frame.stack_layouts[g];
        let konst = |b: &mut LfmBuilder, o: &super::route2_open::OpeningCells| {
            let class = crate::block_whir::slot_plan::frame_classes(frame)[g].unwrap_or('?');
            let last_k = crate::block_whir::slot_plan::last_k_of(
                &crate::block_whir::slot_plan::frame_classes(frame),
            );
            let (hs, ts) = super::route2_open::opening_envelope(class, Some(g) == last_k)
                .expect("a variable group's envelope");
            let h = b.felt_const(FE::from(layout.n_stack() as u64));
            let t = b.felt_const(FE::from(layout.num_polys() as u64));
            let iv = b.felt_const(FE::from(
                (usize::BITS - (layout.num_polys() - 1).leading_zeros()) as u64,
            ));
            super::route2_open::OpeningCells {
                group: o.group,
                h,
                t,
                h_onehot: super::route2_open::emit_value_onehot(b, h, &hs.collect::<Vec<_>>()),
                t_onehot: super::route2_open::emit_value_onehot(b, t, &ts.collect::<Vec<_>>()),
                index_vars: iv,
            }
        };
        let e = r2_entry
            .as_ref()
            .map(|o| if entry_const { konst(b, o) } else { o.clone() });
        let c = r2_entry
            .as_ref()
            .map(|o| if chain_const { konst(b, o) } else { o.clone() });
        (e, c)
    };
    #[cfg(not(feature = "r2-fault"))]
    let r2_chain_cells = r2_entry.clone();
    // Route 2, D12.2: the local digest suffix at data shape (the replacing mode hints the
    // partition walk's cells here, before the local argue's words).
    let r2_digests = r2_local_digests(b, plan, front, g, &refs, tables, arena, at, &r2_list)?;
    // D12.3a: in the replacing mode the local argue runs at data shape ([`emit_r2_local_stream`]).
    let r2_units = if r2_early_walk(plan, g) {
        Some(r2_local_units(
            b,
            plan,
            front,
            g,
            &refs,
            tables,
            plan.local_classes(g).map(|c| &**c),
            &r2_list,
        )?)
    } else {
        None
    };
    // Review R-ROUTE2-BYPOS M2: a group that runs the local argue at data shape takes ONE path,
    // with or without a local table (the native local argue is emitted only outside it). The
    // path's consumers below read no native local class: it is carried (fail closed otherwise:
    // the native walk would read classes this path does not build).
    let r2_replaced_here = plan
        .route2_leaf
        .as_ref()
        .filter(|r| r.replace)
        .and_then(|r| r.carried.get(g).copied().flatten());
    if r2_units.is_some() && r2_replaced_here.is_none() {
        return Err(format!(
            "route 2 D12.3: group {g} runs the data-shape local argue but is not carried"
        ));
    }
    let local = match (&plan.local, plan.local_classes(g)) {
        (Some(local), Some(classes)) if r2_units.is_none() => Some(emit_local_argue(
            b,
            plan,
            g,
            local,
            classes.clone(),
            planning,
            group_roots,
            &answers[answer_at..answer_at + plan.answer_slots(g)],
            arena,
            at,
            r2_entry.as_ref(),
            r2_digests.as_ref(),
            group_commit_label(plan, Some(front), g)?,
        )?),
        _ => None,
    };

    // D12.3b / BYPOS M2: in the replacing mode EVERY local-capable group runs the local argue at
    // data shape (a group with no local table: every local unit absent): its point is the
    // group's, its state enters the fork iff `any_local` (B1's cells).
    let r2_spec = match (&local, &r2_units) {
        (None, Some(lu)) => {
            let plan_local = plan
                .local
                .as_ref()
                .ok_or("route 2 D12.3: a block without local lookups (C4: refuse at admission)")?;
            let LocalChallenges {
                point,
                mut own,
                z,
                alpha,
            } = emit_local_challenges(
                b,
                plan,
                g,
                plan_local,
                group_roots,
                &answers[answer_at..answer_at + plan.answer_slots(g)],
                r2_entry.as_ref(),
                r2_digests.as_ref(),
                group_commit_label(plan, Some(front), g)?,
            )?;
            let out = emit_r2_local_stream(b, plan, g, lu, &mut own, arena, at)?;
            Some((point, out.state, out.units, z, alpha, out.by_pos))
        }
        _ => None,
    };
    let r2_stream_units = r2_spec.as_ref().map(|s| s.2);
    let r2_any_host = plan.local_classes(g).is_some();
    // Route 2, D12.1: the data-shape local stream beside the native local argue (differential).
    let r2_local_units = match &local {
        Some(l) => emit_r2_local_stream_diff(b, plan, front, g, &refs, tables, l)?,
        None => None,
    };
    #[cfg(test)]
    stage_marks::mark("local-argue", b.emitted());
    let mut fork = front.front.transcript.clone();
    // The value-blind body's fork entry ([`kc_body::block::emit_fork_entry`]: the index, then the
    // local state) when no route-2 presence or data-shape local argue is on, no local mutant, not
    // KC_LEGACY; anything else keeps the pre-port sequence (the local state absorbed below).
    let native_fork =
        front.r2_presence.is_none() && r2_units.is_none() && !local_fault_any() && !kc_legacy();
    match &front.r2_presence {
        // Lane 134: a ceiling fork absorbs the group's NATIVE index, its rank among the present
        // positions (`Σ_{q<g} p_q`, eight little-endian bytes: the halves `[n, 0]`), as B's
        // native fork absorbs its own index.
        Some(presence) => {
            let zero = b.felt_const(FE::zero());
            let n = ceiling_fork_rank(b, presence, g, zero);
            fork.absorb_runtime_halves(&[n, zero]);
        }
        // The value-blind body's ([`kc_body::block::emit_fork_entry`]).
        None if native_fork => kc_body::block::emit_fork_entry(
            b,
            &mut fork,
            &super::builder::census_hook::absorbed_fork(g as u64).to_le_bytes(),
            local.as_ref().map(|l| &l.state),
        ),
        // The port test's KC_LEGACY arm: the pre-port absorb (the K / C body's oracle).
        None if kc_legacy() => fork.absorb_const_bytes(
            &super::builder::census_hook::absorbed_fork(g as u64).to_le_bytes(),
        ),
        // The value-blind body's ([`kc_body::block::absorb_fork_index`]).
        None => kc_body::block::absorb_fork_index(
            b,
            &mut fork,
            &super::builder::census_hook::absorbed_fork(g as u64).to_le_bytes(),
        ),
    }
    // The local argue's state, before anything else on the fork: it binds
    // the local argue into the group's global one.
    let state_first = local_state_first();
    // D12.3b (the lead's condition 3): in the replacing mode a local-capable group's local state
    // enters the fork iff `any_local`, merged into the global stream's bin-0 bounded tail (natively
    // `append_bytes(state)` then bin 0's output appends, no draw between: one byte string).
    let r2_state = local
        .as_ref()
        .map(|l| l.state)
        .or(r2_spec.as_ref().map(|s| s.1));
    let mut r2_prefix: Option<(crate::lfm::builder::Felt, Vec<crate::lfm::builder::Felt>)> =
        match (&r2_units, r2_state) {
            (Some(lu), Some(state)) => {
                // The state's bytes as the host appends them (`binding_state()`): one node,
                // a 40-byte state's tail word without its two padding lanes.
                let halves: Vec<crate::lfm::builder::Felt> =
                    super::edsl::node_halves(b, state.cells());
                // TEST FAULT (D12.3b; must not exist in any PR): `local-absorb-always` /
                // `local-absorb-never` replace `any_local` by one / zero.
                #[cfg(feature = "r2-fault")]
                let host_any = plan.local_classes(g).is_some();
                #[cfg(feature = "r2-fault")]
                let bit = match super::route2_open::r2_fault_word().as_deref() {
                    // The (c) twins: the mutant applied only where it is a no-op (must prove).
                    Some("local-absorb-always-noop") if host_any => {
                        eprintln!(
                            "R2FAULT local-absorb-always-noop: group {g} absorbs its local state \
                             (any_local 1)"
                        );
                        b.felt_const(FE::one())
                    }
                    Some("local-absorb-never-noop") if !host_any => {
                        eprintln!(
                            "R2FAULT local-absorb-never-noop: group {g} drops its local state \
                             (any_local 0)"
                        );
                        b.felt_const(FE::zero())
                    }
                    Some("local-absorb-always") => {
                        eprintln!(
                            "R2FAULT local-absorb-always: group {g} absorbs its local state \
                             (any_local {})",
                            u8::from(plan.local_classes(g).is_some())
                        );
                        b.felt_const(FE::one())
                    }
                    Some("local-absorb-never") => {
                        eprintln!(
                            "R2FAULT local-absorb-never: group {g} drops its local state \
                             (any_local {})",
                            u8::from(plan.local_classes(g).is_some())
                        );
                        b.felt_const(FE::zero())
                    }
                    _ => lu.any,
                };
                #[cfg(not(feature = "r2-fault"))]
                let bit = lu.any;
                Some((bit, halves))
            }
            _ => None,
        };
    if let Some(local) = &local
        && state_first
        && r2_prefix.is_none()
        && !native_fork
    {
        fork.absorb_state(b, local.state);
    }
    let argue_plan = owned.argue_plan(planning);
    // Route 2, piece 10 (B7a): the group's class and, in the REPLACING mode, whether its carried
    // absorb replaces the native one (D8: F, W, P and the last K; a full K, C and E keep native).
    let r2_class = crate::block_whir::slot_plan::frame_classes(frame)[g].unwrap_or('?');
    #[allow(
        unused_assignments,
        reason = "set before every read below; the false is a guard"
    )]
    let mut r2_bounded = false;
    let r2_replaced: Option<usize> = plan
        .route2_leaf
        .as_ref()
        .filter(|r| r.replace)
        .and_then(|r| r.carried.get(g).copied().flatten());
    // Route 2, B7a: the routed stream's phase G on the fork; `ξ` from its transcript pair, then the
    // fork is the pair collapsed (the claims' absorb follows).
    let mut routed_g = None;
    let mut routed_store = None;
    // Route 2, item 2 (`rect` modes, a routed group without a local argue): what phase C at data
    // shape reads, kept for the differential after the walk: the stream's dual state before `ξ`,
    // its members' cells and per-member claims, the native constraint rounds and factor values.
    let mut r2_phase_c = None;
    // Route 2, item 2 (the REPLACING modes, a routed group without a local argue): phase C at data
    // shape replaces the native one; the walk is built from its point (`r2_walk`).
    let mut r2_walk: Option<super::whir_epoch::TableWalk> = None;
    // Item 1 (a): a replaced carried group's stream table built before phase C and the partition
    // walk's count, for its carried entry.
    let mut r2_stream: Option<(super::route2_open::StreamTable, super::builder::Felt)> = None;
    // For the R2LEAF line: the typed bodies' slot count and whether slot order is not member order.
    let mut r2_typed: Option<(usize, bool)> = None;
    // D12.3b part 2: phase C ran its local form with the stride muxed on `any_local`.
    let mut r2_stride_mux = false;
    // D12.4: phase C read its local pairs by list position (the pre-card emission phase counts it).
    let mut r2_by_pos_form = false;
    // SHARES H2 (lane r2e2e-25): a typed group's opening members are its SLOT LIST (each list
    // position's body width and class-range position), and its row point phase C's whole point.
    let mut r2_chain_slots: Option<(Vec<usize>, Vec<usize>)> = None;
    let mut r2_row_point: Option<Vec<Ext>> = None;
    // LEGS M2 (C item): each member's list position (`list.slot`), for the prepared gather by slot.
    let mut r2_member_pos: Option<Vec<usize>> = None;
    if let (Some((heads, members)), Some(r)) = (routed_cells, plan.routed(g)) {
        // An emission check against the block's native classes (BYPOS M3: a census line, no
        // instruction depends on it).
        let class_plan = match plan.local_classes(g) {
            Some(classes) => &classes.global.plan,
            None => &argue_plan,
        };
        if class_plan.trees() != r.route.units.len() || class_plan.bins.len() != r.route.bins.len()
        {
            return Err(format!(
                "group {g}: the routed stream's {} units / {} bins are not the class plan's {} / {}",
                r.route.units.len(),
                r.route.bins.len(),
                class_plan.trees(),
                class_plan.bins.len()
            ));
        }
        let (outputs, bins) = super::route2_routing::hint_routed_wires(b, arena, at, heads, r.caps);
        routed_store = Some(super::whir_batch::hint_batched_after_g_stream(
            b,
            arena,
            at,
            &shapes,
            &argue_plan,
            r2_rounds_at_data(plan, g),
            // The leaf tail: a typed group's whole carried stream in ONE hint block.
            r2_rounds_at_data(plan, g)
                .and(r2_replaced)
                .map(|nmax| 2 * nmax),
        ));
        // Lane r2e2e-25 (the leaf tail's group side): a typed group's bus fractions per routed
        // position (B_cap x T_cap, dead positions (0, 1)), not one a present table.
        let r2_positions_only = r2_rounds_at_data(plan, g).is_some();
        let r2_pos_fractions = r2_positions_only
            .then(|| super::route2_routing::emit_position_fractions(b, &outputs, &bins));
        let (claims, outputs, mut dual, member_claims) =
            super::route2_routing::emit_routed_group_g_members(
                b,
                &mut fork,
                &outputs,
                &bins,
                &members,
                &r.route,
                &super::route2_routing::StreamEntry {
                    first_live: None,
                    prefix: r2_prefix.take(),
                    positions_only: r2_positions_only,
                },
            );
        if plan.route2_leaf.as_ref().is_some_and(|l| !l.replace) {
            let store = routed_store.as_ref().ok_or("route 2: a routed store")?;
            r2_phase_c = Some((
                dual.clone(),
                members.clone(),
                member_claims.clone(),
                store.constraint.clone(),
                store.factor_values.clone(),
            ));
        }
        // Item 1 (b): a group with a local argue too, when its absorb is carried (F, P, the last
        // K; a full K keeps its native phase C, D8).
        if plan.route2_leaf.as_ref().is_some_and(|l| l.replace)
            && (local.is_none() || r2_replaced.is_some())
        {
            // No native `ξ`, claims absorb, `λ`, constraint rounds or rebuilt sum: the data-shape
            // phase C on the stream's dual state, then each table's verdict at its prefix of the
            // counted point (direct columns: no shifted table is admitted) and its preprocessed
            // leg, as the native walk does; the tap is the data-shape transcript after the rounds.
            let store = routed_store.take().ok_or("route 2: a routed store")?;
            // Review R-ROUTE2-PAGE L1: the class-aimed arms act in the replacing mode too.
            #[cfg(feature = "r2-fault")]
            let rounds_mutation = super::route2_open::r2_fault_phase_c_in(r2_class);
            #[cfg(not(feature = "r2-fault"))]
            let rounds_mutation = super::route2_phase_c::RoundsMutation::Honest;
            // Each table's columns (direct: no shifted table is admitted), in member order: the
            // stream's first occurrence.
            let column_values: Vec<Vec<Ext>> = shapes
                .iter()
                .enumerate()
                .map(|(t, shape)| {
                    super::whir_batch::emit_direct_columns(
                        b,
                        &shape.sources(),
                        &store.factor_values[t],
                        shape.num_columns,
                    )
                })
                .collect();
            // Item 1 (a): a carried group's ONE stream table before phase C (the same arena
            // cells the carried entry hinted after the walk: nothing is hinted in between), its
            // members' kinds at their capacities and their B1 slot positions.
            let typed_parts = match r2_replaced {
                Some(nmax) => {
                    let values: Vec<Ext> = column_values.iter().flatten().copied().collect();
                    let stream = match &store.stream_tail {
                        Some(tail) => {
                            super::route2_open::carried_stream_from(b, &values, tail, nmax)?
                        }
                        None => {
                            super::route2_open::hint_carried_stream(b, arena, at, &values, nmax)?
                        }
                    };
                    let list = r2_list_once(&r2_list, plan, g, &refs, tables)?;
                    let ns = list.records.len();
                    r2_typed = Some((ns, list.slot.iter().enumerate().any(|(m, &s)| m != s)));
                    // Item 3 (c): each slot's member-rank cell, the prover's (packed right after
                    // the stream's second occurrence, `push_rank_words`); piece A.2a: one a
                    // position of the slot list.
                    let mut hint_n = |b: &mut LfmBuilder| -> Vec<crate::lfm::builder::Felt> {
                        (0..ns)
                            .map(|_| {
                                let c = b.hint_felt(arena, *at);
                                *at += 1;
                                c
                            })
                            .collect()
                    };
                    let rank = hint_n(b);
                    // Review R-ROUTE2-DESC-LEAF H2: the partition walk's cells and their
                    // liveness, the prover's (packed after the rank words, `push_walk_words`;
                    // D12.2: before the local argue's words, hinted there, reused here).
                    let (walk, live) = match r2_digests
                        .as_ref()
                        .filter(|d| d.hinted)
                        .map(|d| (d.walk.clone(), d.live.clone()))
                    {
                        Some((walk, live)) => {
                            if walk.len() != ns || live.len() != ns {
                                return Err(format!(
                                    "group {g}: the early walk has {} / {} cells for {ns} slots",
                                    walk.len(),
                                    live.len()
                                ));
                            }
                            (walk, live)
                        }
                        None => {
                            if r2_early_walk(plan, g) {
                                return Err(format!(
                                    "group {g}: the walk was due before the local argue"
                                ));
                            }
                            (hint_n(b), hint_n(b))
                        }
                    };
                    Some((stream, list, rank, walk, live))
                }
                None => None,
            };
            let cap_shapes = typed_parts.as_ref().map(|t| t.1.cap_owned.table_shapes());
            // Review R-ROUTE2-DESC-LEAF M1: each member's B1 record (the walk tie's table) and,
            // for a non-local routed group, the emission check that its routed member order IS
            // the walk's (member) order: the route's `m`-th table is member `m` at its record.
            let records: &[usize] = plan
                .route2_leaf
                .as_ref()
                .and_then(|r| r.member_slots.get(g))
                .map_or(&[], Vec::as_slice);
            if typed_parts.is_some() {
                let route = &plan
                    .routed(g)
                    .ok_or_else(|| format!("group {g}: typed phase C without a route"))?
                    .route;
                let firsts: Vec<&super::route2_routing::Unit> =
                    route.units.iter().filter(|u| u.chunk == 0).collect();
                // LOCALC M2: a local group's routed members are its global-class tables in table
                // (walk) order.
                // BYPOS M3: an emission check against the native classes (no instruction).
                let order: Vec<usize> = match plan.local_classes(g) {
                    None => (0..tables.len()).collect(),
                    Some(c) => c.global.members.clone(),
                };
                if firsts.len() != order.len()
                    || firsts
                        .iter()
                        .zip(&order)
                        .any(|(u, &m)| u.member != m || records.get(m) != Some(&u.slot))
                {
                    return Err(format!(
                        "group {g}: the routed member order is not the walk's (member) order"
                    ));
                }
            }
            let cpu = if typed_parts.is_some() {
                // BYPOS M3: D10's global-class restriction by the group's CLASS (F and the last
                // K: local-capable), never by the block's native local classes.
                r2_cpu_d10(plan, front, g, &refs, tables, r2_local_capable(plan, g))?
            } else {
                None
            };
            let cpu_slots = match &typed_parts {
                Some((_, list, ..)) => {
                    r2_cpu_by_slot(plan, front, list, cpu.as_ref(), r2_local_capable(plan, g))?
                }
                None => None,
            };
            if let Some((_, list, ..)) = &typed_parts {
                r2_check_d10_terms(&list.canon, cpu_slots.as_deref())?;
            }
            let marks = typed_parts.as_ref().map(|t| t.1.marks());
            if let Some((_, list, ..)) = &typed_parts {
                r2_member_pos = Some(list.slot.clone());
                r2_chain_slots = Some((
                    list.cap_owned
                        .layouts
                        .iter()
                        .map(|l| l.num_columns())
                        .collect(),
                    list.positions.clone(),
                ));
            }
            // M4: the preprocessed legs per slot in data form (the per-table legs below then run
            // as emission checks only).
            let r2_legs = match &typed_parts {
                Some((_, list, ..)) => {
                    Some(r2_slot_legs(b, plan, g, &refs, tables, list, &routes)?)
                }
                None => None,
            };
            let typed = match (&typed_parts, &cap_shapes, &marks) {
                (
                    Some((stream, list, rank, walk, live)),
                    Some(cap_shapes),
                    Some((gmark, lmark)),
                ) => Some(super::route2_phase_c::TypedPhaseC {
                    gmark,
                    lmark,
                    class_bus: &list.class_bus,
                    cap_shapes,
                    lo: &list.lo,
                    stream,
                    slot: &list.slot,
                    positions: &list.positions,
                    rank: Some(rank),
                    walk: Some((walk, live)),
                    records: &list.records,
                    cpu: cpu_slots.as_deref(),
                    legs: r2_legs.as_deref(),
                }),
                _ => None,
            };
            let slot_powers = typed_parts
                .as_ref()
                .map_or(0, |t| r2_local_slot_powers(t.1));
            // D12.3b part 2: every group with the speculative local argue runs phase C's local
            // form, its stride muxed on `any_local`.
            let r2_any = r2_units
                .as_ref()
                .map(|lu| r2_stride_any(b, plan, g, lu.any));
            // D12.4 (review R-ROUTE2-LOCALARGUE M1): every group that runs the data-shape local
            // argue takes ONE phase C form: by list position, from its stream, whether or not it
            // holds a local table.
            // BYPOS M2: one source, the data-shape stream's (every local-capable group).
            let stream_parts = match (&r2_spec, r2_any) {
                (Some(spec), Some(any)) => Some((spec.3, spec.4, any, spec.5.clone())),
                _ => None,
            };
            let local_parts = match (stream_parts, &local, &r2_spec, &typed_parts, &cap_shapes) {
                (Some((z, alpha, any, bp)), ..) => {
                    Some(r2_stream_parts(b, z, alpha, slot_powers, any, bp))
                }
                (None, Some(l), ..) => Some(r2_local_parts(
                    b,
                    l,
                    shapes.len(),
                    cpu.as_ref(),
                    slot_powers,
                    r2_any,
                )?),
                (None, None, Some(_), ..) => {
                    return Err(format!(
                        "group {g}: the speculative local argue without typed phase C bodies"
                    ));
                }
                _ => None,
            };
            r2_stride_mux = local_parts.as_ref().is_some_and(|l| l.any.is_some());
            r2_by_pos_form = local_parts.as_ref().is_some_and(|l| l.by_pos.is_some());
            let local_c = local_parts.as_ref().map(R2LocalParts::view);
            let r2_cells = R2GroupCells::of(plan, front, g, shapes.len())?;
            let ds = super::route2_phase_c::emit_phase_c_in_leaf(
                b,
                &dual,
                &members,
                &member_claims,
                &shapes,
                &store.constraint,
                argue_plan.degree,
                &store.factor_values,
                z,
                &ladder,
                beta,
                rounds_mutation,
                {
                    #[cfg(feature = "r2-fault")]
                    let f = super::route2_open::r2_fault_rebuilt();
                    #[cfg(not(feature = "r2-fault"))]
                    let f = super::route2_phase_c::RebuiltFault::Honest;
                    f
                },
                typed.as_ref(),
                local_c.as_ref(),
                r2_cells.as_ref().map(R2GroupCells::view).as_ref(),
                r2_rounds_at_data(plan, g).map(|_| argue_plan.num_vars),
            )?;
            if typed.is_some() {
                r2_row_point = Some(ds.point.clone());
            }
            let mut walk = super::whir_epoch::TableWalk {
                outputs: Vec::with_capacity(shapes.len()),
                points: Vec::with_capacity(shapes.len()),
                widths: Vec::with_capacity(shapes.len()),
                values: Vec::new(),
                entry: Some(ds.transcript.clone()),
                native: None,
            };
            // Review R-ROUTE2-LOCALC L1 / BYPOS M3: the walk carries the routed stream's outputs
            // whole (one output a global-class table; every table without a local argue). The
            // count is an emission check against the native classes (no instruction).
            let want_outputs = match plan.local_classes(g) {
                Some(c) => c.global.members.len(),
                None => shapes.len(),
            };
            if r2_pos_fractions.is_none() && outputs.len() != want_outputs {
                return Err(format!(
                    "group {g}: {} bus outputs for {want_outputs} (route 2 phase C walk)",
                    outputs.len()
                ));
            }
            for ((t, shape), column_values) in shapes.iter().enumerate().zip(column_values) {
                let point = ds.point[..shape.num_vars].to_vec();
                // M4: with the slot legs the per-table leg is not emitted (its route was checked
                // equal to the slot's leg at emission, `r2_slot_legs`).
                if r2_legs.is_none() {
                    super::whir_epoch::emit_preprocessed_leg_at(
                        b,
                        &plans[t],
                        slots[t],
                        shape,
                        &point,
                        &column_values,
                    );
                }
                walk.widths.push(column_values.len());
                walk.values.extend(column_values.iter().copied());
                walk.points.push(point);
            }
            walk.outputs = match &r2_pos_fractions {
                Some(f) => f.clone(),
                None => outputs.clone(),
            };
            if let (Some((stream, ..)), Some(count)) = (typed_parts, ds.count) {
                r2_stream = Some((stream, count));
            }
            // The carried absorb continues from the tap (a carried class); otherwise the native
            // factor absorb follows the rounds on the fork.
            fork = ds.transcript;
            if r2_replaced.is_none() {
                for values in &store.factor_values {
                    for v in values {
                        fork.absorb_ext(b, *v);
                    }
                }
            }
            r2_walk = Some(walk);
        } else {
            let xi: Vec<Ext> = (0..argue_plan.num_vars)
                .map(|_| dual.sample_ext(b))
                .collect();
            fork = dual.collapse(b);
            routed_g = Some(super::whir_batch::RoutedG {
                claims,
                outputs,
                xi,
            });
        }
    }
    let r2_phase_c_replaced = r2_walk.is_some();
    // The value-blind walk segment ([`super::whir_batch::emit_walk_segment_classed`] /
    // [`super::whir_batch::emit_walk_segment`]: the argue's words hinted, the local `α` powers,
    // the walk) when no route-2 walk, store, routed phase G or leaf is on, no local mutant, not
    // KC_LEGACY and every table's leg is covered: decided here, BEFORE anything is hinted;
    // anything else keeps the pre-port sequence below.
    let segment = super::whir_batch::segment_legs(
        r2_walk.is_none()
            && routed_store.is_none()
            && routed_g.is_none()
            && plan.route2_leaf.is_none(),
        &plans,
        &slots,
        &shapes,
    );
    let walk = match (r2_walk.take(), &local, segment) {
        (Some(walk), ..) => walk,
        (None, Some(local), Some(legs)) => super::whir_batch::emit_walk_segment_classed(
            b,
            &mut fork,
            arena,
            at,
            &shapes,
            &argue_plan,
            &local.classes.global,
            &super::whir_batch::LocalSegment {
                claims: &local.claims,
                class: &local.classes.local,
                z: local.z,
                alpha: local.alpha,
            },
            planning.ladder(),
            &legs,
            z,
            &ladder,
            beta,
            plan.ladder_cap(g),
        ),
        (None, None, Some(legs)) => super::whir_batch::emit_walk_segment(
            b,
            &mut fork,
            arena,
            at,
            &shapes,
            &argue_plan,
            planning.ladder(),
            &legs,
            z,
            &ladder,
            beta,
            plan.ladder_cap(g),
        ),
        (None, local, None) => match local {
            Some(local) => {
                let store = match routed_store.take() {
                    Some(store) => store,
                    None => super::whir_batch::hint_batched_classed(
                        b,
                        arena,
                        at,
                        &shapes,
                        &argue_plan,
                        &local.classes.global.plan,
                        planning.ladder(),
                    ),
                };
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
                    plan.ladder_cap(g),
                    routed_g.take(),
                    plan.route2_leaf.as_ref().map(|_| r2_replaced.is_some()),
                )
            }
            // The group's tables in one batched argue, its bins the host's.
            None => {
                let store = match routed_store.take() {
                    Some(store) => store,
                    None => super::whir_batch::hint_batched_shaped(
                        b,
                        arena,
                        at,
                        &shapes,
                        &argue_plan,
                        planning.ladder(),
                    ),
                };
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
                    plan.ladder_cap(g),
                    routed_g.take(),
                    plan.route2_leaf.as_ref().map(|_| r2_replaced.is_some()),
                )
            }
        },
    };

    // Route 2, item 2 (B7a differential): the routed group's phase C at data shape on the stream's
    // dual state, against the native one on the same proof: its point equals the native constraint
    // point on the group's rounds, and the draw after its counted rounds equals the draw from the
    // native phase-C tap (so `λ`, every round's absorb and the residual's transcript agree; the
    // data-shape rebuilt sum is asserted equal to its own residual inside).
    let mut r2_phase_c_done = false;
    if let Some((dual, members, member_claims, constraint, factor_values)) = r2_phase_c.take() {
        // The typed bodies here too, on a stream table over the group's columns (no copy check:
        // the differential asserts every stage equal to native instead).
        let list = r2_list_once(&r2_list, plan, g, &refs, tables)?;
        let values: Vec<Ext> = factor_values.iter().flatten().copied().collect();
        let mut doubled: Vec<Ext> = values.iter().chain(&values).copied().collect();
        // Piece A.2a: an absent slot reads `[0, W)` at ordinal 0 (gated): the differential's
        // table holds the widest slot body (zeros past the doubled columns, never read by a
        // present slot, whose reads stay in `[0, C)`).
        let widest = list
            .cap_owned
            .layouts
            .iter()
            .map(|l| l.num_columns())
            .max()
            .unwrap_or(0);
        if doubled.len() < widest {
            let zero = b.ext_const(&FEE::zero());
            doubled.resize(widest, zero);
        }
        let stream = super::route2_open::emit_stream_table(b, &doubled);
        let cap_shapes = list.cap_owned.table_shapes();
        let cpu = r2_cpu_d10(plan, front, g, &refs, tables, local.is_some())?;
        let cpu_slots = r2_cpu_by_slot(plan, front, list, cpu.as_ref(), local.is_some())?;
        r2_check_d10_terms(&list.canon, cpu_slots.as_deref())?;
        let (gmark, lmark) = list.marks();
        let typed = super::route2_phase_c::TypedPhaseC {
            gmark: &gmark,
            lmark: &lmark,
            class_bus: &list.class_bus,
            cap_shapes: &cap_shapes,
            lo: &list.lo,
            stream: &stream,
            slot: &list.slot,
            positions: &list.positions,
            rank: None,
            walk: None,
            records: &list.records,
            cpu: cpu_slots.as_deref(),
            legs: None,
        };
        let slot_powers = r2_local_slot_powers(list);
        let local_parts = local
            .as_ref()
            .map(|l| r2_local_parts(b, l, shapes.len(), cpu.as_ref(), slot_powers, None))
            .transpose()?;
        let local_c = local_parts.as_ref().map(R2LocalParts::view);
        let r2_cells = R2GroupCells::of(plan, front, g, shapes.len())?;
        let ds = super::route2_phase_c::emit_phase_c_in_leaf(
            b,
            &dual,
            &members,
            &member_claims,
            &shapes,
            &constraint,
            argue_plan.degree,
            &factor_values,
            z,
            &ladder,
            beta,
            {
                #[cfg(feature = "r2-fault")]
                let m = super::route2_open::r2_fault_phase_c_in(r2_class);
                #[cfg(not(feature = "r2-fault"))]
                let m = super::route2_phase_c::RoundsMutation::Honest;
                m
            },
            {
                #[cfg(feature = "r2-fault")]
                let f = super::route2_open::r2_fault_rebuilt();
                #[cfg(not(feature = "r2-fault"))]
                let f = super::route2_phase_c::RebuiltFault::Honest;
                f
            },
            Some(&typed),
            local_c.as_ref(),
            r2_cells.as_ref().map(R2GroupCells::view).as_ref(),
            None,
        )?;
        // Review R-ROUTE2-PHASEC-LEAF L1: every stage equal to native, not only the point and the
        // post-rounds draw: `λ`, the claimed sum, the residual, each member's padded term and the
        // rebuilt sum.
        let native = walk
            .native
            .clone()
            .ok_or_else(|| format!("route 2: group {g} has no native phase-C values"))?;
        if native.terms.len() != ds.terms.len() {
            return Err(format!(
                "route 2: group {g}: {} native terms, {} data-shape",
                native.terms.len(),
                ds.terms.len()
            ));
        }
        for (x, y) in [
            (ds.lambda, native.lambda),
            (ds.claimed, native.claimed),
            (ds.residual, native.residual),
            (ds.rebuilt, native.rebuilt),
        ]
        .into_iter()
        .chain(ds.terms.iter().copied().zip(native.terms.iter().copied()))
        {
            b.assert_eq_ext(x, y);
        }
        let native_r = walk
            .points
            .iter()
            .max_by_key(|p| p.len())
            .ok_or("route 2: a walk point")?
            .clone();
        if native_r.len() != argue_plan.num_vars {
            return Err(format!(
                "route 2: group {g}'s walk point is not its constraint point"
            ));
        }
        for (x, y) in ds.point.iter().zip(&native_r) {
            b.assert_eq_ext(*x, *y);
        }
        let entry = walk
            .entry
            .clone()
            .ok_or_else(|| format!("route 2: group {g} has no phase-C tap"))?;
        let x = ds.transcript.clone().sample_ext(b);
        let y = entry.clone().sample_ext(b);
        b.assert_eq_ext(x, y);
        r2_phase_c_done = true;
    }
    #[cfg(test)]
    stage_marks::mark("walk", b.emitted());
    if let Some(local) = &local
        && local_fault!(LocalStateLast)
    {
        fork.absorb_state(b, local.state);
    }

    // Route 2, piece 10 (B7a): the class, the test fault's program arms, and in the REPLACING mode
    // the carried absorb from the phase-C tap right here: its `γ` and its outgoing fork are the
    // ones the native chains, `γ'` and the prepared opening run on (the argue skipped the factor
    // absorb; the chains skip the column absorb). Its second-occurrence cells come before the
    // group's chain words (`group_arena_words` in the same mode).
    #[cfg(feature = "r2-fault")]
    let (r2_mutation, r2_assert) = super::route2_open::r2_fault_program();
    #[cfg(not(feature = "r2-fault"))]
    let (r2_mutation, r2_assert) = (super::route2_open::CarriedMutation::Honest, true);
    let mut carried_gamma = None;
    let mut carried_table = None;
    let mut r2_carried_instrs = 0usize;
    if let Some(nmax) = r2_replaced {
        let entry = walk
            .entry
            .clone()
            .ok_or_else(|| format!("route 2 (replace): group {g} has no phase-C tap"))?;
        let before = b.emitted();
        let (gamma, table, out) = match r2_stream.take() {
            Some((table, count)) => {
                let (gamma, out) =
                    super::route2_open::emit_carried_entry_on(b, entry, &table, count, r2_mutation);
                (gamma, table, out)
            }
            None => super::route2_open::emit_carried_entry_in_leaf(
                b,
                arena,
                at,
                entry,
                &walk.values,
                nmax,
                r2_mutation,
            )?,
        };
        r2_carried_instrs = b.emitted() - before;
        fork = out;
        carried_gamma = Some(gamma);
        carried_table = Some(table);
    }

    // The group's opening, against its own carried roots, its answers
    // carried at its own commit-time point — the front's root and answer
    // cells, never a second copy. A local group drew its point before its
    // local argue, from the same transcript.
    if r2_prefix.is_some() {
        return Err(format!(
            "route 2 D12.3: group {g}'s local state has no routed stream to enter"
        ));
    }
    let point = match (local, &r2_entry) {
        (Some(local), _) => local.point,
        (None, _) if r2_spec.is_some() => r2_spec.map(|s| s.0).expect("a speculative point"),
        // Review R-ROUTE2-DESC-LEAF H1: a bounded group's commit-time OOD entry absorbs the
        // descriptor's (h, t) cells and refuses z0 in the domain selected by h's one-hot; its
        // point spans the widest admitted h.
        (None, Some(o)) => {
            let label = group_commit_label(plan, Some(front), g)?;
            emit_r2_commit_ood_entry(b, label, o, group_roots, config, dw)?.0
        }
        (None, None) => {
            let label = group_commit_label(plan, Some(front), g)?;
            emit_commit_ood_transcript_labelled(b, label, layout, config, group_roots).0
        }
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
    #[cfg(test)]
    stage_marks::mark("ood-point", b.emitted());
    let chain = plan.chain_shape(layout.n_stack());
    // Packer / arena layout (review R-ROUTE2-H1-CLOSING M2): the replacing `-chain` leaf hints a
    // variable group's chain at its class envelope's fixed offsets (`at` advances by the class
    // constant), never at the layout's (h, t); the native chain is not hinted (no native word,
    // the final value included, is read in that mode).
    let r2_envelope = r2_chain_envelope(plan, g)?.map(|env| {
        eprintln!(
            "R2ENV group {g}: chain at its class envelope, {} words at arena word {} (layout ({}, {}))",
            env.words(),
            *at,
            layout.n_stack(),
            layout.num_polys()
        );
        super::route2_open::hint_envelope(b, arena, at, &env)
    });
    #[cfg(test)]
    let verify_opening = checks.opening;
    #[cfg(not(test))]
    let verify_opening = true;
    // The value-blind opening ([`super::whir_epoch::emit_group_opening`]: the chains hinted, then
    // the walk) for a verified native opening (no envelope, route-2 leaf or carried `γ`): decided
    // here, BEFORE the chains are hinted; its chains are the body's, none are hinted here.
    let opening_body = super::whir_epoch::opening_in_body(
        verify_opening
            && r2_envelope.is_none()
            && plan.route2_leaf.is_none()
            && carried_gamma.is_none(),
        &chain,
    );
    // The body's opening groups its columns by their claimed points as the argue forms them, from
    // the shapes alone.
    let point_keys = opening_body.then(|| {
        super::whir_stacked::point_keys(
            &argue_plan
                .shapes
                .iter()
                .map(|s| s.shifted)
                .collect::<Vec<_>>(),
            &shapes.iter().map(|s| s.num_vars).collect::<Vec<_>>(),
            &shapes.iter().map(|s| s.num_columns).collect::<Vec<_>>(),
        )
    });
    let held = match (&r2_envelope, opening_body) {
        (_, true) => super::whir_epoch::GroupChains {
            finals: Vec::new(),
            storage: Vec::new(),
            runs: Vec::new(),
        },
        (Some(_), false) => super::whir_epoch::GroupChains {
            finals: vec![b.ext_const(&FEE::zero())],
            storage: Vec::new(),
            runs: chain.chains(layout.num_polys()),
        },
        (None, false) => hint_group_chains_shaped(b, arena, at, layout.num_polys(), &chain),
    };
    if r2_envelope.is_some() && held.runs.len() != 1 {
        return Err(format!(
            "group {g}: a variable group's chain is not one run"
        ));
    }
    let openings: Vec<_> = held
        .storage
        .iter()
        .map(super::whir_chain::RoundStorage::openings)
        .collect();
    let mut rounds: Vec<Vec<super::whir_chain::ChainRoundWires<'_>>> = held
        .storage
        .iter()
        .zip(&openings)
        .map(|(chain, (current, next))| chain.wires(current, next))
        .collect();
    // The envelope mode's run carries no native round wires.
    rounds.resize_with(held.runs.len(), Vec::new);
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
    let mut native_gamma = None;
    // The differential's checkpoints beyond `γ` start from the native transcript right after its
    // `γ` draw.
    let mut native_after_gamma = None;
    let differential = plan.route2_leaf.as_ref().is_some_and(|r| !r.replace);
    // D-ROUTE2-OPENINGS piece 10 in the leaf (`-chain`): a variable-shape group's (D6: F, W, the
    // last K, P) chain by the composed data-shape chain at its class's envelope.
    let bounded_chain = match plan.route2_leaf.as_ref().filter(|r| r.chain) {
        None => None,
        Some(_) => {
            let classes = crate::block_whir::slot_plan::frame_classes(frame);
            let last_k = crate::block_whir::slot_plan::last_k_of(&classes);
            // One predicate with the packer's (`r2_variable_group`).
            let variable = r2_variable_group(plan, g);
            // A column ordinal's bits: above the stream's capacity (the replacing mode's, the
            // class cap in the differential).
            let nmax = r2_replaced
                .or_else(|| super::route2_open::column_cap(r2_class))
                .unwrap_or(walk.values.len());
            #[cfg(feature = "r2-fault")]
            let share = super::route2_open::r2_fault_share();
            #[cfg(not(feature = "r2-fault"))]
            let share = super::route2_open::ShareMutation::Honest;
            // Item 3 (H1): the group's opening cells from descriptor v4 (`r2_entry`, the same
            // cells the commit-OOD entry absorbed; emission checks in `r2_chain_opening`).
            let r2_opening = r2_chain_cells.clone();
            if variable != r2_opening.is_some() && front.r2_desc.is_some() {
                return Err(format!("group {g}: a variable group without opening cells"));
            }
            // Item 3 (b): each member's descriptor cells for the share (B1's presence and unary,
            // the member record's ordinal and pieces): phase C's same cells.
            let r2_member_cells = if variable {
                R2GroupCells::of(plan, front, g, walk.widths.len())?.map(|c| {
                    match &r2_chain_slots {
                        // SHARES H2: every list position, absent ones included (presence 0, zero
                        // unary, ordinal and pieces: their claims and weights are zero).
                        Some((_, positions)) => {
                            // TEST FAULT (feature `r2-fault`, prototype only; must not exist in any
                            // PR): `h2-absent-present` claims the first ABSENT slot present in the
                            // opening's members (its ordinal, pieces and unary still zero): the
                            // share's width check must refuse it.
                            // `h2-present-absent` (review R-ROUTE2-ROUNDS L2, the converse): the
                            // first PRESENT slot claimed absent there: must be refused too.
                            #[cfg(feature = "r2-fault")]
                            let flip = match super::route2_open::r2_fault_word()
                                .as_deref()
                                .filter(|_| super::route2_open::r2_fault_target(g))
                            {
                                Some("h2-absent-present") => {
                                    positions.iter().position(|p| !c.table_slot.contains(p))
                                }
                                Some("h2-present-absent") => {
                                    positions.iter().position(|p| c.table_slot.contains(p))
                                }
                                _ => None,
                            };
                            #[cfg(not(feature = "r2-fault"))]
                            let flip: Option<usize> = None;
                            let flip_to_absent =
                                flip.is_some_and(|i| c.table_slot.contains(&positions[i]));
                            if let Some(i) = flip {
                                eprintln!(
                                    "R2FAULT {}: group {g} list position {i} (class position {}, \
                                     {}) claimed {}",
                                    if flip_to_absent {
                                        "h2-present-absent"
                                    } else {
                                        "h2-absent-present"
                                    },
                                    positions[i],
                                    if flip_to_absent { "present" } else { "absent" },
                                    if flip_to_absent { "absent" } else { "present" }
                                );
                            }
                            let one = b.felt_const(FE::one());
                            let zero_p = b.felt_const(FE::zero());
                            positions
                                .iter()
                                .enumerate()
                                .map(|(i, &p)| {
                                    (
                                        super::route2_open::MemberOpenCells {
                                            present: match (flip == Some(i), flip_to_absent) {
                                                (true, true) => zero_p,
                                                (true, false) => one,
                                                _ => c.slots[p].presence,
                                            },
                                            ord0: c.ord0_all[p],
                                            pieces: c.pieces_all[p].clone(),
                                        },
                                        c.slots[p].unary.clone(),
                                    )
                                })
                                .collect::<Vec<_>>()
                        }
                        None => (0..walk.widths.len())
                            .map(|t| {
                                let slot = c.slot(t);
                                (
                                    super::route2_open::MemberOpenCells {
                                        present: slot.presence,
                                        ord0: c.ord0[t],
                                        pieces: c.pieces[t].clone(),
                                    },
                                    slot.unary.clone(),
                                )
                            })
                            .collect::<Vec<_>>(),
                    }
                })
            } else {
                None
            };
            // SHARES H2: the slot list's widths (kind constants) and phase C's point, only with the
            // descriptor's per-slot cells (fail closed: never the slot widths over member cells).
            let slot_members = match (&r2_chain_slots, &r2_member_cells) {
                (Some((widths, _)), Some(_)) => Some(widths.clone()),
                _ => None,
            };
            match super::route2_open::opening_envelope(r2_class, Some(g) == last_k) {
                Some((hs, _)) if variable => Some(super::whir_stacked::BoundedChain {
                    cases: hs
                        .map(|h| (h, super::route2_open::chain_case(&frame.config, h, 1)))
                        .collect(),
                    differential,
                    members: slot_members.clone().unwrap_or_else(|| walk.widths.clone()),
                    row_point: slot_members.as_ref().and(r2_row_point.clone()),
                    stream: carried_table.as_ref(),
                    ord_bits: (usize::BITS - nmax.leading_zeros()) as usize,
                    share,
                    dead: std::cell::RefCell::new(super::route2_open::DeadCells::Zero(None)),
                    opening: r2_opening.clone(),
                    member_cells: r2_member_cells.clone(),
                    data_row: {
                        #[cfg(feature = "r2-fault")]
                        let m = super::route2_open::r2_fault_data_row();
                        #[cfg(not(feature = "r2-fault"))]
                        let m = super::route2_open::DataRowMutation::Honest;
                        m
                    },
                    answer_slots: Some(&answers[answer_at..answer_at + plan.answer_slots(g)]),
                    wires: std::cell::RefCell::new(r2_envelope.clone()),
                }),
                _ => None,
            }
        }
    };
    r2_bounded = bounded_chain.is_some();
    if r2_envelope.is_some() && !r2_bounded {
        return Err(format!(
            "group {g}: an envelope chain without its bounded run"
        ));
    }
    if r2_bounded {
        // Route 2 (B7a prototype): the bounded group's members as (columns, height).
        let shapes: Vec<(usize, usize)> = walk
            .widths
            .iter()
            .zip(&walk.points)
            .map(|(&w, p)| (w, p.len()))
            .collect();
        eprintln!(
            "R2SHAPE group {g} class {r2_class} h {} t {}: {shapes:?}",
            layout.n_stack(),
            layout.num_polys()
        );
    }
    if let Some((keys, vars)) = &point_keys {
        native_gamma = Some(super::whir_epoch::emit_group_opening(
            b,
            &mut fork,
            arena,
            at,
            &GroupChainWires {
                layout,
                chains: &[],
                shape: &chain,
                domain: &frame.domains[g],
                ood: Some(OodWires {
                    point: &point,
                    answers: group_answers,
                }),
            },
            &trees,
            group_roots,
            (keys, vars),
            &walk,
        ));
    } else if verify_opening {
        native_gamma = super::whir_epoch::emit_group_walk_chains_gamma(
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
            carried_gamma,
            if differential {
                Some(&mut native_after_gamma)
            } else {
                None
            },
            bounded_chain.as_ref(),
        )
        .first()
        .copied();
    }

    #[cfg(test)]
    stage_marks::mark("opening", b.emitted());
    // Route 2 (B7a mode): the fork the carried chain left, for the prepared handoff's
    // differential below.
    let pre_prepared = plan.route2_leaf.as_ref().map(|_| fork.clone());
    let mut native_prepared_gamma = None;
    // Its prepared stack, against the derived roots: each table's block at
    // that table's point.
    // The test fault's real-data PreparedFreshFork (feature `r2-fault` only): the prepared opening
    // of a replaced group on the phase-C tap instead of the carried chain's outgoing fork.
    #[cfg(feature = "r2-fault")]
    if r2_replaced.is_some()
        && super::route2_open::r2_fault_prepared_fresh()
        && plan.prepared.iter().any(|p| p.group == g)
    {
        fork = walk
            .entry
            .clone()
            .ok_or_else(|| format!("route 2 (fault): group {g} has no phase-C tap"))?;
    }
    for p in plan.prepared.iter().filter(|p| p.group == g) {
        let shape = plan.chain_shape(p.layout.n_stack());
        let held = hint_group_chains_shaped(b, arena, at, p.layout.num_polys(), &shape);
        let roots: Vec<Cell> = p
            .roots
            .iter()
            .flat_map(|root| super::proof_arena::commitment_words_for(&root[..], plan.wrap_hash()))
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
        // LEGS M2 (C item, lane r2e2e-25): in the replacing mode's typed groups the prepared claims
        // are gathered BY SLOT: each prepared table's columns read from the carried stream at its
        // slot's first-ordinal cell (presence-gated), its point phase C's point cut at the table's
        // prepared height (`p.vars`, the ELF's), never the present-table walk's offsets.
        let by_slot = match (
            &r2_member_pos,
            &r2_chain_slots,
            &r2_row_point,
            carried_table.as_ref(),
        ) {
            (Some(pos), Some((_, positions)), Some(rp), Some(table)) => {
                let cells = R2GroupCells::of(plan, front, g, walk.widths.len())?
                    .ok_or_else(|| format!("group {g}: a prepared gather by slot without cells"))?;
                Some((pos, positions, rp, table, cells))
            }
            _ => None,
        };
        for (k, &(slot, _, n)) in p.tables.iter().enumerate() {
            match &by_slot {
                Some((pos, positions, rp, table, cells)) => {
                    let s = *pos
                        .get(slot)
                        .ok_or_else(|| format!("group {g}: prepared member {slot} off the list"))?;
                    let cp = positions[s];
                    let vars = p.vars[k];
                    if vars > rp.len() || walk.points[slot].len() != vars {
                        return Err(format!(
                            "group {g}: prepared table {k} at 2^{vars} rows, its table at 2^{}",
                            walk.points[slot].len()
                        ));
                    }
                    points.extend(std::iter::repeat_n(&rp[..vars], n));
                    // TEST FAULT (feature `r2-fault`, prototype only; must not exist in any PR):
                    // `prep-slot-ord-bump` reads the first prepared table one column on (its
                    // ordinal cell plus one): the prepared opening must refuse it.
                    #[cfg(feature = "r2-fault")]
                    let ord0 = if k == 0
                        && super::route2_open::r2_fault_word().as_deref()
                            == Some("prep-slot-ord-bump")
                    {
                        eprintln!(
                            "R2FAULT prep-slot-ord-bump: group {g} prepared table 0 (list position \
                             {s}) read one column on"
                        );
                        let one = b.felt_const(FE::one());
                        b.add(cells.ord0_all[cp], one)
                    } else {
                        cells.ord0_all[cp]
                    };
                    #[cfg(not(feature = "r2-fault"))]
                    let ord0 = cells.ord0_all[cp];
                    values.extend(super::route2_open::emit_member_columns(
                        b,
                        table,
                        cells.slots[cp].presence,
                        ord0,
                        n,
                    ));
                }
                None => {
                    let column_at = walk.column_at(slot);
                    points.extend(std::iter::repeat_n(walk.points[slot].as_slice(), n));
                    values.extend_from_slice(&walk.values[column_at..column_at + n]);
                }
            }
        }
        // Prepared roots carry no answers: the verifier derives them, so
        // each is a codeword.
        native_prepared_gamma = Some(super::whir_stacked::emit_stacked_verify_chains(
            b, &mut fork, &p.layout, &chains, &points, &values, None, &shape, &p.domain,
        ));
    }
    #[cfg(test)]
    stage_marks::mark("prepared", b.emitted());
    // Route 2, piece 10's first slice (B7a mode, a routed group): the carried opening's entry on
    // the column stream from the fork phase C's last constraint round left, asserted equal to the
    // native opening's `γ` on the same proof.
    let has_prepared = plan.prepared.iter().any(|p| p.group == g);
    if let Some(r2) = plan.route2_leaf.as_ref().filter(|r| !r.replace) {
        // Review L2: a missing piece is an error, never a silent skip.
        let entry = walk
            .entry
            .clone()
            .ok_or_else(|| format!("route 2: group {g} has no phase-C tap"))?;
        let nmax = super::route2_open::column_cap(r2_class).unwrap_or(walk.values.len());
        let (gamma, table, mut carried_tr) = super::route2_open::emit_carried_entry_in_leaf(
            b,
            arena,
            at,
            entry,
            &walk.values,
            nmax,
            r2_mutation,
        )?;
        let native =
            native_gamma.ok_or_else(|| format!("route 2: group {g} has no native gamma"))?;
        // Checkpoints beyond `γ` (review R-ROUTE2-8C-R2 piece 10, admission condition 8): from
        // the carried transcript after `γ` and the native one after its `γ`, the next draw (`γ′`
        // when the group has answers) and, after the same append, the draw after it. Equal
        // `γ` alone fixes the segment's bytes, not the squeeze cursor or the chaining state the
        // later draws read.
        let mut native_tr = native_after_gamma
            .take()
            .ok_or_else(|| format!("route 2: group {g} has no native transcript after gamma"))?;
        #[cfg(feature = "r2-fault")]
        let (skew, assert_checkpoints) = super::route2_open::r2_fault_checkpoint();
        #[cfg(not(feature = "r2-fault"))]
        let (skew, assert_checkpoints) = (false, true);
        if skew {
            let _ = carried_tr.sample_ext(b);
        }
        let carried_cp = super::route2_open::emit_checkpoints_beyond_gamma(b, &mut carried_tr);
        let native_cp = super::route2_open::emit_checkpoints_beyond_gamma(b, &mut native_tr);
        if r2_assert {
            b.assert_eq_ext(gamma, native);
            if assert_checkpoints {
                for (c, n) in carried_cp.into_iter().zip(native_cp) {
                    b.assert_eq_ext(c, n);
                }
            }
        }
        // The P handoff gather: the prepared append from a clone of the NATIVE fork after the
        // native carried chain (review M1: this checks `emit_prepared_gather`'s indexing; the
        // route-2 fork's handoff is the replacing mode's), against the native prepared `γ`.
        if has_prepared {
            let p = plan
                .prepared
                .iter()
                .find(|p| p.group == g)
                .ok_or("a prepared stack")?;
            let fork = pre_prepared.ok_or_else(|| format!("route 2: group {g}: no fork"))?;
            let native = native_prepared_gamma
                .ok_or_else(|| format!("route 2: group {g} has no native prepared gamma"))?;
            let ords: Vec<(usize, usize)> = p
                .tables
                .iter()
                .map(|&(slot, _, n)| (walk.column_at(slot), n))
                .collect();
            let (decode, pages) = ords.split_first().ok_or("an empty prepared stack")?;
            let gamma =
                super::route2_open::emit_prepared_append_in_leaf(b, fork, &table, *decode, pages)?;
            b.assert_eq_ext(gamma, native);
        }
        let _ = r2;
    }
    if let Some(r2) = &plan.route2_leaf {
        // Review L2: one line a group the mode covered (the box script counts them by class).
        eprintln!(
            "R2LEAF group {g} class {r2_class} C {} nmax {} carried instrs {r2_carried_instrs}: {} | prepared {} | chain {} | h {} t {} | phase C {}{}{}{}",
            walk.values.len(),
            r2_replaced.map_or_else(|| "-".to_string(), |n| n.to_string()),
            if r2.replace && r2_replaced.is_some() {
                "gamma from the carried absorb (native absorbs not emitted)"
            } else if r2.replace {
                "native absorb kept (D8: a fixed-count class)"
            } else if r2_assert {
                "gamma, gamma' and a next append asserted equal to native"
            } else {
                "gamma NOT asserted (fault twin)"
            },
            match (has_prepared, r2.replace, r2_replaced.is_some()) {
                (false, _, _) => "none",
                (true, true, true) => "native opening from the route-2 fork",
                (true, true, false) => "native opening on the native fork",
                (true, false, _) => "gather asserted equal to native",
            },
            match (r2_bounded, differential) {
                (false, _) => "native",
                (true, true) => "bounded, data-shape shares, asserted equal to native",
                (true, false) => "bounded, data-shape shares (native not emitted)",
            },
            layout.n_stack(),
            layout.num_polys(),
            if r2_phase_c_done {
                "data shape asserted equal to native".to_string()
            } else if let Some((slots, permuted)) = r2_typed {
                format!(
                    "data shape, typed bodies at capacity: {slots} slots, slot order {} (native not emitted)",
                    if permuted {
                        "permuted"
                    } else {
                        "= member order"
                    }
                )
            } else if r2_phase_c_replaced {
                "data shape (native not emitted)".to_string()
            } else {
                "native".to_string()
            },
            match r2_local_units {
                Some(u) =>
                    format!(" | local stream: {u} units at a fixed route, asserted equal to native"),
                None => String::new(),
            },
            match r2_stream_units {
                // The lead's (a): which branch the muxed absorb takes (any_local's honest value).
                Some(u) => format!(
                    " | local stream: {u} units at data shape (native local argue not emitted), \
                     any_local {}, present local units {}{}",
                    u8::from(r2_any_host),
                    r2_units.as_ref().map_or(0, |lu| lu.unit_of.len()),
                    match (r2_stride_mux, r2_by_pos_form) {
                        (true, true) =>
                            ", phase C local form, stride muxed on any_local, \
                                         local pairs by list position",
                        (true, false) => ", phase C local form, stride muxed on any_local",
                        _ => "",
                    }
                ),
                None => String::new(),
            },
            match &r2_digests {
                Some(d) if d.hinted => format!(
                    " | local digests: data shape, {} steps (native not emitted)",
                    d.walk.len()
                ),
                Some(d) => format!(
                    " | local digests: data shape, {} steps, asserted equal to native",
                    d.walk.len()
                ),
                None => String::new(),
            }
        );
    }
    #[cfg(test)]
    stage_marks::mark("carried-entry", b.emitted());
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
    let _cs = super::builder::census_hook::Scope::new("emit_leaf_tail");
    let Front {
        z, alpha, state, ..
    } = &front.front;
    let (z, alpha) = (*z, *alpha);
    let arena = front.arena;
    // ---- 3. the leaf's share of the bus: Σ p/q, less the COMMIT-bus target on
    // the carrier (commits are indexed from 0 in a block).
    let mut sum: Option<Ext> = None;
    for (p, q) in outputs {
        let _s = super::builder::census_hook::Scope::new("tail_share");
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
    // D13 piece 5: a `-chain` leaf's tail reads the statement's output and id from descriptor
    // v5's OUTPUT and ID cells (digest-bound), not from program constants.
    let r2_tail = match (&front.r2_out, plan.r2_front()) {
        (Some(cells), true) => Some(cells),
        _ => None,
    };
    if carrier && checks.target {
        let target = match r2_tail {
            Some((out, _)) => {
                // TEST FAULT (feature `r2-fault`, prototype only; must not exist in any PR):
                // `out-byte-bump-commitconst` takes the COMMIT target from the program constants.
                #[cfg(feature = "r2-fault")]
                let constant = super::route2_open::r2_fault_word().as_deref()
                    == Some("out-byte-bump-commitconst");
                #[cfg(not(feature = "r2-fault"))]
                let constant = false;
                if constant {
                    eprintln!(
                        "R2FAULT out-byte-bump-commitconst: the COMMIT target from constants"
                    );
                    emit_expected(b, &plan.public_output, 0, z, alpha)
                } else {
                    emit_expected_cells(b, out, 0, z, alpha)
                }
            }
            None if b.uniform_literals() => {
                // The output's bytes are literal slots; the fingerprint reads them as cells.
                let out = out_byte_lits(b, &plan.public_output);
                emit_expected_cells(b, &out, 0, z, alpha)
            }
            None => emit_expected(b, &plan.public_output, 0, z, alpha),
        };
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
    match r2_tail {
        Some((out, id)) => {
            // The differential (`-chain` without `-replace`): the cells equal today's constants.
            if !plan.r2_fixed() {
                for (cell, byte) in out.iter().zip(&plan.public_output) {
                    let c = b.felt_const(FE::from(u64::from(*byte)));
                    b.assert_eq(*cell, c);
                }
                let limbs = super::route2_front::node_limbs(&plan.id);
                for (cell, limb) in id.iter().zip(limbs) {
                    let c = b.felt_const(FE::from(limb));
                    b.assert_eq(*cell, c);
                }
            }
            // The id's limbs as `ID_WORDS` words of four lanes; a 40-byte id's last word is
            // `(l8, l9, 0, 0)`, its spare lanes the zero constant (as `id_words` lays it out).
            for h in 0..super::block_node::ID_WORDS {
                let lanes: [crate::lfm::builder::Felt; 4] =
                    core::array::from_fn(|l| match id.get(4 * h + l) {
                        Some(&c) => c,
                        None => b.felt_const(FE::zero()),
                    });
                let word = b.pack_word(lanes);
                b.public(word);
            }
            for cell in state.iter() {
                b.public(*cell);
            }
            for half in emit_out_halves(b, out) {
                b.public(half.as_cell());
            }
            if let Some(digest) = front.r2_digest {
                assert_eq!(
                    digest.len(),
                    R2_DESC_PUBLIC_WORDS,
                    "a descriptor digest is one node wide"
                );
                for cell in digest.iter() {
                    b.public(*cell);
                }
            }
        }
        None if b.uniform_literals() => {
            // The id words and the output are the statement's: literal slots, the output's
            // halves recomposed from its byte slots (a short last half padded with the zero
            // release constant).
            for word in id_words(&plan.id) {
                let cell = b.digest_lit(word).as_cell();
                b.public(cell);
            }
            for cell in state.iter() {
                b.public(*cell);
            }
            let mut out = out_byte_lits(b, &plan.public_output);
            while !out.len().is_multiple_of(4) {
                out.push(b.felt_const(FE::zero()));
            }
            for half in emit_out_halves(b, &out) {
                b.public(half.as_cell());
            }
        }
        None => {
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
        }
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
        &plan.r2_front_answers(&proof.commit_ood)?,
        plan.r2_descriptor_words(),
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
    let local = block_local_argues(plan, proof)?;
    let mut groups = Vec::with_capacity(plan.partition.leaf(k).len());
    for &g in plan.partition.leaf(k) {
        groups.push(block_group_words(plan, proof, local, g)?);
    }
    check_commit_answers(plan, proof)?;
    Ok(groups)
}

/// The proof's local argues as the plan's format reads them: every group's under local lookups,
/// none without. The plan's format decides whether a proof carries local argues, never the
/// proof: the other kind is refused.
pub(crate) fn block_local_argues<'p>(
    plan: &WhirBlockPlan,
    proof: &'p BlockWhirProof,
) -> Result<Option<&'p [stark::multilinear_table::batched::LocalArgue<GoldilocksExtension>]>, String>
{
    Ok(match (plan.local.is_some(), proof.local.as_slice()) {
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
    })
}

/// Group `g`'s words from the block proof ([`group_arena_words`] over its share of the proof):
/// one group of [`block_leaf_groups`], on its own (`local`: [`block_local_argues`]'s).
pub(crate) fn block_group_words(
    plan: &WhirBlockPlan,
    proof: &BlockWhirProof,
    local: Option<&[stark::multilinear_table::batched::LocalArgue<GoldilocksExtension>]>,
    g: usize,
) -> Result<Vec<LfmWord>, String> {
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
    group_arena_words(
        plan,
        g,
        proof.argues.get(g),
        local
            .map(|argues| argues.get(g).ok_or("the proof is short of local argues"))
            .transpose()?,
        opening,
        prepared,
    )
}

/// The proof's commit-time answers counted against the plan's stacked polynomials (what
/// [`block_leaf_groups`] refuses after its groups).
pub(crate) fn check_commit_answers(
    plan: &WhirBlockPlan,
    proof: &BlockWhirProof,
) -> Result<(), String> {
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
    Ok(())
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
        &plan.r2_front_answers(&proof.commit_ood)?,
        plan.r2_descriptor_words(),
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
    descriptor: &[u64],
    groups: Vec<Vec<LfmWord>>,
    hash: super::edsl::WrapHash,
) -> Vec<Vec<LfmWord>> {
    let mut words: Vec<LfmWord> = roots
        .iter()
        .flat_map(|root| super::proof_arena::commitment_words_for(&root[..], hash))
        .collect();
    words.extend(answers.iter().map(super::word::ext_word));
    // Route 2, item 3: descriptor v4's words after the front's (none off the leaf modes).
    words.extend(descriptor.iter().map(|&w| base_word(FE::from(w))));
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
    let t_all = std::time::Instant::now();
    let mut derive = [0.0f64; 6];
    let frame = &plan.frame;
    let refs = frame.airs.air_refs();
    let r2_list = R2ListCell::new();
    let group_tables = plan.groups.get(g).ok_or("a group the plan does not hold")?;
    let t_d = std::time::Instant::now();
    let owned = Shapes::build(&refs, &frame.shapes, group_tables)?;
    derive[0] += t_d.elapsed().as_secs_f64();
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
        (Some(_), None) if plan.local_classes(g).is_none() => {
            // D12.3b: a local-capable group with no local argue: the walk, then zero local words.
            if r2_early_walk(plan, g) {
                let t_d = std::time::Instant::now();
                let list = r2_list_once(&r2_list, plan, g, &refs, group_tables)?;
                derive[1] += t_d.elapsed().as_secs_f64();
                push_walk_words(&mut words, &list.slot, list.records.len());
                let t_d = std::time::Instant::now();
                let shape = r2_local_unit_shape(plan, g, &refs, group_tables, None, &r2_list)?;
                derive[2] += t_d.elapsed().as_secs_f64();
                push_r2_local_words(&mut words, None, &shape)?;
            }
            None
        }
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
            // D12.2: the partition walk's words first ([`r2_early_walk`]); D12.3a: then the
            // local argue's words in the data-shape stream's layout.
            let data_shape = r2_early_walk(plan, g);
            if data_shape {
                let t_d = std::time::Instant::now();
                let list = r2_list_once(&r2_list, plan, g, &refs, group_tables)?;
                derive[1] += t_d.elapsed().as_secs_f64();
                push_walk_words(&mut words, &list.slot, list.records.len());
                let t_d = std::time::Instant::now();
                let shape =
                    r2_local_unit_shape(plan, g, &refs, group_tables, Some(&**classes), &r2_list)?;
                derive[2] += t_d.elapsed().as_secs_f64();
                push_r2_local_words(&mut words, Some(local), &shape)?;
            }
            let before_local = words.len();
            if !data_shape {
                super::whir_batch::push_local_words(&mut words, local);
            }
            if !data_shape && words.len() - before_local != expected {
                return Err(format!(
                    "group {g}'s local argue carries {} words, its plan {expected}",
                    words.len() - before_local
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
            // D12.3b: a local-capable group with no local argue: the walk, then zero local words.
            if r2_early_walk(plan, g) {
                let t_d = std::time::Instant::now();
                let list = r2_list_once(&r2_list, plan, g, &refs, group_tables)?;
                derive[1] += t_d.elapsed().as_secs_f64();
                push_walk_words(&mut words, &list.slot, list.records.len());
                let t_d = std::time::Instant::now();
                let shape = r2_local_unit_shape(plan, g, &refs, group_tables, None, &r2_list)?;
                derive[2] += t_d.elapsed().as_secs_f64();
                push_r2_local_words(&mut words, None, &shape)?;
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
    // Route 2, B7a: a routed group's words are (after its local argue) its routed stream's
    // wires (the real packer), then the argue's words after phase G; its routing cells are
    // descriptor v4's, in the leaf's front (item 3).
    if let Some(r) = plan.routed(g) {
        super::route2_routing::push_routed_words(
            &mut words,
            &argue.bus_outputs,
            &argue.gkr,
            r.caps,
        )?;
        super::whir_batch::push_batched_words_after_g_at(
            &mut words,
            argue,
            r2_rounds_at_data(plan, g),
        )?;
    } else {
        super::whir_batch::push_batched_words(&mut words, argue);
    }
    if plan.routed(g).is_none() && words.len() - before != expected {
        return Err(format!(
            "group {g}'s batched argue carries {} words, its shapes {expected}",
            words.len() - before
        ));
    }
    // Route 2, piece 10's REPLACING mode: the carried entry runs right after the walk, so its
    // second-occurrence cells come before the group's chain words.
    let replace = plan.route2_leaf.as_ref().is_some_and(|r| r.replace);
    let class = crate::block_whir::slot_plan::frame_classes(frame)[g].unwrap_or('?');
    let cols: Vec<usize> = argue.factor_values.iter().map(Vec::len).collect();
    if let Some(nmax) = plan
        .route2_leaf
        .as_ref()
        .filter(|r| r.replace)
        .and_then(|r| r.carried.get(g).copied().flatten())
    {
        push_second_occurrence_of(&mut words, &argue.factor_values, nmax)?;
        // Item 3 (c): the typed phase C's member-rank words: a carried ROUTED group runs it (F, W,
        // P since D11, the last K since the last-K piece; a full K, C and E are not carried).
        if plan.routed(g).is_some() {
            let t_d = std::time::Instant::now();
            let list = r2_list_once(&r2_list, plan, g, &refs, group_tables)?;
            derive[1] += t_d.elapsed().as_secs_f64();
            let slots = list.records.len();
            push_rank_words(g, &mut words, &refs, group_tables, &list.slot, slots)?;
            if !r2_early_walk(plan, g) {
                push_walk_words(&mut words, &list.slot, slots);
            }
        }
    }
    let layout = &frame.stack_layouts[g];
    let chain = plan.chain_shape(layout.n_stack());
    // Packer / arena layout (review R-ROUTE2-H1-CLOSING M2): in the replacing `-chain` leaf a
    // variable group's chain goes to the class envelope's slots (the native words placed by the
    // reviewed placement, dead slots zero, no final-value word); every other case keeps the native
    // layout. The native words are laid out (and refused) by `push_chains` first either way.
    let t_d = std::time::Instant::now();
    let envelope = r2_chain_envelope(plan, g)?;
    derive[3] += t_d.elapsed().as_secs_f64();
    let mut native = Vec::new();
    push_chains(&mut native, opening, layout.num_polys(), &chain)?;
    // TEST FAULT (feature `r2-fault`, B7a prototype only): the first F group's chain words under
    // a `-chain` mode (on the native words, before any envelope placement).
    #[cfg(feature = "r2-fault")]
    if plan.route2_leaf.as_ref().is_some_and(|r| r.chain)
        && crate::block_whir::slot_plan::frame_classes(frame)
            .iter()
            .position(|&c| c == Some('F'))
            == Some(g)
    {
        let run_shape = super::route2_open::run_shape_at(&chain, layout.num_polys());
        super::route2_open::r2_fault_chain(&mut native, &run_shape);
    }
    match &envelope {
        None => words.extend(native),
        Some(env) => {
            let run_shape = super::route2_open::run_shape_at(&chain, layout.num_polys());
            let t_d = std::time::Instant::now();
            let (cases, _) = r2_chain_cases(plan, g).ok_or("a variable group's cases")?;
            derive[4] += t_d.elapsed().as_secs_f64();
            let t_d = std::time::Instant::now();
            let at = super::route2_open::envelope_layout(&run_shape, &cases)?;
            derive[5] += t_d.elapsed().as_secs_f64();
            if at.template.dims() != env.template.dims() {
                return Err(format!(
                    "group {g}: its chain at ({}, {}) is not at its envelope's dims",
                    layout.n_stack(),
                    layout.num_polys()
                ));
            }
            let before = words.len();
            // `native[0]` is the run's final value (one run: a variable group's joint tree).
            if chain.chains(layout.num_polys()).len() != 1
                || native.len() != 1 + super::whir_chain::RoundStorage::words(&run_shape) as usize
            {
                return Err(format!(
                    "group {g}: a variable group's chain is not one run"
                ));
            }
            super::route2_open::push_envelope_chain(&mut words, &native[1..], &at)?;
            #[cfg(feature = "r2-fault")]
            r2_fault_envelope(plan, g, &mut words[before..], &at);
            let _ = before;
        }
    }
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
    // Route 2, piece 10's first slice: in the differential every group's second column occurrence
    // (`route2_open::emit_carried_entry_in_leaf`), after the prepared chains, at the class's column
    // cap (its own count for a class with none).
    if plan.route2_leaf.is_some() && !replace {
        let c = cols.iter().sum();
        let nmax = super::route2_open::column_cap(class).unwrap_or(c);
        push_second_occurrence_of(&mut words, &argue.factor_values, nmax)?;
    }
    eprintln!(
        "R2T WORDS g={g} class={class} secs={:.4} derive={:.4} words={} split(shapes,typed,local,env,cases,layout)={:.4?}",
        t_all.elapsed().as_secs_f64(),
        derive.iter().sum::<f64>(),
        words.len(),
        derive
    );
    Ok(words)
}

/// Route 2 (D6): group `g` opens at a variable shape (F, W, P, the last K) under a `-chain` leaf; the
/// leaf and the packer read this ONE predicate (the test fault `ZF_R2_ONLYGROUP` included).
pub(crate) fn r2_variable_group(plan: &WhirBlockPlan, g: usize) -> bool {
    if !plan.route2_leaf.as_ref().is_some_and(|r| r.chain) {
        return false;
    }
    let classes = crate::block_whir::slot_plan::frame_classes(&plan.frame);
    let last_k = crate::block_whir::slot_plan::last_k_of(&classes);
    let variable = classes
        .get(g)
        .copied()
        .flatten()
        .is_some_and(|c| super::route2_open::is_variable_class(c, Some(g) == last_k));
    #[cfg(feature = "r2-fault")]
    let variable = variable && super::route2_open::r2_fault_only_group(g);
    variable
}

/// Group `g`'s admitted chain cases (its class's envelope heights at the frame's config) and the
/// class's admitted polynomial counts; `None` for a group with no envelope.
pub(crate) fn r2_chain_cases(
    plan: &WhirBlockPlan,
    g: usize,
) -> Option<(
    Vec<(usize, super::route2_open::ChainCase)>,
    std::ops::RangeInclusive<usize>,
)> {
    let classes = crate::block_whir::slot_plan::frame_classes(&plan.frame);
    let last_k = crate::block_whir::slot_plan::last_k_of(&classes);
    let class = classes.get(g).copied().flatten()?;
    let (hs, polys) = super::route2_open::opening_envelope(class, Some(g) == last_k)?;
    Some((
        hs.map(|h| (h, super::route2_open::chain_case(&plan.frame.config, h, 1)))
            .collect(),
        polys,
    ))
}

/// Packer / arena layout (review R-ROUTE2-H1-CLOSING M2): group `g`'s chain envelope in the
/// REPLACING `-chain` leaf (a variable group; [`r2_variable_group`]): the class's envelope layout
/// (its template's dims checked at every admitted `(h, t)`). `None` for every other group, the
/// differential and the default leaf (the native layout).
pub(crate) fn r2_chain_envelope_inner(
    plan: &WhirBlockPlan,
    g: usize,
) -> Result<Option<Arc<super::route2_open::EnvelopeLayout>>, String> {
    if !plan
        .route2_leaf
        .as_ref()
        .is_some_and(|r| r.chain && r.replace)
        || !r2_variable_group(plan, g)
    {
        return Ok(None);
    }
    let (cases, polys) = r2_chain_cases(plan, g)
        .ok_or_else(|| format!("group {g}: a variable group without an envelope"))?;
    super::route2_open::envelope_of(&|h| plan.chain_shape(h), &cases, polys).map(Some)
}

/// TEST FAULT (feature `r2-fault`; MUST NOT EXIST IN ANY PR): the packer / arena layout's arms on
/// the replacing leaf's envelope words. `chain-env-dead-a-index[-noassert]` /
/// `chain-env-dead-a-tail[-noassert]`: lane 0 of the first class (a) cell (a dead round-0 index
/// message / a dead tail message) set to one in the FIRST variable group (group order) whose
/// layout has such a cell (level 1 must fail; the `-noassert` twin drops that assert);
/// `chain-env-dead-b`: junk of each cell's kind in EVERY class (b) cell of every variable group
/// (must prove). Logs where each arm lands.
#[cfg(feature = "r2-fault")]
fn r2_fault_envelope(
    plan: &WhirBlockPlan,
    g: usize,
    words: &mut [LfmWord],
    layout: &super::route2_open::EnvelopeLayout,
) {
    use super::route2_open::{DeadSlot, EnvelopeSlot};
    let Some(word) = super::route2_open::r2_fault_word() else {
        return;
    };
    let target = match word.as_str() {
        "chain-env-dead-a-index" | "chain-env-dead-a-index-noassert" => DeadSlot::IndexMessage,
        "chain-env-dead-a-tail" | "chain-env-dead-a-tail-noassert" => DeadSlot::TailMessage,
        "chain-env-dead-b" => {
            let mut n = 0usize;
            for (k, slot) in layout.slots.iter().enumerate() {
                if let EnvelopeSlot::Dead(s, kind) = *slot
                    && !s.asserted()
                {
                    words[k] = super::route2_open::dead_junk(kind, k as u64);
                    n += 1;
                }
            }
            eprintln!("R2FAULT chain-env-dead-b: group {g}: {n} class (b) cells of junk");
            return;
        }
        _ => return,
    };
    let has = |l: &super::route2_open::EnvelopeLayout| {
        l.slots
            .iter()
            .position(|s| matches!(s, EnvelopeSlot::Dead(d, _) if *d == target))
    };
    // The first variable group (group order) whose layout at its (h, t) has a cell of the target.
    let first = (0..plan.frame.stack_layouts.len()).find(|&x| {
        r2_chain_envelope(plan, x).ok().flatten().is_some()
            && r2_chain_cases(plan, x).is_some_and(|(cases, _)| {
                let l = &plan.frame.stack_layouts[x];
                let run =
                    super::route2_open::run_shape_at(&plan.chain_shape(l.n_stack()), l.num_polys());
                super::route2_open::envelope_layout(&run, &cases).is_ok_and(|at| has(&at).is_some())
            })
    });
    if first != Some(g) {
        // Logged once, from the first envelope group (group 0 never reaches this function).
        let lowest = (0..plan.frame.stack_layouts.len())
            .find(|&x| r2_chain_envelope(plan, x).ok().flatten().is_some());
        if lowest == Some(g) && first.is_none() {
            eprintln!("R2FAULT {word}: VACUOUS: no variable group has a {target:?} cell");
        }
        return;
    }
    let k = has(layout).expect("the target group's cell");
    words[k][0] += FE::one();
    eprintln!("R2FAULT {word}: group {g} envelope word {k} ({target:?}) set nonzero");
}

/// The packer's second column occurrence of a group (route 2, B7a), at capacity `nmax` (the
/// emission's: the differential's class cap, or the replacing mode's [`super::route2_open::replace_cap`]).
fn push_second_occurrence_of(
    words: &mut Vec<LfmWord>,
    factor_values: &[Vec<crate::tables::types::FEE>],
    nmax: usize,
) -> Result<(), String> {
    #[cfg(feature = "r2-fault")]
    let c = factor_values.iter().map(Vec::len).sum();
    #[cfg(feature = "r2-fault")]
    let before = words.len();
    super::route2_open::push_second_occurrence(words, factor_values, nmax);
    #[cfg(feature = "r2-fault")]
    super::route2_open::r2_fault(&mut words[before..], c, nmax)?;
    Ok(())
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
    /// Design B's key-path verifier ([`Self::Verifier`]'s roots), its plan's lean parts read off
    /// the release shape table ([`lean_plan::ShapeTable`], the walk's own): governance from the
    /// statement's keyed descriptor, each LOCAL group's shapes and class split (no other group's),
    /// and no group cost (its one leaf's partition reads none). The same plan
    /// (`lean_plan::compare_verifier_plans`).
    VerifierLean(KeyMode<'a>, &'static lean_plan::ShapeTable),
    /// The prover's own.
    Given(&'a [(usize, Vec<Commitment>)]),
    /// The prover's own, its level 1 asked for route 2's fixed leaf ([`R2_FIXED_LEAF_MODE`], in
    /// [`R2GovMode::Route2Leaf`]): the prover's side of the fixed route, by this argument alone
    /// ([`super::levels::FixedRequest`]). A statement governance does not take derives today's
    /// leaf here, and the prover then derives its plan again under [`Self::Given`].
    GivenFixed(&'a [(usize, Vec<Commitment>)]),
    /// Route 2's fixed-key builder (closing chain piece 6): committed on the host like
    /// [`Self::Commit`], in [`R2GovMode::Route2Leaf`] with the fixed chain's leaf
    /// ([`R2_FIXED_LEAF_MODE`]), by this argument alone, never from the environment.
    KeyBuild,
}

/// The route-2 leaf mode of the fixed chain, as `ZF_R2_LEAF` names it (the mode the N6 card run
/// measured): the staircase with D7's tight F caps, the carried replace, the closing chain.
pub(crate) const R2_FIXED_LEAF_MODE: &str = "stair-replace-chain";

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
    /// A key's entry found by the stack's inputs, no column built.
    KeyInputs,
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
    // A trusted key's entry found by the stack's inputs: its columns are
    // never built ([`stack_inputs_digest`]). A miss takes the column digest.
    // A key with no index (version 1, or a capture) skips the hash.
    let inputs_digest = || {
        let pages = inputs.tables.iter().map(|table| match table {
            TableInput::Decode { .. } => None,
            TableInput::Page { config, .. } => Some(config.as_ref()),
        });
        stack_inputs_digest(
            frame.decoded.elf_digest(),
            &inputs.tag,
            &inputs.config,
            shapes,
            pages,
        )
    };
    let indexed = match &*key {
        KeyMode::Read(key) | KeyMode::Strict(key) => Some(*key),
        _ => None,
    };
    if let Some(key) = indexed
        && key.has_inputs()
    {
        let digest = inputs_digest();
        if let Some(roots) = key.roots_by_inputs(&digest) {
            return Ok((roots.to_vec(), Some(PendingRoot::KeyInputs)));
        }
    }
    // The release key build: a stack the key already holds by its inputs is taken from it.
    let capture_inputs = match &*key {
        KeyMode::CaptureInputs(k) => {
            let d = inputs_digest();
            if let Some(roots) = k.lock().unwrap().roots_by_inputs(&d) {
                return Ok((roots.to_vec(), Some(PendingRoot::KeyInputs)));
            }
            Some(d)
        }
        _ => None,
    };
    if matches!(key, KeyMode::Strict(_)) {
        let names: Vec<String> = inputs
            .tables
            .iter()
            .map(|table| match table {
                TableInput::Decode { .. } => "DECODE".to_string(),
                TableInput::Page { config, .. } => format!("PAGE@{:#x}", config.page_base),
            })
            .collect();
        return Err(crate::Error::Prover(format!(
            "the prepared stack [{}] (shapes {shapes:?}) is not in the release key: refused",
            names.join(" ")
        )));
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
    match (key, digest, capture_inputs) {
        (KeyMode::Capture(entries), Some(digest), _) => {
            entries.insert(*digest.as_bytes(), roots.clone());
        }
        (KeyMode::CaptureInputs(k), Some(digest), Some(by)) => {
            k.lock()
                .unwrap()
                .insert_by_inputs(&by, &digest, roots.clone())
                .map_err(crate::Error::Prover)?;
        }
        _ => {}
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

struct Blake3Hasher(blake3::Hasher);

impl Hasher for Blake3Hasher {
    fn write(&mut self, bytes: &[u8]) {
        self.0.update(bytes);
    }

    fn finish(&self) -> u64 {
        u64::from_le_bytes(*self.0.finalize().as_bytes().first_chunk::<8>().unwrap())
    }
}

/// The digest of what a prepared stack's columns are a function of: the
/// ELF (its transcript digest), the format tag, the commitment config, the
/// stack's shapes and, table by table in stack order, DECODE (its columns
/// read the ELF alone) or a page's whole config. A trusted key maps it to the
/// stack's column digest ([`stack_digest`]), so a verifier finds its roots
/// without building the columns. Two stacks with one inputs digest have the
/// same columns *under the column builders that wrote the key*; a stack
/// whose inputs differ in any byte only misses.
///
/// Every value is encoded as explicit little-endian bytes, never through
/// `std::hash::Hash` (whose stream is not stable across toolchains); the
/// config goes in by its derived `Debug` text, which names every field, as
/// [`super::verifier_key`]'s format digest already does for the block format.
pub(super) fn stack_inputs_digest<'p>(
    elf_digest: &multilinear::whir_commit::Commitment,
    tag: &[u8],
    config: &ChainConfig,
    shapes: &[(usize, usize)],
    pages: impl IntoIterator<Item = Option<&'p crate::tables::page::PageConfig>>,
) -> blake3::Hash {
    // ★ BUMP RULE. A key hit skips building the columns, so a key written by
    // an older build keeps returning that build's roots. Bump this word
    // whenever the prepared columns computed from given inputs change: the
    // DECODE builder (`Elf::load`'s executable segments,
    // `decode::instructions_from_elf`, `decode::preprocessed_columns`), the
    // page builder (`page_w::preprocessed_columns`) or the stack layout
    // (`group_stacks`). Old index entries then miss and the verifier falls
    // back to the column digest. v2 (N1): the key builder's stack order is the page group's
    // (`slot_plan::page_group_order`). `the_prepared_columns_of_a_fixture_elf_are_pinned`
    // (verifier_key.rs) reds on any such change.
    const DOMAIN: &[u8] = b"lambda-vm/prepared-stack-inputs/v2\0";
    let mut hash = blake3::Hasher::new();
    let len = |hash: &mut blake3::Hasher, n: usize| {
        hash.update(&(n as u64).to_le_bytes());
    };
    hash.update(DOMAIN);
    hash.update(elf_digest);
    len(&mut hash, tag.len());
    hash.update(tag);
    let config = format!("{config:?}");
    len(&mut hash, config.len());
    hash.update(config.as_bytes());
    len(&mut hash, shapes.len());
    for &(vars, width) in shapes {
        len(&mut hash, vars);
        len(&mut hash, width);
    }
    let mut tables = 0usize;
    for page in pages {
        tables += 1;
        match page {
            None => {
                hash.update(&[0]);
            }
            Some(page) => {
                // Exhaustive: a field added to the config must be encoded here.
                let crate::tables::page::PageConfig {
                    page_base,
                    init_values,
                    is_private_input,
                } = page;
                hash.update(&[1]);
                hash.update(&page_base.to_le_bytes());
                hash.update(&[u8::from(*is_private_input)]);
                match init_values {
                    None => {
                        hash.update(&[0]);
                    }
                    Some(bytes) => {
                        hash.update(&[1]);
                        len(&mut hash, bytes.len());
                        hash.update(bytes);
                    }
                }
            }
        }
    }
    len(&mut hash, tables);
    hash.finalize()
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

/// Round 3d piece 4: the design-B host verifier's lean plan (a child, to compare against this
/// plan's fields).
#[path = "lean_plan.rs"]
pub mod lean_plan;

/// Design B's K / C replay, stage 1: the shared classifier and its canonical key.
#[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
#[path = "whir_block_kc.rs"]
pub(crate) mod kc;

#[cfg(test)]
#[cfg(not(feature = "blake2b-320"))] // PoC: 32-byte-node test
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

/// D10 (CPU) at the bus: ONE program over the canonical CPU shape (`ts_base` 0) with the
/// per-interaction extras `θ·Σ_p δ_p·α^{p+1}` from a HINTED `θ` equals the native claim statements
/// of the CPU AIR at `ts_base` 0 and at `ts_base` 4·2^20 (each at its own `θ`); `θ` swapped (the
/// other instance's) gives another value.
#[cfg(all(test, not(feature = "blake2b-320")))]
mod d10_tests {
    use super::*;
    use crate::lfm::compiler::compile;
    use crate::lfm::executor::execute;
    use crate::lfm::word::{base_word, ext_word, word_as_ext};

    #[test]
    fn one_canonical_cpu_program_is_every_instance_at_its_ts_base() {
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let air =
            |ts: u64| -> crate::VmAir { Box::new(crate::table_airs::create_cpu_air(&opts, ts)) };
        let (canon, unit) = (air(0), air(1));
        let (width, vars) = (stark::traits::AIR::trace_layout(&*canon).0, 4);
        let bus_of = |a: &crate::VmAir| -> Vec<InteractionShape<GoldilocksExtension>> {
            let mut s =
                Shapes::build(&[&**a as &DynAir<'_>], &[(width, vars)], &[0]).expect("a CPU shape");
            s.buses.swap_remove(0)
        };
        let cb = bus_of(&canon);
        // Review R-ROUTE2-D10 L2: `δ` and the extras from the emission's own code paths
        // ([`r2_cpu_instance_delta`], [`route2_phase_c::emit_cpu_extras`]).
        let (delta, _) = r2_cpu_instance_delta(&*canon, &*unit, &*canon, width, vars, 0)
            .expect("the canonical is its own instance at ts_base 0");
        let on: usize = delta.iter().flatten().filter(|&&x| x).count();
        assert!(on > 0, "the CPU bus carries ts_base somewhere");
        let slots = 1 + cb
            .iter()
            .flat_map(|sh| {
                sh.elements
                    .iter()
                    .chain(std::iter::once(&sh.numerator))
                    .flat_map(|a| a.terms().iter().map(|(slot, _)| *slot))
            })
            .max()
            .unwrap_or(0);
        let np = super::super::whir_bus::alpha_powers_read(&cb);
        let iv = super::super::whir_bus::claim_point_vars(cb.len(), 0);
        // Arena: theta, z, alpha, the claim point, the values (the last one the weight).
        let program = |shapes: &[InteractionShape<GoldilocksExtension>], extras: bool| {
            let mut b = LfmBuilder::new();
            let a = b.declare_arena((3 + iv + slots + 1) as u32);
            let theta = b.hint_felt(a, 0);
            let z = b.hint_word(a, 1).as_ext();
            let alpha = b.hint_word(a, 2).as_ext();
            let point: Vec<Ext> = (0..iv)
                .map(|i| b.hint_word(a, (3 + i) as u32).as_ext())
                .collect();
            let values: Vec<Ext> = (0..=slots)
                .map(|i| b.hint_word(a, (3 + iv + i) as u32).as_ext())
                .collect();
            let powers = super::super::whir_poly::emit_challenge_powers(&mut b, alpha, np);
            let ex: Option<Vec<Ext>> = extras.then(|| {
                super::super::route2_phase_c::emit_cpu_extras(&mut b, &delta, theta, &powers)
            });
            let out = super::super::whir_bus::emit_claim_statements_with(
                &mut b,
                shapes,
                &super::super::whir_bus::BusInputs {
                    claim_point: &point,
                    num_row_vars: 0,
                    z,
                    alpha_powers: &powers,
                    values: &values,
                    weight: slots,
                },
                ex.as_deref(),
            );
            b.public(out.numerator.as_cell());
            b.public(out.denominator.as_cell());
            compile(b.finish())
        };
        let fee = |k: u64| {
            let f = |x: u64| FE::from(k.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(x) >> 3);
            FEE::new([f(1), f(2), f(3)])
        };
        let run = |p: &crate::lfm::compiler::LfmProgram, theta: u64| -> Vec<FEE> {
            let mut words = vec![
                base_word(FE::from(theta)),
                ext_word(&fee(7)),
                ext_word(&fee(11)),
            ];
            words.extend((0..iv).map(|i| ext_word(&fee(100 + i as u64))));
            words.extend((0..=slots).map(|i| ext_word(&fee(1000 + i as u64))));
            execute(p, &[words])
                .expect("executes")
                .public_words
                .iter()
                .map(|(_, w)| word_as_ext(w).expect("ext"))
                .collect()
        };
        let data = program(&cb, true);
        let big = crate::tables::cpu::TIMESTAMP_STRIDE << 20;
        for ts in [0u64, big] {
            let native = program(&bus_of(&air(ts)), false);
            assert_eq!(
                run(&data, ts),
                run(&native, 0),
                "ts_base {ts}: one program, the native value"
            );
        }
        let native0 = program(&bus_of(&air(0)), false);
        assert_ne!(
            run(&data, big),
            run(&native0, 0),
            "a swapped ts_base is another value"
        );
        // Review R-ROUTE2-D10 section D, mutants (a) and (b) of the extras: each executes, to
        // another value than the native instance's at the same ts_base.
        use super::super::route2_phase_c::{D10_MUTANT, D10Mutant};
        let native_big = run(&program(&bus_of(&air(big)), false), 0);
        for mutant in [
            D10Mutant::ExtraDropped,
            D10Mutant::DeltaShifted,
            D10Mutant::AlphaP,
        ] {
            D10_MUTANT.with(|c| c.set(mutant));
            let wrong = program(&cb, true);
            D10_MUTANT.with(|c| c.set(D10Mutant::Honest));
            assert_ne!(
                run(&wrong, big),
                native_big,
                "{mutant:?} executes to another value"
            );
        }
        assert_eq!(run(&program(&cb, true), big), native_big, "honest again");
        println!(
            "D10 CPU: {} interactions, {on} elements carry ts_base; the extras' mutants \
             (dropped, shifted, alpha^p) execute wrong",
            cb.len()
        );
    }

    /// Review R-ROUTE2-LOCALTIE (2): D10's local branch on the laptop. The canonical CPU AIR has
    /// no interaction on `LOCAL_BUSES` (READ: only KECCAK_RND's are rewritten onto them), so its
    /// global class (`ClassTables::split`) is every interaction and [`r2_cpu_global_class`] is the
    /// identity; an interaction marked local is dropped from `δ` and the bus when it carries no
    /// `ts_base`, and refused when it does. The card's D differential and `d10-ts-swap` on
    /// 25475471's local group 11 are the real-data evidence (r2e-localc-ok.sh 241053435).
    #[test]
    fn d10s_local_branch_is_the_global_class_split() {
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let air =
            |ts: u64| -> crate::VmAir { Box::new(crate::table_airs::create_cpu_air(&opts, ts)) };
        let (canon, unit) = (air(0), air(1));
        let width = stark::traits::AIR::trace_layout(&*canon).0;
        let on_local: Vec<bool> = canon
            .bus_interactions()
            .iter()
            .map(|i| crate::tables::local_bytes::LOCAL_BUSES.contains(&i.bus_id))
            .collect();
        assert!(on_local.iter().all(|&l| !l), "CPU has no local interaction");
        let layout = crate::multilinear_prove::layout_of(&*canon, width, 4).expect("layout");
        let statements = [layout.statement()];
        let split = stark::multilinear_table::batched::ClassTables::split(
            &statements,
            &crate::tables::local_bytes::LOCAL_BUSES,
            false,
        );
        assert_eq!(split.members, vec![0], "CPU is in the global class");
        let (delta, bus) =
            r2_cpu_instance_delta(&*canon, &*unit, &*canon, width, 4, 0).expect("delta");
        let n = delta.len();
        assert_eq!(
            split.buses[0].len(),
            n,
            "the global class is every interaction"
        );
        let (d, bu) = r2_cpu_global_class(&on_local, delta.clone(), bus).expect("identity");
        assert_eq!((d.len(), bu.len()), (n, n));
        assert_eq!(d, delta, "the identity on CPU");
        let quiet = (0..n)
            .find(|&j| !delta[j].contains(&true))
            .expect("an interaction without ts");
        let loud = (0..n)
            .find(|&j| delta[j].contains(&true))
            .expect("an interaction with ts");
        let mark = |j: usize| -> Vec<bool> { (0..n).map(|k| k == j).collect() };
        let fresh = || r2_cpu_instance_delta(&*canon, &*unit, &*canon, width, 4, 0).expect("delta");
        let (d0, b0) = fresh();
        let (d, bu) = r2_cpu_global_class(&mark(quiet), d0, b0).expect("a quiet local interaction");
        assert_eq!((d.len(), bu.len()), (n - 1, n - 1), "dropped from both");
        let (d1, b1) = fresh();
        let e =
            r2_cpu_global_class(&mark(loud), d1, b1).expect_err("a ts-carrying local interaction");
        assert!(e.contains("carries ts_base"), "{e}");
    }

    /// Review R-ROUTE2-D10 L2 and mutants (c)-(e): [`route2_phase_c::emit_cpu_ts_bases`] on hinted
    /// B1 cells (classes `CFFP`: six CPU slots, then five in each F group with other kinds
    /// between) equals `tables::cpu::timestamp_bases` over the present CPU slots in record order,
    /// with absent CPU slots before present ones (inside an F group and across groups) and
    /// present non-CPU slots between. Each mutant executes to another value at some present slot:
    /// `θ` in reversed record order, an absent slot's rows counted, `θ` without the stride.
    #[test]
    fn cpu_ts_bases_on_hinted_b1_cells_are_the_timestamp_bases() {
        use super::super::route2_descriptor::{HEIGHT_CAP, SlotCells, slots_of};
        use super::super::route2_phase_c::{D10_MUTANT, D10Mutant, emit_cpu_ts_bases};
        let classes = "CFFP";
        let kinds = slots_of(classes).expect("slots");
        let cpu = crate::block_whir::slot_plan::RECORD_KINDS
            .iter()
            .position(|k| *k == "CPU")
            .expect("CPU") as u8;
        let cpu_slots: Vec<usize> = (0..kinds.len()).filter(|&r| kinds[r].1 == cpu).collect();
        assert_eq!(cpu_slots.len(), 16, "6 + 5 + 5 CPU slots");
        let register = crate::block_whir::slot_plan::RECORD_KINDS
            .iter()
            .position(|k| *k == "REGISTER")
            .expect("REGISTER") as u8;
        let register_slots: Vec<usize> = (0..kinds.len())
            .filter(|&r| kinds[r].1 == register)
            .collect();
        assert!(!register_slots.is_empty(), "a REGISTER slot in P");
        // (present, height) of each CPU slot in record order; other kinds present at height 9.
        let cpu_cells: [(bool, usize); 16] = [
            (true, 21),
            (true, 21),
            (true, 20),
            (true, 20),
            (true, 18),
            (true, 18),
            (false, 0),
            (true, 7),
            (false, 0),
            (true, 4),
            (false, 0),
            (false, 0),
            (false, 0),
            (true, 3),
            (false, 0),
            (false, 0),
        ];
        let cells_of = |r: usize| -> (bool, usize) {
            match cpu_slots.iter().position(|&c| c == r) {
                Some(i) => cpu_cells[i],
                None => (true, 9),
            }
        };
        let words: Vec<u64> = (0..kinds.len())
            .flat_map(|r| {
                let (present, h) = cells_of(r);
                std::iter::once(u64::from(present))
                    .chain((1..=HEIGHT_CAP).map(move |k| u64::from(present && h >= k)))
            })
            .collect();
        let program = || {
            let mut b = LfmBuilder::new();
            let a = b.declare_arena(words.len() as u32);
            let per = 1 + HEIGHT_CAP;
            let slots: Vec<SlotCells> = (0..kinds.len())
                .map(|r| {
                    let at = (r * per) as u32;
                    let presence = b.hint_felt(a, at);
                    let unary: Vec<_> = (1..=HEIGHT_CAP as u32)
                        .map(|k| b.hint_felt(a, at + k))
                        .collect();
                    let zero = b.felt_const(FE::zero());
                    SlotCells {
                        presence,
                        height: zero,
                        unary,
                        offset: zero,
                        aux: zero,
                    }
                })
                .collect();
            let ts = emit_cpu_ts_bases(&mut b, classes, &slots).expect("ts bases");
            for &r in &cpu_slots {
                b.public(ts[r].expect("a CPU slot's cell").as_cell());
            }
            // D10 (REGISTER, piece B): REGISTER's record holds final_pc_ts, published last.
            for &r in &register_slots {
                b.public(ts[r].expect("a REGISTER slot's cell").as_cell());
            }
            assert!(
                (0..kinds.len())
                    .all(|r| ts[r].is_some() == (kinds[r].1 == cpu || kinds[r].1 == register)),
                "a cell exactly at each CPU and REGISTER slot"
            );
            compile(b.finish())
        };
        let run = |p: &crate::lfm::compiler::LfmProgram| -> Vec<u64> {
            let arena: Vec<_> = words.iter().map(|&w| base_word(FE::from(w))).collect();
            execute(p, &[arena])
                .expect("executes")
                .public_words
                .iter()
                .map(|(_, w)| crate::lfm::word::word_as_base(w).expect("base").canonical())
                .collect()
        };
        let present: Vec<usize> = (0..16).filter(|&i| cpu_cells[i].0).collect();
        let heights: Vec<usize> = present.iter().map(|&i| 1 << cpu_cells[i].1).collect();
        let want = crate::tables::cpu::timestamp_bases(&heights);
        let fpts = crate::tables::cpu::final_pc_timestamp(heights.iter().map(|&h| h as u64).sum());
        let check = |got: &[u64]| -> bool {
            present.iter().zip(&want).all(|(&i, &w)| got[i] == w)
                && got[16..].iter().all(|&f| f == fpts)
        };
        let honest = run(&program());
        assert!(
            check(&honest),
            "honest: {honest:?} vs {want:?} at {present:?}"
        );
        for mutant in [
            D10Mutant::ReversedOrder,
            D10Mutant::PresenceIgnored,
            D10Mutant::NoStride,
        ] {
            D10_MUTANT.with(|c| c.set(mutant));
            let p = program();
            D10_MUTANT.with(|c| c.set(D10Mutant::Honest));
            let got = run(&p);
            assert!(
                !check(&got),
                "{mutant:?} executes to another value: {got:?}"
            );
        }
        println!(
            "D10 ts bases: {} present CPU slots = timestamp_bases {want:?}; REGISTER final_pc_ts \
             {fpts}",
            present.len()
        );
    }

    /// D10 (REGISTER, piece B): the canonical REGISTER body (`final_pc_ts` 0) compiles every
    /// instance's constraint program and its bus is the instance's at `final_pc_ts·δ`
    /// ([`r2_cpu_instance_delta`], the emission check), at `final_pc_ts` 1, 4·2^21 + 1, the
    /// census value 205,520,897 and 4·(2^30 − 2^20) + 1: one `δ` for all, exactly ONE element
    /// (the PC register's final timestamp, interaction 1 element 1). Refused: a value one CPU row
    /// off (the constant check).
    #[test]
    fn the_canonical_register_body_is_every_instances_program() {
        use crate::tables::register::inrow;
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let air = |fpts: u64| -> crate::VmAir {
            Box::new(
                crate::table_airs::create_register_air(&opts, fpts)
                    .with_name("REGISTER")
                    .with_preprocessed_columns(
                        inrow::NUM_PREPROCESSED_COLS,
                        std::sync::Arc::new(|| inrow::preprocessed_columns(&[], &[])),
                    ),
            )
        };
        let (canon, unit) = (air(0), air(1));
        let width = stark::traits::AIR::trace_layout(&*canon).0;
        let vars = inrow::NUM_ROWS.trailing_zeros() as usize;
        let stride = crate::tables::cpu::TIMESTAMP_STRIDE;
        let mut first: Option<Vec<Vec<bool>>> = None;
        for fpts in [
            1u64,
            (stride << 21) + 1,
            205_520_897,
            stride * ((1 << 30) - (1 << 20)) + 1,
        ] {
            let inst = air(fpts);
            let (d, _) = r2_cpu_instance_delta(&*canon, &*unit, &*inst, width, vars, fpts)
                .unwrap_or_else(|e| panic!("final_pc_ts {fpts}: {e}"));
            match &first {
                Some(f) => assert_eq!(&d, f, "final_pc_ts {fpts}: one delta"),
                None => first = Some(d),
            }
            let e = r2_cpu_instance_delta(&*canon, &*unit, &*inst, width, vars, fpts + stride)
                .expect_err("a final_pc_ts one row off");
            assert!(e.contains("the instance's constant moves by"), "{e}");
        }
        let d = first.expect("a delta");
        let on: Vec<(usize, usize)> = d
            .iter()
            .enumerate()
            .flat_map(|(j, row)| {
                row.iter()
                    .enumerate()
                    .filter(|(_, x)| **x)
                    .map(move |(p, _)| (j, p))
            })
            .collect();
        assert_eq!(
            on,
            vec![(1, 1)],
            "final_pc_ts reaches exactly interaction 1 element 1"
        );
    }

    /// D10 (PAGE_*, piece B; the lead's conditions (1) and (3)): each page kind's canonical body
    /// (base 0) compiles every instance's program and its bus is the instance's at
    /// `base_lo·δ_lo + base_hi·δ_hi` ([`r2_instance_deltas`], the emission check) at a low page, a page below
    /// 2^43, the stack page 0xFFFF_FFFF_FFFC_0000 and the top page: one pair of deltas a kind,
    /// `δ_lo` exactly the address's first element and `δ_hi` its second, in the two memory
    /// interactions. Refused: a base one page off (the constant check).
    #[test]
    fn the_canonical_page_bodies_are_every_instances_program() {
        use crate::tables::page::PageConfig;
        use crate::tables::page_w::{PageTable, PageTableKind};
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let air = |kind: &str, base: u64| -> crate::VmAir {
            let table = |kind| PageTable {
                kind,
                base,
                log_pages: 0,
                first: 0,
            };
            match kind {
                "PAGE_W" => {
                    crate::table_airs::create_page_w_air(&opts, &PageConfig::zero_init(base))
                }
                "PAGE_Z" => crate::table_airs::create_page_table_air(
                    &opts,
                    &table(PageTableKind::Zero),
                    &[PageConfig::zero_init(base)],
                ),
                _ => crate::table_airs::create_page_table_air(
                    &opts,
                    &table(PageTableKind::Private),
                    &[PageConfig::with_private_input(base, Vec::new())],
                ),
            }
            .expect("a page AIR")
        };
        for kind in ["PAGE_W", "PAGE_Z", "PAGE_P"] {
            let (canon, ulo, uhi) = (air(kind, 0), air(kind, 1 << 18), air(kind, 1 << 32));
            let width = stark::traits::AIR::trace_layout(&*canon).0;
            let vars = 15;
            let mut first: Option<Vec<Vec<Vec<bool>>>> = None;
            for base in [
                0x4_0000u64,
                0xFF00_0000,
                0x7FF_FFFC_0000,
                0xFFFF_FFFF_FFFC_0000,
                0xFFFF_F800_0000_0000,
            ] {
                let inst = air(kind, base);
                let (lo, hi) = crate::tables::word_memory::halves(base);
                let values = [u64::from(lo), u64::from(hi)];
                let units = [(&*ulo, 1u64 << 18), (&*uhi, 1)];
                let (d, _) = r2_instance_deltas(&*canon, &units, &*inst, width, vars, &values)
                    .unwrap_or_else(|e| panic!("{kind} at {base:#x}: {e}"));
                match &first {
                    Some(f) => assert_eq!(&d, f, "{kind} at {base:#x}: one delta pair"),
                    None => first = Some(d),
                }
                let off = [values[0] + (1 << 18), values[1]];
                let e = r2_instance_deltas(&*canon, &units, &*inst, width, vars, &off)
                    .expect_err("a base one page off");
                assert!(e.contains("the instance's constant moves by"), "{e}");
            }
            // Review R-ROUTE2-D10B M1 (c): PAGE_Z / PAGE_P RUNS of 2 to 16 pages (log_pages 1..=4,
            // each compiled at its own height 2^(15 + log_pages)) are the one-page canonical body
            // at their base's halves, with the same delta pair; a low and a top-region run each.
            // Refused: the halves one span off. (PAGE_W is one page under the pinned runs.)
            if kind != "PAGE_W" {
                let mut runs = 0;
                for log_pages in 1..=4u8 {
                    let span = (1u64 << 18) << log_pages;
                    for base in [3 * span, span.wrapping_neg()] {
                        let table = PageTable {
                            kind: if kind == "PAGE_Z" {
                                PageTableKind::Zero
                            } else {
                                PageTableKind::Private
                            },
                            base,
                            log_pages,
                            first: 0,
                        };
                        let configs: Vec<PageConfig> = (0..table.pages() as u64)
                            .map(|k| {
                                let b = base + (k << 18);
                                if kind == "PAGE_Z" {
                                    PageConfig::zero_init(b)
                                } else {
                                    PageConfig::with_private_input(b, Vec::new())
                                }
                            })
                            .collect();
                        let inst =
                            crate::table_airs::create_page_table_air(&opts, &table, &configs)
                                .unwrap_or_else(|e| panic!("{}: {e}", table.name()));
                        let vars = table.num_vars();
                        assert_eq!(vars, 15 + usize::from(log_pages), "{}", table.name());
                        assert_eq!(
                            stark::traits::AIR::trace_layout(&*inst).0,
                            width,
                            "{}: the one-page width",
                            table.name()
                        );
                        let (lo, hi) = crate::tables::word_memory::halves(base);
                        let values = [u64::from(lo), u64::from(hi)];
                        let units = [(&*ulo, 1u64 << 18), (&*uhi, 1)];
                        let (d, _) =
                            r2_instance_deltas(&*canon, &units, &*inst, width, vars, &values)
                                .unwrap_or_else(|e| panic!("{}: {e}", table.name()));
                        assert_eq!(Some(&d), first.as_ref(), "{}: one delta pair", table.name());
                        let off = [values[0].wrapping_add(span) & 0xFFFF_FFFF, values[1]];
                        assert!(
                            r2_instance_deltas(&*canon, &units, &*inst, width, vars, &off).is_err(),
                            "{}: halves one span off",
                            table.name()
                        );
                        runs += 1;
                    }
                }
                assert_eq!(runs, 8, "{kind}: four run lengths, two bases each");
            }
            let d = first.expect("deltas");
            let on = |k: usize| -> Vec<(usize, usize)> {
                d[k].iter()
                    .enumerate()
                    .flat_map(|(j, row)| {
                        row.iter()
                            .enumerate()
                            .filter(|(_, x)| **x)
                            .map(move |(p, _)| (j, p))
                    })
                    .collect()
            };
            assert_eq!(
                on(0),
                vec![(0, 0), (1, 0)],
                "{kind}: base_lo, the address's first element"
            );
            assert_eq!(on(1), vec![(0, 1), (1, 1)], "{kind}: base_hi, its second");
        }
    }

    /// Review R-ROUTE2-D10 M2: the canonical CPU body (`ts_base` 0) compiles every instance's
    /// constraint program and its bus is the instance's at `ts·δ` ([`r2_cpu_instance_delta`], the
    /// emission's own check), at `ts` 0, 1, 4·2^20 and 4·(2^30 − 2^20) and heights 2^4 and 2^20,
    /// one `δ` for all. Refused: a `ts` off by one CPU row (the constants), and an instance without
    /// its preprocessed TIMESTAMP column (the body check: the preprocessed count).
    #[test]
    fn the_canonical_cpu_body_is_every_instances_program_at_four_ts() {
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let air = |ts: u64, preprocessed: bool| -> crate::VmAir {
            let a = crate::table_airs::create_cpu_air(&opts, ts).with_name("CPU[test]");
            if preprocessed {
                Box::new(a.with_preprocessed_columns(
                    crate::tables::cpu::NUM_PRECOMPUTED_COLS,
                    std::sync::Arc::new(|| vec![crate::tables::cpu::timestamp_column(4)]),
                ))
            } else {
                Box::new(a)
            }
        };
        let (canon, unit) = (air(0, true), air(1, true));
        let width = stark::traits::AIR::trace_layout(&*canon).0;
        let stride = crate::tables::cpu::TIMESTAMP_STRIDE;
        let mut first: Option<Vec<Vec<bool>>> = None;
        for vars in [4usize, 20] {
            for ts in [0u64, 1, stride << 20, stride * ((1 << 30) - (1 << 20))] {
                let inst = air(ts, true);
                let (d, _) = r2_cpu_instance_delta(&*canon, &*unit, &*inst, width, vars, ts)
                    .unwrap_or_else(|e| panic!("2^{vars} rows, ts_base {ts}: {e}"));
                match &first {
                    Some(f) => assert_eq!(&d, f, "2^{vars} rows, ts_base {ts}: one delta"),
                    None => first = Some(d),
                }
                let e = r2_cpu_instance_delta(&*canon, &*unit, &*inst, width, vars, ts + stride)
                    .expect_err("a ts_base one row off");
                assert!(e.contains("the instance's constant moves by"), "{e}");
            }
        }
        let on = first.iter().flatten().flatten().filter(|&&x| x).count();
        assert!(on > 0, "ts_base reaches the bus");
        let bare = air(stride << 20, false);
        let e = r2_cpu_instance_delta(&*canon, &*unit, &*bare, width, 4, stride << 20)
            .expect_err("an instance without its preprocessed column");
        assert!(e.contains("constraint program"), "{e}");
        println!("D10 M2: {on} elements carry ts_base; the bare instance: {e}");
    }

    /// Review R-ROUTE2-D10 M1: a statement whose CPU tables in record order are not the CPU AIR
    /// order is refused by route-2 admission, by name, at BOTH governed entries (the host's
    /// statement step and the recursion plan's derivation). Two shapes: two CPU tables in one group
    /// (member order) and four CPU tables a group each (group order). The twin: the frame, the slot
    /// schedule, the F degrees and the no-shift rule all take the reordered statement (equal
    /// heights), so the new rule is the only refusal.
    #[test]
    fn cpu_tables_out_of_air_order_are_refused_at_admission() {
        use crate::block_whir::slot_plan::{
            check_f_degrees, kind_of, r2_statement_checks, route2_governs, slot_schedule,
        };
        let format = crate::block_whir::BlockFormat::DEFAULT;
        assert!(route2_governs(&format));
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        const NAME: &str = "the CPU tables in record order are";
        for (shape, (elf, st)) in [
            ("one group", words_tests::route2_small_statement(2, false)),
            ("a group each", words_tests::route2_small_statement(4, true)),
        ] {
            let (frame, _) =
                crate::block_whir::admit_block_statement(st.view(), elf, &opts, &format)
                    .unwrap_or_else(|e| panic!("{shape}: the honest statement is admitted: {e:?}"));
            r2_statement_checks(&frame, &format)
                .unwrap_or_else(|e| panic!("{shape}: the honest statement passes the rules: {e}"));
            let honest = governance_reason(elf, &st, &frame, &format, &opts);
            assert!(
                honest.as_ref().is_none_or(|r| !r.contains(NAME)),
                "{shape}: the honest statement is not refused by the rule: {honest:?}"
            );
            let refs = frame.airs.air_refs();
            let cpus: Vec<u32> = (0..refs.len())
                .filter(|&a| kind_of(refs[a].name()) == "CPU")
                .map(|a| a as u32)
                .collect();
            assert!(cpus.len() >= 2, "{shape}: two CPU tables");
            assert_eq!(
                frame.shapes[cpus[0] as usize].1, frame.shapes[cpus[1] as usize].1,
                "{shape}: equal heights (any order is canonical)"
            );
            // CPU[0] and CPU[1] exchanged in the stated groups.
            let mut m = st.clone();
            for t in m.groups.iter_mut().flatten() {
                if *t == cpus[0] {
                    *t = cpus[1];
                } else if *t == cpus[1] {
                    *t = cpus[0];
                }
            }
            assert_ne!(m.groups, st.groups, "{shape}: the mutant moves something");
            let frame = crate::block_whir::block_frame(m.view(), elf, &opts, &format)
                .unwrap_or_else(|e| panic!("{shape}: the frame takes the mutant: {e:?}"));
            let sched = slot_schedule(&frame).expect("the schedule takes the mutant");
            check_f_degrees(&frame, &sched.classes).expect("the F degrees take the mutant");
            crate::lfm::route2_phase_c::check_no_shift(&frame).expect("no shift");
            let e = r2_statement_checks(&frame, &format).expect_err("refused by the rule");
            assert!(e.contains(NAME), "{shape}: refused by name: {e}");
            // D14: governance, not a refusal. The host entry and the recursion plan's derivation
            // ADMIT the statement; governance does not govern it, by name (today's leaf).
            crate::block_whir::admit_block_statement(m.view(), elf, &opts, &format)
                .unwrap_or_else(|e| panic!("{shape}: the host entry admits: {e:?}"));
            let plan = WhirBlockPlan::derive(elf, &opts, &format, m.view(), None)
                .unwrap_or_else(|e| panic!("{shape}: the plan derives: {e}"));
            assert!(plan.route2_leaf.is_none(), "{shape}: today's leaf");
            assert!(plan.ladder_caps.is_empty(), "{shape}: straight ladders");
            let reason = governance_reason(elf, &m, &frame, &format, &opts).expect("not governed");
            assert!(
                reason.starts_with(R2_GOV_RULES[3]) && reason.contains(NAME),
                "{shape}: not governed, by name: {reason}"
            );
            println!("{shape}: {reason}");
        }
    }

    /// Governance (D14) over `frame` with the output pin off (the small statements' outputs are
    /// not the entry's 192 bytes): its refusal reason, or `None` when it governs.
    fn governance_reason(
        elf: &[u8],
        st: &crate::block_whir::OwnedBlockStatement,
        frame: &BlockFrame,
        format: &BlockFormat,
        opts: &crate::ProofOptions,
    ) -> Option<String> {
        R2_OUTPUT_PIN_OFF_FOR_TEST.with(|c| c.set(true));
        let r = r2_leaf_governs(elf.into(), frame, &st.view(), format, opts).err();
        R2_OUTPUT_PIN_OFF_FOR_TEST.with(|c| c.set(false));
        r
    }

    /// D10 for PAGE_* (the lead's ruling, conditions (2) and (4)): a frame whose page table sits at
    /// a base that is not a sign-extended 44-bit address (bit 43 clear with upper bits set; bit 43
    /// set with the upper bits clear) or off 4096 is refused by route-2 admission, by name. Both
    /// governed entries run `route2_admit` (the host's statement step, `block_whir/verifier.rs`,
    /// and the recursion plan's derivation: [`cpu_tables_out_of_air_order_are_refused_at_admission`]
    /// shows both refuse through it). The page table is moved in the admitted frame itself: a
    /// statement cannot move a page past the others without reordering its tables (the small
    /// statement has no page above 2^32).
    #[test]
    fn page_bases_off_the_sign_extended_range_are_refused_at_admission() {
        use crate::block_whir::slot_plan::{r2_statement_checks, route2_admit};
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let (elf, st) = words_tests::route2_small_statement(2, false);
        let (mut frame, _) =
            crate::block_whir::admit_block_statement(st.view(), elf, &opts, &format)
                .unwrap_or_else(|e| panic!("the honest statement is admitted: {e:?}"));
        r2_statement_checks(&frame, &format).expect("the honest frame passes the rules");
        assert!(!frame.page_tables.is_empty(), "a page table");
        let last = frame.page_tables.len() - 1;
        for (base, name) in [
            (
                0x0010_0000_0000_0000u64,
                "is not a sign-extended 44-bit address",
            ),
            (
                0x0000_0800_0000_0000u64,
                "is not a sign-extended 44-bit address",
            ),
            (0x4000_1800u64, "is not a multiple of 4096"),
        ] {
            frame.page_tables[last].base = base;
            let e = r2_statement_checks(&frame, &format).expect_err("refused by the rule");
            assert!(e.contains(name), "{base:#x}: refused by name: {e}");
            // D14: route-2 admission refuses nothing; governance does not govern it, by name.
            route2_admit(&frame, &format).expect("admitted");
            let reason = governance_reason(elf, &st, &frame, &format, &opts).expect("not governed");
            assert!(
                reason.starts_with(R2_GOV_RULES[3]) && reason.contains(name),
                "{base:#x}: not governed, by name: {reason}"
            );
            println!("{base:#x}: {reason}");
        }
    }

    /// Review R-ROUTE2-D10B M1 (a): route-2 admission runs D10's instance check on every CPU,
    /// REGISTER and PAGE_* table ([`r2_admit_d10_instances`]): a frame whose CPU[1] compiles
    /// another `ts_base` (one CPU row more) is refused by name, and so is one whose last page
    /// table names another ADMITTED base (2^22 up: the page-base rule passes it) than its AIR's.
    /// The twin: CPU[1] rebuilt the same way at its own `ts_base` is admitted (the replacement is
    /// not what is refused). Both governed entries run `route2_admit`
    /// ([`cpu_tables_out_of_air_order_are_refused_at_admission`] shows both refuse through it).
    #[test]
    fn d10_instances_are_checked_at_admission() {
        use crate::block_whir::slot_plan::{kind_of, page_base_admitted, r2_statement_checks};
        const NAME: &str = "route 2 D10 admission";
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let (elf, st) = words_tests::route2_small_statement(2, false);
        // D10 is checked beside rule 8 (the admission core no longer runs it at rule 3). The small
        // statement stops at rule 5 (its groups open below the envelope), so rules 5-7 are left out
        // on this thread for governance to reach rule 8.
        const RULES_5_TO_7: u32 = 0b1110_0000;
        let d10_reason = |frame: &BlockFrame| {
            R2_GOV_SKIP_FOR_TEST.with(|c| c.set(RULES_5_TO_7));
            let r = governance_reason(elf, &st, frame, &format, &opts);
            R2_GOV_SKIP_FOR_TEST.with(|c| c.set(0));
            r
        };
        let (mut frame, _) =
            crate::block_whir::admit_block_statement(st.view(), elf, &opts, &format)
                .unwrap_or_else(|e| panic!("the honest statement is admitted: {e:?}"));
        r2_statement_checks(&frame, &format).expect("the honest frame passes the rules");
        let c0 = {
            let refs = frame.airs.air_refs();
            (0..refs.len())
                .find(|&a| kind_of(refs[a].name()) == "CPU")
                .expect("a CPU table")
        };
        assert!(frame.airs.cpus.len() >= 2, "two CPU tables");
        let cpu = |ts: u64| -> crate::VmAir {
            Box::new(
                crate::table_airs::create_cpu_air(&opts, ts)
                    .with_name("CPU[1]")
                    .with_preprocessed_columns(
                        crate::tables::cpu::NUM_PRECOMPUTED_COLS,
                        std::sync::Arc::new(|| vec![crate::tables::cpu::timestamp_column(4)]),
                    ),
            )
        };
        let ts1 = crate::tables::cpu::TIMESTAMP_STRIDE << frame.shapes[c0].1;
        frame.airs.cpus[1] = cpu(ts1);
        r2_statement_checks(&frame, &format).expect("CPU[1] rebuilt at its own ts_base passes");
        frame.airs.cpus[1] = cpu(ts1 + crate::tables::cpu::TIMESTAMP_STRIDE);
        let e = r2_statement_checks(&frame, &format).expect_err("CPU[1] one row off");
        assert!(
            e.contains(NAME) && e.contains("CPU table"),
            "refused by name: {e}"
        );
        let reason = d10_reason(&frame).expect("not governed");
        assert!(
            reason.starts_with(R2_GOV_RULES[8]) && reason.contains(NAME),
            "not governed, by name: {reason}"
        );
        println!("CPU[1] one row off: {e}");
        frame.airs.cpus[1] = cpu(ts1);
        let last = frame.page_tables.len() - 1;
        let base = frame.page_tables[last].base + (1 << 22);
        page_base_admitted(base).expect("an admitted base");
        frame.page_tables[last].base = base;
        let e = r2_statement_checks(&frame, &format).expect_err("a page AIR at another base");
        assert!(
            e.contains(NAME) && e.contains("PAGE_"),
            "refused by name: {e}"
        );
        let reason = d10_reason(&frame).expect("not governed");
        assert!(
            reason.starts_with(R2_GOV_RULES[8]) && reason.contains(NAME),
            "not governed, by name: {reason}"
        );
        println!("page at another base: {e}");
    }
}

#[cfg(all(test, not(feature = "blake2b-320")))]
mod r2_gov_tests {
    use super::*;
    use crate::block_whir::OwnedBlockStatement;

    /// Governance over `st` under DEFAULT with the output pin `pin` and rule `skip` left out (the
    /// mutant), on this thread; the thread-locals restored.
    fn gov(
        elf: &[u8],
        st: &OwnedBlockStatement,
        frame: &BlockFrame,
        pin: bool,
        skip: Option<usize>,
    ) -> Result<R2Governed, String> {
        let format = BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        R2_OUTPUT_PIN_OFF_FOR_TEST.with(|c| c.set(!pin));
        R2_GOV_SKIP_FOR_TEST.with(|c| c.set(skip.map_or(0, |r| 1 << r)));
        let r = r2_leaf_governs(elf.into(), frame, &st.view(), &format, &opts);
        R2_OUTPUT_PIN_OFF_FOR_TEST.with(|c| c.set(false));
        R2_GOV_SKIP_FOR_TEST.with(|c| c.set(0));
        r
    }

    fn frame_of(elf: &[u8], st: &OwnedBlockStatement) -> BlockFrame {
        let format = BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        crate::block_whir::admit_block_statement(st.view(), elf, &opts, &format)
            .unwrap_or_else(|e| panic!("the host entry admits: {e:?}"))
            .0
    }

    /// The reason's rule, by [`R2_GOV_RULES`] index.
    fn rule_of(r: &Result<R2Governed, String>) -> Option<usize> {
        let e = r.as_ref().err()?;
        R2_GOV_RULES.iter().position(|n| e.starts_with(n))
    }

    /// ★ D14: governance is ONE decision, by named rule, that the plan's derivation takes for both
    /// the ladder form and the leaf; a statement it refuses is admitted (no refusal) and takes
    /// today's leaf with straight ladders. Per rule a refusal and its mutant (the rule left out:
    /// the same statement passes that rule): the output pin (a small statement's output is not
    /// 192 bytes); the statement rules (the P group first: the classes out of canonical order);
    /// the ladder steps (a class capacity lowered on this thread below the statement's F bin); the
    /// stream routes (the small statement's F group outside the entry's envelope). The honest small
    /// statement's result with the pin off is printed (the census on real statements is the box's).
    #[test]
    fn governance_refuses_by_rule_and_each_rule_is_load_bearing() {
        use crate::lfm::route2_counts::CAP_OVERRIDE;
        let format = BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let (elf, st) = words_tests::route2_small_statement(2, false);
        let frame = frame_of(elf, &st);
        let honest = gov(elf, &st, &frame, false, None);
        println!(
            "R2GOV honest small statement (pin off): {}",
            honest.as_ref().err().map_or("governed", String::as_str)
        );
        assert!(
            rule_of(&honest).is_none_or(|r| r > 4),
            "the honest small statement passes rules 0-4: {:?}",
            honest.as_ref().err()
        );
        // Rule 5, the stream routes (the small statement's F group opens outside the entry's
        // envelope): its mutant passes that rule.
        if rule_of(&honest) == Some(5) {
            let m = gov(elf, &st, &frame, false, Some(5));
            assert_ne!(
                rule_of(&m),
                Some(5),
                "the stream routes' mutant passes them"
            );
            println!("R2GOV rule 5 left out: {:?}", m.as_ref().err());
        }

        // Rule 2, the output pin.
        let r = gov(elf, &st, &frame, true, None);
        assert_eq!(rule_of(&r), Some(2), "{:?}", r.as_ref().err());
        let m = gov(elf, &st, &frame, true, Some(2));
        assert_ne!(rule_of(&m), Some(2), "the pin's mutant passes the pin");

        // Rule 3, the statement rules: the P group moved first.
        let mut moved = st.clone();
        moved.groups.rotate_right(1);
        let moved_frame = frame_of(elf, &moved);
        let r = gov(elf, &moved, &moved_frame, false, None);
        assert_eq!(rule_of(&r), Some(3), "{:?}", r.as_ref().err());
        assert!(
            r.as_ref()
                .err()
                .is_some_and(|e| e.contains("not in canonical order")),
            "{:?}",
            r.as_ref().err()
        );

        // Rule 4, the ladder steps (review R-ROUTE2-GOV (3): non-vacuous). The small statement
        // stops at rule 5, so on this thread rules 5-10 are left out (`LATE`): it is then GOVERNED
        // and the plan takes the bounded ladders; with the F capacity lowered to 0 the same
        // statement is NOT governed (rule 4) and the plan takes straight ladders. Both branches run.
        const LATE: u32 = 0b111_1110_0000;
        let derive = |late: u32, cap: Option<(char, usize)>| {
            R2_OUTPUT_PIN_OFF_FOR_TEST.with(|c| c.set(true));
            R2_GOV_SKIP_FOR_TEST.with(|c| c.set(late));
            CAP_OVERRIDE.with(|c| c.set(cap));
            let g = r2_leaf_governs(elf.into(), &frame, &st.view(), &format, &opts);
            let plan = WhirBlockPlan::derive(elf, &opts, &format, st.view(), None);
            R2_OUTPUT_PIN_OFF_FOR_TEST.with(|c| c.set(false));
            R2_GOV_SKIP_FOR_TEST.with(|c| c.set(0));
            CAP_OVERRIDE.with(|c| c.set(None));
            (g.map(|g| g.ladder_caps), plan)
        };
        let (g, plan) = derive(LATE, None);
        let plan = plan.unwrap_or_else(|e| panic!("the governed plan derives: {e}"));
        let caps = g.unwrap_or_else(|e| panic!("governed with rules 5-10 left out: {e}"));
        assert!(
            caps.iter().any(Option::is_some),
            "the governed statement has a bounded class"
        );
        assert_eq!(
            plan.ladder_caps, caps,
            "the governed plan takes the bounded ladders"
        );
        let (g, plan) = derive(LATE, Some(('F', 0)));
        let plan = plan.unwrap_or_else(|e| panic!("the over-cap plan derives: {e}"));
        let reason = g.expect_err("not governed over the cap");
        assert!(
            reason.starts_with(R2_GOV_RULES[4]) && reason.contains("ladder steps, over"),
            "{reason}"
        );
        assert!(plan.ladder_caps.is_empty(), "straight ladders over the cap");
        assert!(plan.route2_leaf.is_none(), "today's leaf");
        // The ladder rule's mutant: left out too, the over-cap statement is governed, the leaf gets
        // a capacity its F bin is over, and the derivation fails late (its probe of the bounded
        // ladders refuses the bin), where the rule makes it today's leaf.
        let (g, plan) = derive(LATE | 1 << 4, Some(('F', 0)));
        let caps = g.unwrap_or_else(|e| panic!("the mutant governs: {e}"));
        assert!(
            caps.contains(&Some(0)),
            "the mutant hands the leaf the lowered capacity"
        );
        let late = plan.err().expect("the mutant's derivation fails late");
        println!("R2GOV ladder-rule mutant: governed, derivation fails late: {late}");
    }

    /// The lead's check on the panic guard (2): governance never depends on process history. With
    /// the kind-AIR cache's lock POISONED (a thread panicked holding it), the same statement gets
    /// the same governance result as before (here: the small statement's reason, rule 5, with the
    /// pin off) and the plan derives.
    #[test]
    fn a_poisoned_kind_air_cache_does_not_change_governance() {
        let format = BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let (elf, st) = words_tests::route2_small_statement(2, false);
        let frame = frame_of(elf, &st);
        let before = gov(elf, &st, &frame, false, None).err();
        let _ = std::thread::spawn(|| {
            let _guard = KIND_AIRS
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            panic!("poison the kind-AIR cache");
        })
        .join();
        assert!(KIND_AIRS.is_poisoned(), "the lock is poisoned");
        let after = gov(elf, &st, &frame, false, None).err();
        assert_eq!(after, before, "governance is the same after the poison");
        WhirBlockPlan::derive(elf, &opts, &format, st.view(), None)
            .unwrap_or_else(|e| panic!("the plan derives after the poison: {e}"));
        KIND_AIRS.clear_poison();
    }

    /// Review R-ROUTE2-GOV (1): a rule that panics makes the statement NOT governed, by name (the
    /// default verifier's path refuses a panic), and the plan derives with today's leaf.
    #[test]
    fn a_panicking_rule_is_not_governed_and_the_plan_derives() {
        let format = BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let (elf, st) = words_tests::route2_small_statement(2, false);
        let frame = frame_of(elf, &st);
        R2_GOV_PANIC_FOR_TEST.with(|c| c.set(Some(5)));
        let r = r2_leaf_governs(elf.into(), &frame, &st.view(), &format, &opts);
        let plan = WhirBlockPlan::derive(elf, &opts, &format, st.view(), None);
        R2_GOV_PANIC_FOR_TEST.with(|c| c.set(None));
        let e = r.err().expect("not governed");
        assert!(
            e.contains("governance: a rule panicked (test panic in rule 5)"),
            "{e}"
        );
        let plan = plan.unwrap_or_else(|e| panic!("the plan derives: {e}"));
        // Nested governance (B9): the default deriver is in `Ladders` mode, which never runs rule
        // 5, so the panic there does not reach it: rules 0-4 govern (the output pin is on here, so
        // rule 2 refuses and the ladders stay straight).
        assert!(plan.ladder_caps.is_empty() && plan.route2_leaf.is_none());
    }

    /// Nested governance (design N2, base-format change B9): a statement that passes rules 0-4
    /// and fails rule 5 (the small statement, output pin off) is governed in `Ladders` mode
    /// (bounded ladders, no kind AIRs, rules 5-10 not evaluated) and NOT governed in `Route2Leaf`
    /// mode, by rule 5. The default plan derives in `Ladders` and takes the bounded ladders.
    #[test]
    fn nested_governance_rules_5_to_10_only_in_the_route2_leaf_mode() {
        let format = BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let (elf, st) = words_tests::route2_small_statement(2, false);
        let frame = frame_of(elf, &st);
        R2_OUTPUT_PIN_OFF_FOR_TEST.with(|c| c.set(true));
        let ladders = r2_governs_in(
            R2GovMode::Ladders,
            elf.into(),
            &frame,
            &st.view(),
            &format,
            &opts,
        );
        let leaf = r2_governs_in(
            R2GovMode::Route2Leaf,
            elf.into(),
            &frame,
            &st.view(),
            &format,
            &opts,
        );
        let plan = WhirBlockPlan::derive(elf, &opts, &format, st.view(), None);
        R2_OUTPUT_PIN_OFF_FOR_TEST.with(|c| c.set(false));
        let g = ladders.unwrap_or_else(|e| panic!("Ladders mode governs on rules 0-4: {e}"));
        assert!(g.kinds.is_none(), "Ladders mode builds no kind AIRs");
        assert!(g.ladder_caps.iter().any(Option::is_some), "a bounded class");
        assert_eq!(rule_of(&leaf), Some(5), "{:?}", leaf.as_ref().err());
        let plan = plan.unwrap_or_else(|e| panic!("the default plan derives: {e}"));
        assert_eq!(
            plan.ladder_caps, g.ladder_caps,
            "the default plan is Ladders"
        );
        assert!(plan.route2_leaf.is_none(), "no route-2 leaf by default");
    }

    /// B9's guard (the lead's ruling: the mode never comes from the environment on the verifier):
    /// with the B7a switch `ZF_R2_LEAF` set in the process, a VERIFIER deriver is still in
    /// `Ladders` mode and derives the plan it derives without it. Sets the env: run alone.
    #[test]
    #[ignore = "sets ZF_R2_LEAF in the process: run alone with --exact --ignored"]
    fn the_default_verifier_ignores_the_r2_leaf_switch() {
        let format = BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let (elf, st) = words_tests::route2_small_statement(2, false);
        let verify = || {
            R2_OUTPUT_PIN_OFF_FOR_TEST.with(|c| c.set(true));
            let plan =
                crate::lfm::levels::verifier_level_plan_for_test(elf, &opts, &format, st.view());
            R2_OUTPUT_PIN_OFF_FOR_TEST.with(|c| c.set(false));
            plan.unwrap_or_else(|e| panic!("the verifier's plan derives: {e}"))
        };
        // SAFETY: the test is ignored and runs alone; nothing else reads the env meanwhile.
        unsafe { std::env::remove_var("ZF_R2_LEAF") };
        let without = verify();
        unsafe { std::env::set_var("ZF_R2_LEAF", "stair-replace-chain") };
        let verifier_mode = R2GovMode::of_deriver(&PreparedRootsFrom::Verifier(KeyMode::Host));
        let prover_mode = R2GovMode::of_deriver(&PreparedRootsFrom::Commit);
        let with = verify();
        unsafe { std::env::remove_var("ZF_R2_LEAF") };
        assert_eq!(verifier_mode, R2GovMode::Ladders);
        assert_eq!(prover_mode, R2GovMode::Route2Leaf, "the switch is live");
        assert!(without.ladder_caps.iter().any(Option::is_some), "governed");
        assert_eq!(with.ladder_caps, without.ladder_caps);
        assert!(with.route2_leaf.is_none() && without.route2_leaf.is_none());
        assert_eq!(with.id, without.id, "the same plan id with the switch set");
    }

    /// D14 rule 10 (review R-ROUTE2-LEGS L1, TYPED L4): the kind heights. The small frame passes
    /// once its synthetic HALT (2^5 rows, refused by name) is at one row; a table above its kind's capacity and REGISTER off its fixed height 2^6 are refused
    /// by name. (Governance reaches rule 10 only on real statements: the small one stops at rule
    /// 5, so this is the rule's own refusal; the census shows every real statement passes it.)
    #[test]
    fn kind_heights_refuse_past_capacity_and_off_a_fixed_height() {
        use crate::block_whir::slot_plan::kind_of;
        let (elf, st) = words_tests::route2_small_statement(2, false);
        let mut frame = frame_of(elf, &st);
        // The synthetic fixture's HALT has 2^5 rows (a real block's has one): refused by name, then
        // set to its kind's height so the rest of the frame is the twin.
        let e = r2_check_kind_heights(&frame).expect_err("the fixture's HALT");
        assert!(
            e.contains("HALT at 2^5 rows is above its kind's capacity 2^0"),
            "{e}"
        );
        {
            let refs = frame.airs.air_refs();
            let halts: Vec<usize> = frame
                .order
                .iter()
                .copied()
                .filter(|&a| kind_of(refs[a].name()) == "HALT")
                .collect();
            drop(refs);
            for a in halts {
                frame.shapes[a].1 = 0;
            }
        }
        r2_check_kind_heights(&frame).expect("the frame's heights with HALT at one row");
        let refs = frame.airs.air_refs();
        let find = |k: &str| {
            frame
                .order
                .iter()
                .copied()
                .find(|&a| kind_of(refs[a].name()) == k)
        };
        let cpu = find("CPU").expect("a CPU table");
        let reg = find("REGISTER").expect("a REGISTER table");
        drop(refs);
        let (cpu_h, reg_h) = (frame.shapes[cpu].1, frame.shapes[reg].1);
        frame.shapes[cpu].1 = 22;
        let e = r2_check_kind_heights(&frame).expect_err("CPU above 2^21");
        assert!(e.contains("above its kind's capacity 2^21"), "{e}");
        frame.shapes[cpu].1 = cpu_h;
        frame.shapes[reg].1 = 5;
        let e = r2_check_kind_heights(&frame).expect_err("REGISTER off 2^6");
        assert!(e.contains("not its kind's fixed height 2^6"), "{e}");
        frame.shapes[reg].1 = reg_h;
        frame.shapes[cpu].1 = 0;
        let e = r2_check_kind_heights(&frame).expect_err("CPU below 2^1");
        assert!(e.contains("below its kind's floor 2^1"), "{e}");
        frame.shapes[cpu].1 = cpu_h;
        // (Rule 10 through governance, with its mutant, needs a statement that passes rules 0-9:
        // a real one, the box's census; the small frame stops at rule 5.)
        r2_check_kind_heights(&frame).expect("restored");
        // Review R-ROUTE2-EMITINPUTS M2: REGISTER absent (left out of the frame's table order): not
        // governed, by name; back in: governed again.
        let order = frame.order.clone();
        frame.order.retain(|&a| a != reg);
        let e = r2_check_kind_heights(&frame).expect_err("no REGISTER");
        assert!(e.contains("no REGISTER table"), "{e}");
        frame.order = order;
        r2_check_kind_heights(&frame).expect("REGISTER back");
    }

    /// D14: route-2 admission refuses nothing (the cluster no-map path's refusal of honest
    /// multi-range statements, whose block order is not the CPU AIR order nor the canonical class
    /// order, goes with it): a frame failing every statement rule is admitted with its labels.
    #[test]
    fn route2_admission_refuses_nothing() {
        use crate::block_whir::slot_plan::{frame_labels, r2_statement_checks, route2_admit};
        let (elf, st) = words_tests::route2_small_statement(4, true);
        let mut moved = st.clone();
        moved.groups.rotate_right(1);
        moved.groups.swap(1, 2);
        let frame = frame_of(elf, &moved);
        let format = BlockFormat::DEFAULT;
        r2_statement_checks(&frame, &format).expect_err("the statement rules refuse it");
        assert_eq!(
            route2_admit(&frame, &format).expect("admitted"),
            frame_labels(&frame)
        );
    }

    /// Governance with the rules of `mask` (bits of [`R2_GOV_RULES`]) left out, the pin ON.
    fn gov_mask(
        elf: &[u8],
        st: &OwnedBlockStatement,
        frame: &BlockFrame,
        mask: u32,
    ) -> Result<R2Governed, String> {
        let format = BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        R2_GOV_SKIP_FOR_TEST.with(|c| c.set(mask));
        let r = r2_leaf_governs(elf.into(), frame, &st.view(), &format, &opts);
        R2_GOV_SKIP_FOR_TEST.with(|c| c.set(0));
        r
    }

    /// ★ The card gate's rules 6-10 on REAL statements (review R-ROUTE2-GOV: "a refusal plus
    /// mutant through `r2_leaf_governs` for rules 6, 7, 8 and 9", rule 10 with the kind floor;
    /// the small fixture stops at rule 5). On the first governed census statement,
    /// per rule a bounded search over one family of frame mutations, each frame kept CONSISTENT
    /// (the groups' stacks and domains rebuilt from the mutated shapes, as admission builds them):
    /// - rules 6 (carried caps), 7 (member record), 8 (kind AIRs) and 9 (route arenas): one F or
    ///   last-K member wider by 1, 2, 4, ... 2^14 columns;
    /// - rule 10: a fixed-height kind's table one row-variable off its height; the kind floor
    ///   (`kind_lo`, review R-ROUTE2-GOV (4)): a non-HALT table at 2^0 rows.
    ///
    /// A candidate counts only if it passes the statement rules (rule 3, which always runs) with
    /// rules 4-10 left out: that is its MUTANT (the rule under test left out with the others:
    /// GOVERNED). Its refusal: the same frame with only the rule under test on among 4-10 is
    /// refused by that rule's name. The first candidate found is printed with its result with
    /// every rule on. A rule with no candidate in its family is a failure (reported by name).
    #[test]
    #[ignore = "route-2 governance rules 6-10 on census statements: needs CENSUS_ELF + CENSUS_FILES"]
    fn governance_rules_6_to_10_refuse_and_are_load_bearing_on_census_statements() {
        use crate::block_whir::slot_plan::{frame_classes, kind_of};
        const LATE: u32 = 0b111_1111_0000; // rules 4..=10
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let files = std::env::var("CENSUS_FILES").expect("CENSUS_FILES");
        let restack = |f: &mut BlockFrame| -> bool {
            let shapes: Vec<(usize, usize)> = f.order.iter().map(|&a| f.shapes[a]).collect();
            match crate::multilinear_prove::stacks(&shapes, &f.sizes, &f.config) {
                Ok((l, d)) => {
                    f.stack_layouts = l;
                    f.domains = d;
                    true
                }
                Err(_) => false,
            }
        };
        let mut failures: Vec<String> = Vec::new();
        let mut done = 0usize;
        for path in files.split(':') {
            // One governed statement (the search is 600+ candidates a rule: about 5 min a
            // statement on the box; the first run covered 25475471).
            if done == 1 {
                break;
            }
            let bytes = std::fs::read(path).expect("proof");
            let st = crate::lfm::levels_file::BlockLevelsFile::from_published(&bytes, None)
                .or_else(|_| {
                    crate::lfm::levels_file::BlockLevelsFile::from_range_published(&bytes, None)
                })
                .expect("decode")
                .1
                .statement;
            let mut frame = frame_of(&elf, &st);
            if gov_mask(&elf, &st, &frame, 0).is_err() {
                continue;
            }
            done += 1;
            // Candidates: (air, new shape) by family.
            let classes = frame_classes(&frame);
            let refs = frame.airs.air_refs();
            let mut wide: Vec<(usize, (usize, usize))> = Vec::new();
            let mut fixed: Vec<(usize, (usize, usize))> = Vec::new();
            let mut floor: Vec<(usize, (usize, usize))> = Vec::new();
            let mut at = 0usize;
            for (g, &size) in frame.sizes.iter().enumerate() {
                let members = &frame.order[at..at + size];
                let own: Vec<usize> = members
                    .iter()
                    .copied()
                    .filter(|&a| refs[a].name() != "LOCAL_BYTES")
                    .collect();
                if matches!(classes[g], Some('F' | 'K')) {
                    for &a in &own {
                        let (w, n) = frame.shapes[a];
                        // Doublings up to 2^14 columns: the tight F caps are thousands of
                        // columns over a group's census maximum (`tight_f_column_cap`).
                        let mut d = 1usize;
                        while d <= 1 << 14 {
                            wide.push((a, (w + d, n)));
                            d *= 2;
                        }
                    }
                }
                for &a in &own {
                    let kind = kind_of(refs[a].name());
                    let (w, n) = frame.shapes[a];
                    if R2_FIXED_HEIGHT_KINDS.contains(&kind.as_str()) {
                        fixed.push((a, (w, n + 1)));
                        if n > 0 {
                            fixed.push((a, (w, n - 1)));
                        }
                    }
                    if kind != "HALT" && n > 0 {
                        floor.push((a, (w, 0)));
                    }
                }
                at += size;
            }
            drop(refs);
            // Rule 8 compares each table's AIR with its kind's canonical one at the frame's own
            // width (a width moves both sides): its family is the instance-side deviation
            // (`R2KindMutant`, the laptop's kind-AIR mutants) on the real statement's tables.
            let first = frame.order[0];
            let honest_shape = frame.shapes[first];
            let kinds: Vec<(usize, (usize, usize))> = vec![(first, honest_shape)];
            let cases: [(usize, &str, &[(usize, (usize, usize))]); 6] = [
                (6, "an F / last-K member wider", &wide),
                (7, "an F / last-K member wider", &wide),
                (
                    8,
                    "every table's trace layout moved on the instance side",
                    &kinds,
                ),
                (9, "an F / last-K member wider", &wide),
                (10, "a fixed-height kind off its height", &fixed),
                (10, "a non-HALT table at 2^0 rows (kind_lo)", &floor),
            ];
            for (rule, what, family) in cases {
                let mut found = false;
                let mut tried = 0usize;
                // Rule 9 reads the routes rule 5 derives (with rule 5 left out they are derived
                // unchecked): rule 5 stays on in both of rule 9's runs.
                let keep = if rule == 9 { 1u32 << 5 } else { 0 };
                for &(air, shape) in family {
                    // Mutate in place, the stacks rebuilt; restored after the candidate.
                    let honest = frame.shapes[air];
                    frame.shapes[air] = shape;
                    if rule == 8 {
                        R2_KIND_MUTANT.with(|c| c.set(R2KindMutant::TraceLayout));
                    }
                    let consistent = restack(&mut frame);
                    let verdicts = consistent.then(|| {
                        let mutant = gov_mask(&elf, &st, &frame, LATE & !keep);
                        let refused = gov_mask(&elf, &st, &frame, LATE & !(1 << rule) & !keep);
                        let all_on = gov_mask(&elf, &st, &frame, 0);
                        (mutant, refused, all_on)
                    });
                    R2_KIND_MUTANT.with(|c| c.set(R2KindMutant::Honest));
                    frame.shapes[air] = honest;
                    assert!(restack(&mut frame), "the honest stacks rebuild");
                    let Some((mutant, refused, all_on)) = verdicts else {
                        continue;
                    };
                    tried += 1;
                    if mutant.is_err() || rule_of(&refused) != Some(rule) {
                        // The statement rules (rule 3, always on) meet it, or this rule does not:
                        // not this rule's case.
                        continue;
                    }
                    let name = frame.airs.air_refs()[air].name().to_string();
                    println!(
                        "R2GOVRULE {path} rule {rule} ({what}: {name} {honest:?} -> {shape:?}, candidate {tried}): refused -> {} | mutant (rule left out) -> GOVERNED | every rule on -> {}",
                        refused.as_ref().err().map_or("", String::as_str),
                        all_on.as_ref().err().map_or("GOVERNED", String::as_str),
                    );
                    if all_on.is_ok() {
                        failures.push(format!("{path} rule {rule}: governed with every rule on"));
                    }
                    found = true;
                    break;
                }
                if !found {
                    println!(
                        "R2GOVRULE {path} rule {rule} ({what}): NO candidate of {} ({tried} consistent) passes the statement rules and is refused by this rule",
                        family.len()
                    );
                    failures.push(format!("{path} rule {rule} ({what}): no candidate"));
                }
            }
        }
        println!(
            "R2GOVRULE summary: {done} statements, {} failures",
            failures.len()
        );
        assert_eq!(done, 1, "one governed census statement");
        assert!(failures.is_empty(), "{failures:#?}");
    }

    /// ★ Closing chain piece 12 (design D-e step 1; the lead's order 12-13 ~15:00Z): the default
    /// verifier's PLAN FRAME by step, per census statement (`CENSUS_FILES`), `FRAME_LAPS_ITERS`
    /// iterations in ONE process (iteration 0 = the cold process, the rest warm: the kind-AIR
    /// catalog is cached per ELF in process). Per iteration: `block_frame` by its own parts,
    /// `route2_admit`, governance by rule ([`R2_GOV_LAPS`]), then the whole verifier derivation's
    /// split (its `plan frame` part, which runs the same steps again, warm). Threads: the
    /// process's rayon pool (`RAYON_NUM_THREADS=1` for one thread). Measurement only.
    #[test]
    #[ignore = "piece 12 frame laps: needs CENSUS_ELF + CENSUS_FILES (box CPU)"]
    fn frame_laps_by_step_on_census_statements() {
        let format = BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let iters: usize = std::env::var("FRAME_LAPS_ITERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4);
        let threads = rayon::current_num_threads();
        for path in std::env::var("CENSUS_FILES")
            .expect("CENSUS_FILES")
            .split(':')
        {
            let bytes = std::fs::read(path).expect("proof");
            let st = crate::lfm::levels_file::BlockLevelsFile::from_published(&bytes, None)
                .or_else(|_| {
                    crate::lfm::levels_file::BlockLevelsFile::from_range_published(&bytes, None)
                })
                .expect("decode")
                .1
                .statement;
            let name = std::path::Path::new(path)
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            for it in 0..iters {
                let mut laps: Vec<(&'static str, f64)> = Vec::new();
                let t = std::time::Instant::now();
                let frame = crate::block_whir::block_frame_laps(
                    st.view(),
                    elf.as_slice().into(),
                    &opts,
                    &format,
                    Some(&mut laps),
                )
                .expect("frame");
                let frame_s = t.elapsed().as_secs_f64();
                let t = std::time::Instant::now();
                crate::block_whir::slot_plan::route2_admit(&frame, &format).expect("admitted");
                let admit_s = t.elapsed().as_secs_f64();
                R2_GOV_LAPS.with(|l| *l.borrow_mut() = Some(Vec::new()));
                let t = std::time::Instant::now();
                let governed =
                    r2_leaf_governs(elf.as_slice().into(), &frame, &st.view(), &format, &opts);
                let gov_s = t.elapsed().as_secs_f64();
                let gov_laps = R2_GOV_LAPS
                    .with(|l| l.borrow_mut().take())
                    .unwrap_or_default();
                let t = std::time::Instant::now();
                let _ = WhirBlockPlan::derive(&elf, &opts, &format, st.view(), None)
                    .expect("the plan derives");
                let derive_s = t.elapsed().as_secs_f64();
                let split = take_plan_split().unwrap_or_default();
                let ms = |v: f64| format!("{:.1}", v * 1e3);
                println!(
                    "R2LAPS {name} threads {threads} iter {it}{} | block_frame {} ms [{}] | route2_admit {} ms | governance {} ms ({}) [{}] | derive {} ms: plan frame {} ms, local lookups {} ms, base fixed columns {} ms, group costs {} ms, rest {} ms",
                    if it == 0 { " (cold process)" } else { "" },
                    ms(frame_s),
                    laps.iter()
                        .map(|(n, v)| format!("{n} {}", ms(*v)))
                        .collect::<Vec<_>>()
                        .join(", "),
                    ms(admit_s),
                    ms(gov_s),
                    if governed.is_ok() {
                        "governed"
                    } else {
                        "NOT governed"
                    },
                    gov_laps
                        .iter()
                        .map(|(n, v)| format!("{n} {}", ms(*v)))
                        .collect::<Vec<_>>()
                        .join(", "),
                    ms(derive_s),
                    ms(split[0]),
                    ms(split[1]),
                    ms(split[2]),
                    ms(split[3]),
                    ms(split[4] + split[5]),
                );
            }
        }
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

/// Which commit-label regime a plan derives under: the block's (route-2 admission over the
/// statement, then the host verifier's class labels) or a range map's (the map's labels, attached
/// by [`WhirBlockPlan::with_cluster_leaf_map`]; the range regime makes no route-2 claim).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LabelRegime {
    Block,
    RangeMap,
}

#[cfg(test)]
#[path = "route2_cache_tests.rs"]
mod route2_cache_tests;

/// Test only: where [`emit_leaf_group`]'s stages end, by instructions emitted.
#[cfg(test)]
pub(crate) mod stage_marks {
    use std::cell::RefCell;
    thread_local! {
        static MARKS: RefCell<Vec<(&'static str, usize)>> = const { RefCell::new(Vec::new()) };
    }
    pub(crate) fn mark(stage: &'static str, at: usize) {
        MARKS.with(|m| m.borrow_mut().push((stage, at)));
    }
    pub(crate) fn take() -> Vec<(&'static str, usize)> {
        MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()))
    }
}

/// Route 2 piece A (8t A.1): the canonical kind AIRs and their emission check.
#[cfg(test)]
mod kind_airs_tests {
    use super::*;

    #[test]
    fn route2_record_kind_height_boundaries() {
        use crate::block_whir::slot_plan::{RECORD_KINDS, kind_of};
        use crate::lfm::route2_admit::{Desc, check_kind_heights};
        use crate::tables::page::{DEFAULT_PAGE_SIZE, PageConfig};

        let caps = [
            ("ARITH256", 19),
            ("ARITH256_DIV", 19),
            ("ARITH256_WIDE", 19),
            ("BITWISE", 20),
            ("BLAKE2B", 16),
            ("BLAKE2B_ROUND", 18),
            ("BN254", 16),
            ("BRANCH", 21),
            ("BSWAP64", 19),
            ("BYTEWISE", 21),
            ("COPY_W", 20),
            ("CPU", 21),
            ("CPU32", 21),
            ("DECODE", 24),
            ("DVRM", 21),
            ("ECDAS", 17),
            ("ECDAS_BN254", 17),
            ("ECREC_W", 18),
            ("EQ", 21),
            ("FP254", 18),
            ("FP2_254", 18),
            ("FP2_381", 18),
            ("FP381", 18),
            ("HALT", 0),
            ("JUMPDEST", 17),
            ("JUMPDEST_STEP", 14),
            ("KECCAK_RC", 5),
            ("KECCAK_RND", 16),
            ("KECCAK_W", 17),
            ("LOCAL_BYTES", 16),
            ("LT", 21),
            ("MEMW_R", 21),
            ("MEMW_W", 21),
            ("MEM_LOAD2W", 21),
            ("MEM_LOAD8", 21),
            ("MEM_LOADW", 21),
            ("MEM_STORE2W", 21),
            ("MEM_STORE8", 21),
            ("MEM_STOREW", 21),
            ("MUL", 21),
            ("PAGE_P", 19),
            ("PAGE_W", 15),
            ("PAGE_Z", 19),
            ("REGISTER", 6),
            ("SHA256", 17),
            ("SHA256_K", 6),
            ("SHA256_ROUND", 17),
            ("SHA256_SCHEDULE", 17),
            ("SHIFT", 21),
        ];
        assert_eq!(caps.len(), RECORD_KINDS.len());

        let blake2b_group = [
            ("BRANCH".to_string(), 18),
            ("BLAKE2B_ROUND".to_string(), 18),
            ("BLAKE2B_ROUND".to_string(), 18),
            ("BLAKE2B".to_string(), 16),
        ];
        use crate::block_whir::slot_plan::class_of;
        assert_eq!(class_of(&blake2b_group, 4), Some('F'));
        let mut over = blake2b_group.to_vec();
        over.push(blake2b_group[1].clone());
        assert_eq!(class_of(&over, 4), None);
        let blake2b_slots: Vec<_> = super::super::route2_descriptor::slots_of("FW")
            .expect("typed finish and walk slots")
            .into_iter()
            .filter_map(|(class, id)| {
                let kind = RECORD_KINDS[id as usize];
                kind.starts_with("BLAKE2B").then_some((class, kind))
            })
            .collect();
        assert_eq!(
            blake2b_slots,
            [
                ('F', "BLAKE2B"),
                ('F', "BLAKE2B_ROUND"),
                ('F', "BLAKE2B_ROUND")
            ]
        );

        let format = BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let bytes = include_bytes!("testdata/poc_rodata_commit.elf");
        let elf = executor::elf::Elf::load(bytes).expect("fixture ELF");
        let tag = crate::block_whir::block_format_tag(&format);
        let decoded =
            crate::tables::decode::decoded_for_verifier(bytes, &elf, &tag).expect("decoded ELF");
        let program = crate::block_whir::BlockProgram::loaded(bytes, &elf);
        let mut airs = catalog_airs(program, &decoded, &opts, &format, 1).expect("catalog AIRs");
        let page_size = DEFAULT_PAGE_SIZE as u64;
        let page_configs = vec![
            PageConfig::with_data(0, vec![1]),
            PageConfig::zero_init(page_size),
            PageConfig::with_private_input(2 * page_size, Vec::new()),
        ];
        airs.with_word_memory_at(&opts, [1; 7], &page_configs, 1)
            .expect("all three page AIR kinds");

        let kinds: Vec<_> = airs.air_refs().iter().map(|a| kind_of(a.name())).collect();
        // Rule 10 reads only the kinds and heights in the stated order.
        let mut frame = BlockFrame {
            tag,
            decoded,
            page_configs,
            page_tables: Vec::new(),
            airs,
            shapes: vec![(0, 0); kinds.len()],
            config: format.group_chain_config(&[(30, 20)]),
            order: Vec::new(),
            sizes: Vec::new(),
            stack_layouts: Vec::new(),
            domains: Vec::new(),
            local_base: None,
            proof_options: opts,
            split: None,
        };
        for kind in RECORD_KINDS {
            let &(_, cap) = caps
                .iter()
                .find(|&&(name, _)| name == kind)
                .unwrap_or_else(|| panic!("missing cap for {kind}"));
            let air = kinds
                .iter()
                .position(|name| name == kind)
                .unwrap_or_else(|| panic!("missing AIR for {kind}"));
            if kind.starts_with("BLAKE2B") {
                let refs = frame.airs.air_refs();
                let layout =
                    crate::multilinear_prove::layout_of(refs[air], refs[air].trace_layout().0, cap)
                        .expect("canonical BLAKE2b layout");
                let shape = stark::multilinear_table::ArgueShape::of(&layout.statement());
                super::super::route2_phase_c::check_table_kind(kind, &shape)
                    .expect("typed BLAKE2b body matches the canonical AIR");
            }
            frame.order.push(air);
            frame.shapes[air].1 = cap;
        }
        let mut desc = Desc {
            kinds,
            vars: frame.shapes.iter().map(|&(_, vars)| vars).collect(),
            tmpls: Vec::new(),
            order: frame.order.clone(),
            sizes: Vec::new(),
            page_bases: Vec::new(),
            first_page: 0,
            local: true,
            argue: frame.config.format.argue,
            stack: frame.config.format.stack,
            pair: false,
        };
        check_kind_heights(&desc).expect("all literal caps fit descriptor admission");
        r2_check_kind_heights(&frame).expect("all literal caps fit frame admission");

        for &air in &frame.order {
            let kind = &desc.kinds[air];
            let cap = desc.vars[air];
            desc.vars[air] = cap + 1;
            frame.shapes[air].1 = cap + 1;
            let reason = format!("above its kind's capacity 2^{cap}");
            let desc_err = check_kind_heights(&desc).expect_err("descriptor height above cap");
            let frame_err = r2_check_kind_heights(&frame).expect_err("frame height above cap");
            for err in [desc_err, frame_err] {
                assert!(err.contains(kind) && err.contains(&reason), "{kind}: {err}");
            }
            desc.vars[air] = cap;
            frame.shapes[air].1 = cap;
        }
    }

    /// Review R-ROUTE2-D10B I2: P's slot list holds no kind with an interaction on a local bus
    /// (sender or receiver), so a P table's instance constants (REGISTER's `final_pc_ts`, a page's
    /// base) never enter a transcript through a local group's table digest. Every P kind's body is
    /// read: the catalog kinds' canonical AIRs, the D10 REGISTER body and the three page kinds' D10
    /// bodies. Non-vacuous: KECCAK_RND's canonical body, built the same way, has one.
    #[test]
    fn every_typed_kind_has_its_preprocessed_leg() {
        // M4: every kind of every class list (the typed slot bodies), its canonical body's
        // preprocessed count covered by its leg class (`kind_leg`); the D10 instance kinds on
        // their D10 bodies. Fails closed on a kind with preprocessed columns and no leg (the
        // pre-card's first run at `c6ae170d2` found CPU in the F list that way).
        use crate::block_whir::slot_plan::class_list;
        use crate::tables::page::PageConfig;
        use crate::tables::page_w::{PageTable, PageTableKind};
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let bytes = crate::test_utils::asm_elf_bytes("add_64bit");
        let elf = executor::elf::Elf::load(&bytes).expect("the ELF loads");
        let tag = crate::block_whir::block_format_tag(&format);
        let decoded = crate::tables::decode::decoded_for_verifier(&bytes, &elf, &tag)
            .expect("the ELF decodes");
        let program = crate::block_whir::BlockProgram::loaded(&bytes, &elf);
        let kinds = canonical_kind_airs(program, &decoded, &opts, &format).expect("kind AIRs");
        let page = |kind| PageTable {
            kind,
            base: 0,
            log_pages: 0,
            first: 0,
        };
        let d10 = d10_bodies(&opts).expect("D10 bodies");
        let mut legs: std::collections::BTreeMap<&str, KindLeg> = Default::default();
        for class in ['K', 'C', 'E', 'W', 'F', 'P'] {
            for (kind, _) in class_list(class) {
                let npre = match kind {
                    "CPU" => d10.cpu[0].num_precomputed_columns(),
                    "REGISTER" => d10.register[0].num_precomputed_columns(),
                    "PAGE_W" => {
                        crate::table_airs::create_page_w_air(&opts, &PageConfig::zero_init(0))
                            .expect("PAGE_W")
                            .num_precomputed_columns()
                    }
                    "PAGE_Z" | "PAGE_P" => crate::table_airs::create_page_table_air(
                        &opts,
                        &page(if kind == "PAGE_Z" {
                            PageTableKind::Zero
                        } else {
                            PageTableKind::Private
                        }),
                        &[if kind == "PAGE_Z" {
                            PageConfig::zero_init(0)
                        } else {
                            PageConfig::with_private_input(0, Vec::new())
                        }],
                    )
                    .expect("page block")
                    .num_precomputed_columns(),
                    _ => kinds
                        .get(kind)
                        .expect("a catalog body")
                        .num_precomputed_columns(),
                };
                let leg = kind_leg(kind, npre).unwrap_or_else(|e| panic!("{class} {kind}: {e}"));
                legs.insert(kind, leg);
            }
        }
        // The control: the kinds with preprocessed columns are exactly the legs this unit built.
        let with: Vec<(&str, KindLeg)> = legs
            .iter()
            .filter(|(_, l)| **l != KindLeg::None)
            .map(|(k, l)| (*k, *l))
            .collect();
        assert_eq!(
            with,
            vec![
                ("BITWISE", KindLeg::Bitwise),
                ("CPU", KindLeg::Timestamp),
                ("DECODE", KindLeg::Prepared),
                ("JUMPDEST_STEP", KindLeg::JumpdestStep),
                ("KECCAK_RC", KindLeg::Const),
                ("LOCAL_BYTES", KindLeg::LocalBytes),
                ("PAGE_P", KindLeg::Ramp),
                ("PAGE_W", KindLeg::PageW),
                ("PAGE_Z", KindLeg::Ramp),
                ("REGISTER", KindLeg::Register),
                ("SHA256_K", KindLeg::Const),
            ],
            "the kinds with preprocessed columns and their legs"
        );
        // Non-vacuous: a kind with columns the mapping does not know is refused.
        assert!(
            kind_leg("MUL", 1).is_err(),
            "an unknown preprocessed kind is refused"
        );
    }

    #[test]
    fn a_slot_leg_checks_its_tables_route() {
        use super::super::route2_phase_c::{FixedLeg, SlotLeg};
        let cfg = crate::tables::page::PageConfig::with_data(0x20_0000, vec![7u8; 64]);
        let cols = crate::tables::page_w::preprocessed_columns(&cfg);
        let sparse = SlotLeg::Fixed {
            vars: 15,
            form: FixedLeg::PageW {
                init: cols[1..].to_vec(),
                aux: 0x200,
            },
        };
        let dense = SlotLeg::Fixed {
            vars: 15,
            form: FixedLeg::PageWPrepared { aux: 0x200 },
        };
        let prepared = Route::Prepared {
            settled: 5,
            num_vars: 15,
        };
        // The shape the first M4 card run met on the real ELF: a dense PAGE_W is a prepared table.
        assert!(r2_leg_checks_route(&dense, &prepared, 5, 0));
        assert!(!r2_leg_checks_route(&sparse, &prepared, 5, 0));
        assert!(!r2_leg_checks_route(
            &dense,
            &Route::Prepared {
                settled: 4,
                num_vars: 15
            },
            5,
            0
        ));
        assert!(r2_leg_checks_route(
            &sparse,
            &Route::Page(cols.clone()),
            5,
            0
        ));
        assert!(!r2_leg_checks_route(
            &dense,
            &Route::Page(cols.clone()),
            5,
            0
        ));
        let mut other = cols.clone();
        other[2][3] = FE::from(9u64);
        assert!(!r2_leg_checks_route(&sparse, &Route::Page(other), 5, 0));
        assert!(r2_leg_checks_route(
            &SlotLeg::Timestamp,
            &Route::Timestamp,
            1,
            0
        ));
        assert!(!r2_leg_checks_route(
            &SlotLeg::Ramp,
            &Route::Timestamp,
            1,
            0
        ));
        assert!(r2_leg_checks_route(
            &SlotLeg::Ramp,
            &Route::Page(vec![crate::tables::page_w::offset_column_of(1 << 16)]),
            1,
            0
        ));
        assert!(r2_leg_checks_route(&SlotLeg::Prepared, &prepared, 5, 0));
        assert!(!r2_leg_checks_route(&SlotLeg::None, &prepared, 5, 0));
    }

    #[test]
    fn the_page_class_holds_no_local_bus_kind() {
        use crate::block_whir::slot_plan::class_list;
        use crate::tables::local_bytes::LOCAL_BUSES;
        use crate::tables::page::PageConfig;
        use crate::tables::page_w::{PageTable, PageTableKind};
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let bytes = crate::test_utils::asm_elf_bytes("add_64bit");
        let elf = executor::elf::Elf::load(&bytes).expect("the ELF loads");
        let tag = crate::block_whir::block_format_tag(&format);
        let decoded = crate::tables::decode::decoded_for_verifier(&bytes, &elf, &tag)
            .expect("the ELF decodes");
        let program = crate::block_whir::BlockProgram::loaded(&bytes, &elf);
        let kinds = canonical_kind_airs(program, &decoded, &opts, &format).expect("kind AIRs");
        let on_local = |air: &DynAir<'_>| {
            air.bus_interactions()
                .iter()
                .any(|i| LOCAL_BUSES.contains(&i.bus_id))
        };
        let register: crate::VmAir = Box::new(crate::table_airs::create_register_air(&opts, 0));
        let page = |kind| PageTable {
            kind,
            base: 0,
            log_pages: 0,
            first: 0,
        };
        let page_w =
            crate::table_airs::create_page_w_air(&opts, &PageConfig::zero_init(0)).expect("PAGE_W");
        let page_z = crate::table_airs::create_page_table_air(
            &opts,
            &page(PageTableKind::Zero),
            &[PageConfig::zero_init(0)],
        )
        .expect("PAGE_Z");
        let page_p = crate::table_airs::create_page_table_air(
            &opts,
            &page(PageTableKind::Private),
            &[PageConfig::with_private_input(0, Vec::new())],
        )
        .expect("PAGE_P");
        let mut read = 0;
        for (kind, _) in class_list('P') {
            let body: &DynAir<'_> = match kind {
                "REGISTER" => &*register,
                "PAGE_W" => &*page_w,
                "PAGE_Z" => &*page_z,
                "PAGE_P" => &*page_p,
                _ => kinds.get(kind).unwrap_or_else(|e| panic!("P: {kind}: {e}")),
            };
            assert!(!on_local(body), "P's {kind} has a local-bus interaction");
            read += 1;
        }
        assert_eq!(read, class_list('P').len(), "every P kind read");
        let keccak = kinds.get("KECCAK_RND").expect("KECCAK_RND");
        assert!(
            on_local(keccak),
            "the predicate sees KECCAK_RND's local sends"
        );
    }

    /// Every F / W / last-K slot kind has one canonical AIR (built once a process for the options,
    /// the format and the ELF); every table of a second catalog block (two of each kind: the
    /// instances `[0]` and `[1]`) passes the emission check at two heights; the check refuses
    /// another kind, another variant of the kind (KECCAK_RND's other forms, ECDAS's other form:
    /// constraint program or bus) and a bus whose CONSTANTS alone differ (CPU at another
    /// `ts_base`: the body barrier passes, so the refusal is the bus barrier's: non-vacuous).
    #[test]
    fn every_slot_kind_has_one_canonical_air_and_the_emission_check_refuses_another_variant() {
        use crate::block_whir::slot_plan::{class_list, kind_of};
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let bytes = crate::test_utils::asm_elf_bytes("add_64bit");
        let elf = executor::elf::Elf::load(&bytes).expect("the ELF loads");
        let tag = crate::block_whir::block_format_tag(&format);
        let decoded = crate::tables::decode::decoded_for_verifier(&bytes, &elf, &tag)
            .expect("the ELF decodes");
        let program = crate::block_whir::BlockProgram::loaded(&bytes, &elf);
        let kinds = canonical_kind_airs(program, &decoded, &opts, &format).expect("kind AIRs");
        let again = canonical_kind_airs(program, &decoded, &opts, &format).expect("kind AIRs");
        assert!(
            Arc::ptr_eq(&kinds, &again),
            "cached per (options, format, ELF)"
        );
        let mut slot_kinds = 0;
        // Review R-ROUTE2-KINDAIRS M1 / L4: every F / W / K slot kind and P's fixed kinds have a
        // canonical AIR; every instance kind is refused by name.
        for class in ['F', 'W', 'K', 'P'] {
            for (kind, _) in class_list(class) {
                if R2_INSTANCE_KINDS.contains(&kind) {
                    let Err(e) = kinds.get(kind) else {
                        panic!("{kind}: an instance kind is refused");
                    };
                    assert!(e.contains("instance kind"), "{e}");
                    continue;
                }
                let air = kinds
                    .get(kind)
                    .unwrap_or_else(|e| panic!("{class}: {kind}: {e}"));
                assert_eq!(kind_of(air.name()), kind);
                slot_kinds += 1;
            }
        }
        for kind in R2_INSTANCE_KINDS {
            assert!(kinds.get(kind).is_err(), "{kind} refused");
        }
        // Instances: a second catalog block, two tables of every kind.
        let two = catalog_airs(program, &decoded, &opts, &format, 2).expect("catalog x2");
        let mut checked = 0;
        for air in two.air_refs() {
            let kind = kind_of(air.name());
            if R2_INSTANCE_KINDS.contains(&kind.as_str()) {
                continue;
            }
            let canon = kinds.get(&kind).expect("a canonical AIR");
            let width = stark::traits::AIR::trace_layout(air).0;
            let cap = crate::lfm::route2_phase_c::kind_capacity(&kind).unwrap_or(4);
            for vars in [4usize, cap.max(4)] {
                r2_kind_air_check(canon, air, width, vars)
                    .unwrap_or_else(|e| panic!("{} at 2^{vars}: {e}", air.name()));
                checked += 1;
            }
        }
        // Another kind.
        let (lt, shift) = (
            kinds.get("LT").expect("LT"),
            kinds.get("SHIFT").expect("SHIFT"),
        );
        let w = stark::traits::AIR::trace_layout(shift).0;
        let e = r2_kind_air_check(lt, shift, w, 4).expect_err("another kind refused");
        assert!(e.contains("another kind"), "{e}");
        // Another variant of the kind: KECCAK_RND's other forms, ECDAS's other form.
        use crate::tables::ecdas::EcdasForm;
        use crate::tables::keccak_rnd::KeccakRndForm;
        let canon_k = kinds.get("KECCAK_RND").expect("KECCAK_RND");
        let mut refused = Vec::new();
        for form in [
            KeccakRndForm::Full,
            KeccakRndForm::Lean,
            KeccakRndForm::LeanLocal,
        ] {
            if form == format.keccak_rnd {
                continue;
            }
            let other: crate::VmAir = Box::new(
                crate::table_airs::create_keccak_rnd_air_for(&opts, form)
                    .with_name("KECCAK_RND[0]"),
            );
            let w = stark::traits::AIR::trace_layout(&*other).0;
            let e = r2_kind_air_check(canon_k, &*other, w, 16).expect_err("another form refused");
            refused.push(format!("KECCAK_RND {form:?}: {e}"));
        }
        let canon_e = kinds.get("ECDAS").expect("ECDAS");
        for form in [EcdasForm::Bytes, EcdasForm::Halves] {
            if form == format.ecdas {
                continue;
            }
            let other = crate::table_airs::create_ecdas_air_for(&opts, form, "ECDAS[0]");
            let w = stark::traits::AIR::trace_layout(&*other).0;
            let e = r2_kind_air_check(canon_e, &*other, w, 17).expect_err("another form refused");
            refused.push(format!("ECDAS {form:?}: {e}"));
        }
        assert_eq!(refused.len(), 3, "two KECCAK_RND forms and one ECDAS form");
        // Constants alone (the bus barrier, non-vacuous: one constraint program).
        let cpu = |ts: u64| -> crate::VmAir {
            Box::new(crate::table_airs::create_cpu_air(&opts, ts).with_name("CPU[0]"))
        };
        let (c0, c1) = (cpu(0), cpu(crate::tables::cpu::TIMESTAMP_STRIDE << 16));
        let w = stark::traits::AIR::trace_layout(&*c0).0;
        let s0 = Shapes::build(&[&*c0 as &DynAir<'_>], &[(w, 4)], &[0]).expect("a CPU shape");
        let s1 = Shapes::build(&[&*c1 as &DynAir<'_>], &[(w, 4)], &[0]).expect("a CPU shape");
        assert!(
            r2_same_body(&s0, &s1),
            "one constraint program: the body barrier passes"
        );
        let e = r2_kind_air_check(&*c0, &*c1, w, 4).expect_err("constants refused");
        assert!(e.contains("bus interactions"), "{e}");
        refused.push(format!("CPU ts_base moved: {e}"));
        // Review R-ROUTE2-KINDAIRS (b): each remaining compared field is load-bearing (the
        // instance's side moved; every earlier barrier passes, so the named one refuses).
        let (lt, w) = (
            kinds.get("LT").expect("LT"),
            stark::traits::AIR::trace_layout(kinds.get("LT").expect("LT")).0,
        );
        r2_kind_air_check(lt, lt, w, 4).expect("LT is its own canonical AIR");
        for (mutant, barrier) in [
            (R2KindMutant::TraceLayout, "trace layout"),
            (R2KindMutant::Selector, "constraint program"),
            (R2KindMutant::PreCount, "preprocessed count"),
            (R2KindMutant::DigestHeight, "table digest"),
        ] {
            R2_KIND_MUTANT.with(|c| c.set(mutant));
            let got = r2_kind_air_check(lt, lt, w, 4);
            R2_KIND_MUTANT.with(|c| c.set(R2KindMutant::Honest));
            let e = got.expect_err("the mutant refused");
            assert!(e.contains(barrier), "{mutant:?}: {e}");
            refused.push(format!("{mutant:?}: {barrier}"));
        }
        println!(
            "KIND AIRS: {} kinds, {slot_kinds} F / W / K slot kinds, {checked} instance checks \
             pass; refused: another kind; {}",
            kinds.kinds().count(),
            refused.join("; ")
        );
    }
}

#[cfg(test)]
mod local_any_tests {
    use super::emit_local_any;
    use crate::lfm::builder::LfmBuilder;
    use crate::lfm::compiler::compile;
    use crate::lfm::executor::execute;
    use crate::lfm::word::base_word;
    use crate::tables::types::FE;

    /// Review R-ROUTE2-LOCALARGUE M2: over EVERY presence vector of an F group's local units
    /// (KECCAK_RND x 3 then LOCAL_BYTES: 2^4) and of the last K's (x 5 then LOCAL_BYTES: 2^6), the
    /// structural asserts execute exactly when the KECCAK_RND presences are a prefix and
    /// LOCAL_BYTES' equals the first KECCAK_RND's, and then `any` is the OR of every local
    /// presence. The twin with ONLY the prefix assert dropped executes on `[0, 1, 0, 0]` with
    /// `any = 0` and a local table present (the prefix assert's own effect).
    #[test]
    fn any_local_is_the_or_exactly_on_prefix_presence_vectors() {
        let run = |n: usize, v: &[u64], prefix: bool| -> Option<u64> {
            let mut b = LfmBuilder::new();
            let a = b.declare_arena(n as u32);
            let cells: Vec<_> = (0..n as u32).map(|i| b.hint_felt(a, i)).collect();
            let any = emit_local_any(&mut b, &cells, prefix, true);
            b.public(any.as_cell());
            let p = compile(b.finish());
            let words = v.iter().map(|&x| base_word(FE::from(x))).collect();
            execute(&p, &[words]).ok().map(|o| {
                crate::lfm::word::word_as_base(&o.public_words[0].1)
                    .expect("base")
                    .canonical()
            })
        };
        for n in [4usize, 6] {
            let mut admitted = 0;
            for mask in 0u32..(1 << n) {
                let v: Vec<u64> = (0..n).map(|i| u64::from((mask >> i) & 1)).collect();
                let k = &v[..n - 1];
                let is_prefix = k.windows(2).all(|w| w[1] <= w[0]);
                let tied = v[n - 1] == k[0];
                let or = u64::from(v.contains(&1));
                let got = run(n, &v, true);
                if is_prefix && tied {
                    admitted += 1;
                    assert_eq!(got, Some(or), "{v:?}: executes, any = the OR");
                } else {
                    assert_eq!(got, None, "{v:?}: refused");
                }
            }
            // The admitted vectors: KECCAK_RND count 0..n-1, LOCAL_BYTES = [count >= 1].
            assert_eq!(
                admitted, n,
                "{n} units: one admitted vector a KECCAK_RND count"
            );
        }
        assert_eq!(
            run(4, &[0, 1, 0, 0], false),
            Some(0),
            "the prefix assert dropped: any 0 with KECCAK_RND_1 present"
        );
        assert_eq!(
            run(4, &[0, 1, 0, 0], true),
            None,
            "the honest program refuses it"
        );
    }
}

#[cfg(test)]
mod d10_terms_tests {
    use super::r2_check_d10_terms;
    use crate::lfm::builder::LfmBuilder;

    /// Review R-ROUTE2-D10B L3: a canonical instance body without its D10 terms is refused (no
    /// terms at all, a missing slot entry, an empty term list); with its terms, and a non-canonical
    /// slot without any, it passes.
    #[test]
    fn a_canonical_instance_body_needs_its_d10_terms() {
        let mut b = LfmBuilder::new();
        let theta = b.felt_const(crate::tables::types::FE::from(4u64));
        let term = vec![(theta, vec![vec![true]])];
        let canon = [false, true];
        assert!(r2_check_d10_terms(&canon, Some(&[None, Some(term.clone())])).is_ok());
        assert!(r2_check_d10_terms(&canon, None).is_err());
        assert!(r2_check_d10_terms(&canon, Some(&[None, None])).is_err());
        assert!(r2_check_d10_terms(&canon, Some(&[None, Some(Vec::new())])).is_err());
        assert!(r2_check_d10_terms(&[false, false], None).is_ok());
    }
}

/// D13 piece 5: the tail's output reads from descriptor v5's OUTPUT cells.
#[cfg(all(test, not(feature = "blake2b-320")))]
mod r2_tail_tests {
    use super::*;
    use crate::lfm::compiler::compile;
    use crate::lfm::executor::execute;
    use crate::lfm::word::{base_word, word_as_ext};

    /// A 192-byte output ending in a zero byte, nonzero elsewhere.
    fn output() -> Vec<u8> {
        let mut out: Vec<u8> = (0..192u32).map(|i| (i * 37 + 11) as u8 | 1).collect();
        out[191] = 0;
        out
    }

    /// The cell target and halves (over hinted byte cells) beside the constant ones (over the
    /// honest bytes), at nontrivial `z, α`: publishes [cell target, constant target, cell halves..,
    /// constant halves..].
    fn run(arena_bytes: &[u8], honest: &[u8]) -> (FEE, FEE, Vec<LfmWord>, Vec<LfmWord>) {
        let mut b = LfmBuilder::new();
        let arena = b.declare_arena(arena_bytes.len() as u32);
        let cells: Vec<crate::lfm::builder::Felt> = (0..arena_bytes.len() as u32)
            .map(|i| b.hint_felt(arena, i))
            .collect();
        let z = b.ext_const(&FEE::new([
            FE::from(0x1234_5678u64),
            FE::from(9u64),
            FE::from(77u64),
        ]));
        let alpha = b.ext_const(&FEE::new([
            FE::from(31u64),
            FE::from(0xdead_beefu64),
            FE::from(5u64),
        ]));
        let t_cells = emit_expected_cells(&mut b, &cells, 0, z, alpha);
        let t_const = emit_expected(&mut b, honest, 0, z, alpha);
        b.public(t_cells.as_cell());
        b.public(t_const.as_cell());
        for h in emit_out_halves(&mut b, &cells) {
            b.public(h.as_cell());
        }
        for h in out_halves(honest) {
            let f = b.felt_const(h);
            b.public(f.as_cell());
        }
        let program = compile(b.finish());
        let words: Vec<LfmWord> = arena_bytes
            .iter()
            .map(|&x| base_word(FE::from(u64::from(x))))
            .collect();
        let p: Vec<LfmWord> = execute(&program, &[words])
            .expect("executes")
            .public_words
            .iter()
            .map(|(_, w)| *w)
            .collect();
        let n = honest.len() / 4;
        (
            word_as_ext(&p[0]).expect("ext"),
            word_as_ext(&p[1]).expect("ext"),
            p[2..2 + n].to_vec(),
            p[2 + n..2 + 2 * n].to_vec(),
        )
    }

    #[test]
    fn the_tail_from_output_cells_is_the_constant_tail() {
        let out = output();
        let (tc, tk, hc, hk) = run(&out, &out);
        assert_eq!(tc, tk, "the COMMIT target from cells is the native one");
        assert_eq!(
            hc, hk,
            "the published halves from cells are the native ones"
        );
        assert_eq!(hc.len(), 48);
    }

    /// The mutant `CommitReadsShadowByte`'s mirror: a changed live byte (the last, a zero byte,
    /// and a middle one) moves the cell target and the halves: the tail reads the cells, so the
    /// bus cannot close and the published output differs (the outer comparison refuses it).
    #[test]
    fn a_changed_output_cell_moves_the_target_and_the_halves() {
        let out = output();
        for at in [0usize, 95, 191] {
            let mut moved = out.clone();
            moved[at] = moved[at].wrapping_add(1);
            let (tc, tk, hc, hk) = run(&moved, &out);
            assert_ne!(tc, tk, "byte {at}: the target reads the cell");
            assert_ne!(hc, hk, "byte {at}: the halves read the cell");
        }
    }
}

thread_local! {
    /// PROBE (lane 35): seconds spent in r2_typed_parts, r2_local_unit_shape, r2_chain_envelope on this thread.
    static R2T_PROBE: std::cell::Cell<[f64; 3]> = const { std::cell::Cell::new([0.0; 3]) };
}
fn r2t_probe_add(i: usize, secs: f64) {
    R2T_PROBE.with(|c| {
        let mut a = c.get();
        a[i] += secs;
        c.set(a);
    });
}
pub(crate) fn r2t_probe() -> [f64; 3] {
    R2T_PROBE.with(std::cell::Cell::get)
}
/// The group's typed slot list ([`r2_typed_parts`]) derived once per emission or words call and
/// read by every user there: a function of the plan and the group alone.
type R2ListCell<'a> = std::cell::OnceCell<R2SlotList<'a>>;
fn r2_list_once<'c, 'a>(
    cell: &'c R2ListCell<'a>,
    plan: &'a WhirBlockPlan,
    g: usize,
    refs: &[&'a DynAir<'a>],
    tables: &[usize],
) -> Result<&'c R2SlotList<'a>, String> {
    if let Some(list) = cell.get() {
        return Ok(list);
    }
    let list = r2_typed_parts(plan, g, refs, tables)?;
    Ok(cell.get_or_init(|| list))
}
fn r2_typed_parts<'a>(
    plan: &'a WhirBlockPlan,
    g: usize,
    refs: &[&'a DynAir<'a>],
    tables: &[usize],
) -> Result<R2SlotList<'a>, String> {
    let t = std::time::Instant::now();
    let r = r2_typed_parts_inner(plan, g, refs, tables);
    r2t_probe_add(0, t.elapsed().as_secs_f64());
    r
}
fn r2_local_unit_shape<'a>(
    plan: &'a WhirBlockPlan,
    g: usize,
    refs: &[&'a DynAir<'a>],
    tables: &[usize],
    classes: Option<&GroupClasses>,
    list: &R2ListCell<'a>,
) -> Result<R2LocalUnitShape, String> {
    let t = std::time::Instant::now();
    let r = r2_local_unit_shape_inner(plan, g, refs, tables, classes, list);
    r2t_probe_add(1, t.elapsed().as_secs_f64());
    r
}
pub(crate) fn r2_chain_envelope(
    plan: &WhirBlockPlan,
    g: usize,
) -> Result<Option<Arc<super::route2_open::EnvelopeLayout>>, String> {
    let t = std::time::Instant::now();
    let r = r2_chain_envelope_inner(plan, g);
    r2t_probe_add(2, t.elapsed().as_secs_f64());
    r
}

/// The pre-port share, kept as the stage-2 test oracle.
#[cfg(test)]
fn legacy_emit_share(b: &mut LfmBuilder, p: Ext, q: Ext) -> Ext {
    let one = b.ext_const(&FEE::one());
    let inv = b.ediv(one, q);
    b.emul(p, inv)
}

/// The pre-port local absorbs ([`emit_local_challenges`]), kept as the stage-2 test oracle.
#[cfg(test)]
fn legacy_local_absorbs(
    b: &mut LfmBuilder,
    own: &mut WhirTranscript,
    answers: &[Ext],
    label: &[u8],
    digests: &[[u8; 32]],
) {
    for answer in answers {
        own.absorb_ext(b, *answer);
    }
    own.absorb_const_bytes(label);
    for digest in digests {
        own.absorb_const_bytes(digest);
    }
}

/// The pre-port local balance ([`emit_local_argue`]), kept as the stage-2 test oracle.
#[cfg(test)]
fn legacy_local_balance(b: &mut LfmBuilder, outputs: &[(Ext, Ext)]) {
    let mut sum: Option<Ext> = None;
    for (p, q) in outputs {
        let _s = super::builder::census_hook::Scope::new("local_share");
        let share = legacy_emit_share(b, *p, *q);
        sum = Some(match sum {
            None => share,
            Some(running) => b.eadd(running, share),
        });
    }
    let zero = b.ext_const(&FEE::zero());
    b.assert_eq_ext(sum.expect("a local tree"), zero);
}

#[cfg(test)]
mod kc_port_tests {
    use super::*;
    use crate::tables::types::GoldilocksExtension;

    /// The ported block pieces are the pre-port ones instruction for instruction and scope mark
    /// for scope mark: a share, the commit-time point and its sponge, the local absorbs, the
    /// fork's index (the sponge's next draw after them) and the local balance.
    #[test]
    fn ported_block_pieces_match_the_legacy_ones() {
        use super::super::builder::census_hook;
        let fee = |x: u64| FE::from(x).to_extension::<GoldilocksExtension>();
        for uniform in [false, true] {
            let run = |legacy: bool| {
                census_hook::ON.with(|o| o.set(true));
                census_hook::N.with(|n| n.set(0));
                census_hook::MARKS.with(|m| m.borrow_mut().clear());
                let mut b = LfmBuilder::new()
                    .with_wrap_hash(super::super::edsl::WrapHash::Blake3)
                    .with_uniform_literals(uniform);
                let v: Vec<Ext> = (0..6).map(|i| b.ext_lit(&fee(10 + i))).collect();
                let roots: Vec<Cell> = (0..4)
                    .map(|i| b.felt_lit(FE::from(90 + i)).as_cell())
                    .collect();
                let _ = if legacy {
                    legacy_emit_share(&mut b, v[0], v[1])
                } else {
                    emit_share(&mut b, v[0], v[1])
                };
                let prefix = [7u8; 41];
                let (_, mut t) = if legacy {
                    legacy_emit_commit_ood_transcript(&mut b, &prefix, &roots, 3, 5)
                } else {
                    emit_commit_ood_transcript(&mut b, &prefix, &roots, 3, 5)
                };
                let (label, digests) = ([3u8; 32], [[1u8; 32], [2u8; 32]]);
                let index = 5u64.to_le_bytes();
                if legacy {
                    legacy_local_absorbs(&mut b, &mut t, &v[..2], &label, &digests);
                    t.absorb_const_bytes(&index);
                } else {
                    kc_body::block::emit_local_absorbs(&mut b, &mut t, &v[..2], &label, &digests);
                    kc_body::block::absorb_fork_index(&mut b, &mut t, &index);
                }
                let _ = t.sample_ext(&mut b);
                let outputs = [(v[2], v[3]), (v[4], v[5])];
                if legacy {
                    legacy_local_balance(&mut b, &outputs);
                } else {
                    kc_body::block::emit_local_balance(&mut b, &outputs);
                }
                census_hook::ON.with(|o| o.set(false));
                let marks = census_hook::MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
                format!("{:?} {:?}", b.instrs(), marks)
            };
            assert_eq!(run(true), run(false), "uniform {uniform}");
        }
    }
}
