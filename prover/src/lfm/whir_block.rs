//! The no-epoch WHIR BLOCK's recursion: the tree plan, the leaf program and its
//! arena (D-NOEPOCH §12.5, I-NOEPOCH-W §9).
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
//!    ([`emit_commit_ood_point`]); the fork, each table's argument with its
//!    preprocessed leg ([`emit_table_walk`]), the group's opening with its
//!    answers carried — the front's cells again ([`emit_group_walk_chains`]),
//!    each prepared table's opening — #1010's epoch legs, on the fork.
//! 3. Publishes the block layout ([`BlockLayout::child`]): the block's id, the
//!    state, the public output's halves, and `Σ p/q` over its tables — minus the
//!    COMMIT-bus target on the leaf that carries it ([`CARRIER`]).
//!
//! The nodes are [`super::block_node`]'s, unchanged: they check the id, the
//! state and the output equal across children, add the sums, and the top
//! asserts the total is zero — the host's single bus check, where every table's
//! share is in scope. A leaf divides `p/q` itself, as #1010's epoch closure does,
//! so the node needs no fraction arithmetic ([`emit_share`]: the share is
//! `p · (1/q)`, so a zero denominator has no satisfying assignment whatever `p`
//! is, the host's `None`; `LFM_WHIR_SHARE_INVERSE=0` restores the former
//! `ediv(p, q)`, which leaves the share free when `p = q = 0`).
//!
//! # Never from a proof
//!
//! [`WhirBlockPlan::derive`] takes the statement's fields through the host
//! verifier's own checks ([`crate::block_whir::block_frame`]); every shape comes
//! from the AIR at the stated height, every count a leaf hints from that shape
//! ([`hint_table_wires_shaped`]), every derived root from the program; the leaf
//! partition and its carrier are the plan's. The proof is read only to fill a
//! leaf's arena — the witness.

use multilinear::stacking::StackedLayout;
use multilinear::whir::Domain;
use multilinear::whir_chain::GroupFold;
use multilinear::whir_commit::Commitment;
use stark::multilinear_logup::InteractionShape;
use stark::multilinear_table::TableLayout;

use crate::block_whir::cluster::stages::Clock;
use crate::block_whir::{
    BlockFormat, BlockFrame, BlockStatement, BlockWhirProof, block_frame, block_statement_bytes,
    first_page_index, group_stacks, prepared_tables,
};
use crate::tables::types::{FE, FEE, GoldilocksExtension, GoldilocksField};

use super::block_node::{BlockLayout, BlockNodeInputs};
use super::builder::{Cell, Ext, LfmBuilder};
use super::compiler::{LfmProgram, compile};
use super::per_table_aggregator::DerivedChild;
use super::registry::LfmArtifacts;
use super::whir_chain::{ChainShape, ChipRows, LeafQuery};
use super::whir_epoch::{
    BITWISE_NAME, DECODE_NAME, GroupChainWires, KECCAK_RC_NAME, PreprocessedPlan,
    PreprocessedRoute, REGISTER_NAME, TableWires, emit_absorb_roots, emit_expected,
    emit_group_walk_chains, emit_table_walk, group_columns, hint_group_chains_shaped,
    hint_table_wires_shaped, push_table_words, table_words,
};
use super::whir_stacked::{
    OodWires, StackedChainWires, stacked_verify_cost, stacked_verify_cost_ood,
};
use super::whir_table::{TableProofWires, TableShape, table_verify_cost};
use super::whir_transcript::{SpongeEntry, WhirTranscript};
use super::word::{LfmWord, base_word};

/// The leaf-load cap, in socket (`Hash16`) rows: one
/// 2^18 table, all of it — seven full groups a leaf, 13 leaves at the median
/// (I-WHIR-P1 §S6b). The recursion's time is the card's: the leaves prove one
/// at a time, each ≈ 0.28 s plus ≈ 0.0122 s a million padded cells outside the
/// socket (RYZEN 062), so fewer, fuller leaves win over four groups a leaf
/// (S6), which padded `Select`, base ALU and words to 2^20 for half of them.
pub const LEAF_P1_CAP: usize = 1 << 18;

/// The padded heights a Poseidon1 leaf keeps every chip under: the
/// [`LEAF_P1_CAP`] socket rows, 2^20 rows of `Select`, base ALU, lanes and
/// hinted words, 2^21 of extension ALU (seven full groups' heights,
/// I-WHIR-P1 §S6b), and the small chips at heights no leaf of the median
/// reaches. The constants' bound is loose by construction — a leaf's distinct
/// constants (≈ 1.1 k at six groups) are far fewer than its parts' sum
/// (≈ 3.6 k), which is what the partition can add up — so its height sits
/// where that sum does not bind before the socket. The publishes are the leaf
/// layout's, the same in every leaf and no group's, so nothing the partition
/// places moves them: unbounded. No accelerator: a WHIR leaf has none. The
/// partition admits no leaf past any of them ([`leaf_partition_rows`]), so no
/// chip doubles silently.
pub const P1_LEAF_HEIGHTS: ChipRows = ChipRows {
    hash: LEAF_P1_CAP,
    select: 1 << 20,
    balu: 1 << 20,
    xalu: 1 << 21,
    lanes: 1 << 20,
    hint: 1 << 20,
    bitdec: 1 << 15,
    consts: 1 << 13,
    public: usize::MAX,
    accel: 0,
};

/// The socket rows of a doubled leaf ([`LeafScale::DoubleFrom`]): twice
/// [`LEAF_P1_CAP`].
pub const LEAF_P1_CAP_2X: usize = 2 * LEAF_P1_CAP;

/// [`P1_LEAF_HEIGHTS`] with every bounded chip twice as tall: the heights a
/// block's leaves are held under when [`LeafScale::DoubleFrom`] doubles them.
/// The same rule packs about twice the groups a leaf, so about half the leaves
/// and half the children for the nodes to verify: 18 leaves → 9 on a large
/// block at blowup 2, and one node level fewer. A leaf's card time follows its
/// padded heights, so the leaves' own work stays about the same.
pub const P1_LEAF_HEIGHTS_2X: ChipRows = ChipRows {
    hash: LEAF_P1_CAP_2X,
    select: 1 << 21,
    balu: 1 << 21,
    xalu: 1 << 22,
    lanes: 1 << 21,
    hint: 1 << 21,
    bitdec: 1 << 16,
    consts: 1 << 14,
    public: usize::MAX,
    accel: 0,
};

// The conjectured LFM bits stay at 128 or above only while a Poseidon1 leaf's
// socket and bit-dec tables stay at 2^19 rows or fewer (REV-P1W-JUDGE V3: the
// calculator reads 128.005 for the socket and 128.51 for bit-dec at 2^20), at
// either leaf scale. A wider chip re-runs the calculator before this bound
// moves.
const _: () = assert!(
    P1_LEAF_HEIGHTS.hash <= 1 << 19
        && P1_LEAF_HEIGHTS.bitdec <= 1 << 19
        && P1_LEAF_HEIGHTS_2X.hash <= 1 << 19
        && P1_LEAF_HEIGHTS_2X.bitdec <= 1 << 19
);

// The doubled heights are the single ones doubled, chip by chip: neither set
// moves without the other.
const _: () = {
    let (one, two) = (P1_LEAF_HEIGHTS, P1_LEAF_HEIGHTS_2X);
    assert!(
        two.hash == 2 * one.hash
            && two.select == 2 * one.select
            && two.balu == 2 * one.balu
            && two.xalu == 2 * one.xalu
            && two.lanes == 2 * one.lanes
            && two.hint == 2 * one.hint
            && two.bitdec == 2 * one.bitdec
            && two.consts == 2 * one.consts
            && two.public == one.public
            && two.accel == one.accel
    );
};

/// How big a block's leaves are ([`BlockFormat::leaf_scale`]): a format
/// constant the prover and the verifier each hold, never read from a proof.
/// Both derive the partition from the statement under it
/// ([`WhirBlockPlan::derive`]), so the leaf count, every tree program and the
/// top are the verifier's own whichever scale applies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeafScale {
    /// Every leaf under [`P1_LEAF_HEIGHTS`]: the format before the doubling,
    /// and its rollback (`off`).
    Fixed,
    /// The leaves under [`P1_LEAF_HEIGHTS`]; if that takes `T` leaves or more,
    /// partitioned again under [`P1_LEAF_HEIGHTS_2X`]. Below `T` the partition,
    /// the tree and the proof are [`Self::Fixed`]'s, byte for byte. Doubling
    /// saves node children, which a small tree has few of, while its leaves
    /// pad more and its first leaf starts later (measured on one RTX 5090 with
    /// the leaves forced to double: −2.57 s of recursion on a large block's 18
    /// leaves, +0.33 s on a median block's 9).
    DoubleFrom(usize),
    /// Every leaf under [`P1_LEAF_HEIGHTS_2X`], whatever the leaf count, and,
    /// when that takes at most [`ONE_TOP_MAX_LEAVES`] leaves, one top over all
    /// of them: no node level between the leaves and the top. Past that count
    /// the tree is [`Self::DoubleFrom`]'s, nodes of the plan's fan-in. A top
    /// over three doubled leaves stays within 2^19 socket rows, the LFM proofs'
    /// bits bound, and is refused past it ([`ONE_TOP_SOCKET_ROWS`]). The
    /// default ([`Self::DEFAULT`], `one-top`).
    DoubledOneTop,
}

/// The most leaves [`LeafScale::DoubledOneTop`] puts under one top. With the
/// recursion proofs' commitment-time answers, a top over four doubled leaves
/// takes its LANES chip past 2^19 rows (99.2 % of 2^19 without them), a padded
/// height of 2^20; a top over three sits near 76 % of 2^19.
pub const ONE_TOP_MAX_LEAVES: usize = 3;

/// The socket rows a node with more children than the plan's fan-in may take:
/// the LFM proofs' bits bound (socket at most 2^19 rows). Past it the node is
/// refused, not proved.
pub const ONE_TOP_SOCKET_ROWS: usize = 1 << 19;

/// The doubling threshold the default ran at before [`LeafScale::DoubledOneTop`]
/// (the fewest leaves at the single heights from which a block's leaves
/// double): `LAMBDA_VM_WHIR_LEAF_DOUBLE_FROM=10` or `--leaf-double-from 10`
/// rolls back to it.
pub const LEAF_DOUBLE_FROM_DEFAULT: usize = 10;

impl LeafScale {
    /// ★ The default: every leaf doubled, and one top over at most
    /// [`ONE_TOP_MAX_LEAVES`] of them ([`Self::DoubledOneTop`]). Measured on one
    /// RTX 5090 against [`Self::DoubleFrom`]`(`[`LEAF_DOUBLE_FROM_DEFAULT`]`)`,
    /// three runs an arm: the median block's recursion −0.78 s and whole block
    /// −0.71 s (6 single leaves → 3 doubled under one top, its level of nodes
    /// gone); the large block, already doubled to more than four leaves, keeps
    /// its partition, tree and proof byte for byte.
    pub const DEFAULT: Self = Self::DoubledOneTop;
}

impl std::fmt::Display for LeafScale {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Fixed => f.write_str("fixed"),
            Self::DoubleFrom(t) => write!(f, "doubled from {t} leaves"),
            Self::DoubledOneTop => write!(
                f,
                "doubled, one top over at most {ONE_TOP_MAX_LEAVES} leaves"
            ),
        }
    }
}

/// [`leaf_scale_from_env`]'s knob: unset is [`LeafScale::DEFAULT`], `off` is
/// [`LeafScale::Fixed`], a count `T` is [`LeafScale::DoubleFrom`]`(T)`,
/// `one-top` is [`LeafScale::DoubledOneTop`].
pub const LEAF_DOUBLE_FROM_ENV: &str = "LAMBDA_VM_WHIR_LEAF_DOUBLE_FROM";

/// A value of [`LEAF_DOUBLE_FROM_ENV`] (or the CLI's `--leaf-double-from`):
/// unset or empty is [`LeafScale::DEFAULT`]; `off` is [`LeafScale::Fixed`]; a
/// positive count `T` is [`LeafScale::DoubleFrom`]`(T)`; `one-top` is
/// [`LeafScale::DoubledOneTop`]; anything else is an error.
pub fn leaf_scale_setting(value: Option<&str>) -> Result<LeafScale, String> {
    match value.map(str::trim) {
        None | Some("") => Ok(LeafScale::DEFAULT),
        Some("off") => Ok(LeafScale::Fixed),
        Some("one-top") => Ok(LeafScale::DoubledOneTop),
        Some(v) => v
            .parse::<usize>()
            .ok()
            .filter(|&t| t >= 1)
            .map(LeafScale::DoubleFrom)
            .ok_or_else(|| {
                format!(
                    "{LEAF_DOUBLE_FROM_ENV} must be `off`, `one-top` or a leaf count, got `{v}`"
                )
            }),
    }
}

/// The environment's leaf scale ([`LEAF_DOUBLE_FROM_ENV`]). A format knob:
/// the block's verifier must be given the same one.
pub fn leaf_scale_from_env() -> Result<LeafScale, String> {
    leaf_scale_setting(std::env::var(LEAF_DOUBLE_FROM_ENV).ok().as_deref())
}

/// [`leaf_scale_from_env`], read once per process: what
/// [`BlockFormat::production`] holds. A value it cannot take is refused here,
/// as `LFM_WHIR_SHARE_INVERSE`'s is ([`share_inverse`]); the harness reads the
/// knob first ([`super::whir_block_tree::WhirTreeConfig::from_env`]) and
/// returns that refusal as an error.
pub(crate) fn process_leaf_scale() -> LeafScale {
    static SCALE: std::sync::OnceLock<LeafScale> = std::sync::OnceLock::new();
    *SCALE.get_or_init(|| leaf_scale_from_env().unwrap_or_else(|e| panic!("{e}")))
}

/// [`leaf_query_from_env`]'s knob: unset or `lean` is [`LeafQuery::Lean`] (the
/// default), `v1` is [`LeafQuery::V1`].
pub const LEAF_QUERY_ENV: &str = "LAMBDA_VM_WHIR_LEAF_QUERY";

/// A value of [`LEAF_QUERY_ENV`]: unset or empty is the default
/// ([`LeafQuery::Lean`]); `lean` is [`LeafQuery::Lean`], `v1` is
/// [`LeafQuery::V1`]; anything else is an error.
pub fn leaf_query_setting(value: Option<&str>) -> Result<LeafQuery, String> {
    match value.map(str::trim) {
        None | Some("") => Ok(LeafQuery::default()),
        Some("v1") => Ok(LeafQuery::V1),
        Some("lean") => Ok(LeafQuery::Lean),
        Some(v) => Err(format!(
            "{LEAF_QUERY_ENV} must be `v1` or `lean`, got `{v}`"
        )),
    }
}

/// The environment's leaf query check ([`LEAF_QUERY_ENV`]). A format knob: the
/// block's verifier must be given the same one.
pub fn leaf_query_from_env() -> Result<LeafQuery, String> {
    leaf_query_setting(std::env::var(LEAF_QUERY_ENV).ok().as_deref())
}

/// [`leaf_query_from_env`], read once per process: what
/// [`BlockFormat::production`] holds, refused as [`process_leaf_scale`] refuses.
pub(crate) fn process_leaf_query() -> LeafQuery {
    static QUERY: std::sync::OnceLock<LeafQuery> = std::sync::OnceLock::new();
    *QUERY.get_or_init(|| leaf_query_from_env().unwrap_or_else(|e| panic!("{e}")))
}

/// The leaf that subtracts the COMMIT-bus target.
pub const CARRIER: usize = 0;

/// `LFM_WHIR_SHARE_INVERSE`: unset or `1` emits a leaf's bus share as
/// `p · (1/q)` ([`emit_share`]); `0` keeps the former `ediv(p, q)` leaf programs
/// (and their tree ids). Read once per process. Both sides derive the leaf
/// programs, so the verifier's setting is part of the tree identity it derives.
pub fn share_inverse() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(
        || match std::env::var("LFM_WHIR_SHARE_INVERSE").as_deref() {
            Err(_) | Ok("1") => true,
            Ok("0") => false,
            Ok(v) => panic!("LFM_WHIR_SHARE_INVERSE must be 0 or 1, got `{v}`"),
        },
    )
}

/// One table's share `p/q` of the block's bus sum. XALU division constrains
/// `q · out = p`, so `ediv(p, q)` has no satisfying assignment when `q = 0`
/// and `p ≠ 0`, but leaves `out` free when `p = q = 0`. With `inverse`, the
/// share is `p · ediv(1, q)`: `q · inv = 1` has no assignment for any `q = 0`,
/// whatever `p` is — the host's `contribution() = None` refusal.
pub fn emit_share(b: &mut LfmBuilder, p: Ext, q: Ext, inverse: bool) -> Ext {
    if inverse {
        let one = b.ext_const(&FEE::one());
        let inv = b.ediv(one, q);
        b.emul(p, inv)
    } else {
        b.ediv(p, q)
    }
}

/// Children a node verifies: three, so the block's three leaves close in ONE
/// node, the top, instead of two levels.
pub const BLOCK_FAN_IN: usize = 3;

// =============================== the partition ============================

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
    #[cfg(test)]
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

/// The leaf partition of groups costing `costs` permutations, under a leaf cap
/// of `cap`: over `num_leaves` leaves when the caller fixes the count (the
/// tests', never a statement's), else over the fewest leaves from
/// `⌈Σ cost / cap⌉` at which no leaf is over the cap — one more leaf while the
/// heaviest is over it, the STARK block's rule (`block_plan::partition_for`).
/// Refuses a group over the cap, which no leaf can hold: a group is atomic for
/// a leaf (its stacked opening covers all its tables), and without the bound a
/// statement could grow one leaf, and its LFM chips, without limit.
pub fn leaf_partition(
    costs: &[usize],
    num_leaves: Option<usize>,
    cap: usize,
) -> Result<BlockPartition, String> {
    if let Some((g, &cost)) = costs.iter().enumerate().find(|&(_, &c)| c > cap) {
        return Err(format!(
            "group {g} costs {cost} permutations — a leaf takes at most {cap}"
        ));
    }
    if let Some(k) = num_leaves {
        return Ok(partition_groups(costs, k.max(1)));
    }
    let mut k = costs.iter().sum::<usize>().div_ceil(cap).max(1);
    loop {
        let partition = partition_groups(costs, k);
        let heaviest = partition
            .leaves()
            .iter()
            .map(|leaf| leaf.iter().map(|&g| costs[g]).sum::<usize>())
            .max()
            .unwrap_or(0);
        // Every group is under the cap, so one group a leaf always fits.
        if heaviest <= cap || k >= costs.len() {
            return Ok(partition);
        }
        k += 1;
    }
}

/// ★ The Poseidon1 leaf partition: no leaf past any chip's padded height
/// (`heights`, each less the per-leaf `front`), over the fewest leaves that
/// admit one. The groups go heaviest first by their binding share (the largest
/// of their chips' rows over each chip's room). At each leaf count from the
/// rows' lower bound up, two placements: the balancing one (each group onto
/// the admitting leaf with the least binding share so far, ties the lower
/// leaf), then first fit (each onto the lowest admitting leaf), which packs
/// the heavy groups together where balancing would spread them over one leaf
/// more than the rows need; neither admitting every group, one leaf more.
/// Refuses a group that no leaf can hold, and a front past a height. Pure:
/// every emitter derives the same partition from the same rows.
pub fn leaf_partition_rows(
    loads: &[ChipRows],
    front: ChipRows,
    heights: ChipRows,
) -> Result<BlockPartition, String> {
    const N: usize = ChipRows::NAMES.len();
    let (h, f) = (heights.to_array(), front.to_array());
    if (0..N).any(|c| f[c] > h[c]) {
        return Err(format!(
            "the leaf front {front:?} is past a chip of {heights:?}"
        ));
    }
    let room: [usize; N] = core::array::from_fn(|c| h[c] - f[c]);
    let rows: Vec<[usize; N]> = loads.iter().map(|l| l.to_array()).collect();
    for (g, load) in rows.iter().enumerate() {
        for c in 0..N {
            if load[c] > room[c] {
                return Err(format!(
                    "group {g} spends {} {} rows — a leaf takes at most {}",
                    load[c],
                    ChipRows::NAMES[c],
                    room[c]
                ));
            }
        }
    }
    // A share in 2^-32 units of each chip's room; the binding one is the max.
    // A chip with no room has no rows to share (refused above).
    let share = |r: &[usize; N]| -> u64 {
        (0..N)
            .filter(|&c| room[c] > 0)
            .map(|c| ((r[c] as u128) << 32).div_ceil(room[c] as u128) as u64)
            .max()
            .unwrap_or(0)
    };
    let weights: Vec<u64> = rows.iter().map(share).collect();
    let mut order: Vec<usize> = (0..loads.len()).collect();
    order.sort_by_key(|&g| (std::cmp::Reverse(weights[g]), g));
    let place = |k: usize, first_fit: bool| -> Option<Vec<Vec<usize>>> {
        let mut leaves: Vec<Vec<usize>> = vec![Vec::new(); k];
        let mut sums = vec![[0usize; N]; k];
        for &g in &order {
            let add = &rows[g];
            let fits = |s: &[usize; N]| (0..N).all(|c| s[c] + add[c] <= room[c]);
            let mut open = (0..k).filter(|&l| fits(&sums[l]));
            let leaf = if first_fit {
                open.next()?
            } else {
                open.min_by_key(|&l| (share(&sums[l]), l))?
            };
            leaves[leaf].push(g);
            for c in 0..N {
                sums[leaf][c] += add[c];
            }
        }
        Some(leaves)
    };
    let mut k = (0..N)
        .filter(|&c| room[c] > 0)
        .map(|c| rows.iter().map(|r| r[c]).sum::<usize>().div_ceil(room[c]))
        .max()
        .unwrap_or(1)
        .max(1);
    while k <= loads.len().max(1) {
        if let Some(mut leaves) = place(k, false).or_else(|| place(k, true)) {
            // A leaf left empty (more leaves than the placement needed) is
            // dropped.
            leaves.retain(|l| !l.is_empty());
            return BlockPartition::new(leaves, loads.len());
        }
        k += 1;
    }
    Err("no partition admits every group".to_string())
}

/// What a plan's leaf partition held its leaves under: the leaf count at the
/// single heights, and the heights every leaf of the partition is under — the
/// doubled ones when the format's [`LeafScale`] doubled them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LeafBound {
    pub single_leaves: usize,
    pub heights: ChipRows,
    pub doubled: bool,
}

/// ★ The leaf partition under `scale`: [`leaf_partition_rows`] at `heights`,
/// and when [`LeafScale::DoubleFrom`]`(t)` and that takes `t` leaves or more,
/// or under [`LeafScale::DoubledOneTop`], [`leaf_partition_rows`] again at
/// `doubled`. Pure, so the prover and the
/// verifier derive one partition from one statement; below `t` it is the one
/// at `heights`, unchanged. Refuses what [`leaf_partition_rows`] refuses at
/// `heights`, so every group a doubled leaf holds fits a single one too, and
/// a `doubled` lower than `heights` in any chip.
pub fn scaled_leaf_partition(
    loads: &[ChipRows],
    front: ChipRows,
    scale: LeafScale,
    heights: ChipRows,
    doubled: ChipRows,
) -> Result<(BlockPartition, LeafBound), String> {
    if !heights.under(doubled) {
        return Err(format!(
            "the doubled heights {doubled:?} are below {heights:?}"
        ));
    }
    let single = leaf_partition_rows(loads, front, heights)?;
    let single_leaves = single.num_leaves();
    let double = match scale {
        LeafScale::Fixed => false,
        LeafScale::DoubleFrom(t) => single_leaves >= t,
        LeafScale::DoubledOneTop => true,
    };
    Ok(if double {
        (
            leaf_partition_rows(loads, front, doubled)?,
            LeafBound {
                single_leaves,
                heights: doubled,
                doubled: true,
            },
        )
    } else {
        (
            single,
            LeafBound {
                single_leaves,
                heights,
                doubled: false,
            },
        )
    })
}

/// The workers [`chip_loads_by_emission`] emits on at most.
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

/// Every program of a block's tree, derived from the trusted ELF, the options,
/// the format and the statement. See the module docs.
pub struct WhirBlockPlan {
    frame: BlockFrame,
    /// The statement's `append_bytes` calls: the base's sponge (ZisK's)
    /// binds each call's length, so the leaves replay them call by call.
    statement_calls: Vec<Vec<u8>>,
    /// The tree's wrap hash, the block proof family's (`hash_pin::BlockFamily`):
    /// the leaves replay the base's transcript in it and the nodes their
    /// children's LFM proofs. [`super::edsl::WrapHash::Blake3`] for a plan
    /// over the 7-round BLAKE3 base ([`Self::derive_blake3`]).
    wrap_hash: super::edsl::WrapHash,
    /// Whether the programs' BLAKE3 compressions are the lean tables' rows
    /// ([`LfmBuilder::with_b3_lean`]): on for a BLAKE3 plan, whose programs
    /// only the block prover proves; meaningless under any other hash.
    b3_lean: bool,
    pub(crate) greedy_lean_tail: bool,
    /// The cap check its programs' BLAKE3 openings take, when the deriver
    /// named it; `None` takes the process's knob.
    cap_mux: Option<super::merkle_cap::CapMux>,
    public_output: Vec<u8>,
    /// The statement's groups: AIR indices in each group's order.
    groups: Vec<Vec<usize>>,
    /// The prepared tables, in the proof's table order (the order their roots
    /// are absorbed and their openings carried).
    prepared: Vec<PlannedPrepared>,
    /// Each group's in-guest cost, in permutations.
    costs: Vec<usize>,
    /// Each group's cost by part: its tables' argue, its opening (with the
    /// commit-time point), its prepared stack's opening. They sum to `costs`.
    cost_parts: Vec<[usize; 3]>,
    /// Each group's rows in every bounded chip, and the per-leaf front's
    /// ([`leaf_partition_rows`]).
    loads: Vec<ChipRows>,
    front: ChipRows,
    partition: BlockPartition,
    /// Each group's label in its commit-time transcript
    /// (`multilinear_block::group_label`) under a range map: its leaf and its
    /// index among that leaf's groups ([`Self::with_cluster_leaf_map`]).
    /// `None`: each group's label is its index, as for a block of one prover,
    /// whatever the partition its leaves are cut by.
    commit_labels: Option<Vec<usize>>,
    /// What the partition held its leaves under (`None` under a fixed leaf
    /// count, which bounds no chip).
    leaf_bound: Option<LeafBound>,
    /// How the leaves check each chain's queries: the format's.
    leaf_query: LeafQuery,
    /// The block's memory format, the verifier's: which family a page table's
    /// preprocessed columns are (PAGE's, or PAGE_W's under the word format).
    memory: crate::tables::fused_memory::MemoryFormat,
    /// Whether a leaf's bus share is `p · (1/q)` ([`emit_share`]): the
    /// process's knob for a prover ([`share_inverse`]), always on for the
    /// pinned verifier.
    share_inverse: bool,
    /// One top over every leaf when they are at most [`ONE_TOP_MAX_LEAVES`]
    /// ([`LeafScale::DoubledOneTop`]).
    one_top: bool,
    /// Children a node verifies.
    fan_in: usize,
    /// A digest of the statement run: the block's identity, published by every
    /// leaf and node.
    id: [u8; 32],
    /// Local lookups ([`BlockFormat::local_lookups`]), the deriver's own: the
    /// format's local buses and every table's digest, or `None` for a format
    /// without them. The leaf's format is the deriver's, never the proof's.
    local: Option<PlanLocal>,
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

/// The local balance's share form: `p · (1/q)` always, whatever the leaves'
/// share knob `knob` says — but under a test's mutant, which follows it.
#[cfg_attr(not(test), allow(unused_variables))]
fn local_share_inverse(knob: bool) -> bool {
    #[cfg(test)]
    if local_faults::get() == local_faults::Fault::LocalShareKnob {
        return knob;
    }
    true
}

/// A plan's local lookups: the format's local buses
/// (`tables::local_bytes::LOCAL_BUSES`) and every table's digest
/// (`stark::multilinear_block::table_digest`), in the proof's table order —
/// computed by the deriver from its own AIRs at the stated heights
/// (`block_whir::local_digests`, the host verifier's function), never read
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

/// Every program of a block's tree with its artifacts and derived shape, level
/// by level (the leaves first, the top last): what a prover proves and a
/// verifier derives, built from the plan alone.
pub struct TreePrograms {
    pub levels: Vec<Vec<TreeProgram>>,
}

pub struct TreeProgram {
    pub program: LfmProgram,
    pub artifacts: LfmArtifacts,
    pub derived: DerivedChild,
}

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
    /// Derive the plan over `num_leaves` leaves (when `None`, the fewest that
    /// keep every chip of every leaf under [`P1_LEAF_HEIGHTS`], or under
    /// [`P1_LEAF_HEIGHTS_2X`] where `format`'s [`LeafScale`] doubles them:
    /// [`scaled_leaf_partition`]), or refuse a statement the host verifier
    /// refuses or whose group no leaf holds.
    pub fn derive(
        elf_bytes: &[u8],
        proof_options: &crate::ProofOptions,
        format: &BlockFormat,
        statement: BlockStatement<'_>,
        num_leaves: Option<usize>,
    ) -> Result<Self, String> {
        Self::derive_with(
            elf_bytes,
            proof_options,
            format,
            statement,
            num_leaves,
            BLOCK_FAN_IN,
            None,
        )
    }

    /// [`Self::derive`] with the nodes' fan-in named, and optionally the
    /// prepared tables' roots in `prepared_tables` order — a PROVER's own,
    /// computed by the same function from the same program, so it need not
    /// commit them twice. A verifier passes `None` and derives them itself;
    /// wrong roots give other leaf programs, and another top.
    pub fn derive_with(
        elf_bytes: &[u8],
        proof_options: &crate::ProofOptions,
        format: &BlockFormat,
        statement: BlockStatement<'_>,
        num_leaves: Option<usize>,
        fan_in: usize,
        prepared_roots: Option<&[(usize, Vec<Commitment>)]>,
    ) -> Result<Self, String> {
        Self::derive_capped(
            elf_bytes,
            proof_options,
            format,
            statement,
            num_leaves,
            fan_in,
            prepared_roots,
            LEAF_P1_CAP,
        )
    }

    /// [`Self::derive_with`] under a leaf cap of `leaf_cap` socket rows (the
    /// partition's `hash` height; twice that, at most [`LEAF_P1_CAP_2X`], for
    /// doubled leaves); everything but the tests' refusals and censuses runs
    /// at [`LEAF_P1_CAP`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn derive_capped(
        elf_bytes: &[u8],
        proof_options: &crate::ProofOptions,
        format: &BlockFormat,
        statement: BlockStatement<'_>,
        num_leaves: Option<usize>,
        fan_in: usize,
        prepared_roots: Option<&[(usize, Vec<Commitment>)]>,
        leaf_cap: usize,
    ) -> Result<Self, String> {
        Self::derive_full(
            elf_bytes,
            proof_options,
            format,
            statement,
            num_leaves,
            fan_in,
            prepared_roots,
            leaf_cap,
            true,
            share_inverse(),
            None,
        )
    }

    /// [`Self::derive_capped`] with the leaves' share form named
    /// (`share_inverse`, [`emit_share`]) rather than the process's knob: the
    /// pinned verifier's derivation. `measure`: whether each group's chip rows
    /// are measured by emission under a fixed leaf count too
    /// ([`Self::derive_under`]).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn derive_full(
        elf_bytes: &[u8],
        proof_options: &crate::ProofOptions,
        format: &BlockFormat,
        statement: BlockStatement<'_>,
        num_leaves: Option<usize>,
        fan_in: usize,
        prepared_roots: Option<&[(usize, Vec<Commitment>)]>,
        leaf_cap: usize,
        measure: bool,
        share_inverse: bool,
        cap_mux: Option<super::merkle_cap::CapMux>,
    ) -> Result<Self, String> {
        if fan_in < 2 {
            return Err(format!("a fan-in of {fan_in} closes no tree"));
        }
        // The machine replays the base's transcript, ZisK's sponge: the block
        // family's hash, which the base proof was made under too
        // (`with_block_hash!` admits no other base and reads no knob).
        let base = &format.zf.base;
        crate::block_whir::checked_base(base).map_err(|e| format!("{e:?}"))?;
        // A base-only process plans no recursion, over any base
        // (`crate::base_only`).
        crate::base_only::refuse_recursion()?;
        let wrap_hash = <crate::hash_pin::BlockFamily as crate::hash_pin::ProofFamily>::WRAP;
        Self::derive_under(
            elf_bytes,
            proof_options,
            format,
            statement,
            num_leaves,
            fan_in,
            prepared_roots.into(),
            leaf_cap,
            measure,
            share_inverse,
            wrap_hash,
            cap_mux,
        )
    }

    /// ★ The plan over a block whose base is the 7-round BLAKE3 base
    /// (`BaseFormat::B3_WHIR`, `Blake3Whir`): its programs replay the base's
    /// `Blake3Std` transcript, hash its leaves and binary paths with
    /// `Blake3Std` (the joint leaf from its prefix's midstate), carry every
    /// root as two words, and take the lean tables' compressions. The
    /// prepared roots are committed under `Blake3Whir` on the host, or are
    /// the prover's own (`prepared_roots`, as [`Self::derive_with`]).
    ///
    /// Programs only: what proves or verifies them, and whether a process may,
    /// is the caller's (a base-only process still refuses recursion at its
    /// own entry points). `num_leaves` is required: the leaf heights the
    /// partition otherwise bounds are Poseidon1's. For the same reason no
    /// group is refused for its cost: [`LEAF_P1_CAP`] bounds a Poseidon1
    /// leaf's socket rows, and a BLAKE3 leaf's compressions are the lean
    /// tables' rows, which the block prover cuts into chunks of its own.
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
            share_inverse(),
            None,
        )
    }

    /// [`Self::derive_blake3`] with the leaves' share form named
    /// (`share_inverse`, [`emit_share`]) rather than the process's knob: the
    /// pinned levels verifier's derivation. `measure` as
    /// [`Self::derive_full`]'s.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn derive_blake3_with_share(
        elf_bytes: &[u8],
        proof_options: &crate::ProofOptions,
        format: &BlockFormat,
        statement: BlockStatement<'_>,
        num_leaves: usize,
        prepared_roots: Option<&[(usize, Vec<Commitment>)]>,
        measure: bool,
        share_inverse: bool,
        cap_mux: Option<super::merkle_cap::CapMux>,
    ) -> Result<Self, String> {
        Self::derive_blake3_with_share_from(
            elf_bytes,
            proof_options,
            format,
            statement,
            num_leaves,
            prepared_roots.into(),
            measure,
            share_inverse,
            cap_mux,
        )
    }

    /// [`Self::derive_blake3_with_share`], its prepared roots from
    /// `prepared_roots` ([`PreparedRootsFrom`]).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn derive_blake3_with_share_from(
        elf_bytes: &[u8],
        proof_options: &crate::ProofOptions,
        format: &BlockFormat,
        statement: BlockStatement<'_>,
        num_leaves: usize,
        prepared_roots: PreparedRootsFrom<'_>,
        measure: bool,
        share_inverse: bool,
        cap_mux: Option<super::merkle_cap::CapMux>,
    ) -> Result<Self, String> {
        if format.zf.base != stark::proof::options::BaseFormat::B3_WHIR {
            return Err(format!(
                "a BLAKE3 plan is over the 7-round BLAKE3 base, not {:?}",
                format.zf.base
            ));
        }
        Self::derive_under(
            elf_bytes,
            proof_options,
            format,
            statement,
            Some(num_leaves),
            BLOCK_FAN_IN,
            prepared_roots,
            usize::MAX,
            measure,
            share_inverse,
            super::edsl::WrapHash::Blake3,
            cap_mux,
        )
    }

    /// The derivation's body once the base and the wrap hash are settled.
    /// Its split by part is left for [`take_plan_split`] on this thread. Each
    /// group's chip rows are measured by emission ([`chip_loads_by_emission`])
    /// when the leaf count is free (the partition reads them) or `measure`
    /// asks; under a fixed count without it they are not, and
    /// [`Self::chip_loads`] is empty: nothing else reads them, and the
    /// programs are emitted the same either way.
    #[allow(clippy::too_many_arguments)]
    fn derive_under(
        elf_bytes: &[u8],
        proof_options: &crate::ProofOptions,
        format: &BlockFormat,
        statement: BlockStatement<'_>,
        num_leaves: Option<usize>,
        fan_in: usize,
        prepared_roots: PreparedRootsFrom<'_>,
        leaf_cap: usize,
        measure: bool,
        share_inverse: bool,
        wrap_hash: super::edsl::WrapHash,
        cap_mux: Option<super::merkle_cap::CapMux>,
    ) -> Result<Self, String> {
        let base = &format.zf.base;
        // The derivation's seconds by part, for the levels' stamps
        // ([`take_plan_split`]).
        let mut split = [0.0f64; 6];
        let mut t = std::time::Instant::now();
        let mut lap = |part: usize| {
            split[part] = t.elapsed().as_secs_f64();
            t = std::time::Instant::now();
        };
        if *base == stark::proof::options::BaseFormat::B3_WHIR
            && matches!(format.b3_rounds, crate::block_whir::B3Rounds::Whir { .. })
        {
            for (table, &num_vars) in statement.table_num_vars.iter().enumerate() {
                check_round_form_height(format_args!("table {table}"), usize::from(num_vars))?;
            }
        }
        let frame = block_frame(statement, elf_bytes, proof_options, format)
            .map_err(|e| format!("statement: {e:?}"))?;
        lap(0);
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
            Some(plan_local(&frame, statement.groups, base)?)
        } else {
            None
        };
        lap(1);
        let elf_digest = crate::statement::elf_digest(elf_bytes);
        let tag = crate::block_whir::block_format_tag(format);
        let statement_bytes =
            block_statement_bytes(statement, &tag, &elf_digest, &frame.config, format.memory);
        let statement_calls = crate::block_whir::block_statement_calls(
            statement,
            &tag,
            elf_bytes,
            &frame.config,
            format.memory,
        )?;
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
        let columns = prepared_tables(&frame.airs, &frame.page_configs, format)
            .map_err(|e| format!("prepared tables: {e:?}"))?;
        let config = &frame.config;
        let stacks = group_stacks(columns, statement.groups)
            .map_err(|e| format!("prepared stacks: {e:?}"))?;
        // Roots that come later are asked for only now, after the frame, the
        // local plan and the stacks' layout.
        let later;
        let prepared_roots = match prepared_roots {
            PreparedRootsFrom::Commit => None,
            PreparedRootsFrom::Given(roots) => Some(roots),
            PreparedRootsFrom::Later(take) => {
                later = take()?;
                Some(later.as_slice())
            }
        };
        if let Some(roots) = prepared_roots
            && roots
                .iter()
                .map(|(g, _)| *g)
                .ne(stacks.iter().map(|s| s.group))
        {
            return Err("the supplied prepared roots are for other groups".to_string());
        }
        let mut prepared = Vec::with_capacity(stacks.len());
        for (index, stack) in stacks.into_iter().enumerate() {
            let group = stack.group;
            let start = groups[..group].iter().map(Vec::len).sum::<usize>();
            let tables: Vec<(usize, usize, usize)> = stack
                .tables
                .iter()
                .map(|&(position, air, n)| (position - start, air, n))
                .collect();
            let vars: Vec<usize> = stack.shapes().iter().map(|&(_, v)| v).collect();
            let layout =
                stark::multilinear_table::global_layout(&stack.shapes(), config.format.stack)
                    .map_err(|e| format!("prepared group {group}: {e:?}"))?;
            if round_form {
                check_round_form_height(
                    format_args!("prepared group {group}'s stack"),
                    layout.n_stack(),
                )?;
            }
            let domain = Domain::<GoldilocksField>::new(layout.n_stack() + config.log_blowup)
                .map_err(|e| format!("prepared group {group}: {e:?}"))?;
            let roots = match prepared_roots {
                Some(roots) => roots[index].1.clone(),
                None => commit_prepared(stack, config, base)
                    .map_err(|e| format!("prepared group {group}: {e:?}"))?,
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
        lap(2);

        // Each group's cost in socket rows: its tables' legs, its opening, its
        // prepared ones.
        let refs = frame.airs.air_refs();
        let mut costs = Vec::with_capacity(groups.len());
        let mut cost_parts = Vec::with_capacity(groups.len());
        // Each local group's class split, memoised by its definition.
        let mut class_memo: Vec<(ClassKey, std::sync::Arc<GroupClasses>)> = Vec::new();
        let mut group_classes: Vec<Option<std::sync::Arc<GroupClasses>>> =
            Vec::with_capacity(groups.len());
        for (g, list) in groups.iter().enumerate() {
            let owned = Shapes::build(&refs, &frame.shapes, list)?;
            let shapes = owned.table_shapes();
            let entry = SpongeEntry::fresh_for(wrap_hash);
            // A group argues local lookups when any of its tables has an
            // interaction on a local bus: the host's `group_is_local`, read
            // off the AIRs (a statement's interactions are its AIR's).
            let local_group = match &local {
                Some(local)
                    if list.iter().any(|&t| {
                        refs[t]
                            .bus_interactions()
                            .iter()
                            .any(|i| local.buses.contains(&i.bus_id))
                    }) =>
                {
                    Some(local)
                }
                _ => None,
            };
            let classes = match (local_group, batched_cap(config)?) {
                (Some(local), Some(planning)) => {
                    let start = groups[..g].iter().map(Vec::len).sum::<usize>();
                    let key = class_key(
                        list,
                        &refs,
                        &owned,
                        &local.digests[start..start + list.len()],
                    );
                    let classes = match class_memo.iter().find(|(k, _)| *k == key) {
                        Some((_, classes)) => classes.clone(),
                        None => {
                            let classes =
                                std::sync::Arc::new(owned.classes(&local.buses, planning)?);
                            class_memo.push((key, classes.clone()));
                            classes
                        }
                    };
                    Some(classes)
                }
                _ => None,
            };
            group_classes.push(classes.clone());
            let (tables, local_perms): (usize, Option<usize>) =
                match (batched_cap(config)?, local_group) {
                    (None, None) => (
                        shapes
                            .iter()
                            .map(|shape| table_verify_cost(shape, entry).perms())
                            .sum(),
                        None,
                    ),
                    (Some(planning), None) => (
                        super::whir_batch::batched_argue_cost(
                            &shapes,
                            &owned.argue_plan(planning),
                            planning.ladder(),
                            entry,
                        )
                        .perms(),
                        None,
                    ),
                    (Some(planning), Some(local)) => {
                        let classes = classes.as_ref().expect("a local group's classes");
                        let start = groups[..g].iter().map(Vec::len).sum::<usize>();
                        let layout = &frame.stack_layouts[g];
                        let own = local_transcript_perms(
                            wrap_hash,
                            multilinear::stacked_eval::round0_trees(layout.num_polys(), config)
                                .len(),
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
                    (None, Some(_)) => {
                        return Err("local lookups are argued batched alone".to_string());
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
                        wrap_hash,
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
            wrap_hash,
            b3_lean: wrap_hash == super::edsl::WrapHash::Blake3,
            greedy_lean_tail: false,
            // Named here, before the measuring probes below emit any program,
            // so a verifier that names it reads no knob on its derivation.
            cap_mux,
            public_output: statement.public_output.to_vec(),
            groups,
            prepared,
            costs,
            cost_parts,
            loads: Vec::new(),
            front: ChipRows::default(),
            partition,
            commit_labels: None,
            leaf_bound: None,
            leaf_query: format.leaf_query,
            memory: format.memory,
            share_inverse,
            one_top: format.leaf_scale == LeafScale::DoubledOneTop,
            fan_in,
            id,
            local,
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
        // Every chip's rows by group, emitted; the partition bounds them all,
        // at the format's leaf scale (a fixed leaf count, the tests', bounds
        // none, and reads them only when `measure` asks).
        if measure || num_leaves.is_none() {
            #[cfg(test)]
            PLAN_PROBES_FOR_TEST.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            (plan.loads, plan.front) = chip_loads_by_emission(&plan)?;
        }
        lap(5);
        LAST_PLAN_SPLIT.with(|c| c.set(Some(split)));
        plan.partition = match num_leaves {
            None => {
                let heights = ChipRows {
                    hash: leaf_cap,
                    ..P1_LEAF_HEIGHTS
                };
                let doubled = ChipRows {
                    hash: (2 * leaf_cap).min(LEAF_P1_CAP_2X),
                    ..P1_LEAF_HEIGHTS_2X
                };
                let (partition, bound) = scaled_leaf_partition(
                    &plan.loads,
                    plan.front,
                    format.leaf_scale,
                    heights,
                    doubled,
                )?;
                plan.leaf_bound = Some(bound);
                partition
            }
            Some(_) => leaf_partition(&plan.costs, num_leaves, leaf_cap)?,
        };
        Ok(plan)
    }

    pub fn partition(&self) -> &BlockPartition {
        &self.partition
    }

    /// What the partition held its leaves under — the leaf count at the
    /// single heights and the heights every leaf is under — or `None` under a
    /// fixed leaf count, which bounds no chip.
    pub fn leaf_bound(&self) -> Option<LeafBound> {
        self.leaf_bound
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

    /// The tree's wrap hash: the block family's.
    pub fn wrap_hash(&self) -> super::edsl::WrapHash {
        self.wrap_hash
    }

    /// A leaf's builder: the tree's wrap hash (and under BLAKE3 the plan's
    /// compression rows).
    fn leaf_builder(&self) -> LfmBuilder {
        let b = LfmBuilder::new()
            .with_wrap_hash(self.wrap_hash)
            .with_b3_lean(self.b3_lean);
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

    /// Test only: this plan with its leaves' share form `inverse`
    /// ([`emit_share`]) instead of the process's knob.
    #[cfg(test)]
    pub(crate) fn with_share_inverse(mut self, inverse: bool) -> Self {
        self.share_inverse = inverse;
        self
    }

    /// Test only: this plan with its BLAKE3 compressions lowered to
    /// `LFM_BLAKE3`'s rows (`lean = false`) or the lean tables' — the same
    /// digests, so a leaf executes the same arena either way.
    #[cfg(test)]
    pub(crate) fn with_b3_lean(mut self, lean: bool) -> Self {
        self.b3_lean = lean;
        self
    }

    /// The chain shape of a stack of `n_stack` variables, at the base's tree
    /// arity and digest width.
    pub fn chain_shape(&self, n_stack: usize) -> ChainShape {
        ChainShape {
            query: self.leaf_query,
            ..ChainShape::for_hash(&self.frame.config, n_stack, self.wrap_hash)
        }
    }

    /// Group `g`'s stack: its polynomials and its variables.
    pub fn group_stack(&self, g: usize) -> (usize, usize) {
        let layout = &self.frame.stack_layouts[g];
        (layout.num_polys(), layout.n_stack())
    }

    /// Words one commitment occupies in a leaf's arena and publishes: one
    /// under Poseidon1, two under BLAKE3 (`edsl::digest_words`).
    pub fn digest_words(&self) -> usize {
        super::proof_arena::words_per_root_for(self.wrap_hash)
    }

    pub fn carrier(&self) -> usize {
        CARRIER
    }

    pub fn num_groups(&self) -> usize {
        self.groups.len()
    }

    /// Test only: each table's AIR name, in the statement's table order (the
    /// indices a group lists).
    #[cfg(test)]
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

    /// ★ [`Self::closed_block_program`]'s instructions emitted on `b` (a
    /// builder of [`Self::closed_block_builder`]) part by part, the same
    /// stream: `part` is called on the builder after the front, after each
    /// group (with the cells its bus fractions sit in, the only cells of the
    /// group a later part reads besides its constants), and after the tail.
    /// The builder is not finished. Refused unless the plan is one leaf over
    /// every group.
    pub(crate) fn emit_closed_block_parts(
        &self,
        b: &mut LfmBuilder,
        mut part: impl FnMut(&mut LfmBuilder, ClosedPart<'_>) -> Result<(), String>,
    ) -> Result<(), String> {
        if self.partition.num_leaves() != 1 {
            return Err(format!(
                "a closed block program covers every group in one leaf; the plan has {} leaves",
                self.partition.num_leaves()
            ));
        }
        let mut at = 0u32;
        let front = emit_leaf_front(b, self, &mut at)?;
        part(b, ClosedPart::Front)?;
        let mut outputs: Vec<(Ext, Ext)> = Vec::new();
        for &g in self.partition.leaf(0) {
            let group = emit_leaf_group(b, self, &front, g, LeafChecks::ALL, &mut at)?;
            part(b, ClosedPart::Group { outputs: &group })?;
            outputs.extend(group);
        }
        emit_leaf_tail(
            b,
            self,
            &front,
            &outputs,
            true,
            true,
            LeafChecks::ALL,
            at,
            None,
        );
        part(b, ClosedPart::Tail)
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
    pub(crate) fn count_closed_block_parts(
        &self,
        workers: usize,
    ) -> Result<super::pieces::ClosedCounts, String> {
        self.count_closed_block_parts_chunked(workers, Some(COUNT_CHUNK))
    }

    /// [`Self::count_closed_block_parts`] with each group and the tail
    /// counted as they are emitted, a chunk of `chunk` instructions at a
    /// time ([`super::pieces::ChunkCounter`]), or held whole and counted at
    /// the end (`None`): the same counts either way. The verifier always
    /// passes a chunk; the held count is kept as the tests' oracle.
    pub(crate) fn count_closed_block_parts_chunked(
        &self,
        workers: usize,
        chunk: Option<usize>,
    ) -> Result<super::pieces::ClosedCounts, String> {
        use super::pieces::{ClosedCounts, GroupCount, PartCount, PartStats};
        // Each group's report is timed only while the caller's recorder is
        // armed (`verify-block --time`) or a test asks.
        let report = cfg!(test) || super::verify_stamps::armed();
        if self.partition.num_leaves() != 1 {
            return Err(format!(
                "a closed block program covers every group in one leaf; the plan has {} leaves",
                self.partition.num_leaves()
            ));
        }
        // The front alone: its own reads of its cells, and its selects.
        let front_only = || -> Result<(LfmBuilder, LeafFront, u32), String> {
            let mut b = self.leaf_builder();
            let mut at = 0u32;
            let front = emit_leaf_front(&mut b, self, &mut at)?;
            Ok((b, front, at))
        };
        let (b, _, front_at) = front_only()?;
        let front_end = b.next_addr();
        let front = PartCount {
            allocs: front_end,
            rows: {
                let mut rows = [0usize; super::compiler::NUM_CHIPS];
                for instr in b.instrs() {
                    let (c, n) = super::compiler::chip_rows_of(instr);
                    rows[c] += n;
                }
                rows
            },
            arena_words: front_at,
            hash16: b
                .instrs()
                .iter()
                .any(|i| matches!(i, super::instr::Instr::Hash16(_))),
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
        let groups = self.partition.leaf(0);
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
            let next = std::sync::atomic::AtomicUsize::new(0);
            let mut out: Vec<(usize, Result<GroupCount, String>)> = std::thread::scope(|scope| {
                let handles: Vec<_> = (0..workers.min(groups.len()).max(1))
                    .map(|_| {
                        scope.spawn(|| {
                            let mut out = Vec::new();
                            loop {
                                let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                let Some(&g) = groups.get(k) else {
                                    return out;
                                };
                                out.push((k, count_group(g)));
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
                    true,
                    true,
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
                    true,
                    true,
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
        // The partition held this leaf's planned rows (the front plus its
        // groups') under the heights; the emitted rows are held there too, so
        // the bound on every leaf chip holds by construction, not only by the
        // rows' additivity (checked by the census instruments).
        if let Some(bound) = self.leaf_bound {
            let rows = ChipRows::of(&program);
            if !rows.under(bound.heights) {
                return Err(format!(
                    "leaf {k} emits {rows:?}, past the heights its partition holds it under, {:?}",
                    bound.heights
                ));
            }
        }
        Ok((program, marks.arena_ends))
    }

    /// The plan with every leaf held under `heights` instead of its
    /// partition's: a test's tightened bound, to show the emitted rows are
    /// checked against it ([`Self::leaf_program`]).
    #[cfg(test)]
    pub(crate) fn with_leaf_heights(mut self, heights: ChipRows) -> Self {
        self.leaf_bound = self.leaf_bound.map(|bound| LeafBound { heights, ..bound });
        self
    }

    /// The node over `children`, the top when `top`, emitted and validated:
    /// its legs replay the children under the block's proof family
    /// ([`crate::hash_pin::BlockFamily`]).
    pub fn node_program(
        &self,
        children: &[&DerivedChild],
        top: bool,
    ) -> Result<LfmProgram, String> {
        self.node_program_under::<crate::hash_pin::BlockFamily>(children, top)
    }

    /// [`Self::node_program`] for children proved under the family `Fam`: the
    /// node's legs replay them under `Fam`'s wrap hash (its hash rows on
    /// `Fam`'s socket). The children's shapes carry their own trees and tag
    /// (`DerivedChild::from_artifacts_under::<Fam>`).
    pub(crate) fn node_program_under<Fam: crate::hash_pin::ProofFamily>(
        &self,
        children: &[&DerivedChild],
        top: bool,
    ) -> Result<LfmProgram, String> {
        let shapes: Vec<_> = children.iter().map(|c| c.shape()).collect();
        let mut b = LfmBuilder::new().with_wrap_hash(Fam::WRAP);
        super::block_node::emit_block_node(
            &mut b,
            &BlockNodeInputs {
                children: &shapes,
                layout: self.child_layout(),
                top,
            },
        );
        let program = finish(b)?;
        // A node wider than the plan's fan-in (one top over every leaf) is held
        // to the LFM proofs' bits bound on its socket and bit-dec rows.
        if children.len() > self.fan_in {
            let rows = ChipRows::of(&program);
            if rows.hash > ONE_TOP_SOCKET_ROWS || rows.bitdec > ONE_TOP_SOCKET_ROWS {
                return Err(format!(
                    "a node over {} children emits {} socket and {} bit-dec rows — at most {ONE_TOP_SOCKET_ROWS}",
                    children.len(),
                    rows.hash,
                    rows.bitdec
                ));
            }
        }
        Ok(program)
    }

    /// The levels above the leaves: the plan's fan-in, leftovers in arity-1
    /// nodes, the last level's single node the top. A one-leaf block still gets
    /// a top node: the bus closes there. Under [`LeafScale::DoubledOneTop`], at
    /// most [`ONE_TOP_MAX_LEAVES`] leaves go under one top.
    pub fn levels(&self) -> Vec<super::per_table_aggregator::Level> {
        use super::per_table_aggregator::{Level, tree_shape};
        let leaves = self.partition.num_leaves();
        if self.one_top && leaves <= ONE_TOP_MAX_LEAVES {
            return vec![Level {
                arities: vec![leaves.max(1)],
            }];
        }
        let mut shape = tree_shape(leaves, self.fan_in);
        if shape.is_empty() {
            shape.push(Level { arities: vec![1] });
        }
        shape
    }

    /// Every program of the tree with its artifacts and derived shape, with no
    /// proof: every leaf emitted (in parallel) and its artifacts built, each
    /// node emitted over its children's derived shapes, level by level, under
    /// the tree's options.
    pub fn programs(&self, wrap_opts: &crate::ProofOptions) -> Result<TreePrograms, String> {
        let words = self.child_layout().total();
        let build = |program: LfmProgram| -> Result<TreeProgram, String> {
            let artifacts = artifacts_of(&program, wrap_opts);
            let derived = derived_of(&artifacts, wrap_opts, words)?;
            Ok(TreeProgram {
                program,
                artifacts,
                derived,
            })
        };
        let leaf = |k: usize| build(self.leaf_program(k)?);
        #[cfg(feature = "parallel")]
        let first: Vec<TreeProgram> = {
            use rayon::prelude::*;
            (0..self.partition.num_leaves())
                .into_par_iter()
                .map(leaf)
                .collect::<Result<_, String>>()?
        };
        #[cfg(not(feature = "parallel"))]
        let first: Vec<TreeProgram> = (0..self.partition.num_leaves())
            .map(leaf)
            .collect::<Result<_, String>>()?;
        let mut levels = vec![first];
        let shape = self.levels();
        for (lv, arities) in shape.iter().enumerate() {
            let top = lv + 1 == shape.len();
            let below = levels.last().expect("the leaves");
            let mut at = 0usize;
            let mut next = Vec::with_capacity(arities.arities.len());
            for &a in &arities.arities {
                let kids = below
                    .get(at..at + a)
                    .ok_or_else(|| format!("level {}: arities overrun the children", lv + 1))?;
                let derived: Vec<&DerivedChild> = kids.iter().map(|k| &k.derived).collect();
                next.push(build(self.node_program(&derived, top)?)?);
                at += a;
            }
            if at != below.len() {
                return Err(format!("level {}: arities leave children over", lv + 1));
            }
            levels.push(next);
        }
        match levels.last().map(Vec::len) {
            Some(1) => Ok(TreePrograms { levels }),
            other => Err(format!("the tree closes to {other:?} nodes")),
        }
    }

    /// The top program's artifacts, with no proof: [`Self::derive_top_in`]
    /// with the leaves built in windows of `LAMBDA_VM_BLOCK_DERIVE_BUILDS`
    /// ([`derive_builds_bound`]).
    pub fn derive_top(&self, wrap_opts: &crate::ProofOptions) -> Result<LfmArtifacts, String> {
        self.derive_top_in(wrap_opts, derive_builds_bound()?)
    }

    /// The top program's artifacts, derived as a verifier needs them: the
    /// programs of [`Self::programs`], built in the same order, but each leaf
    /// and node keeps only its child's shape ([`DerivedChild`], what the node
    /// above is emitted over): its program and artifacts are dropped as soon
    /// as that shape is derived, and only the top's artifacts are kept. The
    /// leaves are built in windows of `window` (the whole level at once when
    /// `None`), each window in parallel; the nodes one at a time. Holding
    /// every level ([`Self::programs`]) took the p90 block's verifier to
    /// 41.17 GiB live (RYZEN 071, I-MEMFIT §6.24). Scheduling and retention
    /// only: every artifact is a pure function of its program and the
    /// options, so the top is [`Self::programs`]' top.
    pub fn derive_top_in(
        &self,
        wrap_opts: &crate::ProofOptions,
        window: Option<usize>,
    ) -> Result<LfmArtifacts, String> {
        let words = self.child_layout().total();
        let derive = |program: LfmProgram| -> Result<DerivedChild, String> {
            let artifacts = artifacts_of(&program, wrap_opts);
            derived_of(&artifacts, wrap_opts, words)
        };
        let leaves: Vec<usize> = (0..self.partition.num_leaves()).collect();
        let mut below = map_in_windows(&leaves, window, |&k| derive(self.leaf_program(k)?))?;
        let shape = self.levels();
        for (lv, arities) in shape.iter().enumerate() {
            let top = lv + 1 == shape.len();
            let mut at = 0usize;
            let mut next = Vec::with_capacity(arities.arities.len());
            for &a in &arities.arities {
                let kids: Vec<&DerivedChild> = below
                    .get(at..at + a)
                    .ok_or_else(|| format!("level {}: arities overrun the children", lv + 1))?
                    .iter()
                    .collect();
                let program = self.node_program(&kids, top)?;
                if top {
                    if arities.arities.len() != 1 {
                        return Err(format!(
                            "the tree closes to {:?} nodes",
                            Some(arities.arities.len())
                        ));
                    }
                    let artifacts = artifacts_of(&program, wrap_opts);
                    // The top's shape too, as [`Self::programs`] derives it: the
                    // same refusals.
                    derived_of(&artifacts, wrap_opts, words)?;
                    if at + a != below.len() {
                        return Err(format!("level {}: arities leave children over", lv + 1));
                    }
                    return Ok(artifacts);
                }
                next.push(derive(program)?);
                at += a;
            }
            if at != below.len() {
                return Err(format!("level {}: arities leave children over", lv + 1));
            }
            below = next;
        }
        Err("no top".to_string())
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
        self.leaf_bound = None;
        Ok(self)
    }

    /// Group `g`'s label in its commit-time transcript
    /// (`multilinear_block::group_label`): under a range map its leaf and its
    /// index among that leaf's groups, otherwise its index. The leaves absorb
    /// it as a program constant.
    pub(crate) fn commit_label(&self, g: usize) -> usize {
        self.commit_labels.as_ref().map_or(g, |labels| labels[g])
    }

    /// Test only: the plan with each group's label replaced, for the
    /// programs of a prover that committed under other labels.
    #[cfg(all(test, feature = "test-security"))]
    pub(crate) fn with_commit_labels(mut self, labels: Vec<usize>) -> Self {
        assert_eq!(labels.len(), self.groups.len());
        self.commit_labels = Some(labels);
        self
    }

    /// Replace the partition — another tree, test-only: what a prover may emit
    /// leaves over, refused at the final check. The derived partition's leaf
    /// bound goes with it: the replacement's leaves are held under none.
    #[cfg(test)]
    pub(crate) fn with_partition(mut self, partition: BlockPartition) -> Self {
        assert_eq!(partition.num_units(), self.groups.len());
        self.partition = partition;
        self.leaf_bound = None;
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

/// `LAMBDA_VM_BLOCK_DERIVE_BUILDS=<n>`: the block verifier builds a tree's
/// leaves in windows of `n` ([`WhirBlockPlan::derive_top`]), each window in
/// parallel; unset, the whole level is one window: #1013's knob of the same
/// name, on the WHIR tree. Scheduling only: every
/// artifact is a pure function of its program and the options, so the derived
/// top does not depend on it. A value that is not a positive integer is an
/// error.
pub fn derive_builds_bound() -> Result<Option<usize>, String> {
    parse_derive_builds(std::env::var(DERIVE_BUILDS_ENV).ok().as_deref())
}

/// [`derive_builds_bound`]'s knob.
pub const DERIVE_BUILDS_ENV: &str = "LAMBDA_VM_BLOCK_DERIVE_BUILDS";

/// A value of [`DERIVE_BUILDS_ENV`]: unset or empty is the whole level.
pub fn parse_derive_builds(value: Option<&str>) -> Result<Option<usize>, String> {
    match value.map(str::trim) {
        None | Some("") => Ok(None),
        Some(v) => v
            .parse::<usize>()
            .ok()
            .filter(|&n| n >= 1)
            .map(Some)
            .ok_or_else(|| format!("{DERIVE_BUILDS_ENV} must be a positive integer, got `{v}`")),
    }
}

/// `f` over `items` in order, in windows of `window` (all of them at once when
/// `None`), each window in parallel where there is a pool; the first error
/// stops it. At most `window` items are in `f` at once.
pub(crate) fn map_in_windows<T: Sync, R: Send>(
    items: &[T],
    window: Option<usize>,
    f: impl Fn(&T) -> Result<R, String> + Sync + Send,
) -> Result<Vec<R>, String> {
    let mut done = Vec::with_capacity(items.len());
    for part in items.chunks(window.unwrap_or(items.len()).max(1)) {
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            done.extend(
                part.par_iter()
                    .map(&f)
                    .collect::<Result<Vec<_>, String>>()?,
            );
        }
        #[cfg(not(feature = "parallel"))]
        done.extend(part.iter().map(&f).collect::<Result<Vec<_>, String>>()?);
    }
    Ok(done)
}

/// A tree program's artifacts, committed under the block's proof family
/// ([`crate::hash_pin::BlockFamily`]'s STARK configuration) and the socket
/// its hash rows run on — the width-16 socket's for a program with `Hash16`
/// rows ([`LfmProgram::hasher`]).
pub fn artifacts_of(program: &LfmProgram, wrap_opts: &crate::ProofOptions) -> LfmArtifacts {
    super::program_census::build_artifacts_counted_under::<BlockStark>(
        program,
        wrap_opts,
        program.hasher(<crate::hash_pin::BlockFamily as crate::hash_pin::ProofFamily>::SOCKET),
    )
}

/// The block family's LFM commitment configuration.
type BlockStark = <crate::hash_pin::BlockFamily as crate::hash_pin::ProofFamily>::Stark;

/// A tree program's shape as its parent's emitter reads it: [`artifacts`]
/// proved under the block's proof family.
pub(crate) fn derived_of(
    artifacts: &LfmArtifacts,
    wrap_opts: &crate::ProofOptions,
    words: usize,
) -> Result<DerivedChild, String> {
    DerivedChild::from_artifacts_under::<crate::hash_pin::BlockFamily>(artifacts, wrap_opts, words)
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

/// A tree program's builder compiled and validated, as every program of the
/// tree is ([`super::compress`]'s C1 too).
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) fn finish_program(b: LfmBuilder) -> Result<LfmProgram, String> {
    finish(b)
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

/// ★ The no-epoch WHIR block's verifier over its tree's top proof: derive the
/// plan and the top program from the trusted ELF and the statement, verify
/// `top` against that program, and check it claims the block.
///
/// Every preset is pinned here as a constant, none is a caller's or the
/// environment's ([`pinned_verifier_presets`]): the block format
/// ([`BlockFormat::pinned`]: [`crate::zf_format::ZfFormat::DEFAULT`]'s WHIR
/// format, the default leaf scale, the lean leaf check, whose base is the
/// block family's, `hash_pin::BLOCK_BASE`, never read from the proof), the
/// base's proof options and the tree's options under that format
/// ([`super::proof::block_base_options_under`],
/// [`super::proof::aggregation_wrap_options_under`]), the leaves' share form
/// (`p · (1/q)`), the plan's leaf rule at the format's leaf scale and its
/// fan-in ([`BLOCK_FAN_IN`]). A caller, or an environment, that could set
/// weaker ones would choose the programs the top is checked against and the
/// security it is checked at.
pub fn verify_block_tree(
    elf_bytes: &[u8],
    statement: BlockStatement<'_>,
    top: &super::proof::LfmProof,
) -> Result<(), String> {
    verify_block_tree_grouped(elf_bytes, statement, top, BlockFormat::pinned().group)
}

/// [`verify_block_tree`] for a block whose groups' stacked polynomials were
/// opened per `group` ([`BlockFormat::pinned_with`]): the one format choice a
/// caller makes, and the verifier's constant — the prover's must match, the
/// statement binds it, and nothing reads it from the proof. Every other preset
/// is [`verify_block_tree`]'s.
pub fn verify_block_tree_grouped(
    elf_bytes: &[u8],
    statement: BlockStatement<'_>,
    top: &super::proof::LfmProof,
    group: GroupFold,
) -> Result<(), String> {
    verify_block_tree_as(elf_bytes, statement, top, &pinned_verifier_presets(group))
}

/// [`verify_block_tree`] at the pinned format with the caller's NAMED choices:
/// its group opening, its WHIR blowup, its round-0 leaf order, its round-0
/// trees, its leaf scale, its leaves' query check, its GKR packing, its
/// memory format and its page runs (`verify-block --group / --blowup /
/// --leaves / --trees / --leaf-double-from / --leaf-query / --argue-pack /
/// --memory / --page-run`), every other preset pinned as before
/// (the folds, stack, grind and caps are [`crate::zf_format::ZfFormat::DEFAULT`]'s,
/// never the environment's). All nine are the verifier's constants; the proof
/// carries none of them. A caller cannot hand in a format of its own:
/// `verify_block_tree_as` is crate-internal. The coset order is refused by name
/// under a base whose trees do not take it, and one tree a run under the
/// natural order.
///
/// The memory format chooses the block's AIR set, its statement's words (a
/// fused or a word statement absorbs its format word and its tables' counts)
/// and so every leaf program and the block's identity; the frame refuses a
/// statement that states another format's tables. A word-format block's
/// counts ride in its statement and are checked there: the format itself is
/// never read from the statement.
#[allow(clippy::too_many_arguments)]
pub fn verify_block_tree_at(
    elf_bytes: &[u8],
    statement: BlockStatement<'_>,
    top: &super::proof::LfmProof,
    group: GroupFold,
    blowup: crate::zf_format::WhirBlowup,
    leaves: multilinear::whir_chain::LeafOrder,
    trees: multilinear::whir_chain::Round0Trees,
    leaf_scale: LeafScale,
    leaf_query: LeafQuery,
    pack: multilinear::whir_chain::GkrPack,
    memory: crate::tables::fused_memory::MemoryFormat,
    page_run_log2: u8,
) -> Result<(), String> {
    let presets = verifier_presets_at(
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
    verify_block_tree_as(elf_bytes, statement, top, &presets)
}

/// [`verify_block_tree_at`]'s presets: [`BlockFormat::pinned_with`] `group`
/// with the nine named choices set (the GKR packing through
/// [`BlockFormat::with_pack`], the memory format through
/// [`BlockFormat::with_memory`], the page runs through
/// [`BlockFormat::with_page_run`]), the coset order refused under a base whose
/// trees do not take it and one tree a run refused under the natural order
/// ([`crate::zf_format::ZfFormat::check_trees`]), whatever the two were set to.
#[allow(clippy::too_many_arguments)]
pub(crate) fn verifier_presets_at(
    group: GroupFold,
    blowup: crate::zf_format::WhirBlowup,
    leaves: multilinear::whir_chain::LeafOrder,
    trees: multilinear::whir_chain::Round0Trees,
    leaf_scale: LeafScale,
    leaf_query: LeafQuery,
    pack: multilinear::whir_chain::GkrPack,
    memory: crate::tables::fused_memory::MemoryFormat,
    page_run_log2: u8,
) -> Result<VerifierPresets, String> {
    let mut format = BlockFormat::pinned_with(group)
        .with_pack(pack)
        .with_memory(memory)
        .with_page_run(page_run_log2);
    format.zf.whir_blowup = blowup.factor();
    format.zf.whir_leaves = leaves;
    format.zf.whir_trees = trees;
    format.leaf_scale = leaf_scale;
    format.leaf_query = leaf_query;
    format.zf.check_leaves()?;
    format.zf.check_trees()?;
    Ok(verifier_presets(format))
}

/// What the public block verifiers check a top against, every field a constant
/// of the code ([`verifier_presets`]): the block format, the base's and the
/// tree's proof options under its WHIR format, and the leaves' share form.
pub(crate) struct VerifierPresets {
    pub(crate) format: BlockFormat,
    pub(crate) base_options: crate::ProofOptions,
    pub(crate) wrap_options: crate::ProofOptions,
    pub(crate) share_inverse: bool,
}

/// The presets for a verifier that checks under `format`: the options under
/// `format.zf` (never the process's format) and the share form `p · (1/q)`
/// (never `LFM_WHIR_SHARE_INVERSE`).
pub(crate) fn verifier_presets(format: BlockFormat) -> VerifierPresets {
    VerifierPresets {
        base_options: super::proof::block_base_options_under(&format.zf),
        wrap_options: super::proof::aggregation_wrap_options_under(&format.zf),
        share_inverse: true,
        format,
    }
}

/// [`verify_block_tree_grouped`]'s presets: [`BlockFormat::pinned_with`]
/// `group`.
pub(crate) fn pinned_verifier_presets(group: GroupFold) -> VerifierPresets {
    verifier_presets(BlockFormat::pinned_with(group))
}

/// [`verify_block_tree`] under `presets` of the crate's choosing.
/// Crate-internal: a public caller who could pass any format would choose the
/// programs the top is checked against ([`verify_block_tree`]); the public
/// entry points build the pinned presets from named choices.
pub(crate) fn verify_block_tree_as(
    elf_bytes: &[u8],
    statement: BlockStatement<'_>,
    top: &super::proof::LfmProof,
    presets: &VerifierPresets,
) -> Result<(), String> {
    let plan = verifier_plan(elf_bytes, statement, presets)?;
    verify_top_of(&plan, &presets.wrap_options, top)
}

/// [`verify_block_tree`] under presets of the caller's: the fixture formats,
/// leaf counts and fan-ins the tests run at. Test-only.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_block_tree_under(
    elf_bytes: &[u8],
    proof_options: &crate::ProofOptions,
    format: &BlockFormat,
    statement: BlockStatement<'_>,
    num_leaves: Option<usize>,
    fan_in: usize,
    wrap_opts: &crate::ProofOptions,
    top: &super::proof::LfmProof,
) -> Result<(), String> {
    verify_block_tree_with(
        elf_bytes,
        proof_options,
        format,
        statement,
        num_leaves,
        fan_in,
        wrap_opts,
        top,
        LEAF_P1_CAP,
        share_inverse(),
    )
}

/// [`verify_block_tree_under`] with the leaves partitioned by the rule under a
/// leaf cap of `leaf_cap` socket rows ([`WhirBlockPlan::derive_capped`]): a
/// small block spans several leaves only under a cap far below
/// [`LEAF_P1_CAP`]. Test-only.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_block_tree_capped(
    elf_bytes: &[u8],
    proof_options: &crate::ProofOptions,
    format: &BlockFormat,
    statement: BlockStatement<'_>,
    fan_in: usize,
    wrap_opts: &crate::ProofOptions,
    top: &super::proof::LfmProof,
    leaf_cap: usize,
) -> Result<(), String> {
    verify_block_tree_with(
        elf_bytes,
        proof_options,
        format,
        statement,
        None,
        fan_in,
        wrap_opts,
        top,
        leaf_cap,
        share_inverse(),
    )
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn verify_block_tree_with(
    elf_bytes: &[u8],
    proof_options: &crate::ProofOptions,
    format: &BlockFormat,
    statement: BlockStatement<'_>,
    num_leaves: Option<usize>,
    fan_in: usize,
    wrap_opts: &crate::ProofOptions,
    top: &super::proof::LfmProof,
    leaf_cap: usize,
    share_inverse: bool,
) -> Result<(), String> {
    let plan = WhirBlockPlan::derive_full(
        elf_bytes,
        proof_options,
        format,
        statement,
        num_leaves,
        fan_in,
        None,
        leaf_cap,
        true,
        share_inverse,
        None,
    )?;
    verify_top_of(&plan, wrap_opts, top)
}

/// The plan the public verifiers derive for `statement` under `presets`: the
/// one whose top program and block id a top proof is checked against
/// ([`verify_block_tree_as`]).
pub(crate) fn verifier_plan(
    elf_bytes: &[u8],
    statement: BlockStatement<'_>,
    presets: &VerifierPresets,
) -> Result<WhirBlockPlan, String> {
    WhirBlockPlan::derive_full(
        elf_bytes,
        &presets.base_options,
        &presets.format,
        statement,
        None,
        BLOCK_FAN_IN,
        None,
        LEAF_P1_CAP,
        true,
        presets.share_inverse,
        None,
    )
}

/// `top` verified against `plan`'s derived top program under `wrap_opts`, and
/// claiming `plan`'s block.
fn verify_top_of(
    plan: &WhirBlockPlan,
    wrap_opts: &crate::ProofOptions,
    top: &super::proof::LfmProof,
) -> Result<(), String> {
    let artifacts = plan.derive_top(wrap_opts)?;
    if !super::proof::verify_against_artifacts_under::<crate::hash_pin::BlockFamily>(
        &artifacts,
        &top.proof,
        &top.public_words,
        wrap_opts,
    ) {
        return Err("the top proof does not verify against the derived top program".to_string());
    }
    if !top_claims(plan, &top.public_words) {
        return Err("the top proof does not claim this block".to_string());
    }
    Ok(())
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
/// ([`PlanLocal`]): every table's digest by the host verifier's function,
/// under the base's transcript hash. The static receiver check is the
/// group's ([`Shapes::check_local_receivers`], over every group once the
/// plan's routes exist).
fn plan_local(
    frame: &BlockFrame,
    groups: &[Vec<u32>],
    base: &stark::proof::options::BaseFormat,
) -> Result<PlanLocal, String> {
    let refs = frame.airs.air_refs();
    let buses = crate::tables::local_bytes::LOCAL_BUSES.to_vec();
    let air_of = |i: usize| refs.get(i).copied();
    let digests =
        if *base == stark::proof::options::BaseFormat::B3_WHIR {
            crate::block_whir::local_digests::<
                <multilinear::whir_hash::Blake3Whir as multilinear::whir_hash::WhirHash>::Sponge,
            >(groups, &frame.shapes, air_of)
        } else {
            (|| {
                crate::with_block_hash!(*base, |H| {
                    crate::block_whir::local_digests::<
                        <H as multilinear::whir_hash::WhirHash>::Sponge,
                    >(groups, &frame.shapes, air_of)
                })
            })()
        }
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
pub(crate) fn local_transcript_perms(
    hash: super::edsl::WrapHash,
    roots: usize,
    answers: usize,
    digests: usize,
    plan: &stark::multilinear_table::ArguePlan,
    ladder: multilinear::whir_chain::GkrLadder,
) -> usize {
    let mut schedule = super::whir_transcript::SpongeSchedule::new(SpongeEntry::fresh_for(hash));
    let length = usize::from(hash == super::edsl::WrapHash::Poseidon1);
    schedule.absorb(length + COMMIT_OOD_PREFIX_BYTES / 8);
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

/// The batched argue's planning constants when the block's format batches its
/// groups: its bin cap, its GKR packing and its GKR ladder, all the format's.
pub(crate) fn batched_cap(
    config: &multilinear::whir_chain::ChainConfig,
) -> Result<Option<BatchedPlanning>, String> {
    use multilinear::whir_chain::ArgueFormat;
    match config.format.argue {
        ArgueFormat::Batched {
            bin_log_cells,
            pack,
            ladder,
        } => Ok(Some(BatchedPlanning {
            bin_log_cells,
            pack,
            ladder,
        })),
        ArgueFormat::PerTable => Ok(None),
    }
}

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

/// The name of every PAGE table (`PAGE:0x<base>`).
const PAGE_NAME_PREFIX: &str = "PAGE:";

/// A page table's preprocessed columns, as the leaf checks them, under the
/// block's memory format: PAGE's under the split and fused formats (OFFSET
/// and INIT, a byte a row, `2^18` rows), PAGE_W's under the word format
/// (OFFSET and the initial word's four 16-bit halves, a word a row, `2^15`
/// rows); OFFSET alone on a private-input page, whose INIT is committed.
///
/// The family is the VERIFIER's memory format, never the proof's; the table's
/// name must be that family's, which the frame built, so a page table of the
/// other family is a plan nobody derived and is refused, never emitted.
fn page_columns(
    memory: crate::tables::fused_memory::MemoryFormat,
    config: &crate::tables::page::PageConfig,
    name: &str,
) -> Result<Vec<Vec<FE>>, String> {
    use crate::tables::fused_memory::MemoryFormat;
    let private = config.is_private_input != route_fault!(PrivateRouteSwapped);
    let words = (memory == MemoryFormat::Words) != route_fault!(OtherPageFamily);
    let prefix = if words {
        crate::tables::page_w::NAME_PREFIX
    } else {
        PAGE_NAME_PREFIX
    };
    // Off under the family mutant alone, so its run reaches the checks after.
    if !name.starts_with(prefix) && !route_fault!(OtherPageFamily) {
        return Err(format!(
            "page table {name} under the {memory:?} memory format: its pages are {prefix} tables"
        ));
    }
    Ok(match (words, private) {
        (true, true) => vec![crate::tables::page_w::offset_column()],
        (true, false) => crate::tables::page_w::preprocessed_columns(config),
        (false, true) => vec![crate::tables::page::offset_column()],
        (false, false) => crate::tables::page::preprocessed_columns(config),
    })
}

/// A page table's preprocessed columns, as the leaf checks them: a page's
/// ([`page_columns`] of its config), or under the word memory format's page
/// runs a block's, `OFFSET` alone at the block's height (a zero block has no
/// `INIT`; a private block's is committed). A block's table must be named
/// for its class, base and pages, as the frame cut it, so a route never
/// takes another table's block; a block under another memory format is a
/// plan nobody derived.
fn page_table_columns(
    memory: crate::tables::fused_memory::MemoryFormat,
    page: &crate::tables::page_w::PageTable,
    configs: &[crate::tables::page::PageConfig],
    name: &str,
) -> Result<Vec<Vec<FE>>, String> {
    use crate::tables::page_w::{self, PageTableKind};
    if page.kind == PageTableKind::Page {
        let config = configs
            .get(page.first)
            .ok_or_else(|| format!("page table {name} is past the page list"))?;
        return page_columns(memory, config, name);
    }
    if memory != crate::tables::fused_memory::MemoryFormat::Words {
        return Err(format!(
            "page table {name}: a page block under the {memory:?} memory format, which has none"
        ));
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
        return page_table_columns(plan.memory, page, &plan.frame.page_configs, air.name())
            .map(Route::Page);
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
    match air.name() {
        BITWISE_NAME => Ok(Route::Bitwise),
        KECCAK_RC_NAME | REGISTER_NAME => Ok(Route::ConstMle(columns)),
        // SHA-256's round constants: one table a block at most (its cap), so
        // its only name is the first.
        SHA256_K_NAME => Ok(Route::ConstMle(columns)),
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
                .flat_map(|root| super::proof_arena::commitment_words_for(root, plan.wrap_hash))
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
    // leaf's published share). Each share is `p · (1/q)` whatever the
    // process's share knob: `ediv(p, q)` would leave a share free at
    // `p = q = 0`.
    let mut sum: Option<Ext> = None;
    for (p, q) in &store.bus_outputs {
        let share = emit_share(b, *p, *q, local_share_inverse(plan.share_inverse));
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
/// own sponge over the prefix — under Poseidon1 one `append_bytes`, its length
/// and nine felts — the roots, and one draw.
pub(crate) fn commit_ood_point_perms(hash: super::edsl::WrapHash, polys: usize) -> usize {
    let mut schedule = super::whir_transcript::SpongeSchedule::new(SpongeEntry::fresh_for(hash));
    let prefix_felts = COMMIT_OOD_PREFIX_BYTES / 8;
    schedule.absorb(usize::from(hash == super::edsl::WrapHash::Poseidon1) + prefix_felts);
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
    let mut count = super::pieces::PartCount {
        allocs: b.next_addr() - from_addr,
        arena_words,
        outputs,
        ..super::pieces::PartCount::default()
    };
    let reads = b.read_counts();
    let unread = |a: super::instr::Addr| reads.get(a.0 as usize).is_none_or(|&n| n == 0);
    for instr in &b.instrs()[from..] {
        let (c, n) = super::compiler::chip_rows_of(instr);
        count.rows[c] += n;
        match instr {
            super::instr::Instr::Const { value, .. } => {
                count.consts.push(core::array::from_fn(|i| {
                    <GoldilocksField as math::field::traits::IsPrimeField>::canonical(
                        value[i].value(),
                    )
                }))
            }
            super::instr::Instr::Select { out_l, out_r, .. }
                if unread(*out_l) != unread(*out_r) =>
            {
                count.one_output_selects += 1;
            }
            super::instr::Instr::CapTable(_) => count.cap_tables += 1,
            super::instr::Instr::Hash16(_) => count.hash16 = true,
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
const COUNT_CHUNK: usize = 1 << 16;

/// A part of the closed block program ([`WhirBlockPlan::emit_closed_block_parts`]).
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
    Ok(())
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
    // (The plan derived each local group's classes, batched: a local
    // format argued per table is refused at derive.)
    let local = match (&plan.local, batched_cap(config)?, plan.local_classes(g)) {
        (Some(local), Some(planning), Some(classes)) => Some(emit_local_argue(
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
    let walk = match (batched_cap(config)?, &local) {
        (Some(planning), Some(local)) => {
            let argue_plan = owned.argue_plan(planning);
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
        (None, Some(_)) => unreachable!("a local group argues batched"),
        (None, None) => {
            let store: Vec<TableWires> = shapes
                .iter()
                .map(|shape| hint_table_wires_shaped(b, arena, at, shape))
                .collect();
            let wires: Vec<TableProofWires<'_>> = store.iter().map(TableWires::borrow).collect();
            emit_table_walk(
                b, &mut fork, &wires, &shapes, &plans, &slots, z, &ladder, beta,
            )
        }
        // The group's tables in one batched argue, its bins the host's.
        (Some(planning), None) => {
            let argue_plan = owned.argue_plan(planning);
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
            .flat_map(|root| super::proof_arena::commitment_words_for(root, plan.wrap_hash))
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
    let inverse = plan.share_inverse;
    for (p, q) in outputs {
        let share = emit_share(b, *p, *q, inverse);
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
        let target = emit_expected(b, &plan.public_output, 0, z, alpha);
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
pub fn block_leaf_arena<L: crate::block_whir::LocalPart>(
    plan: &WhirBlockPlan,
    proof: &BlockWhirProof<L>,
    k: usize,
) -> Result<Vec<Vec<LfmWord>>, String> {
    let groups = block_leaf_groups(plan, proof, k)?;
    Ok(leaf_arena_under(
        &proof.proof.roots,
        &proof.commit_ood,
        groups,
        plan.wrap_hash,
    ))
}

/// Leaf `k`'s groups' words from the block proof, in the leaf's group order
/// ([`group_arena_words`] each): [`block_leaf_arena`]'s arena is the roots and
/// their commit-time answers, then these. Refuses what it refuses.
pub fn block_leaf_groups<L: crate::block_whir::LocalPart>(
    plan: &WhirBlockPlan,
    proof: &BlockWhirProof<L>,
    k: usize,
) -> Result<Vec<Vec<LfmWord>>, String> {
    // The plan's format decides whether a proof carries local argues, never
    // the proof: the other kind is refused.
    let local = match (plan.local.is_some(), proof.local.local_argues()) {
        (true, Some(argues)) if argues.len() == plan.groups.len() => Some(argues),
        (false, None) => None,
        (true, other) => {
            return Err(format!(
                "a plan under local lookups over a proof carrying {} local argues for {} groups",
                other.map_or("no".to_string(), |a| a.len().to_string()),
                plan.groups.len()
            ));
        }
        (false, Some(_)) => {
            return Err("a proof carrying local argues under a plan without local lookups".into());
        }
    };
    let mut groups = Vec::with_capacity(plan.partition.leaf(k).len());
    for &g in plan.partition.leaf(k) {
        let start = plan.group_start(g);
        let tables = match batched_cap(&plan.frame.config)? {
            None => proof
                .proof
                .tables
                .get(start..start + plan.groups[g].len())
                .ok_or("the proof is short of tables")?,
            Some(_) => &[],
        };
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
            tables,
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

/// A leaf's arena from the block's roots, their commit-time answers and its
/// groups' words ([`group_arena_words`]), in the leaf's group order.
pub fn leaf_arena(
    roots: &[Commitment],
    answers: &[FEE],
    groups: Vec<Vec<LfmWord>>,
) -> Vec<Vec<LfmWord>> {
    leaf_arena_under(roots, answers, groups, super::edsl::WrapHash::Poseidon1)
}

/// Test only: the arena of [`WhirBlockPlan::first_groups_program_marked`]'s
/// program over `k` groups: the front (every root and its commit-time
/// answers, as leaf 0's), then the first `k` groups' words.
#[cfg(test)]
pub(crate) fn first_groups_arena<L: crate::block_whir::LocalPart>(
    plan: &WhirBlockPlan,
    proof: &BlockWhirProof<L>,
    k: usize,
) -> Result<Vec<Vec<LfmWord>>, String> {
    plan.first_groups(k)?;
    let mut groups = block_leaf_groups(plan, proof, 0)?;
    groups.truncate(k);
    Ok(leaf_arena_under(
        &proof.proof.roots,
        &proof.commit_ood,
        groups,
        plan.wrap_hash,
    ))
}

/// Test only: the host's sum of `p/q` over the first `k` groups' bus outputs,
/// read from the base proof as its verifier reads them (each table's output,
/// or each batched argue's), as one published word: what
/// [`WhirBlockPlan::first_groups_program_marked`]'s program publishes last.
#[cfg(test)]
pub(crate) fn first_groups_bus_sum<L>(
    plan: &WhirBlockPlan,
    proof: &BlockWhirProof<L>,
    k: usize,
) -> Result<LfmWord, String> {
    use stark::multilinear_table::contribution;
    let mut sum = FEE::zero();
    for &g in plan.first_groups(k)? {
        let outputs: Vec<&(FEE, FEE)> = match batched_cap(&plan.frame.config)? {
            None => {
                let start = plan.group_start(g);
                proof
                    .proof
                    .tables
                    .get(start..start + plan.groups[g].len())
                    .ok_or("the proof is short of tables")?
                    .iter()
                    .map(|t| &t.bus_output)
                    .collect()
            }
            Some(_) => proof
                .argues
                .get(g)
                .ok_or("the proof is short of batched argues")?
                .bus_outputs
                .iter()
                .collect(),
        };
        for output in outputs {
            sum += contribution(output).ok_or(format!("group {g}: a bus denominator is zero"))?;
        }
    }
    Ok(super::word::ext_word(&sum))
}

/// [`leaf_arena`] for a plan under `hash`: each root its digest width in words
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
/// tables' proofs (the per-table format) or its local argue (under local
/// lookups, a group that argues them) then its batched argue, its opening and
/// its prepared opening. A group's words depend on nothing else, so a leaf can
/// be fed each group as phase B finishes it. Refuses the shapes the plan does
/// not derive, as [`block_leaf_arena`] does: under local lookups a local
/// group's local argue of the plan's shape, an empty one (or none, as phase B
/// hands a group over) for any other group; none at all without them.
#[allow(clippy::too_many_arguments)]
pub fn group_arena_words(
    plan: &WhirBlockPlan,
    g: usize,
    tables: &[stark::multilinear_table::TableProof<GoldilocksExtension>],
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
    match batched_cap(&frame.config)? {
        None => {
            for (slot, shape) in owned.table_shapes().iter().enumerate() {
                let table = tables.get(slot).ok_or("the proof is short of tables")?;
                let before = words.len();
                push_table_words(&mut words, table);
                if words.len() - before != table_words(shape) {
                    return Err(format!(
                        "table {} carries {} words, its shape {}",
                        group_tables[slot],
                        words.len() - before,
                        table_words(shape)
                    ));
                }
            }
        }
        Some(planning) => {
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
                    let expected =
                        super::whir_batch::local_words(&classes.local.plan, planning.ladder());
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
        }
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
#[derive(Clone, Copy)]
pub(crate) enum PreparedRootsFrom<'a> {
    /// Committed by the derivation itself, on the host ([`commit_prepared`]).
    Commit,
    /// The prover's own.
    Given(&'a [(usize, Vec<Commitment>)]),
    /// Asked for once the prepared stacks are laid out, after the frame and
    /// the local lookups' plan: a cluster worker's leaf plan, whose roots come
    /// with Bind.
    Later(&'a (dyn Fn() -> Result<Vec<(usize, Vec<Commitment>)>, String> + Sync)),
}

impl<'a> From<Option<&'a [(usize, Vec<Commitment>)]>> for PreparedRootsFrom<'a> {
    fn from(roots: Option<&'a [(usize, Vec<Commitment>)]>) -> Self {
        roots.map_or(Self::Commit, Self::Given)
    }
}

/// A prepared stack's roots, committed under the base's hash.
fn commit_prepared(
    stack: crate::block_whir::GroupStack,
    config: &multilinear::whir_chain::ChainConfig,
    base: &stark::proof::options::BaseFormat,
) -> Result<Vec<Commitment>, crate::Error> {
    // On the host: the verifier's plan derives these roots itself, and no card
    // kernel may decide what it accepts. The prover hands its own roots in.
    if *base == stark::proof::options::BaseFormat::B3_WHIR {
        // A BLAKE3 plan's ([`WhirBlockPlan::derive_blake3`]): the base's own
        // commitment, `Blake3Whir`.
        return Ok(
            crate::block_whir::commit_group_on_host::<multilinear::whir_hash::Blake3Whir>(
                stack, config,
            )?
            .roots,
        );
    }
    crate::with_block_hash!(*base, |H| {
        Ok(crate::block_whir::commit_group_on_host::<H>(stack, config)?.roots)
    })
}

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
        /// A page table takes the other memory format's page columns (PAGE's
        /// for PAGE_W, PAGE_W's for PAGE), its name unchecked.
        OtherPageFamily = 8,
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
        /// The local balance's shares follow the process's share knob.
        LocalShareKnob,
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
    /// constants — its cap and its packing — and reads no other.
    #[test]
    fn the_recursion_plans_by_the_formats_cap_and_packing() {
        let production = super::batched_cap(&config(ArgueFormat::BATCHED)).expect("batched");
        assert_eq!(
            production,
            Some(super::BatchedPlanning {
                bin_log_cells: 26,
                pack: GkrPack::PRODUCTION,
                ladder: multilinear::whir_chain::GkrLadder::Single,
            })
        );
        assert_eq!(super::batched_cap(&config(ArgueFormat::PerTable)), Ok(None));
        let pack = GkrPack::Off;
        let packed = ArgueFormat::Batched {
            bin_log_cells: 26,
            pack,
            ladder: multilinear::whir_chain::GkrLadder::Single,
        };
        assert_eq!(
            super::batched_cap(&config(packed)),
            Ok(Some(super::BatchedPlanning {
                bin_log_cells: 26,
                pack,
                ladder: multilinear::whir_chain::GkrLadder::Single,
            }))
        );
    }

    /// The recursion plans a batched group by the format's GKR ladder too:
    /// a two-layer ladder is carried to the leg, never read as one layer a
    /// step.
    #[test]
    fn the_recursion_plans_by_the_formats_ladder() {
        use multilinear::whir_chain::GkrLadder;
        for ladder in [GkrLadder::Single, GkrLadder::Double] {
            let planning = super::batched_cap(&config(ArgueFormat::BATCHED.with_ladder(ladder)))
                .expect("batched")
                .expect("a batched plan");
            assert_eq!(planning.ladder(), ladder);
        }
        assert_eq!(
            super::batched_cap(&config(ArgueFormat::BATCHED.with_ladder(GkrLadder::Single))),
            super::batched_cap(&config(ArgueFormat::BATCHED))
        );
    }
}
