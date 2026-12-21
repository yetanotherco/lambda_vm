//! `whir_chain::verify_weighted` as a machine leg — the WHIR chain, assembled.
//!
//! This is the whole of `crypto/multilinear/src/whir_chain.rs:938-1105` and it
//! is where the wrap's cost lives: about ninety per cent of a chain's
//! permutations are the query phase's openings, and a chain is run once per
//! stacked polynomial.
//!
//! Every brick is already gated on its own against the host function it
//! replaces — the grind against `is_valid_nonce`
//! ([`super::whir_transcript::emit_grind_check`]), the degree-2 sumcheck
//! against `verify_rounds` ([`super::whir_poly`]), `eq` against `eq_eval`, the
//! opening against `verify_opening` ([`super::whir_open`]), the fold against
//! `fold_coset` ([`super::whir_fold`]), and the transcript against the K1–K6
//! vectors. What this module adds is the ORDER, and the order is exactly what
//! its own gate checks: the host's challenge stream, observed through a
//! recording transcript, against the stream the machine derives from the
//! sponge.
//!
//! # The round structure, and the three places a nonce is spent
//!
//! Per round: `check_grind(folding)`; `k_r` sumcheck rounds at degree two, each
//! absorbing its two evaluations and drawing one challenge; then the domain is
//! squared `k_r` times, which is emit-time and free. A round that has a
//! successor absorbs its root, draws `z0`, refuses an in-domain `z0`, absorbs
//! `y0`, spends the OOD nonce, draws `gamma`, folds `gamma·y0` into the claim,
//! spends the QUERY nonce, and opens `Q` queries against both trees. The last
//! round absorbs `final_value` instead, spends only the query nonce, and opens
//! `Q` queries against one tree — `verify_final` has no successor
//! (`whir_chain.rs:1125-1141`). That is why a uniformly ground chain has
//! `3R − 1` grinds.
//!
//! A grind of zero bits is not emitted at all. Which nonces the ARENA carries
//! is the config's [`NonceLayout`]: three a round under `Three` (today's
//! format, the unspent ones hinted and never read), only the spent ones under
//! `Spent`. P2 grinds before the queries alone (`GrindBits::query_only`) under
//! `Spent`, so a round carries ONE nonce word and an unspent nonce has no word
//! to be set in: [`ChainShape::carries`].
//!
//! # ★ The out-of-domain squarings are SHARED, and exactly
//!
//! `require_out_of_domain` squares `z0` once per bit of the successor domain
//! (`:93-96`) and `ood_point` keeps `z0^(2^j)` for `j < num_vars − bound`
//! (`:72-81`). Those are the same chain of squarings, and the second is a
//! PREFIX of the first: `bound_r` variables are bound after round `r`, the
//! successor domain is `2^(num_vars + 2 − bound_r)`, so the domain check needs
//! exactly two more squarings than the point does — always, at every round and
//! every stack height. One chain of `D_{r+1}` multiplies serves both. Computing
//! them apart would cost `2·D_{r+1} − 2`, which at `S = 25` is 156 multiplies a
//! chain against 78.
//!
//! # ★ The successor slot is a MUX, and it is not free
//!
//! `leaf_and_slot` splits the query into a leaf index and a slot
//! (`whir_commit.rs:119-121`); both bounds are powers of two, so the split is a
//! partition of the `BitDec`'s bits and costs nothing. But `nxt.values[slot]`
//! (`whir_round.rs:160`) then selects one of `2^k` extension values by the high
//! bits, which is `2^k − 1` `Select` rows a query a round. At `k = 4`, `Q =
//! 112` and six successor rounds that is 8,400 rows a chain. The slot is always
//! in range — `slot < 2^{k_{r+1}}` follows from `q < 2^{D_{r+1}}` — so there is
//! no out-of-range branch to emit, which is the host's `QueryOutOfRange` made
//! unreachable rather than checked.
//!
//! # ⚠ The tail divides, and must
//!
//! The host computes `required = claim · weight⁻¹` and rejects a zero weight
//! with `DegenerateEvaluationPoint` (`:1095-1102`). Asserting
//! `final_value · weight == claim` instead would be one row cheaper and
//! strictly WEAKER: it accepts every `final_value` when `weight` and `claim`
//! are both zero, where the host rejects. So the tail inverts —
//! `div(one, weight)` has no satisfying assignment at zero, which IS the
//! refusal — and then compares.
//!
//! # What is emit-time, and therefore has no runtime check
//!
//! The host's shape rejections (`proof.rounds.len() != schedule.len()`,
//! `round.sumcheck.len() != k`, the base-versus-extension opening variant at
//! `:983`, `openings.current.len() != num_queries`) are all properties of the
//! PROGRAM here: the emitter reads a fixed number of wires at fixed offsets, so
//! a proof of another shape has no way to be supplied. That is the
//! `epoch_verify.rs:171-179` idiom — the absence of a second value rather than
//! an assert somebody could forget.

use multilinear::stacked_eval::index_chains;
use multilinear::whir::Domain;
use multilinear::whir_chain::{
    ChainConfig, ChainProof, ChainRound, GroupFold, LeafOrder, MAX_INDEX_POLYS, NonceLayout,
    Round0Trees, RoundForm, RoundOpenings, check_round_form, check_round_form_union, index_vars,
};

#[cfg(any(test, feature = "blake2b-256", feature = "blake2b-320"))]
use crate::tables::types::FEE;
use crate::tables::types::{FE, GoldilocksExtension, GoldilocksField};
use stark::config::Commitment;

use super::builder::{Bit, Ext, Felt, LfmBuilder};
use super::edsl::{WrapDigest, WrapHash};
#[cfg(any(test, feature = "blake2b-256", feature = "blake2b-320"))]
use super::whir_fold::RoundFold;
use super::whir_fold::{fold_coset_rows_lean, lean_prepare_rows};
#[cfg(any(test, feature = "blake2b-256", feature = "blake2b-320"))]
use super::whir_open::{BlockValues, CapCells, TreeAuth};
use super::whir_open::{
    RootLanes, cap_check_perms, cap_check_rows, verify_opening_perms_capped,
    verify_opening_rows_capped,
};
#[cfg(any(test, feature = "blake2b-256", feature = "blake2b-320"))]
use super::whir_poly::{emit_eq_eval, emit_sumcheck_round};
use super::whir_poly::{eq_eval_rows_again, sumcheck_round_rows};
#[cfg(any(test, feature = "blake2b-256", feature = "blake2b-320"))]
use super::whir_transcript::emit_grind_check;
use super::whir_transcript::{COORDINATES_PER_EXT, SpongeEntry, SpongeSchedule, WhirTranscript};
use super::word::{LfmWord, ext_word};

/// The degree the weight raises the plain `f` term to (`whir_chain.rs:991`).
pub(crate) const SUMCHECK_DEGREE: usize = 2;

/// One query's opening against one tree: the block, and its authentication
/// path ([`kc_body::open::QueryOpening`]).
pub type QueryOpening<'a> = kc_body::open::QueryOpening<'a, LfmBuilder>;

/// A round's nonce wires, one per slot the arena carries
/// ([`ChainShape::carries`]). A slot is read only when its grind spends bits,
/// and every such slot is carried, so `None` is a slot nothing reads. Under
/// [`NonceLayout::Three`] all three are hinted and the unspent ones (zero bits,
/// and the out-of-domain one on the last round) are not read.
/// ([`kc_body::chain::RoundNonces`]).
pub type RoundNonces = kc_body::chain::RoundNonces<Felt>;

/// One round of the chain, as wires ([`kc_body::chain::ChainRoundWires`]): its sumcheck
/// messages, the successor's root and out-of-domain value (none on the last round), its nonces,
/// each query's current block (a grouped round 0: one a tree, query-major), the successor blocks
/// (never read under the round form), the caps this round owns (round 0's trees', or the
/// successor's when it has one) and the final round's sent polynomial.
pub type ChainRoundWires<'a> = kc_body::chain::ChainRoundWires<'a, LfmBuilder>;

/// The shape of one chain: everything the closed forms below are a function of.
///
/// Built from the same `ChainConfig::schedule` the host runs, so a change to
/// the schedule moves both sides together rather than only one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChainShape {
    /// How the recursion leaf checks this chain's queries
    /// ([`LeafQuery`]): [`LeafQuery::V1`] for every chain but a block leaf's
    /// under its format's `leaf_query`.
    pub query: LeafQuery,
    /// Variables folded in each round.
    pub schedule: Vec<usize>,
    /// `log2` of the domain each round starts at: `D_0 = num_vars +
    /// log_blowup`, then `D_{r+1} = D_r − k_r` (`ChainConfig::round_domain_logs`:
    /// under the WHIR round form `D_{r+1} = D_r − min(shrink, k_r)`).
    pub domain_log: Vec<usize>,
    pub num_vars: usize,
    /// Round 0's query count.
    pub num_queries: usize,
    /// How a round checks its successor: always [`RoundForm::Whir`] here
    /// ([`Self::new`] refuses a config with no round form). No successor is opened; each
    /// query's fold value is a claim on the successor, and the rounds query
    /// [`Self::round_queries`].
    pub form: RoundForm,
    /// Each round's query count (`ChainConfig::round_queries`, the host's
    /// own). Read through [`Self::queries`].
    pub round_queries: Vec<usize>,
    pub grind: (usize, usize, usize),
    /// Each tree's Merkle cap height (W1): tree `r` is round `r`'s current
    /// tree. From the same `ChainConfig::tree_caps` the host prover and
    /// verifier use; all zero at the default format.
    pub caps: Vec<usize>,
    /// Which nonces a round's arena words carry (P2): the config's own.
    pub nonces: NonceLayout,
    /// How a stack's polynomials are cut into chains (D-ONECHAIN, W-14): the
    /// config's own, so the emitter, the arena and the plan split a stack as
    /// the host does ([`Self::chains`]).
    pub group: GroupFold,
    /// The polynomials this chain opens: one, or a run of up to
    /// `MAX_INDEX_POLYS` under [`GroupFold::Indexed`] ([`Self::run`]), whose
    /// round 0 opens one tree each at one position set and binds `m =
    /// ⌈log2 trees⌉` index variables after its `k0` data ones.
    pub trees: usize,
    /// Where the round-0 trees put their leaves: the config's own, so round
    /// 0's walks authenticate the position the host prover placed the block
    /// at ([`walk_bits`]).
    pub leaves: LeafOrder,
    /// How many round-0 trees a run of [`Self::trees`] polynomials commits:
    /// the config's own. Under [`Round0Trees::One`] a run of two or more has
    /// ONE tree whose leaf holds every polynomial's block, end to end
    /// ([`Self::joint`]).
    pub round0: Round0Trees,
    /// Arena words one Merkle node (a root, a cap node, a path sibling)
    /// occupies: two, eight `u32` lanes (`edsl::digest_words`), the width
    /// [`push_round_words`] lays a node out in.
    pub digest_words: usize,
    /// The final-polynomial round and the variables left after it
    /// (`ChainConfig::final_round`, the config's own): that round commits no
    /// successor and checks its queries against the sent polynomial's
    /// encoding, and the rounds after it are sumchecks alone. `None` is
    /// today's chain.
    pub final_at: Option<(usize, usize)>,
}

/// How a block's recursion leaf checks a chain's queries: a verifier
/// constant (`BlockFormat::leaf_query`) the prover's arena and the leaf
/// program both follow, never read from a proof. Under the WHIR round form,
/// the only one the recursion verifier runs, both values check every round's
/// queries one by one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LeafQuery {
    /// Every round's queries opened and folded one by one.
    V1,
    /// The default; the same check as [`Self::V1`].
    #[default]
    Lean,
}

impl ChainShape {
    pub fn new(config: &ChainConfig, num_vars: usize) -> Self {
        // The host's prover and verifier refuse a round-form config whose
        // stamped target does not give its own round-0 count (a count or fold
        // set by hand after the form was stamped); no program is emitted for
        // one, whose later rounds would answer to another target.
        // Nor for a chain of more rounds than the union its counts were
        // charged (`check_round_form_union`, refused on both host sides too).
        if let Err(e) =
            check_round_form(config).and_then(|()| check_round_form_union(config, num_vars))
        {
            panic!("no chain is emitted for a config the host refuses: {e}");
        }
        let schedule = config.schedule(num_vars);
        // The host's own domains and counts: each round's domain shrinks by
        // `min(shrink, k)` a round.
        let domain_log = config.round_domain_logs(num_vars);
        debug_assert_eq!(domain_log.len(), schedule.len(), "one domain a round");
        // A config with no round form is refused by name.
        let RoundForm::Whir(_) = config.format.rounds else {
            panic!("no chain is emitted for a config with no round form");
        };
        let round_queries = config.round_queries(num_vars);
        let caps = config.tree_caps(num_vars);
        debug_assert_eq!(caps.len(), schedule.len(), "one cap height per tree");
        Self {
            query: LeafQuery::V1,
            schedule,
            domain_log,
            num_vars,
            num_queries: config.num_queries,
            form: config.format.rounds,
            round_queries,
            digest_words: super::edsl::NODE_WORDS,
            final_at: config.final_round(num_vars),
            caps,
            grind: (
                config.grind.folding as usize,
                config.grind.ood as usize,
                config.grind.query as usize,
            ),
            nonces: config.format.nonces,
            group: config.format.group,
            trees: 1,
            leaves: config.format.leaves,
            round0: config.format.round0,
        }
    }

    /// [`Self::new`] for a chain a builder under `hash` emits: both byte
    /// hashes take binary trees and two-word digests.
    pub fn for_hash(config: &ChainConfig, num_vars: usize, _hash: WrapHash) -> Self {
        Self::new(config, num_vars)
    }

    /// Whether round 0 opens ONE joint tree over the run's polynomials
    /// ([`Round0Trees::One`] and a run of two or more): a query then opens
    /// one leaf of `trees · 2^k0` values and one path.
    pub fn joint(&self) -> bool {
        self.trees >= 2 && self.round0 == Round0Trees::One
    }

    /// Values one opening of round `r`'s current tree holds: `2^k_r`, or a
    /// joint round 0's every block end to end.
    pub fn current_block(&self, r: usize) -> usize {
        let block = 1usize << self.schedule[r];
        if r == 0 && self.joint() {
            self.trees * block
        } else {
            block
        }
    }

    pub fn rounds(&self) -> usize {
        self.schedule.len()
    }

    /// ★ Round `r`'s query count: the count for the round's own rate
    /// (`ChainConfig::round_queries`, a verifier constant of the config).
    pub fn queries(&self, r: usize) -> usize {
        self.round_queries[r]
    }

    /// `log2` of how much round `r`'s domain shrinks into its successor's:
    /// `min(shrink, k_r)` (`ChainConfig::shrink_of`).
    pub fn shrink(&self, r: usize) -> usize {
        match self.form {
            RoundForm::Whir(w) => w.shrink().min(self.schedule[r]),
            RoundForm::Unset => unreachable!("ChainShape::new refuses a config with no round form"),
        }
    }

    /// Whether round `r` owns its current tree, whose first opening then
    /// carries the tree's cap: round 0 and every queried round.
    pub fn owns_current(&self, r: usize) -> bool {
        r == 0 || self.queried(r)
    }

    /// The chains a stack of `num_polys` polynomials is opened by, each a range
    /// of its polynomials: the host's own split (`stacked_eval::index_chains`,
    /// REV-B2-JUDGE B2-1), which the emitter, the arena and the plan all cut by.
    pub fn chains(&self, num_polys: usize) -> Vec<std::ops::Range<usize>> {
        index_chains(num_polys, self.group)
    }

    /// This shape for a chain over `trees` polynomials, a run of
    /// [`Self::chains`]: the folds, trees, caps and `Q` stay the
    /// per-polynomial chain's, and round 0 carries the index (REV-B2-JUDGE J1).
    pub fn run(&self, trees: usize) -> Self {
        assert_eq!(self.trees, 1, "a run is cut from a per-polynomial shape");
        assert!(
            (1..=MAX_INDEX_POLYS).contains(&trees)
                && (trees == 1 || self.group == GroupFold::Indexed),
            "a run of {trees} polynomials under {:?}",
            self.group
        );
        // Lemma B's virtual domain `H_{n+m+lb}` must exist (REV-B2-JUDGE B1-1):
        // the host refuses such a config before reading, and no program for
        // one is emitted.
        let two_adicity =
            <GoldilocksField as math::field::traits::IsFFTField>::TWO_ADICITY as usize;
        assert!(
            self.domain_log[0] + index_vars(trees) <= two_adicity,
            "a run of {trees} over 2^{} has no virtual domain",
            self.domain_log[0]
        );
        Self {
            trees,
            ..self.clone()
        }
    }

    /// `m`: the index variables round 0 binds after its data ones (0 for one
    /// polynomial, today's chain).
    pub fn index_vars(&self) -> usize {
        index_vars(self.trees)
    }

    /// Sumcheck messages round `r` carries: its folds, and at round 0 the `m`
    /// index rounds after them (`k0 + m`, `ChainConfig::index_schedule`).
    pub fn messages(&self, r: usize) -> usize {
        self.schedule[r] + if r == 0 { self.index_vars() } else { 0 }
    }

    /// The trees round `r` opens at each query position: the run's at round 0
    /// (one when they are joint), the one successor after it.
    pub fn trees_at(&self, r: usize) -> usize {
        if r == 0 && !self.joint() {
            self.trees
        } else {
            1
        }
    }

    /// Which of round `r`'s nonce slots (folding, out-of-domain, query) have an
    /// arena word: all three under [`NonceLayout::Three`], the spent ones
    /// under [`NonceLayout::Spent`], a grind of nonzero bits and the
    /// out-of-domain one only where the round has a successor.
    ///
    /// ★ The one place the nonce layout is written: the arena's word count,
    /// the hints that read it and the words that fill it all take it from here.
    pub fn carries(&self, r: usize) -> [bool; 3] {
        let (folding, ood, query) = self.grind;
        match self.nonces {
            NonceLayout::Three => [true; 3],
            NonceLayout::Spent => [
                folding > 0,
                ood > 0 && self.next_depth(r).is_some(),
                query > 0 && self.queried(r),
            ],
        }
    }

    /// Whether round `r` opens its current tree at queries: every round of
    /// today's chain, and under a final polynomial the rounds up to the final
    /// one (the rounds after it are sumchecks alone).
    pub fn queried(&self, r: usize) -> bool {
        self.final_at.is_none_or(|(f, _)| r <= f)
    }

    /// Whether round `r` is the final-polynomial round ([`Self::final_at`]),
    /// and the variables the sent polynomial has.
    pub fn final_vars_at(&self, r: usize) -> Option<usize> {
        self.final_at.filter(|&(f, _)| f == r).map(|(_, rem)| rem)
    }

    /// The current tree's depth at round `r`: its leaves are the round's domain
    /// folded by that round's `k`.
    pub fn current_depth(&self, r: usize) -> usize {
        self.domain_log[r] - self.schedule[r]
    }

    /// The successor tree's depth at round `r`, which is the NEXT round's
    /// current depth. Only rounds before the last have one.
    pub fn next_depth(&self, r: usize) -> Option<usize> {
        // A final-polynomial round and the sumchecks after it commit nothing.
        (r + 1 < self.rounds() && self.final_at.is_none_or(|(f, _)| r < f))
            .then(|| self.current_depth(r + 1))
    }

    /// Round `r`'s current tree's cap height. ⚠ [`current_depth`](Self::current_depth)
    /// stays the index-bit count; the sibling count is
    /// [`current_path`](Self::current_path).
    pub fn current_cap(&self, r: usize) -> usize {
        self.caps[r]
    }

    /// Siblings on a path to round `r`'s current tree's cap.
    pub fn current_path(&self, r: usize) -> usize {
        self.path_words(self.current_depth(r), self.caps[r])
    }

    /// Sibling words one opening's path to a height-`c` cap carries in a tree
    /// of `depth` index bits: `depth − c`.
    pub fn path_words(&self, depth: usize, c: usize) -> usize {
        depth - c
    }

    /// Words a height-`c` cap occupies: `2^c`; none uncapped.
    pub fn cap_words(&self, _depth: usize, c: usize) -> usize {
        match c {
            0 => 0,
            _ => 1usize << c,
        }
    }

    /// Permutations one opening of `felts` felts costs against a height-`c`
    /// cap of a tree of `depth` index bits: the leaf's blocks and a node a
    /// walked level.
    pub fn opening_perms(&self, felts: usize, depth: usize, c: usize) -> usize {
        verify_opening_perms_capped(felts, depth, c)
    }

    /// Permutations a height-`c` cap costs up to its root, once a tree.
    pub fn cap_perms(&self, _depth: usize, c: usize) -> usize {
        match c {
            0 => 0,
            _ => cap_check_perms(c),
        }
    }

    /// The successor tree's cap height at round `r`.
    pub fn next_cap(&self, r: usize) -> Option<usize> {
        (r + 1 < self.rounds()).then(|| self.caps[r + 1])
    }

    /// Felts in round `r`'s current block: one per value in round 0, where the
    /// codeword is still base-field, and `EXT_DEGREE` (3, or 4 under `ext4`) after.
    pub fn current_felts(&self, r: usize) -> usize {
        let values = self.current_block(r);
        if r == 0 {
            values
        } else {
            crate::tables::types::EXT_DEGREE * values
        }
    }

    /// Variables bound after round `r`, the index ones included (round 0 binds
    /// them).
    pub fn bound(&self, r: usize) -> usize {
        self.schedule[..=r].iter().sum::<usize>() + self.index_vars()
    }

    /// Variables the chain binds in all: the polynomial's and the index's.
    pub fn chain_vars(&self) -> usize {
        self.num_vars + self.index_vars()
    }
}

/// PERMUTATIONS one chain costs in its query phase and its openings — the term
/// the wrap's cost is dominated by, and a function of the tree depths and block
/// widths alone.
///
/// The transcript's own permutations are NOT in this: they depend on the
/// sponge's buffer at each squeeze, which is a schedule and not a shape, and
/// mixing the two would make a form that no longer says where its cost is.
/// They are [`chain_schedule_perms`], and the grinds' two-apiece are
/// [`chain_grind_perms`]; [`chain_perms`] is the sum of the three.
pub fn chain_opening_perms(shape: &ChainShape) -> usize {
    // Each round opens its current tree alone, at its own count of queries.
    let mut by_round = 0;
    for r in 0..shape.rounds() {
        if !shape.queried(r) {
            continue;
        }
        let current = shape.opening_perms(
            shape.current_felts(r),
            shape.current_depth(r),
            shape.caps[r],
        );
        by_round += shape.queries(r) * shape.trees_at(r) * current;
    }
    by_round + chain_cap_perms(shape)
}

/// PERMUTATIONS the chain's cap checks cost: each capped tree's cap hashed up
/// to its root once, `2^c − 1` parents (a grouped round 0's trees each). Zero
/// at the default. Part of [`chain_opening_perms`], stated apart so the
/// per-tree term is visible.
pub fn chain_cap_perms(shape: &ChainShape) -> usize {
    (0..shape.rounds())
        .filter(|&r| shape.queried(r))
        .map(|r| shape.trees_at(r) * shape.cap_perms(shape.current_depth(r), shape.caps[r]))
        .sum()
}

/// INSTRUCTIONS one chain's query phase costs: per round, per query, the two
/// openings, the fold, the successor slot's mux and the assert that closes it.
///
/// Under the round form a round with a successor opens its current tree alone
/// at its own count of queries, and each query's fold value becomes a shift
/// claim: the position's point `y = ω^q` (a `Select` and a `Mul` a bit), its
/// squarings up to the successor's variables, and the claim's `MulAdd`; the
/// round's `γ` is one `Pack` and its powers one `Mul` a query after the first. The claims' `eq`s
/// are the tail's ([`chain_fixed_rows`]).
pub fn chain_query_rows(shape: &ChainShape) -> usize {
    let mut per_round = 0;
    for r in 0..shape.rounds() {
        if !shape.queried(r) {
            continue;
        }
        let felts = shape.current_felts(r);
        let unpacks = if r == 0 {
            0
        } else {
            1usize << shape.schedule[r]
        };
        let depth = shape.current_depth(r);
        // The index draw, the current opening (one a tree), the trees' blocks
        // combined (a grouped round 0), and the fold.
        let mut q = 1
            + shape.trees_at(r) * verify_opening_rows_capped(felts, unpacks, depth, shape.caps[r])
            + combine_rows(shape, r)
            + fold_coset_rows_lean(1usize << shape.schedule[r], depth);
        match shape.next_depth(r) {
            Some(_) => {
                let n_next = shape.chain_vars() - shape.bound(r);
                q += 2 * depth + n_next.saturating_sub(1) + 1;
                // `γ`'s `Pack`, then its powers.
                per_round += 1 + shape.queries(r).saturating_sub(1);
            }
            // The final-polynomial round: the position's power (a `Select` and a
            // `Mul` a bit), the encoding's Horner (one `MulAdd` a coefficient)
            // and `folded == encoding`; its coefficients once a round
            // ([`emit_final_poly_phase`]).
            None if shape.final_vars_at(r).is_some() => {
                let rem = shape.final_vars_at(r).unwrap_or(0);
                q += 2 * depth + (1usize << rem) + 2;
                per_round += rem << rem.saturating_sub(1);
            }
            // `folded == final_value`.
            None => q += 2,
        }
        per_round += shape.queries(r) * q;
        // The lean fold's once-a-round `½·α`.
        per_round += lean_prepare_rows(shape.schedule[r]);
    }
    per_round
}

/// INSTRUCTIONS one chain costs OUTSIDE its query phase: the grinds' fixed
/// parts, the sumchecks, the out-of-domain chain, the claim updates, and the
/// tail.
///
/// ⚠ The grinds' `state()` hash is NOT here. It hashes whatever the sponge is
/// holding at that moment, which is a property of the schedule rather than of
/// the shape; it is in [`chain_sponge`], beside the transcript's own squeezes.
pub fn chain_fixed_rows(shape: &ChainShape) -> usize {
    let (folding, ood, query) = shape.grind;
    let mut rows = 0;
    for r in 0..shape.rounds() {
        rows += grind_fixed(folding);
        // Per sumcheck round: two absorbed evaluations (one `Unpack` each), one
        // drawn challenge (one `Pack`), and the round itself. Round 0 of a
        // grouped chain has `m` more, then its `eq(ρ, p)`s.
        rows += shape.messages(r) * (SUMCHECK_DEGREE + 1 + sumcheck_round_rows(SUMCHECK_DEGREE));
        if r == 0 {
            rows += eq_index_rows(shape.trees);
        }
        match shape.next_depth(r) {
            Some(_) => {
                // The successor's domain: round `r`'s shrunk by `min(shrink, k)`.
                let next_domain_log = shape.domain_log[r] - shape.shrink(r);
                // The successor root: one `Unpack` into four absorbed felts.
                rows += 1;
                // `z0`: one `Pack`.
                rows += 1;
                // The squaring chain, shared between the domain check and the
                // out-of-domain point, plus the `!= 1` refusal.
                rows += next_domain_log + 2;
                // `y0` absorbed, the ood grind, `gamma` drawn, the claim update.
                rows += 1 + grind_fixed(ood) + 1 + 1;
                rows += grind_fixed(query);
            }
            // The sent polynomial's values (one `Unpack` each), then the
            // query grind.
            None if shape.final_vars_at(r).is_some() => {
                rows += (1usize << shape.final_vars_at(r).unwrap_or(0)) + grind_fixed(query);
            }
            // A sumcheck after the final round.
            None if !shape.queried(r) => {}
            None => {
                // `final_value` absorbed, then the query grind.
                rows += 1 + grind_fixed(query);
            }
        }
    }
    // The tail: one `eq` and one `MulAdd` per out-of-domain claim, then the
    // inversion, the multiply and the assert.
    for r in (0..shape.rounds()).filter(|&r| shape.next_depth(r).is_some()) {
        rows += eq_eval_rows_again(shape.chain_vars() - shape.bound(r)) + 1;
    }
    rows += shift_claim_tail_rows(shape);
    rows += 1 + 1 + 2;
    // Under a final polynomial: its value at the tail's challenges (a `Sub` and
    // a `MulAdd` a fold) and the assert.
    if let Some((_, rem)) = shape.final_at {
        rows += 2 * ((1usize << rem) - 1) + 2;
    }
    // W1: each capped tree's cap check, once (its hinted words are arena
    // words, counted with the arena like every other hint).
    rows += shape
        .caps
        .iter()
        .enumerate()
        .filter(|&(r, _)| shape.queried(r))
        .map(|(r, &c)| shape.trees_at(r) * cap_check_rows(c))
        .sum::<usize>();
    rows
}

/// INSTRUCTIONS the round form's shift claims cost in the tail
/// ([`emit_shift_weight`]): `1 − α_i` and `2α_i − 1` once a challenge any claim
/// reads, then per claim over `n` variables `n` `MulAdd`s (each factor
/// `(1 − α_i) + (2α_i − 1)·y^(2^i)`), `n − 1` products and the `MulAdd` into the
/// weight.
pub fn shift_claim_tail_rows(shape: &ChainShape) -> usize {
    let rounds: Vec<usize> = (0..shape.rounds())
        .filter(|&r| shape.next_depth(r).is_some())
        .collect();
    let Some(&first) = rounds.first() else {
        return 0;
    };
    let prepared = 2 * (shape.chain_vars() - shape.bound(first));
    prepared
        + rounds
            .iter()
            .map(|&r| shape.queries(r) * 2 * (shape.chain_vars() - shape.bound(r)))
            .sum::<usize>()
}

/// INSTRUCTIONS round `r`'s query spends combining its run's blocks: one
/// extension row a value a polynomial ([`emit_combine`], the joint leaf's
/// blocks alike), none with one polynomial.
pub fn combine_rows(shape: &ChainShape, r: usize) -> usize {
    if r == 0 && shape.trees >= 2 {
        shape.trees << shape.schedule[r]
    } else {
        0
    }
}

/// INSTRUCTIONS [`emit_eq_index`] spends on `trees` slots: one `1 − ρ_i` a
/// position some slot reads as a zero bit (shared), and `m − 1` products a
/// slot; none for one polynomial.
pub fn eq_index_rows(trees: usize) -> usize {
    let m = index_vars(trees);
    let complements = (0..m)
        .filter(|&i| (0..trees).any(|p| (p >> (m - 1 - i)) & 1 == 0))
        .count();
    if m == 0 {
        0
    } else {
        complements + trees * (m - 1)
    }
}

/// A grind's rows beyond the sponge state it reads — see
/// [`super::whir_transcript::grind_check_rows`]; the state hash belongs to the
/// schedule.
const fn grind_fixed(bits: usize) -> usize {
    super::whir_transcript::grind_check_rows(bits)
}

/// PERMUTATIONS the grinds cost: two a check — one for the inner hash of
/// `PREFIX ‖ seed ‖ factor` and one for the outer hash of `inner ‖ nonce`
/// (`epoch.rs:614-640`). A check at zero bits costs none, because it is not
/// emitted at all.
///
/// The count of checks is the round structure's `3R − 1`, written as the three
/// terms it comes from so a config that grinds in only one place still reads
/// correctly.
pub fn chain_grind_perms(shape: &ChainShape) -> usize {
    let (folding, ood, query) = shape.grind;
    let rounds = shape.rounds();
    // The out-of-domain grind where a round commits a successor, the query
    // grind where it opens queries: under a final polynomial, fewer of both.
    let successors = (0..rounds)
        .filter(|&r| shape.next_depth(r).is_some())
        .count();
    let queried = (0..rounds).filter(|&r| shape.queried(r)).count();
    let checks = rounds * usize::from(folding > 0)
        + successors * usize::from(ood > 0)
        + queried * usize::from(query > 0);
    PERMS_PER_GRIND * checks
}

/// Permutations one grind check spends: its two hashes.
const PERMS_PER_GRIND: usize = 2;

/// ★ The chain's SCHEDULE: every hash its transcript performs, in order,
/// driven into a schedule the CALLER owns — so the sponge a chain leaves behind
/// is reachable, and the next leg of the same program continues from it.
///
/// This is the half of the chain's cost that the shape alone does not give,
/// because a sponge's cost is what it holds at each hash. It is derived here
/// from the round structure — the absorbs, the draws, the `state()` reads and
/// the candidates a squeeze hands out — and NOT read off [`WhirTranscript`],
/// which is a different state machine written for a different purpose.
///
/// Every absorb by the shape it comes from: `SUMCHECK_DEGREE ·
/// COORDINATES_PER_EXT` felts a sumcheck round, `DIGEST_FELTS` for a successor
/// root, `COORDINATES_PER_EXT` for `y0` or `final_value`, `NONCE_FELTS` a
/// spent grind. Every draw: one extension challenge a sumcheck round, `z0` and
/// `gamma` on a round with a successor, and `num_queries` bounded draws in the
/// query phase — which come FIRST and together, because `sample_queries` draws
/// them all before any opening is checked (`whir_round.rs:68-76`).
///
/// ⚠ **This is the one place the chain's round structure is written.** A
/// caller that needs the successor entry — `stacked_eval`'s wrapper threading
/// one sponge through every polynomial's chain — could instead replay the
/// structure beside this one, and that replay would be a second thing to keep
/// in step: the schedule's gate
/// (`whir_b3_tests::chain::a_blake3_chain_emits_its_compression_closed_form`)
/// compares THIS walk against the emitted program, and would say nothing about
/// a copy.
pub fn chain_sponge(shape: &ChainShape, sponge: &mut SpongeSchedule) {
    let (folding, ood, query) = shape.grind;

    for r in 0..shape.rounds() {
        sponge.grind(folding);
        for _ in 0..shape.messages(r) {
            sponge.absorb(SUMCHECK_DEGREE * COORDINATES_PER_EXT);
            sponge.draw_ext();
        }
        match shape.next_depth(r) {
            Some(_) => {
                sponge.absorb_root();
                sponge.draw_ext();
                sponge.absorb(COORDINATES_PER_EXT);
                sponge.grind(ood);
                sponge.draw_ext();
                sponge.grind(query);
            }
            // The final-polynomial round: the sent polynomial's values, then
            // the query grind.
            None if shape.final_vars_at(r).is_some() => {
                let rem = shape.final_vars_at(r).unwrap_or(0);
                sponge.absorb(COORDINATES_PER_EXT << rem);
                sponge.grind(query);
            }
            // A sumcheck after the final round: nothing more.
            None if !shape.queried(r) => {}
            None => {
                sponge.absorb(COORDINATES_PER_EXT);
                sponge.grind(query);
            }
        }
        if shape.queried(r) {
            for _ in 0..shape.queries(r) {
                sponge.candidate();
            }
            // The round form's `γ`, drawn after every position of a round
            // with a successor.
            if shape.next_depth(r).is_some() {
                sponge.draw_ext();
            }
        }
    }
}

/// INSTRUCTIONS the schedule costs: the `Pack`s that build each hash's words
/// and the `Unpack` a squeeze spends reading its digest.
pub fn chain_schedule_rows(shape: &ChainShape, entry: SpongeEntry) -> usize {
    let mut sponge = SpongeSchedule::new(entry);
    chain_sponge(shape, &mut sponge);
    sponge.rows()
}

/// PERMUTATIONS the schedule costs: one per BLAKE3 compression.
pub fn chain_schedule_perms(shape: &ChainShape, entry: SpongeEntry) -> usize {
    let mut sponge = SpongeSchedule::new(entry);
    chain_sponge(shape, &mut sponge);
    sponge.perms()
}

/// ★ INSTRUCTIONS one chain costs, whole: the shape half and the schedule half.
///
/// The two are pinned apart and not only as this sum, because they move
/// independently — a form that shifted work from the sponge to the arithmetic
/// at constant total would fail one of them rather than neither.
pub fn chain_rows(shape: &ChainShape, entry: SpongeEntry) -> usize {
    chain_shape_rows(shape) + chain_schedule_rows(shape, entry)
}

/// ★ PERMUTATIONS one chain costs, whole, in the THREE terms it has: the query
/// phase's openings, the grinds' two hashes each, and the transcript's own.
///
/// ⚠ Only the first was pinned before this; the sizing note's per-chain
/// permutation figure predates the other two and is not reproduced by them.
pub fn chain_perms(shape: &ChainShape, entry: SpongeEntry) -> usize {
    chain_opening_perms(shape) + chain_grind_perms(shape) + chain_schedule_perms(shape, entry)
}

/// ★ `whir_chain::verify_weighted`, emitted.
///
/// `weight_at` is the caller's closure, mirroring the host's `W` parameter: it
/// is handed the concatenated round challenges and returns the weight at that
/// point. `whir_chain::verify` passes `eq_eval(z, ·)`, which is
/// [`emit_eq_eval`]; a stacked chain passes
/// [`super::whir_stacked::emit_weight_at`].
///
/// Every refusal is a division with no satisfying assignment rather than a
/// branch, so a proof the host rejects has no execution here.
#[allow(clippy::too_many_arguments)]
pub fn emit_verify_weighted(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    rounds: &[ChainRoundWires<'_>],
    root: impl Into<RootLanes>,
    final_value: Ext,
    y: Ext,
    shape: &ChainShape,
    domain: &Domain<GoldilocksField>,
    weight_at: impl FnOnce(&mut LfmBuilder, &[Ext]) -> Ext,
) {
    let _cs = super::builder::census_hook::Scope::new("emit_verify_weighted");
    assert_eq!(
        shape.trees, 1,
        "a chain over one polynomial; a run of several is emit_verify_grouped's"
    );
    emit_chain(
        b,
        transcript,
        rounds,
        &[root.into()],
        final_value,
        y,
        shape,
        domain,
        |b, at, _| weight_at(b, at),
    );
}

/// ★ `whir_chain::verify_grouped`, emitted: ONE chain over a run of
/// `shape.trees` stacked polynomials ([`GroupFold::Indexed`], D-ONECHAIN
/// §2.7), each committed under its own root in `roots`, in slot order.
///
/// Round 0 runs `k0 + m` sumcheck rounds, the `m` index challenges `ρ` last;
/// at each query position it opens EVERY tree at the one drawn index, combines
/// the blocks as `Σ_p eq(ρ, p)·block_p` and folds that as today's `2^k0`
/// block. Every later round is [`emit_verify_weighted`]'s.
///
/// `weight_at` is handed the chain's `n + m` challenges in binding order and
/// the run's `eq(ρ, p)`s, `p < trees` ([`emit_eq_index`]): the one evaluation
/// the combine reads too, from the sampled `ρ` wires. An absent slot `p ≥
/// trees` has no `eq`, no block and no hint wire.
#[allow(clippy::too_many_arguments)]
pub fn emit_verify_grouped(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    rounds: &[ChainRoundWires<'_>],
    roots: &[RootLanes],
    final_value: Ext,
    y: Ext,
    shape: &ChainShape,
    domain: &Domain<GoldilocksField>,
    weight_at: impl FnOnce(&mut LfmBuilder, &[Ext], &[Ext]) -> Ext,
) {
    let _cs = super::builder::census_hook::Scope::new("emit_verify_grouped");
    assert!(
        shape.trees >= 2,
        "a run of one polynomial is emit_verify_weighted's"
    );
    emit_chain(
        b,
        transcript,
        rounds,
        roots,
        final_value,
        y,
        shape,
        domain,
        weight_at,
    );
}

/// [`emit_verify_weighted`] and [`emit_verify_grouped`]: one chain over
/// `roots.len() = shape.trees` polynomials. At one polynomial every row it
/// emits, and their order, are [`emit_verify_weighted`]'s as they were. The
/// value-blind body's ([`kc_body::chain::emit_chain`]) over the chain's plan
/// ([`chain_plan`]: its structure and domain constants, left to the pool);
/// the 160-bit suite (BLAKE2b) keeps the emitter's own form.
#[allow(clippy::too_many_arguments)]
fn emit_chain(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    rounds: &[ChainRoundWires<'_>],
    roots: &[RootLanes],
    final_value: Ext,
    y: Ext,
    shape: &ChainShape,
    domain: &Domain<GoldilocksField>,
    weight_at: impl FnOnce(&mut LfmBuilder, &[Ext], &[Ext]) -> Ext,
) {
    // A BLAKE2b suite outside design B's 160-bit build keeps the pre-port form
    // ([`super::kc_adapter::KC_BODY_HASH_OK`]).
    #[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
    if !super::kc_adapter::KC_BODY_HASH_OK {
        return legacy_emit_chain(
            b,
            transcript,
            rounds,
            roots,
            final_value,
            y,
            shape,
            domain,
            weight_at,
        );
    }
    {
        let plan = chain_plan(b, shape, domain);
        let roots: Vec<kc_body::open::RootLanes<Felt>> = roots.iter().map(root_words).collect();
        kc_body::chain::emit_chain(
            b,
            transcript,
            &mut ChainHooks,
            &plan,
            rounds,
            &roots,
            final_value,
            y,
            weight_at,
        );
    }
}

/// A root's words of lanes (the build's node width).
fn root_words(root: &RootLanes) -> kc_body::open::RootLanes<Felt> {
    let w = root.words();
    assert_eq!(
        w.len(),
        super::kc_adapter::KC_NODE_WORDS,
        "a root is the build's node width"
    );
    w.to_vec()
}

/// The value-blind chain's plan ([`kc_body::chain::ChainPlan`]): each round's structure from
/// `shape`, and its domain constants from `domain` stepped as the host steps it (folded `k`
/// times, or shrunk into the successor's), each constant left to the pool. The cap check's
/// lowering and the joint leaf's prefix are the builder's and the shape's.
pub(crate) fn chain_plan(
    b: &LfmBuilder,
    shape: &ChainShape,
    domain: &Domain<GoldilocksField>,
) -> kc_body::chain::ChainPlan<FE> {
    use kc_body::ConstUse::Pool;
    use kc_body::chain::{RoundConsts, RoundPlan};
    let n = shape.rounds();
    let mut rounds = Vec::with_capacity(n);
    let mut consts = Vec::with_capacity(n);
    let mut current = domain.clone();
    for r in 0..n {
        let k = shape.schedule[r];
        let mut next = current.clone();
        for _ in 0..k {
            next = next
                .squared()
                .expect("the schedule never folds past the domain");
        }
        let successor = {
            let mut d = current.clone();
            for _ in 0..shape.shrink(r) {
                d = d
                    .squared()
                    .expect("the schedule never shrinks past the domain");
            }
            d
        };
        let depth = shape.current_depth(r);
        let queried = shape.queried(r);
        let final_vars = shape.final_vars_at(r);
        let has_next = shape.next_depth(r).is_some();
        rounds.push(RoundPlan {
            k,
            messages: shape.messages(r),
            queried,
            final_vars,
            has_next,
            depth,
            trees: shape.trees_at(r),
            queries: shape.queries(r),
            cap: shape.caps[r],
            reversed_walk: r == 0 && shape.leaves == LeafOrder::Coset,
        });
        let points = has_next || final_vars.is_some();
        if queried && has_next {
            assert_eq!(
                next.log_size(),
                depth,
                "round {r}: the queries' points live on the folded domain"
            );
        }
        consts.push(if queried {
            RoundConsts {
                fold_factors: super::whir_fold::fold_point_factors(&current, depth)
                    .into_iter()
                    .map(Pool)
                    .collect(),
                fold_strides: super::whir_fold::coset_strides(&current, k)
                    .map(Pool)
                    .collect(),
                point_factors: if points {
                    let omega = *next.generator();
                    (0..depth).map(|i| Pool(omega.pow(1u64 << i))).collect()
                } else {
                    Vec::new()
                },
                successor_log: successor.log_size(),
            }
        } else {
            RoundConsts {
                fold_factors: Vec::new(),
                fold_strides: Vec::new(),
                point_factors: Vec::new(),
                successor_log: successor.log_size(),
            }
        });
        current = if !queried || final_vars.is_some() {
            next
        } else {
            successor
        };
    }
    let joint = shape.joint().then(|| {
        assert_eq!(
            b.wrap_hash(),
            WrapHash::Blake3,
            "a joint leaf hashes under the BLAKE3 leaf"
        );
        let per_block = 1usize << shape.schedule[0];
        kc_body::open::JointLeaf {
            blocks: shape.trees,
            per_block,
            midstate: crypto::merkle_tree::backends::blake3_joint::joint_leaf_midstate(
                shape.trees as u64,
                per_block as u64,
                super::whir_open::BYTES_PER_BASE as u64,
            ),
            prefix: super::whir_open::b2_joint_prefix_halves(shape.trees, per_block),
        }
    });
    kc_body::chain::ChainPlan {
        rounds,
        consts,
        trees: shape.trees,
        index_vars: shape.index_vars(),
        chain_vars: shape.chain_vars(),
        grind: shape.grind,
        ext_degree: crate::tables::types::EXT_DEGREE,
        cap_mode: match super::merkle_cap::mode(b) {
            super::merkle_cap::CapMux::Plain => kc_body::open::CapMode::Plain,
            super::merkle_cap::CapMux::Packed => kc_body::open::CapMode::Packed,
            super::merkle_cap::CapMux::Indexed => kc_body::open::CapMode::Indexed,
        },
        joint,
        one: Pool(FE::one()),
    }
}

/// The chain's test hooks at their places in the value-blind body
/// ([`kc_body::chain::ChainProbe`]): [`onechain_steps`], [`chain_draws`] and the census notes,
/// recording only, nothing outside test builds.
pub(crate) struct ChainHooks;

impl kc_body::chain::ChainProbe<LfmBuilder> for ChainHooks {
    #[inline(always)]
    fn step(&mut self, _b: &LfmBuilder, _step: kc_body::chain::Step) {
        #[cfg(test)]
        {
            use kc_body::chain::Step as S;
            use onechain_steps::Step;
            match _step {
                S::Opening { tree: 0, .. } => {
                    qtime::start();
                    if super::builder::census_hook::ptime::ON
                        .load(std::sync::atomic::Ordering::Relaxed)
                    {
                        super::builder::census_hook::ptime::query_start();
                    }
                }
                S::QueryEnd { .. } => {
                    qtime::end();
                    if super::builder::census_hook::ptime::ON
                        .load(std::sync::atomic::Ordering::Relaxed)
                    {
                        super::builder::census_hook::ptime::query_end();
                    }
                    return;
                }
                _ => {}
            }
            let step = match _step {
                S::Chain { poly } => Step::Chain(poly),
                S::QueryEnd { .. } => return,
                S::RootCaps => Step::RootCaps,
                S::Sumcheck { round } => Step::Sumcheck { round },
                S::Ood { round } => Step::Ood { round },
                S::Opening { round, query, tree } => Step::Opening { round, query, tree },
                S::Fold { round, query } => Step::Fold { round, query },
                S::Final => Step::Final,
            };
            onechain_steps::mark(_b, step);
        }
    }
    #[inline(always)]
    fn ext(&mut self, _e: Ext) {
        #[cfg(test)]
        chain_draws::ext(_e);
    }
    #[inline(always)]
    fn index(&mut self, _bits: &[Bit]) {
        #[cfg(test)]
        chain_draws::index(_bits);
    }
    #[inline(always)]
    fn ood_domain(&mut self, _log_size: usize) {
        #[cfg(test)]
        chain_draws::ood_domain(_log_size);
    }
    #[inline(always)]
    fn closing(&mut self, _claim: Ext, _weight: Ext) {
        #[cfg(test)]
        chain_draws::closing(_claim, _weight);
    }
    #[inline(always)]
    fn shift_claims(&mut self, r: usize, queries: usize, depth: usize, next: usize, vars: usize) {
        super::builder::census_hook::note(|| {
            format!("shift r{r} q{queries} depth{depth} next{next} vars{vars}")
        });
    }
    #[inline(always)]
    fn shift_weight(&mut self, shift: &[(Ext, Vec<Felt>, usize)], alphas: usize) {
        if let Some(first) = shift.iter().map(|(_, _, bound)| *bound).min() {
            super::builder::census_hook::note(|| {
                let points: Vec<usize> = shift.iter().map(|(_, p, _)| p.len()).collect();
                format!(
                    "shiftw claims{} first{first} alphas{alphas} points{points:?}",
                    shift.len()
                )
            });
        }
    }
}

/// The pre-port emitter: the 160-bit suite's (BLAKE2b) form, and the stage-2 test oracle.
#[cfg(any(test, feature = "blake2b-256", feature = "blake2b-320"))]
#[allow(clippy::too_many_arguments)]
fn legacy_emit_chain(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    rounds: &[ChainRoundWires<'_>],
    roots: &[RootLanes],
    final_value: Ext,
    y: Ext,
    shape: &ChainShape,
    domain: &Domain<GoldilocksField>,
    weight_at: impl FnOnce(&mut LfmBuilder, &[Ext], &[Ext]) -> Ext,
) {
    let _cs = super::builder::census_hook::Scope::new("emit_chain");
    assert_eq!(
        rounds.len(),
        shape.rounds(),
        "one set of wires per scheduled round"
    );
    assert_eq!(roots.len(), shape.trees_at(0), "one root per round-0 tree");
    let one = b.ext_const(&FEE::one());
    let (grind_folding, grind_ood, grind_query) = shape.grind;

    let mut claim = y;
    let mut alphas: Vec<Ext> = Vec::with_capacity(shape.chain_vars());
    // Round 0's trees: each one's cap (when it has one) is authenticated
    // against its root here, once; every later tree where its root is absorbed.
    // Tree `p` is checked against `roots[p]` alone, by its position.
    let depth0 = shape.current_depth(0);
    let cap_words = shape.cap_words(depth0, shape.caps[0]);
    assert_eq!(
        rounds[0].current_cap.len(),
        shape.trees_at(0) * cap_words,
        "one cap a round-0 tree"
    );
    #[cfg(test)]
    onechain_steps::mark(b, onechain_steps::Step::RootCaps);
    let mut current_trees: Vec<TreeAuth> = roots
        .iter()
        .enumerate()
        .map(|(p, lanes)| {
            tree_auth(
                b,
                shape.caps[0],
                &rounds[0].current_cap[p * cap_words..(p + 1) * cap_words],
                lanes,
            )
        })
        .collect();
    let mut current_domain = domain.clone();
    // Each out-of-domain claim: its batching weight, its point, and how many
    // variables were bound when it entered.
    let mut ood: Vec<(Ext, Vec<Ext>, usize)> = Vec::new();
    // The run's `eq(ρ, p)`s, once round 0 has drawn `ρ`; none for one tree.
    let mut eqs: Vec<Ext> = Vec::new();
    // Under a final polynomial: the values it was sent as, and the challenges
    // of the sumchecks after it, where it is evaluated for `f(α)`.
    let mut final_sent: Option<&[Ext]> = None;
    let mut tail_alphas: Vec<Ext> = Vec::new();
    // Under the round form, each query's shift claim: its `γ^{j+1}`, its point
    // `pow(y_j)` (base felts) and how many variables were bound when it
    // entered — the out-of-domain claims' bookkeeping, a query at a time.
    let mut shift: Vec<(Ext, Vec<Felt>, usize)> = Vec::new();

    for (r, round) in rounds.iter().enumerate() {
        let k = shape.schedule[r];
        let sent = shape.messages(r);
        assert_eq!(
            round.sumcheck.len(),
            sent,
            "round {r} carries {sent} sumcheck messages"
        );

        #[cfg(test)]
        onechain_steps::mark(b, onechain_steps::Step::Sumcheck { round: r });
        emit_spent_grind(b, transcript, grind_folding, round.nonces.folding);

        // The sumcheck, interleaved: a round's challenge is drawn only after
        // its evaluations are absorbed, which is the order `verify_rounds`
        // takes (`sumcheck.rs:386-390`) and the seam the round primitive was
        // left with.
        let mut point = Vec::with_capacity(sent);
        for evaluations in round.sumcheck {
            assert_eq!(evaluations.len(), SUMCHECK_DEGREE);
            for e in evaluations {
                transcript.absorb_ext(b, *e);
            }
            let challenge = transcript.sample_ext(b);
            #[cfg(test)]
            chain_draws::ext(challenge);
            claim = emit_sumcheck_round(b, claim, evaluations, challenge);
            point.push(challenge);
        }
        // A grouped round 0 bound its index LAST: the challenges past the
        // first `k` are `ρ`, and only the first `k` fold a block.
        let (data, rho) = point.split_at(k);
        if !rho.is_empty() {
            eqs = emit_eq_index(b, rho, shape.trees, one);
        }
        // The combine reads the same `eq(ρ, p)`s the weight does.
        let combine_eqs: &[Ext] = &eqs;

        let mut next_domain = current_domain.clone();
        for _ in 0..k {
            next_domain = next_domain
                .squared()
                .expect("the schedule never folds past the domain");
        }
        // The successor's domain: round `r`'s squared `min(shrink, k)` times,
        // while the queries' points stay on the folded one (`next_domain`).
        let successor_domain = {
            let mut d = current_domain.clone();
            for _ in 0..shape.shrink(r) {
                d = d
                    .squared()
                    .expect("the schedule never shrinks past the domain");
            }
            d
        };
        let bound = alphas.len() + sent;

        #[cfg(test)]
        onechain_steps::mark(b, onechain_steps::Step::Ood { round: r });
        if !shape.queried(r) {
            // A sumcheck after the final-polynomial round: no commitment, no
            // out-of-domain point, no query; its challenges are where the sent
            // polynomial is evaluated (`whir_chain::verify`'s `tail_alphas`).
            assert!(
                round.next_root.is_none() && round.current.is_empty() && round.next.is_empty(),
                "round {r} after the final round carries no commitment and no opening"
            );
            tail_alphas.extend(point.iter().copied());
            alphas.extend(point);
            current_domain = next_domain;
            continue;
        }
        if let Some(rem) = shape.final_vars_at(r) {
            // The final-polynomial round: no successor; the sent polynomial's
            // `2^rem` values absorbed, the query grind, then every query's
            // block folds to the polynomial's encoding at its folded position.
            assert!(
                round.next_root.is_none() && round.ood_value.is_none() && round.next_cap.is_empty(),
                "the final round commits no successor"
            );
            assert_eq!(
                round.final_poly.len(),
                1usize << rem,
                "the final round sends 2^{rem} values"
            );
            for value in round.final_poly {
                transcript.absorb_ext(b, *value);
            }
            emit_spent_grind(b, transcript, grind_query, round.nonces.query);
            emit_final_poly_phase(
                b,
                transcript,
                round,
                shape,
                r,
                &current_domain,
                &next_domain,
                data,
                &current_trees,
                rem,
            );
            final_sent = Some(round.final_poly);
            alphas.extend(point);
            current_domain = next_domain;
            continue;
        }
        let next_tree = match (round.next_root, round.ood_value, shape.next_depth(r)) {
            (Some(next_root), Some(y0), Some(_)) => {
                assert_eq!(
                    next_root.len(),
                    shape.digest_words,
                    "a successor root in the chain's digest width"
                );
                let lanes = RootLanes::unpack(b, next_root);
                transcript.absorb_digest_lanes(b, lanes.words());

                let z0 = transcript.sample_ext(b);
                #[cfg(test)]
                chain_draws::ext(z0);

                // The domain check is against the SUCCESSOR's domain, which
                // the round form keeps bigger than the fold's.
                let ood_point = emit_out_of_domain_point(
                    b,
                    z0,
                    &successor_domain,
                    shape.chain_vars() - bound,
                    one,
                );

                transcript.absorb_ext(b, y0);
                emit_spent_grind(b, transcript, grind_ood, round.nonces.ood);
                let gamma = transcript.sample_ext(b);
                #[cfg(test)]
                chain_draws::ext(gamma);
                claim = b.emul_add(gamma, y0, claim);
                ood.push((gamma, ood_point, bound));

                emit_spent_grind(b, transcript, grind_query, round.nonces.query);
                // The successor's cap: carried by the successor's own round
                // (its first opening owns the tree).
                assert!(
                    round.next_cap.is_empty(),
                    "round {r} opens no successor under the round form"
                );
                let next_cap = rounds[r + 1].current_cap;
                Some(tree_auth(b, shape.caps[r + 1], next_cap, &lanes))
            }
            (None, None, None) => {
                assert!(round.next_cap.is_empty(), "the last round has no successor");
                transcript.absorb_ext(b, final_value);
                emit_spent_grind(b, transcript, grind_query, round.nonces.query);
                None
            }
            _ => panic!(
                "round {r}: a successor root and an out-of-domain value exist together, and \
                 exactly on the rounds the schedule gives a successor"
            ),
        };

        if next_tree.is_some() {
            // The round form: the current trees opened alone, each query's
            // fold value a claim on the successor.
            let folds = emit_claim_queries(
                b,
                transcript,
                round,
                shape,
                r,
                &current_domain,
                data,
                &current_trees,
                if r == 0 { combine_eqs } else { &[] },
            );
            claim = emit_shift_claims(
                b,
                transcript,
                shape,
                r,
                &next_domain,
                &folds,
                bound,
                claim,
                &mut shift,
            );
        } else {
            emit_query_phase(
                b,
                transcript,
                round,
                shape,
                r,
                &current_domain,
                data,
                &current_trees,
                if r == 0 { combine_eqs } else { &[] },
                final_value,
            );
        }

        if let Some(tree) = next_tree {
            current_trees = vec![tree];
        }
        alphas.extend(point);
        current_domain = successor_domain;
    }

    // The accumulated weight: the caller's own, plus each out-of-domain claim's
    // batched `eq` over the challenges that came after it.
    #[cfg(test)]
    onechain_steps::mark(b, onechain_steps::Step::Final);
    let mut weight = weight_at(b, &alphas, &eqs);
    for (gamma, point, bound) in &ood {
        let eq = emit_eq_eval(b, point, &alphas[*bound..]);
        weight = b.emul_add(*gamma, eq, weight);
    }
    // The round form's shift claims, each `γ^{j+1}·eq(pow(y_j), α_{bound..})`
    // as the host's final weight sums them.
    weight = emit_shift_weight(b, &shift, &alphas, weight, one);
    #[cfg(test)]
    chain_draws::closing(claim, weight);

    emit_final_check(b, claim, weight, final_value, one);
    // Under a final polynomial, `f(α)` is the sent polynomial's value at the
    // tail's challenges, never the prover's word alone.
    if let Some(sent) = final_sent {
        let value = emit_mle_eval(b, sent, &tail_alphas);
        b.assert_eq_ext(final_value, value);
    }
}

/// ★ The final-polynomial round's queries (`whir_chain::verify_final_against`
/// under `FinalPoly::Vars`), as REFUSALS: `Q` draws, then per query the current
/// tree's opening and its block's fold, which must equal the sent polynomial's
/// encoding at the folded position: the multilinear extension of the sent
/// `2^rem` values at `(y, y², y⁴, …)`, `y = ω^q` with `ω` the successor
/// domain's generator.
///
/// That value is a univariate polynomial in `y`: with `c` the sent values'
/// monomial coefficients (a Möbius transform, once a round) and the point's
/// first coordinate the index's top bit, the monomial of index `i` is
/// `y^bitrev(i)`. So each query is the position's power (one `Select` and one
/// `Mul` a bit) and one Horner step a coefficient.
#[cfg(any(test, feature = "blake2b-256", feature = "blake2b-320"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_final_poly_phase(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    round: &ChainRoundWires<'_>,
    shape: &ChainShape,
    r: usize,
    current_domain: &Domain<GoldilocksField>,
    next_domain: &Domain<GoldilocksField>,
    alphas: &[Ext],
    current_trees: &[TreeAuth],
    rem: usize,
) {
    let _cs = super::builder::census_hook::Scope::new("emit_final_poly_phase");
    let depth = shape.current_depth(r);
    assert!(r >= 1, "a final round folds an extension codeword");
    assert_eq!(current_trees.len(), 1, "the final round opens one tree");
    assert_eq!(round.current.len(), shape.queries(r));
    assert!(round.next.is_empty(), "the final round opens no successor");
    let queries: Vec<Vec<Bit>> = (0..shape.queries(r))
        .map(|_| transcript.sample_u64_pow2(b, depth))
        .collect();
    #[cfg(test)]
    queries.iter().for_each(|bits| chain_draws::index(bits));
    let fold = RoundFold::prepare(b, alphas);
    let coefficients = emit_power_coefficients(b, round.final_poly, rem);
    let omega = *next_domain.generator();
    let factors: Vec<FE> = (0..depth).map(|i| omega.pow(1u64 << i)).collect();
    for (q, bits) in queries.iter().enumerate() {
        let current = &round.current[q];
        #[cfg(test)]
        onechain_steps::mark(b, onechain_steps::opening(r, q, 0));
        current_trees[0].verify_opening(b, current.values, bits, current.siblings);
        #[cfg(test)]
        onechain_steps::mark(b, onechain_steps::Step::Fold { round: r, query: q });
        let folded = fold.fold(b, &block_ext(current.values), current_domain, bits);
        let y = super::edsl::pow_bits(b, bits, &factors, FE::one());
        let encoding = super::edsl::horner_ext(b, y.as_ext(), &coefficients);
        b.assert_eq_ext(folded, encoding);
    }
}

/// The monomial coefficients of the multilinear polynomial whose hypercube
/// values are `values` (`2^n` of them, `Mle` order: the first variable the
/// index's top bit), reordered so coefficient `e` is that of `y^e` on the power
/// point `(y, y², y⁴, …)`: index `i`'s monomial is `y^bitrev_n(i)`. One `Sub` a
/// value a variable (the Möbius transform).
pub fn emit_power_coefficients(b: &mut LfmBuilder, values: &[Ext], n: usize) -> Vec<Ext> {
    let _cs = super::builder::census_hook::Scope::new("emit_power_coefficients");
    assert_eq!(values.len(), 1usize << n, "2^{n} hypercube values");
    let mut c: Vec<Ext> = values.to_vec();
    for bit in 0..n {
        for i in 0..c.len() {
            if i & (1 << bit) != 0 {
                c[i] = b.esub(c[i], c[i ^ (1 << bit)]);
            }
        }
    }
    let mut by_power = c.clone();
    for (i, coefficient) in c.into_iter().enumerate() {
        let e = if n == 0 {
            0
        } else {
            i.reverse_bits() >> (usize::BITS as usize - n)
        };
        by_power[e] = coefficient;
    }
    by_power
}

/// `Mle::evaluate_at(values, point)`, emitted: the first coordinate folds the
/// halves (the index's top bit), each fold `lo + p·(hi − lo)`.
pub fn emit_mle_eval(b: &mut LfmBuilder, values: &[Ext], point: &[Ext]) -> Ext {
    kc_body::chain::emit_mle_eval(b, values, point)
}

/// Test only: where each check of a chain's emission begins, as the builder's
/// instruction index, so a refusal is named by the check holding the assert
/// that failed — the executor reports a failed `assert_eq` as `DivByZero` at
/// the address of its difference (`executor::locate_addr`), and a negative
/// test names the step against its honest twin, which executes past it.
/// Recording only: nothing is emitted, and nothing is kept outside
/// [`onechain_steps::record`].
/// piece (test only): the time spent inside query bodies (tree 0's opening to the query's end),
/// for the stripped run's share a replayed query body would skip.
#[cfg(test)]
pub(crate) mod qtime {
    use std::cell::Cell;
    use std::time::Instant;
    std::thread_local! {
        static AT: Cell<Option<Instant>> = const { Cell::new(None) };
        static NS: Cell<u128> = const { Cell::new(0) };
        static N: Cell<u64> = const { Cell::new(0) };
    }
    pub(crate) fn start() {
        AT.with(|a| {
            if a.get().is_none() {
                a.set(Some(Instant::now()));
            }
        });
    }
    pub(crate) fn end() {
        if let Some(t) = AT.with(|a| a.take()) {
            NS.with(|n| n.set(n.get() + t.elapsed().as_nanos()));
            N.with(|n| n.set(n.get() + 1));
        }
    }
    /// (ms, query bodies) since the last take; resets.
    pub(crate) fn take() -> (f64, u64) {
        AT.with(|a| a.set(None));
        (
            NS.with(|n| n.replace(0)) as f64 / 1e6,
            N.with(|n| n.replace(0)),
        )
    }
}

#[cfg(test)]
pub(crate) mod onechain_steps {
    use super::super::builder::LfmBuilder;
    use super::super::compiler::LfmProgram;
    use super::super::executor::LfmExecError;
    use super::super::instr::Instr;

    /// A check of the emitted chain, in emission order.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Step {
        /// A stacked opening's chain whose first polynomial is this begins
        /// (its roots, its claim).
        Chain(usize),
        /// A round's folding grind and sumcheck.
        Sumcheck { round: usize },
        /// A round's successor root, out-of-domain point, grinds (or the final
        /// value) and query draws.
        Ood { round: usize },
        /// Tree `tree`'s opening at a query (a grouped round 0 has several).
        Opening {
            round: usize,
            query: usize,
            tree: usize,
        },
        /// A query's combine (a grouped round 0), fold and compare.
        Fold { round: usize, query: usize },
        /// The weight and the final check.
        Final,
        /// Round 0's caps authenticated against the chain's roots (each tree's cap hashed to its
        /// root and compared with the root the verifier holds).
        RootCaps,
        /// A closing child's closing opening begins (the W-leg's closing piece, after every
        /// group): every step marked after it, to the leg's end, is the closing opening's.
        Closing,
    }

    /// [`Step::Opening`].
    pub(crate) fn opening(round: usize, query: usize, tree: usize) -> Step {
        Step::Opening { round, query, tree }
    }

    std::thread_local! {
        static MARKS: std::cell::RefCell<Option<Vec<(Step, usize)>>> =
            const { std::cell::RefCell::new(None) };
    }

    pub(crate) fn mark(b: &LfmBuilder, step: Step) {
        MARKS.with(|m| {
            if let Some(marks) = m.borrow_mut().as_mut() {
                marks.push((step, b.instrs().len()));
            }
        });
    }

    /// Runs `f` and returns the marks its emission left.
    pub(crate) fn record<R>(f: impl FnOnce() -> R) -> (R, Vec<(Step, usize)>) {
        let previous = MARKS.with(|m| m.replace(Some(Vec::new())));
        let out = f();
        let marks = MARKS.with(|m| m.replace(previous)).unwrap_or_default();
        (out, marks)
    }

    /// The instruction that wrote a `DivByZero`'s address (a failed `assert_eq`'s difference),
    /// `None` for any other refusal.
    pub(crate) fn failed_index(program: &LfmProgram, error: &LfmExecError) -> Option<usize> {
        let LfmExecError::DivByZero { addr } = error else {
            return None;
        };
        program.instrs.iter().position(|i| match i {
            Instr::BaseAlu { out, .. } | Instr::ExtAlu { out, .. } => out.0 == *addr,
            _ => false,
        })
    }

    /// The chain (by its first polynomial) and the step whose assert failed:
    /// the instruction that wrote a `DivByZero`'s address, under the last chain
    /// mark and the last step mark at or before it. `None` for any other
    /// refusal.
    pub(crate) fn failed_at(
        program: &LfmProgram,
        marks: &[(Step, usize)],
        error: &LfmExecError,
    ) -> Option<(Option<usize>, Step)> {
        let LfmExecError::DivByZero { addr } = error else {
            return None;
        };
        let index = program.instrs.iter().position(|i| match i {
            Instr::BaseAlu { out, .. } | Instr::ExtAlu { out, .. } => out.0 == *addr,
            _ => false,
        })?;
        let before = marks.iter().filter(|(_, at)| *at <= index);
        let chain = before.clone().rev().find_map(|(s, _)| match s {
            Step::Chain(c) => Some(*c),
            _ => None,
        });
        let step = before
            .rev()
            .find(|(s, _)| !matches!(s, Step::Chain(_)))
            .map(|(s, _)| *s)?;
        Some((chain, step))
    }
}

/// `eq(ρ, p)` for each slot `p < trees`, `ρ_0` against the MOST significant of
/// `p`'s bits: the host's `whir_chain::eq_index`, emitted from the sampled `ρ`
/// wires and never hinted (REV-B2-JUDGE B2-5). An absent slot `p ≥ trees` has
/// no `eq` at all. `1 − ρ_i` is emitted once a position, when a slot reads it.
pub fn emit_eq_index(b: &mut LfmBuilder, rho: &[Ext], trees: usize, one: Ext) -> Vec<Ext> {
    let m = rho.len();
    assert_eq!(
        m,
        index_vars(trees),
        "{trees} slots bind {m} index variables"
    );
    kc_body::chain::emit_eq_index(b, rho, trees, one)
}

/// `Σ_p eqs[p]·block_p`, value by value: the one `2^k0` block a grouped round
/// 0 folds (the host's `whir_round::combine_blocks`).
///
/// ★ THE BASE-LIFT PIN, PER SLOT (REV-B2-JUDGE B2-2, REV-B2-B RF-2). Each block
/// is read as EXACTLY the felt slice tree `p`'s `verify_opening` hashed — the
/// caller hands both the same [`QueryOpening`] — so its upper lanes are pinned
/// by that leaf hash's `Pack`s before the lift reads them ([`super::whir_open`]'s
/// obligation). A block not hashed by its tree has no way in.
#[cfg(any(test, feature = "blake2b-256", feature = "blake2b-320"))]
fn emit_combine(b: &mut LfmBuilder, eqs: &[Ext], blocks: &[QueryOpening<'_>]) -> Vec<Ext> {
    let _cs = super::builder::census_hook::Scope::new("emit_combine");
    assert_eq!(eqs.len(), blocks.len(), "one eq(ρ, p) a tree's block");
    let felts: Vec<&[Felt]> = blocks
        .iter()
        .map(|block| match block.values {
            BlockValues::Base(felts) => felts,
            BlockValues::Ext(_) => panic!("a grouped round 0's blocks are base-field"),
        })
        .collect();
    let width = felts[0].len();
    (0..width)
        .map(|t| {
            let mut acc = b.emul_base(eqs[0], felts[0][t]);
            for (eq, block) in eqs.iter().zip(&felts).skip(1) {
                acc = b.emul_add(*eq, block[t].as_ext(), acc);
            }
            acc
        })
        .collect()
}

/// One grind slot, emitted: [`emit_grind_check`] where the grind spends bits,
/// nothing where it does not (the host's `check_grind` reads nothing then).
///
/// A spent grind always has its nonce wire, because [`ChainShape::carries`]
/// carries every slot of nonzero bits under either layout; a missing one is a
/// wire walk that disagrees with the shape it was built from, refused here at
/// emit time rather than emitted as a grind that checks nothing.
#[cfg(any(test, feature = "blake2b-256", feature = "blake2b-320"))]
fn emit_spent_grind(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    bits: usize,
    nonce: Option<Felt>,
) {
    let _cs = super::builder::census_hook::Scope::new("emit_spent_grind");
    if bits == 0 {
        return;
    }
    let nonce = nonce.expect("a grind of nonzero bits has its nonce wire under every layout");
    emit_grind_check(b, transcript, bits as u8, nonce);
}

/// How a tree's openings are checked: against its root lanes when its cap
/// height is 0 (today's emission, unchanged), else against its cap, hinted as
/// `cap` and authenticated against the root lanes HERE — the one place a
/// tree's [`CapCells`] are made.
#[cfg(any(test, feature = "blake2b-256", feature = "blake2b-320"))]
fn tree_auth(
    b: &mut LfmBuilder,
    cap_height: usize,
    cap: &[WrapDigest],
    root_lanes: &RootLanes,
) -> TreeAuth {
    if cap_height == 0 {
        assert!(cap.is_empty(), "an uncapped tree carries no cap wires");
        TreeAuth::Root(*root_lanes)
    } else {
        assert_eq!(cap.len(), 1usize << cap_height, "a cap is 2^c digests");
        TreeAuth::Cap(CapCells::authenticate(b, cap, root_lanes.words()))
    }
}

/// ★ The out-of-domain point of a round's successor: `z0` refused inside
/// `successor_domain` ([`emit_require_out_of_domain`]) and `ood_point(z0,
/// vars)`, from ONE squaring chain. `powers[j] = z0^(2^j)`: the point takes the
/// first `vars` of them and the domain check the last, `z0^|domain|`. The
/// domain is the successor's: the fold's under `Fri`, the bigger one the round
/// form encodes it on.
pub fn emit_out_of_domain_point(
    b: &mut LfmBuilder,
    z0: Ext,
    successor_domain: &Domain<GoldilocksField>,
    vars: usize,
    one: Ext,
) -> Vec<Ext> {
    let depth = successor_domain.log_size();
    #[cfg(test)]
    chain_draws::ood_domain(depth);
    kc_body::chain::emit_out_of_domain_point(b, z0, depth, vars, one)
}

/// ★ `require_out_of_domain` (`whir_chain.rs:88-101`), emitted as a REFUSAL.
///
/// The host rejects `z0` whose `2^log_size`-th power is one, because such a
/// point lies inside the domain and constrains nothing beyond the in-domain
/// queries. Here `raised − 1` is inverted: `1/0` has no satisfying assignment,
/// so an in-domain `z0` has no execution.
///
/// ⚠ **Its own function because no honest fixture reaches it.** A transcript
/// draws an in-domain `z0` with negligible probability, so a chain-level
/// mutation that deletes this check passes every gate — measured, not assumed:
/// mutation CC removed it and all four chain tests stayed green. A refusal that
/// nothing can exercise is a check that cannot fail, and the cure is to make it
/// callable so a test can hand it the input the protocol never will.
pub fn emit_require_out_of_domain(b: &mut LfmBuilder, raised: Ext, one: Ext) {
    kc_body::chain::emit_require_out_of_domain(b, raised, one)
}

/// ★ The chain's last check: `final_value == claim · weight⁻¹`.
///
/// Inverting rather than cross-multiplying, and the difference is soundness
/// rather than taste. `final_value · weight == claim` is one row cheaper and
/// accepts EVERY `final_value` when `weight` and `claim` are both zero, where
/// the host returns `DegenerateEvaluationPoint` (`whir_chain.rs:1095-1102`).
///
/// ⚠ **Its own function for the same reason as above.** Weight and claim are
/// both zero only at a point a transcript does not produce, so mutation CD
/// replaced this with the cross-multiplied form and all four chain tests stayed
/// green. The gap is closed by calling this directly with the degenerate input.
pub fn emit_final_check(b: &mut LfmBuilder, claim: Ext, weight: Ext, final_value: Ext, one: Ext) {
    kc_body::chain::emit_final_check(b, claim, weight, final_value, one)
}

/// `whir_round::verify` and `verify_final`: draw every query position, then
/// check every opening.
///
/// The draws come first and together, because that is the order
/// `sample_queries` takes (`whir_round.rs:68-76`) and the transcript is
/// sequential — interleaving them with the openings would change every
/// challenge after the first.
///
/// ★ A grouped round 0 (`current_trees.len() ≥ 2`, `whir_round::verify_grouped`)
/// reads `round.current` query-major, one opening a tree, and ONE draw a query
/// feeds every tree's `verify_opening`, the successor's leaf and slot, and the
/// fold point (REV-B2-JUDGE B2-3): a tree opened at another position has no
/// wire to arrive on. The trees' blocks are combined with `eqs` and folded as
/// one block.
#[allow(clippy::too_many_arguments)]
#[cfg(any(test, feature = "blake2b-256", feature = "blake2b-320"))]
fn emit_query_phase(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    round: &ChainRoundWires<'_>,
    shape: &ChainShape,
    r: usize,
    current_domain: &Domain<GoldilocksField>,
    alphas: &[Ext],
    current_trees: &[TreeAuth],
    eqs: &[Ext],
    final_value: Ext,
) {
    let _cs = super::builder::census_hook::Scope::new("emit_query_phase");
    let depth = shape.current_depth(r);
    let trees = shape.trees_at(r);
    assert_eq!(current_trees.len(), trees, "round {r} opens {trees} trees");
    debug_assert!(
        current_trees
            .iter()
            .all(|t| t.cap_height() == shape.caps[r])
    );
    assert_eq!(round.current.len(), shape.queries(r) * trees);
    // A joint round 0's one leaf holds every polynomial's block.
    let joint = r == 0 && shape.joint();
    assert_eq!(
        eqs.len(),
        if r == 0 && shape.trees >= 2 {
            shape.trees
        } else {
            0
        },
        "one eq(ρ, p) a polynomial of the run"
    );
    let queries: Vec<Vec<_>> = (0..shape.queries(r))
        .map(|_| transcript.sample_u64_pow2(b, depth))
        .collect();
    #[cfg(test)]
    queries.iter().for_each(|bits| chain_draws::index(bits));
    // The current trees are walked at the block's tree position; the fold, the
    // successor's leaf and its slot read the index itself.
    let walks: Vec<std::borrow::Cow<'_, [Bit]>> = queries
        .iter()
        .map(|bits| walk_bits(shape, r, bits))
        .collect();
    // The lean fold halves the round's challenges once, here, rather
    // than once per query.
    let fold = RoundFold::prepare(b, alphas);

    for (q, bits) in queries.iter().enumerate() {
        let blocks = &round.current[q * trees..(q + 1) * trees];
        for (p, current) in blocks.iter().enumerate() {
            #[cfg(test)]
            onechain_steps::mark(b, onechain_steps::opening(r, q, p));
            if joint {
                current_trees[p].verify_joint_opening(
                    b,
                    current.values,
                    shape.trees,
                    &walks[q],
                    current.siblings,
                );
            } else {
                current_trees[p].verify_opening(b, current.values, &walks[q], current.siblings);
            }
        }
        #[cfg(test)]
        onechain_steps::mark(b, onechain_steps::Step::Fold { round: r, query: q });
        let block = folded_block(b, blocks, eqs);
        let folded = fold.fold(b, &block, current_domain, bits);
        b.assert_eq_ext(folded, final_value);
    }
}

/// ★ The round form's queries of a round that commits a successor
/// ([`RoundForm::Whir`], the host's `round_form_folds` and `verify_grouped` /
/// `verify_joint` under `GroupedEnd::Claims`): its `Q_r` draws, then per query
/// each current tree's opening at the drawn position (a grouped round 0's
/// every tree at the one draw, a joint one's one leaf) and the block — a
/// run's blocks combined — folded at the round's challenges. NO successor
/// block is read: each `(position bits, fold value)` comes back, in query
/// order, for [`emit_shift_claims`].
#[cfg(any(test, feature = "blake2b-256", feature = "blake2b-320"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_claim_queries(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    round: &ChainRoundWires<'_>,
    shape: &ChainShape,
    r: usize,
    current_domain: &Domain<GoldilocksField>,
    alphas: &[Ext],
    current_trees: &[TreeAuth],
    eqs: &[Ext],
) -> Vec<(Vec<Bit>, Ext)> {
    let _cs = super::builder::census_hook::Scope::new("emit_claim_queries");
    let depth = shape.current_depth(r);
    let trees = shape.trees_at(r);
    let count = shape.queries(r);
    assert_eq!(current_trees.len(), trees, "round {r} opens {trees} trees");
    assert_eq!(round.current.len(), count * trees);
    assert!(
        round.next.is_empty(),
        "round {r} opens no successor block under the round form"
    );
    let joint = r == 0 && shape.joint();
    let queries: Vec<Vec<Bit>> = (0..count)
        .map(|_| transcript.sample_u64_pow2(b, depth))
        .collect();
    #[cfg(test)]
    queries.iter().for_each(|bits| chain_draws::index(bits));
    let walks: Vec<std::borrow::Cow<'_, [Bit]>> = queries
        .iter()
        .map(|bits| walk_bits(shape, r, bits))
        .collect();
    let fold = RoundFold::prepare(b, alphas);
    let mut folds = Vec::with_capacity(count);
    for (q, bits) in queries.iter().enumerate() {
        let blocks = &round.current[q * trees..(q + 1) * trees];
        for (p, current) in blocks.iter().enumerate() {
            #[cfg(test)]
            onechain_steps::mark(b, onechain_steps::opening(r, q, p));
            if joint {
                current_trees[p].verify_joint_opening(
                    b,
                    current.values,
                    shape.trees,
                    &walks[q],
                    current.siblings,
                );
            } else {
                current_trees[p].verify_opening(b, current.values, &walks[q], current.siblings);
            }
        }
        #[cfg(test)]
        onechain_steps::mark(b, onechain_steps::Step::Fold { round: r, query: q });
        let block = folded_block(b, blocks, eqs);
        let folded = fold.fold(b, &block, current_domain, bits);
        folds.push((bits.clone(), folded));
    }
    folds
}

/// ★ The round form's shift claims of round `r` (the host's `round_form_round`
/// after its openings): `γ` drawn after every position, then per query `j`
/// the claim `f_{r+1}(pow(y_j)) = v_j` with `y_j = ω^{q_j}`, `ω` the FOLDED
/// domain's generator (`folded_domain`, round `r`'s squared `k_r` times) and
/// `pow(y) = (y, y², y⁴, …)` over the successor's variables: `claim +=
/// γ^{j+1}·v_j`, and `(γ^{j+1}, pow(y_j), bound)` kept for the tail's weight
/// ([`emit_shift_weight`]). A repeated position is its own claim, as on the
/// host. Returns the claim.
///
/// `y_j` is a base felt: one `Select` and one `Mul` a position bit, then one
/// `Mul` a squaring. `γ^{j+1}` is one `Mul` a query after the first.
#[cfg(any(test, feature = "blake2b-256", feature = "blake2b-320"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_shift_claims(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    shape: &ChainShape,
    r: usize,
    folded_domain: &Domain<GoldilocksField>,
    folds: &[(Vec<Bit>, Ext)],
    bound: usize,
    mut claim: Ext,
    shift: &mut Vec<(Ext, Vec<Felt>, usize)>,
) -> Ext {
    let _cs = super::builder::census_hook::Scope::new("emit_shift_claims");
    let depth = shape.current_depth(r);
    assert_eq!(
        folded_domain.log_size(),
        depth,
        "round {r}: the queries' points live on the folded domain"
    );
    let n_next = shape.chain_vars() - bound;
    assert!(n_next >= 1, "a successor has a variable left");
    super::builder::census_hook::note(|| {
        format!(
            "shift r{r} q{} depth{depth} next{n_next} vars{}",
            folds.len(),
            shape.chain_vars()
        )
    });
    let gamma = transcript.sample_ext(b);
    #[cfg(test)]
    chain_draws::ext(gamma);
    let omega = *folded_domain.generator();
    let factors: Vec<FE> = (0..depth).map(|i| omega.pow(1u64 << i)).collect();
    let mut power = gamma;
    for (j, (bits, value)) in folds.iter().enumerate() {
        if j > 0 {
            power = b.emul(power, gamma);
        }
        let y = super::edsl::pow_bits(b, bits, &factors, FE::one());
        let mut point = Vec::with_capacity(n_next);
        point.push(y);
        for i in 1..n_next {
            let squared = b.mul(point[i - 1], point[i - 1]);
            point.push(squared);
        }
        claim = b.emul_add(power, *value, claim);
        shift.push((power, point, bound));
    }
    claim
}

/// ★ The shift claims' share of the final weight: `Σ γ^{j+1}·eq(pow(y_j),
/// α_{bound..})`, added to `weight` claim by claim in the order they entered,
/// as the host's `verify_chain` sums them. A claim's point is base, so each
/// factor of its `eq` is `(1 − α_i) + (2α_i − 1)·y^(2^i)` — one `MulAdd` — with
/// `1 − α_i` and `2α_i − 1` emitted once a challenge for every claim that
/// reads it. Returns `weight` unchanged when there is no claim.
pub fn emit_shift_weight(
    b: &mut LfmBuilder,
    shift: &[(Ext, Vec<Felt>, usize)],
    alphas: &[Ext],
    weight: Ext,
    one: Ext,
) -> Ext {
    if let Some(first) = shift.iter().map(|(_, _, bound)| *bound).min() {
        super::builder::census_hook::note(|| {
            let points: Vec<usize> = shift.iter().map(|(_, p, _)| p.len()).collect();
            format!(
                "shiftw claims{} first{first} alphas{} points{points:?}",
                shift.len(),
                alphas.len()
            )
        });
    }
    kc_body::chain::emit_shift_weight(b, shift, alphas, weight, one)
}

/// Test only: every value the emitted chain draws from its transcript, in
/// draw order — each extension challenge (sumcheck, `z0`, the out-of-domain
/// `γ`, the round form's `γ`) and each query position's bits — the claim and
/// weight the tail closes on, and each domain an out-of-domain point is
/// refused inside, so a test publishes them and compares the
/// machine's stream with the host verifier's, draw for draw. Recording only:
/// nothing is emitted, and nothing is kept outside [`chain_draws::record`].
#[cfg(test)]
pub(crate) mod chain_draws {
    use super::super::builder::{Bit, Ext};

    /// One draw of the emitted chain.
    #[derive(Clone, Debug)]
    pub(crate) enum Draw {
        Ext(Ext),
        Index(Vec<Bit>),
    }

    /// What one chain's emission drew, and its closing claim and weight.
    #[derive(Clone, Debug, Default)]
    pub(crate) struct Draws {
        pub(crate) draws: Vec<Draw>,
        pub(crate) closing: Vec<(Ext, Ext)>,
        /// `log2` of each domain an out-of-domain point is refused inside.
        pub(crate) ood_domains: Vec<usize>,
    }

    std::thread_local! {
        static DRAWS: std::cell::RefCell<Option<Draws>> = const { std::cell::RefCell::new(None) };
    }

    pub(crate) fn ext(value: Ext) {
        DRAWS.with(|d| {
            if let Some(d) = d.borrow_mut().as_mut() {
                d.draws.push(Draw::Ext(value));
            }
        });
    }

    pub(crate) fn index(bits: &[Bit]) {
        DRAWS.with(|d| {
            if let Some(d) = d.borrow_mut().as_mut() {
                d.draws.push(Draw::Index(bits.to_vec()));
            }
        });
    }

    pub(crate) fn ood_domain(log_size: usize) {
        DRAWS.with(|d| {
            if let Some(d) = d.borrow_mut().as_mut() {
                d.ood_domains.push(log_size);
            }
        });
    }

    pub(crate) fn closing(claim: Ext, weight: Ext) {
        DRAWS.with(|d| {
            if let Some(d) = d.borrow_mut().as_mut() {
                d.closing.push((claim, weight));
            }
        });
    }

    /// Runs `f` and returns what its emission drew.
    pub(crate) fn record<R>(f: impl FnOnce() -> R) -> (R, Draws) {
        let previous = DRAWS.with(|d| d.replace(Some(Draws::default())));
        let out = f();
        let draws = DRAWS.with(|d| d.replace(previous)).unwrap_or_default();
        (out, draws)
    }
}

/// The bits round `r`'s current trees are walked on for a query of index bits
/// `bits` (low first): the index itself, or at round 0 under
/// [`LeafOrder::Coset`] the position the order puts the block at, the index
/// bits reversed (`LeafOrder::position`) — the same wires in the other order,
/// no row.
#[cfg(any(test, feature = "blake2b-256", feature = "blake2b-320"))]
fn walk_bits<'a>(shape: &ChainShape, r: usize, bits: &'a [Bit]) -> std::borrow::Cow<'a, [Bit]> {
    match (r, shape.leaves) {
        (0, LeafOrder::Coset) => std::borrow::Cow::Owned(bits.iter().rev().copied().collect()),
        _ => std::borrow::Cow::Borrowed(bits),
    }
}

/// The block a query folds: its one opening's values, or a grouped round 0's
/// trees' blocks combined with `eqs` ([`emit_combine`]).
#[cfg(any(test, feature = "blake2b-256", feature = "blake2b-320"))]
fn folded_block(b: &mut LfmBuilder, blocks: &[QueryOpening<'_>], eqs: &[Ext]) -> Vec<Ext> {
    match blocks {
        [one] if eqs.is_empty() => block_ext(one.values),
        // A joint round 0's one leaf: its `eqs.len()` blocks end to end.
        [one] => emit_combine_joint(b, eqs, one),
        _ => emit_combine(b, eqs, blocks),
    }
}

/// [`emit_combine`] over a joint leaf: block `p` is the leaf's `p`-th run of
/// `2^k0` values. The leaf hash pinned every felt of the leaf, so each block's
/// lift is pinned as [`emit_combine`]'s is.
#[cfg(any(test, feature = "blake2b-256", feature = "blake2b-320"))]
fn emit_combine_joint(b: &mut LfmBuilder, eqs: &[Ext], leaf: &QueryOpening<'_>) -> Vec<Ext> {
    let _cs = super::builder::census_hook::Scope::new("emit_combine_joint");
    let felts = match leaf.values {
        BlockValues::Base(felts) => felts,
        BlockValues::Ext(_) => panic!("a joint round 0's leaf is base-field"),
    };
    assert_eq!(
        felts.len() % eqs.len(),
        0,
        "a joint leaf is one block a polynomial"
    );
    let width = felts.len() / eqs.len();
    (0..width)
        .map(|t| {
            let mut acc = b.emul_base(eqs[0], felts[t]);
            for (p, eq) in eqs.iter().enumerate().skip(1) {
                acc = b.emul_add(*eq, felts[p * width + t].as_ext(), acc);
            }
            acc
        })
        .collect()
}

/// A block as extension wires. A base block's values lift for free — a base
/// cell is `(v, 0, 0, 0)` — and the lift is sound because the leaf hash pinned
/// those lanes; [`super::whir_open`]'s module doc carries that obligation.
#[cfg(any(test, feature = "blake2b-256", feature = "blake2b-320"))]
fn block_ext(values: BlockValues<'_>) -> Vec<Ext> {
    match values {
        BlockValues::Base(felts) => felts.iter().map(|f| f.as_ext()).collect(),
        BlockValues::Ext(cells) => cells.to_vec(),
    }
}

/// The half of a chain's cost that does not depend on the sponge's schedule.
///
/// The other half is [`chain_schedule_rows`] and the sum is [`chain_rows`].
pub fn chain_shape_rows(shape: &ChainShape) -> usize {
    chain_fixed_rows(shape) + chain_query_rows(shape)
}

// =============================================================================
// One chain's wires in an arena — MOVED OUT OF `whir_chain_tests` (V1g)
// =============================================================================
//
// These four were `pub(super)` inside the chain's own test module, which is
// `#[cfg(test)]`, so nothing in a production module could reach them. The
// assembled epoch verify (`whir_epoch`) is a production module that holds EIGHT
// chains plus the DECODE group's, and it has to hint their wires out of one
// arena; a second copy of this walk beside the one the chain suite gates would
// be exactly the drift the chain suite exists to prevent. So the walk moves
// here and the suite keeps gating it.
//
// Nothing about them changed but their visibility and `round_words` losing an
// `impl` block: the chain suite is the control that says so.

/// A current block's wires, in the field its round holds them in.
pub type CurrentBlock = kc_body::hint::CurrentBlock<LfmBuilder>;

/// ★ One chain's round wires, hinted and OWNED — because `ChainRoundWires`
/// borrows them.
///
/// Extracted from the chain suite's one-chain program so a caller that emits
/// SEVERAL chains in one program — `stacked_eval`'s wrapper, one chain per stacked polynomial — builds
/// them from this walk rather than from a second copy of it. The chain suite is
/// the control that the extraction moved nothing. The storage is the value-blind body's
/// ([`kc_body::hint::RoundStorage`]); a two-word digest is hinted by the body, any other width by
/// [`Self::hint_any_width`].
pub struct RoundStorage(pub(crate) kc_body::hint::RoundStorage<LfmBuilder>);

/// One chain's rounds as the body's arena layout ([`kc_body::hint::RoundWords`]): the counts
/// [`round_words`] sums, from the shape alone.
pub(crate) fn round_layout(shape: &ChainShape) -> Vec<kc_body::hint::RoundWords> {
    (0..shape.rounds())
        .map(|r| kc_body::hint::RoundWords {
            messages: shape.messages(r),
            carries: shape.carries(r),
            cap_nodes: if shape.owns_current(r) {
                shape.trees_at(r) * shape.cap_words(shape.current_depth(r), shape.caps[r])
            } else {
                0
            },
            openings: if shape.queried(r) {
                shape.queries(r) * shape.trees_at(r)
            } else {
                0
            },
            block: shape.current_block(r),
            base_block: r == 0,
            path: shape.current_path(r),
            next: shape.next_depth(r).is_some(),
            sent: shape.final_vars_at(r).map_or(0, |rem| 1usize << rem),
            node: shape.digest_words,
        })
        .collect()
}

impl RoundStorage {
    /// Words one chain's rounds occupy, which is what a caller placing several
    /// chains in one arena advances by.
    pub fn words(shape: &ChainShape) -> u32 {
        (0..shape.rounds()).map(|r| round_words(shape, r)).sum()
    }

    /// Hints every round's wires out of `arena`, starting at `base`, in the
    /// order [`push_round_words`] writes them.
    pub fn hint(
        b: &mut LfmBuilder,
        arena: super::instr::ArenaId,
        base: u32,
        shape: &ChainShape,
    ) -> Self {
        if shape.digest_words != super::kc_adapter::KC_NODE_WORDS {
            return Self::hint_any_width(b, arena, base, shape);
        }
        let mut at = super::kc_adapter::ArenaAt::new(arena, base);
        let storage = kc_body::hint::RoundStorage::hint(b, &mut at, &round_layout(shape));
        assert_eq!(
            at.at - base,
            Self::words(shape),
            "the round walk and the word count are one derivation"
        );
        Self(storage)
    }

    /// [`Self::hint`] at any digest width (the pre-port walk; a byte hash's two-word digest goes
    /// through the body).
    pub(crate) fn hint_any_width(
        b: &mut LfmBuilder,
        arena: super::instr::ArenaId,
        base: u32,
        shape: &ChainShape,
    ) -> Self {
        let mut sumchecks: Vec<Vec<Vec<Ext>>> = Vec::new();
        let mut currents: Vec<Vec<kc_body::hint::CurrentOpening<LfmBuilder>>> = Vec::new();
        let mut nexts: Vec<Vec<kc_body::hint::NextOpening<LfmBuilder>>> = Vec::new();
        let mut roots: Vec<Option<WrapDigest>> = Vec::new();
        let mut oods: Vec<Option<Ext>> = Vec::new();
        let mut nonces: Vec<RoundNonces> = Vec::new();
        let mut current_caps: Vec<Vec<WrapDigest>> = Vec::new();
        let mut next_caps: Vec<Vec<WrapDigest>> = Vec::new();
        let mut sent: Vec<Vec<Ext>> = Vec::new();

        // desc1t stage 1: the chain's words are one run of hints (the walk below emits nothing
        // between them), hinted up front and served in the same order.
        let mut hat = base;
        let pre: Vec<Ext> = b.hint_run(arena, &mut hat, Self::words(shape) as usize);
        let mut at = base;
        for r in 0..shape.rounds() {
            let next_word = |_b: &mut LfmBuilder, at: &mut u32| {
                let cell = super::builder::Cell(pre[(*at - base) as usize].0);
                *at += 1;
                cell
            };
            // One Merkle node: the shape's digest width in words.
            let next_digest = |b: &mut LfmBuilder, at: &mut u32| {
                let cells: Vec<_> = (0..shape.digest_words).map(|_| next_word(b, at)).collect();
                WrapDigest::from_cells(&cells)
            };
            // A path of `words` siblings, hinted now.
            let next_path = |b: &mut LfmBuilder, at: &mut u32, words: usize| {
                (0..words).map(|_| next_digest(b, at)).collect::<Vec<_>>()
            };
            let sumcheck: Vec<Vec<Ext>> = (0..shape.messages(r))
                .map(|_| (0..2).map(|_| next_word(b, &mut at).as_ext()).collect())
                .collect();
            // The nonces are FELTS: `append_bytes(&nonce.to_be_bytes())` is one
            // big-endian felt, which is how the grind absorbs them. One word a
            // slot the layout carries, in slot order.
            let [folding, ood_nonce, query] = shape.carries(r).map(|carried| {
                carried.then(|| {
                    let felt = Felt(pre[(at - base) as usize].0);
                    at += 1;
                    felt
                })
            });

            // W1: tree 0's cap, right after round 0's nonces (the words the
            // owner path carried after its siblings) — a grouped round 0's
            // trees' caps, in tree order. Under the round form every queried
            // round owns its tree and carries its cap here alike.
            let current_cap: Vec<WrapDigest> = if shape.owns_current(r) {
                (0..shape.trees_at(r) * shape.cap_words(shape.current_depth(r), shape.caps[r]))
                    .map(|_| next_digest(b, &mut at))
                    .collect()
            } else {
                Vec::new()
            };
            let depth = shape.current_path(r);
            // A joint round 0's leaf is every polynomial's block end to end.
            let block = shape.current_block(r);
            // ★ ROUND 0's current codeword is BASE on the host
            // (`whir_chain.rs:983`), so its block hashes ONE felt a value and
            // not three. Hinting it as extension wires would hash forty-eight
            // felts where the committer hashed sixteen and the root would never
            // match — which is exactly how this test first failed.
            // A grouped round 0: one block and path a tree, query-major.
            // After a final-polynomial round: a sumcheck alone, no opening.
            let openings = if !shape.queried(r) {
                0
            } else {
                shape.queries(r) * shape.trees_at(r)
            };
            let current: Vec<kc_body::hint::CurrentOpening<LfmBuilder>> = (0..openings)
                .map(|_| {
                    let values = if r == 0 {
                        let felts: Vec<Felt> = (0..block)
                            .map(|_| {
                                let f = Felt(pre[(at - base) as usize].0);
                                at += 1;
                                f
                            })
                            .collect();
                        CurrentBlock::Base(felts)
                    } else {
                        CurrentBlock::Ext(
                            (0..block).map(|_| next_word(b, &mut at).as_ext()).collect(),
                        )
                    };
                    let path = next_path(b, &mut at, depth);
                    (values, path)
                })
                .collect();

            let (next_root, ood_value, next, next_cap) = match shape.next_depth(r) {
                // The round form opens no successor: its root and its
                // out-of-domain value alone (the successor's round carries
                // its cap).
                Some(_) => {
                    let nr = next_digest(b, &mut at);
                    let ov = next_word(b, &mut at).as_ext();
                    (Some(nr), Some(ov), Vec::new(), Vec::new())
                }
                None => (None, None, Vec::new(), Vec::new()),
            };
            // The final-polynomial round's sent values, after its openings.
            let sent_poly: Vec<Ext> = match shape.final_vars_at(r) {
                Some(rem) => (0..1usize << rem)
                    .map(|_| next_word(b, &mut at).as_ext())
                    .collect(),
                None => Vec::new(),
            };

            sumchecks.push(sumcheck);
            currents.push(current);
            nexts.push(next);
            roots.push(next_root);
            oods.push(ood_value);
            nonces.push(RoundNonces {
                folding,
                ood: ood_nonce,
                query,
            });
            current_caps.push(current_cap);
            next_caps.push(next_cap);
            sent.push(sent_poly);
        }
        assert_eq!(
            at - base,
            Self::words(shape),
            "the round walk and the word count are one derivation"
        );

        Self(kc_body::hint::RoundStorage {
            sumchecks,
            currents,
            nexts,
            roots,
            oods,
            nonces,
            current_caps,
            next_caps,
            sent,
        })
    }

    /// The query openings, current and successor, borrowing this storage.
    #[allow(clippy::type_complexity)]
    pub fn openings(&self) -> (Vec<Vec<QueryOpening<'_>>>, Vec<Vec<QueryOpening<'_>>>) {
        self.0.openings()
    }

    /// The wires `emit_verify_weighted` takes, borrowing this storage and the
    /// openings built from it.
    pub fn wires<'a>(
        &'a self,
        current: &'a [Vec<QueryOpening<'a>>],
        next: &'a [Vec<QueryOpening<'a>>],
    ) -> Vec<ChainRoundWires<'a>> {
        self.0.wires(current, next)
    }
}

pub fn round_words(shape: &ChainShape, r: usize) -> u32 {
    // The sumcheck's two evaluations a round, the nonces the layout carries,
    // and per query the current block plus its path (to the cap, when the tree
    // has one).
    let nonces = shape.carries(r).iter().filter(|&&carried| carried).count();
    let mut n = (2 * shape.messages(r) + nonces) as u32;
    // A node (root, cap node, sibling) is the shape's digest width in words.
    let dw = shape.digest_words;
    let depth = dw * shape.current_path(r);
    let block = shape.current_block(r);
    if shape.queried(r) {
        // A grouped round 0 opens each of its trees at every query; a
        // sumcheck after a final-polynomial round opens nothing.
        n += (shape.queries(r) * shape.trees_at(r) * (block + depth)) as u32;
    }
    if shape.owns_current(r) {
        // W1: tree 0's cap words, a grouped round 0's trees' each; under the
        // round form every queried round's own.
        n += (dw * shape.trees_at(r) * shape.cap_words(shape.current_depth(r), shape.caps[r]))
            as u32;
    }
    if shape.next_depth(r).is_some() {
        // The successor root and its out-of-domain value: no successor block.
        n += (dw + 1) as u32;
    }
    // The final-polynomial round's sent values.
    if let Some(rem) = shape.final_vars_at(r) {
        n += 1u32 << rem;
    }
    n
}

/// One chain's round wires, in the order [`RoundStorage::hint`] reads them.
///
/// Split out of the chain suite's arena filler for the same reason
/// [`RoundStorage`] was split out of its program: a program holding several chains fills one arena
/// with several of these, and a second copy of the order would be a second thing
/// to keep in step with the walk that reads it.
pub fn push_round_words(
    words: &mut Vec<LfmWord>,
    shape: &ChainShape,
    proof: &ChainProof<GoldilocksField, GoldilocksExtension>,
) {
    // A proof [`try_push_round_words`] cannot lay out leaves the arena short,
    // and its length (a verifier constant) refuses it.
    let _ = try_push_round_words(words, shape, proof);
}

/// [`push_round_words`], refusing a proof whose openings do not have the
/// round form's shape; the words written before the refusal stand.
pub fn try_push_round_words(
    words: &mut Vec<LfmWord>,
    shape: &ChainShape,
    proof: &ChainProof<GoldilocksField, GoldilocksExtension>,
) -> Result<(), String> {
    if proof.rounds.len() != shape.rounds() {
        return Err(format!(
            "chain has {} rounds, expected {}",
            proof.rounds.len(),
            shape.rounds()
        ));
    }
    for (r, round) in proof.rounds.iter().enumerate() {
        for sc in &round.sumcheck {
            for e in &sc.evaluations {
                words.push(ext_word(e));
            }
        }
        // The slots the layout carries. A slot it does not carry has no word,
        // so its host field, which the host verifier requires to be 0 under
        // `Spent`, has no way into the machine.
        let nonces = [round.nonces.folding, round.nonces.ood, round.nonces.query];
        for (nonce, carried) in nonces.into_iter().zip(shape.carries(r)) {
            if carried {
                words.push([FE::from(nonce), FE::zero(), FE::zero(), FE::zero()]);
            }
        }
        // W1: round 0 owns tree 0, whose cap rides at the end of its first
        // current path; it goes to the arena here and the path goes without it.
        let current = PathSide {
            depth: shape.current_depth(r),
            cap: shape.caps[r],
            owner: shape.owns_current(r),
        };
        // A sumcheck after a final-polynomial round carries no opening, and
        // the arena none.
        if shape.queried(r) {
            check_round_form_openings(shape, round, r)?;
            push_openings(words, shape, round, current);
        }
        if shape.next_depth(r).is_some() {
            let root = round
                .next_root
                .as_ref()
                .ok_or_else(|| format!("round {r}: missing successor root"))?;
            let ood = round
                .ood_value
                .as_ref()
                .ok_or_else(|| format!("round {r}: missing out-of-domain value"))?;
            push_node(words, &root[..], shape.digest_words);
            words.push(ext_word(ood));
            // The round form opens no successor: its round carries its cap.
            continue;
        }
        // The final-polynomial round's sent polynomial: its successor slot's one
        // block (no path), as the host verifier reads it.
        if let Some(rem) = shape.final_vars_at(r) {
            let RoundOpenings::Extension(p) = &round.openings else {
                return Err(format!(
                    "final round {r}: its openings are not extension-valued"
                ));
            };
            let [sent] = p.next.as_slice() else {
                return Err(format!(
                    "final round {r}: {} successor blocks, one sent polynomial expected",
                    p.next.len()
                ));
            };
            if sent.values.len() != 1usize << rem {
                return Err(format!(
                    "final round {r}: {} sent values, 2^{rem} expected",
                    sent.values.len()
                ));
            }
            words.extend(sent.values.iter().map(ext_word));
        }
    }
    Ok(())
}

/// ★ The round form's shape of round `r`'s openings, refused before a word is
/// laid out: exactly `Q_r` current openings a tree (the config's count, never
/// the proof's), and no successor block on a round that commits one (the
/// host's `SuccessorOpened`). A proof of another shape has no arena.
fn check_round_form_openings(
    shape: &ChainShape,
    round: &ChainRound<GoldilocksField, GoldilocksExtension>,
    r: usize,
) -> Result<(), String> {
    let (current, trees) = match &round.openings {
        RoundOpenings::Base(p) | RoundOpenings::BaseJoint(p) => (p.current.len(), 1),
        RoundOpenings::Extension(p) => (p.current.len(), 1),
        RoundOpenings::BaseGrouped(p) => {
            let trees = shape.trees_at(r);
            if p.current.iter().any(|row| row.len() != trees) {
                return Err(format!(
                    "round {r}: a grouped opening row without one block a tree"
                ));
            }
            (p.current.len(), trees)
        }
    };
    if current != shape.queries(r) || trees != shape.trees_at(r) {
        return Err(format!(
            "round {r}: {current} openings of {trees} trees, the round form queries {} of {}",
            shape.queries(r),
            shape.trees_at(r)
        ));
    }
    if shape.next_depth(r).is_some() && !next_openings(round).is_empty() {
        return Err(format!(
            "round {r}: a successor block, which the round form never opens"
        ));
    }
    Ok(())
}

/// The successor openings round `r` carries, extension-valued at every round.
fn next_openings(
    round: &ChainRound<GoldilocksField, GoldilocksExtension>,
) -> &[multilinear::whir_commit::CosetOpening<GoldilocksExtension>] {
    match &round.openings {
        RoundOpenings::Base(p) | RoundOpenings::BaseJoint(p) => &p.next,
        RoundOpenings::Extension(p) => &p.next,
        RoundOpenings::BaseGrouped(p) => &p.next,
    }
}

/// One side's tree, as its openings' paths are laid out: its index bits, its
/// cap height, and whether its first opening is the tree's owner (carries the
/// cap after its siblings, W1).
#[derive(Clone, Copy)]
struct PathSide {
    depth: usize,
    cap: usize,
    owner: bool,
}

/// One round's current-tree query openings, block then path.
///
/// The side's FIRST opening, when it is the owner, carries the cap's words at
/// the end of its path (the owner-path encoding, W1): they are written first,
/// ahead of every block, and the path is written without them. No cap at the
/// default. A malformed path is not repaired here: its words are written as
/// they are, and the arena's length (a verifier constant) refuses it.
fn push_openings(
    words: &mut Vec<LfmWord>,
    shape: &ChainShape,
    round: &ChainRound<GoldilocksField, GoldilocksExtension>,
    tree: PathSide,
) {
    let owner_cap = if tree.owner {
        shape.cap_words(tree.depth, tree.cap)
    } else {
        0
    };
    let dw = shape.digest_words;
    fn side<V>(
        words: &mut Vec<LfmWord>,
        openings: &[multilinear::whir_commit::CosetOpening<V>],
        owner_cap: usize,
        dw: usize,
        value_word: impl Fn(&math::field::element::FieldElement<V>) -> LfmWord,
    ) where
        V: math::field::traits::IsField,
    {
        let owner_split = openings
            .first()
            .map_or(0, |o| o.proof.merkle_path.len().saturating_sub(owner_cap));
        if let Some(owner) = openings.first() {
            for node in &owner.proof.merkle_path[owner_split..] {
                push_node(words, &node[..], dw);
            }
        }
        for (i, opening) in openings.iter().enumerate() {
            for v in &opening.values {
                words.push(value_word(v));
            }
            let path = if i == 0 {
                &opening.proof.merkle_path[..owner_split]
            } else {
                &opening.proof.merkle_path[..]
            };
            for node in path {
                push_node(words, &node[..], dw);
            }
        }
    }
    match &round.openings {
        // A joint round 0 lays out as a polynomial's own: one leaf a query.
        RoundOpenings::Base(p) | RoundOpenings::BaseJoint(p) => {
            // A base value arrives as `(v, 0, 0, 0)`.
            side(words, &p.current, owner_cap, dw, |v| {
                [*v, FE::zero(), FE::zero(), FE::zero()]
            });
        }
        RoundOpenings::Extension(p) => side(words, &p.current, owner_cap, dw, ext_word),
        // A grouped round 0 (D-ONECHAIN): every tree's cap off its owner
        // (query 0's opening of it), in tree order; then per query each
        // tree's block and path.
        RoundOpenings::BaseGrouped(p) => {
            let owner_splits: Vec<usize> = p
                .current
                .first()
                .map(|row| {
                    row.iter()
                        .map(|owner| {
                            let path = &owner.proof.merkle_path;
                            let split = path.len().saturating_sub(owner_cap);
                            for node in &path[split..] {
                                push_node(words, &node[..], dw);
                            }
                            split
                        })
                        .collect()
                })
                .unwrap_or_default();
            for (i, row) in p.current.iter().enumerate() {
                for (tree, opening) in row.iter().enumerate() {
                    for v in &opening.values {
                        words.push([*v, FE::zero(), FE::zero(), FE::zero()]);
                    }
                    let path = &opening.proof.merkle_path;
                    let path = match (i, owner_splits.get(tree)) {
                        (0, Some(&split)) => &path[..split],
                        _ => &path[..],
                    };
                    for node in path {
                        push_node(words, &node[..], dw);
                    }
                }
            }
        }
    }
}

/// One Merkle node's arena words in a chain of `digest_words`-word digests:
/// a byte hash's 32 bytes as two words of `u32` lanes, lane `h` of word `w`
/// the little-endian `u32` of bytes `4(4w + h)..` ([`byte_digest_words`]).
pub fn push_node(words: &mut Vec<LfmWord>, node: &[u8], digest_words: usize) {
    let w = super::proof_arena::commitment_words_for(node, WrapHash::Blake3);
    debug_assert_eq!(w.len(), digest_words, "a node's words");
    words.extend(w);
}

/// A byte hash's 32-byte digest as the two words of `u32` lanes the machine
/// holds it in: what a BLAKE3 compression writes, and
/// `proof_arena::commitment_words_for`'s layout under a byte hash (one
/// definition: this reads it).
pub fn byte_digest_words(node: &Commitment) -> [LfmWord; 2] {
    let words = super::proof_arena::commitment_words_for(node, WrapHash::Blake3);
    [words[0], words[1]]
}

// =============================================================================
// A program's rows by chip
// =============================================================================

/// Rows a leaf part spends in each chip of the LFM machine, one a chip's
/// instruction (`exec_schedule`'s census holds a program's chips to its
/// instruction counts), so a leaf's padded heights follow from its sum
/// ([`super::whir_block::chip_loads_by_emission`]).
/// `LFM_RANGE` is the one chip no instruction opens — a fixed table, the same in
/// every leaf. `consts` counts distinct constants (the builder interns them), so
/// a leaf's is at most its parts' sum.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ChipRows {
    pub select: usize,
    pub balu: usize,
    pub xalu: usize,
    /// `Pack` and `Unpack`.
    pub lanes: usize,
    /// The hinted words.
    pub hint: usize,
    pub bitdec: usize,
    pub consts: usize,
    pub public: usize,
    /// `B3l`, the lean compressions.
    pub accel: usize,
}

impl ChipRows {
    /// The chips' names, in [`Self::to_array`]'s order.
    pub const NAMES: [&'static str; 9] = [
        "Select",
        "base-ALU",
        "ext-ALU",
        "lanes",
        "hint",
        "bit-dec",
        "const",
        "public",
        "accelerator",
    ];

    pub fn to_array(self) -> [usize; 9] {
        [
            self.select,
            self.balu,
            self.xalu,
            self.lanes,
            self.hint,
            self.bitdec,
            self.consts,
            self.public,
            self.accel,
        ]
    }

    pub fn from_array(a: [usize; 9]) -> Self {
        let [
            select,
            balu,
            xalu,
            lanes,
            hint,
            bitdec,
            consts,
            public,
            accel,
        ] = a;
        Self {
            select,
            balu,
            xalu,
            lanes,
            hint,
            bitdec,
            consts,
            public,
            accel,
        }
    }

    pub fn plus(self, other: Self) -> Self {
        let (a, b) = (self.to_array(), other.to_array());
        Self::from_array(core::array::from_fn(|c| a[c] + b[c]))
    }

    /// Whether every chip's rows are at most `heights`'.
    pub fn under(self, heights: Self) -> bool {
        self.to_array()
            .iter()
            .zip(heights.to_array())
            .all(|(&r, h)| r <= h)
    }

    /// The rows by chip of some emitted instructions.
    pub fn of_instrs(instrs: &[super::instr::Instr]) -> Self {
        use super::instr::Instr;
        let mut rows = Self::default();
        for instr in instrs {
            // A cap table's rows (one a node) and its reads stand where the
            // cap's select rows did.
            if let Instr::CapTable(t) = instr {
                rows.select += t.nodes.len();
                continue;
            }
            let chip = match instr {
                // A one-output select is a select row of a narrower table.
                Instr::Select { .. } | Instr::Mux { .. } | Instr::CapRead { .. } => {
                    &mut rows.select
                }
                Instr::CapTable(_) => unreachable!("counted above"),
                Instr::BaseAlu { .. } => &mut rows.balu,
                Instr::ExtAlu { .. } => &mut rows.xalu,
                Instr::Pack { .. } | Instr::Unpack { .. } => &mut rows.lanes,
                Instr::Hint { .. } => &mut rows.hint,
                Instr::BitDec { .. } => &mut rows.bitdec,
                Instr::Const { .. } => &mut rows.consts,
                Instr::Public { .. } => &mut rows.public,
                Instr::B3l(_) | Instr::B2l(_) => &mut rows.accel,
            };
            *chip += 1;
        }
        rows
    }

    /// The rows by chip of a compiled program.
    pub fn of(program: &super::compiler::LfmProgram) -> Self {
        Self::of_instrs(&program.instrs)
    }
}

// The pre-port emitters, kept as the stage-2 test oracle.
#[cfg(test)]
fn legacy_emit_mle_eval(b: &mut LfmBuilder, values: &[Ext], point: &[Ext]) -> Ext {
    let _cs = super::builder::census_hook::Scope::new("emit_mle_eval");
    assert_eq!(
        values.len(),
        1usize << point.len(),
        "2^{} values",
        point.len()
    );
    let mut current: Vec<Ext> = values.to_vec();
    for p in point {
        let half = current.len() / 2;
        current = (0..half)
            .map(|j| {
                let gap = b.esub(current[j + half], current[j]);
                b.emul_add(*p, gap, current[j])
            })
            .collect();
    }
    current[0]
}

#[cfg(test)]
fn legacy_emit_eq_index(b: &mut LfmBuilder, rho: &[Ext], trees: usize, one: Ext) -> Vec<Ext> {
    let _cs = super::builder::census_hook::Scope::new("emit_eq_index");
    let m = rho.len();
    assert_eq!(
        m,
        index_vars(trees),
        "{trees} slots bind {m} index variables"
    );
    let mut complement: Vec<Option<Ext>> = vec![None; m];
    let mut eqs = Vec::with_capacity(trees);
    for p in 0..trees {
        let mut acc: Option<Ext> = None;
        for (i, &r) in rho.iter().enumerate() {
            let factor = if (p >> (m - 1 - i)) & 1 == 1 {
                r
            } else {
                match complement[i] {
                    Some(c) => c,
                    None => {
                        let c = b.esub(one, r);
                        complement[i] = Some(c);
                        c
                    }
                }
            };
            acc = Some(match acc {
                None => factor,
                Some(a) => b.emul(a, factor),
            });
        }
        eqs.push(acc.expect("a run of two or more binds an index variable"));
    }
    eqs
}

#[cfg(test)]
fn legacy_emit_out_of_domain_point(
    b: &mut LfmBuilder,
    z0: Ext,
    successor_domain: &Domain<GoldilocksField>,
    vars: usize,
    one: Ext,
) -> Vec<Ext> {
    let _cs = super::builder::census_hook::Scope::new("emit_out_of_domain_point");
    let depth = successor_domain.log_size();
    assert!(
        vars <= depth + 1,
        "the point is a prefix of the domain's squarings"
    );
    let mut powers = Vec::with_capacity(depth + 1);
    powers.push(z0);
    for j in 0..depth {
        let squared = b.emul(powers[j], powers[j]);
        powers.push(squared);
    }
    legacy_emit_require_out_of_domain(b, powers[depth], one);
    powers.truncate(vars);
    powers
}

#[cfg(test)]
fn legacy_emit_require_out_of_domain(b: &mut LfmBuilder, raised: Ext, one: Ext) {
    let _cs = super::builder::census_hook::Scope::new("emit_require_out_of_domain");
    let gap = b.esub(raised, one);
    let _ = b.ediv(one, gap);
}

#[cfg(test)]
fn legacy_emit_final_check(
    b: &mut LfmBuilder,
    claim: Ext,
    weight: Ext,
    final_value: Ext,
    one: Ext,
) {
    let _cs = super::builder::census_hook::Scope::new("emit_final_check");
    let inv = b.ediv(one, weight);
    let required = b.emul(claim, inv);
    b.assert_eq_ext(final_value, required);
}

#[cfg(test)]
fn legacy_emit_shift_weight(
    b: &mut LfmBuilder,
    shift: &[(Ext, Vec<Felt>, usize)],
    alphas: &[Ext],
    mut weight: Ext,
    one: Ext,
) -> Ext {
    let _cs = super::builder::census_hook::Scope::new("emit_shift_weight");
    let Some(first) = shift.iter().map(|(_, _, bound)| *bound).min() else {
        return weight;
    };
    super::builder::census_hook::note(|| {
        let points: Vec<usize> = shift.iter().map(|(_, p, _)| p.len()).collect();
        format!(
            "shiftw claims{} first{first} alphas{} points{points:?}",
            shift.len(),
            alphas.len()
        )
    });
    // `(1 − α_i, 2α_i − 1)` for every challenge a claim reads.
    let prepared: Vec<(Ext, Ext)> = alphas[first..]
        .iter()
        .map(|&alpha| {
            let low = b.esub(one, alpha);
            let slope = b.esub(alpha, low);
            (low, slope)
        })
        .collect();
    for (scale, point, bound) in shift {
        assert_eq!(
            point.len(),
            alphas.len() - bound,
            "a shift claim's point has the successor's variables"
        );
        let mut eq: Option<Ext> = None;
        for (i, y) in point.iter().enumerate() {
            let (low, slope) = prepared[bound - first + i];
            let factor = b.emul_add(slope, y.as_ext(), low);
            eq = Some(match eq {
                None => factor,
                Some(acc) => b.emul(acc, factor),
            });
        }
        let eq = eq.expect("a shift claim has a variable");
        weight = b.emul_add(*scale, eq, weight);
    }
    weight
}

#[cfg(test)]
mod kc_port_tests {
    use super::*;
    use crate::tables::types::{FE, GoldilocksExtension};

    /// One chain's emission on a lean BLAKE3 builder under the cap lowering `mux`: its hinted
    /// inputs (`z` over every chain variable, `y`, each round-0 root, the final value, the
    /// rounds), then the chain, the legacy emitter's or the value-blind body's. Its instructions,
    /// scope marks, check marks and draws.
    fn emit_chain_as(
        shape: &ChainShape,
        mux: super::super::merkle_cap::CapMux,
        legacy: bool,
    ) -> String {
        use super::super::builder::census_hook;
        census_hook::ON.with(|o| o.set(true));
        census_hook::N.with(|n| n.set(0));
        census_hook::MARKS.with(|m| m.borrow_mut().clear());
        super::super::merkle_cap::CAP_MUX_OVERRIDE.with(|o| o.set(Some(mux)));
        let mut b = LfmBuilder::new()
            .with_wrap_hash(WrapHash::Blake3)
            .with_b3_lean(true);
        let vars = shape.chain_vars();
        let trees = shape.trees_at(0);
        // A root is a node's words (three under BLAKE2b-320).
        let nw = super::super::edsl::NODE_WORDS;
        let head = (vars + 2 + nw * trees) as u32;
        let total = head
            + (0..shape.rounds())
                .map(|r| round_words(shape, r))
                .sum::<u32>();
        let arena = b.declare_arena(total);
        let mut transcript = WhirTranscript::for_builder(&mut b);
        let z: Vec<Ext> = (0..vars)
            .map(|i| b.hint_word(arena, i as u32).as_ext())
            .collect();
        let mut at = vars as u32;
        let y = b.hint_word(arena, at).as_ext();
        at += 1;
        let roots: Vec<RootLanes> = (0..trees)
            .map(|_| {
                let cells: Vec<_> = (0..nw as u32).map(|k| b.hint_word(arena, at + k)).collect();
                at += nw as u32;
                RootLanes::unpack(&mut b, WrapDigest::from_cells(&cells))
            })
            .collect();
        let final_value = b.hint_word(arena, at).as_ext();
        let storage = RoundStorage::hint(&mut b, arena, head, shape);
        let (current, next) = storage.openings();
        let wires = storage.wires(&current, &next);
        let domain = Domain::<GoldilocksField>::new(shape.domain_log[0]).expect("the first domain");
        let weight_at = |b: &mut LfmBuilder, alphas: &[Ext], eqs: &[Ext]| {
            let w = super::super::whir_poly::emit_eq_eval(b, &z, alphas);
            eqs.iter().fold(w, |acc, e| b.emul(acc, *e))
        };
        let (((), draws), steps) = onechain_steps::record(|| {
            chain_draws::record(|| {
                if legacy {
                    legacy_emit_chain(
                        &mut b,
                        &mut transcript,
                        &wires,
                        &roots,
                        final_value,
                        y,
                        shape,
                        &domain,
                        weight_at,
                    )
                } else {
                    emit_chain(
                        &mut b,
                        &mut transcript,
                        &wires,
                        &roots,
                        final_value,
                        y,
                        shape,
                        &domain,
                        weight_at,
                    )
                }
            })
        });
        super::super::merkle_cap::CAP_MUX_OVERRIDE.with(|o| o.set(None));
        census_hook::ON.with(|o| o.set(false));
        let marks = census_hook::MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
        format!("{:?} {marks:?} {steps:?} {draws:?}", b.instrs())
    }

    /// ★ The ported chain (its sumchecks, out-of-domain claims, queries, openings, caps, joint
    /// leaves, shift claims, final polynomial and closing) is the pre-port one instruction for
    /// instruction, scope mark for scope mark, with its check marks and draws at the same
    /// places: over the round-form cases (caps, coset leaves, a final polynomial, grinds), each
    /// also as a grouped run of three (one tree a polynomial, and joint), under each cap
    /// lowering. Under BLAKE2b-320 too (design B's 160-bit build hashes through the body).
    #[test]
    fn ported_chain_matches_the_legacy_one() {
        use super::super::merkle_cap::CapMux;
        use super::super::round_form_cases as round_form;
        let mut shapes = Vec::new();
        for case in round_form::cases() {
            let cfg = round_form::config(&case);
            shapes.push(ChainShape::for_hash(&cfg, case.n, WrapHash::Blake3));
            for round0 in [Round0Trees::Each, Round0Trees::One] {
                let mut grouped = cfg;
                grouped.format.group = GroupFold::Indexed;
                grouped.format.round0 = round0;
                shapes.push(ChainShape::for_hash(&grouped, case.n, WrapHash::Blake3).run(3));
            }
        }
        assert!(shapes.iter().any(|s| s.joint()) && shapes.iter().any(|s| s.final_at.is_some()));
        assert!(shapes.iter().any(|s| s.caps.iter().any(|&c| c > 0)));
        for shape in &shapes {
            for mux in [CapMux::Plain, CapMux::Packed, CapMux::Indexed] {
                assert_eq!(
                    emit_chain_as(shape, mux, true),
                    emit_chain_as(shape, mux, false),
                    "{shape:?} under {mux:?}"
                );
            }
        }
    }

    /// A chain's storage as text: every wire's cell, each node by its own cells.
    fn storage_text(s: &RoundStorage) -> String {
        let nodes = |d: &[WrapDigest]| {
            d.iter()
                .map(|n| format!("{:?}", n.cells()))
                .collect::<Vec<_>>()
        };
        let s = &s.0;
        let currents: Vec<Vec<String>> = s
            .currents
            .iter()
            .map(|round| {
                round
                    .iter()
                    .map(|(values, path)| {
                        let v = match values {
                            CurrentBlock::Base(f) => format!("B{f:?}"),
                            CurrentBlock::Ext(e) => format!("E{e:?}"),
                        };
                        format!("{v} {:?}", nodes(path))
                    })
                    .collect()
            })
            .collect();
        let nonces: Vec<_> = s
            .nonces
            .iter()
            .map(|n| (n.folding, n.ood, n.query))
            .collect();
        let roots: Vec<_> = s
            .roots
            .iter()
            .map(|r| r.map(|n| format!("{:?}", n.cells())))
            .collect();
        format!(
            "{:?} {currents:?} {} {roots:?} {:?} {nonces:?} {:?} {:?} {:?}",
            s.sumchecks,
            s.nexts.len(),
            s.oods,
            s.current_caps.iter().map(|c| nodes(c)).collect::<Vec<_>>(),
            s.next_caps.iter().map(|c| nodes(c)).collect::<Vec<_>>(),
            s.sent
        )
    }

    /// kcsound batch 12: a chain's round wires and a group's chains hinted through the
    /// value-blind body ([`kc_body::hint`]) are the pre-port walk's, instruction for
    /// instruction, scope mark for scope mark and wire for wire: over the round-form cases (caps,
    /// coset leaves, a final polynomial, grinds), each also as a grouped run of three (one tree a
    /// polynomial, and joint). Under BLAKE2b-320 too (three-word nodes).
    #[test]
    fn ported_round_storage_matches_the_legacy_one() {
        use super::super::builder::census_hook;
        use super::super::round_form_cases as round_form;
        use super::super::whir_epoch::{hint_group_chains_any_width, hint_group_chains_shaped};
        // (the chain's own shape, the per-polynomial shape its group is cut from)
        let mut shapes = Vec::new();
        for case in round_form::cases() {
            let cfg = round_form::config(&case);
            let one = ChainShape::for_hash(&cfg, case.n, WrapHash::Blake3);
            shapes.push((one.clone(), one));
            for round0 in [Round0Trees::Each, Round0Trees::One] {
                let mut grouped = cfg;
                grouped.format.group = GroupFold::Indexed;
                grouped.format.round0 = round0;
                let per = ChainShape::for_hash(&grouped, case.n, WrapHash::Blake3);
                shapes.push((per.run(3), per));
            }
        }
        assert!(shapes.iter().any(|(s, _)| s.joint()));
        assert!(shapes.iter().any(|(s, _)| s.final_at.is_some()));
        assert!(shapes.iter().any(|(s, _)| s.caps.iter().any(|&c| c > 0)));
        for (shape, per) in &shapes {
            let go = |legacy: bool| {
                census_hook::ON.with(|o| o.set(true));
                census_hook::N.with(|n| n.set(0));
                census_hook::MARKS.with(|m| m.borrow_mut().clear());
                let mut b = LfmBuilder::new()
                    .with_wrap_hash(WrapHash::Blake3)
                    .with_b3_lean(true);
                let arena = b.declare_arena(1 << 24);
                let s = if legacy {
                    RoundStorage::hint_any_width(&mut b, arena, 5, shape)
                } else {
                    RoundStorage::hint(&mut b, arena, 5, shape)
                };
                let mut at = 9 + RoundStorage::words(shape);
                let g = if legacy {
                    hint_group_chains_any_width(&mut b, arena, &mut at, 3, per)
                } else {
                    hint_group_chains_shaped(&mut b, arena, &mut at, 3, per)
                };
                census_hook::ON.with(|o| o.set(false));
                let marks = census_hook::MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
                let chains: Vec<String> = g.storage.iter().map(storage_text).collect();
                format!(
                    "{at} {:?} {marks:?} {} {:?} {:?} {chains:?}",
                    b.instrs(),
                    storage_text(&s),
                    g.finals,
                    g.runs
                )
            };
            assert_eq!(go(true), go(false), "{shape:?}");
        }
    }

    /// The ported closed-form chain pieces are the pre-port ones instruction for instruction
    /// and scope mark for scope mark: the multilinear evaluation, the index `eq`s at two to five
    /// slots, the out-of-domain point, the final check, and the shift weight with and without
    /// claims.
    #[test]
    fn ported_chain_pieces_match_the_legacy_ones() {
        use super::super::builder::census_hook;
        let fee = |x: u64| FE::from(x).to_extension::<GoldilocksExtension>();
        for uniform in [false, true] {
            let run = |legacy: bool| {
                census_hook::ON.with(|o| o.set(true));
                census_hook::N.with(|n| n.set(0));
                census_hook::MARKS.with(|m| m.borrow_mut().clear());
                let mut b = LfmBuilder::new().with_uniform_literals(uniform);
                let v: Vec<Ext> = (0..8).map(|i| b.ext_lit(&fee(10 + i))).collect();
                let f: Vec<Felt> = (0..4).map(|i| b.felt_lit(FE::from(70 + i))).collect();
                let one = b.ext_const(&FEE::one());
                for n in 0..=3 {
                    let _ = if legacy {
                        legacy_emit_mle_eval(&mut b, &v[..1 << n], &v[..n])
                    } else {
                        emit_mle_eval(&mut b, &v[..1 << n], &v[..n])
                    };
                }
                for trees in 2..=5 {
                    let m = index_vars(trees);
                    let _ = if legacy {
                        legacy_emit_eq_index(&mut b, &v[..m], trees, one)
                    } else {
                        emit_eq_index(&mut b, &v[..m], trees, one)
                    };
                }
                let domain = Domain::<GoldilocksField>::new(4).expect("a two-adic domain");
                let _ = if legacy {
                    legacy_emit_out_of_domain_point(&mut b, v[1], &domain, 3, one)
                } else {
                    emit_out_of_domain_point(&mut b, v[1], &domain, 3, one)
                };
                if legacy {
                    legacy_emit_final_check(&mut b, v[2], v[3], v[4], one);
                } else {
                    emit_final_check(&mut b, v[2], v[3], v[4], one);
                }
                let shift = [(v[5], f[..2].to_vec(), 2usize), (v[6], f[..3].to_vec(), 1)];
                for claims in [&shift[..0], &shift[..]] {
                    let _ = if legacy {
                        legacy_emit_shift_weight(&mut b, claims, &v[..4], v[7], one)
                    } else {
                        emit_shift_weight(&mut b, claims, &v[..4], v[7], one)
                    };
                }
                census_hook::ON.with(|o| o.set(false));
                let marks = census_hook::MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
                format!("{:?} {:?}", b.instrs(), marks)
            };
            assert_eq!(run(true), run(false), "uniform {uniform}");
        }
    }
}
