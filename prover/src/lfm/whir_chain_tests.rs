//! Gates for the in-guest WHIR chain that are not tied to one hash.
//!
//! The chain's executed gates (honest proofs, tampers, grinds, caps, the
//! first fold, P2's nonce layout, the blowup and the posture) run over the
//! BLAKE3 base in `whir_b3_tests::chain`. What stays here is hash-free: the
//! two refusals no transcript reaches, the genesis routing constants against
//! the chain's shape rows, and the production chain configs. The RPX host
//! duplex and the felt-sponge chain program remain for the suites that still
//! read them (`whir_onechain_tests`, `whir_stacked_tests`).

use core::cell::RefCell;

use crypto::fiat_shamir::default_transcript::DefaultTranscript;
use crypto::fiat_shamir::is_transcript::IsTranscript;
use crypto::fiat_shamir::transcript_hash::RpxTranscriptHash;
use math::traits::AsBytes;
use multilinear::whir::Domain;
use multilinear::whir_chain::{
    CapPolicy, ChainConfig, ChainFormat, FirstFold, GrindBits, WhirFolds,
};

use crate::tables::types::{FE, FEE, GoldilocksExtension, GoldilocksField};

use super::builder::{Ext, LfmBuilder};
use super::compiler::{LfmProgram, compile};
use super::executor::execute;
use super::validator::validate;
use super::whir_chain::{
    ChainShape, RoundStorage, chain_shape_rows, emit_verify_weighted, round_words,
};
use super::whir_poly::emit_eq_eval;
use super::whir_transcript::{SpongeHash, WhirTranscript};
use super::word::{LfmWord, ext_word};

type F = GoldilocksField;
type E = GoldilocksExtension;
type HostTranscript = DefaultTranscript<E, RpxTranscriptHash>;

/// Bytes one squeeze hands out (`default_transcript.rs:19`).
const SQUEEZE_BYTES: usize = 32;

/// Bytes one candidate consumes (`:130-132`).
const CANDIDATE_BYTES: usize = 8;

/// ★ The host's duplex, reconstructed from the calls the VERIFIER makes.
///
/// This is the second derivation the chain's schedule half is gated against,
/// and it reads nothing of the emitter. Every rule is the host's own:
///
/// - an absorb appends its bytes and invalidates the output buffer
///   (`default_transcript.rs:205-210`);
/// - a candidate is eight bytes, and refills with ONE `sample()` when fewer
///   than eight remain (`:125-134`);
/// - `sample()` hashes everything absorbed since the last one and RE-ABSORBS
///   its 32-byte digest, so the buffer afterwards is four felts and not none
///   (`:104-110`);
/// - `state()` hashes that same buffer and leaves it alone (`:236-239`).
///
/// ★ **The reconstruction is not trusted, it is CHECKED.** `shadow` is a second
/// `DefaultTranscript` fed exactly the same bytes and squeezed at exactly the
/// points this reconstruction says the host squeezes; every value the real
/// transcript hands back is compared against the one the shadow's bytes give.
/// A squeeze in the wrong place leaves different bytes in the buffer, so the
/// very next draw disagrees — which is what makes this a check and not a
/// restatement of the same belief twice.
pub(super) struct HostDuplex {
    shadow: HostTranscript,
    out: [u8; SQUEEZE_BYTES],
    out_pos: usize,
    /// Bytes absorbed since the last squeeze.
    buffered: usize,
    pub(super) hashes: Vec<SpongeHash>,
}

impl HostDuplex {
    fn new() -> Self {
        Self {
            shadow: HostTranscript::new(&[]),
            out: [0u8; SQUEEZE_BYTES],
            out_pos: SQUEEZE_BYTES,
            buffered: 0,
            hashes: Vec::new(),
        }
    }

    /// Felts in the buffer. A hash reads whole 8-byte groups, so a buffer that
    /// is not a multiple of eight would mean a value straddling two felts —
    /// the alignment the emitter refuses by construction, asserted here rather
    /// than rounded away.
    fn felts(&self) -> usize {
        assert_eq!(
            self.buffered % CANDIDATE_BYTES,
            0,
            "the chain absorbs whole felts: {} bytes buffered",
            self.buffered
        );
        self.buffered / CANDIDATE_BYTES
    }

    fn absorb(&mut self, bytes: &[u8]) {
        self.shadow.append_bytes(bytes);
        self.buffered += bytes.len();
        self.out_pos = SQUEEZE_BYTES;
    }

    /// `append_field_element` absorbs exactly the bytes the element streams
    /// (`:193-206`), so the shadow is given those same bytes and their count is
    /// MEASURED rather than assumed to be three felts.
    fn absorb_element(&mut self, element: &FEE) {
        let mut bytes = Vec::new();
        element.stream_bytes(&mut |chunk| bytes.extend_from_slice(chunk));
        self.absorb(&bytes);
    }

    fn state(&mut self) {
        let felts = self.felts();
        self.hashes.push(SpongeHash::State(felts));
    }

    fn candidate(&mut self) -> u64 {
        if self.out_pos + CANDIDATE_BYTES > SQUEEZE_BYTES {
            let felts = self.felts();
            self.hashes.push(SpongeHash::Squeeze(felts));
            self.out = self.shadow.sample();
            self.buffered = SQUEEZE_BYTES;
            self.out_pos = 0;
        }
        let mut bytes = [0u8; CANDIDATE_BYTES];
        bytes.copy_from_slice(&self.out[self.out_pos..self.out_pos + CANDIDATE_BYTES]);
        self.out_pos += CANDIDATE_BYTES;
        u64::from_be_bytes(bytes)
    }
}

/// A transcript that records what it hands out, delegating everything.
///
/// The chain's challenges are drawn interleaved with its sumchecks and never
/// returned, and re-deriving them would mirror the host rather than read it.
///
/// It also carries [`HostDuplex`], which reconstructs the host's hash schedule
/// from these same calls. `state()` takes `&self`, so the reconstruction lives
/// behind a `RefCell`.
pub(super) struct Recording {
    inner: HostTranscript,
    pub(super) sampled: Vec<FEE>,
    pub(super) drawn_u64: Vec<u64>,
    pub(super) duplex: RefCell<HostDuplex>,
}

impl Recording {
    pub(super) fn new() -> Self {
        Self {
            inner: HostTranscript::new(&[]),
            sampled: Vec::new(),
            drawn_u64: Vec::new(),
            duplex: RefCell::new(HostDuplex::new()),
        }
    }
}

/// ★ The recorder's hash, NAMED — because `multi_verify` will not take a
/// transcript that does not name one.
///
/// This is not a convenience: the bound exists so that a keccak transcript
/// cannot be passed under an RPX `H`, which is the half-configured arm that ran
/// undetected for a day. It is TRUE here rather than asserted: `Recording`'s
/// inner transcript is `DefaultTranscript<E, RpxTranscriptHash>` (the alias at
/// the top of this file), so a recorder handed to an RPX verify runs the same
/// sponge the verify does. Changing that alias must change this line with it.
impl crypto::fiat_shamir::transcript_hash::HasTranscriptHash for Recording {
    type Hash = RpxTranscriptHash;
}

impl IsTranscript<E> for Recording {
    fn append_field_element(&mut self, element: &FEE) {
        self.duplex.borrow_mut().absorb_element(element);
        self.inner.append_field_element(element);
    }
    fn append_bytes(&mut self, new_bytes: &[u8]) {
        self.duplex.borrow_mut().absorb(new_bytes);
        self.inner.append_bytes(new_bytes);
    }
    fn state(&self) -> [u8; 32] {
        self.duplex.borrow_mut().state();
        self.inner.state()
    }
    fn sample_field_element(&mut self) -> FEE {
        // Three candidates, one a coordinate and in coordinate order
        // (`extensions_goldilocks.rs:574-581`); each coordinate IS its
        // candidate, because `candidate_in_range` accepted it.
        let mine: [FE; 3] = {
            let mut duplex = self.duplex.borrow_mut();
            core::array::from_fn(|_| FE::from(duplex.candidate()))
        };
        let drawn = self.inner.sample_field_element();
        assert_eq!(
            *drawn.value(),
            mine,
            "the reconstructed duplex must reproduce the host's challenge — a squeeze in the \
             wrong place is what this catches"
        );
        self.sampled.push(drawn);
        drawn
    }
    fn sample_u64(&mut self, upper_bound: u64) -> u64 {
        let mine = self.duplex.borrow_mut().candidate();
        let drawn = self.inner.sample_u64(upper_bound);
        assert_eq!(
            mine % upper_bound,
            drawn,
            "the reconstructed duplex must reproduce the host's query position"
        );
        self.drawn_u64.push(drawn);
        drawn
    }
}

fn config(num_queries: usize, grind: u8) -> ChainConfig {
    config_with(num_queries, grind, CapPolicy::Off)
}

/// [`config`] under a Merkle cap policy (W1).
fn config_with(num_queries: usize, grind: u8, cap: CapPolicy) -> ChainConfig {
    ChainConfig {
        log_blowup: 2,
        log_folding: 4,
        num_queries,
        grind: GrindBits::uniform(grind),
        format: multilinear::whir_chain::ChainFormat {
            cap,
            ..multilinear::whir_chain::ChainFormat::DEFAULT
        },
    }
}

/// [`config`] under a first fold of `k0` (W2's `first5`/`first6` at `k0` = 5, 6).
fn first_fold_config(num_queries: usize, grind: u8, k0: usize) -> ChainConfig {
    ChainConfig {
        format: ChainFormat {
            folds: WhirFolds::First(FirstFold::new(k0).expect("a tested first fold")),
            ..ChainFormat::DEFAULT
        },
        ..config(num_queries, grind)
    }
}

/// Where every wire of one round lives in the arena. Built once and used by
/// both the program and the arena filler, so the two cannot drift.
struct Layout {
    shape: ChainShape,
    /// The arena index each round's block of wires starts at.
    round_at: Vec<u32>,
    total: u32,
}

impl Layout {
    fn new(shape: &ChainShape) -> Self {
        let mut round_at = Vec::with_capacity(shape.rounds());
        // z, y, the root, and the final value.
        let mut at = (shape.num_vars + 3) as u32;
        for r in 0..shape.rounds() {
            round_at.push(at);
            at += round_words(shape, r);
        }
        Self {
            shape: shape.clone(),
            round_at,
            total: at,
        }
    }
}

/// Builds the program for one shape, publishing every extension challenge the
/// machine draws in the order it draws them.
pub(super) fn chain_program(shape: &ChainShape) -> LfmProgram {
    let program = chain_program_from(
        shape,
        LfmBuilder::new().with_wrap_hash(super::edsl::WrapHash::production()),
    );
    validate(&program).expect("the chain leg must be admissible");
    program
}

/// [`chain_program`]'s emission from a given (empty) builder, unvalidated —
/// the D-HASH census emits it under a different geometry.
pub(super) fn chain_program_from(shape: &ChainShape, b: LfmBuilder) -> LfmProgram {
    let layout = Layout::new(shape);
    let mut b = b;
    let arena = b.declare_arena(layout.total);
    let mut transcript = WhirTranscript::new();

    let z: Vec<Ext> = (0..shape.num_vars)
        .map(|i| b.hint_word(arena, i as u32).as_ext())
        .collect();
    let y = b.hint_word(arena, shape.num_vars as u32).as_ext();
    let root = b.hint_word(arena, shape.num_vars as u32 + 1);
    let root_lanes = b.unpack(root);
    let final_value = b.hint_word(arena, shape.num_vars as u32 + 2).as_ext();

    // Owned storage, because the wires borrow from it.
    let storage = RoundStorage::hint(&mut b, arena, layout.round_at[0], shape);
    let (current_openings, next_openings) = storage.openings();
    let wires = storage.wires(&current_openings, &next_openings);

    emit_verify_weighted(
        &mut b,
        &mut transcript,
        &wires,
        root_lanes,
        final_value,
        y,
        shape,
        &layout.shape_domain(),
        |b, alphas| emit_eq_eval(b, &z, alphas),
    );

    compile(b.finish())
}

impl Layout {
    fn shape_domain(&self) -> Domain<F> {
        Domain::<F>::new(self.shape.domain_log[0]).expect("the chain's first domain")
    }
}

/// A one-refusal program: hints its inputs, runs the refusal, publishes a
/// witness so the program has an output.
fn refusal_program(which: &str) -> LfmProgram {
    let mut b = LfmBuilder::new().with_wrap_hash(super::edsl::WrapHash::Blake3);
    let arena = b.declare_arena(3);
    let one = b.ext_const(&FEE::one());
    let a = b.hint_word(arena, 0).as_ext();
    let c = b.hint_word(arena, 1).as_ext();
    let d = b.hint_word(arena, 2).as_ext();
    match which {
        "ood" => super::whir_chain::emit_require_out_of_domain(&mut b, a, one),
        _ => super::whir_chain::emit_final_check(&mut b, a, c, d, one),
    }
    b.public(a.as_cell());
    let program = compile(b.finish());
    validate(&program).expect("a refusal leg must be admissible");
    program
}

fn runs(program: &LfmProgram, words: [FEE; 3]) -> bool {
    let arena: Vec<LfmWord> = words.iter().map(ext_word).collect();
    execute(program, &[arena], &crate::hash_pin::LEVELS_HASH_SOCKET).is_ok()
}

/// ★ The two refusals a chain-level gate CANNOT exercise, driven directly.
///
/// Mutations CC and CD deleted each of these from the assembled chain and all
/// four chain tests stayed green — measured, not feared. The reason is the same
/// for both: the input that would trip them is one a Fiat-Shamir transcript does
/// not produce. An in-domain `z0` has negligible probability, and a weight and
/// claim that are BOTH zero is a point no honest or tampered fixture reaches.
///
/// So they are called with the inputs the protocol never will, each beside a
/// control that must execute — otherwise the refusal would be a refusal of
/// everything, which is the sibling failure.
#[test]
fn the_refusals_a_real_proof_cannot_reach() {
    let ood = refusal_program("ood");
    let zero = FEE::zero();
    let two = FEE::one() + FEE::one();
    // `z0` raised to the domain's size: one means in-domain.
    assert!(
        runs(&ood, [two, zero, zero]),
        "an out-of-domain point must execute, or the refusal below refuses everything"
    );
    assert!(
        !runs(&ood, [FEE::one(), zero, zero]),
        "an IN-domain point must have no execution: this is `OodPointInDomain`, and a \
         transcript never draws one, so nothing else in this suite can see it"
    );

    let tail = refusal_program("tail");
    // (claim, weight, final_value): the honest relation is final = claim/weight.
    assert!(
        runs(&tail, [two + two, two, two]),
        "4 / 2 == 2 must execute, or the refusal below refuses everything"
    );
    assert!(
        !runs(&tail, [two + two, two, FEE::one()]),
        "a final value that is not claim/weight must have no execution"
    );
    assert!(
        !runs(&tail, [zero, zero, FEE::one()]),
        "★ the DOUBLE ZERO: the host returns DegenerateEvaluationPoint here, and the \
         cross-multiplied form `final·weight == claim` would accept any final value. \
         This is the whole reason the tail inverts."
    );
    assert!(
        !runs(&tail, [two, zero, FEE::one()]),
        "a zero weight with a nonzero claim must have no execution either"
    );
}

pub(super) fn count_rows(program: &LfmProgram, want: fn(&super::instr::Instr) -> bool) -> usize {
    program.instrs.iter().filter(|instr| want(instr)).count()
}

pub(super) fn const_rows(program: &LfmProgram) -> usize {
    count_rows(program, |i| matches!(i, super::instr::Instr::Const { .. }))
}

/// `LFM_HASH` invocations: one per sponge permutation, whether it is a leaf's
/// duplex block or a Merkle parent's compress.
pub(super) fn perm_rows(program: &LfmProgram) -> usize {
    count_rows(program, |i| matches!(i, super::instr::Instr::Hash { .. }))
}

pub(super) fn hint_rows(program: &LfmProgram) -> usize {
    count_rows(program, |i| {
        matches!(
            i,
            super::instr::Instr::Hint { .. } | super::instr::Instr::HintOn { .. }
        )
    })
}

/// ⛔ THE GENESIS THRESHOLD'S BUDGET, ASSERTED WHERE IT CAN BE COMPUTED.
///
/// `crate::genesis::PREPARED_LEG_ROWS` is PART 2's term: the rows the
/// stacked chain costs ONCE, which the candidate set's total savings must
/// exceed before any page is carried. It is a CONSTANT there rather than a
/// call, because that module sits below `crate::lfm` — a routing rule the
/// prover, the verifier and the emitter must all agree on cannot depend on the
/// emitter's row accounting. This is the assertion that pays for the constant,
/// in the one place the form exists.
///
/// ⚠ IT IS NOT WHAT A PAGE IS CHARGED. What one more carried page adds to the
/// leg is `genesis::marginal_stacked_rows`, a form evaluated at the run's
/// own bracket whose pin lives in `whir_stacked_tests`. The two terms are separate because the
/// costs are: one chain, however many pages ride it.
///
/// ★ WHAT THE CONSTANT IS: 175,066 rows, the chain over a stacked family
/// polynomial at 24 variables. The block's stack is THREE columns of 2^18 — 20
/// variables — so it is charged at a figure larger than it can cost, which is
/// the conservative direction: a page must be worth more than the stack could
/// possibly cost before it joins.
///
/// ⚠ CONFIGURATION IS PART OF THE NUMBER. Chain rows move with blowup, folding
/// and the query count, so this asserts at the shape the campaign's production
/// figures are quoted at, `config(112, 20)`. A posture change reddens this
/// rather than silently retuning a routing rule nobody is looking at.
///
/// ⛔ THE CONSTANT STAYS FIXED: a routing rule the prover, the verifier and the
/// emitter agree on, not a figure to re-tune with the emitter. It was read off
/// the 24-variable chain under the fold the emitter wrote then, at seven rows a
/// folded value; the lean fold's chain costs fewer, so the constant now bounds
/// the 24-variable chain rather than equalling it — the conservative direction.
/// It is pinned by value, so a drift either way reddens here.
#[test]
fn the_genesis_threshold_budget_is_in_band_at_the_production_shape() {
    let at = |vars| chain_shape_rows(&ChainShape::new(&config(112, 20), vars));
    let (at_20, at_24) = (at(20), at(24));
    let budget = crate::genesis::PREPARED_LEG_ROWS;
    println!(
        "GENESIS BUDGET: {budget} rows against a chain of {at_20} at 20 variables and \
         {at_24} at 24, Q=112 grind=20 blowup=2 fold=4"
    );
    assert_eq!(budget, 175_066, "the routing constant is fixed");
    assert!(
        at_20 < at_24,
        "a stack of fewer variables must cost fewer chain rows, or the budget's \
         conservatism argument does not hold ({at_20} at 20, {at_24} at 24)"
    );
    assert!(
        budget >= at_20,
        "the threshold charges {budget} rows for a stack that costs {at_20} at the \
         block's 20 variables: pages would be left sparse that the opening could carry"
    );
    assert!(
        budget >= at_24,
        "the threshold charges {budget} rows, under the {at_24} the 24-variable chain \
         it bounds costs"
    );
}

/// ★ AND THE ROUTING DECISION DOES NOT SIT NEAR THAT BAND.
///
/// The block's three dense pages cost 2,100,474, 4,127,238 and 4,020,858 rows
/// by the sparse form, and its 27 zero pages cost 18 each. Whatever the chain
/// figure moves to within any plausible posture, the same three pages are
/// selected — which is the argument that this is a routing rule rather than a
/// tuning knob, made against the cost form rather than against the constant.
#[test]
fn the_blocks_genesis_routing_is_insensitive_to_the_chain_figure() {
    let cheapest_dense = 2_100_474usize;
    let dearest_sparse = 18usize;
    for stack_vars in 18..=25 {
        let rows = chain_shape_rows(&ChainShape::new(&config(112, 20), stack_vars));
        assert!(
            dearest_sparse <= rows && rows < cheapest_dense,
            "at {stack_vars} stacked variables the chain costs {rows} rows, which falls \
             outside ({dearest_sparse}, {cheapest_dense}) — the block's selection would \
             change with the posture and the pre-registered three pages are no longer \
             a property of the run"
        );
    }
}

/// ⛔⛔ THE THRESHOLD AND THE SPARSE CAP MUST NOT DISAGREE, OR THE PROGRAM
/// CANNOT BE BUILT AT ALL.
///
/// Two independent rules decide what happens to a genesis page. The two-part
/// routing rule in `crate::continuation` decides whether the PREPARED OPENING
/// carries it; [`super::preprocessed::MAX_SPARSE_INIT_ENTRIES`] decides whether
/// the sparse leg is willing to EMIT it, and refuses above the cap because a
/// column that dense has no cheap closed form.
///
/// If the threshold ever left a page sparse that the cap then refused, the page
/// would have no route at all: too dense to emit, not dense enough to stack,
/// and the emit-time refusal would fire on a program nobody could fix by
/// changing either constant alone. The two rules must therefore overlap, with
/// the threshold strictly the tighter one.
///
/// ⛔⛔ AND THE BOUND IS RE-DERIVED FROM THE LIVE RULE, NOT CARRIED OVER. Under
/// the retired single-page rule the densest page left sparse carried 9,724
/// entries; under the two-part rule it carries 9,730, because a page is now
/// charged its own marginal on top of the chain. ⚠ BOTH ARE `<= 60,000`, so a
/// test left at the old number stays GREEN while measuring a rule that no
/// longer exists — which is the only reason this is worth saying twice.
/// [`crate::genesis::densest_sparse_entries`] is where the quantity now
/// lives, so it moves when the rule does.
///
/// ★ THIS IS THE STATE THE BLOCK WAS ACTUALLY IN. V1j's block bundle arm
/// refused at that cap — "these preprocessed columns carry 116692 nonzero
/// entries ... the cap is 60000 entries" for page `0x0` — because the prepared
/// route did not exist yet and every genesis page went to the sparse leg. Once
/// the threshold routes the dense pages to the opening, no page reaching the
/// sparse leg can be within six times the cap, and ⛔ THE CAP SHOULD NEVER FIRE
/// AGAIN. A refusal from it after this lands is not a page that needs a bigger
/// cap; it is these two constants having drifted apart.
#[test]
fn every_page_the_threshold_leaves_sparse_is_one_the_sparse_leg_will_emit() {
    use crate::genesis::{
        BLOCK_STACK_VARS, PAGE_NUM_VARS, PREPARED_LEG_ROWS, chain_is_paid, densest_sparse_entries,
        fixed_stack_vars, marginal_stacked_rows, page_savings, sparse_leg_rows,
    };
    let num_vars = PAGE_NUM_VARS;
    let cap = super::preprocessed::MAX_SPARSE_INIT_ENTRIES;
    // ⚠ AT THE BLOCK'S BRACKET, WHICH IS NOW PART OF THE QUESTION. The bound
    // grows with the run's genesis page count — one entry per `num_vars` rows
    // of marginal — so a bound quoted without its bracket is a bound for one
    // run. The sweep below covers the rest.
    let marginal = marginal_stacked_rows(num_vars, BLOCK_STACK_VARS);
    let densest_sparse = densest_sparse_entries(num_vars, BLOCK_STACK_VARS);

    // ⛔ BOTH CONTRASTS WITH THE RETIRED RULE, because they are different
    // quantities and both have been quoted. Its BREAK-EVEN (the least S it
    // carried) was 9,725 against this rule's 9,732 at the block's bracket; its
    // DENSEST SPARSE page carried 9,724 against this rule's 9,731. `<= 60,000`
    // is true of all four, which is exactly why a test left at either old
    // number stays green while measuring a rule that no longer exists.
    let retired_break_even = (PREPARED_LEG_ROWS - num_vars) / num_vars + 1;
    println!(
        "ROUTE OVERLAP: at the block's bracket {BLOCK_STACK_VARS} (marginal {marginal}) \
         the densest page the rule can leave sparse carries {densest_sparse} entries \
         and the least it carries is {}, against a sparse-leg cap of {cap}. A LONE \
         page's bracket gives {}; the retired single-page rule's pair was {} and \
         {retired_break_even}.",
        densest_sparse + 1,
        densest_sparse_entries(num_vars, fixed_stack_vars(num_vars, 1)),
        retired_break_even - 1,
    );
    assert_eq!(retired_break_even, 9_725);
    assert_eq!(
        densest_sparse, 9_731,
        "the bound the cap must clear is the two-part rule's AT THE BLOCK'S BRACKET; a \
         lone page's bracket gives 9,730 and the retired single-page rule's pair was \
         9,724 / 9,725 — all four clear the cap, which is exactly why this must be \
         re-derived rather than re-read"
    );

    // ⚠ EXACT, BOTH WAYS — a bound asserted only from above could be any number
    // larger than the truth. The page at the bound must route sparse and the one
    // above it must not, or `densest_sparse_entries` is inverting the wrong form.
    assert!(!chain_is_paid(page_savings(
        num_vars,
        BLOCK_STACK_VARS,
        densest_sparse
    )));
    assert!(chain_is_paid(page_savings(
        num_vars,
        BLOCK_STACK_VARS,
        densest_sparse + 1
    )));

    assert!(
        densest_sparse <= cap,
        "a page carrying {densest_sparse} entries routes SPARSE and is then REFUSED by \
         the {cap}-entry cap: it has no route at all, and neither constant can be fixed \
         without the other"
    );

    // ⛔ AND THE MARGIN MUST NOT CLOSE WHEN THE LITERAL MOVES. The marginal is
    // a form of the run's own bracket, and the bound rises one entry per
    // `num_vars` rows as a run stands taller. The overlap is asserted over every
    // marginal up to four orders past the block's, which is where the
    // arithmetic says it would finally close:
    // `(PREPARED_LEG_ROWS + m - num_vars) / num_vars <= cap` fails above
    // `m = 904,952`. ⚠ A run would need more genesis pages than there are
    // addresses to reach that, so the sweep is deliberately far past anything
    // reachable.
    let mut m = marginal;
    while m <= 900_000 {
        let bound = (PREPARED_LEG_ROWS + m - num_vars) / num_vars;
        assert!(
            bound <= cap,
            "at marginal {m} the rule can leave a page of {bound} entries sparse, and \
             the sparse leg refuses above {cap}"
        );
        // The sparse leg it would then emit must be a leg, not a claim.
        assert!(sparse_leg_rows(num_vars, bound) > 0);
        m = (m * 2).max(m + 1);
    }
    // ⚠ AND THE CHECK CAN FAIL: one marginal past that point must breach the
    // cap, or the sweep above proves nothing about where the margin closes.
    assert!((PREPARED_LEG_ROWS + 1_000_000 - num_vars) / num_vars > cap);
}

/// ⛔⛔ A LOWER BOUND ON PART 1's MARGINAL, READ OFF THE EMITTER — AND
/// DELIBERATELY NOT A PIN.
///
/// `crate::genesis::marginal_stacked_rows` is a FORM whose last term is a
/// BOUND, and its pin — the form read against the differenced
/// `stacked_verify_cost` — lives in `whir_stacked_tests` and belongs to the lane
/// that owns that cost form.
///
/// ⛔ THIS TEST MUST NOT ASSERT THAT EQUALITY, and the reason is the whole
/// point of a pin. [`super::whir_stacked::weight_at_rows`] is a PARTIAL view:
/// it carries the `eq` and the prefix indicators, while `stacked_verify_cost`
/// pays three more terms per column outside it — and a fourth, an absorb into a
/// THREADED sponge whose row cost depends on where the previous columns left
/// the buffer. A second equality here, against the partial form, would
/// CONTRADICT the real pin the day it lands, and two pins on one constant is
/// precisely the duplication a pin exists to prevent.
///
/// ★ WHAT IT DOES ASSERT, and it is worth having: the two terms
/// `weight_at_rows` DOES account for, differenced across one more page inside
/// ONE power-of-two bracket so the stack height does not move — `eq` 90 plus
/// two indicators of six — and that the literal is at least that plus one. An
/// inequality cannot conflict with a measurement.
///
/// ⚠ THE `+ 1` IS THE SHARED `Sub`, AND DIFFERENCING IS WHAT SHOWS IT IS NOT A
/// MARGINAL. `weight_at_rows` emits one per prefix POSITION any column reads as
/// a zero bit, which is per-POLYNOMIAL: across 29 and 30 pages at one height
/// the term contributes ZERO, which is why `billed` is 102 and not 103. The
/// literal charges it anyway, so `>= billed + 1` is exactly the statement that
/// the literal contains every term this form can see.
#[test]
fn the_marginal_is_at_least_what_the_weight_term_bills() {
    use super::whir_stacked::weight_at_rows;
    use crate::genesis::{
        BLOCK_STACK_VARS, MAX_SPONGE_MARGINAL, PAGE_NUM_VARS, PAGE_PREPROCESSED_COLUMNS,
        STACKED_ROWS_PER_COLUMN, marginal_stacked_rows,
    };
    let marginal = marginal_stacked_rows(PAGE_NUM_VARS, BLOCK_STACK_VARS);

    // A page's two preprocessed columns settle at ONE point — its table's — so
    // the groups are the pages.
    let layout_for = |pages: usize| {
        let columns = pages * PAGE_PREPROCESSED_COLUMNS;
        let layout = stark::multilinear_table::global_layout(
            &[(columns, PAGE_NUM_VARS)],
            crate::zf_format::ZfFormat::DEFAULT.whir_stack,
        )
        .expect("a stack of whole pages");
        let group_of: Vec<usize> = (0..columns)
            .map(|column| column / PAGE_PREPROCESSED_COLUMNS)
            .collect();
        (layout, group_of)
    };

    // 29 and 30 pages both stand at the block's bracket, and in ONE polynomial
    // — or the difference would span two chains.
    let (at_29, groups_29) = layout_for(29);
    let (at_30, groups_30) = layout_for(30);
    assert_eq!(at_29.n_stack(), BLOCK_STACK_VARS);
    assert_eq!(at_30.n_stack(), BLOCK_STACK_VARS);
    assert_eq!(at_30.num_polys(), 1, "or the difference spans two chains");

    let rows_29 = weight_at_rows(&at_29, 0, &groups_29);
    let rows_30 = weight_at_rows(&at_30, 0, &groups_30);
    let billed = rows_30 - rows_29;
    println!(
        "MARGINAL: the weight closure alone bills {billed} rows for the thirtieth page \
         ({rows_29} -> {rows_30} at {} variables); the form charges {marginal}",
        at_30.n_stack()
    );

    // The two terms this form accounts for, to the row.
    assert_eq!(
        billed,
        5 * PAGE_NUM_VARS + PAGE_PREPROCESSED_COLUMNS * (BLOCK_STACK_VARS - PAGE_NUM_VARS)
    );
    assert_eq!(billed, 102);

    // ⛔ THE GAP, DECOMPOSED — a statement about which terms the form CONTAINS,
    // never about what the stack bills. Everything `weight_at_rows` cannot see
    // is the per-column rows and the sponge bound, and the shared `Sub` is in
    // neither number: it is per-POLYNOMIAL and differences to zero.
    assert_eq!(
        marginal - billed,
        PAGE_PREPROCESSED_COLUMNS * STACKED_ROWS_PER_COLUMN + MAX_SPONGE_MARGINAL,
        "the form charges {marginal} where the weight closure bills {billed}; the gap \
         must be exactly the per-column rows plus the sponge bound"
    );
    assert!(
        marginal > billed,
        "the form charges {marginal} rows for a page the weight closure alone bills \
         {billed} for: it would be below a term it must contain"
    );
}

/// ⚠ A LIMIT OF PART 2's SINGLE CHAIN TERM, STATED WHERE IT CAN BE MEASURED.
///
/// [`crate::genesis::PREPARED_LEG_ROWS`] prices ONE chain, and one chain
/// is what the stack costs while its columns fit one polynomial.
/// `global_layout` caps a stack at the production format's stack (`whir_stack`)
/// and spills the rest into another polynomial, each of which runs its own
/// chain — so past that width part 2 is weighing a set against a fraction of
/// what carrying it costs.
///
/// ⛔ THIS IS A PRICING LIMIT AND NOT A SOUNDNESS ONE. All three parties still
/// reach the same set from the same data; the rule would simply buy pages whose
/// keep it had under-quoted. It is recorded rather than guarded because the
/// block sits 85x under it and no run this prover has seen comes near — and if
/// one ever does, the fix is a chain term that counts polynomials, not a bigger
/// constant.
///
/// The limit is the stack's: 64 pages at the legacy 25, 256 at the production
/// format's 27, because `2 * pages * 2^18` cells must fit one polynomial.
#[test]
fn the_single_chain_term_prices_a_stack_of_at_most_two_hundred_fifty_six_pages() {
    use crate::genesis::{PAGE_NUM_VARS, PAGE_PREPROCESSED_COLUMNS};
    let per_page = PAGE_PREPROCESSED_COLUMNS;
    let max_stack_vars = crate::zf_format::ZfFormat::DEFAULT.whir_stack.get();

    let polys_at = |pages: usize| {
        stark::multilinear_table::global_layout(
            &[(pages * per_page, PAGE_NUM_VARS)],
            crate::zf_format::ZfFormat::DEFAULT.whir_stack,
        )
        .expect("a stack of whole pages")
        .num_polys()
    };
    // `2 * pages * 2^18` cells must fit `2^27`.
    let widest = 1 << (max_stack_vars - PAGE_NUM_VARS - 1);
    assert_eq!(widest, 256);
    assert_eq!(polys_at(widest), 1, "the last width that is one chain");
    assert!(
        polys_at(widest + 1) > 1,
        "one page past it must spill, or this boundary is not where it is claimed"
    );
    // The block carries three.
    assert_eq!(polys_at(3), 1);
}

/// ⛔ `PREPARED_LEG_ROWS` is a ROUTING constant and stays fixed
/// across formats. Under the `Auto` cap a chain costs slightly more rows (+2 an
/// opening at `c = 3`, plus the cap checks), and the constant still covers the
/// block's 20-variable stack and bounds the 24-variable chain.
#[test]
fn the_genesis_threshold_budget_still_bounds_the_chain_under_the_auto_cap() {
    let auto = |vars| {
        chain_shape_rows(&ChainShape::new(
            &config_with(112, 20, CapPolicy::Auto),
            vars,
        ))
    };
    let (at_20, at_24) = (auto(20), auto(24));
    let budget = crate::genesis::PREPARED_LEG_ROWS;
    println!(
        "GENESIS BUDGET cap=auto: {budget} rows against {at_20} at 20 variables, {at_24} at 24"
    );
    assert!(
        budget >= at_20,
        "the budget must still cover the 20-variable stack"
    );
    assert!(
        budget >= at_24,
        "the budget must still bound the 24-variable chain ({at_24})"
    );
}

/// ★ THE PRODUCTION DEFAULT CHAIN — what `chain_config` builds with no knob
/// set — is `first6` under the `Auto` cap, at blowup 2^1 and Q = 229, grinding
/// before its queries alone: P2's `whir_grind=query`, one 18-bit grind and one
/// nonce word a round. The opt-outs' configs are pinned beside it: blowup 2^2
/// (`LAMBDA_VM_ZF_WHIR_BLOWUP=4`, Q 114), 20 bits there too
/// (`LAMBDA_VM_ZF_WHIR_GRIND_BITS=20`, Q 112), and all three grinds at 20
/// bits (`whir_grind=all`).
///
/// The format also carries the block base's 4-ary cap
/// ([`crate::hash_pin::BLOCK_BASE`]), under every grind knob: a 4-ary chain
/// alone reads it (`ChainFormat::cap_policy_at`).
#[test]
#[cfg(not(feature = "test-security"))]
fn the_production_default_chain_is_first6_under_the_auto_cap() {
    let production = crate::multilinear_prove::chain_config_under(
        &crate::zf_format::ZfFormat::DEFAULT,
        &[(1, 25)],
    );
    let want = ChainConfig {
        grind: GrindBits::query_only(18),
        format: ChainFormat {
            cap: CapPolicy::Auto,
            folds: WhirFolds::First(FirstFold::new(6).expect("6")),
            stack: multilinear::whir_chain::StackVars::new(27).expect("27"),
            nonces: multilinear::whir_chain::NonceLayout::Spent,
            argue: multilinear::whir_chain::ArgueFormat::PerTable,
            arity4_cap: crate::hash_pin::BLOCK_BASE.arity4_cap,
            group: multilinear::whir_chain::GroupFold::PerPoly,
            leaves: multilinear::whir_chain::LeafOrder::Natural,
            round0: multilinear::whir_chain::Round0Trees::Each,
            final_poly: multilinear::whir_chain::FinalPoly::Off,
            rounds: multilinear::whir_chain::RoundForm::Fri,
        },
        log_blowup: 1,
        ..config(229, 0)
    };
    assert_eq!(production, want, "the production default's chain config");
    let shape = ChainShape::new(&production, 25);
    assert_eq!(shape.schedule, vec![6, 4, 4, 4, 4, 3], "first6 at 25");
    for r in 0..shape.rounds() {
        assert_eq!(shape.carries(r), [false, false, true], "round {r}");
    }
}

/// The blowup opt-out's chain config: `LAMBDA_VM_ZF_WHIR_BLOWUP=4` builds the
/// chain at blowup 2^2 and Q 114, 18 bits.
#[test]
#[cfg(not(feature = "test-security"))]
fn the_blowup_opt_out_chain_config_is_pinned() {
    let at4 = crate::multilinear_prove::chain_config_under(
        &crate::zf_format::ZfFormat {
            whir_blowup: 4,
            ..crate::zf_format::ZfFormat::DEFAULT
        },
        &[(1, 25)],
    );
    let want = ChainConfig {
        grind: GrindBits::query_only(18),
        format: ChainFormat {
            cap: CapPolicy::Auto,
            folds: WhirFolds::First(FirstFold::new(6).expect("6")),
            stack: multilinear::whir_chain::StackVars::new(27).expect("27"),
            nonces: multilinear::whir_chain::NonceLayout::Spent,
            argue: multilinear::whir_chain::ArgueFormat::PerTable,
            arity4_cap: crate::hash_pin::BLOCK_BASE.arity4_cap,
            group: multilinear::whir_chain::GroupFold::PerPoly,
            leaves: multilinear::whir_chain::LeafOrder::Natural,
            round0: multilinear::whir_chain::Round0Trees::Each,
            final_poly: multilinear::whir_chain::FinalPoly::Off,
            rounds: multilinear::whir_chain::RoundForm::Fri,
        },
        ..config(114, 0)
    };
    assert_eq!(at4, want, "the blowup-4 chain config");
}

/// The grind-bits opt-out's chain config: `LAMBDA_VM_ZF_WHIR_GRIND_BITS=20` at
/// blowup 2^2 (`LAMBDA_VM_ZF_WHIR_BLOWUP=4`) builds P2's chain at 20 bits and
/// Q 112.
#[test]
#[cfg(not(feature = "test-security"))]
fn the_grind_bits_opt_out_chain_config_is_pinned() {
    let at20 = crate::multilinear_prove::chain_config_under(
        &crate::zf_format::ZfFormat {
            whir_blowup: 4,
            whir_grind_bits: crate::zf_format::LEGACY_WHIR_GRIND_BITS,
            ..crate::zf_format::ZfFormat::DEFAULT
        },
        &[(1, 25)],
    );
    let want = ChainConfig {
        grind: GrindBits::query_only(20),
        format: ChainFormat {
            cap: CapPolicy::Auto,
            folds: WhirFolds::First(FirstFold::new(6).expect("6")),
            stack: multilinear::whir_chain::StackVars::new(27).expect("27"),
            nonces: multilinear::whir_chain::NonceLayout::Spent,
            argue: multilinear::whir_chain::ArgueFormat::PerTable,
            arity4_cap: crate::hash_pin::BLOCK_BASE.arity4_cap,
            group: multilinear::whir_chain::GroupFold::PerPoly,
            leaves: multilinear::whir_chain::LeafOrder::Natural,
            round0: multilinear::whir_chain::Round0Trees::Each,
            final_poly: multilinear::whir_chain::FinalPoly::Off,
            rounds: multilinear::whir_chain::RoundForm::Fri,
        },
        ..config(112, 0)
    };
    assert_eq!(at20, want, "the 20-bit chain config");
}

/// The grind opt-out's chain config: `LAMBDA_VM_ZF_WHIR_GRIND=all` with
/// `LAMBDA_VM_ZF_WHIR_GRIND_BITS=20` at blowup 2^2 (`LAMBDA_VM_ZF_WHIR_BLOWUP=4`)
/// builds the chain as it was before P2: 20-bit grinds before all three
/// challenges and three nonce words a round.
#[test]
#[cfg(not(feature = "test-security"))]
fn the_grind_opt_out_chain_config_is_pinned() {
    let opt_out = crate::multilinear_prove::chain_config_under(
        &crate::zf_format::ZfFormat {
            whir_blowup: 4,
            whir_grind: crate::zf_format::WhirGrind::All,
            whir_grind_bits: crate::zf_format::LEGACY_WHIR_GRIND_BITS,
            ..crate::zf_format::ZfFormat::DEFAULT
        },
        &[(1, 25)],
    );
    let want = ChainConfig {
        format: ChainFormat {
            cap: CapPolicy::Auto,
            folds: WhirFolds::First(FirstFold::new(6).expect("6")),
            stack: multilinear::whir_chain::StackVars::new(27).expect("27"),
            nonces: multilinear::whir_chain::NonceLayout::Three,
            argue: multilinear::whir_chain::ArgueFormat::PerTable,
            arity4_cap: crate::hash_pin::BLOCK_BASE.arity4_cap,
            group: multilinear::whir_chain::GroupFold::PerPoly,
            leaves: multilinear::whir_chain::LeafOrder::Natural,
            round0: multilinear::whir_chain::Round0Trees::Each,
            final_poly: multilinear::whir_chain::FinalPoly::Off,
            rounds: multilinear::whir_chain::RoundForm::Fri,
        },
        ..config(112, 20)
    };
    assert_eq!(opt_out, want, "the opt-out's chain config");
}

/// ⛔ `PREPARED_LEG_ROWS` stays FIXED under the fold knob, and
/// this is what makes that safe: under each first fold the constant still
/// covers the block's 20-variable stack, so no page is left sparse that the
/// opening could carry. The bound on the 24-variable chain above is the
/// default schedule's only.
#[test]
fn the_genesis_threshold_budget_still_covers_the_stack_under_each_first_fold() {
    let budget = crate::genesis::PREPARED_LEG_ROWS;
    for k0 in [5, 6] {
        let rows = chain_shape_rows(&ChainShape::new(&first_fold_config(112, 20, k0), 20));
        println!("GENESIS BUDGET first{k0}: {budget} rows against a chain of {rows} at 20");
        assert!(
            budget >= rows,
            "first{k0}: the threshold charges {budget} rows for a stack that costs {rows}"
        );
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Keccak over every instruction and the arena schema, as `Debug` prints them.
pub(super) fn program_digest(program: &LfmProgram) -> String {
    use digest::Digest;
    let mut h = crypto::hash::platform_keccak::PlatformKeccak256::new();
    for instr in &program.instrs {
        h.update(format!("{instr:?}\n").as_bytes());
    }
    h.update(format!("{:?}", program.arena_schema).as_bytes());
    hex(&h.finalize())
}
