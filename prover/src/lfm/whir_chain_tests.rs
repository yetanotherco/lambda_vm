//! Gates for the in-guest WHIR chain that are not tied to one hash.
//!
//! The chain's executed gates (honest proofs, tampers, grinds, caps, the
//! first fold, P2's nonce layout, the blowup and the posture) run over the
//! BLAKE3 base in `whir_b3_tests::chain`. What stays here is hash-free: the
//! two refusals no transcript reaches, the genesis routing constants and their
//! agreement with the sparse leg's cap, and the production chain configs.

#[cfg(not(feature = "test-security"))]
use multilinear::whir_chain::{
    CapPolicy, ChainConfig, ChainFormat, FirstFold, GrindBits, WhirFolds,
};

use crate::tables::types::FEE;

use super::builder::LfmBuilder;
use super::compiler::{LfmProgram, compile};
use super::executor::execute;
use super::validator::validate;
#[cfg(not(feature = "test-security"))]
use super::whir_chain::ChainShape;
use super::word::{LfmWord, ext_word};

/// The base the production chain configs below are written against: blowup
/// 2^2, fold 2^4, uncapped.
#[cfg(not(feature = "test-security"))]
fn config(num_queries: usize, grind: u8) -> ChainConfig {
    ChainConfig {
        log_blowup: 2,
        log_folding: 4,
        num_queries,
        grind: GrindBits::uniform(grind),
        format: ChainFormat {
            cap: CapPolicy::Off,
            ..ChainFormat::DEFAULT
        },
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
    execute(program, &[arena]).is_ok()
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

pub(super) fn hint_rows(program: &LfmProgram) -> usize {
    count_rows(program, |i| matches!(i, super::instr::Instr::Hint { .. }))
}

/// The genesis routing constants, pinned by value. Both are ROUTING
/// thresholds the prover, the verifier and the emitter agree on, not soundness
/// bounds; they were priced on the old felt-sponge cost form and are fixed.
#[test]
fn the_genesis_routing_constants_are_pinned() {
    assert_eq!(crate::genesis::PREPARED_LEG_ROWS, 175_066);
    assert_eq!(crate::genesis::MAX_SPONGE_MARGINAL, 3);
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

/// ★ THE PRODUCTION DEFAULT CHAIN — what `chain_config` builds with no knob
/// set — is `first6` under the `Auto` cap, at blowup 2^1 and Q = 229, grinding
/// before its queries alone: P2's `whir_grind=query`, one 18-bit grind and one
/// nonce word a round. The opt-outs' configs are pinned beside it: blowup 2^2
/// (`LAMBDA_VM_ZF_WHIR_BLOWUP=4`, Q 114), 20 bits there too
/// (`LAMBDA_VM_ZF_WHIR_GRIND_BITS=20`, Q 112), and all three grinds at 20
/// bits (`whir_grind=all`).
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

/// ★ Under `BlockFormat::DEFAULT` every block chain is the WHIR round form, so
/// the lean leaf check ([`super::whir_chain::LeafQuery::Lean`], the default's)
/// has no tail round at any stack up to the round form's bound: the tail
/// phase, the successor openings and the slot mux are other formats' code. The
/// day a default chain has a tail round, this refuses and the claim is
/// re-examined.
#[test]
fn the_default_formats_block_chains_have_no_tail_round() {
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let config = format.chain_config(&[(64, 21), (8, 20)]);
    assert!(
        matches!(
            config.format.rounds,
            multilinear::whir_chain::RoundForm::Whir(_)
        ),
        "the default's chains run the WHIR round form"
    );
    for n_stack in 20..=crate::block_whir::B3_ROUND_FORM_STACK_BOUND {
        let shape = super::whir_chain::ChainShape {
            query: format.leaf_query,
            ..super::whir_chain::ChainShape::for_hash(
                &config,
                n_stack,
                super::edsl::WrapHash::Blake3,
            )
        };
        assert!(shape.whir(), "stack 2^{n_stack}: the round form");
        assert!(
            (0..shape.rounds()).all(|r| !shape.tail_round(r)),
            "stack 2^{n_stack}: a tail round under the default"
        );
    }
}
