//! The challenge sampler's range test on the division-based nonzero gadget
//! (`edsl::is_nonzero`, `transcript_replay::candidate_out_of_range`): the bit
//! is exact for every value, it costs twelve `LFM_BALU` rows and two selects a
//! coordinate, the quotient the division leaves free at zero decides nothing,
//! and each forgery of the gadget's rows is refused by the one `LFM_BALU`
//! constraint it violates, and accepted with that constraint dropped.

use crate::tables::types::FE;

use super::builder::{Felt, LfmBuilder};
use super::chips::balu::{BaluConstraints, test_mutant};
use super::compiler::{LfmProgram, compile};
use super::edsl::{self, WrapHash};
use super::executor::{LfmExecError, LfmExecution, execute, execute_serial, test_alu};
use super::hash::HasherKind;
use super::instr::{Addr, BaseOp, Instr};
use super::transcript_replay::{
    Candidate, TranscriptReplay, candidate_out_of_range, felt_of_candidates,
};
use super::validator::validate;
use super::wlfm::{
    WlfmBuild, WlfmProof, WlfmRate, build_wlfm, prove_wlfm, prove_wlfm_traces, test_format,
    verify_wlfm,
};
use super::word::{LfmWord, base_word};

const HASHER: HasherKind = HasherKind::Poseidon1W16;
const P: u64 = 0xFFFF_FFFF_0000_0001;
const HI_MAX: u64 = 0xFFFF_FFFF;

fn build(program: &LfmProgram) -> WlfmBuild {
    build_wlfm(program, HASHER, WlfmRate::Two).unwrap_or_else(|e| panic!("the W-LFM build: {e}"))
}

fn arena(values: &[u64]) -> Vec<LfmWord> {
    values.iter().map(|&v| base_word(FE::from(v))).collect()
}

fn published(exec: &LfmExecution) -> u64 {
    exec.public_words[0].1[0].canonical()
}

/// A W-LFM proof of `exec`, the executor's witness however it was chosen: the
/// prover checks no constraint, so a forged witness proves as an honest one.
fn prove_execution(build: &WlfmBuild, program: &LfmProgram, exec: LfmExecution) -> WlfmProof {
    let filled = super::proof::lfm_fill_executed_under(program, exec, HASHER, 0.0, &Vec::new());
    prove_wlfm_traces(build, filled, true).unwrap_or_else(|e| panic!("the prover proves: {e}"))
}

/// One hinted felt `x`, `is_nonzero(x)` published.
fn nonzero_program() -> LfmProgram {
    let mut b = LfmBuilder::new().with_wrap_hash(WrapHash::Blake3);
    let a = b.declare_arena(1);
    let x = b.hint_felt(a, 0);
    let n = edsl::is_nonzero(&mut b, x);
    b.public(n.as_cell());
    let program = compile(b.finish());
    validate(&program).expect("admissible");
    program
}

/// A candidate's halves hinted (`lo`, then `hi`), its out-of-range bit
/// published.
fn range_program() -> LfmProgram {
    let mut b = LfmBuilder::new().with_wrap_hash(WrapHash::Blake3);
    let a = b.declare_arena(2);
    let c = Candidate {
        lo: b.hint_felt(a, 0),
        hi: b.hint_felt(a, 1),
    };
    let bit = candidate_out_of_range(&mut b, c);
    b.public(bit.as_cell());
    let program = compile(b.finish());
    validate(&program).expect("admissible");
    program
}

/// Two hinted candidates (`lo`, `hi` each) through `felt_of_candidates`, the
/// selection every BLAKE3 coordinate emits, its felt published.
fn selection_program() -> LfmProgram {
    let mut b = LfmBuilder::new().with_wrap_hash(WrapHash::Blake3);
    let a = b.declare_arena(4);
    let candidates: Vec<Candidate> = (0..2)
        .map(|i| Candidate {
            lo: b.hint_felt(a, 2 * i),
            hi: b.hint_felt(a, 2 * i + 1),
        })
        .collect();
    let felt: Felt = felt_of_candidates(&mut b, &candidates);
    b.public(felt.as_cell());
    let program = compile(b.finish());
    validate(&program).expect("admissible");
    program
}

/// The arena of [`selection_program`] for two 64-bit candidates.
fn pair_arena(pair: [u64; 2]) -> Vec<LfmWord> {
    arena(&[
        pair[0] & HI_MAX,
        pair[0] >> 32,
        pair[1] & HI_MAX,
        pair[1] >> 32,
    ])
}

/// The output cells of `program`'s base divisions, in program order.
fn division_cells(program: &LfmProgram) -> Vec<Addr> {
    program
        .instrs
        .iter()
        .filter_map(|i| match i {
            Instr::BaseAlu {
                op: BaseOp::Div,
                out,
                ..
            } => Some(*out),
            _ => None,
        })
        .collect()
}

/// The bit cell `program`'s first select reads: candidate 0's out-of-range
/// bit, the last row of its second nonzero gadget.
fn first_select_bit(program: &LfmProgram) -> Addr {
    program
        .instrs
        .iter()
        .find_map(|i| match i {
            Instr::Select { bit, .. } | Instr::Mux { bit, .. } => Some(*bit),
            _ => None,
        })
        .expect("the selection selects")
}

/// ★ `is_nonzero` is the bit `[x ≠ 0]` at zero, one, two, `p − 1` and the
/// `u32` edges, executed and proved: three `LFM_BALU` rows and nothing else.
#[test]
fn is_nonzero_is_the_bit_executed_and_proved() {
    let _fast = test_format::set(Some(2));
    let program = nonzero_program();
    let alu = program
        .instrs
        .iter()
        .filter(|i| matches!(i, Instr::BaseAlu { .. }))
        .count();
    assert_eq!(alu, 3, "the gadget is three base ALU rows");
    assert!(
        !program
            .instrs
            .iter()
            .any(|i| matches!(i, Instr::BitDec { .. })),
        "the gadget decomposes nothing"
    );
    let build = build(&program);
    for x in [0, 1, 2, P - 1, HI_MAX, HI_MAX + 1] {
        let arenas = [arena(&[x])];
        let exec = execute(&program, &arenas, &HASHER)
            .unwrap_or_else(|e| panic!("{x:#x}: executes: {e:?}"));
        assert_eq!(published(&exec), u64::from(x != 0), "{x:#x}: the bit");
        let proof =
            prove_wlfm(&program, &build, &arenas).unwrap_or_else(|e| panic!("{x:#x}: proves: {e}"));
        assert_eq!(proof.public_words[0].1[0].canonical(), u64::from(x != 0));
        verify_wlfm(&build.artifacts, &proof, &proof.public_words)
            .unwrap_or_else(|e| panic!("{x:#x}: verifies: {e}"));
    }
}

/// ★ THE FREE QUOTIENT GIVES NOTHING. Every `0 / 0` of the range test written
/// as `0`, `1`, `7` or `p − 1` instead of the executor's `1`: each is an honest
/// witness (the division constraint holds for any quotient there), the
/// published bit is the host's at every corner, and each proof verifies. The
/// witness is checked to have taken the chosen value, so no vector is vacuous.
#[test]
fn the_free_quotient_gives_nothing() {
    use math::field::traits::HasDefaultTranscript;

    use crate::tables::types::GoldilocksField;

    let _fast = test_format::set(Some(2));
    let program = range_program();
    let build = build(&program);
    // The serial walk records base ALU rows in program order: the division
    // rows' positions among them.
    let division_rows: Vec<usize> = program
        .instrs
        .iter()
        .filter(|i| matches!(i, Instr::BaseAlu { .. }))
        .enumerate()
        .filter(|(_, i)| {
            matches!(
                i,
                Instr::BaseAlu {
                    op: BaseOp::Div,
                    ..
                }
            )
        })
        .map(|(k, _)| k)
        .collect();
    assert_eq!(division_rows.len(), 2, "one division a gadget");
    // (hi, lo): a gadget at zero in each, both at zero in two.
    let corners: [(u64, u64); 5] = [(0, 0), (0, 7), (HI_MAX, 0), (HI_MAX, 1), (HI_MAX, HI_MAX)];
    for (hi, lo) in corners {
        let want = u64::from(!GoldilocksField::candidate_in_range((hi << 32) | lo));
        for v in [0, 1, 7, P - 1] {
            let value = FE::from(v);
            let exec = {
                let _choice = test_alu::zero_over_zero(value);
                execute_serial(&program, &[arena(&[lo, hi])], &HASHER)
                    .unwrap_or_else(|e| panic!("({hi:#x}, {lo:#x}) at 0/0 = {v}: {e:?}"))
            };
            let at_zero = division_rows
                .iter()
                .map(|&k| &exec.records.balu[k])
                .filter(|r| r.a == FE::zero() && r.b == FE::zero() && r.out == value)
                .count();
            assert!(at_zero >= 1, "({hi:#x}, {lo:#x}): a gadget divides 0 by 0");
            assert_eq!(
                published(&exec),
                want,
                "({hi:#x}, {lo:#x}) at 0/0 = {v}: the bit is the host's"
            );
            let proof = prove_execution(&build, &program, exec);
            verify_wlfm(&build.artifacts, &proof, &proof.public_words)
                .unwrap_or_else(|e| panic!("({hi:#x}, {lo:#x}) at 0/0 = {v}: verifies: {e}"));
        }
    }
}

/// ★ COUNT PIN: a sampled coordinate costs exactly 12 `LFM_BALU` rows, no
/// `LFM_BITDEC` row and two selects: the range test's nine, the assert's two
/// and the recomposition's one. Pinned on the selection alone and on an
/// extension challenge drawn from the transcript under both BLAKE3 lowerings
/// (whose squeezes emit no base ALU row), where a lean program's selects are
/// one-output muxes.
#[test]
fn a_coordinate_costs_twelve_balu_rows_no_bitdec_and_two_selects() {
    let count = |program: &LfmProgram| {
        let mut balu = 0usize;
        let mut bitdec = 0usize;
        let mut selects = 0usize;
        for i in &program.instrs {
            match i {
                Instr::BaseAlu { .. } => balu += 1,
                Instr::BitDec { .. } => bitdec += 1,
                Instr::Select { .. } | Instr::Mux { .. } => selects += 1,
                _ => {}
            }
        }
        (balu, bitdec, selects)
    };
    assert_eq!(count(&selection_program()), (12, 0, 2), "one coordinate");
    for lean in [false, true] {
        let mut b = LfmBuilder::new()
            .with_wrap_hash(WrapHash::Blake3)
            .with_b3_lean(lean);
        let mut t = TranscriptReplay::new(b"seed");
        let e = t.sample_ext(&mut b);
        b.public(e.as_cell());
        let program = compile(b.finish());
        assert_eq!(
            count(&program),
            (36, 0, 6),
            "lean {lean}: an extension challenge is three coordinates"
        );
    }
}

/// ★ MUTATION: at `x = 0` the gadget's last row `n = x·q` is held to zero by
/// the multiplication constraint alone. Candidate 0 is `7` (in range), so its
/// out-of-range gadget reads `w = 0`; the forged witness writes `n = 1` there,
/// the selection takes candidate 1 (`9`) and the proof claims the challenge
/// `9` where the host draws `7`. Refused; accepted with the multiplication
/// constraint dropped.
#[test]
fn a_forged_product_at_zero_is_refused_by_the_multiplication_constraint() {
    let _fast = test_format::set(Some(2));
    let program = selection_program();
    let bit = first_select_bit(&program);
    let arenas = [pair_arena([7, 9])];
    let honest = execute_serial(&program, &arenas, &HASHER).expect("executes");
    assert_eq!(published(&honest), 7, "the host's challenge");
    let run = |drop: bool| {
        let _mutant = test_mutant::set(BaluConstraints {
            drop_mul: drop,
            ..BaluConstraints::default()
        });
        let build = build(&program);
        let exec = {
            let _forged = test_alu::forge(&[(bit, FE::one())]);
            execute_serial(&program, &arenas, &HASHER).expect("the forged witness executes")
        };
        assert_eq!(published(&exec), 9, "the forgery claims candidate 1");
        let proof = prove_execution(&build, &program, exec);
        verify_wlfm(&build.artifacts, &proof, &proof.public_words)
    };
    assert!(
        run(false).is_err(),
        "the multiplication constraint refuses n = 1 at x = 0"
    );
    run(true).unwrap_or_else(|e| panic!("with it dropped the forgery is accepted: {e}"));
}

/// ★ MUTATION: at `x ≠ 0` the quotient is forced to `1 / x` by the division
/// constraint alone. Candidate 0 is `7`, so its high-half gadget reads
/// `g = 2^32 − 1 ≠ 0`; the forged witness writes `q = 0` there, the gadget
/// reports `g = 0` (the high half maximal), `w = lo = 7` is nonzero, and the
/// selection takes candidate 1 (`9`) for an in-range candidate 0. Refused;
/// accepted with the division constraint dropped.
#[test]
fn a_forged_quotient_at_nonzero_is_refused_by_the_division_constraint() {
    let _fast = test_format::set(Some(2));
    let program = selection_program();
    let divisions = division_cells(&program);
    assert_eq!(divisions.len(), 3, "two gadgets, then the assert");
    let arenas = [pair_arena([7, 9])];
    let run = |drop: bool| {
        let _mutant = test_mutant::set(BaluConstraints {
            drop_div: drop,
            ..BaluConstraints::default()
        });
        let build = build(&program);
        let exec = {
            let _forged = test_alu::forge(&[(divisions[0], FE::zero())]);
            execute_serial(&program, &arenas, &HASHER).expect("the forged witness executes")
        };
        assert_eq!(published(&exec), 9, "the forgery claims candidate 1");
        let proof = prove_execution(&build, &program, exec);
        verify_wlfm(&build.artifacts, &proof, &proof.public_words)
    };
    assert!(
        run(false).is_err(),
        "the division constraint refuses q ≠ 1/x at x ≠ 0"
    );
    run(true).unwrap_or_else(|e| panic!("with it dropped the forgery is accepted: {e}"));
}

/// ★ MUTATION: forge both the range gadget's quotient and the selected
/// candidate's canonicality assertion: two divisions, both checked by
/// `LFM_BALU`'s one division constraint. Writing `q = 0` in candidate 0's
/// second gadget makes the selection take `p + 5` and publish `5` where the
/// host draws `9`; the canonicality assertion then divides `6` by `0`, which
/// has no quotient, so the forgery must write one there too. Refused; with the
/// division constraint dropped (for every row) the forged proof verifies.
///
/// The assertion closes this direction on its own: with only the gadget
/// forged, the selection takes `p + 5` and the assertion's `6 / 0` has no
/// witness at all (the executor stops there), so a forged gadget alone never
/// reaches a proof.
#[test]
fn an_out_of_range_selection_requires_bypassing_both_division_checks() {
    let _fast = test_format::set(Some(2));
    let program = selection_program();
    let divisions = division_cells(&program);
    assert_eq!(divisions.len(), 3, "two gadgets, then the assert");
    let arenas = [pair_arena([P + 5, 9])];
    let honest = execute_serial(&program, &arenas, &HASHER).expect("executes");
    assert_eq!(published(&honest), 9, "the host's challenge");
    let run = |drop: bool| {
        let _mutant = test_mutant::set(BaluConstraints {
            drop_div: drop,
            ..BaluConstraints::default()
        });
        let build = build(&program);
        let exec = {
            let _forged =
                test_alu::forge(&[(divisions[1], FE::zero()), (divisions[2], FE::zero())]);
            execute_serial(&program, &arenas, &HASHER).expect("the forged witness executes")
        };
        assert_eq!(published(&exec), 5, "the forgery claims p + 5 mod p");
        let proof = prove_execution(&build, &program, exec);
        verify_wlfm(&build.artifacts, &proof, &proof.public_words)
    };
    assert!(
        run(false).is_err(),
        "the forged range gadget and canonicality assertion violate division"
    );
    run(true).unwrap_or_else(|e| panic!("with it dropped the forgery is accepted: {e}"));
    // The gadget's division alone forged: the assertion has no execution.
    let gadget_only = {
        let _forged = test_alu::forge(&[(divisions[1], FE::zero())]);
        execute_serial(&program, &arenas, &HASHER)
    };
    assert!(
        matches!(gadget_only, Err(LfmExecError::DivByZero { .. })),
        "with only the gadget forged the canonicality assertion divides 6 by 0: {:?}",
        gadget_only.as_ref().map(published)
    );
}

/// A lean program (lean BLAKE3 compressions, so its one-output selects are
/// `LEAN_MUX` rows, as in the default block's levels) that draws one felt
/// challenge from a transcript and publishes it.
fn lean_sample_program() -> LfmProgram {
    let mut b = LfmBuilder::new()
        .with_wrap_hash(WrapHash::Blake3)
        .with_b3_lean(true);
    let mut t = TranscriptReplay::new(b"seed");
    let f = t.sample_felt(&mut b);
    b.public(f.as_cell());
    let program = compile(b.finish());
    validate(&program).expect("admissible");
    program
}

/// ★ MUTATION: [`a_forged_product_at_zero_is_refused_by_the_multiplication_constraint`]
/// through the lean one-output mux (`LEAN_MUX`), the lowering the default
/// block's levels use: a felt drawn from a lean transcript, its first
/// candidate's out-of-range bit (in range: 0) forged to 1, so the mux takes
/// the second candidate and the proof claims another challenge than the
/// host draws. Refused at proof level; accepted with the multiplication
/// constraint dropped.
#[test]
fn a_forged_range_bit_through_the_lean_mux_is_refused() {
    let _fast = test_format::set(Some(2));
    let program = lean_sample_program();
    let first = program
        .instrs
        .iter()
        .find(|i| matches!(i, Instr::Select { .. } | Instr::Mux { .. }))
        .expect("the sample selects");
    assert!(
        matches!(first, Instr::Mux { .. }),
        "the lean program lowers the sampler's selection to the mux: {first:?}"
    );
    let bit = first_select_bit(&program);
    let honest = execute_serial(&program, &[], &HASHER).expect("executes");
    let run = |drop: bool| {
        let _mutant = test_mutant::set(BaluConstraints {
            drop_mul: drop,
            ..BaluConstraints::default()
        });
        let build = build(&program);
        let exec = {
            let _forged = test_alu::forge(&[(bit, FE::one())]);
            execute_serial(&program, &[], &HASHER).expect("the forged witness executes")
        };
        assert_ne!(
            published(&exec),
            published(&honest),
            "the forgery claims another challenge"
        );
        let proof = prove_execution(&build, &program, exec);
        verify_wlfm(&build.artifacts, &proof, &proof.public_words)
    };
    assert!(
        run(false).is_err(),
        "the multiplication constraint refuses the forged bit under the lean mux"
    );
    run(true).unwrap_or_else(|e| panic!("with it dropped the forgery is accepted: {e}"));
}
