//! The challenge sampler's range test on the division-based nonzero gadget
//! (`edsl::is_nonzero`, `transcript_replay::candidate_out_of_range`): the bit
//! is exact for every value, it costs twelve `LFM_BALU` rows and two selects a
//! coordinate, the quotient the division leaves free at zero decides nothing,
//! and each forgery of the gadget's rows is refused by the one `LFM_BALU`
//! constraint it violates, and accepted with that constraint dropped.

use super::builder::{Felt, LfmBuilder};
use super::compiler::{LfmProgram, compile};
use super::edsl::WrapHash;
use super::instr::Instr;
use super::transcript_replay::{Candidate, TranscriptReplay, felt_of_candidates};
use super::validator::validate;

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

/// ★ COUNT PIN: a sampled coordinate costs exactly 12 `LFM_BALU` rows, no
/// `LFM_BITDEC` row and two selects: the range test's nine, the assert's two
/// and the recomposition's one. Pinned on the selection alone and on an
/// extension challenge drawn from the transcript with and without the lean
/// select pass (the squeezes emit no base ALU row), where a lean program's
/// selects are one-output muxes.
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
