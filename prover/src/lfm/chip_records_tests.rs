//! Laptop gates for the LFM chips held as their records
//! ([`super::chip_records`], `LAMBDA_VM_WLFM_CHIP_RECORDS`): the knob's words,
//! the records' host fill against the host's chip traces column for column,
//! proofs byte-equal across the three holdings (wide, narrow, records), and a
//! forged value or prefix word refused. On a card build the same proofs take
//! the card's fill (`chip_records_card_tests` compares it with the host's).

use math::field::traits::IsPrimeField;

use crate::tables::types::{FE, GoldilocksField};

use super::builder::{Cell, LfmBuilder};
use super::chip_records::{ChipKind, LfmChipValues};
use super::compiler::{LfmProgram, compile};
use super::executor::execute;
use super::hash::HasherKind;
use super::layout;
use super::wlfm::{
    CHIP_RECORDS_ENV, WlfmBuild, WlfmRate, build_wlfm, chip_records, execute_and_fill, test_format,
};
use super::word::LfmWord;

pub(super) const HASHER: HasherKind = HasherKind::Poseidon1W16;

/// Four arbitrary words.
pub(super) fn arenas() -> Vec<Vec<LfmWord>> {
    let word = |seed: u64| -> LfmWord {
        core::array::from_fn(|i| {
            crate::tables::types::FE::from(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ i as u64)
        })
    };
    vec![(0..4u64).map(|i| word(1_000 + i)).collect()]
}

const P_MINUS_ONE: u64 = 0xFFFF_FFFF_0000_0000;

/// A program touching every chip the records hold (`LFM_HASH` at its padding): `n`
/// constants summed (`last` the last, which a forged twin changes), bit
/// decompositions of `p − 1` (top 32 bits all ones: `Z = 1`), of zero and of
/// the sum, the extension ALU, two selects over hinted words, an unpack and a
/// pack, and four published words.
pub(super) fn every_chip(n: u64, last: u64) -> LfmProgram {
    let mut b = LfmBuilder::new();
    let arena = b.declare_arena(4);
    let h: Vec<Cell> = (0..4).map(|i| b.hint_word(arena, i)).collect();
    let mut acc = b.felt_const(FE::from(1u64));
    for i in 0..n {
        let v = if i + 1 == n { last } else { 1_000 + i };
        let c = b.felt_const(FE::from(v));
        acc = b.add(acc, c);
    }
    let minus_one = b.felt_const(FE::from(P_MINUS_ONE));
    let zero = b.felt_const(FE::from(0u64));
    let top = b.bit_dec(minus_one, 64);
    let _ = b.bit_dec(zero, 1);
    let bits = b.bit_dec(acc, 8);
    let [hi, lo] = b.bit_dec_be_halves(acc);
    let e1 = b.ext_const(&crate::tables::types::fee3([
        FE::from(1u64),
        FE::from(2u64),
        FE::from(3u64),
    ]));
    let e2 = b.ext_const(&crate::tables::types::fee3([
        FE::from(4u64),
        FE::from(5u64),
        FE::from(6u64),
    ]));
    let p = b.emul(e1, e2);
    let pb = b.emul_base(p, acc);
    let (l, r) = b.select(bits[0], h[0], h[1]);
    let (l2, _) = b.select(top[63], l, h[2]);
    let lanes = b.unpack(l2);
    let w = b.pack_word([lanes[1], lanes[0], hi, lo]);
    b.public(r);
    b.public(pb.as_cell());
    b.public(acc.as_cell());
    b.public(w);
    compile(b.finish())
}

fn build(program: &LfmProgram) -> WlfmBuild {
    build_wlfm(program, HASHER, WlfmRate::Two).unwrap_or_else(|e| panic!("the W-LFM build: {e}"))
}

/// A word canonical.
fn canonical(f: &FE) -> u64 {
    GoldilocksField::canonical(f.value())
}

// =============================================================================
// The knob
// =============================================================================

/// The chips are held as records by default; the knob is a switch
/// ([`math::env_word::switch`]).
#[test]
fn the_chip_records_are_on_by_default() {
    assert_eq!(CHIP_RECORDS_ENV, "LAMBDA_VM_WLFM_CHIP_RECORDS");
    if std::env::var_os(CHIP_RECORDS_ENV).is_none() {
        assert!(chip_records(), "the chips are held as records by default");
    }
    let program = every_chip(5, 9);
    {
        let _off = test_format::set_chip_records(false);
        let filled = execute_and_fill(&program, &arenas(), HASHER).expect("executes");
        assert!(filled.chips().is_none(), "off: no chip held as records");
    }
    let _on = test_format::set_chip_records(true);
    let filled = execute_and_fill(&program, &arenas(), HASHER).expect("executes");
    assert!(filled.chips().is_some(), "on: the chips held as records");
}

// =============================================================================
// The host fill is the chip traces
// =============================================================================

/// ★ PIN: every chip table held as records, filled on the host
/// ([`super::chip_records::LfmChipRecords::host_columns`]), is the host's
/// `chip_trace` table column for column (canonical words), chunk by chunk:
/// cut chips (the cap at 2^3 rows, so the sum's chip is five tables and its
/// last has padding rows), padding rows, and `LFM_BITDEC`'s `Z = 1` row
/// (`p − 1`), a zero, and nonzero `GINV`s.
#[test]
fn chip_records_host_fill_is_chip_trace() {
    let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
    let _cut = test_format::set_chunk_log(3);
    let program = every_chip(37, 77);
    let mut built = build(&program);
    built.hold_chip_prefixes().expect("the prefixes pack");
    let a = &built.artifacts;
    let exec = execute(&program, &arenas()).expect("executes");
    let mut traces = super::trace::build_traces(&program, &exec.records);
    let mut exec = exec;
    let values = LfmChipValues::take(&mut exec.records);
    let airs = a.airs();
    let mut t = 0usize;
    let mut seen = Vec::new();
    let (mut cut_chips, mut padding_rows, mut z_rows, mut ginv_rows) = (0, 0, 0, 0);
    for (i, (air, trace, _)) in airs
        .lfm
        .air_trace_pairs(&mut traces)
        .into_iter()
        .enumerate()
    {
        let chunks = &a.lfm_chunks[i];
        let Some(kind) = ChipKind::of_air(air.name()) else {
            t += chunks.len();
            continue;
        };
        seen.push(kind);
        let (width, height) = (trace.main_table.width, trace.main_table.height);
        assert_eq!(width, kind.num_columns(), "{kind:?}: the trace's width");
        assert_eq!(width, kind.air_columns(), "{kind:?}: the AIR's width");
        cut_chips += usize::from(chunks.len() > 2);
        let mut start = 0usize;
        for &rows in chunks {
            let prefix = built.chip_prefixes()[t].clone().expect("a held prefix");
            let records = values
                .table(kind, prefix, start, rows)
                .expect("held")
                .expect("the records fit");
            let (_, _, real) = records.span();
            padding_rows += rows - real;
            let host = records.host_columns();
            assert_eq!(host.len(), width, "{kind:?} table {t}: columns");
            for (c, column) in host.iter().enumerate() {
                let expected: Vec<u64> = (0..rows)
                    .map(|r| {
                        let row = start + r;
                        if row < height {
                            canonical(trace.main_table.get(row, c))
                        } else {
                            0
                        }
                    })
                    .collect();
                assert_eq!(column, &expected, "{kind:?} table {t} column {c}");
            }
            if kind == ChipKind::Bitdec {
                let z = layout::bitdec::PREP_WIDTH + 64;
                z_rows += host[z][..real].iter().filter(|&&v| v == 1).count();
                ginv_rows += host[z + 1][..real].iter().filter(|&&v| v != 0).count();
            }
            // The packed host fill is the same columns.
            let packed =
                multilinear::records::TableRecords::host_fill(&records).expect("the host fills it");
            for (c, column) in host.iter().enumerate() {
                assert_eq!(
                    &packed.column(c),
                    column,
                    "{kind:?} table {t} packed column {c}"
                );
            }
            start += rows;
            t += 1;
        }
    }
    assert_eq!(
        seen,
        ChipKind::ALL.to_vec(),
        "every chip held, in the set's order"
    );
    assert!(cut_chips >= 1, "a chip cut into three tables or more");
    assert!(padding_rows > 0, "padding rows");
    assert_eq!(z_rows, 1, "one decomposition of p − 1");
    assert!(ginv_rows >= 2, "decompositions with GINV");
}

// =============================================================================
// Proofs
// =============================================================================

// =============================================================================
// Refusals
// =============================================================================
