//! The width-16 instance's known answers, and the checks that make them bind.
//!
//! The vectors in [`super::kat`] come from `scripts/poseidon1/p1_params.py`,
//! a Python reference written from the Poseidon paper, and are reproduced by
//! two implementations we did not write: Plonky3's generator's reference
//! permutation and Plonky3's Rust `Poseidon1` (sparse partial rounds) fed
//! these constants (lane note `I-HASH.md` §1). The permutation below exists
//! only to pin [`super::constants`] to them.

use math::field::element::FieldElement;
use math::field::goldilocks::GoldilocksField;

use super::constants::{MDS_CIRC_ROW, ROUND_CONSTANTS};
use super::kat::PERMUTATION_VECTORS;
use super::*;

type Fp = FieldElement<GoldilocksField>;

fn fp16(v: &[u64; STATE_FELTS]) -> [Fp; STATE_FELTS] {
    core::array::from_fn(|i| Fp::from(v[i]))
}

fn canon(v: &[Fp]) -> alloc::vec::Vec<u64> {
    v.iter().map(|f| f.canonical()).collect()
}

/// The textbook permutation over a constant table and an MDS row: every
/// round adds its constants, S-boxes every lane (a full round) or lane 0 (a
/// partial one) by `x^7`, then multiplies by the circulant MDS.
fn permute_with(
    rc: &[[u64; STATE_FELTS]; NUM_ROUNDS],
    mds_row: &[u64; STATE_FELTS],
    state: [Fp; STATE_FELTS],
) -> [Fp; STATE_FELTS] {
    let mut s = state;
    for (r, rc) in rc.iter().enumerate() {
        for (v, c) in s.iter_mut().zip(rc) {
            *v += Fp::from(*c);
        }
        let lanes = if is_full_round(r) { STATE_FELTS } else { 1 };
        for v in s.iter_mut().take(lanes) {
            *v = v.pow(ALPHA);
        }
        s = core::array::from_fn(|i| {
            (0..STATE_FELTS).fold(Fp::zero(), |acc, j| {
                acc + Fp::from(mds_row[(j + STATE_FELTS - i) % STATE_FELTS]) * s[j]
            })
        });
    }
    s
}

#[test]
fn the_permutation_matches_the_reference_vectors() {
    for (input, expected) in PERMUTATION_VECTORS.iter() {
        assert_eq!(
            canon(&permute_with(&ROUND_CONSTANTS, &MDS_CIRC_ROW, fp16(input))),
            expected.to_vec()
        );
    }
}

#[test]
fn a_one_bit_change_in_one_round_constant_breaks_every_vector() {
    // Mutation: the vectors must pin the LAST constant of the LAST round (the
    // one a truncated or off-by-one table would lose), not only the early ones.
    let mut rc = ROUND_CONSTANTS;
    rc[NUM_ROUNDS - 1][STATE_FELTS - 1] ^= 1;
    for (input, expected) in PERMUTATION_VECTORS.iter() {
        assert_ne!(
            canon(&permute_with(&rc, &MDS_CIRC_ROW, fp16(input))),
            expected.to_vec()
        );
    }
}

#[test]
fn a_one_bit_change_in_the_mds_row_breaks_every_vector() {
    let mut row = MDS_CIRC_ROW;
    row[STATE_FELTS - 1] ^= 1;
    for (input, expected) in PERMUTATION_VECTORS.iter() {
        assert_ne!(
            canon(&permute_with(&ROUND_CONSTANTS, &row, fp16(input))),
            expected.to_vec()
        );
    }
}

#[test]
fn the_round_counts_meet_the_papers_bounds_with_the_margin() {
    // Minimum before the margin: R_F = 6 (statistical, M = 128 <= (64 - 3)·17),
    // R_F + R_P >= 1 + ceil(64·log_7 2) + ceil(log_7 16) = 1 + 23 + 2 (interpolation).
    let log7_2 = core::f64::consts::LN_2 / 7f64.ln();
    let interp = 1 + (64.0 * log7_2).ceil() as usize + (16f64.ln() / 7f64.ln()).ceil() as usize;
    assert_eq!(interp, 26);
    let (rf_min, rp_min) = (6usize, interp - 6);
    assert_eq!(2 * HALF_FULL_ROUNDS, rf_min + 2);
    assert_eq!(PARTIAL_ROUNDS, (rp_min as f64 * 1.075).ceil() as usize);
}
