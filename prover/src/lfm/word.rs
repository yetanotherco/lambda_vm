//! A machine word holds four Goldilocks felts. Digests use all four lanes. Base words use lane 0
//! and cubic extensions use lanes 0–2; typed memory bus tokens enforce zero in the other lanes.

use crate::tables::types::{EXT_DEGREE, FE, FEE};

/// One machine word / memory cell: four Goldilocks elements.
pub type LfmWord = [FE; 4];

/// Number of felt lanes in a word.
pub const WORD_LANES: usize = 4;

/// A base field value embedded as a word: `(v, 0, 0, 0)`.
pub fn base_word(v: FE) -> LfmWord {
    [v, FE::zero(), FE::zero(), FE::zero()]
}

/// An Fp3 extension value embedded as a word: `(a0, a1, a2, 0)` (under the
/// PoC feature `ext4`, the quartic's four coordinates fill the word).
pub fn ext_word(e: &FEE) -> LfmWord {
    let mut w = [FE::zero(); WORD_LANES];
    w[..EXT_DEGREE].copy_from_slice(e.value());
    w
}

/// Reads a word as a base value. `None` unless lanes 1–3 are zero — mirrors
/// the bus-level rule that a base receive carries constant zero high lanes.
pub fn word_as_base(w: &LfmWord) -> Option<FE> {
    (w[1] == FE::zero() && w[2] == FE::zero() && w[3] == FE::zero()).then(|| w[0])
}

/// Reads a word as an extension value. `None` unless the lanes past
/// `EXT_DEGREE` are zero (lane 3 on the cubic; none under `ext4`).
pub fn word_as_ext(w: &LfmWord) -> Option<FEE> {
    w[EXT_DEGREE..]
        .iter()
        .all(|l| *l == FE::zero())
        .then(|| FEE::new(core::array::from_fn(|i| w[i])))
}
