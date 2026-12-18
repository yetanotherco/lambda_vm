//! Shared public-word binding for the BLAKE3 W-LFM level legs.

use super::builder::{Ext, Felt, LfmBuilder};
use crate::tables::types::{FE, FEE};

const LANES_PER_WORD: usize = super::word::WORD_LANES;

pub struct HintedPublicWord {
    pub index: u32,
    pub halves: Vec<Felt>,
    pub lanes: Vec<Felt>,
}

/// The public balance required by a verified W-LFM child.
pub fn emit_public_balance(
    b: &mut LfmBuilder,
    words: &[HintedPublicWord],
    z: Ext,
    alpha: Ext,
) -> Ext {
    let bus = b.ext_const(&FEE::from(crate::tables::types::BusId::LfmPublic as u64));
    let one = b.ext_const(&FEE::one());
    // α¹..α⁵ — the index takes α, lane l takes α^{2+l}.
    let mut powers = Vec::with_capacity(1 + LANES_PER_WORD);
    powers.push(alpha);
    for i in 1..=LANES_PER_WORD {
        let next = b.emul(powers[i - 1], alpha);
        powers.push(next);
    }
    let mut acc: Option<Ext> = None;
    for word in words {
        // Design B census (tests only): one scope per word (their count is the child's).
        let _s = super::builder::census_hook::Scope::new("public_word");
        // The index is per word: a literal, never an interned value (whether an interned index
        // is a fresh constant row depends on what the program interned before it).
        let idx = b.felt_const(FE::from(word.index as u64));
        let idx_term = b.emul_base(powers[0], idx);
        let mut linear = b.eadd(bus, idx_term);
        for (l, lane) in word.lanes.iter().enumerate() {
            let term = b.emul_base(powers[1 + l], *lane);
            linear = b.eadd(linear, term);
        }
        let fingerprint = b.esub(z, linear);
        let term = b.ediv(one, fingerprint);
        acc = Some(match acc {
            None => term,
            Some(a) => b.eadd(a, term),
        });
    }
    acc.unwrap_or_else(|| b.ext_const(&FEE::zero()))
}

/// The cells a verified child hands to the join.
pub struct LegCells {
    /// The child's published words — index plus canonicity-guarded lanes. This
    /// is the binding legs' entire input, and the only thing a node learns about
    /// a child beyond "its proof verifies".
    pub publics: Vec<HintedPublicWord>,
    /// The child's own shared LogUp pair, exposed for the differential gates.
    pub z_alpha: (Ext, Ext),
}

/// Compare two child's public words lane by lane.
pub fn assert_words_equal(b: &mut LfmBuilder, x: &HintedPublicWord, y: &HintedPublicWord) {
    for (xl, yl) in x.lanes.iter().zip(&y.lanes) {
        let xe = xl.as_ext();
        let ye = yl.as_ext();
        b.assert_eq_ext(xe, ye);
    }
}
