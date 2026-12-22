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
        // The index is per word: a fresh constant row in every program, legs included (an
        // interned index would be a pool read, for an index below 64 of a leg's bus-id prologue,
        // so its body would depend on what the program interned before it).
        let idx = b.felt_fresh(FE::from(word.index as u64));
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lfm::instr::Instr;

    /// In a leg (no uniform literals, its bus ids interned up front) the public word's index is a
    /// fresh constant row of its own, not a read of the pool's constant of the same value.
    #[test]
    fn a_leg_index_is_not_a_pool_read() {
        let mut b = crate::lfm::wlfm_leg::wlfm_leg_builder();
        assert!(!b.uniform_literals());
        let pooled: Vec<Ext> = (0..8u64).map(|id| b.ext_const(&FEE::from(id))).collect();
        let pooled3 = b.felt_const(FE::from(3u64));
        let lane = b.felt_const(FE::from(9u64));
        let (z, alpha) = (pooled[5], pooled[6]);
        let before = b.instrs().len();
        let words = [HintedPublicWord {
            index: 3,
            halves: Vec::new(),
            lanes: vec![lane; LANES_PER_WORD],
        }];
        let _ = emit_public_balance(&mut b, &words, z, alpha);
        let emitted = &b.instrs()[before..];
        // A new constant row of the index's value, read by the index term.
        let fresh: Vec<u64> = emitted
            .iter()
            .filter_map(|i| match i {
                Instr::Const { out, value, .. } if value[0] == FE::from(3u64) => Some(out.0),
                _ => None,
            })
            .collect();
        assert_eq!(fresh.len(), 1, "one fresh row for the index");
        let reads_of = |a: u64| {
            emitted.iter().any(|i| {
                let mut r = Vec::new();
                i.reads_into(&mut r);
                r.iter().any(|x| x.0 == a)
            })
        };
        assert!(reads_of(fresh[0]), "the index term reads the fresh row");
        assert!(
            !reads_of(pooled3.0.0),
            "the index is not a pool read (base)"
        );
        assert!(
            !reads_of(pooled[3].0.0),
            "the index is not a pool read (bus id 3)"
        );
    }
}
