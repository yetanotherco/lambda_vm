//! Emit `whir_commit::fold_coset` to reduce an opened block to one query value for the next round.
//! Each level pairs opposite points:
//!
//! ```text
//!     out[t] = ½·(a + b) + α·(½·x⁻¹)·(a − b),   a = v[t], b = v[t + half]
//! ```
//!
//! Squaring gives the next-level point because the coset index reduces modulo half the order:
//!
//! ```text
//!     (g²)^(p mod n/2) = g^(2p − k·n) = g^(2p) = (g^p)²
//! ```

use multilinear::whir::Domain;

use crate::tables::types::{FE, GoldilocksField};

use super::builder::{Bit, Ext, LfmBuilder};
use super::word::{LfmWord, base_word};

// ============================================================================
// The lean fold
// ============================================================================

/// A round's folding challenges as the lean fold consumes them: `½·α` per level,
/// computed ONCE per round rather than once per query, plus the half itself.
pub struct LeanAlphas {
    half_alphas: Vec<Ext>,
    half: super::builder::Felt,
}

/// [`LeanAlphas`] for one round: one `MulBase` a level.
pub fn prepare_lean_alphas(b: &mut LfmBuilder, alphas: &[Ext]) -> LeanAlphas {
    let (half_alphas, half) = kc_body::fold::prepare_lean_alphas(b, alphas);
    LeanAlphas { half_alphas, half }
}

pub(crate) fn two_inv() -> FE {
    (FE::one() + FE::one())
        .inv()
        .expect("2 is invertible in Goldilocks")
}

/// ★ `whir_commit::fold_coset`, emitted lean — the same value, in three
/// extension rows a folded value and none in the base field.
///
/// Each level's output is rewritten around the SECOND value of its pair:
///
/// ```text
///     ½·(a + c) + ½·α·x⁻¹·(a − c)  =  (a − c)·w + c,    w = ½ + ½·α·x⁻¹
/// ```
///
/// and along a level `x_t = x_0·η^t`, so `½·α·x_t⁻¹ = u·η^(−t)` with
/// `u = ½·α·x_0⁻¹` — ONE extension product a level. Per slot that leaves
/// `w = u·η^(−t) + ½` (a `MulAdd` against the program constant `η^(−t)`),
/// `a − c`, and the `MulAdd` that joins them: three `LFM_XALU` rows, where the
/// form above as written pays five plus a base `Div` for `½·x⁻¹` and a base
/// `Mul` to step `x`. No reciprocal is taken at all: `x_0⁻¹ = g^(−p)` comes
/// straight out of [`pow_bits`] over the INVERSE factors `g^(−2^i)`, and each
/// level after the first squares it (`(x²)⁻¹ = (x⁻¹)²`, the module doc's
/// identity inverted).
///
/// Rows: `2·index_bits` (the point) + `levels − 1` (squarings) + `levels` (the
/// `u` of each level) + `3·(block − 1)`; see [`fold_coset_rows_lean`]. The
/// `½·α` of [`prepare_lean_alphas`] are per ROUND and not counted here.
pub fn emit_fold_coset_lean(
    b: &mut LfmBuilder,
    values: &[Ext],
    domain: &Domain<GoldilocksField>,
    index_bits: &[Bit],
    prepared: &LeanAlphas,
) -> Ext {
    use kc_body::ConstUse::Pool;
    // `x_0⁻¹ = g^(−p)`, from the index's bits against the inverse factors `g^(−2^i)` (by
    // squaring the one before: one squaring a bit, not a power each).
    let factors = fold_point_factors(domain, index_bits.len());
    let levels = prepared.half_alphas.len();
    kc_body::fold::emit_fold_coset_lean(
        b,
        values,
        index_bits,
        factors.iter().map(|f| Pool(*f)),
        Pool(FE::one()),
        &prepared.half_alphas,
        prepared.half,
        coset_strides(domain, levels).map(Pool),
    )
}

/// The lean fold's point factors `g^(−2^i)`, `i < bits`, by squaring the one before (one
/// squaring a bit, not a power each): program constants of the domain.
pub(crate) fn fold_point_factors(domain: &Domain<GoldilocksField>, bits: usize) -> Vec<FE> {
    let generator_inv = domain
        .generator()
        .inv()
        .expect("a domain generator is nonzero");
    let mut factors: Vec<FE> = Vec::with_capacity(bits);
    let mut f = generator_inv;
    for _ in 0..bits {
        factors.push(f);
        f = f.square();
    }
    factors
}

/// [`emit_fold_coset_lean`] from its point `x_0⁻¹` already computed (a cell): the levels'
/// strides `η^(−t)` are `domain`'s `2^levels`-th roots, the same for every domain of at least
/// `2^levels` points, so a caller whose domain is data (route 2) passes any such one.
#[cfg(test)]
pub(crate) fn emit_fold_coset_lean_at(
    b: &mut LfmBuilder,
    values: &[Ext],
    domain: &Domain<GoldilocksField>,
    x_inv: super::builder::Felt,
    prepared: &LeanAlphas,
) -> Ext {
    let levels = prepared.half_alphas.len();
    kc_body::fold::emit_fold_coset_lean_at(
        b,
        values,
        x_inv,
        &prepared.half_alphas,
        prepared.half,
        coset_strides(domain, levels).map(kc_body::ConstUse::Pool),
    )
}

/// The lean fold's slot constants `η^(−t)` (`t ≥ 1`), level by level: each level's stride is
/// its domain's generator to the domain's size over the level's values, inverted, and a level's
/// domain is the one before squared. Program constants, computed as the body reads them.
pub(crate) fn coset_strides(
    domain: &Domain<GoldilocksField>,
    levels: usize,
) -> impl Iterator<Item = FE> {
    let mut d = domain.clone();
    (0..levels).flat_map(move |level| {
        if level > 0 {
            d = d
                .squared()
                .expect("a domain of at least two points squares");
        }
        let len = 1usize << (levels - level);
        let eta_inv = d
            .generator()
            .pow((d.size() / len) as u64)
            .inv()
            .expect("a coset stride is nonzero");
        (1..len / 2).scan(FE::one(), move |eta_t, _| {
            *eta_t *= eta_inv;
            Some(*eta_t)
        })
    })
}

/// INSTRUCTIONS [`emit_fold_coset_lean`] emits for a block of `block` values
/// with a query index of `index_bits` bits:
///
/// ```text
///     2·index_bits + 3·(block − 1) + 2·levels − 1
/// ```
///
/// `2·index_bits` for the point, three rows an output slot (`block − 1` of them
/// across the levels), one `u` a level and one squaring a level after the first.
pub const fn fold_coset_rows_lean(block: usize, index_bits: usize) -> usize {
    if block <= 1 {
        // `fold_coset` returns `values[0]` lifted when there is nothing to fold
        // and the emitter returns the wire. No chain reaches it — a round folds
        // at least one variable — and it is stated rather than left to
        // underflow `block − 1`.
        return 0;
    }
    let levels = block.trailing_zeros() as usize;
    2 * index_bits + 3 * (block - 1) + 2 * levels - 1
}

/// Rows [`prepare_lean_alphas`] emits for a round of `levels` levels: one
/// `MulBase` each.
pub const fn lean_prepare_rows(levels: usize) -> usize {
    levels
}

/// Return the distinct inverse-point and coset factors. Every later level's factor is a power
/// already present in level zero, so deduplicate by value.
pub fn fold_coset_constants_lean(
    domain: &Domain<GoldilocksField>,
    levels: usize,
    index_bits: usize,
) -> Vec<LfmWord> {
    if levels == 0 {
        return Vec::new();
    }
    let n = domain.size() as u128;
    let block = 1u128 << levels;
    let generator_inv = domain
        .generator()
        .inv()
        .expect("a domain generator is nonzero");
    let mut exponents = vec![0u128];
    for i in 0..index_bits {
        exponents.push((1u128 << i) % n);
    }
    for s in 1..block / 2 {
        exponents.push((s * (n / block)) % n);
    }
    let mut words: Vec<LfmWord> = Vec::new();
    for e in exponents {
        let word = base_word(generator_inv.pow(e as u64));
        if !words.contains(&word) {
            words.push(word);
        }
    }
    let half = base_word(two_inv());
    if !words.contains(&half) {
        words.push(half);
    }
    words
}

/// A round's fold, prepared once per round and applied once per query: the
/// round's `½·α` ([`prepare_lean_alphas`]), then [`emit_fold_coset_lean`] a
/// query.
pub struct RoundFold(LeanAlphas);

impl RoundFold {
    /// Prepare the round's challenges: one `MulBase` a level.
    pub fn prepare(b: &mut LfmBuilder, alphas: &[Ext]) -> Self {
        RoundFold(prepare_lean_alphas(b, alphas))
    }

    /// Fold one opened block at one query.
    pub fn fold(
        &self,
        b: &mut LfmBuilder,
        values: &[Ext],
        domain: &Domain<GoldilocksField>,
        index_bits: &[Bit],
    ) -> Ext {
        emit_fold_coset_lean(b, values, domain, index_bits, &self.0)
    }

    /// [`Self::fold`] at a point computed by the caller ([`emit_fold_coset_lean_at`]).
    #[cfg(test)]
    pub(crate) fn fold_at(
        &self,
        b: &mut LfmBuilder,
        values: &[Ext],
        domain: &Domain<GoldilocksField>,
        x_inv: super::builder::Felt,
    ) -> Ext {
        emit_fold_coset_lean_at(b, values, domain, x_inv, &self.0)
    }
}

/// The pre-port emitter, kept as the stage-2 test oracle.
#[cfg(test)]
fn legacy_prepare_lean_alphas(b: &mut LfmBuilder, alphas: &[Ext]) -> LeanAlphas {
    let half = b.felt_const(two_inv());
    LeanAlphas {
        half_alphas: alphas.iter().map(|a| b.emul_base(*a, half)).collect(),
        half,
    }
}

#[cfg(test)]
mod kc_port_tests {
    use super::*;

    /// The ported preparation is the pre-port one instruction for instruction.
    #[test]
    fn ported_prepare_lean_alphas_matches_the_legacy_one() {
        use crate::tables::types::{FE, GoldilocksExtension};
        for uniform in [false, true] {
            let run = |legacy: bool| {
                let mut b = LfmBuilder::new().with_uniform_literals(uniform);
                let a: Vec<Ext> = (0..3u64)
                    .map(|i| b.ext_lit(&FE::from(7 + i).to_extension::<GoldilocksExtension>()))
                    .collect();
                let l = if legacy {
                    legacy_prepare_lean_alphas(&mut b, &a)
                } else {
                    prepare_lean_alphas(&mut b, &a)
                };
                format!("{:?} {:?} {:?}", b.instrs(), l.half_alphas, l.half)
            };
            assert_eq!(run(true), run(false), "uniform {uniform}");
        }
    }
}

/// The pre-port emitters, kept as the stage-2 test oracle.
#[cfg(test)]
mod legacy_coset {
    use super::*;

    pub(super) fn legacy_emit_fold_coset_lean(
        b: &mut LfmBuilder,
        values: &[Ext],
        domain: &Domain<GoldilocksField>,
        index_bits: &[Bit],
        prepared: &LeanAlphas,
    ) -> Ext {
        let _cs = super::super::builder::census_hook::Scope::new("emit_fold_coset_lean");
        let levels = prepared.half_alphas.len();
        assert_eq!(
            values.len(),
            1usize << levels,
            "a block holds one value per folded variable"
        );
        if levels == 0 {
            return values[0];
        }

        // `x_0⁻¹ = g^(−p)`, from the index's bits against the inverse factors.
        let generator_inv = domain
            .generator()
            .inv()
            .expect("a domain generator is nonzero");
        // `g^(−2^i)` by squaring the one before (one squaring a bit, not a power each).
        let mut factors: Vec<FE> = Vec::with_capacity(index_bits.len());
        let mut f = generator_inv;
        for _ in 0..index_bits.len() {
            factors.push(f);
            f = f.square();
        }
        let x_inv = super::super::edsl::pow_bits(b, index_bits, &factors, FE::one());
        legacy_emit_fold_coset_lean_at(b, values, domain, x_inv, prepared)
    }

    /// [`emit_fold_coset_lean`] from its point `x_0⁻¹` already computed (a cell): the levels'
    /// strides `η^(−t)` are `domain`'s `2^levels`-th roots, the same for every domain of at least
    /// `2^levels` points, so a caller whose domain is data (route 2) passes any such one.
    pub(super) fn legacy_emit_fold_coset_lean_at(
        b: &mut LfmBuilder,
        values: &[Ext],
        domain: &Domain<GoldilocksField>,
        x_inv: super::super::builder::Felt,
        prepared: &LeanAlphas,
    ) -> Ext {
        let _cs = super::super::builder::census_hook::Scope::new("emit_fold_coset_lean_at");
        let levels = prepared.half_alphas.len();
        assert_eq!(values.len(), 1usize << levels);
        let mut x_inv = x_inv;
        let half = prepared.half.as_ext();

        let mut current: Vec<Ext> = values.to_vec();
        let mut current_domain = domain.clone();
        for (level, half_alpha) in prepared.half_alphas.iter().enumerate() {
            if level > 0 {
                x_inv = b.mul(x_inv, x_inv);
            }
            let pairs = current.len() / 2;
            // This level's stride `η`, inverted: `η^(−t)` is a program constant per
            // slot, so the point never steps at run time.
            let eta_inv = current_domain
                .generator()
                .pow((current_domain.size() / current.len()) as u64)
                .inv()
                .expect("a coset stride is nonzero");
            let u = b.emul_base(*half_alpha, x_inv);

            let mut next = Vec::with_capacity(pairs);
            // `η^(−t)`, one product a slot.
            let mut eta_t = FE::one();
            for t in 0..pairs {
                let (a, c) = (current[t], current[t + pairs]);
                let w = if t == 0 {
                    b.eadd(u, half)
                } else {
                    eta_t *= eta_inv;
                    let step = b.felt_const(eta_t);
                    b.emul_add(u, step.as_ext(), half)
                };
                let difference = b.esub(a, c);
                next.push(b.emul_add(difference, w, c));
            }
            current = next;
            current_domain = current_domain
                .squared()
                .expect("a domain of at least two points squares");
        }

        current[0]
    }
}

#[cfg(test)]
mod kc_port_tests_coset {
    use super::*;
    use crate::tables::types::GoldilocksExtension;

    /// The ported lean coset fold (from the bits and from a point) is the pre-port one
    /// instruction for instruction and scope mark for scope mark, over zero to three levels and
    /// two domains, on interned and uniform builders with an open and a closed pool.
    #[test]
    fn ported_coset_fold_matches_the_legacy_one() {
        use super::super::builder::census_hook;
        let fee = |x: u64| FE::from(x).to_extension::<GoldilocksExtension>();
        for (uniform, closed) in [(false, false), (true, false), (true, true)] {
            for k in [4usize, 7] {
                let domain = Domain::<GoldilocksField>::new(k).expect("a two-adic domain");
                for levels in 0..=3usize {
                    let run = |legacy: bool| {
                        census_hook::ON.with(|o| o.set(true));
                        census_hook::N.with(|n| n.set(0));
                        census_hook::MARKS.with(|m| m.borrow_mut().clear());
                        let mut b = LfmBuilder::new().with_uniform_literals(uniform);
                        b.intern_release(&fold_coset_constants_lean(&domain, levels, 3));
                        if closed {
                            b.close_pool();
                        }
                        let values: Vec<Ext> = (0..1u64 << levels)
                            .map(|i| b.ext_lit(&fee(10 + i)))
                            .collect();
                        let alphas: Vec<Ext> = (0..levels as u64)
                            .map(|i| b.ext_lit(&fee(50 + i)))
                            .collect();
                        let prepared = prepare_lean_alphas(&mut b, &alphas);
                        let bits: Vec<Bit> = (0..3).map(|i| b.bit_const(i % 2 == 0)).collect();
                        let x_inv = b.felt_lit(FE::from(77u64));
                        if legacy {
                            let _ = legacy_coset::legacy_emit_fold_coset_lean(
                                &mut b, &values, &domain, &bits, &prepared,
                            );
                            let _ = legacy_coset::legacy_emit_fold_coset_lean_at(
                                &mut b, &values, &domain, x_inv, &prepared,
                            );
                        } else {
                            let _ =
                                emit_fold_coset_lean(&mut b, &values, &domain, &bits, &prepared);
                            let _ =
                                emit_fold_coset_lean_at(&mut b, &values, &domain, x_inv, &prepared);
                        }
                        census_hook::ON.with(|o| o.set(false));
                        let marks =
                            census_hook::MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
                        format!("{:?} {:?}", b.instrs(), marks)
                    };
                    assert_eq!(
                        run(true),
                        run(false),
                        "uniform {uniform} closed {closed} k {k} levels {levels}"
                    );
                }
            }
        }
    }
}
