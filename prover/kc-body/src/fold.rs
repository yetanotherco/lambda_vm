//! WHIR folding helpers (the prover's `lfm::whir_fold`).

use alloc::vec::Vec;

use crate::{Code, ConstUse, KcBuild};

/// One round's `½·α` per level, and `½` (its lean fold's inputs): one `MulBase` a level.
pub fn prepare_lean_alphas<B: KcBuild>(b: &mut B, alphas: &[B::Ext]) -> (Vec<B::Ext>, B::Felt) {
    let half = b.felt_code(Code::TwoInv);
    let half_alphas = alphas.iter().map(|a| b.emul_base(*a, half)).collect();
    (half_alphas, half)
}

/// `whir_commit::fold_coset` emitted lean from the point `x_0⁻¹` (a wire): per level one
/// `u = ½α·x⁻¹` (squaring the point after the first level), per slot `t` the weight
/// `w = u·η^(−t) + ½` and `(a − c)·w + c`. `strides` yields every level's `η^(−t)` for `t ≥ 1`,
/// level by level: domain constants, resolved by the caller.
pub fn emit_fold_coset_lean_at<B: KcBuild>(
    b: &mut B,
    values: &[B::Ext],
    x_inv: B::Felt,
    half_alphas: &[B::Ext],
    half: B::Felt,
    mut strides: impl Iterator<Item = ConstUse<B::LitFelt>>,
) -> B::Ext {
    b.enter("emit_fold_coset_lean_at");
    let levels = half_alphas.len();
    assert_eq!(values.len(), 1usize << levels);
    let mut x_inv = x_inv;
    let half = b.felt_ext(half);
    let mut current: Vec<B::Ext> = values.to_vec();
    for (level, half_alpha) in half_alphas.iter().enumerate() {
        if level > 0 {
            x_inv = b.mul(x_inv, x_inv);
        }
        let pairs = current.len() / 2;
        let u = b.emul_base(*half_alpha, x_inv);
        let mut next = Vec::with_capacity(pairs);
        for t in 0..pairs {
            let (a, c) = (current[t], current[t + pairs]);
            let w = if t == 0 {
                b.eadd(u, half)
            } else {
                let step = match strides.next() {
                    Some(s) => b.felt_const_use(s),
                    None => panic!("a coset stride per slot after the first"),
                };
                let step = b.felt_ext(step);
                b.emul_add(u, step, half)
            };
            let difference = b.esub(a, c);
            next.push(b.emul_add(difference, w, c));
        }
        current = next;
    }
    assert!(strides.next().is_none(), "a coset stride left over");
    b.leave("emit_fold_coset_lean_at");
    current[0]
}

/// [`emit_fold_coset_lean_at`] from the query index's bits: the point `x_0⁻¹ = g^(−p)` by
/// [`crate::b3::pow_bits`] over the inverse factors `g^(−2^i)` (scale one), first.
#[allow(clippy::too_many_arguments)]
pub fn emit_fold_coset_lean<B: KcBuild>(
    b: &mut B,
    values: &[B::Ext],
    index_bits: &[B::Bit],
    factors: impl ExactSizeIterator<Item = ConstUse<B::LitFelt>>,
    one: ConstUse<B::LitFelt>,
    half_alphas: &[B::Ext],
    half: B::Felt,
    strides: impl Iterator<Item = ConstUse<B::LitFelt>>,
) -> B::Ext {
    b.enter("emit_fold_coset_lean");
    let levels = half_alphas.len();
    assert_eq!(
        values.len(),
        1usize << levels,
        "a block holds one value per folded variable"
    );
    if levels == 0 {
        b.leave("emit_fold_coset_lean");
        return values[0];
    }
    let x_inv = crate::b3::pow_bits(b, index_bits, factors, one);
    let out = emit_fold_coset_lean_at(b, values, x_inv, half_alphas, half, strides);
    b.leave("emit_fold_coset_lean");
    out
}
