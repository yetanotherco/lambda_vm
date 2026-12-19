//! WHIR folding helpers (the prover's `lfm::whir_fold`).

use alloc::vec::Vec;

use crate::{Code, KcBuild};

/// One round's `½·α` per level, and `½` (its lean fold's inputs): one `MulBase` a level.
pub fn prepare_lean_alphas<B: KcBuild>(b: &mut B, alphas: &[B::Ext]) -> (Vec<B::Ext>, B::Felt) {
    let half = b.felt_code(Code::TwoInv);
    let half_alphas = alphas.iter().map(|a| b.emul_base(*a, half)).collect();
    (half_alphas, half)
}
