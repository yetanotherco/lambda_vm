//! Merkle cap helpers (the prover's `lfm::merkle_cap`).

use crate::{Code, KcBuild};

/// A byte-hash digest's two words packed for the cap comparison: each pair of `u32` lanes as
/// `lo + 2^32·hi`, four felts in one word.
pub fn pack_digest<B: KcBuild>(b: &mut B, d: &[B::Cell]) -> B::Cell {
    assert_eq!(d.len(), 2, "a packed node is a 32-byte node's two words");
    let two32 = b.felt_code(Code::Value(1u64 << 32));
    let w0 = b.unpack(d[0]);
    let w1 = b.unpack(d[1]);
    let lanes = [w0[0], w0[1], w0[2], w0[3], w1[0], w1[1], w1[2], w1[3]];
    let felts: [B::Felt; 4] =
        core::array::from_fn(|i| b.mul_add(lanes[2 * i + 1], two32, lanes[2 * i]));
    b.pack_word(felts)
}
