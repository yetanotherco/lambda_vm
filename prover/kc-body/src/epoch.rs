//! The proof-of-work check (the prover's `lfm::epoch`), BLAKE3.

use alloc::vec::Vec;

use crate::tr::Piece;
use crate::{Code, KcBuild};

/// Grinding: `inner = H(prefix ‖ seed ‖ factor)`, `digest = H(inner ‖ be(nonce))`, and the top
/// `factor` bits of the digest's first eight bytes (big-endian) asserted zero, each times `live`
/// when given. `prefix` and `factor_byte` are constant bytes (passed through); `factor` is the
/// bit count (structure).
pub fn emit_grinding_check<B: KcBuild>(
    b: &mut B,
    prefix: &[B::LitByte],
    seed: [B::Cell; 2],
    nonce: B::Felt,
    factor: u8,
    factor_byte: B::LitByte,
    live: Option<B::Felt>,
) {
    assert!(
        (1..=64).contains(&factor),
        "a grinding factor is in 1..=64 (grinding.rs:22-25), got {factor}"
    );
    let nonce_halves = b.be_halves(nonce);
    let mut seed_halves = Vec::with_capacity(8);
    for w in seed {
        seed_halves.extend_from_slice(&b.unpack(w));
    }
    let tail = [factor_byte];
    let inner_len = prefix.len() + 4 * seed_halves.len() + 1;
    let packed = crate::tr::pack_pieces(
        b,
        [
            Piece::Const(prefix),
            Piece::Halves(&seed_halves),
            Piece::Const(&tail),
        ],
    );
    let (inner_hash, _) = crate::b3::absorb_all(b, &packed, inner_len, false);
    let mut inner_halves = Vec::with_capacity(8);
    for w in inner_hash {
        inner_halves.extend_from_slice(&b.unpack(w));
    }
    let outer_len = 4 * (inner_halves.len() + nonce_halves.len());
    let packed = crate::tr::pack_pieces(
        b,
        [Piece::Halves(&inner_halves), Piece::Halves(&nonce_halves)],
    );
    let (digest, _) = crate::b3::absorb_all(b, &packed, outer_len, false);

    // The zero bits as (byte, bit-within-byte) of the big-endian run: `factor / 8` whole leading
    // bytes, then the top `factor % 8` bits of the next.
    let whole = factor as usize / 8;
    let rest = factor as usize % 8;
    let mut wanted: Vec<(usize, usize)> = Vec::with_capacity(factor as usize);
    for byte in 0..whole {
        wanted.extend((0..8).map(|bit| (byte, bit)));
    }
    wanted.extend((8 - rest..8).map(|bit| (whole, bit)));

    let lanes = b.unpack(digest[0]);
    let zero = b.felt_code(Code::Zero);
    let mut decomposed: [Option<[B::Bit; 32]>; 2] = [None, None];
    for (byte, bit) in wanted {
        let lane = byte / 4;
        let bits = match decomposed[lane] {
            Some(bits) => bits,
            None => {
                let bits = b.bit_dec32(lanes[lane]);
                decomposed[lane] = Some(bits);
                bits
            }
        };
        let v = b.bit_felt(bits[8 * (byte % 4) + bit]);
        let v = match live {
            Some(l) => b.mul(v, l),
            None => v,
        };
        b.assert_eq(v, zero);
    }
}
