//! BLAKE2b over the lean tables (the prover's `lfm::edsl` BLAKE2b constructions): RFC 7693
//! unkeyed sequential BLAKE2b, 128-byte blocks, zero padding, the byte counter and the final flag
//! program constants; a digest is `h'`'s first words, and under a 40-byte output the tail word
//! `(h'8, h'9, 0, 0)` as a node's third.

use crate::{Code, KcBuild};

/// The block length in bytes.
pub const BLOCK_BYTES: usize = 128;

/// A compression's chaining value: the parameter-block IV for the call's output length (read
/// nothing), or four words (a previous block's `h'`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cv<C> {
    Iv,
    Words([C; 4]),
}

/// One 64-byte half of a compression's block: four words of `u32` lanes, or two words of four
/// felts each (each its canonical value's eight big-endian bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Half<C> {
    Lanes([C; 4]),
    Felts([C; 2]),
}

/// A compression's byte counter: a program constant, or a counter word's count plus a constant
/// transition (the data-counter mode).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Count<C> {
    Imm(u64),
    Word { base: C, delta: u32 },
}

/// What a compression writes: `h'` as four words, and the tail word when asked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Out<C> {
    pub words: [C; 4],
    pub tail: Option<C>,
}

/// One compression, with its tail word when `want_tail`.
fn compress<B: KcBuild>(
    b: &mut B,
    outlen: u8,
    cv: Cv<B::Cell>,
    halves: [Half<B::Cell>; 2],
    count: Count<B::Cell>,
    last: bool,
    want_tail: bool,
) -> Out<B::Cell> {
    if want_tail {
        let [w0, w1, w2, w3, tail] = b.b2_compress_tail(outlen, cv, halves, count, last);
        Out {
            words: [w0, w1, w2, w3],
            tail: Some(tail),
        }
    } else {
        Out {
            words: b.b2_compress(outlen, cv, halves, count, last),
            tail: None,
        }
    }
}

/// The output's node: its first two words, and under a 40-byte output its tail word third.
pub fn node<B: KcBuild>(b: &mut B, outlen: u8, o: &Out<B::Cell>) -> B::Digest {
    if outlen == 40 {
        let tail = match o.tail {
            Some(t) => t,
            None => panic!("a 40-byte output's last block writes its tail word"),
        };
        return b.digest_of(&[o.words[0], o.words[1], tail]);
    }
    b.digest_of(&[o.words[0], o.words[1]])
}

/// The chain over `blocks` (two halves a block) of a `len_bytes`-byte message from the IV, each
/// block's counter the message bytes through it; the last block writes its tail word under a
/// 40-byte output.
pub fn chain<B: KcBuild>(
    b: &mut B,
    outlen: u8,
    blocks: &[[Half<B::Cell>; 2]],
    len_bytes: usize,
) -> Out<B::Cell> {
    assert_eq!(
        blocks.len(),
        len_bytes.div_ceil(BLOCK_BYTES).max(1),
        "one block a 128 bytes of the message, at least one"
    );
    let mut cv = Cv::Iv;
    let mut out = None;
    for (i, block) in blocks.iter().enumerate() {
        let last = i + 1 == blocks.len();
        let t = len_bytes.min(BLOCK_BYTES * (i + 1)) as u64;
        let o = compress(
            b,
            outlen,
            cv,
            *block,
            Count::Imm(t),
            last,
            last && outlen == 40,
        );
        cv = Cv::Words(o.words);
        out = Some(o);
    }
    match out {
        Some(o) => o,
        None => panic!("a chain compresses at least one block"),
    }
}

/// BLAKE2b of `values`' canonical big-endian bytes, after a 64-byte prefix of four lane words
/// when given (a joint leaf's): eight felts a `Felts` half, zero felts past the values (zero
/// bytes, BLAKE2b's padding). The zero is asked for first.
pub fn felts<B: KcBuild>(
    b: &mut B,
    outlen: u8,
    prefix: Option<[B::Cell; 4]>,
    values: &[B::Felt],
) -> Out<B::Cell> {
    let zero = b.felt_code(Code::Zero);
    let skip = usize::from(prefix.is_some());
    let len_bytes = 64 * skip + 8 * values.len();
    let n_halves = 2 * len_bytes.div_ceil(BLOCK_BYTES).max(1);
    let mut hs: alloc::vec::Vec<Half<B::Cell>> = alloc::vec::Vec::with_capacity(n_halves);
    if let Some(p) = prefix {
        hs.push(Half::Lanes(p));
    }
    let mut at = 0usize;
    while hs.len() < n_halves {
        let felt = |k: usize| values.get(at + k).copied().unwrap_or(zero);
        let w0 = b.pack_word([felt(0), felt(1), felt(2), felt(3)]);
        let w1 = b.pack_word([felt(4), felt(5), felt(6), felt(7)]);
        hs.push(Half::Felts([w0, w1]));
        at += 8;
    }
    let blocks: alloc::vec::Vec<[Half<B::Cell>; 2]> = hs.chunks(2).map(|c| [c[0], c[1]]).collect();
    chain(b, outlen, &blocks, len_bytes)
}

/// The Merkle parent `hash(left ‖ right)`, one compression from the IV: at 32-byte nodes the
/// two nodes' four words, the block's second half zero; at 40-byte nodes ([`pair40`]).
pub fn pair<B: KcBuild>(b: &mut B, outlen: u8, left: &[B::Cell], right: &[B::Cell]) -> B::Digest {
    if left.len() == 3 && right.len() == 3 {
        return pair40(b, outlen, left, right);
    }
    assert!(
        left.len() == 2 && right.len() == 2,
        "a 32-byte node is two words"
    );
    let zero = b.word_code([0; 4]);
    let o = compress(
        b,
        outlen,
        Cv::Iv,
        [
            Half::Lanes([left[0], left[1], right[0], right[1]]),
            Half::Lanes([zero; 4]),
        ],
        Count::Imm(64),
        true,
        false,
    );
    node(b, outlen, &o)
}

/// The BLAKE2b-320 Merkle parent: one compression over `left ‖ right`, 80 bytes (each node's ten
/// halves: two words and its tail word's first two lanes), the block's last 48 bytes zero. The
/// left tail and the right node are re-packed onto the block's lanes (four unpacks, three packs);
/// a tail's two padding lanes are never read.
pub fn pair40<B: KcBuild>(b: &mut B, outlen: u8, left: &[B::Cell], right: &[B::Cell]) -> B::Digest {
    assert!(
        left.len() == 3 && right.len() == 3 && outlen == 40,
        "a 40-byte node is three words"
    );
    let lt = b.unpack(left[2]);
    let r0 = b.unpack(right[0]);
    let r1 = b.unpack(right[1]);
    let rt = b.unpack(right[2]);
    let w2 = b.pack_word([lt[0], lt[1], r0[0], r0[1]]);
    let w3 = b.pack_word([r0[2], r0[3], r1[0], r1[1]]);
    let w4 = b.pack_word([r1[2], r1[3], rt[0], rt[1]]);
    let zero = b.word_code([0; 4]);
    let o = compress(
        b,
        outlen,
        Cv::Iv,
        [
            Half::Lanes([left[0], left[1], w2, w3]),
            Half::Lanes([w4, zero, zero, zero]),
        ],
        Count::Imm(80),
        true,
        true,
    );
    node(b, outlen, &o)
}

/// The prefix block of a joint leaf as its four pooled lane words (sixteen little-endian `u32`
/// halves, the prefix's 64 bytes): BLAKE2b has no midstate, so the leaf hashes the prefix afresh.
pub fn prefix_words<B: KcBuild>(b: &mut B, prefix: &[u32; 16]) -> [B::Cell; 4] {
    core::array::from_fn(|w| b.word_code(core::array::from_fn(|l| u64::from(prefix[4 * w + l]))))
}
