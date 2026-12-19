//! BLAKE3 over the lean tables (the prover's `lfm::edsl` BLAKE3 core): the single-chunk chain
//! framing, from the IV or from a constant midstate, over `u32` halves or over felts.

use alloc::vec;
use alloc::vec::Vec;

use crate::piece::{OutWord, PieceKey, Ports};
use crate::{Code, ConstUse, KcBuild};

/// The block length in bytes.
pub const BLOCK_LEN: usize = 64;
const CHUNK_START: u32 = 1;
const CHUNK_END: u32 = 2;
const ROOT: u32 = 8;
const HALVES_PER_BLOCK: usize = BLOCK_LEN / 4;
const FELTS_PER_BLOCK: usize = BLOCK_LEN / 8;

/// Blocks a `len_bytes`-byte message compresses (an empty one compresses one block). Equal to
/// `crypto::hash::blake3::chain::num_blocks` (checked by the prover's port tests).
pub const fn num_blocks(len_bytes: usize) -> usize {
    if len_bytes == 0 {
        1
    } else {
        len_bytes.div_ceil(BLOCK_LEN)
    }
}

/// Block `index`'s flags: `CHUNK_START` on the first, `CHUNK_END | ROOT` on the last.
pub const fn block_flags(index: usize, num_blocks: usize) -> u32 {
    let start = if index == 0 { CHUNK_START } else { 0 };
    let end = if index + 1 == num_blocks {
        CHUNK_END | ROOT
    } else {
        0
    };
    start | end
}

/// Block `index`'s true byte count.
pub const fn block_len_of(index: usize, len_bytes: usize) -> u32 {
    if index + 1 == num_blocks(len_bytes) {
        (len_bytes - BLOCK_LEN * index) as u32
    } else {
        BLOCK_LEN as u32
    }
}

/// A compression's chaining value: the IV (read nothing) or two words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cv<C> {
    Iv,
    Words([C; 2]),
}

/// A compression's block: four words of `u32` lanes, or two words of four felts each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Block<C> {
    Lanes([C; 4]),
    Felts([C; 2]),
}

fn compress<B: KcBuild>(
    b: &mut B,
    cv: Cv<B::Cell>,
    block: Block<B::Cell>,
    block_len: u32,
    flags: u32,
    want_rev: bool,
) -> ([B::Cell; 2], Option<[B::Cell; 2]>) {
    let block_len = match u8::try_from(block_len) {
        Ok(v) => v,
        Err(_) => panic!("a block is at most 64 bytes"),
    };
    let flags = match u8::try_from(flags) {
        Ok(v) => v,
        Err(_) => panic!("BLAKE3's flags are one byte"),
    };
    if want_rev {
        let [d0, d1, r0, r1] = b.b3_compress_rev(cv, block, block_len, flags);
        ([d0, d1], Some([r0, r1]))
    } else {
        (b.b3_compress(cv, block, block_len, flags), None)
    }
}

/// The chain from `start` at block `first` of a `len_bytes`-byte message whose halves from byte
/// `64·first` on are `stream`; halves past the message are the shared zero. Returns the digest's
/// two words and, with `want_rev`, the last compression's reversed digest.
pub fn chain_from<B: KcBuild>(
    b: &mut B,
    start: Cv<B::Cell>,
    first: usize,
    stream: &[B::Felt],
    len_bytes: usize,
    want_rev: bool,
) -> ([B::Cell; 2], Option<[B::Cell; 2]>) {
    assert_eq!(
        stream.len(),
        (len_bytes - first * BLOCK_LEN).div_ceil(4),
        "stream must hold exactly ceil(len_bytes / 4) halves past the skipped blocks"
    );
    let zero = b.felt_code(Code::Zero);
    let blocks = num_blocks(len_bytes);
    if first >= blocks {
        return match start {
            Cv::Words(d) => (d, None),
            Cv::Iv => panic!("a chain compresses at least one block"),
        };
    }
    // A piece: the whole chain. Its key the message length, the first block, the stream's length
    // (a prefix of each block's lanes; the rest are the shared zero), the reversed-digest choice
    // and the chaining value's form; its ports the start's words, the stream and the zero.
    let key = PieceKey {
        label: "wrap_chain",
        words: vec![
            len_bytes as u64,
            first as u64,
            stream.len() as u64,
            u64::from(want_rev),
            u64::from(matches!(start, Cv::Words(_))),
        ],
        lits: Vec::new(),
        elits: Vec::new(),
    };
    let mut ports = Ports::<B>::new();
    if let Cv::Words(words) = start {
        ports.cell_run(&words);
    }
    ports.felt_run(stream);
    ports.felt_run(&[zero]);
    type Wrapped<C> = ((OutWord<C>, OutWord<C>), Vec<OutWord<C>>);
    let ((OutWord(d0), OutWord(d1)), rev): Wrapped<B::Cell> = b.piece(&key, &ports, |b, _| {
        let mut rev: Option<[B::Cell; 2]> = None;
        let mut cv = start;
        for block in first..blocks {
            b.enter("wrap_block");
            let message: [B::Cell; 4] = core::array::from_fn(|w| {
                let lane = |l: usize| {
                    let g = (block - first) * HALVES_PER_BLOCK + 4 * w + l;
                    if g < stream.len() { stream[g] } else { zero }
                };
                b.pack_word([lane(0), lane(1), lane(2), lane(3)])
            });
            let last = block + 1 == blocks;
            let (out, rev_words) = compress(
                b,
                cv,
                Block::Lanes(message),
                block_len_of(block, len_bytes),
                block_flags(block, blocks),
                last && want_rev,
            );
            if rev_words.is_some() {
                rev = rev_words;
            }
            cv = Cv::Words(out);
            b.leave("wrap_block");
        }
        let Cv::Words([d0, d1]) = cv else {
            unreachable!("the chain compressed a block")
        };
        let rev = rev.map_or(Vec::new(), |[r0, r1]| vec![OutWord(r0), OutWord(r1)]);
        ((OutWord(d0), OutWord(d1)), rev)
    });
    let rev = match rev[..] {
        [OutWord(r0), OutWord(r1)] => Some([r0, r1]),
        _ => None,
    };
    ([d0, d1], rev)
}

/// The Merkle parent hash: one compression from the IV of the two digests' four words, under the
/// one-block flags.
pub fn hash_pair<B: KcBuild>(
    b: &mut B,
    left: [B::Cell; 2],
    right: [B::Cell; 2],
    block_len: u32,
) -> [B::Cell; 2] {
    compress(
        b,
        Cv::Iv,
        Block::Lanes([left[0], left[1], right[0], right[1]]),
        block_len,
        block_flags(0, 1),
        false,
    )
    .0
}

/// The whole message's chain from the IV (the zero cell asked for first: interning order is the
/// program's).
pub fn absorb_all<B: KcBuild>(
    b: &mut B,
    stream: &[B::Felt],
    len_bytes: usize,
    want_rev: bool,
) -> ([B::Cell; 2], Option<[B::Cell; 2]>) {
    let _ = b.felt_code(Code::Zero);
    chain_from(b, Cv::Iv, 0, stream, len_bytes, want_rev)
}

/// A chaining value of program constants as its two pooled words.
pub fn midstate_words<B: KcBuild>(b: &mut B, cv: &[u32; 8]) -> [B::Cell; 2] {
    core::array::from_fn(|w| b.word_code(core::array::from_fn(|l| u64::from(cv[4 * w + l]))))
}

/// The chain over `values`' canonical big-endian bytes from block `first` of a `len_bytes`-byte
/// message, eight felts a block as two `Felts` words; a block past the values is zero felts.
pub fn felt_chain<B: KcBuild>(
    b: &mut B,
    start: Cv<B::Cell>,
    first: usize,
    values: &[B::Felt],
    len_bytes: usize,
) -> [B::Cell; 2] {
    assert_eq!(
        len_bytes - first * BLOCK_LEN,
        8 * values.len(),
        "the values are the message past the skipped blocks"
    );
    let zero = b.felt_code(Code::Zero);
    let blocks = num_blocks(len_bytes);
    let mut cv = start;
    for block in first..blocks {
        let at = (block - first) * FELTS_PER_BLOCK;
        let felt = |k: usize| values.get(at + k).copied().unwrap_or(zero);
        let w0 = b.pack_word([felt(0), felt(1), felt(2), felt(3)]);
        let w1 = b.pack_word([felt(4), felt(5), felt(6), felt(7)]);
        let (out, _) = compress(
            b,
            cv,
            Block::Felts([w0, w1]),
            block_len_of(block, len_bytes),
            block_flags(block, blocks),
            false,
        );
        cv = Cv::Words(out);
    }
    match cv {
        Cv::Words(d) => d,
        Cv::Iv => panic!("a chain compresses at least one block"),
    }
}

/// The chain over halves resumed at block `skip` from a constant `midstate`.
pub fn resumed<B: KcBuild>(
    b: &mut B,
    midstate: &[u32; 8],
    skip: usize,
    stream: &[B::Felt],
    len_bytes: usize,
) -> [B::Cell; 2] {
    assert!(
        skip >= 1 && len_bytes > skip * BLOCK_LEN,
        "a resumed chain skips at least one block and leaves at least one"
    );
    let _ = b.felt_code(Code::Zero);
    let h = midstate_words(b, midstate);
    chain_from(b, Cv::Words(h), skip, stream, len_bytes, false).0
}

/// The chain over felts resumed at block `skip` from a constant `midstate`.
pub fn felts_resumed<B: KcBuild>(
    b: &mut B,
    midstate: &[u32; 8],
    skip: usize,
    values: &[B::Felt],
) -> [B::Cell; 2] {
    let _ = b.felt_code(Code::Zero);
    let h = midstate_words(b, midstate);
    felt_chain(
        b,
        Cv::Words(h),
        skip,
        values,
        skip * BLOCK_LEN + 8 * values.len(),
    )
}

/// `scale · Π_i (bit_i ? factor_i : 1)`: per bit a pooled one, the factor's pooled request, a
/// select and a product.
pub fn pow_bits<B: KcBuild>(
    b: &mut B,
    bits: &[B::Bit],
    factors: impl ExactSizeIterator<Item = ConstUse<B::LitFelt>>,
    scale: ConstUse<B::LitFelt>,
) -> B::Felt {
    assert_eq!(bits.len(), factors.len());
    let mut acc = b.felt_const_use(scale);
    for (bit, factor) in bits.iter().zip(factors) {
        let one = b.felt_code(Code::One);
        let f = b.felt_const_use(factor);
        let (one, f) = (b.felt_cell(one), b.felt_cell(f));
        let [chosen, _] = b.select(*bit, one, f);
        let chosen = b.cell_felt(chosen);
        acc = b.mul(acc, chosen);
    }
    acc
}
