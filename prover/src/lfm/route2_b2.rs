//! Route 2's variable-length transcript tails under BLAKE2b, on the data-counter head
//! (`blake2b_lean`'s `CTR` mode): the bounded tail (a segment whose length is a cell over a
//! reachable set, [`b2_bounded_hash`]) and the carried column stream ([`b2_stream_absorb`]).
//!
//! BLAKE2b's compression takes the absolute byte counter, so a stream whose length is data cannot
//! fix its final compression's counter in the program. Both tails chain their full blocks at
//! constant counters `128(k + 1)` (every block before the final one is full, whatever the length),
//! select the final block's chaining value and bytes by the length, zero the final block past the
//! length (BLAKE2b's padding), and run ONE final compression whose counter is the length itself, a
//! cell read by the head's data-counter mode. The BLAKE3 twins (`route2_sponge::bounded_hash_inner`,
//! `route2_open::emit_stream_absorb`) need one final compression per reachable (length, flags) pair
//! instead.

use super::builder::{B2Count, B2Cv, B2Half, B2Out, Bit, Cell, Felt, LfmBuilder};
use super::keccak_host::BYTES_PER_HALF;
use crate::tables::types::FE;

/// Bytes in a BLAKE2b block.
const BLOCK: usize = super::blake2b_lean::BLOCK_BYTES;

/// `u32` halves in a block.
const HALVES_PER_BLOCK: usize = BLOCK / BYTES_PER_HALF;

/// Blocks a message of `len` bytes compresses into: one for the empty message.
fn num_blocks(len: usize) -> usize {
    len.div_ceil(BLOCK).max(1)
}

/// The parameter-block IV as four constant words (`u32` lanes), for a selection between it and
/// chained values.
fn iv_words(b: &mut LfmBuilder) -> [Cell; 4] {
    let iv = super::blake2b_lean::param_iv(usize::from(super::edsl::B2_OUTLEN));
    core::array::from_fn(|w| {
        b.digest_const(core::array::from_fn(|l| {
            let j = 4 * w + l;
            FE::from((iv[j / 2] >> (32 * (j % 2))) & 0xFFFF_FFFF)
        }))
        .as_cell()
    })
}

/// A block's eight lane words from 32 halves.
fn block_words(b: &mut LfmBuilder, halves: &[Felt]) -> [Cell; 8] {
    core::array::from_fn(|w| {
        b.pack_word([
            halves[4 * w],
            halves[4 * w + 1],
            halves[4 * w + 2],
            halves[4 * w + 3],
        ])
    })
}

fn lanes(words: &[Cell; 8]) -> [B2Half; 2] {
    [
        B2Half::Lanes([words[0], words[1], words[2], words[3]]),
        B2Half::Lanes([words[4], words[5], words[6], words[7]]),
    ]
}

/// The chain over `blocks[..n]`, every block full and not final: `cv[k]` the chaining value
/// after `k` blocks (`cv[0]` the IV, as constant words).
fn chain(b: &mut LfmBuilder, blocks: &[[Cell; 8]], n: usize) -> Vec<[Cell; 4]> {
    let outlen = super::edsl::B2_OUTLEN;
    let mut cv = vec![iv_words(b)];
    for (k, block) in blocks.iter().enumerate().take(n) {
        let start = if k == 0 { B2Cv::Iv } else { B2Cv::Words(cv[k]) };
        let o = b.b2_compress(
            outlen,
            start,
            lanes(block),
            (BLOCK * (k + 1)) as u64,
            false,
            false,
            false,
        );
        cv.push(o.words);
    }
    cv
}

/// The final compression at the counter `len` (a cell holding the byte count, `< 2^32`), last.
fn final_compression(
    b: &mut LfmBuilder,
    cv: [Cell; 4],
    block: &[Cell; 8],
    len: Felt,
    want_rev: bool,
) -> B2Out {
    let outlen = super::edsl::B2_OUTLEN;
    b.b2_compress_at(
        outlen,
        B2Cv::Words(cv),
        lanes(block),
        B2Count::Word {
            base: len.as_cell(),
            delta: 0,
        },
        true,
        outlen == 40,
        want_rev,
    )
}

/// The one-hot of `len` over `reachable` (distinct): `s_c = 1 − [len ≠ L_c]`, `Σ s_c = 1`
/// asserted (route2_sponge's `length_one_hot`).
fn length_one_hot(b: &mut LfmBuilder, len: Felt, reachable: &[usize]) -> Vec<Felt> {
    let one = b.felt_const(FE::one());
    let mut sum = b.felt_const(FE::zero());
    let mut sel = Vec::with_capacity(reachable.len());
    for &l in reachable {
        let lc = b.felt_const(FE::from(l as u64));
        let diff = b.sub(len, lc);
        let ne = super::edsl::is_nonzero(b, diff);
        let s = b.sub(one, ne.as_felt());
        sum = b.add(sum, s);
        sel.push(s);
    }
    b.assert_eq(sum, one);
    sel
}

/// `Σ_{c ∈ members} sel_c`.
fn group_sum(b: &mut LfmBuilder, sel: &[Felt], members: &[usize]) -> Felt {
    let mut acc = sel[members[0]];
    for &c in &members[1..] {
        acc = b.add(acc, sel[c]);
    }
    acc
}

/// `cands[g]` where `ind` is a one-hot over the groups.
fn select_one_hot(b: &mut LfmBuilder, ind: &[Felt], cands: &[Cell]) -> Cell {
    let mut acc = cands[0];
    for g in 1..cands.len() {
        acc = b.select(Bit(ind[g].addr()), acc, cands[g]).0;
    }
    acc
}

/// `BLAKE2b(bytes[..L])` (the build's output length) over `stream`'s bytes (four a half,
/// little-endian), `L = len` a cell equal to one of `reachable` (distinct byte counts, each within
/// the stream, each below `2^32`). The caller binds `len`. Refuses (no execution) a length outside
/// the set and a nonzero byte of the final block past `L`.
///
/// The counter word (the head's data-counter mode reads `len`'s word as `(t_lo, t_hi, 0, 0)` and
/// does not range-check it) is safe here: the one-hot pins `len`'s field value to one of the
/// reachable constants, each below `2^32`, and `len` is a base cell the ALU reads (lanes 1..3
/// zero), so the head's counter is that length exactly.
///
/// The circuit: the one-hot of `len` over the set; the stream's blocks packed once; the chain of
/// full blocks at constant counters (the longest case's predecessors); the final block's index
/// `N − 1` (`N` the case's block count) selects its chaining value (the IV for `N = 1`) and its
/// bytes; the selected bytes past `L` are zero where the case is live (whole halves by a product,
/// a partial half by its low bytes' recomposition); one final compression at counter `L`.
pub(crate) fn b2_bounded_hash(
    b: &mut LfmBuilder,
    stream: &[Felt],
    len: Felt,
    reachable: &[usize],
    want_rev: bool,
) -> B2Out {
    assert!(!reachable.is_empty(), "a bounded segment has a reachable length");
    {
        let mut sorted = reachable.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), reachable.len(), "reachable lengths are distinct");
    }
    let max_len = *reachable.iter().max().expect("nonempty");
    let max_blocks = reachable.iter().map(|&l| num_blocks(l)).max().expect("nonempty");
    assert!(
        max_len <= BYTES_PER_HALF * stream.len() && stream.len() <= HALVES_PER_BLOCK * max_blocks,
        "the stream holds the longest reachable length and no block past it ({} halves, {max_len} \
         bytes, {max_blocks} blocks)",
        stream.len()
    );
    assert!(max_len < 1 << 32, "a counter below 2^32");
    let zero = b.felt_const(FE::zero());
    let half = |i: usize| stream.get(i).copied().unwrap_or(zero);
    let sel = length_one_hot(b, len, reachable);
    let blocks: Vec<[Cell; 8]> = (0..max_blocks)
        .map(|k| {
            let hs: Vec<Felt> = (0..HALVES_PER_BLOCK)
                .map(|j| half(k * HALVES_PER_BLOCK + j))
                .collect();
            block_words(b, &hs)
        })
        .collect();
    let cv = chain(b, &blocks, max_blocks - 1);
    // Group the cases by block count.
    let mut by_blocks: Vec<(usize, Vec<usize>)> = Vec::new();
    for (c, &l) in reachable.iter().enumerate() {
        let n = num_blocks(l);
        match by_blocks.iter_mut().find(|(m, _)| *m == n) {
            Some((_, v)) => v.push(c),
            None => by_blocks.push((n, vec![c])),
        }
    }
    let t: Vec<Felt> = by_blocks
        .iter()
        .map(|(_, m)| group_sum(b, &sel, m))
        .collect();
    let final_cv: [Cell; 4] = core::array::from_fn(|w| {
        let cands: Vec<Cell> = by_blocks.iter().map(|(n, _)| cv[n - 1][w]).collect();
        select_one_hot(b, &t, &cands)
    });
    let final_block: [Cell; 8] = core::array::from_fn(|w| {
        let cands: Vec<Cell> = by_blocks.iter().map(|(n, _)| blocks[n - 1][w]).collect();
        select_one_hot(b, &t, &cands)
    });
    // The zero tail: every byte of a case's final block past L is zero where the case is live.
    for (n, members) in &by_blocks {
        for j in 0..HALVES_PER_BLOCK {
            let i = (n - 1) * HALVES_PER_BLOCK + j;
            let first_byte = BYTES_PER_HALF * j;
            let final_len = |c: usize| reachable[c] - BLOCK * (n - 1);
            let dead: Vec<usize> = members
                .iter()
                .copied()
                .filter(|&c| final_len(c) <= first_byte)
                .collect();
            if !dead.is_empty() {
                let d = group_sum(b, &sel, &dead);
                let v = b.mul(d, half(i));
                b.assert_eq(v, zero);
            }
            for &c in members {
                let live = final_len(c);
                if live > first_byte && live < first_byte + BYTES_PER_HALF {
                    let r = live - first_byte;
                    let x = b.mul(sel[c], half(i));
                    let bits = b.bit_dec(x, 8 * r);
                    let acc = super::edsl::bits_to_felt(b, &bits);
                    b.assert_eq(acc, x);
                }
            }
        }
    }
    final_compression(b, final_cv, &final_block, len, want_rev)
}

/// The carried column stream's absorb under BLAKE2b ([`super::route2_open::emit_stream_absorb`]'s
/// twin): a post-squeeze transcript (its `seed` halves: the carried bytes and the reversed digest)
/// appends the first `count` of the `per`-byte values whose halves are `values` (`per / 4` halves
/// each, `nmax` values) and squeezes. The segment's length `L = S + per·count` (`S` the seed's
/// bytes) is data; `count = P·a + r` with `P` the period of `per·count mod 128`, so the final
/// block is `a·(per·P / 128) + f_r` with live length `F_r`, both by `r` (a table of `P` entries);
/// the chaining value before it and its bytes are read from lookup tables at that index; its halves
/// past `F_r` are zeroed by the one-hot of `r`; one final compression at counter `L`.
///
/// `count ≥ 2` is asserted (as the BLAKE3 twin's) and `count ≤ nmax` by its bits, so the counter
/// `L` (an ALU output, at most `S + per·nmax < 2^32`, asserted at emission) is the true length. Every block
/// feeds the chain raw: the chaining value before the final block is the native state because the
/// blocks before it hold live bytes only; later blocks feed only compressions whose outputs are
/// never read. The caller binds `count`. Returns the final compression's output (the plain digest
/// is its first two words, the next segment its tail word's two lanes then its reversed words).
pub(crate) fn b2_stream_absorb(
    b: &mut LfmBuilder,
    seed: &[Felt],
    values: &[Felt],
    per: usize,
    count: Felt,
) -> B2Out {
    let seed_len = BYTES_PER_HALF * seed.len();
    let per_halves = per / BYTES_PER_HALF;
    assert!(per.is_multiple_of(BYTES_PER_HALF) && per > 0, "whole halves a value");
    assert!(values.len().is_multiple_of(per_halves), "whole values");
    let nmax = values.len() / per_halves;
    assert!(nmax >= 2, "a stream of at least two values");
    let zero = b.felt_const(FE::zero());
    let one = b.felt_const(FE::one());
    // count ≥ 2.
    let c1 = b.sub(count, one);
    let prod = b.mul(count, c1);
    let _ = b.div(one, prod);
    // The period P of `per·count mod 128`, a power of two, and the blocks one period adds.
    let period = BLOCK / gcd(BLOCK, per);
    let p_bits = period.trailing_zeros() as usize;
    let blocks_per_period = per * period / BLOCK;
    let finals: Vec<(usize, usize)> = (0..period)
        .map(|r| {
            let l = seed_len + per * r;
            let f = (l.max(1) - 1) / BLOCK;
            (f, l - BLOCK * f)
        })
        .collect();
    let total = seed_len + per * nmax;
    assert!(total < 1 << 32, "a counter below 2^32");
    let nblocks = num_blocks(total);
    let mut halves: Vec<Felt> = seed.to_vec();
    halves.extend_from_slice(values);
    halves.resize(HALVES_PER_BLOCK * nblocks, zero);
    let raw: Vec<[Cell; 8]> = halves
        .chunks(HALVES_PER_BLOCK)
        .map(|hs| block_words(b, hs))
        .collect();
    // count's bits: r its low p_bits, a the rest.
    let nbits = p_bits + 1 + (usize::BITS - nmax.leading_zeros()) as usize;
    let bits = super::route2_open::emit_at_most(b, count, nmax, nbits);
    let mut a = zero;
    for (k, bit) in bits.iter().enumerate().skip(p_bits) {
        let w = b.felt_const(FE::from(1u64 << (k - p_bits)));
        a = b.mul_add(bit.as_felt(), w, a);
    }
    let low: Vec<Felt> = (0..period)
        .map(|r| {
            let mut s = one;
            for (k, bit) in bits.iter().enumerate().take(p_bits) {
                let x = bit.as_felt();
                let f = if (r >> k) & 1 == 1 { x } else { b.sub(one, x) };
                s = b.mul(s, f);
            }
            s
        })
        .collect();
    let bpp = b.felt_const(FE::from(blocks_per_period as u64));
    let mut f = b.mul(a, bpp);
    for (r, &s) in low.iter().enumerate() {
        if finals[r].0 > 0 {
            let c = b.felt_const(FE::from(finals[r].0 as u64));
            f = b.mul_add(s, c, f);
        }
    }
    // The chain over every block but the last, raw; the tables of chaining values and blocks.
    let cv = chain(b, &raw, nblocks - 1);
    let cv_table = b.cap_table(&cv.iter().flatten().copied().collect::<Vec<_>>());
    let block_table = b.cap_table(&raw.iter().flatten().copied().collect::<Vec<_>>());
    let four = b.felt_const(FE::from(4u64));
    let eight = b.felt_const(FE::from(8u64));
    let cv_at = b.mul(f, four);
    let prefix: [Cell; 4] = core::array::from_fn(|w| {
        let c = b.felt_const(FE::from(w as u64));
        let i = b.add(cv_at, c);
        b.cap_read_at(cv_table, i)
    });
    let block_at = b.mul(f, eight);
    let last: [Cell; 8] = core::array::from_fn(|w| {
        let c = b.felt_const(FE::from(w as u64));
        let i = b.add(block_at, c);
        b.cap_read_at(block_table, i)
    });
    // The final block's halves past the live length zeroed: keep_j = Σ_{r: F_r > 4j} low_r.
    let lanes_in: Vec<Felt> = last.iter().flat_map(|w| b.unpack(*w)).collect();
    let masked: Vec<Felt> = (0..HALVES_PER_BLOCK)
        .map(|j| {
            let keep: Vec<usize> = (0..period)
                .filter(|&r| finals[r].1 > BYTES_PER_HALF * j)
                .collect();
            if keep.len() == period {
                lanes_in[j]
            } else if keep.is_empty() {
                zero
            } else {
                let k = group_sum(b, &low, &keep);
                b.mul(k, lanes_in[j])
            }
        })
        .collect();
    let block = block_words(b, &masked);
    // L = S + per·count.
    let per_c = b.felt_const(FE::from(per as u64));
    let s_c = b.felt_const(FE::from(seed_len as u64));
    let len = b.mul_add(count, per_c, s_c);
    final_compression(b, prefix, &block, len, true)
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// [`super::route2_open::emit_stream_absorb`] under BLAKE2b: the post-squeeze transcript `tr`
/// appends the first `count` of `stream` (each value's [`super::whir_transcript::COORDINATES_PER_EXT`]
/// coordinates, eight big-endian bytes each) and draws ([`b2_stream_absorb`]). `tr` leaves after
/// the draw (the native buffer and cursor). The caller binds `count`. Needs the replay's
/// post-squeeze state at its BLAKE2b-320 shape (the carried 8 bytes then the reversed 32: ten
/// halves, 40 bytes) from `squeezed_halves` and `from_squeezed_state`.
pub(crate) fn emit_stream_absorb_b2(
    b: &mut LfmBuilder,
    tr: &mut super::whir_transcript::WhirTranscript,
    stream: &[super::builder::Ext],
    count: Felt,
) -> super::builder::Ext {
    use super::whir_transcript::COORDINATES_PER_EXT;
    let seed = tr
        .squeezed_halves()
        .expect("the stream absorb follows a draw");
    let mut values: Vec<Felt> = Vec::with_capacity(2 * COORDINATES_PER_EXT * stream.len());
    for v in stream {
        let lanes = b.unpack(v.as_cell());
        for c in &lanes[..COORDINATES_PER_EXT] {
            values.extend(super::transcript_replay::felt_be_halves(b, *c));
        }
    }
    let o = b2_stream_absorb(b, &seed, &values, 8 * COORDINATES_PER_EXT, count);
    // The next segment: the carried tail word's two lanes (BLAKE2b-320), then the reversed squeeze.
    let mut next: Vec<Felt> = Vec::with_capacity(10);
    if let Some(tail) = o.tail {
        next.extend_from_slice(&b.unpack(tail)[..2]);
    }
    let rev = o.rev.expect("requested");
    for w in rev {
        next.extend_from_slice(&b.unpack(w));
    }
    *tr = super::whir_transcript::WhirTranscript::from_squeezed_state(
        super::transcript_replay::SqueezedState {
            halves: next,
            buf: Some(super::edsl::WrapDigest::from_pair(o.words[0], o.words[1])),
            out_pos: 0,
        },
    );
    tr.sample_ext(b)
}

#[cfg(all(test, feature = "blake2b-320"))]
mod tests {
    use super::*;
    use crate::lfm::compiler::{LfmProgram, compile};
    use crate::lfm::executor::execute;
    use crate::lfm::word::{LfmWord, base_word, ext_word};
    use crate::tables::types::FEE;
    use blake2::Digest;

    fn builder() -> LfmBuilder {
        LfmBuilder::new()
            .with_wrap_hash(crate::lfm::edsl::WrapHash::Blake3)
            .with_b3_lean(true)
    }

    fn ext(seed: u64) -> FEE {
        let f = |k: u64| FE::from(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(k) >> 3);
        FEE::new(core::array::from_fn(|k| f(k as u64 + 1)))
    }

    fn publics(p: &LfmProgram, a: &[LfmWord]) -> Result<Vec<LfmWord>, String> {
        execute(p, &[a.to_vec()])
            .map(|e| e.public_words.iter().map(|(_, w)| *w).collect())
            .map_err(|e| format!("{e:?}"))
    }

    /// Words' `u32` lanes as little-endian bytes.
    fn le(words: &[LfmWord]) -> Vec<u8> {
        words
            .iter()
            .flatten()
            .flat_map(|x| (x.canonical() as u32).to_le_bytes())
            .collect()
    }

    /// The 40-byte digest and the reversed first 32 bytes, published in that order (four
    /// output words, the tail word, two reversed words).
    fn publish(b: &mut LfmBuilder, o: &B2Out) {
        for c in o.words {
            b.public(c);
        }
        b.public(o.tail.expect("a 40-byte output's tail"));
        for c in o.rev.expect("requested") {
            b.public(c);
        }
    }

    /// The published digest's 40 bytes and reversed 32.
    fn read(got: &[LfmWord]) -> (Vec<u8>, Vec<u8>) {
        let mut d = le(&got[..2]);
        d.extend_from_slice(&le(&got[4..5])[..8]);
        (d, le(&got[5..7]))
    }

    fn host(bytes: &[u8]) -> (Vec<u8>, Vec<u8>) {
        let d = blake2::Blake2b::<blake2::digest::consts::U40>::digest(bytes).to_vec();
        let mut rev = d[..32].to_vec();
        rev.reverse();
        (d, rev)
    }

    fn halves_of(bytes: &[u8]) -> Vec<LfmWord> {
        bytes
            .chunks(4)
            .map(|c| {
                let mut w = [0u8; 4];
                w[..c.len()].copy_from_slice(c);
                base_word(FE::from(u64::from(u32::from_le_bytes(w))))
            })
            .collect()
    }

    /// ★ The bounded tail ([`b2_bounded_hash`]) is BLAKE2b-320 of the live bytes: ONE program
    /// (the length and the stream's halves from the arena; a 40-byte prefix, as a post-squeeze
    /// segment's) at every length `40 + 8i` up to 360 bytes (every eight-byte residue mod 128 at
    /// two or three absolute lengths, exact blocks included) has the crate's digest and its
    /// reversal. A nonzero byte past the length in the final block, a length outside the set and
    /// a field-wrapped length (`p − 3`) have no execution.
    #[test]
    fn a_bounded_tail_is_blake2b_at_every_residue() {
        const MAX: usize = 360;
        let reachable: Vec<usize> = (5..=MAX / 8).map(|i| 8 * i).collect();
        let msg: Vec<u8> = (0..MAX as u32).map(|i| (i * 29 + 7) as u8).collect();
        let nh = MAX.div_ceil(BLOCK) * HALVES_PER_BLOCK;
        let mut b = builder();
        let arena = b.declare_arena((1 + nh) as u32);
        let len = b.hint_felt(arena, 0);
        let stream: Vec<Felt> = (0..nh).map(|i| b.hint_felt(arena, 1 + i as u32)).collect();
        let o = b2_bounded_hash(&mut b, &stream, len, &reachable, true);
        publish(&mut b, &o);
        let program = compile(b.finish());
        let arena_of = |l: FE, live: usize, poke: Option<usize>| -> Vec<LfmWord> {
            let mut bytes = msg[..live].to_vec();
            bytes.resize(4 * nh, 0);
            if let Some(i) = poke {
                bytes[i] = 1;
            }
            let mut a = vec![base_word(l)];
            a.extend(halves_of(&bytes));
            a
        };
        for &l in &reachable {
            let got = publics(&program, &arena_of(FE::from(l as u64), l, None))
                .unwrap_or_else(|e| panic!("L {l}: {e}"));
            assert_eq!(read(&got), host(&msg[..l]), "L {l}");
            if !l.is_multiple_of(BLOCK) {
                assert!(
                    publics(&program, &arena_of(FE::from(l as u64), l, Some(l))).is_err(),
                    "L {l}: a dirty byte past the length"
                );
            }
        }
        assert!(publics(&program, &arena_of(FE::from(44u64), 44, None)).is_err(), "L 44");
        let wrapped = FE::zero() - FE::from(3u64);
        assert!(publics(&program, &arena_of(wrapped, 0, None)).is_err(), "L = p - 3");
        println!("B2 BOUNDED: {} lengths equal to blake2b-320", reachable.len());
    }

    /// ★ The carried stream ([`b2_stream_absorb`]) is BLAKE2b-320 of the seed then the first
    /// `count` values' bytes: ONE program (the count and 40 quartic values from the arena, a
    /// 40-byte seed as a post-squeeze segment's) at counts covering every residue mod 4 (final
    /// live lengths 40 / 72 / 104 / 8) at several absolute lengths has the crate's digest and its
    /// reversal, whatever the values past the count. Counts 0, 1, 41 and `p − 3` have no execution.
    #[test]
    fn a_stream_absorb_is_blake2b_of_the_live_values() {
        const CAP: usize = 40;
        let per = 8 * crate::tables::types::EXT_DEGREE;
        let seed: Vec<u8> = (0..40u32).map(|i| (i * 13 + 3) as u8).collect();
        let mut b = builder();
        let arena = b.declare_arena((1 + CAP) as u32);
        let count = b.hint_felt(arena, 0);
        let mut values: Vec<Felt> = Vec::new();
        for i in 0..CAP {
            let v = b.hint_word(arena, 1 + i as u32);
            let lanes = b.unpack(v);
            for c in &lanes[..crate::tables::types::EXT_DEGREE] {
                values.extend(crate::lfm::transcript_replay::felt_be_halves(&mut b, *c));
            }
        }
        let seed_halves: Vec<Felt> = halves_of(&seed)
            .iter()
            .map(|w| b.felt_const(w[0]))
            .collect();
        let o = b2_stream_absorb(&mut b, &seed_halves, &values, per, count);
        publish(&mut b, &o);
        let program = compile(b.finish());
        let vals: Vec<FEE> = (0..CAP as u64).map(|i| ext(31 + i)).collect();
        let bytes: Vec<u8> = vals
            .iter()
            .flat_map(|v| {
                ext_word(v)[..crate::tables::types::EXT_DEGREE]
                    .iter()
                    .flat_map(|c| c.canonical().to_be_bytes())
                    .collect::<Vec<u8>>()
            })
            .collect();
        let arena_of = |n: FE| -> Vec<LfmWord> {
            let mut a = vec![base_word(n)];
            a.extend(vals.iter().map(ext_word));
            a
        };
        for n in [2usize, 3, 4, 5, 6, 7, 8, 13, 18, 31, 39, CAP] {
            let got = publics(&program, &arena_of(FE::from(n as u64)))
                .unwrap_or_else(|e| panic!("n {n}: {e}"));
            let mut m = seed.clone();
            m.extend_from_slice(&bytes[..per * n]);
            assert_eq!(read(&got), host(&m), "n {n} ({} bytes)", 40 + per * n);
        }
        for n in [FE::zero(), FE::one(), FE::from((CAP + 1) as u64), FE::zero() - FE::from(3u64)] {
            assert!(publics(&program, &arena_of(n)).is_err(), "count {n:?}");
        }
        println!("B2 STREAM: equal to blake2b-320");
    }
}
#[cfg(all(test, feature = "blake2b-320"))]
mod replay_tests {
    use super::*;
    use crate::lfm::compiler::{LfmProgram, compile};
    use crate::lfm::executor::execute;
    use crate::lfm::transcript_replay::TranscriptReplay;
    use crate::lfm::whir_transcript::WhirTranscript;
    use crate::lfm::word::{LfmWord, base_word, ext_word, word_as_ext};
    use crate::tables::types::FEE;
    use crypto::fiat_shamir::is_transcript::IsTranscript;

    fn builder() -> LfmBuilder {
        LfmBuilder::new()
            .with_wrap_hash(crate::lfm::edsl::WrapHash::Blake3)
            .with_b3_lean(true)
    }

    fn ext(seed: u64) -> FEE {
        let f = |k: u64| FE::from(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(k) >> 3);
        FEE::new(core::array::from_fn(|k| f(k as u64 + 1)))
    }

    fn publics(p: &LfmProgram, a: &[LfmWord]) -> Result<Vec<LfmWord>, String> {
        execute(p, &[a.to_vec()])
            .map(|e| e.public_words.iter().map(|(_, w)| *w).collect())
            .map_err(|e| format!("{e:?}"))
    }

    /// Words' `u32` lanes as little-endian bytes.
    fn le(words: &[LfmWord]) -> Vec<u8> {
        words
            .iter()
            .flatten()
            .flat_map(|x| (x.canonical() as u32).to_le_bytes())
            .collect()
    }

    /// ★ A bounded tail under BLAKE2b-320 is the host transcript: ONE program (the length and the
    /// tail's halves from the arena) after a post-squeeze prefix (40 bytes: the carry and the
    /// reversed squeeze) absorbs `L` bytes for every `L` in `0, 8, …, 320` (every eight-byte
    /// residue of the segment mod 128, an exact block, at two or three absolute lengths each), and
    /// its squeeze, a constant append and the next squeeze equal the host's (the second over the
    /// bounded squeeze's carried 8 bytes). A nonzero byte past `L` in the final block, and a
    /// length outside the set, have no execution.
    #[test]
    fn a_bounded_tail_is_the_host_transcript_at_every_residue() {
        const MAX: usize = 320;
        let reachable: Vec<usize> = (0..=MAX / 8).map(|i| 8 * i).collect();
        let tail: Vec<u8> = (0..MAX as u32).map(|i| (i * 29 + 7) as u8).collect();
        let seed = b"b2 bounded";
        let mut b = builder();
        let arena = b.declare_arena((1 + MAX / 4) as u32);
        let len = b.hint_felt(arena, 0);
        let halves: Vec<Felt> = (0..MAX / 4)
            .map(|i| b.hint_felt(arena, 1 + i as u32))
            .collect();
        let mut t = TranscriptReplay::new(seed);
        let _ = t.sample(&mut b);
        t.append_bounded_halves(&halves, len, &reachable);
        let r1 = t.sample(&mut b);
        t.append_const_bytes(b"next");
        let r2 = t.sample(&mut b);
        for d in [r1, r2] {
            for c in d.cells() {
                b.public(*c);
            }
        }
        let program = compile(b.finish());
        let arena_of = |l: usize, poke: Option<usize>| -> Vec<LfmWord> {
            let mut bytes = tail[..l].to_vec();
            bytes.resize(MAX, 0);
            if let Some(i) = poke {
                bytes[i] = 1;
            }
            let mut a = vec![base_word(FE::from(l as u64))];
            a.extend(bytes.chunks(4).map(|c| {
                base_word(FE::from(u64::from(u32::from_le_bytes(
                    c.try_into().expect("4 bytes"),
                ))))
            }));
            a
        };
        for &l in &reachable {
            let mut host = multilinear::whir_hash::whir_sponge();
            host.append_bytes(seed);
            let _ = host.sample();
            host.append_bytes(&tail[..l]);
            let want1 = host.sample();
            host.append_bytes(b"next");
            let want2 = host.sample();
            let got = publics(&program, &arena_of(l, None)).unwrap_or_else(|e| panic!("L {l}: {e}"));
            assert_eq!(le(&got[..2]), want1.to_vec(), "L {l} (segment {}): the squeeze", 40 + l);
            assert_eq!(le(&got[2..4]), want2.to_vec(), "L {l}: the next squeeze");
            // A nonzero byte past L in the final block (when the block has one).
            let end = (40 + l).div_ceil(128).max(1) * 128 - 40;
            if l < end && l < MAX {
                assert!(publics(&program, &arena_of(l, Some(l))).is_err(), "L {l}: dirty tail");
            }
        }
        let mut a = arena_of(16, None);
        a[0] = base_word(FE::from(12u64));
        assert!(publics(&program, &a).is_err(), "a length outside the set");
        println!("B2 BOUNDED: {} lengths equal to the host", reachable.len());
    }

    /// ★ The carried column stream under BLAKE2b-320 is the host transcript: ONE program (the
    /// count and 40 extensions from the arena) after a post-squeeze prefix appends the first
    /// `count` and draws twice, for counts covering every residue mod 4 (the final block's live
    /// length 40 / 72 / 104 / 8 bytes) at several absolute lengths; the draws equal the host's.
    /// A count below 2 or above the capacity has no execution.
    #[test]
    fn a_stream_absorb_is_the_host_transcript() {
        const CAP: usize = 40;
        let mut b = builder();
        let arena = b.declare_arena((1 + CAP) as u32);
        let count = b.hint_felt(arena, 0);
        let stream: Vec<super::super::builder::Ext> = (0..CAP)
            .map(|i| b.hint_word(arena, 1 + i as u32).as_ext())
            .collect();
        let mut tr = WhirTranscript::for_builder(&mut b);
        let x = b.ext_const(&ext(0xFEED));
        tr.absorb_ext(&mut b, x);
        let _ = tr.sample_ext(&mut b);
        let gamma = emit_stream_absorb_b2(&mut b, &mut tr, &stream, count);
        let next = tr.sample_ext(&mut b);
        b.public(gamma.as_cell());
        b.public(next.as_cell());
        let program = compile(b.finish());
        let values: Vec<FEE> = (0..CAP as u64).map(|i| ext(31 + i)).collect();
        let arena_of = |n: usize| -> Vec<LfmWord> {
            let mut a = vec![base_word(FE::from(n as u64))];
            a.extend(values.iter().map(ext_word));
            a
        };
        for n in [2usize, 3, 4, 5, 6, 7, 8, 13, 18, 31, 39, CAP] {
            let mut host = multilinear::whir_hash::whir_sponge();
            host.append_field_element(&ext(0xFEED));
            let _ = host.sample_field_element();
            for v in &values[..n] {
                host.append_field_element(v);
            }
            let want = [host.sample_field_element(), host.sample_field_element()];
            let got: Vec<FEE> = publics(&program, &arena_of(n))
                .unwrap_or_else(|e| panic!("n {n}: {e}"))
                .iter()
                .map(|w| word_as_ext(w).expect("ext"))
                .collect();
            assert_eq!(got, want, "n {n} ({} bytes): the host transcript", 40 + 32 * n);
        }
        for n in [0usize, 1, CAP + 1] {
            assert!(publics(&program, &arena_of(n)).is_err(), "count {n}");
        }
        println!("B2 STREAM: equal to the host");
    }
}

/// Measurement (lane 118, not for merge): the bounded tail through [`b2_bounded_hash`] against
/// the same tail as the cursor sponge's conditional pieces (each present iff the live length
/// reaches its end; lane 115's dfe781113 replay), on one 40-byte post-squeeze prefix: B2L
/// compressions, other instructions, and both digests equal at every reachable length.
#[cfg(all(test, feature = "blake2b-320"))]
mod cost_tests {
    use super::*;
    use crate::lfm::compiler::compile;
    use crate::lfm::executor::execute;
    use crate::lfm::instr::Instr;
    use crate::lfm::route2_sponge::{B2CursorSponge, Flag};
    use crate::lfm::word::{LfmWord, base_word};

    fn builder() -> LfmBuilder {
        LfmBuilder::new()
            .with_wrap_hash(crate::lfm::edsl::WrapHash::Blake3)
            .with_b3_lean(true)
    }

    /// (program, arena length): the prefix's ten constant halves, `len` and the tail's halves from
    /// the arena, the 40-byte digest and its reversal published.
    fn program(reachable: &[usize], ours: bool) -> crate::lfm::compiler::LfmProgram {
        let max = *reachable.iter().max().expect("a length");
        let nh = max / 4;
        let mut b = builder();
        let arena = b.declare_arena((1 + nh) as u32);
        let len = b.hint_felt(arena, 0);
        let tail: Vec<Felt> = (0..nh).map(|i| b.hint_felt(arena, 1 + i as u32)).collect();
        let prefix: Vec<Felt> = (0..10u64)
            .map(|i| b.felt_const(FE::from(i * 0x0101_0101 + 7)))
            .collect();
        let o = if ours {
            let fixed = b.felt_const(FE::from(40u64));
            let len = b.add(fixed, len);
            let abs: Vec<usize> = reachable.iter().map(|l| 40 + l).collect();
            let blocks = abs.iter().map(|&l| num_blocks(l)).max().expect("a length");
            let mut stream = prefix.clone();
            stream.extend_from_slice(&tail);
            stream.truncate(blocks * HALVES_PER_BLOCK);
            b2_bounded_hash(&mut b, &stream, len, &abs, true)
        } else {
            let mut sponge = B2CursorSponge::new(&mut b);
            sponge.absorb(&mut b, &prefix, Flag::Const(true));
            let mut lens: Vec<(usize, usize)> =
                reachable.iter().copied().enumerate().map(|(i, l)| (l, i)).collect();
            lens.sort_unstable();
            let sel = length_one_hot(&mut b, len, reachable);
            let mut from = 0usize;
            for (k, &(l, _)) in lens.iter().enumerate() {
                let mut acc: Option<Felt> = None;
                for &(_, i) in &lens[k..] {
                    acc = Some(match acc {
                        None => sel[i],
                        Some(x) => b.add(x, sel[i]),
                    });
                }
                let flag = if k == 0 {
                    Flag::Const(true)
                } else {
                    Flag::Cell(acc.expect("a length"))
                };
                let end = l / 4;
                if end > from {
                    sponge.absorb(&mut b, &tail[from..end], flag);
                }
                from = end;
            }
            sponge.finish(&mut b, true)
        };
        for c in o.words {
            b.public(c);
        }
        b.public(o.tail.expect("a tail"));
        for c in o.rev.expect("requested") {
            b.public(c);
        }
        compile(b.finish())
    }

    #[test]
    fn bounded_tail_cells_against_the_cursor_sponge() {
        let cases: Vec<(&str, Vec<usize>)> = vec![
            ("8-byte steps 0..=320 (41)", (0..=40).map(|i| 8 * i).collect()),
            ("quartics 0..=8 (32-byte steps, 9)", (0..=8).map(|i| 32 * i).collect()),
            ("40-byte digests 0..=10 (11)", (0..=10).map(|i| 40 * i).collect()),
            ("two counts 3 / 5 quartics", vec![96, 160]),
            ("quartics 1..=24 (24)", (1..=24).map(|i| 32 * i).collect()),
        ];
        for (name, reachable) in cases {
            let max = *reachable.iter().max().expect("a length");
            let mut seen = Vec::new();
            for ours in [true, false] {
                let p = program(&reachable, ours);
                let comps = p
                    .instrs
                    .iter()
                    .filter(|i| matches!(i, Instr::B2l(_)))
                    .count();
                let other = p.instrs.len() - comps;
                println!(
                    "B2 TAIL COST {name}: {} B2L {comps} ({} cells), other instructions {other}",
                    if ours { "route2_b2" } else { "cursor pieces" },
                    comps * 6068
                );
                let mut digests = Vec::new();
                for &l in &reachable {
                    let msg: Vec<u8> = (0..max as u32).map(|i| (i * 29 + 7) as u8).collect();
                    let mut bytes = msg[..l].to_vec();
                    bytes.resize(max, 0);
                    let mut a: Vec<LfmWord> = vec![base_word(FE::from(l as u64))];
                    a.extend(bytes.chunks(4).map(|c| {
                        base_word(FE::from(u64::from(u32::from_le_bytes(
                            c.try_into().expect("4 bytes"),
                        ))))
                    }));
                    let e = execute(&p, &[a]).unwrap_or_else(|e| panic!("{name} L {l}: {e:?}"));
                    digests.push(e.public_words.iter().map(|(_, w)| *w).collect::<Vec<_>>());
                }
                seen.push(digests);
            }
            assert_eq!(seen[0], seen[1], "{name}: both paths hash alike");
        }
    }
}
