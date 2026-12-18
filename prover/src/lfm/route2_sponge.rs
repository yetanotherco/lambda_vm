//! Route 2, piece B2 (T2 slice 3): the bounded sparse sponge.
//!
//! Today a transcript segment's byte length is an emit-time constant: it fixes the block count,
//! the final `block_len` and the flag schedule, which the B3L instruction takes as immediates. A
//! level-1 program shared by every statement of a tuple cannot fix it: a ladder round's message is
//! 104 or 152 bytes by the round's degree, a half segment `32 + 96·H` bytes by its live halves.
//! This module hashes a segment whose live length `L` is a cell, one of a finite set of
//! profile-reachable lengths (D-ROUTE2-T2-astra, "Cheaper common L1", bullets 2-3):
//!
//! - **Length.** `s_c = [L = L_c]` for every reachable `L_c`, derived without a hint
//!   ([`edsl::is_nonzero`]); `Σ s_c = 1` is asserted, so a length outside the set has no
//!   execution. The cell `L` itself must be bound by the caller (the descriptor, B1).
//! - **Chain.** `N = num_blocks(L)`. Blocks `0..N_max − 1` are compressed as full predecessor
//!   blocks (`block_len` 64, `CHUNK_START` on block 0 only). Compressions past `N − 1` are dead:
//!   total computation whose output nothing selects.
//! - **Final.** The chaining value after exactly `N − 1` blocks (the IV for `N = 1`) and block
//!   `N − 1` are selected by `[N = n]`; one final compression per reachable
//!   (`block_len`, flags) pair runs on them, with its constant length and flags (`CHUNK_START |
//!   CHUNK_END | ROOT` on a one-block message, `CHUNK_END | ROOT` otherwise, the schedule read from
//!   [`chain`]); the output is selected by the one-hot.
//! - **Zero tail.** BLAKE3 zero-pads the final block, and the compression reads all sixteen
//!   lanes whatever `block_len` says: every byte of the selected final block past `L` is asserted
//!   zero (a whole lane by a product with its dead indicator, a straddled lane by a range check
//!   on its live bytes). Without it a prover could steer the digest with bytes the native
//!   transcript never absorbs. Bytes in blocks past the final one feed only dead compressions and
//!   are not read by the digest; a consumer that reads those cells bounds them itself.
//!
//! The result is `Blake3Std(bytes[..L])` (the single-chunk chain, also past 1,024 bytes), plain and
//! byte-reversed, as the replay's squeeze needs. [`super::transcript_replay::TranscriptReplay`]
//! takes a bounded tail through `append_bounded_halves`; its squeeze and state read call
//! [`bounded_hash_inner`] (a two-length tail: [`two_case_hash_inner`]).
#![allow(
    dead_code,
    reason = "route-2 PoC: items kept for the staged pieces and their tests"
)]

use crypto::hash::blake3::BLAKE3_IV;
use crypto::hash::blake3::chain::{self, BLOCK_LEN};

use super::builder::{B3Block, B3Cv, Cell, Felt, LfmBuilder};
use super::edsl::{self, WrapDigest};
use super::keccak_host::BYTES_PER_HALF;
use crate::tables::types::FE;

/// `u32` halves in one 64-byte BLAKE3 block.
const HALVES_PER_BLOCK: usize = BLOCK_LEN / BYTES_PER_HALF;

/// A test-only deviation from the honest circuit: each one drops or changes one rule, so a test
/// can show the rule is load-bearing (the native comparison or the execution refuses without it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum Mutation {
    Honest,
    /// The final compression of a one-block message without `CHUNK_START`.
    SingleFinalWithoutStart,
    /// Every final compression at `block_len` 64.
    FinalLenFull,
    /// No zero check on the final block's bytes past `L`.
    NoZeroTail,
    /// No `Σ s_c = 1`: a length outside the set executes with every selector zero.
    NoLengthSum,
}

/// One reachable length's shape: its blocks and its final compression's constants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Case {
    len: usize,
    blocks: usize,
    final_len: u32,
    final_flags: u32,
}

impl Case {
    fn of(len: usize) -> Self {
        let blocks = chain::num_blocks(len);
        Case {
            len,
            blocks,
            final_len: chain::block_len_of(blocks - 1, len),
            final_flags: chain::block_flags(blocks - 1, blocks),
        }
    }
}

/// The one-hot of the cell `len` over `reachable` (distinct): `s_c = 1 − [len ≠ L_c]`, three
/// `LFM_BALU` rows and a subtraction a case, nothing hinted. `Σ s_c = 1` is asserted (unless the
/// mutation drops it): at most one `s_c` is 1 because the lengths are distinct, and the sum
/// forces one.
fn length_one_hot(
    b: &mut LfmBuilder,
    len: Felt,
    reachable: &[usize],
    mutation: Mutation,
) -> Vec<Felt> {
    let one = b.felt_const(FE::one());
    let zero = b.felt_const(FE::zero());
    let mut sum = zero;
    let mut sel = Vec::with_capacity(reachable.len());
    for &l in reachable {
        let lc = b.felt_const(FE::from(l as u64));
        let diff = b.sub(len, lc);
        let ne = edsl::is_nonzero(b, diff);
        let s = b.sub(one, ne.as_felt());
        sum = b.add(sum, s);
        sel.push(s);
    }
    if mutation != Mutation::NoLengthSum {
        b.assert_eq(sum, one);
    }
    sel
}

/// `Σ_{c ∈ group} s_c`: one indicator per group of cases. Each is boolean when the `s_c` are a
/// one-hot and the groups are disjoint.
fn group_sum(b: &mut LfmBuilder, sel: &[Felt], members: &[usize]) -> Felt {
    let mut acc = sel[members[0]];
    for &c in &members[1..] {
        acc = b.add(acc, sel[c]);
    }
    acc
}

/// `cands[g]` where `ind` is a one-hot over the groups: a chain of selects (`ind[g] = 1` takes
/// candidate `g`; later indicators are zero and keep it).
fn select_one_hot(b: &mut LfmBuilder, ind: &[Felt], cands: &[Cell]) -> Cell {
    let mut acc = cands[0];
    for g in 1..cands.len() {
        acc = b
            .select(super::builder::Bit(ind[g].addr()), acc, cands[g])
            .0;
    }
    acc
}

/// `Blake3Std(bytes[..L])` over `stream`'s bytes (four a half, little-endian), `L = len` one of
/// `reachable` (distinct byte lengths, each within the stream), plain digest and, if `want_rev`,
/// the byte-reversed digest. See the module header for the circuit and its rules.
pub(crate) fn bounded_hash_inner(
    b: &mut LfmBuilder,
    stream: &[Felt],
    len: Felt,
    reachable: &[usize],
    want_rev: bool,
    mutation: Mutation,
) -> (WrapDigest, Option<[Cell; 2]>) {
    assert!(
        !reachable.is_empty(),
        "a bounded segment has a reachable length"
    );
    {
        let mut sorted = reachable.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(
            sorted.len(),
            reachable.len(),
            "reachable lengths are distinct"
        );
    }
    let cases: Vec<Case> = reachable.iter().map(|&l| Case::of(l)).collect();
    let max_blocks = cases.iter().map(|c| c.blocks).max().expect("nonempty");
    let max_len = *reachable.iter().max().expect("nonempty");
    assert!(
        max_len <= BYTES_PER_HALF * stream.len() && stream.len() <= HALVES_PER_BLOCK * max_blocks,
        "the stream holds the longest reachable length and no block past it ({} halves, {max_len} \
         bytes, {max_blocks} blocks)",
        stream.len()
    );
    let zero = b.felt_const(FE::zero());
    let half = |i: usize| stream.get(i).copied().unwrap_or(zero);

    let sel = length_one_hot(b, len, reachable, mutation);

    // The blocks, packed once: the chain reads 0..max_blocks − 1, the finals any of them.
    let blocks: Vec<[Cell; 4]> = (0..max_blocks)
        .map(|k| {
            core::array::from_fn(|w| {
                let at = k * HALVES_PER_BLOCK + 4 * w;
                b.pack_word([half(at), half(at + 1), half(at + 2), half(at + 3)])
            })
        })
        .collect();

    // The capped chain of full predecessor blocks. cv[k] is the chaining value after k blocks;
    // cv[0] is the IV (no cell: the lean row reads none).
    let mut cv: Vec<Option<[Cell; 2]>> = vec![None];
    for (k, block) in blocks.iter().enumerate().take(max_blocks - 1) {
        let start = match cv[k] {
            None => B3Cv::Iv,
            Some(w) => B3Cv::Words(w),
        };
        // A full block that is not the last: CHUNK_START on block 0 only.
        let flags = chain::block_flags(k, k + 2);
        let out = b.b3_compress(start, B3Block::Lanes(*block), BLOCK_LEN as u8, flags as u8);
        cv.push(Some(out));
    }

    // Group the cases by block count: [N = n] selects the chaining value and the final block.
    let mut by_blocks: Vec<(usize, Vec<usize>)> = Vec::new();
    for (c, case) in cases.iter().enumerate() {
        match by_blocks.iter_mut().find(|(n, _)| *n == case.blocks) {
            Some((_, v)) => v.push(c),
            None => by_blocks.push((case.blocks, vec![c])),
        }
    }
    let t: Vec<Felt> = by_blocks
        .iter()
        .map(|(_, m)| group_sum(b, &sel, m))
        .collect();
    let final_cv = if by_blocks.len() == 1 {
        match cv[by_blocks[0].0 - 1] {
            None => B3Cv::Iv,
            Some(w) => B3Cv::Words(w),
        }
    } else {
        // A one-block case selects the IV as two constant words.
        let iv_words: [Cell; 2] = core::array::from_fn(|w| {
            b.digest_const(core::array::from_fn(|l| {
                FE::from(u64::from(BLAKE3_IV[4 * w + l]))
            }))
            .as_cell()
        });
        let words: [Cell; 2] = core::array::from_fn(|w| {
            let cands: Vec<Cell> = by_blocks
                .iter()
                .map(|(n, _)| cv[n - 1].unwrap_or(iv_words)[w])
                .collect();
            select_one_hot(b, &t, &cands)
        });
        B3Cv::Words(words)
    };
    let final_block: [Cell; 4] = core::array::from_fn(|w| {
        let cands: Vec<Cell> = by_blocks.iter().map(|(n, _)| blocks[n - 1][w]).collect();
        select_one_hot(b, &t, &cands)
    });

    // The zero tail: every byte of a case's final block past L is zero where that case is live.
    if mutation != Mutation::NoZeroTail {
        for (n, members) in &by_blocks {
            for j in 0..HALVES_PER_BLOCK {
                let i = (n - 1) * HALVES_PER_BLOCK + j;
                let first_byte = BYTES_PER_HALF * j;
                // Cases whose live bytes end at or before this half: the whole half is dead.
                let dead: Vec<usize> = members
                    .iter()
                    .copied()
                    .filter(|&c| cases[c].final_len as usize <= first_byte)
                    .collect();
                if !dead.is_empty() {
                    let d = group_sum(b, &sel, &dead);
                    let v = b.mul(d, half(i));
                    b.assert_eq(v, zero);
                }
                // Cases whose live bytes end inside this half: its top bytes are dead.
                for &c in members {
                    let live = cases[c].final_len as usize;
                    if live > first_byte && live < first_byte + BYTES_PER_HALF {
                        let r = live - first_byte;
                        let x = b.mul(sel[c], half(i));
                        let bits = b.bit_dec(x, 8 * r);
                        let mut acc = zero;
                        for (k, bit) in bits.iter().enumerate() {
                            let w = b.felt_const(FE::from(1u64 << k));
                            acc = b.mul_add(bit.as_felt(), w, acc);
                        }
                        b.assert_eq(acc, x);
                    }
                }
            }
        }
    }

    // One final compression per reachable (block_len, flags) pair, on the selected input.
    let mut finals: Vec<((u32, u32), Vec<usize>)> = Vec::new();
    for (c, case) in cases.iter().enumerate() {
        let key = (case.final_len, case.final_flags);
        match finals.iter_mut().find(|(k, _)| *k == key) {
            Some((_, v)) => v.push(c),
            None => finals.push((key, vec![c])),
        }
    }
    let u: Vec<Felt> = finals.iter().map(|(_, m)| group_sum(b, &sel, m)).collect();
    let mut plain: Vec<[Cell; 2]> = Vec::with_capacity(finals.len());
    let mut revs: Vec<[Cell; 2]> = Vec::with_capacity(finals.len());
    for &((final_len, flags), _) in &finals {
        let (final_len, flags) = match mutation {
            Mutation::FinalLenFull => (BLOCK_LEN as u32, flags),
            Mutation::SingleFinalWithoutStart if flags == chain::FLAGS_ONE_BLOCK => {
                (final_len, flags & !1)
            }
            _ => (final_len, flags),
        };
        let block = B3Block::Lanes(final_block);
        if want_rev {
            let (d, r) = b.b3_compress_rev(final_cv, block, final_len as u8, flags as u8);
            plain.push(d);
            revs.push(r);
        } else {
            plain.push(b.b3_compress(final_cv, block, final_len as u8, flags as u8));
        }
    }
    let pick = |b: &mut LfmBuilder, outs: &[[Cell; 2]]| -> [Cell; 2] {
        core::array::from_fn(|w| {
            let cands: Vec<Cell> = outs.iter().map(|o| o[w]).collect();
            select_one_hot(b, &u, &cands)
        })
    };
    let d = pick(b, &plain);
    let rev = want_rev.then(|| pick(b, &revs));
    (WrapDigest::from_pair(d[0], d[1]), rev)
}

// ================= Two lengths by a bound bit: the mixed {3, 5} round (cost lever B) =================

/// A test-only deviation of [`two_case_hash_inner`] (see [`Mutation`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum TwoCaseMutation {
    Honest,
    /// The short final compression at `block_len` 64.
    ShortLenFull,
    /// The short final block reads the stream's halves past the short length (a degree-3 round's
    /// fourth value wired in) instead of constant zeros.
    ShortReadsTail,
    /// The long final compression on the short arm's chaining value (its own chain block
    /// skipped): an incorrect CV.
    LongSkipsChain,
    /// The long arm's reversed digest taken from the short compression.
    RevFromShort,
    /// (Transcript level, [`super::whir_transcript::WhirTranscript::absorb_exts_two_case`]) no
    /// canonical-zero rule on the values past the short count when short.
    NoDeadZero,
    /// `ShortReadsTail` and `NoDeadZero` together.
    ShortReadsTailNoDeadZero,
    /// The digests selected by the negated bit.
    HashUsesWrongDegree,
    /// The chain restarted at each 1,024-byte chunk boundary (`CHUNK_START` on block 16, 32, …), as
    /// multi-chunk standard BLAKE3 would frame it; the native `Blake3Std` chain never does.
    RestartAtChunkBoundary,
    /// The long final compression at `block_len` 64.
    WrongLongFinalLen,
    /// Both final compressions without `ROOT`.
    WrongFinalFlags,
    /// (Transcript level) the canonical-zero rule gated by the bit instead of its negation.
    DeadZeroUsesWrongDegree,
    /// (Replay level) the two-case append keeps the buffered candidates and cursor.
    KeepBufferedCandidatesOnAbsorb,
}

impl TwoCaseMutation {
    fn reads_tail(self) -> bool {
        matches!(self, Self::ShortReadsTail | Self::ShortReadsTailNoDeadZero)
    }

    /// Whether the transcript drops the canonical-zero rule.
    pub(crate) fn drops_dead_zero(self) -> bool {
        matches!(self, Self::NoDeadZero | Self::ShortReadsTailNoDeadZero)
    }

    /// A chain block's flags under the mutation (BLAKE3's flag bits: `CHUNK_START` 1, `ROOT` 8).
    fn chain_flags(self, k: usize, num_blocks: usize) -> u32 {
        let f = chain::block_flags(k, num_blocks);
        if self == Self::RestartAtChunkBoundary && k > 0 && k.is_multiple_of(16) {
            f | 1
        } else {
            f
        }
    }

    /// A final block's flags under the mutation.
    fn final_flags(self, k: usize, num_blocks: usize) -> u32 {
        let f = self.chain_flags(k, num_blocks);
        if self == Self::WrongFinalFlags {
            f & !8
        } else {
            f
        }
    }
}

/// Word `w` of block `k`: the stream's halves below `limit`, constant zeros at and past it. A word
/// with no live half is the constant zero word (no pack); other words are packed once per
/// distinct (first half, live halves) and shared by every arm that reads them.
fn masked_word(
    b: &mut LfmBuilder,
    stream: &[Felt],
    packed: &mut Vec<((usize, usize), Cell)>,
    k: usize,
    w: usize,
    limit: usize,
) -> Cell {
    let first = k * HALVES_PER_BLOCK + 4 * w;
    let live = limit.min(stream.len()).saturating_sub(first).min(4);
    let zero = b.felt_const(FE::zero());
    if live == 0 {
        return zero.as_cell();
    }
    if let Some(&(_, c)) = packed.iter().find(|(key, _)| *key == (first, live)) {
        return c;
    }
    let lanes = core::array::from_fn(|j| if j < live { stream[first + j] } else { zero });
    let c = b.pack_word(lanes);
    packed.push(((first, live), c));
    c
}

fn masked_block(
    b: &mut LfmBuilder,
    stream: &[Felt],
    packed: &mut Vec<((usize, usize), Cell)>,
    k: usize,
    limit: usize,
) -> [Cell; 4] {
    core::array::from_fn(|w| masked_word(b, stream, packed, k, w, limit))
}

/// `Blake3Std(bytes[..L])` over `stream`'s bytes (four a half, little-endian), `L` one of two
/// lengths in whole halves, `short_len < long_len`, chosen by the cell `long` (`L = long_len` iff
/// `long = 1`). The caller holds `long` boolean and binds it (a ladder round: the slot's degree
/// bit, a function of the descriptor's unary heights). Route-2 cost lever B (D-ROUTE2-COST-astra
/// §2, D-ROUTE2-COST-fable §4); it replaces [`bounded_hash_inner`]'s length one-hot, zero tail and
/// final-input selects for a two-length tail:
///
/// - the blocks before the short final block are full and live at both lengths: compressed once;
/// - the short arm: its final block with the halves at and past `short_len` wired to the constant
///   zero (BLAKE3's padding), `block_len` and flags constants;
/// - the long arm: from the same chaining value, its own chain blocks and its final block, the
///   halves past `long_len` constant zeros;
/// - the plain and the reversed digests selected by `long`; ONE draw follows (the caller's).
///
/// Every input a compression reads is either a stream half below its arm's length or a constant,
/// so each arm's digest is exactly `Blake3Std` of that arm's bytes: nothing past `short_len` can
/// reach the short digest (no zero assert is needed, unlike the bounded tail whose final block is
/// a selected stream block). Halves past `short_len` are therefore unobserved when `long = 0`.
pub(crate) fn two_case_hash_inner(
    b: &mut LfmBuilder,
    stream: &[Felt],
    long: Felt,
    short_len: usize,
    long_len: usize,
    want_rev: bool,
    mutation: TwoCaseMutation,
) -> (WrapDigest, Option<[Cell; 2]>) {
    assert!(short_len < long_len, "two lengths, the short one first");
    assert!(
        short_len.is_multiple_of(BYTES_PER_HALF) && long_len.is_multiple_of(BYTES_PER_HALF),
        "both lengths are whole halves"
    );
    assert!(
        long_len <= BYTES_PER_HALF * stream.len(),
        "the stream holds the long length"
    );
    let hs = short_len / BYTES_PER_HALF;
    let hl = long_len / BYTES_PER_HALF;
    let ns = chain::num_blocks(short_len);
    let nl = chain::num_blocks(long_len);
    let mut packed: Vec<((usize, usize), Cell)> = Vec::new();

    // The shared predecessor blocks.
    let mut cv = B3Cv::Iv;
    for k in 0..ns - 1 {
        let blk = masked_block(b, stream, &mut packed, k, hs);
        let flags = mutation.chain_flags(k, k + 2);
        cv = B3Cv::Words(b.b3_compress(cv, B3Block::Lanes(blk), BLOCK_LEN as u8, flags as u8));
    }
    let finish = |b: &mut LfmBuilder, cv: B3Cv, blk: [Cell; 4], len: u32, flags: u32| {
        if want_rev {
            let (d, r) = b.b3_compress_rev(cv, B3Block::Lanes(blk), len as u8, flags as u8);
            (d, Some(r))
        } else {
            (
                b.b3_compress(cv, B3Block::Lanes(blk), len as u8, flags as u8),
                None,
            )
        }
    };

    // The short arm.
    let short_limit = if mutation.reads_tail() {
        stream.len()
    } else {
        hs
    };
    let sblk = masked_block(b, stream, &mut packed, ns - 1, short_limit);
    let slen = match mutation {
        TwoCaseMutation::ShortLenFull => BLOCK_LEN as u32,
        _ => chain::block_len_of(ns - 1, short_len),
    };
    let (s_plain, s_rev) = finish(b, cv, sblk, slen, mutation.final_flags(ns - 1, ns));

    // The long arm.
    let mut lcv = cv;
    if mutation != TwoCaseMutation::LongSkipsChain {
        for k in ns - 1..nl - 1 {
            let blk = masked_block(b, stream, &mut packed, k, hl);
            let flags = mutation.chain_flags(k, nl);
            lcv =
                B3Cv::Words(b.b3_compress(lcv, B3Block::Lanes(blk), BLOCK_LEN as u8, flags as u8));
        }
    }
    let lblk = masked_block(b, stream, &mut packed, nl - 1, hl);
    let llen = match mutation {
        TwoCaseMutation::WrongLongFinalLen => BLOCK_LEN as u32,
        _ => chain::block_len_of(nl - 1, long_len),
    };
    let (l_plain, l_rev) = finish(b, lcv, lblk, llen, mutation.final_flags(nl - 1, nl));

    let bit = super::builder::Bit(long.addr());
    let (s_plain, l_plain, s_rev, l_rev) = if mutation == TwoCaseMutation::HashUsesWrongDegree {
        (l_plain, s_plain, l_rev, s_rev)
    } else {
        (s_plain, l_plain, s_rev, l_rev)
    };
    let d: [Cell; 2] = core::array::from_fn(|w| b.select(bit, s_plain[w], l_plain[w]).0);
    let rev = want_rev.then(|| {
        let (s_rev, l_rev) = (s_rev.expect("requested"), l_rev.expect("requested"));
        let l_rev = if mutation == TwoCaseMutation::RevFromShort {
            s_rev
        } else {
            l_rev
        };
        core::array::from_fn(|w| b.select(bit, s_rev[w], l_rev[w]).0)
    });
    (WrapDigest::from_pair(d[0], d[1]), rev)
}

// ======================= B2c: pieces at a runtime cursor =======================

/// A bit known at emit time or held in a cell (held boolean where it is made).
#[derive(Clone, Copy, Debug)]
pub(crate) enum Flag {
    Const(bool),
    Cell(Felt),
}

/// A test-only deviation of the cursor sponge (see [`Mutation`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum CursorMutation {
    Honest,
    /// An uncertain first block is compressed as if a block had already been compressed (no
    /// `CHUNK_START` variant).
    AssumeStarted,
    /// A seeded sponge that has not compressed a block: its first compression from the IV with
    /// `CHUNK_START`, the seed's chaining value unread.
    SeedWithStartFlag,
    /// A seeded sponge without the zero assert on the pending halves at and past the cursor.
    NoPendingZero,
    /// A seeded sponge without `Σ s_c = 1`: a cursor outside the set executes with every
    /// indicator zero.
    NoCursorSum,
}

/// The front seed's cells (route 2, D-ROUTE2-FRONT-S ruling B): the transcript's state after the
/// block statement, as the descriptor's FRONT record holds it
/// ([`super::route2_front::FrontSeed`]): the chaining value as eight `u32` lanes, the pending block
/// as sixteen halves and the cursor in halves. The caller binds every cell (the descriptor digest).
#[derive(Clone, Copy, Debug)]
pub(crate) struct SeedCells {
    pub cv: [Felt; 8],
    pub pending: [Felt; HALVES_PER_BLOCK],
    pub cursor: Felt,
}

/// The front seed's cells of the build's sponge: [`SeedCells`] (BLAKE3), [`B2SeedCells`] under
/// `blake2b-320`.
#[cfg(feature = "blake2b-320")]
pub(crate) type FrontSeedCells = B2SeedCells;
#[cfg(not(feature = "blake2b-320"))]
pub(crate) type FrontSeedCells = SeedCells;

/// One BLAKE3 segment absorbed as a sequence of pieces, each present or not by a cell, at a
/// cursor that is therefore a runtime value (route 2, B2c; D-ROUTE2-T2-astra "carry CV/pending
/// bytes and true length", realized without compaction: every piece is absorbed from its own
/// cells, so a consumer reads the same cells the sponge hashed).
///
/// State: the chaining value (BLAKE3's IV as constant words until a block is compressed), whether
/// a block has been compressed (`started`), the pending block (sixteen halves, zero at and past the
/// cursor) and the cursor as a one-hot over its reachable positions (`1..=16` halves once anything
/// is absorbed: the streaming hasher keeps a full last block pending until it knows more data
/// follows; `0` only for the empty message).
///
/// Absorbing `k` halves at cursor `c`: the merged stream is the pending halves followed by the
/// piece rotated to start at `c` (`Σ_c [cursor = c]·piece[j − c]`, zero elsewhere), of which the
/// first `n_c = (c + k − 1) / 16` blocks are compressed (the first one with `CHUNK_START` if no
/// block was compressed yet: both variants run while that is uncertain) and the next becomes the
/// pending block; `c' = c + k − 16·n_c`. Every candidate is computed; the chaining value, pending
/// block and cursor are selected by the one-hot and then by the piece's presence.
///
/// Finishing compresses the pending block once per reachable (cursor, started) pair with
/// `block_len = 4·c` and `CHUNK_END | ROOT` (plus `CHUNK_START` if no block was compressed) and
/// selects the output. The result is `Blake3Std` of the present pieces' bytes in order.
#[derive(Clone)]
pub(crate) struct CursorSponge {
    cv: [Cell; 2],
    started: Flag,
    pending: [Felt; HALVES_PER_BLOCK],
    cursor: Vec<(usize, Felt)>,
    mutation: CursorMutation,
}

impl CursorSponge {
    /// The empty segment.
    pub(crate) fn new(b: &mut LfmBuilder) -> Self {
        Self::with_mutation(b, CursorMutation::Honest)
    }

    pub(crate) fn with_mutation(b: &mut LfmBuilder, mutation: CursorMutation) -> Self {
        let zero = b.felt_const(FE::zero());
        let one = b.felt_const(FE::one());
        let cv = core::array::from_fn(|w| {
            b.digest_const(core::array::from_fn(|l| {
                FE::from(u64::from(BLAKE3_IV[4 * w + l]))
            }))
            .as_cell()
        });
        CursorSponge {
            cv,
            started: Flag::Const(false),
            pending: [zero; HALVES_PER_BLOCK],
            cursor: vec![(0, one)],
            mutation,
        }
    }

    /// The segment resumed from the front seed `seed`: a block has been compressed (`started`
    /// constant true, so no `CHUNK_START` follows); the cursor one-hot is derived from the one
    /// cursor cell over [`super::route2_front::FRONT_CURSORS`] (`2, 4, ..., 16`) with its sum
    /// asserted one, so a cursor outside the set has no execution; every pending half at or past
    /// the cursor is asserted zero (`pending[j]·Σ_{c ≤ j} [cursor = c] = 0`).
    ///
    /// No range check is added: every seed lane a compression reads is recomposed from
    /// range-checked bytes or limbs by the lean chip's head (the cv as `h`, a live pending half as
    /// a message lane whose merged value is the half itself), and the caller's descriptor digest
    /// binds each cell to the native value.
    pub(crate) fn seeded(b: &mut LfmBuilder, seed: &SeedCells) -> Self {
        Self::seeded_with_mutation(b, seed, CursorMutation::Honest)
    }

    pub(crate) fn seeded_with_mutation(
        b: &mut LfmBuilder,
        seed: &SeedCells,
        mutation: CursorMutation,
    ) -> Self {
        let cursors = super::route2_front::FRONT_CURSORS;
        assert!(
            cursors.iter().all(|&c| (1..=HALVES_PER_BLOCK).contains(&c)),
            "a seed's cursor lies in 1..=16 halves: 0 would finalize an empty block"
        );
        let zero = b.felt_const(FE::zero());
        // The sum is asserted whatever the set's size (a single position's rotation never reads
        // its indicator, so the sum is then all that ties the cell to it).
        let sum_rule = if mutation == CursorMutation::NoCursorSum {
            Mutation::NoLengthSum
        } else {
            Mutation::Honest
        };
        let sel = length_one_hot(b, seed.cursor, &cursors, sum_rule);
        if mutation != CursorMutation::NoPendingZero {
            for (j, &half) in seed.pending.iter().enumerate() {
                let at_or_past: Vec<usize> =
                    (0..cursors.len()).filter(|&i| cursors[i] <= j).collect();
                if at_or_past.is_empty() {
                    continue;
                }
                let dead = group_sum(b, &sel, &at_or_past);
                let junk = b.mul(half, dead);
                b.assert_eq(junk, zero);
            }
        }
        let cv = core::array::from_fn(|w| {
            b.pack_word([
                seed.cv[4 * w],
                seed.cv[4 * w + 1],
                seed.cv[4 * w + 2],
                seed.cv[4 * w + 3],
            ])
        });
        CursorSponge {
            cv,
            started: Flag::Const(mutation != CursorMutation::SeedWithStartFlag),
            pending: seed.pending,
            cursor: cursors.iter().copied().zip(sel).collect(),
            mutation,
        }
    }

    /// Absorb `piece` (whole halves) if `present`.
    pub(crate) fn absorb(&mut self, b: &mut LfmBuilder, piece: &[Felt], present: Flag) {
        let k = piece.len();
        if k == 0 || matches!(present, Flag::Const(false)) {
            return;
        }
        let zero = b.felt_const(FE::zero());
        let one = b.felt_const(FE::one());
        if let Flag::Cell(p) = present {
            // Belt and braces: the presence selects below also hold their bit boolean.
            let sq = b.mul(p, p);
            b.assert_eq(sq, p);
        }
        // The merged stream: pending, then the piece rotated to each reachable cursor.
        let max_c = self.cursor.iter().map(|&(c, _)| c).max().expect("a cursor");
        let len = max_c + k;
        let blocks = len.div_ceil(HALVES_PER_BLOCK);
        let mut merged: Vec<Felt> = Vec::with_capacity(blocks * HALVES_PER_BLOCK);
        for j in 0..blocks * HALVES_PER_BLOCK {
            let mut acc = if j < HALVES_PER_BLOCK {
                self.pending[j]
            } else {
                zero
            };
            for &(c, ind) in &self.cursor {
                if j >= c && j - c < k {
                    acc = if self.cursor.len() == 1 && acc.addr() == zero.addr() {
                        piece[j - c]
                    } else if self.cursor.len() == 1 {
                        b.add(acc, piece[j - c])
                    } else {
                        b.mul_add(ind, piece[j - c], acc)
                    };
                }
            }
            merged.push(acc);
        }
        let words: Vec<[Cell; 4]> = (0..blocks)
            .map(|q| {
                core::array::from_fn(|w| {
                    let at = q * HALVES_PER_BLOCK + 4 * w;
                    b.pack_word([merged[at], merged[at + 1], merged[at + 2], merged[at + 3]])
                })
            })
            .collect();
        // Blocks compressed and the next cursor, per start cursor.
        let shape = |c: usize| {
            let n = (c + k - 1) / HALVES_PER_BLOCK;
            (n, c + k - HALVES_PER_BLOCK * n)
        };
        let n_max = self
            .cursor
            .iter()
            .map(|&(c, _)| shape(c).0)
            .max()
            .expect("a cursor");
        // The chain: cv_after[n] after n blocks of the merged stream.
        let mut cv_after: Vec<[Cell; 2]> = vec![self.cv];
        for (q, block) in words.iter().enumerate().take(n_max) {
            let block = B3Block::Lanes(*block);
            let full = BLOCK_LEN as u8;
            let out = if q > 0 {
                b.b3_compress(B3Cv::Words(cv_after[q]), block, full, 0)
            } else {
                let start = chain::block_flags(0, 2) as u8;
                match (self.started, self.mutation) {
                    (Flag::Const(true), _) | (Flag::Cell(_), CursorMutation::AssumeStarted) => {
                        b.b3_compress(B3Cv::Words(self.cv), block, full, 0)
                    }
                    (Flag::Const(false), _) => b.b3_compress(B3Cv::Iv, block, full, start),
                    (Flag::Cell(s), _) => {
                        // Uncertain: a block was compressed (from the carried value) or not (from
                        // the IV, with CHUNK_START).
                        let fresh = b.b3_compress(B3Cv::Iv, block, full, start);
                        let carried = b.b3_compress(B3Cv::Words(self.cv), block, full, 0);
                        let bit = super::builder::Bit(s.addr());
                        core::array::from_fn(|w| b.select(bit, fresh[w], carried[w]).0)
                    }
                }
            };
            cv_after.push(out);
        }
        // Group the start cursors by blocks compressed: [n_c = n].
        let mut by_n: Vec<(usize, Vec<Felt>)> = Vec::new();
        for &(c, ind) in &self.cursor {
            let n = shape(c).0;
            match by_n.iter_mut().find(|(m, _)| *m == n) {
                Some((_, v)) => v.push(ind),
                None => by_n.push((n, vec![ind])),
            }
        }
        let t: Vec<Felt> = by_n
            .iter()
            .map(|(_, v)| {
                let mut acc = v[0];
                for &x in &v[1..] {
                    acc = b.add(acc, x);
                }
                acc
            })
            .collect();
        let new_cv: [Cell; 2] = core::array::from_fn(|w| {
            let cands: Vec<Cell> = by_n.iter().map(|(n, _)| cv_after[*n][w]).collect();
            select_one_hot(b, &t, &cands)
        });
        let new_pending: [Felt; HALVES_PER_BLOCK] = core::array::from_fn(|j| {
            let cands: Vec<Cell> = by_n
                .iter()
                .map(|(n, _)| merged[n * HALVES_PER_BLOCK + j].as_cell())
                .collect();
            Felt(select_one_hot(b, &t, &cands).addr())
        });
        // The next cursor's one-hot: [c' = d] = Σ_{c : c'(c) = d} [cursor = c].
        let mut new_cursor: Vec<(usize, Felt)> = Vec::new();
        for &(c, ind) in &self.cursor {
            let d = shape(c).1;
            match new_cursor.iter_mut().find(|(e, _)| *e == d) {
                Some((_, acc)) => *acc = b.add(*acc, ind),
                None => new_cursor.push((d, ind)),
            }
        }
        // Whether a block has now been compressed.
        let compressed: Vec<Felt> = self
            .cursor
            .iter()
            .filter(|&&(c, _)| shape(c).0 >= 1)
            .map(|&(_, ind)| ind)
            .collect();
        let new_started = match self.started {
            Flag::Const(true) => Flag::Const(true),
            _ if compressed.len() == self.cursor.len() => Flag::Const(true),
            _ if compressed.is_empty() => self.started,
            Flag::Const(false) => {
                let mut acc = compressed[0];
                for &x in &compressed[1..] {
                    acc = b.add(acc, x);
                }
                Flag::Cell(acc)
            }
            Flag::Cell(s) => {
                // s + (1 − s)·[n_c ≥ 1]
                let mut any = compressed[0];
                for &x in &compressed[1..] {
                    any = b.add(any, x);
                }
                let not_s = b.sub(one, s);
                Flag::Cell(b.mul_add(not_s, any, s))
            }
        };
        // Presence: the new state where present, the old one where not.
        match present {
            Flag::Const(false) => unreachable!("returned above"),
            Flag::Const(true) => {
                self.cv = new_cv;
                self.pending = new_pending;
                self.cursor = new_cursor;
                self.started = new_started;
            }
            Flag::Cell(p) => {
                let bit = super::builder::Bit(p.addr());
                self.cv = core::array::from_fn(|w| b.select(bit, self.cv[w], new_cv[w]).0);
                self.pending = core::array::from_fn(|j| {
                    Felt(
                        b.select(bit, self.pending[j].as_cell(), new_pending[j].as_cell())
                            .0
                            .addr(),
                    )
                });
                let not_p = b.sub(one, p);
                let mut merged_cursor: Vec<(usize, Felt)> = Vec::new();
                for &(c, ind) in &self.cursor {
                    merged_cursor.push((c, b.mul(not_p, ind)));
                }
                for (d, ind) in new_cursor {
                    let w = b.mul(p, ind);
                    match merged_cursor.iter_mut().find(|(e, _)| *e == d) {
                        Some((_, acc)) => *acc = b.add(*acc, w),
                        None => merged_cursor.push((d, w)),
                    }
                }
                merged_cursor.sort_by_key(|&(c, _)| c);
                self.cursor = merged_cursor;
                self.started = match (self.started, new_started) {
                    (Flag::Const(a), Flag::Const(c)) if a == c => Flag::Const(a),
                    (old, new) => {
                        let as_felt = |b: &mut LfmBuilder, f: Flag| match f {
                            Flag::Const(v) => b.felt_const(FE::from(u64::from(v))),
                            Flag::Cell(x) => x,
                        };
                        let (o, n) = (as_felt(b, old), as_felt(b, new));
                        let diff = b.sub(n, o);
                        Flag::Cell(b.mul_add(p, diff, o))
                    }
                };
            }
        }
    }

    /// The segment's digest: plain, and byte-reversed if `want_rev`.
    pub(crate) fn finish(
        &self,
        b: &mut LfmBuilder,
        want_rev: bool,
    ) -> (WrapDigest, Option<[Cell; 2]>) {
        let one = b.felt_const(FE::one());
        let end = chain::block_flags(1, 2) as u8;
        let one_block = chain::FLAGS_ONE_BLOCK as u8;
        let block = B3Block::Lanes(core::array::from_fn(|w| {
            let at = 4 * w;
            b.pack_word([
                self.pending[at],
                self.pending[at + 1],
                self.pending[at + 2],
                self.pending[at + 3],
            ])
        }));
        // (block_len, started, indicator) per reachable final.
        let started_cases: Vec<(bool, Felt)> = match self.started {
            Flag::Const(v) => vec![(v, one)],
            Flag::Cell(s) => {
                let not_s = b.sub(one, s);
                vec![(false, not_s), (true, s)]
            }
        };
        let mut finals: Vec<(u8, bool, Felt)> = Vec::new();
        for &(c, ind) in &self.cursor {
            for &(st, sind) in &started_cases {
                if c == 0 && st {
                    // Unreachable: any absorb leaves the cursor at 1..=16.
                    continue;
                }
                let u = if self.started_is_const() {
                    ind
                } else {
                    b.mul(ind, sind)
                };
                finals.push(((BYTES_PER_HALF * c) as u8, st, u));
            }
        }
        let mut plain = Vec::with_capacity(finals.len());
        let mut revs = Vec::with_capacity(finals.len());
        for &(len, st, _) in &finals {
            let (cv, flags) = if st {
                (B3Cv::Words(self.cv), end)
            } else {
                (B3Cv::Iv, one_block)
            };
            if want_rev {
                let (d, r) = b.b3_compress_rev(cv, block, len, flags);
                plain.push(d);
                revs.push(r);
            } else {
                plain.push(b.b3_compress(cv, block, len, flags));
            }
        }
        let ind: Vec<Felt> = finals.iter().map(|f| f.2).collect();
        let pick = |b: &mut LfmBuilder, outs: &[[Cell; 2]]| -> [Cell; 2] {
            core::array::from_fn(|w| {
                let cands: Vec<Cell> = outs.iter().map(|o| o[w]).collect();
                select_one_hot(b, &ind, &cands)
            })
        };
        let d = pick(b, &plain);
        let rev = want_rev.then(|| pick(b, &revs));
        (WrapDigest::from_pair(d[0], d[1]), rev)
    }

    fn started_is_const(&self) -> bool {
        matches!(self.started, Flag::Const(_))
    }
}

// ======================= the 160-bit suite: BLAKE2b-320 at a runtime cursor =======================

/// `u32` halves in one 128-byte BLAKE2b block.
#[cfg(feature = "blake2b-320")]
pub(crate) const B2_HALVES_PER_BLOCK: usize = crypto::hash::blake2b::B2_BLOCK / BYTES_PER_HALF;

/// The front seed's reachable cursors under BLAKE2b (in halves): the statement's absorbed bytes are
/// whole eight-byte words, and a compressed prefix leaves 8..=128 bytes pending.
#[cfg(feature = "blake2b-320")]
pub(crate) const B2_FRONT_CURSORS: [usize; 16] = {
    let mut c = [0usize; 16];
    let mut i = 0;
    while i < 16 {
        c[i] = 2 * (i + 1);
        i += 1;
    }
    c
};

/// The front seed's cells under BLAKE2b-320 (the transcript's state after the block statement, as
/// the descriptor's FRONT record holds it, [`crypto::hash::blake2b::B2Midstate`]): the chaining
/// value as sixteen `u32` lanes, the bytes compressed so far (`counter`, below `2^32`), the
/// pending block as thirty-two halves and the cursor in halves. The caller binds every cell.
#[cfg(feature = "blake2b-320")]
#[derive(Clone, Copy, Debug)]
pub(crate) struct B2SeedCells {
    pub cv: [Felt; 16],
    pub counter: Felt,
    pub pending: [Felt; 32],
    pub cursor: Felt,
}

/// [`CursorSponge`] for the 160-bit suite: one BLAKE2b-320 segment absorbed as pieces, each present
/// or not by a cell, at a runtime cursor. State: the chaining value (four words, the parameter
/// block's IV as constants until a block is compressed: BLAKE2b has no start flag), the bytes
/// compressed so far (a cell, every compression's counter is it plus a constant through the B2L
/// head's data-counter mode; an emit-time constant while known), the pending block (32 halves,
/// zero at and past the cursor) and the cursor's one-hot (`1..=32` halves once anything is
/// absorbed: a full last block stays pending until more data follows).
#[cfg(feature = "blake2b-320")]
#[derive(Clone)]
pub(crate) struct B2CursorSponge {
    cv: [Cell; 4],
    counter: Felt,
    counter_const: Option<u64>,
    pending: [Felt; 32],
    cursor: Vec<(usize, Felt)>,
}

#[cfg(feature = "blake2b-320")]
impl B2CursorSponge {
    const OUTLEN: u8 = 40;

    /// The empty segment.
    pub(crate) fn new(b: &mut LfmBuilder) -> Self {
        let zero = b.felt_const(FE::zero());
        let one = b.felt_const(FE::one());
        let iv = crypto::hash::blake2b::b2_param_iv(usize::from(Self::OUTLEN));
        let lanes: Vec<u64> = iv.iter().flat_map(|w| [w & 0xffff_ffff, w >> 32]).collect();
        let cv = core::array::from_fn(|w| {
            b.digest_const(core::array::from_fn(|l| FE::from(lanes[4 * w + l])))
                .as_cell()
        });
        B2CursorSponge {
            cv,
            counter: zero,
            counter_const: Some(0),
            pending: [zero; 32],
            cursor: vec![(0, one)],
        }
    }

    /// The segment resumed from the front seed: the cursor's one-hot over [`B2_FRONT_CURSORS`]
    /// with its sum asserted one, every pending half at or past the cursor asserted zero.
    pub(crate) fn seeded(b: &mut LfmBuilder, seed: &B2SeedCells) -> Self {
        let cursors = B2_FRONT_CURSORS;
        let zero = b.felt_const(FE::zero());
        // Review R-B2CTR F1: the head does not range-check a counter word's lanes, so the counter
        // every compression's count is built on is held below 2^32 here (its canonical value's
        // low 32 bits recompose to it); the descriptor digest binds it to the native count.
        let bits = b.bit_dec(seed.counter, 32);
        let low = edsl::bits_to_felt(b, &bits);
        b.assert_eq(low, seed.counter);
        let sel = length_one_hot(b, seed.cursor, &cursors, Mutation::Honest);
        for (j, &half) in seed.pending.iter().enumerate() {
            let at_or_past: Vec<usize> = (0..cursors.len()).filter(|&i| cursors[i] <= j).collect();
            if at_or_past.is_empty() {
                continue;
            }
            let dead = group_sum(b, &sel, &at_or_past);
            let junk = b.mul(half, dead);
            b.assert_eq(junk, zero);
        }
        let cv = core::array::from_fn(|w| {
            b.pack_word([
                seed.cv[4 * w],
                seed.cv[4 * w + 1],
                seed.cv[4 * w + 2],
                seed.cv[4 * w + 3],
            ])
        });
        B2CursorSponge {
            cv,
            counter: seed.counter,
            counter_const: None,
            pending: seed.pending,
            cursor: cursors.iter().copied().zip(sel).collect(),
        }
    }

    /// The counter `counter + delta` for a compression: an immediate while the counter is an
    /// emit-time constant, else the data-counter mode over the counter's word.
    fn count(&self, b: &mut LfmBuilder, delta: usize) -> super::builder::B2Count {
        use super::builder::B2Count;
        match self.counter_const {
            Some(c) => B2Count::Imm(c + delta as u64),
            None => {
                let zero = b.felt_const(FE::zero());
                let base = b.pack_word([self.counter, zero, zero, zero]);
                B2Count::Word {
                    base,
                    delta: u32::try_from(delta).expect("a delta below 2^32"),
                }
            }
        }
    }

    fn block_halves(b: &mut LfmBuilder, halves: &[Felt]) -> [super::builder::B2Half; 2] {
        use super::builder::B2Half;
        let w: [Cell; 8] = core::array::from_fn(|w| {
            b.pack_word([
                halves[4 * w],
                halves[4 * w + 1],
                halves[4 * w + 2],
                halves[4 * w + 3],
            ])
        });
        [
            B2Half::Lanes([w[0], w[1], w[2], w[3]]),
            B2Half::Lanes([w[4], w[5], w[6], w[7]]),
        ]
    }

    /// Absorb `piece` (whole halves) if `present`.
    pub(crate) fn absorb(&mut self, b: &mut LfmBuilder, piece: &[Felt], present: Flag) {
        use super::builder::B2Cv;
        let k = piece.len();
        if k == 0 || matches!(present, Flag::Const(false)) {
            return;
        }
        let hpb = B2_HALVES_PER_BLOCK;
        let zero = b.felt_const(FE::zero());
        let one = b.felt_const(FE::one());
        if let Flag::Cell(p) = present {
            let sq = b.mul(p, p);
            b.assert_eq(sq, p);
        }
        let max_c = self.cursor.iter().map(|&(c, _)| c).max().expect("a cursor");
        let blocks = (max_c + k).div_ceil(hpb);
        let mut merged: Vec<Felt> = Vec::with_capacity(blocks * hpb);
        for j in 0..blocks * hpb {
            let mut acc = if j < hpb { self.pending[j] } else { zero };
            for &(c, ind) in &self.cursor {
                if j >= c && j - c < k {
                    acc = if self.cursor.len() == 1 && acc.addr() == zero.addr() {
                        piece[j - c]
                    } else if self.cursor.len() == 1 {
                        b.add(acc, piece[j - c])
                    } else {
                        b.mul_add(ind, piece[j - c], acc)
                    };
                }
            }
            merged.push(acc);
        }
        let shape = |c: usize| {
            let n = (c + k - 1) / hpb;
            (n, c + k - hpb * n)
        };
        let n_max = self
            .cursor
            .iter()
            .map(|&(c, _)| shape(c).0)
            .max()
            .expect("a cursor");
        let mut cv_after: Vec<[Cell; 4]> = vec![self.cv];
        for q in 0..n_max {
            // PoC (design B ROM at 160): one census body per compression, so a long absorb is a
            // run of one fixed body and not one body per length.
            let _s = super::builder::census_hook::Scope::new("b2_block");
            let halves = Self::block_halves(b, &merged[q * hpb..(q + 1) * hpb]);
            let count = self.count(b, crypto::hash::blake2b::B2_BLOCK * (q + 1));
            let out = b.b2_compress_at(
                Self::OUTLEN,
                B2Cv::Words(cv_after[q]),
                halves,
                count,
                false,
                false,
                false,
            );
            cv_after.push(out.words);
        }
        let mut by_n: Vec<(usize, Vec<Felt>)> = Vec::new();
        for &(c, ind) in &self.cursor {
            let n = shape(c).0;
            match by_n.iter_mut().find(|(m, _)| *m == n) {
                Some((_, v)) => v.push(ind),
                None => by_n.push((n, vec![ind])),
            }
        }
        let t: Vec<Felt> = by_n
            .iter()
            .map(|(_, v)| {
                let mut acc = v[0];
                for &x in &v[1..] {
                    acc = b.add(acc, x);
                }
                acc
            })
            .collect();
        let new_cv: [Cell; 4] = core::array::from_fn(|w| {
            let cands: Vec<Cell> = by_n.iter().map(|(n, _)| cv_after[*n][w]).collect();
            select_one_hot(b, &t, &cands)
        });
        let new_pending: [Felt; 32] = core::array::from_fn(|j| {
            let cands: Vec<Cell> = by_n
                .iter()
                .map(|(n, _)| merged[n * hpb + j].as_cell())
                .collect();
            Felt(select_one_hot(b, &t, &cands).addr())
        });
        // The counter after: counter + 128·n by the one-hot (a constant when one case).
        let (new_counter, new_const) = if by_n.len() == 1 {
            let add = (crypto::hash::blake2b::B2_BLOCK * by_n[0].0) as u64;
            let c = b.felt_const(FE::from(add));
            (b.add(self.counter, c), self.counter_const.map(|x| x + add))
        } else {
            let mut acc = self.counter;
            for ((n, _), &ind) in by_n.iter().zip(&t) {
                let add = b.felt_const(FE::from((crypto::hash::blake2b::B2_BLOCK * n) as u64));
                acc = b.mul_add(ind, add, acc);
            }
            (acc, None)
        };
        let mut new_cursor: Vec<(usize, Felt)> = Vec::new();
        for &(c, ind) in &self.cursor {
            let d = shape(c).1;
            match new_cursor.iter_mut().find(|(e, _)| *e == d) {
                Some((_, acc)) => *acc = b.add(*acc, ind),
                None => new_cursor.push((d, ind)),
            }
        }
        match present {
            Flag::Const(false) => unreachable!("returned above"),
            Flag::Const(true) => {
                self.cv = new_cv;
                self.pending = new_pending;
                self.cursor = new_cursor;
                self.counter = new_counter;
                self.counter_const = new_const;
            }
            Flag::Cell(p) => {
                let bit = super::builder::Bit(p.addr());
                self.cv = core::array::from_fn(|w| b.select(bit, self.cv[w], new_cv[w]).0);
                self.pending = core::array::from_fn(|j| {
                    Felt(
                        b.select(bit, self.pending[j].as_cell(), new_pending[j].as_cell())
                            .0
                            .addr(),
                    )
                });
                let diff = b.sub(new_counter, self.counter);
                self.counter = b.mul_add(p, diff, self.counter);
                if self.counter_const != new_const {
                    self.counter_const = None;
                }
                let not_p = b.sub(one, p);
                let mut merged_cursor: Vec<(usize, Felt)> = Vec::new();
                for &(c, ind) in &self.cursor {
                    merged_cursor.push((c, b.mul(not_p, ind)));
                }
                for (d, ind) in new_cursor {
                    let w = b.mul(p, ind);
                    match merged_cursor.iter_mut().find(|(e, _)| *e == d) {
                        Some((_, acc)) => *acc = b.add(*acc, w),
                        None => merged_cursor.push((d, w)),
                    }
                }
                merged_cursor.sort_by_key(|&(c, _)| c);
                self.cursor = merged_cursor;
            }
        }
    }

    /// The segment's final compression's output, selected by the cursor: `h'` (four words), the
    /// tail word `(h'8, h'9, 0, 0)` and, if `want_rev`, the first 32 bytes reversed.
    pub(crate) fn finish(&self, b: &mut LfmBuilder, want_rev: bool) -> super::builder::B2Out {
        use super::builder::B2Cv;
        let halves = Self::block_halves(b, &self.pending);
        let mut outs = Vec::with_capacity(self.cursor.len());
        for &(c, _) in &self.cursor {
            let count = self.count(b, BYTES_PER_HALF * c);
            outs.push(b.b2_compress_at(
                Self::OUTLEN,
                B2Cv::Words(self.cv),
                halves,
                count,
                true,
                true,
                want_rev,
            ));
        }
        let ind: Vec<Felt> = self.cursor.iter().map(|&(_, i)| i).collect();
        let words = core::array::from_fn(|w| {
            let cands: Vec<Cell> = outs.iter().map(|o| o.words[w]).collect();
            select_one_hot(b, &ind, &cands)
        });
        let tails: Vec<Cell> = outs.iter().map(|o| o.tail.expect("asked")).collect();
        let tail = select_one_hot(b, &ind, &tails);
        let rev = want_rev.then(|| {
            core::array::from_fn(|w| {
                let cands: Vec<Cell> = outs.iter().map(|o| o.rev.expect("asked")[w]).collect();
                select_one_hot(b, &ind, &cands)
            })
        });
        super::builder::B2Out {
            words,
            tail: Some(tail),
            rev,
        }
    }
}

#[cfg(all(test, not(feature = "blake2b-320")))]
mod tests {
    use crypto::fiat_shamir::default_transcript::DefaultTranscript;
    use crypto::fiat_shamir::is_transcript::IsTranscript;
    use crypto::fiat_shamir::transcript_hash::Blake3StdTranscriptHash;
    use crypto::hash::blake3::blake3_chain;

    use super::*;
    use crate::lfm::compiler::{LfmProgram, compile};
    use crate::lfm::executor::execute;
    use crate::lfm::instr::Instr;
    use crate::lfm::transcript_replay::TranscriptReplay;
    use crate::lfm::word::{LfmWord, base_word, word_as_ext};
    use crate::tables::types::{FEE, GoldilocksExtension};

    type Host = DefaultTranscript<GoldilocksExtension, Blake3StdTranscriptHash>;

    fn builder() -> LfmBuilder {
        LfmBuilder::new()
            .with_wrap_hash(edsl::WrapHash::Blake3)
            .with_b3_lean(true)
    }

    /// Deterministic message bytes, nonzero almost everywhere.
    fn bytes(seed: u8, len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| seed.wrapping_mul(37).wrapping_add(i as u8).wrapping_add(1) | 1)
            .collect()
    }

    /// `len` and `cap` halves of `data` (zero past it) as arena words.
    fn arena(len: usize, data: &[u8], cap: usize) -> Vec<LfmWord> {
        let mut out = vec![base_word(FE::from(len as u64))];
        for h in 0..cap {
            let mut q = [0u8; 4];
            for (k, byte) in q.iter_mut().enumerate() {
                *byte = data.get(4 * h + k).copied().unwrap_or(0);
            }
            out.push(base_word(FE::from(u64::from(u32::from_le_bytes(q)))));
        }
        out
    }

    fn digest_bytes(words: &[LfmWord]) -> [u8; 32] {
        let mut out = [0u8; 32];
        for (w, word) in words.iter().enumerate() {
            for (h, lane) in word.iter().enumerate() {
                let v = u32::try_from(lane.canonical()).expect("a digest lane is a u32");
                out[4 * (4 * w + h)..4 * (4 * w + h) + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    fn publics(program: &LfmProgram, words: Vec<LfmWord>) -> Result<Vec<LfmWord>, String> {
        execute(program, &[words])
            .map(|e| e.public_words.iter().map(|(_, w)| *w).collect())
            .map_err(|e| format!("{e:?}"))
    }

    // ---------------- the primitive: Blake3Std(bytes[..L]) ----------------

    /// The bounded hash alone: arena `[L, halves..]`, the digest published.
    fn hash_program(reachable: &[usize], cap: usize, mutation: Mutation) -> LfmProgram {
        let mut b = builder();
        let a = b.declare_arena((1 + cap) as u32);
        let len = b.hint_felt(a, 0);
        let stream: Vec<Felt> = (0..cap).map(|i| b.hint_felt(a, 1 + i as u32)).collect();
        let (d, _) = bounded_hash_inner(&mut b, &stream, len, reachable, false, mutation);
        for &c in d.cells() {
            b.public(c);
        }
        compile(b.finish())
    }

    fn cap_for(reachable: &[usize]) -> usize {
        reachable
            .iter()
            .max()
            .unwrap()
            .div_ceil(BYTES_PER_HALF)
            .max(1)
    }

    /// ★ One program over {0, 1, 63, 64, 65, 104, 152, 1,024, 1,025} (empty, one block, exactly
    /// one block, multiple blocks, past one BLAKE3 chunk): at every length the digest is the host's
    /// `Blake3Std` of the first L bytes, the stream past L zero.
    #[test]
    fn the_bounded_hash_is_blake3_std_at_every_reachable_length() {
        let reachable = [0, 1, 63, 64, 65, 104, 152, 1024, 1025];
        let cap = cap_for(&reachable);
        let program = hash_program(&reachable, cap, Mutation::Honest);
        for &l in &reachable {
            let msg = bytes(7, l);
            let pubs = publics(&program, arena(l, &msg, cap)).expect("an honest length executes");
            assert_eq!(digest_bytes(&pubs), blake3_chain(&msg), "L = {l}");
        }
    }

    /// ★ Refusals of the primitive: a length outside the set; a nonzero byte of the final block
    /// past L, as a whole half (L = 104) and inside the straddled half (L = 65). Each is load-
    /// bearing: with the rule dropped the length executes, and the tail byte changes the digest
    /// away from the native one.
    #[test]
    fn the_bounded_hash_refuses_an_unreachable_length_and_a_live_tail_byte() {
        let reachable = [64, 65, 104, 152];
        let cap = cap_for(&reachable);
        let honest = hash_program(&reachable, cap, Mutation::Honest);
        let msg = bytes(3, 152);
        // A length outside the set.
        assert!(publics(&honest, arena(100, &msg[..100], cap)).is_err());
        let no_sum = hash_program(&reachable, cap, Mutation::NoLengthSum);
        assert!(
            publics(&no_sum, arena(100, &msg[..100], cap)).is_ok(),
            "without Σ s = 1 an unreachable length executes"
        );
        let no_tail = hash_program(&reachable, cap, Mutation::NoZeroTail);
        for (l, at) in [(104, 104), (104, 127), (65, 65), (65, 67)] {
            let mut forged = msg[..l].to_vec();
            forged.resize(at + 1, 0);
            forged[at] = 0x5A;
            assert!(
                publics(&honest, arena(l, &forged, cap)).is_err(),
                "L = {l}: a live byte at {at} is refused"
            );
            let pubs = publics(&no_tail, arena(l, &forged, cap)).expect("no zero rule");
            assert_ne!(
                digest_bytes(&pubs),
                blake3_chain(&msg[..l]),
                "L = {l}: without the rule the byte at {at} moves the digest"
            );
        }
        // A byte in a block past the final one feeds only dead compressions: the digest is the
        // native one (documented: such cells are not read by the digest).
        let mut late = msg[..65].to_vec();
        late.resize(140, 0);
        late[139] = 0x77;
        let pubs = publics(&honest, arena(65, &late, cap)).expect("a byte past the final block");
        assert_eq!(digest_bytes(&pubs), blake3_chain(&msg[..65]));
    }

    /// ★ The final compression's constants are load-bearing for native equality: the one-block
    /// final without `CHUNK_START`, or every final at `block_len` 64, gives another digest at the
    /// lengths they touch (and the native one elsewhere).
    #[test]
    fn a_changed_final_flag_or_length_leaves_the_native_digest() {
        let reachable = [0, 1, 63, 64, 65, 104];
        let cap = cap_for(&reachable);
        for (mutation, touched) in [
            (Mutation::SingleFinalWithoutStart, &[0usize, 1, 63, 64][..]),
            (Mutation::FinalLenFull, &[0, 1, 63, 65, 104][..]),
        ] {
            let program = hash_program(&reachable, cap, mutation);
            for &l in &reachable {
                let msg = bytes(11, l);
                let pubs = publics(&program, arena(l, &msg, cap)).expect("executes");
                let native = digest_bytes(&pubs) == blake3_chain(&msg);
                assert_eq!(
                    native,
                    !touched.contains(&l),
                    "{mutation:?} at L = {l}: native {native}"
                );
            }
        }
    }

    // ---------------- lever B: two lengths by a bound bit ----------------

    /// The two-case hash alone: arena `[long, halves..]`, plain then reversed digest published.
    fn two_case_program(
        short: usize,
        long: usize,
        cap: usize,
        mutation: TwoCaseMutation,
    ) -> LfmProgram {
        let mut b = builder();
        let a = b.declare_arena((1 + cap) as u32);
        let bit = b.hint_felt(a, 0);
        let stream: Vec<Felt> = (0..cap).map(|i| b.hint_felt(a, 1 + i as u32)).collect();
        let (d, rev) = two_case_hash_inner(&mut b, &stream, bit, short, long, true, mutation);
        for &c in d.cells() {
            b.public(c);
        }
        for c in rev.expect("requested") {
            b.public(c);
        }
        compile(b.finish())
    }

    /// `(plain, reversed)` digests of a two-case program run.
    fn two_case_run(
        program: &LfmProgram,
        bit: bool,
        data: &[u8],
        cap: usize,
    ) -> Result<([u8; 32], [u8; 32]), String> {
        let pubs = publics(program, arena(usize::from(bit), data, cap))?;
        Ok((digest_bytes(&pubs[..2]), digest_bytes(&pubs[2..4])))
    }

    fn reversed(mut d: [u8; 32]) -> [u8; 32] {
        d.reverse();
        d
    }

    /// ★ Lever B primitive: over (104, 152) (a ladder round: 32-byte state + 3 or 5 values), a
    /// pair inside one block (40, 64), a pair ending on a block edge (64, 68), a pair three blocks
    /// apart (4, 200) and a pair across the 1,024-byte chunk boundary (1024, 1072), at both bits
    /// the plain and reversed digests are the host's `Blake3Std` of the first L bytes. With the
    /// bit at short, bytes past the short length (junk) are not read (both digests); at long, each
    /// 24-byte value past the short length perturbed alone moves both digests to the perturbed
    /// message's. Each mutant executes and leaves the native digest where it applies.
    #[test]
    fn the_two_case_hash_is_blake3_std_at_both_lengths() {
        for (short, long) in [(104, 152), (40, 64), (64, 68), (4, 200), (1024, 1072)] {
            let cap = long / BYTES_PER_HALF;
            let program = two_case_program(short, long, cap, TwoCaseMutation::Honest);
            let msg = bytes(5, long);
            for (bit, l) in [(false, short), (true, long)] {
                let (d, r) = two_case_run(&program, bit, &msg[..l], cap).expect("honest");
                let native = blake3_chain(&msg[..l]);
                assert_eq!(d, native, "({short}, {long}) at L = {l}: plain");
                assert_eq!(
                    r,
                    reversed(native),
                    "({short}, {long}) at L = {l}: reversed"
                );
            }
            let (d, r) = two_case_run(&program, false, &msg, cap).expect("junk past short");
            let native = blake3_chain(&msg[..short]);
            assert_eq!(d, native, "({short}, {long}): junk unread (plain)");
            assert_eq!(
                r,
                reversed(native),
                "({short}, {long}): junk unread (reversed)"
            );
            for at in (short..long).step_by(24) {
                let mut m2 = msg.clone();
                m2[at] ^= 0x40;
                let (d, r) = two_case_run(&program, true, &m2, cap).expect("long");
                let native = blake3_chain(&m2);
                assert_eq!(d, native, "({short}, {long}) byte {at}: plain");
                assert_eq!(r, reversed(native), "({short}, {long}) byte {at}: reversed");
                assert_ne!(d, blake3_chain(&msg), "({short}, {long}) byte {at}: read");
            }
            for (mutation, bit, data) in [
                (TwoCaseMutation::ShortLenFull, false, &msg[..short]),
                (TwoCaseMutation::ShortReadsTail, false, &msg[..]),
                (TwoCaseMutation::LongSkipsChain, true, &msg[..]),
                (TwoCaseMutation::RevFromShort, true, &msg[..]),
                (TwoCaseMutation::HashUsesWrongDegree, false, &msg[..short]),
                (TwoCaseMutation::HashUsesWrongDegree, true, &msg[..]),
                (TwoCaseMutation::WrongLongFinalLen, true, &msg[..]),
                (TwoCaseMutation::WrongFinalFlags, false, &msg[..short]),
                (TwoCaseMutation::WrongFinalFlags, true, &msg[..]),
                (TwoCaseMutation::RestartAtChunkBoundary, true, &msg[..]),
            ] {
                let skip = match mutation {
                    // no long chain block to skip
                    TwoCaseMutation::LongSkipsChain => {
                        chain::num_blocks(short) == chain::num_blocks(long)
                    }
                    // the short final is a full block: no padding to change
                    TwoCaseMutation::ShortLenFull | TwoCaseMutation::ShortReadsTail => {
                        short % BLOCK_LEN == 0
                    }
                    TwoCaseMutation::WrongLongFinalLen => long % BLOCK_LEN == 0,
                    // no block at or past 1,024 bytes
                    TwoCaseMutation::RestartAtChunkBoundary => long <= 1024,
                    _ => false,
                };
                if skip {
                    continue;
                }
                let m = two_case_program(short, long, cap, mutation);
                let l = if bit { long } else { short };
                let native = blake3_chain(&msg[..l]);
                let (d, r) = two_case_run(&m, bit, data, cap).expect("mutant executes");
                assert!(
                    d != native || r != reversed(native),
                    "({short}, {long}) {mutation:?} leaves the native digest"
                );
            }
        }
    }

    // ---------------- the replay: TranscriptReplay with a bounded tail ----------------

    /// How the replay enters the bounded segment.
    #[derive(Clone, Copy, Debug)]
    enum Entry {
        /// The post-squeeze state over a hinted 32-byte prefix (a counted routine's carry); the
        /// host is `new(prefix)`.
        Squeezed,
        /// A fresh transcript with the seed `b"r2-sponge-seed!!"`, one ext draw, then four constant
        /// bytes: the tail follows a fixed absorb inside the segment.
        PostAbsorb,
        /// A fresh empty transcript: the tail is the whole segment, empty at L = 0.
        Fresh,
    }

    const SEED: &[u8; 16] = b"r2-sponge-seed!!";

    /// Arena: `[L, tail halves (cap), prefix halves (8)]`. Publics: the state read straight after
    /// the tail, the first draw, the next draw, the final state.
    fn replay_program(entry: Entry, reachable: &[usize], cap: usize) -> LfmProgram {
        let mut b = builder();
        let a = b.declare_arena((1 + cap + 8) as u32);
        let len = b.hint_felt(a, 0);
        let tail: Vec<Felt> = (0..cap).map(|i| b.hint_felt(a, 1 + i as u32)).collect();
        let mut t = match entry {
            Entry::Squeezed => {
                let prefix = (0..8)
                    .map(|i| b.hint_felt(a, (1 + cap + i) as u32))
                    .collect();
                TranscriptReplay::from_squeezed_halves(prefix)
            }
            Entry::PostAbsorb => {
                let mut t = TranscriptReplay::new(SEED);
                let c0 = t.sample_ext(&mut b);
                b.public(c0.as_cell());
                t.append_const_bytes(b"post");
                t
            }
            Entry::Fresh => TranscriptReplay::new(&[]),
        };
        t.append_bounded_halves(&tail, len, reachable);
        let s0 = t.state(&mut b);
        for &c in s0.cells() {
            b.public(c);
        }
        let c1 = t.sample_ext(&mut b);
        b.public(c1.as_cell());
        let c2 = t.sample_ext(&mut b);
        b.public(c2.as_cell());
        let s1 = t.state(&mut b);
        for &c in s1.cells() {
            b.public(c);
        }
        compile(b.finish())
    }

    /// What the replay publishes, from the host.
    #[derive(Debug, PartialEq, Eq)]
    struct Seen {
        c0: Option<FEE>,
        s0: [u8; 32],
        c1: FEE,
        c2: FEE,
        s1: [u8; 32],
    }

    fn host(entry: Entry, prefix: &[u8; 32], data: &[u8]) -> Seen {
        let (mut h, c0) = match entry {
            Entry::Squeezed => (Host::new(prefix), None),
            Entry::PostAbsorb => {
                let mut h = Host::new(SEED);
                let c0 = h.sample_field_element();
                h.append_bytes(b"post");
                (h, Some(c0))
            }
            Entry::Fresh => (Host::new(&[]), None),
        };
        h.append_bytes(data);
        let s0 = h.state();
        let c1 = h.sample_field_element();
        let c2 = h.sample_field_element();
        Seen {
            c0,
            s0,
            c1,
            c2,
            s1: h.state(),
        }
    }

    fn replay(
        program: &LfmProgram,
        entry: Entry,
        prefix: &[u8; 32],
        len: usize,
        data: &[u8],
        cap: usize,
    ) -> Result<Seen, String> {
        let mut words = arena(len, data, cap);
        words.extend(arena(0, prefix, 8).into_iter().skip(1));
        let pubs = publics(program, words)?;
        let ext = |w: &LfmWord| word_as_ext(w).expect("an ext word");
        let (c0, rest) = match entry {
            Entry::PostAbsorb => (Some(ext(&pubs[0])), &pubs[1..]),
            _ => (None, &pubs[..]),
        };
        assert_eq!(rest.len(), 6, "s0 (2), c1, c2, s1 (2)");
        Ok(Seen {
            c0,
            s0: digest_bytes(&rest[0..2]),
            c1: ext(&rest[2]),
            c2: ext(&rest[3]),
            s1: digest_bytes(&rest[4..6]),
        })
    }

    /// The post-squeeze gate's data lengths: totals 32 (empty tail), 64, 65, 104 and 152 (a three-
    /// and a five-value round), 1,024, 1,025, and the half segments 32 + 96·H for H = 1..4.
    const SQUEEZED_TAILS: [usize; 11] = [0, 32, 33, 72, 120, 992, 993, 96, 192, 288, 384];

    /// ★ The gate: at every reachable length, from three entries, the bounded replay publishes the
    /// host's state read straight after the tail, its first draw (an immediate draw), its next
    /// undrawn draw and its final state.
    #[test]
    fn the_bounded_replay_equals_the_native_transcript() {
        let prefix: [u8; 32] = core::array::from_fn(|i| (i as u8).wrapping_mul(29) ^ 0xA5);
        for (entry, tails) in [
            (Entry::Squeezed, &SQUEEZED_TAILS[..]),
            (Entry::PostAbsorb, &[0usize, 24, 28, 60, 61, 124, 1000][..]),
            (Entry::Fresh, &[0usize, 1, 63, 64, 65, 128][..]),
        ] {
            let cap = cap_for(tails);
            let program = replay_program(entry, tails, cap);
            for &d in tails {
                let data = bytes(d as u8, d);
                let seen = replay(&program, entry, &prefix, d, &data, cap).expect("an honest tail");
                assert_eq!(
                    seen,
                    host(entry, &prefix, &data),
                    "{entry:?}, tail {d} bytes"
                );
            }
        }
    }

    /// ★ What the replay's caller must bind: a hinted length that is another reachable one (the
    /// stream zero past the true length) executes and moves every draw; a changed prefix byte moves
    /// every draw. Both are refused by the caller's comparison (the descriptor, the carried state),
    /// not by this circuit, which is why the length cell must come from bound cells.
    #[test]
    fn a_changed_length_or_prefix_moves_the_draws() {
        let prefix: [u8; 32] = core::array::from_fn(|i| i as u8 ^ 0x3C);
        let cap = cap_for(&SQUEEZED_TAILS);
        let program = replay_program(Entry::Squeezed, &SQUEEZED_TAILS, cap);
        let data = bytes(5, 72);
        let native = host(Entry::Squeezed, &prefix, &data);
        let longer = replay(&program, Entry::Squeezed, &prefix, 120, &data, cap)
            .expect("a reachable length with a zero tail executes");
        assert_ne!(longer.c1, native.c1);
        assert_ne!(longer.s0, native.s0);
        let mut moved = prefix;
        moved[17] ^= 1;
        let other = replay(&program, Entry::Squeezed, &moved, 72, &data, cap).expect("executes");
        assert_ne!(other.c1, native.c1);
        // A live byte past the length and an unreachable length are refused by execution.
        let mut live = data.clone();
        live.push(9);
        assert!(replay(&program, Entry::Squeezed, &prefix, 72, &live, cap).is_err());
        assert!(replay(&program, Entry::Squeezed, &prefix, 73, &live, cap).is_err());
    }

    // ---------------- the price ----------------

    /// (compressions, base ALU rows, selects, bit decompositions) of a program.
    type Census = (usize, usize, usize, usize);

    /// A program's [`Census`].
    fn census(program: &LfmProgram) -> Census {
        let mut out = (0, 0, 0, 0);
        for i in &program.instrs {
            match i {
                Instr::B3l(_) => out.0 += 1,
                Instr::BaseAlu { .. } => out.1 += 1,
                Instr::Select { .. } | Instr::Mux { .. } => out.2 += 1,
                Instr::BitDec { .. } => out.3 += 1,
                _ => {}
            }
        }
        out
    }

    /// Compressions of a post-squeeze bounded segment and `draws` ext draws after it.
    fn segment_compressions(tails: &[usize], draws: usize) -> usize {
        segment_program(tails, draws).0
    }

    /// The bounded segment's census, and the sparse (constant-length) replay's at its longest tail.
    fn segment_program(tails: &[usize], draws: usize) -> (usize, Census, Census) {
        let bounded = segment_build(tails, draws, true);
        let sparse = segment_build(&[*tails.iter().max().unwrap()], draws, false);
        let (cb, cs) = (census(&bounded), census(&sparse));
        (cb.0, cb, cs)
    }

    fn segment_build(tails: &[usize], draws: usize, bounded: bool) -> LfmProgram {
        let mut b = builder();
        let cap = cap_for(tails);
        let a = b.declare_arena((1 + cap + 8) as u32);
        let len = b.hint_felt(a, 0);
        let tail: Vec<Felt> = (0..cap).map(|i| b.hint_felt(a, 1 + i as u32)).collect();
        let prefix = (0..8)
            .map(|i| b.hint_felt(a, (1 + cap + i) as u32))
            .collect();
        let mut t = TranscriptReplay::from_squeezed_halves(prefix);
        if bounded {
            t.append_bounded_halves(&tail, len, tails);
        } else {
            let _ = len;
            t.append_halves(&tail);
        }
        for _ in 0..draws {
            let c = t.sample_ext(&mut b);
            b.public(c.as_cell());
        }
        compile(b.finish())
    }

    /// ★ The price against Astra's model (D-ROUTE2-T2-astra, "Price signal"): a round costs 3
    /// (104 bytes) or 4 (152) compressions at a fixed degree and 5 in a mixed-degree slot, one
    /// draw included; a half segment `32 + 96·H`, H ≤ Hmax, costs `ceil((32 + 96·Hmax)/64) − 1 +
    /// #final cases + 2` with the refills of two line draws.
    #[test]
    fn the_bounded_segment_costs_what_the_model_says() {
        assert_eq!(segment_compressions(&[72], 1), 3, "fixed 104");
        assert_eq!(segment_compressions(&[120], 1), 4, "fixed 152");
        assert_eq!(segment_compressions(&[72, 120], 1), 5, "mixed 104 / 152");
        let (_, cb, cs) = segment_program(&[72, 120], 1);
        eprintln!("round 104 / 152: bounded {cb:?}, sparse at 152 {cs:?}");
        for hmax in [1usize, 2, 4, 8, 16, 32] {
            let tails: Vec<usize> = (0..=hmax).map(|h| 96 * h).collect();
            let finals = {
                let mut f: Vec<(u32, u32)> = tails
                    .iter()
                    .map(|&d| {
                        let c = Case::of(32 + d);
                        (c.final_len, c.final_flags)
                    })
                    .collect();
                f.sort_unstable();
                f.dedup();
                f.len()
            };
            let model = (32 + 96 * hmax).div_ceil(64) - 1 + finals + 2;
            let (got, cb, cs) = segment_program(&tails, 2);
            eprintln!(
                "half segment Hmax {hmax}: {got} compressions (model {model}, {finals} finals); \
                 bounded (b3l, balu, select, bitdec) {cb:?}, sparse at Hmax {cs:?}"
            );
            assert_eq!(got, model, "Hmax {hmax}");
        }
    }

    // ---------------- B2b: a ladder slot's segments ----------------

    use crate::lfm::builder::Ext;
    use crate::lfm::whir_transcript::WhirTranscript;
    use crate::lfm::word::ext_word;

    /// A slot's shape: its rounds, the most halves it may send.
    const SLOT_ROUNDS: usize = 4;
    const SLOT_HMAX: usize = 4;

    /// One bounded ladder slot's transcript (D-ROUTE2-T2-astra, the sites a bounded step replays):
    /// from a post-squeeze carry, `μ`, `SLOT_ROUNDS` rounds of `d ∈ {3, 5}` values each (104 / 152
    /// bytes) with a draw after each, then `H ≤ SLOT_HMAX` half tuples (`32 + 96·H` bytes) and the
    /// two line draws `c₁, c₂`, then the state. `d` and `H` are hinted cells (bound by B3's
    /// relations in the tuple program). Arena: `[prefix (8), d, H, rounds (4 × 5), halves (4·Hmax)]`.
    fn slot_program() -> LfmProgram {
        let mut b = builder();
        let rounds_at = 10;
        let halves_at = rounds_at + 5 * SLOT_ROUNDS;
        let a = b.declare_arena((halves_at + 4 * SLOT_HMAX) as u32);
        let prefix = (0..8).map(|i| b.hint_felt(a, i)).collect();
        let d = b.hint_felt(a, 8);
        let h = b.hint_felt(a, 9);
        let ext = |b: &mut LfmBuilder, i: usize| -> Ext { b.hint_word(a, i as u32).as_ext() };
        let rounds: Vec<Vec<Ext>> = (0..SLOT_ROUNDS)
            .map(|r| (0..5).map(|j| ext(&mut b, rounds_at + 5 * r + j)).collect())
            .collect();
        let halves: Vec<Ext> = (0..4 * SLOT_HMAX)
            .map(|j| ext(&mut b, halves_at + j))
            .collect();
        let mut t = WhirTranscript::from_squeezed_halves(prefix);
        let mu = t.sample_ext(&mut b);
        b.public(mu.as_cell());
        for evals in &rounds {
            t.absorb_exts_bounded(&mut b, evals, d, &[3, 5]);
            let r = t.sample_ext(&mut b);
            b.public(r.as_cell());
        }
        let four = b.felt_const(FE::from(4u64));
        let count = b.mul(h, four);
        let reachable: Vec<usize> = (1..=SLOT_HMAX).map(|k| 4 * k).collect();
        t.absorb_exts_bounded(&mut b, &halves, count, &reachable);
        for _ in 0..2 {
            let c = t.sample_ext(&mut b);
            b.public(c.as_cell());
        }
        let s = t.state_digest(&mut b);
        for &c in s.cells() {
            b.public(c);
        }
        compile(b.finish())
    }

    fn fee(seed: u64) -> FEE {
        FEE::new([
            FE::from(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 1),
            FE::from(seed ^ 0x0123_4567_89AB_CDEF),
            FE::from(seed.wrapping_add(77)),
        ])
    }

    struct Slot {
        prefix: [u8; 32],
        d: usize,
        h: usize,
        rounds: Vec<Vec<FEE>>,
        halves: Vec<FEE>,
    }

    impl Slot {
        /// Live values from a seed, dead ones zero.
        fn new(d: usize, h: usize) -> Self {
            let s = (d * 100 + h) as u64;
            Slot {
                prefix: core::array::from_fn(|i| (i as u8) ^ (s as u8).wrapping_mul(13)),
                d,
                h,
                rounds: (0..SLOT_ROUNDS)
                    .map(|r| {
                        (0..5)
                            .map(|j| {
                                if j < d {
                                    fee(s * 1000 + (r * 5 + j) as u64 + 1)
                                } else {
                                    FEE::zero()
                                }
                            })
                            .collect()
                    })
                    .collect(),
                halves: (0..4 * SLOT_HMAX)
                    .map(|j| {
                        if j < 4 * h {
                            fee(s * 7919 + j as u64 + 3)
                        } else {
                            FEE::zero()
                        }
                    })
                    .collect(),
            }
        }

        fn arena(&self, d: usize, h: usize) -> Vec<LfmWord> {
            let mut w: Vec<LfmWord> = arena(0, &self.prefix, 8).into_iter().skip(1).collect();
            w.push(base_word(FE::from(d as u64)));
            w.push(base_word(FE::from(h as u64)));
            for r in &self.rounds {
                w.extend(r.iter().map(ext_word));
            }
            w.extend(self.halves.iter().map(ext_word));
            w
        }

        /// The host's slot: what the native transcript draws.
        fn host(&self) -> Vec<FEE> {
            let mut t = Host::new(&self.prefix);
            let mut out = vec![t.sample_field_element()];
            for r in &self.rounds {
                for v in &r[..self.d] {
                    t.append_field_element(v);
                }
                out.push(t.sample_field_element());
            }
            for v in &self.halves[..4 * self.h] {
                t.append_field_element(v);
            }
            out.push(t.sample_field_element());
            out.push(t.sample_field_element());
            out
        }

        fn host_state(&self) -> [u8; 32] {
            let mut t = Host::new(&self.prefix);
            t.sample_field_element();
            for r in &self.rounds {
                for v in &r[..self.d] {
                    t.append_field_element(v);
                }
                t.sample_field_element();
            }
            for v in &self.halves[..4 * self.h] {
                t.append_field_element(v);
            }
            t.sample_field_element();
            t.sample_field_element();
            t.state()
        }
    }

    /// The draws and the state a slot program publishes.
    fn run_slot(program: &LfmProgram, words: Vec<LfmWord>) -> Result<(Vec<FEE>, [u8; 32]), String> {
        let pubs = publics(program, words)?;
        let n = pubs.len() - 2;
        let draws = pubs[..n]
            .iter()
            .map(|w| word_as_ext(w).expect("an ext"))
            .collect();
        Ok((draws, digest_bytes(&pubs[n..])))
    }

    /// ★ B2b gate: one slot program, every (degree, halves) pair of the slot's profile — mixed
    /// 104 / 152-byte rounds, half segments of both parities (H = 1..4) — publishes the native
    /// `μ`, every round draw, `c₁`, `c₂` and the state.
    #[test]
    fn a_bounded_ladder_slot_replays_the_native_transcript() {
        let program = slot_program();
        for d in [3, 5] {
            for h in 1..=SLOT_HMAX {
                let slot = Slot::new(d, h);
                let (draws, state) =
                    run_slot(&program, slot.arena(d, h)).expect("an honest slot executes");
                assert_eq!(draws, slot.host(), "d {d}, H {h}");
                assert_eq!(state, slot.host_state(), "d {d}, H {h}: state");
            }
        }
    }

    /// ★ B2b refusals and what the consumer must bound:
    /// - a nonzero dead value inside the final block (the fourth value of a degree-3 round; a half
    ///   past H in the half segment's final block) is refused by execution;
    /// - a stated degree or H that is another reachable one executes and moves the draws (the caller
    ///   binds them: B3's relations);
    /// - the fifth value of a degree-3 round lies in a block past the final one: the transcript does
    ///   not read it (the draws stay native), so the round's consumer must not read it either.
    #[test]
    fn a_bounded_slot_refuses_a_live_dead_value_and_moves_on_a_changed_count() {
        let program = slot_program();
        let honest = Slot::new(3, 3);
        let native = honest.host();
        let mut forged = Slot::new(3, 3);
        forged.rounds[1][3] = fee(5);
        assert!(
            run_slot(&program, forged.arena(3, 3)).is_err(),
            "value 4 of a degree-3 round"
        );
        // H = 2: 224 bytes, final block 192..256 with 32 live bytes; the dead half tuple's first
        // value (bytes 224..248) is inside it.
        let mut forged = Slot::new(3, 2);
        forged.halves[4 * 2] = fee(9);
        assert!(
            run_slot(&program, forged.arena(3, 2)).is_err(),
            "a dead half value inside the final block"
        );
        // A changed count with a zero tail executes and moves the draws.
        let (draws, _) = run_slot(&program, honest.arena(5, 3)).expect("degree 5 over zeros");
        assert_ne!(draws[1], native[1], "the first round draw moves");
        let (draws, _) = run_slot(&program, honest.arena(3, 4)).expect("H 4 over zeros");
        assert_ne!(draws[SLOT_ROUNDS + 1], native[SLOT_ROUNDS + 1], "c₁ moves");
        // The fifth value of a degree-3 round is not read by the transcript.
        let mut late = Slot::new(3, 3);
        late.rounds[2][4] = fee(11);
        let (draws, _) = run_slot(&program, late.arena(3, 3)).expect("executes");
        assert_eq!(
            draws, native,
            "a value in a block past the final one is not absorbed"
        );
    }

    /// The slot's price: compressions of one bounded slot (4 rounds mixed, H ≤ 4) against the
    /// sparse slot at its largest case.
    #[test]
    fn a_bounded_slot_costs_its_reachable_cases() {
        let bounded = census(&slot_program());
        eprintln!(
            "bounded slot (4 rounds d in 3/5, H <= 4): (b3l, balu, select, bitdec) {bounded:?}"
        );
        // μ from the carried 32 bytes: its squeeze and one refill (2). A mixed round: two full
        // blocks, two finals, one refill (5). The half segment: ceil((32 + 96·Hmax)/64) − 1 full
        // blocks, its finals, the refills of c₁ and c₂ (2). The state read: one block (1).
        let finals = {
            let mut f: Vec<(u32, u32)> = (1..=SLOT_HMAX)
                .map(|h| {
                    let c = Case::of(32 + 96 * h);
                    (c.final_len, c.final_flags)
                })
                .collect();
            f.sort_unstable();
            f.dedup();
            f.len()
        };
        let model = 2 + SLOT_ROUNDS * 5 + (32 + 96 * SLOT_HMAX).div_ceil(64) - 1 + finals + 2 + 1;
        assert_eq!(bounded.0, model, "compressions");
    }

    // ---------------- B2c: conditional pieces at a runtime cursor ----------------

    /// A post-squeeze or fresh segment of conditional ext pieces (sizes in values), with one fixed
    /// value after piece 1, then `c₁, c₂` and the state. Arena: `[prefix (8), presence (n),
    /// values...]`.
    fn pieces_program(fresh: bool, sizes: &[usize], mutation: CursorMutation) -> LfmProgram {
        let mut b = builder();
        let total: usize = sizes.iter().sum::<usize>() + 1;
        let a = b.declare_arena((8 + sizes.len() + total) as u32);
        let prefix: Vec<Felt> = (0..8).map(|i| b.hint_felt(a, i)).collect();
        let presence: Vec<Felt> = (0..sizes.len())
            .map(|i| b.hint_felt(a, (8 + i) as u32))
            .collect();
        let mut at = 8 + sizes.len();
        let mut values: Vec<Vec<Ext>> = Vec::new();
        for &n in sizes {
            values.push(
                (0..n)
                    .map(|j| b.hint_word(a, (at + j) as u32).as_ext())
                    .collect(),
            );
            at += n;
        }
        let fixed = b.hint_word(a, at as u32).as_ext();
        let halves_of = |b: &mut LfmBuilder, vs: &[Ext]| -> Vec<Felt> {
            let mut out = Vec::new();
            for v in vs {
                let lanes = b.unpack(v.as_cell());
                for c in &lanes[..3] {
                    out.extend(crate::lfm::transcript_replay::felt_be_halves(b, *c));
                }
            }
            out
        };
        let mut t = if fresh {
            TranscriptReplay::new(&[])
        } else {
            TranscriptReplay::from_squeezed_halves(prefix)
        };
        let _ = mutation;
        for (i, vs) in values.iter().enumerate() {
            let h = halves_of(&mut b, vs);
            t.append_halves_if(presence[i], &h);
            if i == 1 {
                let h = halves_of(&mut b, &[fixed]);
                t.append_halves(&h);
            }
        }
        if mutation != CursorMutation::Honest {
            // The mutant hashes the same pieces through a mutated sponge, published alone.
            let mut sp = CursorSponge::with_mutation(&mut b, mutation);
            if !fresh {
                let pre: Vec<Felt> = (0..8).map(|i| b.hint_felt(a, i)).collect();
                sp.absorb(&mut b, &pre, Flag::Const(true));
            }
            for (i, vs) in values.iter().enumerate() {
                let h = halves_of(&mut b, vs);
                sp.absorb(&mut b, &h, Flag::Cell(presence[i]));
                if i == 1 {
                    let h = halves_of(&mut b, &[fixed]);
                    sp.absorb(&mut b, &h, Flag::Const(true));
                }
            }
            let (d, _) = sp.finish(&mut b, false);
            for &c in d.cells() {
                b.public(c);
            }
            return compile(b.finish());
        }
        let s0 = t.state(&mut b);
        for &c in s0.cells() {
            b.public(c);
        }
        for _ in 0..2 {
            let c = t.sample_ext(&mut b);
            b.public(c.as_cell());
        }
        let s1 = t.state(&mut b);
        for &c in s1.cells() {
            b.public(c);
        }
        compile(b.finish())
    }

    struct Pieces {
        prefix: [u8; 32],
        present: Vec<bool>,
        values: Vec<Vec<FEE>>,
        fixed: FEE,
    }

    impl Pieces {
        fn new(sizes: &[usize], mask: u64) -> Self {
            let mut seed = 1000 + mask;
            Pieces {
                prefix: core::array::from_fn(|i| (i as u8).wrapping_mul(53) ^ 0x5C),
                present: (0..sizes.len()).map(|i| mask >> i & 1 == 1).collect(),
                values: sizes
                    .iter()
                    .map(|&n| {
                        (0..n)
                            .map(|_| {
                                seed += 1;
                                fee(seed)
                            })
                            .collect()
                    })
                    .collect(),
                fixed: fee(424_242),
            }
        }

        fn arena(&self, presence: &[u64]) -> Vec<LfmWord> {
            let mut w: Vec<LfmWord> = arena(0, &self.prefix, 8).into_iter().skip(1).collect();
            w.extend(presence.iter().map(|&p| base_word(FE::from(p))));
            for vs in &self.values {
                w.extend(vs.iter().map(ext_word));
            }
            w.push(ext_word(&self.fixed));
            w
        }

        fn honest_arena(&self) -> Vec<LfmWord> {
            let p: Vec<u64> = self.present.iter().map(|&x| u64::from(x)).collect();
            self.arena(&p)
        }

        /// The host: (state after the pieces, c₁, c₂, state), and the segment's bytes.
        fn host(&self, fresh: bool) -> (Seen2, Vec<u8>) {
            let mut t = if fresh {
                Host::new(&[])
            } else {
                Host::new(&self.prefix)
            };
            let mut bytes = if fresh { vec![] } else { self.prefix.to_vec() };
            let be = |v: &FEE| -> Vec<u8> {
                v.value()
                    .iter()
                    .flat_map(|c| c.canonical().to_be_bytes())
                    .collect()
            };
            for (i, vs) in self.values.iter().enumerate() {
                if self.present[i] {
                    for v in vs {
                        t.append_field_element(v);
                        bytes.extend(be(v));
                    }
                }
                if i == 1 {
                    t.append_field_element(&self.fixed);
                    bytes.extend(be(&self.fixed));
                }
            }
            let s0 = t.state();
            let c1 = t.sample_field_element();
            let c2 = t.sample_field_element();
            (
                Seen2 {
                    s0,
                    c1,
                    c2,
                    s1: t.state(),
                },
                bytes,
            )
        }
    }

    #[derive(Debug, PartialEq, Eq)]
    struct Seen2 {
        s0: [u8; 32],
        c1: FEE,
        c2: FEE,
        s1: [u8; 32],
    }

    fn run_pieces(program: &LfmProgram, words: Vec<LfmWord>) -> Result<Seen2, String> {
        let p = publics(program, words)?;
        assert_eq!(p.len(), 6);
        Ok(Seen2 {
            s0: digest_bytes(&p[0..2]),
            c1: word_as_ext(&p[2]).expect("ext"),
            c2: word_as_ext(&p[3]).expect("ext"),
            s1: digest_bytes(&p[4..6]),
        })
    }

    /// Piece sizes (values) for the B2c gates: from the post-squeeze 8 halves, cursors reach every
    /// even position and land exactly on block ends.
    const SIZES: [usize; 6] = [2, 5, 1, 3, 7, 2];

    /// ★ B2c gate: one program, all 64 presence patterns of six conditional pieces (plus a fixed
    /// value after piece 1), from a post-squeeze entry and from a fresh empty one: the state read
    /// straight after the pieces, `c₁`, `c₂` and the final state equal the native transcript's.
    #[test]
    fn conditional_pieces_replay_the_native_transcript() {
        for fresh in [false, true] {
            let program = pieces_program(fresh, &SIZES, CursorMutation::Honest);
            for mask in 0..64u64 {
                let pieces = Pieces::new(&SIZES, mask);
                let seen = run_pieces(&program, pieces.honest_arena()).expect("honest");
                assert_eq!(seen, pieces.host(fresh).0, "fresh {fresh}, mask {mask:06b}");
            }
        }
    }

    /// ★ B2c, uncertain start: from a fresh entry, pieces that each fill a block decide whether a
    /// later block is the message's first. All 2^3 patterns over [1, 3, 11] values (6, 18, 66
    /// halves) and the empty message equal `Blake3Std` of the present bytes; the mutant that
    /// skips the `CHUNK_START` variant of an uncertain first block does not, on exactly the
    /// patterns where the first block's owner is absent.
    #[test]
    fn an_uncertain_first_block_takes_its_start_flag_from_the_state() {
        let sizes = [1, 3, 11];
        let honest = pieces_program(true, &sizes, CursorMutation::AssumeStarted);
        // `honest` here is the mutant program; the reference is Blake3Std of the bytes.
        let mut diverged = Vec::new();
        for mask in 0..8u64 {
            let pieces = Pieces::new(&sizes, mask);
            let (_, bytes) = pieces.host(true);
            let p = publics(&honest, pieces.honest_arena()).expect("executes");
            if digest_bytes(&p) != blake3_chain(&bytes) {
                diverged.push(mask);
            }
        }
        // Block 0 is compressed by piece 1 (with the fixed value: 6 + 18 + 6 = 30 > 16) when it is
        // present, else by piece 2 (6 + 6 + 66) — the uncertain case — whenever piece 2 is present.
        // Piece 0 alone (6 + 6 halves) never fills a block.
        assert_eq!(
            diverged,
            vec![0b100, 0b101],
            "the mutant diverges where block 0 is uncertain"
        );
        // The honest sponge (through the replay) at the same patterns.
        let program = pieces_program(true, &sizes, CursorMutation::Honest);
        for mask in 0..8u64 {
            let pieces = Pieces::new(&sizes, mask);
            let seen = run_pieces(&program, pieces.honest_arena()).expect("honest");
            assert_eq!(seen, pieces.host(true).0, "mask {mask:03b}");
        }
    }

    /// ★ B2c refusals and binding: a presence of 2 has no execution; a flipped presence executes
    /// and moves the draws (the caller binds presence to the descriptor's cell).
    #[test]
    fn a_conditional_piece_refuses_a_non_boolean_presence_and_moves_on_a_flip() {
        let program = pieces_program(false, &SIZES, CursorMutation::Honest);
        let pieces = Pieces::new(&SIZES, 0b101101);
        let native = pieces.host(false).0;
        let mut p: Vec<u64> = pieces.present.iter().map(|&x| u64::from(x)).collect();
        p[2] = 2;
        assert!(
            run_pieces(&program, pieces.arena(&p)).is_err(),
            "presence 2"
        );
        p[2] = 0;
        p[3] = 0;
        let flipped = run_pieces(&program, pieces.arena(&p)).expect("a flip executes");
        assert_ne!(flipped.c1, native.c1);
    }

    /// The price of a factor-like segment: one F group's pieces (factor counts of the finish
    /// list's kinds as values), each conditional, against the same pieces all fixed.
    #[test]
    fn conditional_pieces_cost() {
        // Factor counts a kind (the certificate's metadata, A2 pass 2): BRANCH, BSWAP64,
        // BYTEWISE, COPY_W, CPU, EQ, LT, MEMW_W, MEM_LOAD8, MEM_STORE8, SHIFT, MUL.
        let sizes = [14, 10, 26, 80, 42, 12, 17, 11, 8, 12, 29, 26];
        let census_of = |conditional: bool| {
            let mut b = builder();
            let total: usize = sizes.iter().sum();
            let a = b.declare_arena((8 + sizes.len() + total) as u32);
            let prefix: Vec<Felt> = (0..8).map(|i| b.hint_felt(a, i)).collect();
            let mut t = TranscriptReplay::from_squeezed_halves(prefix);
            let mut at = 8 + sizes.len();
            for (i, &n) in sizes.iter().enumerate() {
                let p = b.hint_felt(a, (8 + i) as u32);
                let mut h = Vec::new();
                for j in 0..n {
                    let v = b.hint_word(a, (at + j) as u32).as_ext();
                    let lanes = b.unpack(v.as_cell());
                    for c in &lanes[..3] {
                        h.extend(crate::lfm::transcript_replay::felt_be_halves(&mut b, *c));
                    }
                }
                at += n;
                if conditional {
                    t.append_halves_if(p, &h);
                } else {
                    t.append_halves(&h);
                }
            }
            let c = t.sample_ext(&mut b);
            b.public(c.as_cell());
            census(&compile(b.finish()))
        };
        let (cond, fixed) = (census_of(true), census_of(false));
        let values: usize = sizes.iter().sum();
        eprintln!(
            "conditional F-like segment ({} pieces, {values} values): (b3l, balu, select, bitdec) \
             {cond:?}; all fixed {fixed:?}",
            sizes.len()
        );
        assert!(cond.0 >= fixed.0);
    }

    // ---------------- D2 pricing: indexed CAP routing (i) against the repaired product (ii) ----------------

    /// Rows a program takes by family: (CAP nodes, CAP_READ, base ALU, ext ALU, LANES, BITDEC,
    /// compressions, selects + muxes).
    fn families(program: &LfmProgram) -> [usize; 8] {
        let mut f = [0usize; 8];
        for i in &program.instrs {
            match i {
                Instr::CapTable(t) => f[0] += t.nodes.len(),
                Instr::CapRead { .. } => f[1] += 1,
                Instr::BaseAlu { .. } => f[2] += 1,
                Instr::ExtAlu { .. } => f[3] += 1,
                Instr::Pack { .. } | Instr::Unpack { .. } => f[4] += 1,
                Instr::BitDec { .. } => f[5] += 1,
                Instr::B3l(_) => f[6] += 1,
                Instr::Select { .. } | Instr::Mux { .. } => f[7] += 1,
                _ => {}
            }
        }
        f
    }

    /// One routed group stream at caps `u` units, `positions` bin positions, `w` leaf words:
    /// (i) the unit outputs (2 words a unit) in a producer table read at each position by its
    /// descriptor id (dead positions read a checked sentinel node), and the computed leaves (`w`
    /// words a position) in a second table read back at each unit's descriptor position.
    fn indexed_program(u: usize, positions: usize, w: usize) -> LfmProgram {
        let mut b = builder();
        let a = b.declare_arena((2 * u + positions * (w + 2) + 2 * u) as u32);
        let mut at = 0u32;
        let mut hint = |b: &mut LfmBuilder| {
            at += 1;
            b.hint_word(a, at - 1)
        };
        let zero_w = b.ext_const(&FEE::zero()).as_cell();
        let mut out_nodes: Vec<Cell> = (0..2 * u).map(|_| hint(&mut b)).collect();
        out_nodes.push(zero_w); // sentinel at 2u
        let outputs = b.cap_table(&out_nodes);
        let mut leaf_nodes: Vec<Cell> = Vec::with_capacity(positions * w + 1);
        let two = b.felt_const(FE::from(2u64));
        let one = b.felt_const(FE::one());
        let sentinel_out = b.felt_const(FE::from(2 * u as u64));
        for _ in 0..positions {
            // Descriptor cells: the unit id and the live bit.
            let id = Felt(hint(&mut b).addr());
            let live = Felt(hint(&mut b).addr());
            let base = b.mul(id, two);
            let off = b.sub(base, sentinel_out);
            let idx = b.mul_add(live, off, sentinel_out);
            let p = b.cap_read_at(outputs, idx);
            let idx1 = b.add(idx, one);
            let q = b.cap_read_at(outputs, idx1);
            // The bin routine would consume p, q; its leaf (w words) is a producer of the table.
            for j in 0..w {
                let v = if j % 2 == 0 { p } else { q };
                leaf_nodes.push(v);
            }
        }
        leaf_nodes.push(zero_w); // sentinel
        let leaves = b.cap_table(&leaf_nodes);
        let ww = b.felt_const(FE::from(w as u64));
        let sentinel_leaf = b.felt_const(FE::from((positions * w) as u64));
        for _ in 0..u {
            let pos = Felt(hint(&mut b).addr());
            let present = Felt(hint(&mut b).addr());
            let base = b.mul(pos, ww);
            let off = b.sub(base, sentinel_leaf);
            let start = b.mul_add(present, off, sentinel_leaf);
            for j in 0..w {
                let jc = b.felt_const(FE::from(j as u64));
                let idx = b.add(start, jc);
                let v = b.cap_read_at(leaves, idx);
                b.public(v);
            }
        }
        compile(b.finish())
    }

    /// (ii) repaired: a fresh routing sponge over a header, the unit-order outputs, H1 and H2 at
    /// fixed width (positions × 2 + units × w words, 24 bytes each), γ and δ, then a fingerprint
    /// (Horner over `w + 4` words) per record on both sides, masks and the two products.
    fn product_program(u: usize, positions: usize, w: usize) -> LfmProgram {
        let mut b = builder();
        let words = 2 * u + 2 * positions + u * w;
        let a = b.declare_arena((words + 2 * (u + positions)) as u32);
        let mut at = 0u32;
        let mut hint = |b: &mut LfmBuilder| {
            at += 1;
            b.hint_word(a, at - 1)
        };
        let cells: Vec<Ext> = (0..words).map(|_| hint(&mut b).as_ext()).collect();
        let mut t = TranscriptReplay::new(b"LAMBDAVM_ROUTE2_BINROUTE_V1_hdr!");
        let mut halves = Vec::with_capacity(6 * words);
        for v in &cells {
            let lanes = b.unpack(v.as_cell());
            for c in &lanes[..3] {
                halves.extend(crate::lfm::transcript_replay::felt_be_halves(&mut b, *c));
            }
        }
        t.append_halves(&halves);
        let gamma = t.sample_ext(&mut b);
        let delta = t.sample_ext(&mut b);
        let one = b.ext_const(&FEE::one());
        let fp = |b: &mut LfmBuilder, rec: &[Ext]| -> Ext {
            let mut acc = rec[rec.len() - 1];
            for &x in rec.iter().rev().skip(1) {
                acc = b.emul_add(acc, delta, x);
            }
            acc
        };
        let mut sides = [one, one];
        for (side, n) in [(0usize, u), (1, positions)] {
            for r in 0..n {
                let rec: Vec<Ext> = (0..w + 4).map(|k| cells[(r * 7 + k) % words]).collect();
                let f = fp(&mut b, &rec);
                let factor = b.esub(gamma, f);
                let live = Felt(hint(&mut b).addr());
                // live ? factor : 1  =  1 + live·(factor − 1)
                let d = b.esub(factor, one);
                let m = b.emul_base(d, live);
                let masked = b.eadd(one, m);
                sides[side] = b.emul(sides[side], masked);
            }
        }
        b.assert_eq_ext(sides[0], sides[1]);
        compile(b.finish())
    }

    /// ★ D2 pricing (lead, 12-11): (i) indexed CAP routing against (ii) the repaired product, per
    /// routed group stream at the rectangular caps (F: 40 units, 7 × 22 positions; W: 20 units,
    /// 6 × 4), leaf width 30 (2K = 28 point coordinates, p, q).
    #[test]
    fn d2_routing_price() {
        // Rectangular caps, then the census's per-bin-ordinal maxima (F 15+14+20+22+18+8+3 = 100,
        // W 4+4+4+3+3+3 = 21 positions).
        for (name, u, positions) in [
            ("F rect", 40usize, 154usize),
            ("F per-bin", 40, 100),
            ("W rect", 20, 24),
            ("W per-bin", 20, 21),
        ] {
            let i = families(&indexed_program(u, positions, 30));
            let ii = families(&product_program(u, positions, 30));
            eprintln!(
                "D2 price {name} stream (U {u}, positions {positions}): (i) indexed [CAP, CAP_READ, BALU, XALU, LANES, BITDEC, B3L, SEL] {i:?}; (ii) product {ii:?}"
            );
        }
    }
}

/// The BLAKE2b-320 cursor sponge against the native resumable sponge: fresh and seeded (every
/// eight-byte residue of the statement's last block), a conditional piece present and absent, a
/// tail crossing blocks.
#[cfg(all(test, feature = "blake2b-320"))]
mod b2_tests {
    use super::*;
    use crate::lfm::compiler::compile;
    use crate::lfm::executor::execute;
    use crate::lfm::word::{LfmWord, base_word};
    use crypto::hash::blake2b::Blake2b320ChainSponge;

    fn bytes(seed: u8, len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| seed.wrapping_mul(37).wrapping_add(i as u8).wrapping_add(1) | 1)
            .collect()
    }

    fn halves_of(data: &[u8]) -> Vec<u64> {
        data.chunks(4)
            .map(|c| {
                let mut q = [0u8; 4];
                q[..c.len()].copy_from_slice(c);
                u64::from(u32::from_le_bytes(q))
            })
            .collect()
    }

    /// The program: an optional seed (50 cells), a present bit, then pieces A (fixed), B (if the
    /// bit), C (fixed); publishes `h'`'s words and the tail word.
    fn run(seed: Option<&[u8]>, a: &[u8], bb: &[u8], c: &[u8], present: bool) -> [u8; 40] {
        let mut b = LfmBuilder::new();
        let total = 50 + 1 + (a.len() + bb.len() + c.len()) / 4;
        let arena = b.declare_arena(total as u32);
        let mut at = 0u32;
        let mut hint = |b: &mut LfmBuilder| {
            at += 1;
            b.hint_felt(arena, at - 1)
        };
        let cv: [Felt; 16] = core::array::from_fn(|_| hint(&mut b));
        let counter = hint(&mut b);
        let pending: [Felt; 32] = core::array::from_fn(|_| hint(&mut b));
        let cursor = hint(&mut b);
        let p = hint(&mut b);
        let mut piece =
            |b: &mut LfmBuilder, n: usize| -> Vec<Felt> { (0..n / 4).map(|_| hint(b)).collect() };
        let pa = piece(&mut b, a.len());
        let pb = piece(&mut b, bb.len());
        let pc = piece(&mut b, c.len());
        let mut sponge = match seed {
            Some(_) => B2CursorSponge::seeded(
                &mut b,
                &B2SeedCells {
                    cv,
                    counter,
                    pending,
                    cursor,
                },
            ),
            None => B2CursorSponge::new(&mut b),
        };
        sponge.absorb(&mut b, &pa, Flag::Const(true));
        sponge.absorb(&mut b, &pb, Flag::Cell(p));
        sponge.absorb(&mut b, &pc, Flag::Const(true));
        let o = sponge.finish(&mut b, true);
        for w in o.words {
            b.public(w);
        }
        b.public(o.tail.unwrap());
        let program = compile(b.finish());
        // The arena.
        let mut words: Vec<LfmWord> = Vec::new();
        let w = |v: u64| base_word(FE::from(v));
        match seed {
            Some(s) => {
                let f = crate::lfm::route2_front::front_seed(s).expect("seed");
                words.extend(f.words().iter().map(|&x| w(u64::from(x))));
            }
            None => words.extend((0..50).map(|_| w(0))),
        }
        words.push(w(u64::from(present)));
        for d in [a, bb, c] {
            words.extend(halves_of(d).into_iter().map(w));
        }
        let e = execute(&program, &[words]).expect("executes");
        let pubs: Vec<LfmWord> = e.public_words.iter().map(|(_, w)| *w).collect();
        let mut out = [0u8; 40];
        for (k, lane) in pubs[..2].iter().flat_map(|w| w.iter()).enumerate() {
            let v = u32::try_from(lane.canonical()).unwrap();
            out[4 * k..4 * k + 4].copy_from_slice(&v.to_le_bytes());
        }
        let tail = pubs[4];
        for k in 0..2 {
            let v = u32::try_from(tail[k].canonical()).unwrap();
            out[32 + 4 * k..36 + 4 * k].copy_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn native(seed: Option<&[u8]>, a: &[u8], bb: &[u8], c: &[u8], present: bool) -> [u8; 40] {
        let mut h = Blake2b320ChainSponge::default();
        if let Some(s) = seed {
            h.absorb(s);
        }
        h.absorb(a);
        if present {
            h.absorb(bb);
        }
        h.absorb(c);
        h.state40()
    }

    #[test]
    fn the_b2_cursor_sponge_is_the_native_sponge() {
        let (a, bb, c) = (bytes(1, 200), bytes(2, 48), bytes(3, 136));
        for present in [false, true] {
            assert_eq!(
                run(None, &a, &bb, &c, present),
                native(None, &a, &bb, &c, present)
            );
            for s_len in [136usize, 168, 248, 256, 264, 1000, 2688] {
                let s = bytes(9, s_len);
                assert_eq!(
                    run(Some(&s), &a, &bb, &c, present),
                    native(Some(&s), &a, &bb, &c, present),
                    "seed {s_len} present {present}"
                );
            }
        }
    }
}
