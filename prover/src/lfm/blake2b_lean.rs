//! W-LFM tables proving twelve-round RFC 7693 BLAKE2b on the `LfmMem` bus (PoC, piece 3 of the
//! 160-bit plan): `B2L_HEAD` and `B2L_ROUND`, beside the B3L tables of [`super::blake3_lean`].
//!
//! [`round`] is the guest's `BLAKE2B_ROUND` (`tables::blake2b_round`, 717 columns, 132 constraints
//! of degree 3) moved onto the recursion's buses: its XOR lookups and its ROTR63 byte pair go to
//! the B3L byte table ([`XOR_BUS`], ops [`OP_XOR`] and [`OP_PAIR`]), its chain to [`ROUND_BUS`].
//! The column map is the guest's, with `T` read as the compression's tag and `I` as its round, and
//! the ten-way one-hot `E` of the SIGMA row preprocessed with them: a program-derived schedule of
//! exactly [`ROUNDS`] rows a compression, so the round count is not the caller's.
//!
//! [`head`] is the native call row: the chaining value `h` (the parameter-block IV for an output of
//! [`HeadConstraints::outlen`] bytes under `IVF`, else read from memory), the 128-byte block (16
//! `u32`-pair lanes or 16 big-endian field elements), the counter folded into `v12` and the final
//! flag into `v14` (both preprocessed: the program fixes every length), round 0 sent and round 12
//! received on the chain, and `h' = h ⊕ v[0..8] ⊕ v[8..16]` by 128 XOR lookups. It writes `h'` as
//! four memory words of four `u32` lanes (a non-final block's chaining value, a 32-byte digest's
//! first two words) and a tail word `(h'_lane8, h'_lane9, 0, 0)` that completes a 40-byte digest.
//!
//! Bounds: the message bytes are paired byte lookups; `h`'s bytes, the final state's bytes and the
//! feed-forward's bytes are XOR operands; the chain's halves are built from checked bytes (or from
//! ROTR63's halves, which the byte pair bounds) on every sender, so a receiver's half columns are
//! bounded by induction (as `BusId::Blake2bChain`'s note argues for the guest).

use stark::constraints::builder::{ConstraintBuilder, ConstraintSet};
use stark::lookup::{BusInteraction, BusValue, Multiplicity};

use executor::blake2::{IV, SIGMA};

use crate::tables::blake2b_round as guest;
use crate::tables::types::{BusId, FE, GoldilocksExtension, GoldilocksField};

use super::blake3_lean::{Lin, OP_PAIR, OP_XOR, XOR_BUS};

type F = GoldilocksField;
type E = GoldilocksExtension;

/// RFC 7693 BLAKE2b: twelve rounds.
pub const ROUNDS: usize = 12;

/// The round chain's bus: `(tag, round, round mod 10, v, m)` as halves.
pub const ROUND_BUS: u64 = BusId::B2lRound as u64;

/// Bytes of a block.
pub const BLOCK_BYTES: usize = 128;

// =========================================================================
// The round row
// =========================================================================

pub mod round {
    //! `B2L_ROUND` columns: the guest's (`tables::blake2b_round`), whose first thirteen
    //! (`MU`, `T`, `I`, `E[10]`) are this table's preprocessed `[MU, TAG, RND, E]`.
    pub use crate::tables::blake2b_round::{
        E_, G0, I as RND, M, MU, NUM_CONSTRAINTS, NUM_INTERACTIONS, T as TAG, VA, VB, VC, VD,
        WIDTH as NUM_COLUMNS,
    };
    pub const PREP_WIDTH: usize = 13;
    pub const MAIN_COLUMNS: usize = NUM_COLUMNS - PREP_WIDTH;
}

/// `B2L_ROUND`'s constraints: the guest round's 132 (degree 3). The twelve on `MU` and `E` read
/// preprocessed cells and hold on every program-derived row.
pub type RoundConstraints = guest::Constraints;

/// `B2L_ROUND`'s 266 interactions: the guest round's, its 256 byte XORs and 8 ROTR63 byte pairs on
/// the B3L byte table, its chain on [`ROUND_BUS`]. Same tuples, same multiplicity (`MU`).
pub fn round_interactions() -> Vec<BusInteraction> {
    guest::bus_interactions()
        .into_iter()
        .map(|mut i| {
            match BusId::try_from(i.bus_id) {
                Ok(BusId::ByteAlu) => {
                    i.bus_id = XOR_BUS;
                    i.values[0] = Lin::konst(OP_XOR).bus();
                }
                Ok(BusId::AreBytes) => {
                    i.bus_id = XOR_BUS;
                    i.values.insert(0, Lin::konst(OP_PAIR).bus());
                }
                Ok(BusId::Blake2bChain) => i.bus_id = ROUND_BUS,
                other => unreachable!("BLAKE2B_ROUND sends on no bus {other:?}"),
            }
            i
        })
        .collect()
}

/// Round `r`'s preprocessed cells for the compression at `tag`.
pub fn round_prep(tag: u64, r: usize) -> [u64; round::PREP_WIDTH] {
    let mut p = [0u64; round::PREP_WIDTH];
    p[round::MU] = 1;
    p[round::TAG] = tag;
    p[round::RND] = r as u64;
    p[round::E_ + r % 10] = 1;
    p
}

/// Fill one compression's twelve round rows (`rows`, row-major, [`round::NUM_COLUMNS`] wide, the
/// preprocessed prefix included) from the work vector `v` and message `m`; returns the vector after
/// round 12.
pub fn fill_rounds(rows: &mut [FE], tag: u64, v: &[u64; 16], m: &[u64; 16]) -> [u64; 16] {
    let mut scratch = vec![0u64; round::NUM_COLUMNS];
    let mut v = *v;
    for r in 0..ROUNDS {
        scratch.fill(0);
        v = guest::fill_row(&mut scratch, tag, r as u64, &v, m);
        let row = &mut rows[r * round::NUM_COLUMNS..(r + 1) * round::NUM_COLUMNS];
        for (cell, &x) in row.iter_mut().zip(&scratch) {
            *cell = FE::from(x);
        }
    }
    v
}

// =========================================================================
// The head row
// =========================================================================

pub mod head {
    //! `B2L_HEAD` columns: the preprocessed instruction group, then the block, the chaining
    //! value, the final state, the feed-forward and the felt canonicity witnesses.
    pub const MU: usize = 0;
    /// The compression's tag on the round chain.
    pub const TAG: usize = 1;
    /// The chaining value is the parameter-block IV (no `h` read).
    pub const IVF: usize = 2;
    /// The block is 32 `u32` lanes in eight words.
    pub const MLANES: usize = 3;
    /// The block is 16 field elements in four words, each its canonical value's eight big-endian
    /// bytes.
    pub const MFELTS: usize = 4;
    /// `v12 = IV[4] ⊕ t` as two halves: the program fixes the byte counter `t`.
    pub const V12: usize = 5;
    /// The final-block flag: `v14 = ¬IV[6]` when set.
    pub const FINAL: usize = 7;
    /// The chaining value's four words; 0 under `IVF`.
    pub const HADDR: usize = 8;
    /// The block's words: eight under `MLANES`, the first four under `MFELTS`.
    pub const MADDR: usize = 12;
    /// `h'`'s four words and their read counts.
    pub const OADDR: usize = 20;
    pub const OCNT: usize = 24;
    /// The tail word `(h'_8, h'_9, 0, 0)` (a 40-byte digest's third) and its read count.
    pub const TADDR: usize = 28;
    pub const TCNT: usize = 29;
    pub const PREP_WIDTH: usize = 30;

    /// The 128 block bytes, in message order.
    pub const MB: usize = PREP_WIDTH;
    /// `h`, 8 words of 8 bytes.
    pub const HB: usize = MB + 128;
    /// The state after 12 rounds, 16 words of 8 bytes.
    pub const FS: usize = HB + 64;
    /// `h ⊕ v[0..8]`, 64 bytes.
    pub const TX: usize = FS + 128;
    /// `h' = h ⊕ v[0..8] ⊕ v[8..16]`, 64 bytes.
    pub const OB: usize = TX + 64;
    /// Per felt: the "high half is maximal" flag, then the inverse witness.
    pub const CZ: usize = OB + 64;
    pub const CG: usize = CZ + 16;
    pub const NUM_COLUMNS: usize = CG + 16;
    pub const MAIN_COLUMNS: usize = NUM_COLUMNS - PREP_WIDTH;
}

/// The parameter block's IV for an unkeyed sequential hash of `outlen` bytes (RFC 7693 §2.5):
/// `h[0] = IV[0] ⊕ 0x0101_0000 ⊕ outlen`.
pub fn param_iv(outlen: usize) -> [u64; 8] {
    let mut h = IV;
    h[0] ^= 0x0101_0000 ^ outlen as u64;
    h
}

/// `u32` half `j` (`0..2·words`) of the little-endian words whose bytes start at `col`.
fn half_at(col: usize, j: usize) -> Lin {
    (0..4).fold(Lin::default(), |acc, k| {
        acc.plus(&Lin::col(col + 4 * j + k).scaled(1 << (8 * k)))
    })
}

/// Felt `f` of a felt-mode block: its 8 bytes big-endian.
fn felt_value(f: usize) -> Lin {
    (0..8).fold(Lin::default(), |acc, k| {
        acc.plus(&Lin::col(head::MB + 8 * f + k).scaled(1i64 << (8 * (7 - k))))
    })
}

/// The high (`half = 0`) or low (`half = 1`) `u32` of felt `f`.
fn felt_half(f: usize, half: usize) -> Lin {
    (0..4).fold(Lin::default(), |acc, k| {
        acc.plus(&Lin::col(head::MB + 8 * f + 4 * half + k).scaled(1i64 << (8 * (3 - k))))
    })
}

fn konst_halves(w: u64) -> [Lin; 2] {
    [
        Lin::konst((w & 0xFFFF_FFFF) as i64),
        Lin::konst((w >> 32) as i64),
    ]
}

/// The chain tuple: `[tag, round, round mod 10, v halves (32), m halves (32)]` (the guest's
/// `Blake2bChain` order).
fn chain_token(tag: Lin, rnd: usize, v: &[Lin; 32], m: &[Lin; 32]) -> Vec<BusValue> {
    let mut out = vec![
        tag.bus(),
        Lin::konst(rnd as i64).bus(),
        Lin::konst((rnd % 10) as i64).bus(),
    ];
    out.extend(v.iter().map(Lin::bus));
    out.extend(m.iter().map(Lin::bus));
    out
}

fn mem_token(addr: usize, lanes: [Lin; 4]) -> Vec<BusValue> {
    let mut v = vec![Lin::col(addr).bus()];
    v.extend(lanes.iter().map(Lin::bus));
    v
}

fn xor_tuple(a: Lin, b: Lin, c: Lin) -> Vec<BusValue> {
    vec![Lin::konst(OP_XOR).bus(), a.bus(), b.bus(), c.bus()]
}

/// `B2L_HEAD`'s interactions: the chain's round-0 send and round-12 receive, 64 message byte
/// pairs, 128 feed-forward XORs, and the memory reads and writes. 215 in all.
pub fn head_interactions() -> Vec<BusInteraction> {
    let mu = || Multiplicity::Column(head::MU);
    let mut out = Vec::with_capacity(220);

    let m: [Lin; 32] = core::array::from_fn(|j| half_at(head::MB, j));
    // v before round 0: h, IV[0..4], IV[4] ⊕ t, IV[5], IV[6] (¬ when final), IV[7].
    let v0: [Lin; 32] = core::array::from_fn(|j| {
        let (lane, half) = (j / 2, j % 2);
        match lane {
            0..8 => half_at(head::HB, j),
            12 => Lin::col(head::V12 + half),
            14 => {
                let (iv, neg) = (konst_halves(IV[6]), konst_halves(!IV[6]));
                let delta = neg[half].constant - iv[half].constant;
                iv[half].clone().plus(&Lin::col(head::FINAL).scaled(delta))
            }
            _ => konst_halves(IV[lane - 8])[half].clone(),
        }
    });
    out.push(BusInteraction::sender(
        ROUND_BUS,
        mu(),
        chain_token(Lin::col(head::TAG), 0, &v0, &m),
    ));
    let fs: [Lin; 32] = core::array::from_fn(|j| half_at(head::FS, j));
    out.push(BusInteraction::receiver(
        ROUND_BUS,
        mu(),
        chain_token(Lin::col(head::TAG), ROUNDS, &fs, &m),
    ));

    // Range: the 128 block bytes in pairs.
    for j in 0..64 {
        out.push(BusInteraction::sender(
            XOR_BUS,
            mu(),
            vec![
                Lin::konst(OP_PAIR).bus(),
                Lin::col(head::MB + 2 * j).bus(),
                Lin::col(head::MB + 2 * j + 1).bus(),
            ],
        ));
    }
    // The feed-forward, byte by byte: TX = h ⊕ v_lo, OB = TX ⊕ v_hi.
    for k in 0..64 {
        out.push(BusInteraction::sender(
            XOR_BUS,
            mu(),
            xor_tuple(
                Lin::col(head::HB + k),
                Lin::col(head::FS + k),
                Lin::col(head::TX + k),
            ),
        ));
        out.push(BusInteraction::sender(
            XOR_BUS,
            mu(),
            xor_tuple(
                Lin::col(head::TX + k),
                Lin::col(head::FS + 64 + k),
                Lin::col(head::OB + k),
            ),
        ));
    }

    // Memory: the chaining value (unless IV), the block in one of its two modes, h' and the tail.
    for w in 0..4 {
        out.push(BusInteraction::receiver(
            BusId::LfmMem,
            Multiplicity::Diff(head::MU, head::IVF),
            mem_token(
                head::HADDR + w,
                core::array::from_fn(|l| half_at(head::HB, 4 * w + l)),
            ),
        ));
    }
    for w in 0..8 {
        out.push(BusInteraction::receiver(
            BusId::LfmMem,
            Multiplicity::Column(head::MLANES),
            mem_token(
                head::MADDR + w,
                core::array::from_fn(|l| half_at(head::MB, 4 * w + l)),
            ),
        ));
    }
    for w in 0..4 {
        out.push(BusInteraction::receiver(
            BusId::LfmMem,
            Multiplicity::Column(head::MFELTS),
            mem_token(
                head::MADDR + w,
                core::array::from_fn(|l| felt_value(4 * w + l)),
            ),
        ));
    }
    for w in 0..4 {
        out.push(BusInteraction::sender(
            BusId::LfmMem,
            Multiplicity::Column(head::OCNT + w),
            mem_token(
                head::OADDR + w,
                core::array::from_fn(|l| half_at(head::OB, 4 * w + l)),
            ),
        ));
    }
    out.push(BusInteraction::sender(
        BusId::LfmMem,
        Multiplicity::Column(head::TCNT),
        mem_token(
            head::TADDR,
            [
                half_at(head::OB, 8),
                half_at(head::OB, 9),
                Lin::konst(0),
                Lin::konst(0),
            ],
        ),
    ));
    out
}

pub const HEAD_INTERACTIONS: usize = 2 + 64 + 128 + 4 + 8 + 4 + 4 + 1;

/// `B2L_HEAD`'s constraints: the parameter-block IV under `IVF` (64, degree 2) and felt
/// canonicity under the felt mode (48, degree 3).
#[derive(Clone, Copy, Debug)]
pub struct HeadConstraints {
    /// The digest length the parameter block names: 32 or 40.
    pub outlen: usize,
    /// A test's mutation: the IV pins return zero.
    pub drop_iv: bool,
}

impl HeadConstraints {
    pub fn new(outlen: usize) -> Self {
        assert!(outlen == 32 || outlen == 40, "a 32- or 40-byte BLAKE2b");
        HeadConstraints {
            outlen,
            drop_iv: false,
        }
    }
}

pub const HEAD_CONSTRAINTS: usize = 64 + 48;

const MAX_HALF: i64 = 0xFFFF_FFFF;

impl ConstraintSet<F, E> for HeadConstraints {
    fn max_degree(&self) -> usize {
        3
    }

    fn eval<B: ConstraintBuilder<F, E>>(&self, b: &mut B) {
        let mut idx = 0usize;
        let iv = param_iv(self.outlen);
        for (i, &w) in iv.iter().enumerate() {
            for k in 0..8 {
                let byte = ((w >> (8 * k)) & 0xFF) as i64;
                let d = Lin::col(head::HB + 8 * i + k).plus(&Lin::konst(-byte));
                let e = if self.drop_iv {
                    b.zero()
                } else {
                    Lin::col(head::IVF).expr(b) * d.expr(b)
                };
                b.emit_base(idx, e);
                idx += 1;
            }
        }
        // `v < p ⟺ ¬(hi = 2³²−1 ∧ lo ≠ 0)` for halves known `u32` (B3L's idiom).
        for f in 0..16 {
            let mode = b.main(0, head::MFELTS);
            let z = b.main(0, head::CZ + f);
            let ginv = b.main(0, head::CG + f);
            let g = Lin::konst(MAX_HALF)
                .plus(&felt_half(f, 0).scaled(-1))
                .expr(b);
            let lo = felt_half(f, 1).expr(b);
            b.emit_base(idx, mode.clone() * z.clone() * g.clone());
            let one = b.one();
            b.emit_base(idx + 1, mode.clone() * (one - z.clone() - g * ginv));
            b.emit_base(idx + 2, mode * z * lo);
            idx += 3;
        }
        debug_assert_eq!(idx, HEAD_CONSTRAINTS);
    }
}

// =========================================================================
// Operations and the witness
// =========================================================================

/// One compression as a program would issue it.
#[derive(Clone, Debug)]
pub struct B2lOp {
    /// The chaining value; ignored (the parameter-block IV used) when `iv`.
    pub h: [u64; 8],
    pub iv: bool,
    /// The digest length the parameter block names (32 or 40).
    pub outlen: usize,
    /// The block, zero-padded.
    pub block: [u8; BLOCK_BYTES],
    /// The byte counter after this block.
    pub t: u64,
    pub last: bool,
    pub felt_mode: bool,
    pub h_addr: [u64; 4],
    pub m_addr: [u64; 8],
    pub out_addr: [u64; 4],
    pub out_cnt: [u64; 4],
    pub tail_addr: u64,
    pub tail_cnt: u64,
}

impl B2lOp {
    pub fn chaining_value(&self) -> [u64; 8] {
        if self.iv {
            param_iv(self.outlen)
        } else {
            self.h
        }
    }

    pub fn message(&self) -> [u64; 16] {
        core::array::from_fn(|i| {
            u64::from_le_bytes(self.block[8 * i..8 * i + 8].try_into().expect("8 bytes"))
        })
    }

    /// The work vector before round 0.
    pub fn v0(&self) -> [u64; 16] {
        executor::blake2::init(&self.chaining_value(), [self.t, 0], self.last)
    }

    /// `h'`, the compression's output.
    pub fn output(&self) -> [u64; 8] {
        let mut h = self.chaining_value();
        executor::blake2::compress(ROUNDS as u32, &mut h, &self.message(), [self.t, 0], self.last);
        h
    }

    /// The head row's instruction group for this op at `tag`.
    pub fn prep(&self, tag: u64) -> [FE; head::PREP_WIDTH] {
        let mut row = [FE::zero(); head::PREP_WIDTH];
        row[head::MU] = FE::one();
        row[head::TAG] = FE::from(tag);
        row[head::IVF] = FE::from(u64::from(self.iv));
        row[head::MLANES] = FE::from(u64::from(!self.felt_mode));
        row[head::MFELTS] = FE::from(u64::from(self.felt_mode));
        let v12 = IV[4] ^ self.t;
        row[head::V12] = FE::from(v12 & 0xFFFF_FFFF);
        row[head::V12 + 1] = FE::from(v12 >> 32);
        row[head::FINAL] = FE::from(u64::from(self.last));
        for w in 0..4 {
            row[head::HADDR + w] = FE::from(self.h_addr[w]);
            row[head::OADDR + w] = FE::from(self.out_addr[w]);
            row[head::OCNT + w] = FE::from(self.out_cnt[w]);
        }
        for w in 0..8 {
            row[head::MADDR + w] = FE::from(self.m_addr[w]);
        }
        row[head::TADDR] = FE::from(self.tail_addr);
        row[head::TCNT] = FE::from(self.tail_cnt);
        row
    }
}

fn set_bytes8(row: &mut [FE], col: usize, w: u64) {
    for k in 0..8 {
        row[col + k] = FE::from((w >> (8 * k)) & 0xFF);
    }
}

/// Fill one head row from its instruction group `prep`, the op's values and the final state `fs`
/// (the vector after round 12).
pub fn fill_head(row: &mut [FE], prep: &[FE], op: &B2lOp, fs: &[u64; 16]) {
    row[..head::PREP_WIDTH].copy_from_slice(&prep[..head::PREP_WIDTH]);
    for (k, &byte) in op.block.iter().enumerate() {
        row[head::MB + k] = FE::from(u64::from(byte));
    }
    let h = op.chaining_value();
    for i in 0..8 {
        set_bytes8(row, head::HB + 8 * i, h[i]);
        set_bytes8(row, head::FS + 8 * i, fs[i]);
        set_bytes8(row, head::FS + 64 + 8 * i, fs[8 + i]);
        set_bytes8(row, head::TX + 8 * i, h[i] ^ fs[i]);
        set_bytes8(row, head::OB + 8 * i, h[i] ^ fs[i] ^ fs[8 + i]);
    }
    for f in 0..16 {
        let hi = u32::from_be_bytes(op.block[8 * f..8 * f + 4].try_into().expect("4 bytes"));
        let g = u64::from(0xFFFF_FFFFu32 - hi);
        if g == 0 {
            row[head::CZ + f] = FE::one();
        } else {
            row[head::CG + f] = FE::from(g).inv().expect("nonzero");
        }
    }
}

/// The compressions of an unkeyed sequential BLAKE2b of `msg` with an `outlen`-byte digest, as
/// lane-mode ops chained through memory: block `i` reads `h` at words `base + 16i ..` and writes
/// `h'` at `base + 16(i + 1) ..` (read once unless last); the last writes its digest's words and
/// tail with zero read counts. An empty message is one zero block at counter 0.
pub fn hash_ops(msg: &[u8], outlen: usize, base: u64) -> Vec<B2lOp> {
    let n = msg.len().div_ceil(BLOCK_BYTES).max(1);
    let mut ops: Vec<B2lOp> = Vec::with_capacity(n);
    let mut h = param_iv(outlen);
    for i in 0..n {
        let start = BLOCK_BYTES * i;
        let end = (start + BLOCK_BYTES).min(msg.len());
        let mut block = [0u8; BLOCK_BYTES];
        block[..end - start].copy_from_slice(&msg[start..end]);
        let last = i == n - 1;
        let at = |j: u64| -> [u64; 4] { core::array::from_fn(|w| base + 16 * j + w as u64) };
        let op = B2lOp {
            h,
            iv: i == 0,
            outlen,
            block,
            t: end as u64,
            last,
            felt_mode: false,
            h_addr: if i == 0 { [0; 4] } else { at(i as u64) },
            m_addr: core::array::from_fn(|w| 1_000_000 + 8 * i as u64 + w as u64),
            out_addr: at(i as u64 + 1),
            out_cnt: [u64::from(!last); 4],
            tail_addr: base + 16 * (i as u64 + 1) + 4,
            tail_cnt: 0,
        };
        h = op.output();
        ops.push(op);
    }
    ops
}

/// A digest's bytes from `h'`: the first `outlen` little-endian bytes.
pub fn digest_bytes(h: &[u64; 8], outlen: usize) -> Vec<u8> {
    h.iter()
        .flat_map(|w| w.to_le_bytes())
        .take(outlen)
        .collect()
}

/// The schedule as the guest uses it, re-exported for the tests: round `r` takes `SIGMA[r % 10]`.
pub fn sigma_row(r: usize) -> &'static [usize; 16] {
    &SIGMA[r % 10]
}
