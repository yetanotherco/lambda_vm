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
//! first two words), a tail word `(h'_lane8, h'_lane9, 0, 0)` that completes a 40-byte digest (and
//! is the 320 sponge's carried 8 bytes), and the first 32 digest bytes reversed as two words (the
//! transcript's `sample()`, free on the bus). Each 64-byte half of the block has its own mode
//! (lanes or felts), so a joint leaf's 64-byte prefix shares its first block with eight felts.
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
    /// Half `k` (bytes `64k..64k + 64`) of the block is 16 `u32` lanes in four words
    /// (`MADDR + 4k ..`): `LANES + k`.
    pub const LANES: usize = 3;
    /// Half `k` of the block is 8 field elements in two words (`MADDR + 4k ..`), each its
    /// canonical value's eight big-endian bytes: `FELTS + k`.
    pub const FELTS: usize = 5;
    /// `v12 = IV[4] ⊕ t` as two halves: the program fixes the byte counter `t`.
    pub const V12: usize = 7;
    /// The final-block flag: `v14 = ¬IV[6]` when set.
    pub const FINAL: usize = 9;
    /// The chaining value's four words; 0 under `IVF`.
    pub const HADDR: usize = 10;
    /// The block's words: four a half under its lanes mode, the first two of the half's four
    /// under its felts mode.
    pub const MADDR: usize = 14;
    /// `h'`'s four words and their read counts.
    pub const OADDR: usize = 22;
    pub const OCNT: usize = 26;
    /// The tail word `(h'_8, h'_9, 0, 0)` (a 40-byte digest's third) and its read count.
    pub const TADDR: usize = 30;
    pub const TCNT: usize = 31;
    /// The first 32 digest bytes reversed, two words, and their read counts.
    pub const RADDR: usize = 32;
    pub const RCNT: usize = 34;
    pub const PREP_WIDTH: usize = 36;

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

/// Lane `l` of reversed-digest word `w`: digest bytes `31 − (16w + 4l + k)`, `k = 0..4`,
/// little-endian.
fn reversed_lane(w: usize, l: usize) -> Lin {
    (0..4).fold(Lin::default(), |acc, k| {
        acc.plus(&Lin::col(head::OB + 31 - (16 * w + 4 * l + k)).scaled(1 << (8 * k)))
    })
}

/// `B2L_HEAD`'s interactions: the chain's round-0 send and round-12 receive, 64 message byte
/// pairs, 128 feed-forward XORs, and the memory reads and writes. 217 in all.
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
            Multiplicity::Column(head::LANES + w / 4),
            mem_token(
                head::MADDR + w,
                core::array::from_fn(|l| half_at(head::MB, 4 * w + l)),
            ),
        ));
    }
    for j in 0..4 {
        let (k, w) = (j / 2, j % 2);
        out.push(BusInteraction::receiver(
            BusId::LfmMem,
            Multiplicity::Column(head::FELTS + k),
            mem_token(
                head::MADDR + 4 * k + w,
                core::array::from_fn(|l| felt_value(4 * j + l)),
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
    for w in 0..2 {
        out.push(BusInteraction::sender(
            BusId::LfmMem,
            Multiplicity::Column(head::RCNT + w),
            mem_token(
                head::RADDR + w,
                core::array::from_fn(|l| reversed_lane(w, l)),
            ),
        ));
    }
    out
}

pub const HEAD_INTERACTIONS: usize = 2 + 64 + 128 + 4 + 8 + 4 + 4 + 1 + 2;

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
            let mode = b.main(0, head::FELTS + f / 8);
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

/// How a 64-byte half of the block is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Half {
    /// 16 `u32` lanes in four words.
    Lanes,
    /// 8 field elements in two words, each its canonical value's eight big-endian bytes.
    Felts,
}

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
    pub halves: [Half; 2],
    pub h_addr: [u64; 4],
    pub m_addr: [u64; 8],
    pub out_addr: [u64; 4],
    pub out_cnt: [u64; 4],
    pub tail_addr: u64,
    pub tail_cnt: u64,
    pub rev_addr: [u64; 2],
    pub rev_cnt: [u64; 2],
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
        executor::blake2::compress(
            ROUNDS as u32,
            &mut h,
            &self.message(),
            [self.t, 0],
            self.last,
        );
        h
    }

    /// The head row's instruction group for this op at `tag`.
    pub fn prep(&self, tag: u64) -> [FE; head::PREP_WIDTH] {
        let mut row = [FE::zero(); head::PREP_WIDTH];
        row[head::MU] = FE::one();
        row[head::TAG] = FE::from(tag);
        row[head::IVF] = FE::from(u64::from(self.iv));
        for k in 0..2 {
            row[head::LANES + k] = FE::from(u64::from(self.halves[k] == Half::Lanes));
            row[head::FELTS + k] = FE::from(u64::from(self.halves[k] == Half::Felts));
        }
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
        for w in 0..2 {
            row[head::RADDR + w] = FE::from(self.rev_addr[w]);
            row[head::RCNT + w] = FE::from(self.rev_cnt[w]);
        }
        row
    }

    /// The memory words this op reads for its block, as `(address, lanes)`: what a program's
    /// memory must hold there.
    pub fn block_reads(&self) -> Vec<(u64, [u64; 4])> {
        let mut out = Vec::new();
        for (k, half) in self.halves.iter().enumerate() {
            let bytes = &self.block[64 * k..64 * k + 64];
            match half {
                Half::Lanes => {
                    for w in 0..4 {
                        out.push((
                            self.m_addr[4 * k + w],
                            core::array::from_fn(|l| {
                                let at = 16 * w + 4 * l;
                                u64::from(u32::from_le_bytes(
                                    bytes[at..at + 4].try_into().expect("4 bytes"),
                                ))
                            }),
                        ));
                    }
                }
                Half::Felts => {
                    for w in 0..2 {
                        out.push((
                            self.m_addr[4 * k + w],
                            core::array::from_fn(|l| {
                                let at = 32 * w + 8 * l;
                                u64::from_be_bytes(bytes[at..at + 8].try_into().expect("8 bytes"))
                            }),
                        ));
                    }
                }
            }
        }
        out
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
    let values = B2lValues {
        h: op.chaining_value(),
        block: op.block,
    };
    fill_head_values(row, prep, &values, fs);
}

/// The counter and final flag a head row's instruction group names.
pub fn prep_t_last(prep: &[FE]) -> (u64, bool) {
    let v12 = prep[head::V12].canonical() | (prep[head::V12 + 1].canonical() << 32);
    (v12 ^ IV[4], prep[head::FINAL] == FE::one())
}

/// One compression's head row and twelve round rows from its instruction group `prep` (a
/// compiled program's `B2L_HEAD` row) and the executor's record `values`.
pub fn fill_compression(head_row: &mut [FE], rounds: &mut [FE], prep: &[FE], values: &B2lValues) {
    let (tag, v0, m) = compression_start(prep, values);
    let fs = fill_rounds(rounds, tag, &v0, &m);
    fill_head_values(head_row, prep, values, &fs);
}

/// A compression's tag, its work vector before round 0 and its message words, from its
/// instruction group `prep` and record `values`.
fn compression_start(prep: &[FE], values: &B2lValues) -> (u64, [u64; 16], [u64; 16]) {
    let (t, last) = prep_t_last(prep);
    let tag = prep[head::TAG].canonical();
    let m: [u64; 16] = core::array::from_fn(|i| {
        u64::from_le_bytes(values.block[8 * i..8 * i + 8].try_into().expect("8 bytes"))
    });
    (tag, executor::blake2::init(&values.h, [t, 0], last), m)
}

/// [`fill_compression`]'s twelve round rows alone.
pub fn fill_compression_rounds(rounds: &mut [FE], prep: &[FE], values: &B2lValues) {
    let (tag, v0, m) = compression_start(prep, values);
    fill_rounds(rounds, tag, &v0, &m);
}

/// [`fill_compression`]'s head row alone: the final state computed natively, no round rows.
pub fn fill_compression_head(head_row: &mut [FE], prep: &[FE], values: &B2lValues) {
    let (_, v0, m) = compression_start(prep, values);
    let fs = executor::blake2::rounds_from(v0, &m, 0, ROUNDS as u64);
    fill_head_values(head_row, prep, values, &fs);
}

/// [`fill_head`] from the recorded values.
pub fn fill_head_values(row: &mut [FE], prep: &[FE], values: &B2lValues, fs: &[u64; 16]) {
    let op = values;
    row[..head::PREP_WIDTH].copy_from_slice(&prep[..head::PREP_WIDTH]);
    for (k, &byte) in op.block.iter().enumerate() {
        row[head::MB + k] = FE::from(u64::from(byte));
    }
    let h = op.h;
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
    hash_ops_with(msg, outlen, base, |_| [Half::Lanes; 2])
}

/// [`hash_ops`] with block `i`'s half modes `halves(i)`.
pub fn hash_ops_with(
    msg: &[u8],
    outlen: usize,
    base: u64,
    halves: impl Fn(usize) -> [Half; 2],
) -> Vec<B2lOp> {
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
            halves: halves(i),
            h_addr: if i == 0 { [0; 4] } else { at(i as u64) },
            m_addr: core::array::from_fn(|w| 1_000_000 + 8 * i as u64 + w as u64),
            out_addr: at(i as u64 + 1),
            out_cnt: [u64::from(!last); 4],
            tail_addr: base + 16 * (i as u64 + 1) + 4,
            tail_cnt: 0,
            rev_addr: [
                base + 16 * (i as u64 + 1) + 5,
                base + 16 * (i as u64 + 1) + 6,
            ],
            rev_cnt: [0; 2],
        };
        h = op.output();
        ops.push(op);
    }
    ops
}

/// One `B2L_HEAD` row's values as the executor records them: the chaining value (the
/// parameter-block IV on an IV row) and the block. Everything else is the program's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct B2lValues {
    pub h: [u64; 8],
    pub block: [u8; BLOCK_BYTES],
}

impl B2lValues {
    /// `h'` under `op`'s counter and final flag.
    pub fn output(&self, op: &crate::lfm::instr::B2lOperands) -> [u64; 8] {
        let mut h = self.h;
        let m: [u64; 16] = core::array::from_fn(|i| {
            u64::from_le_bytes(self.block[8 * i..8 * i + 8].try_into().expect("8 bytes"))
        });
        executor::blake2::compress(ROUNDS as u32, &mut h, &m, [op.t, 0], op.last);
        h
    }
}

/// `h'` as its four memory words of four `u32` lanes (lane `2i` the low half of word `i`).
pub fn out_words(h: &[u64; 8]) -> [crate::lfm::word::LfmWord; 4] {
    core::array::from_fn(|w| {
        core::array::from_fn(|l| {
            let j = 4 * w + l;
            FE::from((h[j / 2] >> (32 * (j % 2))) & 0xFFFF_FFFF)
        })
    })
}

/// The tail word `(h'_lane8, h'_lane9, 0, 0)`.
pub fn tail_word(h: &[u64; 8]) -> crate::lfm::word::LfmWord {
    [
        FE::from(h[4] & 0xFFFF_FFFF),
        FE::from(h[4] >> 32),
        FE::zero(),
        FE::zero(),
    ]
}

/// The first 32 digest bytes reversed, as two words of four little-endian `u32` lanes.
pub fn reversed_words(h: &[u64; 8]) -> [crate::lfm::word::LfmWord; 2] {
    let mut bytes = digest_bytes(h, 32);
    bytes.reverse();
    core::array::from_fn(|w| {
        core::array::from_fn(|l| {
            let at = 16 * w + 4 * l;
            FE::from(u64::from(u32::from_le_bytes(
                bytes[at..at + 4].try_into().expect("4 bytes"),
            )))
        })
    })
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
