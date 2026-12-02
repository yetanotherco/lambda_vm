//! SHA256: the SHA-256 compression call (ECALL −1) under
//! [`MemoryFormat::Words`](super::fused_memory::MemoryFormat::Words), where
//! RAM is checked by aligned 8-byte words ([`super::word_memory`]). One row a
//! compression binds memory to the schedule ([`super::sha256_schedule`]), the
//! round chain ([`super::sha256_round`]) and the feed-forward.
//!
//! ## The call
//!
//! `x10` points at the state (32 bytes, eight big-endian words), `x11` at one
//! 64-byte block (sixteen big-endian words). The row reads both registers and
//! the block's eight words at `T`, and replaces the state's four words at
//! `T + 1`, each with one access message (old the state, new the result), so
//! an operand may overlap the other: a word both operands cover is read at `T`
//! and replaced at `T + 1`, the state's old word the block's. Padding, the IV
//! and the block loop are the guest's.
//!
//! Both pointers are 8-aligned and each operand stays below one `2^32`
//! boundary of its low address word: the executor refuses any other call (a
//! completeness rule; the guest's wrapper copies such an operand to an aligned
//! buffer first). Soundness does not rest on it: a word message's key is the
//! pointer's low word plus `8i` with the pointer's high word, and only PAGE_W
//! mints tokens, at aligned keys below `2^32`, so a call at an unaligned
//! pointer, or one whose operand would cross the boundary, consumes tokens
//! nothing produced and its block does not verify.
//!
//! ## Bytes
//!
//! `H`, `M` and `OUT` are the state, the block and the result as memory
//! bytes: byte `k` of an operand at its pointer plus `k`. A word message
//! carries a word as the little-endian sums of its eight bytes, and the round
//! chain and the schedule take the big-endian sums of four; every one of the
//! 128 bytes is checked (`ARE_BYTES` in pairs), so each word has one
//! decomposition and the words the row writes are canonical.
//!
//! ## Columns (150)
//!
//! `TS`; `STATE` (x10, low and high words); `MSG` (x11, the same); `H[32]`,
//! `M[64]`, `OUT[32]`; `LAST[8]` (the state after round 64, as the round chain
//! delivers it); `CARRY[8]` (the feed-forward's carries); `MU`.
//!
//! ## Interactions (97)
//!
//! The ECALL; x10 and x11 at `T`; the block's eight reads at `T`; the state's
//! four access messages at `T + 1`; 64 `ARE_BYTES` pairs; the block's sixteen
//! words to the schedule and the round chain (`ShaM`, each at the number of
//! its readers); the chain's start and end (`ShaRound`).
//!
//! ## Constraints (17, degree 2)
//!
//! Each carry a bit, `MU` a bit, and the eight feed-forward identities
//! `H_i + LAST_i = OUT_i + 2^32·CARRY_i` over big-endian words: with `H_i`,
//! `OUT_i` sums of checked bytes and `LAST_i` the round chain's checked words,
//! every term is below `2^33`, so the identity holds over the integers and
//! `OUT_i = H_i + LAST_i mod 2^32`.
use super::{
    sha256_common::*,
    sha256_schedule,
    types::{BusId, GoldilocksExtension as E, GoldilocksField as F},
    word_memory::{access_message, byte_pair_checks, word_of_bytes},
};
use executor::vm::instruction::execution::SHA256_SYSCALL_NUMBER;
use stark::{
    constraints::builder::{ConstraintBuilder, ConstraintSet},
    lookup::{BusInteraction, BusValue, LinearTerm, Multiplicity},
    trace::TraceTable,
};

/// The call's timestamp `T`.
pub const TS: usize = 0;
/// x10, the state's pointer: its low and high 32-bit words.
pub const STATE: usize = 1;
/// x11, the block's pointer: its low and high 32-bit words.
pub const MSG: usize = 3;
/// The state's 32 bytes as read.
pub const H: usize = 5;
/// The block's 64 bytes.
pub const M: usize = 37;
/// The result's 32 bytes, as written.
pub const OUT: usize = 101;
/// The state after the 64 rounds, eight words.
pub const LAST: usize = 133;
/// The feed-forward's eight carries.
pub const CARRY: usize = 141;
/// A compression on this row.
pub const MU: usize = 149;
pub const WIDTH: usize = 150;

/// The name the AIR set gives a SHA256 table: `SHA256[i]`.
pub const NAME: &str = "SHA256";

/// The register the state's pointer is read from, and the block's.
pub const STATE_REGISTER: u64 = 10;
pub const MSG_REGISTER: u64 = 11;
/// The state's words and the block's: what the row reads.
pub const STATE_WORDS: usize = 4;
pub const MSG_WORDS: usize = 8;

/// The number of constraints [`Constraints`] emits.
pub const NUM_CONSTRAINTS: usize = 17;

/// One compression call: its timestamp, its two pointers, and the state and
/// block as memory holds them before the call (big-endian words).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Operation {
    pub timestamp: u64,
    pub state_addr: u64,
    pub message_addr: u64,
    pub state: [u8; 32],
    pub message: [u8; 64],
}

impl Operation {
    pub fn state_words(&self) -> [u32; 8] {
        std::array::from_fn(|i| {
            u32::from_be_bytes([
                self.state[4 * i],
                self.state[4 * i + 1],
                self.state[4 * i + 2],
                self.state[4 * i + 3],
            ])
        })
    }

    /// The state after the call: the compression of the state and the block.
    pub fn result(&self) -> [u8; 32] {
        let mut out = self.state;
        executor::sha256::compress(&mut out, &self.message);
        out
    }

    /// The memory words the call accesses, as `(address, timestamp, old,
    /// new)` little-endian words: the block's eight reads at `T` (old = new),
    /// then the state's four replacements at `T + 1`.
    pub fn word_accesses(&self) -> Vec<(u64, u64, u64, u64)> {
        let word = |bytes: &[u8]| u64::from_le_bytes(bytes.try_into().expect("eight bytes"));
        let out = self.result();
        let mut v = Vec::with_capacity(MSG_WORDS + STATE_WORDS);
        for i in 0..MSG_WORDS {
            let w = word(&self.message[8 * i..8 * i + 8]);
            v.push((self.message_addr + 8 * i as u64, self.timestamp, w, w));
        }
        for i in 0..STATE_WORDS {
            v.push((
                self.state_addr + 8 * i as u64,
                self.timestamp + 1,
                word(&self.state[8 * i..8 * i + 8]),
                word(&out[8 * i..8 * i + 8]),
            ));
        }
        v
    }
}

/// Each counted table is cut at `2^CUT_LOG2` rows.
pub const CUT_LOG2: usize = 17;
pub const CUT_ROWS: usize = 1 << CUT_LOG2;
/// The calls a table of each counted kind holds: one row a call in SHA256,
/// 64 in SHA256_ROUND, 48 in SHA256_SCHEDULE (2,730 calls, 131,040 rows).
pub const CORE_CALLS_PER_TABLE: usize = CUT_ROWS;
pub const ROUND_CALLS_PER_TABLE: usize = CUT_ROWS / 64;
pub const SCHEDULE_CALLS_PER_TABLE: usize = CUT_ROWS / 48;
/// The most tables of each counted kind a block takes: those of 8.4 M
/// compressions (about 200 M gas of SHA-256).
pub const MAX_CORE_TABLES: usize = 64;
pub const MAX_ROUND_TABLES: usize = 4096;
pub const MAX_SCHEDULE_TABLES: usize = 4096;

/// How many tables `n` calls make, kind by kind: SHA256, SHA256_ROUND,
/// SHA256_SCHEDULE, SHA256_K (one when there is a call).
pub fn table_counts(n: usize) -> [usize; 4] {
    [
        n.div_ceil(CORE_CALLS_PER_TABLE),
        n.div_ceil(ROUND_CALLS_PER_TABLE),
        n.div_ceil(SCHEDULE_CALLS_PER_TABLE),
        usize::from(n > 0),
    ]
}

/// The four kinds' tables of `ops` ([`table_counts`] of them), each counted
/// kind's cut into consecutive calls, the constant table counting every
/// call's 64 lookups.
pub fn tables(ops: &[Operation]) -> [Vec<TraceTable<F, E>>; 4] {
    let cut = |per: usize, g: fn(&[Operation]) -> TraceTable<F, E>| {
        ops.chunks(per).map(g).collect::<Vec<_>>()
    };
    [
        cut(CORE_CALLS_PER_TABLE, generate),
        cut(ROUND_CALLS_PER_TABLE, super::sha256_round::generate),
        cut(SCHEDULE_CALLS_PER_TABLE, super::sha256_schedule::generate),
        if ops.is_empty() {
            Vec::new()
        } else {
            vec![super::sha256_k::generate(ops.len())]
        },
    ]
}

/// The SHA256 trace of `ops`, one row a call, then zero rows to a power of two
/// of at least four.
pub fn generate(ops: &[Operation]) -> TraceTable<F, E> {
    let mut rows = TraceRows::new(ops.len(), WIDTH);
    for op in ops {
        rows.push(|r| {
            r[TS] = op.timestamp;
            r[STATE] = op.state_addr & 0xffff_ffff;
            r[STATE + 1] = op.state_addr >> 32;
            r[MSG] = op.message_addr & 0xffff_ffff;
            r[MSG + 1] = op.message_addr >> 32;
            for i in 0..32 {
                r[H + i] = op.state[i] as u64;
            }
            for i in 0..64 {
                r[M + i] = op.message[i] as u64;
            }
            let out = op.result();
            for i in 0..32 {
                r[OUT + i] = out[i] as u64;
            }
            let w = executor::sha256::schedule(&op.message);
            let init = op.state_words();
            let mut s = init;
            for (&word, &constant) in w.iter().zip(&executor::sha256::K) {
                s = executor::sha256::round(s, word, constant);
            }
            for i in 0..8 {
                r[LAST + i] = s[i] as u64;
                r[CARRY + i] = (s[i] as u64 + init[i] as u64) >> 32;
            }
            r[MU] = 1;
        });
    }
    rows.finish()
}

fn mu() -> Multiplicity {
    Multiplicity::Column(MU)
}

/// `column + k`.
fn plus(column: usize, k: i64) -> BusValue {
    if k == 0 {
        col(column)
    } else {
        lin(vec![(column, 1)], k)
    }
}

/// A read of register `reg` at `T`, its value the two columns at `value`:
/// MEMW's register tuple `[value(8), is_register, 2·reg, 0, value(8), ts_lo,
/// ts_hi, w2, w4, w8]` with the value's two 32-bit words in its first two
/// slots.
fn register_read(reg: u64, value: usize) -> BusInteraction {
    let zeros = || std::iter::repeat_n(BusValue::constant(0), 6);
    let mut v = Vec::with_capacity(24);
    v.extend([col(value), col(value + 1)]);
    v.extend(zeros());
    v.push(BusValue::constant(1));
    v.push(BusValue::constant(2 * reg));
    v.push(BusValue::constant(0));
    v.extend([col(value), col(value + 1)]);
    v.extend(zeros());
    v.push(col(TS));
    v.push(BusValue::constant(0));
    v.push(BusValue::constant(1));
    v.push(BusValue::constant(0));
    v.push(BusValue::constant(0));
    BusInteraction::sender(BusId::Memw, mu(), v)
}

/// The eight bytes at `bytes` as a word's two halves, little-endian.
fn word_at(bytes: usize) -> [BusValue; 2] {
    let b: Vec<usize> = (bytes..bytes + 8).collect();
    [word_of_bytes(&b[..4]), word_of_bytes(&b[4..])]
}

/// The key of word `i` of the operand whose pointer is at `pointer`.
fn key(pointer: usize, i: usize) -> [BusValue; 2] {
    [plus(pointer, 8 * i as i64), col(pointer + 1)]
}

const STATE_AT: i64 = 1;
const _: () = assert!(0 < STATE_AT && STATE_AT < super::cpu::TIMESTAMP_STRIDE as i64);

/// SHA256's 97 interactions (module docs).
pub fn bus_interactions() -> Vec<BusInteraction> {
    let mut v = Vec::with_capacity(97);
    v.push(recv(
        BusId::Ecall,
        MU,
        vec![
            col(TS),
            BusValue::constant(0),
            BusValue::constant(SHA256_SYSCALL_NUMBER & 0xffff_ffff),
            BusValue::constant(SHA256_SYSCALL_NUMBER >> 32),
        ],
    ));
    v.push(register_read(STATE_REGISTER, STATE));
    v.push(register_read(MSG_REGISTER, MSG));
    for i in 0..MSG_WORDS {
        let word = word_at(M + 8 * i);
        v.push(BusInteraction::sender(
            BusId::MemWordMsg,
            mu(),
            access_message(key(MSG, i), col(TS), word.clone(), word),
        ));
    }
    for i in 0..STATE_WORDS {
        v.push(BusInteraction::sender(
            BusId::MemWordMsg,
            mu(),
            access_message(
                key(STATE, i),
                plus(TS, STATE_AT),
                word_at(H + 8 * i),
                word_at(OUT + 8 * i),
            ),
        ));
    }
    for start in [H, M, OUT] {
        let n = if start == M { 64 } else { 32 };
        let bytes: Vec<usize> = (start..start + n).collect();
        v.extend(byte_pair_checks(&bytes, mu()));
    }
    // The block's sixteen words, each received as often as it is read: once
    // by its round, once by every schedule row that looks back at it. The
    // timestamp's high word is the constant 0, the call's (the CPU's ECALL
    // send fixes it).
    for i in 0..16 {
        let mut interaction = recv(
            BusId::ShaM,
            MU,
            vec![
                col(TS),
                BusValue::constant(0),
                BusValue::constant(i as u64),
                be(M + 4 * i),
            ],
        );
        interaction.multiplicity = Multiplicity::Linear(vec![LinearTerm::Column {
            column: MU,
            coefficient: sha256_schedule::amount(i) as i64,
        }]);
        v.push(interaction);
    }
    let mut start = vec![col(TS), BusValue::constant(0), BusValue::constant(0)];
    start.extend((0..8).map(|i| be(H + 4 * i)));
    v.push(send(BusId::ShaRound, MU, start));
    let mut end = vec![col(TS), BusValue::constant(0), BusValue::constant(64)];
    end.extend((0..8).map(|i| col(LAST + i)));
    v.push(recv(BusId::ShaRound, MU, end));
    v
}

#[derive(Clone, Copy)]
pub struct Constraints;

impl ConstraintSet<F, E> for Constraints {
    fn eval<B: ConstraintBuilder<F, E>>(&self, b: &mut B) {
        let mut id = 0;
        // The eight feed-forward carries, then MU on its own: MU is the
        // multiplicity of every interaction of the row.
        check_bits(b, &mut id, CARRY, 8);
        check_bits(b, &mut id, MU, 1);
        for i in 0..8 {
            let mut h = b.const_base(0);
            let mut out = b.const_base(0);
            for j in 0..4 {
                h = h + b.const_base(1 << (8 * (3 - j))) * b.main(0, H + 4 * i + j);
                out = out + b.const_base(1 << (8 * (3 - j))) * b.main(0, OUT + 4 * i + j);
            }
            b.emit_base(
                id,
                b.main(0, MU)
                    * (h + b.main(0, LAST + i)
                        - out
                        - b.const_base(1 << 32) * b.main(0, CARRY + i)),
            );
            id += 1;
        }
        debug_assert_eq!(id, NUM_CONSTRAINTS);
    }
}

/// The BITWISE lookups the three counted SHA-256 tables send for `ops`: this
/// table's 64 `ARE_BYTES` pairs a call, then the round chip's and the
/// schedule's.
pub fn bitwise_ops(ops: &[Operation]) -> Vec<super::bitwise::BitwiseOperation> {
    use super::bitwise::{BitwiseOperation as Op, BitwiseOperationType as Ty};
    let mut v = Vec::with_capacity(ops.len() * (64 + 64 * 25 + 48 * 3));
    for op in ops {
        let out = op.result();
        for bytes in [&op.state[..], &op.message[..], &out[..]] {
            v.extend(
                bytes
                    .chunks_exact(2)
                    .map(|p| Op::byte_op(Ty::AreBytes, p[0], p[1])),
            );
        }
    }
    v.extend(super::sha256_round::bitwise_ops(ops));
    v.extend(super::sha256_schedule::bitwise_ops(ops));
    v
}

/// The SHA256 AIR.
pub fn air(
    options: &stark::proof::options::ProofOptions,
) -> crate::test_utils::ConcreteVmAir<Constraints> {
    stark::lookup::AirWithBuses::new(
        WIDTH,
        stark::lookup::AuxiliaryTraceBuildData {
            interactions: bus_interactions(),
        },
        options,
        1,
        Constraints,
    )
    .with_name(NAME)
}

/// The SHA256_ROUND AIR.
pub fn round_air(
    options: &stark::proof::options::ProofOptions,
) -> crate::test_utils::ConcreteVmAir<super::sha256_round::Constraints> {
    stark::lookup::AirWithBuses::new(
        super::sha256_round::WIDTH,
        stark::lookup::AuxiliaryTraceBuildData {
            interactions: super::sha256_round::bus_interactions(),
        },
        options,
        1,
        super::sha256_round::Constraints,
    )
    .with_name(ROUND_NAME)
}

/// The SHA256_SCHEDULE AIR.
pub fn schedule_air(
    options: &stark::proof::options::ProofOptions,
) -> crate::test_utils::ConcreteVmAir<super::sha256_schedule::Constraints> {
    stark::lookup::AirWithBuses::new(
        super::sha256_schedule::WIDTH,
        stark::lookup::AuxiliaryTraceBuildData {
            interactions: super::sha256_schedule::bus_interactions(),
        },
        options,
        1,
        super::sha256_schedule::Constraints,
    )
    .with_name(SCHEDULE_NAME)
}

/// The SHA256_K AIR, its two leading columns preprocessed.
pub fn k_air(
    options: &stark::proof::options::ProofOptions,
) -> crate::test_utils::ConcreteVmAir<stark::constraints::builder::EmptyConstraints> {
    use super::sha256_k;
    stark::lookup::AirWithBuses::new(
        sha256_k::WIDTH,
        stark::lookup::AuxiliaryTraceBuildData {
            interactions: sha256_k::bus_interactions(),
        },
        options,
        1,
        stark::constraints::builder::EmptyConstraints,
    )
    .with_name(sha256_k::NAME)
    .with_lazy_preprocessed_columns(
        sha256_k::lazy_commitment(options),
        sha256_k::NUM_PRECOMPUTED_COLS,
        std::sync::Arc::new(sha256_k::preprocessed_columns),
    )
}

/// The names the AIR set gives the round and schedule tables.
pub const ROUND_NAME: &str = "SHA256_ROUND";
pub const SCHEDULE_NAME: &str = "SHA256_SCHEDULE";
