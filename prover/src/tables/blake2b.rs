//! BLAKE2B: the BLAKE2b compression call (ECALL −6, `executor::blake2`) under
//! the word memory format, one row a call. The row binds memory to the round
//! chain ([`super::blake2b_round`]) and computes the feed-forward.
//!
//! ## The call
//!
//! `x10` points at one 8-aligned block of 27 little-endian words: `h` (0..7,
//! replaced), `m` (8..23), `t0`, `t1` (24, 25), and word 26 whose low half is
//! the rounds `R` and whose high half is `f`. The row reads x10 and words
//! 8..26 at `T` (old = new) and replaces words 0..7 at `T + 1` (old `h`, new
//! the result), one access message each, as SHA256's row does. Soundness does
//! not rest on the executor's address rule: only PAGE_W mints word tokens, at
//! aligned keys below `2^32` of the low word, so a call at any other pointer
//! consumes tokens nothing produced.
//!
//! ## The chain
//!
//! The row sends the start `(T, 0, 0, v0, m)` and receives the end `(T, R, JR,
//! LAST, m)` on [`BusId::Blake2bChain`], where `v0` is `h`, `IV[0..4]`,
//! `TX = t ⊕ IV[4..6]`, `IV[6]` inverted when `F` (each half `iv + F·(2^32 − 1
//! − 2 iv)`), `IV[7]`, and `R` the sum of the four checked bytes `R`. With no
//! round row (`R = 0`) the two cancel, which forces `LAST = v0` and `JR = 0`.
//!
//! ## Columns (490)
//!
//! `A`, `T`, `PTR[2]`, `H[64]`, `M[128]`, `TC[16]`, `R[4]`, `F`, `TX[16]`,
//! `JR`, `LAST[128]`, `X1[64]` (`h ⊕ LAST[0..8]`), `OUT[64]` (`X1 ⊕
//! LAST[8..16]`): bytes but for `A`, `T`, `PTR`, `F`, `JR`.
//!
//! ## Constraints (2, degree 2) and interactions (241, at multiplicity `A`)
//!
//! `A` and `F` bits. The ECALL; x10 at `T`; 19 word reads at `T`; 8 word
//! replacements at `T + 1`; 66 `ARE_BYTES` pairs (`M`, `R`); 144 XOR lookups
//! (`TX`, `X1`, `OUT`), which also bound `H`, `TC` and `LAST`; the chain's
//! start and end.

use super::{
    blake2b_round::Span,
    sha256_common::{TraceRows, col, lin, recv, send},
    types::{BusId, GoldilocksExtension as E, GoldilocksField as F, alu_op},
    word_memory::{access_message, byte_pair_checks, word_of_bytes},
};
use executor::blake2::{BLAKE2B_SYSCALL_NUMBER, Block, IV, rounds_from};
use stark::{
    constraints::builder::{ConstraintBuilder, ConstraintSet},
    lookup::{BusInteraction, BusValue, Multiplicity},
    trace::TraceTable,
};

/// The name the AIR set gives a BLAKE2B table: `BLAKE2B[i]`.
pub const NAME: &str = "BLAKE2B";

pub const A: usize = 0;
pub const TS: usize = 1;
pub const PTR: usize = 2;
pub const H: usize = 4;
pub const M: usize = 68;
pub const TC: usize = 196;
pub const R: usize = 212;
pub const FF: usize = 216;
pub const TX: usize = 217;
pub const JR: usize = 233;
pub const LAST: usize = 234;
pub const X1: usize = 362;
pub const OUT: usize = 426;
pub const WIDTH: usize = 490;

/// The number of constraints and interactions.
pub const NUM_CONSTRAINTS: usize = 2;
pub const NUM_INTERACTIONS: usize = 241;

/// The register the block's pointer is read from.
pub const REGISTER: u64 = 10;

/// The calls' table (kind 11) is cut at `2^CALL_CUT_LOG2` rows.
pub const CALL_CUT_LOG2: usize = 16;
pub const CALL_CUT_ROWS: usize = 1 << CALL_CUT_LOG2;
/// The rounds' tables (kind 12) are cut at `2^ROUND_CUT_LOG2` rows: at 2^16 a
/// block of 22 M rounds or more (335 tables) made level 1's argue build a
/// 2^22-row GKR tree on the host (its group's card room over the budget):
/// 32 M rounds proved in 36.5 s with 96.9 GiB of host at 2^16, in 21.9 s with
/// 54.7 GiB at 2^18 (box, 12-13; design/BLAKE2F-IMPL-log.md).
pub const ROUND_CUT_LOG2: usize = 18;
pub const ROUND_CUT_ROWS: usize = 1 << ROUND_CUT_LOG2;
/// The most tables of each kind a block takes: 4.2 M calls, 268 M rounds
/// (`executor::blake2::MAX_CALLS`, `MAX_ROUNDS`).
pub const MAX_CALL_TABLES: usize = 64;
pub const MAX_ROUND_TABLES: usize = 1024;
const _: () = assert!((MAX_CALL_TABLES * CALL_CUT_ROWS) as u64 == executor::blake2::MAX_CALLS);
const _: () = assert!((MAX_ROUND_TABLES * ROUND_CUT_ROWS) as u64 == executor::blake2::MAX_ROUNDS);

/// The replacements' timestamp offset, inside the CPU's stride.
const H_AT: i64 = 1;
const _: () = assert!(0 < H_AT && H_AT < super::cpu::TIMESTAMP_STRIDE as i64);

/// One call: its timestamp, its pointer and its block as memory holds it
/// before the call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Blake2bOperation {
    pub timestamp: u64,
    pub ptr: u64,
    pub block: Block,
}

impl Blake2bOperation {
    /// The memory words the call accesses, as `(address, timestamp, old,
    /// new)`: words 8..26 at `T` (old = new), then words 0..7 at `T + 1`.
    pub fn word_accesses(&self, last: &[u64; 16]) -> Vec<(u64, u64, u64, u64)> {
        let words = self.block.words();
        let out = feed_forward(&self.block.h, last);
        let mut v = Vec::with_capacity(27);
        for (i, &w) in words.iter().enumerate().skip(8) {
            v.push((self.ptr + 8 * i as u64, self.timestamp, w, w));
        }
        for (i, (&old, &new)) in self.block.h.iter().zip(&out).enumerate() {
            v.push((self.ptr + 8 * i as u64, self.timestamp + 1, old, new));
        }
        v
    }
}

/// `h ⊕ v[0..8] ⊕ v[8..16]`.
pub fn feed_forward(h: &[u64; 8], last: &[u64; 16]) -> [u64; 8] {
    executor::blake2::finish(h, last)
}

/// The rows the calls `ops` lay out, cut at `cut` round rows a table: each
/// call's vector after its last round, and each round table's spans (a span
/// a call or a part of one), the vector at each table's first row computed
/// in one pass of the call's rounds.
#[derive(Default)]
pub struct Plan {
    pub ops: Vec<Blake2bOperation>,
    pub lasts: Vec<[u64; 16]>,
    pub tables: Vec<Vec<Span>>,
}

/// Host bytes a packed BLAKE2B_ROUND row is charged: 1024. The line through
/// the first two readings (box, 12-13, LAMBDA_VM_TRACE=memlog: the base's
/// host peak 38.91 GiB at 7,995,392 rows and 59.59 GiB at 32,014,336) has a
/// slope of 924, the packed row alone 867 (667 one-byte columns and 50
/// four-byte ones); the resident set MEASURED at the high end sits above that
/// line (77.6 GiB at 47.94 M rounds, 88.3 GiB at 60 M, against 73.3 and 83.7
/// at 925 a row), so the charge is the slope that covers both with
/// [`BASE_BYTES`]: 77.7 and 89.2 GiB.
pub const ROW_BYTES: u64 = 1024;

/// Host bytes a BLAKE2B_ROUND row is charged when the builder keeps the
/// table wide (no `StreamSkip::pack`): eight bytes a cell, and what
/// [`ROW_BYTES`] charges a packed row past its 867 bytes. DERIVED from the
/// trace's width; no wide run was measured.
pub const WIDE_ROW_BYTES: u64 = 8 * super::blake2b_round::WIDTH as u64 + (ROW_BYTES - 867);

/// Host bytes the base proof holds besides its round rows: MEASURED 32.0 GiB
/// (box, 12-13, LAMBDA_VM_TRACE=memlog, one card, 178.7 GiB cgroup: the
/// intercept of the host peak's line through 38.91 GiB at 7,995,392 rows and
/// 59.59 GiB at 32,014,336, i.e. the pinned pool's 30 GiB and the rest of the
/// base). A machine under 112 GiB gets a smaller pool (math_cuda's
/// `default_pool_gib`), but the base's tables then live in pageable memory
/// instead: the constant is kept for every machine.
pub const BASE_BYTES: u64 = 32 << 30;

/// Rounds from which a block's round tables (1 GiB packed, [`ROW_BYTES`] a
/// row) admit with the pages a resident prover kept returned first
/// ([`crate::alloc_purge::purge_kept_before_admission`]): 2^20.
pub const KEPT_PAGES_ROUNDS: u64 = 1 << 20;

/// Whether a block of `rounds` BLAKE2B rounds returns kept pages before its
/// admission ([`KEPT_PAGES_ROUNDS`]).
pub fn purges_kept_pages(rounds: u64) -> bool {
    rounds >= KEPT_PAGES_ROUNDS
}

/// The round tables as the builder keeps them until their groups open, and
/// what the process holds when it asks: what [`admit`] charges.
#[derive(Clone, Copy, Debug)]
pub struct Kept {
    /// Rows a table is cut at (`StreamSkip::blake2b_round_cut`); a table is
    /// charged at its padded height, the next power of two.
    pub cut: usize,
    /// Whether the builder packs each table as it is generated
    /// (`StreamSkip::pack`); else it stays at eight bytes a cell.
    pub packed: bool,
    /// The process's held bytes now (`block_whir::held_bytes_after`): a resident
    /// coordinator's caches make it more than a fresh process's.
    pub held: u64,
}

impl Kept {
    /// The production build's: packed tables at the 2^18 cut, a fresh
    /// process.
    pub const PACKED: Self = Self {
        cut: ROUND_CUT_ROWS,
        packed: true,
        held: 0,
    };
}

/// Refuses, by name, a run whose round tables, kept on the host until their
/// groups open, would pass what the base leaves of `target` bytes (stage 1
/// keeps them all). The tables are charged as `kept` holds them: every table
/// at its padded height, a row at [`ROW_BYTES`] packed or [`WIDE_ROW_BYTES`]
/// wide. The base is the larger of [`BASE_BYTES`] and what the process
/// already holds (`kept.held`): a resident coordinator that holds more than a
/// fresh process's base is refused by name where it would have run out of
/// memory. A run with no rounds is always admitted.
pub fn admit(rounds: u64, kept: Kept, target: u64) -> Result<(), crate::Error> {
    if rounds == 0 {
        return Ok(());
    }
    let cut = kept.cut.max(1) as u64;
    let height = cut.next_power_of_two().max(4);
    let tables = rounds.div_ceil(cut);
    let (row, form) = if kept.packed {
        (ROW_BYTES, "")
    } else {
        (WIDE_ROW_BYTES, " kept wide")
    };
    let bytes = tables.saturating_mul(height).saturating_mul(row);
    let base = BASE_BYTES.max(kept.held);
    let room = target.saturating_sub(base);
    if bytes > room {
        let gib = |b: u64| b as f64 / f64::from(1u32 << 30);
        return Err(crate::Error::Prover(format!(
            "BLAKE2B_ROUND: {rounds} rounds make {tables} tables of 2^{} rows{form}, about {:.1} \
             GiB kept on the host until their groups open, over the {:.1} GiB the base proof's {:.1} GiB \
             leaves of the host's memory target of {:.1} GiB (LAMBDA_VM_BLOCK_MEMORY_TARGET_GIB); this \
             build does not regenerate them",
            height.trailing_zeros(),
            gib(bytes),
            gib(room),
            gib(base),
            gib(target),
        )));
    }
    Ok(())
}

/// The rounds the calls `ops` make: the BLAKE2B_ROUND rows.
pub fn round_count(ops: &[Blake2bOperation]) -> u64 {
    ops.iter().map(|op| u64::from(op.block.rounds)).sum()
}

impl Plan {
    /// Every BITWISE lookup of the call rows `calls` into `h`.
    pub(crate) fn count_calls(
        &self,
        calls: std::ops::Range<usize>,
        h: &mut super::bitwise::BitwiseHistogram,
    ) {
        for k in calls {
            call_lookups(&self.ops[k], &self.lasts[k], |xor, x, y| {
                h.bump(lookup(xor, x, y))
            });
        }
    }

    /// Every BITWISE lookup of round table `table`'s rows into `h`: its
    /// rounds run again from each span's first vector.
    pub(crate) fn count_rounds(&self, table: usize, h: &mut super::bitwise::BitwiseHistogram) {
        for span in &self.tables[table] {
            let mut v = span.v;
            for k in 0..span.count {
                v = super::blake2b_round::round_lookups(
                    &v,
                    span.first + k,
                    &span.m,
                    |xor, x, y| h.bump(lookup(xor, x, y)),
                );
            }
        }
    }
}

/// A `(is_xor, x, y)` lookup as BITWISE's operation.
fn lookup(xor: bool, x: u8, y: u8) -> super::bitwise::BitwiseOperation {
    use super::bitwise::{BitwiseOperation as Op, BitwiseOperationType as Ty};
    if xor {
        Op::byte_op(Ty::ByteAluXor, x, y)
    } else {
        Op::byte_op(Ty::AreBytes, x, y)
    }
}

/// [`Plan`] of `ops` at `cut` rounds a table.
pub fn plan(ops: &[Blake2bOperation], cut: u64) -> Plan {
    assert!(cut > 0);
    let mut lasts = Vec::with_capacity(ops.len());
    let mut tables: Vec<Vec<Span>> = Vec::new();
    let mut row = 0u64;
    for op in ops {
        let rounds = u64::from(op.block.rounds);
        let m = op.block.m;
        let mut v = op.block.v0();
        let mut k = 0u64;
        while k < rounds {
            let table = (row / cut) as usize;
            let count = (cut - row % cut).min(rounds - k);
            if tables.len() <= table {
                tables.resize_with(table + 1, Vec::new);
            }
            tables[table].push(Span {
                t: op.timestamp,
                first: k,
                count,
                v,
                m,
            });
            v = rounds_from(v, &m, k, count);
            k += count;
            row += count;
        }
        lasts.push(v);
    }
    Plan {
        ops: ops.to_vec(),
        lasts,
        tables,
    }
}

fn put_bytes(r: &mut [u64], c: usize, words: &[u64]) {
    for (i, w) in words.iter().enumerate() {
        for k in 0..8 {
            r[c + 8 * i + k] = (w >> (8 * k)) & 0xff;
        }
    }
}

/// One call's row: `op` and the vector after its last round.
pub fn fill_row(r: &mut [u64], op: &Blake2bOperation, last: &[u64; 16]) {
    let b = &op.block;
    r[A] = 1;
    r[TS] = op.timestamp;
    r[PTR] = op.ptr & 0xffff_ffff;
    r[PTR + 1] = op.ptr >> 32;
    put_bytes(r, H, &b.h);
    put_bytes(r, M, &b.m);
    put_bytes(r, TC, &b.t);
    for k in 0..4 {
        r[R + k] = u64::from((b.rounds >> (8 * k)) & 0xff);
    }
    r[FF] = u64::from(b.f);
    put_bytes(r, TX, &[b.t[0] ^ IV[4], b.t[1] ^ IV[5]]);
    r[JR] = u64::from(b.rounds % 10);
    put_bytes(r, LAST, last);
    let x1: [u64; 8] = std::array::from_fn(|i| b.h[i] ^ last[i]);
    put_bytes(r, X1, &x1);
    let out: [u64; 8] = std::array::from_fn(|i| x1[i] ^ last[i + 8]);
    put_bytes(r, OUT, &out);
}

/// The BLAKE2B trace of `ops` (each with the vector after its last round), one
/// row a call, then zero rows to a power of two of at least four.
pub fn generate(ops: &[Blake2bOperation], lasts: &[[u64; 16]]) -> TraceTable<F, E> {
    assert_eq!(ops.len(), lasts.len(), "a vector a call");
    let mut rows = TraceRows::new(ops.len(), WIDTH);
    for (op, last) in ops.iter().zip(lasts) {
        rows.push(|r| fill_row(r, op, last));
    }
    rows.finish()
}

/// Every BITWISE lookup of one call's row, as `(is_xor, x, y)`: 66 byte
/// pairs (`M`, `R`) and 144 XORs (`TX`, `X1`, `OUT`).
pub fn call_lookups(op: &Blake2bOperation, last: &[u64; 16], mut f: impl FnMut(bool, u8, u8)) {
    let b = &op.block;
    let bytes = |w: u64| w.to_le_bytes();
    for w in b.m {
        let x = bytes(w);
        for p in x.chunks_exact(2) {
            f(false, p[0], p[1]);
        }
    }
    let r = b.rounds.to_le_bytes();
    f(false, r[0], r[1]);
    f(false, r[2], r[3]);
    let mut xor = |x: u64, y: u64| {
        for (p, q) in bytes(x).into_iter().zip(bytes(y)) {
            f(true, p, q);
        }
    };
    xor(b.t[0], IV[4]);
    xor(b.t[1], IV[5]);
    for (&h, &l) in b.h.iter().zip(&last[..8]) {
        xor(h, l);
    }
    for ((&h, &l), &u) in b.h.iter().zip(&last[..8]).zip(&last[8..]) {
        xor(h ^ l, u);
    }
}

// ---- the interactions ----

fn mu() -> Multiplicity {
    Multiplicity::Column(A)
}

/// `column + k`.
fn plus(column: usize, k: i64) -> BusValue {
    if k == 0 {
        col(column)
    } else {
        lin(vec![(column, 1)], k)
    }
}

/// A read of register `reg` at `T`, its value the two columns at `value`
/// (MEMW's register tuple, as SHA256's row reads its pointers).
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

/// The key of word `i` of the block.
fn key(i: usize) -> [BusValue; 2] {
    [plus(PTR, 8 * i as i64), col(PTR + 1)]
}

/// The halves of a constant word.
fn constant_word(w: u64) -> [BusValue; 2] {
    [
        BusValue::constant(w & 0xffff_ffff),
        BusValue::constant(w >> 32),
    ]
}

/// The halves of `IV[6]` inverted when `F`: `iv + F·(2^32 − 1 − 2 iv)`.
fn flagged_iv6() -> [BusValue; 2] {
    let half = |iv: u64| lin(vec![(FF, 0xffff_ffff - 2 * iv as i64)], iv as i64);
    [half(IV[6] & 0xffff_ffff), half(IV[6] >> 32)]
}

/// The halves of the 16 words of bytes at `c`.
fn words_at(c: usize, n: usize) -> Vec<BusValue> {
    (0..n).flat_map(|i| word_at(c + 8 * i)).collect()
}

/// BLAKE2B's 241 interactions (module docs).
pub fn bus_interactions() -> Vec<BusInteraction> {
    let mut v = Vec::with_capacity(NUM_INTERACTIONS);
    v.push(recv(
        BusId::Ecall,
        A,
        vec![
            col(TS),
            BusValue::constant(0),
            BusValue::constant(BLAKE2B_SYSCALL_NUMBER & 0xffff_ffff),
            BusValue::constant(BLAKE2B_SYSCALL_NUMBER >> 32),
        ],
    ));
    v.push(register_read(REGISTER, PTR));
    // Words 8..26 read at T: m, t, then the rounds and f.
    for i in 8..27 {
        let word = match i {
            8..24 => word_at(M + 8 * (i - 8)),
            24 | 25 => word_at(TC + 8 * (i - 24)),
            _ => [word_of_bytes(&[R, R + 1, R + 2, R + 3]), col(FF)],
        };
        v.push(BusInteraction::sender(
            BusId::MemWordMsg,
            mu(),
            access_message(key(i), col(TS), word.clone(), word),
        ));
    }
    // h replaced by the result at T + 1.
    for i in 0..8 {
        v.push(BusInteraction::sender(
            BusId::MemWordMsg,
            mu(),
            access_message(
                key(i),
                plus(TS, H_AT),
                word_at(H + 8 * i),
                word_at(OUT + 8 * i),
            ),
        ));
    }
    let checked: Vec<usize> = (M..M + 128).chain(R..R + 4).collect();
    v.extend(byte_pair_checks(&checked, mu()));
    let xor = |x: BusValue, y: BusValue, z: usize| {
        send(
            BusId::ByteAlu,
            A,
            vec![BusValue::constant(alu_op::XOR as u64), x, y, col(z)],
        )
    };
    for i in 0..2 {
        for k in 0..8 {
            let iv = (IV[4 + i] >> (8 * k)) & 0xff;
            v.push(xor(
                col(TC + 8 * i + k),
                BusValue::constant(iv),
                TX + 8 * i + k,
            ));
        }
    }
    for k in 0..64 {
        v.push(xor(col(H + k), col(LAST + k), X1 + k));
    }
    for k in 0..64 {
        v.push(xor(col(X1 + k), col(LAST + 64 + k), OUT + k));
    }
    // The chain's start and end.
    let mut start = vec![col(TS), BusValue::constant(0), BusValue::constant(0)];
    start.extend(words_at(H, 8));
    for &iv in &IV[..4] {
        start.extend(constant_word(iv));
    }
    start.extend(words_at(TX, 2));
    start.extend(flagged_iv6());
    start.extend(constant_word(IV[7]));
    start.extend(words_at(M, 16));
    v.push(send(BusId::Blake2bChain, A, start));
    let mut end = vec![col(TS), word_of_bytes(&[R, R + 1, R + 2, R + 3]), col(JR)];
    end.extend(words_at(LAST, 16));
    end.extend(words_at(M, 16));
    v.push(recv(BusId::Blake2bChain, A, end));
    debug_assert_eq!(v.len(), NUM_INTERACTIONS);
    v
}

#[derive(Clone, Copy)]
pub struct Constraints;

impl ConstraintSet<F, E> for Constraints {
    fn eval<B: ConstraintBuilder<F, E>>(&self, b: &mut B) {
        for (id, c) in [A, FF].into_iter().enumerate() {
            let x = b.main(0, c);
            let e = x.clone() * (x - b.const_base(1));
            b.emit_base(id, e);
        }
    }
}

/// The BLAKE2B AIR.
pub fn air(
    options: &stark::proof::options::ProofOptions,
) -> crate::table_airs::ConcreteVmAir<Constraints> {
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
