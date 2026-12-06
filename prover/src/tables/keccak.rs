//! The Keccak-256 sponge KECCAK_W (`super::keccak_w`) proves: the call's rows
//! ([`KeccakOperation`], [`sponge_ops`]), the row cap the counting argument needs
//! ([`SPONGE_MAX_ROWS`]) and the sponge rules ([`emit_sponge_rules`]).
//!
//! The FULL and PART selectors form a byte prefix and gate memory reads; KECCAK_W's placement
//! writes the MSG cells past the input as zero ([`emit_sponge_rules`]). The first gap inserts 0x01
//! and LAST inserts 0x80 on byte 135, combining when both land there. Thus the XOR absorbs exactly
//! the padded input.
//!
//! The high length word is zero. COUNT drops by 136, and the last row's mask has COUNT bytes, at
//! most 135. Both block and STARK table height caps keep the chain below [`SPONGE_MAX_ROWS`]. This
//! keeps the count difference in integer range and the index from wrapping. Without that bound,
//! field wrap could change the chain length or reuse a round key.

use executor::vm::instruction::execution::KECCAK256_RATE_BYTES;
use stark::constraints::builder::ConstraintBuilder;

use super::is_wh::IsWhKey;
use super::types::{GoldilocksExtension, GoldilocksField};

/// Bytes of a block (the rate).
pub const RATE: usize = 136;
/// Lanes of a block.
pub const RATE_LANES: usize = 17;

// =========================================================================
// Operation struct
// =========================================================================

/// One KECCAK row: one permutation.
///
/// `timestamp` is the row's Keccak-bus key as a `DWordWL`: the ecall's
/// timestamp for a permute row, `T | j << 32` for block `j` of a Keccak-256
/// call at `T` (`TIMESTAMP_0 = T`, `TIMESTAMP_1 = j`). The round chip's rows are
/// built from the same field, so they carry the same key.
#[derive(Debug, Clone)]
pub struct KeccakOperation {
    pub timestamp: u64,
    /// The state address of a permute row; 0 on a sponge row.
    pub state_addr: u64,
    pub input: [u64; 25],
    pub output: [u64; 25],
    /// `Some` on a sponge row (block of a `keccak256` call).
    pub sponge: Option<SpongeRow>,
}

/// What a sponge row holds beyond the permutation.
#[derive(Debug, Clone)]
pub struct SpongeRow {
    /// Address of this row's block (`ptr + 136·j`).
    pub src: u64,
    /// Digest address (`x12`).
    pub out: u64,
    /// Input bytes left before this block (`len − 136·j`).
    pub count: u64,
    pub first: bool,
    pub last: bool,
    /// The block's input bytes, zero past the input.
    pub msg: [u8; 136],
    /// The read mask `s`: `s[i]` = byte `i` of the block is input and read. All
    /// 136 on a row that is not the last, the first `count` on the last.
    pub mask: [bool; 136],
    /// Under the word memory format, the block's words as the walk read them
    /// (`tables::keccak_w`); `None` under any other.
    pub words: Option<Box<super::keccak_w::SpongeWords>>,
}

impl SpongeRow {
    /// The read mask of a block holding `taken` input bytes.
    pub fn prefix(taken: usize) -> [bool; 136] {
        std::array::from_fn(|i| i < taken)
    }

    /// Input bytes the block reads.
    pub fn taken(&self) -> usize {
        self.mask.iter().filter(|&&s| s).count()
    }

    /// `FULL[k]`: the whole lane is read as one access.
    pub fn full(&self, lane: usize) -> bool {
        self.mask[8 * lane..8 * lane + 8].iter().all(|&s| s)
    }

    /// `PART[k][b]`: byte `b < 7` of lane `k` is read alone (the lane is not whole).
    pub fn part(&self, lane: usize, byte: usize) -> bool {
        !self.full(lane) && self.mask[8 * lane + byte]
    }

    /// The padded block, the chip's linear form `m'_i = msg_i + s_{i−1} − s_i
    /// + [i = 135]·0x80·last` (`s_{−1} = 1`): on a prefix mask, the input bytes,
    /// then on the last row `0x01` right after them and `0x80` on byte 135.
    pub fn padded(&self) -> [u8; 136] {
        std::array::from_fn(|i| {
            let before = if i == 0 { true } else { self.mask[i - 1] };
            let mut v = i32::from(self.msg[i]) + i32::from(before) - i32::from(self.mask[i]);
            if i == RATE - 1 && self.last {
                v += 0x80;
            }
            v as u8
        })
    }
}

impl KeccakOperation {
    /// The previous permutation's output rate on a sponge row: this row's input
    /// with the padded block XORed back out (zero on the first row).
    pub fn sponge_prev(&self, sponge: &SpongeRow) -> [u8; 136] {
        let padded = sponge.padded();
        std::array::from_fn(|i| ((self.input[i / 8] >> (8 * (i % 8))) as u8) ^ padded[i])
    }
}

/// The KECCAK rows of one `keccak256` call at timestamp `t` over `input`, at
/// `ptr` with the digest at `out`: one per permutation, from the executor's own
/// [`executor::vm::instruction::execution::keccak256_permutations`].
pub fn sponge_ops(t: u64, ptr: u64, out: u64, input: &[u8]) -> Vec<KeccakOperation> {
    use executor::vm::instruction::execution::keccak256_permutations;
    let rate = KECCAK256_RATE_BYTES as usize;
    let perms = keccak256_permutations(input);
    let n = perms.len();
    perms
        .into_iter()
        .enumerate()
        .map(|(j, (start, end))| {
            let begin = j * rate;
            let take = input.len().saturating_sub(begin).min(rate);
            let mut msg = [0u8; 136];
            msg[..take].copy_from_slice(&input[begin..begin + take]);
            KeccakOperation {
                timestamp: t | ((j as u64) << 32),
                state_addr: 0,
                input: start,
                output: end,
                sponge: Some(SpongeRow {
                    src: ptr.wrapping_add((j * rate) as u64),
                    out,
                    count: (input.len() - begin) as u64,
                    first: j == 0,
                    last: j + 1 == n,
                    msg,
                    mask: SpongeRow::prefix(take),
                    words: None,
                }),
            }
        })
        .collect()
}

/// The `IS_WH` sends of the KECCAK table: one per lane of every permute row, the top
/// 48 bits of `state_ptr[lane] = state_addr + 8·lane` (`keccak:c:range_state_ptr`).
pub fn is_wh_keys(ops: &[KeccakOperation]) -> impl Iterator<Item = IsWhKey> + '_ {
    ops.iter().filter(|op| op.sponge.is_none()).flat_map(|op| {
        (0..25u64).map(move |lane_idx| {
            let ptr = op
                .state_addr
                .checked_add(lane_idx * 8)
                .expect("keccak state address range must be validated by the executor");
            IsWhKey::of_dword(ptr)
        })
    })
}

/// The most KECCAK rows one proof may hold for the sponge mode's counting
/// argument (module docs): with `N` rows, `len − 136·J` stays in
/// `(−136·N, 2^32)`, which must not reach `p ≈ 2^64`; and the block index must
/// not wrap. 2^40 leaves a margin of 2^16 over what either needs. A cap that
/// lets one proof hold more KECCAK rows has to stay under this; `block_whir`
/// asserts its own at compile time.
pub const SPONGE_MAX_ROWS: u128 = 1 << 40;

// The sponge's round-chip key is `(T, j)`: the block index `j` sits where a
// permute row's key carries its timestamp's high word. The two kinds of key
// cannot meet only because every CPU timestamp has a high word of 0, which the
// CPU's row cap gives (the last row's last slot is `4·MAX_CPU_ROWS + 3`). With a
// clock past 2^32, a permute call at `T + j·2^32` would share the key of block
// `j` of a keccak256 call at `T`, and the two could swap round-chip replies (a
// free digest). Raising the cap past this bound needs the key changed first.
const _: () = assert!(
    super::cpu::TIMESTAMP_STRIDE * super::cpu::MAX_CPU_ROWS + (super::cpu::TIMESTAMP_STRIDE - 1)
        < 1u64 << 32,
    "a CPU timestamp would reach 2^32: the keccak256 sponge's round-chip keys (T, block index) \
     would no longer be distinct from the permute call's (T, high word)"
);

/// The sponge mode's checks by what they stop, so a test can leave one out and
/// show the forgery it stops then passes (`keccak_w_tests`). Outside the tests
/// [`dropped`] is always `false`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SpongeCheck {
    /// `(FIRST + LAST)(1 − MU_S) = 0` (idx 57).
    FlagsOnSponge,
    /// `FULL`, `PART` bits.
    MaskBits,
    /// `FULL_k · PART_{k,b} = 0`.
    OneRead,
    /// The mask is a prefix.
    Prefix,
    /// No read off a sponge row.
    ReadsOnSponge,
    /// A row that is not last reads a whole block.
    FullUnlessLast,
    /// The last block holds at most 135 bytes.
    LastNotFull,
    /// The last block holds exactly `COUNT` bytes.
    CountOnLast,
    /// The first row is block 0.
    FirstBlock,
    /// The first row starts from the zero state.
    FirstState,
    /// `SRC_END` and `OUT_END` hold the addresses' ends; `SRC_END + 1` is also
    /// the next block's address on the link.
    AddressHalves,
}

#[cfg(test)]
thread_local! {
    /// The checks a test leaves out ([`SpongeCheck`]), one bit each; set
    /// through [`leave_out`].
    pub(crate) static DROPPED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Whether a test left `check` out; never outside the tests.
#[inline(always)]
pub(crate) fn dropped(check: SpongeCheck) -> bool {
    #[cfg(test)]
    {
        let bits = DROPPED.with(|d| d.get());
        bits & (1 << check as u32) != 0
    }
    #[cfg(not(test))]
    {
        let _ = check;
        false
    }
}

/// Leaves `checks` out on this thread until the next call (an empty slice puts
/// every check back).
#[cfg(test)]
pub(crate) fn leave_out(checks: &[SpongeCheck]) {
    let bits = checks.iter().fold(0u32, |a, c| a | (1 << *c as u32));
    DROPPED.with(|d| d.set(bits));
}

/// Recomputes a call's permutations from its rows' masks and messages, starting
/// from `start`: a test's forgery made consistent with the round chip.
#[cfg(test)]
pub(crate) fn rechain(rows: &mut [KeccakOperation], start: [u64; 25]) {
    use executor::vm::instruction::execution::keccak_f1600;
    let mut state = start;
    for row in rows {
        let padded = row.sponge.as_ref().expect("a sponge row").padded();
        for (lane, chunk) in state.iter_mut().zip(padded.chunks_exact(8)) {
            *lane ^= u64::from_le_bytes(chunk.try_into().expect("8 bytes"));
        }
        row.input = state;
        keccak_f1600(&mut state);
        row.output = state;
    }
}

/// The columns the sponge rules read ([`emit_sponge_rules`]): KECCAK_W's
/// (`tables::keccak_w`).
pub(crate) struct SpongeColumns {
    /// The column that marks a sponge row: KECCAK_W's `MU`.
    pub sponge: usize,
    pub first: usize,
    pub last: usize,
    pub count: usize,
    pub timestamp_1: usize,
    pub src_lo: usize,
    pub src_end: usize,
    pub out_lo: usize,
    pub out_end: usize,
    /// The first of the 136 `PREV`, 17 `FULL`, 17 × 7 `PART` (lane-major)
    /// and 200 permutation input columns.
    pub prev: usize,
    pub full: usize,
    pub part: usize,
    pub input_state: usize,
}

/// The sponge mode's rules, from constraint `*idx` on: the mask's bits and one
/// read a byte, the prefix, no read off a sponge row, whole blocks but the
/// last, the last below 136 bytes and `COUNT` of them, the first row block 0
/// from the zero state, and `SRC_END`, `OUT_END` the ends' halves. Bytes past
/// the input are 0 by KECCAK_W's placement, which writes `MSG_i = s_i · …`.
/// `halves(b, start)` reads two 16-bit halves from `start` as a word. Each rule
/// names its check, so a test can leave it out ([`leave_out`]); outside the
/// tests none is ever left out.
pub(crate) fn emit_sponge_rules<B: ConstraintBuilder<GoldilocksField, GoldilocksExtension>>(
    b: &mut B,
    c: &SpongeColumns,
    idx: &mut usize,
    halves: impl Fn(&B, usize) -> B::Expr,
) {
    let mut emit = |b: &mut B, check: SpongeCheck, e: B::Expr| {
        let e = if dropped(check) { b.zero() } else { e };
        b.emit_base(*idx, e);
        *idx += 1;
    };
    let sponge = b.main(0, c.sponge);
    let first = b.main(0, c.first);
    let last = b.main(0, c.last);
    let full = |lane: usize| c.full + lane;
    let part = |lane: usize, byte: usize| c.part + lane * 7 + byte;

    // FULL_k, PART_{k,b} bits.
    for lane in 0..RATE_LANES {
        let f = b.main(0, full(lane));
        let e = f.clone() * (b.one() - f);
        emit(b, SpongeCheck::MaskBits, e);
        for byte in 0..7 {
            let p = b.main(0, part(lane, byte));
            let e = p.clone() * (b.one() - p);
            emit(b, SpongeCheck::MaskBits, e);
        }
    }
    // FULL_k · PART_{k,b} = 0: each s_i is a bit.
    for lane in 0..RATE_LANES {
        for byte in 0..7 {
            let f = b.main(0, full(lane));
            let p = b.main(0, part(lane, byte));
            emit(b, SpongeCheck::OneRead, f * p);
        }
    }
    // s_i as an expression.
    let s = |b: &B, i: usize| -> B::Expr {
        let (lane, byte) = (i / 8, i % 8);
        let f = b.main(0, full(lane));
        if byte < 7 {
            f + b.main(0, part(lane, byte))
        } else {
            f
        }
    };
    // Prefix: (1 − s_i) · s_{i+1} = 0.
    for i in 0..RATE - 1 {
        let e = (b.one() - s(b, i)) * s(b, i + 1);
        emit(b, SpongeCheck::Prefix, e);
    }
    // No read off a sponge row: (1 − sponge) · s_0 = 0.
    let e = (b.one() - sponge.clone()) * s(b, 0);
    emit(b, SpongeCheck::ReadsOnSponge, e);
    // A row that is not last reads a whole block: (sponge − LAST)(1 − FULL_16).
    let full_last = b.main(0, full(RATE_LANES - 1));
    let e = (sponge.clone() - last.clone()) * (b.one() - full_last.clone());
    emit(b, SpongeCheck::FullUnlessLast, e);
    // The last block holds at most 135 input bytes: LAST · FULL_16 = 0.
    emit(b, SpongeCheck::LastNotFull, last.clone() * full_last);
    // The last block holds exactly COUNT bytes: LAST · (COUNT − Σ s_i) = 0.
    let mut taken = b.zero();
    for i in 0..RATE {
        taken = taken + s(b, i);
    }
    let count = b.main(0, c.count);
    emit(b, SpongeCheck::CountOnLast, last.clone() * (count - taken));
    // The first row is block 0 and starts from the zero state.
    let e = first.clone() * b.main(0, c.timestamp_1);
    emit(b, SpongeCheck::FirstBlock, e);
    for i in 0..RATE {
        let e = first.clone() * b.main(0, c.prev + i);
        emit(b, SpongeCheck::FirstState, e);
    }
    for i in RATE..200 {
        let e = first.clone() * b.main(0, c.input_state + i);
        emit(b, SpongeCheck::FirstState, e);
    }
    // SRC_LO + 135 and OUT_LO + 31 as halves (each half range-checked).
    // SRC_END + 1 is also the next block's address on the link, so this
    // equation is load-bearing at any address, not only near 2^32.
    let e = sponge * (b.main(0, c.src_lo) + b.const_base(135) - halves(b, c.src_end));
    emit(b, SpongeCheck::AddressHalves, e);
    let e = last * (b.main(0, c.out_lo) + b.const_base(31) - halves(b, c.out_end));
    emit(b, SpongeCheck::AddressHalves, e);
}
