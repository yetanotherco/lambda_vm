//! Execute the straight-line LFM program against write-once memory and supplied arenas. Record
//! per-chip witness values. The preprocessed program supplies addresses, selectors and
//! multiplicities. Check duplicate writes and early reads independently of compiler admission.

use std::time::Instant;

use math::field::traits::IsPrimeField;

use crate::tables::types::{FE, FEE, GoldilocksField};

use super::b3l::B3lValues;
use super::blake3_chip::Blake3Values;
use super::compiler::{LfmColumnGroups, LfmProgram};
use super::exec_schedule::{self, LevelSchedule};
use super::hash::{HASH_STATE_FELTS, LfmHasher};
use super::instr::{Addr, ArenaId, BaseOp, ExtOp, HashMode, Instr, KeccakMode};
use super::word::{LfmWord, base_word, ext_word};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LfmExecError {
    DoubleWrite(u64),
    ReadBeforeWrite(u64),
    /// `x / 0` with `x ≠ 0` — this is also how a failed assertion surfaces.
    DivByZero {
        addr: u64,
    },
    NonBooleanBit(u64),
    /// A base-typed read found nonzero lanes 1–3 (the bus token would not
    /// match any base write, so the AIR-side program would be unprovable).
    NotBaseWord(u64),
    /// An ext-typed read found a nonzero lane 3.
    NotExtWord(u64),
    /// A Keccak or BLAKE3 input lane exceeds `u32`. The hash chips' BITWISE-bound recompositions
    /// would reject it.
    NotU32Half {
        addr: u64,
        lane: usize,
    },
    /// A `KeccakF` input word's unused top lane (the state is 50 halves in 52
    /// slots) was nonzero; the bus pins those slots to zero as tuple constants.
    KeccakSpareLaneNonZero {
        addr: u64,
        lane: usize,
    },
    ArenaCountMismatch {
        expected: usize,
        found: usize,
    },
    ArenaLenMismatch {
        arena: u32,
        expected: u32,
        found: usize,
    },
    ArenaOutOfBounds {
        arena: u32,
        index: u32,
    },
    /// The selected hasher rejected the hash mode or input representation through
    /// `LfmHasher::admits`.
    HasherRejected(&'static str),
    /// A cap read's handle names no cap table executed before it (`tag`).
    NoCapTable(u64),
    /// A cap read's index has no node in its table: the lookup has no row to
    /// match, so the program would be unprovable.
    CapIndexOutOfRange {
        tag: u64,
        index: u64,
    },
    Internal(&'static str),
}

// `BaluRow`, `XaluRow` and `SelectRow` use `repr(C)` and preserve the chips' value-column order for
// row-major trace reads.

#[repr(C)]
#[derive(Debug, Clone)]
pub struct BaluRow {
    pub a: FE,
    pub b: FE,
    pub c: FE,
    pub out: FE,
}

#[repr(C)]
#[derive(Debug, Clone)]
pub struct XaluRow {
    pub a: [FE; 3],
    pub b: [FE; 3],
    pub c: [FE; 3],
    pub out: [FE; 3],
}

#[repr(C)]
#[derive(Debug, Clone)]
pub struct SelectRow {
    pub bit: FE,
    pub in_l: LfmWord,
    pub in_r: LfmWord,
    pub out_l: LfmWord,
    pub out_r: LfmWord,
}

const _: () = {
    use std::mem::{align_of, offset_of, size_of};
    assert!(size_of::<FE>() == 8 && align_of::<FE>() == 8);
    assert!(size_of::<LfmWord>() == 32);
    assert!(size_of::<BaluRow>() == 4 * 8 && align_of::<BaluRow>() == 8);
    assert!(offset_of!(BaluRow, b) == 8);
    assert!(offset_of!(BaluRow, c) == 16);
    assert!(offset_of!(BaluRow, out) == 24);
    assert!(size_of::<XaluRow>() == 12 * 8 && align_of::<XaluRow>() == 8);
    assert!(offset_of!(XaluRow, b) == 3 * 8);
    assert!(offset_of!(XaluRow, c) == 6 * 8);
    assert!(offset_of!(XaluRow, out) == 9 * 8);
    assert!(size_of::<SelectRow>() == 17 * 8 && align_of::<SelectRow>() == 8);
    assert!(offset_of!(SelectRow, in_l) == 8);
    assert!(offset_of!(SelectRow, in_r) == 5 * 8);
    assert!(offset_of!(SelectRow, out_l) == 9 * 8);
    assert!(offset_of!(SelectRow, out_r) == 13 * 8);
};

/// One `Instr::CapRead` row's values: the handle's tag, the index, the word
/// read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CapReadRow {
    pub tag: FE,
    pub index: FE,
    pub out: LfmWord,
}

/// One `Instr::Mux` row's values: the bit, both arms, the chosen one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MuxRow {
    pub bit: FE,
    pub in_l: LfmWord,
    pub in_r: LfmWord,
    pub out: LfmWord,
}

#[derive(Debug, Clone)]
pub struct BitDecRow {
    /// All 64 bit values, low-to-high (constrained witness columns).
    pub bits: [FE; 64],
    /// The canonicity gadget's witnesses: `z` = "top 32 bits all ones",
    /// `ginv` = inverse of `(2^32 − 1) − top` when that is nonzero.
    pub z: FE,
    pub ginv: FE,
}

#[derive(Debug, Clone)]
pub struct HashRow {
    /// The 12 input columns: full state for `Permute`; `[a ‖ b ‖ 0⁴]` for the
    /// two-to-one modes (lanes 8–11 are unconstrained on those rows — the AIR
    /// injects the IV there via the mode selector).
    pub ins: [FE; HASH_STATE_FELTS],
    /// The full permuted state.
    pub outs: [FE; HASH_STATE_FELTS],
}

/// One width-16 `LFM_HASH` row (`Instr::Hash16`): the sixteen lanes read and
/// the sixteen the permutation returns.
#[derive(Debug, Clone)]
pub struct Hash16Row {
    pub ins: [FE; 16],
    pub outs: [FE; 16],
}

/// One `LFM_KECCAK` row. The 400 byte columns are derived from these two
/// states; the tag is the row ordinal (`layout::keccak::tag_for_row`), so it is
/// not recorded here — it is program data, not witness.
#[derive(Debug, Clone)]
pub struct KeccakRow {
    pub mode: KeccakMode,
    /// The state as received from memory.
    pub state: [u64; 25],
    /// The 136-byte rate block as received (all zero on `Permute` rows, where
    /// the block columns are dead — nothing reads them).
    pub block: [u8; 136],
    /// What actually enters the permutation: `state` with `block` XORed into
    /// its rate region on absorb rows, `state` unchanged on permute rows.
    pub perm_in: [u64; 25],
    pub output: [u64; 25],
}

#[derive(Debug, Default)]
pub struct LfmRecords {
    pub num_consts: usize,
    pub balu: Vec<BaluRow>,
    pub xalu: Vec<XaluRow>,
    pub select: Vec<SelectRow>,
    pub bitdec: Vec<BitDecRow>,
    pub hash: Vec<HashRow>,
    /// The `LFM_HASH` rows of a width-16 program (`LfmProgram::hash16`); such a
    /// program's `hash` is empty, and every other program's `hash16` is.
    pub hash16: Vec<Hash16Row>,
    pub keccak: Vec<KeccakRow>,
    /// One `LFM_BLAKE3` row. Values only, like every other record: the chip's
    /// addresses and multiplicities are preprocessed program data.
    pub blake3: Vec<Blake3Values>,
    /// One word per Pack/Unpack row (the shared value columns).
    pub lanes: Vec<LfmWord>,
    pub hint: Vec<LfmWord>,
    pub public: Vec<LfmWord>,
    /// One `B3L_HEAD` row: a compression's chaining value and block. Values
    /// only; the mode, constants, addresses and read counts are the program's.
    pub b3l: Vec<B3lValues>,
    pub mux: Vec<MuxRow>,
    /// One `LEAN_CAP` row a cap node: the node's word as its cell held it,
    /// tables in program order. The reads' counts are the fill's.
    pub cap: Vec<LfmWord>,
    pub cap_read: Vec<CapReadRow>,
}

impl LfmRecords {
    /// Reserve each chip's exact witness length from `ColumnGroup::real_rows`. Each instruction of
    /// that chip contributes one record.
    fn with_capacity(groups: &LfmColumnGroups, hash16: bool) -> Self {
        let (narrow, wide) = if hash16 {
            (0, groups.hash.real_rows)
        } else {
            (groups.hash.real_rows, 0)
        };
        LfmRecords {
            num_consts: 0,
            balu: Vec::with_capacity(groups.balu.real_rows),
            xalu: Vec::with_capacity(groups.xalu.real_rows),
            select: Vec::with_capacity(groups.select.real_rows),
            bitdec: Vec::with_capacity(groups.bitdec.real_rows),
            hash: Vec::with_capacity(narrow),
            hash16: Vec::with_capacity(wide),
            keccak: Vec::with_capacity(groups.keccak.real_rows),
            blake3: Vec::with_capacity(groups.blake3.real_rows),
            lanes: Vec::with_capacity(groups.lanes.real_rows),
            hint: Vec::with_capacity(groups.hint.real_rows),
            public: Vec::with_capacity(groups.public.real_rows),
            b3l: Vec::with_capacity(groups.b3l.real_rows),
            mux: Vec::with_capacity(groups.mux.real_rows),
            cap: Vec::with_capacity(groups.cap.real_rows),
            cap_read: Vec::with_capacity(groups.cap_read.real_rows),
        }
    }
}

impl LfmRecords {
    /// Publish every slot the level walk wrote.
    ///
    /// # Safety
    ///
    /// Every row `0..real_rows` of every vector must already have been written
    /// through [`Sink::Slot`]. Three things establish that together, and the
    /// third is what makes it an observation rather than a hope:
    ///
    /// 1. the schedule hands out exactly one row per instruction, ascending from
    ///    zero per chip, and `ChipRows::assert_matches_census` fails the run
    ///    before anything executes unless those per-chip totals equal the
    ///    `real_rows` this function is about to set;
    /// 2. `every_instruction_is_scheduled_exactly_once` pins that the level
    ///    index lists every instruction once, so every row is reached;
    /// 3. `exec_identity_tests` READS every element of every record vector and
    ///    compares it to the serial reference's, so a slot that was never
    ///    written is a failing test rather than a quiet zero.
    ///
    /// The caller must also call this ONLY on the success path. It is invoked at
    /// exactly one place for that reason: any `?` before it drops zero-length
    /// vectors, which frees the buffer without reading a slot.
    unsafe fn commit_slots(&mut self, groups: &LfmColumnGroups, hash16: bool) {
        // A `set_len` past the capacity would be the one way to turn the
        // reasoning above into unsoundness, so it is checked rather than
        // reasoned about, in every build.
        macro_rules! commit {
            ($($v:ident),+ $(,)?) => {$(
                assert!(
                    self.$v.capacity() >= groups.$v.real_rows,
                    concat!("record slots for ", stringify!($v), " were not reserved"),
                );
                unsafe { self.$v.set_len(groups.$v.real_rows) };
            )+};
        }
        commit!(
            balu, xalu, select, bitdec, keccak, blake3, lanes, hint, public, b3l, mux, cap,
            cap_read
        );
        // `LFM_HASH`'s rows are one vector or the other, by the program's width.
        let rows = groups.hash.real_rows;
        if hash16 {
            assert!(
                self.hash16.capacity() >= rows,
                "record slots for hash16 were not reserved"
            );
            unsafe { self.hash16.set_len(rows) };
        } else {
            assert!(
                self.hash.capacity() >= rows,
                "record slots for hash were not reserved"
            );
            unsafe { self.hash.set_len(rows) };
        }
    }

    /// Bytes the record vectors hold once filled — what `setup` first-touches.
    fn bytes(groups: &LfmColumnGroups, hash16: bool) -> usize {
        let hash_row = if hash16 {
            size_of::<Hash16Row>()
        } else {
            size_of::<HashRow>()
        };
        groups.balu.real_rows * size_of::<BaluRow>()
            + groups.xalu.real_rows * size_of::<XaluRow>()
            + groups.select.real_rows * size_of::<SelectRow>()
            + groups.bitdec.real_rows * size_of::<BitDecRow>()
            + groups.hash.real_rows * hash_row
            + groups.keccak.real_rows * size_of::<KeccakRow>()
            + groups.blake3.real_rows * size_of::<Blake3Values>()
            + groups.b3l.real_rows * size_of::<B3lValues>()
            + groups.mux.real_rows * size_of::<MuxRow>()
            + groups.cap_read.real_rows * size_of::<CapReadRow>()
            + (groups.lanes.real_rows
                + groups.hint.real_rows
                + groups.public.real_rows
                + groups.cap.real_rows)
                * size_of::<LfmWord>()
    }
}

/// Preserve per-chip program order for trace fill. The serial loop appends and the level loop
/// writes each instruction's assigned slot.
#[derive(Debug, Clone, Copy)]
enum Sink {
    /// Program order is the walk order: append.
    Push,
    /// Level order is the walk order: write row `n` of this chip.
    Slot(u32),
}

impl Sink {
    #[inline]
    fn put<T>(self, v: &mut Vec<T>, value: T) {
        match self {
            Sink::Push => v.push(value),
            // ⛔ SAFETY, and the whole of it. `v` was built by
            // `LfmRecords::with_capacity`, so it has capacity for exactly
            // `real_rows` elements and length ZERO; `n` is a row the schedule
            // handed out, and `ChipRows::assert_matches_census` has already
            // failed the run if the schedule's per-chip row count is not that
            // same `real_rows`. So `n < capacity` and this writes inside the
            // allocation. It writes rather than assigns because the slot holds
            // no value yet — assigning would drop whatever bytes are there.
            //
            // The vector's LENGTH stays zero until `commit_slots`, which runs at
            // one place: immediately before the success value is built, after
            // every instruction has run. Any `?` on the way out therefore drops
            // a zero-length vector, and a slot written but never committed is
            // freed without ever being read. That is what makes a partially
            // executed program safe rather than merely unlikely.
            Sink::Slot(n) => {
                debug_assert!(
                    (n as usize) < v.capacity(),
                    "row {n} is outside the chip's reserved capacity {}",
                    v.capacity()
                );
                unsafe { v.as_mut_ptr().add(n as usize).write(value) }
            }
        }
    }

    /// [`Self::put`] of an instruction that takes several rows of one chip
    /// (a cap table, one a node): appended in order, or written from its
    /// first row on.
    fn put_run<T>(self, v: &mut Vec<T>, values: impl IntoIterator<Item = T>) {
        match self {
            Sink::Push => v.extend(values),
            Sink::Slot(n) => {
                for (k, value) in values.into_iter().enumerate() {
                    Sink::Slot(n + k as u32).put(v, value);
                }
            }
        }
    }
}

/// Store write-once values and occupancy bits separately. A clear bit makes an unwritten location
/// an error before its value is read.
#[derive(Debug)]
pub struct WriteOnceMemory {
    words: Vec<LfmWord>,
    /// Bit `i % 64` of word `i / 64` is "address `i` has been written".
    written: Vec<u64>,
}

impl WriteOnceMemory {
    fn new(num_addrs: usize) -> Self {
        WriteOnceMemory {
            words: vec![[FE::zero(); 4]; num_addrs],
            written: vec![0u64; num_addrs.div_ceil(64)],
        }
    }

    /// The final value at `addr`, or `None` if no instruction wrote it (which
    /// includes an address outside the program's range).
    pub fn get(&self, addr: Addr) -> Option<LfmWord> {
        self.read(addr).ok()
    }

    #[inline]
    fn read(&self, addr: Addr) -> Result<LfmWord, LfmExecError> {
        let i = addr.0 as usize;
        let Some(&w) = self.words.get(i) else {
            return Err(LfmExecError::ReadBeforeWrite(addr.0));
        };
        // `written` is sized `words.len().div_ceil(64)`, so the index is in
        // range here; `get` rather than `[]` keeps a would-be panic an error.
        let bits = self.written.get(i >> 6).copied().unwrap_or(0);
        if (bits >> (i & 63)) & 1 == 0 {
            return Err(LfmExecError::ReadBeforeWrite(addr.0));
        }
        Ok(w)
    }

    #[inline]
    fn write(&mut self, addr: Addr, w: LfmWord) -> Result<(), LfmExecError> {
        let i = addr.0 as usize;
        let slot = self
            .words
            .get_mut(i)
            .ok_or(LfmExecError::Internal("address out of range"))?;
        let bits = self
            .written
            .get_mut(i >> 6)
            .ok_or(LfmExecError::Internal("address out of range"))?;
        let mask = 1u64 << (i & 63);
        if *bits & mask != 0 {
            return Err(LfmExecError::DoubleWrite(addr.0));
        }
        *bits |= mask;
        *slot = w;
        Ok(())
    }
}

#[derive(Debug)]
pub struct LfmExecution {
    pub records: LfmRecords,
    /// The public output, in emission order: `(index, word)`.
    pub public_words: Vec<(u32, LfmWord)>,
    /// Final memory, exposed for tests and debugging.
    pub memory: WriteOnceMemory,
    /// Where the walk's time went. Diagnostic only: no proving decision reads
    /// it, and it is deliberately NOT compared by the identity gate, because a
    /// clock is the one thing two schedules are expected to disagree about.
    pub split: ExecSplit,
}

struct Machine<'a> {
    memory: WriteOnceMemory,
    /// The arenas by id. A streamed execution ([`StreamedExecution`]) leaves an
    /// arena empty until its group lands, so a read of it before then is
    /// `ArenaOutOfBounds` — an error, never a value.
    arenas: Vec<&'a [LfmWord]>,
    /// A pieced streamed execution's arenas ([`StreamedExecution::new_pieced`]):
    /// per arena, its pieces as `(start, len, words)` by `start`, each `words`
    /// empty until its piece lands. Empty for every other execution, which
    /// reads `arenas`.
    pieces: Vec<Vec<(u32, u32, &'a [LfmWord])>>,
    /// The cap tables executed so far, by tag: their nodes' words, which a
    /// cap read returns from (the proof's lookup binds them to the cells).
    caps: Vec<Vec<LfmWord>>,
}

/// Word `index` of a pieced arena: from the piece that holds it, once that
/// piece has landed. An index in no piece, or in a piece not landed yet, is
/// `ArenaOutOfBounds` — an error, never a value.
pub(super) fn piece_word(
    pieces: &[(u32, u32, &[LfmWord])],
    arena: ArenaId,
    index: u32,
) -> Result<LfmWord, LfmExecError> {
    let oob = || LfmExecError::ArenaOutOfBounds { arena, index };
    let at = pieces.partition_point(|&(start, _, _)| start <= index);
    let &(start, len, words) = at
        .checked_sub(1)
        .and_then(|i| pieces.get(i))
        .ok_or_else(oob)?;
    if index - start >= len {
        return Err(oob());
    }
    words.get((index - start) as usize).copied().ok_or_else(oob)
}

impl Machine<'_> {
    /// Word `index` of arena `arena`.
    #[inline]
    fn arena_word(&self, arena: ArenaId, index: u32) -> Result<LfmWord, LfmExecError> {
        let oob = || LfmExecError::ArenaOutOfBounds { arena, index };
        if !self.pieces.is_empty() {
            return piece_word(
                self.pieces.get(arena as usize).ok_or_else(oob)?,
                arena,
                index,
            );
        }
        let words = self.arenas.get(arena as usize).ok_or_else(oob)?;
        words.get(index as usize).copied().ok_or_else(oob)
    }

    #[inline]
    fn write(&mut self, addr: Addr, w: LfmWord) -> Result<(), LfmExecError> {
        self.memory.write(addr, w)
    }

    #[inline]
    fn read_word(&self, addr: Addr) -> Result<LfmWord, LfmExecError> {
        self.memory.read(addr)
    }

    fn read_base(&self, addr: Addr) -> Result<FE, LfmExecError> {
        let w = self.read_word(addr)?;
        super::word::word_as_base(&w).ok_or(LfmExecError::NotBaseWord(addr.0))
    }

    fn read_ext(&self, addr: Addr) -> Result<FEE, LfmExecError> {
        let w = self.read_word(addr)?;
        super::word::word_as_ext(&w).ok_or(LfmExecError::NotExtWord(addr.0))
    }
}

/// Compute a hash using shared memory reads. Hashes at one level are independent, and only the
/// owning thread applies their outputs.
fn hash_compute(
    memory: &WriteOnceMemory,
    hasher: &impl LfmHasher,
    mode: HashMode,
    ins: &[Addr; 3],
) -> Result<HashRow, LfmExecError> {
    let mut state: [FE; HASH_STATE_FELTS] = core::array::from_fn(|_| FE::zero());
    let mut in_cols: [FE; HASH_STATE_FELTS] = core::array::from_fn(|_| FE::zero());
    if mode.num_input_cells() == 2 {
        // Read the two cells consumed by the `LfmMem` tuples. The hasher and the chip determine
        // whether cell 1 is a digest or a leaf's felts.
        let a = memory.read(ins[0])?;
        let b = memory.read(ins[1])?;
        state[0..4].clone_from_slice(&a);
        state[4..8].clone_from_slice(&b);
        // The capacity is the MODE's, not always the compress one: a hasher that
        // domain-separates through the capacity (RPO) makes a transcript step
        // and a parent different functions here, and the chip's `S8` copy
        // constraint agrees because both read `LfmHasher::mode_iv`.
        state[8..12].clone_from_slice(&hasher.mode_iv(mode));
        in_cols[0..4].clone_from_slice(&a);
        in_cols[4..8].clone_from_slice(&b);
        // lanes 8–11 of the IN columns stay zero on two-cell rows
    } else {
        for (cell, chunk) in ins.iter().zip(state.chunks_exact_mut(4)) {
            chunk.clone_from_slice(&memory.read(*cell)?);
        }
        in_cols = state;
    }
    // A hasher whose socket does not cover this row says so here, with a reason,
    // rather than producing a witness no AIR accepts.
    hasher
        .admits(mode, &state)
        .map_err(LfmExecError::HasherRejected)?;
    let out_state = match mode {
        // Use the socket's mode-specific output methods. BLAKE3 injects the IV through `h` and uses
        // distinct transcript and parent domains.
        HashMode::Compress | HashMode::Transcript => {
            let a: LfmWord = core::array::from_fn(|i| state[i]);
            let b: LfmWord = core::array::from_fn(|i| state[4 + i]);
            if mode == HashMode::Compress {
                hasher.compress_out(&a, &b)
            } else {
                hasher.transcript_out(&a, &b)
            }
        }
        HashMode::Leaf => {
            let acc: LfmWord = core::array::from_fn(|i| state[i]);
            let f: LfmWord = core::array::from_fn(|i| state[4 + i]);
            hasher.leaf_out(&acc, &f)
        }
        HashMode::Permute => hasher.permute(state),
    };
    Ok(HashRow {
        ins: in_cols,
        outs: out_state,
    })
}

/// Apply hash outputs on the memory-owning thread. The occupancy bitset and duplicate-write check
/// need no synchronization.
fn hash_apply(
    memory: &mut WriteOnceMemory,
    mode: HashMode,
    outs: &[Addr; 3],
    row: &HashRow,
) -> Result<(), LfmExecError> {
    if mode.num_output_cells() == 1 {
        let digest: LfmWord = core::array::from_fn(|i| row.outs[i]);
        memory.write(outs[0], digest)?;
    } else {
        for (cell, chunk) in outs.iter().zip(row.outs.chunks_exact(4)) {
            let w: LfmWord = core::array::from_fn(|i| chunk[i]);
            memory.write(*cell, w)?;
        }
    }
    Ok(())
}

/// A width-16 row's read-only half: the four input words, permuted.
fn hash16_compute(
    memory: &WriteOnceMemory,
    hasher: &impl LfmHasher,
    ins: &[Addr; 4],
) -> Result<Hash16Row, LfmExecError> {
    hasher
        .admits_width16()
        .map_err(LfmExecError::HasherRejected)?;
    let mut state = [FE::zero(); 16];
    for (cell, chunk) in ins.iter().zip(state.chunks_exact_mut(4)) {
        chunk.copy_from_slice(&memory.read(*cell)?);
    }
    Ok(Hash16Row {
        ins: state,
        outs: crypto::hash::poseidon1_w16::permute(state),
    })
}

/// A width-16 row's write half: all four output words. One nobody reads is
/// written all the same (its multiplicity is zero), as `Instr::writes_into`
/// lists it.
/// One lean BLAKE3 compression's read-only half: its chaining value and block
/// read from memory (every `u32` lane below 2^32: the head recomposes each
/// from range-checked bytes, so no larger value exists on the AIR side), and
/// its digest.
fn b3l_compute(
    memory: &WriteOnceMemory,
    op: &super::instr::B3lOperands,
) -> Result<(B3lValues, [u32; 8]), LfmExecError> {
    use super::instr::{B3lBlock, B3lCv};
    let u32_word = |cell: Addr| -> Result<[u32; 4], LfmExecError> {
        let w = memory.read(cell)?;
        let mut out = [0u32; 4];
        for (lane, value) in w.iter().enumerate() {
            out[lane] = super::b3l::lane_u32(value)
                .ok_or(LfmExecError::NotU32Half { addr: cell.0, lane })?;
        }
        Ok(out)
    };
    let h = match &op.cv {
        B3lCv::Iv => super::b3l::IV,
        B3lCv::Words(ws) => {
            let (a, b) = (u32_word(ws[0])?, u32_word(ws[1])?);
            core::array::from_fn(|i| if i < 4 { a[i] } else { b[i - 4] })
        }
    };
    let block = match &op.block {
        B3lBlock::Lanes(ws) => {
            let mut words = [0u32; 16];
            for (j, cell) in ws.iter().enumerate() {
                words[4 * j..4 * j + 4].copy_from_slice(&u32_word(*cell)?);
            }
            super::b3l::lane_block(&words)
        }
        // A field element always has its canonical bytes: nothing to refuse.
        B3lBlock::Felts(ws) => {
            let (a, b) = (memory.read(ws[0])?, memory.read(ws[1])?);
            super::b3l::felt_block(&core::array::from_fn(
                |f| if f < 4 { a[f] } else { b[f - 4] },
            ))
        }
    };
    let values = B3lValues { h, block };
    let digest = values.digest(op.block_len, op.flags);
    Ok((values, digest))
}

/// A lean BLAKE3 compression's writes: the digest's two words, and the
/// reversed digest's when the row has them.
fn b3l_apply(
    memory: &mut WriteOnceMemory,
    op: &super::instr::B3lOperands,
    digest: &[u32; 8],
) -> Result<(), LfmExecError> {
    for (cell, word) in op.outs.iter().zip(super::b3l::digest_words(digest)) {
        memory.write(*cell, word)?;
    }
    if let Some(rev) = &op.rev {
        for (cell, word) in rev
            .outs
            .iter()
            .zip(super::b3l::reversed_digest_words(digest))
        {
            memory.write(*cell, word)?;
        }
    }
    Ok(())
}

fn hash16_apply(
    memory: &mut WriteOnceMemory,
    outs: &[Addr; 4],
    row: &Hash16Row,
) -> Result<(), LfmExecError> {
    for (cell, chunk) in outs.iter().zip(row.outs.chunks_exact(4)) {
        let w: LfmWord = core::array::from_fn(|i| chunk[i]);
        memory.write(*cell, w)?;
    }
    Ok(())
}

/// Execute one instruction using the shared serial and level-schedule arms. The level schedule
/// computes and applies hash rows separately.
fn step(
    m: &mut Machine<'_>,
    records: &mut LfmRecords,
    public_words: &mut Vec<(u32, LfmWord)>,
    instr: &Instr,
    hasher: &impl LfmHasher,
    sink: Sink,
) -> Result<(), LfmExecError> {
    {
        match instr {
            Instr::Const { out, value, .. } => {
                m.write(*out, *value)?;
                records.num_consts += 1;
            }
            Instr::BaseAlu {
                op, out, a, b, c, ..
            } => {
                let av = m.read_base(*a)?;
                let bv = m.read_base(*b)?;
                let cv = if *op == BaseOp::MulAdd {
                    m.read_base(*c)?
                } else {
                    FE::zero()
                };
                // A test's forged output for this cell, written in place of the
                // computed one (and of its error); never in a production build.
                #[cfg(test)]
                let forged = test_alu::forged(*out);
                #[cfg(not(test))]
                let forged: Option<FE> = None;
                let ov = match (forged, op) {
                    (Some(v), _) => v,
                    (None, BaseOp::Add) => &av + &bv,
                    (None, BaseOp::Sub) => &av - &bv,
                    (None, BaseOp::Mul) => &av * &bv,
                    (None, BaseOp::Div) => {
                        if bv == FE::zero() {
                            if av == FE::zero() {
                                zero_over_zero() // the 0/0 = 1 convention
                            } else {
                                return Err(LfmExecError::DivByZero { addr: a.0 });
                            }
                        } else {
                            &av * &bv.inv().map_err(|_| LfmExecError::Internal("base inv"))?
                        }
                    }
                    (None, BaseOp::MulAdd) => &av * &bv + &cv,
                };
                m.write(*out, base_word(ov))?;
                sink.put(
                    &mut records.balu,
                    BaluRow {
                        a: av,
                        b: bv,
                        c: cv,
                        out: ov,
                    },
                );
            }
            Instr::ExtAlu {
                op, out, a, b, c, ..
            } => {
                let ae = m.read_ext(*a)?;
                let (be, bv_base) = if *op == ExtOp::MulBase {
                    let bb = m.read_base(*b)?;
                    (FEE::zero(), Some(bb))
                } else {
                    (m.read_ext(*b)?, None)
                };
                let ce = if *op == ExtOp::MulAdd {
                    m.read_ext(*c)?
                } else {
                    FEE::zero()
                };
                let oe = match op {
                    ExtOp::Add => &ae + &be,
                    ExtOp::Sub => &ae - &be,
                    ExtOp::Mul => &ae * &be,
                    ExtOp::Div => {
                        if be == FEE::zero() {
                            if ae == FEE::zero() {
                                FEE::one() // 0/0 = (1, 0, 0)
                            } else {
                                return Err(LfmExecError::DivByZero { addr: a.0 });
                            }
                        } else {
                            &ae * &be.inv().map_err(|_| LfmExecError::Internal("ext inv"))?
                        }
                    }
                    ExtOp::MulAdd => &ae * &be + &ce,
                    ExtOp::MulBase => {
                        let bb = bv_base.ok_or(LfmExecError::Internal("mulbase"))?;
                        let [a0, a1, a2] = *ae.value();
                        FEE::new([&a0 * &bb, &a1 * &bb, &a2 * &bb])
                    }
                };
                m.write(*out, ext_word(&oe))?;
                let lanes = |e: &FEE| -> [FE; 3] { *e.value() };
                sink.put(
                    &mut records.xalu,
                    XaluRow {
                        a: lanes(&ae),
                        b: bv_base.map_or_else(|| lanes(&be), |bb| [bb, FE::zero(), FE::zero()]),
                        c: lanes(&ce),
                        out: lanes(&oe),
                    },
                );
            }
            Instr::Select {
                bit,
                out_l,
                out_r,
                in_l,
                in_r,
                ..
            } => {
                let bv = m.read_base(*bit).map_err(|e| match e {
                    LfmExecError::NotBaseWord(a) => LfmExecError::NonBooleanBit(a),
                    other => other,
                })?;
                let l = m.read_word(*in_l)?;
                let r = m.read_word(*in_r)?;
                let (ol, or) = if bv == FE::zero() {
                    (l, r)
                } else if bv == FE::one() {
                    (r, l)
                } else {
                    return Err(LfmExecError::NonBooleanBit(bit.0));
                };
                m.write(*out_l, ol)?;
                m.write(*out_r, or)?;
                sink.put(
                    &mut records.select,
                    SelectRow {
                        bit: bv,
                        in_l: l,
                        in_r: r,
                        out_l: ol,
                        out_r: or,
                    },
                );
            }
            Instr::Mux {
                bit,
                out,
                in_l,
                in_r,
                ..
            } => {
                let bv = m.read_base(*bit).map_err(|e| match e {
                    LfmExecError::NotBaseWord(a) => LfmExecError::NonBooleanBit(a),
                    other => other,
                })?;
                let l = m.read_word(*in_l)?;
                let r = m.read_word(*in_r)?;
                let chosen = if bv == FE::zero() {
                    l
                } else if bv == FE::one() {
                    r
                } else {
                    return Err(LfmExecError::NonBooleanBit(bit.0));
                };
                m.write(*out, chosen)?;
                sink.put(
                    &mut records.mux,
                    MuxRow {
                        bit: bv,
                        in_l: l,
                        in_r: r,
                        out: chosen,
                    },
                );
            }
            Instr::CapTable(t) => {
                let words = t
                    .nodes
                    .iter()
                    .map(|&node| m.read_word(node))
                    .collect::<Result<Vec<_>, _>>()?;
                m.write(t.handle, base_word(FE::from(u64::from(t.tag))))?;
                let tag = t.tag as usize;
                if m.caps.len() <= tag {
                    m.caps.resize_with(tag + 1, Vec::new);
                }
                if !m.caps[tag].is_empty() {
                    return Err(LfmExecError::Internal("two cap tables share a tag"));
                }
                m.caps[tag] = words.clone();
                sink.put_run(&mut records.cap, words);
            }
            Instr::CapRead {
                handle, index, out, ..
            } => {
                let tag = m.read_base(*handle)?;
                let at = m.read_base(*index)?;
                let (t, i) = (tag.canonical(), at.canonical());
                let table = usize::try_from(t)
                    .ok()
                    .and_then(|t| m.caps.get(t))
                    .filter(|nodes| !nodes.is_empty())
                    .ok_or(LfmExecError::NoCapTable(t))?;
                let word = usize::try_from(i)
                    .ok()
                    .and_then(|i| table.get(i))
                    .copied()
                    .ok_or(LfmExecError::CapIndexOutOfRange { tag: t, index: i })?;
                m.write(*out, word)?;
                sink.put(
                    &mut records.cap_read,
                    CapReadRow {
                        tag,
                        index: at,
                        out: word,
                    },
                );
            }
            Instr::BitDec {
                input,
                bits,
                halves,
            } => {
                let v = m.read_base(*input)?;
                let canon = GoldilocksField::canonical(v.value());
                let bit_vals: [FE; 64] = core::array::from_fn(|i| FE::from((canon >> i) & 1));
                let top = (canon >> 32) as u32;
                let g = 0xFFFF_FFFFu64 - top as u64;
                let (z, ginv) = if g == 0 {
                    (FE::one(), FE::zero())
                } else {
                    (
                        FE::zero(),
                        FE::from(g)
                            .inv()
                            .map_err(|_| LfmExecError::Internal("bitdec ginv"))?,
                    )
                };
                for (i, (addr, _)) in bits.iter().enumerate() {
                    m.write(*addr, base_word(bit_vals[i]))?;
                }
                if let Some([h0, h1]) = halves {
                    // Half 0 is the HIGH word: it leads in big-endian order.
                    let hi = (canon >> 32) as u32;
                    let lo = (canon & 0xFFFF_FFFF) as u32;
                    m.write(h0.0, base_word(FE::from(hi.swap_bytes() as u64)))?;
                    m.write(h1.0, base_word(FE::from(lo.swap_bytes() as u64)))?;
                }
                sink.put(
                    &mut records.bitdec,
                    BitDecRow {
                        bits: bit_vals,
                        z,
                        ginv,
                    },
                );
            }
            Instr::Hash {
                mode, ins, outs, ..
            } => {
                let row = hash_compute(&m.memory, hasher, *mode, ins)?;
                hash_apply(&mut m.memory, *mode, outs, &row)?;
                sink.put(&mut records.hash, row);
            }
            Instr::Hash16(h) => {
                let row = hash16_compute(&m.memory, hasher, &h.ins)?;
                hash16_apply(&mut m.memory, &h.outs, &row)?;
                sink.put(&mut records.hash16, row);
            }
            Instr::KeccakF(op) => {
                use super::layout::keccak as k;
                // 13 words × 4 lanes → 50 u32 halves (+ 2 must-be-zero slots).
                let mut halves = [0u32; k::NUM_HALVES];
                for (j, cell) in op.ins.iter().enumerate() {
                    let w = m.read_word(*cell)?;
                    for (l, lane) in w.iter().enumerate() {
                        let h = 4 * j + l;
                        let v = GoldilocksField::canonical(lane.value());
                        if h >= k::NUM_HALVES {
                            if v != 0 {
                                return Err(LfmExecError::KeccakSpareLaneNonZero {
                                    addr: cell.0,
                                    lane: l,
                                });
                            }
                        } else if v >= 1u64 << 32 {
                            return Err(LfmExecError::NotU32Half {
                                addr: cell.0,
                                lane: l,
                            });
                        } else {
                            halves[h] = v as u32;
                        }
                    }
                }
                let state = super::keccak_adapter::halves_to_state(&halves);

                // Absorb: XOR the rate block into the state's first 136 bytes.
                // Block byte k is byte k % 8 of lane k / 8, which is exactly
                // state byte offset k — rate bytes are lane-major and
                // little-endian within a lane, same as the byte columns.
                let mut block = [0u8; k::RATE_BYTES];
                let mut perm_in = state;
                if op.mode == KeccakMode::Absorb {
                    let mut bh = [0u32; k::BLOCK_HALVES];
                    for (j, cell) in op.block.iter().enumerate() {
                        let w = m.read_word(*cell)?;
                        for (l, lane) in w.iter().enumerate() {
                            let h = 4 * j + l;
                            let v = GoldilocksField::canonical(lane.value());
                            if h >= k::BLOCK_HALVES {
                                if v != 0 {
                                    return Err(LfmExecError::KeccakSpareLaneNonZero {
                                        addr: cell.0,
                                        lane: l,
                                    });
                                }
                            } else if v >= 1u64 << 32 {
                                return Err(LfmExecError::NotU32Half {
                                    addr: cell.0,
                                    lane: l,
                                });
                            } else {
                                bh[h] = v as u32;
                            }
                        }
                    }
                    for (h, half) in bh.iter().enumerate() {
                        block[4 * h..4 * h + 4].copy_from_slice(&half.to_le_bytes());
                    }
                    for lane in 0..k::RATE_LANES {
                        let mut chunk = [0u8; 8];
                        chunk.copy_from_slice(&block[lane * 8..lane * 8 + 8]);
                        perm_in[lane] ^= u64::from_le_bytes(chunk);
                    }
                }

                let output = super::keccak_adapter::permute(perm_in);
                for (cell, w) in op
                    .outs
                    .iter()
                    .zip(super::keccak_adapter::state_to_words(&output))
                {
                    m.write(*cell, w)?;
                }
                if let Some(rev) = &op.rev {
                    let words = super::keccak_adapter::reversed_digest_words(&output);
                    for (cell, w) in rev.outs.iter().zip(words) {
                        m.write(*cell, w)?;
                    }
                }
                sink.put(
                    &mut records.keccak,
                    KeccakRow {
                        mode: op.mode,
                        state,
                        block,
                        perm_in,
                        output,
                    },
                );
            }
            Instr::Blake3(op) => {
                use super::layout::blake3 as l;
                // 7 words × 4 lanes → the 28 input `u32` words, with no spare
                // slots: 28 divides by 4 exactly, so unlike `KeccakF` there is
                // no must-be-zero tail lane to police.
                let mut words = [0u32; l::IN_U32];
                for (j, cell) in op.ins.iter().enumerate() {
                    let w = m.read_word(*cell)?;
                    for (lane, value) in w.iter().enumerate() {
                        let v = GoldilocksField::canonical(value.value());
                        if v >= 1u64 << 32 {
                            return Err(LfmExecError::NotU32Half { addr: cell.0, lane });
                        }
                        words[4 * j + lane] = v as u32;
                    }
                }
                let values = Blake3Values {
                    h: core::array::from_fn(|i| words[i]),
                    m: core::array::from_fn(|i| words[8 + i]),
                    t: u64::from(words[24]) | (u64::from(words[25]) << 32),
                    block_len: words[26],
                    flags: words[27],
                };

                let out = values.output_words();
                for (j, cell) in op.outs.iter().enumerate() {
                    let word: LfmWord =
                        core::array::from_fn(|lane| FE::from(u64::from(out[4 * j + lane])));
                    m.write(*cell, word)?;
                }
                if let Some(rev) = &op.rev {
                    // The 32-byte digest is `out[0..8]` little-endian; reversing
                    // it is reading those bytes back-to-front, which is what the
                    // chip's flipped-coefficient send computes on the AIR side.
                    let mut digest = [0u8; 32];
                    for i in 0..8 {
                        digest[4 * i..4 * i + 4].copy_from_slice(&out[i].to_le_bytes());
                    }
                    digest.reverse();
                    for (w, cell) in rev.outs.iter().enumerate() {
                        let word: LfmWord = core::array::from_fn(|lane| {
                            let h = 4 * w + lane;
                            let mut b = [0u8; 4];
                            b.copy_from_slice(&digest[4 * h..4 * h + 4]);
                            FE::from(u64::from(u32::from_le_bytes(b)))
                        });
                        m.write(*cell, word)?;
                    }
                }
                sink.put(&mut records.blake3, values);
            }
            Instr::B3l(op) => {
                let (values, digest) = b3l_compute(&m.memory, op)?;
                b3l_apply(&mut m.memory, op, &digest)?;
                sink.put(&mut records.b3l, values);
            }
            Instr::Hint {
                arena, index, out, ..
            }
            | Instr::HintOn {
                arena, index, out, ..
            } => {
                // A `HintOn` reads `alt` when its bit is 1: the bit was written
                // before it (a schedule dependency, not a read).
                let index = match instr {
                    Instr::HintOn { alt, bit, .. } => {
                        let v = m.read_base(*bit)?;
                        if v == FE::one() {
                            alt
                        } else if v == FE::zero() {
                            index
                        } else {
                            return Err(LfmExecError::NonBooleanBit(bit.0));
                        }
                    }
                    _ => index,
                };
                let w = m.arena_word(*arena, *index)?;
                m.write(*out, w)?;
                sink.put(&mut records.hint, w);
            }
            Instr::Pack { lanes, out, .. } => {
                let mut word = [FE::zero(), FE::zero(), FE::zero(), FE::zero()];
                for (i, lane) in lanes.iter().enumerate() {
                    word[i] = m.read_base(*lane)?;
                }
                m.write(*out, word)?;
                sink.put(&mut records.lanes, word);
            }
            Instr::Unpack { input, outs, .. } => {
                let word = m.read_word(*input)?;
                for (i, out) in outs.iter().enumerate() {
                    m.write(*out, base_word(word[i]))?;
                }
                sink.put(&mut records.lanes, word);
            }
            Instr::Public { addr, index } => {
                let w = m.read_word(*addr)?;
                sink.put(&mut records.public, w);
                sink.put(public_words, (*index, w));
            }
        }
    }
    Ok(())
}

/// Select the execution schedule. Both must write identical witness words and record slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Schedule {
    /// The plain `for instr in &program.instrs` loop. The reference, kept in the
    /// file rather than in history: every A/B, and the byte gate itself, is this
    /// against the other arm in ONE binary.
    Serial,
    /// Level-scheduled: the mutually independent hash instructions of each
    /// depth level run on rayon's global pool, everything else stays serial.
    LevelParallel {
        /// Run levels narrower than this on the caller to avoid the Rayon dispatch overhead. Tests
        /// can lower the threshold to exercise the pool.
        coalesce_below: usize,
    },
}

/// Default width threshold for dispatching a hash level to Rayon.
pub const PRODUCTION_COALESCE_BELOW: usize = 16;

/// Record execution phases individually so each reported duration measures that phase's own work.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ExecSplit {
    /// Levels in the schedule; `0` under [`Schedule::Serial`].
    pub levels: usize,
    /// Levels actually handed to rayon — **`0` here with `levels` large means
    /// every level was coalesced and nothing ran in parallel**, which is the
    /// reading that would otherwise be invisible.
    pub parallel_levels: usize,
    /// Hash rows inside those levels.
    pub parallel_hashes: usize,
    /// Building the schedule: one forward pass plus a counting sort.
    pub depth_pass: f64,
    /// Time memory and record allocation separately from instruction processing.
    pub setup: f64,
    /// Computing the permutations, whether on the pool or coalesced.
    pub hash_phase: f64,
    /// Publishing each level's output cells and record rows, on this thread.
    pub apply: f64,
    /// Everything that is not a hash instruction.
    pub residue: f64,
    /// Bytes the record vectors occupy — the size of what `setup` touches.
    pub record_bytes: usize,
    /// Count and time hashes evaluated on the current thread at levels too narrow for Rayon.
    pub serial_hashes: usize,
    pub serial_hash_secs: f64,
    /// A streamed execution's own setup, by step: the forward pass that
    /// gives each instruction the groups it waits for, the wave buckets
    /// built from them ([`WaveBuckets`]; 0 unbucketed), and the first wave
    /// (the instructions that read no arena). 0 for a plain execution.
    pub need_pass: f64,
    pub bucket_build: f64,
    pub first_wave: f64,
}

impl ExecSplit {
    /// Seconds per permutation, measured off the coalesced levels.
    pub fn secs_per_perm(&self) -> f64 {
        if self.serial_hashes == 0 {
            return 0.0;
        }
        self.serial_hash_secs / self.serial_hashes as f64
    }

    /// The width the pool actually delivered during the hash phase.
    pub fn effective_width(&self) -> f64 {
        let per = self.secs_per_perm();
        if per <= 0.0 || self.hash_phase <= 0.0 {
            return 0.0;
        }
        self.parallel_hashes as f64 * per / self.hash_phase
    }
}

/// Emit the witness in serial or by depth level. See [`super::exec_schedule`] for dependency order
/// and [`hash_compute`] for the read-only parallel phase.
pub fn execute_scheduled(
    program: &LfmProgram,
    arenas: &[Vec<LfmWord>],
    hasher: &(impl LfmHasher + Sync),
    schedule: Schedule,
) -> Result<LfmExecution, LfmExecError> {
    execute_inner(program, arenas, hasher, schedule, 1)
}

/// The production entry point. Signature unchanged; the schedule comes from the
/// environment so every existing caller keeps working and the box arms select an
/// arm per process.
pub fn execute(
    program: &LfmProgram,
    arenas: &[Vec<LfmWord>],
    hasher: &(impl LfmHasher + Sync),
) -> Result<LfmExecution, LfmExecError> {
    execute_inner(program, arenas, hasher, default_schedule(), 1)
}

/// `LFM_EXEC_PARALLEL=0` selects the serial loop. The setting is cached per process, so tests
/// select both schedules through [`execute_scheduled`].
pub fn default_schedule() -> Schedule {
    static ON: std::sync::OnceLock<Schedule> = std::sync::OnceLock::new();
    *ON.get_or_init(
        // An EMPTY value reads as unset: `FOO= cmd` is the shell's way of
        // clearing a variable, and panicking on it would fail a run for a
        // spelling of "default".
        || match std::env::var("LFM_EXEC_PARALLEL").ok().as_deref() {
            Some("0") => Schedule::Serial,
            None | Some("") | Some("1") => Schedule::LevelParallel {
                coalesce_below: PRODUCTION_COALESCE_BELOW,
            },
            Some(other) => panic!("LFM_EXEC_PARALLEL must be `0` or `1`, got `{other}`"),
        },
    )
}

/// Run merged levels in a rejection test. A hash with an input from its own batch must fail with
/// [`LfmExecError::ReadBeforeWrite`].
#[cfg(test)]
pub fn execute_serial(
    program: &LfmProgram,
    arenas: &[Vec<LfmWord>],
    hasher: &(impl LfmHasher + Sync),
) -> Result<LfmExecution, LfmExecError> {
    execute_inner(program, arenas, hasher, Schedule::Serial, 1)
}

#[cfg(test)]
pub fn execute_with_merged_levels(
    program: &LfmProgram,
    arenas: &[Vec<LfmWord>],
    hasher: &(impl LfmHasher + Sync),
    coalesce_below: usize,
    merge: u32,
) -> Result<LfmExecution, LfmExecError> {
    execute_inner(
        program,
        arenas,
        hasher,
        Schedule::LevelParallel { coalesce_below },
        merge,
    )
}

fn execute_inner(
    program: &LfmProgram,
    arenas: &[Vec<LfmWord>],
    hasher: &(impl LfmHasher + Sync),
    schedule: Schedule,
    merge: u32,
) -> Result<LfmExecution, LfmExecError> {
    let schema = &program.arena_schema.lens;
    if arenas.len() != schema.len() {
        return Err(LfmExecError::ArenaCountMismatch {
            expected: schema.len(),
            found: arenas.len(),
        });
    }
    for (i, (arena, &len)) in arenas.iter().zip(schema).enumerate() {
        if arena.len() != len as usize {
            return Err(LfmExecError::ArenaLenMismatch {
                arena: i as u32,
                expected: len,
                found: arena.len(),
            });
        }
    }

    // ⚠ Built BEFORE the machine, and its two big scratch arrays are freed
    // inside, so the pass's own peak (~66–80 MiB on a wrap) never stacks on top
    // of the memory array's 188–275 MiB. What survives into the run is the index
    // vectors alone.
    let t = Instant::now();
    let levels = match schedule {
        Schedule::Serial => None,
        Schedule::LevelParallel { .. } => Some(exec_schedule::build_with_merge(program, merge)),
    };
    let mut split = ExecSplit {
        depth_pass: t.elapsed().as_secs_f64(),
        levels: levels.as_ref().map_or(0, |l| l.levels()),
        ..ExecSplit::default()
    };

    // Reserve the same capacity for both schedules. Serial execution appends; level execution
    // writes assigned spare-capacity slots and publishes them after every slot is initialized.
    let t = Instant::now();
    let mut m = Machine {
        memory: WriteOnceMemory::new(program.num_addrs as usize),
        arenas: arenas.iter().map(Vec::as_slice).collect(),
        pieces: Vec::new(),
        caps: Vec::new(),
    };
    let mut records = LfmRecords::with_capacity(&program.groups, program.hash16());
    let mut public_words = Vec::with_capacity(program.groups.public.real_rows);
    split.setup = t.elapsed().as_secs_f64();
    split.record_bytes = LfmRecords::bytes(&program.groups, program.hash16());

    match &levels {
        None => {
            let t = Instant::now();
            for instr in &program.instrs {
                step(
                    &mut m,
                    &mut records,
                    &mut public_words,
                    instr,
                    hasher,
                    Sink::Push,
                )?;
            }
            split.residue = t.elapsed().as_secs_f64();
        }
        Some(levels) => {
            let coalesce_below = match schedule {
                Schedule::LevelParallel { coalesce_below } => coalesce_below,
                Schedule::Serial => unreachable!("a schedule was built, so it is not Serial"),
            };
            run_levels(
                program,
                levels,
                hasher,
                coalesce_below,
                &mut m,
                &mut records,
                &mut public_words,
                &mut split,
                None,
                None,
            )?;
            public_rows_fit(&public_words, program.groups.public.real_rows)?;
            // SAFETY: `run_levels` returned `Ok`, so every instruction ran and
            // every row the schedule handed out was written — see
            // `LfmRecords::commit_slots`. This is the one call site, and it is
            // after the `?` so a failed walk never reaches it; the public
            // words' capacity covers the rows set (checked above).
            unsafe {
                records.commit_slots(&program.groups, program.hash16());
                public_words.set_len(program.groups.public.real_rows);
            }
        }
    }

    // Check record counts against the compiler's chip census before trace fill indexes them.
    debug_assert_eq!(
        [
            records.num_consts,
            records.balu.len(),
            records.xalu.len(),
            records.select.len(),
            records.bitdec.len(),
            records.hash.len() + records.hash16.len(),
            records.keccak.len(),
            records.blake3.len(),
            records.lanes.len(),
            records.hint.len(),
            records.public.len(),
        ],
        [
            program.groups.const_.real_rows,
            program.groups.balu.real_rows,
            program.groups.xalu.real_rows,
            program.groups.select.real_rows,
            program.groups.bitdec.real_rows,
            program.groups.hash.real_rows,
            program.groups.keccak.real_rows,
            program.groups.blake3.real_rows,
            program.groups.lanes.real_rows,
            program.groups.hint.real_rows,
            program.groups.public.real_rows,
        ],
        "record counts must equal the emitted column-group row counts"
    );

    Ok(LfmExecution {
        records,
        public_words,
        memory: m.memory,
        split,
    })
}

/// Whether the public words' buffer can hold the program's `rows` before an
/// execution sets its length to them: a shortfall is refused rather than
/// asserted (it would be a sizing bug, never a property of the input).
pub(super) fn public_rows_fit<T>(words: &Vec<T>, rows: usize) -> Result<(), LfmExecError> {
    match words.capacity() >= rows {
        true => Ok(()),
        false => Err(LfmExecError::Internal(
            "the public words hold fewer rows than the program's",
        )),
    }
}

/// One piece of a pieced streamed execution's arena
/// ([`StreamedExecution::new_pieced`]): words `start .. start + len` of arena
/// `arena`, landing as group `group`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaPiece {
    pub arena: ArenaId,
    pub start: u32,
    pub len: u32,
    pub group: usize,
}

/// Execute a wave as soon as its last required arena group lands. The remaining instructions wait
/// for their own inputs.
pub struct StreamedExecution<'p, 'a, H: LfmHasher + Sync> {
    program: &'p LfmProgram,
    hasher: &'p H,
    levels: LevelSchedule,
    need: Vec<u64>,
    /// Each arena's group (empty for a pieced execution).
    group_of: Vec<usize>,
    /// A pieced execution's pieces ([`Self::new_pieced`]); empty otherwise.
    pieces: Vec<ArenaPiece>,
    /// Every group the execution waits for.
    groups: u64,
    landed: u64,
    ran: usize,
    m: Machine<'a>,
    records: LfmRecords,
    public_words: Vec<(u32, LfmWord)>,
    split: ExecSplit,
    /// Under [`Self::new_pieced_tapped`], a copy of each lean BLAKE3
    /// compression's record as its wave writes it, with its record row, until
    /// [`Self::take_lean_tap`] takes them; `None` otherwise.
    lean_tap: Option<Vec<(u32, B3lValues)>>,
    /// Under [`Self::new_pieced_bucketed`], the instructions sorted by the
    /// groups they wait for ([`WaveBuckets`]): a wave walks the buckets its
    /// landing completes, not the whole program. `None`: every wave filters
    /// every instruction.
    buckets: Option<WaveBuckets>,
}

/// Group instructions by required arena mask as positions in each level. Merge the newly ready
/// positions back into schedule order for each wave.
struct WaveBuckets {
    /// Each bucket's set of groups.
    masks: Vec<u64>,
    /// Per bucket: its hash rows as `(level, start, len)` runs into `hash_pos`,
    /// and their positions within `hashes_at(level)`.
    hash_runs: Vec<Vec<(u32, u32, u32)>>,
    hash_pos: Vec<Vec<u32>>,
    /// Per bucket: the same for its other instructions (`others_at(level)`).
    other_runs: Vec<Vec<(u32, u32, u32)>>,
    other_pos: Vec<Vec<u32>>,
    /// Per bucket, its instructions' program indices, ascending: what a wave
    /// in program order reads ([`Self::build_in_order`]). Empty when the
    /// buckets were built for level-order waves ([`Self::build`]).
    order: Vec<Vec<u32>>,
}

impl WaveBuckets {
    /// Group instructions by the same arena masks, keeping indices in program order for
    /// [`StreamedExecution::wave_in_order`].
    fn build_in_order(need: &[u64], cached: bool) -> Self {
        let mut index: std::collections::BTreeMap<u64, usize> = std::collections::BTreeMap::new();
        let mut b = Self {
            masks: Vec::new(),
            hash_runs: Vec::new(),
            hash_pos: Vec::new(),
            other_runs: Vec::new(),
            other_pos: Vec::new(),
            order: Vec::new(),
        };
        let mut last: Option<(u64, usize)> = None;
        for (i, &mask) in need.iter().enumerate() {
            let k = match last {
                Some((m, k)) if cached && m == mask => k,
                _ => {
                    let k = *index.entry(mask).or_insert_with(|| {
                        b.masks.push(mask);
                        b.hash_runs.push(Vec::new());
                        b.hash_pos.push(Vec::new());
                        b.other_runs.push(Vec::new());
                        b.other_pos.push(Vec::new());
                        b.order.push(Vec::new());
                        b.masks.len() - 1
                    });
                    last = Some((mask, k));
                    k
                }
            };
            b.order[k].push(i as u32);
        }
        b
    }

    /// Whether the buckets were built for in-order waves.
    fn in_order(&self) -> bool {
        !self.order.is_empty()
    }

    /// `cached`: each instruction's bucket is found from the one before it
    /// when they wait for the same groups (most neighbours do), and from the
    /// map only otherwise. The same buckets.
    fn build(levels: &LevelSchedule, need: &[u64], cached: bool) -> Self {
        let mut index: std::collections::BTreeMap<u64, usize> = std::collections::BTreeMap::new();
        let mut b = Self {
            masks: Vec::new(),
            hash_runs: Vec::new(),
            hash_pos: Vec::new(),
            other_runs: Vec::new(),
            other_pos: Vec::new(),
            order: Vec::new(),
        };
        let mut last: Option<(u64, usize)> = None;
        let mut bucket =
            |b: &mut Self, index: &mut std::collections::BTreeMap<u64, usize>, mask: u64| {
                if cached
                    && let Some((m, k)) = last
                    && m == mask
                {
                    return k;
                }
                let k = *index.entry(mask).or_insert_with(|| {
                    b.masks.push(mask);
                    b.hash_runs.push(Vec::new());
                    b.hash_pos.push(Vec::new());
                    b.other_runs.push(Vec::new());
                    b.other_pos.push(Vec::new());
                    b.masks.len() - 1
                });
                last = Some((mask, k));
                k
            };
        let push = |runs: &mut Vec<(u32, u32, u32)>, pos: &mut Vec<u32>, d: u32, p: u32| {
            match runs.last_mut() {
                Some(run) if run.0 == d => run.2 += 1,
                _ => runs.push((d, pos.len() as u32, 1)),
            }
            pos.push(p);
        };
        for d in 0..levels.levels() {
            for (p, &row) in levels.hashes_at(d).iter().enumerate() {
                let k = bucket(&mut b, &mut index, need[levels.instr_of_row(row)]);
                push(&mut b.hash_runs[k], &mut b.hash_pos[k], d as u32, p as u32);
            }
            for (p, &i) in levels.others_at(d).iter().enumerate() {
                let k = bucket(&mut b, &mut index, need[i as usize]);
                push(
                    &mut b.other_runs[k],
                    &mut b.other_pos[k],
                    d as u32,
                    p as u32,
                );
            }
        }
        b
    }

    /// The buckets a wave runs: every group of theirs landed, and (after the
    /// first wave) one of them only now.
    fn picked(&self, landed: u64, before: Option<u64>) -> Vec<usize> {
        (0..self.masks.len())
            .filter(|&k| {
                let n = self.masks[k];
                n & !landed == 0 && before.is_none_or(|b| n & !b != 0)
            })
            .collect()
    }
}

impl<'p, 'a, H: LfmHasher + Sync> StreamedExecution<'p, 'a, H> {
    /// A streamed execution of `program`, its arenas in groups (`group_of[a]` is
    /// arena `a`'s group, at most 64 groups); runs everything that reads no
    /// arena now.
    pub fn new(
        program: &'p LfmProgram,
        group_of: Vec<usize>,
        hasher: &'p H,
    ) -> Result<Self, LfmExecError> {
        let schema = &program.arena_schema.lens;
        if group_of.len() != schema.len() {
            return Err(LfmExecError::ArenaCountMismatch {
                expected: schema.len(),
                found: group_of.len(),
            });
        }
        if group_of.iter().any(|&g| g >= 64) {
            return Err(LfmExecError::Internal(
                "a streamed execution takes at most 64 groups",
            ));
        }
        // An arena past the schema reads as no group: the executor rejects
        // the read itself, as it does unstreamed.
        let hint_group =
            |arena: ArenaId, _index: u32| group_of.get(arena as usize).map_or(0, |&g| 1u64 << g);
        let need = Self::need_of(program, hint_group);
        let groups = group_of.iter().fold(0u64, |a, &g| a | (1u64 << g));
        Self::start(
            program,
            hasher,
            need,
            group_of,
            Vec::new(),
            groups,
            false,
            false,
            None,
            false,
            false,
        )
    }

    /// A streamed execution of `program` whose arenas land in PIECES: each
    /// piece is a run of one arena's words, and lands as its group
    /// ([`Self::land_piece`]). The pieces must tile every arena of the program
    /// exactly, one piece a group, at most 64 groups. A leaf's single arena —
    /// its roots and answers, then each base group's words — streams this way
    /// as phase B finishes the groups; the program is unchanged.
    ///
    /// A hint needs the group of the piece that holds its word (a `HintOn`,
    /// both of its words'); an index in no piece reads as no group, and the
    /// read itself is then refused, as unstreamed.
    pub fn new_pieced(
        program: &'p LfmProgram,
        pieces: Vec<ArenaPiece>,
        hasher: &'p H,
    ) -> Result<Self, LfmExecError> {
        Self::new_pieced_tapped(program, pieces, hasher, false)
    }

    /// [`Self::new_pieced_tapped`] whose waves walk only the instructions the
    /// landing completes (`bucketed`, [`WaveBuckets`]) instead of filtering
    /// the whole program each time: the same instructions in the same order
    /// each wave, so the same execution.
    pub fn new_pieced_bucketed(
        program: &'p LfmProgram,
        pieces: Vec<ArenaPiece>,
        hasher: &'p H,
        lean_tap: bool,
        bucketed: bool,
    ) -> Result<Self, LfmExecError> {
        Self::pieced_with(program, pieces, hasher, lean_tap, bucketed, false, false)
    }

    /// Optionally build the level schedule alongside the arena dependency pass. The fast setup must
    /// produce the same groups and order.
    pub fn new_pieced_setup(
        program: &'p LfmProgram,
        pieces: Vec<ArenaPiece>,
        hasher: &'p H,
        lean_tap: bool,
        bucketed: bool,
        setup_fast: bool,
    ) -> Result<Self, LfmExecError> {
        Self::pieced_with(
            program, pieces, hasher, lean_tap, bucketed, setup_fast, false,
        )
    }

    /// Optionally execute a wave in program order instead of by hash levels. In both cases a wave
    /// runs exactly the newly ready instructions.
    pub fn new_pieced_in_order(
        program: &'p LfmProgram,
        pieces: Vec<ArenaPiece>,
        hasher: &'p H,
        lean_tap: bool,
        bucketed: bool,
        setup_fast: bool,
        in_order: bool,
    ) -> Result<Self, LfmExecError> {
        Self::pieced_with(
            program, pieces, hasher, lean_tap, bucketed, setup_fast, in_order,
        )
    }

    /// [`Self::new_pieced`] with, when `lean_tap`, a copy of every lean BLAKE3
    /// compression's record kept as its wave writes it ([`Self::take_lean_tap`]),
    /// so a fill can start on a wave's compressions while the next groups are
    /// awaited. The execution itself is the same.
    pub fn new_pieced_tapped(
        program: &'p LfmProgram,
        pieces: Vec<ArenaPiece>,
        hasher: &'p H,
        lean_tap: bool,
    ) -> Result<Self, LfmExecError> {
        Self::pieced_with(program, pieces, hasher, lean_tap, false, false, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn pieced_with(
        program: &'p LfmProgram,
        pieces: Vec<ArenaPiece>,
        hasher: &'p H,
        lean_tap: bool,
        bucketed: bool,
        setup_fast: bool,
        in_order: bool,
    ) -> Result<Self, LfmExecError> {
        let schema = &program.arena_schema.lens;
        let mut sorted = pieces.clone();
        sorted.sort_by_key(|p| (p.arena, p.start));
        if sorted.iter().any(|p| p.group >= 64) {
            return Err(LfmExecError::Internal(
                "a streamed execution takes at most 64 groups",
            ));
        }
        let mut groups = 0u64;
        for p in &sorted {
            if groups & (1u64 << p.group) != 0 {
                return Err(LfmExecError::Internal("a group holds more than one piece"));
            }
            groups |= 1u64 << p.group;
        }
        // Every arena tiled exactly: pieces in order, no gap, no overlap, no
        // word past the arena's length.
        for (a, &len) in schema.iter().enumerate() {
            let mut at = 0u32;
            for p in sorted.iter().filter(|p| p.arena as usize == a) {
                if p.start != at || p.len == 0 {
                    return Err(LfmExecError::Internal(
                        "the pieces do not tile an arena (a gap, an overlap or an empty piece)",
                    ));
                }
                at = at
                    .checked_add(p.len)
                    .ok_or(LfmExecError::Internal("a piece past the arena"))?;
            }
            if at != len {
                return Err(LfmExecError::Internal(
                    "the pieces do not cover an arena to its length",
                ));
            }
        }
        if sorted.iter().any(|p| p.arena as usize >= schema.len()) {
            return Err(LfmExecError::Internal(
                "a piece of an arena the program does not have",
            ));
        }
        let mut by_arena: Vec<Vec<(u32, u32, usize)>> = vec![Vec::new(); schema.len()];
        for p in &sorted {
            by_arena[p.arena as usize].push((p.start, p.len, p.group));
        }
        let group_at = |arena: ArenaId, index: u32| -> u64 {
            let Some(ps) = by_arena.get(arena as usize) else {
                return 0;
            };
            let at = ps.partition_point(|&(start, _, _)| start <= index);
            match at.checked_sub(1).and_then(|i| ps.get(i)) {
                Some(&(start, len, g)) if index - start < len => 1u64 << g,
                _ => 0,
            }
        };
        let (need, need_pass, prebuilt) = if setup_fast {
            // The schedule on a thread of its own, beside the need pass: both
            // read the program and nothing else.
            std::thread::scope(|scope| {
                let schedule = scope.spawn(|| {
                    let t = Instant::now();
                    let levels = exec_schedule::build_with_merge(program, 1);
                    (levels, t.elapsed().as_secs_f64())
                });
                let t = Instant::now();
                let need = Self::need_of_pieced(program, group_at);
                let need_pass = t.elapsed().as_secs_f64();
                let prebuilt = schedule
                    .join()
                    .map_err(|_| LfmExecError::Internal("the schedule's thread panicked"))?;
                Ok::<_, LfmExecError>((need, need_pass, Some(prebuilt)))
            })?
        } else {
            let t = Instant::now();
            let need = Self::need_of_pieced(program, group_at);
            (need, t.elapsed().as_secs_f64(), None)
        };
        let mut streamed = Self::start(
            program,
            hasher,
            need,
            Vec::new(),
            sorted,
            groups,
            lean_tap,
            bucketed,
            prebuilt,
            setup_fast,
            in_order,
        )?;
        streamed.split.need_pass = need_pass;
        streamed.m.pieces = by_arena
            .iter()
            .map(|ps| {
                ps.iter()
                    .map(|&(start, len, _)| (start, len, &[][..]))
                    .collect()
            })
            .collect();
        // `start` ran the first wave before the pieces were in place, but that
        // wave holds only the instructions that read no arena.
        Ok(streamed)
    }

    /// The forward pass: each address's group set, then each instruction's;
    /// a hint adds `hint_group(arena, index)`.
    fn need_of(program: &LfmProgram, hint_group: impl Fn(ArenaId, u32) -> u64) -> Vec<u64> {
        Self::forward(program, |instr| match instr {
            Instr::Hint { arena, index, .. } | Instr::HintOn { arena, index, .. } => {
                hint_group(*arena, *index)
            }
            _ => 0,
        })
    }

    /// [`Self::need_of`] for pieces: a `HintOn` needs the pieces of both of
    /// its words.
    fn need_of_pieced(program: &LfmProgram, group_at: impl Fn(ArenaId, u32) -> u64) -> Vec<u64> {
        Self::forward(program, |instr| match instr {
            Instr::Hint { arena, index, .. } => group_at(*arena, *index),
            Instr::HintOn {
                arena, index, alt, ..
            } => group_at(*arena, *index) | group_at(*arena, *alt),
            _ => 0,
        })
    }

    fn forward(program: &LfmProgram, hint: impl Fn(&Instr) -> u64) -> Vec<u64> {
        let mut addr_need = vec![0u64; program.num_addrs as usize];
        let mut need = vec![0u64; program.instrs.len()];
        let mut scratch: Vec<Addr> = Vec::with_capacity(32);
        for (i, instr) in program.instrs.iter().enumerate() {
            scratch.clear();
            instr.schedule_reads_into(&mut scratch);
            let n = scratch
                .iter()
                .map(|r| addr_need.get(r.0 as usize).copied().unwrap_or(0))
                .fold(0u64, |a, b| a | b)
                | hint(instr);
            need[i] = n;
            scratch.clear();
            instr.writes_into(&mut scratch);
            for w in &scratch {
                if let Some(slot) = addr_need.get_mut(w.0 as usize) {
                    *slot = n;
                }
            }
        }
        need
    }

    #[allow(clippy::too_many_arguments)]
    fn start(
        program: &'p LfmProgram,
        hasher: &'p H,
        need: Vec<u64>,
        group_of: Vec<usize>,
        pieces: Vec<ArenaPiece>,
        groups: u64,
        lean_tap: bool,
        bucketed: bool,
        prebuilt: Option<(LevelSchedule, f64)>,
        cached_buckets: bool,
        in_order: bool,
    ) -> Result<Self, LfmExecError> {
        let schema = &program.arena_schema.lens;
        let t = Instant::now();
        let (levels, schedule_secs) = match prebuilt {
            Some(built) => built,
            None => {
                let levels = exec_schedule::build_with_merge(program, 1);
                let secs = t.elapsed().as_secs_f64();
                (levels, secs)
            }
        };
        let t_buckets = Instant::now();
        let buckets = bucketed.then(|| {
            if in_order {
                WaveBuckets::build_in_order(&need, cached_buckets)
            } else {
                WaveBuckets::build(&levels, &need, cached_buckets)
            }
        });
        let bucket_build = t_buckets.elapsed().as_secs_f64();
        // Bucketed, the waves read the buckets' sets, never `need` again.
        let need = if bucketed { Vec::new() } else { need };
        let mut split = ExecSplit {
            depth_pass: schedule_secs,
            levels: levels.levels(),
            ..ExecSplit::default()
        };
        let t = Instant::now();
        let m = Machine {
            memory: WriteOnceMemory::new(program.num_addrs as usize),
            arenas: vec![&[]; schema.len()],
            pieces: Vec::new(),
            caps: Vec::new(),
        };
        let records = LfmRecords::with_capacity(&program.groups, program.hash16());
        let public_words = Vec::with_capacity(program.groups.public.real_rows);
        split.setup = t.elapsed().as_secs_f64();
        split.record_bytes = LfmRecords::bytes(&program.groups, program.hash16());
        let mut streamed = Self {
            program,
            hasher,
            levels,
            need,
            group_of,
            pieces,
            groups,
            landed: 0,
            ran: 0,
            m,
            records,
            public_words,
            split,
            lean_tap: lean_tap.then(Vec::new),
            buckets,
        };
        streamed.split.bucket_build = bucket_build;
        let t = Instant::now();
        streamed.wave(None)?;
        streamed.split.first_wave = t.elapsed().as_secs_f64();
        Ok(streamed)
    }

    /// Group `group`'s piece has landed with `words`: runs every instruction
    /// whose last group it is. Only for a pieced execution.
    pub fn land_piece(&mut self, group: usize, words: &'a [LfmWord]) -> Result<(), LfmExecError> {
        if group >= 64 || self.landed & (1u64 << group) != 0 {
            return Err(LfmExecError::Internal(
                "a group landed twice, or is out of range",
            ));
        }
        let piece = *self
            .pieces
            .iter()
            .find(|p| p.group == group)
            .ok_or(LfmExecError::Internal("a group with no piece"))?;
        if words.len() != piece.len as usize {
            return Err(LfmExecError::ArenaLenMismatch {
                arena: piece.arena,
                expected: piece.len,
                found: words.len(),
            });
        }
        let slot = self
            .m
            .pieces
            .get_mut(piece.arena as usize)
            .and_then(|ps| ps.iter_mut().find(|p| p.0 == piece.start))
            .ok_or(LfmExecError::Internal("a piece the machine does not hold"))?;
        slot.2 = words;
        let before = self.landed;
        self.landed |= 1u64 << group;
        self.wave(Some(before))
    }

    /// Group `group` has landed with `arenas` (its arenas, in arena order): runs
    /// every instruction whose last group it is.
    pub fn land(&mut self, group: usize, arenas: &'a [Vec<LfmWord>]) -> Result<(), LfmExecError> {
        if !self.pieces.is_empty() {
            return Err(LfmExecError::Internal(
                "a pieced execution lands pieces (land_piece)",
            ));
        }
        if group >= 64 || self.landed & (1u64 << group) != 0 {
            return Err(LfmExecError::Internal(
                "a group landed twice, or is out of range",
            ));
        }
        let ids: Vec<usize> = (0..self.group_of.len())
            .filter(|&a| self.group_of[a] == group)
            .collect();
        if ids.len() != arenas.len() {
            return Err(LfmExecError::ArenaCountMismatch {
                expected: ids.len(),
                found: arenas.len(),
            });
        }
        let schema = &self.program.arena_schema.lens;
        for (&a, words) in ids.iter().zip(arenas) {
            if words.len() != schema[a] as usize {
                return Err(LfmExecError::ArenaLenMismatch {
                    arena: a as u32,
                    expected: schema[a],
                    found: words.len(),
                });
            }
            self.m.arenas[a] = words;
        }
        let before = self.landed;
        self.landed |= 1u64 << group;
        self.wave(Some(before))
    }

    /// Runs the instructions whose groups have all landed and had not all
    /// landed `before` (every instruction that reads no arena, at `None`).
    fn wave(&mut self, before: Option<u64>) -> Result<(), LfmExecError> {
        if self.buckets.as_ref().is_some_and(WaveBuckets::in_order) {
            return self.wave_in_order(before);
        }
        if self.buckets.is_some() {
            return self.wave_bucketed(before);
        }
        let (need, landed) = (&self.need, self.landed);
        let keep = |i: usize| {
            let n = need[i];
            n & !landed == 0 && before.is_none_or(|b| n & !b != 0)
        };
        self.ran += run_levels(
            self.program,
            &self.levels,
            self.hasher,
            PRODUCTION_COALESCE_BELOW,
            &mut self.m,
            &mut self.records,
            &mut self.public_words,
            &mut self.split,
            Some(&keep),
            self.lean_tap.as_mut(),
        )?;
        Ok(())
    }

    /// [`Self::wave`] over the buckets ([`WaveBuckets`]): the picked buckets'
    /// rows and instructions merged back, level by level, into each level's
    /// own order, then run as `run_levels` runs a level.
    fn wave_bucketed(&mut self, before: Option<u64>) -> Result<(), LfmExecError> {
        let Some(b) = self.buckets.as_ref() else {
            return Err(LfmExecError::Internal("a bucketed wave without buckets"));
        };
        let picked = b.picked(self.landed, before);
        // Each picked bucket's next hash run and next other run.
        let mut hash_at = vec![0usize; picked.len()];
        let mut other_at = vec![0usize; picked.len()];
        let (mut pos, mut rows, mut others): (Vec<u32>, Vec<u32>, Vec<u32>) =
            (Vec::new(), Vec::new(), Vec::new());
        let mut computed: Vec<Result<HashOut, LfmExecError>> = Vec::new();
        let mut ran = 0usize;
        loop {
            // The lowest level any picked bucket still holds.
            let mut next = u32::MAX;
            for (j, &k) in picked.iter().enumerate() {
                if let Some(run) = b.hash_runs[k].get(hash_at[j]) {
                    next = next.min(run.0);
                }
                if let Some(run) = b.other_runs[k].get(other_at[j]) {
                    next = next.min(run.0);
                }
            }
            if next == u32::MAX {
                break;
            }
            let d = next as usize;
            // That level's rows and instructions from every picked bucket, in
            // the level's own order (positions are distinct across buckets).
            pos.clear();
            for (j, &k) in picked.iter().enumerate() {
                if let Some(&(level, start, len)) = b.hash_runs[k].get(hash_at[j])
                    && level == next
                {
                    pos.extend_from_slice(&b.hash_pos[k][start as usize..(start + len) as usize]);
                    hash_at[j] += 1;
                }
            }
            #[cfg(test)]
            if pos.windows(2).any(|w| w[0] > w[1]) {
                wave_trace::note_reordered();
            }
            pos.sort_unstable();
            let level_rows = self.levels.hashes_at(d);
            rows.clear();
            rows.extend(pos.iter().map(|&p| level_rows[p as usize]));
            pos.clear();
            for (j, &k) in picked.iter().enumerate() {
                if let Some(&(level, start, len)) = b.other_runs[k].get(other_at[j])
                    && level == next
                {
                    pos.extend_from_slice(&b.other_pos[k][start as usize..(start + len) as usize]);
                    other_at[j] += 1;
                }
            }
            #[cfg(test)]
            if pos.windows(2).any(|w| w[0] > w[1]) {
                wave_trace::note_reordered();
            }
            pos.sort_unstable();
            let level_others = self.levels.others_at(d);
            others.clear();
            others.extend(pos.iter().map(|&p| level_others[p as usize]));
            ran += run_level(
                self.program,
                &self.levels,
                self.hasher,
                PRODUCTION_COALESCE_BELOW,
                &mut self.m,
                &mut self.records,
                &mut self.public_words,
                &mut self.split,
                &rows,
                &others,
                &mut computed,
                self.lean_tap.as_mut(),
            )?;
        }
        self.ran += ran;
        Ok(())
    }

    /// Merge ready buckets by instruction index and execute on the caller. Program order respects
    /// dependencies, and earlier waves have published inputs outside this wave.
    fn wave_in_order(&mut self, before: Option<u64>) -> Result<(), LfmExecError> {
        let Some(b) = self.buckets.as_ref() else {
            return Err(LfmExecError::Internal("an in-order wave without buckets"));
        };
        let picked = b.picked(self.landed, before);
        let mut heads = vec![0usize; picked.len()];
        let (mut ran, mut hashes) = (0usize, 0usize);
        let t = Instant::now();
        loop {
            // The picked bucket with the lowest next index, and the lowest
            // next index of the others: run the first up to the second.
            let (mut best, mut first, mut limit) = (usize::MAX, u32::MAX, u32::MAX);
            for (j, &k) in picked.iter().enumerate() {
                if let Some(&i) = b.order[k].get(heads[j]) {
                    if i < first {
                        limit = first;
                        first = i;
                        best = j;
                    } else if i < limit {
                        limit = i;
                    }
                }
            }
            if best == usize::MAX {
                break;
            }
            let run = &b.order[picked[best]];
            while let Some(&i) = run.get(heads[best]) {
                if i >= limit {
                    break;
                }
                heads[best] += 1;
                let i = i as usize;
                #[cfg(test)]
                wave_trace::note_index(i);
                let instr = &self.program.instrs[i];
                let slot = self.levels.record_row(i);
                match instr {
                    Instr::Hash { .. } | Instr::Hash16(_) | Instr::B3l(_) => {
                        let out = hash_one(&self.m.memory, self.hasher, instr)?;
                        apply_hash_out(
                            &mut self.m,
                            &mut self.records,
                            self.lean_tap.as_mut(),
                            instr,
                            slot,
                            &out,
                        )?;
                        hashes += 1;
                    }
                    _ => step(
                        &mut self.m,
                        &mut self.records,
                        &mut self.public_words,
                        instr,
                        self.hasher,
                        Sink::Slot(slot),
                    )?,
                }
                ran += 1;
            }
        }
        let secs = t.elapsed().as_secs_f64();
        self.split.serial_hashes += hashes;
        self.split.residue += secs;
        self.ran += ran;
        Ok(())
    }

    /// The wave buckets, for a test: each bucket's set of groups and its
    /// instructions' program indices, ascending (from its level positions
    /// for level-order buckets, its order for in-order ones), sorted by set.
    /// `None` when the waves are not bucketed.
    #[cfg(test)]
    pub(crate) fn buckets_for_test(&self) -> Option<Vec<(u64, Vec<u32>)>> {
        let b = self.buckets.as_ref()?;
        let mut out: Vec<(u64, Vec<u32>)> = (0..b.masks.len())
            .map(|k| {
                let mut ix: Vec<u32> = if b.in_order() {
                    b.order[k].clone()
                } else {
                    let mut v = Vec::new();
                    for &(d, start, len) in &b.hash_runs[k] {
                        let rows = self.levels.hashes_at(d as usize);
                        for &p in &b.hash_pos[k][start as usize..(start + len) as usize] {
                            v.push(self.levels.instr_of_row(rows[p as usize]) as u32);
                        }
                    }
                    for &(d, start, len) in &b.other_runs[k] {
                        let others = self.levels.others_at(d as usize);
                        for &p in &b.other_pos[k][start as usize..(start + len) as usize] {
                            v.push(others[p as usize]);
                        }
                    }
                    v
                };
                ix.sort_unstable();
                (b.masks[k], ix)
            })
            .collect();
        out.sort();
        Some(out)
    }

    /// Where the execution's time has gone so far ([`ExecSplit`]).
    pub fn split(&self) -> &ExecSplit {
        &self.split
    }

    /// Instructions run so far.
    pub fn ran(&self) -> usize {
        self.ran
    }

    /// The lean BLAKE3 compressions the waves since the last take wrote, each
    /// with its record row (a compression's ordinal), in the order they ran;
    /// empty unless the execution taps them ([`Self::new_pieced_tapped`]).
    /// Every compression comes out exactly once over the execution.
    pub fn take_lean_tap(&mut self) -> Vec<(u32, B3lValues)> {
        self.lean_tap
            .as_mut()
            .map(core::mem::take)
            .unwrap_or_default()
    }

    /// The execution, once every group has landed: [`execute`]'s, word for word.
    pub fn finish(mut self) -> Result<LfmExecution, LfmExecError> {
        if self.landed != self.groups {
            return Err(LfmExecError::Internal(
                "a streamed execution finished before every group landed",
            ));
        }
        if self.ran != self.program.instrs.len() {
            return Err(LfmExecError::Internal(
                "a streamed execution ran a different number of instructions than the program has",
            ));
        }
        public_rows_fit(&self.public_words, self.program.groups.public.real_rows)?;
        // SAFETY: every instruction ran exactly once (each in the one wave in
        // which its last group landed; `ran` counts them) and every wave
        // returned `Ok`, so every record slot the schedule hands out was
        // written — `LfmRecords::commit_slots`'s condition, as in `execute`;
        // and the public words' capacity covers the rows set (checked above).
        unsafe {
            self.records
                .commit_slots(&self.program.groups, self.program.hash16());
            self.public_words
                .set_len(self.program.groups.public.real_rows);
        }
        Ok(LfmExecution {
            records: self.records,
            public_words: self.public_words,
            memory: self.m.memory,
            split: self.split,
        })
    }
}

/// Compute independent hashes at each level with shared reads. Apply outputs and record slots on
/// the owner before running that level's non-hash instructions. An incorrect schedule that reads an
/// early input fails with [`LfmExecError::ReadBeforeWrite`] before any worker writes memory.
///
/// Apply rows in ascending slot order. For a streamed wave, `keep` restricts the instructions while
/// preserving schedule order. Return the number executed.
#[allow(clippy::too_many_arguments)]
fn run_levels(
    program: &LfmProgram,
    levels: &LevelSchedule,
    hasher: &(impl LfmHasher + Sync),
    coalesce_below: usize,
    m: &mut Machine<'_>,
    records: &mut LfmRecords,
    public_words: &mut Vec<(u32, LfmWord)>,
    split: &mut ExecSplit,
    keep: Option<&dyn Fn(usize) -> bool>,
    mut lean_tap: Option<&mut Vec<(u32, B3lValues)>>,
) -> Result<usize, LfmExecError> {
    // One buffer, reused by every level, so a 2,237-level program allocates once
    // rather than 2,237 times. It grows to the widest level and stays there:
    // ~3.4 MiB on a wrap, ~4.8 MiB on a node.
    let mut computed: Vec<Result<HashOut, LfmExecError>> = Vec::new();
    // A wave's share of a level, when `keep` filters: the same order, a subset.
    let (mut kept_rows, mut kept_others): (Vec<u32>, Vec<u32>) = (Vec::new(), Vec::new());
    let mut ran = 0usize;

    for d in 0..levels.levels() {
        let rows = match keep {
            None => levels.hashes_at(d),
            Some(keep) => {
                kept_rows.clear();
                kept_rows.extend(
                    levels
                        .hashes_at(d)
                        .iter()
                        .filter(|&&row| keep(levels.instr_of_row(row))),
                );
                &kept_rows
            }
        };
        let others = match keep {
            None => levels.others_at(d),
            Some(keep) => {
                kept_others.clear();
                kept_others.extend(levels.others_at(d).iter().filter(|&&i| keep(i as usize)));
                &kept_others
            }
        };
        ran += run_level(
            program,
            levels,
            hasher,
            coalesce_below,
            m,
            records,
            public_words,
            split,
            rows,
            others,
            &mut computed,
            lean_tap.as_deref_mut(),
        )?;
    }
    Ok(ran)
}

/// One level's share of a wave: its hash `rows` (rows of the level, in the
/// level's order) computed and applied, then its `others` (instructions of
/// the level, in program order) stepped. Returns how many ran.
#[allow(clippy::too_many_arguments)]
fn run_level(
    program: &LfmProgram,
    levels: &LevelSchedule,
    hasher: &(impl LfmHasher + Sync),
    coalesce_below: usize,
    m: &mut Machine<'_>,
    records: &mut LfmRecords,
    public_words: &mut Vec<(u32, LfmWord)>,
    split: &mut ExecSplit,
    rows: &[u32],
    others: &[u32],
    computed: &mut Vec<Result<HashOut, LfmExecError>>,
    mut lean_tap: Option<&mut Vec<(u32, B3lValues)>>,
) -> Result<usize, LfmExecError> {
    #[cfg(test)]
    wave_trace::note(rows, others);
    let mut ran = rows.len();

    let t = Instant::now();
    if rows.len() < coalesce_below {
        // Narrow: a fork/join for a handful of permutations costs more than
        // it saves, and on a box up to four sibling proofs are sharing this
        // pool. 79% of a wrap's levels come through here holding 1.1% of its
        // hashes.
        computed.clear();
        for &row in rows {
            let instr = &program.instrs[levels.instr_of_row(row)];
            computed.push(hash_one(&m.memory, hasher, instr));
        }
        // Time the hashes evaluated on this thread as a serial reference for the parallel phase.
        split.serial_hashes += rows.len();
        split.serial_hash_secs += t.elapsed().as_secs_f64();
    } else {
        compute_level(&m.memory, hasher, program, levels, rows, computed);
        split.parallel_levels += 1;
        split.parallel_hashes += rows.len();
    }
    split.hash_phase += t.elapsed().as_secs_f64();

    // ⓘ The FIRST failure by row number, not whichever worker finished
    // first: the same program must report the same address on every run, or
    // the mutation gate below it is flaky and the campaign's error messages
    // stop being comparable between arms.
    let t = Instant::now();
    for (&row, out) in rows.iter().zip(computed.iter()) {
        let row_value = match out {
            Ok(r) => r,
            Err(e) => return Err(e.clone()),
        };
        let index = levels.instr_of_row(row);
        let instr = &program.instrs[index];
        let slot = levels.record_row(index);
        apply_hash_out(m, records, lean_tap.as_deref_mut(), instr, slot, row_value)?;
    }
    split.apply += t.elapsed().as_secs_f64();

    // The level's non-hash work. It may read this level's hashes and each
    // other, so it stays serial and in program order — which is a
    // topological order, so that is enough.
    let t = Instant::now();
    ran += others.len();
    for &i in others {
        let i = i as usize;
        step(
            m,
            records,
            public_words,
            &program.instrs[i],
            hasher,
            Sink::Slot(levels.record_row(i)),
        )?;
    }
    split.residue += t.elapsed().as_secs_f64();
    Ok(ran)
}

/// A hash instruction's computed `out` applied: its outputs written and its
/// record put in its own chip's slot `slot` (and, for a lean compression, a
/// copy handed to `lean_tap`).
fn apply_hash_out(
    m: &mut Machine<'_>,
    records: &mut LfmRecords,
    lean_tap: Option<&mut Vec<(u32, B3lValues)>>,
    instr: &Instr,
    slot: u32,
    out: &HashOut,
) -> Result<(), LfmExecError> {
    // The hash chip's row goes through the same slot write as every
    // other chip's: the vector's length is zero until `commit_slots`.
    match (instr, out) {
        // Each entry's slot is its own chip's record row: a level holds
        // the hash chip's rows and the lean compressions' together, so
        // an entry's position among them is neither chip's row.
        (Instr::Hash { mode, outs, .. }, HashOut::Narrow(r)) => {
            hash_apply(&mut m.memory, *mode, outs, r)?;
            Sink::Slot(slot).put(&mut records.hash, r.clone());
        }
        (Instr::Hash16(h), HashOut::Wide(r)) => {
            hash16_apply(&mut m.memory, &h.outs, r)?;
            Sink::Slot(slot).put(&mut records.hash16, (**r).clone());
        }
        (Instr::B3l(op), HashOut::Lean(values, digest)) => {
            b3l_apply(&mut m.memory, op, digest)?;
            if let Some(tap) = lean_tap {
                tap.push((slot, *values));
            }
            Sink::Slot(slot).put(&mut records.b3l, *values);
        }
        _ => {
            return Err(LfmExecError::Internal(
                "the schedule listed a non-hash instruction as a hash row",
            ));
        }
    }
    Ok(())
}

/// A level's computed hash row: a twelve-felt one, or a width-16 one (boxed,
/// so the twelve-felt level buffer keeps its size).
enum HashOut {
    Narrow(HashRow),
    Wide(Box<Hash16Row>),
    /// A lean BLAKE3 compression's values and digest.
    Lean(B3lValues, [u32; 8]),
}

/// One hash instruction's read-only half, dispatched from a program index.
fn hash_one(
    memory: &WriteOnceMemory,
    hasher: &impl LfmHasher,
    instr: &Instr,
) -> Result<HashOut, LfmExecError> {
    match instr {
        Instr::Hash { mode, ins, .. } => {
            hash_compute(memory, hasher, *mode, ins).map(HashOut::Narrow)
        }
        Instr::Hash16(h) => {
            hash16_compute(memory, hasher, &h.ins).map(|r| HashOut::Wide(Box::new(r)))
        }
        Instr::B3l(op) => b3l_compute(memory, op).map(|(v, d)| HashOut::Lean(v, d)),
        _ => Err(LfmExecError::Internal(
            "the schedule listed a non-hash instruction as a hash row",
        )),
    }
}

/// Use Rayon's global pool so concurrent sibling proofs share the worker budget.
#[cfg(feature = "parallel")]
fn compute_level(
    memory: &WriteOnceMemory,
    hasher: &(impl LfmHasher + Sync),
    program: &LfmProgram,
    levels: &LevelSchedule,
    rows: &[u32],
    out: &mut Vec<Result<HashOut, LfmExecError>>,
) {
    use rayon::prelude::*;

    if super::placement::counting() {
        // Report only (`LAMBDA_VM_LEVELS_PLACEMENT`): each job rayon splits
        // off counts its L3 once; the rows and their order are the same.
        rows.par_iter()
            .map_init(super::placement::note_job, |_, &row| {
                hash_one(memory, hasher, &program.instrs[levels.instr_of_row(row)])
            })
            .collect_into_vec(out);
        return;
    }
    rows.par_iter()
        .map(|&row| hash_one(memory, hasher, &program.instrs[levels.instr_of_row(row)]))
        .collect_into_vec(out);
}

/// [`compute_level`] without the feature: the same bodies in order. This is the
/// schedule, not the reference — a `--no-default-features` build still has to
/// produce the same witness, and it does, because the level order alone is what
/// makes the result right.
#[cfg(not(feature = "parallel"))]
fn compute_level(
    memory: &WriteOnceMemory,
    hasher: &(impl LfmHasher + Sync),
    program: &LfmProgram,
    levels: &LevelSchedule,
    rows: &[u32],
    out: &mut Vec<Result<HashOut, LfmExecError>>,
) {
    out.clear();
    out.extend(
        rows.iter()
            .map(|&row| hash_one(memory, hasher, &program.instrs[levels.instr_of_row(row)])),
    );
}

/// Map a failing [`LfmExecError::DivByZero`] address back to its writer and nearby instructions.
/// Assertions lower to a difference divided by zero.
pub fn locate_addr(program: &LfmProgram, addr: u64) -> String {
    use core::fmt::Write as _;

    let writes = |i: &Instr| -> Vec<u64> {
        match i {
            Instr::Const { out, .. } => vec![out.0],
            Instr::BaseAlu { out, .. } | Instr::ExtAlu { out, .. } => vec![out.0],
            Instr::Select { out_l, out_r, .. } => vec![out_l.0, out_r.0],
            Instr::Mux { out, .. } | Instr::CapRead { out, .. } => vec![out.0],
            Instr::CapTable(t) => vec![t.handle.0],
            Instr::BitDec { bits, halves, .. } => bits
                .iter()
                .map(|(a, _)| a.0)
                .chain(halves.iter().flatten().map(|(a, _)| a.0))
                .collect(),
            Instr::Hash { outs, .. } => outs.iter().map(|a| a.0).collect(),
            Instr::Hash16(h) => h.outs.iter().map(|a| a.0).collect(),
            Instr::Unpack { outs, .. } => outs.iter().map(|a| a.0).collect(),
            Instr::Pack { out, .. } => vec![out.0],
            _ => Vec::new(),
        }
    };

    let mut out = String::new();
    let Some(idx) = program
        .instrs
        .iter()
        .position(|i| writes(i).contains(&addr))
    else {
        let _ = writeln!(
            out,
            "addr {addr}: no instruction writes it (an arena word?)"
        );
        return out;
    };
    let _ = writeln!(
        out,
        "addr {addr} written by instruction {idx} of {}:",
        program.instrs.len()
    );
    let lo = idx.saturating_sub(4);
    let hi = (idx + 3).min(program.instrs.len());
    for (k, i) in program.instrs[lo..hi].iter().enumerate() {
        let marker = if lo + k == idx { "→" } else { " " };
        let _ = writeln!(out, "  {marker} [{}] {i:?}", lo + k);
    }
    out
}

/// What a base division `0 / 0` writes: `1`, the machine's convention. The
/// constraint `SEL_DIV·(B·OUT − A) = 0` leaves that quotient free, so a test
/// may name another value (`test_alu::zero_over_zero`) to show that nothing
/// a program decides rests on it.
#[inline]
fn zero_over_zero() -> FE {
    #[cfg(test)]
    if let Some(v) = test_alu::zero_over_zero_value() {
        return v;
    }
    FE::one()
}

/// TEST-ONLY witness choices for `LFM_BALU` rows, per thread, restored when
/// the guard drops. They reach the executor's own arm, so the records,
/// memory and every later instruction follow the chosen value: a coherent
/// witness whose only possible violation is the chosen row's own constraint.
/// The serial schedule ([`execute_serial`]) runs every instruction on the
/// calling thread, which is the one that sees them.
#[cfg(test)]
pub(crate) mod test_alu {
    use std::cell::{Cell, RefCell};

    use crate::tables::types::FE;

    use super::Addr;

    std::thread_local! {
        static ZERO_OVER_ZERO: Cell<Option<FE>> = const { Cell::new(None) };
        static FORGED: RefCell<Vec<(u64, FE)>> = const { RefCell::new(Vec::new()) };
    }

    /// Restores the previous choices when dropped.
    pub(crate) struct Guard {
        zero_over_zero: Option<FE>,
        forged: Vec<(u64, FE)>,
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            ZERO_OVER_ZERO.with(|c| c.set(self.zero_over_zero));
            FORGED.with(|f| *f.borrow_mut() = std::mem::take(&mut self.forged));
        }
    }

    fn guard() -> Guard {
        Guard {
            zero_over_zero: ZERO_OVER_ZERO.with(Cell::get),
            forged: FORGED.with(|f| f.borrow().clone()),
        }
    }

    /// Every base `0 / 0` writes `v` instead of `1` until the guard drops: an
    /// honest witness, since the division constraint holds for any quotient
    /// there.
    pub(crate) fn zero_over_zero(v: FE) -> Guard {
        let g = guard();
        ZERO_OVER_ZERO.with(|c| c.set(Some(v)));
        g
    }

    /// The base ALU rows writing these cells write these values instead,
    /// whatever their inputs (a division by zero included), until the guard
    /// drops: a forged witness.
    pub(crate) fn forge(cells: &[(Addr, FE)]) -> Guard {
        let g = guard();
        FORGED.with(|f| *f.borrow_mut() = cells.iter().map(|(a, v)| (a.0, *v)).collect());
        g
    }

    pub(super) fn zero_over_zero_value() -> Option<FE> {
        ZERO_OVER_ZERO.with(Cell::get)
    }

    pub(super) fn forged(out: Addr) -> Option<FE> {
        FORGED.with(|f| {
            f.borrow()
                .iter()
                .find(|(a, _)| *a == out.0)
                .map(|(_, v)| *v)
        })
    }
}

/// A test's record of what each level's share of each wave ran, in the order
/// it ran: `(hash rows, other instructions)` per non-empty level, across the
/// waves of this thread while recording ([`wave_trace::record`]).
#[cfg(test)]
pub(crate) mod wave_trace {
    use std::cell::RefCell;

    type Trace = Vec<(Vec<u32>, Vec<u32>)>;

    std::thread_local! {
        static TRACE: RefCell<Option<Trace>> = const { RefCell::new(None) };
        static REORDERED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        static INDICES: RefCell<Option<Vec<usize>>> = const { RefCell::new(None) };
    }

    /// An in-order wave ran instruction `i` (recorded under [`indices`]).
    pub(super) fn note_index(i: usize) {
        INDICES.with(|t| {
            if let Some(v) = t.borrow_mut().as_mut() {
                v.push(i);
            }
        });
    }

    /// Runs `f` with the indices in-order waves run on this thread recorded,
    /// in the order they ran; returns its result and the record.
    pub(crate) fn indices<R>(f: impl FnOnce() -> R) -> (R, Vec<usize>) {
        INDICES.with(|t| *t.borrow_mut() = Some(Vec::new()));
        let out = f();
        let v = INDICES.with(|t| t.borrow_mut().take()).unwrap_or_default();
        (out, v)
    }

    /// A bucketed wave's level share whose buckets' positions, one bucket
    /// after another, were not the level's order (the merge reordered them).
    pub(super) fn note_reordered() {
        REORDERED.with(|c| c.set(c.get() + 1));
    }

    /// The level shares the merge reordered on this thread so far.
    pub(crate) fn reordered() -> usize {
        REORDERED.with(std::cell::Cell::get)
    }

    pub(super) fn note(rows: &[u32], others: &[u32]) {
        if rows.is_empty() && others.is_empty() {
            return;
        }
        TRACE.with(|t| {
            if let Some(trace) = t.borrow_mut().as_mut() {
                trace.push((rows.to_vec(), others.to_vec()));
            }
        });
    }

    /// Runs `f` with this thread's waves recorded; returns its result and
    /// the record.
    pub(crate) fn record<R>(f: impl FnOnce() -> R) -> (R, Trace) {
        TRACE.with(|t| *t.borrow_mut() = Some(Vec::new()));
        let out = f();
        let trace = TRACE.with(|t| t.borrow_mut().take()).unwrap_or_default();
        (out, trace)
    }
}
