//! Execute the straight-line LFM program against write-once memory and supplied arenas. Record
//! per-chip witness values. The preprocessed program supplies addresses, selectors and
//! multiplicities. Check duplicate writes and early reads independently of compiler admission.

use std::mem::MaybeUninit;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use math::field::traits::IsPrimeField;

use crate::tables::types::{EXT_DEGREE, FE, FEE, GoldilocksField};

use super::b3l::B3lValues;
use super::compiler::{LfmColumnGroups, LfmProgram};
use super::exec_schedule::{self, LevelSchedule};
use super::instr::{Addr, ArenaId, BaseOp, ExtOp, Instr};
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
    /// A lean BLAKE3 input lane exceeds `u32`. The head's range-checked byte recompositions
    /// would reject it.
    NotU32Half {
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
    /// A cap read's handle names no cap table executed before it (`tag`).
    NoCapTable(u64),
    /// An `Instr::B2l` names a digest length other than the build's
    /// (`b3l_tables::b2l_outlen`), the one `B2L_HEAD`'s IV constraint enforces.
    B2lOffSuiteLength(u8),
    /// An `Instr::B2l` counter word that is not `(base_lo, base_hi, 0, 0)` with `u32` lanes, or
    /// whose count plus the transition (`< 2^32`) is not a `u64`: `B2L_HEAD` has no such row.
    B2lBadCounter {
        addr: u64,
    },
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
    pub a: [FE; EXT_DEGREE],
    pub b: [FE; EXT_DEGREE],
    pub c: [FE; EXT_DEGREE],
    pub out: [FE; EXT_DEGREE],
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
    assert!(size_of::<XaluRow>() == 4 * EXT_DEGREE * 8 && align_of::<XaluRow>() == 8);
    assert!(offset_of!(XaluRow, b) == EXT_DEGREE * 8);
    assert!(offset_of!(XaluRow, c) == 2 * EXT_DEGREE * 8);
    assert!(offset_of!(XaluRow, out) == 3 * EXT_DEGREE * 8);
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

#[derive(Debug, Default)]
pub struct LfmRecords {
    pub num_consts: usize,
    pub balu: Vec<BaluRow>,
    pub xalu: Vec<XaluRow>,
    pub select: Vec<SelectRow>,
    pub bitdec: Vec<BitDecRow>,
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
    /// One `B2L_HEAD` row: a BLAKE2b compression's chaining value, block and byte counter.
    pub b2l: Vec<super::blake2b_lean::B2lValues>,
}

impl LfmRecords {
    /// Reserve each chip's exact witness length from `ColumnGroup::real_rows`. Each instruction of
    /// that chip contributes one record.
    fn with_capacity(groups: &LfmColumnGroups, pinned: bool) -> Self {
        fn records<T>(rows: usize, pinned: bool) -> Vec<T> {
            let bytes = rows.saturating_mul(size_of::<T>());
            // The prelocked pool carves extents within 1 GiB pieces. Leave
            // room for allocator rounding and use the heap for larger tables.
            if pinned && bytes <= 512 << 20 {
                multilinear::pinned::with_pinned_logs(bytes, || Vec::with_capacity(rows))
            } else {
                Vec::with_capacity(rows)
            }
        }
        LfmRecords {
            num_consts: 0,
            balu: records(groups.balu.real_rows, pinned),
            xalu: records(groups.xalu.real_rows, pinned),
            select: records(groups.select.real_rows, pinned),
            bitdec: records(groups.bitdec.real_rows, pinned),
            lanes: records(groups.lanes.real_rows, pinned),
            hint: records(groups.hint.real_rows, pinned),
            public: records(groups.public.real_rows, pinned),
            b3l: records(groups.b3l.real_rows, pinned),
            mux: records(groups.mux.real_rows, pinned),
            cap: records(groups.cap.real_rows, pinned),
            cap_read: records(groups.cap_read.real_rows, pinned),
            b2l: records(groups.b2l.real_rows, pinned),
        }
    }
}

/// Design A13: a view of `v`'s buffer: the same allocation, length zero, never to be dropped
/// or grown.
///
/// # Safety
///
/// The view is written only at rows (within the capacity) no other view or borrow touches
/// while it lives, and is never dropped ([`std::mem::ManuallyDrop`]) nor grown.
unsafe fn alias_vec<T>(v: &mut Vec<T>) -> std::mem::ManuallyDrop<Vec<T>> {
    // SAFETY: the caller's; the view frees nothing (never dropped).
    std::mem::ManuallyDrop::new(unsafe { Vec::from_raw_parts(v.as_mut_ptr(), 0, v.capacity()) })
}

impl LfmRecords {
    /// Design A13: a view of every chip's buffer ([`alias_vec`]), its constant count at zero.
    ///
    /// # Safety
    ///
    /// [`alias_vec`]'s, for every chip.
    unsafe fn alias(&mut self) -> std::mem::ManuallyDrop<LfmRecords> {
        use std::mem::ManuallyDrop as M;
        // SAFETY: the caller's.
        unsafe {
            M::new(LfmRecords {
                num_consts: 0,
                balu: M::into_inner(alias_vec(&mut self.balu)),
                xalu: M::into_inner(alias_vec(&mut self.xalu)),
                select: M::into_inner(alias_vec(&mut self.select)),
                bitdec: M::into_inner(alias_vec(&mut self.bitdec)),
                lanes: M::into_inner(alias_vec(&mut self.lanes)),
                hint: M::into_inner(alias_vec(&mut self.hint)),
                public: M::into_inner(alias_vec(&mut self.public)),
                b3l: M::into_inner(alias_vec(&mut self.b3l)),
                mux: M::into_inner(alias_vec(&mut self.mux)),
                cap: M::into_inner(alias_vec(&mut self.cap)),
                cap_read: M::into_inner(alias_vec(&mut self.cap_read)),
                b2l: M::into_inner(alias_vec(&mut self.b2l)),
            })
        }
    }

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
    unsafe fn commit_slots(&mut self, groups: &LfmColumnGroups) {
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
            balu, xalu, select, bitdec, lanes, hint, public, b3l, mux, cap, cap_read, b2l
        );
    }

    /// Bytes the record vectors hold once filled — what `setup` first-touches.
    fn bytes(groups: &LfmColumnGroups) -> usize {
        groups.balu.real_rows * size_of::<BaluRow>()
            + groups.xalu.real_rows * size_of::<XaluRow>()
            + groups.select.real_rows * size_of::<SelectRow>()
            + groups.bitdec.real_rows * size_of::<BitDecRow>()
            + groups.b3l.real_rows * size_of::<B3lValues>()
            + groups.mux.real_rows * size_of::<MuxRow>()
            + groups.cap_read.real_rows * size_of::<CapReadRow>()
            + groups.b2l.real_rows * size_of::<super::blake2b_lean::B2lValues>()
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
    /// Design A13: each slot in a cell of its own, so a part executed on a thread of its own
    /// ([`Self::write_shared`]) writes its cells through a shared borrow.
    words: Box<[std::cell::UnsafeCell<MaybeUninit<LfmWord>>]>,
    /// Bit `i % 64` of word `i / 64` is "address `i` has been written".
    written: Box<[std::sync::atomic::AtomicU64]>,
}

// SAFETY: a shared borrow writes only through `write_shared`, whose callers write disjoint
// cells that no other thread reads meanwhile (one part's own cells a thread, the parts checked
// independent); its occupancy bits are atomic. Every other write takes `&mut self`.
unsafe impl Sync for WriteOnceMemory {}

impl WriteOnceMemory {
    fn new(num_addrs: usize) -> Self {
        let words: Box<[MaybeUninit<LfmWord>]> = Box::new_uninit_slice(num_addrs);
        // SAFETY: `UnsafeCell<T>` is `repr(transparent)` over `T`: the same layout, the same
        // (uninitialized) contents.
        let words = unsafe {
            Box::from_raw(Box::into_raw(words) as *mut [std::cell::UnsafeCell<MaybeUninit<LfmWord>>])
        };
        WriteOnceMemory {
            words,
            written: (0..num_addrs.div_ceil(64))
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
        }
    }

    /// Design A13: [`Self::write`] through a shared borrow, for a part executed on a thread of
    /// its own.
    ///
    /// # Safety
    ///
    /// No other thread reads or writes `addr` while this runs (each thread writes only its own
    /// part's cells, and reads only those and cells written before the threads started).
    #[inline]
    unsafe fn write_shared(&self, addr: Addr, w: LfmWord) -> Result<(), LfmExecError> {
        use std::sync::atomic::Ordering;
        let i = addr.0 as usize;
        let slot = self
            .words
            .get(i)
            .ok_or(LfmExecError::Internal("address out of range"))?;
        let bits = self
            .written
            .get(i >> 6)
            .ok_or(LfmExecError::Internal("address out of range"))?;
        let mask = 1u64 << (i & 63);
        if bits.load(Ordering::Relaxed) & mask != 0 {
            return Err(LfmExecError::DoubleWrite(addr.0));
        }
        // SAFETY: the caller's: no other thread touches this slot meanwhile.
        unsafe { (*slot.get()).write(w) };
        bits.fetch_or(mask, Ordering::Relaxed);
        Ok(())
    }

    /// The final value at `addr`, or `None` if no instruction wrote it (which
    /// includes an address outside the program's range).
    pub fn get(&self, addr: Addr) -> Option<LfmWord> {
        self.read(addr).ok()
    }

    #[inline]
    fn read(&self, addr: Addr) -> Result<LfmWord, LfmExecError> {
        let i = addr.0 as usize;
        let word = self
            .words
            .get(i)
            .ok_or(LfmExecError::ReadBeforeWrite(addr.0))?;
        let bits = self
            .written
            .get(i >> 6)
            .map_or(0, |b| b.load(std::sync::atomic::Ordering::Relaxed));
        if (bits >> (i & 63)) & 1 == 0 {
            return Err(LfmExecError::ReadBeforeWrite(addr.0));
        }
        // SAFETY: write initializes the slot before publishing its bit. The
        // parallel hash workers can only read this memory through a shared borrow; a part's
        // thread ([`Self::write_shared`]) writes no cell another thread reads.
        Ok(unsafe { (*word.get()).assume_init_read() })
    }

    #[inline]
    fn write(&mut self, addr: Addr, w: LfmWord) -> Result<(), LfmExecError> {
        let i = addr.0 as usize;
        let slot = self
            .words
            .get_mut(i)
            .ok_or(LfmExecError::Internal("address out of range"))?
            .get_mut();
        let bits = self
            .written
            .get_mut(i >> 6)
            .ok_or(LfmExecError::Internal("address out of range"))?
            .get_mut();
        let mask = 1u64 << (i & 63);
        if *bits & mask != 0 {
            return Err(LfmExecError::DoubleWrite(addr.0));
        }
        slot.write(w);
        *bits |= mask;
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

/// A machine's memory: its own, or (design A13, a part executed on a thread of its own) the
/// execution's, written through [`WriteOnceMemory::write_shared`].
enum MemRef<'a> {
    Own(WriteOnceMemory),
    Shared(&'a WriteOnceMemory),
}

struct Machine<'a> {
    memory: MemRef<'a>,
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
        match &mut self.memory {
            MemRef::Own(m) => m.write(addr, w),
            // SAFETY: a shared machine runs one part of a checked-independent execution on its
            // thread ([`StreamedExecution::run_deferred`]): it writes only its part's cells.
            MemRef::Shared(m) => unsafe { m.write_shared(addr, w) },
        }
    }

    /// The memory, for reads.
    #[inline]
    fn mem(&self) -> &WriteOnceMemory {
        match &self.memory {
            MemRef::Own(m) => m,
            MemRef::Shared(m) => m,
        }
    }

    /// The machine's own memory, taken (a shared machine's is not its own).
    fn take_memory(self) -> Result<WriteOnceMemory, LfmExecError> {
        match self.memory {
            MemRef::Own(m) => Ok(m),
            MemRef::Shared(_) => Err(LfmExecError::Internal("a part's machine owns no memory")),
        }
    }

    #[inline]
    fn read_word(&self, addr: Addr) -> Result<LfmWord, LfmExecError> {
        self.mem().read(addr)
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

/// A lean BLAKE2b compression's values: its chaining value (the parameter-block IV under the IV)
/// and its block, every `u32` lane read checked below `2^32`.
fn b2l_compute(
    memory: &WriteOnceMemory,
    op: &super::instr::B2lOperands,
) -> Result<super::blake2b_lean::B2lValues, LfmExecError> {
    use super::instr::{B2lCv, B2lHalf};
    if usize::from(op.outlen) != super::b3l_tables::b2l_outlen() {
        return Err(LfmExecError::B2lOffSuiteLength(op.outlen));
    }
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
        B2lCv::Iv => super::blake2b_lean::param_iv(usize::from(op.outlen)),
        B2lCv::Words(ws) => {
            let mut lanes = [0u32; 16];
            for (j, cell) in ws.iter().enumerate() {
                lanes[4 * j..4 * j + 4].copy_from_slice(&u32_word(*cell)?);
            }
            core::array::from_fn(|i| u64::from(lanes[2 * i]) | (u64::from(lanes[2 * i + 1]) << 32))
        }
    };
    let mut block = [0u8; super::blake2b_lean::BLOCK_BYTES];
    for (k, half) in op.halves.iter().enumerate() {
        let bytes = &mut block[64 * k..64 * k + 64];
        match half {
            B2lHalf::Lanes(ws) => {
                for (j, cell) in ws.iter().enumerate() {
                    for (l, x) in u32_word(*cell)?.into_iter().enumerate() {
                        let at = 16 * j + 4 * l;
                        bytes[at..at + 4].copy_from_slice(&x.to_le_bytes());
                    }
                }
            }
            B2lHalf::Felts(ws) => {
                let (a, b) = (memory.read(ws[0])?, memory.read(ws[1])?);
                let felts: [FE; 8] = core::array::from_fn(|f| if f < 4 { a[f] } else { b[f - 4] });
                bytes.copy_from_slice(&super::b3l::felt_block(&felts));
            }
        }
    }
    let t = match op.ctr {
        None => op.t,
        Some(cell) => {
            let bad = LfmExecError::B2lBadCounter { addr: cell.0 };
            let w = memory.read(cell)?;
            if w[2] != FE::zero() || w[3] != FE::zero() || op.t >= 1 << 32 {
                return Err(bad);
            }
            let (lo, hi) = (super::b3l::lane_u32(&w[0]), super::b3l::lane_u32(&w[1]));
            let (Some(lo), Some(hi)) = (lo, hi) else {
                return Err(bad);
            };
            (u64::from(lo) | (u64::from(hi) << 32))
                .checked_add(op.t)
                .ok_or(bad)?
        }
    };
    Ok(super::blake2b_lean::B2lValues { h, block, t })
}

/// A lean BLAKE3 compression's writes: the digest's two words, and the
/// reversed digest's when the row has them.
fn b3l_apply(
    memory: &mut Machine<'_>,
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

/// Execute one instruction using the shared serial and level-schedule arms. The level schedule
/// computes and applies hash rows separately.
fn step(
    m: &mut Machine<'_>,
    records: &mut LfmRecords,
    public_words: &mut Vec<(u32, LfmWord)>,
    instr: &Instr,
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
                        FEE::new(ae.value().map(|a| a * bb))
                    }
                };
                m.write(*out, ext_word(&oe))?;
                let lanes = |e: &FEE| -> [FE; EXT_DEGREE] { *e.value() };
                sink.put(
                    &mut records.xalu,
                    XaluRow {
                        a: lanes(&ae),
                        b: bv_base.map_or_else(
                            || lanes(&be),
                            |bb| core::array::from_fn(|i| if i == 0 { bb } else { FE::zero() }),
                        ),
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
                #[cfg(test)]
                let (tag, at, word) = match test_cap_answer::get(out.0) {
                    Some(f) => (f.tag.unwrap_or(tag), f.index.unwrap_or(at), f.word),
                    None => (tag, at, word),
                };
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
            Instr::B3l(op) => {
                let (values, digest) = b3l_compute(m.mem(), op)?;
                b3l_apply(m, op, &digest)?;
                sink.put(&mut records.b3l, values);
            }
            Instr::B2l(op) => {
                let values = b2l_compute(m.mem(), op)?;
                let out = values.output(op.last);
                for (cell, word) in op.outs.iter().zip(super::blake2b_lean::out_words(&out)) {
                    m.write(*cell, word)?;
                }
                if let Some((cell, _)) = op.tail {
                    m.write(cell, super::blake2b_lean::tail_word(&out))?;
                }
                if let Some(rev) = &op.rev {
                    let words = super::blake2b_lean::reversed_words(&out);
                    for (cell, word) in rev.outs.iter().zip(words) {
                        m.write(*cell, word)?;
                    }
                }
                sink.put(&mut records.b2l, values);
            }
            Instr::Hint {
                arena, index, out, ..
            } => {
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
    /// Design A13: the parts run at once ([`StreamedExecution::run_deferred`]): how many, the
    /// seconds to their end, and to the end of the instructions after them.
    pub parts_at_once: Option<(usize, f64, f64)>,
}

impl ExecSplit {
    /// Seconds per permutation, measured off the coalesced levels.
    pub fn secs_per_perm(&self) -> f64 {
        if self.serial_hashes == 0 {
            return 0.0;
        }
        self.serial_hash_secs / self.serial_hashes as f64
    }
}

/// Emit the witness in serial or by depth level. See [`super::exec_schedule`] for dependency order
/// and [`hash_compute`] for the read-only parallel phase.
pub fn execute_scheduled(
    program: &LfmProgram,
    arenas: &[Vec<LfmWord>],
    schedule: Schedule,
) -> Result<LfmExecution, LfmExecError> {
    execute_inner(program, arenas, schedule, 1)
}

/// The production entry point. Signature unchanged; the schedule comes from the
/// environment so every existing caller keeps working and the box arms select an
/// arm per process.
pub fn execute(
    program: &LfmProgram,
    arenas: &[Vec<LfmWord>],
) -> Result<LfmExecution, LfmExecError> {
    execute_inner(program, arenas, default_schedule(), 1)
}

/// `LFM_EXEC_PARALLEL=0` selects the serial loop. The setting is cached per process, so tests
/// select both schedules through [`execute_scheduled`].
pub fn default_schedule() -> Schedule {
    static ON: std::sync::OnceLock<Schedule> = std::sync::OnceLock::new();
    *ON.get_or_init(
        // An EMPTY value reads as unset: `FOO= cmd` is the shell's way of
        // clearing a variable, and panicking on it would fail a run for a
        // spelling of "default".
        || match math::env_word::switch_or("LFM_EXEC_PARALLEL", true) {
            false => Schedule::Serial,
            true => Schedule::LevelParallel {
                coalesce_below: PRODUCTION_COALESCE_BELOW,
            },
        },
    )
}

/// Run merged levels in a rejection test. A hash with an input from its own batch must fail with
/// [`LfmExecError::ReadBeforeWrite`].
#[cfg(test)]
pub fn execute_serial(
    program: &LfmProgram,
    arenas: &[Vec<LfmWord>],
) -> Result<LfmExecution, LfmExecError> {
    execute_inner(program, arenas, Schedule::Serial, 1)
}

#[cfg(test)]
pub fn execute_with_merged_levels(
    program: &LfmProgram,
    arenas: &[Vec<LfmWord>],
    coalesce_below: usize,
    merge: u32,
) -> Result<LfmExecution, LfmExecError> {
    execute_inner(
        program,
        arenas,
        Schedule::LevelParallel { coalesce_below },
        merge,
    )
}

fn execute_inner(
    program: &LfmProgram,
    arenas: &[Vec<LfmWord>],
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
        memory: MemRef::Own(WriteOnceMemory::new(program.num_addrs as usize)),
        arenas: arenas.iter().map(Vec::as_slice).collect(),
        pieces: Vec::new(),
        caps: Vec::new(),
    };
    let mut records = LfmRecords::with_capacity(&program.groups, false);
    let mut public_words = Vec::with_capacity(program.groups.public.real_rows);
    split.setup = t.elapsed().as_secs_f64();
    split.record_bytes = LfmRecords::bytes(&program.groups);

    match &levels {
        None => {
            let t = Instant::now();
            for instr in &program.instrs {
                step(&mut m, &mut records, &mut public_words, instr, Sink::Push)?;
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
                records.commit_slots(&program.groups);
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
            program.groups.lanes.real_rows,
            program.groups.hint.real_rows,
            program.groups.public.real_rows,
        ],
        "record counts must equal the emitted column-group row counts"
    );

    Ok(LfmExecution {
        records,
        public_words,
        memory: m.take_memory()?,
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
pub struct StreamedExecution<'p, 'a> {
    program: &'p LfmProgram,
    levels: Arc<LevelSchedule>,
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
    buckets: Option<Arc<WaveBuckets>>,
    /// Design A13: the program's independent parts and each instruction's groups, when its setup
    /// was made by parts ([`pieced_setup_by_parts`]); `defer` once [`Self::defer_parts`] took
    /// them, and the group pieces landed and kept for [`Self::run_deferred`] (`deferred`).
    parts: Option<PartsAndNeed>,
    defer: bool,
    deferred: u64,
    tail_ran: bool,
}

/// Design A13: a program's independent parts and each instruction's groups
/// ([`StreamedExecution::defer_parts`]).
type PartsAndNeed = (Arc<Vec<exec_schedule::PartRange>>, Arc<Vec<u64>>);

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

impl<'p, 'a> StreamedExecution<'p, 'a> {
    /// A streamed execution of `program`, its arenas in groups (`group_of[a]` is
    /// arena `a`'s group, at most 64 groups); runs everything that reads no
    /// arena now.
    pub fn new(program: &'p LfmProgram, group_of: Vec<usize>) -> Result<Self, LfmExecError> {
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
            Arc::new(need),
            group_of,
            Vec::new(),
            groups,
            false,
            false,
            None,
            None,
            false,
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
    /// A hint needs the group of the piece that holds its word; an index in no piece reads as no group, and the
    /// read itself is then refused, as unstreamed.
    pub fn new_pieced(
        program: &'p LfmProgram,
        pieces: Vec<ArenaPiece>,
    ) -> Result<Self, LfmExecError> {
        Self::new_pieced_tapped(program, pieces, false)
    }

    /// [`Self::new_pieced_tapped`] whose waves walk only the instructions the
    /// landing completes (`bucketed`, [`WaveBuckets`]) instead of filtering
    /// the whole program each time: the same instructions in the same order
    /// each wave, so the same execution.
    pub fn new_pieced_bucketed(
        program: &'p LfmProgram,
        pieces: Vec<ArenaPiece>,
        lean_tap: bool,
        bucketed: bool,
    ) -> Result<Self, LfmExecError> {
        Self::pieced_with(
            program, pieces, lean_tap, bucketed, false, false, None, false,
        )
    }

    /// Optionally build the level schedule alongside the arena dependency pass. The fast setup must
    /// produce the same groups and order.
    pub fn new_pieced_setup(
        program: &'p LfmProgram,
        pieces: Vec<ArenaPiece>,
        lean_tap: bool,
        bucketed: bool,
        setup_fast: bool,
    ) -> Result<Self, LfmExecError> {
        Self::pieced_with(
            program, pieces, lean_tap, bucketed, setup_fast, false, None, false,
        )
    }

    /// Optionally execute a wave in program order instead of by hash levels. In both cases a wave
    /// runs exactly the newly ready instructions.
    pub fn new_pieced_in_order(
        program: &'p LfmProgram,
        pieces: Vec<ArenaPiece>,
        lean_tap: bool,
        bucketed: bool,
        setup_fast: bool,
        in_order: bool,
    ) -> Result<Self, LfmExecError> {
        Self::pieced_with(
            program, pieces, lean_tap, bucketed, setup_fast, in_order, None, false,
        )
    }

    /// [`Self::new_pieced_in_order`] with its setup (the need pass and the schedule) already made
    /// beside the program's compile ([`pieced_setup`]): the same need and schedule, so the same
    /// execution; made here as before when it is absent or was made for other pieces.
    #[allow(clippy::too_many_arguments)]
    pub fn new_pieced_in_order_beside(
        program: &'p LfmProgram,
        pieces: Vec<ArenaPiece>,
        lean_tap: bool,
        bucketed: bool,
        setup_fast: bool,
        in_order: bool,
        beside: Option<PiecedSetup>,
        pinned_records: bool,
    ) -> Result<Self, LfmExecError> {
        Self::pieced_with(
            program,
            pieces,
            lean_tap,
            bucketed,
            setup_fast,
            in_order,
            beside,
            pinned_records,
        )
    }

    /// [`Self::new_pieced`] with, when `lean_tap`, a copy of every lean BLAKE3
    /// compression's record kept as its wave writes it ([`Self::take_lean_tap`]),
    /// so a fill can start on a wave's compressions while the next groups are
    /// awaited. The execution itself is the same.
    pub fn new_pieced_tapped(
        program: &'p LfmProgram,
        pieces: Vec<ArenaPiece>,
        lean_tap: bool,
    ) -> Result<Self, LfmExecError> {
        Self::pieced_with(program, pieces, lean_tap, false, false, false, None, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn pieced_with(
        program: &'p LfmProgram,
        pieces: Vec<ArenaPiece>,
        lean_tap: bool,
        bucketed: bool,
        setup_fast: bool,
        in_order: bool,
        beside: Option<PiecedSetup>,
        pinned_records: bool,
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
        let beside = beside.filter(|b| b.pieces == pieces && b.need.len() == program.instrs.len());
        let parts = beside
            .as_ref()
            .and_then(|b| b.parts.clone().map(|p| (p, Arc::clone(&b.need))));
        let (need, need_pass, prebuilt, in_order_buckets) = if let Some(b) = beside {
            let schedule = b.schedule.finish_shared(program);
            let buckets = (bucketed && in_order && setup_fast).then(|| {
                Arc::clone(
                    b.in_order_buckets
                        .get_or_init(|| Arc::new(WaveBuckets::build_in_order(&b.need, true))),
                )
            });
            (
                b.need,
                b.need_pass,
                Some((schedule, b.schedule_secs)),
                buckets,
            )
        } else if setup_fast {
            // The schedule on a thread of its own, beside the need pass: both
            // read the program and nothing else.
            std::thread::scope(|scope| {
                let schedule = scope.spawn(|| {
                    let t = Instant::now();
                    let levels = exec_schedule::build_with_merge(program, 1);
                    (Arc::new(levels), t.elapsed().as_secs_f64())
                });
                let t = Instant::now();
                let need = Self::need_of_pieced(program, group_at);
                let need_pass = t.elapsed().as_secs_f64();
                let prebuilt = schedule
                    .join()
                    .map_err(|_| LfmExecError::Internal("the schedule's thread panicked"))?;
                Ok::<_, LfmExecError>((Arc::new(need), need_pass, Some(prebuilt), None))
            })?
        } else {
            let t = Instant::now();
            let need = Self::need_of_pieced(program, group_at);
            (Arc::new(need), t.elapsed().as_secs_f64(), None, None)
        };
        let mut streamed = Self::start(
            program,
            need,
            Vec::new(),
            sorted,
            groups,
            lean_tap,
            bucketed,
            prebuilt,
            in_order_buckets,
            setup_fast,
            in_order,
            pinned_records,
        )?;
        streamed.split.need_pass = need_pass;
        streamed.parts = parts;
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
            Instr::Hint { arena, index, .. } => hint_group(*arena, *index),
            _ => 0,
        })
    }

    /// [`Self::need_of`] for pieces.
    fn need_of_pieced(program: &LfmProgram, group_at: impl Fn(ArenaId, u32) -> u64) -> Vec<u64> {
        Self::forward(program, |instr| match instr {
            Instr::Hint { arena, index, .. } => group_at(*arena, *index),
            _ => 0,
        })
    }

    fn forward(program: &LfmProgram, hint: impl Fn(&Instr) -> u64) -> Vec<u64> {
        forward_on(&program.instrs, program.num_addrs, hint)
    }
}

/// A pieced execution's setup made before its program's columns are compiled, from the
/// instructions alone ([`pieced_setup`]): each instruction's groups (the need pass) and the level
/// schedule, for [`StreamedExecution::new_pieced_in_order_beside`]. The resident cache shares
/// these immutable buffers and the in-order buckets with each proof.
#[derive(Clone)]
pub struct PiecedSetup {
    pieces: Vec<ArenaPiece>,
    need: Arc<Vec<u64>>,
    need_pass: f64,
    schedule: exec_schedule::ScheduleBeside,
    schedule_secs: f64,
    in_order_buckets: Arc<OnceLock<Arc<WaveBuckets>>>,
    /// Design A13: the program's parts, when they were checked independent (the setup by parts).
    parts: Option<Arc<Vec<exec_schedule::PartRange>>>,
}

/// [`StreamedExecution`]'s pieced setup (the schedule on a thread of its own beside the need
/// pass, as `setup_fast` makes it) over `instrs` and `num_addrs`: what the compile leaves of
/// them unchanged after its first pass (it writes multiplicities only).
pub fn pieced_setup(instrs: &[Instr], num_addrs: u64, pieces: Vec<ArenaPiece>) -> PiecedSetup {
    let mut sorted = pieces.clone();
    sorted.sort_by_key(|p| (p.arena, p.start));
    let arenas = sorted
        .iter()
        .map(|p| p.arena as usize + 1)
        .max()
        .unwrap_or(0);
    let mut by_arena: Vec<Vec<(u32, u32, usize)>> = vec![Vec::new(); arenas];
    for p in &sorted {
        by_arena[p.arena as usize].push((p.start, p.len, p.group));
    }
    let group_at = |arena: ArenaId, index: u32| -> u64 {
        let Some(ps) = by_arena.get(arena as usize) else {
            return 0;
        };
        let at = ps.partition_point(|&(start, _, _)| start <= index);
        match at.checked_sub(1).and_then(|i| ps.get(i)) {
            Some(&(start, len, g)) if index - start < len && g < 64 => 1u64 << g,
            _ => 0,
        }
    };
    std::thread::scope(|scope| {
        let schedule = scope.spawn(|| {
            let t = Instant::now();
            let levels = exec_schedule::build_on(instrs, num_addrs, 1);
            (levels, t.elapsed().as_secs_f64())
        });
        let t = Instant::now();
        let need = forward_on(instrs, num_addrs, |instr| match instr {
            Instr::Hint { arena, index, .. } => group_at(*arena, *index),
            _ => 0,
        });
        let need_pass = t.elapsed().as_secs_f64();
        let (schedule, schedule_secs) = schedule
            .join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
        PiecedSetup {
            pieces,
            need: Arc::new(need),
            need_pass,
            schedule,
            schedule_secs,
            in_order_buckets: Arc::default(),
            parts: None,
        }
    })
}

/// Design A: [`pieced_setup`] with the groups' dataflow passes in parallel when the program's
/// parts are independent ([`exec_schedule::independent_parts`]): the same setup, else `None`.
pub fn pieced_setup_by_parts(
    instrs: &[Instr],
    num_addrs: u64,
    pieces: Vec<ArenaPiece>,
    parts: &[(usize, u64)],
) -> Option<PiecedSetup> {
    let ranges = exec_schedule::independent_parts(instrs, parts)?;
    let mut sorted = pieces.clone();
    sorted.sort_by_key(|p| (p.arena, p.start));
    let arenas = sorted
        .iter()
        .map(|p| p.arena as usize + 1)
        .max()
        .unwrap_or(0);
    let mut by_arena: Vec<Vec<(u32, u32, usize)>> = vec![Vec::new(); arenas];
    for p in &sorted {
        by_arena[p.arena as usize].push((p.start, p.len, p.group));
    }
    let group_at = |arena: ArenaId, index: u32| -> u64 {
        let Some(ps) = by_arena.get(arena as usize) else {
            return 0;
        };
        let at = ps.partition_point(|&(start, _, _)| start <= index);
        match at.checked_sub(1).and_then(|i| ps.get(i)) {
            Some(&(start, len, g)) if index - start < len && g < 64 => 1u64 << g,
            _ => 0,
        }
    };
    let hint = |instr: &Instr| match instr {
        Instr::Hint { arena, index, .. } => group_at(*arena, *index),
        _ => 0,
    };
    let ((schedule, schedule_secs), (need, need_pass)) = rayon::join(
        || {
            let t = Instant::now();
            let s = exec_schedule::build_on_parts(instrs, num_addrs, &ranges);
            (s, t.elapsed().as_secs_f64())
        },
        || {
            let t = Instant::now();
            let n = forward_on_parts(instrs, num_addrs, &ranges, &hint);
            (n, t.elapsed().as_secs_f64())
        },
    );
    Some(PiecedSetup {
        pieces,
        need: Arc::new(need),
        need_pass,
        schedule,
        schedule_secs,
        in_order_buckets: Arc::default(),
        parts: Some(Arc::new(ranges)),
    })
}

impl PiecedSetup {
    /// Design A: whether two setups are the same (need masks and schedule).
    pub fn same_as(&self, o: &PiecedSetup) -> bool {
        self.need == o.need && self.schedule.same_as(&o.schedule)
    }

    /// Design A: the two passes' seconds (schedule, need).
    pub fn secs(&self) -> (f64, f64) {
        (self.schedule_secs, self.need_pass)
    }
}

/// [`forward_on`] with the groups in parallel over independent `ranges`.
fn forward_on_parts(
    instrs: &[Instr],
    num_addrs: u64,
    ranges: &[exec_schedule::PartRange],
    hint: &(dyn Fn(&Instr) -> u64 + Sync),
) -> Vec<u64> {
    use rayon::prelude::*;
    let mut addr_need = vec![0u64; num_addrs as usize];
    let mut need = vec![0u64; instrs.len()];
    let serial = |range: (usize, usize), addr_need: &mut Vec<u64>, need: &mut [u64]| {
        let mut scratch: Vec<Addr> = Vec::with_capacity(32);
        for i in range.0..range.1 {
            let instr = &instrs[i];
            scratch.clear();
            instr.reads_into(&mut scratch);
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
    };
    let last = ranges.len() - 1;
    serial(ranges[0].0, &mut addr_need, &mut need);
    {
        let (front, mut rest) = addr_need.split_at_mut(ranges[0].1.1 as usize);
        let front = &*front;
        let (_, mut nrest) = need.split_at_mut(ranges[0].0.1);
        let mut jobs = Vec::with_capacity(last - 1);
        for &((s, e), (b, c)) in &ranges[1..last] {
            let (own, r) = rest.split_at_mut((c - b) as usize);
            rest = r;
            let (nn, r) = nrest.split_at_mut(e - s);
            nrest = r;
            jobs.push((s, b, own, nn));
        }
        jobs.into_par_iter().for_each(|(s, b, own, nn)| {
            let mut scratch: Vec<Addr> = Vec::with_capacity(32);
            for (k, slot) in nn.iter_mut().enumerate() {
                let instr = &instrs[s + k];
                scratch.clear();
                instr.reads_into(&mut scratch);
                let n = scratch
                    .iter()
                    .map(|r| {
                        if (r.0 as usize) < front.len() {
                            front[r.0 as usize]
                        } else {
                            own[(r.0 - b) as usize]
                        }
                    })
                    .fold(0u64, |a, b| a | b)
                    | hint(instr);
                scratch.clear();
                instr.writes_into(&mut scratch);
                for w in &scratch {
                    own[(w.0 - b) as usize] = n;
                }
                *slot = n;
            }
        });
    }
    serial(ranges[last].0, &mut addr_need, &mut need);
    need
}

/// [`StreamedExecution::forward`] over `instrs` and `num_addrs`.
fn forward_on(instrs: &[Instr], num_addrs: u64, hint: impl Fn(&Instr) -> u64) -> Vec<u64> {
    {
        let mut addr_need = vec![0u64; num_addrs as usize];
        let mut need = vec![0u64; instrs.len()];
        let mut scratch: Vec<Addr> = Vec::with_capacity(32);
        for (i, instr) in instrs.iter().enumerate() {
            scratch.clear();
            instr.reads_into(&mut scratch);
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
}

impl<'p, 'a> StreamedExecution<'p, 'a> {
    #[allow(clippy::too_many_arguments)]
    fn start(
        program: &'p LfmProgram,
        need: Arc<Vec<u64>>,
        group_of: Vec<usize>,
        pieces: Vec<ArenaPiece>,
        groups: u64,
        lean_tap: bool,
        bucketed: bool,
        prebuilt: Option<(Arc<LevelSchedule>, f64)>,
        in_order_buckets: Option<Arc<WaveBuckets>>,
        cached_buckets: bool,
        in_order: bool,
        pinned_records: bool,
    ) -> Result<Self, LfmExecError> {
        let schema = &program.arena_schema.lens;
        let t = Instant::now();
        let (levels, schedule_secs) = match prebuilt {
            Some(built) => built,
            None => {
                let levels = exec_schedule::build_with_merge(program, 1);
                let secs = t.elapsed().as_secs_f64();
                (Arc::new(levels), secs)
            }
        };
        let t_buckets = Instant::now();
        let buckets = bucketed.then(|| {
            in_order_buckets.unwrap_or_else(|| {
                Arc::new(if in_order {
                    WaveBuckets::build_in_order(&need, cached_buckets)
                } else {
                    WaveBuckets::build(&levels, &need, cached_buckets)
                })
            })
        });
        let bucket_build = t_buckets.elapsed().as_secs_f64();
        // Bucketed, the waves read the buckets' sets, never `need` again.
        let need = if bucketed {
            Vec::new()
        } else {
            Arc::unwrap_or_clone(need)
        };
        let mut split = ExecSplit {
            depth_pass: schedule_secs,
            levels: levels.levels(),
            ..ExecSplit::default()
        };
        let t = Instant::now();
        let m = Machine {
            memory: MemRef::Own(WriteOnceMemory::new(program.num_addrs as usize)),
            arenas: vec![&[]; schema.len()],
            pieces: Vec::new(),
            caps: Vec::new(),
        };
        let records = LfmRecords::with_capacity(&program.groups, pinned_records);
        let public_words = Vec::with_capacity(program.groups.public.real_rows);
        split.setup = t.elapsed().as_secs_f64();
        split.record_bytes = LfmRecords::bytes(&program.groups);
        let mut streamed = Self {
            program,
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
            parts: None,
            defer: false,
            deferred: 0,
            tail_ran: false,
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
        if group >= 64 || (self.landed | self.deferred) & (1u64 << group) != 0 {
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
        // Design A13: a part's own piece is kept, its part run at once with the others
        // ([`Self::run_deferred`]); the waves never pick its instructions meanwhile (they read
        // `landed`, which it is not in yet).
        if self.defer && group != 0 {
            self.deferred |= 1u64 << group;
            return Ok(());
        }
        let before = self.landed;
        self.landed |= 1u64 << group;
        self.wave(Some(before))
    }

    /// ★ Design A13: from now on each independent part's own piece is kept as it lands, and the
    /// parts are executed at once, each on a thread of its own, by [`Self::run_deferred`] (then
    /// the instructions after them that wait on their groups, in program order). The same
    /// instructions run, each once, into the same record rows (a record's row is its schedule
    /// slot either way) and the same memory: a part reads only the front's cells and its own and
    /// writes only its own ([`exec_schedule::independent_parts`]), and every instruction of the
    /// front and of part `p` is checked to wait on the front's piece and `p`'s alone, so the
    /// front's waves have run all the parts read before they start. `false` (nothing changes)
    /// unless the setup was made by parts, the waves are in order, no group has landed yet and
    /// that check holds.
    pub fn defer_parts(&mut self) -> bool {
        use rayon::prelude::*;
        let Some((parts, need)) = &self.parts else {
            return false;
        };
        let n = parts.len();
        if n < 3
            || n - 1 > 64
            || self.landed & !1 != 0
            || self.deferred != 0
            || !self.buckets.as_deref().is_some_and(WaveBuckets::in_order)
            || self.pieces.len() != n - 1
            || need.len() != self.program.instrs.len()
        {
            return false;
        }
        let ok = (0..n - 1).into_par_iter().all(|p| {
            let ((s, e), _) = parts[p];
            let allowed = if p == 0 { 1u64 } else { 1u64 | (1u64 << p) };
            need[s..e].iter().all(|&m| m & !allowed == 0)
        });
        self.defer = ok;
        ok
    }

    /// Design A13: every kept part ([`Self::defer_parts`]) run ([`Self::run_landed_parts`]),
    /// then every instruction after the parts that waits on a group, in program order (once).
    /// Needs every group landed. The lean taps of the compressions are taken with
    /// [`Self::take_lean_tap`] as a wave's are.
    pub fn run_deferred(&mut self) -> Result<(), LfmExecError> {
        if !self.defer || self.tail_ran {
            return Ok(());
        }
        self.run_landed_parts()?;
        let Some((parts, need)) = self.parts.clone() else {
            return Err(LfmExecError::Internal("kept pieces with no parts"));
        };
        if self.landed != self.groups {
            return Err(LfmExecError::Internal(
                "the parts' tail run before every group landed",
            ));
        }
        let t = Instant::now();
        let n = parts.len();
        let program = self.program;
        let mut ran = 0usize;
        // The instructions after the parts that wait on a group (the tail's), in program order:
        // every group has landed and run.
        let ((tail, _), _) = parts[n - 1];
        for i in tail..program.instrs.len() {
            if need[i] & !1 == 0 {
                continue;
            }
            let instr = &program.instrs[i];
            let slot = self.levels.record_row(i);
            match instr {
                Instr::B3l(_) => {
                    let out = hash_one(self.m.mem(), instr)?;
                    apply_hash_out(
                        &mut self.m,
                        &mut self.records,
                        self.lean_tap.as_mut(),
                        instr,
                        slot,
                        &out,
                    )?;
                }
                _ => step(
                    &mut self.m,
                    &mut self.records,
                    &mut self.public_words,
                    instr,
                    Sink::Slot(slot),
                )?,
            }
            ran += 1;
        }
        self.ran += ran;
        self.tail_ran = true;
        let secs = t.elapsed().as_secs_f64();
        self.split.residue += secs;
        if let Some(x) = self.split.parts_at_once.as_mut() {
            x.2 = x.1 + secs;
        }
        Ok(())
    }

    /// Design A13: the kept parts that have landed ([`Self::defer_parts`]) executed at once, each
    /// on a thread of its own over the execution's memory and record rows (a caller with nothing
    /// to land meanwhile runs them while it waits). Needs the front landed.
    pub fn run_landed_parts(&mut self) -> Result<(), LfmExecError> {
        if self.deferred == 0 {
            return Ok(());
        }
        let Some((parts, need)) = self.parts.clone() else {
            return Err(LfmExecError::Internal("kept pieces with no parts"));
        };
        if self.landed & 1 == 0 {
            return Err(LfmExecError::Internal(
                "the parts run before the front landed",
            ));
        }
        let t = Instant::now();
        let n = parts.len();
        let deferred = self.deferred;
        let run: Vec<usize> = (1..n - 1)
            .filter(|&p| deferred & (1u64 << p) != 0)
            .collect();
        let program = self.program;
        let levels = &*self.levels;
        let lean = self.lean_tap.is_some();
        // Each part's thread writes its own records' rows through a view of the buffers (never
        // dropped, never grown), and the execution's memory through a shared borrow.
        let views: Vec<_> = run
            .iter()
            // SAFETY: each view is written only at the rows of its part's instructions, which no
            // other view writes; none is dropped or grown; the records are not touched otherwise
            // until every view is gone (the scope below ends first).
            .map(|_| unsafe { (self.records.alias(), alias_vec(&mut self.public_words)) })
            .collect();
        let mem = self.m.mem();
        let (arenas, pieces, caps0) = (&self.m.arenas, &self.m.pieces, &self.m.caps);
        type PartOut = (
            usize,
            usize,
            Vec<Vec<LfmWord>>,
            Option<Vec<(u32, B3lValues)>>,
        );
        let outs: Vec<Result<PartOut, LfmExecError>> = std::thread::scope(|scope| {
            let handles: Vec<_> = run
                .iter()
                .zip(views)
                .map(|(&p, (mut recs, mut public))| {
                    let need = &need;
                    let ((s, e), _) = parts[p];
                    scope.spawn(move || -> Result<PartOut, LfmExecError> {
                        let mut vm = Machine {
                            memory: MemRef::Shared(mem),
                            arenas: arenas.clone(),
                            pieces: pieces.clone(),
                            caps: caps0.clone(),
                        };
                        let mut tap = lean.then(Vec::new);
                        let mut ran = 0usize;
                        for i in s..e {
                            if need[i] & !1 == 0 {
                                continue;
                            }
                            let instr = &program.instrs[i];
                            let slot = levels.record_row(i);
                            match instr {
                                Instr::B3l(_) => {
                                    let out = hash_one(vm.mem(), instr)?;
                                    apply_hash_out(
                                        &mut vm,
                                        &mut recs,
                                        tap.as_mut(),
                                        instr,
                                        slot,
                                        &out,
                                    )?;
                                }
                                _ => {
                                    step(&mut vm, &mut recs, &mut public, instr, Sink::Slot(slot))?
                                }
                            }
                            ran += 1;
                        }
                        Ok((ran, recs.num_consts, vm.caps, tap))
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .unwrap_or(Err(LfmExecError::Internal("a part's thread panicked")))
                })
                .collect()
        });
        let mut ran = 0usize;
        for out in outs {
            let (r, consts, caps, tap) = out?;
            ran += r;
            self.records.num_consts += consts;
            for (tag, words) in caps.into_iter().enumerate() {
                if words.is_empty() || self.m.caps.get(tag).is_some_and(|c| !c.is_empty()) {
                    if !words.is_empty() && self.m.caps.get(tag) != Some(&words) {
                        return Err(LfmExecError::Internal("two cap tables share a tag"));
                    }
                    continue;
                }
                if self.m.caps.len() <= tag {
                    self.m.caps.resize_with(tag + 1, Vec::new);
                }
                self.m.caps[tag] = words;
            }
            if let (Some(main), Some(tap)) = (self.lean_tap.as_mut(), tap) {
                main.extend(tap);
            }
        }
        self.landed |= deferred;
        self.deferred = 0;
        self.ran += ran;
        let secs = t.elapsed().as_secs_f64();
        self.split.residue += secs;
        let x = self.split.parts_at_once.get_or_insert((0, 0.0, 0.0));
        x.0 += run.len();
        x.1 += secs;
        x.2 = x.1;
        Ok(())
    }

    /// Design A13: whether parts are kept ([`Self::defer_parts`]) and some wait to run.
    pub fn parts_waiting(&self) -> bool {
        self.deferred != 0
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
        if self.buckets.as_deref().is_some_and(WaveBuckets::in_order) {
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
            let remaining = &b.order[picked[best]][heads[best]..];
            let end = if limit == u32::MAX {
                remaining.len()
            } else {
                remaining.partition_point(|&i| i < limit)
            };
            heads[best] += end;
            for &i in &remaining[..end] {
                let i = i as usize;
                #[cfg(test)]
                wave_trace::note_index(i);
                let instr = &self.program.instrs[i];
                let slot = self.levels.record_row(i);
                match instr {
                    Instr::B3l(_) => {
                        let out = hash_one(self.m.mem(), instr)?;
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
        self.run_deferred()?;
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
            self.records.commit_slots(&self.program.groups);
            self.public_words
                .set_len(self.program.groups.public.real_rows);
        }
        Ok(LfmExecution {
            records: self.records,
            public_words: self.public_words,
            memory: self.m.take_memory()?,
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
            computed.push(hash_one(m.mem(), instr));
        }
        // Time the hashes evaluated on this thread as a serial reference for the parallel phase.
        split.serial_hashes += rows.len();
        split.serial_hash_secs += t.elapsed().as_secs_f64();
    } else {
        compute_level(m.mem(), program, levels, rows, computed);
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
    // A compression goes through the same slot write as every other
    // chip's row: the vector's length is zero until `commit_slots`.
    match (instr, out) {
        (Instr::B3l(op), HashOut::Lean(values, digest)) => {
            b3l_apply(m, op, digest)?;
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

/// A level's computed hash row: a lean BLAKE3 compression's values and
/// digest.
enum HashOut {
    Lean(B3lValues, [u32; 8]),
}

/// One hash instruction's read-only half, dispatched from a program index.
fn hash_one(memory: &WriteOnceMemory, instr: &Instr) -> Result<HashOut, LfmExecError> {
    match instr {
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
    program: &LfmProgram,
    levels: &LevelSchedule,
    rows: &[u32],
    out: &mut Vec<Result<HashOut, LfmExecError>>,
) {
    use rayon::prelude::*;

    if super::placement::counting() {
        // Report only (`LAMBDA_VM_TRACE=placement`): each job rayon splits
        // off counts its L3 once; the rows and their order are the same.
        rows.par_iter()
            .map_init(super::placement::note_job, |_, &row| {
                hash_one(memory, &program.instrs[levels.instr_of_row(row)])
            })
            .collect_into_vec(out);
        return;
    }
    rows.par_iter()
        .map(|&row| hash_one(memory, &program.instrs[levels.instr_of_row(row)]))
        .collect_into_vec(out);
}

/// [`compute_level`] without the feature: the same bodies in order. This is the
/// schedule, not the reference — a `--no-default-features` build still has to
/// produce the same witness, and it does, because the level order alone is what
/// makes the result right.
#[cfg(not(feature = "parallel"))]
fn compute_level(
    memory: &WriteOnceMemory,
    program: &LfmProgram,
    levels: &LevelSchedule,
    rows: &[u32],
    out: &mut Vec<Result<HashOut, LfmExecError>>,
) {
    out.clear();
    out.extend(
        rows.iter()
            .map(|&row| hash_one(memory, &program.instrs[levels.instr_of_row(row)])),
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
    FE::one()
}

/// A test's record of what each level's share of each wave ran, in the order
/// it ran: `(hash rows, other instructions)` per non-empty level, across the
/// waves of this thread while recording ([`wave_trace::record`]).
/// A TEST-ONLY forged answer to a cap read: the read writing cell `out` writes `word` (and records
/// `tag` / `index` when given) instead of the table's node, so everything downstream executes on the
/// forged word and only the proof's cap lookup and memory buses stand between the forger and it.
/// Per thread (cap reads run on the caller under every schedule); restored when the guard drops.
#[cfg(test)]
pub(crate) mod test_cap_answer {
    use std::cell::RefCell;

    use crate::lfm::word::LfmWord;
    use crate::tables::types::FE;

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Forged {
        pub(crate) tag: Option<FE>,
        pub(crate) index: Option<FE>,
        pub(crate) word: LfmWord,
    }

    std::thread_local! {
        static ANSWERS: RefCell<Vec<(u64, Forged)>> = const { RefCell::new(Vec::new()) };
    }

    pub(crate) struct Override(Vec<(u64, Forged)>);

    impl Drop for Override {
        fn drop(&mut self) {
            ANSWERS.with(|a| *a.borrow_mut() = std::mem::take(&mut self.0));
        }
    }

    /// The reads writing these cells answered as given, until the guard drops.
    pub(crate) fn set(answers: Vec<(u64, Forged)>) -> Override {
        Override(ANSWERS.with(|a| a.replace(answers)))
    }

    pub(super) fn get(out: u64) -> Option<Forged> {
        ANSWERS.with(|a| a.borrow().iter().find(|(o, _)| *o == out).map(|(_, f)| *f))
    }
}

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
