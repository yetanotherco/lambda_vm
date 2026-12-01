//! The walk's timestamps alone, a window at a time: the serial stage that lets
//! a run's windows be walked on several threads.
//!
//! From one window to the next the walk carries each memory byte's value and
//! last-access timestamp and the 35 register cells. A window walked from the
//! bytes it touches as they stood before it, and the registers, is the window
//! the sequential walk walks. The values can come from the executor's memory
//! at the window's start ([`executor::vm::memory::MemorySnapshot`]); this pass
//! supplies the rest. Straight from each window's logs it keeps every byte's
//! last-access timestamp and the register cells, and records each byte's
//! address and timestamp at the byte's first access in the window (its
//! ENTRIES), whatever the access: a load's or a store's eight bytes, an
//! accelerator's state, ECSM's and HINT's inputs, a Keccak-256 call's input
//! and digest.
//!
//! It builds each cycle's [`CpuOperation`] as the walk does, so the register
//! values and addresses are the walk's, and keeps no memory value: no list is
//! built, and no accelerator is computed again. Its memory is one `u64` a byte,
//! the timestamp above the window that last touched the byte
//! ([`WINDOW_BITS`]), in 64 KiB pages found through directories as the
//! executor's are.

use std::collections::BTreeMap;
use std::sync::Arc;

use executor::vm::instruction::execution::{BLAKE3_ABSORB_CV_OUT_DWORD, BLAKE3_BLOCK_BYTES};
use executor::vm::logs::Log;
use executor::vm::memory::MemorySnapshot;
use rayon::prelude::*;

use super::super::{MemoryState, RegisterState, clock};
use crate::Error;
use crate::paged_mem::{PageMut, PagedMem};
use crate::tables::cpu::{CpuOp, CpuOperation};
use crate::tables::decode::DecodeTable;
use crate::tables::page::DEFAULT_PAGE_SIZE;

/// The low bits of a cell: the window that last touched the byte.
const WINDOW_BITS: u32 = 24;
const WINDOW_MASK: u64 = (1 << WINDOW_BITS) - 1;
/// No window touched the byte (the most windows a pass takes is one less).
const UNTOUCHED: u64 = WINDOW_MASK;
/// A byte never touched: timestamp 0, no window.
const FILL: u64 = UNTOUCHED;
/// A timestamp must fit above the window.
const MAX_TIMESTAMP: u64 = (1 << (64 - WINDOW_BITS)) - 1;

/// 64 KiB pages of bytes, a `u64` cell each.
const PAGE_BITS: u32 = 16;
const PAGE: usize = 1 << PAGE_BITS;
const PAGE_MASK: u64 = PAGE as u64 - 1;
/// The highest page number.
const LAST_PAGE: u64 = u64::MAX >> PAGE_BITS;
/// Pages each directory indexes: the low 8 GiB and the top 8 GiB, as the
/// executor's memory.
const DIRECTORY_PAGES: u64 = 1 << (33 - PAGE_BITS);
/// A directory slot with no page.
const NO_PAGE: u32 = u32::MAX;

/// The most pcs a dense pc→row index spans (64 MiB of `u32`); a program
/// spread wider finds rows by [`DecodeTable::row`].
const DENSE_ROWS: u64 = 1 << 24;

/// The DECODE row of a pc: one indexed read over the program's pcs, or the
/// table's own search when the pcs do not fit one dense index.
enum Rows {
    /// Row of `first + 4·i` at `rows[i]`, [`NO_PAGE`] where no instruction is.
    Dense {
        first: u64,
        rows: Vec<u32>,
    },
    Search,
}

impl Rows {
    fn of(decode: &DecodeTable) -> Self {
        let n = decode.padding_row();
        if n == 0 {
            return Self::Search;
        }
        let first = decode.entry(0).pc;
        let last = decode.entry(n as u32 - 1).pc;
        let span = (last - first) / 4 + 1;
        let aligned = (0..n as u32).all(|r| (decode.entry(r).pc - first).is_multiple_of(4));
        if span > DENSE_ROWS || !aligned {
            return Self::Search;
        }
        let mut rows = vec![NO_PAGE; span as usize];
        for r in 0..n as u32 {
            rows[((decode.entry(r).pc - first) / 4) as usize] = r;
        }
        Self::Dense { first, rows }
    }

    /// [`DecodeTable::row`]'s answer for `pc`.
    #[inline]
    fn row(&self, pc: u64, decode: &DecodeTable) -> Option<u32> {
        match self {
            Self::Dense { first, rows } => {
                let offset = pc.wrapping_sub(*first);
                if !offset.is_multiple_of(4) {
                    return None;
                }
                let row = *rows.get(usize::try_from(offset / 4).ok()?)?;
                (row != NO_PAGE).then_some(row)
            }
            Self::Search => decode.row(pc),
        }
    }
}

/// Every byte's cell: [`FILL`] until a window touches it.
struct Cells {
    pages: Vec<Box<[u64; PAGE]>>,
    low: Vec<u32>,
    high: Vec<u32>,
    other: BTreeMap<u64, u32>,
    /// `(page number, index in pages)` of the last page found; page numbers
    /// never reach `u64::MAX`.
    hot: (u64, u32),
}

impl Cells {
    fn new() -> Self {
        Self {
            pages: Vec::new(),
            low: Vec::new(),
            high: Vec::new(),
            other: BTreeMap::new(),
            hot: (u64::MAX, NO_PAGE),
        }
    }

    /// The index of page `number`, allocated on first touch.
    #[inline]
    fn page(&mut self, number: u64) -> usize {
        if self.hot.0 == number {
            return self.hot.1 as usize;
        }
        fn slot(directory: &mut Vec<u32>, index: usize) -> &mut u32 {
            if directory.len() <= index {
                directory.resize(index + 1, NO_PAGE);
            }
            &mut directory[index]
        }
        let slot = if number < DIRECTORY_PAGES {
            slot(&mut self.low, number as usize)
        } else if LAST_PAGE - number < DIRECTORY_PAGES {
            slot(&mut self.high, (LAST_PAGE - number) as usize)
        } else {
            self.other.entry(number).or_insert(NO_PAGE)
        };
        if *slot == NO_PAGE {
            *slot = u32::try_from(self.pages.len()).expect("fewer than 2^32 pages");
            let page: Box<[u64]> = vec![FILL; PAGE].into_boxed_slice();
            self.pages
                .push(page.try_into().expect("a page holds PAGE cells"));
        }
        self.hot = (number, *slot);
        *slot as usize
    }

    /// Every page touched, with its page number.
    fn iter_pages(&self) -> impl Iterator<Item = (u64, &[u64; PAGE])> + '_ {
        let low = self.low.iter().enumerate().map(|(n, &i)| (n as u64, i));
        let high = self
            .high
            .iter()
            .enumerate()
            .map(|(n, &i)| (LAST_PAGE - n as u64, i));
        let other = self.other.iter().map(|(&n, &i)| (n, i));
        low.chain(high)
            .chain(other)
            .filter(|&(_, i)| i != NO_PAGE)
            .map(|(n, i)| (n, &*self.pages[i as usize]))
    }

    /// The cell of `address`, [`FILL`] for a page never touched.
    #[cfg(test)]
    fn get(&self, address: u64) -> u64 {
        let number = address >> PAGE_BITS;
        let slot = if number < DIRECTORY_PAGES {
            self.low.get(number as usize).copied()
        } else if LAST_PAGE - number < DIRECTORY_PAGES {
            self.high.get((LAST_PAGE - number) as usize).copied()
        } else {
            self.other.get(&number).copied()
        };
        match slot {
            Some(index) if index != NO_PAGE => {
                self.pages[index as usize][(address & PAGE_MASK) as usize]
            }
            _ => FILL,
        }
    }
}

/// One byte accessed in window `window`: recorded at its first access in the
/// window, then, with `write`, stamped.
#[inline(always)]
fn access_cell(
    cell: &mut u64,
    address: u64,
    window: u64,
    write: Option<u64>,
    entries: &mut Vec<(u64, u64)>,
) {
    let mut c = *cell;
    if c & WINDOW_MASK != window {
        entries.push((address, c >> WINDOW_BITS));
        c = (c & !WINDOW_MASK) | window;
    }
    if let Some(ts) = write {
        c = (ts << WINDOW_BITS) | window;
    }
    *cell = c;
}

/// The 35 register cells, as the walk's [`RegisterState`].
#[derive(Clone)]
struct Registers {
    regs: [(u64, u64); 32],
    index: (u32, u64),
    pc: (u64, u64),
}

impl Registers {
    fn of(state: &RegisterState) -> Self {
        Self {
            regs: state.regs,
            index: state.index_register,
            pc: state.pc_register,
        }
    }

    fn state(&self) -> RegisterState {
        RegisterState {
            regs: self.regs,
            index_register: self.index,
            pc_register: self.pc,
        }
    }

    /// A register write as [`RegisterState::write`]: x0 is never written. The
    /// decode rows are checked to name registers below 32 ([`LeanPass::new`]).
    #[inline(always)]
    fn write(&mut self, reg: u8, value: u64, timestamp: u64) {
        if reg != 0 {
            self.regs[usize::from(reg & 31)] = (value, timestamp);
        }
    }

    #[inline(always)]
    fn value(&self, reg: u8) -> u64 {
        self.regs[usize::from(reg & 31)].0
    }
}

/// Where a pass's memory accesses go: the cells ([`Bytes`]), or a list
/// another thread applies to them (the split pass, a measurement's arm).
trait Accesses {
    /// `count` bytes from `base` accessed; with `write`, each then stamped.
    fn access(&mut self, base: u64, count: usize, write: Option<u64>);

    /// A load or a store: the eight bytes at `base` read, the first `count`
    /// stamped `ts`, as the walk's load and store collectors access them.
    fn load_or_store(&mut self, base: u64, count: usize, ts: u64);
}

/// Every byte's cell, the window being passed and its entries.
struct Bytes {
    cells: Cells,
    /// The window being passed, or [`UNTOUCHED`] before the first.
    window: u64,
    entries: Vec<(u64, u64)>,
}

impl Bytes {
    fn new() -> Self {
        Self {
            cells: Cells::new(),
            window: UNTOUCHED,
            entries: Vec::new(),
        }
    }

    /// Starts window `window`, its entries cleared. Windows are numbered from
    /// 0, below 2^24 − 1.
    fn begin(&mut self, window: u32) -> Result<(), Error> {
        if u64::from(window) >= UNTOUCHED {
            return Err(Error::Prover(format!(
                "the lean pass: window {window} is past the {UNTOUCHED} it can mark"
            )));
        }
        self.window = u64::from(window);
        self.entries.clear();
        Ok(())
    }
}

impl Accesses for Bytes {
    #[inline]
    fn access(&mut self, base: u64, count: usize, write: Option<u64>) {
        let off = (base & PAGE_MASK) as usize;
        if off + count <= PAGE {
            let index = self.cells.page(base >> PAGE_BITS);
            let page = &mut self.cells.pages[index];
            for (i, cell) in page[off..off + count].iter_mut().enumerate() {
                access_cell(cell, base + i as u64, self.window, write, &mut self.entries);
            }
        } else {
            for i in 0..count {
                let address = base.wrapping_add(i as u64);
                let index = self.cells.page(address >> PAGE_BITS);
                let cell = &mut self.cells.pages[index][(address & PAGE_MASK) as usize];
                access_cell(cell, address, self.window, write, &mut self.entries);
            }
        }
    }

    #[inline]
    fn load_or_store(&mut self, base: u64, count: usize, ts: u64) {
        let off = (base & PAGE_MASK) as usize;
        if off + 8 > PAGE {
            self.access(base, 8, None);
            self.access(base, count, Some(ts));
            return;
        }
        let window = self.window;
        let index = self.cells.page(base >> PAGE_BITS);
        let cells: &mut [u64; 8] = (&mut self.cells.pages[index][off..off + 8])
            .try_into()
            .expect("eight cells");
        if cells.iter().any(|&c| c & WINDOW_MASK != window) {
            for (i, cell) in cells.iter_mut().enumerate() {
                if *cell & WINDOW_MASK != window {
                    self.entries.push((base + i as u64, *cell >> WINDOW_BITS));
                    *cell = (*cell & !WINDOW_MASK) | window;
                }
            }
        }
        let stamped = (ts << WINDOW_BITS) | window;
        for cell in &mut cells[..count] {
            *cell = stamped;
        }
    }
}

/// The words `len` bytes from `address` cover, read: under the word memory
/// format a chip's walk reads every byte of each word its range touches.
fn covering(memory: &mut impl Accesses, address: u64, len: u64) {
    let (base, words) = executor::vm::history::covering_words(address, len);
    if words > 0 {
        memory.access(base, (words * 8) as usize, None);
    }
}

/// An ECALL's register writes and accesses, as the walk makes them (`words`:
/// under the word memory format, where a chip's accesses read the words its
/// ranges cover).
fn ecall(memory: &mut impl Accesses, regs: &mut Registers, op: CpuOp<'_>, ts: u64, words: bool) {
    if op.ecall_commit() {
        let (buf, count) = (op.commit_buf_addr(), op.commit_count());
        regs.write(10, count, ts);
        regs.write(11, buf, ts);
        regs.write(12, count, ts);
        regs.index = (regs.index.0.wrapping_add(count as u32), ts);
        if words {
            covering(memory, buf, count);
        }
        for k in 0..count {
            memory.access(buf.wrapping_add(k), 1, Some(ts));
        }
    }
    // memcpy / memmove and memset through COPY (`collect_copy_register_ops`,
    // `collect_copy_ops`): x10, x11 and x12 read back at T; a copy reads every
    // source byte at T before it writes the destination at T + 1, a memset writes
    // each row's destination at T and reads its source at T + 1, row by row.
    if op.ecall_dma_memcpy() || op.ecall_dma_memset() {
        let (dst, src, count) = (regs.value(10), regs.value(11), regs.value(12));
        for (reg, value) in [(10u8, dst), (11, src), (12, count)] {
            regs.write(reg, value, ts);
        }
        if words {
            covering(memory, src, count);
            covering(memory, dst, count);
        }
        if op.ecall_dma_memcpy() {
            memory.access(src, count as usize, Some(ts));
            memory.access(dst, count as usize, Some(ts + 1));
        } else {
            // The executor's own row schedule: which bytes a row holds decides
            // which end at T and which at T + 1.
            let mut offset = 0u64;
            while offset < count {
                let width = usize::from(executor::vm::instruction::execution::copy_row_width(
                    src,
                    dst,
                    offset,
                    count - offset,
                    false,
                ));
                memory.access(dst.wrapping_add(offset), width, Some(ts));
                memory.access(src.wrapping_add(offset), width, Some(ts + 1));
                offset += width as u64;
            }
        }
    }
    if op.ecall_keccak() {
        let state = op.keccak_state_addr();
        regs.write(10, state, ts);
        memory.access(state, 200, Some(ts));
    }
    // Keccak-256 of a buffer (`collect_keccak256_ops`): x10, x11 and x12 read back
    // at T, every input byte read at T, the 32-byte digest written at T + 1.
    if op.ecall_keccak256() {
        let (ptr, len, out) = (regs.value(10), regs.value(11), regs.value(12));
        for (reg, value) in [(10u8, ptr), (11, len), (12, out)] {
            regs.write(reg, value, ts);
        }
        if words {
            covering(memory, ptr, len);
            covering(memory, out, 32);
        }
        memory.access(ptr, len as usize, Some(ts));
        for i in 0..4u64 {
            memory.access(out.wrapping_add(8 * i), 8, Some(ts + 1));
        }
    }
    if op.ecall_blake3() {
        let state = op.blake3_state_addr();
        regs.write(10, state, ts);
        memory.access(state, 176, Some(ts));
    }
    if op.ecall_blake3_absorb() {
        let (ctrl, msg) = (regs.value(10), regs.value(11));
        let (blocks, first_flags) = (regs.value(12), regs.value(13));
        for (reg, value) in [(10u8, ctrl), (11, msg), (12, blocks), (13, first_flags)] {
            regs.write(reg, value, ts);
        }
        memory.access(ctrl, 32, Some(ts));
        for b in 0..blocks {
            memory.access(
                msg.wrapping_add(b.wrapping_mul(BLAKE3_BLOCK_BYTES)),
                64,
                Some(ts),
            );
        }
        memory.access(
            ctrl.wrapping_add(BLAKE3_ABSORB_CV_OUT_DWORD * 8),
            32,
            Some(ts),
        );
    }
    if op.ecall_ecsm() {
        let (xr, xg, k) = (regs.value(10), regs.value(11), regs.value(12));
        for i in 0..32u64 {
            memory.access(xg.wrapping_add(i), 1, None);
            memory.access(k.wrapping_add(i), 1, None);
        }
        for (reg, address, at) in [(11u8, xg, ts), (12, k, ts + 1), (10, xr, ts + 2)] {
            let value = regs.value(reg);
            regs.write(reg, value, at);
            for i in 0..4u64 {
                memory.access(address.wrapping_add(8 * i), 8, Some(at));
            }
        }
    }
    if op.ecall_ecrec() {
        // The signature (64 bytes) and the hash (32) are read, the key and the status
        // (72 bytes) written.
        let (out, sig, msg) = (regs.value(10), regs.value(11), regs.value(12));
        for i in 0..64u64 {
            memory.access(sig.wrapping_add(i), 1, None);
        }
        for i in 0..32u64 {
            memory.access(msg.wrapping_add(i), 1, None);
        }
        let parity = regs.value(13);
        for (reg, address, at, dwords) in [
            (11u8, sig, ts, 8u64),
            (12, msg, ts + 1, 4),
            (10, out, ts + 2, 9),
        ] {
            let value = regs.value(reg);
            regs.write(reg, value, at);
            for i in 0..dwords {
                memory.access(address.wrapping_add(8 * i), 8, Some(at));
            }
        }
        regs.write(13, parity, ts + 1);
    }
    // SHA-256 (`word_walk::sha256_call`): x10 and x11 read back at T, the
    // block's eight words read at T, the state's four replaced at T + 1.
    if op.ecall_sha256() {
        let (state, block) = (regs.value(10), regs.value(11));
        for (reg, value) in [(10u8, state), (11, block)] {
            regs.write(reg, value, ts);
        }
        if words {
            covering(memory, block, 64);
            covering(memory, state, 32);
        }
        for i in 0..8u64 {
            memory.access(block.wrapping_add(8 * i), 8, Some(ts));
        }
        for i in 0..4u64 {
            memory.access(state.wrapping_add(8 * i), 8, Some(ts + 1));
        }
    }
    if let Some(kind) = op.arithmetic_call() {
        for &(reg, offset) in kind.register_reads() {
            regs.write(reg, regs.value(reg), ts + offset);
        }
        for &(reg, offset) in kind.word_operands() {
            let base = regs.value(reg);
            for i in 0..4u64 {
                memory.access(base.wrapping_add(8 * i), 8, Some(ts + offset));
            }
        }
    }
    if let Some(field) = op.ecall_field() {
        // A BLS12-381 field call: X's words read at T, Y's at T + 1, the
        // result's written at T + 2, the registers as ECREC's.
        let words = 6 * field.components() as u64;
        let operation = regs.value(13);
        for (reg, at) in [(11u8, ts), (12, ts + 1), (10, ts + 2)] {
            let address = regs.value(reg);
            regs.write(reg, address, at);
            for i in 0..words {
                memory.access(address.wrapping_add(8 * i), 8, Some(at));
            }
        }
        regs.write(13, operation, ts + 1);
    }
    if op.ecall_hint() {
        let (id, input, out) = (regs.value(10), regs.value(11), regs.value(12));
        for (reg, value) in [(10u8, id), (11, input), (12, out)] {
            regs.write(reg, value, ts);
        }
        memory.access(input, 32, None);
        for i in 0..4u64 {
            memory.access(out.wrapping_add(8 * i), 8, Some(ts));
        }
    }
}

/// What the pass reads each cycle with: the decode table and its pc index.
struct Decode {
    table: Arc<DecodeTable>,
    rows: Rows,
}

impl Decode {
    /// Refuses a program whose decode names a register the walk could not
    /// hold (32 and up, but the pc's 255 read through rs1).
    fn new(table: Arc<DecodeTable>) -> Result<Self, Error> {
        for row in 0..table.padding_row() as u32 {
            let f = &table.entry(row).fields;
            if (f.read_register1 && f.rs1 >= 32 && f.rs1 != 255)
                || (f.read_register2 && f.rs2 >= 32)
                || (f.write_register && f.rd >= 32)
            {
                return Err(Error::Prover(format!(
                    "the lean pass: the instruction at {:#x} names a register past x31",
                    table.entry(row).pc
                )));
            }
        }
        Ok(Self {
            rows: Rows::of(&table),
            table,
        })
    }
}

/// One window's logs from cycle `first`: the register cells kept in `regs`,
/// and (with `MEMORY`) the memory's accesses sent to `memory`. Under the word
/// memory format (`words`) a load or store reads the words it touches, as the
/// walk reads them ([`word_access`]).
fn pass_window<M: Accesses, const MEMORY: bool>(
    decode: &Decode,
    memory: &mut M,
    regs: &mut Registers,
    logs: &[Log],
    first: usize,
    words: bool,
) -> Result<(), Error> {
    let most = clock::window_max_timestamp(first, logs.len());
    clock::check_clock(most, "the lean pass")?;
    if most > MAX_TIMESTAMP {
        return Err(Error::Prover(format!(
            "the lean pass: timestamp {most} does not fit its cells"
        )));
    }
    let table = &*decode.table;
    for (i, log) in logs.iter().enumerate() {
        let ts = ((first + i) as u64) * 4 + 4;
        let row = decode
            .rows
            .row(log.current_pc, table)
            .ok_or(Error::MissingInstruction(log.current_pc))?;
        let entry = table.entry(row);
        let op = CpuOperation::from_log(log, ts, entry, row);
        let f = &entry.fields;
        if MEMORY && f.memory {
            if words {
                word_access(memory, op.res, f.mem_bytes(), ts);
            } else {
                memory.load_or_store(op.res, f.mem_bytes(), ts);
            }
        }
        if f.read_register1 && f.rs1 != 0 {
            if f.rs1 == 255 {
                regs.pc = (op.rv1, ts);
            } else {
                regs.write(f.rs1, op.rv1, ts);
            }
        }
        if f.read_register2 && f.rs2 != 0 {
            regs.write(f.rs2, op.rv2, ts + 1);
        }
        if f.write_register && f.rd != 0 {
            regs.write(f.rd, op.rvd, ts + 2);
        }
        regs.pc = (op.next_pc, ts + 1);
        if MEMORY && f.ecall {
            ecall(memory, regs, CpuOp::new(entry, &op), ts, words);
        }
    }
    Ok(())
}

/// A load or store under the word memory format, as the word walk accesses
/// it: the word holding `base` read, and the next one when the `count` bytes
/// cross into it, then the bytes from `base` stamped `ts`.
#[inline]
fn word_access(memory: &mut impl Accesses, base: u64, count: usize, ts: u64) {
    let word = base & !7;
    let span = if (base & 7) as usize + count > 8 {
        16
    } else {
        8
    };
    memory.access(word, span, None);
    memory.access(base, count, Some(ts));
}

/// The walk's timestamps and registers, a window at a time, and each window's
/// entries (see the module's documentation).
pub(crate) struct LeanPass {
    decode: Decode,
    bytes: Bytes,
    registers: Registers,
    /// Loads and stores read the words they touch (the word memory format).
    words: bool,
}

impl LeanPass {
    /// A pass from a run's start: no byte touched, and `registers` (the walk's
    /// starting register cells). Refuses a program whose decode names a
    /// register the walk could not hold.
    pub(crate) fn new(decode: Arc<DecodeTable>, registers: &RegisterState) -> Result<Self, Error> {
        Ok(Self {
            decode: Decode::new(decode)?,
            bytes: Bytes::new(),
            registers: Registers::of(registers),
            words: false,
        })
    }

    /// Under the word memory format (`on`): each load or store reads the
    /// words it touches, so its entries are those words' bytes, as the word
    /// walk reads them.
    pub(crate) fn words(mut self, on: bool) -> Self {
        self.words = on;
        self
    }

    /// Starts window `window` (its entries cleared). Windows are numbered
    /// from 0, below 2^24 − 1.
    pub(crate) fn begin(&mut self, window: u32) -> Result<(), Error> {
        self.bytes.begin(window)
    }

    /// One window's logs from cycle `first`, in the walk's order.
    pub(crate) fn pass(&mut self, logs: &[Log], first: usize) -> Result<(), Error> {
        pass_window::<_, true>(
            &self.decode,
            &mut self.bytes,
            &mut self.registers,
            logs,
            first,
            self.words,
        )
    }

    /// [`Self::pass`] with the memory's accesses left out (decode and registers
    /// only): a measurement of where the pass's time goes.
    #[cfg(test)]
    pub(crate) fn pass_registers_only(&mut self, logs: &[Log], first: usize) -> Result<(), Error> {
        pass_window::<_, false>(
            &self.decode,
            &mut self.bytes,
            &mut self.registers,
            logs,
            first,
            self.words,
        )
    }

    /// The window's entries: each byte's address and its timestamp before the
    /// window, in the order the window first accessed them.
    #[cfg(test)]
    pub(crate) fn entries(&self) -> &[(u64, u64)] {
        &self.bytes.entries
    }

    /// The window's entries, moved out (the pass's list starts empty).
    pub(crate) fn take_entries(&mut self) -> Vec<(u64, u64)> {
        std::mem::take(&mut self.bytes.entries)
    }

    /// The memory state the walk holds now, built from the pass's timestamps,
    /// the executor's memory now (`now`) and the run's initial image: the
    /// image's pages and cells (each byte's value, timestamp 0), then every
    /// byte the pass stamped with its value now and its timestamp. The walk
    /// sets a cell only by writing it (a load writes the bytes it read), so
    /// these are its pages, its set cells and its values; a cell it never set
    /// holds `(0, 0)` as the walk's do. The state's pages are filled at once.
    pub(crate) fn walked_state(
        &self,
        now: &MemorySnapshot,
        image: &PagedMem<u8>,
        lean: bool,
    ) -> MemoryState {
        let mut memory = MemoryState::from_pages(image);
        memory.lean = lean;
        // The pass's pages holding a stamped byte, by address. A 64 KiB page
        // of the pass sits in one page of the state.
        let mut stamped: Vec<(u64, &[u64; PAGE])> = self
            .bytes
            .cells
            .iter_pages()
            .filter(|(_, page)| page.iter().any(|&c| c >> WINDOW_BITS > 0))
            .map(|(number, page)| (number << PAGE_BITS, page))
            .collect();
        stamped.sort_unstable_by_key(|&(base, _)| base);
        for &(base, _) in &stamped {
            memory
                .cells
                .page_index_or_insert(PagedMem::<(u8, u64)>::page_of(base).0);
        }
        let fill = |mut state: PageMut<'_, (u8, u64)>| {
            let from = stamped.partition_point(|&(base, _)| base < state.base());
            let to = from
                + stamped[from..]
                    .partition_point(|&(base, _)| base - state.base() < DEFAULT_PAGE_SIZE as u64);
            if from == to {
                return;
            }
            let mut values = vec![0u8; PAGE];
            for &(base, page) in &stamped[from..to] {
                now.read(base, &mut values);
                let at = (base - state.base()) as usize;
                for (off, &c) in page.iter().enumerate() {
                    let ts = c >> WINDOW_BITS;
                    if ts > 0 {
                        state.set(at + off, (values[off], ts));
                    }
                }
            }
        };
        let pages: Vec<_> = memory.cells.pages_mut().collect();
        pages.into_par_iter().for_each(fill);
        memory
    }

    /// The run's side of the windows' boundary sums
    /// ([`super::parallel::cell_hash`]): over every byte a window touched
    /// (the pass's cells set by a window), its cell in `state` (the state the
    /// windows hand to the finish) less its cell at the run's start (`image`'s
    /// value, timestamp 0), hashed under `key` and summed.
    pub(crate) fn boundaries(&self, state: &MemoryState, image: &PagedMem<u8>, key: u64) -> u64 {
        let pages: Vec<(u64, &[u64; PAGE])> = self
            .bytes
            .cells
            .iter_pages()
            .map(|(number, page)| (number << PAGE_BITS, page))
            .collect();
        pages
            .into_par_iter()
            .map(|(base, page)| {
                let mut sum = 0u64;
                for (offset, &cell) in page.iter().enumerate() {
                    if cell == FILL {
                        continue;
                    }
                    let address = base + offset as u64;
                    let (value, ts) = state.cells.get(address);
                    sum = sum
                        .wrapping_add(super::parallel::cell_hash(key, address, ts, value))
                        .wrapping_sub(super::parallel::cell_hash(
                            key,
                            address,
                            0,
                            image.get(address),
                        ));
                }
                sum
            })
            .reduce(|| 0, u64::wrapping_add)
    }

    /// The register cells now, as the walk's.
    pub(crate) fn registers(&self) -> RegisterState {
        self.registers.state()
    }

    /// The last-access timestamp of the byte at `address` (0 if never
    /// stamped).
    #[cfg(test)]
    pub(crate) fn timestamp(&self, address: u64) -> u64 {
        self.bytes.cells.get(address) >> WINDOW_BITS
    }

    /// Whether rows are found through a dense pc index (else by the decode
    /// table's search).
    #[cfg(test)]
    pub(crate) fn dense_rows(&self) -> bool {
        matches!(self.decode.rows, Rows::Dense { .. })
    }
}

#[cfg(test)]
pub(crate) mod split;
#[cfg(test)]
mod tests;
