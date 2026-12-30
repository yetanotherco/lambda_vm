//! DECODE table for instruction decoding.
//!
//! The DECODE table contains all decoded instructions from the program.
//! It receives lookups from the CPU table to verify instruction decoding.
//!
//! ## Columns (Compressed Form)
//!
//! - `pc`: DWordWL (2 cols) - program counter
//! - `packed_decode`: BaseField (1 col) - packed flags and register indices
//! - `imm`: DWordWL (2 cols) - fully extended 64-bit immediate
//! - `μ`: BaseField (1 col) - multiplicity
//!
//! ## packed_decode Format
//!
//! A single base-field element packing the control flags, register indices, and
//! the `alu_flags`/`mem_flags` bytes. The authoritative bit layout lives in
//! `packed_decode_shrunk` and is produced by `ShrunkDecode::pack` (both in
//! `tables/types.rs`) — consult those for the exact bit position of every field.
//! Summary (low → high bits):
//!
//! ```text
//! Bits [0..10]:  read_register1, read_register2, write_register, word_instr,
//!                ALU, ADD, SUB, MEMORY, BRANCH, ECALL (one bit each)
//! Bits [10..34]: rs1, rs2, rd (8 bits each)
//! Bits [34..42]: half_instruction_length (Byte: byte length / 2)
//! Bits [42..50]: alu_flags (Byte: alu_op in bits 0-4, then signed / signed2|invert / muldiv)
//! Bits [50..58]: mem_flags (Byte: JALR|memory_op, signed, 2B, 4B, 8B)
//! ```
//!
//! ## Bus Interactions
//!
//! - **Receiver**: DECODE bus - receives lookups from CPU table

use std::sync::{Arc, Mutex};

use executor::elf::Elf;
use executor::vm::instruction::decoding::{Instruction, InstructionError};
use executor::vm::memory::U64HashMap;
use stark::lookup::{BusInteraction, BusValue, Multiplicity, Packing};
use stark::trace::TraceTable;

use super::types::{BusId, FE, GoldilocksExtension, GoldilocksField, VmTable};

// Re-export DecodeEntry from types for backwards compatibility
pub use super::types::DecodeEntry;

// =========================================================================
// Column indices for DECODE table
// =========================================================================

/// Column definitions for the DECODE table.
pub mod cols {
    // PC as DWordWL (2 columns)
    /// pc[0]: Program counter (low word, bits 0-31)
    pub const PC_0: usize = 0;
    /// pc[1]: Program counter (high word, bits 32-63)
    pub const PC_1: usize = 1;

    // packed_decode (1 column)
    /// packed_decode: All flags and register indices packed into single field element
    pub const PACKED_DECODE: usize = 2;

    // imm as DWordWL (2 columns)
    /// imm[0]: Immediate value (low word, bits 0-31)
    pub const IMM_0: usize = 3;
    /// imm[1]: Immediate value (high word, bits 32-63)
    pub const IMM_1: usize = 4;

    // Multiplicity column
    /// μ: Multiplicity for bus interactions
    pub const MU: usize = 5;

    /// Total number of columns
    pub const NUM_COLUMNS: usize = 6;
}

/// Number of precomputed columns (PC_0, PC_1, PACKED_DECODE, IMM_0, IMM_1).
/// The remaining column (MU) is the multiplicity column that varies per execution.
pub const NUM_PRECOMPUTED_COLS: usize = 5;

// =========================================================================
// Trace generation
// =========================================================================

/// Map from PC to row index in the DECODE trace table.
pub type PcToRow = U64HashMap<usize>;

/// DECODE's instructions in row order, by pc, trap words left out: a trap
/// word ([`Instruction::Trap`]: `unimp`, a CSR access, EBREAK, ...) has no
/// row, as a pc outside the executable segments has none, so a CPU row at its
/// pc has no DECODE row to look up and no proof steps through it. Every row
/// builder reads this, whatever map it is given.
///
/// Sorted by the unique pc so the ELF-derived commitment depends only on the
/// program: hash-map iteration would let a capacity or hasher change move a
/// verifier's pinned root for the same ELF.
fn rows_of(instructions: &U64HashMap<Instruction>) -> Vec<(u64, Instruction)> {
    let mut rows: Vec<(u64, Instruction)> = instructions
        .iter()
        .filter(|(_, instr)| !instr.is_trap())
        .map(|(&pc, &instr)| (pc, instr))
        .collect();
    rows.sort_unstable_by_key(|(pc, _)| *pc);
    rows
}

/// Generates the DECODE trace table from the instructions map.
///
/// Returns the trace table and a map from PC to row index for use with
/// `update_multiplicities`. All multiplicities are initialized to 0.
///
/// ## Padding
///
/// Empty rows hold pc = 1 with every flag 0 and multiplicity 0. There is no
/// EBREAK flag: EBREAK is a trap word, and a trap word's pc has no row.
pub fn generate_decode_trace(
    instructions: &U64HashMap<Instruction>,
) -> (TraceTable<GoldilocksField, GoldilocksExtension>, PcToRow) {
    let entries = rows_of(instructions);

    let mut pc_to_row = PcToRow::default();
    pc_to_row.reserve(instructions.len() + 1);
    let entries: Vec<_> = entries
        .into_iter()
        .enumerate()
        .map(|(row_idx, (pc, instr))| {
            pc_to_row.insert(pc, row_idx);
            // instruction_length = 4 (RV64C compressed decode is a separate workstream).
            DecodeEntry::from_instruction(pc, instr, 4)
        })
        .collect();

    // Add the CPU padding entry: pc=CPU_PADDING_PC, all flags=0 (per spec, decode must
    // include this). This row is looked up by CPU padding rows. Its MU will be set by
    // update_multiplicities.
    let cpu_padding_row = entries.len();
    pc_to_row.insert(super::cpu::CPU_PADDING_PC, cpu_padding_row);
    let cpu_padding_entry = DecodeEntry {
        pc: super::cpu::CPU_PADDING_PC,
        ..Default::default()
    };

    // Pad to next power of 2, minimum 2
    // +1 for the CPU padding entry
    let num_entries = entries.len() + 1;
    let num_rows = decode_rows(entries.len());
    let mut trace = TraceTable::new_main(
        crate::tables::types::zeroed_fe_vec(num_rows * cols::NUM_COLUMNS),
        cols::NUM_COLUMNS,
        1,
    );
    let table = &mut trace.main_table;

    // Fill actual entries (MU = 0 initially)
    for (row_idx, entry) in entries.iter().enumerate() {
        // PC as DWordWL
        table.set_dword_wl(row_idx, cols::PC_0, entry.pc);

        // packed_decode
        table.set_u64(row_idx, cols::PACKED_DECODE, entry.packed_decode());

        // imm as DWordWL
        table.set_dword_wl(row_idx, cols::IMM_0, entry.imm);

        // MU = 0 (already zero from vec initialization)
    }

    // Write CPU padding entry (pc=1, all flags=0)
    {
        table.set_dword_wl(cpu_padding_row, cols::PC_0, cpu_padding_entry.pc);
        table.set_u64(
            cpu_padding_row,
            cols::PACKED_DECODE,
            cpu_padding_entry.packed_decode(),
        );
        table.set_dword_wl(cpu_padding_row, cols::IMM_0, cpu_padding_entry.imm);
    }

    // Fill padding rows with the DECODE padding pattern: odd pc=1, all flags 0
    // (unprovable as a fetch target; same row the CPU pads to).
    let padding_entry = DecodeEntry::padding_entry();
    for row_idx in num_entries..num_rows {
        table.set_dword_wl(row_idx, cols::PC_0, padding_entry.pc);
        table.set_u64(row_idx, cols::PACKED_DECODE, padding_entry.packed_decode());
        table.set_dword_wl(row_idx, cols::IMM_0, padding_entry.imm);
        // MU = 0 for padding rows (already zero from vec initialization)
    }

    (trace, pc_to_row)
}

/// Every instruction of a program decoded once, in the DECODE table's row
/// order: the entry of row `r` is [`generate_decode_trace`]'s row `r` (both
/// sort the pcs), and the CPU padding entry's row follows the last
/// instruction's. A CPU op keeps its DECODE row instead of a copy of the entry
/// ([`super::cpu::CpuOperation`]), so its decode is one indexed read here and
/// its DECODE lookup is counted by row, with no pc search.
#[derive(Debug)]
pub struct DecodeTable {
    /// The entries, in pc order.
    entries: Vec<DecodeEntry>,
    /// `(first pc, its row, number of pcs)` of each run of pcs 4 apart,
    /// ascending: a pc's row is found by run, not by hashing.
    runs: Vec<(u64, u32, u32)>,
}

#[cfg(test)]
impl DecodeTable {
    /// The entries, in pc order: entry `r` is DECODE row `r`.
    pub(crate) fn entries(&self) -> &[DecodeEntry] {
        &self.entries
    }

    /// The runs of pcs 4 apart, ascending: `(first pc, its row, number of pcs)`.
    pub(crate) fn runs(&self) -> &[(u64, u32, u32)] {
        &self.runs
    }
}

impl DecodeTable {
    /// The table of `instructions`, each decoded as the DECODE trace decodes
    /// it (length 4).
    ///
    /// # Panics
    /// If the program has 2^32 − 1 instructions or more (rows are `u32`).
    pub fn from_instructions(instructions: &U64HashMap<Instruction>) -> Self {
        // The rows of `generate_decode_trace`, in its order.
        let rows = rows_of(instructions);
        assert!(
            rows.len() < u32::MAX as usize,
            "{} instructions do not fit u32 DECODE rows",
            rows.len()
        );
        let mut entries = Vec::with_capacity(rows.len());
        let mut runs: Vec<(u64, u32, u32)> = Vec::new();
        for (pc, instruction) in rows {
            let row = entries.len() as u32;
            entries.push(DecodeEntry::from_instruction(pc, instruction, 4));
            match runs.last_mut() {
                Some((first, _, len)) if first.checked_add(4 * *len as u64) == Some(pc) => {
                    *len += 1
                }
                _ => runs.push((pc, row, 1)),
            }
        }
        Self { entries, runs }
    }

    /// The DECODE row of the instruction at `pc`, if the program has one: the
    /// last run starting at or below `pc`, if it holds it (the runs ascend and
    /// do not overlap), as the card's fill finds it
    /// (`multilinear::records::DecodeRecords::row`). A binary search: trap
    /// words split a program into many runs, and the walk asks once a cycle.
    #[inline]
    pub fn row(&self, pc: u64) -> Option<u32> {
        let at = self.runs.partition_point(|&(first, _, _)| first <= pc);
        let &(first, row, len) = self.runs.get(at.checked_sub(1)?)?;
        let offset = pc - first;
        let index = offset / 4;
        (offset.is_multiple_of(4) && index < u64::from(len)).then(|| row + index as u32)
    }

    /// The table as the card's CPU fill reads it
    /// (`multilinear::records::DecodeRecords`): each entry's pc, immediate and
    /// decoded fields as bytes, in row order, and the runs. `None` for a
    /// program with no instruction.
    pub(crate) fn card_records(&self) -> Option<multilinear::records::DecodeRecords> {
        use multilinear::records::{DecodeRecords, DecodeRow, DecodeRun};
        let entries = self
            .entries
            .iter()
            .map(|e| {
                let f = &e.fields;
                DecodeRow {
                    pc: e.pc,
                    imm: e.imm,
                    read_register1: u8::from(f.read_register1),
                    read_register2: u8::from(f.read_register2),
                    write_register: u8::from(f.write_register),
                    word_instr: u8::from(f.word_instr),
                    alu: u8::from(f.alu),
                    add: u8::from(f.add),
                    sub: u8::from(f.sub),
                    memory: u8::from(f.memory),
                    branch: u8::from(f.branch),
                    ecall: u8::from(f.ecall),
                    rs1: f.rs1,
                    rs2: f.rs2,
                    rd: f.rd,
                    half_instruction_length: f.half_instruction_length,
                    alu_flags: f.alu_flags,
                    mem_flags: f.mem_flags,
                }
            })
            .collect();
        let runs = self
            .runs
            .iter()
            .map(|&(first_pc, row, len)| DecodeRun { first_pc, row, len })
            .collect();
        DecodeRecords::new(entries, runs)
    }

    /// The entry of DECODE row `row` (a row [`Self::row`] returned).
    #[inline]
    pub fn entry(&self, row: u32) -> &DecodeEntry {
        &self.entries[row as usize]
    }

    /// The DECODE row of the CPU padding entry (`pc = CPU_PADDING_PC`).
    pub fn padding_row(&self) -> usize {
        self.entries.len()
    }

    /// `op` with its decode.
    #[inline]
    pub fn op<'a>(&'a self, op: &'a super::cpu::CpuOperation) -> super::cpu::CpuOp<'a> {
        super::cpu::CpuOp::new(self.entry(op.decode_row), op)
    }
}

/// Counts one DECODE lookup per row of `rows` into the MU column (rows a
/// [`DecodeTable`] gives).
pub fn count_rows(
    trace: &mut TraceTable<GoldilocksField, GoldilocksExtension>,
    rows: impl IntoIterator<Item = usize>,
) {
    for row in rows {
        let current = trace.main_table.get(row, cols::MU);
        trace.main_table.set_fe(row, cols::MU, current + FE::one());
    }
}

/// Adds `counts[row]` DECODE lookups to each row's MU column at once: the
/// column [`count_rows`] leaves after `counts[row]` lookups of that row, the
/// field's sums being exact. Rows with no count are not touched. The first
/// counted row the trace does not have is the error.
pub fn add_row_counts(
    trace: &mut TraceTable<GoldilocksField, GoldilocksExtension>,
    counts: &[u64],
) -> Result<(), usize> {
    for (row, &n) in counts.iter().enumerate() {
        if n == 0 {
            continue;
        }
        if row >= trace.main_table.height {
            return Err(row);
        }
        let current = trace.main_table.get(row, cols::MU);
        trace
            .main_table
            .set_fe(row, cols::MU, current + FE::from(n));
    }
    Ok(())
}

/// Updates multiplicities in the DECODE trace table.
///
/// For each PC in `lookups`, increments the MU column in the corresponding row.
pub fn update_multiplicities(
    trace: &mut TraceTable<GoldilocksField, GoldilocksExtension>,
    pc_to_row: &PcToRow,
    lookups: &[u64],
) {
    for &pc in lookups {
        if let Some(&row_idx) = pc_to_row.get(&pc) {
            let current = trace.main_table.get(row_idx, cols::MU);
            trace
                .main_table
                .set_fe(row_idx, cols::MU, current + FE::one());
        }
    }
}

// =========================================================================
// Bus interactions
// =========================================================================

/// Creates all bus interactions for the DECODE table.
///
/// The DECODE table is a **receiver** that accepts lookups from the CPU table.
/// Per spec (cpu.toml): input = ["pc", "imm", "packed_decode"]
pub fn bus_interactions() -> Vec<BusInteraction> {
    vec![
        // DECODE[pc, imm, packed_decode] - receiver from CPU
        BusInteraction::receiver(
            BusId::Decode,
            Multiplicity::Column(cols::MU),
            vec![
                // pc as DWordWL (2 bus elements)
                BusValue::Packed {
                    start_column: cols::PC_0,
                    packing: Packing::DWordWL,
                },
                // imm as DWordWL (2 bus elements)
                BusValue::Packed {
                    start_column: cols::IMM_0,
                    packing: Packing::DWordWL,
                },
                // packed_decode as Direct (1 bus element)
                BusValue::Packed {
                    start_column: cols::PACKED_DECODE,
                    packing: Packing::Direct,
                },
            ],
        ),
    ]
}

// =========================================================================
// Precomputed commitment
// =========================================================================

/// The precomputed columns themselves, `0..NUM_PRECOMPUTED_COLS` of the DECODE
/// trace: the program's instruction table.
///
/// The multilinear path checks a proof's claimed openings against these instead
/// of comparing a commitment, so it needs the values and not just their root.
/// This is what binds a proof to the program it claims to run.
pub fn preprocessed_columns(instructions: &U64HashMap<Instruction>) -> Vec<Vec<FE>> {
    // MU=0: only the precomputed columns are wanted.
    let (trace, _pc_to_row) = generate_decode_trace(instructions);
    let num_rows = trace.num_rows();
    (0..NUM_PRECOMPUTED_COLS)
        .map(|col_idx| {
            (0..num_rows)
                .map(|row_idx| *trace.main_table.get(row_idx, col_idx))
                .collect()
        })
        .collect()
}

// =========================================================================
// ELF to Instructions (for verifier)
// =========================================================================

/// A program's instructions by pc: [`instructions_from_elf`]'s map.
pub type Instructions = U64HashMap<Instruction>;

/// Extract instructions from an ELF without running the executor.
///
/// This is the minimal computation needed for verifier to compute
/// the DECODE commitment from the program. Prover and verifier both build
/// DECODE from this map. A trap word is left out: it has no DECODE row
/// ([`rows_of`]), so a run that steps through it has no proof.
pub fn instructions_from_elf(elf: &Elf) -> Result<Instructions, InstructionError> {
    let mut map = U64HashMap::default();
    for seg in elf.data.iter().filter(|s| s.is_executable) {
        #[cfg(test)]
        let as_nops = TRAPS_AS_NOPS
            .lock()
            .is_ok_and(|segments| segments.contains(&seg.values));
        for (i, &word) in seg.values.iter().enumerate() {
            let pc = seg.base_addr + (i as u64 * 4);
            let instruction = Instruction::parse(word)?;
            #[cfg(test)]
            if as_nops && instruction.is_trap() {
                map.insert(pc, TRAP_AS_NOP);
                continue;
            }
            if instruction.is_trap() {
                // A trap word leaves its pc with no instruction. `remove`, not
                // a skip: `Elf::load` refuses overlapping segments, but an
                // `Elf` built another way could put one there first.
                map.remove(&pc);
            } else {
                map.insert(pc, instruction);
            }
        }
    }
    Ok(map)
}

/// Include the CPU padding row, then pad to a power of two.
pub(crate) fn decode_rows(instructions: usize) -> usize {
    (instructions + 1).next_power_of_two().max(2)
}

/// A program's instructions ([`instructions_from_elf`]) and DECODE's
/// precomputed columns from them, built the first time they are asked for
/// and then handed out as copies ([`Self::columns`]).
pub(crate) struct Decoded {
    elf: Arc<[u8]>,
    elf_digest: std::sync::OnceLock<multilinear::whir_commit::Commitment>,
    instructions: Instructions,
    columns: std::sync::OnceLock<Vec<Vec<FE>>>,
}

impl Decoded {
    fn new(elf: &[u8], instructions: Instructions) -> Self {
        Self {
            elf: elf.into(),
            elf_digest: std::sync::OnceLock::new(),
            instructions,
            columns: std::sync::OnceLock::new(),
        }
    }

    pub(crate) fn elf(&self) -> &Arc<[u8]> {
        &self.elf
    }

    /// The transcript digest of the same ELF whose bytes key the cache.
    pub(crate) fn elf_digest(&self) -> &multilinear::whir_commit::Commitment {
        self.elf_digest
            .get_or_init(|| crate::statement::elf_digest(&self.elf))
    }

    /// The height of the ELF-derived columns. The verifier's instruction map
    /// already excludes traps, so its length is the number of instruction rows.
    pub(crate) fn num_vars(&self) -> usize {
        decode_rows(self.instructions.len()).ilog2() as usize
    }

    /// DECODE's precomputed columns ([`preprocessed_columns`]), built once.
    pub(crate) fn columns(&self) -> Vec<Vec<FE>> {
        self.columns
            .get_or_init(|| preprocessed_columns(&self.instructions))
            .clone()
    }
}

/// One framed program, keyed by the full ELF bytes and block format tag.
/// DECODE's instructions and columns depend only on the ELF. The prepared
/// root cache also compares the full ChainConfig for the commitment.
struct KeptDecode {
    format: Vec<u8>,
    decoded: Arc<Decoded>,
    bytes: usize,
}

const KEPT_DECODES: usize = 4;
const KEPT_DECODE_BYTES: usize = 256 * 1024 * 1024;

struct KeptDecodeEntries {
    lru: Vec<Arc<KeptDecode>>,
    bytes: usize,
}

struct KeptDecodeCache {
    entries: Mutex<KeptDecodeEntries>,
    byte_limit: usize,
}

impl KeptDecodeCache {
    const fn new(byte_limit: usize) -> Self {
        Self {
            entries: Mutex::new(KeptDecodeEntries {
                lru: Vec::new(),
                bytes: 0,
            }),
            byte_limit,
        }
    }

    fn candidates(&self) -> Option<Vec<Arc<KeptDecode>>> {
        Some(self.entries.lock().ok()?.lru.clone())
    }

    fn find_and_refresh(
        &self,
        candidates: &[Arc<KeptDecode>],
        elf: &[u8],
        format: &[u8],
    ) -> Option<Arc<Decoded>> {
        let hit = candidates
            .iter()
            .rev()
            .find(|entry| entry.format == format && entry.decoded.elf.as_ref() == elf)?;
        if let Ok(mut kept) = self.entries.lock()
            && let Some(at) = kept.lru.iter().position(|entry| Arc::ptr_eq(entry, hit))
        {
            kept.lru[at..].rotate_left(1);
        }
        Some(hit.decoded.clone())
    }

    fn get_or_keep(&self, decoded: Arc<Decoded>, format: &[u8]) -> Arc<Decoded> {
        // Budget for the columns even before they are built. Allow twice the
        // map's usable capacity for allocated buckets and their control bytes.
        let map_bytes = decoded
            .instructions
            .capacity()
            .saturating_mul(2 * (size_of::<(u64, Instruction)>() + 1));
        let column_bytes = decode_rows(decoded.instructions.len())
            .saturating_mul(NUM_PRECOMPUTED_COLS * size_of::<FE>());
        let bytes = decoded
            .elf
            .len()
            .saturating_add(map_bytes)
            .saturating_add(column_bytes);
        if bytes > self.byte_limit {
            return decoded;
        }

        while let Some(candidates) = self.candidates() {
            // Another thread may have admitted the program while we decoded.
            if let Some(hit) = self.find_and_refresh(&candidates, &decoded.elf, format) {
                return hit;
            }
            let Ok(mut kept) = self.entries.lock() else {
                break;
            };
            // Retry if the compared candidates changed. Hits only reorder
            // the entries, so they do not invalidate this check.
            if kept.lru.len() != candidates.len()
                || kept
                    .lru
                    .iter()
                    .any(|entry| !candidates.iter().any(|other| Arc::ptr_eq(entry, other)))
            {
                continue;
            }
            while kept.lru.len() >= KEPT_DECODES || kept.bytes > self.byte_limit - bytes {
                // The snapshot pins evicted entries until the lock is dropped.
                let oldest = kept.lru.remove(0);
                kept.bytes -= oldest.bytes;
            }
            kept.bytes += bytes;
            kept.lru.push(Arc::new(KeptDecode {
                format: format.to_vec(),
                decoded: decoded.clone(),
                bytes,
            }));
            break;
        }
        decoded
    }
}

#[cfg(not(test))]
static KEPT_DECODE: KeptDecodeCache = KeptDecodeCache::new(KEPT_DECODE_BYTES);

fn with_kept_decode<T>(f: impl FnOnce(&KeptDecodeCache) -> T) -> T {
    #[cfg(test)]
    {
        KEPT_DECODE.with(f)
    }
    #[cfg(not(test))]
    {
        f(&KEPT_DECODE)
    }
}

/// `elf`'s instructions and DECODE (`program` is `elf` loaded) for a
/// verifier: a resident one frames statement after statement over one ELF,
/// so the process keeps recently used programs ([`KeptDecode`]) within a
/// budget and reuses them for the same ELF bytes and format tag. A word
/// that does not decode is an error, as [`instructions_from_elf`]'s.
pub(crate) fn decoded_for_verifier(
    elf: &[u8],
    program: &Elf,
    format: &[u8],
) -> Result<Arc<Decoded>, InstructionError> {
    let decode = || {
        instructions_from_elf(program).map(|instructions| Arc::new(Decoded::new(elf, instructions)))
    };
    if keep_decode() {
        with_kept_decode(|cache| {
            if let Some(candidates) = cache.candidates()
                && let Some(hit) = cache.find_and_refresh(&candidates, elf, format)
            {
                return Ok(hit);
            }
            Ok(cache.get_or_keep(decode()?, format))
        })
    } else {
        decode()
    }
}

/// Whether the process keeps programs' DECODE ([`decoded_for_verifier`]):
/// always, but under the tests only on a thread that asks
/// ([`KEEP_DECODE_FOR_TEST`]), so no test's DECODE is another test's.
fn keep_decode() -> bool {
    #[cfg(test)]
    {
        KEEP_DECODE_FOR_TEST.with(std::cell::Cell::get)
    }
    #[cfg(not(test))]
    {
        true
    }
}

#[cfg(test)]
thread_local! {
    static KEPT_DECODE: KeptDecodeCache = const { KeptDecodeCache::new(KEPT_DECODE_BYTES) };
    /// Tests only: on this thread, the process keeps programs' DECODE.
    pub(crate) static KEEP_DECODE_FOR_TEST: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// Tests only: how many programs the process keeps.
#[cfg(test)]
pub(crate) fn kept_decodes_for_test() -> usize {
    with_kept_decode(|cache| cache.entries.lock().expect("the kept programs").lru.len())
}

/// Tests only: executable segments, by their words, whose trap words
/// [`instructions_from_elf`] keeps as [`TRAP_AS_NOP`]: the DECODE of a prover
/// (or a verifier) that runs a trap as a no-op, for a forging test. Keyed by
/// the words, so no other test's program is touched.
#[cfg(test)]
pub(crate) static TRAPS_AS_NOPS: std::sync::Mutex<Vec<Vec<u32>>> =
    std::sync::Mutex::new(Vec::new());

/// Tests only: `addi x0, x0, 0`, the no-op row a trap word is given under
/// [`TRAPS_AS_NOPS`].
#[cfg(test)]
pub(crate) const TRAP_AS_NOP: Instruction = Instruction::ArithImm {
    dst: 0,
    src: 0,
    imm: 0,
    op: executor::vm::instruction::decoding::ArithOp::Add,
};

#[cfg(test)]
mod kept_tests {
    use super::*;

    /// ★ A verifier process keeps a program's DECODE by its ELF bytes and
    /// format tag, compared in full: the same bytes (another copy) under the
    /// same tag take the kept one, its columns built once and equal to a
    /// fresh build; other bytes, or the same bytes under another tag, are
    /// other programs, each with its own columns; at most
    /// [`KEPT_DECODES`] are kept. Without the thread's ask (every other
    /// test) nothing is kept.
    #[test]
    fn a_verifier_keeps_decode_by_elf_bytes_and_format() {
        let a: &[u8] = include_bytes!("../lfm/testdata/basic-program.elf");
        let b: &[u8] = include_bytes!("../lfm/testdata/poc_rodata_commit.elf");
        let load = |bytes: &[u8]| Elf::load(bytes).expect("the ELF loads");
        let (pa, pb) = (load(a), load(b));
        let fresh = |p: &Elf| preprocessed_columns(&instructions_from_elf(p).expect("decodes"));
        let (fa, fb) = (fresh(&pa), fresh(&pb));
        assert_ne!(fa, fb, "two programs, two DECODEs");
        // Not asked: nothing kept.
        let off = decoded_for_verifier(a, &pa, b"tag one").expect("decodes");
        assert_eq!(off.columns(), fa);
        assert_eq!(kept_decodes_for_test(), 0);

        KEEP_DECODE_FOR_TEST.with(|c| c.set(true));
        let first = decoded_for_verifier(a, &pa, b"tag one").expect("decodes");
        assert_eq!(first.columns(), fa, "the kept columns are a fresh build's");
        assert_eq!(1 << first.num_vars(), fa[0].len());
        assert_eq!(*first.elf_digest(), crate::statement::elf_digest(a));
        let copy = a.to_vec();
        let again = decoded_for_verifier(&copy, &pa, b"tag one").expect("decodes");
        assert!(
            Arc::ptr_eq(&first, &again),
            "the same bytes, another copy: the kept program"
        );
        assert!(again.columns.get().is_some(), "built once, kept");
        let other = decoded_for_verifier(b, &pb, b"tag one").expect("decodes");
        assert!(!Arc::ptr_eq(&first, &other), "other bytes");
        assert_eq!(other.columns(), fb, "other bytes, their own columns");
        let retagged = decoded_for_verifier(a, &pa, b"tag two").expect("decodes");
        assert!(
            !Arc::ptr_eq(&first, &retagged),
            "the same bytes under another format tag"
        );
        assert_eq!(kept_decodes_for_test(), 3);
        let touched = decoded_for_verifier(a, &pa, b"tag one").expect("decodes");
        assert!(Arc::ptr_eq(&first, &touched));
        decoded_for_verifier(b, &pb, b"tag 3").expect("decodes");
        decoded_for_verifier(b, &pb, b"tag 4").expect("decodes");
        assert_eq!(kept_decodes_for_test(), KEPT_DECODES);
        let hot = decoded_for_verifier(a, &pa, b"tag one").expect("decodes");
        assert!(Arc::ptr_eq(&first, &hot), "the recent hit survives");
        let cold = decoded_for_verifier(b, &pb, b"tag one").expect("decodes");
        assert!(!Arc::ptr_eq(&other, &cold), "the oldest entry was evicted");
    }

    #[test]
    fn kept_decode_budgets_lazy_columns_before_admission() {
        let column_bytes = 2 * NUM_PRECOMPUTED_COLS * size_of::<FE>();
        let budget = column_bytes + 1;
        let cache = KeptDecodeCache::new(budget);
        let decode = |elf: &[u8]| Arc::new(Decoded::new(elf, Instructions::default()));

        cache.get_or_keep(decode(b"a"), b"tag");
        let resident = cache.get_or_keep(decode(b"b"), b"tag");
        assert!(resident.columns.get().is_none());

        let mut instructions = Instructions::default();
        instructions.insert(0, TRAP_AS_NOP);
        for oversized in [decode(b"ab"), Arc::new(Decoded::new(b"c", instructions))] {
            let request_local = cache.get_or_keep(oversized.clone(), b"tag");
            assert!(Arc::ptr_eq(&oversized, &request_local));
            assert!(oversized.columns.get().is_none());
        }
        let kept = cache.entries.lock().unwrap();
        assert_eq!(kept.bytes, budget);
        assert_eq!(kept.lru.len(), 1);
        assert!(Arc::ptr_eq(&kept.lru[0].decoded, &resident));
    }
}
