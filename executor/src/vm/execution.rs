use std::{cmp::Ordering, fmt::Debug};

use crate::{
    elf::Elf,
    vm::{
        instruction::{
            decoding::{Instruction, InstructionError},
            execution::ExecutionError,
        },
        logs::Log,
        memory::{ExecPaths, GuestMemory, Memory, MemoryError, U64HashMap},
        registers::Registers,
    },
};

pub struct ReturnValues {
    pub memory_values: Vec<u8>,
    pub register_values: (i64, i64),
}

/// Result of program execution including logs and predecoded instructions
pub struct ExecutionResult {
    pub return_values: ReturnValues,
    pub logs: Vec<Log>,
    /// Predecoded instructions map (pc -> instruction)
    /// Use this to look up instructions by their PC from the logs
    pub instructions: U64HashMap<Instruction>,
}

/// Size of each log chunk - balances memory usage vs callback overhead
pub(crate) const CHUNK_SIZE: usize = 100_000;

/// The most logs [`Executor::resume_owned`] reserves for its next call
/// (2^22, 160 MiB); past it the buffer grows as logs are written.
const MAX_RESERVED_LOGS: usize = 1 << 22;

/// Result of executing one window (`epoch_size` cycles) of [`Executor::run_epochs`]:
/// the logs produced during the window and the VM state at its end. That state
/// is the starting state of the next window.
#[derive(Debug)]
pub struct EpochExecution {
    pub logs: Vec<Log>,
    pub end_pc: u64,
    pub end_registers: Registers,
    pub end_memory: Memory,
}

/// Executor state for chunked execution
pub struct Executor {
    memory: Memory,
    registers: Registers,
    pc: u64,
    pub instructions: InstructionCache,
    logs: Vec<Log>,
    /// A handed-out window's buffer given back ([`Executor::recycle`]).
    spare: Option<Vec<Log>>,
    /// The run's capped calls (bn254, JUMPDEST) against a block's caps.
    budget: CallBudget,
}

impl Executor {
    pub fn new(program: &Elf, private_inputs: Vec<u8>) -> Result<Self, ExecutorError> {
        Self::with_memory(program, private_inputs, Memory::default())
    }

    /// The run's bn254 caps from now on, instead of a block's
    /// ([`crate::bn254::Bn254Budget`]; a test's, or a direct VM program's).
    pub fn set_bn254_caps(&mut self, max_calls: u64, max_steps: u64) {
        self.budget.set_bn254_caps(max_calls, max_steps);
    }

    /// The run's JUMPDEST row cap from now on, instead of a block's
    /// ([`crate::jumpdest::JumpdestBudget`]).
    pub fn set_jumpdest_cap(&mut self, max_rows: u64) {
        self.budget.set_jumpdest_cap(max_rows);
    }

    /// The run's BLAKE2b caps from now on, instead of a block's
    /// ([`crate::blake2::Blake2Budget`]).
    pub fn set_blake2_caps(&mut self, max_calls: u64, max_rounds: u64) {
        self.budget.set_blake2_caps(max_calls, max_rounds);
    }

    /// [`Executor::new`] on the given access paths (the default is
    /// [`ExecPaths::FAST`]): what a test compares the paths with.
    pub fn new_with_paths(
        program: &Elf,
        private_inputs: Vec<u8>,
        paths: ExecPaths,
    ) -> Result<Self, ExecutorError> {
        let memory = Memory::with_paths(paths);
        Self::with_memory(program, private_inputs, memory)
    }

    fn with_memory(
        program: &Elf,
        private_inputs: Vec<u8>,
        mut memory: Memory,
    ) -> Result<Self, ExecutorError> {
        memory.store_private_inputs(private_inputs)?;
        let instructions = InstructionCache::new(&program.data)?;
        load_program(&program.data, &mut memory)?;

        Ok(Self {
            memory,
            registers: Registers::default(),
            pc: program.entry_point,
            instructions,
            logs: Vec::with_capacity(CHUNK_SIZE),
            spare: None,
            budget: CallBudget::default(),
        })
    }

    /// Resume execution and return next logs. Returns None when program is finished.
    pub fn resume(&mut self) -> Result<Option<&[Log]>, ExecutorError> {
        self.resume_with_limit(CHUNK_SIZE)
    }

    /// Resume execution for the next chunk, capping it so `total_cycles`
    /// never overshoots `cycle_budget`: a full `CHUNK_SIZE` normally, or just
    /// the cycles still owed for the final chunk. `cycle_budget` of `None`
    /// always runs a full chunk. Centralizes the cap math so the flamegraph
    /// and plain execute drive loops can't drift apart on it.
    pub fn resume_budgeted(
        &mut self,
        total_cycles: u64,
        cycle_budget: Option<u64>,
    ) -> Result<Option<&[Log]>, ExecutorError> {
        let limit = cycle_budget
            .map(|budget| ((budget - total_cycles) as usize).min(CHUNK_SIZE))
            .unwrap_or(CHUNK_SIZE);
        self.resume_with_limit(limit)
    }

    /// Current program counter (0 once the program has halted).
    pub fn pc(&self) -> u64 {
        self.pc
    }

    /// Current register state.
    pub fn registers(&self) -> &Registers {
        &self.registers
    }

    /// Current memory state.
    pub fn memory(&self) -> &Memory {
        &self.memory
    }

    /// The run's state replaced: `pc`, the registers, and a memory holding
    /// `snapshot`'s bytes and the public output `public_output` (on this
    /// executor's access paths). The program stays. What a check re-executes
    /// a window of another engine's run from.
    pub fn restore(
        &mut self,
        pc: u64,
        registers: Registers,
        snapshot: &crate::vm::memory::MemorySnapshot,
        public_output: Vec<u8>,
    ) {
        self.memory = Memory::from_snapshot(snapshot, public_output, self.memory.paths());
        self.registers = registers;
        self.pc = pc;
    }

    /// Resume execution, running at most `limit` cycles, and return the logs
    /// produced. Returns None when the program is finished.
    pub fn resume_with_limit(&mut self, limit: usize) -> Result<Option<&[Log]>, ExecutorError> {
        if self.pc == 0 {
            return Ok(None);
        }

        self.logs.clear();

        while self.pc != 0 && self.logs.len() < limit {
            let log = step(
                &mut self.pc,
                &mut self.registers,
                &mut self.memory,
                &self.instructions,
                &mut self.budget,
            )?;
            self.logs.push(log);
        }

        if self.logs.is_empty() {
            Ok(None)
        } else {
            Ok(Some(&self.logs))
        }
    }

    /// [`Executor::resume_with_limit`], the logs handed out as they lie rather
    /// than lent: the executor keeps a new buffer of `limit` logs for the next
    /// call. The same logs, without the copy a caller that keeps them would
    /// make of the borrowed slice.
    ///
    /// The buffer handed out holds exactly its logs (capacity = length), as a
    /// copied slice would: a caller that counts a window's bytes by its
    /// capacity when it takes it and by its length when it lets it go (the
    /// block prover's memory log does) counts the same bytes both times.
    pub fn resume_owned(&mut self, limit: usize) -> Result<Option<Vec<Log>>, ExecutorError> {
        // A window's worth, no more than a bound: a caller passing
        // `usize::MAX` as "the rest" must not reserve it.
        let window = limit.min(MAX_RESERVED_LOGS);
        if self.logs.capacity() < window {
            // Reserved once, exactly: no doubling past the window as it fills.
            self.logs.clear();
            self.logs.reserve_exact(window);
        }
        if self.resume_with_limit(limit)?.is_none() {
            return Ok(None);
        }
        let next = crate::vm::logs::next_buffer(&mut self.spare, window);
        let mut logs = std::mem::replace(&mut self.logs, next);
        // A full window already fills its buffer; the first (the executor's
        // own buffer, sized before the window was known) and the last (the
        // run ended early) may not.
        logs.shrink_to_fit();
        Ok(Some(logs))
    }

    /// Gives back a buffer [`Executor::resume_owned`] handed out, once its
    /// logs are no longer needed: the next window is written into it (when it
    /// holds a whole window) instead of into fresh memory. The logs are the
    /// same either way.
    pub fn recycle(&mut self, buffer: Vec<Log>) {
        self.spare = Some(buffer);
    }

    fn get_return_values(&self) -> Result<ReturnValues, ExecutorError> {
        let memory_return_value = self.memory.read_return_value()?;
        let registers_return_values = self.registers.read_return_values();

        Ok(ReturnValues {
            memory_values: memory_return_value,
            register_values: (
                registers_return_values.0 as i64,
                registers_return_values.1 as i64,
            ),
        })
    }

    /// Get return values after execution is complete (call after resume() returns None)
    pub fn finish(self) -> Result<ReturnValues, ExecutorError> {
        self.get_return_values()
    }

    /// Run to completion and return all logs (consumes executor)
    pub fn run(mut self) -> Result<ExecutionResult, ExecutorError> {
        let mut logs = Vec::with_capacity(CHUNK_SIZE);

        while let Some(chunk) = self.resume()? {
            logs.extend_from_slice(chunk);
        }

        Ok(ExecutionResult {
            return_values: self.get_return_values()?,
            logs,
            instructions: self.instructions.into_instruction_map(),
        })
    }

    /// Run to completion, splitting execution into windows of at most `epoch_size`
    /// cycles. Each window captures its logs and the VM state at its end, which is
    /// the starting state of the next window. Consumes the executor.
    ///
    /// Test/bench helper: the block prover streams windows via
    /// `resume_owned` / `resume_with_limit` directly.
    pub fn run_epochs(mut self, epoch_size: usize) -> Result<Vec<EpochExecution>, ExecutorError> {
        assert!(epoch_size > 0, "epoch_size must be greater than zero");

        let mut epochs = Vec::new();
        while let Some(logs) = self.resume_with_limit(epoch_size)? {
            let logs = logs.to_vec();
            epochs.push(EpochExecution {
                logs,
                end_pc: self.pc,
                end_registers: self.registers.clone(),
                end_memory: self.memory.clone(),
            });
        }
        Ok(epochs)
    }
}

/// The last word of the 64-bit address space.
const LAST_WORD: u64 = 0u64.wrapping_sub(4);

/// A run's calls whose tables a block caps, each against its caps: the bn254
/// multiplications' calls and steps, the JUMPDEST calls' rows, and the
/// BLAKE2b calls and their rounds. Every
/// engine takes an ECALL into it before the call runs ([`step`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CallBudget {
    pub bn254: crate::bn254::Bn254Budget,
    pub jumpdest: crate::jumpdest::JumpdestBudget,
    pub blake2: crate::blake2::Blake2Budget,
}

impl CallBudget {
    /// No cap: for a replay of cycles a run has already taken.
    pub const fn unlimited() -> Self {
        Self {
            bn254: crate::bn254::Bn254Budget::unlimited(),
            jumpdest: crate::jumpdest::JumpdestBudget::unlimited(),
            blake2: crate::blake2::Blake2Budget::unlimited(),
        }
    }

    /// The bn254 caps from now on, the calls and steps taken kept.
    pub fn set_bn254_caps(&mut self, max_calls: u64, max_steps: u64) {
        let (calls, steps) = self.bn254.taken();
        self.bn254 = crate::bn254::Bn254Budget::with_caps(max_calls, max_steps);
        self.bn254.restore(calls, steps);
    }

    /// The JUMPDEST row cap from now on, the rows taken kept.
    pub fn set_jumpdest_cap(&mut self, max_rows: u64) {
        let rows = self.jumpdest.taken();
        self.jumpdest = crate::jumpdest::JumpdestBudget::with_cap(max_rows);
        self.jumpdest.restore(rows);
    }

    /// The BLAKE2b caps from now on, the calls and rounds taken kept.
    pub fn set_blake2_caps(&mut self, max_calls: u64, max_rounds: u64) {
        let (calls, rounds) = self.blake2.taken();
        self.blake2 = crate::blake2::Blake2Budget::with_caps(max_calls, max_rounds);
        self.blake2.restore(calls, rounds);
    }

    /// Takes the ECALL at hand (`registers` before it) into its budget, if
    /// its call is a capped one: a run over a block's caps stops at the call
    /// that crosses them, nothing of it read or written.
    fn take<M: GuestMemory>(
        &mut self,
        registers: &Registers,
        memory: &M,
    ) -> Result<(), ExecutionError> {
        let number = registers.read(17)?;
        if number == crate::bn254::BN254_SYSCALL_NUMBER {
            let k_addr = registers.read(12)?;
            self.bn254
                .take(memory, k_addr)
                .map_err(ExecutionError::Bn254)?;
        } else if number == crate::jumpdest::JUMPDEST_SYSCALL_NUMBER {
            self.jumpdest
                .take(registers.read(12)?)
                .map_err(ExecutionError::Jumpdest)?;
        } else if number == crate::blake2::BLAKE2B_SYSCALL_NUMBER {
            self.blake2
                .take(memory, registers.read(10)?)
                .map_err(ExecutionError::Blake2b)?;
        }
        Ok(())
    }
}

/// One cycle: the instruction at `pc` (from the decoded segments, else
/// decoded from the word in memory) executed, `pc` moved on. The reference
/// executor's whole loop body; the fast engine's for every instruction it
/// does not run itself.
#[inline(always)]
pub(crate) fn step<M: GuestMemory>(
    pc: &mut u64,
    registers: &mut Registers,
    memory: &mut M,
    instructions: &InstructionCache,
    budget: &mut CallBudget,
) -> Result<Log, ExecutorError> {
    if !pc.is_multiple_of(4) {
        return Err(ExecutorError::InstructionAddressMisaligned(*pc));
    }
    // Nothing runs at the last word of the space: its fall-through would be
    // pc 0, which only the halt call enters (a jump to 0 the instruction
    // refuses itself).
    if *pc == LAST_WORD {
        return Err(ExecutionError::ExitWithoutHalt { pc: *pc }.into());
    }
    let instruction = match instructions.get(*pc) {
        Some(&instr) => instr,
        None => {
            let next_instruction = memory.load_word(*pc)?;
            Instruction::parse(next_instruction)?
        }
    };
    // A capped call is taken into the run's budget before it runs: a run
    // over a block's caps stops at the call that crosses them.
    if matches!(instruction, Instruction::EcallEbreak) {
        budget.take(registers, memory)?;
    }
    Ok(instruction.run(pc, registers, memory)?)
}

pub(crate) fn load_program<M: GuestMemory>(
    segments: &[crate::elf::Segment],
    memory: &mut M,
) -> Result<(), MemoryError> {
    for segment in segments {
        for (i, inst) in segment.values.iter().enumerate() {
            let addr = segment.base_addr + (i as u64 * 4);
            memory.store_word(addr, *inst)?;
        }
    }
    Ok(())
}

#[derive(Clone)]
pub struct InstructionSegment {
    base_addr: u64,
    instructions: Vec<Instruction>,
}

impl InstructionSegment {
    fn end_addr(&self) -> u64 {
        self.base_addr + (self.instructions.len() as u64 * 4)
    }
}

#[derive(Clone)]
pub struct InstructionCache {
    segments: Vec<InstructionSegment>,
}

impl InstructionCache {
    /// Creates an InstructionCache from a hashmap of address -> instruction.
    /// Used for testing where we don't have real ELF segments.
    pub fn from_map(map: &U64HashMap<Instruction>) -> Self {
        if map.is_empty() {
            return Self {
                segments: Vec::new(),
            };
        }

        let mut entries: Vec<_> = map.iter().collect();
        entries.sort_by_key(|(addr, _)| *addr);

        let mut segments = Vec::new();
        let mut current_base = *entries[0].0;
        let mut current_instructions = vec![*entries[0].1];

        for (addr, instruction) in entries.into_iter().skip(1) {
            let expected_addr = current_base + (current_instructions.len() as u64 * 4);
            if *addr == expected_addr {
                current_instructions.push(*instruction);
            } else {
                segments.push(InstructionSegment {
                    base_addr: current_base,
                    instructions: current_instructions,
                });
                current_base = *addr;
                current_instructions = vec![*instruction];
            }
        }

        segments.push(InstructionSegment {
            base_addr: current_base,
            instructions: current_instructions,
        });

        Self { segments }
    }

    pub fn new(segments: &[crate::elf::Segment]) -> Result<Self, InstructionError> {
        let mut result = Vec::new();
        for seg in segments.iter().filter(|s| s.is_executable) {
            let instructions = seg
                .values
                .iter()
                .map(|v| Instruction::parse(*v))
                .collect::<Result<Vec<_>, _>>()?;
            result.push(InstructionSegment {
                base_addr: seg.base_addr,
                instructions,
            });
        }
        Ok(Self { segments: result })
    }

    pub fn get(&self, pc: u64) -> Option<&Instruction> {
        // Fast path: most programs have a single executable segment
        let segment = if self.segments.len() == 1 {
            let seg = &self.segments[0];
            if pc < seg.base_addr || pc >= seg.end_addr() {
                return None;
            }
            seg
        } else {
            // Use binary search to find the segment containing pc
            let idx = self
                .segments
                .binary_search_by(|seg| {
                    if pc < seg.base_addr {
                        Ordering::Greater
                    } else if pc >= seg.end_addr() {
                        Ordering::Less
                    } else {
                        Ordering::Equal
                    }
                })
                .ok()?;
            &self.segments[idx]
        };

        let byte_offset = pc - segment.base_addr;
        if !byte_offset.is_multiple_of(4) {
            return None;
        }
        segment.instructions.get((byte_offset / 4) as usize)
    }

    /// Each decoded segment's base address and instructions.
    pub(crate) fn segments(&self) -> impl Iterator<Item = (u64, &[Instruction])> {
        self.segments
            .iter()
            .map(|s| (s.base_addr, s.instructions.as_slice()))
    }

    pub fn instruction_count(&self) -> usize {
        self.segments.iter().map(|s| s.instructions.len()).sum()
    }

    pub fn into_instruction_map(self) -> U64HashMap<Instruction> {
        let mut map = U64HashMap::default();
        for segment in self.segments {
            for (i, instruction) in segment.instructions.into_iter().enumerate() {
                let addr = segment.base_addr + (i as u64 * 4);
                map.insert(addr, instruction);
            }
        }
        map
    }
}

/// Decode a `stark::profile_markers::step_marker` hit at `pc`: the marker
/// convention is `addi x0, x0, N` (an `ArithImm` with `dst == 0`, `src == 0`,
/// `op == Add`, `N != 0`), which real code never emits spontaneously since
/// writes to `x0` are always discarded and the canonical NOP is `addi x0, x0,
/// 0`. Returns the marker's `N` if `pc` decodes to one.
pub fn decode_step_marker(instructions: &InstructionCache, pc: u64) -> Option<u32> {
    match instructions.get(pc)? {
        Instruction::ArithImm {
            dst: 0,
            src: 0,
            op: crate::vm::instruction::decoding::ArithOp::Add,
            imm,
        } if *imm != 0 => Some(*imm as u32),
        _ => None,
    }
}

#[derive(thiserror::Error, Debug)]
pub enum ExecutorError {
    #[error("Failed to decode instruction: {0}")]
    Instruction(#[from] InstructionError),
    #[error("Failed to execute instruction: {0}")]
    ExecutionError(#[from] ExecutionError),
    #[error("Memory error: {0}")]
    MemoryError(#[from] MemoryError),
    #[error("Instruction address misaligned: {0:#018x}")]
    InstructionAddressMisaligned(u64),
    #[error("History mode: {0}")]
    History(String),
}
