use executor::{
    elf::{Elf, SymbolTable},
    vm::execution::{ExecutionResult, Executor, ReturnValues},
    vm::instruction::{
        decoding::Instruction,
        execution::{DMA_MEMCPY_SYSCALL_NUMBER, DMA_MEMSET_SYSCALL_NUMBER},
    },
};
use std::ops::Range;

// NOTE: These tests require 64-bit RISC-V ELF files (RV64IM).
// The test binaries need to be recompiled for 64-bit architecture.
fn run_program_without_expect(
    elf_path: &str,
    private_inputs: Vec<u8>,
) -> Result<ReturnValues, executor::vm::execution::ExecutorError> {
    println!("Testing {}", elf_path);
    let elf_data = std::fs::read(elf_path).unwrap();
    let program = Elf::load(&elf_data).unwrap();
    println!("Program entry: 0x{:016x}", program.entry_point);
    let mut executor = Executor::new(&program, private_inputs)?;
    while let Some(_logs) = executor.resume()? {}
    executor.finish()
}

fn run_program_and_check_public_output(
    elf_path: &str,
    expected_output: Vec<u8>,
    private_inputs: Vec<u8>,
) {
    let result =
        run_program_without_expect(elf_path, private_inputs).expect("Failed to run program");

    assert_eq!(result.memory_values, expected_output);
}

fn run_program_and_check_output(elf_path: &str, expected_output: i64, private_inputs: Vec<u8>) {
    let result =
        run_program_without_expect(elf_path, private_inputs).expect("Failed to run program");

    assert!(result.register_values.0 == expected_output);
}

#[test]
fn test_basic_rust() {
    run_program_and_check_output("./program_artifacts/rust/basic_rust.elf", 0, vec![]);
}

#[test]
fn test_add() {
    run_program_and_check_output("./program_artifacts/rust/add.elf", 3, vec![]);
}

#[test]
fn test_if() {
    run_program_and_check_output("./program_artifacts/rust/if.elf", 10, vec![]);
}

#[test]
fn test_fibonacci() {
    run_program_and_check_output("./program_artifacts/rust/fibonacci.elf", 55, vec![]);
}

#[test]
fn test_fibonacci_iterative() {
    run_program_and_check_output(
        "./program_artifacts/rust/fibonacci_iterative.elf",
        1597,
        vec![],
    );
}

#[test]
fn test_byte() {
    run_program_and_check_output("./program_artifacts/rust/byte.elf", 0xDE, vec![]);
}

#[test]
fn test_byte_signed() {
    run_program_and_check_output("./program_artifacts/rust/byte_signed.elf", -8, vec![]);
}

#[test]
fn test_half() {
    run_program_and_check_output("./program_artifacts/rust/half.elf", 0xDEAD, vec![]);
}

#[test]
fn test_half_signed() {
    run_program_and_check_output(
        "./program_artifacts/rust/half_signed.elf",
        0xBEEF - 0xDEAD,
        vec![],
    );
}

#[test]
fn test_rlp() {
    run_program_and_check_output("./program_artifacts/rust/rlp.elf", 65536, vec![]);
}

#[test]
fn test_allocator() {
    run_program_and_check_public_output(
        "./program_artifacts/rust/allocator.elf",
        b"Hello World".to_vec(),
        vec![],
    );
}

#[test]
fn test_ethereum_types() {
    run_program_and_check_output("./program_artifacts/rust/ethereum_types.elf", 1, vec![]);
}

#[test]
fn test_vector() {
    run_program_and_check_public_output(
        "./program_artifacts/rust/vector.elf",
        [1, 2, 3, 4, 5].to_vec(),
        vec![],
    );
}

fn run_guest(path: &str) -> ExecutionResult {
    let elf_data = std::fs::read(path).unwrap();
    let program = Elf::load(&elf_data).unwrap();
    Executor::new(&program, vec![]).unwrap().run().unwrap()
}

/// DMA ecalls the guest actually executed. Zero means the copies were served by
/// `compiler_builtins` rather than by the accelerated `memcpy`.
fn dma_ecall_count(result: &ExecutionResult) -> usize {
    result
        .logs
        .iter()
        .filter(|log| {
            log.src1_val == DMA_MEMCPY_SYSCALL_NUMBER
                && matches!(
                    result.instructions.get(&log.current_pc),
                    Some(Instruction::EcallEbreak)
                )
        })
        .count()
}

#[test]
fn test_dma_memcpy() {
    let result = run_guest("./program_artifacts/rust/dma_memcpy_min.elf");

    assert_eq!(
        result.return_values.memory_values,
        b"DMA copies eight-byte rows and a short tail"
    );
    assert!(
        dma_ecall_count(&result) > 0,
        "the strong memcpy symbol must execute at least one DMA ecall"
    );
}

#[test]
fn test_dma_memcpy_cases() {
    run_program_and_check_public_output(
        "./program_artifacts/rust/dma_memcpy_cases.elf",
        b"dma-cases-ok".to_vec(),
        vec![],
    );
}

/// The guests above declare `memcpy` themselves, which leaves the symbol
/// undefined in their objects and forces the linker to resolve it. This guest
/// never names `memcpy`: its copies are the ones the compiler emits, which is
/// the case that silently degrades if the strong definition ever stops winning
/// symbol resolution — the guest keeps producing the right output and only the
/// ecall count drops to zero.
#[test]
fn test_dma_memcpy_compiler_emitted_copies() {
    let result = run_guest("./program_artifacts/rust/dma_memcpy_implicit.elf");

    assert_eq!(result.return_values.memory_values, b"dma-implicit-ok");
    assert!(
        dma_ecall_count(&result) > 0,
        "compiler-emitted copies must reach the DMA ecall; a zero count means the \
         guest fell back to the weak compiler_builtins memcpy"
    );
}

/// `memmove` shares the copy ecall with `memcpy`, so the only thing distinguishing it
/// is the stub's backward chunking when the ranges overlap with `dst` above `src`.
/// The guest walks both directions across the 256-byte chunk boundary; without this
/// the symbol was exercised only in `prove_elfs_tests`, where a failure reads as a
/// proving bug rather than an execution one.
#[test]
fn test_dma_memmove_cases() {
    let elf_data = std::fs::read("./program_artifacts/rust/dma_memmove_cases.elf").unwrap();
    let program = Elf::load(&elf_data).unwrap();
    let result = Executor::new(&program, vec![]).unwrap().run().unwrap();

    assert_eq!(result.return_values.memory_values, b"dma-memmove-ok");
    assert!(
        result.logs.iter().any(|log| {
            log.src1_val == DMA_MEMCPY_SYSCALL_NUMBER
                && matches!(
                    result.instructions.get(&log.current_pc),
                    Some(Instruction::EcallEbreak)
                )
        }),
        "the strong memmove symbol must execute at least one copy ecall"
    );
}

#[test]
fn test_dma_memset_cases() {
    let elf_data = std::fs::read("./program_artifacts/rust/dma_memset_cases.elf").unwrap();
    let program = Elf::load(&elf_data).unwrap();
    let result = Executor::new(&program, vec![]).unwrap().run().unwrap();

    assert_eq!(result.return_values.memory_values, b"dma-memset-ok");
    assert!(
        result.logs.iter().any(|log| {
            log.src1_val == DMA_MEMSET_SYSCALL_NUMBER
                && matches!(
                    result.instructions.get(&log.current_pc),
                    Some(Instruction::EcallEbreak)
                )
        }),
        "the strong memset symbol must execute at least one DMA ecall"
    );
}

#[test]
fn test_hashmap() {
    run_program_and_check_output("./program_artifacts/rust/hashmap.elf", 3, vec![]);
}

#[test]
fn test_asm() {
    run_program_and_check_output("./program_artifacts/rust/asm.elf", 42, vec![]);
}

#[test]
fn test_print() {
    run_program_and_check_output("./program_artifacts/rust/print.elf", 1, vec![]);
}

#[test]
fn test_stdout() {
    run_program_and_check_output("./program_artifacts/rust/stdout.elf", 1, vec![]);
}

#[test]
fn test_panic() {
    let result = run_program_without_expect("./program_artifacts/rust/panic.elf", vec![]);
    assert!(result.is_err());
    if let Err(executor::vm::execution::ExecutorError::ExecutionError(
        executor::vm::instruction::execution::ExecutionError::Panic(msg),
    )) = result
    {
        assert_eq!(msg, "This is a panic test");
    } else {
        panic!("Expected panic error");
    }
}

#[test]
fn test_commit() {
    run_program_and_check_public_output(
        "./program_artifacts/rust/commit.elf",
        vec![4, 5, 6, 7],
        vec![4, 5, 6, 7],
    );
}

const ETHREX_ELF: &str = "./program_artifacts/rust/ethrex.elf";
const MEM_SWEEP_ELF: &str = "./program_artifacts/rust/mem_sweep.elf";

/// `ecall`. The copy accelerator's `memcpy`, `memmove` and `memset` stubs (syscalls'
/// `entrypoint.rs`) each contain one; compiler_builtins' routines and the
/// `fast-memcpy` software `memcpy` contain none.
const ECALL: u32 = 0x0000_0073;

/// `ld` (opcode and funct3 bits). The runtime's `memcmp` compares doublewords with it;
/// compiler_builtins' `memcmp` loads one byte at a time.
const LD: u32 = 0x0000_3003;

/// The address range and the instruction words of the function that starts at `pc`.
fn function_at(program: &Elf, symbols: &SymbolTable, pc: u64) -> Option<(Range<u64>, Vec<u32>)> {
    let f = symbols.lookup(pc).filter(|f| f.address == pc)?;
    let segment = program.data.iter().find(|s| {
        s.is_executable && pc >= s.base_addr && pc < s.base_addr + 4 * s.values.len() as u64
    })?;
    let first = ((pc - segment.base_addr) / 4) as usize;
    let words = segment.values[first..first + (f.size / 4) as usize].to_vec();
    Some((pc..pc + f.size, words))
}

/// The address range and the instruction words of the function `name` in an ELF.
fn function_in(elf_bytes: &[u8], name: &str) -> (Range<u64>, Vec<u32>) {
    let program = Elf::load(elf_bytes).unwrap();
    let symbols = SymbolTable::parse(elf_bytes);
    for segment in program.data.iter().filter(|s| s.is_executable) {
        for i in 0..segment.values.len() as u64 {
            let pc = segment.base_addr + 4 * i;
            if symbols
                .lookup(pc)
                .is_some_and(|f| f.address == pc && f.name == name)
            {
                return function_at(&program, &symbols, pc).unwrap();
            }
        }
    }
    panic!("no function `{name}` in the ELF");
}

/// The address range and the instruction words of what `name` executes: the
/// function itself or, when it is a two-instruction tail jump (`auipc rd, hi` then
/// `jalr x0, lo(rd)`, which is how these guests' `memmove` enters compiler_builtins'
/// implementation), the function it jumps to. The words are compared across ELFs,
/// so they must not depend on where the code sits.
fn body_of(elf_bytes: &[u8], name: &str) -> (Range<u64>, Vec<u32>) {
    let (range, words) = function_in(elf_bytes, name);
    let &[auipc, jalr] = words.as_slice() else {
        return (range, words);
    };
    let rd = (auipc >> 7) & 31;
    let is_auipc = auipc & 0x7f == 0x17;
    let is_jump = jalr & 0x7f == 0x67 && (jalr >> 7) & 31 == 0 && (jalr >> 15) & 31 == rd;
    if !(is_auipc && is_jump) {
        return (range, words);
    }
    let hi = i64::from((auipc & 0xffff_f000) as i32);
    let lo = i64::from(jalr as i32 >> 20);
    let target = (range.start as i64 + hi + lo) as u64;
    let program = Elf::load(elf_bytes).unwrap();
    let symbols = SymbolTable::parse(elf_bytes);
    function_at(&program, &symbols, target)
        .unwrap_or_else(|| panic!("`{name}` jumps to {target:#x}, where no function starts"))
}

/// In-VM sweep of the memory routines the guest links (`memcpy`, `memmove` and
/// `memset` are the runtime's copy-accelerator stubs; `memcmp` is the runtime's
/// doubleword routine). The guest compares every result with values
/// recomputed from the index and commits `OK` plus its case counts, or `FAIL` plus
/// the first failing case. Counts, in order: memcpy at every length 0..=1100 and
/// offsets mod 8; memcpy at lengths 0..=160 and offsets mod 16; memcpy large lengths,
/// lengths up to a page and the compiler's own copies; memcpy onto itself and between
/// touching regions; memmove overlapping both ways; memset; memcmp calls.
#[test]
fn test_mem_sweep() {
    let elf = std::fs::read(MEM_SWEEP_ELF).unwrap();
    // The stubs' own ECALLs are the only instructions inside them that read a7.
    let stubs = ["memcpy", "memmove", "memset"].map(|name| {
        let (range, words) = function_in(&elf, name);
        assert!(
            words.contains(&ECALL),
            "the sweep guest does not link the runtime's `{name}` stub"
        );
        range
    });
    let program = Elf::load(&elf).unwrap();
    let mut executor = Executor::new(&program, vec![]).expect("Failed to run program");
    let (mut copy_calls, mut set_calls) = (0u64, 0u64);
    while let Some(logs) = executor.resume().expect("Failed to run program") {
        for log in logs.iter() {
            if stubs.iter().any(|r| r.contains(&log.current_pc)) {
                copy_calls += u64::from(log.src1_val == DMA_MEMCPY_SYSCALL_NUMBER);
                set_calls += u64::from(log.src1_val == DMA_MEMSET_SYSCALL_NUMBER);
            }
        }
    }
    let out = executor
        .finish()
        .expect("Failed to run program")
        .memory_values;
    if !out.starts_with(b"OK") {
        assert!(
            out.starts_with(b"FAIL") && out.len() == 15,
            "unexpected output {out:?}"
        );
        panic!(
            "mem_sweep failed: stage {} length {} source alignment {} destination alignment {} first wrong byte at destination + {}",
            out[4],
            u32::from_le_bytes(out[5..9].try_into().unwrap()),
            out[9],
            out[10],
            i32::from_le_bytes(out[11..15].try_into().unwrap()),
        );
    }
    let counts: Vec<u32> = out[2..]
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    // 1101 lengths x 64; 161 lengths x 256; 6 x 16 + 2 x 4 + 428 x 4 + 16; 301 x 8 x 3;
    // 201 x 8 x 19; 301 x 8 x 2 memset; 64 offset pairs x 31_322 memcmp calls
    // (lengths 0..=300, see `memcmp_positions` in the guest).
    assert_eq!(
        counts,
        [70_464, 41_216, 1_832, 7_224, 30_552, 4_816, 2_004_608]
    );
    assert!(
        function_in(&elf, "memcmp")
            .1
            .iter()
            .any(|&w| w & 0x707f == LD),
        "the sweep guest's `memcmp` has no doubleword load: it is not the runtime's"
    );
    assert!(
        copy_calls > 0 && set_calls > 0,
        "the sweep made {copy_calls} copy and {set_calls} memset ecalls: the copy \
         accelerator's stubs did not run"
    );
}

/// The guest every block proof is about links the very `memcpy`, `memmove`, `memset`
/// and `memcmp` that `test_mem_sweep` exercises: the same instruction words in both ELFs.
#[test]
fn test_ethrex_links_the_swept_memory_routines() {
    let ethrex = std::fs::read(ETHREX_ELF).unwrap();
    let sweep = std::fs::read(MEM_SWEEP_ELF).unwrap();
    for name in ["memcpy", "memmove", "memset"] {
        assert!(
            function_in(&ethrex, name).1.contains(&ECALL),
            "the ethrex guest does not link the runtime's `{name}` stub"
        );
        assert_eq!(
            body_of(&ethrex, name).1,
            body_of(&sweep, name).1,
            "`{name}` differs between the ethrex guest and the sweep guest"
        );
    }
    assert_eq!(
        body_of(&ethrex, "memcmp").1,
        body_of(&sweep, "memcmp").1,
        "`memcmp` differs between the ethrex guest and the sweep guest"
    );
}

#[test]
fn test_ef_io_demo_concatenates_writes() {
    // Demo guest reads its private input via EF `read_input`, then emits it
    // back as the public output via TWO `write_output` calls (split in halves).
    // The COPY chip's commit rows concatenate the two calls; the executor's
    // `commit_public_output` appends in the same order.
    let input: Vec<u8> = b"hello world!".to_vec();
    run_program_and_check_public_output(
        "./program_artifacts/rust/ef_io_demo.elf",
        input.clone(),
        input,
    );
}

#[test]
fn test_commit_sum() {
    run_program_and_check_public_output(
        "./program_artifacts/rust/commit_sum.elf",
        10u8.to_le_bytes().to_vec(),
        vec![3, 7],
    );
}

#[test]
fn test_serde() {
    #[derive(serde::Serialize)]
    struct MyData {
        val: i32,
        values: Vec<u8>,
    }
    let my_data = MyData {
        val: 42,
        values: vec![1, 2, 3, 4, 5],
    };
    let serialized = serde_json::to_vec(&my_data).unwrap();
    run_program_and_check_public_output("./program_artifacts/rust/serde.elf", serialized, vec![]);
}

#[test]
fn test_random() {
    run_program_and_check_public_output("./program_artifacts/rust/random.elf", vec![116], vec![]);
}

#[test]
fn test_memory() {
    let size = 100000u32;
    let output = vec![1; size as usize];
    run_program_and_check_public_output(
        "./program_artifacts/rust/memory.elf",
        output[(size - 1000) as usize..].to_vec(),
        size.to_be_bytes().to_vec(),
    );
}

#[test]
fn test_keccak() {
    use tiny_keccak::Hasher;
    let input_a = b"hello world";
    let input_b = b"!";
    let mut output = [0u8; 32];
    let mut hasher = tiny_keccak::Keccak::v256();
    hasher.update(input_a);
    hasher.update(input_b);
    hasher.finalize(&mut output);
    run_program_and_check_public_output(
        "./program_artifacts/rust/keccak.elf",
        output.to_vec(),
        vec![],
    );
}

#[test]
fn test_keccak_precompile() {
    use tiny_keccak::Hasher;

    fn keccak256(input: &[u8]) -> [u8; 32] {
        let mut output = [0u8; 32];
        let mut hasher = tiny_keccak::Keccak::v256();
        hasher.update(input);
        hasher.finalize(&mut output);
        output
    }

    // Known-answer vectors for the `keccak_permute`-ecall-backed sponge
    // (`lambda_vm_syscalls::keccak::keccak256`), computed with the trusted
    // `tiny_keccak` crate. Covers empty input, one rate block (136 bytes)
    // minus one byte, exactly one rate block, and a multi-block input —
    // the sponge's padding edge cases. Inputs must match
    // `executor/programs/rust/keccak_precompile/src/main.rs` exactly.
    const RATE_BYTES: usize = 136;
    let multi_block_input: Vec<u8> = (0..2 * RATE_BYTES + 17).map(|i| i as u8).collect();

    let expected: Vec<u8> = [
        keccak256(b""),
        keccak256(b"abc"),
        keccak256(&[0x5a; RATE_BYTES - 1]),
        keccak256(&[0x3c; RATE_BYTES]),
        keccak256(&multi_block_input),
    ]
    .into_iter()
    .flatten()
    .collect();

    run_program_and_check_public_output(
        "./program_artifacts/rust/keccak_precompile.elf",
        expected,
        vec![],
    );
}

#[test]
fn test_keccak_transcript_pattern() {
    use tiny_keccak::Hasher;

    fn keccak256(chunks: &[&[u8]]) -> [u8; 32] {
        let mut output = [0u8; 32];
        let mut hasher = tiny_keccak::Keccak::v256();
        for chunk in chunks {
            hasher.update(chunk);
        }
        hasher.finalize(&mut output);
        output
    }

    // Reference values for `executor/programs/rust/keccak_transcript_pattern`,
    // which drives `PlatformKeccak256` the same way `DefaultTranscript::sample`
    // does: several small, non-rate-aligned `update()`s per round, interleaved
    // with `finalize_reset()`, each round reseeded with the reversed prior
    // digest. Covers the cross-call sponge buffering that a one-shot hash of a
    // whole slice can't reach.
    let digest1 = keccak256(&[&[0xaa; 5], &[0xbb; 40], &[0xcc; 17], &[0xdd; 100]]);
    let mut reversed1 = digest1;
    reversed1.reverse();
    let digest2 = keccak256(&[&reversed1, &[0xee; 3], &[0xff; 130]]);
    let mut reversed2 = digest2;
    reversed2.reverse();
    let digest3 = keccak256(&[&reversed2]);

    let expected: Vec<u8> = [digest1, digest2, digest3].into_iter().flatten().collect();

    run_program_and_check_public_output(
        "./program_artifacts/rust/keccak_transcript_pattern.elf",
        expected,
        vec![],
    );
}

#[test]
fn test_stdin_read_panics() {
    let result = run_program_without_expect("./program_artifacts/rust/stdin_read.elf", vec![]);
    assert!(result.is_err());
    if let Err(executor::vm::execution::ExecutorError::ExecutionError(
        executor::vm::instruction::execution::ExecutionError::Panic(msg),
    )) = result
    {
        assert!(
            msg.contains("sys_read is not supported"),
            "Expected sys_read panic, got: {}",
            msg
        );
    } else {
        panic!("Expected panic error for stdin_read");
    }
}

#[test]
fn test_args_panics() {
    let result = run_program_without_expect("./program_artifacts/rust/args_test.elf", vec![]);
    assert!(result.is_err());
    if let Err(executor::vm::execution::ExecutorError::ExecutionError(
        executor::vm::instruction::execution::ExecutionError::Panic(msg),
    )) = result
    {
        assert!(
            msg.contains("sys_argc is not supported"),
            "Expected sys_argc panic, got: {}",
            msg
        );
    } else {
        panic!("Expected panic error for args_test");
    }
}

#[ignore = "Ignored until the vm is fast enough to run this test"]
#[test]
fn test_ckzg() {
    run_program_and_check_public_output("./program_artifacts/rust/ckzg.elf", vec![1, 1], vec![]);
}

// ── ecrecover through the ethrex guest's crypto provider ──────────────────────────

/// The `ecrecover_cases` guest: `LambdaVmEcsmCrypto::secp256k1_ecrecover` on each case
/// of its private input (`executor/programs/rust/ecrecover_cases`).
const ECRECOVER_CASES_ELF: &str = "./program_artifacts/rust/ecrecover_cases.elf";

/// One input case of the `ecrecover_cases` guest.
struct RecoverCase {
    name: &'static str,
    /// The operands' offset from an 8-aligned address.
    shift: u8,
    recid: u8,
    /// `r ‖ s`, big-endian.
    sig: [u8; 64],
    /// The message hash, big-endian.
    msg: [u8; 32],
}

impl RecoverCase {
    /// The case's bytes in the guest's input: `shift ‖ recid ‖ r ‖ s ‖ z`.
    fn input(&self) -> Vec<u8> {
        let mut bytes = vec![self.shift, self.recid];
        bytes.extend_from_slice(&self.sig);
        bytes.extend_from_slice(&self.msg);
        bytes
    }

    /// Whether the honest executor's ECREC call computes this case's key (the
    /// executor's own reference, `ecsm::ecrecover`), rather than bailing.
    fn ecrec_computes(&self) -> bool {
        ecsm::ecrecover(&self.sig, &self.msg, self.recid & 1).is_some()
    }

    /// What the honest executor's ECREC call answers on this case.
    fn ecrec_answer(&self) -> ecsm::EcrecAnswer {
        ecsm::ecrec_answer(&self.sig, &self.msg, self.recid & 1)
    }

    /// `r` and `s` are in `[1, N)`: the guest makes the ECREC call (it refuses the
    /// others as invalid first, as the software path does).
    fn in_range(&self) -> bool {
        self.ecrec_answer() != ecsm::EcrecAnswer::Bail
    }
}

/// Keccak-256 of `bytes`.
fn keccak256(bytes: &[u8]) -> [u8; 32] {
    use tiny_keccak::{Hasher, Keccak};
    let mut keccak = Keccak::v256();
    keccak.update(bytes);
    let mut out = [0u8; 32];
    keccak.finalize(&mut out);
    out
}

/// ethrex's own recovery, its `Crypto` trait's default without libsecp256k1:
/// `pk = r⁻¹·(s·R − z·G)` on k256, the software path that decides every signature
/// the precompile cannot recover. The guest's tag (0 recovered, 1 invalid signature,
/// 2 recovery failed) and the address hash (zeros on an error).
fn software_recovery(sig: &[u8; 64], recid: u8, msg: &[u8; 32]) -> (u8, [u8; 32]) {
    use k256::elliptic_curve::PrimeField;
    use k256::elliptic_curve::ops::{LinearCombination, Reduce};
    use k256::elliptic_curve::point::DecompressPoint;
    use k256::elliptic_curve::sec1::ToEncodedPoint;
    use k256::{AffinePoint, FieldBytes, ProjectivePoint, Scalar, U256};

    let r_bytes = FieldBytes::clone_from_slice(&sig[..32]);
    let s_bytes = FieldBytes::clone_from_slice(&sig[32..]);
    let r = Option::<Scalar>::from(Scalar::from_repr(r_bytes));
    let s = Option::<Scalar>::from(Scalar::from_repr(s_bytes));
    let (Some(r), Some(s)) = (r, s) else {
        return (1, [0; 32]);
    };
    if bool::from(r.is_zero()) || bool::from(s.is_zero()) {
        return (1, [0; 32]);
    }
    let Some(r_point) =
        Option::<AffinePoint>::from(AffinePoint::decompress(&r_bytes, (recid & 1).into()))
    else {
        return (2, [0; 32]);
    };
    let z = <Scalar as Reduce<U256>>::reduce_bytes(&FieldBytes::clone_from_slice(msg));
    let r_inv = Option::<Scalar>::from(r.invert()).expect("r is nonzero");
    let pk = ProjectivePoint::lincomb(
        &ProjectivePoint::GENERATOR,
        &-(r_inv * z),
        &ProjectivePoint::from(r_point),
        &(r_inv * s),
    );
    if pk == ProjectivePoint::IDENTITY {
        return (2, [0; 32]);
    }
    (
        0,
        keccak256(&pk.to_affine().to_encoded_point(false).as_bytes()[1..]),
    )
}

/// `x` as 32 bytes big-endian.
fn be32(x: &k256::FieldBytes) -> [u8; 32] {
    let mut out = [0u8; 32];
    out.copy_from_slice(x);
    out
}

/// A 32-byte value from 64 hex digits.
fn hex32(s: &str) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap();
    }
    out
}

/// A fixed valid signature (the first of the ECREC table tests' vectors,
/// `prover/src/tests/ecrec_tests.rs`): `r`, `s`, the hash, and its key's x and y.
const VALID: [&str; 5] = [
    "3284bae4a1b693dfbe8ac67400e4891f3b53681c5159a315561051f3d2c57139",
    "97d4b2f2f728a54ed562a12237f6b11d32d626e7fcc24c3470b0729e095bd057",
    "c0ffee0011223344556677889900aabbccddeeff00112233445566778899aabb",
    "8733750fdf82edb525a2c9f9d201ad1b26e163b8093f3c8f6eb83377d157edb2",
    "ce023840e38085bfcf2b27bd66be6a877f0ec281b073ca0f9ab31cfc0733b62a",
];

/// The cases every ecrecover answer of the provider is checked on: a valid signature
/// (which the ECREC call recovers), one input for each way the ECREC call bails,
/// whose answer only the software path gives (`r` not a curve point's x, `r` or `s`
/// at zero or at the curve order, `u1·G = −u2·R`: the key at infinity), and the
/// keys it computes without a chord: `z ≡ 0 (mod N)` twice (zero and N) and
/// `u1·G = u2·R`. The valid signature and the bad `r` also with operands that are
/// not 8-aligned (copied to an aligned place before the call), a second valid
/// signature, made here, and a transfer's signature by a key chosen from the
/// transaction's hash so that `u1·G = u2·R` (any sender can make one).
///
/// The first nine are, byte for byte, the cases the word-memory block test proves
/// (`prover/src/tests/word_memory_block_tests.rs`, `ethrex_ecrecover_input`).
fn recover_cases() -> Vec<RecoverCase> {
    use k256::elliptic_curve::ops::Reduce;
    use k256::elliptic_curve::sec1::ToEncodedPoint;
    use k256::{FieldElement, ProjectivePoint, Scalar, U256};

    const N: [u8; 32] = [
        0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
        0xFE, 0xBA, 0xAE, 0xDC, 0xE6, 0xAF, 0x48, 0xA0, 0x3B, 0xBF, 0xD2, 0x5E, 0x8C, 0xD0, 0x36,
        0x41, 0x41,
    ];
    let scalar_be = |k: &Scalar| be32(&k.to_bytes());
    // R = kk·G: its x as r (below N for these nonces) and its y's parity.
    let nonce = |kk: Scalar| {
        let point = (ProjectivePoint::GENERATOR * kk).to_affine();
        let encoded = point.to_encoded_point(false);
        let r = be32(encoded.x().unwrap());
        let parity = encoded.y().unwrap()[31] & 1;
        let reduced = <Scalar as Reduce<U256>>::reduce_bytes(encoded.x().unwrap());
        assert_eq!(scalar_be(&reduced), r, "R.x is below N");
        (r, reduced, parity)
    };
    let sig_of = |r: [u8; 32], s: [u8; 32]| {
        let mut sig = [0u8; 64];
        sig[..32].copy_from_slice(&r);
        sig[32..].copy_from_slice(&s);
        sig
    };

    let (r1, s1, z1) = (hex32(VALID[0]), hex32(VALID[1]), hex32(VALID[2]));
    let valid = sig_of(r1, s1);

    // The smallest x with no curve point: x³ + 7 a non-residue (5).
    let bad_x = (1u64..)
        .find(|&x| {
            let fx = FieldElement::from_u64(x);
            bool::from(
                (fx.square() * fx + FieldElement::from_u64(7))
                    .sqrt()
                    .is_none(),
            )
        })
        .unwrap();
    assert_eq!(bad_x, 5);
    let small = |low: u8| {
        let mut value = [0u8; 32];
        value[31] = low;
        value
    };

    // x(u1·G) = x(u2·R) for R = kk2·G: u1/u2 = −z/s, so z = ∓kk2·s gives u1·G = ±u2·R.
    let kk2 = Scalar::from(0x0bad_f00d_1337_cafe_u64);
    let (r2, _, parity2) = nonce(kk2);
    let s2 = Scalar::from(0x1234_5678_9abc_def1_u64);
    let same_point = scalar_be(&-(kk2 * s2));
    let opposite_points = scalar_be(&(kk2 * s2));

    // A second valid signature, by d over msg: s = kk⁻¹·(z + r·d).
    let d = Scalar::from(0x00c0_ffee_dead_beef_u64);
    let kk = Scalar::from(0x0123_4567_89ab_cdef_u64);
    let mut msg = [0u8; 32];
    for (i, b) in msg.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(37).wrapping_add(11);
    }
    let (r, r_scalar, parity) = nonce(kk);
    let z = <Scalar as Reduce<U256>>::reduce_bytes(&msg.into());
    let s = kk.invert().unwrap() * (z + r_scalar * d);

    // A transfer signed by a key chosen from its hash: z = keccak(the payload), R =
    // kk3·G, d = −2·z/r, so s = −z/kk3 and u2·R = u1·G (the key is their double).
    // Low s, as a transaction's signature must be.
    let transfer_hash = keccak256(&TRANSFER_PAYLOAD);
    let kk3 = Scalar::from(0x5eed_0bad_c0de_0001_u64);
    let (r3, r3_scalar, mut parity3) = nonce(kk3);
    let z3 = <Scalar as Reduce<U256>>::reduce_bytes(&transfer_hash.into());
    let d3 = -(z3 + z3) * r3_scalar.invert().unwrap();
    let mut s3 = kk3.invert().unwrap() * (z3 + r3_scalar * d3);
    if bool::from(k256::elliptic_curve::scalar::IsHigh::is_high(&s3)) {
        s3 = -s3;
        parity3 ^= 1;
    }

    let case = |name, shift, recid, sig, msg| RecoverCase {
        name,
        shift,
        recid,
        sig,
        msg,
    };
    vec![
        case("valid signature", 0, 0, valid, z1),
        case(
            "r not a curve x",
            0,
            0,
            sig_of(small(5), small(1)),
            small(0x42),
        ),
        case("r = 0", 0, 0, sig_of([0; 32], small(1)), z1),
        case("r = N", 0, 0, sig_of(N, small(1)), z1),
        case("s = 0", 0, 0, sig_of(r1, [0; 32]), z1),
        case("s = N", 0, 0, sig_of(r1, N), z1),
        case("z = 0", 0, 0, valid, [0; 32]),
        case("valid signature, operands off by 3", 3, 0, valid, z1),
        case(
            "r not a curve x, operands off by 3",
            3,
            0,
            sig_of(small(5), small(1)),
            small(0x42),
        ),
        case("z = N", 0, 0, valid, N),
        case(
            "u1·G = u2·R",
            0,
            parity2,
            sig_of(r2, scalar_be(&s2)),
            same_point,
        ),
        case(
            "u1·G = −u2·R",
            0,
            parity2,
            sig_of(r2, scalar_be(&s2)),
            opposite_points,
        ),
        case(
            "a second valid signature",
            0,
            parity,
            sig_of(r, scalar_be(&s)),
            msg,
        ),
        case(
            "a transfer signed by d = −2z/r",
            0,
            parity3,
            sig_of(r3, scalar_be(&s3)),
            transfer_hash,
        ),
    ]
}

/// The signing payload of a plain transfer, encoded by hand (the provider's
/// tests hold the same bytes, `crypto/ethrex-crypto/src/tests/ecrecover_tests.rs`):
/// the EIP-1559 type byte 0x02, then the RLP list [chain id 1, nonce 0, tip 1
/// gwei, fee cap 30 gwei, gas 21,000, to 0x11…11, value 1 ether, no data, no
/// access list]. The sender is not part of it.
const TRANSFER_PAYLOAD: [u8; 50] = [
    0x02, 0xf0, 0x01, 0x80, 0x84, 0x3b, 0x9a, 0xca, 0x00, 0x85, 0x06, 0xfc, 0x23, 0xac, 0x00, 0x82,
    0x52, 0x08, 0x94, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11,
    0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x88, 0x0d, 0xe0, 0xb6, 0xb3, 0xa7, 0x64, 0x00, 0x00,
    0x80, 0xc0,
];

/// The syscall numbers of the run's ecalls, in order.
fn ecall_numbers(result: &ExecutionResult) -> Vec<u64> {
    result
        .logs
        .iter()
        .filter(|log| {
            matches!(
                result.instructions.get(&log.current_pc),
                Some(Instruction::EcallEbreak)
            )
        })
        .map(|log| log.src1_val)
        .collect()
}

/// One case through the guest: its committed tag and hash, checked against the
/// software recovery, then the run's ecalls, its cycles and its public output.
fn recover_one(case: &RecoverCase) -> (Vec<u64>, usize, Vec<u8>) {
    let elf_data = std::fs::read(ECRECOVER_CASES_ELF).unwrap();
    let program = Elf::load(&elf_data).unwrap();
    let result = Executor::new(&program, case.input())
        .unwrap()
        .run()
        .unwrap();
    let (tag, hash) = software_recovery(&case.sig, case.recid, &case.msg);
    let mut want = vec![tag];
    want.extend_from_slice(&hash);
    assert_eq!(
        result.return_values.memory_values, want,
        "{}: the guest's answer is the software recovery's",
        case.name
    );
    (
        ecall_numbers(&result),
        result.logs.len(),
        result.return_values.memory_values,
    )
}

/// ★ Every case recovers exactly what the software path decides (the key's address
/// hash, `InvalidSignature` or `RecoveryFailed`) with no HINT or ECSM call, which the
/// word memory format does not prove, and under 1,000 cycles: `r` or `s` out of
/// range is refused before any call, and every other case is one ECREC call that
/// answers it, a key or a proven "no key", whatever its operands' alignment
/// (unaligned operands are copied to an aligned place first). Prints each case's
/// cycles and calls (`ECRECOVER CASE` lines).
#[test]
fn test_ecrecover_cases() {
    use executor::vm::instruction::execution::{
        ECREC_SYSCALL_NUMBER, ECSM_SYSCALL_NUMBER, HINT_SYSCALL_NUMBER,
    };
    let cases = recover_cases();
    let mut key = hex32(VALID[3]).to_vec();
    key.extend_from_slice(&hex32(VALID[4]));
    assert_eq!(
        software_recovery(&cases[0].sig, cases[0].recid, &cases[0].msg),
        (0, keccak256(&key)),
        "the software recovery finds the valid signature's key"
    );
    for case in &cases {
        let (ecalls, cycles, _) = recover_one(case);
        let count = |number| ecalls.iter().filter(|&&n| n == number).count();
        let (ecrec, hint, ecsm) = (
            count(ECREC_SYSCALL_NUMBER),
            count(HINT_SYSCALL_NUMBER),
            count(ECSM_SYSCALL_NUMBER),
        );
        println!(
            "ECRECOVER CASE {}: {cycles} cycles, {ecrec} ECREC, {hint} HINT, {ecsm} ECSM, ECREC {}",
            case.name,
            match case.ecrec_answer() {
                ecsm::EcrecAnswer::Key(..) => "computes",
                ecsm::EcrecAnswer::NoKey => "answers no key",
                ecsm::EcrecAnswer::Bail => "not called",
            }
        );
        assert_eq!(
            (ecrec, hint, ecsm),
            (usize::from(case.in_range()), 0, 0),
            "{}: one ECREC call when r and s are in range, none otherwise, no HINT or ECSM \
             call: {ecalls:x?}",
            case.name
        );
        assert!(
            cycles < 1_000,
            "{}: every case is the ECREC call's or the range check's: {cycles} cycles",
            case.name
        );
    }
    let computes: Vec<&str> = cases
        .iter()
        .filter(|c| c.ecrec_computes())
        .map(|c| c.name)
        .collect();
    // A hash of zero or N and equal chain points joined the computed cases when
    // the chip learned to finish without a chord.
    assert_eq!(
        computes,
        [
            "valid signature",
            "z = 0",
            "valid signature, operands off by 3",
            "z = N",
            "u1·G = u2·R",
            "a second valid signature",
            "a transfer signed by d = −2z/r",
        ],
        "the ECREC call computes every key"
    );
    // No key, proven by the call (status 2): an r that is no curve x and the key
    // at infinity. Out of range, the guest refuses first and makes no call.
    let no_key: Vec<&str> = cases
        .iter()
        .filter(|c| c.ecrec_answer() == ecsm::EcrecAnswer::NoKey)
        .map(|c| c.name)
        .collect();
    assert_eq!(
        no_key,
        [
            "r not a curve x",
            "r not a curve x, operands off by 3",
            "u1·G = −u2·R"
        ]
    );
    let not_called: Vec<&str> = cases
        .iter()
        .filter(|c| !c.in_range())
        .map(|c| c.name)
        .collect();
    assert_eq!(not_called, ["r = 0", "r = N", "s = 0", "s = N"]);
}

/// go-ethereum's ECRECOVER precompile vectors that reach the recovery (`v` is 27 or
/// 28): name, input `hash ‖ v ‖ r ‖ s` (32 bytes each), and the expected output (the
/// address left-padded to 32 bytes, or empty). Copied verbatim from
/// `core/vm/testdata/precompiles/ecRecover.json` in github.com/ethereum/go-ethereum,
/// as last changed by commit a3cd8a040a4ffe04a7b455f11a6c049a9b29b1c5 (file sha256
/// 58c02c28fbe2739e13d77444fa6cd44b1109b3eed6a92926681bcbf032576e7d); the first
/// input's 32 trailing bytes, which the precompile ignores, are dropped. The file's
/// three other vectors set high bits of `v`, which the precompile refuses before
/// any recovery (`crypto/ethrex-crypto`'s host tests run all five).
const GETH_ECRECOVER_VECTORS: [(&str, &str, &str); 2] = [
    (
        "CallEcrecoverUnrecoverableKey",
        "a8b53bdf3306a35a7103ab5504a0c9b492295564b6202b1942a84ef300107281000000000000000000000000000000000000000000000000000000000000001b30783565316530336635336365313862373732636362303039336666373166336635336635633735623734646362333161383561613862383839326234653862",
        "",
    ),
    (
        "ValidKey",
        "18c547e4f7b0f325ad1e56f57e26c745b09a3e503d86e00e5255ff7f715d3d1c000000000000000000000000000000000000000000000000000000000000001c73b1693892219d736caba55bdb67216e485557ea6b6af75f37096c9aa6a5a75feeb940b1d03b21e36b0e47e79769f095fe2ab855bd91e3a38756b7d75a9c4549",
        "000000000000000000000000a94f5374fce5edbc8e2a8697c15331677e6ebf0b",
    ),
];

/// ★ go-ethereum's ECRECOVER vectors through the guest's provider, at aligned and
/// unaligned operands: the valid key's address, and no key where go-ethereum
/// recovers none, each from one ECREC call and no HINT or ECSM call.
#[test]
fn test_ecrecover_geth_vectors() {
    use executor::vm::instruction::execution::{
        ECREC_SYSCALL_NUMBER, ECSM_SYSCALL_NUMBER, HINT_SYSCALL_NUMBER,
    };
    let unhex = |s: &str| -> Vec<u8> {
        (0..s.len() / 2)
            .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
            .collect()
    };
    for (name, input, expected) in GETH_ECRECOVER_VECTORS {
        let input = unhex(input);
        let expected = unhex(expected);
        assert_eq!(input.len(), 128, "{name}");
        assert!(
            input[32..63] == [0u8; 31] && matches!(input[63], 27 | 28),
            "{name}: v is 27 or 28"
        );
        for shift in [0u8, 5] {
            let case = RecoverCase {
                name,
                shift,
                recid: input[63] - 27,
                sig: input[64..128].try_into().unwrap(),
                msg: input[..32].try_into().unwrap(),
            };
            let (ecalls, cycles, output) = recover_one(&case);
            let answer = if output[0] == 0 {
                let mut padded = vec![0u8; 12];
                padded.extend_from_slice(&output[13..33]);
                padded
            } else {
                Vec::new()
            };
            assert_eq!(answer, expected, "{name} at shift {shift}");
            let count = |number| ecalls.iter().filter(|&&n| n == number).count();
            assert_eq!(
                [
                    ECREC_SYSCALL_NUMBER,
                    HINT_SYSCALL_NUMBER,
                    ECSM_SYSCALL_NUMBER
                ]
                .map(count),
                [1, 0, 0],
                "{name} at shift {shift}"
            );
            println!("GETH ECRECOVER {name} at shift {shift}: {cycles} cycles, answer {answer:x?}");
        }
    }
}
