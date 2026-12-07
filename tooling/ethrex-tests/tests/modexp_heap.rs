//! MODEXP before Osaka, in the guest, when its operand padding does not fit in
//! what is left of the heap: the guest must stop, never report the call as
//! failed.
//!
//! The guest heap is a fixed range that is never freed, and a block can fill
//! it itself (every CALL copies its arguments into a fresh buffer). Before
//! Osaka a MODEXP operand has no length cap, and the gas a block can pay
//! covers megabytes: a 1 MiB exponent with one-byte base and modulus costs
//! 2,796,200 gas (EIP-2565). Every other client computes such a call. If the
//! guest turned the failed padding allocation into an out-of-gas halt, the
//! call would fail there alone and the block would go on down a branch no
//! other client takes, with a valid proof. The precompile therefore pads with
//! an infallible allocation, and a heap that cannot provide it stops the guest
//! (the allocation-error hook reaches `unimp`, which traps; see
//! `syscalls/src/allocator.rs`), so nothing is committed and nothing can be proved.
//!
//! The `modexp_heap_cases` guest calls ethrex's precompile entry under Prague
//! with the block guest's crypto provider, after leaving only `FREE` bytes of
//! its heap. Its calldata declares a one-byte base (2), an exponent whose first
//! byte (1) is the last byte present, and a one-byte modulus, so the exponent
//! is zero-padded to its declared length.

use executor::elf::Elf;
use executor::vm::execution::Executor;

const CASES_ELF: &str = "../../executor/program_artifacts/rust/modexp_heap_cases.elf";
/// A block's worth of gas: the call is affordable in either case.
const GAS: u64 = 30_000_000;
/// Heap bytes left before the call: room for the call's small allocations,
/// less than the padded exponent of the case that must stop.
const FREE: u64 = 64 * 1024;
/// Far more than the control's whole run (see `the_same_call_with_a_padding_that_fits_succeeds`).
const CYCLE_BUDGET: u64 = 1 << 25;

/// MODEXP calldata: lengths 1, `exponent_len`, 1, then the base byte 2 and the
/// exponent's first byte 1. The rest of the exponent and the modulus are
/// missing and read as zeros.
fn calldata(exponent_len: u64) -> Vec<u8> {
    let mut calldata = Vec::new();
    for len in [1, exponent_len, 1] {
        calldata.extend_from_slice(&[0u8; 24]);
        calldata.extend_from_slice(&len.to_be_bytes());
    }
    calldata.extend_from_slice(&[2, 1]);
    calldata
}

/// How the guest run ended within `CYCLE_BUDGET`.
#[derive(Debug)]
enum Run {
    /// It halted, having committed these bytes.
    Committed(Vec<u8>),
    /// It was still running when the budget ran out.
    Running { pc: u64 },
    /// The executor refused a step.
    Refused(String),
}

fn run(exponent_len: u64) -> (Run, u64) {
    let elf = std::fs::read(CASES_ELF).expect("modexp_heap_cases.elf (make compile-programs-rust)");
    let program = Elf::load(&elf).unwrap();
    let mut input = GAS.to_le_bytes().to_vec();
    input.extend_from_slice(&FREE.to_le_bytes());
    input.extend_from_slice(&calldata(exponent_len));
    let mut executor = Executor::new(&program, input).unwrap();
    let mut cycles = 0u64;
    loop {
        match executor.resume_budgeted(cycles, Some(CYCLE_BUDGET)) {
            Ok(Some(logs)) => {
                cycles += logs.len() as u64;
                if cycles >= CYCLE_BUDGET {
                    return (Run::Running { pc: executor.pc() }, cycles);
                }
            }
            Ok(None) => {
                let output = executor.finish().unwrap().memory_values;
                return (Run::Committed(output), cycles);
            }
            Err(error) => return (Run::Refused(error.to_string()), cycles),
        }
    }
}

/// The control: the same call with a 1 KiB exponent, whose padding fits in
/// `FREE`, succeeds on the filled heap with the EIP-2565 price (8,184
/// iterations / 3 = 2,728 gas) and a zero output (the modulus reads as 0).
/// Without it, the case below could pass because the guest never reached the
/// call at all.
#[test]
fn the_same_call_with_a_padding_that_fits_succeeds() {
    let (run, cycles) = run(1024);
    println!("MODEXP HEAP control: {cycles} cycles");
    let Run::Committed(output) = run else {
        panic!("the control must finish and commit its record, got {run:?}");
    };
    let mut want = vec![0u8];
    want.extend_from_slice(&2728u64.to_le_bytes());
    want.extend_from_slice(&1u32.to_le_bytes());
    want.push(0);
    assert_eq!(output, want, "status 0, 2,728 gas, output [0]");
    assert!(
        cycles < CYCLE_BUDGET / 8,
        "the control used {cycles} cycles"
    );
}

/// A 1 MiB exponent (2,796,200 gas, paid) whose padding does not fit in the
/// heap that is left: the guest must not commit a record, failed call or
/// otherwise. Before the fix it committed status 1 (out-of-gas halt).
#[test]
fn a_padding_the_heap_cannot_hold_stops_the_guest() {
    let (run, cycles) = run(1 << 20);
    println!("MODEXP HEAP full heap: {run:?} after {cycles} cycles");
    match run {
        Run::Running { pc } => println!("MODEXP HEAP full heap: still running at pc {pc:#x}"),
        Run::Refused(error) => println!("MODEXP HEAP full heap: the executor refused: {error}"),
        Run::Committed(output) => {
            assert!(
                output.is_empty(),
                "the guest committed {output:02x?}: a call the heap could not hold was \
                 reported instead of stopping the guest"
            );
        }
    }
}
