//! Cycles, accelerator work and public output of one guest run: `Cycles: N`, `Keccak
//! permutations: N`, `Keccak256 calls: N`, `Dma rows: N`, `Dma calls: N`, `Bswap64 calls: N`,
//! `Exit: code`, `Output: hex`, then `Bswap64 pc 0x..: N` for each call site, most calls first.
//!
//! ```text
//! cargo run --release -p executor --example gp2_cycles -- <guest.elf> <input>
//! ```
use executor::elf::Elf;
use executor::vm::execution::Executor;
use executor::vm::instruction::decoding::Instruction;
use executor::vm::instruction::execution::{Accelerator, SyscallNumbers};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let elf = std::fs::read(&args[1]).unwrap();
    let input = std::fs::read(&args[2]).unwrap();
    let program = Elf::load(&elf).unwrap();
    let mut executor = Executor::new(&program, input).unwrap();
    let instructions = executor.instructions.clone();
    let (mut cycles, mut perms, mut hashes, mut rows, mut copies) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let mut swaps = std::collections::HashMap::<u64, u64>::new();
    while let Some(logs) = executor.resume().unwrap() {
        cycles += logs.len() as u64;
        for log in logs {
            if log.src1_val == SyscallNumbers::Bswap64.raw()
                && matches!(
                    instructions.get(log.current_pc),
                    Some(Instruction::EcallEbreak)
                )
            {
                *swaps.entry(log.current_pc).or_default() += 1;
                continue;
            }
            // A cheap superset first (`src1_val` is the syscall number on an ECALL), then the
            // instruction itself.
            let Some(accelerator) = SyscallNumbers::try_from(log.src1_val)
                .ok()
                .and_then(|s| s.accelerator())
            else {
                continue;
            };
            if !matches!(
                instructions.get(log.current_pc),
                Some(Instruction::EcallEbreak)
            ) {
                continue;
            }
            match accelerator {
                Accelerator::Keccak256 => {
                    hashes += 1;
                    perms += log.src2_val;
                }
                Accelerator::Dma => {
                    copies += 1;
                    rows += log.src2_val;
                }
                _ => {}
            }
        }
    }
    let values = executor.finish().unwrap();
    let hex: String = values
        .memory_values
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    println!("Cycles: {cycles}");
    println!("Keccak permutations: {perms}");
    println!("Keccak256 calls: {hashes}");
    println!("Dma rows: {rows}");
    println!("Dma calls: {copies}");
    println!("Bswap64 calls: {}", swaps.values().sum::<u64>());
    println!("Exit: {}", values.register_values.0);
    println!("Output: {hex}");
    let mut sites: Vec<_> = swaps.into_iter().collect();
    sites.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    for (pc, n) in sites {
        println!("Bswap64 pc {pc:#x}: {n}");
    }
}
