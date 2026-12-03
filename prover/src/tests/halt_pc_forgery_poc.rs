//! ELF and execution fixtures shared by the block register-chain tests.

use executor::elf::Elf;
use executor::vm::execution::Executor;
use executor::vm::logs::Log;
use stark::proof::options::ProofOptions;

pub(crate) const GUEST: &str = "poc_halt_continue";

/// `li a7, 93; ecall` — the first occurrence is the `exit(1)` call.
const EXIT_SEQ: [u8; 8] = [0x93, 0x08, 0xd0, 0x05, 0x73, 0x00, 0x00, 0x00];
/// `addi x0, x0, 0`.
const NOP: [u8; 4] = [0x13, 0x00, 0x00, 0x00];

/// Rows the forged trace has: a power of two, so the CPU table gets no padding
/// rows and the last real row's `next_pc` goes straight to the REGISTER table.
pub(crate) const FORGED_ROWS: usize = 16;

pub(crate) fn opts() -> ProofOptions {
    crate::GoldilocksCubicProofOptions::with_blowup(2).expect("blowup=2 is valid")
}

/// The guest with its first `ecall` replaced by a nop, so the executor runs the
/// post-exit rows and produces their logs.
pub(crate) fn patched_elf(honest: &[u8]) -> Vec<u8> {
    let at = honest
        .windows(EXIT_SEQ.len())
        .position(|w| w == EXIT_SEQ)
        .expect("exit sequence not found");
    let mut patched = honest.to_vec();
    patched[at + 4..at + 8].copy_from_slice(&NOP);
    patched
}

pub(crate) fn run_logs(elf_bytes: &[u8]) -> Vec<Log> {
    let elf = Elf::load(elf_bytes).expect("ELF load");
    Executor::new(&elf, vec![])
        .expect("executor")
        .run()
        .expect("run")
        .logs
}

/// The honest logs up to and including `exit(1)`, followed by the post-exit rows
/// taken from the patched run, cut at `rows` (before the second exit sequence).
pub(crate) fn forged_logs(honest: &[u8], rows: usize) -> Vec<Log> {
    let honest_logs = run_logs(honest);
    let exit_row = honest_logs.len() - 1;
    assert_eq!(
        honest_logs[exit_row].src1_val, 93,
        "honest run ends on exit"
    );

    let patched_logs = run_logs(&patched_elf(honest));
    let mut logs = honest_logs;
    logs.extend_from_slice(&patched_logs[exit_row + 1..rows]);
    assert_eq!(logs.len(), rows);
    assert!(
        logs[exit_row + 1..].iter().all(|log| log.src1_val != 93),
        "no post-exit row is the second exit"
    );
    assert_eq!(
        logs[exit_row + 1].current_pc,
        logs[exit_row].current_pc + 4,
        "first post-exit row runs the instruction after the ecall"
    );
    logs
}
