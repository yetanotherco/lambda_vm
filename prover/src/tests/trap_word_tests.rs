//! ★ A trap word (LLVM's `unimp`, what Rust's abort compiles to; any CSR
//! access; a SYSTEM word with funct3 = 0 other than ECALL) stops the executor,
//! and DECODE gives it no row, as it gives none to a pc outside the
//! executable segments: a CPU row at its pc has no DECODE row to look up, so
//! no proof steps through it. The executor's side is
//! `executor::tests::fast_engine_tests`' (every engine).
//!
//! The forged run here is what a prover would need to step through one: the
//! program holding the trap word, the logs of the same program with a `nop`
//! there (the old executor ran the trap as that no-op), and a DECODE that
//! keeps the trap word as the `addi x0, x0, 0` row (the row the trap word had
//! before it was left out, [`decode::TRAPS_AS_NOPS`]). A verifier that derives
//! DECODE that way accepts the run; the verifier derives DECODE from the
//! program, without the row, and refuses it.

use executor::elf::Elf;
use executor::vm::execution::Executor;
use executor::vm::instruction::decoding::Instruction;

use crate::tables::MaxRowsConfig;
use crate::tables::decode::{self, DecodeTable, TRAP_AS_NOP, TRAPS_AS_NOPS};
use crate::test_utils::asm_elf_bytes;
use crate::tests::halt_pc_forgery_poc::{GUEST, patched_elf, run_logs};
use crate::tests::regs_inrow_tests::{forgery_fixture, in_row, prove_built, verifies};

/// LLVM's `unimp`: `csrrw x0, cycle, x0`.
const UNIMP: u32 = 0xC000_1073;
/// `addi x0, x0, 0`.
const NOP: u32 = 0x0000_0013;

/// The PoC guest patched to exit 0 (`halt_pc_forgery_poc::patched_elf`),
/// whose `nth` `nop` (from 0) the run steps through once; the same guest with
/// that `nop` replaced by `unimp`; and its pc.
///
/// Each test takes its own `nth`, so the two trap programs' texts differ: the
/// hook ([`TRAPS_AS_NOPS`], process-wide) one test holds never matches the
/// other's program when the tests run on threads of one process.
fn with_and_without_the_trap(nth: usize) -> (Vec<u8>, Vec<u8>, u64) {
    let nop = patched_elf(&asm_elf_bytes(GUEST));
    let program = Elf::load(&nop).expect("the ELF loads");
    let text = program
        .data
        .iter()
        .find(|s| s.is_executable)
        .expect("a text segment");
    let k = text
        .values
        .iter()
        .enumerate()
        .filter(|&(_, &w)| w == NOP)
        .nth(nth)
        .map(|(k, _)| k)
        .expect("the nop in the text");
    let pc = text.base_addr + 4 * k as u64;
    // The text's bytes lie in the file as they are loaded.
    let bytes: Vec<u8> = text.values.iter().flat_map(|w| w.to_le_bytes()).collect();
    let at = nop
        .windows(bytes.len())
        .position(|w| w == bytes)
        .expect("the text in the file")
        + 4 * k;
    let mut trap = nop.clone();
    trap[at..at + 4].copy_from_slice(&UNIMP.to_le_bytes());
    (nop, trap, pc)
}

/// [`TRAPS_AS_NOPS`] holding one program's text while it lives.
struct TrapsAsNops(Vec<u32>);

impl TrapsAsNops {
    fn on(elf: &[u8]) -> Self {
        let program = Elf::load(elf).expect("the ELF loads");
        let text = program
            .data
            .iter()
            .find(|s| s.is_executable)
            .expect("a text segment")
            .values
            .clone();
        TRAPS_AS_NOPS.lock().expect("the hook").push(text.clone());
        Self(text)
    }
}

impl Drop for TrapsAsNops {
    fn drop(&mut self) {
        let mut segments = TRAPS_AS_NOPS
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // Remove this guard's entry only: another test may hold the same text.
        if let Some(at) = segments.iter().position(|s| s == &self.0) {
            segments.remove(at);
        }
    }
}

/// The program with the trap word: the executor stops at it; its DECODE has
/// no row at the trap's pc where the `nop` program's has one; and the hook
/// gives it exactly the `nop` program's rows (the forged DECODE below is the
/// old one, nothing else).
#[test]
fn a_trap_word_stops_the_run_and_has_no_decode_row() {
    let (nop, trap, pc) = with_and_without_the_trap(0);
    let logs = run_logs(&nop);
    assert!(
        logs.iter().any(|log| log.current_pc == pc),
        "the run steps through the nop at {pc:#x}"
    );
    let program = Elf::load(&trap).expect("the ELF loads");
    let stopped = Executor::new(&program, vec![]).and_then(|e| e.run());
    let why = stopped.err().map(|e| format!("{e:?}")).unwrap_or_default();
    assert!(
        why.contains("Trap"),
        "the executor stops at the trap: {why}"
    );

    let rows = |elf: &[u8]| {
        let program = Elf::load(elf).expect("the ELF loads");
        let instructions = decode::instructions_from_elf(&program).expect("it decodes");
        (
            instructions.clone(),
            DecodeTable::from_instructions(&instructions),
        )
    };
    let (with_nop, nop_table) = rows(&nop);
    let (with_trap, trap_table) = rows(&trap);
    assert!(with_nop.contains_key(&pc) && nop_table.row(pc).is_some());
    assert!(
        !with_trap.contains_key(&pc),
        "no DECODE instruction at the trap"
    );
    assert!(trap_table.row(pc).is_none(), "no DECODE row at the trap");
    assert_eq!(with_trap.len() + 1, with_nop.len());
    // Whatever map a table is built from, the trap word gets no row.
    let mut given = with_nop.clone();
    given.insert(pc, Instruction::parse(UNIMP).expect("unimp parses"));
    assert!(DecodeTable::from_instructions(&given).row(pc).is_none());
    assert_eq!(
        decode::generate_decode_trace(&given).0.num_rows(),
        trap_table
            .padding_row()
            .saturating_add(1)
            .next_power_of_two()
            .max(2),
    );

    let forged = {
        let _hook = TrapsAsNops::on(&trap);
        rows(&trap)
    };
    assert!(
        matches!(forged.0.get(&pc), Some(&i) if format!("{i:?}") == format!("{TRAP_AS_NOP:?}"))
    );
    assert_eq!(
        forged.1.entries(),
        nop_table.entries(),
        "the forged DECODE is the nop program's"
    );
}

/// A pc's DECODE row is found by binary search over the runs: on a program
/// that trap words split into many runs, every pc around and inside them gets
/// the row a plain search of the entries gives (none for a gap, a trap word or
/// a pc off the 4-byte grid).
#[test]
fn a_decode_row_is_found_by_run_on_a_program_split_by_trap_words() {
    let program = Elf::load(&asm_elf_bytes("all_instructions_64")).expect("the ELF loads");
    let mut instructions = decode::instructions_from_elf(&program).expect("it decodes");
    let mut pcs: Vec<u64> = instructions.keys().copied().collect();
    pcs.sort_unstable();
    let trap = Instruction::parse(UNIMP).expect("unimp parses");
    // A trap word every seventh instruction, and a gap after the program.
    for &pc in pcs.iter().step_by(7) {
        instructions.insert(pc, trap);
    }
    let last = *pcs.last().expect("a program");
    let nop = *instructions.get(&pcs[1]).expect("an instruction");
    instructions.insert(last + 64, nop);
    let table = DecodeTable::from_instructions(&instructions);
    assert!(table.runs().len() > 10, "{} runs", table.runs().len());
    let entries = table.entries();
    let first = pcs[0];
    for pc in first.saturating_sub(16)..=last + 80 {
        let plain = entries.iter().position(|e| e.pc == pc).map(|r| r as u32);
        assert_eq!(table.row(pc), plain, "pc {pc:#x}");
    }
}

/// ★ The forged run through the trap word proves; a verifier that derives
/// DECODE with the trap word's old no-op row accepts it (the finding); the
/// verifier refuses it, for the row it derives no more.
#[test]
fn a_run_through_a_trap_word_is_refused_by_the_block_verifier() {
    // Its own trap word (the guest's second `nop`): its program is not the
    // other test's.
    let (nop, trap, pc) = with_and_without_the_trap(1);
    assert_ne!(
        trap,
        with_and_without_the_trap(0).1,
        "the two tests' trap programs differ"
    );
    let format = in_row();
    let logs = run_logs(&nop);
    assert!(logs.iter().any(|log| log.current_pc == pc));

    // The honest control: the nop program proves and verifies.
    let (program, mut honest) = forgery_fixture(&nop, &logs, &MaxRowsConfig::small());
    let proof = prove_built(&program, &nop, &mut honest, &format).expect("the nop program proves");
    assert!(verifies(&proof, &nop, &format), "the nop program verifies");
    drop(honest);

    let hook = TrapsAsNops::on(&trap);
    let (program, mut forged) = forgery_fixture(&trap, &logs, &MaxRowsConfig::small());
    let proof = prove_built(&program, &trap, &mut forged, &format).expect("the forged run proves");
    assert!(
        verifies(&proof, &trap, &format),
        "a verifier keeping the trap word's no-op row accepts the run through it"
    );
    drop(hook);
    assert!(
        !verifies(&proof, &trap, &format),
        "the verifier refuses a run through a trap word"
    );
    println!("TRAP WORD at {pc:#x}: the run through it refused by the block verifier");
}
