//! Probe: every Keccak-256 call of a guest run, by input content.
//!
//! ```text
//! cargo run --release -p executor --example gp2_keccak_dups -- <guest.elf> <input> <out-prefix>
//! ```
//!
//! Runs the guest one instruction at a time. At each Keccak-256 call (ECALL -5: a0 = input
//! address, a1 = length) it reads the input from guest memory and counts calls and
//! permutations per distinct input. Prints the totals, the permutations spent on inputs
//! already hashed earlier in the run (repeats), and both split by input length class.
//! `<out>.repeats.tsv`: per repeated input, calls, length, permutations wasted and the
//! functions the calls return into.
use executor::elf::{Elf, SymbolTable};
use executor::flamegraph::demangle;
use executor::vm::execution::Executor;
use executor::vm::instruction::decoding::Instruction;
use executor::vm::instruction::execution::{Accelerator, SyscallNumbers};
use std::collections::{BTreeMap, HashMap};
use std::io::Write;

#[derive(Default)]
struct Seen {
    calls: u64,
    callers: Vec<String>,
}

fn class(len: u64) -> &'static str {
    match len {
        0 => "empty",
        1..=19 => "1-19 B",
        20 => "20 B (address)",
        21..=31 => "21-31 B",
        32 => "32 B (slot key / word)",
        33..=63 => "33-63 B",
        64 => "64 B (mapping slot)",
        65..=135 => "65-135 B (leaf / short node, 1 perm)",
        136..=271 => "136-271 B (2 perms)",
        272..=407 => "272-407 B (3 perms)",
        408..=543 => "408-543 B (4 perms: full branch)",
        544..=1087 => "544-1087 B",
        _ => ">= 1088 B (code, long data)",
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let elf_bytes = std::fs::read(&args[1]).unwrap();
    let input = std::fs::read(&args[2]).unwrap();
    let out = &args[3];
    let program = Elf::load(&elf_bytes).unwrap();
    let symbols = SymbolTable::parse(&elf_bytes);
    let mut executor = Executor::new(&program, input).unwrap();
    let instructions = executor.instructions.clone();

    let mut seen: HashMap<Vec<u8>, Seen> = HashMap::new();
    // Per length class: calls, permutations, repeat calls, repeat permutations.
    let mut by_class: BTreeMap<&'static str, [u64; 4]> = BTreeMap::new();
    let mut total = [0u64; 4];
    let mut cycles = 0u64;
    loop {
        let pc = executor.pc();
        if pc == 0 {
            break;
        }
        if matches!(instructions.get(pc), Some(Instruction::EcallEbreak)) {
            let a7 = executor.registers().read(17).unwrap();
            if SyscallNumbers::try_from(a7)
                .ok()
                .and_then(|s| s.accelerator())
                .is_some_and(|a| matches!(a, Accelerator::Keccak256))
            {
                let ptr = executor.registers().read(10).unwrap();
                let len = executor.registers().read(11).unwrap();
                let ra = executor.registers().read(1).unwrap();
                let bytes: Vec<u8> = (0..len)
                    .map(|i| executor.memory().load_byte(ptr + i))
                    .collect();
                let perms = len / 136 + 1;
                let caller = symbols
                    .lookup(ra)
                    .map_or_else(|| format!("{ra:x}"), |f| demangle(&f.name));
                let entry = seen.entry(bytes).or_default();
                let repeat = entry.calls > 0;
                entry.calls += 1;
                if !entry.callers.contains(&caller) {
                    entry.callers.push(caller);
                }
                let row = by_class.entry(class(len)).or_default();
                for r in [row, &mut total] {
                    r[0] += 1;
                    r[1] += perms;
                    if repeat {
                        r[2] += 1;
                        r[3] += perms;
                    }
                }
            }
        }
        cycles += 1;
        if executor.resume_with_limit(1).unwrap().is_none() {
            break;
        }
    }
    println!("cycles\t{cycles}");
    println!("class\tcalls\tperms\trepeat_calls\trepeat_perms");
    for (name, r) in &by_class {
        println!("{name}\t{}\t{}\t{}\t{}", r[0], r[1], r[2], r[3]);
    }
    println!(
        "TOTAL\t{}\t{}\t{}\t{}",
        total[0], total[1], total[2], total[3]
    );
    println!("distinct_inputs\t{}", seen.len());
    let mut rows: Vec<(u64, String)> = seen
        .iter()
        .filter(|(_, s)| s.calls > 1)
        .map(|(bytes, s)| {
            let len = bytes.len() as u64;
            let wasted = (s.calls - 1) * (len / 136 + 1);
            let head: String = bytes.iter().take(8).map(|b| format!("{b:02x}")).collect();
            (
                wasted,
                format!(
                    "{wasted}\t{}\t{len}\t{head}\t{}",
                    s.calls,
                    s.callers.join(" | ")
                ),
            )
        })
        .collect();
    rows.sort_by(|a, b| b.0.cmp(&a.0));
    let mut f =
        std::io::BufWriter::new(std::fs::File::create(format!("{out}.repeats.tsv")).unwrap());
    for (_, line) in rows {
        writeln!(f, "{line}").unwrap();
    }
}
