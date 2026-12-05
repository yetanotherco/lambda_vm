//! Runs the `arith256_cycles` guest (tooling/arith256-cycles/guest) and prints
//! each case's guest cycles a call and ARITH256 calls a call.
//!
//! ```text
//! cargo run --release -p executor --example arith256_cycles -- <guest.elf>
//! ```
//!
//! The guest commits a 32-byte record after each of a case's three phases
//! (checked, once, `reps` times); a call costs the repeated segment less the
//! once segment, over `reps − 1` (the commit cancels). Output: one
//! `CASE <name> cycles_per_call=<n> arith256_per_call=<k> wide_per_call=<k>
//! div_per_call=<k> ok=<0|1>` line a
//! case, then `DONE` when the guest finished. Cycles are the executor's: one a
//! retired instruction, what `execute --cycles` counts.
//!
//! With `ARITH_PROFILE=<case>`, the instructions of that case's repeated phase
//! (from its second commit to its third) are counted by function and by pc,
//! and the hottest printed (`PROFILE` lines).
use executor::arith::{
    ARITH256_DIV_SYSCALL_NUMBER, ARITH256_SYSCALL_NUMBER, ARITH256_WIDE_SYSCALL_NUMBER,
};
use std::collections::HashMap;

use executor::elf::{Elf, SymbolTable};
use executor::vm::execution::Executor;
use executor::vm::instruction::decoding::Instruction;

/// A symbol's name without its generic arguments, shortened to its last
/// three path segments.
fn rustc_demangle_name(name: &str) -> String {
    let full = format!("{:#}", rustc_demangle::demangle(name));
    let mut plain = String::with_capacity(full.len());
    let mut depth = 0usize;
    for ch in full.chars() {
        match ch {
            '<' => depth += 1,
            '>' => depth = depth.saturating_sub(1),
            _ if depth == 0 => plain.push(ch),
            _ => {}
        }
    }
    let plain = plain.replace("::::", "::");
    let parts: Vec<&str> = plain.trim_end_matches("::").split("::").collect();
    parts[parts.len().saturating_sub(3)..].join("::")
}

/// The commit call's number (a7).
const COMMIT: u64 = 64;
const RECORD: usize = 32;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 2 {
        eprintln!("usage: arith256_cycles <elf>");
        std::process::exit(2);
    }
    let elf = std::fs::read(&args[1]).expect("the ELF");
    let program = Elf::load(&elf).expect("an ELF the loader takes");
    let mut executor = Executor::new(&program, Vec::new()).expect("the run starts");

    let mut cycles: u64 = 0;
    // (cycle count, calls so far of each of the three) at each commit call.
    let mut commits: Vec<(u64, [u64; 3])> = Vec::new();
    let numbers = [
        ARITH256_SYSCALL_NUMBER,
        ARITH256_WIDE_SYSCALL_NUMBER,
        ARITH256_DIV_SYSCALL_NUMBER,
    ];
    let mut arith_calls = [0u64; 3];
    // With a profile, every pc is counted into the segment that ends at the
    // next commit call.
    let profile = std::env::var("ARITH_PROFILE").ok();
    let mut segment: HashMap<u64, u64> = HashMap::new();
    let mut segments: Vec<HashMap<u64, u64>> = Vec::new();
    loop {
        let logs = match executor.resume_owned(1 << 16) {
            Ok(Some(logs)) => logs,
            Ok(None) => break,
            Err(e) => {
                eprintln!("EXECUTION FAILED after {cycles} cycles: {e:?}");
                std::process::exit(1);
            }
        };
        for (i, log) in logs.iter().enumerate() {
            if profile.is_some() {
                *segment.entry(log.current_pc).or_default() += 1;
            }
            let call = numbers.contains(&log.src1_val) || log.src1_val == COMMIT;
            if !call
                || !matches!(
                    executor.instructions.get(log.current_pc),
                    Some(Instruction::EcallEbreak)
                )
            {
                continue;
            }
            match numbers.iter().position(|&n| n == log.src1_val) {
                Some(k) => arith_calls[k] += 1,
                None => {
                    commits.push((cycles + i as u64 + 1, arith_calls));
                    if profile.is_some() {
                        segments.push(std::mem::take(&mut segment));
                    }
                }
            }
        }
        cycles += logs.len() as u64;
    }
    let output = executor.finish().expect("the return values").memory_values;
    let records = output.len() / RECORD;
    let at = |i: usize| commits.get(i).copied().unwrap_or((0, [0; 3]));
    for i in 0..records {
        let r = &output[i * RECORD..(i + 1) * RECORD];
        if r[24] != 2 || i < 2 {
            continue;
        }
        let name_end = r[..24].iter().position(|&b| b == 0).unwrap_or(24);
        let name = String::from_utf8_lossy(&r[..name_end]);
        let reps = u64::from(u16::from_le_bytes([r[26], r[27]]));
        // Commits i − 2, i − 1, i end the case's three phases: the once
        // segment is one run and a commit, the repeated one `reps` runs and a
        // commit.
        let (checked, calls_checked) = at(i - 2);
        let (once, calls_once) = at(i - 1);
        let (repeated, calls_repeated) = at(i);
        let segment = |a: u64, b: u64| b as f64 - a as f64;
        let n = (reps.max(2) - 1) as f64;
        let per = (segment(once, repeated) - segment(checked, once)) / n;
        let calls: [f64; 3] = std::array::from_fn(|k| {
            (segment(calls_once[k], calls_repeated[k]) - segment(calls_checked[k], calls_once[k]))
                / n
        });
        println!(
            "CASE {name} cycles_per_call={per:.0} arith256_per_call={:.1} wide_per_call={:.1} \
             div_per_call={:.1} ok={}",
            calls[0], calls[1], calls[2], r[25]
        );
    }
    if let Some(name) = &profile {
        let symbols = SymbolTable::parse(&elf);
        for i in 2..records {
            let r = &output[i * RECORD..(i + 1) * RECORD];
            let end = r[..24].iter().position(|&b| b == 0).unwrap_or(24);
            if r[24] != 2 || &r[..end] != name.as_bytes() {
                continue;
            }
            // Segment i is the instructions after commit i − 1, up to and
            // including commit i.
            let Some(hot) = segments.get(i) else { break };
            let total: u64 = hot.values().sum();
            let mut by_fn: HashMap<String, u64> = HashMap::new();
            for (&pc, &n) in hot {
                let f = symbols
                    .lookup(pc)
                    .map_or("?".into(), |f| rustc_demangle_name(&f.name));
                *by_fn.entry(f).or_default() += n;
            }
            let mut by_fn: Vec<_> = by_fn.into_iter().collect();
            by_fn.sort_by(|a, b| b.1.cmp(&a.1));
            for (f, n) in by_fn.iter().take(25) {
                println!(
                    "PROFILE fn {n} ({:.1}%) {f}",
                    100.0 * *n as f64 / total as f64
                );
            }
            let mut by_pc: Vec<_> = hot.iter().collect();
            by_pc.sort_by(|a, b| b.1.cmp(a.1));
            for (pc, n) in by_pc.iter().take(60) {
                let f = symbols.lookup(**pc).map_or("?".into(), |f| {
                    format!("{}+{:#x}", rustc_demangle_name(&f.name), **pc - f.address)
                });
                println!("PROFILE pc {pc:#x} {n} {f}");
            }
        }
    }
    println!("TOTAL cycles={cycles} commits={}", commits.len());
    if output.len() % RECORD == 4 && &output[output.len() - 4..] == b"DONE" {
        println!("DONE");
    }
}
