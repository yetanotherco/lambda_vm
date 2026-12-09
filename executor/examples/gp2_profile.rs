//! Profile of the GP2 guest's threaded interpreter at its dispatch points.
//!
//! ```text
//! cargo run --release -p executor --example gp2_profile -- <guest.elf> <input> <out-prefix>
//! ```
//!
//! Runs the guest one instruction at a time. A dispatch is an instruction that lands on the
//! entry of an opcode handler (a function whose demangled name holds `::op_`); there the
//! handler's `ip` argument (a1) points at the EVM opcode it runs. Writes:
//! - `<out>.funcs.tsv`: self cycles and entries per function; `<out>.pcs.tsv`: count per pc;
//! - `<out>.handlers.tsv`: per handler, dispatches and the cycles from its entry to the next
//!   dispatch (what it costs, helpers it calls included);
//! - `<out>.ops.tsv`: per (handler, opcode at ip), dispatches and cycles;
//! - `<out>.pairs.tsv` / `<out>.triples.tsv`: consecutive dispatches (handler and opcode each),
//!   with their count and the cycles of the whole sequence;
//! - `<out>.cycles.folded`, `<out>.keccak.folded`, `<out>.dma.folded`: folded stacks of the
//!   cycles, and of the cycles plus each Keccak call's permutations (each DMA call's COPY rows)
//!   at its stack; the difference of two files' counts at one stack is that stack's permutations
//!   (rows).
use executor::elf::{Elf, SymbolTable};
use executor::flamegraph::{FlamegraphGenerator, demangle};
use executor::vm::execution::Executor;
use executor::vm::instruction::execution::{Accelerator, SyscallNumbers};
use std::collections::HashMap;
use std::io::Write;

#[derive(Clone, Copy)]
struct PcInfo {
    func: u32,
    entry: bool,
    handler_entry: bool,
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
    let mut gen_cycles =
        FlamegraphGenerator::new(SymbolTable::parse(&elf_bytes), program.entry_point);
    let mut gen_keccak =
        FlamegraphGenerator::new(SymbolTable::parse(&elf_bytes), program.entry_point);
    let mut gen_dma = FlamegraphGenerator::new(SymbolTable::parse(&elf_bytes), program.entry_point);

    let mut names: Vec<String> = vec!["?".into()];
    let mut name_ids: HashMap<u64, u32> = HashMap::new();
    let mut pcs: HashMap<u64, PcInfo> = HashMap::new();
    let mut self_cycles: Vec<u64> = vec![0];
    let mut pc_counts: HashMap<u64, u64> = HashMap::new();
    // Keccak calls by the function their `ra` returns into: calls, permutations.
    let mut keccak_callers: HashMap<String, (u64, u64)> = HashMap::new();
    // DMA calls by syscall and byte count: calls, rows.
    let mut dma_sizes: HashMap<(u64, u64), (u64, u64)> = HashMap::new();
    // Times each function's entry ran: its calls, and the jumps or tail calls to it.
    let mut calls: Vec<u64> = vec![0];

    // A dispatch is (handler function id, opcode byte at ip).
    let mut handler_n: Vec<u64> = vec![0];
    let mut handler_c: Vec<u64> = vec![0];
    let mut ops: HashMap<(u32, u8), (u64, u64)> = HashMap::new();
    let mut pairs: HashMap<[(u32, u8); 2], (u64, u64)> = HashMap::new();
    let mut triples: HashMap<[(u32, u8); 3], (u64, u64)> = HashMap::new();
    // The last three dispatches and their interval lengths (cycles).
    let mut hist: [(u32, u8); 3] = [(0, 0); 3];
    let mut hist_c: [u64; 3] = [0; 3];
    let mut depth = 0usize;
    let mut since = 0u64;
    let mut total = 0u64;
    let mut dispatches = 0u64;

    loop {
        let pc = executor.pc();
        if pc == 0 {
            break;
        }
        let info = *pcs.entry(pc).or_insert_with(|| match symbols.lookup(pc) {
            Some(f) => {
                let id = *name_ids.entry(f.address).or_insert_with(|| {
                    names.push(demangle(&f.name));
                    self_cycles.push(0);
                    calls.push(0);
                    handler_n.push(0);
                    handler_c.push(0);
                    (names.len() - 1) as u32
                });
                PcInfo {
                    func: id,
                    entry: pc == f.address,
                    handler_entry: pc == f.address && names[id as usize].contains("::op_"),
                }
            }
            None => PcInfo {
                func: 0,
                entry: false,
                handler_entry: false,
            },
        });
        if info.handler_entry {
            let ip = executor.registers().read(11).unwrap();
            let op = executor.memory().load_byte(ip);
            let cur = (info.func, op);
            // Close the previous dispatch's interval.
            if depth > 0 {
                let (h, o) = hist[2];
                handler_c[h as usize] += since;
                let e = ops.entry((h, o)).or_default();
                e.1 += since;
                hist_c[2] = since;
            }
            if depth >= 1 {
                let e = pairs.entry([hist[2], cur]).or_default();
                e.0 += 1;
            }
            if depth >= 2 {
                let e = triples.entry([hist[1], hist[2], cur]).or_default();
                e.0 += 1;
                // Cycles of the pair ending at hist[2] (both intervals now closed).
                pairs.get_mut(&[hist[1], hist[2]]).unwrap().1 += hist_c[1] + hist_c[2];
            }
            if depth >= 3 {
                triples.get_mut(&[hist[0], hist[1], hist[2]]).unwrap().1 +=
                    hist_c[0] + hist_c[1] + hist_c[2];
            }
            hist = [hist[1], hist[2], cur];
            hist_c = [hist_c[1], hist_c[2], 0];
            depth += 1;
            since = 0;
            dispatches += 1;
            handler_n[info.func as usize] += 1;
            ops.entry(cur).or_default().0 += 1;
        }
        self_cycles[info.func as usize] += 1;
        *pc_counts.entry(pc).or_default() += 1;
        if info.entry {
            calls[info.func as usize] += 1;
        }
        since += 1;
        total += 1;
        let ra = executor.registers().read(1).unwrap();
        let Some(logs) = executor.resume_with_limit(1).unwrap() else {
            break;
        };
        let log = &logs[0];
        gen_cycles.process_logs(logs, &instructions).unwrap();
        gen_keccak.process_logs(logs, &instructions).unwrap();
        gen_dma.process_logs(logs, &instructions).unwrap();
        let extra = match SyscallNumbers::try_from(log.src1_val)
            .ok()
            .filter(|_| {
                matches!(
                    instructions.get(log.current_pc),
                    Some(executor::vm::instruction::decoding::Instruction::EcallEbreak)
                )
            })
            .and_then(|s| s.accelerator())
        {
            Some(Accelerator::Keccak256) => {
                let caller = symbols
                    .lookup(ra)
                    .map_or_else(|| format!("{ra:x}"), |f| demangle(&f.name));
                let e = keccak_callers.entry(caller).or_default();
                e.0 += 1;
                e.1 += log.src2_val;
                (log.src2_val, 0)
            }
            Some(Accelerator::Dma) => {
                let e = dma_sizes.entry((log.src1_val, log.dst_val)).or_default();
                e.0 += 1;
                e.1 += log.src2_val;
                (0, log.src2_val)
            }
            _ => (0, 0),
        };
        // An ECALL's log repeated adds counts at its stack and moves nothing.
        for _ in 0..extra.0 {
            gen_keccak
                .process_logs(core::slice::from_ref(log), &instructions)
                .unwrap();
        }
        for _ in 0..extra.1 {
            gen_dma
                .process_logs(core::slice::from_ref(log), &instructions)
                .unwrap();
        }
    }
    for (g, name) in [
        (&gen_cycles, "cycles"),
        (&gen_keccak, "keccak"),
        (&gen_dma, "dma"),
    ] {
        let mut f =
            std::io::BufWriter::new(std::fs::File::create(format!("{out}.{name}.folded")).unwrap());
        g.write_folded(&mut f).unwrap();
    }

    let nm = |h: u32| names[h as usize].as_str();
    let short = |h: u32| {
        let n = nm(h);
        match n.find("::op_") {
            Some(i) => {
                let rest = &n[i + 2..];
                rest.split(['<', ':']).next().unwrap_or(rest).to_string()
            }
            None => n.to_string(),
        }
    };
    let write = |path: String, mut rows: Vec<(u64, String)>| {
        rows.sort_by(|a, b| b.0.cmp(&a.0));
        let mut f = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
        for (_, line) in rows {
            writeln!(f, "{line}").unwrap();
        }
    };
    println!("total_cycles\t{total}\ndispatches\t{dispatches}");
    write(
        format!("{out}.funcs.tsv"),
        (0..names.len())
            .filter(|&i| self_cycles[i] > 0)
            .map(|i| {
                (
                    self_cycles[i],
                    format!("{}\t{}\t{}", self_cycles[i], calls[i], names[i]),
                )
            })
            .collect(),
    );
    write(
        format!("{out}.keccak_callers.tsv"),
        keccak_callers
            .iter()
            .map(|(name, &(n, p))| (p, format!("{p}\t{n}\t{name}")))
            .collect(),
    );
    write(
        format!("{out}.dma_sizes.tsv"),
        dma_sizes
            .iter()
            .map(|(&(call, bytes), &(n, rows))| (rows, format!("{rows}\t{n}\t{bytes}\t{call:x}")))
            .collect(),
    );
    write(
        format!("{out}.pcs.tsv"),
        pc_counts
            .iter()
            .map(|(&pc, &n)| (n, format!("{pc:x}\t{n}")))
            .collect(),
    );
    write(
        format!("{out}.handlers.tsv"),
        (0..names.len())
            .filter(|&i| handler_n[i] > 0)
            .map(|i| {
                (
                    handler_c[i],
                    format!("{}\t{}\t{}", handler_c[i], handler_n[i], short(i as u32)),
                )
            })
            .collect(),
    );
    write(
        format!("{out}.ops.tsv"),
        ops.iter()
            .map(|(&(h, o), &(n, c))| (c, format!("{c}\t{n}\t{o:02x}\t{}", short(h))))
            .collect(),
    );
    write(
        format!("{out}.pairs.tsv"),
        pairs
            .iter()
            .map(|(k, &(n, c))| {
                (
                    n,
                    format!(
                        "{n}\t{c}\t{:02x} {:02x}\t{} {}",
                        k[0].1,
                        k[1].1,
                        short(k[0].0),
                        short(k[1].0)
                    ),
                )
            })
            .collect(),
    );
    write(
        format!("{out}.triples.tsv"),
        triples
            .iter()
            .map(|(k, &(n, c))| {
                (
                    n,
                    format!(
                        "{n}\t{c}\t{:02x} {:02x} {:02x}\t{} {} {}",
                        k[0].1,
                        k[1].1,
                        k[2].1,
                        short(k[0].0),
                        short(k[1].0),
                        short(k[2].0)
                    ),
                )
            })
            .collect(),
    );
}
