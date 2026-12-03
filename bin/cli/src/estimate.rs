use executor::elf::Elf;
use executor::fp381::Field;
use executor::vm::instruction::execution::SyscallNumbers;
use prover::tables::trace_builder::estimate::{EstimateLayout, TableShape, estimate_layout};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const PHASES: [&str; 5] = ["Execute", "Build", "Phase A", "Phase B", "Levels"];

// Seconds per work unit. See the CLI README for the timing spans.
const CYCLE_SECONDS: f64 = 1.0831494107e-08;
const BASE_FIELD_SECONDS: f64 = 1.6556306291e-06;
const EXTENSION_FIELD_SECONDS: f64 = 9.5142391992e-07;
const ECREC_SECONDS: f64 = 6.3050306907e-04;
const BUILD_FIXED_SECONDS: f64 = 8.3054310096e-01;
const BUILD_ROW_SECONDS: f64 = 1.0407409410e-09;
const BUILD_FIELD_WORD_SECONDS: f64 = 2.5475818402e-08;
const MAIN_CELL_SECONDS: f64 = 1.2029769410e-11;
const LOOKUP_SECONDS: f64 = 6.3810185090e-10;
const OPEN_COLUMN_SECONDS: f64 = 0.0000000000e+00;
const LEVEL_FIXED_SECONDS: f64 = 3.9292346833e-01;
const LEVEL_COLUMN_SECONDS: f64 = 2.6897321300e-05;

#[derive(Default)]
struct PrecompileCost {
    calls: usize,
    execute: f64,
    build: f64,
    phase_a: f64,
    phase_b: f64,
}

struct Cost {
    phases: [f64; PHASES.len()],
    precompiles: BTreeMap<&'static str, PrecompileCost>,
}

fn precompile(name: &str) -> Option<&'static str> {
    match name.split('[').next().unwrap_or(name) {
        "KECCAK_W" | "KECCAK_RND" | "LOCAL_BYTES" => Some("Keccak-256"),
        "ECREC_W" | "ECDAS" => Some("ECRECOVER"),
        "SHA256" | "SHA256_ROUND" | "SHA256_SCHEDULE" | "SHA256_K" => Some("SHA-256"),
        "ARITH256" => Some("ARITH256"),
        "ARITH256_WIDE" => Some("ARITH256_WIDE"),
        "ARITH256_DIV" => Some("ARITH256_DIV"),
        "FP381" => Some("FP381"),
        "FP2_381" => Some("FP2_381"),
        "FP254" => Some("FP254"),
        "FP2_254" => Some("FP2_254"),
        _ => None,
    }
}

fn table_cost(table: &TableShape) -> (f64, f64, f64) {
    let rows = table.padded_rows as f64;
    (
        table.rows as f64 * BUILD_ROW_SECONDS,
        rows * table.main as f64 * MAIN_CELL_SECONDS,
        rows * table.lookups as f64 * LOOKUP_SECONDS + table.main as f64 * OPEN_COLUMN_SECONDS,
    )
}

fn print_equivalents() {
    println!("Marginal trace cost in plain RISC-V CPU rows (before padding and shared tables)");
    for (operation, equivalent) in prover::tables::trace_builder::estimate::instruction_equivalents(
        MAIN_CELL_SECONDS,
        LOOKUP_SECONDS,
    ) {
        println!("  {operation:<38} {equivalent:>8.1} instructions");
    }
}

fn score(layout: &EstimateLayout) -> Cost {
    let mut cost = Cost {
        phases: [
            layout.cycles as f64 * CYCLE_SECONDS,
            BUILD_FIXED_SECONDS,
            0.0,
            0.0,
            LEVEL_FIXED_SECONDS,
        ],
        precompiles: BTreeMap::new(),
    };
    for table in &layout.tables {
        let (build, phase_a, phase_b) = table_cost(table);
        cost.phases[1] += build;
        cost.phases[2] += phase_a;
        cost.phases[3] += phase_b;
        cost.phases[4] += table.main as f64 * LEVEL_COLUMN_SECONDS;
        if let Some(name) = precompile(&table.name) {
            let contribution = cost.precompiles.entry(name).or_default();
            contribution.build += build;
            contribution.phase_a += phase_a;
            contribution.phase_b += phase_b;
        }
    }
    for (&number, &calls) in &layout.calls {
        let Ok(kind) = SyscallNumbers::try_from(number) else {
            continue;
        };
        let (name, per_call) = match kind {
            SyscallNumbers::Keccak256 => ("Keccak-256", 0.0),
            SyscallNumbers::Ecrec => ("ECRECOVER", ECREC_SECONDS),
            SyscallNumbers::Sha256 => ("SHA-256", 0.0),
            SyscallNumbers::Arith256 => ("ARITH256", 0.0),
            SyscallNumbers::Arith256Wide => ("ARITH256_WIDE", 0.0),
            SyscallNumbers::Arith256Div => ("ARITH256_DIV", 0.0),
            SyscallNumbers::Fp381 => ("FP381", BASE_FIELD_SECONDS),
            SyscallNumbers::Fp2Bls381 => ("FP2_381", EXTENSION_FIELD_SECONDS),
            SyscallNumbers::Fp254 => ("FP254", BASE_FIELD_SECONDS),
            SyscallNumbers::Fp2Bn254 => ("FP2_254", EXTENSION_FIELD_SECONDS),
            _ => continue,
        };
        let execute = calls as f64 * per_call;
        let build = Field::from_syscall(number).map_or(0.0, |field| {
            (calls * 3 * field.words() * field.components()) as f64 * BUILD_FIELD_WORD_SECONDS
        });
        cost.phases[0] += execute;
        cost.phases[1] += build;
        let contribution = cost.precompiles.entry(name).or_default();
        contribution.calls = calls;
        contribution.execute += execute;
        contribution.build += build;
    }
    cost
}

fn read_layout(elf: &Path, input: Option<&PathBuf>) -> Result<EstimateLayout, String> {
    let bytes = std::fs::read(elf).map_err(|e| format!("{}: {e}", elf.display()))?;
    let program = Elf::load(&bytes).map_err(|e| format!("{}: {e:?}", elf.display()))?;
    let input = super::read_private_input(input)?;
    estimate_layout(&program, input).map_err(|e| format!("{}: {e}", elf.display()))
}

fn print_layout(label: &str, elf: &Path, layout: &EstimateLayout) -> [f64; PHASES.len()] {
    println!("{label} {}", elf.display());
    println!("Cycles: {}", layout.cycles);
    println!("Commitment groups: {}", layout.groups);
    println!(
        "Table                            Rows     Padded   Headroom    Main     Aux  Lookups  Constraints  Group"
    );
    let mut rows_written = 0;
    let mut cells = 0;
    let mut lookup_slots = 0;
    let mut opened_columns = 0;
    for table in &layout.tables {
        let headroom = if table.padded_rows >= table.chunk_rows {
            "-".to_string()
        } else {
            (table.padded_rows - table.rows).to_string()
        };
        println!(
            "{:<28} {:>8} {:>10} {:>10} {:>7} {:>7} {:>8} {:>12} {:>6}",
            table.name,
            table.rows,
            table.padded_rows,
            headroom,
            table.main,
            table.aux,
            table.lookups,
            table.constraints,
            table.group,
        );
        rows_written += table.rows;
        cells += table.padded_rows as u64 * table.main as u64;
        lookup_slots += table.padded_rows as u64 * table.lookups as u64;
        opened_columns += table.main;
    }
    println!("Trace rows written: {rows_written}");
    println!("Main trace cells: {cells}");
    println!("Padded lookup slots: {lookup_slots}");
    println!("Opened columns: {opened_columns}");
    print!("ECALLs:");
    for (&number, &count) in &layout.calls {
        match SyscallNumbers::try_from(number) {
            Ok(kind) => print!(" {kind:?}={count}"),
            Err(()) => print!(" {number:#x}={count}"),
        }
    }
    println!();
    let cost = score(layout);
    let total: f64 = cost.phases.iter().sum();
    println!("Estimated seconds (one RTX 5090, Ryzen 9 9950X): {total:.4}");
    println!("Estimated critical path by phase");
    for (name, value) in PHASES.iter().zip(cost.phases) {
        println!(
            "  {name:<12} {value:>8.4} s  {:>5.1}%",
            100.0 * value / total
        );
    }
    if !cost.precompiles.is_empty() {
        println!("Precompile contributions (seconds)");
        println!(
            "  {:<14} {:>10} {:>9} {:>9} {:>9} {:>9}",
            "Guest syscall", "Calls", "Execute", "Build", "Phase A", "Phase B"
        );
        for (name, part) in cost.precompiles {
            if part.calls > 0 {
                println!(
                    "  {name:<14} {:>10} {:>9.4} {:>9.4} {:>9.4} {:>9.4}",
                    part.calls, part.execute, part.build, part.phase_a, part.phase_b,
                );
            }
        }
    }
    cost.phases
}

pub(super) fn run(
    elf: &Path,
    input: Option<&PathBuf>,
    compare: Option<&PathBuf>,
    input2: Option<&PathBuf>,
) -> Result<(), String> {
    let first = read_layout(elf, input)?;
    let second = compare.map(|elf| read_layout(elf, input2)).transpose()?;
    print_equivalents();
    let baseline = print_layout("A", elf, &first);
    if let Some((elf, second)) = compare.zip(second) {
        let candidate = print_layout("B", elf, &second);
        let total = |parts: [f64; PHASES.len()]| parts.iter().sum::<f64>();
        println!("Comparison B/A");
        for ((name, a), b) in PHASES.iter().zip(baseline).zip(candidate) {
            if a > 0.0 {
                println!("  {name:<12} {:>8.3}x", b / a);
            } else if b > 0.0 {
                println!("  {name:<12} new");
            } else {
                println!("  {name:<12} -");
            }
        }
        println!(
            "  Total        {:>8.3}x",
            total(candidate) / total(baseline)
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn doubling_the_loop_doubles_padded_cpu_work() {
        use executor::elf::Segment;
        let guest = Elf {
            entry_point: 0x1000,
            data: vec![Segment {
                base_addr: 0x1000,
                is_executable: true,
                values: vec![
                    0x0ff00293, // addi t0, zero, 255
                    0x01829293, // slli t0, t0, 24 (private input base)
                    0x0042e303, // lwu t1, 4(t0) (read the loop bound)
                    0xfff30313, // addi t1, t1, -1
                    0xfe031ee3, // bnez t1, -4
                    0x00000513, // li a0, 0
                    0x05d00893, // li a7, 93
                    0x00000073, // ecall (halt)
                ],
            }],
        };
        let a = estimate_layout(&guest, 1024u32.to_le_bytes().to_vec()).unwrap();
        let b = estimate_layout(&guest, 2048u32.to_le_bytes().to_vec()).unwrap();
        assert_eq!(b.cycles - a.cycles, 2048);
        let cpu_rows = |layout: &EstimateLayout| {
            layout
                .tables
                .iter()
                .find(|t| t.name == "CPU[0]")
                .unwrap()
                .padded_rows
        };
        assert_eq!(cpu_rows(&b), 2 * cpu_rows(&a));
        let cpu_cost = |layout: &EstimateLayout| {
            let table = layout
                .tables
                .iter()
                .find(|table| table.name == "CPU[0]")
                .unwrap();
            let (_, a, b) = table_cost(table);
            a + b
        };
        assert_eq!(cpu_cost(&b), 2.0 * cpu_cost(&a));
        let execute = |layout: &EstimateLayout| score(layout).phases[0];
        assert!((execute(&b) - execute(&a) - 2048.0 * CYCLE_SECONDS).abs() < 1e-12);
        assert_eq!(
            a.tables
                .iter()
                .find(|t| t.name == "MEM_LOADW[0]")
                .unwrap()
                .rows,
            1
        );
    }
}
