use executor::elf::Elf;
use executor::fp381::Field;
use executor::vm::instruction::execution::SyscallNumbers;
use prover::tables::trace_builder::estimate::{EstimateLayout, TableShape, estimate_layout};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

const PHASES: [&str; 5] = ["Execute", "Build", "Phase A", "Phase B", "Levels"];

// Fit relative proving costs by weighting fixed work, field work, recursion
// opening width, and the remaining variable work independently. Scale the fit
// so block 25475471 scores 1,000 points with the benchmark guest and input.
const CYCLE_POINTS: f64 = 1.383_089_098_787_4e-6;
const BASE_FIELD_POINTS: f64 = 1.396_668_946_094_9e-4;
const EXTENSION_FIELD_POINTS: f64 = 8.026_091_207_593e-5;
const ECREC_POINTS: f64 = 8.050_984_591_489_9e-2;
// Not fitted: one bn254 multiplication's 64 µs on one thread, at the fit's
// 117.5 points a second.
const BN254_MUL_POINTS: f64 = 7.5e-3;
const BUILD_FIXED_POINTS: f64 = 114.692_116_859_06;
const BUILD_ROW_POINTS: f64 = 1.328_937_112_405e-7;
const BUILD_FIELD_WORD_POINTS: f64 = 2.149_107_645_934_7e-6;
const MAIN_CELL_POINTS: f64 = 1.536_098_599_836_2e-9;
const LOOKUP_POINTS: f64 = 8.148_014_532_228_6e-8;
const OPEN_COLUMN_POINTS: f64 = 0.0;
const LEVEL_FIXED_POINTS: f64 = 54.259_946_647_3;
const LEVEL_COLUMN_POINTS: f64 = 1.685_340_753_503_9e-3;

#[derive(Default)]
struct PrecompileCost {
    calls: usize,
    execute: f64,
    build: f64,
    phase_a: f64,
    phase_b: f64,
}

impl PrecompileCost {
    fn total(&self) -> f64 {
        self.execute + self.build + self.phase_a + self.phase_b
    }
}

struct Cost {
    phases: [f64; PHASES.len()],
    precompiles: BTreeMap<&'static str, PrecompileCost>,
}

impl Cost {
    fn total(&self) -> f64 {
        self.phases.iter().sum()
    }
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
        "BN254" | "ECDAS_BN254" => Some("BN254_MUL"),
        "JUMPDEST" | "JUMPDEST_STEP" => Some("JUMPDEST"),
        _ => None,
    }
}

fn trace_cost(rows: usize, main_cells: u64, lookup_slots: u64, columns: usize) -> [f64; 4] {
    [
        rows as f64 * BUILD_ROW_POINTS,
        main_cells as f64 * MAIN_CELL_POINTS,
        lookup_slots as f64 * LOOKUP_POINTS + columns as f64 * OPEN_COLUMN_POINTS,
        columns as f64 * LEVEL_COLUMN_POINTS,
    ]
}

fn table_cost(table: &TableShape) -> [f64; 4] {
    trace_cost(
        table.rows,
        table.padded_rows as u64 * table.main as u64,
        table.padded_rows as u64 * table.lookups as u64,
        table.main,
    )
}

fn print_equivalents() {
    println!("Marginal trace cost in plain RISC-V CPU rows (before padding and shared tables)");
    for (operation, equivalent) in prover::tables::trace_builder::estimate::instruction_equivalents(
        MAIN_CELL_POINTS,
        LOOKUP_POINTS,
    ) {
        println!("  {operation:<38} {equivalent:>8.1} instructions");
    }
}

fn score(layout: &EstimateLayout) -> Cost {
    let mut cost = Cost {
        phases: [
            layout.cycles as f64 * CYCLE_POINTS,
            BUILD_FIXED_POINTS,
            0.0,
            0.0,
            LEVEL_FIXED_POINTS,
        ],
        precompiles: BTreeMap::new(),
    };
    for table in &layout.tables {
        let [build, phase_a, phase_b, levels] = table_cost(table);
        cost.phases[1] += build;
        cost.phases[2] += phase_a;
        cost.phases[3] += phase_b;
        cost.phases[4] += levels;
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
            SyscallNumbers::Ecrec => ("ECRECOVER", ECREC_POINTS),
            SyscallNumbers::Sha256 => ("SHA-256", 0.0),
            SyscallNumbers::Arith256 => ("ARITH256", 0.0),
            SyscallNumbers::Arith256Wide => ("ARITH256_WIDE", 0.0),
            SyscallNumbers::Arith256Div => ("ARITH256_DIV", 0.0),
            SyscallNumbers::Fp381 => ("FP381", BASE_FIELD_POINTS),
            SyscallNumbers::Fp2Bls381 => ("FP2_381", EXTENSION_FIELD_POINTS),
            SyscallNumbers::Fp254 => ("FP254", BASE_FIELD_POINTS),
            SyscallNumbers::Fp2Bn254 => ("FP2_254", EXTENSION_FIELD_POINTS),
            SyscallNumbers::Bn254 => ("BN254_MUL", BN254_MUL_POINTS),
            SyscallNumbers::Jumpdest => ("JUMPDEST", 0.0),
            _ => continue,
        };
        let execute = calls as f64 * per_call;
        let build = Field::from_syscall(number).map_or(0.0, |field| {
            (calls * 3 * field.words() * field.components()) as f64 * BUILD_FIELD_WORD_POINTS
        });
        cost.phases[0] += execute;
        cost.phases[1] += build;
        let contribution = cost.precompiles.entry(name).or_default();
        contribution.calls = calls;
        contribution.execute += execute;
        contribution.build += build;
    }
    cost.precompiles.retain(|_, part| part.calls > 0);
    cost
}

fn read_layout(elf: &Path, input: Option<&PathBuf>) -> Result<EstimateLayout, String> {
    let bytes = std::fs::read(elf).map_err(|e| format!("{}: {e}", elf.display()))?;
    let program = Elf::load(&bytes).map_err(|e| format!("{}: {e:?}", elf.display()))?;
    let input = super::read_private_input(input)?;
    estimate_layout(&program, input).map_err(|e| format!("{}: {e}", elf.display()))
}

fn print_layout(label: &str, elf: &Path, layout: &EstimateLayout) -> Cost {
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
    let total = cost.total();
    println!("Estimated cost: {total:.4} points");
    println!("Proving cost by phase (points)");
    for (name, value) in PHASES.iter().zip(cost.phases) {
        println!(
            "  {name:<12} {value:>12.4}  {:>5.1}%",
            100.0 * value / total
        );
    }
    if !cost.precompiles.is_empty() {
        println!("Precompile contributions (points)");
        println!(
            "  {:<14} {:>10} {:>12} {:>12} {:>12} {:>12} {:>12}",
            "Guest syscall", "Calls", "Execute", "Build", "Phase A", "Phase B", "Total"
        );
        for (name, part) in &cost.precompiles {
            println!(
                "  {name:<14} {:>10} {:>12.4} {:>12.4} {:>12.4} {:>12.4} {:>12.4}",
                part.calls,
                part.execute,
                part.build,
                part.phase_a,
                part.phase_b,
                part.total(),
            );
        }
    }
    cost
}

fn print_comparison_header(component: &str) {
    println!(
        "  {component:<16} {:>12} {:>12} {:>12} {:>9}",
        "A", "B", "B - A", "B/A"
    );
}

fn print_comparison_row(name: &str, a: f64, b: f64) {
    let ratio = if a > 0.0 {
        format!("{:.3}x", b / a)
    } else if b > 0.0 {
        "new".to_string()
    } else {
        "-".to_string()
    };
    println!(
        "  {name:<16} {a:>12.4} {b:>12.4} {:>+12.4} {ratio:>9}",
        b - a
    );
}

fn print_comparison(a: &Cost, b: &Cost) {
    println!("Comparison B/A (points)");
    print_comparison_header("Phase");
    for ((name, a), b) in PHASES.iter().zip(a.phases).zip(b.phases) {
        print_comparison_row(name, a, b);
    }
    print_comparison_row("Total", a.total(), b.total());

    let names: BTreeSet<_> = a
        .precompiles
        .keys()
        .chain(b.precompiles.keys())
        .copied()
        .collect();
    if !names.is_empty() {
        println!("Precompile comparison (points)");
        print_comparison_header("Guest syscall");
        for name in names {
            print_comparison_row(
                name,
                a.precompiles.get(name).map_or(0.0, PrecompileCost::total),
                b.precompiles.get(name).map_or(0.0, PrecompileCost::total),
            );
        }
    }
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
        print_comparison(&baseline, &candidate);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anchor_work_scores_one_thousand_points() {
        // The c644fd2ff benchmark guest and input for mainnet block 25475471.
        // ECRECOVER is the only syscall in this fixture with a host-work charge.
        let execution = EstimateLayout {
            cycles: 118_997_134,
            tables: Vec::new(),
            calls: BTreeMap::from([(SyscallNumbers::Ecrec.raw(), 330)]),
            groups: 0,
        };
        let tables: f64 = trace_cost(216_457_570, 10_361_581_828, 6_129_602_818, 56_827)
            .into_iter()
            .sum();
        assert_eq!(
            format!("{:.4}", score(&execution).total() + tables),
            "1000.0000"
        );
    }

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
            let [_, a, b, _] = table_cost(table);
            a + b
        };
        assert_eq!(cpu_cost(&b), 2.0 * cpu_cost(&a));
        let execute = |layout: &EstimateLayout| score(layout).phases[0];
        assert!((execute(&b) - execute(&a) - 2048.0 * CYCLE_POINTS).abs() < 1e-12);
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
