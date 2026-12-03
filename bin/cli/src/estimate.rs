use executor::elf::Elf;
use prover::tables::trace_builder::estimate::{EstimateLayout, estimate_layout};
use std::path::{Path, PathBuf};

const PARTS: [&str; 9] = [
    "CPU",
    "Memory",
    "Keccak",
    "ECRECOVER",
    "SHA-256",
    "Arithmetic",
    "Field calls",
    "Base tables",
    "Recursion",
];

// The production calibration is documented in the CLI README.
const MAIN_CELL_SECONDS: f64 = 0.2488603204e-9;
const LOOKUP_SECONDS: f64 = 0.8322467634e-9;
const RECURSION_SECONDS: f64 = 0.4365;

fn part(name: &str) -> usize {
    let base = name.split('[').next().unwrap();
    match base {
        "KECCAK_W" | "KECCAK_RND" | "LOCAL_BYTES" => 2,
        "ECREC_W" | "ECDAS" => 3,
        "SHA256" | "SHA256_ROUND" | "SHA256_SCHEDULE" | "SHA256_K" => 4,
        "ARITH256" | "ARITH256_WIDE" | "ARITH256_DIV" => 5,
        "FP381" | "FP2_381" | "FP254" | "FP2_254" => 6,
        "BITWISE" | "DECODE" | "KECCAK_RC" | "REGISTER" | "HALT" => 7,
        name if name.starts_with("MEM") || name.starts_with("PAGE") || name == "COPY_W" => 1,
        _ => 0,
    }
}

fn table_seconds(rows: usize, main: usize, lookups: usize) -> f64 {
    rows as f64 * (main as f64 * MAIN_CELL_SECONDS + lookups as f64 * LOOKUP_SECONDS)
}

fn print_equivalents() {
    println!("Marginal cost in plain RISC-V CPU rows (before padding and shared tables)");
    for (operation, equivalent) in prover::tables::trace_builder::estimate::instruction_equivalents(
        MAIN_CELL_SECONDS,
        LOOKUP_SECONDS,
    ) {
        println!("  {operation:<38} {equivalent:>8.1} instructions");
    }
}

fn score(layout: &EstimateLayout) -> [f64; PARTS.len()] {
    let mut parts = [0.0; PARTS.len()];
    for table in &layout.tables {
        parts[part(&table.name)] += table_seconds(table.padded_rows, table.main, table.lookups);
    }
    parts[8] = RECURSION_SECONDS;
    parts
}

fn read_layout(elf: &Path, input: Option<&PathBuf>) -> Result<EstimateLayout, String> {
    let bytes = std::fs::read(elf).map_err(|e| format!("{}: {e}", elf.display()))?;
    let program = Elf::load(&bytes).map_err(|e| format!("{}: {e:?}", elf.display()))?;
    let input = super::read_private_input(input)?;
    estimate_layout(&program, input).map_err(|e| format!("{}: {e}", elf.display()))
}

fn print_layout(label: &str, elf: &Path, layout: &EstimateLayout) -> [f64; PARTS.len()] {
    println!("{label} {}", elf.display());
    println!("Cycles: {}", layout.cycles);
    println!("Commitment groups: {}", layout.groups);
    println!(
        "Table                            Rows     Padded   Headroom    Main     Aux  Lookups  Constraints  Group"
    );
    let mut cells = 0;
    let mut lookup_slots = 0;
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
        cells += table.padded_rows as u64 * table.main as u64;
        lookup_slots += table.padded_rows as u64 * table.lookups as u64;
    }
    println!("Main trace cells: {cells}");
    println!("Padded lookup slots: {lookup_slots}");
    print!("ECALLs:");
    for (&number, &count) in &layout.calls {
        use executor::vm::instruction::execution::SyscallNumbers;
        match SyscallNumbers::try_from(number) {
            Ok(kind) => print!(" {kind:?}={count}"),
            Err(()) => print!(" {number:#x}={count}"),
        }
    }
    println!();
    let parts = score(layout);
    let total: f64 = parts.iter().sum();
    println!("Estimated seconds (one RTX 5090, Ryzen 9 9950X): {total:.4}");
    for (name, value) in PARTS.iter().zip(parts) {
        println!(
            "  {name:<12} {value:>8.4} s  {:>5.1}%",
            100.0 * value / total
        );
    }
    parts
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
        let total = |parts: [f64; PARTS.len()]| parts.iter().sum::<f64>();
        println!("Comparison B/A");
        for ((name, a), b) in PARTS.iter().zip(baseline).zip(candidate) {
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
        let ratio = score(&b)[0] / score(&a)[0];
        assert!((ratio - 2.0).abs() < 0.05, "CPU cost ratio {ratio}");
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
