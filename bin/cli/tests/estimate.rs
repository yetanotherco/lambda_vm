use std::process::Command;

#[test]
fn estimate_compares_guest_executions_in_points() {
    let elf = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../prover/src/lfm/testdata/poc_rodata_commit.elf"
    );
    let output = Command::new(env!("CARGO_BIN_EXE_cli"))
        .args(["estimate", elf, "--compare", elf])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    let totals: Vec<_> = stdout
        .lines()
        .filter_map(|line| line.strip_prefix("Estimated cost: "))
        .map(|total| total.strip_suffix(" points").unwrap())
        .collect();
    assert_eq!(totals.len(), 2);
    let (_, comparison) = stdout.split_once("Comparison B/A (points)\n").unwrap();
    let total: Vec<_> = comparison
        .lines()
        .find(|line| line.trim_start().starts_with("Total "))
        .unwrap()
        .split_whitespace()
        .collect();
    assert_eq!(total, ["Total", totals[0], totals[1], "+0.0000", "1.000x"]);
}
