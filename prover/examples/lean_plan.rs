//! Round 3d piece 4: profile today's plan and the lean plan on published block proofs.
//!
//! Usage:
//! - `lean_plan profile <elf> <iters> <proof>...`
//! - `lean_plan lean <iters> <jobs.tsv>`: jobs lines `block<TAB>elf<TAB>proof`; the shape table
//!   of each ELF is built from the release (every kind x height, no statement); every statement
//!   and its faults are planned both ways and compared; the lean plan timed on each statement.
//!   `LP_FAULTS=0` skips the faults; `LP_CANONICAL=1` is the mutation run (instance tables read
//!   their canonical bus and digest: the comparison must report the difference).

use std::collections::HashMap;

use lambda_vm_prover::lfm::whir_block::lean_plan;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("profile") => {
            let elf = std::fs::read(&args[2]).expect("the ELF reads");
            let iters: usize = args[3].parse().expect("iters");
            for proof in &args[4..] {
                let bytes = std::fs::read(proof).expect("the proof reads");
                let st = lean_plan::statement_of_published(&bytes).expect("a statement");
                match lean_plan::profile_today(&elf, &st, iters) {
                    Ok(s) => println!("== {proof}\n{s}"),
                    Err(e) => println!("== {proof}\nERROR {e}"),
                }
            }
        }
        Some("lean") => {
            let iters: usize = args[2].parse().expect("iters");
            let jobs = std::fs::read_to_string(&args[3]).expect("jobs");
            if std::env::var("LP_CANONICAL").is_ok_and(|v| v == "1") {
                lean_plan::CANONICAL_INSTANCES.store(true, std::sync::atomic::Ordering::Relaxed);
                println!("MUTATION: instance tables read their canonical bus and digest");
            }
            let faults_on = std::env::var("LP_FAULTS").map_or(true, |v| v != "0");
            let mut by_elf: Vec<(String, Vec<(String, String)>)> = Vec::new();
            for line in jobs.lines().filter(|l| !l.trim().is_empty()) {
                let f: Vec<&str> = line.split('\t').collect();
                match by_elf.iter_mut().find(|(e, _)| e == f[1]) {
                    Some((_, v)) => v.push((f[0].to_string(), f[2].to_string())),
                    None => {
                        by_elf.push((f[1].to_string(), vec![(f[0].to_string(), f[2].to_string())]))
                    }
                }
            }
            let (mut agree, mut disagree, mut fault_agree, mut fault_disagree) = (0, 0, 0, 0);
            let mut times = Vec::new();
            for (elf_path, blocks) in &by_elf {
                let elf = std::fs::read(elf_path).expect("the ELF reads");
                let statements: Vec<_> = blocks
                    .iter()
                    .map(|(b, p)| {
                        let bytes = std::fs::read(p).expect("the proof reads");
                        (
                            b.clone(),
                            lean_plan::statement_of_published(&bytes).expect("a statement"),
                        )
                    })
                    .collect();
                let table = lean_plan::ShapeTable::from_release(&elf).expect("the release table");
                let (entries, kinds) = table.size();
                println!(
                    "TABLE {elf_path}: {entries} (kind, width, height) entries, {kinds} kinds, built from the release in {:.3}s",
                    table.build_s
                );
                let mut roots_cache: HashMap<String, Vec<_>> = HashMap::new();
                for (b, st) in &statements {
                    let roots = roots_cache
                        .entry("one".into())
                        .or_insert_with(|| lean_plan::roots_of(&elf, st.view()).expect("roots"))
                        .clone();
                    let (today, lean, diffs) =
                        lean_plan::compare(&table, &elf, st.view(), Some(&roots));
                    let ok = today.is_ok() == lean.is_ok() && diffs.is_empty();
                    if ok {
                        agree += 1;
                    } else {
                        disagree += 1;
                    }
                    let ms = lean_plan::time_lean(&table, st.view(), iters).map(|s| s * 1e3);
                    let laps = lean_plan::take_lean_laps();
                    if let Ok(ms) = ms {
                        times.push(ms);
                    }
                    println!(
                        "BLOCK {b} today {} lean {} diffs {:?} lean_ms {:?} [{laps}]",
                        today
                            .as_ref()
                            .map_or_else(|e| format!("REFUSE({e})"), |_| "ok".into()),
                        lean.as_ref()
                            .map_or_else(|e| format!("REFUSE({e})"), |_| "ok".into()),
                        diffs,
                        ms
                    );
                    if faults_on {
                        for (name, m) in lean_plan::faults(st) {
                            let (today, lean, diffs) =
                                lean_plan::compare(&table, &elf, m.view(), Some(&roots));
                            let ok = today.is_ok() == lean.is_ok() && diffs.is_empty();
                            if ok {
                                fault_agree += 1;
                            } else {
                                fault_disagree += 1;
                            }
                            println!(
                                "  FAULT {b} [{name}] {} today {} lean {} diffs {:?}",
                                if ok { "AGREE" } else { "DISAGREE" },
                                today
                                    .as_ref()
                                    .map_or_else(|e| format!("REFUSE({e})"), |_| "ok".into()),
                                lean.as_ref()
                                    .map_or_else(|e| format!("REFUSE({e})"), |_| "ok".into()),
                                diffs
                            );
                        }
                    }
                }
            }
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let q = |p: f64| {
                times
                    .get(((times.len() as f64 - 1.0) * p).round() as usize)
                    .copied()
                    .unwrap_or(f64::NAN)
            };
            println!(
                "SUMMARY statements agree {agree} disagree {disagree} | faults agree {fault_agree} disagree {fault_disagree} | lean ms p50 {:.2} p90 {:.2} max {:.2} over {}",
                q(0.5),
                q(0.9),
                q(1.0),
                times.len()
            );
        }
        _ => {
            eprintln!("usage: lean_plan profile|lean ...");
            std::process::exit(2);
        }
    }
}
