//! Round 3d piece 4: profile today's plan and the lean plan on published block proofs.
//!
//! Usage:
//! - `lean_plan profile <elf> <iters> <proof>...`
//! - `lean_plan lean <iters> <jobs.tsv>`: jobs lines `block<TAB>elf<TAB>proof`; the shape table
//!   of each ELF is built from the release (every kind x height, no statement); every statement
//!   and its faults are planned both ways and compared; the lean plan timed on each statement.
//!   `LP_FAULTS=0` skips the faults; `LP_CANONICAL=1` is the mutation run (instance tables read
//!   their canonical bus and digest: the comparison must report the difference).

#[cfg(not(feature = "blake2b-320"))]
use std::collections::HashMap;

#[cfg(not(feature = "blake2b-320"))]
use lambda_vm_prover::lfm::whir_block::lean_plan;

/// Design B's release tool: a BLAKE2b-320 build has no key path, so nothing to make or check.
#[cfg(feature = "blake2b-320")]
fn main() {
    eprintln!("lean_plan: design B is not in a blake2b-320 build");
    std::process::exit(1);
}

#[cfg(not(feature = "blake2b-320"))]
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
        Some("keyplan") => {
            // `lean_plan keyplan <verifier key> <jobs.tsv>`: design B's key-path plan (the lean
            // parts) against the full verifier plan, both under the strict release key, on every
            // statement and (LP_FAULTS != 0) its faults; with LAMBDA_DESIGNB_KEY set and
            // LP_ROWS=1, level 1's rows by chip by the count pass and by the walk (a build with the
            // design B features only: refused here, before any job, in another).
            let rows_on = std::env::var("LP_ROWS").is_ok_and(|v| v == "1");
            if rows_on && let Err(why) = lean_plan::key_rows_have_the_walk() {
                eprintln!("lean_plan keyplan: {why}");
                std::process::exit(1);
            }
            let vk_bytes = std::fs::read(&args[2]).expect("the verifier key reads");
            let vk = lambda_vm_prover::lfm::verifier_key::VerifierKey::from_bytes(&vk_bytes)
                .expect("a verifier key");
            let jobs = std::fs::read_to_string(&args[3]).expect("jobs");
            let faults_on = std::env::var("LP_FAULTS").map_or(true, |v| v != "0");
            let (mut agree, mut disagree, mut fault_agree, mut fault_disagree) = (0, 0, 0, 0);
            let (mut rows_equal, mut rows_differ) = (0, 0);
            let (mut today_ms, mut lean_ms) = (Vec::new(), Vec::new());
            let mut elfs: HashMap<String, Vec<u8>> = HashMap::new();
            for line in jobs.lines().filter(|l| !l.trim().is_empty()) {
                let f: Vec<&str> = line.split('\t').collect();
                let (b, elf_path, proof) = (f[0], f[1], f[2]);
                let elf = elfs
                    .entry(elf_path.to_string())
                    .or_insert_with(|| std::fs::read(elf_path).expect("the ELF reads"))
                    .clone();
                let bytes = std::fs::read(proof).expect("the proof reads");
                let st = lean_plan::statement_of_published(&bytes).expect("a statement");
                let (today, lean, diffs, ts, ls) =
                    lean_plan::compare_key_plans(&elf, st.view(), &vk);
                let ok = today.is_ok() == lean.is_ok() && diffs.is_empty();
                if ok {
                    agree += 1;
                } else {
                    disagree += 1;
                }
                if today.is_ok() {
                    today_ms.push(ts * 1e3);
                    lean_ms.push(ls * 1e3);
                }
                println!(
                    "KEYPLAN {b} {} today {} lean {} diffs {:?} today_ms {:.1} lean_ms {:.1}",
                    if ok { "AGREE" } else { "DISAGREE" },
                    today
                        .as_ref()
                        .map_or_else(|e| format!("REFUSE({e})"), |_| "ok".into()),
                    lean.as_ref()
                        .map_or_else(|e| format!("REFUSE({e})"), |_| "ok".into()),
                    diffs,
                    ts * 1e3,
                    ls * 1e3
                );
                if rows_on {
                    match lean_plan::compare_key_rows(&elf, st.view(), &vk) {
                        Ok((count, walk, cs, ws)) => {
                            if count == walk {
                                rows_equal += 1;
                            } else {
                                rows_differ += 1;
                            }
                            println!(
                                "  ROWS {b} {} count {count:?} walk {walk:?} count_ms {:.1} walk_ms {:.1}",
                                if count == walk { "EQUAL" } else { "DIFFER" },
                                cs * 1e3,
                                ws * 1e3
                            );
                        }
                        Err(e) => println!("  ROWS {b} ERROR {e}"),
                    }
                }
                if faults_on {
                    for (name, m) in lean_plan::faults(&st) {
                        let (today, lean, diffs, _, _) =
                            lean_plan::compare_key_plans(&elf, m.view(), &vk);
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
            let q = |v: &mut Vec<f64>, p: f64| {
                v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                v.get(((v.len() as f64 - 1.0) * p).round() as usize)
                    .copied()
                    .unwrap_or(f64::NAN)
            };
            println!(
                "SUMMARY keyplan statements agree {agree} disagree {disagree} | faults agree {fault_agree} disagree {fault_disagree} | rows equal {rows_equal} differ {rows_differ} | today ms p50 {:.1} max {:.1} | lean ms p50 {:.1} max {:.1} over {}",
                q(&mut today_ms, 0.5),
                q(&mut today_ms, 1.0),
                q(&mut lean_ms, 0.5),
                q(&mut lean_ms, 1.0),
                lean_ms.len()
            );
        }
        Some("tierkey") => {
            // `lean_plan tierkey <verifier key> <jobs.tsv> <keys out>`: design B change U census;
            // each statement's level-1 tier key (hashed; the key texts once each to <keys out>).
            use std::hash::{Hash, Hasher};
            let vk_bytes = std::fs::read(&args[2]).expect("the verifier key reads");
            let vk = lambda_vm_prover::lfm::verifier_key::VerifierKey::from_bytes(&vk_bytes)
                .expect("a verifier key");
            let jobs = std::fs::read_to_string(&args[3]).expect("jobs");
            let mut keys: HashMap<u64, String> = HashMap::new();
            let mut elfs: HashMap<String, Vec<u8>> = HashMap::new();
            for line in jobs.lines().filter(|l| !l.trim().is_empty()) {
                let f: Vec<&str> = line.split('\t').collect();
                let (b, elf_path, proof) = (f[0], f[1], f[2]);
                let elf = elfs
                    .entry(elf_path.to_string())
                    .or_insert_with(|| std::fs::read(elf_path).expect("the ELF reads"))
                    .clone();
                let bytes = std::fs::read(proof).expect("the proof reads");
                let st = match lean_plan::statement_of_published(&bytes) {
                    Ok(st) => st,
                    Err(e) => {
                        println!("TIER {b} ERROR statement {e}");
                        continue;
                    }
                };
                match lean_plan::tier_key_census(&elf, st.view(), &vk, false) {
                    Ok((key, id, totals, _, s)) => {
                        let mut h = std::collections::hash_map::DefaultHasher::new();
                        key.hash(&mut h);
                        let k = h.finish();
                        keys.entry(k).or_insert(key);
                        println!(
                            "TIER {b} {k:016x} id {} s {s:.3} rows {totals:?}",
                            id.iter()
                                .take(8)
                                .map(|x| format!("{x:02x}"))
                                .collect::<String>()
                        );
                    }
                    Err(e) => println!("TIER {b} ERROR {e}"),
                }
            }
            let mut out = String::new();
            for (k, v) in &keys {
                out.push_str(&format!("{k:016x}\t{v}\n"));
            }
            std::fs::write(&args[4], out).expect("keys out");
            println!("SUMMARY tierkey distinct {}", keys.len());
        }
        Some("tierbuild") => {
            // `lean_plan tierbuild <verifier key> <jobs.tsv> <compression> <out>`: design B change
            // U's tier file over every statement (a change-U build, feature designb-v3).
            let vk_bytes = std::fs::read(&args[2]).expect("the verifier key reads");
            let vk = lambda_vm_prover::lfm::verifier_key::VerifierKey::from_bytes(&vk_bytes)
                .expect("a verifier key");
            let jobs = std::fs::read_to_string(&args[3]).expect("jobs");
            let code: u8 = args[4].parse().expect("a compression code");
            let mut builder = lean_plan::TierBuilder::new(code).expect("a tier builder");
            let mut elfs: HashMap<String, Vec<u8>> = HashMap::new();
            let mut failed = 0usize;
            // TIER_SHARD=i/n: the statements (or the ceiling candidates) of index i mod n.
            let shard: (usize, usize) = std::env::var("TIER_SHARD")
                .ok()
                .and_then(|v| {
                    let (a, b) = v.split_once('/')?;
                    Some((a.parse().ok()?, b.parse().ok()?))
                })
                .unwrap_or((0, 1));
            // TIER_CEIL=<rungs>: the ceilings pass (every statement's rows read, only the ceiling
            // candidates of this shard built).
            let ceil: Option<u32> = std::env::var("TIER_CEIL").ok().and_then(|v| v.parse().ok());
            for (k, line) in jobs.lines().filter(|l| !l.trim().is_empty()).enumerate() {
                if ceil.is_none() && k % shard.1.max(1) != shard.0 {
                    continue;
                }
                let f: Vec<&str> = line.split('\t').collect();
                let (b, elf_path, proof) = (f[0], f[1], f[2]);
                let elf = elfs
                    .entry(elf_path.to_string())
                    .or_insert_with(|| std::fs::read(elf_path).expect("the ELF reads"))
                    .clone();
                let bytes = std::fs::read(proof).expect("the proof reads");
                let st = match lean_plan::statement_of_published(&bytes) {
                    Ok(st) => st,
                    Err(e) => {
                        failed += 1;
                        println!("TIERBUILD {b} ERROR statement {e}");
                        continue;
                    }
                };
                if ceil.is_some() {
                    if let Err(e) = builder.add_totals_only(&elf, st.view(), &vk) {
                        failed += 1;
                        println!("TIERBUILD {b} ERROR {e}");
                    }
                    continue;
                }
                match builder.add(&elf, st.view(), &vk) {
                    Ok((new, rows, s)) => println!(
                        "TIERBUILD {b} {} rows {rows} s {s:.3} entries {}",
                        if new { "NEW" } else { "seen" },
                        builder.len()
                    ),
                    Err(e) => {
                        failed += 1;
                        println!("TIERBUILD {b} ERROR {e}");
                    }
                }
            }
            let observed = builder.len();
            if let Some(rungs) = ceil {
                let (candidates, ceilings) = builder.ceilings(rungs, shard).expect("the ceilings");
                println!(
                    "TIERBUILD ceilings: {candidates} candidates ({rungs} rungs above the maximum), {ceilings} new tiers in shard {shard:?}; observed tiers {observed}"
                );
            }
            let n = builder.len();
            let out = builder.finish().expect("the tier file");
            std::fs::write(&args[5], &out).expect("the tier file writes");
            println!(
                "SUMMARY tierbuild entries {n} bytes {} failed {failed} blake3 {}",
                out.len(),
                blake3::hash(&out).to_hex()
            );
        }
        Some("tierceil") | Some("tiercheck") | Some("tierroom") => {
            // `lean_plan tierceil <verifier key> <jobs.tsv> <compression> <rows> <mode> <index>
            // <out dir>`: design B change U's tiers from level-1 rows alone, anchored on the first
            // job's plan. <rows>: one statement a line, its rows by chip (the tierkey census's
            // `rows [..]`). <mode>: `obs` (each line's rows) or `ceil:<rungs>:<step>` (the
            // componentwise maximum, the rungs above it, every step-th prefix maximum below it).
            // Builds candidate <index> alone (`count` prints how many), one process a tier so a
            // killed build loses only itself: <out dir>/c<index>.tiers when new, c<index>.seen when
            // a seed file (TIER_SEED, comma-separated) or an earlier c*.tiers has its tier.
            // `lean_plan tiercheck <verifier key> <jobs.tsv> <compression> <rows> <mode> all -`:
            // every candidate's tier under LAMBDA_DESIGNB_TIERS: covered (exact or padded) or not.
            let vk_bytes = std::fs::read(&args[2]).expect("the verifier key reads");
            let vk = lambda_vm_prover::lfm::verifier_key::VerifierKey::from_bytes(&vk_bytes)
                .expect("a verifier key");
            let jobs = std::fs::read_to_string(&args[3]).expect("jobs");
            let code: u8 = args[4].parse().expect("a compression code");
            let rows: Vec<[usize; 13]> = std::fs::read_to_string(&args[5])
                .expect("the rows read")
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(|l| {
                    let v: Vec<usize> = l
                        .trim()
                        .trim_start_matches('[')
                        .trim_end_matches(']')
                        .split(',')
                        .map(|x| x.trim().parse().expect("a row count"))
                        .collect();
                    v.try_into().expect("13 chips a line")
                })
                .collect();
            let candidates = match args[6].as_str() {
                "obs" => rows.clone(),
                m => {
                    let p: Vec<&str> = m.split(':').collect();
                    assert!(
                        p.len() == 3 && p[0] == "ceil",
                        "mode obs or ceil:<rungs>:<step>"
                    );
                    lean_plan::TierBuilder::ceiling_candidates(
                        &rows,
                        p[1].parse().expect("rungs"),
                        p[2].parse().expect("step"),
                    )
                }
            };
            if args[7] == "count" {
                println!("CANDIDATES {}", candidates.len());
                return;
            }
            let first = jobs.lines().find(|l| !l.trim().is_empty()).expect("a job");
            let f: Vec<&str> = first.split('\t').collect();
            let elf = std::fs::read(f[1]).expect("the ELF reads");
            let bytes = std::fs::read(f[2]).expect("the proof reads");
            let st = lean_plan::statement_of_published(&bytes).expect("a statement");
            let mut builder = lean_plan::TierBuilder::new(code).expect("a tier builder");
            builder
                .anchor_on(&elf, st.view(), &vk)
                .expect("the anchor's plan");
            // `lean_plan tierroom <verifier key> <jobs.tsv> <compression> <rows> <mode> all -`: the
            // rows each candidate's own tier holds by group of tables, nothing built.
            if args[1] == "tierroom" {
                for c in &candidates {
                    println!("{:?}", builder.room_of(*c).expect("a tier"));
                }
                return;
            }
            if args[1] == "tiercheck" {
                let (mut ok, mut refused) = (0usize, 0usize);
                for (i, c) in candidates.iter().enumerate() {
                    match builder.covered_rows(*c) {
                        Ok(r) => {
                            ok += 1;
                            eprintln!(
                                "TIERCHECK {i} covered tier rows {r} rows {}",
                                c.iter().sum::<usize>()
                            );
                        }
                        Err(e) => {
                            refused += 1;
                            eprintln!("TIERCHECK {i} REFUSED {e}");
                        }
                    }
                }
                eprintln!("SUMMARY tiercheck covered {ok} refused {refused}");
                return;
            }
            let index: usize = args[7].parse().expect("an index");
            let c = *candidates.get(index).expect("the index is a candidate");
            let dir = std::path::Path::new(&args[8]);
            std::fs::create_dir_all(dir).expect("the out dir");
            let mut seeds: Vec<std::path::PathBuf> = std::env::var("TIER_SEED")
                .map(|s| s.split(',').map(Into::into).collect())
                .unwrap_or_default();
            for e in std::fs::read_dir(dir).expect("the out dir reads").flatten() {
                if e.path().extension().is_some_and(|x| x == "tiers") {
                    seeds.push(e.path());
                }
            }
            for s in &seeds {
                builder
                    .seed(&std::fs::read(s).expect("a seed reads"))
                    .expect("a seed tier file");
            }
            let t = std::time::Instant::now();
            match builder.build_one(c) {
                Ok(Some((tier_rows, file))) => {
                    let tmp = dir.join(format!("c{index}.tiers.tmp"));
                    std::fs::write(&tmp, &file).expect("writes");
                    std::fs::rename(&tmp, dir.join(format!("c{index}.tiers"))).expect("renames");
                    println!(
                        "TIERCEIL {index} NEW tier rows {tier_rows} rows {} s {:.1}",
                        c.iter().sum::<usize>(),
                        t.elapsed().as_secs_f64()
                    );
                }
                Ok(None) => {
                    std::fs::write(dir.join(format!("c{index}.seen")), b"").expect("writes");
                    println!("TIERCEIL {index} seen");
                }
                Err(e) => {
                    std::fs::write(dir.join(format!("c{index}.err")), e.as_bytes())
                        .expect("writes");
                    println!("TIERCEIL {index} ERROR {e}");
                }
            }
        }
        Some("tiertamper") => {
            // `lean_plan tiertamper <verifier key> <elf> <proof> <tiers in> <mode> <out>`: the refusal
            // tests' tier files (compression 4).
            let vk_bytes = std::fs::read(&args[2]).expect("the verifier key reads");
            let vk = lambda_vm_prover::lfm::verifier_key::VerifierKey::from_bytes(&vk_bytes)
                .expect("a verifier key");
            let elf = std::fs::read(&args[3]).expect("the ELF reads");
            let bytes = std::fs::read(&args[4]).expect("the proof reads");
            let st = lean_plan::statement_of_published(&bytes).expect("a statement");
            let file = std::fs::read(&args[5]).expect("the tier file reads");
            let out = lean_plan::tier_tamper(&elf, st.view(), &vk, &file, &args[6], 4)
                .expect("the tampered file");
            std::fs::write(&args[7], &out).expect("writes");
            println!("TIERTAMPER {} -> {} bytes", args[6], out.len());
        }
        Some("tierrebuild") => {
            // `lean_plan tierrebuild <verifier key> <elf> <proof> <compression> <tier file> <out dir>
            // <i/n> [W list]`: every entry of index i mod n of a tier file (one card's, a range file,
            // or design W's range file with its W list) rebuilt under this build's chain rule from its
            // key, anchored on the proof's statement (any version): <out dir>/e<index>.tiers each
            // (one that exists is kept if its rule and key are the entry's, refused otherwise). Only
            // the last level may move.
            let vk = lambda_vm_prover::lfm::verifier_key::VerifierKey::from_bytes(
                &std::fs::read(&args[2]).expect("the verifier key reads"),
            )
            .expect("a verifier key");
            let elf = std::fs::read(&args[3]).expect("the ELF reads");
            let st = lean_plan::statement_of_published(
                &std::fs::read(&args[4]).expect("the proof reads"),
            )
            .expect("a statement");
            let code: u8 = args[5].parse().expect("a compression code");
            let file = std::fs::read(&args[6]).expect("the tier file reads");
            let dir = std::path::Path::new(&args[7]);
            std::fs::create_dir_all(dir).expect("the out dir");
            let (i, n) = args[8].split_once('/').expect("i/n");
            let (i, n): (usize, usize) = (i.parse().expect("i"), n.parse().expect("n"));
            let w_list = args
                .get(9)
                .map(|p| std::fs::read(p).expect("the W list reads"));
            let mut builder = lean_plan::TierBuilder::new(code).expect("a tier builder");
            let entries = builder.seed(&file).expect("the tier file");
            builder
                .anchor_on(&elf, st.view(), &vk)
                .expect("the anchor's plan");
            let mut failed = 0usize;
            for index in (i..entries).step_by(n.max(1)) {
                let path = dir.join(format!("e{index}.tiers"));
                if path.exists() {
                    let done = std::fs::read(&path).expect("the leftover reads");
                    match builder.check_rebuilt(&file, index, w_list.as_deref(), &done) {
                        Ok(line) => println!("LEFTOVER {index} {line} (its roots not built again)"),
                        Err(e) => {
                            failed += 1;
                            println!("TIERREBUILD {index} ERROR {e}");
                        }
                    }
                    continue;
                }
                let t = std::time::Instant::now();
                match builder.rebuild_entry(&file, index, w_list.as_deref()) {
                    Ok((line, out)) => {
                        let tmp = dir.join(format!("e{index}.tmp"));
                        std::fs::write(&tmp, &out).expect("writes");
                        std::fs::rename(&tmp, &path).expect("renames");
                        println!(
                            "TIERREBUILD {index} {line} s {:.1}",
                            t.elapsed().as_secs_f64()
                        );
                    }
                    Err(e) => {
                        failed += 1;
                        println!("TIERREBUILD {index} ERROR {e}");
                    }
                }
            }
            println!("SUMMARY tierrebuild shard {i}/{n} of {entries} entries, failed {failed}");
            std::process::exit(i32::from(failed != 0));
        }
        Some("keypin") => {
            // `lean_plan keypin <key in> <tier file> <key out>`: the verifier key pinning the tier
            // file (design B change U, a version-4 key; a macro pin is kept).
            let vk = lambda_vm_prover::lfm::verifier_key::VerifierKey::from_bytes(
                &std::fs::read(&args[2]).expect("the key reads"),
            )
            .expect("a verifier key");
            let tiers = std::fs::read(&args[3]).expect("the tier file reads");
            let out = vk
                .with_designb_tiers(*blake3::hash(&tiers).as_bytes())
                .to_bytes();
            std::fs::write(&args[4], &out).expect("the key writes");
            println!(
                "KEYPIN tiers {} -> key {} bytes, blake3 {}",
                blake3::hash(&tiers).to_hex(),
                out.len(),
                blake3::hash(&out).to_hex()
            );
        }
        Some(cmd @ ("rangetier" | "wrangetier")) => {
            // `lean_plan rangetier <verifier key> <elf> <out> <range proof>...`: design B change U's
            // RANGE tier file (two cards: the chain above each proof's join, keyed by the join's
            // tier; a change-U build, feature designb-v3). `wrangetier`, same arguments: design W's
            // range tier file and its W list (`<out>.wlist`), from U or W range files.
            let w = cmd == "wrangetier";
            let vk = lambda_vm_prover::lfm::verifier_key::VerifierKey::from_bytes(
                &std::fs::read(&args[2]).expect("the verifier key reads"),
            )
            .expect("a verifier key");
            let elf = std::fs::read(&args[3]).expect("the ELF reads");
            if args.len() < 6 {
                eprintln!("rangetier: no range proof given");
                std::process::exit(2);
            }
            let proofs: Vec<Vec<u8>> = args[5..]
                .iter()
                .map(|p| {
                    std::fs::read(p).unwrap_or_else(|e| {
                        eprintln!("rangetier: the range proof {p}: {e}");
                        std::process::exit(2)
                    })
                })
                .collect();
            let built = if w {
                lean_plan::w_range_tier_build(&elf, &proofs, &vk, None)
            } else {
                lean_plan::range_tier_build(&elf, &proofs, &vk)
            };
            let (out, lines) = built.unwrap_or_else(|e| {
                eprintln!("{cmd}: {e}");
                std::process::exit(1)
            });
            for (p, l) in args[5..].iter().zip(&lines) {
                println!("RANGETIER {p} {l}");
            }
            // Design W: the W list after the range tier file, its length last; written beside it
            // (`<out>.wlist`).
            let out = if w {
                let (body, n) = out.split_at(out.len() - 8);
                let n = u64::from_le_bytes(n.try_into().expect("8 bytes")) as usize;
                let (range, list) = body.split_at(body.len() - n);
                std::fs::write(format!("{}.wlist", args[4]), list).expect("the W list writes");
                println!(
                    "W LIST {} bytes, blake3 {}",
                    list.len(),
                    blake3::hash(list).to_hex()
                );
                range.to_vec()
            } else {
                out
            };
            std::fs::write(&args[4], &out).expect("the range tier file writes");
            println!(
                "SUMMARY rangetier proofs {} bytes {} blake3 {}",
                proofs.len(),
                out.len(),
                blake3::hash(&out).to_hex()
            );
        }
        Some("wrangetierrows") => {
            // `lean_plan wrangetierrows <verifier key> <elf> <out> <topology> <anchor input>
            // <rows file> <rungs> <step> <files|bits> <range proof>...`: `wrangetier` with the W
            // list's leaves
            // also built from rows (the release census's leaves, one a line: the corpus census's
            // `leaf<k>=` value or 13 rows by chip) on the anchor block's plan, and the ceiling
            // tiers above them (one-card U's rule: the componentwise maximum, <rungs> rungs of
            // 2^(1/4) above it, every <step>-th prefix maximum below it, 0 or 1 every one). <files>:
            // the range files' leaves are listed too; <bits>: they give the plan bits only (a test
            // release whose list is the rows' alone). Writes <out> and <out>.wlist.
            let vk = lambda_vm_prover::lfm::verifier_key::VerifierKey::from_bytes(
                &std::fs::read(&args[2]).expect("the verifier key reads"),
            )
            .expect("a verifier key");
            let elf = std::fs::read(&args[3]).expect("the ELF reads");
            let anchor = std::fs::read(&args[6]).expect("the anchor input reads");
            let lines = std::fs::read_to_string(&args[7]).expect("the rows file reads");
            let rows = lean_plan::WRows {
                anchor: &anchor,
                topology: std::path::Path::new(&args[5]),
                lines: &lines,
                rungs: args[8].parse().expect("rungs"),
                step: args[9].parse().expect("step"),
                files_leaves: match args[10].as_str() {
                    "files" => true,
                    "bits" => false,
                    m => panic!("<files|bits>, not {m}"),
                },
            };
            if args.len() < 12 {
                eprintln!("wrangetierrows: no range proof given (the plan bits and leaf count)");
                std::process::exit(2);
            }
            let proofs: Vec<Vec<u8>> = args[11..]
                .iter()
                .map(|p| std::fs::read(p).expect("the range proof reads"))
                .collect();
            let t = std::time::Instant::now();
            let (out, lines) = lean_plan::w_range_tier_build(&elf, &proofs, &vk, Some(&rows))
                .unwrap_or_else(|e| {
                    eprintln!("wrangetierrows: {e}");
                    std::process::exit(1)
                });
            for (p, l) in args[11..].iter().zip(&lines) {
                println!("RANGETIER {p} {l}");
            }
            let (body, n) = out.split_at(out.len() - 8);
            let n = u64::from_le_bytes(n.try_into().expect("8 bytes")) as usize;
            let (range, list) = body.split_at(body.len() - n);
            std::fs::write(format!("{}.wlist", args[4]), list).expect("the W list writes");
            std::fs::write(&args[4], range).expect("the range tier file writes");
            println!(
                "SUMMARY wrangetierrows list {} bytes blake3 {} range file {} bytes blake3 {} in {:.1} s",
                list.len(),
                blake3::hash(list).to_hex(),
                range.len(),
                blake3::hash(range).to_hex(),
                t.elapsed().as_secs_f64()
            );
        }
        Some("wlistcheck") => {
            // `lean_plan wlistcheck <W list>`: each entry's check as the verifier runs it on a
            // used entry (its wrap identity rebuilt from its shape and roots), timed.
            let list = std::fs::read(&args[2]).expect("the W list reads");
            let times = lean_plan::w_list_check_times(&list).unwrap_or_else(|e| {
                eprintln!("wlistcheck: {e}");
                std::process::exit(1)
            });
            let mut s: Vec<f64> = times.iter().map(|t| t.1 * 1e3).collect();
            s.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!(
                "WLISTCHECK entries {} ms min {:.3} median {:.3} max {:.3} (wrap tier rows {}..{})",
                s.len(),
                s[0],
                s[s.len() / 2],
                s[s.len() - 1],
                times.iter().map(|t| t.0).min().unwrap_or(0),
                times.iter().map(|t| t.0).max().unwrap_or(0)
            );
        }
        Some("wleaftiers") => {
            // `lean_plan wleaftiers <verifier key> <elf> <topology> <anchor input> <rows file>`:
            // each rows line's range leaf tier on the anchor's plan (design W's coverage census
            // of built ceilings; nothing built above the leaf).
            let vk = lambda_vm_prover::lfm::verifier_key::VerifierKey::from_bytes(
                &std::fs::read(&args[2]).expect("the verifier key reads"),
            )
            .expect("a verifier key");
            let elf = std::fs::read(&args[3]).expect("the ELF reads");
            let anchor = std::fs::read(&args[5]).expect("the anchor input reads");
            let lines = std::fs::read_to_string(&args[6]).expect("the rows file reads");
            let out = lean_plan::w_leaf_tiers_of_rows(
                &elf,
                &vk,
                &anchor,
                std::path::Path::new(&args[4]),
                &lines,
            )
            .unwrap_or_else(|e| {
                eprintln!("wleaftiers: {e}");
                std::process::exit(1)
            });
            for (i, r) in out.iter().enumerate() {
                match r {
                    Ok((rows, hex)) => println!("WLEAFTIER {i} tier_rows={rows} tier={hex}"),
                    Err(e) => println!("WLEAFTIER {i} ERROR {e}"),
                }
            }
        }
        Some("rangecensus") => {
            // `lean_plan rangecensus <verifier key> <elf> <topology> <compression> <input>...`:
            // design B change U on two cards, each block's cut, leaves and range join tier under
            // the release topology, nothing proved (a change-U build, feature designb-v3).
            let vk = lambda_vm_prover::lfm::verifier_key::VerifierKey::from_bytes(
                &std::fs::read(&args[2]).expect("the verifier key reads"),
            )
            .expect("a verifier key");
            let args = &args[1..];
            let elf = std::fs::read(&args[2]).expect("the ELF reads");
            let topology = std::path::Path::new(&args[3]);
            let code: u8 = args[4].parse().expect("a compression code");
            for input in &args[5..] {
                let t = std::time::Instant::now();
                let line = std::fs::read(input)
                    .map_err(|e| e.to_string())
                    .and_then(|bytes| {
                        lean_plan::range_census_line(&elf, &bytes, topology, code, &vk)
                    });
                match line {
                    Ok(l) => println!("RANGECENSUS {input} {l} s={:.2}", t.elapsed().as_secs_f64()),
                    Err(e) => println!("RANGECENSUS {input} ERROR {e}"),
                }
            }
        }
        Some("rangeceilrows") => {
            // `lean_plan rangeceilrows <rungs> <step> <rows file>`: the ceiling candidates (rows by
            // chip, one a line) of the join rows in <rows file> (one `a,b,..` a line).
            let rows = read_rows(&args[4]);
            for c in lean_plan::TierBuilder::ceiling_candidates(
                &rows,
                args[2].parse().expect("rungs"),
                args[3].parse().expect("step"),
            ) {
                println!(
                    "{}",
                    c.iter()
                        .map(|x| x.to_string())
                        .collect::<Vec<_>>()
                        .join(",")
                );
            }
        }
        Some("rangerows") => {
            // `lean_plan rangerows <verifier key> <elf> <topology> <anchor input> <compression>
            // <leaves> <rows file> all -`: each line's join tier on the anchor's plan, under
            // LAMBDA_DESIGNB_RANGE_TIERS when set (covered or refused). `... <index> <out dir>`:
            // line <index>'s chain built, a one-entry range tier file <out dir>/c<index>.tiers.
            let vk = lambda_vm_prover::lfm::verifier_key::VerifierKey::from_bytes(
                &std::fs::read(&args[2]).expect("the verifier key reads"),
            )
            .expect("a verifier key");
            let args = &args[1..];
            let elf = std::fs::read(&args[2]).expect("the ELF reads");
            let topology = std::path::Path::new(&args[3]);
            let anchor = std::fs::read(&args[4]).expect("the anchor input reads");
            let code: u8 = args[5].parse().expect("a compression code");
            let leaves: usize = args[6].parse().expect("a leaf count");
            let rows = read_rows(&args[7]);
            let one = |i: usize, chain: bool| {
                lean_plan::range_join_tier_of_rows(
                    &elf, &anchor, topology, code, rows[i], leaves, chain, &vk,
                )
            };
            if args[8] == "all" {
                for i in 0..rows.len() {
                    match one(i, false) {
                        Ok((r, hex, _)) => println!("RANGEROWS {i} tier_rows={r} tier={hex}"),
                        Err(e) => println!("RANGEROWS {i} REFUSED {e}"),
                    }
                }
                return;
            }
            let i: usize = args[8].parse().expect("an index");
            let t = std::time::Instant::now();
            match one(i, true) {
                Ok((r, _, Some(file))) => {
                    let dir = std::path::Path::new(&args[9]);
                    std::fs::create_dir_all(dir).expect("the out dir");
                    std::fs::write(dir.join(format!("c{i}.tiers")), &file).expect("writes");
                    println!(
                        "RANGECEIL {i} tier_rows={r} s={:.1}",
                        t.elapsed().as_secs_f64()
                    );
                }
                Ok(_) => println!("RANGECEIL {i} ERROR no chain"),
                Err(e) => println!("RANGECEIL {i} ERROR {e}"),
            }
        }
        Some("rangecovfile") => {
            // `lean_plan rangecovfile <compression> <leaves> <out> <tier hex file>`: a COVERAGE-ONLY
            // range tier file (placeholder chains; never pinned) for the census's cover check.
            let tiers: Vec<String> = std::fs::read_to_string(&args[5])
                .expect("the tiers read")
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(String::from)
                .collect();
            let out = lean_plan::range_coverage_file(
                &tiers,
                args[3].parse().expect("a leaf count"),
                args[2].parse().expect("a compression code"),
            )
            .expect("the coverage file");
            std::fs::write(&args[4], &out).expect("writes");
            println!("RANGECOVFILE tiers {} bytes {}", tiers.len(), out.len());
        }
        Some("rangetamper") => {
            // `lean_plan rangetamper <verifier key> <elf> <range proof> <range tiers in> <mode> <out>`.
            let vk = lambda_vm_prover::lfm::verifier_key::VerifierKey::from_bytes(
                &std::fs::read(&args[2]).expect("the verifier key reads"),
            )
            .expect("a verifier key");
            let elf = std::fs::read(&args[3]).expect("the ELF reads");
            let proof = std::fs::read(&args[4]).expect("the proof reads");
            let file = std::fs::read(&args[5]).expect("the range tier file reads");
            let out = lean_plan::range_tier_tamper(&elf, &proof, &vk, &file, &args[6])
                .expect("the tampered file");
            std::fs::write(&args[7], &out).expect("writes");
            println!("RANGETAMPER {} -> {} bytes", args[6], out.len());
        }
        Some("wlisttamper") => {
            // `lean_plan wlisttamper <key> <elf> <proof> <W list> <range tier file> <mode> <out>`:
            // design W's refusal fixtures (`<out>.wlist`, `<out>.tiers`; modes id, root, swap).
            let vk = lambda_vm_prover::lfm::verifier_key::VerifierKey::from_bytes(
                &std::fs::read(&args[2]).expect("the verifier key reads"),
            )
            .expect("a verifier key");
            let read = |i: usize| std::fs::read(&args[i]).expect("an input reads");
            let (list, range) =
                lean_plan::w_list_tamper(&read(3), &read(4), &vk, &read(5), &read(6), &args[7])
                    .unwrap_or_else(|e| {
                        eprintln!("wlisttamper: {e}");
                        std::process::exit(1)
                    });
            std::fs::write(format!("{}.wlist", args[8]), list).expect("the list writes");
            std::fs::write(format!("{}.tiers", args[8]), range).expect("the range file writes");
            println!(
                "WLISTTAMPER {} -> {}.wlist / {}.tiers",
                args[7], args[8], args[8]
            );
        }
        Some("rangepin") => {
            // `lean_plan rangepin <key in> <range tier file> <key out>`: the verifier key pinning
            // the range tier file too (a version-5 key; its other pins kept).
            let vk = lambda_vm_prover::lfm::verifier_key::VerifierKey::from_bytes(
                &std::fs::read(&args[2]).expect("the key reads"),
            )
            .expect("a verifier key");
            let tiers = std::fs::read(&args[3]).expect("the range tier file reads");
            let out = vk
                .with_designb_range_tiers(*blake3::hash(&tiers).as_bytes())
                .to_bytes();
            std::fs::write(&args[4], &out).expect("the key writes");
            println!(
                "RANGEPIN range tiers {} -> key {} bytes, blake3 {}",
                blake3::hash(&tiers).to_hex(),
                out.len(),
                blake3::hash(&out).to_hex()
            );
        }
        Some("rompin") => {
            // `lean_plan rompin <key in> <ROM file> <key out>`: the verifier key pinning the design
            // B level-1 ROM file's index digest (`LAMBDA_DESIGNB_KEY`, `DBROM005`, a version-6 key;
            // its other pins kept).
            let vk = lambda_vm_prover::lfm::verifier_key::VerifierKey::from_bytes(
                &std::fs::read(&args[2]).expect("the key reads"),
            )
            .expect("a verifier key");
            let rom = std::fs::read(&args[3]).expect("the ROM file reads");
            let pin = lambda_vm_prover::lfm::kc_release::designb_rom_pin(&rom)
                .expect("a DBROM005 ROM file");
            let out = vk.with_designb_rom(pin).to_bytes();
            std::fs::write(&args[4], &out).expect("the key writes");
            println!(
                "ROMPIN rom index digest {} -> key {} bytes, blake3 {}",
                pin.iter().map(|b| format!("{b:02x}")).collect::<String>(),
                out.len(),
                blake3::hash(&out).to_hex()
            );
        }
        Some("kcbundle") => {
            // `lean_plan kcbundle <key> <elf> <out> <proof>...` (built with `--features
            // designb-v3`; the design B environment set as for a verify: LAMBDA_DESIGNB_KEY,
            // LAMBDA_DESIGNB_MACROS, and the tier files for change-U proofs): the K / C bundle of
            // the census proofs, made by this build's classifier (kcsound stage 3).
            let vk = lambda_vm_prover::lfm::verifier_key::VerifierKey::from_bytes(
                &std::fs::read(&args[2]).expect("the key reads"),
            )
            .expect("a verifier key");
            let elf = std::fs::read(&args[3]).expect("the ELF reads");
            let proofs: Vec<Vec<u8>> = args[5..]
                .iter()
                .map(|p| std::fs::read(p).expect("a proof reads"))
                .collect();
            let (out, line) =
                lambda_vm_prover::lfm::kc_release::kc_bundle_of_proofs(&elf, &vk, &proofs)
                    .expect("the K / C bundle");
            std::fs::write(&args[4], &out).expect("the bundle writes");
            println!("{line}");
        }
        Some("kcpin") => {
            // `lean_plan kcpin <key in> <bundle> <key out>`: the verifier key pinning the design B
            // K / C bundle (`LAMBDA_DESIGNB_KC_BUNDLE`, a version-7 key; its other pins kept).
            let vk = lambda_vm_prover::lfm::verifier_key::VerifierKey::from_bytes(
                &std::fs::read(&args[2]).expect("the key reads"),
            )
            .expect("a verifier key");
            let bundle = std::fs::read(&args[3]).expect("the bundle reads");
            let out = vk
                .with_designb_kc_bundle(*blake3::hash(&bundle).as_bytes())
                .to_bytes();
            std::fs::write(&args[4], &out).expect("the key writes");
            println!(
                "KCPIN bundle {} -> key {} bytes, blake3 {}",
                blake3::hash(&bundle).to_hex(),
                out.len(),
                blake3::hash(&out).to_hex()
            );
        }
        #[cfg(feature = "designb-v3")]
        Some("ladder") => {
            // `lean_plan ladder <elf> <compression> <index|count> <out file>`: entry <index> of the VM's
            // own tier file (`lfm/ladder.rs`), a tier file of that one entry; `count` prints how many
            // there are, the smallest first. A process an entry, then `tiermerge <file> new <entries>`.
            // Any program that runs on no input serves as <elf>: no entry depends on it. A size the format
            // refuses at this compression ends with its refusal and no file. A tier file named in the
            // environment would give the sizes its shapes, so none may be.
            if std::env::var_os("LAMBDA_DESIGNB_TIERS").is_some() {
                eprintln!(
                    "LADDER: unset LAMBDA_DESIGNB_TIERS: the sizes are this source's: refused"
                );
                std::process::exit(2);
            }
            let elf = std::fs::read(&args[2]).expect("the ELF reads");
            let code: u8 = args[3].parse().expect("a compression code");
            let mut builder = lean_plan::TierBuilder::new(code).expect("a tier builder");
            builder.anchor_on_run(&elf).expect("the program runs");
            let sizes = builder.ladder().expect("the sizes");
            if args[4] == "count" {
                println!("LADDER {}", sizes.len());
                return;
            }
            let (rows, size) = sizes[args[4].parse::<usize>().expect("an index")];
            let t = std::time::Instant::now();
            let (built, file) = match builder.build_one(size) {
                Ok(entry) => entry.expect("the first entry"),
                Err(e) => {
                    eprintln!("LADDER {}: no entry of {rows} rows: {e}", args[4]);
                    std::process::exit(1);
                }
            };
            assert_eq!(built, rows);
            std::fs::write(&args[5], &file).expect("the entry writes");
            println!(
                "LADDER {} rows {rows} in {:.1}s of level-1 rows {size:?}",
                args[4],
                t.elapsed().as_secs_f64()
            );
        }
        #[cfg(feature = "designb-v3")]
        Some("two-cards") => {
            // The VM's own files for two cards (`lfm/ladder.rs`), an entry a process:
            // `lean_plan two-cards wrap <index|count> <out file>`: entry <index> of the list, the smallest
            // first, a list of that one entry; `count` prints how many there are, and their leaves' rows.
            // `lean_plan two-cards pair <list> <index|count> <out file>`: the same of the pair file, from the
            // whole list. A pair whose chain needs a fifth level has no entry: it says so, writes none.
            // Then `tiermerge <file> new <entries>` for each.
            let builder = lean_plan::TwoCardBuilder::new().expect("the sizes");
            let t = std::time::Instant::now();
            let secs = || t.elapsed().as_secs_f64();
            let index = |i: usize| args[i].parse::<usize>().expect("an index");
            match (args[2].as_str(), args.get(4).map(String::as_str)) {
                ("wrap", _) if args[3] == "count" => {
                    let rows = builder.rows();
                    println!("LIST {} rows {rows:?}", rows.len());
                }
                ("wrap", Some(out)) => {
                    let (rows, file) = builder.wrap(index(3)).expect("the wrap builds");
                    std::fs::write(out, &file).expect("the entry writes");
                    println!("WRAP {} rows {rows:?} in {:.1}s", args[3], secs());
                }
                ("pair", Some(at)) => {
                    let list = std::fs::read(&args[3]).expect("the list reads");
                    if at == "count" {
                        let rows = lean_plan::TwoCardBuilder::shape_rows(&list).expect("a list");
                        println!("PAIRS {} rows of the shapes {rows:?}", rows.len().pow(2));
                        return;
                    }
                    let out = args.get(5).expect("an out file");
                    let (rows, file) = builder.pair(&list, index(4)).expect("the pair builds");
                    match file {
                        Some(file) => std::fs::write(out, &file).expect("the entry writes"),
                        None => println!("PAIR {at} LEFT OUT: its chain needs a fifth level"),
                    }
                    println!("PAIR {at} rows {rows:?} in {:.1}s", secs());
                }
                _ => panic!("two-cards wrap <index> <out file> | pair <list> <index> <out file>"),
            }
        }
        Some("tiermerge") => {
            // `lean_plan tiermerge <out> <old file|new> <in>...`: one tier file of shards' files. Of
            // a rebuild (`tierrebuild`): the old file, whose keys the merged one must have, every
            // one and no other; `new`: the shards of a first build.
            let old = (args[3] != "new").then(|| std::fs::read(&args[3]).expect("the old file"));
            let files: Vec<Vec<u8>> = args[4..]
                .iter()
                .map(|p| std::fs::read(p).expect("a tier file reads"))
                .collect();
            let (out, n) = lean_plan::merge_tier_files(&files, old.as_deref()).expect("the merge");
            std::fs::write(&args[2], &out).expect("the merged file writes");
            println!(
                "SUMMARY tiermerge entries {n} bytes {} blake3 {}",
                out.len(),
                blake3::hash(&out).to_hex()
            );
        }
        Some("l2diff") => {
            // `lean_plan l2diff <verifier key> <elf> <proof a> <proof b>`: level 2's programs of
            // two statements, position by position.
            let vk_bytes = std::fs::read(&args[2]).expect("the verifier key reads");
            let vk = lambda_vm_prover::lfm::verifier_key::VerifierKey::from_bytes(&vk_bytes)
                .expect("a verifier key");
            let elf = std::fs::read(&args[3]).expect("the ELF reads");
            let one = |p: &str| {
                let bytes = std::fs::read(p).expect("the proof reads");
                let st = lean_plan::statement_of_published(&bytes).expect("a statement");
                lean_plan::tier_key_census(&elf, st.view(), &vk, true).expect("a tier key")
            };
            let (ka, ida, _, ia, _) = one(&args[4]);
            let (kb, idb, _, ib, _) = one(&args[5]);
            let (ia, ib) = (ia.unwrap(), ib.unwrap());
            println!(
                "L2DIFF keys equal {} ids equal {} instrs {} / {}",
                ka == kb,
                ida == idb,
                ia.len(),
                ib.len()
            );
            let mut diff = 0usize;
            for (i, (x, y)) in ia.iter().zip(ib.iter()).enumerate() {
                if format!("{x:?}") != format!("{y:?}") {
                    diff += 1;
                    if diff <= 12 {
                        println!("  at {i}: {x:?} | {y:?}");
                    }
                }
            }
            println!("SUMMARY l2diff differing instrs {diff}");
        }
        _ => {
            eprintln!("usage: lean_plan profile|lean|keyplan|tierkey|l2diff ...");
            std::process::exit(2);
        }
    }
}

/// Rows by chip, one `a,b,..` (or `[a, b, ..]`) a line.
#[cfg(not(feature = "blake2b-320"))]
fn read_rows(path: &str) -> Vec<[usize; 13]> {
    std::fs::read_to_string(path)
        .expect("the rows read")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let v: Vec<usize> = l
                .trim()
                .trim_start_matches('[')
                .trim_end_matches(']')
                .split(',')
                .map(|x| x.trim().parse().expect("a row count"))
                .collect();
            v.try_into().expect("13 chips a line")
        })
        .collect()
}
