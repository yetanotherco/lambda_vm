//! E-ADMIT probe (measurement only, never merged): times the per-block
//! statement admission an option-C verifier would run instead of deriving
//! level 1 (main's `block_frame`, the prepared roots found by the key, the
//! statement hash), on one thread, and checks `block_frame` refuses page and
//! closer mutants.
//!
//! EKILL_ELF=<elf> EKILL_FILES=<a.proof,b.proof> EKILL_REPS=20 \
//!   RAYON_NUM_THREADS=1 cargo test -p lambda-vm-prover --release \
//!   ekill_admit_probe -- --ignored --nocapture

use std::time::Instant;

use super::levels_file::BlockLevelsFile;
use super::verifier_key::{KeyMode, VerifierKey};
use crate::block_whir::{
    BlockFormat, BlockProgram, BlockStatement, OwnedBlockStatement, block_frame_laps,
    block_statement_bytes,
};

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn ms(s: f64) -> String {
    format!("{:.3}", s * 1e3)
}

fn read_statement(path: &str) -> OwnedBlockStatement {
    let bytes = std::fs::read(path).expect("read proof");
    let (_, file) = if BlockLevelsFile::is_range_published(&bytes) {
        BlockLevelsFile::from_range_published(&bytes, None).expect("range file")
    } else {
        BlockLevelsFile::from_published(&bytes, None).expect("published file")
    };
    file.statement
}

fn frame_ok(
    st: BlockStatement<'_>,
    elf: &[u8],
    parsed: &executor::elf::Elf,
    opts: &crate::ProofOptions,
    format: &BlockFormat,
) -> Result<(), String> {
    block_frame_laps(st, BlockProgram::loaded(elf, parsed), opts, format, None)
        .map(|_| ())
        .map_err(|e| format!("{e:?}"))
}

#[test]
#[ignore = "E-ADMIT measurement probe: needs EKILL_ELF and EKILL_FILES"]
fn ekill_admit_probe() {
    let elf_path = std::env::var("EKILL_ELF").expect("EKILL_ELF");
    let files = std::env::var("EKILL_FILES").expect("EKILL_FILES");
    let reps: usize = std::env::var("EKILL_REPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(20);
    let format = BlockFormat::DEFAULT;
    crate::zf_format::ZfFormat::install(format.zf).expect("install format");
    let opts = super::proof::block_base_options_under(&format.zf);
    let elf = std::fs::read(&elf_path).expect("read elf");
    println!(
        "EKILL rayon threads {}",
        rayon::current_num_threads()
    );

    // Per ELF (cacheable in a key): parse, the verifier key.
    let t = Instant::now();
    let parsed = executor::elf::Elf::load(&elf).expect("elf");
    println!("EKILL per-elf parse_ms {}", ms(t.elapsed().as_secs_f64()));
    let t = Instant::now();
    let key = VerifierKey::from_elf(&elf).expect("key");
    println!(
        "EKILL per-elf key_build_ms {} stacks {}",
        ms(t.elapsed().as_secs_f64()),
        key.stack_count()
    );

    for path in files.split(',').filter(|p| !p.is_empty()) {
        let owned = read_statement(path);
        let st = owned.view();
        let pages: u64 = st.runtime_page_ranges.iter().map(|r| r.count).sum();
        println!(
            "EKILL file {path} tables {} groups {} runtime_ranges {} runtime_pages {pages} private_pages {} calls {}",
            st.table_num_vars.len(),
            st.groups.len(),
            st.runtime_page_ranges.len(),
            st.num_private_input_pages,
            st.call_tables.len(),
        );

        // 1. block_frame by lap, median over reps (first rep warms caches).
        let mut by_lap: std::collections::BTreeMap<&'static str, Vec<f64>> = Default::default();
        let mut totals = Vec::new();
        let mut frame = None;
        for _ in 0..reps {
            let mut laps = Vec::new();
            let t = Instant::now();
            let f = block_frame_laps(
                st,
                BlockProgram::loaded(&elf, &parsed),
                &opts,
                &format,
                Some(&mut laps),
            )
            .expect("frame");
            totals.push(t.elapsed().as_secs_f64());
            for (name, s) in laps {
                by_lap.entry(name).or_default().push(s);
            }
            frame = Some(f);
        }
        let frame = frame.unwrap();
        let laps: Vec<(&str, f64)> = by_lap.into_iter().map(|(n, v)| (n, median(v))).collect();
        println!(
            "EKILL frame total_ms {} laps {}",
            ms(median(totals)),
            laps.iter()
                .map(|(n, s)| format!("{n}={}", ms(*s)))
                .collect::<Vec<_>>()
                .join(" ")
        );

        // 2. The statement hash (bytes + BLAKE3), as the plan's id.
        let elf_digest = frame.decoded.elf_digest();
        let mut hs = Vec::new();
        let mut len = 0;
        for _ in 0..reps {
            let t = Instant::now();
            let bytes = block_statement_bytes(st, &frame.tag, elf_digest, &frame.config);
            let id = crate::statement::elf_digest(&bytes);
            std::hint::black_box(id);
            len = bytes.len();
            hs.push(t.elapsed().as_secs_f64());
        }
        println!("EKILL hash_ms {} statement_bytes {len}", ms(median_or(&hs)));

        // 3. The verifier's plan with the key, by part (frame, local, prepared
        //    roots by key, group costs, receivers, probes).
        let plan_reps = reps.clamp(1, 5);
        let mut parts: Vec<[f64; 6]> = Vec::new();
        let mut plan_tot = Vec::new();
        for _ in 0..plan_reps {
            let t = Instant::now();
            let plan = super::levels::verifier_level_plan_for_ekill(
                &elf,
                &format,
                st,
                KeyMode::Read(&key),
            )
            .expect("plan");
            plan_tot.push(t.elapsed().as_secs_f64());
            parts.push(super::whir_block::take_plan_split().unwrap_or_default());
            drop(plan);
        }
        let part = |i: usize| median(parts.iter().map(|p| p[i]).collect());
        println!(
            "EKILL plan total_ms {} frame {} local {} prepared_by_key {} costs {} receivers {} probes {}",
            ms(median(plan_tot)),
            ms(part(0)),
            ms(part(1)),
            ms(part(2)),
            ms(part(3)),
            ms(part(4)),
            ms(part(5)),
        );
        let lap = |n: &str| laps.iter().find(|(m, _)| *m == n).map_or(0.0, |x| x.1);
        let per_block_all = lap("pages") + lap("airs") + lap("checks") + lap("stacks");
        let per_block_noairs = lap("pages") + lap("checks") + lap("stacks");
        println!(
            "EKILL ADMIT per_block_ms (pages+airs+checks+stacks + prepared_by_key + hash) {} ; without AIR build {} ; per-elf (elf+decode) {}",
            ms(per_block_all + part(2) + median_or(&hs)),
            ms(per_block_noairs + part(2) + median_or(&hs)),
            ms(lap("elf") + lap("decode")),
        );
    }

    // Mutants on the first file: each must be refused by block_frame.
    let first = files.split(',').next().unwrap();
    let base = read_statement(first);
    assert!(frame_ok(base.view(), &elf, &parsed, &opts, &format).is_ok());
    let mut mutants: Vec<(&str, OwnedBlockStatement)> = Vec::new();
    // M1: a duplicated page (the first runtime range stated twice).
    if let Some(r) = base.runtime_page_ranges.first().cloned() {
        let mut m = base.clone();
        m.runtime_page_ranges.insert(0, r);
        mutants.push(("dup runtime page range", m));
        // M1b: one page duplicated inside a range (range grown by one page
        // overlapping the next range's first page) with the heights kept.
        let mut m = base.clone();
        m.runtime_page_ranges[0].count += 1;
        mutants.push(("range grown by one page", m));
    }
    // M2: an omitted page (last runtime range dropped, or shrunk).
    if !base.runtime_page_ranges.is_empty() {
        let mut m = base.clone();
        m.runtime_page_ranges.pop();
        mutants.push(("omit last runtime range", m));
        let mut m = base.clone();
        let last = m.runtime_page_ranges.len() - 1;
        if m.runtime_page_ranges[last].count > 1 {
            m.runtime_page_ranges[last].count -= 1;
            mutants.push(("omit one page of last range", m));
        }
    }
    // M3: swapped page parameters: two runtime ranges swapped, and the bases
    // of two ranges exchanged with their counts kept.
    if base.runtime_page_ranges.len() >= 2 {
        let mut m = base.clone();
        m.runtime_page_ranges.swap(0, 1);
        mutants.push(("swap runtime ranges 0,1", m));
        let mut m = base.clone();
        let (b0, b1) = (m.runtime_page_ranges[0].base, m.runtime_page_ranges[1].base);
        m.runtime_page_ranges[0].base = b1;
        m.runtime_page_ranges[1].base = b0;
        mutants.push(("swap range bases 0,1", m));
    }
    // M3b: two page tables' heights swapped (the first two page tables of
    // different heights).
    {
        let frame = block_frame_laps(
            base.view(),
            BlockProgram::loaded(&elf, &parsed),
            &opts,
            &format,
            None,
        )
        .unwrap();
        let refs = frame.airs.air_refs();
        let pages: Vec<usize> = refs
            .iter()
            .enumerate()
            .filter(|(_, a)| a.name().starts_with("PAGE"))
            .map(|(i, _)| i)
            .collect();
        println!(
            "EKILL page tables {} names {:?}",
            pages.len(),
            pages.iter().take(6).map(|&i| refs[i].name()).collect::<Vec<_>>()
        );
        let pair = pages.iter().enumerate().find_map(|(k, &i)| {
            pages[k + 1..]
                .iter()
                .find(|&&j| base.table_num_vars[j] != base.table_num_vars[i])
                .map(|&j| (i, j))
        });
        if let Some((i, j)) = pair {
            let mut m = base.clone();
            m.table_num_vars.swap(i, j);
            mutants.push(("swap two page tables' heights", m));
        } else {
            println!("EKILL no two page tables of different heights");
        }
        // M4: misplaced closer: in the first group ending with a LOCAL_BYTES
        // table, move the closer to the front; and swap two groups' closers.
        let closers: Vec<(usize, usize)> = base
            .groups
            .iter()
            .enumerate()
            .filter_map(|(g, grp)| {
                grp.last()
                    .filter(|&&t| refs[t as usize].name().starts_with("LOCAL_BYTES["))
                    .map(|&t| (g, t as usize))
            })
            .collect();
        println!("EKILL closers {}", closers.len());
        if let Some(&(g, _)) = closers.first() {
            let mut m = base.clone();
            let c = m.groups[g].pop().unwrap();
            m.groups[g].insert(0, c);
            mutants.push(("closer moved to group front", m));
        }
        if closers.len() >= 2 {
            let mut m = base.clone();
            let (g0, g1) = (closers[0].0, closers[1].0);
            let a = m.groups[g0].pop().unwrap();
            let b = m.groups[g1].pop().unwrap();
            m.groups[g0].push(b);
            m.groups[g1].push(a);
            mutants.push(("closers swapped between groups", m));
            // A closer moved to a group with no local sender (if any).
            let lone = base.groups.iter().enumerate().find(|(_, grp)| {
                !grp.iter()
                    .any(|&t| crate::tables::local_bytes::sends_local(refs[t as usize].bus_interactions()))
            });
            if let Some((h, _)) = lone {
                let mut m = base.clone();
                let c = m.groups[g0].pop().unwrap();
                m.groups[h].push(c);
                mutants.push(("closer moved to a group with no sender", m));
            }
        }
        // M5: a table index listed twice in place of another (exact partition).
        if base.groups.len() >= 2 && base.groups[1].len() >= 2 {
            let mut m = base.clone();
            m.groups[1][0] = m.groups[0][0];
            mutants.push(("table listed twice, another omitted", m));
        }
    }
    let mut refused = 0;
    for (name, m) in &mutants {
        match frame_ok(m.view(), &elf, &parsed, &opts, &format) {
            Ok(()) => println!("EKILL MUTANT ACCEPTED (BAD): {name}"),
            Err(e) => {
                refused += 1;
                let short: String = e.chars().take(160).collect();
                println!("EKILL MUTANT refused: {name}: {short}");
            }
        }
    }
    println!("EKILL mutants refused {refused}/{}", mutants.len());
}

fn median_or(v: &[f64]) -> f64 {
    median(v.to_vec())
}
