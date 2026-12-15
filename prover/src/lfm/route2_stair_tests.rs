//! Lane 118 (cut 2, PoC): the census of typed-body slots by class position. For every census
//! statement, every group's class (its tuple class string's count of that class and the group's
//! rank among them) and the number of tables of each kind; then, per (class, count, rank, kind),
//! the maximum over the census, and the slots a per-position staircase would keep against the
//! class list's capacity.

use std::collections::BTreeMap;

use crate::block_whir::slot_plan::{class_list, frame_group_tables, frame_classes};

/// Run: `CENSUS_ELF=<elf> CENSUS_FILES=<a:b:...> cargo test ... route2_stair_census -- --ignored
/// --nocapture`.
#[test]
#[ignore = "plan probe: needs CENSUS_ELF + CENSUS_FILES"]
fn route2_stair_census() {
    use crate::lfm::levels_file::BlockLevelsFile;
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let opts = crate::lfm::proof::block_base_options_under(&format.zf);
    let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
    let files = std::env::var("CENSUS_FILES").expect("CENSUS_FILES");
    // (class, count of the class in the tuple, rank) -> kind -> max tables.
    let mut cap: BTreeMap<(char, usize, usize), BTreeMap<String, usize>> = BTreeMap::new();
    let mut samples: BTreeMap<(char, usize, usize), usize> = BTreeMap::new();
    let mut n = 0usize;
    for path in files.split(':') {
        let bytes = std::fs::read(path).expect("proof");
        // The census files are of an earlier outer version: read the statement at the file's own.
        let version = bytes.get(8).copied().unwrap_or(0);
        let st = match BlockLevelsFile::read_published(&bytes, None, version) {
            Ok(f) => f.1.statement,
            Err(e) => {
                println!("R2STAIR skip {path}: {e:?}");
                continue;
            }
        };
        let frame = match crate::block_whir::block_frame_laps(
            st.view(),
            elf.as_slice().into(),
            &opts,
            &format,
            None,
        ) {
            Ok(f) => f,
            Err(e) => {
                println!("R2STAIR skip {path}: frame {e:?}");
                continue;
            }
        };
        n += 1;
        let tabs = frame_group_tables(&frame);
        let classes = frame_classes(&frame);
        let s: String = classes.iter().map(|c| c.unwrap_or('-')).collect();
        let mut rank: BTreeMap<char, usize> = BTreeMap::new();
        for (g, t) in tabs.iter().enumerate() {
            let c = classes[g].unwrap_or('-');
            let count = classes.iter().filter(|x| **x == classes[g]).count();
            let r = *rank.entry(c).and_modify(|r| *r += 1).or_insert(0);
            let key = (c, count, r);
            *samples.entry(key).or_default() += 1;
            let mut kinds: BTreeMap<String, usize> = BTreeMap::new();
            for (kind, _) in t {
                *kinds.entry(kind.clone()).or_default() += 1;
            }
            let entry = cap.entry(key).or_default();
            for (k, v) in &kinds {
                let e = entry.entry(k.clone()).or_default();
                *e = (*e).max(*v);
            }
            println!(
                "R2STAIR {} classes {s} g{g} {c} n{count} r{r} tables {} kinds {kinds:?}",
                path.rsplit('/').next().unwrap_or(path),
                t.len()
            );
        }
    }
    println!("R2STAIR statements {n}");
    for (key @ (c, count, r), kinds) in &cap {
        let list = class_list(*c);
        let full: usize = list.iter().map(|l| l.1).sum();
        let kept: usize = list
            .iter()
            .map(|(k, m)| kinds.get(*k).copied().unwrap_or(0).min(*m))
            .sum();
        let kept_margin: usize = list
            .iter()
            .map(|(k, m)| super::route2_stair::margin(kinds.get(*k).copied().unwrap_or(0)).min(*m))
            .sum();
        let over: Vec<String> = kinds
            .iter()
            .filter(|(k, v)| list.iter().find(|l| l.0 == k.as_str()).is_none_or(|l| **v > l.1))
            .map(|(k, v)| format!("{k}:{v}"))
            .collect();
        println!(
            "R2STAIR CAP {c} n{count} r{r} samples {} slots kept {kept} (+25 %: {kept_margin}) of {full} over {over:?} kinds {kinds:?}",
            samples[key]
        );
    }
}

/// Coverage of the staircase on fresh statements: for every file, its slot schedule's classes and
/// member records checked by [`super::route2_stair::check_body_staircase`]. Run:
/// `STAIR_ELF=<elf> STAIR_FILES=<a:b:...> cargo test ... route2_stair_coverage -- --ignored
/// --nocapture`.
#[test]
#[ignore = "plan probe: needs STAIR_ELF + STAIR_FILES"]
fn route2_stair_coverage() {
    use crate::lfm::levels_file::BlockLevelsFile;
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let opts = crate::lfm::proof::block_base_options_under(&format.zf);
    let elf = std::fs::read(std::env::var("STAIR_ELF").expect("STAIR_ELF")).expect("elf");
    let files = std::env::var("STAIR_FILES").expect("STAIR_FILES");
    let (mut fit, mut refused, mut other) = (0usize, 0usize, 0usize);
    let mut reasons: BTreeMap<String, usize> = BTreeMap::new();
    for path in files.split(':') {
        let name = path.rsplit('/').next().unwrap_or(path);
        let Ok(bytes) = std::fs::read(path) else {
            other += 1;
            println!("R2COV {name}: unreadable");
            continue;
        };
        let version = bytes.get(8).copied().unwrap_or(0);
        let st = match BlockLevelsFile::read_published(&bytes, None, version) {
            Ok(f) => f.1.statement,
            Err(e) => {
                other += 1;
                println!("R2COV {name}: decode {e}");
                continue;
            }
        };
        let frame = match crate::block_whir::block_frame_laps(
            st.view(),
            elf.as_slice().into(),
            &opts,
            &format,
            None,
        ) {
            Ok(f) => f,
            Err(e) => {
                other += 1;
                println!("R2COV {name}: frame {e:?}");
                continue;
            }
        };
        let schedule = match crate::block_whir::slot_plan::slot_schedule(&frame) {
            Ok(s) => s,
            Err(e) => {
                other += 1;
                println!("R2COV {name}: no slot schedule ({e})");
                continue;
            }
        };
        match super::route2_stair::check_body_staircase(&schedule.classes, &schedule.member_slots)
        {
            Ok(()) => {
                fit += 1;
                println!("R2COV {name}: fits ({})", schedule.classes);
            }
            Err(e) => {
                refused += 1;
                println!("R2COV {name}: REFUSED ({}) {e}", schedule.classes);
                let key = e
                    .split("has a table")
                    .next()
                    .unwrap_or(&e)
                    .replace("route 2 refuses the statement: ", "");
                *reasons.entry(key).or_default() += 1;
            }
        }
    }
    println!("R2COV fit {fit} refused {refused} other {other} reasons {reasons:?}");
}

/// Coverage on ORDINARY statements (cluster 5's 160 proofs: their groups are not the route-2
/// packer's): each block's tables re-packed by the batch model of the route-2 slot packer
/// (`split` + `pack_rest`), every group's
/// class (`class_of` at [`MAXP`] polynomials), the tuple in canonical class order, and each F / W
/// group's kind counts against [`super::route2_stair::kind_keep`]. Run like
/// [`route2_stair_coverage`].
#[test]
#[ignore = "plan probe: needs STAIR_ELF + STAIR_FILES"]
fn route2_stair_coverage_repacked() {
    use crate::block_whir::slot_plan::{CAP, CLASS_ORDER, MAXP, Tab, class_of, kind_of, pack_rest, split};
    use crate::lfm::levels_file::BlockLevelsFile;
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let opts = crate::lfm::proof::block_base_options_under(&format.zf);
    let elf = std::fs::read(std::env::var("STAIR_ELF").expect("STAIR_ELF")).expect("elf");
    let files = std::env::var("STAIR_FILES").expect("STAIR_FILES");
    let (mut fit, mut refused, mut other) = (0usize, 0usize, 0usize);
    let mut reasons: BTreeMap<String, usize> = BTreeMap::new();
    let mut tuples: BTreeMap<String, usize> = BTreeMap::new();
    for path in files.split(':') {
        let name = path.rsplit('/').next().unwrap_or(path);
        let bytes = std::fs::read(path).expect("file");
        let version = bytes.get(8).copied().unwrap_or(0);
        let st = match BlockLevelsFile::read_published(&bytes, None, version) {
            Ok(f) => f.1.statement,
            Err(e) => {
                other += 1;
                println!("R2COVR {name}: decode {e}");
                continue;
            }
        };
        let frame = match crate::block_whir::block_frame_laps(
            st.view(),
            elf.as_slice().into(),
            &opts,
            &format,
            None,
        ) {
            Ok(f) => f,
            Err(e) => {
                other += 1;
                println!("R2COVR {name}: frame {e:?}");
                continue;
            }
        };
        let refs = frame.airs.air_refs();
        let tabs: Vec<Tab> = frame
            .order
            .iter()
            .map(|&air| Tab {
                air,
                kind: kind_of(refs[air].name()),
                width: frame.shapes[air].0,
                vars: frame.shapes[air].1,
            })
            .collect();
        // The batch model of the prover's packer (`split`, then `pack_rest`: a kind outside the
        // slot list gets one slot a tail group); the streaming packer may group otherwise.
        let (_, rest, full_groups) = split(&tabs);
        let (tail, pages) = match pack_rest(&rest, CAP, MAXP) {
            Ok(p) => p,
            Err(e) => {
                other += 1;
                println!("R2COVR {name}: no slot plan ({e})");
                continue;
            }
        };
        let mut groups: Vec<Vec<Tab>> = full_groups;
        groups.extend(tail);
        groups.extend(pages);
        let mut classed: Vec<(char, Vec<Tab>)> = Vec::new();
        let mut bad = None;
        for mut grp in groups {
            // The packer closes a group with KECCAK_RND by its LOCAL_BYTES table (`close_local`).
            if grp.iter().any(|t| t.kind == "KECCAK_RND") {
                grp.push(Tab {
                    air: usize::MAX,
                    kind: "LOCAL_BYTES".into(),
                    width: 0,
                    vars: 0,
                });
            }
            let kinds: Vec<(String, usize)> = grp.iter().map(|t| (t.kind.clone(), t.vars)).collect();
            match class_of(&kinds, MAXP) {
                Some(c) => classed.push((c, grp)),
                None => bad = Some(format!("{kinds:?}")),
            }
        }
        if let Some(b) = bad {
            other += 1;
            println!("R2COVR {name}: a group with no class {b}");
            continue;
        }
        let rank_of = |c: char| CLASS_ORDER.iter().position(|&k| k == c).unwrap_or(9);
        classed.sort_by_key(|(c, _)| rank_of(*c));
        let tuple: String = classed.iter().map(|(c, _)| *c).collect();
        *tuples.entry(tuple.clone()).or_default() += 1;
        let mut why = None;
        let mut seen: BTreeMap<char, usize> = BTreeMap::new();
        for (c, grp) in &classed {
            let n = tuple.chars().filter(|x| x == c).count();
            let r = *seen.entry(*c).and_modify(|r| *r += 1).or_insert(0);
            let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
            for t in grp {
                *counts.entry(t.kind.as_str()).or_default() += 1;
            }
            for (kind, slots) in class_list(*c) {
                let have = counts.get(kind).copied().unwrap_or(0);
                let keep = super::route2_stair::kind_keep(*c, n, r, kind, slots);
                if have > keep && why.is_none() {
                    why = Some(format!("{c} n{n} r{r} {kind} {have} > {keep}"));
                }
            }
        }
        match why {
            None => {
                fit += 1;
                println!("R2COVR {name}: fits ({tuple})");
            }
            Some(w) => {
                refused += 1;
                println!("R2COVR {name}: REFUSED ({tuple}) {w}");
                *reasons.entry(w).or_default() += 1;
            }
        }
    }
    println!("R2COVR fit {fit} refused {refused} other {other} reasons {reasons:?} tuples {tuples:?}");
}
