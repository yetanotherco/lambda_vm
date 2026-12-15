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
        let over: Vec<String> = kinds
            .iter()
            .filter(|(k, v)| list.iter().find(|l| l.0 == k.as_str()).is_none_or(|l| **v > l.1))
            .map(|(k, v)| format!("{k}:{v}"))
            .collect();
        println!(
            "R2STAIR CAP {c} n{count} r{r} samples {} slots kept {kept} of {full} over {over:?} kinds {kinds:?}",
            samples[key]
        );
    }
}
