//! The ELF's page configs built from the run-at-a-time image
//! ([`Traces::page_configs_from_elf`]) against the byte-at-a-time map they
//! replace ([`Traces::page_configs_from_elf_by_byte`]): the verifier
//! reconstructs the PAGE layout and its preprocessed columns from these, so
//! the two must agree page for page and byte for byte.
//!
//! Why they agree: the fast store is filled with 0 and marks exactly the
//! cells a segment writes, segment after segment in the ELF's order, so a
//! page is listed if and only if some segment wrote a byte in it (a written
//! 0 included), each written byte holds the last value written there and
//! every other byte of a listed page is 0, which is what the map's buckets
//! hold. It would break if the store listed a page it allocated without
//! writing (a run ending on a page boundary), dropped a page whose written
//! bytes are all 0, wrote the segments in another order than the map, or
//! split a word into bytes in another order: each case below would catch
//! one of these.

use super::page::{DEFAULT_PAGE_SIZE, PageConfig};
use super::trace_builder::Traces;
use executor::elf::{Elf, Segment};

const PAGE: u64 = DEFAULT_PAGE_SIZE as u64;

/// A segment layout: each segment's base and words, in the ELF's order.
type Layout = Vec<(u64, Vec<u32>)>;

fn elf(segments: Layout) -> Elf {
    Elf {
        entry_point: 0,
        data: segments
            .into_iter()
            .map(|(base_addr, values)| Segment {
                base_addr,
                values,
                is_executable: false,
            })
            .collect(),
    }
}

/// The two builds of `program`'s pages, equal base by base and byte by
/// byte; the page count.
fn same(what: &str, program: &Elf) -> usize {
    let fast = Traces::page_configs_from_elf(program);
    let by_byte = Traces::page_configs_from_elf_by_byte(program);
    let view = |pages: &[PageConfig]| -> Vec<(u64, Option<Vec<u8>>, bool)> {
        pages
            .iter()
            .map(|p| (p.page_base, p.init_values.clone(), p.is_private_input))
            .collect()
    };
    let (fast, by_byte) = (view(&fast), view(&by_byte));
    // Checked on each build alone, not only against the other: the two share
    // no code past the image, but a page list out of order or a page marked
    // private would pass a comparison of two lists built alike.
    for (build, pages) in [("fast", &fast), ("by byte", &by_byte)] {
        assert!(
            pages.windows(2).all(|w| w[0].0 < w[1].0),
            "{what}: the {build} build's bases are not strictly ascending"
        );
        assert!(
            pages.iter().all(|p| !p.2 && p.0 % PAGE == 0),
            "{what}: the {build} build lists a private or unaligned page"
        );
        assert!(
            pages
                .iter()
                .all(|p| p.1.as_ref().is_some_and(|v| v.len() == DEFAULT_PAGE_SIZE)),
            "{what}: the {build} build lists a page without its whole bytes"
        );
    }
    assert_eq!(
        fast.iter().map(|p| p.0).collect::<Vec<_>>(),
        by_byte.iter().map(|p| p.0).collect::<Vec<_>>(),
        "{what}: the page bases"
    );
    for (f, b) in fast.iter().zip(&by_byte) {
        assert!(f == b, "{what}: page {:#x} differs", f.0);
    }
    fast.len()
}

/// Layouts the random seed does not produce: three segments overlapping in
/// every order, two at the same base, and two non-empty segments exactly
/// adjacent (inside a page, and at a page boundary).
#[test]
fn the_elf_pages_equal_the_byte_map_on_overlaps_and_adjacent_runs() {
    let base = 0x10_0000;
    let three = [
        (base, vec![0x1111_1111u32; 300]),
        (base + 400, vec![0x2222_2222; 300]),
        (base + 800, vec![0x3333_3333; 300]),
    ];
    for order in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        let segments = order.iter().map(|&i| three[i].clone()).collect();
        let what = format!("three overlapping segments in the order {order:?}");
        assert_eq!(same(&what, &elf(segments)), 1, "{what}");
        // The last written wins: its value at the middle segment's start.
        let segments: Layout = order.iter().map(|&i| three[i].clone()).collect();
        let last = order
            .iter()
            .rev()
            .find(|&&i| three[i].0 <= base + 400 && base + 400 < three[i].0 + 1200)
            .unwrap();
        let page = &Traces::page_configs_from_elf(&elf(segments))[0];
        let byte = page.init_values.as_ref().unwrap()[(base + 400 - base) as usize];
        assert_eq!(
            byte, three[*last].1[0] as u8,
            "{what}: the later write wins"
        );
    }
    let same_base = vec![(base, vec![5u32; 64]), (base, vec![9u32; 16])];
    assert_eq!(same("two segments at the same base", &elf(same_base)), 1);
    let inside = vec![(base, vec![1u32; 100]), (base + 400, vec![2u32; 100])];
    assert_eq!(same("adjacent segments inside a page", &elf(inside)), 1);
    let boundary = vec![
        (base + PAGE - 400, vec![3u32; 100]),
        (base + PAGE, vec![4u32; 100]),
    ];
    assert_eq!(
        same("adjacent segments at a page boundary", &elf(boundary)),
        2
    );
}

/// Every built test ELF (asm and Rust, under `executor/program_artifacts`)
/// and any ELF named in `LV_PAGES_ELFS` (comma-separated paths: the block
/// guest's), the two builds equal on each.
#[test]
fn the_elf_pages_equal_the_byte_map_on_the_built_elfs() {
    fn elfs(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                elfs(&path, out);
            } else if path.extension().is_some_and(|e| e == "elf") {
                out.push(path);
            }
        }
    }
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("the workspace")
        .join("executor/program_artifacts");
    let mut paths = Vec::new();
    elfs(&root, &mut paths);
    paths.sort();
    let built = paths.len();
    if let Ok(named) = std::env::var("LV_PAGES_ELFS") {
        paths.extend(named.split(',').map(std::path::PathBuf::from));
    }
    assert!(
        built > 0,
        "no built test ELF under {}: run `make compile-programs-asm` first",
        root.display()
    );
    let mut compared = 0;
    let mut refused = Vec::new();
    for path in &paths {
        match Elf::load(&std::fs::read(path).expect("an ELF")) {
            Ok(program) => {
                same(&path.display().to_string(), &program);
                compared += 1;
            }
            Err(e) => refused.push(format!("{}: {e:?}", path.display())),
        }
    }
    println!(
        "ELF PAGES compared {compared} ELFs ({built} built, {} named)",
        paths.len() - built
    );
    // An ELF that does not load is a failure, not a skip.
    assert!(refused.is_empty(), "ELFs that did not load: {refused:?}");
    assert_eq!(compared, paths.len());
}
