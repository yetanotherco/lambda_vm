//! Route-2 prototype, piece 1 (plan only, test-only): the slot list as a constant table and
//! `slot_pack`, a line-for-line port of the census packer (`census/py/slotlist.py` and `more.py`,
//! variant "no ECDAS full group": ECDAS goes to the tail with two slots).
//!
//! A block's tables split into full groups (KECCAK_RND x 5 + its LOCAL_BYTES closer at 2^16, CPU x 6 at
//! 2^21), one page group (every page table and the once-a-block tables) and free tail groups that
//! share one slot list. Tail groups are packed first-fit decreasing (three orders, fewest groups
//! wins), each group's content in height-descending order (offsets are a running sum), every
//! non-last tail group pinned at 4 polynomials x 2^27, the last at its own polynomial count.
//! Nothing here changes a proof: it only prices the plan.

use std::collections::BTreeMap;

/// The stack cap (log cells a polynomial) and the polynomials a group, as the B3 format's.
pub(crate) const CAP: usize = 27;
pub(crate) const MAXP: usize = 4;
pub(crate) const GROUP_CELLS: u128 = (MAXP as u128) << CAP;

/// The LOCAL_BYTES closer: width 7 at 2^16, last in each group holding a KECCAK_RND.
pub(crate) const LOCAL_BYTES: (&str, usize, usize) = ("LOCAL_BYTES", 7, 16);

/// A full group's kind: (kind, tables a group, nominal log height, width).
pub(crate) const FULL: [(&str, usize, usize, usize); 2] =
    [("KECCAK_RND", 5, 16, 1480), ("CPU", 6, 21, 42)];

/// Once-a-block tables: in the page group.
pub(crate) const FIXED: [&str; 6] = ["DECODE", "BITWISE", "REGISTER", "HALT", "KECCAK_RC", "SHA256_K"];
pub(crate) const PAGES: [&str; 3] = ["PAGE_W", "PAGE_Z", "PAGE_P"];

/// The tail slot list: (kind, slots a tail group, nominal log height = the corpus's largest).
/// 45 kind slots + 1 LOCAL_BYTES closer slot = 46 a tail group. Slot counts: the census's corpus-max
/// m_K (ECDAS raised to 2 when it leaves the full groups).
pub(crate) const TAIL_SLOTS: [(&str, usize, usize); 35] = [
    ("ARITH256", 1, 16),
    ("ARITH256_DIV", 1, 13),
    ("BN254", 1, 10),
    ("BRANCH", 1, 18),
    ("BYTEWISE", 2, 20),
    ("COPY_W", 1, 20),
    ("CPU", 2, 21),
    ("CPU32", 1, 19),
    ("DVRM", 1, 12),
    ("ECDAS", 2, 17),
    ("ECDAS_BN254", 1, 17),
    ("ECREC_W", 1, 10),
    ("EQ", 1, 21),
    ("FP254", 1, 15),
    ("FP2_254", 1, 18),
    ("FP2_381", 1, 18),
    ("FP381", 1, 18),
    ("JUMPDEST", 1, 17),
    ("JUMPDEST_STEP", 1, 14),
    ("KECCAK_RND", 2, 16),
    ("KECCAK_W", 1, 17),
    ("LT", 1, 19),
    ("MEMW_R", 1, 21),
    ("MEMW_W", 3, 21),
    ("MEM_LOAD2W", 1, 20),
    ("MEM_LOAD8", 3, 21),
    ("MEM_LOADW", 1, 21),
    ("MEM_STORE2W", 1, 19),
    ("MEM_STORE8", 2, 21),
    ("MEM_STOREW", 1, 20),
    ("MUL", 1, 17),
    ("SHA256", 1, 11),
    ("SHA256_ROUND", 1, 17),
    ("SHA256_SCHEDULE", 1, 16),
    ("SHIFT", 2, 21),
];

/// The page-group slot list (corpus maxima): page kinds hold base and size as data.
pub(crate) const PAGE_SLOTS: [(&str, usize); 9] = [
    ("PAGE_W", 52),
    ("PAGE_Z", 22),
    ("PAGE_P", 5),
    ("DECODE", 1),
    ("BITWISE", 1),
    ("REGISTER", 1),
    ("HALT", 1),
    ("KECCAK_RC", 1),
    ("SHA256_K", 1),
];

pub(crate) fn tail_slots_per_group() -> usize {
    TAIL_SLOTS.iter().map(|s| s.1).sum::<usize>() + 1
}

pub(crate) fn page_slots_total() -> usize {
    PAGE_SLOTS.iter().map(|s| s.1).sum()
}

/// One table of a block: its AIR index in the statement, kind (name without index or suffix),
/// width and log height.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Tab {
    pub air: usize,
    pub kind: String,
    pub width: usize,
    pub vars: usize,
}

impl Tab {
    fn cells(&self) -> u128 {
        (self.width as u128) << self.vars
    }
}

/// The kind of an AIR name: `NAME[3]:x` -> `NAME`.
pub(crate) fn kind_of(name: &str) -> String {
    let head = name.split(':').next().unwrap_or(name);
    let mut out = String::new();
    let mut depth = 0usize;
    for c in head.chars() {
        match c {
            '[' => depth += 1,
            ']' => depth = depth.saturating_sub(1),
            c if depth == 0 => out.push(c),
            _ => {}
        }
    }
    out
}

/// `StackedLayout` placement with alignment over (width, vars) in order: (stack log height, polys,
/// committed cells). `h = None`: `min(cap, ceil log2 cells) max tallest`.
pub(crate) fn layout(tabs: &[(usize, usize)], h: Option<usize>) -> (usize, usize, u128) {
    let tabs: Vec<(usize, usize)> = tabs.iter().copied().filter(|t| t.0 > 0).collect();
    if tabs.is_empty() {
        return (0, 0, 0);
    }
    let h = h.unwrap_or_else(|| {
        let cells: u128 = tabs.iter().map(|&(w, v)| (w as u128) << v).sum();
        let bits = (128 - (cells - 1).leading_zeros()) as usize;
        bits.min(CAP).max(tabs.iter().map(|t| t.1).max().unwrap())
    });
    let cap: u128 = 1 << h;
    let mut poly: u128 = 0;
    let mut cur: u128 = 0;
    for &(w, v) in &tabs {
        let mut w = w as u128;
        let s: u128 = 1 << v;
        let a = cur.div_ceil(s) * s;
        let fit = (cap - a) / s;
        if w <= fit {
            cur = a + w * s;
        } else {
            w -= fit;
            let per = cap / s;
            let k = w.div_ceil(per);
            poly += k;
            cur = (w - (k - 1) * per) * s;
        }
    }
    (h, (poly + 1) as usize, (poly + 1) << h)
}

fn is_page_or_fixed(kind: &str) -> bool {
    PAGES.contains(&kind) || FIXED.contains(&kind)
}

/// A tail group's stack in canonical order (height descending, stable) with its closer.
pub(crate) fn tail_stack(group: &[Tab]) -> Vec<(usize, usize)> {
    let mut g: Vec<&Tab> = group.iter().collect();
    g.sort_by_key(|t| std::cmp::Reverse(t.vars));
    let mut out: Vec<(usize, usize)> = g.iter().map(|t| (t.width, t.vars)).collect();
    if group.iter().any(|t| t.kind == "KECCAK_RND") {
        out.push((LOCAL_BYTES.1, LOCAL_BYTES.2));
    }
    out
}

/// Split into full groups (nominal height only, first tables in statement order) and the rest.
/// LOCAL_BYTES is dropped (regenerated a sender group).
pub(crate) fn split(tables: &[Tab]) -> (BTreeMap<&'static str, usize>, Vec<Tab>, Vec<Vec<Tab>>) {
    let tabs: Vec<&Tab> = tables.iter().filter(|t| t.kind != "LOCAL_BYTES").collect();
    let mut full = BTreeMap::new();
    let mut used = BTreeMap::new();
    for &(kind, n, hn, _) in &FULL {
        let top = tabs.iter().filter(|t| t.kind == kind && t.vars == hn).count();
        full.insert(kind, top / n);
        used.insert(kind, (top / n) * n);
    }
    let mut rest = Vec::new();
    let mut members: BTreeMap<&str, Vec<Tab>> = BTreeMap::new();
    for t in tabs {
        let nominal = FULL.iter().find(|f| f.0 == t.kind);
        match nominal {
            Some(&(kind, _, hn, _)) if t.vars == hn && used[kind] > 0 => {
                *used.get_mut(kind).unwrap() -= 1;
                members.entry(kind).or_default().push(t.clone());
            }
            _ => rest.push(t.clone()),
        }
    }
    // Full groups' members, in statement order, cut by the group size.
    let mut full_groups = Vec::new();
    for &(kind, n, _, _) in &FULL {
        for chunk in members.remove(kind).unwrap_or_default().chunks(n) {
            full_groups.push(chunk.to_vec());
        }
    }
    (full, rest, full_groups)
}

fn full_committed(full: &BTreeMap<&'static str, usize>) -> u128 {
    let mut tot = 0;
    for &(kind, n, hn, w) in &FULL {
        let mut tabs = vec![(w, hn); n];
        if kind == "KECCAK_RND" {
            tabs.push((LOCAL_BYTES.1, LOCAL_BYTES.2));
        }
        tot += full[kind] as u128 * layout(&tabs, None).2;
    }
    tot
}

#[derive(Clone, Copy)]
enum Order {
    Height,
    Cells,
    Width,
}

fn pack_tail_one(rest: &[Tab], slots: &BTreeMap<&str, usize>, order: Order) -> Option<Vec<Vec<Tab>>> {
    let mut sorted: Vec<Tab> = rest.to_vec();
    match order {
        Order::Height => sorted.sort_by(|a, b| {
            (std::cmp::Reverse(a.vars), std::cmp::Reverse(a.cells()), &a.kind).cmp(&(
                std::cmp::Reverse(b.vars),
                std::cmp::Reverse(b.cells()),
                &b.kind,
            ))
        }),
        Order::Cells => sorted.sort_by(|a, b| {
            (std::cmp::Reverse(a.cells()), std::cmp::Reverse(a.vars), &a.kind).cmp(&(
                std::cmp::Reverse(b.cells()),
                std::cmp::Reverse(b.vars),
                &b.kind,
            ))
        }),
        Order::Width => sorted.sort_by(|a, b| {
            (std::cmp::Reverse(a.width), std::cmp::Reverse(a.vars), &a.kind).cmp(&(
                std::cmp::Reverse(b.width),
                std::cmp::Reverse(b.vars),
                &b.kind,
            ))
        }),
    }
    let mut groups: Vec<(Vec<Tab>, BTreeMap<String, usize>)> = Vec::new();
    for t in sorted {
        let limit = *slots.get(t.kind.as_str()).unwrap_or(&0);
        if limit == 0 {
            return None;
        }
        let mut placed = false;
        for (members, counts) in groups.iter_mut() {
            if counts.get(&t.kind).copied().unwrap_or(0) >= limit {
                continue;
            }
            let mut cand = members.clone();
            cand.push(t.clone());
            cand.sort_by_key(|x| std::cmp::Reverse(x.vars));
            if layout(&tail_stack(&cand), Some(CAP)).1 <= MAXP {
                *members = cand;
                *counts.entry(t.kind.clone()).or_default() += 1;
                placed = true;
                break;
            }
        }
        if !placed {
            let mut counts = BTreeMap::new();
            counts.insert(t.kind.clone(), 1);
            groups.push((vec![t], counts));
        }
    }
    Some(groups.into_iter().map(|g| g.0).collect())
}

fn pack_tail(rest: &[Tab], slots: &BTreeMap<&str, usize>) -> Option<Vec<Vec<Tab>>> {
    let mut best: Option<((usize, u128), Vec<Vec<Tab>>)> = None;
    for order in [Order::Height, Order::Cells, Order::Width] {
        let g = pack_tail_one(rest, slots, order)?;
        let score = (
            g.len(),
            g.iter().map(|grp| grp.iter().map(Tab::cells).sum::<u128>()).min().unwrap_or(0),
        );
        if best.as_ref().is_none_or(|b| score < b.0) {
            best = Some((score, g));
        }
    }
    best.map(|b| b.1)
}

/// A block's slot plan.
#[derive(Debug)]
pub(crate) struct SlotPlan {
    /// (K, CPU, ECDAS full = 0, T, last tail group's polys).
    pub tuple: (usize, usize, usize, usize, usize),
    pub full_groups: Vec<Vec<Tab>>,
    /// Tail groups, largest first, each in canonical (height-descending) order.
    pub tail: Vec<Vec<Tab>>,
    /// The page group (pages and once-a-block tables), height-descending.
    pub page: Vec<Tab>,
    pub page_polys: usize,
    /// Committed cells under fixed dims (non-last tail groups at 4 x 2^27).
    pub committed: u128,
    /// Committed cells at each group's natural layout (no fixed dims).
    pub committed_free: u128,
    pub absent: usize,
    pub groups: usize,
}

/// The slot plan, or `Err` when a table has no slot or a slot list overflows (does not fit).
pub(crate) fn slot_pack(tables: &[Tab]) -> Result<SlotPlan, String> {
    let (full, rest, full_groups) = split(tables);
    let page: Vec<Tab> = {
        let mut p: Vec<Tab> = rest.iter().filter(|t| is_page_or_fixed(&t.kind)).cloned().collect();
        p.sort_by_key(|t| std::cmp::Reverse(t.vars));
        p
    };
    for &(kind, max) in &PAGE_SLOTS {
        let n = page.iter().filter(|t| t.kind == kind).count();
        if n > max {
            return Err(format!("page slot {kind}: {n} tables over {max} slots"));
        }
    }
    let free: Vec<Tab> = rest.iter().filter(|t| !is_page_or_fixed(&t.kind)).cloned().collect();
    let slots: BTreeMap<&str, usize> = TAIL_SLOTS.iter().map(|s| (s.0, s.1)).collect();
    let mut tail = pack_tail(&free, &slots).ok_or("a free table without a slot")?;
    // Largest first (stable), each group canonical.
    tail.sort_by_key(|grp| std::cmp::Reverse(grp.iter().map(Tab::cells).sum::<u128>()));
    for grp in tail.iter_mut() {
        grp.sort_by_key(|t| std::cmp::Reverse(t.vars));
    }
    let lastp = tail
        .last()
        .map(|grp| layout(&tail_stack(grp), Some(CAP)).1)
        .unwrap_or(0);
    let fc = full_committed(&full);
    let page_stack: Vec<(usize, usize)> = page.iter().map(|t| (t.width, t.vars)).collect();
    let page_polys = layout(&page_stack, Some(CAP)).1;
    let committed = fc
        + (tail.len().saturating_sub(1) as u128) * GROUP_CELLS
        + ((lastp as u128) << CAP)
        + ((page_polys as u128) << CAP);
    let committed_free = fc
        + tail.iter().map(|grp| layout(&tail_stack(grp), None).2).sum::<u128>()
        + layout(&page_stack, None).2;
    let nsl = tail_slots_per_group();
    let closers = tail.iter().filter(|grp| grp.iter().any(|t| t.kind == "KECCAK_RND")).count();
    let absent = tail.len() * nsl - tail.iter().map(Vec::len).sum::<usize>() - closers
        + page_slots_total()
        - page.len();
    let groups = full.values().sum::<usize>() + tail.len() + usize::from(!page.is_empty());
    Ok(SlotPlan {
        tuple: (full["KECCAK_RND"], full["CPU"], 0, tail.len(), lastp),
        full_groups,
        tail,
        page,
        page_polys,
        committed,
        committed_free,
        absent,
        groups,
    })
}

/// Today's committed cells: each stated group at its own layout.
pub(crate) fn today_committed(groups: &[Vec<(usize, usize)>]) -> u128 {
    groups.iter().map(|g| layout(g, None).2).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A block's tables in group order: (group, Tab).
    pub(crate) type Census = Vec<(usize, Tab)>;

    /// Parse a census log (`CENSUS FILE ... groups N` / `CENSUS T g air name w v`), first file a block.
    pub(crate) fn read_log(path: &str) -> Vec<(String, usize, Census)> {
        let mut out: Vec<(String, usize, Census)> = Vec::new();
        let mut skip = false;
        for l in std::fs::read_to_string(path).expect("census log").lines() {
            if let Some(rest) = l.strip_prefix("CENSUS FILE ") {
                let block = block_of(rest);
                skip = out.iter().any(|b| b.0 == block);
                if !skip {
                    let n: usize = l.split_whitespace().last().unwrap().parse().unwrap();
                    out.push((block, n, Vec::new()));
                }
            } else if let Some(rest) = l.strip_prefix("CENSUS T ")
                && !skip
            {
                let f: Vec<&str> = rest.split_whitespace().collect();
                out.last_mut().unwrap().2.push((
                    f[0].parse().unwrap(),
                    Tab {
                        air: f[1].parse().unwrap(),
                        kind: kind_of(f[2]),
                        width: f[3].parse().unwrap(),
                        vars: f[4].parse().unwrap(),
                    },
                ));
            }
        }
        out
    }

    pub(crate) fn block_of(path: &str) -> String {
        let i = path.find("input_").expect("input_ in the path") + 6;
        path[i..].chars().take_while(char::is_ascii_digit).collect()
    }

    /// Read the 33 statements the way `census_probe.rs` does (published files + ELF -> frame).
    pub(crate) fn read_files(elf: &str, files: &str) -> Vec<(String, usize, Census)> {
        use crate::lfm::levels_file::BlockLevelsFile;
        let elf = std::fs::read(elf).expect("elf");
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let mut out: Vec<(String, usize, Census)> = Vec::new();
        for path in files.split(':') {
            let block = block_of(path);
            if out.iter().any(|b| b.0 == block) {
                continue;
            }
            let bytes = std::fs::read(path).expect("proof");
            let file = BlockLevelsFile::from_published(&bytes, None)
                .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
                .expect("decode")
                .1;
            let frame = crate::block_whir::block_frame(file.statement.view(), &elf, &opts, &format)
                .expect("frame");
            let refs = frame.airs.air_refs();
            let mut tabs = Vec::new();
            let mut at = 0usize;
            for (g, &size) in frame.sizes.iter().enumerate() {
                for &air in &frame.order[at..at + size] {
                    let (width, vars) = frame.shapes[air];
                    tabs.push((
                        g,
                        Tab {
                            air,
                            kind: kind_of(refs[air].name()),
                            width,
                            vars,
                        },
                    ));
                }
                at += size;
            }
            out.push((block, frame.sizes.len(), tabs));
        }
        out
    }

    pub(crate) fn load() -> Vec<(String, usize, Census)> {
        match (std::env::var("CENSUS_ELF"), std::env::var("CENSUS_FILES")) {
            (Ok(elf), Ok(files)) => read_files(&elf, &files),
            _ => read_log(&std::env::var("CENSUS_LOG").expect("CENSUS_LOG or CENSUS_ELF+CENSUS_FILES")),
        }
    }

    #[test]
    fn layout_matches_hand_counts() {
        // One KECCAK full group: 5 x 1480 at 2^16 + closer 7 at 2^16 = 7407 x 2^16 cells -> h 27, 4 polys.
        let mut k = vec![(1480, 16); 5];
        k.push((7, 16));
        assert_eq!(layout(&k, None), (27, 4, 4 << 27));
        assert_eq!(kind_of("MEMW_W[2]:x"), "MEMW_W");
        assert_eq!(tail_slots_per_group(), 46);
        assert_eq!(page_slots_total(), 85);
    }

    /// Piece 1: slot plan and fit over the corpus. Prints a line a block and the summary; checks the
    /// tuples against the Python reference (`SLOT_REF`, a JSON with `blocks.<b>.tup`).
    #[test]
    #[ignore = "route-2 piece 1: needs CENSUS_LOG (or CENSUS_ELF + CENSUS_FILES) and SLOT_REF"]
    fn route2_piece1_slot_fit() {
        let blocks = load();
        let reference: Option<String> = std::env::var("SLOT_REF")
            .ok()
            .map(|p| std::fs::read_to_string(p).expect("ref"));
        let mut tuples = std::collections::BTreeSet::new();
        let mut fits = 0usize;
        let mut mismatches = 0usize;
        println!(
            "R2P1 | block | today groups | tuple (K,CPU,E,T,p) | groups | absent | polys a group (full..tail..page) | cells today | cells slot | delta % | repack % |"
        );
        for (block, today_groups, census) in &blocks {
            let tables: Vec<Tab> = census.iter().map(|(_, t)| t.clone()).collect();
            let mut by_group: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
            for (g, t) in census {
                by_group.entry(*g).or_default().push((t.width, t.vars));
            }
            let today: u128 = today_committed(&by_group.into_values().collect::<Vec<_>>());
            let plan = match slot_pack(&tables) {
                Ok(p) => p,
                Err(e) => {
                    println!("R2P1 | {block} | DOES NOT FIT: {e}");
                    continue;
                }
            };
            fits += 1;
            tuples.insert(plan.tuple);
            let mut polys: Vec<usize> = plan
                .full_groups
                .iter()
                .map(|grp| {
                    let mut s: Vec<(usize, usize)> = grp.iter().map(|t| (t.width, t.vars)).collect();
                    if grp[0].kind == "KECCAK_RND" {
                        s.push((LOCAL_BYTES.1, LOCAL_BYTES.2));
                    }
                    layout(&s, None).1
                })
                .collect();
            let n = plan.tail.len();
            polys.extend((0..n).map(|i| if i + 1 < n { MAXP } else { plan.tuple.4 }));
            polys.push(plan.page_polys);
            let delta = 100.0 * (plan.committed as f64 - today as f64) / today as f64;
            let repack = 100.0 * (plan.committed_free as f64 - today as f64) / today as f64;
            println!(
                "R2P1 | {block} | {today_groups} | {:?} | {} | {} | {:?} | {today} | {} | {delta:+.2} | {repack:+.2} |",
                plan.tuple, plan.groups, plan.absent, polys, plan.committed
            );
            if let Some(r) = &reference {
                let v: serde_json::Value = serde_json::from_str(r).expect("json");
                let tup = &v["blocks"][block.as_str()]["tup"];
                let want: Vec<usize> = tup
                    .as_array()
                    .expect("tup")
                    .iter()
                    .map(|x| x.as_u64().unwrap() as usize)
                    .collect();
                let got = [plan.tuple.0, plan.tuple.1, plan.tuple.2, plan.tuple.3, plan.tuple.4];
                let ab = v["blocks"][block.as_str()]["absent"].as_u64().unwrap() as usize;
                let ex = v["blocks"][block.as_str()]["ex"].as_f64().unwrap();
                if want != got || ab != plan.absent || (ex - delta).abs() > 0.005 {
                    mismatches += 1;
                    println!("R2P1 MISMATCH {block}: python {want:?} absent {ab} {ex:+.2}%");
                }
            }
        }
        println!(
            "R2P1 SUMMARY fit {fits}/{} distinct tuples {} python mismatches {mismatches}",
            blocks.len(),
            tuples.len()
        );
        assert_eq!(fits, blocks.len());
        assert_eq!(mismatches, 0);
    }
}
