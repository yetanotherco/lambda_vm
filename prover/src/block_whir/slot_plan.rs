//! The slot plan (route 2): the slot list as a constant table and `slot_pack`, a line-for-line port of the census packer (`census/py/slotlist.py` and `more.py`,
//! variant "no ECDAS full group": ECDAS goes to the tail with two slots).
//!
//! A block's tables split into full groups (KECCAK_RND x 5 + its LOCAL_BYTES closer at 2^16, CPU x 6 at
//! 2^21), one page group (every page table and the once-a-block tables) and free tail groups that
//! share one slot list. Tail groups are packed first-fit decreasing (three orders, fewest groups
//! wins), each group's content in height-descending order (offsets are a running sum), every
//! non-last tail group pinned at 4 polynomials x 2^27, the last at its own polynomial count.
//! It is part of the proof format: the prover commits under the plan's group labels, and the
//! verifier derives the same plan from the statement and admits it (`route2_admit`). Under the
//! slot plan no table is dropped for live regeneration (`regen::regen_off`).
#![allow(
    clippy::type_complexity,
    reason = "route 2's slot plan: tuple shapes kept as written"
)]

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
pub(crate) const FIXED: [&str; 6] = [
    "DECODE",
    "BITWISE",
    "REGISTER",
    "HALT",
    "KECCAK_RC",
    "SHA256_K",
];
pub(crate) const PAGES: [&str; 3] = ["PAGE_W", "PAGE_Z", "PAGE_P"];

/// The tail slot list: (kind, slots a tail group, nominal log height = the corpus's largest).
/// 45 kind slots + 1 LOCAL_BYTES closer slot = 46 a tail group. Slot counts: the census's corpus-max
/// m_K (ECDAS raised to 2 when it leaves the full groups).
#[cfg(test)]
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

/// N1 (D-ROUTE2-FIXED-ADMISSION section 3): the page group's table order, ONE rule for the slot
/// packers and the key builder's prepared stack (`lfm::verifier_key`): tallest first, ties in the
/// order given (AIR order: DECODE before the pages, the pages by base). A stable sort.
pub(crate) fn page_group_order<T>(tables: &mut [T], vars: impl Fn(&T) -> usize) {
    tables.sort_by_key(|t| std::cmp::Reverse(vars(t)));
}

/// The 26 zero-page slots leave room above the 23 seen in the fresh-block census.
pub(crate) const PAGE_Z_SLOTS: usize = 26;

/// Reserve one private-page slot above the observed maximum of eight.
pub(crate) const PAGE_P_SLOTS: usize = 9;

/// The page-group slot list: page kinds hold base and size as data.
pub(crate) const PAGE_SLOTS: [(&str, usize); 9] = [
    ("PAGE_W", 52),
    ("PAGE_Z", PAGE_Z_SLOTS),
    ("PAGE_P", PAGE_P_SLOTS),
    ("DECODE", 1),
    ("BITWISE", 1),
    ("REGISTER", 1),
    ("HALT", 1),
    ("KECCAK_RC", 1),
    ("SHA256_K", 1),
];

/// Route 2: the tuple's LAST K group, by POSITION (the one K group whose KECCAK_RND count is
/// data; every K group before it is full). ONE rule for every consumer: the routed groups, the
/// carried cap, the opening envelope and the leaf's flags (review R-ROUTE2-LASTK L2).
#[cfg(test)]
pub(crate) fn last_k_by(classes: impl IntoIterator<Item = Option<char>>) -> Option<usize> {
    let mut last = None;
    for (g, c) in classes.into_iter().enumerate() {
        if c == Some('K') {
            last = Some(g);
        }
    }
    last
}

/// [`last_k_by`] over a class string.
#[cfg(test)]
pub(crate) fn last_k(classes: &str) -> Option<usize> {
    last_k_by(classes.chars().map(Some))
}

/// [`last_k_by`] over a frame's per-group classes.
#[cfg(test)]
pub(crate) fn last_k_of(classes: &[Option<char>]) -> Option<usize> {
    last_k_by(classes.iter().copied())
}

#[cfg(test)]
pub(crate) fn tail_slots_per_group() -> usize {
    TAIL_SLOTS.iter().map(|s| s.1).sum::<usize>() + 1
}

#[cfg(test)]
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
    #[cfg(test)]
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
    // A table taller than a given stack height stacks at its own height (the stacking rule).
    let h = h.max(tabs.iter().map(|t| t.1).max().unwrap());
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

pub(crate) fn is_page_or_fixed(kind: &str) -> bool {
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
#[cfg(test)]
pub(crate) fn split(tables: &[Tab]) -> (BTreeMap<&'static str, usize>, Vec<Tab>, Vec<Vec<Tab>>) {
    let tabs: Vec<&Tab> = tables.iter().filter(|t| t.kind != "LOCAL_BYTES").collect();
    let mut full = BTreeMap::new();
    let mut used = BTreeMap::new();
    for &(kind, n, hn, _) in &FULL {
        let top = tabs
            .iter()
            .filter(|t| t.kind == kind && t.vars == hn)
            .count();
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

#[cfg(test)]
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
#[cfg(test)]
enum Order {
    Height,
    Cells,
    Width,
}

#[cfg(test)]
fn pack_tail_one(
    rest: &[Tab],
    slots: &BTreeMap<&str, usize>,
    order: Order,
    cap: usize,
    maxp: usize,
) -> Option<Vec<Vec<Tab>>> {
    let mut sorted: Vec<Tab> = rest.to_vec();
    match order {
        Order::Height => sorted.sort_by(|a, b| {
            (
                std::cmp::Reverse(a.vars),
                std::cmp::Reverse(a.cells()),
                &a.kind,
            )
                .cmp(&(
                    std::cmp::Reverse(b.vars),
                    std::cmp::Reverse(b.cells()),
                    &b.kind,
                ))
        }),
        Order::Cells => sorted.sort_by(|a, b| {
            (
                std::cmp::Reverse(a.cells()),
                std::cmp::Reverse(a.vars),
                &a.kind,
            )
                .cmp(&(
                    std::cmp::Reverse(b.cells()),
                    std::cmp::Reverse(b.vars),
                    &b.kind,
                ))
        }),
        Order::Width => sorted.sort_by(|a, b| {
            (
                std::cmp::Reverse(a.width),
                std::cmp::Reverse(a.vars),
                &a.kind,
            )
                .cmp(&(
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
            if layout(&tail_stack(&cand), Some(cap)).1 <= maxp {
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

#[cfg(test)]
fn pack_tail(
    rest: &[Tab],
    slots: &BTreeMap<&str, usize>,
    cap: usize,
    maxp: usize,
) -> Option<Vec<Vec<Tab>>> {
    let mut best: Option<((usize, u128), Vec<Vec<Tab>>)> = None;
    for order in [Order::Height, Order::Cells, Order::Width] {
        let g = pack_tail_one(rest, slots, order, cap, maxp)?;
        let score = (
            g.len(),
            g.iter()
                .map(|grp| grp.iter().map(Tab::cells).sum::<u128>())
                .min()
                .unwrap_or(0),
        );
        if best.as_ref().is_none_or(|b| score < b.0) {
            best = Some((score, g));
        }
    }
    best.map(|b| b.1)
}

/// A block's slot plan.
#[derive(Debug)]
#[cfg(test)]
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
#[cfg(test)]
pub(crate) fn slot_pack(tables: &[Tab]) -> Result<SlotPlan, String> {
    let (full, rest, full_groups) = split(tables);
    let page: Vec<Tab> = {
        let mut p: Vec<Tab> = rest
            .iter()
            .filter(|t| is_page_or_fixed(&t.kind))
            .cloned()
            .collect();
        page_group_order(&mut p, |t| t.vars);
        p
    };
    for &(kind, max) in &PAGE_SLOTS {
        let n = page.iter().filter(|t| t.kind == kind).count();
        if n > max {
            return Err(format!("page slot {kind}: {n} tables over {max} slots"));
        }
    }
    let free: Vec<Tab> = rest
        .iter()
        .filter(|t| !is_page_or_fixed(&t.kind))
        .cloned()
        .collect();
    let slots: BTreeMap<&str, usize> = TAIL_SLOTS.iter().map(|s| (s.0, s.1)).collect();
    let mut tail = pack_tail(&free, &slots, CAP, MAXP).ok_or("a free table without a slot")?;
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
        + tail
            .iter()
            .map(|grp| layout(&tail_stack(grp), None).2)
            .sum::<u128>()
        + layout(&page_stack, None).2;
    let nsl = tail_slots_per_group();
    let closers = tail
        .iter()
        .filter(|grp| grp.iter().any(|t| t.kind == "KECCAK_RND"))
        .count();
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

/// The prover's slot packing of the tables outside the full groups (route 2): tail groups (largest first,
/// each height-descending) and the page group (height-descending). A kind outside the slot list gets one
/// slot a tail group (said once).
#[cfg(test)]
pub(crate) fn pack_rest(
    rest: &[Tab],
    cap: usize,
    maxp: usize,
) -> Result<(Vec<Vec<Tab>>, Vec<Vec<Tab>>), String> {
    let mut page: Vec<Tab> = rest
        .iter()
        .filter(|t| is_page_or_fixed(&t.kind))
        .cloned()
        .collect();
    page_group_order(&mut page, |t| t.vars);
    let free: Vec<Tab> = rest
        .iter()
        .filter(|t| !is_page_or_fixed(&t.kind))
        .cloned()
        .collect();
    let mut slots: BTreeMap<&str, usize> = TAIL_SLOTS.iter().map(|s| (s.0, s.1)).collect();
    for t in &free {
        if !slots.contains_key(t.kind.as_str()) {
            eprintln!(
                "ROUTE2 SLOT PACKER: kind {} has no slot; one slot a tail group",
                t.kind
            );
            slots.insert(t.kind.as_str(), 1);
        }
    }
    let mut tail = if free.is_empty() {
        Vec::new()
    } else {
        pack_tail(&free, &slots, cap, maxp).ok_or("a free table without a slot")?
    };
    tail.sort_by_key(|grp| std::cmp::Reverse(grp.iter().map(Tab::cells).sum::<u128>()));
    for grp in tail.iter_mut() {
        grp.sort_by_key(|t| std::cmp::Reverse(t.vars));
    }
    // The page group: one at the B3 stack; cut in canonical order where a test's small stack needs more.
    let mut pages: Vec<Vec<Tab>> = Vec::new();
    for t in page {
        let fits = pages.last().is_some_and(|g| {
            let mut s: Vec<(usize, usize)> = g.iter().map(|x| (x.width, x.vars)).collect();
            s.push((t.width, t.vars));
            layout(&s, Some(cap.max(t.vars))).1 <= maxp
        });
        if fits {
            pages.last_mut().expect("a page group").push(t);
        } else {
            pages.push(vec![t]);
        }
    }
    Ok((tail, pages))
}

/// A full CPU group: tables at 2^21, six a group.
pub(crate) const SLOT_CPU_VARS: usize = 21;
pub(crate) const SLOT_CPU_GROUP: usize = 6;
/// A full ECDAS group: tables at 2^17, seven a group (route 2, rule R2).
pub(crate) const SLOT_ECDAS_VARS: usize = 17;
pub(crate) const SLOT_ECDAS_GROUP: usize = 7;

/// The kinds the walk streams into walk groups (rule R2).
pub(crate) const WALK_KINDS: [&str; 10] = [
    "MEMW_R",
    "MEMW_W",
    "MEM_LOAD8",
    "MEM_LOADW",
    "MEM_LOAD2W",
    "MEM_STORE8",
    "MEM_STOREW",
    "MEM_STORE2W",
    "LT",
    "SHIFT",
];

/// The class lists as replayed (rule R2): the most of a kind one
/// group of the class held on the corpus and the three named one-machine statements.
pub(crate) const WALK_LIST: [(&str, usize); 7] = [
    ("LT", 1),
    ("MEMW_R", 1),
    ("MEMW_W", 8),
    ("MEM_LOAD8", 5),
    ("MEM_LOADW", 1),
    ("MEM_STORE8", 3),
    ("SHIFT", 4),
];
pub(crate) const FINISH_LIST: [(&str, usize); 39] = [
    ("ARITH256", 1),
    ("ARITH256_DIV", 1),
    ("ARITH256_WIDE", 1),
    ("BN254", 1),
    ("BRANCH", 4),
    // The v0.3.1 guest's byte-swap call table (ECALL -24, #1078): a finish table. One a group until
    // the fresh-statement census (route-2 e2e A2) says otherwise.
    ("BSWAP64", 1),
    ("BYTEWISE", 8),
    ("COPY_W", 3),
    ("CPU", 5),
    ("CPU32", 1),
    ("DVRM", 1),
    ("ECDAS", 4),
    ("ECDAS_BN254", 3),
    ("ECREC_W", 1),
    ("EQ", 4),
    ("FP254", 1),
    ("FP2_254", 2),
    ("FP2_381", 2),
    ("FP381", 2),
    ("JUMPDEST", 1),
    ("JUMPDEST_STEP", 1),
    ("KECCAK_RND", 3),
    ("KECCAK_W", 2),
    ("LT", 2),
    ("MEMW_R", 1),
    // At least the walk list's count (a walk group with a non-walk table, or the rest's leftovers, is F).
    ("MEMW_W", 8),
    ("MEM_LOAD2W", 1),
    ("MEM_LOAD8", 5),
    ("MEM_LOADW", 1),
    ("MEM_STORE2W", 1),
    ("MEM_STORE8", 3),
    ("MEM_STOREW", 1),
    ("MUL", 1),
    ("SHA256", 1),
    ("SHA256_ROUND", 1),
    ("SHA256_SCHEDULE", 1),
    ("SHIFT", 4),
    ("BLAKE2B", 1),
    ("BLAKE2B_ROUND", 2),
];

/// Each kind's marginal argue rows at its nominal height (piece 2, `R2P2 KIND`): what an absent slot of
/// the kind costs the masked program (MODEL).
pub(crate) const SLOT_MARGINAL_ROWS: [(&str, usize); 36] = [
    ("ARITH256", 4188),
    ("ARITH256_DIV", 3246),
    ("BN254", 12806),
    ("BRANCH", 990),
    ("BYTEWISE", 979),
    ("COPY_W", 3670),
    ("CPU", 2764),
    ("CPU32", 1440),
    ("DVRM", 1208),
    ("ECDAS", 8660),
    ("ECDAS_BN254", 8094),
    ("ECREC_W", 53546),
    ("EQ", 937),
    ("FP254", 4102),
    ("FP2_254", 18390),
    ("FP2_381", 23267),
    ("FP381", 15146),
    ("JUMPDEST", 2957),
    ("JUMPDEST_STEP", 528),
    ("KECCAK_RND", 23193),
    ("KECCAK_W", 13929),
    ("LOCAL_BYTES", 673),
    ("LT", 1095),
    ("MEMW_R", 971),
    ("MEMW_W", 921),
    ("MEM_LOAD2W", 2487),
    ("MEM_LOAD8", 901),
    ("MEM_LOADW", 2229),
    ("MEM_STORE2W", 1701),
    ("MEM_STORE8", 1849),
    ("MEM_STOREW", 1354),
    ("MUL", 1131),
    ("SHA256", 2204),
    ("SHA256_ROUND", 2797),
    ("SHA256_SCHEDULE", 2109),
    ("SHIFT", 2651),
];

/// A floor on the slot plan's finish (F) groups from the tables' kinds alone: the most
/// `ceil(n / c)` over the kinds only the finish class takes (`n` tables, `c` slots a group in
/// [`FINISH_LIST`]), and that kind. A kind the walk, a full group or the page group can take is left
/// out, so the floor never passes the plan's own count.
pub(crate) fn finish_groups_floor(counts: &BTreeMap<String, usize>) -> (usize, String) {
    let mut best = (0usize, String::new());
    for (kind, &n) in counts {
        let k = kind.as_str();
        if WALK_KINDS.contains(&k)
            || FULL.iter().any(|f| f.0 == k)
            || k == "ECDAS"
            || k == "LOCAL_BYTES"
            || is_page_or_fixed(k)
        {
            continue;
        }
        let Some(&(_, c)) = FINISH_LIST.iter().find(|l| l.0 == k) else {
            continue;
        };
        let groups = n.div_ceil(c);
        if groups > best.0 {
            best = (groups, kind.clone());
        }
    }
    best
}

/// Route 2, piece 4e: the slot packing streamed by class (rule R2 of D-ROUTE2-TAIL-fable). Tables arrive
/// one by one (`id` is the caller's handle, `streamed` whether the walk streamed it); each decision returns
/// the groups that close now, each in canonical order (height descending, arrival among equals).
/// - CPU at 2^21 during the walk: a full group every six (class C).
/// - Walk kinds the walk streams: one open walk group, closed depth-first when the next would pass the
///   polynomial budget (class W, full groups only); what is open when the rest begins goes to the finish.
/// - ECDAS at 2^17 in the rest: a full group every seven (class E).
/// - Pages and once-a-block tables: the page group at the finish (class P).
/// - Everything else, the walk's and CPU's leftovers at the rest's start and ECDAS's at the finish: one open
///   finish group, closed depth-first (class F); the last carries the polynomial count p.
///
/// The prover's packer and the early statement's replay run the same machine, so they cut the same groups.
#[derive(Clone)]
pub(crate) struct SlotStream {
    cap: usize,
    maxp: usize,
    cpu: Vec<Tab>,
    ecdas: Vec<Tab>,
    walk: Vec<Tab>,
    finish: Vec<Tab>,
    in_rest: bool,
    page: Vec<Tab>,
    /// Route 2 pair, the prefix range: KECCAK_RND tables bound for the finish class (its short last
    /// own K group, sent table by table) wait in `keccak_wait` until the open finish group holds
    /// another kind and takes one without closing. A finish group of KECCAK_RND tables alone (and
    /// its closer) classifies as K, and a short K ahead of the terminal's last K is refused.
    hold_keccak: bool,
    keccak_wait: Vec<Tab>,
    /// Each closed group's class and kinds, in close order.
    pub(crate) closed: Vec<(char, BTreeMap<String, usize>, usize)>,
}

impl SlotStream {
    pub(crate) fn new(cap: usize, maxp: usize) -> Self {
        Self {
            cap,
            maxp,
            cpu: Vec::new(),
            ecdas: Vec::new(),
            walk: Vec::new(),
            finish: Vec::new(),
            in_rest: false,
            page: Vec::new(),
            hold_keccak: false,
            keccak_wait: Vec::new(),
            closed: Vec::new(),
        }
    }

    /// The pair's prefix range: hold KECCAK_RND finish tables until a finish group with another kind
    /// can take them (see `hold_keccak`).
    pub(crate) fn holding_keccak(mut self) -> Self {
        self.hold_keccak = true;
        self
    }

    fn close(&mut self, class: char, g: Vec<Tab>) -> Vec<usize> {
        let mut kinds = BTreeMap::new();
        for t in &g {
            *kinds.entry(t.kind.clone()).or_insert(0) += 1;
        }
        let polys = layout(&tail_stack(&g), Some(self.cap)).1;
        self.closed.push((class, kinds, polys));
        let mut g = g;
        g.sort_by_key(|t| std::cmp::Reverse(t.vars));
        g.into_iter().map(|t| t.air).collect()
    }

    /// Depth-first into the open group of `class`: the group closes when `t` would pass the budget, or
    /// when the class list's slots of `t`'s kind are all taken (so every closed group stays inside its
    /// list and admission never refuses the packer's own statement for a multiplicity).
    fn depth(&mut self, class: char, t: Tab) -> Vec<Vec<usize>> {
        let closes = self.closes(class, &t);
        let open = if class == 'W' {
            &mut self.walk
        } else {
            &mut self.finish
        };
        if closes {
            let full = std::mem::replace(open, vec![t]);
            return vec![self.close(class, full)];
        }
        open.push(t);
        Vec::new()
    }

    /// Whether `t` closes the open group of `class` ([`Self::depth`]): the group is not empty and
    /// `t`'s kind slots are all taken or `t` would pass the polynomial budget.
    fn closes(&self, class: char, t: &Tab) -> bool {
        let cap = class_list(class)
            .iter()
            .find(|l| l.0 == t.kind)
            .map(|l| l.1);
        let open = if class == 'W' {
            &self.walk
        } else {
            &self.finish
        };
        let taken = open.iter().filter(|x| x.kind == t.kind).count();
        let kind_full = cap.is_some_and(|c| taken >= c);
        let mut cand = open.clone();
        cand.push(t.clone());
        !open.is_empty() && (kind_full || layout(&tail_stack(&cand), Some(self.cap)).1 > self.maxp)
    }

    /// Into the finish class. Under `hold_keccak` a KECCAK_RND table waits, and the waiting ones join
    /// the open finish group only while it holds another kind and takes them without closing, so a
    /// closed finish group never holds KECCAK_RND tables alone.
    fn finish_depth(&mut self, t: Tab) -> Vec<Vec<usize>> {
        if !self.hold_keccak {
            return self.depth('F', t);
        }
        let closed = if t.kind == "KECCAK_RND" {
            self.keccak_wait.push(t);
            Vec::new()
        } else {
            self.depth('F', t)
        };
        while let Some(k) = self.keccak_wait.first() {
            let other = self.finish.iter().any(|x| x.kind != "KECCAK_RND");
            if !other || self.closes('F', k) {
                break;
            }
            let k = self.keccak_wait.remove(0);
            self.finish.push(k);
        }
        closed
    }

    /// The rest begins: the open walk group's tables and the CPU leftovers go to the finish class.
    fn begin_rest(&mut self) -> Vec<Vec<usize>> {
        let mut closed = Vec::new();
        if self.in_rest {
            return closed;
        }
        self.in_rest = true;
        let left: Vec<Tab> = std::mem::take(&mut self.walk)
            .into_iter()
            .chain(std::mem::take(&mut self.cpu))
            .collect();
        for t in left {
            closed.extend(self.finish_depth(t));
        }
        closed
    }

    /// Table `id` of `kind` and `shape` arrives (`streamed`: the walk streamed it): the groups that close now.
    pub(crate) fn place(
        &mut self,
        id: usize,
        kind: &str,
        shape: (usize, usize),
        streamed: bool,
    ) -> Vec<Vec<usize>> {
        let t = Tab {
            air: id,
            kind: kind.to_string(),
            width: shape.0,
            vars: shape.1,
        };
        let mut closed = Vec::new();
        if !streamed {
            closed.extend(self.begin_rest());
        }
        if is_page_or_fixed(kind) {
            self.page.push(t);
        } else if !self.in_rest && kind == "CPU" && shape.1 == SLOT_CPU_VARS {
            self.cpu.push(t);
            if self.cpu.len() == SLOT_CPU_GROUP {
                let g = std::mem::take(&mut self.cpu);
                closed.push(self.close('C', g));
            }
        } else if self.in_rest && kind == "ECDAS" && shape.1 == SLOT_ECDAS_VARS {
            self.ecdas.push(t);
            if self.ecdas.len() == SLOT_ECDAS_GROUP {
                let g = std::mem::take(&mut self.ecdas);
                closed.push(self.close('E', g));
            }
        } else if streamed && !self.in_rest && WALK_KINDS.contains(&kind) {
            closed.extend(self.depth('W', t));
        } else {
            closed.extend(self.finish_depth(t));
        }
        closed
    }

    /// Tail groups still open (walk and finish).
    pub(crate) fn open_groups(&self) -> usize {
        usize::from(!self.walk.is_empty())
            + usize::from(!self.finish.is_empty() || !self.keccak_wait.is_empty())
    }

    /// The finish: the walk's leftovers if the rest never began, ECDAS's leftovers, the open finish group,
    /// then the page group (cut in canonical order only where a small stack needs it).
    pub(crate) fn finish(&mut self) -> Vec<Vec<usize>> {
        let mut closed = self.begin_rest();
        for t in std::mem::take(&mut self.ecdas) {
            closed.extend(self.finish_depth(t));
        }
        // KECCAK_RND tables no finish group with another kind could take: placed as without the
        // hold (their group may classify as K; admission refuses a short one before the last K).
        for t in std::mem::take(&mut self.keccak_wait) {
            closed.extend(self.depth('F', t));
        }
        let last = std::mem::take(&mut self.finish);
        if !last.is_empty() {
            closed.push(self.close('F', last));
        }
        let mut page = std::mem::take(&mut self.page);
        page_group_order(&mut page, |t| t.vars);
        let mut groups: Vec<Vec<Tab>> = Vec::new();
        for t in page {
            let fits = groups.last().is_some_and(|g| {
                let mut s: Vec<(usize, usize)> = g.iter().map(|x| (x.width, x.vars)).collect();
                s.push((t.width, t.vars));
                layout(&s, Some(self.cap)).1 <= self.maxp
            });
            if fits {
                groups.last_mut().expect("a page group").push(t);
            } else {
                groups.push(vec![t]);
            }
        }
        for g in groups {
            closed.push(self.close('P', g));
        }
        closed
    }

    /// The tuple (K is the caller's), each class's polynomials, and the absent slots and their modelled
    /// rows: a walk group against [`WALK_LIST`], a finish group against [`FINISH_LIST`] (a kind past its
    /// list counted as overflow).
    pub(crate) fn report(&self) -> String {
        let marg = |k: &str| {
            SLOT_MARGINAL_ROWS
                .iter()
                .find(|m| m.0 == k)
                .map_or(4000, |m| m.1)
        };
        let count = |c: char| self.closed.iter().filter(|g| g.0 == c).count();
        let polys = |c: char| -> Vec<usize> {
            self.closed
                .iter()
                .filter(|g| g.0 == c)
                .map(|g| g.2)
                .collect()
        };
        let (mut absent, mut rows, mut overflow) = (0usize, 0usize, Vec::new());
        for (class, kinds, _) in &self.closed {
            let list: &[(&str, usize)] = match class {
                'W' => &WALK_LIST,
                'F' => &FINISH_LIST,
                _ => continue,
            };
            for &(k, n) in list {
                let have = kinds.get(k).copied().unwrap_or(0);
                absent += n.saturating_sub(have);
                rows += n.saturating_sub(have) * marg(k);
            }
            for (k, &have) in kinds {
                let n = list.iter().find(|l| l.0 == k).map_or(0, |l| l.1);
                if have > n {
                    overflow.push(format!("{class}:{k}:{have}>{n}"));
                }
            }
            if !kinds.contains_key("KECCAK_RND") {
                absent += 1;
                rows += marg("LOCAL_BYTES");
            }
        }
        let classes: String = self.closed.iter().map(|g| g.0).collect();
        format!(
            "tuple CPU {} E {} Tw {} Tf {} p {} · W polys {:?} · F polys {:?} · absent slots {absent} · absent rows {rows} · overflow {overflow:?} · classes {classes}",
            count('C'),
            count('E'),
            count('W'),
            count('F'),
            polys('F').last().copied().unwrap_or(0),
            polys('W'),
            polys('F'),
        )
    }
}

// ======================= piece 7: slot records, schedule digest, checker =======================

/// Every kind a slot record can name, by its record id (the index).
pub(crate) const RECORD_KINDS: [&str; 49] = [
    "ARITH256",
    "ARITH256_DIV",
    "BN254",
    "BRANCH",
    "BYTEWISE",
    "COPY_W",
    "CPU",
    "CPU32",
    "DVRM",
    "ECDAS",
    "ECDAS_BN254",
    "ECREC_W",
    "EQ",
    "FP254",
    "FP2_254",
    "FP2_381",
    "FP381",
    "JUMPDEST",
    "JUMPDEST_STEP",
    "KECCAK_RND",
    "KECCAK_W",
    "LT",
    "MEMW_R",
    "MEMW_W",
    "MEM_LOAD2W",
    "MEM_LOAD8",
    "MEM_LOADW",
    "MEM_STORE2W",
    "MEM_STORE8",
    "MEM_STOREW",
    "MUL",
    "SHA256",
    "SHA256_ROUND",
    "SHA256_SCHEDULE",
    "SHIFT",
    "LOCAL_BYTES",
    "PAGE_W",
    "PAGE_Z",
    "PAGE_P",
    "DECODE",
    "BITWISE",
    "REGISTER",
    "HALT",
    "KECCAK_RC",
    "SHA256_K",
    "BSWAP64",
    "ARITH256_WIDE",
    "BLAKE2B",
    "BLAKE2B_ROUND",
];

/// Bytes of one slot record: kind id, presence, log height, class, then the table's first cell in the
/// group's stack (u32 LE) and, for a page table, its base's page number (u32 LE). A multiple of 4.
pub(crate) const RECORD_BYTES: usize = 12;

/// A class's slot list (kind, slots), in record order.
pub(crate) fn class_list(class: char) -> Vec<(&'static str, usize)> {
    match class {
        'K' => vec![("KECCAK_RND", 5), ("LOCAL_BYTES", 1)],
        'C' => vec![("CPU", SLOT_CPU_GROUP)],
        'E' => vec![("ECDAS", SLOT_ECDAS_GROUP)],
        'W' => WALK_LIST.to_vec(),
        'F' => FINISH_LIST
            .iter()
            .copied()
            .chain([("LOCAL_BYTES", 1)])
            .collect(),
        'P' => PAGE_SLOTS.to_vec(),
        _ => Vec::new(),
    }
}

/// A group's class from its tables (kind, log height) and its stack's polynomial count, in priority K, C,
/// E, P, W, F; `None` when no class admits it. W at most [`MAXP`] polynomials (KEY_VERSION 4): a walk group
/// the packer closes short (a kind's list slots full) keeps the walk class, its caps and its opening
/// envelope (`opening_envelope`'s W at 1..=4 polynomials), instead of paying an F group's. F only at most
/// [`MAXP`] polynomials (the F certificate's cell budget).
pub(crate) fn class_of(tables: &[(String, usize)], polys: usize) -> Option<char> {
    let only = |f: &dyn Fn(&(String, usize)) -> bool| tables.iter().all(f);
    let n = tables.len();
    if only(&|t| (t.0 == "KECCAK_RND" && t.1 == 16) || t.0 == "LOCAL_BYTES")
        && tables.last().is_some_and(|t| t.0 == "LOCAL_BYTES")
    {
        return Some('K');
    }
    if n == SLOT_CPU_GROUP && only(&|t| t.0 == "CPU" && t.1 == SLOT_CPU_VARS) {
        return Some('C');
    }
    if n == SLOT_ECDAS_GROUP && only(&|t| t.0 == "ECDAS" && t.1 == SLOT_ECDAS_VARS) {
        return Some('E');
    }
    if only(&|t| is_page_or_fixed(&t.0)) {
        return Some('P');
    }
    let fits = |class: char| {
        let list = class_list(class);
        let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
        for t in tables {
            *counts.entry(t.0.as_str()).or_default() += 1;
        }
        counts
            .iter()
            .all(|(k, &c)| list.iter().find(|l| l.0 == *k).is_some_and(|l| c <= l.1))
    };
    if polys <= MAXP && only(&|t| WALK_KINDS.contains(&t.0.as_str())) && fits('W') {
        return Some('W');
    }
    // F only within the walk's [`MAXP`] polynomials: the F certificate's premise (at most `MAXP` stack
    // polynomials, so at most `MAXP · 2^cap` raw cells). A finish table that alone needs more is no
    // class's group (`slot_schedule` refuses it) rather than an uncertified F group.
    if polys <= MAXP && fits('F') {
        return Some('F');
    }
    None
}

/// Route 2's classes in canonical order. A group's commit-time label is
/// `(1 + its class's position) · 2^24 + its rank among its class's groups`
/// ([`class_label`]); a group no class admits is labelled by its rank among such
/// groups, below `2^24` (class 0, first), so no two groups share a label and the
/// labels sort into the canonical order.
pub(crate) const CLASS_ORDER: [char; 6] = ['K', 'C', 'W', 'E', 'F', 'P'];

/// The bits of a class label that hold the rank.
pub(crate) const CLASS_RANK_BITS: u32 = 24;

/// The label of the `rank`-th group of `class` (`None`: not a class, or the rank past `2^24`).
pub(crate) fn class_label(class: char, rank: usize) -> Option<usize> {
    let c = CLASS_ORDER.iter().position(|&k| k == class)?;
    (rank < 1 << CLASS_RANK_BITS).then_some(((c + 1) << CLASS_RANK_BITS) | rank)
}

/// Labels groups one after another: a group by its class and its rank among the earlier groups of
/// that class (no class: class 0). The packer labels groups as they close; the verifier labels the
/// statement's groups in canonical order, where each class's groups keep their close order, so the
/// two agree group for group.
#[derive(Clone, Debug, Default)]
pub(crate) struct Labeler {
    ranks: [usize; CLASS_ORDER.len() + 1],
}

impl Labeler {
    /// The next group's label, by its class.
    pub(crate) fn label(&mut self, class: Option<char>) -> usize {
        let c = class
            .and_then(|class| CLASS_ORDER.iter().position(|&k| k == class))
            .map_or(0, |c| c + 1);
        let rank = self.ranks[c];
        self.ranks[c] += 1;
        assert!(rank < 1 << CLASS_RANK_BITS, "a class past 2^24 groups");
        (c << CLASS_RANK_BITS) | rank
    }
}

/// Route 2 on the two-machine pair: the label bit that holds a group's owner, below the class field
/// (label = `(1 + class) · 2^24 + owner · 2^23 + rank`). Owner 0 = the prefix owner (the worker, the first
/// windows; every group of one machine); owner 1 = the terminal owner. The P group is always owner 0.
pub(crate) const OWNER_BIT: u32 = 23;

/// The classes a split record counts, in record order: per class the number of TRAILING owner-1 groups.
pub(crate) const SPLIT_CLASSES: [char; 5] = ['K', 'C', 'W', 'E', 'F'];

/// A pair statement's split record ([`SPLIT_CLASSES`]); absent for one machine, never all zero.
pub(crate) type Split = [u8; 5];

/// The label of the `rank`-th group of `class` among `owner`'s (`None`: not a class, owner past 1, P owned
/// by 1, or the rank past `2^23`).
pub(crate) fn owned_class_label(class: char, owner: usize, rank: usize) -> Option<usize> {
    if owner > 1 || (owner == 1 && class == 'P') || rank >= 1 << OWNER_BIT {
        return None;
    }
    class_label(class, rank).map(|label| label | (owner << OWNER_BIT))
}

/// Labels a pair owner's groups one after another, by class and owner ([`owned_class_label`]); a group no
/// class admits is refused (a pair statement has none: its rank would alias the other owner's).
#[derive(Clone, Debug)]
pub(crate) struct OwnedLabeler {
    owner: usize,
    ranks: [usize; CLASS_ORDER.len()],
}

impl OwnedLabeler {
    pub(crate) fn new(owner: usize) -> Self {
        Self {
            owner,
            ranks: [0; CLASS_ORDER.len()],
        }
    }

    /// The next group's label (P always owner 0).
    pub(crate) fn label(&mut self, class: Option<char>) -> Result<usize, String> {
        let class = class.ok_or("route 2 pair: a group no class admits")?;
        let c = CLASS_ORDER
            .iter()
            .position(|&k| k == class)
            .ok_or("route 2 pair: an unknown class")?;
        let owner = if class == 'P' { 0 } else { self.owner };
        let rank = self.ranks[c];
        self.ranks[c] += 1;
        owned_class_label(class, owner, rank)
            .ok_or_else(|| format!("route 2 pair: no label for class {class} rank {rank}"))
    }
}

/// The split record of a pair statement's groups from their labels (by statement place): per
/// [`SPLIT_CLASSES`] the count of owner-1 groups; `None` when there is none (one machine).
pub(crate) fn split_of_labels(labels: &[usize]) -> Result<Option<Split>, String> {
    let mut split = [0u8; 5];
    for &label in labels {
        if label >> OWNER_BIT & 1 == 0 {
            continue;
        }
        let c = (label >> CLASS_RANK_BITS)
            .checked_sub(1)
            .and_then(|c| CLASS_ORDER.get(c))
            .ok_or("route 2 pair: an owner-1 label of no class")?;
        let x = SPLIT_CLASSES
            .iter()
            .position(|k| k == c)
            .ok_or("route 2 pair: an owner-1 P group")?;
        split[x] = split[x]
            .checked_add(1)
            .ok_or("route 2 pair: more than 255 owner-1 groups of a class")?;
    }
    Ok((split != [0; 5]).then_some(split))
}

/// ★ Each statement group's commit-time label from its class (statement order) and the split record: ONE
/// function for every verifier (the host's, the plan's, the fixed route's) and the prover's check.
/// `None` = one machine: today's [`Labeler`] labels. With a split: a present all-zero record is refused;
/// per class X of n groups, `t[X] > n` is refused; the group at place i among X's is owner
/// `[i >= n - t[X]]`, of rank `i - owner · (n - t[X])`; P (no byte) is owner 0; a group no class admits is
/// refused.
pub(crate) fn split_labels(
    classes: &[Option<char>],
    split: Option<&Split>,
) -> Result<Vec<usize>, String> {
    let Some(split) = split else {
        let mut labeler = Labeler::default();
        return Ok(classes.iter().map(|&class| labeler.label(class)).collect());
    };
    if *split == [0; 5] {
        return Err("route 2 pair: a split record of all zeros".into());
    }
    let count = |x: char| classes.iter().filter(|&&c| c == Some(x)).count();
    for (x, &t) in SPLIT_CLASSES.iter().zip(split) {
        let n = count(*x);
        if usize::from(t) > n {
            return Err(format!(
                "route 2 pair: the split record names {t} owner-1 groups of class {x}, of {n}"
            ));
        }
    }
    let mut seen = [0usize; CLASS_ORDER.len()];
    classes
        .iter()
        .map(|&class| {
            let class = class.ok_or("route 2 pair: a group no class admits")?;
            let c = CLASS_ORDER
                .iter()
                .position(|&k| k == class)
                .ok_or("route 2 pair: an unknown class")?;
            let i = seen[c];
            seen[c] += 1;
            let (owner, rank) = match SPLIT_CLASSES.iter().position(|&k| k == class) {
                Some(x) => {
                    let first = count(class) - usize::from(split[x]);
                    if i >= first { (1, i - first) } else { (0, i) }
                }
                None => (0, i),
            };
            owned_class_label(class, owner, rank)
                .ok_or_else(|| format!("route 2 pair: no label for class {class} rank {rank}"))
        })
        .collect()
}

/// Route 2's canonical order from each group's label (by commit index): `canon[g]` is group `g`'s place,
/// the groups sorted by label (class, then close order within the class).
pub(crate) fn canonical_order(labels: &[usize]) -> Vec<usize> {
    let mut by_place: Vec<usize> = (0..labels.len()).collect();
    by_place.sort_by_key(|&g| labels[g]);
    let mut canon = vec![0; labels.len()];
    for (place, &g) in by_place.iter().enumerate() {
        canon[g] = place;
    }
    canon
}

/// Route 2's statement groups: `groups` (by commit index) placed by `canon`, and the LOCAL_BYTES tables
/// (AIR indices from `base`) renumbered in their stated order, so the `j`-th group with a local sender
/// ends with table `base + j` as the frame requires. Every LOCAL_BYTES table is the same AIR at the same
/// height, so a table's number moves nothing it is proved or checked under.
pub(crate) fn stated_groups(groups: &[Vec<u32>], canon: &[usize], base: usize) -> Vec<Vec<u32>> {
    let mut placed = vec![Vec::new(); canon.len()];
    for (g, &place) in canon.iter().enumerate() {
        placed[place] = groups[g].clone();
    }
    let mut j = 0u32;
    for group in &mut placed {
        for table in group.iter_mut() {
            if *table as usize >= base {
                *table = base as u32 + j;
                j += 1;
            }
        }
    }
    placed
}

/// Each group's label, groups given in order as (kind, width, log height) lists; each group's
/// polynomial count from its stack under `cap`, as phase A lays it out.
pub(crate) fn labels_of_groups(
    groups: &[Vec<(String, usize, usize)>],
    cap: multilinear::whir_chain::StackVars,
) -> Result<Vec<usize>, String> {
    let mut labeler = Labeler::default();
    groups
        .iter()
        .map(|tables| {
            let shapes: Vec<(usize, usize)> = tables.iter().map(|t| (t.1, t.2)).collect();
            let polys = stark::multilinear_table::global_layout(&shapes, cap)
                .map_err(|e| format!("{e:?}"))?
                .num_polys();
            let kinds: Vec<(String, usize)> = tables.iter().map(|t| (t.0.clone(), t.2)).collect();
            Ok(labeler.label(class_of(&kinds, polys)))
        })
        .collect()
}

/// Each statement group's tables (kind, log height), in statement order.
pub(crate) fn frame_group_tables(
    frame: &crate::block_whir::BlockFrame,
) -> Vec<Vec<(String, usize)>> {
    let refs = frame.airs.air_refs();
    let mut at = 0usize;
    frame
        .sizes
        .iter()
        .map(|&size| {
            let members = &frame.order[at..at + size];
            at += size;
            members
                .iter()
                .map(|&air| (kind_of(refs[air].name()), frame.shapes[air].1))
                .collect()
        })
        .collect()
}

/// Each statement group's class ([`class_of`] over its tables and its stack's polynomials).
pub(crate) fn frame_classes(frame: &crate::block_whir::BlockFrame) -> Vec<Option<char>> {
    frame_group_tables(frame)
        .iter()
        .zip(&frame.stack_layouts)
        .map(|(tables, layout)| class_of(tables, layout.num_polys()))
        .collect()
}

/// [`frame_classes`]' entry of group `g` alone (`None` past the frame's groups), without the
/// other groups' tables.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn frame_class(frame: &crate::block_whir::BlockFrame, g: usize) -> Option<char> {
    let at: usize = frame.sizes.get(..g)?.iter().sum();
    let size = *frame.sizes.get(g)?;
    let layout = frame.stack_layouts.get(g)?;
    let refs = frame.airs.air_refs();
    let tables: Vec<(String, usize)> = frame.order[at..at + size]
        .iter()
        .map(|&air| (kind_of(refs[air].name()), frame.shapes[air].1))
        .collect();
    class_of(&tables, layout.num_polys())
}

/// Each statement group's commit-time label, the verifier's own: its class from its tables, its rank
/// among the earlier groups of that class in statement order.
/// With a pair's split record the labels are [`split_labels`]'; a split it refuses gives today's
/// labels here (which no proof under the split matches): [`route2_admit`] is the refusing entry.
#[cfg(test)]
pub(crate) fn frame_labels(frame: &crate::block_whir::BlockFrame) -> Vec<usize> {
    let classes = frame_classes(frame);
    split_labels(&classes, frame.split.as_ref())
        .or_else(|_| split_labels(&classes, None))
        .expect("labels without a split never fail")
}

/// One block's slot schedule: the class sequence, the records, their digest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SlotSchedule {
    pub classes: String,
    pub records: Vec<u8>,
    pub digest: multilinear::whir_commit::Commitment,
    /// Per group, each member's slot (its record's index in the block's records): the map from a
    /// group's member order to B1's kind-major slots (route 2, B4b).
    pub member_slots: Vec<Vec<usize>>,
}

/// The schedule of a statement's groups, recomputed by the host from what `block_frame` derived
/// (its exact partition over the ELF's and the runtime's pages, its stacks). Refuses a group no class
/// admits, a group not in canonical order (log heights non-increasing, a LOCAL_BYTES closer last), and a
/// kind past its class list.
#[cfg(test)]
pub(crate) fn slot_schedule(frame: &crate::block_whir::BlockFrame) -> Result<SlotSchedule, String> {
    let refs = frame.airs.air_refs();
    let first_page =
        crate::block_whir::first_page_index(&frame.airs).map_err(|e| format!("{e:?}"))?;
    let mut classes = String::new();
    let mut records = Vec::new();
    let mut member_slots = Vec::with_capacity(frame.sizes.len());
    let mut at = 0usize;
    for (g, &size) in frame.sizes.iter().enumerate() {
        let members = &frame.order[at..at + size];
        at += size;
        let tables: Vec<(String, usize)> = members
            .iter()
            .map(|&air| (kind_of(refs[air].name()), frame.shapes[air].1))
            .collect();
        let class = class_of(&tables, frame.stack_layouts[g].num_polys())
            .ok_or_else(|| format!("group {g}: no slot class admits it"))?;
        // Canonical order: heights non-increasing, the closer last.
        let own: Vec<&(String, usize)> = tables.iter().filter(|t| t.0 != "LOCAL_BYTES").collect();
        if own.windows(2).any(|w| w[0].1 < w[1].1) {
            return Err(format!(
                "group {g}: not in canonical (height-descending) order"
            ));
        }
        if tables
            .iter()
            .position(|t| t.0 == "LOCAL_BYTES")
            .is_some_and(|p| p + 1 != tables.len())
        {
            return Err(format!("group {g}: the closer is not last"));
        }
        classes.push(class);
        let layout = &frame.stack_layouts[g];
        // The first column of each table, in the group's column order.
        let mut column = 0usize;
        let mut firsts = Vec::with_capacity(size);
        for &air in members {
            let p = layout
                .placement(column)
                .ok_or("a table past the stack's columns")?;
            firsts.push(((p.poly as u64) << p.n_stack) + p.offset as u64);
            column += frame.shapes[air].0;
        }
        let list = class_list(class);
        let mut used = vec![false; size];
        let mut slot_of = vec![usize::MAX; size];
        for (kind, slots) in list {
            let kind_id = RECORD_KINDS
                .iter()
                .position(|k| *k == kind)
                .map_or(255u8, |i| i as u8);
            let mut taken = 0usize;
            for (i, &air) in members.iter().enumerate() {
                if taken == slots {
                    break;
                }
                if used[i] || tables[i].0 != kind {
                    continue;
                }
                used[i] = true;
                slot_of[i] = records.len() / RECORD_BYTES;
                taken += 1;
                // Review R-ROUTE2-D10B I1: a page kind's aux is its page table's base >> 12; a
                // page AIR outside the page-table range is an error, never a silent 0.
                let aux = if kind.starts_with("PAGE") {
                    air.checked_sub(first_page)
                        .and_then(|i| frame.page_tables.get(i))
                        .map(|t| (t.base >> 12) as u32)
                        .ok_or("a page kind's AIR outside the page tables")?
                } else {
                    0
                };
                let offset = u32::try_from(firsts[i]).map_err(|_| "an offset past 2^32 cells")?;
                records.extend_from_slice(&[kind_id, 1, tables[i].1 as u8, class as u8]);
                records.extend_from_slice(&offset.to_le_bytes());
                records.extend_from_slice(&aux.to_le_bytes());
            }
            for _ in taken..slots {
                records.extend_from_slice(&[kind_id, 0, 0, class as u8]);
                records.extend_from_slice(&[0u8; 8]);
            }
        }
        if let Some(i) = used.iter().position(|u| !u) {
            return Err(format!(
                "group {g}: {} past its class {class} list",
                tables[i].0
            ));
        }
        member_slots.push(slot_of);
    }
    // Canonical order: the classes sorted (K, C, W, E, F, P), one page group, last.
    let rank = |c: char| CLASS_ORDER.iter().position(|&k| k == c);
    let ranks: Vec<Option<usize>> = classes.chars().map(rank).collect();
    if ranks.windows(2).any(|w| w[0] > w[1]) {
        return Err(format!("the classes {classes} are not in canonical order"));
    }
    if classes.matches('P').count() != 1 || !classes.ends_with('P') {
        return Err(format!("the classes {classes}: not one page group, last"));
    }
    let digest = crate::statement::elf_digest(&records);
    Ok(SlotSchedule {
        classes,
        records,
        digest,
        member_slots,
    })
}

/// Whether route-2 admission governs `format`: the stack its slot classes are sized for, at most
/// [`MAXP`] polynomials of `2^`[`CAP`] cells a group. A verifier constant, never read from a proof.
/// Any other format (the fixtures' small stacks) is the generic base: its groups still take class
/// labels, and it makes no route-2 claim (no statement language, no slot schedule).
///
/// Review R-ROUTE2-D10B M1 (b): the page runs are pinned too ([`BLOCK_PAGE_RUN_LOG2`]): the fixed
/// program's PAGE_* bodies are the canonical ones under those runs (a PAGE_W is never a private
/// page, PAGE_Z / PAGE_P hold 1 to 16 pages), so a format at other runs is not route 2's.
///
/// Review R-ROUTE2-EMITINPUTS L2: the carried-root count a group is one round-0 tree for every
/// admissible `t` (1 to 4) only under one round-0 tree an index run
/// ([`multilinear::whir_chain::Round0Trees::One`]) and indexed groups
/// ([`crate::block_whir::GroupFold::Indexed`]) with index runs of at least 4 polynomials; so these
/// are pinned too, and the count is no entry constant.
///
/// [`BLOCK_PAGE_RUN_LOG2`]: crate::block_whir::BLOCK_PAGE_RUN_LOG2
pub(crate) fn route2_governs(format: &crate::block_whir::BlockFormat) -> bool {
    format.group_polys == MAXP
        && format.zf.whir_stack.get() == CAP
        && format.page_run_log2 == crate::block_whir::BLOCK_PAGE_RUN_LOG2
        && format.zf.whir_trees == multilinear::whir_chain::Round0Trees::One
        && format.group == crate::block_whir::GroupFold::Indexed
}
const _: () = assert!(multilinear::whir_chain::MAX_INDEX_POLYS >= MAXP);

/// Route-2 admission at the verifier entries, the host's (`verify_block_whir_traced`), the
/// recursion plan's (`whir_block`'s `derive_under`) and the cluster's no-map path: each group's
/// commit-time label ([`frame_labels`]), derived from the accepted frame. It refuses NOTHING (the
/// lead's ruling D14): the statement rules only the route-2 leaf needs ([`r2_statement_checks`])
/// are GOVERNANCE (`whir_block::r2_leaf_governs`): a statement failing one is not governed and
/// takes today's leaf, so the default verifier's accept set is main's.
pub(crate) fn route2_admit(
    frame: &crate::block_whir::BlockFrame,
    format: &crate::block_whir::BlockFormat,
) -> Result<Vec<usize>, String> {
    // A pair's split record: only under a governed format, and then it must be one this rule takes.
    if frame.split.is_some() && !route2_governs(format) {
        return Err("a pair's split record under a format route 2 does not govern".into());
    }
    split_labels(&frame_classes(frame), frame.split.as_ref())
}

/// ★ Route 2's statement rules (governance, D14; they were route-2 admission's until then): under
/// a governed format ([`route2_governs`]) the statement's groups must pass [`slot_schedule`]:
/// every group a class (an F over the cell budget has none), its members within the class's slot
/// multiplicities and in canonical order, the classes sorted `K* C* W* E* F* P` with exactly one
/// P, last; the F certificate's degree premise ([`check_f_degrees`]); no table reads a shifted row
/// (`route2_phase_c::check_no_shift`: the fixed entry has no claim reduction); the CPU tables in
/// record order are the CPU AIR order ([`check_cpu_record_order`], D10); the page bases
/// ([`check_page_bases`]); and D10's instance check (`whir_block::r2_admit_d10_instances`).
/// Returns the slot schedule. Every caller is governance or one of its parts (the ladder counts).
#[cfg(test)]
pub(crate) fn r2_statement_checks(
    frame: &crate::block_whir::BlockFrame,
    format: &crate::block_whir::BlockFormat,
) -> Result<SlotSchedule, String> {
    if !route2_governs(format) {
        return Err("route 2: the format is not route 2's".into());
    }
    let schedule = slot_schedule(frame)?;
    check_f_degrees(frame, &schedule.classes)?;
    crate::lfm::route2_phase_c::check_no_shift(frame)?;
    check_cpu_record_order(frame, &schedule)?;
    check_page_bases(frame)?;
    // Review R-ROUTE2-D10B M1 (a): D10's instance check as a statement check (every CPU,
    // REGISTER and PAGE_* table = its canonical body plus the cell value B1 derives).
    crate::lfm::whir_block::r2_admit_d10_instances(
        frame,
        &schedule.member_slots,
        &frame.proof_options,
    )?;
    Ok(schedule)
}

/// D10 for PAGE_* (piece B; the lead's ruling 12-13 ~03:05Z, option (b); C4's admission list and
/// D2's rebuild list): B1's aux word of a page table is `(base >> 12) as u32`, bits 12..43 of
/// the base, and the fixed program derives the base's two bus halves from it
/// ([`page_base_of_aux`], in-circuit `route2_phase_c::emit_page_base_halves`). That is injective
/// and exact exactly over the bases this rule admits: (i) a multiple of 4096 (page bases are
/// multiples of the page size 2^18 by construction, `page_w::check_page_base` and
/// `check_page_table`; asserted anyway) and (ii) sign-extended from bit 43 (bits 44..63 all equal
/// bit 43). Guest memory outside the low and the top 2^43 bytes is refused by the fast path
/// (completeness only).
pub(crate) fn page_base_admitted(base: u64) -> Result<(), String> {
    if !base.is_multiple_of(4096) {
        return Err(format!("page base {base:#x} is not a multiple of 4096"));
    }
    let top = base >> 43;
    if top != 0 && top != (1u64 << 21) - 1 {
        return Err(format!(
            "page base {base:#x} is not a sign-extended 44-bit address (guest memory outside the \
             low and the top 2^43 bytes)"
        ));
    }
    Ok(())
}

/// [`page_base_admitted`] over every page table of the statement.
#[cfg(test)]
pub(crate) fn check_page_bases(frame: &crate::block_whir::BlockFrame) -> Result<(), String> {
    for t in &frame.page_tables {
        page_base_admitted(t.base).map_err(|e| format!("{}: {e}", t.name()))?;
    }
    Ok(())
}

/// The page base B1's aux word stands for under [`page_base_admitted`]: bits 12..43 from `aux`,
/// bits 44..63 copies of bit 43 (aux's bit 31).
#[cfg(test)]
pub(crate) fn page_base_of_aux(aux: u32) -> u64 {
    let v = u64::from(aux) << 12;
    if aux >> 31 == 1 {
        v | !((1u64 << 44) - 1)
    } else {
        v
    }
}

/// Review R-ROUTE2-D10 M1 (C4's admission list): the statement's CPU tables in B1 record order
/// (group by group, kind-major within a group: [`SlotSchedule::member_slots`]) are `CPU[0]`,
/// `CPU[1]`, … in AIR order. D10's `theta` (the `ts_base` of a CPU slot the route covers) is
/// `4·Σ 2^h` over the CPU records before it; a CPU slot it does not cover (a full C group, a local
/// group) keeps its own AIR's `ts_base`, the AIR-order prefix sum (`tables::cpu::timestamp_bases`).
/// The two agree exactly when the orders do; under mixed coverage another order could give two
/// slots overlapping timestamp ranges (ECREC's unique-key premise, `ecrec.rs`). A statement-level
/// rule, so it holds when the verifier no longer emits the level-1 program per block.
#[cfg(test)]
pub(crate) fn check_cpu_record_order(
    frame: &crate::block_whir::BlockFrame,
    schedule: &SlotSchedule,
) -> Result<(), String> {
    let refs = frame.airs.air_refs();
    let is_cpu = |air: usize| kind_of(refs[air].name()) == "CPU";
    let mut by_record: Vec<(usize, usize)> = Vec::new();
    let mut at = 0usize;
    for (g, &size) in frame.sizes.iter().enumerate() {
        let members = frame
            .order
            .get(at..at + size)
            .ok_or_else(|| format!("group {g}: past the stated order"))?;
        at += size;
        let slots = schedule
            .member_slots
            .get(g)
            .filter(|s| s.len() == size)
            .ok_or_else(|| format!("group {g}: no member slots"))?;
        for (m, &air) in members.iter().enumerate() {
            if is_cpu(air) {
                by_record.push((slots[m], air));
            }
        }
    }
    by_record.sort_unstable();
    let stated: Vec<usize> = by_record.iter().map(|&(_, air)| air).collect();
    let air_order: Vec<usize> = (0..refs.len()).filter(|&air| is_cpu(air)).collect();
    if stated != air_order {
        let names =
            |airs: &[usize]| -> Vec<&str> { airs.iter().map(|&a| refs[a].name()).collect() };
        return Err(format!(
            "the CPU tables in record order are {:?}, not {:?} (AIR order)",
            names(&stated),
            names(&air_order)
        ));
    }
    Ok(())
}

/// The F certificate's constraint degree (`D_T = max(d_C + 1, 2)` of a table's batched rule): its
/// payload bound charges this many evaluations a constraint round. A verifier constant.
pub(crate) const F_CERT_DMAX: usize = 6;

/// The F certificate's degree premise at admission: every member of an F group has a batched-rule
/// degree at most [`F_CERT_DMAX`] at its stated height. (The cell premise is [`class_of`]'s
/// four-polynomial limit.)
#[cfg(test)]
pub(crate) fn check_f_degrees(
    frame: &crate::block_whir::BlockFrame,
    classes: &str,
) -> Result<(), String> {
    let refs = frame.airs.air_refs();
    let mut at = 0usize;
    for (g, (&size, class)) in frame.sizes.iter().zip(classes.chars()).enumerate() {
        let members = &frame.order[at..at + size];
        at += size;
        if class != 'F' {
            continue;
        }
        for &air in members {
            let (width, vars) = frame.shapes[air];
            let layout = crate::multilinear_prove::layout_of(refs[air], width, vars)
                .map_err(|e| format!("group {g}: {e:?}"))?;
            let degree = stark::multilinear_table::ArgueShape::of(&layout.statement()).degree;
            if degree > F_CERT_DMAX {
                return Err(format!(
                    "group {g}: {} at degree {degree}, past the F certificate's {F_CERT_DMAX}",
                    refs[air].name()
                ));
            }
        }
    }
    Ok(())
}

/// Today's committed cells: each stated group at its own layout.
#[cfg(test)]
pub(crate) fn today_committed(groups: &[Vec<(usize, usize)>]) -> u128 {
    groups.iter().map(|g| layout(g, None).2).sum()
}

#[cfg(test)]
mod page_base_tests {
    use super::{page_base_admitted, page_base_of_aux, route2_governs};

    /// Review R-ROUTE2-D10B M1 (b): governance pins the page runs. The default format (runs of
    /// `2^BLOCK_PAGE_RUN_LOG2` pages) is governed; the same format at any other runs is not (the
    /// fixed program's canonical page bodies hold only under the pinned runs). Non-vacuous: each
    /// refused format differs from the governed one in its page runs alone.
    #[test]
    fn governance_pins_the_page_runs() {
        use crate::block_whir::{BLOCK_PAGE_RUN_LOG2, BlockFormat};
        assert_eq!(BlockFormat::DEFAULT.page_run_log2, BLOCK_PAGE_RUN_LOG2);
        assert!(route2_governs(&BlockFormat::DEFAULT));
        assert!(route2_governs(
            &BlockFormat::DEFAULT.with_page_run(BLOCK_PAGE_RUN_LOG2)
        ));
        for runs in (0..=6u8).filter(|&r| r != BLOCK_PAGE_RUN_LOG2) {
            assert!(
                !route2_governs(&BlockFormat::DEFAULT.with_page_run(runs)),
                "page runs 2^{runs}: not route 2's"
            );
        }
    }

    /// D10 for PAGE_* (the lead's ruling, condition (4)): the admission rule refuses a base whose
    /// bit 43 is clear with upper bits set, one whose bit 43 is set with upper bits clear, and one
    /// off 4096; it admits a low page, the stack page and the top page. Under it B1's aux
    /// (`(base >> 12) as u32`) is injective: [`page_base_of_aux`] gives the base back. Two bases
    /// whose aux differ only in the sign bit stay apart.
    #[test]
    fn page_bases_are_sign_extended_44_bit_addresses() {
        let admitted = [
            0u64,
            0x4_0000,
            0xE0_0000,
            0xFF00_0000,
            0x7FF_FFFC_0000,
            0xFFFF_FFFF_FFFC_0000,
            0xFFFF_F800_0000_0000,
        ];
        for base in admitted {
            page_base_admitted(base).unwrap_or_else(|e| panic!("{base:#x}: {e}"));
            let aux = (base >> 12) as u32;
            assert_eq!(page_base_of_aux(aux), base, "{base:#x}: aux {aux:#x}");
        }
        // The stack page: aux 0xFFFFFFC0, the halves the page AIR reads.
        let stack = 0xFFFF_FFFF_FFFC_0000u64;
        assert_eq!((stack >> 12) as u32, 0xFFFF_FFC0);
        assert_eq!(
            crate::tables::word_memory::halves(stack),
            (0xFFFC_0000, 0xFFFF_FFFF)
        );
        // Two aux words that differ only in the sign bit name two different admitted bases.
        let (a, b) = (0x7FFF_FFC0u32, 0xFFFF_FFC0u32);
        assert_ne!(page_base_of_aux(a), page_base_of_aux(b));
        assert_eq!(page_base_of_aux(a), 0x7FF_FFFC_0000);
        for (base, why) in [
            (0x0010_0000_0000_0000u64, "sign-extended"),
            (0x0000_0800_0000_0000u64, "sign-extended"),
            (0x7FFF_FFFF_FFFC_0000u64, "sign-extended"),
            (0x1800u64, "multiple of 4096"),
        ] {
            let e = page_base_admitted(base).expect_err("refused");
            assert!(e.contains(why), "{base:#x}: {e}");
        }
        // Without the rule aux collides: the stack page and the 44-bit page 0xFFF_FFFC_0000 (bit
        // 43 set, bits 44..63 clear) share one aux; the rule refuses the latter.
        assert_eq!((0xFFF_FFFC_0000u64 >> 12) as u32, (stack >> 12) as u32);
        assert!(page_base_admitted(0xFFF_FFFC_0000).is_err());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lfm::route2_open::emit_run_weight;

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
            _ => read_log(
                &std::env::var("CENSUS_LOG").expect("CENSUS_LOG or CENSUS_ELF+CENSUS_FILES"),
            ),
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
        assert_eq!(page_slots_total(), 58 + PAGE_Z_SLOTS + PAGE_P_SLOTS);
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
                    let mut s: Vec<(usize, usize)> =
                        grp.iter().map(|t| (t.width, t.vars)).collect();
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
                let got = [
                    plan.tuple.0,
                    plan.tuple.1,
                    plan.tuple.2,
                    plan.tuple.3,
                    plan.tuple.4,
                ];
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

    // ======================= piece 2: level-1 rows by model =======================

    use crate::lfm::whir_block::{Shapes, WhirBlockPlan, batched_cap};
    use crate::lfm::whir_chain::ChipRows;

    type Frame = crate::block_whir::BlockFrame;

    /// Plan constants per tail group (MODEL, PLAN-ROUTE2-PROTOTYPE-fable row model): masked ladders 90 k,
    /// rest and reduce 10 k, records and digests 10 k.
    const TAIL_GROUP_MASK_ROWS: usize = 110_000;
    /// Closed-form stacked opening a slot (MODEL, plan): about 350 rows.
    const CLOSED_FORM_ROWS: usize = 350;

    fn census_of(frame: &Frame) -> Vec<Tab> {
        let refs = frame.airs.air_refs();
        frame
            .order
            .iter()
            .map(|&air| Tab {
                air,
                kind: kind_of(refs[air].name()),
                width: frame.shapes[air].0,
                vars: frame.shapes[air].1,
            })
            .collect()
    }

    /// Argue rows (instructions: ops + sponge rows) and perms of one batched argue over `list`.
    fn argue_rows(
        frame: &Frame,
        shapes: &[(usize, usize)],
        list: &[usize],
    ) -> Option<(usize, usize)> {
        let refs = frame.airs.air_refs();
        let planning = batched_cap(&frame.config).ok()?;
        let owned = Shapes::build(&refs, shapes, list).ok()?;
        let ts = owned.table_shapes();
        let c = crate::lfm::whir_batch::batched_argue_cost(
            &ts,
            &owned.argue_plan(planning),
            planning.ladder(),
            crate::lfm::whir_transcript::SpongeEntry::fresh_for(crate::lfm::edsl::WrapHash::Blake3),
        );
        Some((c.rows(), c.perms()))
    }

    /// Marginal argue rows of table `t` at `vars` in a group whose tallest table is `r`.
    fn marginal(frame: &Frame, r: usize, t: usize, vars: usize) -> Option<usize> {
        let mut shapes = frame.shapes.clone();
        let base = argue_rows(frame, &shapes, &[r])?.0;
        if t != r {
            shapes[t].1 = vars;
        }
        Some(argue_rows(frame, &shapes, &[r, t])?.0.saturating_sub(base))
    }

    fn nominal_of(kind: &str) -> Option<usize> {
        TAIL_SLOTS.iter().find(|s| s.0 == kind).map(|s| s.2)
    }

    fn chips_total(plan: &WhirBlockPlan) -> (ChipRows, usize) {
        let (loads, front) = plan.chip_loads();
        let tot = loads.iter().fold(front, |a, &l| a.plus(l));
        (tot, tot.to_array().iter().sum())
    }

    fn padded(c: ChipRows) -> Vec<u32> {
        c.to_array()
            .iter()
            .map(|&r| {
                if r == 0 {
                    0
                } else {
                    r.next_power_of_two().trailing_zeros()
                }
            })
            .collect()
    }

    /// The slot plan as a statement: groups (full KECCAK, full CPU, tail, page), LOCAL_BYTES re-cut to one
    /// a sender group, at the end.
    fn slot_statement(
        st: &crate::block_whir::OwnedBlockStatement,
        plan: &SlotPlan,
        base: usize,
    ) -> crate::block_whir::OwnedBlockStatement {
        let mut out = st.clone();
        let mut groups: Vec<Vec<u32>> = Vec::new();
        let mut j = 0usize;
        let mut push = |g: &[Tab], groups: &mut Vec<Vec<u32>>| {
            let mut v: Vec<u32> = g.iter().map(|t| t.air as u32).collect();
            if g.iter().any(|t| t.kind == "KECCAK_RND") {
                v.push((base + j) as u32);
                j += 1;
            }
            groups.push(v);
        };
        for g in &plan.full_groups {
            push(g, &mut groups);
        }
        for g in &plan.tail {
            push(g, &mut groups);
        }
        if !plan.page.is_empty() {
            push(&plan.page, &mut groups);
        }
        out.table_num_vars.truncate(base);
        out.table_num_vars
            .extend(std::iter::repeat_n(LOCAL_BYTES.2 as u8, j));
        out.groups = groups;
        out
    }

    /// Piece 2: level-1 rows of today's groups (control) and of the slot plan's groups (specialised emission),
    /// plus the mask terms by model; padded chip heights; distinct shapes.
    #[test]
    #[ignore = "route-2 piece 2: needs CENSUS_ELF + CENSUS_FILES"]
    fn route2_piece2_level_rows() {
        use crate::lfm::levels_file::BlockLevelsFile;
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let only: Option<Vec<String>> = std::env::var("R2_BLOCKS")
            .ok()
            .map(|s| s.split(',').map(str::to_string).collect());
        let mut statements = Vec::new();
        for path in std::env::var("CENSUS_FILES")
            .expect("CENSUS_FILES")
            .split(':')
        {
            let block = block_of(path);
            if statements.iter().any(|(b, _)| *b == block) {
                continue;
            }
            let bytes = std::fs::read(path).expect("proof");
            let file = BlockLevelsFile::from_published(&bytes, None)
                .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
                .expect("decode")
                .1;
            statements.push((block, file.statement));
        }
        // Pass 1: each kind's marginal argue rows at its nominal height (first block that holds it), and its
        // width, against that block's tallest tail table.
        let mut kind_nom: BTreeMap<String, (usize, usize)> = BTreeMap::new();
        for (_, st) in &statements {
            let frame =
                crate::block_whir::block_frame(st.view(), &elf, &opts, &format).expect("frame");
            let tabs = census_of(&frame);
            let r = tabs
                .iter()
                .filter(|t| nominal_of(&t.kind).is_some())
                .max_by_key(|t| t.vars)
                .expect("a tail table")
                .air;
            for t in &tabs {
                let nominal = nominal_of(&t.kind).or((t.kind == "LOCAL_BYTES").then_some(16));
                if let Some(v) = nominal
                    && !kind_nom.contains_key(&t.kind)
                    && let Some(m) = marginal(&frame, r, t.air, v)
                {
                    kind_nom.insert(t.kind.clone(), (m, t.width));
                }
            }
        }
        for (k, (m, w)) in &kind_nom {
            println!("R2P2 KIND {k} width {w} marginal_rows_at_nominal {m}");
        }
        let missing: Vec<&str> = TAIL_SLOTS
            .iter()
            .map(|s| s.0)
            .filter(|k| !kind_nom.contains_key(*k))
            .collect();
        println!("R2P2 kinds without a marginal: {missing:?}");

        println!(
            "R2P2 | block | tuple | L1 rows today | L1 rows slot (specialised) | spec % | absent-slot code | nominal uplift | tail consts | stacked closed | stacked naive | total closed % | total naive % | naive stacked alone % | perms today | perms slot |"
        );
        let mut shapes_seen = std::collections::BTreeSet::new();
        for (block, st) in &statements {
            if only.as_ref().is_some_and(|o| !o.contains(block)) {
                continue;
            }
            // Route-2 admission takes the canonical order (O2); run 5 stated commit order.
            let st = &{
                let mut st = st.clone();
                let f =
                    crate::block_whir::block_frame(st.view(), &elf, &opts, &format).expect("frame");
                let canon = canonical_order(&frame_labels(&f));
                st.groups = stated_groups(&st.groups, &canon, f.local_base.unwrap_or(usize::MAX));
                st
            };
            let frame =
                crate::block_whir::block_frame(st.view(), &elf, &opts, &format).expect("frame");
            let tabs = census_of(&frame);
            let plan = slot_pack(&tabs).expect("fits");
            let base = frame.local_base.expect("local lookups");
            let st2 = slot_statement(st, &plan, base);
            let t0 = std::time::Instant::now();
            let today =
                WhirBlockPlan::derive(&elf, &opts, &format, st.view(), None).expect("derive today");
            let t1 = t0.elapsed().as_secs_f64();
            // Piece 2's specialised slot layout predates the class rules: route-2 admission may
            // refuse it (the class layout of pieces 4–7 replaced it). Such a block is skipped.
            let slot = match WhirBlockPlan::derive(&elf, &opts, &format, st2.view(), None) {
                Ok(slot) => slot,
                Err(e) if e.contains("route 2 refuses") => {
                    println!(
                        "R2P2 {block}: piece 2's layout is outside the admitted language: {e}"
                    );
                    continue;
                }
                Err(e) => panic!("{block}: derive slot: {e}"),
            };
            let t2 = t0.elapsed().as_secs_f64() - t1;
            let (c_today, r_today) = chips_total(&today);
            let (c_slot, r_slot) = chips_total(&slot);
            shapes_seen.insert(padded(c_slot));
            // Mask terms (MODEL).
            let r = tabs
                .iter()
                .filter(|t| nominal_of(&t.kind).is_some())
                .max_by_key(|t| t.vars)
                .unwrap()
                .air;
            let mut absent_code = 0usize;
            let mut uplift = 0usize;
            let mut stacked_naive: i64 = 0;
            let mut stacked_closed: i64 = 0;
            let mut nslots_total = 0usize;
            for g in &plan.tail {
                for &(kind, slots, nom) in &TAIL_SLOTS {
                    let present: Vec<&Tab> = g.iter().filter(|t| t.kind == kind).collect();
                    let (m, w) = kind_nom.get(kind).copied().unwrap_or((4_000, 64));
                    absent_code += (slots - present.len()) * m;
                    for t in &present {
                        let at = marginal(&frame, r, t.air, t.vars).unwrap_or(m);
                        uplift += m.saturating_sub(at);
                        // today's per-column stacked rows for the present table
                        let today_cols = (t.width * (CAP - t.vars)) as i64;
                        stacked_naive -= today_cols;
                        stacked_closed -= today_cols;
                    }
                    stacked_naive += (slots * 3 * w * (CAP - nom)) as i64;
                    stacked_closed += (slots * CLOSED_FORM_ROWS) as i64;
                    nslots_total += slots;
                }
                // the closer slot
                let has_kr = g.iter().any(|t| t.kind == "KECCAK_RND");
                let (m, _) = kind_nom.get("LOCAL_BYTES").copied().unwrap_or((4_000, 7));
                if !has_kr {
                    absent_code += m;
                }
                stacked_naive += (3 * LOCAL_BYTES.1 * (CAP - 16)) as i64;
                stacked_closed += CLOSED_FORM_ROWS as i64;
            }
            let consts = plan.tail.len() * TAIL_GROUP_MASK_ROWS;
            let base_masks = (absent_code + uplift + consts) as i64;
            let tot_closed = r_slot as i64 + base_masks + stacked_closed;
            let tot_naive = r_slot as i64 + base_masks + stacked_naive;
            let pct = |x: i64| 100.0 * (x as f64 - r_today as f64) / r_today as f64;
            println!(
                "R2P2 | {block} | {:?} | {r_today} | {r_slot} | {:+.2} | {absent_code} | {uplift} | {consts} | {stacked_closed} | {stacked_naive} | {:+.2} | {:+.2} | {:+.2} | {} | {} | derive s {t1:.1} / {t2:.1} | slots {nslots_total}",
                plan.tuple,
                pct(r_slot as i64),
                pct(tot_closed),
                pct(tot_naive),
                100.0 * stacked_naive as f64 / r_today as f64,
                today.costs().iter().sum::<usize>(),
                slot.costs().iter().sum::<usize>(),
            );
            println!(
                "R2P2 CHIPS {block} today {:?} padded {:?} | slot {:?} padded {:?}",
                c_today.to_array(),
                padded(c_today),
                c_slot.to_array(),
                padded(c_slot)
            );
        }
        println!(
            "R2P2 distinct padded slot chip shapes: {}",
            shapes_seen.len()
        );
    }

    // ======================= piece 3: kinds and pages census =======================

    #[derive(Default)]
    struct KindCensus {
        heights: std::collections::BTreeSet<usize>,
        widths: std::collections::BTreeSet<usize>,
        exemptions: std::collections::BTreeSet<usize>,
        shifted: std::collections::BTreeSet<bool>,
        interactions: std::collections::BTreeSet<usize>,
        degree: std::collections::BTreeSet<usize>,
        /// height -> chunk counts seen
        chunks: BTreeMap<usize, std::collections::BTreeSet<usize>>,
        preprocessed: std::collections::BTreeSet<usize>,
        tables: usize,
    }

    #[test]
    #[ignore = "route-2 piece 3: needs CENSUS_ELF + CENSUS_FILES"]
    fn route2_piece3_kinds_pages() {
        use crate::lfm::levels_file::BlockLevelsFile;
        use stark::multilinear_table::{ArgueShape, chunking};
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let mut kinds: BTreeMap<String, KindCensus> = BTreeMap::new();
        let mut dense_variants: BTreeMap<Vec<u64>, Vec<String>> = BTreeMap::new();
        let mut elf_page_variants: BTreeMap<Vec<u64>, usize> = BTreeMap::new();
        let mut seen = std::collections::BTreeSet::new();
        let mut pack_seen = None;
        for path in std::env::var("CENSUS_FILES")
            .expect("CENSUS_FILES")
            .split(':')
        {
            let block = block_of(path);
            if !seen.insert(block.clone()) {
                continue;
            }
            let bytes = std::fs::read(path).expect("proof");
            let file = BlockLevelsFile::from_published(&bytes, None)
                .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
                .expect("decode")
                .1;
            let frame = crate::block_whir::block_frame(file.statement.view(), &elf, &opts, &format)
                .expect("frame");
            let pack = match frame.config.format.argue {
                multilinear::whir_chain::ArgueFormat::Batched { pack, .. } => pack,
                _ => panic!("batched"),
            };
            pack_seen = Some(format!("{pack:?}"));
            let refs = frame.airs.air_refs();
            for (air, r) in refs.iter().enumerate() {
                let (width, vars) = frame.shapes[air];
                let kind = kind_of(r.name());
                let layout = crate::multilinear_prove::layout_of(*r, width, vars).expect("layout");
                let statement = layout.statement();
                let shape = ArgueShape::of(&statement);
                let k = kinds.entry(kind.clone()).or_default();
                k.tables += 1;
                k.heights.insert(vars);
                k.widths.insert(width);
                for sel in layout.shape().public_selectors() {
                    k.exemptions.insert(sel.end_exemptions);
                }
                k.shifted.insert(shape.shifted);
                k.interactions.insert(shape.interactions);
                k.degree.insert(shape.degree);
                k.chunks
                    .entry(vars)
                    .or_default()
                    .insert(chunking(&shape, pack).count);
                if let Some(nom) = nominal_of(&kind)
                    && nom != vars
                {
                    let at_nom = ArgueShape {
                        num_vars: nom,
                        input_vars: shape.input_vars - vars + nom,
                        ..shape
                    };
                    k.chunks
                        .entry(nom)
                        .or_default()
                        .insert(chunking(&at_nom, pack).count);
                }
                k.preprocessed
                    .insert(crate::multilinear_prove::declared_preprocessed_count(*r));
            }
            let g = crate::genesis::genesis_stack_plan(
                &frame.page_configs,
                crate::tables::page_w::NUM_VARS,
            );
            let dense: Vec<u64> = g
                .routes
                .iter()
                .filter(|r| r.dense)
                .map(|r| r.page_base)
                .collect();
            let elf_pages: Vec<u64> = frame
                .page_configs
                .iter()
                .filter(|c| c.init_values.is_some() && !c.is_private_input)
                .map(|c| c.page_base)
                .collect();
            let (mut np, mut nz, mut npriv) = (0, 0, 0);
            for t in &frame.page_tables {
                match t.kind {
                    crate::tables::page_w::PageTableKind::Page => np += 1,
                    crate::tables::page_w::PageTableKind::Zero => nz += 1,
                    _ => npriv += 1,
                }
            }
            println!(
                "R2P3 PAGES {block} configs {} with-init {} private {} | page tables: Page {np} Zero {nz} other {npriv} | dense (prepared) {} | candidates {}",
                frame.page_configs.len(),
                elf_pages.len(),
                frame
                    .page_configs
                    .iter()
                    .filter(|c| c.is_private_input)
                    .count(),
                dense.len(),
                g.routes.iter().filter(|r| r.candidate).count(),
            );
            dense_variants.entry(dense).or_default().push(block.clone());
            *elf_page_variants.entry(elf_pages).or_default() += 1;
        }
        println!("R2P3 pack {pack_seen:?}");
        println!(
            "R2P3 | kind | tables | heights | widths | exemptions | shifted | interactions | degree | chunks by height | preprocessed |"
        );
        for (k, c) in &kinds {
            println!(
                "R2P3 | {k} | {} | {:?} | {:?} | {:?} | {:?} | {:?} | {:?} | {:?} | {:?} |",
                c.tables,
                c.heights,
                c.widths,
                c.exemptions,
                c.shifted,
                c.interactions,
                c.degree,
                c.chunks,
                c.preprocessed
            );
        }
        println!(
            "R2P3 prepared (dense page set) variants over the corpus: {} ; ELF-with-init page-set variants: {}",
            dense_variants.len(),
            elf_page_variants.len()
        );
        for (d, blocks) in &dense_variants {
            println!(
                "R2P3 DENSE {} pages {:x?} blocks {}",
                d.len(),
                &d[..d.len().min(6)],
                blocks.len()
            );
        }
    }

    /// Piece 4d input: each statement's tables in group order (today's packer places tables as they
    /// arrive, so this is the arrival order but for KECCAK_RND's own groups and the closers).
    #[test]
    #[ignore = "route-2 piece 4d: needs CENSUS_ELF + CENSUS_FILES"]
    fn route2_dump_group_order() {
        let elf = std::env::var("CENSUS_ELF").expect("CENSUS_ELF");
        let files = std::env::var("CENSUS_FILES").expect("CENSUS_FILES");
        for (block, groups, census) in read_files(&elf, &files) {
            println!("R2D FILE {block} groups {groups}");
            for (g, t) in census {
                println!(
                    "R2D T {block} {g} {} {} {} {}",
                    t.air, t.kind, t.width, t.vars
                );
            }
        }
    }

    /// Piece 7: the slot schedule over slot-packed statements (run 5) and its refusals.
    #[test]
    #[ignore = "route-2 piece 7: needs CENSUS_ELF + CENSUS_FILES (slot-packed proofs)"]
    fn route2_piece7_schedule_and_mutants() {
        use crate::lfm::levels_file::BlockLevelsFile;
        let sched_classes_of = |frame: &crate::block_whir::BlockFrame| -> Vec<char> {
            super::frame_classes(frame)
                .iter()
                .map(|c| c.unwrap_or('-'))
                .collect()
        };
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let frame_of = |st: &crate::block_whir::OwnedBlockStatement| {
            crate::block_whir::block_frame(st.view(), &elf, &opts, &format)
        };
        for path in std::env::var("CENSUS_FILES")
            .expect("CENSUS_FILES")
            .split(':')
        {
            let bytes = std::fs::read(path).expect("proof");
            let st = BlockLevelsFile::from_published(&bytes, None)
                .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
                .expect("decode")
                .1
                .statement;
            // Route 2 (O2): the statement re-planned in canonical order, the groups sorted by their
            // labels (run 5 stated them in commit order).
            let mut st = st;
            let frame = frame_of(&st).expect("frame");
            let before: String = super::frame_classes(&frame)
                .iter()
                .map(|c| c.unwrap_or('-'))
                .collect();
            let canon = super::canonical_order(&super::frame_labels(&frame));
            st.groups =
                super::stated_groups(&st.groups, &canon, frame.local_base.unwrap_or(usize::MAX));
            println!("R2P7 {} commit-order classes {before}", block_of(path));
            let frame = frame_of(&st).expect("frame");
            let t = std::time::Instant::now();
            let sched = super::slot_schedule(&frame);
            let secs = t.elapsed().as_secs_f64();
            match &sched {
                Ok(s) => println!(
                    "R2P7 {} classes {} records {} B ({} slots) digest {:02x?} in {:.3} ms",
                    block_of(path),
                    s.classes,
                    s.records.len(),
                    s.records.len() / RECORD_BYTES,
                    &s.digest[..6],
                    secs * 1e3
                ),
                Err(e) => println!("R2P7 {} REFUSED: {e}", block_of(path)),
            }
            let sched = sched.expect("a slot statement schedules");
            // Same statement twice: same schedule.
            assert_eq!(
                super::slot_schedule(&frame_of(&st).unwrap()).unwrap(),
                sched
            );
            // Mutant 0: the first C group and the last F group swapped (no LOCAL_BYTES in either, so
            // the frame takes it): the classes out of canonical order, refused by the schedule.
            let mut m0 = st.clone();
            let canon_classes: Vec<char> = sched_classes_of(&frame_of(&st).expect("frame"));
            let c = canon_classes
                .iter()
                .position(|&k| k == 'C')
                .expect("a C group");
            let f = canon_classes
                .iter()
                .rposition(|&k| k == 'F')
                .expect("an F group");
            m0.groups.swap(c, f);
            let r0 = frame_of(&m0)
                .map_err(|e| format!("{e:?}"))
                .and_then(|f| super::slot_schedule(&f));
            println!("R2P7 mutant classes out of order: {:?}", r0.as_ref().err());
            assert!(
                r0.as_ref()
                    .is_err_and(|e| e.contains("not in canonical order")),
                "groups out of class order must be refused by the schedule"
            );
            // Mutant 1: two tables of different heights in one tail group swapped (canonical order broken).
            let refs_shapes = frame.shapes.clone();
            let mut m1 = st.clone();
            let g = m1
                .groups
                .iter()
                .position(|g| {
                    g.windows(2)
                        .any(|w| refs_shapes[w[0] as usize].1 > refs_shapes[w[1] as usize].1)
                        && !g
                            .iter()
                            .any(|&t| t as usize >= frame.local_base.unwrap_or(usize::MAX))
                })
                .expect("a group with two heights");
            let k = m1.groups[g]
                .windows(2)
                .position(|w| refs_shapes[w[0] as usize].1 > refs_shapes[w[1] as usize].1)
                .unwrap();
            m1.groups[g].swap(k, k + 1);
            let r1 = frame_of(&m1)
                .map_err(|e| format!("{e:?}"))
                .and_then(|f| super::slot_schedule(&f));
            println!("R2P7 mutant out-of-order: {:?}", r1.as_ref().err());
            assert!(r1.is_err(), "an out-of-order group must be refused");
            // Mutant 2: a page table omitted from its group and stated twice elsewhere (exact partition).
            let mut m2 = st.clone();
            let pg = m2.groups.len() - 1;
            let dup = m2.groups[pg][0];
            m2.groups[0].push(dup);
            let r2 = frame_of(&m2)
                .map_err(|e| format!("{e:?}"))
                .and_then(|f| super::slot_schedule(&f));
            println!("R2P7 mutant page twice: {:?}", r2.as_ref().err());
            assert!(r2.is_err());
            let mut m3 = st.clone();
            m3.groups[pg].remove(0);
            let r3 = frame_of(&m3)
                .map_err(|e| format!("{e:?}"))
                .and_then(|f| super::slot_schedule(&f));
            println!("R2P7 mutant page omitted: {:?}", r3.as_ref().err());
            assert!(r3.is_err());
            // Mutant 4: the closer moved off the end of its group.
            let mut m4 = st.clone();
            if let Some(gk) = m4.groups.iter().position(|g| {
                g.len() > 2
                    && g.last()
                        .is_some_and(|&t| Some(t as usize) >= frame.local_base)
            }) {
                let n = m4.groups[gk].len();
                m4.groups[gk].swap(n - 1, n - 2);
                let r4 = frame_of(&m4)
                    .map_err(|e| format!("{e:?}"))
                    .and_then(|f| super::slot_schedule(&f));
                println!("R2P7 mutant closer moved: {:?}", r4.as_ref().err());
                assert!(r4.is_err());
            }
            // Mutant 5: a table moved into a full CPU group (past its class list).
            let mut m5 = st.clone();
            if let Some(gc) = sched.classes.find('C') {
                let gf = sched.classes.rfind('F').expect("a finish group");
                let moved = m5.groups[gf].remove(0);
                m5.groups[gc].insert(0, moved);
                let r5 = frame_of(&m5)
                    .map_err(|e| format!("{e:?}"))
                    .and_then(|f| super::slot_schedule(&f));
                println!("R2P7 mutant past the list: {:?}", r5.as_ref().err());
                assert!(r5.is_err());
            }
            // Mutant 6: two slot records' offsets swapped: the digest the host recomputes differs.
            let mut rec = sched.records.clone();
            let (a, b) = (4, RECORD_BYTES + 4);
            for j in 0..4 {
                rec.swap(a + j, b + j);
            }
            if rec != sched.records {
                assert_ne!(crate::statement::elf_digest(&rec), sched.digest);
                println!("R2P7 mutant offsets swapped: digest differs");
            }
        }
    }

    /// Piece 8a: the ACTUAL host planner over each group of the saved slot statements (canonical
    /// order): the classes `ClassTables::split` / `all`, `argue_plan_packed` at the format's cap and
    /// packing, `ladder_steps` at its ladder. Prints slot -> member order, trees, bins, degrees, rounds,
    /// halves and absorb-segment lengths per group, and the block totals.
    /// ★ Review fix 1 (R-ROUTE2-BUNDLE-astra H1), under D14: both verifier entries (the host's
    /// statement step, `admit_block_statement`, and the recursion plan's derivation) ADMIT what
    /// route 2's rules refuse, and governance does not govern it (today's leaf), by the rule
    /// named. On each saved statement (re-planned canonically) the honest statement is admitted;
    /// the raw commit order, unsorted classes, a repeated P group and a no-class group are admitted
    /// and not governed by name; an over-budget F is refused by the frame (main's stack budget) or
    /// admitted.
    #[test]
    #[ignore = "route-2 review fix 1: needs CENSUS_ELF + CENSUS_FILES (slot-packed proofs)"]
    fn route2_admission_at_both_verifier_entries() {
        use crate::lfm::levels_file::BlockLevelsFile;
        use crate::lfm::whir_block::WhirBlockPlan;
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let format = crate::block_whir::BlockFormat::DEFAULT;
        assert!(
            super::route2_governs(&format),
            "the product format is route 2's"
        );
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let host = |st: &crate::block_whir::OwnedBlockStatement| {
            crate::block_whir::admit_block_statement(st.view(), &elf, &opts, &format)
                .map(|(_, labels)| labels)
                .map_err(|e| format!("{e:?}"))
        };
        let l1 = |st: &crate::block_whir::OwnedBlockStatement| {
            WhirBlockPlan::derive_blake3_with_share(
                &elf,
                &opts,
                &format,
                st.view(),
                1,
                None,
                false,
                None,
            )
            .map(|_| ())
        };
        let frame_of = |st: &crate::block_whir::OwnedBlockStatement| {
            crate::block_whir::block_frame(st.view(), &elf, &opts, &format)
        };
        for path in std::env::var("CENSUS_FILES")
            .expect("CENSUS_FILES")
            .split(':')
        {
            let bytes = std::fs::read(path).expect("proof");
            let mut st = BlockLevelsFile::from_published(&bytes, None)
                .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
                .expect("decode")
                .1
                .statement;
            let block = block_of(path);
            // Run 5 stated commit order; O2's canonical order is the admitted statement. The raw
            // commit-order statement is refused at both entries.
            let frame = frame_of(&st).expect("frame");
            let raw = st.clone();
            let canon = super::canonical_order(&super::frame_labels(&frame));
            st.groups =
                super::stated_groups(&st.groups, &canon, frame.local_base.unwrap_or(usize::MAX));
            // D14: route-2 admission refuses nothing; a statement off route 2's rules is admitted
            // at both entries and NOT GOVERNED (today's leaf), by the rule's name.
            let govern = |m: &crate::block_whir::OwnedBlockStatement| {
                let frame = frame_of(m).expect("the frame takes it");
                crate::lfm::whir_block::r2_governs_in(&frame, &m.view(), &format).err()
            };
            let rules = crate::lfm::whir_block::R2_GOV_RULES[3];
            if canon.iter().enumerate().any(|(i, &p)| i != p) {
                host(&raw).expect("commit order admitted (D14)");
                l1(&raw).expect("commit order derives (D14)");
                let g = govern(&raw).expect("commit order not governed");
                assert!(g.starts_with(rules), "{g}");
            }
            let labels = host(&st).expect("the canonical statement is admitted");
            let frame = frame_of(&st).expect("frame");
            assert_eq!(
                labels,
                super::frame_labels(&frame),
                "labels from the admitted frame"
            );
            let classes: Vec<char> = super::frame_classes(&frame)
                .iter()
                .map(|c| c.expect("every group a class"))
                .collect();
            println!(
                "R2ADM {block} admitted {}",
                classes.iter().collect::<String>()
            );
            // A mutant reaches admission (the frame takes it), both entries ADMIT it (D14), and
            // governance does not govern it, by the statement rules' name and the check named.
            let refuse = |name: &str, m: &crate::block_whir::OwnedBlockStatement, want: &str| {
                host(m).unwrap_or_else(|e| panic!("{name}: the host entry admits: {e}"));
                l1(m).unwrap_or_else(|e| panic!("{name}: the plan derives: {e}"));
                let g = govern(m).unwrap_or_else(|| panic!("{name}: not governed"));
                println!("R2ADM {block} {name}: admitted, not governed: {g}");
                assert!(g.starts_with(rules) && g.contains(want), "{name}: {g}");
            };
            // Unsorted classes: the first C and the last F group swapped (a statement without a C
            // or an F group skips the mutants that need them: the census holds such statements).
            let (Some(c), Some(f)) = (
                classes.iter().position(|&k| k == 'C'),
                classes.iter().rposition(|&k| k == 'F'),
            ) else {
                println!("R2ADM {block}: no C or no F group, class mutants skipped");
                continue;
            };
            let mut m = st.clone();
            m.groups.swap(c, f);
            refuse("unsorted classes", &m, "not in canonical order");
            // Repeated P: the page group split in two (two groups of pages, both P).
            let pg = st.groups.len() - 1;
            let mut m = st.clone();
            let half = m.groups[pg].len() / 2;
            let tail = m.groups[pg].split_off(half);
            m.groups.push(tail);
            refuse("repeated P", &m, "not one page group");
            // No-class group: the last F group's first table moved into the page group (a
            // one-table F group is left empty: the frame, main's check, refuses that first).
            let mut m = st.clone();
            let t = m.groups[f].remove(0);
            m.groups[pg].insert(0, t);
            if m.groups[f].is_empty() {
                let h = host(&m).expect_err("an empty group");
                assert!(h.contains("an empty group"), "{h}");
                println!("R2ADM {block} no-class group: the frame refuses the emptied F group");
            } else {
                refuse("no-class group", &m, "no slot class admits it");
            }
            // Over-budget F: the two last F groups merged. Past four polynomials the frame's stack
            // budget refuses it first (both entries build that frame); at four or fewer it is
            // either a valid F or no class (P2).
            let Some(f2) = classes[..f].iter().rposition(|&k| k == 'F') else {
                println!("R2ADM {block}: one F group, the over-budget mutant skipped");
                continue;
            };
            let mut m = st.clone();
            let moved = m.groups.remove(f);
            m.groups[f2].extend(moved);
            // The frame's stack budget (main's check) refuses past four polynomials; at four or
            // fewer the merged group is a valid F or no class (then not governed, D14).
            match host(&m) {
                Err(h) => println!("R2ADM {block} over-budget F: host refuses (frame) {h}"),
                Ok(_) => {
                    l1(&m).expect("over-budget F: the plan derives");
                    println!(
                        "R2ADM {block} over-budget F: admitted, governance {:?}",
                        govern(&m)
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "route-2 piece 8a: needs CENSUS_ELF + CENSUS_FILES (slot-packed proofs)"]
    fn route2_piece8a_planner_counts() {
        use crate::lfm::levels_file::BlockLevelsFile;
        use multilinear::gkr_lockstep::ladder_steps;
        use stark::multilinear_table::batched::ClassTables;
        use stark::multilinear_table::{ArgueShape, argue_plan_packed};
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let frame_of = |st: &crate::block_whir::OwnedBlockStatement| {
            crate::block_whir::block_frame(st.view(), &elf, &opts, &format).expect("frame")
        };
        for path in std::env::var("CENSUS_FILES")
            .expect("CENSUS_FILES")
            .split(':')
        {
            let bytes = std::fs::read(path).expect("proof");
            let mut st = BlockLevelsFile::from_published(&bytes, None)
                .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
                .expect("decode")
                .1
                .statement;
            let frame = frame_of(&st);
            let canon = super::canonical_order(&super::frame_labels(&frame));
            st.groups =
                super::stated_groups(&st.groups, &canon, frame.local_base.unwrap_or(usize::MAX));
            let frame = frame_of(&st);
            let block = block_of(path);
            let multilinear::whir_chain::ArgueFormat::Batched {
                bin_log_cells,
                pack,
                ladder,
            } = frame.config.format.argue
            else {
                panic!("batched")
            };
            println!("R2P8A FILE {block} cap 2^{bin_log_cells} pack {pack:?} ladder {ladder:?}");
            let buses: &[u64] = if frame.local_base.is_some() {
                &crate::tables::local_bytes::LOCAL_BUSES
            } else {
                &[]
            };
            let refs = frame.airs.air_refs();
            let classes = super::frame_classes(&frame);
            // (global bins, local bins, rounds, halves) for the block, and for its variable groups.
            let mut tot = [0usize; 4];
            let mut var = [0usize; 6];
            let mut var_groups = 0usize;
            let mut at = 0usize;
            for (g, &size) in frame.sizes.iter().enumerate() {
                let members = &frame.order[at..at + size];
                at += size;
                let class = classes[g].unwrap_or('-');
                let layouts: Vec<_> = members
                    .iter()
                    .map(|&air| {
                        let (w, v) = frame.shapes[air];
                        crate::multilinear_prove::layout_of(refs[air], w, v).expect("layout")
                    })
                    .collect();
                let statements: Vec<_> = layouts.iter().map(|l| l.statement()).collect();
                let kinds: Vec<String> = members.iter().map(|&a| kind_of(refs[a].name())).collect();
                // Slot index of each member in the class list's record order (piece 7's rule).
                let mut slot_of = vec![usize::MAX; size];
                if let Some(c) = classes[g] {
                    let mut base = 0usize;
                    for (kind, slots) in class_list(c) {
                        let mut taken = 0;
                        for i in 0..size {
                            if taken == slots {
                                break;
                            }
                            if slot_of[i] == usize::MAX && kinds[i] == kind {
                                slot_of[i] = base + taken;
                                taken += 1;
                            }
                        }
                        base += slots;
                    }
                }
                let n_kecc = kinds.iter().filter(|k| *k == "KECCAK_RND").count();
                let variable = matches!(class, 'W' | 'F' | 'P') || (class == 'K' && n_kecc < 5);
                let is_local = stark::multilinear_block::group_is_local(&statements, buses);
                let full_shapes: Vec<ArgueShape> = statements.iter().map(ArgueShape::of).collect();
                let nmax = full_shapes.iter().map(|s| s.num_vars).max().unwrap_or(0);
                let dmax = full_shapes.iter().map(|s| s.degree).max().unwrap_or(2);
                let factors: usize = statements.iter().map(|s| s.kinds.len()).sum();
                let order: String = (0..size)
                    .map(|i| {
                        format!(
                            "{}{}:{}@{}",
                            if slot_of[i] == usize::MAX {
                                "?".to_string()
                            } else {
                                format!("s{}", slot_of[i])
                            },
                            "",
                            kinds[i],
                            frame.shapes[members[i]].1
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(" ");
                println!(
                    "R2P8A G {block} g{g} class {class} tables {size} local {is_local} nmax {nmax} dmax {dmax} factors {factors} variable {variable} | {order}"
                );
                let streams: Vec<(&str, ClassTables<'_>)> = if is_local {
                    vec![
                        ("L", ClassTables::split(&statements, buses, true)),
                        ("G", ClassTables::split(&statements, buses, false)),
                    ]
                } else {
                    vec![("G", ClassTables::all(&statements))]
                };
                #[allow(
                    clippy::erasing_op,
                    reason = "the 2 is the payload factor, kept for the reader"
                )]
                let mut g_payload = 2 * 0usize;
                let mut g_draws = 0usize;
                let mut claims = 0usize;
                for (name, split) in &streams {
                    let cs = split.statements(&statements).expect("class statements");
                    let shapes: Vec<ArgueShape> = cs.iter().map(ArgueShape::of).collect();
                    let plan = argue_plan_packed(&shapes, bin_log_cells, pack);
                    claims += split.members.len();
                    let (mut rounds, mut halves, mut steps5, mut nsteps) = (0, 0, 0, 0);
                    let mut segs: BTreeMap<usize, usize> = BTreeMap::new();
                    let mut bin_text = Vec::new();
                    for bin in &plan.bins {
                        let mut iv = Vec::new();
                        for &t in bin {
                            for _ in 0..plan.chunks[t].count {
                                iv.push(plan.tree_vars(t));
                            }
                        }
                        let steps = ladder_steps(&iv, ladder);
                        let r: usize = steps.iter().map(|s| s.parent).sum();
                        let h: usize = steps.iter().map(|s| s.halves()).sum();
                        rounds += r;
                        halves += h;
                        nsteps += steps.len();
                        steps5 += steps.iter().filter(|s| s.draws_second_challenge()).count();
                        *segs.entry(2 * iv.len()).or_default() += 1;
                        g_payload += 2 * iv.len();
                        for s in &steps {
                            g_payload += s.parent * s.degree + 4 * s.halves();
                            g_draws += 1
                                + s.parent
                                + 1
                                + usize::from(s.draws_second_challenge() || ladder.c2_every_step());
                            if s.parent > 0 {
                                *segs.entry(s.degree).or_default() += s.parent;
                            }
                            *segs.entry(4 * s.halves()).or_default() += 1;
                        }
                        bin_text.push(format!(
                            "[{}|H{}|st{}|r{}|h{}]",
                            bin.iter()
                                .map(|&t| {
                                    let c = plan.chunks[t].count;
                                    let m = split.members[t];
                                    if c > 1 {
                                        format!("{m}x{c}")
                                    } else {
                                        format!("{m}")
                                    }
                                })
                                .collect::<Vec<_>>()
                                .join(","),
                            iv.iter().max().unwrap_or(&0),
                            steps.len(),
                            r,
                            h
                        ));
                    }
                    for (t, ch) in plan.chunks.iter().enumerate() {
                        let _ = t;
                        g_draws += ch.combine_vars();
                    }
                    println!(
                        "R2P8A S {block} g{g} {class} {name} members {} trees {} bins {} steps {nsteps} (double {steps5}) rounds {rounds} halves {halves} segs(ext:count) {segs:?} | {}",
                        split.members.len(),
                        plan.trees(),
                        plan.bins.len(),
                        bin_text.join(" ")
                    );
                    if *name == "L" {
                        tot[1] += plan.bins.len();
                    } else {
                        tot[0] += plan.bins.len();
                    }
                    tot[2] += rounds;
                    tot[3] += halves;
                    if variable {
                        var[0] += plan.bins.len();
                        var[1] += rounds;
                        var[2] += halves;
                    }
                }
                // xi, pairs, lambda, the constraint sumcheck, the factors.
                g_payload += 2 * claims + nmax * dmax + factors;
                g_draws += nmax + 1 + nmax;
                if variable {
                    var_groups += 1;
                    var[3] += g_payload;
                    var[4] += g_draws;
                }
                var[5] += 0;
            }
            println!(
                "R2P8A TOTAL {block} classes {} bins global {} + local {} rounds {} halves {} | variable groups {var_groups}: bins {} rounds {} halves {} payloads {} draws {}",
                classes.iter().map(|c| c.unwrap_or('-')).collect::<String>(),
                tot[0],
                tot[1],
                tot[2],
                tot[3],
                var[0],
                var[1],
                var[2],
                var[3],
                var[4]
            );
        }
    }

    /// Piece 8b: one group's planner counts (8a's arithmetic, host planner).
    #[derive(Clone, Copy, Debug, Default)]
    struct GroupCounts {
        trees: usize,
        bins: usize,
        rounds: usize,
        halves: usize,
        payloads: usize,
        draws: usize,
    }

    fn group_counts(frame: &Frame, members: &[usize]) -> GroupCounts {
        use multilinear::gkr_lockstep::ladder_steps;
        use stark::multilinear_table::batched::ClassTables;
        use stark::multilinear_table::{ArgueShape, argue_plan_packed};
        let multilinear::whir_chain::ArgueFormat::Batched {
            bin_log_cells,
            pack,
            ladder,
        } = frame.config.format.argue
        else {
            panic!("batched")
        };
        let buses: &[u64] = if frame.local_base.is_some() {
            &crate::tables::local_bytes::LOCAL_BUSES
        } else {
            &[]
        };
        let refs = frame.airs.air_refs();
        let layouts: Vec<_> = members
            .iter()
            .map(|&air| {
                let (w, v) = frame.shapes[air];
                crate::multilinear_prove::layout_of(refs[air], w, v).expect("layout")
            })
            .collect();
        let statements: Vec<_> = layouts.iter().map(|l| l.statement()).collect();
        let is_local = stark::multilinear_block::group_is_local(&statements, buses);
        let full: Vec<ArgueShape> = statements.iter().map(ArgueShape::of).collect();
        let nmax = full.iter().map(|s| s.num_vars).max().unwrap_or(0);
        let dmax = full.iter().map(|s| s.degree).max().unwrap_or(2);
        let factors: usize = statements.iter().map(|s| s.kinds.len()).sum();
        let streams: Vec<ClassTables<'_>> = if is_local {
            vec![
                ClassTables::split(&statements, buses, true),
                ClassTables::split(&statements, buses, false),
            ]
        } else {
            vec![ClassTables::all(&statements)]
        };
        let mut c = GroupCounts::default();
        let mut claims = 0;
        for split in &streams {
            let cs = split.statements(&statements).expect("class statements");
            let shapes: Vec<ArgueShape> = cs.iter().map(ArgueShape::of).collect();
            let plan = argue_plan_packed(&shapes, bin_log_cells, pack);
            claims += split.members.len();
            c.trees += plan.trees();
            c.bins += plan.bins.len();
            for bin in &plan.bins {
                let mut iv = Vec::new();
                for &t in bin {
                    for _ in 0..plan.chunks[t].count {
                        iv.push(plan.tree_vars(t));
                    }
                }
                c.payloads += 2 * iv.len();
                for s in ladder_steps(&iv, ladder) {
                    c.rounds += s.parent;
                    c.halves += s.halves();
                    c.payloads += s.parent * s.degree + 4 * s.halves();
                    c.draws += 2
                        + s.parent
                        + usize::from(s.draws_second_challenge() || ladder.c2_every_step());
                }
            }
            c.draws += plan
                .chunks
                .iter()
                .map(|ch| ch.combine_vars())
                .sum::<usize>();
        }
        c.payloads += 2 * claims + nmax * dmax + factors;
        c.draws += 2 * nmax + 1;
        c
    }

    /// Trace rows by chip of emitted rows: one a row a chip, but the accelerator: seven B3L_ROUND and
    /// one B3L_HEAD rows a compression, each its own table. Returns (live, padded) by chip, 10 entries
    /// (the 8 plain chips, B3L_ROUND, B3L_HEAD); const is interned so it is left out.
    fn trace_rows(c: ChipRows) -> ([usize; 10], [usize; 10]) {
        let a = c.to_array();
        let live = [a[0], a[1], a[2], a[3], a[4], a[5], 0, a[7], 7 * a[8], a[8]];
        let pad = live.map(|r| if r == 0 { 0 } else { r.next_power_of_two() });
        (live, pad)
    }

    fn chips_max(a: ChipRows, b: ChipRows) -> ChipRows {
        let (x, y) = (a.to_array(), b.to_array());
        ChipRows::from_array(core::array::from_fn(|i| x[i].max(y[i])))
    }

    fn chips_scale(a: ChipRows, num: usize, den: usize) -> ChipRows {
        ChipRows::from_array(a.to_array().map(|r| (r * num).div_ceil(den.max(1))))
    }

    /// Routing rows (D-ROUTE2-PIECE8-astra planning scenario): per extension payload one install
    /// (hint) and one indexed read (select) for each of its six 32-bit halves; per draw a ten-row hand-off
    /// (five hint, five select).
    fn routing(c: &GroupCounts) -> ChipRows {
        ChipRows {
            hint: 6 * c.payloads + 5 * c.draws,
            select: 6 * c.payloads + 5 * c.draws,
            ..ChipRows::default()
        }
    }

    /// Piece 8b: price fixed per-tuple chip domains. For each named block: today's emitted chip rows
    /// (emission-measured, `WhirBlockPlan::derive`), the sparse replay's live rows (today + routing +
    /// a 10 % counted surcharge on the variable groups), and the fixed physical domain of the tuple
    /// with every variable position (W, F, P, partial K) at its class capacity: (LB) the named manifests'
    /// per-chip maximum of the class, (UB) an admission bound from slot multiplicities, integer heights
    /// and the four-polynomial budget (F; MODEL conversion). Padded by chip to powers of two.
    #[test]
    #[ignore = "route-2 piece 8b: needs CENSUS_ELF + CENSUS_FILES (slot-packed proofs)"]
    fn route2_piece8b_fixed_domains() {
        use crate::lfm::levels_file::BlockLevelsFile;
        use stark::multilinear_table::{ArgueShape, chunking};
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        // Measured L1 seconds per million padded L1 trace rows (Run C control: 0.869 s / 14.66 M,
        // 1.688 / 29.36, 1.355 / 20.41): 0.059 / 0.057 / 0.066.
        const S_PER_M: f64 = 0.066;
        struct Block {
            name: String,
            classes: Vec<char>,
            partial_k: Vec<bool>,
            loads: Vec<ChipRows>,
            counts: Vec<GroupCounts>,
            front: ChipRows,
        }
        let mut blocks = Vec::new();
        // Per F/W kind: (width, factors, chunks max over heights, slot vars, interactions global / local).
        let mut kind_meta: BTreeMap<String, (usize, usize, usize, usize, bool)> = BTreeMap::new();
        for path in std::env::var("CENSUS_FILES")
            .expect("CENSUS_FILES")
            .split(':')
        {
            let bytes = std::fs::read(path).expect("proof");
            let mut st = BlockLevelsFile::from_published(&bytes, None)
                .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
                .expect("decode")
                .1
                .statement;
            let frame0 =
                crate::block_whir::block_frame(st.view(), &elf, &opts, &format).expect("frame");
            let canon = super::canonical_order(&super::frame_labels(&frame0));
            st.groups =
                super::stated_groups(&st.groups, &canon, frame0.local_base.unwrap_or(usize::MAX));
            let frame =
                crate::block_whir::block_frame(st.view(), &elf, &opts, &format).expect("frame");
            let t0 = std::time::Instant::now();
            let plan =
                WhirBlockPlan::derive(&elf, &opts, &format, st.view(), None).expect("derive");
            let (loads, front) = plan.chip_loads();
            println!(
                "R2P8B derive {} in {:.1} s",
                block_of(path),
                t0.elapsed().as_secs_f64()
            );
            let classes: Vec<char> = super::frame_classes(&frame)
                .iter()
                .map(|c| c.unwrap_or('-'))
                .collect();
            let refs = frame.airs.air_refs();
            let mut at = 0usize;
            let mut counts = Vec::new();
            let mut partial_k = Vec::new();
            let pack = match frame.config.format.argue {
                multilinear::whir_chain::ArgueFormat::Batched { pack, .. } => pack,
                _ => panic!("batched"),
            };
            for &size in &frame.sizes {
                let members: Vec<usize> = frame.order[at..at + size].to_vec();
                at += size;
                counts.push(group_counts(&frame, &members));
                partial_k.push(
                    members
                        .iter()
                        .filter(|&&a| kind_of(refs[a].name()) == "KECCAK_RND")
                        .count()
                        < 5,
                );
                for &a in &members {
                    let kind = kind_of(refs[a].name());
                    let (w, v) = frame.shapes[a];
                    let layout =
                        crate::multilinear_prove::layout_of(refs[a], w, v).expect("layout");
                    let statement = layout.statement();
                    let shape = ArgueShape::of(&statement);
                    let chunks = (10..=22)
                        .map(|n| {
                            let sh = ArgueShape {
                                num_vars: n,
                                input_vars: shape.input_vars - shape.num_vars + n,
                                ..shape
                            };
                            chunking(&sh, pack).count
                        })
                        .max()
                        .unwrap_or(1);
                    let local = crate::tables::local_bytes::sends_local(refs[a].bus_interactions())
                        || statement
                            .interactions
                            .iter()
                            .any(|i| crate::tables::local_bytes::LOCAL_BUSES.contains(&i.bus_id));
                    kind_meta.entry(kind).or_insert((
                        w,
                        statement.kinds.len(),
                        chunks,
                        shape.input_vars - shape.num_vars,
                        local,
                    ));
                }
            }
            blocks.push(Block {
                name: block_of(path),
                classes,
                partial_k,
                loads: loads.to_vec(),
                counts,
                front,
            });
        }
        // Class capacities, lower bound: the per-chip max over the named manifests' groups of the class
        // (a partial K takes the full K's), and the max routing counts.
        let key = |b: &Block, g: usize| -> char {
            match b.classes[g] {
                'K' if b.partial_k[g] => 'k',
                c => c,
            }
        };
        let mut cap_rows: BTreeMap<char, ChipRows> = BTreeMap::new();
        let mut cap_counts: BTreeMap<char, GroupCounts> = BTreeMap::new();
        for b in &blocks {
            for g in 0..b.loads.len() {
                let k = key(b, g);
                let e = cap_rows.entry(k).or_default();
                *e = chips_max(*e, b.loads[g]);
                let c = cap_counts.entry(k).or_default();
                c.payloads = c.payloads.max(b.counts[g].payloads);
                c.draws = c.draws.max(b.counts[g].draws);
                c.rounds = c.rounds.max(b.counts[g].rounds);
            }
        }
        // A partial K's capacity is a full K's.
        if let Some(full) = cap_rows.get(&'K').copied()
            && let Some(part) = cap_rows.get_mut(&'k')
        {
            *part = chips_max(*part, full);
        }
        if let Some(full) = cap_counts.get(&'K').copied()
            && let Some(part) = cap_counts.get_mut(&'k')
        {
            part.payloads = part.payloads.max(full.payloads);
            part.draws = part.draws.max(full.draws);
        }
        for (k, r) in &cap_rows {
            println!(
                "R2P8B CAP-LB class {k} rows {:?} payloads {} draws {} rounds {}",
                r.to_array(),
                cap_counts[k].payloads,
                cap_counts[k].draws,
                cap_counts[k].rounds
            );
        }
        // F capacity, upper bound (admission, analytic): every FINISH_LIST slot present (78 tables with
        // the closer), each tree at most 29 variables (the four-polynomial budget: < 2^30 input cells), at
        // most one half a layer per tree, bins per stream at most min(trees, 32) (the note's first-fit
        // bound), each bin at most R(29) = 0 + 2 + ... + 28 = 210 rounds over 15 steps at degree 5.
        let mut ub = GroupCounts::default();
        let (mut trees_g, mut trees_l, mut claims, mut factors, mut unpriced) =
            (0, 0, 0, 0, Vec::new());
        for (kind, m) in FINISH_LIST.iter().copied().chain([("LOCAL_BYTES", 1)]) {
            match kind_meta.get(kind) {
                Some(&(_, f, c, _, local)) => {
                    trees_g += m * c;
                    claims += m;
                    if local {
                        trees_l += m * c;
                        claims += m;
                    }
                    factors += m * f;
                }
                None => unpriced.push(kind),
            }
        }
        let bins = trees_g.min(32) + trees_l.min(32);
        ub.trees = trees_g + trees_l;
        ub.bins = bins;
        ub.rounds = bins * 210;
        ub.halves = ub.trees * 29;
        ub.payloads = 2 * ub.trees + 5 * ub.rounds + 4 * ub.halves + 2 * claims + 29 * 6 + factors;
        ub.draws = ub.rounds + 3 * 15 * bins + ub.trees + 2 * 29 + 1;
        println!(
            "R2P8B CAP-UB F trees {} (global {trees_g} local {trees_l}) bins {bins} rounds {} halves {} payloads {} draws {} factors {factors} | kinds not in the three manifests (unpriced): {unpriced:?}",
            ub.trees, ub.rounds, ub.halves, ub.payloads, ub.draws
        );
        // UB rows (MODEL): the observed F group with the most rows per payload, scaled to ub's payloads.
        let mut f_ratio = ChipRows::default();
        let mut f_best = (0usize, 1usize);
        for b in &blocks {
            for g in 0..b.loads.len() {
                if b.classes[g] == 'F' {
                    let r: usize = b.loads[g].to_array().iter().sum();
                    if r * f_best.1 > f_best.0 * b.counts[g].payloads {
                        f_best = (r, b.counts[g].payloads);
                        f_ratio = b.loads[g];
                    }
                }
            }
        }
        let ub_f_rows = chips_scale(f_ratio, ub.payloads, f_best.1);
        let ub_f_route = routing(&ub);
        println!(
            "R2P8B CAP-UB F rows {:?} (scaled from an F group of {} payloads) + routing {:?}",
            ub_f_rows.to_array(),
            f_best.1,
            ub_f_route.to_array()
        );
        println!(
            "R2P8B | block | tuple | today live / padded (M trace rows) | sparse live / padded | fixed LB live / padded | Δ padded LB vs today | s (L1) | fixed UB-F padded | Δ s (UB) |"
        );
        for b in &blocks {
            let n = b.loads.len();
            let today = b.loads.iter().fold(b.front, |a, &l| a.plus(l));
            let (tl, tp) = trace_rows(today);
            let variable = |g: usize| {
                matches!(b.classes[g], 'W' | 'F' | 'P') || (b.classes[g] == 'K' && b.partial_k[g])
            };
            // Sparse: today's emission + routing on variable groups + 10 % counted surcharge there.
            let mut sparse = b.front;
            let mut fixed_lb = b.front;
            let mut fixed_ub = b.front;
            for g in 0..n {
                let mut l = b.loads[g];
                if variable(g) {
                    l = chips_scale(l, 110, 100).plus(routing(&b.counts[g]));
                    let k = key(b, g);
                    let cap = chips_scale(cap_rows[&k], 110, 100).plus(routing(&cap_counts[&k]));
                    fixed_lb = fixed_lb.plus(cap);
                    fixed_ub = fixed_ub.plus(if b.classes[g] == 'F' {
                        chips_scale(ub_f_rows, 110, 100).plus(ub_f_route)
                    } else {
                        cap
                    });
                } else {
                    fixed_lb = fixed_lb.plus(l);
                    fixed_ub = fixed_ub.plus(l);
                }
                sparse = sparse.plus(l);
            }
            let (sl, sp) = trace_rows(sparse);
            let (ll, lp) = trace_rows(fixed_lb);
            let (_, up) = trace_rows(fixed_ub);
            let m = |a: &[usize; 10]| a.iter().sum::<usize>() as f64 / 1e6;
            let tuple: String = b.classes.iter().collect();
            // Calibrated: Run C's measured L1 prove seconds over this proxy's padded rows today; O3's
            // measured total delta; gate B (+0.30 s on the large block 25481021, +0.20 s otherwise).
            let (l1_s, o3, gate) = match b.name.as_str() {
                "25475471" => (0.869, 0.023, 0.20),
                "25481021" => (1.688, -0.088, 0.30),
                _ => (1.355, 0.049, 0.20),
            };
            let spm = l1_s / m(&tp);
            let d_lb = (m(&lp) - m(&tp)) * spm;
            let d_sp = (m(&sp) - m(&tp)) * spm;
            println!(
                "R2P8B GATE {} s/M(proxy) {spm:.4} | sparse padded Δ {d_sp:+.3} s, total with O3 {:+.3} | fixed-LB padded Δ {d_lb:+.3} s, total with O3 {:+.3} vs gate {gate:+.2} -> {} | fixed-LB live rows vs today {:+.1} %",
                b.name,
                o3 + d_sp,
                o3 + d_lb,
                if o3 + d_lb <= gate { "PASS" } else { "FAIL" },
                100.0 * (m(&ll) - m(&tl)) / m(&tl)
            );
            println!(
                "R2P8B | {} | {tuple} | {:.2} / {:.2} | {:.2} / {:.2} | {:.2} / {:.2} | {:+.2} M | {:+.3} | {:.2} | {:+.3} |",
                b.name,
                m(&tl),
                m(&tp),
                m(&sl),
                m(&sp),
                m(&ll),
                m(&lp),
                m(&lp) - m(&tp),
                (m(&lp) - m(&tp)) * S_PER_M,
                m(&up),
                (m(&up) - m(&tp)) * S_PER_M,
            );
            println!(
                "R2P8B CHIPS {} today live {tl:?}\nR2P8B CHIPS {} today pad  {tp:?}\nR2P8B CHIPS {} sparse pad {sp:?}\nR2P8B CHIPS {} fixedLB pad {lp:?}\nR2P8B CHIPS {} fixedUB pad {up:?}",
                b.name, b.name, b.name, b.name, b.name
            );
            for g in 0..n {
                println!(
                    "R2P8B G {} g{g} {} var {} rows {:?} payloads {} draws {} rounds {}",
                    b.name,
                    key(b, g),
                    variable(g),
                    b.loads[g].to_array(),
                    b.counts[g].payloads,
                    b.counts[g].draws,
                    b.counts[g].rounds
                );
            }
        }
    }

    /// One level-1 layout from real program rows: tables, padded rows, committed cells, groups
    /// (roots), the widest table, under per-chip cuts (`None` = the format's).
    struct L1Layout {
        tables: usize,
        padded: usize,
        cells: usize,
        groups: usize,
        widest: (usize, usize),
        by_chip: Vec<(usize, Vec<usize>)>,
        b3l: [usize; 5],
    }

    fn l1_build(
        plan: &WhirBlockPlan,
        rows: &crate::lfm::wlfm::ProgramRows,
        cuts: [Option<u32>; crate::lfm::compiler::NUM_CHIPS],
    ) -> crate::lfm::wlfm::WlfmBuild {
        let _cuts = crate::lfm::wlfm::test_format::set_chip_cuts(cuts);
        crate::lfm::levels::level1_shape_of_rows(plan, rows).expect("level-1 shape")
    }

    fn layout_of(build: &crate::lfm::wlfm::WlfmBuild) -> L1Layout {
        let a = &build.artifacts;
        let shapes = a.shapes(&a.airs());
        let padded: usize = a.table_num_vars.iter().map(|&v| 1usize << v).sum();
        let cells: usize = shapes.iter().map(|&(w, v)| w << v).sum();
        let widest = shapes
            .iter()
            .copied()
            .max_by_key(|&(w, v)| (w, v))
            .unwrap_or_default();
        L1Layout {
            tables: a.table_num_vars.len(),
            padded,
            cells,
            groups: a.sizes.len(),
            widest,
            by_chip: a
                .lfm_chunks
                .iter()
                .enumerate()
                .map(|(c, ch)| (c, ch.clone()))
                .collect(),
            b3l: [
                a.b3l.rounds.iter().sum::<usize>() + a.b3l.heads.iter().sum::<usize>(),
                a.b3l.rounds.len() + a.b3l.heads.len(),
                a.b3l.muxes.iter().sum(),
                a.b3l.caps.iter().sum(),
                a.b3l.cap_reads.iter().sum(),
            ],
        }
    }

    fn l1_layout(
        plan: &WhirBlockPlan,
        rows: &crate::lfm::wlfm::ProgramRows,
        cuts: [Option<u32>; crate::lfm::compiler::NUM_CHIPS],
    ) -> L1Layout {
        layout_of(&l1_build(plan, rows, cuts))
    }

    /// Route 2 T3 inventory: what a tuple pins. Two corpus statements, each slot-packed (piece 1's
    /// `slot_pack`, the census's own packer: the corpus proofs predate the slot packer); asserts they
    /// share a tuple, then prints each group's tables as kind@vars side by side and counts the groups
    /// whose members or heights differ. The tuple is group counts by class and the last tail group's
    /// polynomials; a K, C or E group's tables sit at nominal heights, so only W, F and page groups
    /// can differ within one tuple. Measurement only.
    #[test]
    #[ignore = "route-2 T3 inventory: needs CENSUS_ELF + CENSUS_FILES (exactly two proofs)"]
    fn route2_t3_same_tuple_inventory() {
        let blocks = load();
        let plans: Vec<(String, SlotPlan)> = blocks
            .iter()
            .map(|(block, _, census)| {
                let tables: Vec<Tab> = census.iter().map(|(_, t)| t.clone()).collect();
                (block.clone(), slot_pack(&tables).expect("fits"))
            })
            .collect();
        let [(na, a), (nb, b)] = &plans[..] else {
            panic!("CENSUS_FILES names two proofs")
        };
        println!("R2T3 {na} tuple {:?} | {nb} tuple {:?}", a.tuple, b.tuple);
        assert_eq!(a.tuple, b.tuple, "the pair shares a tuple");
        let show = |g: &[Tab]| -> Vec<String> {
            g.iter().map(|t| format!("{}@{}", t.kind, t.vars)).collect()
        };
        let groups = |p: &SlotPlan| -> Vec<(char, Vec<String>)> {
            p.full_groups
                .iter()
                .map(|g| ('K', show(g)))
                .chain(p.tail.iter().map(|g| ('T', show(g))))
                .chain(std::iter::once(('P', show(&p.page))))
                .collect()
        };
        let (ga, gb) = (groups(a), groups(b));
        assert_eq!(ga.len(), gb.len(), "one group count");
        let mut differ = BTreeMap::<char, (usize, usize)>::new();
        for (g, ((ca, ma), (_, mb))) in ga.iter().zip(&gb).enumerate() {
            let e = differ.entry(*ca).or_default();
            e.1 += 1;
            if ma == mb {
                println!("R2T3 g{g} {ca}: same ({} tables)", ma.len());
                continue;
            }
            e.0 += 1;
            let kinds = |m: &[String]| -> Vec<String> {
                m.iter()
                    .map(|x| x.split('@').next().unwrap_or("").to_owned())
                    .collect()
            };
            println!(
                "R2T3 g{g} {ca}: DIFF ({} vs {} tables; kinds {})",
                ma.len(),
                mb.len(),
                if kinds(ma) == kinds(mb) {
                    "same, heights differ"
                } else {
                    "differ"
                }
            );
            println!("R2T3   {na}: {ma:?}");
            println!("R2T3   {nb}: {mb:?}");
        }
        println!("R2T3 groups differing / groups, by class: {differ:?}");
    }

    /// Piece 8b′ (D-ROUTE2-PIECE8-astra, "Repricing after 8b"): price the normal profile on the
    /// PRODUCTION level-1 layout. Real `ProgramRows` by compiler family from the closed-block count
    /// pass (`count_closed_block_parts` + `plan_pieces`, per part: front, each group, tail), laid out by
    /// the production shape builder (`table_rows`, chip cuts, lean B3L/MUX/CAP/CAP_READ cuts, groups
    /// = roots). Candidate: every variable position (W, F, P, partial K) at its class's per-family
    /// maximum over the three manifests, +10 % counted execution there, + routing of one extension
    /// word a payload: P + 5 D words into each of HINT, CAP and CAP_READ (class-max P, D), with the
    /// note's keyed cuts on base ALU / ext ALU / HINT.
    #[test]
    #[ignore = "route-2 piece 8b': needs CENSUS_ELF + CENSUS_FILES (slot-packed proofs)"]
    fn route2_piece8b_prime_layouts() {
        use crate::lfm::compiler::{NUM_CHIPS, chip};
        use crate::lfm::levels_file::BlockLevelsFile;
        use crate::lfm::wlfm::ProgramRows;
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let width = crate::lfm::compiler::emit_rows(&[], 0, 0)
            .into_array()
            .map(|b| b.width);
        struct Block {
            name: String,
            plan: WhirBlockPlan,
            classes: Vec<char>,
            parts: Vec<[usize; NUM_CHIPS]>,
            totals: [usize; NUM_CHIPS],
            counts: Vec<GroupCounts>,
        }
        let mut blocks = Vec::new();
        for path in std::env::var("CENSUS_FILES")
            .expect("CENSUS_FILES")
            .split(':')
        {
            let bytes = std::fs::read(path).expect("proof");
            let mut st = BlockLevelsFile::from_published(&bytes, None)
                .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
                .expect("decode")
                .1
                .statement;
            let frame0 =
                crate::block_whir::block_frame(st.view(), &elf, &opts, &format).expect("frame");
            let canon = super::canonical_order(&super::frame_labels(&frame0));
            st.groups =
                super::stated_groups(&st.groups, &canon, frame0.local_base.unwrap_or(usize::MAX));
            let frame =
                crate::block_whir::block_frame(st.view(), &elf, &opts, &format).expect("frame");
            let t0 = std::time::Instant::now();
            let plan =
                WhirBlockPlan::derive(&elf, &opts, &format, st.view(), None).expect("derive");
            let counts = plan.count_closed_block_parts(4).expect("count");
            let pieces =
                crate::lfm::pieces::plan_pieces(&counts, plan.closed_block_builder().b3_lean())
                    .expect("pieces");
            println!(
                "R2P8BP derive+count {} in {:.1} s",
                block_of(path),
                t0.elapsed().as_secs_f64()
            );
            assert_eq!(
                pieces.rows.len(),
                frame.sizes.len() + 2,
                "front + groups + tail"
            );
            let refs = frame.airs.air_refs();
            let mut at = 0usize;
            let mut classes = Vec::new();
            let mut gcounts = Vec::new();
            let fc = super::frame_classes(&frame);
            for (g, &size) in frame.sizes.iter().enumerate() {
                let members: Vec<usize> = frame.order[at..at + size].to_vec();
                at += size;
                gcounts.push(group_counts(&frame, &members));
                let k = members
                    .iter()
                    .filter(|&&a| kind_of(refs[a].name()) == "KECCAK_RND")
                    .count();
                classes.push(match fc[g] {
                    Some('K') if k < 5 => 'k',
                    Some(c) => c,
                    None => '-',
                });
            }
            blocks.push(Block {
                name: block_of(path),
                plan,
                classes,
                parts: pieces.rows.clone(),
                totals: pieces.totals,
                counts: gcounts,
            });
        }
        let variable = |c: char| matches!(c, 'W' | 'F' | 'P' | 'k');
        // Class capacities: per-family max over the three manifests (a partial K takes a full K's).
        let mut cap_rows: BTreeMap<char, [usize; NUM_CHIPS]> = BTreeMap::new();
        let mut cap_counts: BTreeMap<char, (usize, usize)> = BTreeMap::new();
        for b in &blocks {
            for (g, &c) in b.classes.iter().enumerate() {
                let r = cap_rows.entry(c).or_insert([0; NUM_CHIPS]);
                for (x, &y) in r.iter_mut().zip(&b.parts[g + 1]) {
                    *x = (*x).max(y);
                }
                let e = cap_counts.entry(c).or_default();
                e.0 = e.0.max(b.counts[g].payloads);
                e.1 = e.1.max(b.counts[g].draws);
            }
        }
        if let (Some(full), Some(cf)) = (cap_rows.get(&'K').copied(), cap_counts.get(&'K').copied())
        {
            if let Some(p) = cap_rows.get_mut(&'k') {
                for (x, &y) in p.iter_mut().zip(&full) {
                    *x = (*x).max(y);
                }
            }
            if let Some(p) = cap_counts.get_mut(&'k') {
                p.0 = p.0.max(cf.0);
                p.1 = p.1.max(cf.1);
            }
        }
        for (k, r) in &cap_rows {
            println!(
                "R2P8BP CAP class {k} rows {r:?} payloads/draws {:?}",
                cap_counts[k]
            );
        }
        let names = [
            "CONST", "BALU", "XALU", "SELECT", "BITDEC", "LANES", "HINT", "PUBLIC", "B3L", "MUX",
            "CAP", "CAP_READ",
        ];
        for b in &blocks {
            // Measured (O3 run6): L1 padded rows C / S, Run C control L1 prove s, O3 Δ, gate B, the
            // note's candidate cuts (BALU, XALU, HINT) and modelled extra padded rows.
            let (meas_c, meas_s, l1_s, o3, gate, cuts, model_extra) = match b.name.as_str() {
                "25475471" => (14.66, 14.80, 0.869, 0.023, 0.20, (20, 22, 22), 706_560usize),
                "25481021" => (29.36, 29.16, 1.688, -0.088, 0.30, (21, 22, 22), 713_216),
                _ => (20.41, 20.41, 1.355, 0.049, 0.20, (22, 21, 21), 1_206_272),
            };
            let base = ProgramRows {
                real: b.totals,
                width,
                greedy_lean_tail: false,
                lean_tail: crate::lfm::levels::level_lean_tail(1),
            };
            let mut cand = b.totals;
            let mut routed = 0usize;
            let (mut routed_p, mut routed_d) = (0usize, 0usize);
            let mut nvar = 0usize;
            for (g, &c) in b.classes.iter().enumerate() {
                if !variable(c) {
                    continue;
                }
                nvar += 1;
                let cap = cap_rows[&c];
                let (p, d) = cap_counts[&c];
                // The counted-execution charge (test input R2_COUNTED): `blanket10` (the note's +10 %
                // of the group's capacity, the default), `blanket129` (+12.9 %, 8e′ E1's 105 vs 93
                // rows a round) or `perround` (the bare capacity plus E1's measured overhead a round:
                // BALU 1, BITDEC 1, MUX 10, charged on every draw, an upper bound on rounds).
                let mode = std::env::var("R2_COUNTED").unwrap_or_else(|_| "blanket10".into());
                for i in 0..NUM_CHIPS {
                    let charged = match mode.as_str() {
                        "blanket10" => (cap[i] * 110).div_ceil(100),
                        "blanket129" => (cap[i] * 1129).div_ceil(1000),
                        "perround" => {
                            cap[i]
                                + d * match i {
                                    i if i == chip::BALU || i == chip::BITDEC => 1,
                                    i if i == chip::MUX => 10,
                                    _ => 0,
                                }
                        }
                        other => panic!("R2_COUNTED={other}"),
                    };
                    cand[i] = cand[i] - b.parts[g + 1][i] + charged;
                }
                routed += p + 5 * d;
                routed_p += p;
                routed_d += d;
            }
            // 8c′'s measured routing (`route2_piece8c_one_routed_word`): a payload adds one CAP node and
            // one CAP_READ, no HINT (the proof's arena word is the install) and no unpack; its index is a
            // counter, one BALU a read (MODEL: the fixture's index was a constant or bits). A draw keeps
            // the note's five-word hand-off on HINT, CAP and CAP_READ (not exercised by 8c′).
            let mut cand_c = cand;
            for c in [chip::HINT, chip::CAP, chip::CAP_READ] {
                cand[c] += routed;
            }
            cand_c[chip::HINT] += 5 * routed_d;
            for c in [chip::CAP, chip::CAP_READ, chip::BALU] {
                cand_c[c] += routed_p + 5 * routed_d;
            }
            let cand_c = ProgramRows {
                real: cand_c,
                width,
                greedy_lean_tail: false,
                lean_tail: crate::lfm::levels::level_lean_tail(1),
            };
            let cand = ProgramRows {
                real: cand,
                width,
                greedy_lean_tail: false,
                lean_tail: crate::lfm::levels::level_lean_tail(1),
            };
            let mut keyed = [None; NUM_CHIPS];
            keyed[chip::BALU] = Some(cuts.0);
            keyed[chip::XALU] = Some(cuts.1);
            keyed[chip::HINT] = Some(cuts.2);
            let lb = l1_layout(&b.plan, &base, [None; NUM_CHIPS]);
            let ls = l1_layout(&b.plan, &cand, [None; NUM_CHIPS]);
            let lk = l1_layout(&b.plan, &cand, keyed);
            // Best keyed cut on the three families over {20, 21, 22}^3 at 6 ms a table.
            let spm = l1_s / meas_c;
            let price = |l: &L1Layout, per_table: f64| {
                o3 + (l.padded as f64 - lb.padded as f64) / 1e6 * spm
                    + per_table * (l.tables as f64 - lb.tables as f64).max(0.0)
            };
            // Also outside the note's premise: SELECT keyed too (its real family is small, near 2^18).
            let mut best = (f64::MAX, (0, 0, 0));
            let mut best_sel = (f64::MAX, (0, 0, 0, 0), 0usize);
            for x in 20..=22 {
                for y in 20..=22 {
                    for z in 20..=22 {
                        for w in [17, 18, 19, 20, 22] {
                            let mut k = [None; NUM_CHIPS];
                            k[chip::BALU] = Some(x);
                            k[chip::XALU] = Some(y);
                            k[chip::HINT] = Some(z);
                            if w < 22 {
                                k[chip::SELECT] = Some(w);
                            }
                            let l = l1_layout(&b.plan, &cand, k);
                            let s = price(&l, 0.006);
                            if w == 22 && s < best.0 {
                                best = (s, (x, y, z));
                            }
                            if s < best_sel.0 {
                                best_sel = (s, (x, y, z, w), l.padded);
                            }
                        }
                    }
                }
            }
            let mut ks = keyed;
            ks[chip::SELECT] = Some(18);
            let lks = l1_layout(&b.plan, &cand, ks);
            println!(
                "R2P8BP GATE {} note cuts + SELECT 18: Δpadded {:+.3} M (ratio {:.2}) Δtables {:+} Δgroups {:+} total {:+.3} s (10 ms {:+.3}) | best with SELECT keyed {:?} total {:+.3} s Δpadded {:+.3} M",
                b.name,
                (lks.padded as f64 - lb.padded as f64) / 1e6,
                (lks.padded as f64 - lb.padded as f64) / model_extra as f64,
                lks.tables as i64 - lb.tables as i64,
                lks.groups as i64 - lb.groups as i64,
                price(&lks, 0.006),
                price(&lks, 0.010),
                best_sel.1,
                best_sel.0,
                (best_sel.2 as f64 - lb.padded as f64) / 1e6
            );
            // Piece 8b′.1: the actual parent emitter (the levels' leg program over each level-1
            // shape), level 2 (the block chain's last W-LFM level), in place of the 6 ms a table allowance. Level-2 seconds
            // per padded row from Run C (canonical arm): L2 prove / L2 padded rows.
            let (l2_s, l2_meas) = match b.name.as_str() {
                "25475471" => (0.321, 2.101568),
                "25481021" => (0.555, 4.146496),
                _ => (0.458, 3.611968),
            };
            let s2 = l2_s / l2_meas;
            let mb = |x: usize| x as f64 / 1e6;
            let parent_cut = |b1: &crate::lfm::wlfm::WlfmBuild, cuts: [Option<u32>; NUM_CHIPS]| {
                let (r2, b2) =
                    crate::lfm::levels::parent_of_shape(&b.plan, b1, 1, cuts).expect("level 2");
                (r2, layout_of(&b2))
            };
            let parent = |b1: &crate::lfm::wlfm::WlfmBuild| parent_cut(b1, [None; NUM_CHIPS]);
            let (r2b, l2b) = parent(&l1_build(&b.plan, &base, [None; NUM_CHIPS]));
            println!(
                "R2P8B1 {} base L2: real {:?} | tables {} padded {:.3} M (Run C {l2_meas:.3} M, {:+.2} %) groups {} widest {:?}",
                b.name,
                r2b.real,
                l2b.tables,
                mb(l2b.padded),
                100.0 * (mb(l2b.padded) - l2_meas) / l2_meas,
                l2b.groups,
                l2b.widest,
            );
            for (tag, k) in [
                ("stock", [None; NUM_CHIPS]),
                ("keyed", keyed),
                ("keyed+SELECT18", ks),
            ] {
                let b1 = l1_build(&b.plan, &cand, k);
                let l1 = layout_of(&b1);
                let (r2, l2) = parent(&b1);
                let d1 = (l1.padded as f64 - lb.padded as f64) / 1e6 * spm;
                let d2 = (l2.padded as f64 - l2b.padded as f64) / 1e6 * s2;
                let total = o3 + d1 + d2;
                println!(
                    "R2P8B1 GATE {} {tag}: L1 Δ{:+.3} M {d1:+.3} s | L2 real Δ {:?} padded Δ{:+.3} M tables {:+} groups {:+} widest {:?} {d2:+.3} s | total {total:+.3} s vs gate {gate:+.2} -> {}",
                    b.name,
                    mb(l1.padded) - mb(lb.padded),
                    core::array::from_fn::<i64, NUM_CHIPS, _>(
                        |i| r2.real[i] as i64 - r2b.real[i] as i64
                    ),
                    mb(l2.padded) - mb(l2b.padded),
                    l2.tables as i64 - l2b.tables as i64,
                    l2.groups as i64 - l2b.groups as i64,
                    l2.widest,
                    if total <= gate { "PASS" } else { "FAIL" }
                );
            }
            // P1: SELECT keyed at level 1 (cut 18) and keyed cuts at level 2: each level-2 LFM family
            // independently at the cut in 16..=22 that minimises its padded rows · s₂ + 6 ms an added
            // table (level 2's own parent is not priced here), against the format's cut.
            let base_b1 = l1_build(&b.plan, &base, [None; NUM_CHIPS]);
            for (who, b1) in [
                ("cand", l1_build(&b.plan, &cand, ks)),
                ("cand-8c-rows", l1_build(&b.plan, &cand_c, ks)),
                ("O3", base_b1),
            ] {
                let l1 = layout_of(&b1);
                let (r2, _) = parent(&b1);
                let fam = |real: usize, cut: u32| {
                    let ch = crate::lfm::wlfm::chip_chunk_rows(
                        real,
                        crate::lfm::layout::padded_rows(real),
                        cut,
                    );
                    (ch.iter().sum::<usize>(), ch.len())
                };
                let mut l2cuts = [None; NUM_CHIPS];
                for c in [
                    chip::BALU,
                    chip::XALU,
                    chip::SELECT,
                    chip::BITDEC,
                    chip::LANES,
                    chip::HINT,
                ] {
                    let real = r2.real[c];
                    if real == 0 {
                        continue;
                    }
                    let (p0, t0) = fam(real, crate::lfm::wlfm::WLFM_CHUNK_LOG);
                    let mut best = (0.0f64, None);
                    for cut in 16..crate::lfm::wlfm::WLFM_CHUNK_LOG {
                        let (p, t) = fam(real, cut);
                        let cost =
                            (p as f64 - p0 as f64) / 1e6 * s2 + 0.006 * (t as f64 - t0 as f64);
                        if cost < best.0 - 1e-9 {
                            best = (cost, Some(cut));
                        }
                    }
                    l2cuts[c] = best.1;
                }
                let (r2k, l2) = parent_cut(&b1, l2cuts);
                assert_eq!(r2k.real, r2.real, "a parent cut moves only the layout");
                let d1 = (l1.padded as f64 - lb.padded as f64) / 1e6 * spm;
                let d2 = (l2.padded as f64 - l2b.padded as f64) / 1e6 * s2;
                let dt2 = 0.006 * (l2.tables as f64 - l2b.tables as f64).max(0.0);
                let total = o3 + d1 + d2 + dt2;
                println!(
                    "R2P8P1 GATE {} {who} keyed+SELECT18+L2keyed: L2 cuts {:?} | L1 Δ{:+.3} M {d1:+.3} s | L2 padded Δ{:+.3} M tables {:+} groups {:+} {d2:+.3} s + {dt2:.3} s (6 ms a table) | chips {:?} | total {total:+.3} s vs gate {gate:+.2} -> {}",
                    b.name,
                    l2cuts
                        .iter()
                        .enumerate()
                        .filter_map(|(c, k)| k.map(|k| (names[c], k)))
                        .collect::<Vec<_>>(),
                    mb(l1.padded) - mb(lb.padded),
                    mb(l2.padded) - mb(l2b.padded),
                    l2.tables as i64 - l2b.tables as i64,
                    l2.groups as i64 - l2b.groups as i64,
                    l2.by_chip
                        .iter()
                        .map(|(c, ch)| format!("{}:{ch:?}", names.get(*c).unwrap_or(&"RANGE")))
                        .collect::<Vec<_>>(),
                    if total <= gate { "PASS" } else { "FAIL" }
                );
            }
            // R3b: the program (bounded F ladders, the route-2 default since 8f')
            // under P1's fixed keyed cuts: level 1 BALU at 20, level 2 XALU at 19. S2: those are
            // the production levers (`ChipCuts::route2_level`, no test override); the override
            // path must lay out the same tables.
            {
                let mut c1 = [None; NUM_CHIPS];
                c1[chip::BALU] = Some(20);
                c1[chip::XALU] = Some(20);
                let mut c2 = [None; NUM_CHIPS];
                c2[chip::XALU] = Some(19);
                let b1 = l1_build(&b.plan, &base, [None; NUM_CHIPS]);
                let l1 = layout_of(&b1);
                let (_, l2) = parent_cut(&b1, [None; NUM_CHIPS]);
                let o1 = l1_build(&b.plan, &base, c1);
                let (_, o2) = parent_cut(&o1, c2);
                assert_eq!(
                    (
                        b1.artifacts.table_num_vars.clone(),
                        &b1.artifacts.lfm_chunks
                    ),
                    (
                        o1.artifacts.table_num_vars.clone(),
                        &o1.artifacts.lfm_chunks
                    ),
                    "{}: level 1's production keyed cuts are the override's",
                    b.name
                );
                assert_eq!(
                    (l2.padded, l2.tables, &l2.by_chip),
                    (o2.padded, o2.tables, &o2.by_chip),
                    "{}: level 2's production keyed cuts are the override's",
                    b.name
                );
                println!(
                    "R2R3B KEYED {} bounded F: L1 BALU@20 XALU@20 padded {:.3} M tables {} | L2 XALU@19 padded {:.3} M tables {} | L1 chips {:?}",
                    b.name,
                    mb(l1.padded),
                    l1.tables,
                    mb(l2.padded),
                    l2.tables,
                    l1.by_chip
                        .iter()
                        .map(|(c, ch)| format!("{}:{ch:?}", names.get(*c).unwrap_or(&"RANGE")))
                        .collect::<Vec<_>>(),
                );
            }
            println!(
                "R2P8BP {} tuple {} variable positions {nvar} routed words a family {routed}",
                b.name,
                b.classes.iter().collect::<String>()
            );
            println!(
                "R2P8BP {} real rows base  {:?}",
                b.name,
                names.iter().zip(&base.real).collect::<Vec<_>>()
            );
            println!(
                "R2P8BP {} real rows cand  {:?}",
                b.name,
                names.iter().zip(&cand.real).collect::<Vec<_>>()
            );
            println!(
                "R2P8BP {} RECONCILE base padded {:.3} M vs O3 measured S {meas_s:.2} / C {meas_c:.2} M ({:+.2} % vs S)",
                b.name,
                mb(lb.padded),
                100.0 * (mb(lb.padded) - meas_s) / meas_s
            );
            for (tag, l) in [
                ("base", &lb),
                ("cand stock cuts", &ls),
                ("cand keyed cuts", &lk),
            ] {
                println!(
                    "R2P8BP {} {tag}: tables {} padded {:.3} M cells {:.1} M groups(roots) {} widest {:?} b3l [rows, tables, mux, cap, cap_read] {:?}",
                    b.name,
                    l.tables,
                    mb(l.padded),
                    mb(l.cells),
                    l.groups,
                    l.widest,
                    l.b3l
                );
                println!(
                    "R2P8BP {} {tag} chips {:?}",
                    b.name,
                    l.by_chip
                        .iter()
                        .map(|(c, ch)| format!("{}:{ch:?}", names.get(*c).unwrap_or(&"RANGE")))
                        .collect::<Vec<_>>()
                );
            }
            for (tag, l) in [("stock", &ls), ("keyed", &lk)] {
                println!(
                    "R2P8BP GATE {} {tag} cuts {cuts:?}: Δpadded {:+.3} M (model {:+.3} M, ratio {:.2}) Δtables {:+} Δgroups {:+} Δcells {:+.1} M | total O3+rows+6ms/table {:+.3} s (10 ms {:+.3}) vs gate {gate:+.2} -> {}",
                    b.name,
                    mb(l.padded) - mb(lb.padded),
                    mb(model_extra),
                    (l.padded as f64 - lb.padded as f64) / model_extra as f64,
                    l.tables as i64 - lb.tables as i64,
                    l.groups as i64 - lb.groups as i64,
                    mb(l.cells) - mb(lb.cells),
                    price(l, 0.006),
                    price(l, 0.010),
                    if price(l, 0.006) <= gate {
                        "PASS"
                    } else {
                        "FAIL"
                    }
                );
            }
            println!(
                "R2P8BP GATE {} best keyed cuts {:?} total {:+.3} s vs gate {gate:+.2}",
                b.name, best.1, best.0
            );
        }
    }

    /// T2 slice 1: the bins of `groups` (class, member AIRs) as the host verifier plans them: per
    /// group, per stream (local before global), the packed plan at the format's cap and pack, each
    /// bin's ladder. `route2_counts::counted_bins`' loop over caller-given groups (the inventory's
    /// slot-packed groups have no admitted frame order).
    fn t2_bins_of(
        frame: &Frame,
        groups: &[(char, Vec<usize>)],
    ) -> Vec<crate::lfm::route2_counts::CountedBin> {
        use multilinear::gkr_lockstep::ladder_steps;
        use stark::multilinear_table::batched::ClassTables;
        use stark::multilinear_table::{ArgueShape, argue_plan_packed};
        let multilinear::whir_chain::ArgueFormat::Batched {
            bin_log_cells,
            pack,
            ladder,
        } = frame.config.format.argue
        else {
            panic!("batched")
        };
        let buses: &[u64] = if frame.local_base.is_some() {
            &crate::tables::local_bytes::LOCAL_BUSES
        } else {
            &[]
        };
        let refs = frame.airs.air_refs();
        let mut out = Vec::new();
        for (g, (class, members)) in groups.iter().enumerate() {
            let layouts: Vec<_> = members
                .iter()
                .map(|&air| {
                    let (w, v) = frame.shapes[air];
                    crate::multilinear_prove::layout_of(refs[air], w, v).expect("layout")
                })
                .collect();
            let statements: Vec<_> = layouts.iter().map(|l| l.statement()).collect();
            let streams: Vec<(bool, ClassTables<'_>)> =
                if stark::multilinear_block::group_is_local(&statements, buses) {
                    vec![
                        (true, ClassTables::split(&statements, buses, true)),
                        (false, ClassTables::split(&statements, buses, false)),
                    ]
                } else {
                    vec![(false, ClassTables::all(&statements))]
                };
            for (local, split) in &streams {
                let cs = split.statements(&statements).expect("class statements");
                let shapes: Vec<ArgueShape> = cs.iter().map(ArgueShape::of).collect();
                let plan = argue_plan_packed(&shapes, bin_log_cells, pack);
                for (k, bin) in plan.bins.iter().enumerate() {
                    let input_vars: Vec<usize> = bin
                        .iter()
                        .flat_map(|&t| std::iter::repeat_n(plan.tree_vars(t), plan.chunks[t].count))
                        .collect();
                    let steps = ladder_steps(&input_vars, ladder);
                    out.push(crate::lfm::route2_counts::CountedBin {
                        group: g,
                        class: *class,
                        local: *local,
                        bin: k,
                        input_vars,
                        steps,
                    });
                }
            }
        }
        out
    }

    /// T2 slice 1: one ladder site's envelope over the training statements, keyed by (class, local
    /// stream, bin ordinal in the group's stream, step): live occurrences, the most halves, the
    /// degrees and half-count parities seen, the most active trees, whether some active tree
    /// descends one layer there (then the body carries the single relation as a second arm).
    #[derive(Clone, Debug, Default)]
    struct T2Site {
        seen: usize,
        hmax: usize,
        degrees: std::collections::BTreeSet<usize>,
        parities: std::collections::BTreeSet<usize>,
        tmax: usize,
        single: bool,
    }

    /// (class, local, bin ordinal, step).
    type T2Key = (char, bool, usize, usize);

    /// The pricing's row sink: rows of one family under one named item.
    type T2Add<'a> =
        dyn FnMut(&mut [usize; crate::lfm::compiler::NUM_CHIPS], &'static str, usize, usize) + 'a;

    fn t2_envelope(
        bins: &[crate::lfm::route2_counts::CountedBin],
        env: &mut BTreeMap<T2Key, T2Site>,
        trees: &mut BTreeMap<(char, bool, usize), Vec<usize>>,
    ) {
        use multilinear::gkr_lockstep::Relation;
        for b in bins {
            let t = trees.entry((b.class, b.local, b.bin)).or_default();
            if t.len() < b.input_vars.len() {
                t.resize(b.input_vars.len(), 0);
            }
            for (x, &h) in t.iter_mut().zip(&b.input_vars) {
                *x = (*x).max(h);
            }
            for (k, s) in b.steps.iter().enumerate() {
                let e = env.entry((b.class, b.local, b.bin, k)).or_default();
                e.seen += 1;
                e.hmax = e.hmax.max(s.halves());
                e.degrees.insert(s.degree);
                e.parities.insert(s.halves() % 2);
                e.tmax = e.tmax.max(s.relations.len());
                e.single |= s.relations.iter().any(|r| r.1 == Relation::Single);
            }
        }
    }

    /// Lever M (D-ROUTE2-COST-fable): is the gate-B harness's T1 site model (what it subtracts for
    /// today's ladder) like for like with the emitted straight ladder (what the control program
    /// holds)? Per bin shape, the model's rows (`t2_price`, `bounded = false`) against
    /// `straight_bin_rows`, both from a post-`μ`-hash entry, by chip.
    #[test]
    fn route2_lever_m_site_model_against_the_emitted_straight_ladder() {
        use crate::lfm::compiler::NUM_CHIPS;
        use crate::lfm::route2_counts::{CountedBin, class_step_cap};
        use multilinear::gkr_lockstep::ladder_steps;
        use multilinear::whir_chain::GkrLadder;
        let names = [
            "CONST", "BALU", "XALU", "SELECT", "BITDEC", "LANES", "HINT", "PUBLIC", "B3L", "MUX",
            "CAP", "CAP_READ",
        ];
        for (class, heights) in [
            ('K', vec![26usize]),
            ('K', vec![18, 18, 18, 18, 18]),
            ('C', vec![24, 24, 24]),
            ('E', vec![25, 25]),
            ('F', vec![22, 20, 18, 15, 12]),
            ('P', vec![24; 6]),
        ] {
            let cap = class_step_cap(class);
            let bin = CountedBin {
                group: 0,
                class,
                local: false,
                bin: 0,
                input_vars: heights.clone(),
                steps: ladder_steps(&heights, GkrLadder::DoubleC2),
            };
            let model = t2_price(
                &[bin],
                &[],
                &BTreeMap::new(),
                &BTreeMap::new(),
                false,
                &mut BTreeMap::new(),
            );
            let (emitted, wires) = crate::lfm::route2_bin::straight_bin_rows(&heights, cap);
            let rounds: usize = ladder_steps(&heights, GkrLadder::DoubleC2)
                .iter()
                .map(|s| s.parent)
                .sum();
            let show = |r: &[usize; NUM_CHIPS]| -> Vec<(&str, usize)> {
                names
                    .iter()
                    .copied()
                    .zip(r.iter().copied())
                    .filter(|x| x.1 > 0)
                    .collect()
            };
            println!(
                "R2M {class} {heights:?} cap {cap:?}: {rounds} rounds | model {} rows {:?} | emitted {} rows {:?} + {wires} wires | emitted − model = {} ({:.1} a round)",
                model.iter().sum::<usize>(),
                show(&model),
                emitted.iter().sum::<usize>(),
                show(&emitted),
                emitted.iter().sum::<usize>() as i64 - model.iter().sum::<usize>() as i64,
                (emitted.iter().sum::<usize>() as f64 - model.iter().sum::<usize>() as f64)
                    / rounds.max(1) as f64
            );
        }
    }

    /// Rows by family ([`crate::lfm::compiler::chip`]) of the ladder sites a block's program runs.
    /// `bounded` = the T2 tuple program over `env` at each of the block's positions; otherwise
    /// the production program today (T1: F/W/P bins counted at their class capacity, dead slots
    /// nominal; K/C/E straight). Per compression one B3L row and four message `Pack`s (LANES), the
    /// cost model's own estimate (`SpongeSchedule::rows`).
    #[allow(clippy::too_many_lines)]
    fn t2_price(
        bins: &[crate::lfm::route2_counts::CountedBin],
        positions: &[char],
        env: &BTreeMap<T2Key, T2Site>,
        trees: &BTreeMap<(char, bool, usize), Vec<usize>>,
        bounded: bool,
        detail: &mut BTreeMap<&'static str, usize>,
    ) -> [usize; crate::lfm::compiler::NUM_CHIPS] {
        use crate::lfm::compiler::{NUM_CHIPS, chip};
        use crate::lfm::route2_counts::class_step_cap;
        use crate::lfm::whir_batch::priced_step;
        use multilinear::gkr_lockstep::{LadderStep, Relation};
        use multilinear::whir_chain::GkrLadder;
        let ladder = GkrLadder::DoubleC2;
        let mut rows = [0usize; NUM_CHIPS];
        let mut add = |rows: &mut [usize; NUM_CHIPS], what: &'static str, c: usize, n: usize| {
            rows[c] += n;
            *detail.entry(what).or_default() += n;
        };
        let nominal = |k: usize, t: usize| LadderStep {
            parent: 2 * k,
            degree: Relation::Double.degree(),
            relations: (0..t).map(|a| (a, Relation::Double)).collect(),
        };
        let charge_step =
            |rows: &mut [usize; NUM_CHIPS], add: &mut T2Add<'_>, step: &LadderStep, mux: bool| {
                let (ops, lanes, comp, m) = priced_step(step, ladder);
                add(rows, "XALU ladder arithmetic", chip::XALU, ops - lanes);
                add(rows, "LANES absorb/draw", chip::LANES, lanes);
                add(rows, "B3L compressions", chip::B3L, comp);
                add(rows, "LANES compression packs", chip::LANES, 4 * comp);
                if mux {
                    add(rows, "MUX counted-slot carry", chip::MUX, m);
                }
            };
        let bits_of = |cap: usize| usize::BITS as usize - cap.leading_zeros() as usize;
        if !bounded {
            for b in bins {
                let cap = class_step_cap(b.class);
                if let Some(cap) = cap {
                    let bits = bits_of(cap);
                    add(
                        &mut rows,
                        "BALU/BITDEC active bits",
                        chip::BITDEC,
                        2 * bits + 1 + (cap + 1) * (bits + 3),
                    );
                }
                let m = b.steps.len();
                for (k, s) in b.steps.iter().enumerate() {
                    charge_step(&mut rows, &mut add, s, cap.is_some() && k >= 1);
                }
                if let Some(cap) = cap {
                    for slot in m..cap {
                        charge_step(
                            &mut rows,
                            &mut add,
                            &nominal(slot, b.input_vars.len()),
                            true,
                        );
                    }
                }
            }
            return rows;
        }
        // The tuple program: at each position, every enveloped bin of its class and stream, every
        // enveloped step of that bin, at the site's physical maximum.
        for &class in positions {
            for (&(c, local, bin), heights) in
                trees.range((class, false, 0)..=(class, true, usize::MAX))
            {
                debug_assert_eq!(c, class);
                let sites: Vec<(usize, &T2Site)> = env
                    .range((c, local, bin, 0)..=(c, local, bin, usize::MAX))
                    .map(|(k, s)| (k.3, s))
                    .collect();
                let cap = sites.len();
                let bits = bits_of(cap);
                add(
                    &mut rows,
                    "BALU/BITDEC active bits",
                    chip::BITDEC,
                    2 * bits + 1 + (cap + 1) * (bits + 3),
                );
                let tmax = heights.len();
                // Descriptor bits a = [h > 2k], b = [h > 2k + 1] a tree a step: a shift (BALU) and
                // a six-bit decomposition (BITDEC) each.
                add(&mut rows, "BALU relation bits", chip::BALU, 2 * tmax * cap);
                add(
                    &mut rows,
                    "BITDEC relation bits",
                    chip::BITDEC,
                    2 * tmax * cap,
                );
                // Leaf: each tree's point read from the bin's challenge table at its exit (one
                // CAP_READ and one index BALU a coordinate, h̄ coordinates); its p, q selected at
                // its exit step (two MUX a step); the challenge table's nodes (c₁, c₂ a step).
                let hbar: usize = heights.iter().sum();
                add(&mut rows, "CAP_READ leaf points", chip::CAP_READ, hbar);
                add(&mut rows, "BALU leaf indices", chip::BALU, hbar);
                add(&mut rows, "CAP challenge table", chip::CAP, 2 * cap + 2);
                add(&mut rows, "MUX leaf p/q", chip::MUX, 2 * tmax * cap);
                for &(k, s) in &sites {
                    let dmax = *s.degrees.iter().max().expect("a degree");
                    // The body: every enveloped tree two layers (the nominal step), its residual
                    // gated by a; where some tree goes one layer, the single relation too and the
                    // a/b selects of residual and claims (two relations + four lines, six XALU).
                    let body = LadderStep {
                        parent: 2 * k,
                        degree: dmax,
                        relations: (0..s.tmax).map(|a| (a, Relation::Double)).collect(),
                    };
                    let (ops, lanes, _, m) = priced_step(&body, ladder);
                    let lanes_body = 2 * k * dmax + 4 * s.hmax + 3 + 2 * k;
                    add(&mut rows, "XALU ladder arithmetic", chip::XALU, ops - lanes);
                    add(&mut rows, "LANES absorb/draw", chip::LANES, lanes_body);
                    if s.single {
                        add(
                            &mut rows,
                            "XALU single arm + selects",
                            chip::XALU,
                            s.tmax * (5 + 4 + 6),
                        );
                    }
                    add(&mut rows, "MUX counted-slot carry", chip::MUX, m);
                    // The sponge at its physical maximum: μ (two), each round's common prefix
                    // plus its final arm(s) and refill (3 / 4 a fixed degree, 5 mixed), the
                    // half segment's full predecessors to H̄, one final a parity seen, two
                    // refills for c₁ and c₂.
                    let round = match (s.degrees.contains(&3), s.degrees.contains(&5)) {
                        (true, true) => 5,
                        (true, false) => 3,
                        _ => 4,
                    };
                    let full = (32 + 96 * s.hmax).div_ceil(64) - 1;
                    let finals = s.parities.len();
                    let comp = 2 + 2 * k * round + full + finals + 2;
                    add(&mut rows, "B3L compressions", chip::B3L, comp);
                    add(&mut rows, "LANES compression packs", chip::LANES, 4 * comp);
                    // CV after exactly N − 1 blocks (two words a candidate) and the final arm's
                    // block select; mixed-degree rounds the same, a round.
                    add(
                        &mut rows,
                        "MUX segment CV/final selects",
                        chip::MUX,
                        2 * (full + finals) + if round == 5 { 2 * 2 * 2 * k } else { 0 },
                    );
                    // Byte assembly: each reserved half word routed from the compact arena (one
                    // CAP node, one CAP_READ, one index BALU: 8c′'s measured routed word).
                    add(&mut rows, "CAP half words", chip::CAP, 4 * s.hmax);
                    add(&mut rows, "CAP_READ half words", chip::CAP_READ, 4 * s.hmax);
                    add(&mut rows, "BALU half-word offsets", chip::BALU, 4 * s.hmax);
                }
            }
        }
        rows
    }

    /// T2 slice 1a: one table's rows by family outside its ladder (phases C and Rd, its factor
    /// and column absorbs, its share of the stacked opening), at height `h` in a group whose
    /// constraint sumcheck runs `nmax` variables; and its absorbed bytes and AIR degree. `reserved`
    /// = a slot of the tuple program (MODEL): its column routed from the arena (one CAP node, one
    /// CAP_READ, one index BALU, 8c′'s routed word), its stack prefix indicator from data bits
    /// (three rows a bit for `27 − h` bits instead of one, the offset's BITDEC), its presence gating
    /// the rule and claim (four XALU, two MUX) and its record's range checks (three BITDEC, three
    /// BALU). Otherwise the production program's table: the indicator from constant bits.
    fn t2_table_cost(
        frame: &Frame,
        air: usize,
        h: usize,
        nmax: usize,
        reserved: bool,
    ) -> ([usize; crate::lfm::compiler::NUM_CHIPS], usize, usize) {
        t2_table_cost_open(frame, air, h, h, nmax, reserved)
    }

    /// [`t2_table_cost`] with the stack prefix charged at height `h_open` (T2 slice 1 of
    /// D-ROUTE2-KINDS: a bank slot's opening at its kind's smallest observed height, the body at
    /// its reference height `h`).
    fn t2_table_cost_open(
        frame: &Frame,
        air: usize,
        h: usize,
        h_open: usize,
        nmax: usize,
        reserved: bool,
    ) -> ([usize; crate::lfm::compiler::NUM_CHIPS], usize, usize) {
        use crate::lfm::compiler::{NUM_CHIPS, chip};
        let refs = frame.airs.air_refs();
        let mut shapes = frame.shapes.clone();
        shapes[air].1 = h;
        let s = crate::lfm::whir_block::Shapes::build(&refs, &shapes, &[air]).expect("shape");
        let ts = s.table_shapes();
        let arg = stark::multilinear_table::ArgueShape::of(&s.layouts[0].statement());
        let (ops, factors, comp) =
            crate::lfm::whir_batch::priced_table_rest(&ts[0], arg.shifted, nmax);
        let cols = ts[0].num_columns;
        let p = 27usize.saturating_sub(h_open).max(1);
        let mut r = [0usize; NUM_CHIPS];
        r[chip::XALU] += ops;
        r[chip::LANES] += factors + cols + 4 * comp;
        r[chip::B3L] += comp;
        // `T2_OPEN=table`: the slot's stack offset from data bits once (three rows a bit), each
        // column's prefix at its constant offset within the table as today.
        let per_table = std::env::var("T2_OPEN").is_ok_and(|v| v == "table");
        // `T2_OPEN=carry` (D-ROUTE2-KINDS slice 2): the slot's columns as run pieces, each piece's
        // weight by `emit_run_weight` (measured rows) at the physical maximum of pieces (one more
        // than the polynomials the slot can span, plus a prepared run), its low equality, its
        // routing into one of the group's four polynomials; per column the γ power, the claimed
        // fold and one more (3 XALU).
        // A kind's width is fixed, so its program takes the cheaper of the run form and the
        // per-column form (`cols · (3 + 3p)` XALU, a prefix decomposition a column).
        let carry = std::env::var("T2_OPEN").is_ok_and(|v| v == "carry");
        let pieces = (cols << h).div_ceil(1 << 27) + 2;
        let run = run_weight_rows(p, 16);
        let run_total = pieces * run.iter().sum::<usize>()
            + cols * 3
            + pieces * (3 * h + 1 + 2 * MAXP)
            + pieces * (MAXP + 4);
        let carry = carry && run_total < cols * (3 + 3 * p) + cols;
        if reserved && carry {
            for (i, n) in run.iter().enumerate() {
                r[i] += pieces * n;
            }
            r[chip::XALU] += cols * 3 + pieces * (3 * h + 1 + 2 * MAXP) + 4;
            r[chip::BALU] += pieces * (MAXP + 4);
        }
        if reserved && per_table {
            r[chip::XALU] += cols * (3 + p) + 3 * p + 4;
        }
        if reserved && !per_table && !carry {
            r[chip::XALU] += cols * (3 + 3 * p) + 4;
        }
        if reserved {
            r[chip::BITDEC] += if carry { 3 } else { cols + 3 };
            r[chip::CAP] += cols;
            r[chip::CAP_READ] += cols;
            r[chip::BALU] += cols + 3;
            r[chip::MUX] += 2;
        } else {
            r[chip::XALU] += cols * (3 + p);
        }
        (r, 24 * (factors + cols), arg.degree)
    }

    /// The rows [`emit_run_weight`] emits for one piece at `p` high coordinates and `ord_bits`
    /// ordinal bits, by chip.
    fn run_weight_rows(p: usize, ord_bits: usize) -> [usize; crate::lfm::compiler::NUM_CHIPS] {
        use crate::lfm::builder::LfmBuilder;
        use crate::tables::types::{FE, FEE};
        let mut b = LfmBuilder::new();
        let at: Vec<_> = (0..p)
            .map(|i| b.ext_const(&FEE::from(3 + i as u64)))
            .collect();
        let gamma = b.ext_const(&FEE::from(7u64));
        let (st, w, o) = (
            b.felt_const(FE::from(1u64)),
            b.felt_const(FE::from(2u64)),
            b.felt_const(FE::from(3u64)),
        );
        let before = b.instrs().len();
        let _ = emit_run_weight(&mut b, &at, gamma, st, w, o, ord_bits);
        let mut rows = [0usize; crate::lfm::compiler::NUM_CHIPS];
        for i in &b.instrs()[before..] {
            let (c, n) = crate::lfm::compiler::chip_rows_of(i);
            rows[c] += n;
        }
        rows
    }

    /// D-ROUTE2-KINDS slice 2: the carry-safe run weight equals the stacked weight natively, run by
    /// run, on mixed heights, alignments with carries, a table split across two polynomials, a
    /// prepared/committed pair of layouts, non-Boolean points and γ ∈ {0, 1, random}: per
    /// polynomial, `emit_weight_at` (the production verifier's emitter) executed, a direct host
    /// sum, and Σ over runs of `eq(point, at_low) · emit_run_weight` executed agree.
    #[cfg(not(feature = "blake2b-320"))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn route2_kinds_carry_safe_run_weight() {
        use crate::lfm::builder::LfmBuilder;
        use crate::lfm::compiler::compile;
        use crate::lfm::executor::execute;
        use crate::lfm::whir_poly::emit_eq_eval;
        use crate::lfm::whir_stacked::{ColumnClaim, emit_weight_at};
        use crate::lfm::word::word_as_ext;
        use crate::tables::types::{FE, FEE};
        use multilinear::stacking::StackedLayout;
        let mut seed = 0x5EED_u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            FE::from(seed >> 1)
        };
        // (n_stack, runs as (height, columns)), each run one table: one claimed point.
        type Case = (&'static str, usize, Vec<(usize, usize)>);
        let cases: Vec<Case> = vec![
            ("aligned", 8, vec![(3, 5), (2, 6), (4, 3)]),
            ("carry", 8, vec![(0, 7), (3, 13), (1, 2)]),
            (
                "mixed heights",
                9,
                vec![(5, 1), (2, 9), (4, 2), (1, 5), (3, 7)],
            ),
            ("two polys", 7, vec![(4, 5), (3, 11), (2, 4)]),
            ("whole poly", 6, vec![(3, 8), (3, 3)]),
            ("prepared", 8, vec![(3, 6), (5, 3)]),
            ("committed", 9, vec![(3, 21), (6, 2), (2, 9)]),
        ];
        let mut checked = 0usize;
        for (name, n_stack, runs) in &cases {
            let heights: Vec<usize> = runs
                .iter()
                .flat_map(|&(h, w)| std::iter::repeat_n(h, w))
                .collect();
            let layout = StackedLayout::build(&heights, *n_stack).expect("layout");
            let pl = layout.placements();
            for gamma_v in [FEE::zero(), FEE::one(), FEE::new([rnd(), rnd(), rnd()])] {
                let at_v: Vec<FEE> = (0..*n_stack)
                    .map(|_| FEE::new([rnd(), rnd(), rnd()]))
                    .collect();
                let points_v: Vec<Vec<FEE>> = runs
                    .iter()
                    .map(|&(h, _)| (0..h).map(|_| FEE::new([rnd(), rnd(), rnd()])).collect())
                    .collect();
                let run_of: Vec<usize> = runs
                    .iter()
                    .enumerate()
                    .flat_map(|(r, &(_, w))| std::iter::repeat_n(r, w))
                    .collect();
                // Host: Σ_c γ^c · Π_i eq(prefix bit, at_i) · eq(point, at_low).
                let eqv = |x: &[FEE], y: &[FEE]| -> FEE {
                    x.iter().zip(y).fold(FEE::one(), |acc, (a, b)| {
                        acc * (a * b + (FEE::one() - a) * (FEE::one() - b))
                    })
                };
                let mut host = vec![FEE::zero(); layout.num_polys()];
                for (c, place) in pl.iter().enumerate() {
                    let pre = n_stack - place.num_vars;
                    let ind = place
                        .prefix_bits()
                        .iter()
                        .zip(&at_v[..pre])
                        .fold(FEE::one(), |acc, (&bit, a)| {
                            acc * if bit { *a } else { FEE::one() - a }
                        });
                    host[place.poly] +=
                        gamma_v.pow(c as u64) * ind * eqv(&points_v[run_of[c]], &at_v[pre..]);
                }
                let mut b = LfmBuilder::new();
                let at: Vec<_> = at_v.iter().map(|x| b.ext_const(x)).collect();
                let gamma = b.ext_const(&gamma_v);
                let points: Vec<Vec<_>> = points_v
                    .iter()
                    .map(|pt| pt.iter().map(|x| b.ext_const(x)).collect())
                    .collect();
                let powers: Vec<_> = (0..pl.len())
                    .map(|c| b.ext_const(&gamma_v.pow(c as u64)))
                    .collect();
                let claims: Vec<ColumnClaim<'_>> = (0..pl.len())
                    .map(|c| ColumnClaim {
                        point: &points[run_of[c]],
                        weight: powers[c],
                    })
                    .collect();
                let native: Vec<_> = (0..layout.num_polys())
                    .map(|poly| emit_weight_at(&mut b, &layout, poly, &claims, &at))
                    .collect();
                // The runs cut into pieces at polynomial boundaries, each piece's place as data.
                let mut mine: Vec<Option<crate::lfm::builder::Ext>> =
                    vec![None; layout.num_polys()];
                let mut pieces = 0usize;
                let mut c = 0usize;
                while c < pl.len() {
                    let r = run_of[c];
                    let mut e = c;
                    while e < pl.len() && run_of[e] == r && pl[e].poly == pl[c].poly {
                        e += 1;
                    }
                    let h = pl[c].num_vars;
                    let pre = n_stack - h;
                    let start = b.felt_const(FE::from((pl[c].offset >> h) as u64));
                    let width = b.felt_const(FE::from((e - c) as u64));
                    let ord = b.felt_const(FE::from(c as u64));
                    let w = emit_run_weight(&mut b, &at[..pre], gamma, start, width, ord, 8);
                    let low = emit_eq_eval(&mut b, &points[r], &at[pre..]);
                    let term = b.emul(w, low);
                    let poly = pl[c].poly;
                    mine[poly] = Some(match mine[poly] {
                        None => term,
                        Some(acc) => b.eadd(acc, term),
                    });
                    pieces += 1;
                    c = e;
                }
                for poly in 0..layout.num_polys() {
                    b.public(native[poly].as_cell());
                    b.public(mine[poly].expect("a run in every polynomial").as_cell());
                }
                let program = compile(b.finish());
                let exec = execute(&program, &[]).expect("executes");
                let out: Vec<FEE> = exec
                    .public_words
                    .iter()
                    .map(|(_, w)| word_as_ext(w).expect("ext"))
                    .collect();
                for poly in 0..layout.num_polys() {
                    assert_eq!(
                        out[2 * poly],
                        host[poly],
                        "{name} poly {poly}: emit_weight_at vs host"
                    );
                    assert_eq!(
                        out[2 * poly + 1],
                        host[poly],
                        "{name} poly {poly} γ {gamma_v:?}: carry-safe run weight vs host"
                    );
                    checked += 1;
                }
                if gamma_v == FEE::one() {
                    println!(
                        "R2K2 {name}: n_stack {n_stack}, runs {runs:?}, polys {}, pieces {pieces}, starts {:?}",
                        layout.num_polys(),
                        pl.iter()
                            .map(|x| (x.poly, x.offset >> x.num_vars))
                            .collect::<Vec<_>>()
                    );
                }
            }
        }
        // A tampered start (one more) moves the weight: the check is not vacuous.
        let mut b = LfmBuilder::new();
        let at: Vec<_> = (0..5)
            .map(|i| b.ext_const(&FEE::from(5 + 2 * i as u64)))
            .collect();
        let gamma = b.ext_const(&FEE::from(3u64));
        let (s0, s1, w, o) = (
            b.felt_const(FE::from(3u64)),
            b.felt_const(FE::from(4u64)),
            b.felt_const(FE::from(6u64)),
            b.felt_const(FE::from(2u64)),
        );
        let x = emit_run_weight(&mut b, &at, gamma, s0, w, o, 4);
        let y = emit_run_weight(&mut b, &at, gamma, s1, w, o, 4);
        b.public(x.as_cell());
        b.public(y.as_cell());
        let exec = execute(&compile(b.finish()), &[]).expect("executes");
        assert_ne!(
            word_as_ext(&exec.public_words[0].1),
            word_as_ext(&exec.public_words[1].1),
            "a shifted start changes the weight"
        );
        for p in [6usize, 11, 16, 22] {
            println!(
                "R2K2 ROWS p {p} ordinal bits 16: {:?}",
                run_weight_rows(p, 16)
            );
        }
        println!("R2K2 checked {checked} polynomial weights, all equal");
    }

    /// T2 slice 1a, profile `two`: the kinds the normal profile leaves to a precompile profile.
    const T2_HEAVY: [&str; 7] = [
        "ECREC_W",
        "BN254",
        "ECDAS_BN254",
        "FP254",
        "FP2_254",
        "FP381",
        "FP2_381",
    ];

    /// D-ROUTE2-KINDS (e): the frozen block-wide bank of typed F slots, (kind, slots), 25 in all.
    const T2_BANK: [(&str, usize); 10] = [
        ("KECCAK_RND", 4),
        ("ECREC_W", 2),
        ("ECDAS", 6),
        ("KECCAK_W", 2),
        ("BN254", 1),
        ("ECDAS_BN254", 3),
        ("FP254", 1),
        ("FP2_254", 2),
        ("FP381", 2),
        ("FP2_381", 2),
    ];

    /// D-ROUTE2-KINDS (e): an F group's enforced factor and column word caps (each).
    const T2_WORD_CAP: usize = 10_240;

    /// D7's "tight" F column cap (DERIVED from the census `route2_f_columns_by_position` on the 51
    /// v0.3.1 statements, 213 F groups): per (F count, position) the maximum + 25 % where the cell
    /// holds 5 samples or more (3 and 4 F groups), else the position's maximum over every F count
    /// + 25 %. Now the staircase entry's data ([`crate::lfm::route2_open::tight_f_column_cap`]).
    fn t2_tight_f_cap(n_f: usize, pos: usize) -> usize {
        crate::lfm::route2_open::tight_f_column_cap(n_f, pos)
    }

    /// D-ROUTE2-KINDS (e): the scalar context cells a bank slot gathers from its F group besides
    /// the row point: λ power, γ power, two bus challenges a stream (4), chunk leaf (2), group and
    /// member ordinals, native height, factor range (2), column range (2), stack destination (2).
    const T2_CTX_SCALARS: usize = 16;

    /// T2 slice 1a: the reserved slot list of a variable class under a profile: `observed` = per
    /// kind the most one group of the class held and its tallest height, over `kenv`; `list` = the
    /// class list's multiplicities (`class_list`), heights from `kenv`, else the tail nominal, else
    /// 16. (kind, multiplicity, height).
    fn t2_reserved(
        class: char,
        rank: usize,
        profile: &str,
        kenv: &BTreeMap<(char, String), (usize, usize)>,
        kenv_rank: &BTreeMap<(char, usize, String), (usize, usize)>,
    ) -> Vec<(String, usize, usize)> {
        let observed = || -> Vec<(String, usize, usize)> {
            kenv.iter()
                .filter(|(k, _)| k.0 == class)
                .map(|(k, &(m, h))| (k.1.clone(), m, h))
                .collect()
        };
        match profile {
            "observed" | "two-heavy" => observed(),
            // Two profiles: the normal one without the precompile tail (a statement holding one
            // of those kinds selects the other profile, `two-heavy` = `observed`).
            "two" => observed()
                .into_iter()
                .filter(|r| !T2_HEAVY.contains(&r.0.as_str()))
                .collect(),
            "rank" => kenv_rank
                .iter()
                .filter(|(k, _)| k.0 == class && k.1 == rank)
                .map(|(k, &(m, h))| (k.2.clone(), m, h))
                .collect(),
            // The bank: F keeps its light kinds at their list multiplicities (the ten bank kinds
            // move to the block-wide bank); every other class its list.
            "bank" => t2_reserved(class, rank, "list", kenv, kenv_rank)
                .into_iter()
                .filter(|r| class != 'F' || !T2_BANK.iter().any(|b| b.0 == r.0))
                .collect(),
            "list" => class_list(class)
                .into_iter()
                .map(|(k, m)| {
                    let h = kenv
                        .get(&(class, k.to_owned()))
                        .map(|x| x.1)
                        .or_else(|| TAIL_SLOTS.iter().find(|s| s.0 == k).map(|s| s.2))
                        .unwrap_or(16);
                    (k.to_owned(), m, h)
                })
                .collect(),
            other => panic!("T2_UNION={other}"),
        }
    }

    /// Route-2 T2 slice 1 (D-ROUTE2-T2-astra, "Price before protocol or replay changes"). The
    /// training envelope is the three named run-5 statements (`CENSUS_ELF` = ethrex-gp2.elf,
    /// `CENSUS_FILES`): their production frames, `counted_bins`, union per (class, stream, bin
    /// ordinal, step) site. The same-tuple pair (`T2_INV_ELF`, `T2_INV_FILES`, slot-packed by
    /// piece 1's packer) is checked against it. Each named block is then priced: today's program
    /// (T1) vs the tuple program at every position of its tuple, the difference added to the
    /// production L1 rows, laid out under the production (S2) cuts with its real parent.
    /// Measurement only; prints `R2T2` lines.
    #[cfg(not(feature = "blake2b-320"))]
    #[test]
    #[ignore = "route-2 T2 slice 1: needs CENSUS_ELF + CENSUS_FILES (run 5) and T2_INV_ELF + T2_INV_FILES"]
    #[allow(clippy::too_many_lines)]
    fn route2_t2_slice1_pricing() {
        use crate::lfm::compiler::NUM_CHIPS;
        use crate::lfm::levels_file::BlockLevelsFile;
        use crate::lfm::wlfm::ProgramRows;
        let names = [
            "CONST", "BALU", "XALU", "SELECT", "BITDEC", "LANES", "HINT", "PUBLIC", "B3L", "MUX",
            "CAP", "CAP_READ",
        ];
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let width = crate::lfm::compiler::emit_rows(&[], 0, 0)
            .into_array()
            .map(|b| b.width);
        struct Named {
            name: String,
            plan: WhirBlockPlan,
            positions: Vec<char>,
            bins: Vec<crate::lfm::route2_counts::CountedBin>,
            totals: [usize; NUM_CHIPS],
            parts: Vec<[usize; NUM_CHIPS]>,
            frame: Frame,
            groups: Vec<(char, Vec<usize>)>,
            /// `T2_CAPMUX`: today's leaf counted with indexed cap reads (`CapMux::Indexed`).
            totals_ix: Option<[usize; NUM_CHIPS]>,
        }
        let mut named = Vec::new();
        // Slice 1a: per (class, kind) the most one group held and the tallest height (named and
        // the pair); K positions under 'K'.
        let mut kenv: BTreeMap<(char, String), (usize, usize)> = BTreeMap::new();
        // The same per position rank within its class (the tuple fixes the ranks).
        let mut kenv_rank: BTreeMap<(char, usize, String), (usize, usize)> = BTreeMap::new();
        // D-ROUTE2-KINDS slice 1: each kind's smallest observed height (named, the pair and the
        // historical `T2_HIST_FILES`), where a bank slot's opening prefix is charged.
        let mut kmin: BTreeMap<String, usize> = BTreeMap::new();
        let mut note_min = |frame: &Frame, members: &mut dyn Iterator<Item = usize>| {
            let refs = frame.airs.air_refs();
            for air in members {
                let e = kmin.entry(kind_of(refs[air].name())).or_insert(usize::MAX);
                *e = (*e).min(frame.shapes[air].1);
            }
        };
        let mut note_kinds = |frame: &Frame, groups: &[(char, Vec<usize>)]| {
            let refs = frame.airs.air_refs();
            let mut ranks: BTreeMap<char, usize> = BTreeMap::new();
            for (c, members) in groups {
                let rank = *ranks.entry(*c).and_modify(|r| *r += 1).or_insert(0);
                let mut mult: BTreeMap<String, (usize, usize)> = BTreeMap::new();
                for &air in members {
                    let e = mult.entry(kind_of(refs[air].name())).or_default();
                    e.0 += 1;
                    e.1 = e.1.max(frame.shapes[air].1);
                }
                for (k, (m, h)) in mult {
                    let e = kenv.entry((*c, k.clone())).or_default();
                    e.0 = e.0.max(m);
                    e.1 = e.1.max(h);
                    let e = kenv_rank.entry((*c, rank, k)).or_default();
                    e.0 = e.0.max(m);
                    e.1 = e.1.max(h);
                }
            }
        };
        let mut env: BTreeMap<T2Key, T2Site> = BTreeMap::new();
        let mut trees: BTreeMap<(char, bool, usize), Vec<usize>> = BTreeMap::new();
        for path in std::env::var("CENSUS_FILES")
            .expect("CENSUS_FILES")
            .split(':')
        {
            let bytes = std::fs::read(path).expect("proof");
            let mut st = BlockLevelsFile::from_published(&bytes, None)
                .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
                .expect("decode")
                .1
                .statement;
            let frame0 =
                crate::block_whir::block_frame(st.view(), &elf, &opts, &format).expect("frame");
            let canon = super::canonical_order(&super::frame_labels(&frame0));
            st.groups =
                super::stated_groups(&st.groups, &canon, frame0.local_base.unwrap_or(usize::MAX));
            let frame =
                crate::block_whir::block_frame(st.view(), &elf, &opts, &format).expect("frame");
            let bins = crate::lfm::route2_counts::counted_bins(&frame, &format).expect("counted");
            let classes = super::frame_classes(&frame);
            let mut at = 0usize;
            let groups: Vec<(char, Vec<usize>)> = frame
                .sizes
                .iter()
                .zip(&classes)
                .map(|(&size, c)| {
                    let m = frame.order[at..at + size].to_vec();
                    at += size;
                    (c.expect("class"), m)
                })
                .collect();
            // Reconcile: the test's planner loop is counted_bins' on the admitted frame.
            let mine = t2_bins_of(&frame, &groups);
            assert_eq!(mine.len(), bins.len(), "bin count");
            for (a, b) in mine.iter().zip(&bins) {
                assert_eq!(
                    (
                        a.group,
                        a.class,
                        a.local,
                        a.bin,
                        &a.input_vars,
                        a.steps.len()
                    ),
                    (
                        b.group,
                        b.class,
                        b.local,
                        b.bin,
                        &b.input_vars,
                        b.steps.len()
                    )
                );
            }
            let plan =
                WhirBlockPlan::derive(&elf, &opts, &format, st.view(), None).expect("derive");
            let counts = plan.count_closed_block_parts(4).expect("count");
            let pieces =
                crate::lfm::pieces::plan_pieces(&counts, plan.closed_block_builder().b3_lean())
                    .expect("pieces");
            // `T2_CAPMUX`: the same plan counted with every cap check an indexed read (the
            // test-only override; one worker, so the override's thread counts every group).
            let totals_ix = std::env::var("T2_CAPMUX").is_ok().then(|| {
                use crate::lfm::merkle_cap::{CAP_MUX_OVERRIDE, CapMux};
                CAP_MUX_OVERRIDE.with(|c| c.set(Some(CapMux::Indexed)));
                let ci = plan.count_closed_block_parts(1);
                CAP_MUX_OVERRIDE.with(|c| c.set(None));
                let ci = ci.expect("count indexed");
                crate::lfm::pieces::plan_pieces(&ci, plan.closed_block_builder().b3_lean())
                    .expect("pieces indexed")
                    .totals
            });
            let rounds: usize = bins.iter().flat_map(|b| &b.steps).map(|s| s.parent).sum();
            let (nl, ng) = (
                bins.iter().filter(|b| b.local).count(),
                bins.iter().filter(|b| !b.local).count(),
            );
            println!(
                "R2T2 RECONCILE {} classes {} bins local+global {nl}+{ng} ladder rounds {rounds} | production real rows {:?}",
                block_of(path),
                classes.iter().map(|c| c.unwrap_or('-')).collect::<String>(),
                names.iter().zip(&pieces.totals).collect::<Vec<_>>()
            );
            t2_envelope(&bins, &mut env, &mut trees);
            note_kinds(&frame, &groups);
            note_min(&frame, &mut groups.iter().flat_map(|g| g.1.iter().copied()));
            named.push(Named {
                name: block_of(path),
                plan,
                positions: groups.iter().map(|g| g.0).collect(),
                bins,
                totals: pieces.totals,
                parts: pieces.rows.clone(),
                frame,
                groups,
                totals_ix,
            });
        }
        // The frozen candidate bounds: per (class, stream, bin) the trees and their heights, per
        // site the live count, H̄, degrees and parities.
        for (&(c, local, bin), h) in &trees {
            let sites: Vec<String> = env
                .range((c, local, bin, 0)..=(c, local, bin, usize::MAX))
                .map(|(k, s)| {
                    format!(
                        "{}:{}x H{} d{:?} par{:?} T{}{}",
                        k.3,
                        s.seen,
                        s.hmax,
                        s.degrees,
                        s.parities,
                        s.tmax,
                        if s.single { " 1L" } else { "" }
                    )
                })
                .collect();
            println!(
                "R2T2 BOUND {c} {} bin {bin}: trees {} heights {h:?} steps {} | {}",
                if local { "local" } else { "global" },
                h.len(),
                sites.len(),
                sites.join(", ")
            );
        }
        // The same-tuple pair against the frozen bounds.
        let mut wide_env = env.clone();
        let mut wide_trees = trees.clone();
        if let (Ok(ielf), Ok(ifiles)) = (std::env::var("T2_INV_ELF"), std::env::var("T2_INV_FILES"))
        {
            let ielf_bytes = std::fs::read(&ielf).expect("inventory elf");
            for path in ifiles.split(':') {
                let bytes = std::fs::read(path).expect("proof");
                let st = BlockLevelsFile::from_published(&bytes, None)
                    .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
                    .expect("decode")
                    .1
                    .statement;
                let frame = crate::block_whir::block_frame(st.view(), &ielf_bytes, &opts, &format)
                    .expect("frame");
                let refs = frame.airs.air_refs();
                // The census's tables (`read_files`): every stated group's members in order.
                let census: Vec<Tab> = frame
                    .order
                    .iter()
                    .take(frame.sizes.iter().sum())
                    .map(|&air| Tab {
                        air,
                        kind: kind_of(refs[air].name()),
                        width: frame.shapes[air].0,
                        vars: frame.shapes[air].1,
                    })
                    .collect();
                let sp = slot_pack(&census).expect("fits");
                let class_of_group = |g: &[Tab]| -> char {
                    let tl: Vec<(String, usize)> =
                        g.iter().map(|t| (t.kind.clone(), t.vars)).collect();
                    let polys = layout(
                        &g.iter().map(|t| (t.width, t.vars)).collect::<Vec<_>>(),
                        None,
                    )
                    .1;
                    class_of(&tl, polys).unwrap_or('-')
                };
                // A full group is K or C by its kind (the corpus predates today's frame classes;
                // the tuple counts 5 K and 4 CPU full groups); tail and page groups by `class_of`.
                let groups: Vec<(char, Vec<usize>)> = sp
                    .full_groups
                    .iter()
                    .map(|g| {
                        let c = if g.iter().any(|t| t.kind == "KECCAK_RND") {
                            'K'
                        } else {
                            'C'
                        };
                        (c, g.iter().map(|t| t.air).collect())
                    })
                    .chain(
                        sp.tail
                            .iter()
                            .chain(std::iter::once(&sp.page))
                            .map(|g| (class_of_group(g), g.iter().map(|t| t.air).collect())),
                    )
                    .collect();
                let bins = t2_bins_of(&frame, &groups);
                note_kinds(&frame, &groups);
                note_min(&frame, &mut groups.iter().flat_map(|g| g.1.iter().copied()));
                let mut miss = Vec::new();
                for b in &bins {
                    let tk = (b.class, b.local, b.bin);
                    match trees.get(&tk) {
                        None => miss.push(format!("{tk:?}: no such bin")),
                        Some(h) => {
                            if b.input_vars.len() > h.len() {
                                miss.push(format!(
                                    "{tk:?}: {} trees > {}",
                                    b.input_vars.len(),
                                    h.len()
                                ));
                            }
                            if b.input_vars.iter().zip(h).any(|(x, y)| x > y) {
                                miss.push(format!("{tk:?}: heights {:?} over {h:?}", b.input_vars));
                            }
                        }
                    }
                    for (k, s) in b.steps.iter().enumerate() {
                        match env.get(&(b.class, b.local, b.bin, k)) {
                            None => miss.push(format!("{tk:?} step {k}: not enveloped")),
                            Some(e) => {
                                if s.halves() > e.hmax
                                    || !e.degrees.contains(&s.degree)
                                    || !e.parities.contains(&(s.halves() % 2))
                                {
                                    miss.push(format!(
                                        "{tk:?} step {k}: H{} d{} outside H{} d{:?} par{:?}",
                                        s.halves(),
                                        s.degree,
                                        e.hmax,
                                        e.degrees,
                                        e.parities
                                    ));
                                }
                            }
                        }
                    }
                }
                println!(
                    "R2T2 INVENTORY {} tuple {:?} classes {} bins {} | outside the frozen bounds: {}",
                    block_of(path),
                    sp.tuple,
                    groups.iter().map(|g| g.0).collect::<String>(),
                    bins.len(),
                    miss.len()
                );
                for m in miss.iter().take(40) {
                    println!("R2T2 INVENTORY {}   {m}", block_of(path));
                }
                t2_envelope(&bins, &mut wide_env, &mut wide_trees);
            }
        }
        // The historical statements (`T2_HIST_FILES`, read with `T2_INV_ELF`): heights only.
        if let (Ok(ielf), Ok(hfiles)) =
            (std::env::var("T2_INV_ELF"), std::env::var("T2_HIST_FILES"))
        {
            let ielf_bytes = std::fs::read(&ielf).expect("inventory elf");
            let mut n = 0usize;
            for path in hfiles.split(':') {
                let bytes = std::fs::read(path).expect("proof");
                let st = BlockLevelsFile::from_published(&bytes, None)
                    .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
                    .expect("decode")
                    .1
                    .statement;
                let frame = crate::block_whir::block_frame(st.view(), &ielf_bytes, &opts, &format)
                    .expect("frame");
                let stated = frame.sizes.iter().sum();
                note_min(&frame, &mut frame.order.iter().take(stated).copied());
                n += 1;
            }
            println!("R2T2 HIST {n} statements read for the smallest heights");
        }
        println!(
            "R2T2 KMIN bank kinds' smallest observed heights {:?}",
            T2_BANK
                .iter()
                .map(|k| (k.0, kmin.get(k.0).copied()))
                .collect::<Vec<_>>()
        );
        // Slice 1a drivers: each W/F/P/K kind's one slot at its tallest height, split into the
        // constraint body (phases C and Rd, absorbs) and the opening (columns), today's form vs a
        // reserved slot's.
        if std::env::var("T2_UNION").is_ok() {
            for ((c, kind), &(m, h)) in &kenv {
                if !matches!(c, 'W' | 'F' | 'P' | 'K') {
                    continue;
                }
                let Some((fi, air)) = named.iter().enumerate().find_map(|(fi, nb)| {
                    let r = nb.frame.airs.air_refs();
                    (0..r.len())
                        .find(|&a| kind_of(r[a].name()) == *kind)
                        .map(|a| (fi, a))
                }) else {
                    continue;
                };
                let frame = &named[fi].frame;
                let refs = frame.airs.air_refs();
                let mut shapes = frame.shapes.clone();
                shapes[air].1 = h;
                let sh =
                    crate::lfm::whir_block::Shapes::build(&refs, &shapes, &[air]).expect("shape");
                let ts = sh.table_shapes();
                let arg = stark::multilinear_table::ArgueShape::of(&sh.layouts[0].statement());
                let (ops, factors, comp) =
                    crate::lfm::whir_batch::priced_table_rest(&ts[0], arg.shifted, h);
                let today = t2_table_cost(frame, air, h, h, false)
                    .0
                    .iter()
                    .sum::<usize>();
                let res = t2_table_cost(frame, air, h, h, true)
                    .0
                    .iter()
                    .sum::<usize>();
                println!(
                    "R2T2 KIND {c} {kind} x{m} @{h}: columns {} body ops {ops} factors {factors} reduce comps {comp} shifted {} | slot rows today {today} reserved {res}",
                    ts[0].num_columns, arg.shifted
                );
            }
        }
        // Prices.
        let mut bin_memo: BTreeMap<(usize, usize), ([usize; NUM_CHIPS], usize)> = BTreeMap::new();
        // `T2_CARRY` = default | tight (D-ROUTE2-OPENINGS 8c, D7): every F / W / P group's carried
        // absorb at its column cap, emitted (`carried_absorb_rows_by_chip`), REPLACES the modelled
        // bounded segment (and the F bank's word staging) and the native absorb of the group's
        // `2·C` values (emitted at its true `C`). `default` = the single F cap 10,240; `tight` = the
        // D7 caps by (F count, position). W 340 and P 595 in both.
        let carry_mode = std::env::var("T2_CARRY").ok();
        let mut carry_memo: BTreeMap<(usize, Option<usize>), [usize; NUM_CHIPS]> = BTreeMap::new();
        let mut desc_memo: BTreeMap<String, Result<[usize; NUM_CHIPS], String>> = BTreeMap::new();
        // Cost levers (D-ROUTE2-COST-fable/-astra): `T2_FIXED` = the classes the tuple program
        // emits on today's straight ladder (their heights are the entry's constants), so the
        // candidate keeps the control's rows there; `T2_T1=emitted` = subtract today's ladder as
        // emitted (`straight_bin_rows`), not as the site model (lever M); `T2_FRECT` = price the
        // routed F and W streams at the rectangular caps the program emits (`route_caps`), not at
        // the per-bin envelope.
        let fixed: Vec<char> = std::env::var("T2_FIXED")
            .map(|v| v.chars().collect())
            .unwrap_or_default();
        let t1_emitted = std::env::var("T2_T1").as_deref() == Ok("emitted");
        // `T2_FRECT=stair`: F at D4's per-bin staircase (`route_caps_stair`), the same builder at
        // another entry parameter; any other value: the rectangle.
        let f_caps: Option<fn(char) -> Option<crate::lfm::route2_routing::RouteCaps>> =
            match std::env::var("T2_FRECT").as_deref() {
                Ok("stair") => Some(crate::lfm::route2_routing::route_caps_stair),
                Ok(_) => Some(crate::lfm::route2_routing::route_caps),
                Err(_) => None,
            };
        let desc_caps = f_caps.unwrap_or(crate::lfm::route2_routing::route_caps);
        let mut straight_memo: BTreeMap<(Vec<usize>, Option<usize>), ([usize; NUM_CHIPS], usize)> =
            BTreeMap::new();
        for (tag, e, t) in [
            ("named-3", &env, &trees),
            ("named-3+pair", &wide_env, &wide_trees),
        ] {
            for b in &named {
                let (s3_fc, gate, s1, f_l1, f_l2, l2_s, l2_meas) = match b.name.as_str() {
                    "25475471" => (
                        0.007,
                        0.20,
                        0.0576,
                        14_878_784usize,
                        2_402_624usize,
                        0.321,
                        2.101_568,
                    ),
                    "25481021" => (0.039, 0.30, 0.0562, 29_224_000, 4_151_744, 0.555, 4.146_496),
                    _ => (
                        -0.029, 0.20, 0.0619, 20_479_552, 3_611_456, 0.458, 3.611_968,
                    ),
                };
                let s2 = l2_s / l2_meas;
                let mut d_t1 = BTreeMap::new();
                let mut d_t2 = BTreeMap::new();
                // A fixed class's groups (`T2_FIXED`); for K, every K group but the last (typed K:
                // the last K's sender count is data).
                let last_k = last_k_by(b.positions.iter().map(|&c| Some(c)));
                let is_fixed =
                    |g: usize, c: char| fixed.contains(&c) && (c != 'K' || Some(g) != last_k);
                let var_bins: Vec<crate::lfm::route2_counts::CountedBin> = b
                    .bins
                    .iter()
                    .filter(|x| !is_fixed(x.group, x.class))
                    .cloned()
                    .collect();
                let mut t1 = if t1_emitted {
                    let mut r = [0usize; NUM_CHIPS];
                    for x in &var_bins {
                        let cap = crate::lfm::route2_counts::class_step_cap(x.class);
                        let (rows, _) = *straight_memo
                            .entry((x.input_vars.clone(), cap))
                            .or_insert_with(|| {
                                crate::lfm::route2_bin::straight_bin_rows(&x.input_vars, cap)
                            });
                        for i in 0..NUM_CHIPS {
                            r[i] += rows[i];
                        }
                    }
                    r
                } else {
                    t2_price(&var_bins, &b.positions, e, t, false, &mut d_t1)
                };
                let mut t2 = t2_price(&b.bins, &b.positions, e, t, true, &mut d_t2);
                // B7 price (`T2_BIN`): the tuple program's ladder sites as B3's `emit_tuple_bin`
                // emits them, at every position's enveloped bins (trees, slots), instead of the
                // site model; its reserved wires (unary cells, rounds, half tuples) as HINT rows
                // against today's compact wires (a step's `parent · degree` round values and four
                // a half).
                if std::env::var("T2_BIN").is_ok() {
                    use crate::lfm::compiler::chip;
                    let mut emitted = [0usize; NUM_CHIPS];
                    let mut wires = 0usize;
                    for (g, &class) in b.positions.iter().enumerate() {
                        if is_fixed(g, class) {
                            continue;
                        }
                        let rect = f_caps.and_then(|f| f(class));
                        if let Some(caps) = rect {
                            for beta in 0..caps.bins {
                                let trees = caps.trees_at(beta);
                                let (r, h) =
                                    *bin_memo.entry((trees, caps.slots)).or_insert_with(|| {
                                        crate::lfm::route2_bin::tuple_bin_rows(trees, caps.slots)
                                    });
                                for i in 0..NUM_CHIPS {
                                    emitted[i] += r[i];
                                }
                                wires += h;
                            }
                        }
                        for (&(c, local, bin), heights) in
                            t.range((class, false, 0)..=(class, true, usize::MAX))
                        {
                            if rect.is_some() && !local {
                                continue;
                            }
                            let cap = e
                                .range((c, local, bin, 0)..=(c, local, bin, usize::MAX))
                                .count();
                            let (r, h) =
                                *bin_memo.entry((heights.len(), cap)).or_insert_with(|| {
                                    crate::lfm::route2_bin::tuple_bin_rows(heights.len(), cap)
                                });
                            for i in 0..NUM_CHIPS {
                                emitted[i] += r[i];
                            }
                            wires += h;
                        }
                    }
                    let compact: usize = var_bins
                        .iter()
                        .flat_map(|x| &x.steps)
                        .map(|s| s.parent * s.degree + 4 * s.halves())
                        .sum();
                    println!(
                        "R2T2 BIN {tag} {}: emitted {:?} = {:.3} M + wires {wires} | site model {:?} = {:.3} M | today's compact wires {compact}",
                        b.name,
                        names
                            .iter()
                            .zip(&emitted)
                            .filter(|x| *x.1 > 0)
                            .collect::<Vec<_>>(),
                        emitted.iter().sum::<usize>() as f64 / 1e6,
                        names
                            .iter()
                            .zip(&t2)
                            .filter(|x| *x.1 > 0)
                            .collect::<Vec<_>>(),
                        t2.iter().sum::<usize>() as f64 / 1e6,
                    );
                    emitted[chip::HINT] += wires;
                    t1[chip::HINT] += compact;
                    t2 = emitted;
                }
                let mut cand = b.totals;
                for i in 0..NUM_CHIPS {
                    cand[i] = (cand[i] + t2[i]).saturating_sub(t1[i]);
                }
                // Scenario "+rest": also every variable position's (W, F, P, partial K) rows outside
                // its ladder sites at its class's per-family maximum over the three named blocks (a
                // partial K at a full K's), the 8b′ capacity proxy without its blanket surcharge.
                // Slice 1a: the variable positions' (W, F, P, partial K) tables outside their
                // ladders as the tuple program's reserved slot list (`T2_UNION` = observed | list):
                // every reserved slot's constraint body, opening and routing, gating and record;
                // the group's bounded factor/column segment (+2 final arms), its records' hash, and
                // its constraint sumcheck at the list's tallest height and degree; minus today's
                // tables.
                if let Ok(profile) = std::env::var("T2_UNION") {
                    use crate::lfm::compiler::chip;
                    use crate::lfm::whir_poly::sumcheck_round_rows;
                    let mut moved = [0i64; NUM_CHIPS];
                    let mut by_item: BTreeMap<String, i64> = BTreeMap::new();
                    let refs = b.frame.airs.air_refs();
                    let mut ranks: BTreeMap<char, usize> = BTreeMap::new();
                    // The bank (D-ROUTE2-KINDS (e)): the final K is reserved at five even when
                    // full; an F group's heavy kinds move to the block-wide bank.
                    let bank = profile == "bank";
                    let k_last = b
                        .groups
                        .iter()
                        .filter(|g| g.0 == 'K')
                        .count()
                        .saturating_sub(1);
                    // The most expensive AIR of a kind in any named frame (a block's frame lists
                    // only the precompiles its statement states): rows, bytes, degree.
                    let best_of = |kind: &str, h: usize, h_open: usize, nmax: usize| {
                        named
                            .iter()
                            .flat_map(|nb| {
                                let r = nb.frame.airs.air_refs();
                                (0..r.len())
                                    .filter(|&a| kind_of(r[a].name()) == kind)
                                    .map(|a| {
                                        t2_table_cost_open(&nb.frame, a, h, h_open, nmax, true)
                                    })
                                    .collect::<Vec<_>>()
                            })
                            .max_by_key(|x| x.0.iter().sum::<usize>())
                    };
                    let f_list = t2_reserved('F', 0, "list", &kenv, &kenv_rank);
                    let f_nmax = f_list.iter().map(|r| r.2).max().unwrap_or(0);
                    let mut f_groups = 0usize;
                    for (c, members) in &b.groups {
                        let rank = *ranks.entry(*c).and_modify(|r| *r += 1).or_insert(0);
                        let carried_here = carry_mode.is_some() && matches!(c, 'F' | 'W' | 'P');
                        let partial_k = *c == 'K'
                            && (members
                                .iter()
                                .filter(|&&a| kind_of(refs[a].name()) == "KECCAK_RND")
                                .count()
                                < 5
                                || (bank && rank == k_last));
                        if !(matches!(c, 'W' | 'F' | 'P') || partial_k) {
                            continue;
                        }
                        let heavy = b
                            .groups
                            .iter()
                            .flat_map(|g| &g.1)
                            .any(|&a| T2_HEAVY.contains(&kind_of(refs[a].name()).as_str()));
                        let prof = if profile == "two" && heavy {
                            "two-heavy"
                        } else {
                            profile.as_str()
                        };
                        let reserved = t2_reserved(*c, rank, prof, &kenv, &kenv_rank);
                        let bank_f = bank && *c == 'F';
                        let nmax_u = if bank_f {
                            f_nmax
                        } else {
                            reserved.iter().map(|r| r.2).max().unwrap_or(0)
                        };
                        let nmax_t = members
                            .iter()
                            .map(|&a| b.frame.shapes[a].1)
                            .max()
                            .unwrap_or(0);
                        let mut add = |item: String, r: &[usize; NUM_CHIPS], sign: i64| {
                            for i in 0..NUM_CHIPS {
                                moved[i] += sign * r[i] as i64;
                            }
                            *by_item.entry(item).or_default() +=
                                sign * r.iter().sum::<usize>() as i64;
                        };
                        let (mut bytes_u, mut bytes_t, mut deg_u, mut deg_t, mut slots) =
                            (0usize, 0usize, 0usize, 0usize, 0usize);
                        for (kind, mult, h) in &reserved {
                            let Some(best) = best_of(kind, *h, *h, nmax_u) else {
                                println!("R2T2 UNION {} {c}: no AIR of kind {kind}", b.name);
                                continue;
                            };
                            let mut r = best.0;
                            for x in &mut r {
                                *x *= mult;
                            }
                            add(format!("{c} {kind}"), &r, 1);
                            bytes_u += mult * best.1;
                            deg_u = deg_u.max(best.2);
                            slots += mult;
                        }
                        for &a in members {
                            let (r, by, d) =
                                t2_table_cost(&b.frame, a, b.frame.shapes[a].1, nmax_t, false);
                            add(format!("{c} {}", kind_of(refs[a].name())), &r, -1);
                            bytes_t += by;
                            deg_t = deg_t.max(d);
                        }
                        if bank_f {
                            // The group keeps the list's sumcheck degree and record hashing; its
                            // serial segment is the two enforced word caps, each word staged for
                            // the bank (one LANES unpack, one CAP node, one CAP_READ, one index
                            // BALU); its context table (row point + scalars, CAP nodes); one
                            // inverse read a heavy list slot in group order (CAP_READ, BALU, MUX).
                            f_groups += 1;
                            let mut list_bytes = 0usize;
                            let mut heavy = 0usize;
                            for (kind, mult, h) in &f_list {
                                if !T2_BANK.iter().any(|x| x.0 == kind) {
                                    continue;
                                }
                                let best = best_of(kind, *h, *h, nmax_u).expect("a bank kind");
                                deg_u = deg_u.max(best.2);
                                heavy += mult;
                            }
                            for (kind, mult, h) in &f_list {
                                if let Some(best) = best_of(kind, *h, *h, nmax_u) {
                                    list_bytes += mult * best.1;
                                }
                            }
                            slots = f_list.iter().map(|r| r.1).sum();
                            bytes_u = 24 * 2 * T2_WORD_CAP;
                            // Under `T2_CARRY` the words' staging is the carried absorb's stream
                            // table (priced below as emitted).
                            let w = if carried_here { 0 } else { 2 * T2_WORD_CAP };
                            let mut serial = [0usize; NUM_CHIPS];
                            serial[chip::LANES] = w;
                            serial[chip::CAP] = w + nmax_u + T2_CTX_SCALARS;
                            serial[chip::CAP_READ] = w + heavy;
                            serial[chip::BALU] = w + heavy;
                            serial[chip::MUX] = heavy;
                            if std::env::var("T2_K5").is_ok() {
                                // Slice 5's results: ten cells a slot, read at every heavy list
                                // slot (nine beyond the one read above), eight adds into the
                                // polynomial weights and claims.
                                serial[chip::CAP_READ] += 9 * heavy;
                                serial[chip::BALU] += 9 * heavy;
                                serial[chip::XALU] += 8 * heavy;
                            }
                            add("F serial staging/context/inverse".to_owned(), &serial, 1);
                            if f_groups == 1 {
                                println!(
                                    "R2T2 BANK {} F group words: list {} (factors + columns), caps {w}; heavy list slots a group {heavy}",
                                    b.name,
                                    list_bytes / 24
                                );
                            }
                        }
                        // The bounded factor/column segment, the records' hash, the sumcheck.
                        let mut extra = [0usize; NUM_CHIPS];
                        let (seg_u, seg_t) = if carried_here {
                            (0, 0)
                        } else {
                            ((32 + bytes_u).div_ceil(64) + 2, (32 + bytes_t).div_ceil(64))
                        };
                        let rec = (16 * slots).div_ceil(64);
                        let round = |d: usize| (32 + 24 * (d + 2)).div_ceil(64) + 1;
                        let comp_u = seg_u + rec + nmax_u * round(deg_u + 1);
                        let comp_t = seg_t + nmax_t * round(deg_t + 1);
                        extra[chip::B3L] = comp_u;
                        extra[chip::LANES] = 4 * comp_u + nmax_u * (deg_u + 3);
                        extra[chip::XALU] = nmax_u * sumcheck_round_rows(deg_u + 1);
                        extra[chip::MUX] = 2 * (seg_u - seg_t.min(seg_u));
                        add(format!("{c} segment/records/sumcheck"), &extra, 1);
                        let mut today = [0usize; NUM_CHIPS];
                        today[chip::B3L] = comp_t;
                        today[chip::LANES] = 4 * comp_t + nmax_t * (deg_t + 3);
                        today[chip::XALU] = nmax_t * sumcheck_round_rows(deg_t + 1);
                        add(format!("{c} segment/records/sumcheck"), &today, -1);
                        if carried_here {
                            let n_f = b.groups.iter().filter(|g| g.0 == 'F').count();
                            let live: usize = members.iter().map(|&a| b.frame.shapes[a].0).sum();
                            let cap = match (*c, carry_mode.as_deref()) {
                                ('F', Some("tight")) => t2_tight_f_cap(n_f, rank),
                                _ => crate::lfm::route2_open::column_cap(*c).expect("a cap"),
                            };
                            let carried = *carry_memo.entry((cap, None)).or_insert_with(|| {
                                crate::lfm::route2_open::carried_absorb_rows_by_chip(cap, None)
                            });
                            let native =
                                *carry_memo.entry((cap, Some(live))).or_insert_with(|| {
                                    crate::lfm::route2_open::carried_absorb_rows_by_chip(
                                        cap,
                                        Some(live),
                                    )
                                });
                            add(format!("{c} carried absorb"), &carried, 1);
                            add(format!("{c} native absorb"), &native, -1);
                            if tag == "named-3+pair" {
                                println!(
                                    "R2CARRY {} {c}{rank} of F{n_f}: C {live} cap {cap}{} | carried {} native {} real rows (+{} physical: B3L x8)",
                                    b.name,
                                    if live > cap { " OVER THE CAP" } else { "" },
                                    carried.iter().sum::<usize>(),
                                    native.iter().sum::<usize>(),
                                    (carried.iter().sum::<usize>() + 7 * carried[chip::B3L]) as i64
                                        - (native.iter().sum::<usize>() + 7 * native[chip::B3L])
                                            as i64
                                );
                            }
                        }
                    }
                    // The bank itself, once a block: each typed slot's body at its reference
                    // height, its opening prefix at its kind's smallest observed height, its
                    // context gathers (row point + scalars: CAP_READ and index BALU each) and two
                    // typed results (CAP).
                    if bank && f_groups > 0 {
                        for &(kind, n) in &T2_BANK {
                            let h = f_list
                                .iter()
                                .find(|r| r.0 == kind)
                                .map(|r| r.2)
                                .expect("a bank kind in the F list");
                            let h_open = kmin.get(kind).copied().unwrap_or(h).min(h);
                            // The bank's bound: each family's maximum over the kind's variants
                            // (not the variant with the largest sum).
                            let r = named
                                .iter()
                                .flat_map(|nb| {
                                    let r = nb.frame.airs.air_refs();
                                    (0..r.len())
                                        .filter(|&a| kind_of(r[a].name()) == kind)
                                        .map(|a| {
                                            t2_table_cost_open(
                                                &nb.frame, a, h, h_open, f_nmax, true,
                                            )
                                        })
                                        .collect::<Vec<_>>()
                                })
                                .fold([0usize; NUM_CHIPS], |m, x| {
                                    core::array::from_fn(|i| m[i].max(x.0[i]))
                                });
                            assert!(r.iter().sum::<usize>() > 0, "a bank kind");
                            let mut r = r;
                            // Context gathers (row point + scalars) and two typed results.
                            r[chip::CAP_READ] += h + T2_CTX_SCALARS;
                            r[chip::BALU] += h + T2_CTX_SCALARS;
                            r[chip::CAP] += 2;
                            // D-ROUTE2-KINDS slice 5 (`T2_K5`): the ECREC_W slot as emitted and
                            // executed (descriptor cells, range checks, context and factor reads,
                            // the counted term over heights 5..=11, the opening at 2^27 in three
                            // pieces), keeping the model's factor/column absorbs (LANES, B3L), plus
                            // its ten result cells (CAP) and their nine further reads at each heavy
                            // list slot beyond the model's one (CAP_READ, BALU) and the eight
                            // per-polynomial adds there (XALU).
                            if std::env::var("T2_K5").is_ok() && kind == "ECREC_W" {
                                let m = crate::lfm::route2_kinds_tests::ecrec_w_slot_rows();
                                let mut x = m;
                                x[chip::LANES] = r[chip::LANES];
                                x[chip::B3L] = r[chip::B3L];
                                x[chip::CAP] += 10;
                                println!(
                                    "R2K5 PRICE {} ECREC_W a slot: model {r:?} = {} | measured {x:?} = {}",
                                    b.name,
                                    r.iter().sum::<usize>(),
                                    x.iter().sum::<usize>()
                                );
                                r = x;
                            }
                            for x in &mut r {
                                *x *= n;
                            }
                            for i in 0..NUM_CHIPS {
                                moved[i] += r[i] as i64;
                            }
                            by_item.insert(
                                format!("bank {kind} x{n} @{h} open@{h_open}"),
                                r.iter().sum::<usize>() as i64,
                            );
                        }
                    }
                    for i in 0..NUM_CHIPS {
                        cand[i] = (cand[i] as i64 + moved[i]).max(0) as usize;
                    }
                    let mut items: Vec<(String, i64)> = by_item.into_iter().collect();
                    items.sort_by_key(|x| -x.1);
                    let heavy = b
                        .groups
                        .iter()
                        .flat_map(|g| &g.1)
                        .any(|&a| T2_HEAVY.contains(&kind_of(refs[a].name()).as_str()));
                    println!(
                        "R2T2 UNION {tag} {profile} {} (precompile tail stated: {}): Δ by family {:?} | Δ total {:+.3} M",
                        b.name,
                        heavy,
                        names
                            .iter()
                            .zip(&moved)
                            .filter(|x| *x.1 != 0)
                            .collect::<Vec<_>>(),
                        moved.iter().sum::<i64>() as f64 / 1e6
                    );
                    println!(
                        "R2T2 UNION {tag} {profile} {}: top items {:?}",
                        b.name,
                        items.iter().take(12).collect::<Vec<_>>()
                    );
                }
                if std::env::var("T2_REST").is_ok() {
                    let rest_of = |nb: &Named, g: usize| -> [usize; NUM_CHIPS] {
                        let mine: Vec<_> =
                            nb.bins.iter().filter(|x| x.group == g).cloned().collect();
                        let lad = t2_price(&mine, &[], e, t, false, &mut BTreeMap::new());
                        core::array::from_fn(|i| nb.parts[g + 1][i].saturating_sub(lad[i]))
                    };
                    let key = |nb: &Named, g: usize| -> char {
                        let c = nb.positions[g];
                        if c == 'K' {
                            let full = nb
                                .bins
                                .iter()
                                .any(|x| x.group == g && !x.local && x.input_vars.len() == 5);
                            if full { 'K' } else { 'k' }
                        } else {
                            c
                        }
                    };
                    let mut cap: BTreeMap<char, [usize; NUM_CHIPS]> = BTreeMap::new();
                    for nb in &named {
                        for g in 0..nb.positions.len() {
                            let r = rest_of(nb, g);
                            let c = cap.entry(key(nb, g)).or_insert([0; NUM_CHIPS]);
                            for i in 0..NUM_CHIPS {
                                c[i] = c[i].max(r[i]);
                            }
                        }
                    }
                    let full_k = cap.get(&'K').copied().unwrap_or([0; NUM_CHIPS]);
                    if let Some(pk) = cap.get_mut(&'k') {
                        for i in 0..NUM_CHIPS {
                            pk[i] = pk[i].max(full_k[i]);
                        }
                    }
                    let mut moved = [0i64; NUM_CHIPS];
                    for g in 0..b.positions.len() {
                        let c = key(b, g);
                        if !matches!(c, 'W' | 'F' | 'P' | 'k') {
                            continue;
                        }
                        let r = rest_of(b, g);
                        for i in 0..NUM_CHIPS {
                            moved[i] += cap[&c][i] as i64 - r[i] as i64;
                            cand[i] = cand[i] + cap[&c][i] - r[i];
                        }
                    }
                    println!(
                        "R2T2 REST {tag} {}: variable positions' non-ladder rows to class max, Δ {:?}",
                        b.name,
                        names
                            .iter()
                            .zip(&moved)
                            .filter(|x| *x.1 != 0)
                            .collect::<Vec<_>>()
                    );
                }
                // D2 (i): authenticated indexed routing on CAP / CAP_READ for every global F and W
                // stream, at the rows `route2_sponge::tests::d2_routing_price` emits (CAP nodes,
                // CAP_READ, index BALU): `rect` = the rectangular caps (F 40 units / 154 positions,
                // W 20 / 24), `bins` = the census's per-bin-ordinal maxima (F 100, W 21 positions).
                if let Ok(route) = std::env::var("T2_ROUTE") {
                    use crate::lfm::compiler::chip;
                    let (f, w): ([usize; 3], [usize; 3]) = match route.as_str() {
                        "rect" => ([4_702, 1_508, 1_936], [762, 648, 756]),
                        "bins" => ([3_082, 1_400, 1_720], [672, 642, 744]),
                        other => panic!("T2_ROUTE={other}"),
                    };
                    let mut moved = [0usize; 3];
                    for &c in &b.positions {
                        let r = match c {
                            'F' => f,
                            'W' => w,
                            _ => continue,
                        };
                        cand[chip::CAP] += r[0];
                        cand[chip::CAP_READ] += r[1];
                        cand[chip::BALU] += r[2];
                        for i in 0..3 {
                            moved[i] += r[i];
                        }
                    }
                    println!(
                        "R2T2 ROUTE {tag} {route} {}: CAP +{} CAP_READ +{} BALU +{} (F groups {}, W groups {})",
                        b.name,
                        moved[0],
                        moved[1],
                        moved[2],
                        b.positions.iter().filter(|&&c| c == 'F').count(),
                        b.positions.iter().filter(|&&c| c == 'W').count()
                    );
                }
                // Each group's opening shape (h = n_stack, t = polynomials at the format's stack cap)
                // and its chain's queries a round (`chain_case`): the D6 record the opening-chain
                // price is joined to.
                if tag == "named-3+pair" {
                    let cap = b.frame.config.format.stack;
                    let last_k = last_k_by(b.positions.iter().map(|&c| Some(c)));
                    for (g, (c, members)) in b.groups.iter().enumerate() {
                        let shapes: Vec<(usize, usize)> =
                            members.iter().map(|&a| b.frame.shapes[a]).collect();
                        let layout =
                            stark::multilinear_table::global_layout(&shapes, cap).expect("layout");
                        let (h, tp) = (layout.n_stack(), layout.num_polys());
                        let case = crate::lfm::route2_open::chain_case(
                            &format.chain_config(&[(1, h)]),
                            h,
                            tp,
                        );
                        let cols: usize = shapes.iter().map(|s| s.0).sum();
                        println!(
                            "R2OPEN {} g {g} {c}{} h {h} t {tp} C {cols} tables {} Q {:?} schedule {:?} final {:?}",
                            b.name,
                            if Some(g) == last_k { " last" } else { "" },
                            members.len(),
                            case.queries,
                            case.schedule,
                            case.final_at
                        );
                    }
                }
                // Route 2, B4b: descriptor v2 at level 1 (`T2_DESC`): the statement identity, B1's
                // records and every routed stream's cells, checked and hashed (rows by chip of
                // `emit_descriptor_v2` over the block's canonical class sequence).
                if std::env::var("T2_DESC").is_ok() {
                    let rank = |c: char| CLASS_ORDER.iter().position(|&k| k == c);
                    let mut cs = b.positions.clone();
                    cs.sort_by_key(|&c| rank(c));
                    let classes: String = cs.into_iter().collect();
                    let v4 = std::env::var("T2_DESC").as_deref() == Ok("4");
                    let rows = desc_memo.entry(classes.clone()).or_insert_with(|| {
                        if v4 {
                            crate::lfm::route2_routing::descriptor_v4_rows(&classes, desc_caps)
                        } else {
                            crate::lfm::route2_routing::descriptor_v2_rows(&classes, desc_caps)
                        }
                    });
                    match rows {
                        Ok(r) => {
                            for i in 0..NUM_CHIPS {
                                cand[i] += r[i];
                            }
                            println!(
                                "R2T2 DESC {tag} {} {classes}: +{} rows {:?}",
                                b.name,
                                r.iter().sum::<usize>(),
                                names
                                    .iter()
                                    .zip(r.iter())
                                    .filter(|x| *x.1 > 0)
                                    .collect::<Vec<_>>()
                            );
                        }
                        Err(e) => {
                            println!("R2T2 DESC {tag} {} {classes}: not priced ({e})", b.name)
                        }
                    }
                }
                let base = ProgramRows {
                    real: b.totals,
                    width,
                    greedy_lean_tail: false,
                    lean_tail: crate::lfm::levels::level_lean_tail(1),
                };
                let cand_rows = ProgramRows {
                    real: cand,
                    width,
                    greedy_lean_tail: false,
                    lean_tail: crate::lfm::levels::level_lean_tail(1),
                };
                let none = [None; NUM_CHIPS];
                let b1 = l1_build(&b.plan, &base, none);
                let c1 = l1_build(&b.plan, &cand_rows, none);
                let (lb, lc) = (layout_of(&b1), layout_of(&c1));
                let (_, l2b) = crate::lfm::levels::parent_of_shape(&b.plan, &b1, 1, none)
                    .map(|(r, w)| (r, layout_of(&w)))
                    .expect("level 2");
                let (_, l2c) = crate::lfm::levels::parent_of_shape(&b.plan, &c1, 1, none)
                    .map(|(r, w)| (r, layout_of(&w)))
                    .expect("level 2");
                let mb = |x: i64| x as f64 / 1e6;
                let d_real: i64 = (0..NUM_CHIPS).map(|i| t2[i] as i64 - t1[i] as i64).sum();
                let d1 = lc.padded as i64 - lb.padded as i64;
                let t1f = lb.padded as i64 - f_l1 as i64;
                let d2 = l2c.padded as i64 - l2b.padded as i64;
                let t1f2 = l2b.padded as i64 - f_l2 as i64;
                let total = s3_fc + s1 * mb(d1 + t1f) + s2 * mb(d2 + t1f2);
                println!(
                    "R2T2 PRICE {tag} {}: T1 sites {:?} | T2 sites {:?}",
                    b.name,
                    names
                        .iter()
                        .zip(&t1)
                        .filter(|x| *x.1 > 0)
                        .collect::<Vec<_>>(),
                    names
                        .iter()
                        .zip(&t2)
                        .filter(|x| *x.1 > 0)
                        .collect::<Vec<_>>()
                );
                println!(
                    "R2T2 PRICE {tag} {}: Δ by family {:?}",
                    b.name,
                    names
                        .iter()
                        .enumerate()
                        .map(|(i, n)| (n, t2[i] as i64 - t1[i] as i64))
                        .filter(|x| x.1 != 0)
                        .collect::<Vec<_>>()
                );
                let det: Vec<(String, i64)> = d_t2
                    .keys()
                    .chain(d_t1.keys())
                    .collect::<std::collections::BTreeSet<_>>()
                    .into_iter()
                    .map(|k| {
                        (
                            (*k).to_owned(),
                            *d_t2.get(k).unwrap_or(&0) as i64 - *d_t1.get(k).unwrap_or(&0) as i64,
                        )
                    })
                    .collect();
                println!("R2T2 PRICE {tag} {}: Δ by item {det:?}", b.name);
                println!(
                    "R2T2 GATE {tag} {}: Δreal {:+.3} M | L1 padded {:.3} → {:.3} M (Δ{:+.3}, T1−F {:+.3}) tables {} → {} | L2 padded {:.3} → {:.3} M (Δ{:+.3}, T1−F {:+.3}) | (F−C) {s3_fc:+.3} + L1 {:+.3} + L2 {:+.3} = {total:+.3} s vs gate {gate:+.2} -> {}",
                    b.name,
                    mb(d_real),
                    mb(lb.padded as i64),
                    mb(lc.padded as i64),
                    mb(d1),
                    mb(t1f),
                    lb.tables,
                    lc.tables,
                    mb(l2b.padded as i64),
                    mb(l2c.padded as i64),
                    mb(d2),
                    mb(t1f2),
                    s1 * mb(d1 + t1f),
                    s2 * mb(d2 + t1f2),
                    if total <= gate { "PASS" } else { "FAIL" }
                );
                // Level 1's XALU keyed at 2^19..2^21 with BALU at its production 2^20 (production
                // keys XALU at 2^20 since T2 slice 1); the real parent at production cuts.
                for x in [19u32, 20, 21] {
                    let mut k = [None; NUM_CHIPS];
                    k[crate::lfm::compiler::chip::BALU] = Some(20);
                    k[crate::lfm::compiler::chip::XALU] = Some(x);
                    let kb = l1_build(&b.plan, &base, k);
                    let kc = l1_build(&b.plan, &cand_rows, k);
                    let (lkb, lkc) = (layout_of(&kb), layout_of(&kc));
                    let (_, l2k) = crate::lfm::levels::parent_of_shape(&b.plan, &kc, 1, none)
                        .map(|(r, w)| (r, layout_of(&w)))
                        .expect("level 2");
                    let dk1 = lkc.padded as i64 - lb.padded as i64;
                    let dk2 = l2k.padded as i64 - l2b.padded as i64;
                    let tk = s3_fc + s1 * mb(dk1 + t1f) + s2 * mb(dk2 + t1f2);
                    println!(
                        "R2T2 KEYED {tag} {} L1 XALU@{x}: base {:.3} M tables {} | cand {:.3} M (Δ{:+.3} vs production base) tables {} | L2 {:.3} M (Δ{:+.3}) | total {tk:+.3} s (+6 ms a table over base {:+.3}) vs gate {gate:+.2} -> {}",
                        b.name,
                        mb(lkb.padded as i64),
                        lkb.tables,
                        mb(lkc.padded as i64),
                        mb(dk1),
                        lkc.tables,
                        mb(l2k.padded as i64),
                        mb(dk2),
                        tk + 0.006 * (lkc.tables as f64 - lb.tables as f64).max(0.0),
                        if tk <= gate { "PASS" } else { "FAIL" }
                    );
                }
                // `T2_CAPMUX`: today's leaf with indexed cap reads against today's (packed), at the
                // production geometry (lanes 2^20, split remainders, lean tail 2^16), both levels.
                if let (Some(ix), "named-3+pair") = (b.totals_ix, tag) {
                    use crate::lfm::b3l_tables::ROUTE2_L1_TAIL_LOG;
                    let at = |real: [usize; NUM_CHIPS]| ProgramRows {
                        real,
                        width,
                        greedy_lean_tail: false,
                        lean_tail: Some(ROUTE2_L1_TAIL_LOG),
                    };
                    let (pk, ixr) = (at(b.totals), at(ix));
                    let (lp, li) = (
                        layout_of(&l1_build(&b.plan, &pk, none)),
                        layout_of(&l1_build(&b.plan, &ixr, none)),
                    );
                    let l2 = |r: &ProgramRows| {
                        crate::lfm::levels::parent_of_shape(
                            &b.plan,
                            &l1_build(&b.plan, r, none),
                            1,
                            none,
                        )
                        .map(|(_, w)| layout_of(&w))
                        .expect("level 2")
                    };
                    let (l2p, l2i) = (l2(&pk), l2(&ixr));
                    let d1 = li.padded as i64 - lp.padded as i64;
                    let d2 = l2i.padded as i64 - l2p.padded as i64;
                    let dt = li.tables as i64 - lp.tables as i64;
                    let t0 = s1 * mb(d1) + s2 * mb(d2);
                    let fam = |l: &L1Layout| -> Vec<(usize, usize)> {
                        l.by_chip.iter().map(|x| (x.0, x.1.iter().sum())).collect()
                    };
                    let sum = |r: &[usize; NUM_CHIPS]| r.iter().sum::<usize>() as i64;
                    println!(
                        "R2CAPMUX {} packed vs indexed: L1 real {:.3} -> {:.3} M (Δ{:+.3}), by family Δ {:?} | L1 padded {:.3} -> {:.3} M (Δ{:+.3}) tables {} -> {} | L2 padded {:.3} -> {:.3} M (Δ{:+.3}) tables {} -> {} | L1 {:+.3} + L2 {:+.3} = {t0:+.3} s (0 ms a table), {:+.3} s (6 ms a table)",
                        b.name,
                        mb(sum(&b.totals)),
                        mb(sum(&ix)),
                        mb(sum(&ix) - sum(&b.totals)),
                        names
                            .iter()
                            .enumerate()
                            .map(|(i, n)| (n, ix[i] as i64 - b.totals[i] as i64))
                            .filter(|x| x.1 != 0)
                            .collect::<Vec<_>>(),
                        mb(lp.padded as i64),
                        mb(li.padded as i64),
                        mb(d1),
                        lp.tables,
                        li.tables,
                        mb(l2p.padded as i64),
                        mb(l2i.padded as i64),
                        mb(d2),
                        l2p.tables,
                        l2i.tables,
                        s1 * mb(d1),
                        s2 * mb(d2),
                        t0 + 0.006 * dt as f64
                    );
                    println!(
                        "R2CAPMUX {} padded by family (chip, rows): packed {:?} | indexed {:?}",
                        b.name,
                        fam(&lp),
                        fam(&li)
                    );
                }
                // D-ROUTE2-KINDS slice 1 (`T2_GEOM`): level 1's geometries from the old production
                // (LANES at 2^22, lean tail 2^12) to today's (LANES 2^20, split remainders, lean tail
                // 2^16); per geometry the same-cut control (today's T1 rows at those cuts) and the
                // real parent of both.
                if std::env::var("T2_GEOM").is_ok() {
                    use crate::lfm::b3l_tables::{ROUTE2_L1_TAIL_LOG, TAIL_LOG};
                    use crate::lfm::compiler::chip;
                    let f_tables: i64 = match b.name.as_str() {
                        "25475471" => 32,
                        "25481021" => 33,
                        _ => 36,
                    };
                    // Old production: LANES at the build's 2^22, no split remainders.
                    let mut lanes22 = [None; NUM_CHIPS];
                    lanes22[chip::LANES] = Some(22);
                    let real_c: usize = cand.iter().sum();
                    let real_b: usize = b.totals.iter().sum();
                    println!(
                        "R2T2 VECTOR {tag} {}: real L1 by family {:?} | Δ over T1 {:?} | Δreal {:+.3} M",
                        b.name,
                        names.iter().zip(&cand).collect::<Vec<_>>(),
                        names
                            .iter()
                            .enumerate()
                            .map(|(i, n)| (n, cand[i] as i64 - b.totals[i] as i64))
                            .filter(|x| x.1 != 0)
                            .collect::<Vec<_>>(),
                        mb(real_c as i64 - real_b as i64)
                    );
                    for (gname, cuts, split, tail) in [
                        ("old production", lanes22, Some(false), TAIL_LOG),
                        ("lanes20", none, Some(false), TAIL_LOG),
                        ("lanes20+tail16", none, Some(false), ROUTE2_L1_TAIL_LOG),
                        ("lanes20+split (7bd7f75cc)", none, None, TAIL_LOG),
                        (
                            "production (lanes20+split+tail16)",
                            none,
                            None,
                            ROUTE2_L1_TAIL_LOG,
                        ),
                    ] {
                        let at = |r: &ProgramRows| ProgramRows {
                            lean_tail: Some(tail),
                            ..*r
                        };
                        let guard = split.map(crate::lfm::wlfm::test_format::set_split_remainders);
                        let ctl = l1_build(&b.plan, &at(&base), cuts);
                        let cnd = l1_build(&b.plan, &at(&cand_rows), cuts);
                        drop(guard);
                        let (lt, lc) = (layout_of(&ctl), layout_of(&cnd));
                        let l2t = crate::lfm::levels::parent_of_shape(&b.plan, &ctl, 1, none)
                            .map(|(_, w)| layout_of(&w))
                            .expect("level 2");
                        let l2c = crate::lfm::levels::parent_of_shape(&b.plan, &cnd, 1, none)
                            .map(|(_, w)| layout_of(&w))
                            .expect("level 2");
                        let ratio =
                            (lc.padded as f64 - lt.padded as f64) / (real_c as f64 - real_b as f64);
                        // The same against physical rows: a compression is eight lean rows (seven
                        // ROUND, one HEAD), as the padded side counts them.
                        let phys = |r: &[usize; NUM_CHIPS]| {
                            (r.iter().sum::<usize>() + 7 * r[chip::B3L]) as f64
                        };
                        let pratio =
                            (lc.padded as f64 - lt.padded as f64) / (phys(&cand) - phys(&b.totals));
                        let l1s = s1 * mb(lc.padded as i64 - f_l1 as i64);
                        let l2s = s2 * mb(l2c.padded as i64 - f_l2 as i64);
                        let t0 = s3_fc + l1s + l2s;
                        let extra = (lc.tables as i64 - f_tables).max(0);
                        let t6 = t0 + 0.006 * extra as f64;
                        let sc0 = s3_fc
                            + s1 * mb(lc.padded as i64 - lt.padded as i64)
                            + s2 * mb(l2c.padded as i64 - l2t.padded as i64);
                        let sc6 = sc0 + 0.006 * (lc.tables as f64 - lt.tables as f64).max(0.0);
                        let xs: Vec<usize> = lc
                            .by_chip
                            .iter()
                            .find(|x| x.0 == chip::XALU)
                            .map(|x| x.1.clone())
                            .unwrap_or_default();
                        let xp: usize = xs.iter().sum();
                        let last = xs.last().copied().unwrap_or(0);
                        let x_real = cand[chip::XALU];
                        println!(
                            "R2T2 GEOM {tag} {} {gname}: L1 real {:.3} M padded {:.3} M tables {} groups {} | control (T1 rows, same cuts) padded {:.3} M tables {} | rows ratio {ratio:.2} over instructions, {pratio:.2} over physical rows (≤ 1.20) | L2 padded {:.3} M tables {} (control {:.3} M)",
                            b.name,
                            mb(real_c as i64),
                            mb(lc.padded as i64),
                            lc.tables,
                            lc.groups,
                            mb(lt.padded as i64),
                            lt.tables,
                            mb(l2c.padded as i64),
                            l2c.tables,
                            mb(l2t.padded as i64),
                        );
                        println!(
                            "R2T2 GEOM {tag} {} {gname}: bridge {s3_fc:+.3} + L1 {l1s:+.3} + L2 {l2s:+.3} = {t0:+.3} s (0 ms a table) | +6 ms × {extra} tables over F's {f_tables} = {t6:+.3} s | gate {gate:+.2} -> {} | closing allowance {:+.3} s | same-cut control {sc0:+.3} / {sc6:+.3} s (0 / 6 ms) | L1 XALU real {x_real} chunks {xs:?}: headroom {} rows, {} rows above the next lower boundary (−{} padded)",
                            b.name,
                            if t6 <= gate { "PASS" } else { "FAIL" },
                            gate - t6,
                            xp as i64 - x_real as i64,
                            x_real as i64 - (xp - last / 2) as i64,
                            last / 2,
                        );
                        // Per family: padded Δ (candidate − control, same cuts) against real Δ.
                        let fam = |l: &L1Layout, i: usize| -> usize {
                            if i < 9 {
                                l.by_chip
                                    .iter()
                                    .find(|x| x.0 == i)
                                    .map_or(0, |x| x.1.iter().sum())
                            } else {
                                l.b3l[i - 7]
                            }
                        };
                        let rows_of = |r: &[usize; NUM_CHIPS], i: usize| -> usize {
                            if i == 8 { 8 * r[chip::B3L] } else { r[i] }
                        };
                        let per: Vec<String> = [0usize, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11]
                            .iter()
                            .map(|&i| {
                                let dp = if i == 8 {
                                    lc.b3l[0] as i64 - lt.b3l[0] as i64
                                } else {
                                    fam(&lc, i) as i64 - fam(&lt, i) as i64
                                };
                                let dr = rows_of(&cand, i) as i64 - rows_of(&b.totals, i) as i64;
                                format!("{}:{:+}/{:+}", names[i], dp, dr)
                            })
                            .collect();
                        println!(
                            "R2T2 GEOM {tag} {} {gname}: padded/real Δ by family {per:?}",
                            b.name
                        );
                        println!(
                            "R2T2 GEOM {tag} {} {gname}: L1 chunks {:?} | L2 chunks {:?}",
                            b.name,
                            lc.by_chip
                                .iter()
                                .map(|(c, ch)| format!(
                                    "{}:{ch:?}",
                                    names.get(*c).unwrap_or(&"RANGE")
                                ))
                                .collect::<Vec<_>>(),
                            l2c.by_chip
                                .iter()
                                .map(|(c, ch)| format!(
                                    "{}:{ch:?}",
                                    names.get(*c).unwrap_or(&"RANGE")
                                ))
                                .collect::<Vec<_>>()
                        );
                    }
                }
                println!(
                    "R2T2 CHIPS {tag} {}: L1 {:?} | L2 {:?}",
                    b.name,
                    lc.by_chip
                        .iter()
                        .map(|(c, ch)| format!("{}:{ch:?}", names.get(*c).unwrap_or(&"RANGE")))
                        .collect::<Vec<_>>(),
                    l2c.by_chip
                        .iter()
                        .map(|(c, ch)| format!("{}:{ch:?}", names.get(*c).unwrap_or(&"RANGE")))
                        .collect::<Vec<_>>()
                );
            }
        }
    }

    /// D-ROUTE2-KINDS slice 3: the frozen normal entry's reference height per bank kind (the bodies
    /// compile there; slice 1's named-3 + pair maxima), frozen before any replay.
    const T2_BANK_REF: [(&str, usize); 10] = [
        ("KECCAK_RND", 16),
        ("ECREC_W", 11),
        ("ECDAS", 17),
        ("KECCAK_W", 17),
        ("BN254", 10),
        ("ECDAS_BN254", 17),
        ("FP254", 15),
        ("FP2_254", 18),
        ("FP381", 18),
        ("FP2_381", 18),
    ];

    /// One stated table for admission: (kind, log height, factor words, column words, raw cells).
    type BankTab = (String, usize, usize, usize, u128);

    /// A statement's groups for admission: (class, tables), in order.
    type BankGroups = Vec<(char, Vec<BankTab>)>;

    /// D-ROUTE2-KINDS slice 3: the frozen bank entry's admission of a statement's groups, in order:
    /// `Ok(())` = normal; `Err((true, why))` = the overflow entry (the class-union list program for the
    /// same tuple: F heavy kinds within `F_count × list`, any height the F cell budget allows, the
    /// list's own segment); `Err((false, why))` = refusal (no entry: a kind or multiplicity past its
    /// class list, a partial K before the last, the F cell budget).
    fn bank_admit(groups: &[(char, Vec<BankTab>)]) -> Result<(), (bool, Vec<String>)> {
        let mut over = Vec::new();
        let mut refuse = Vec::new();
        let mut heavy: BTreeMap<&str, usize> = BTreeMap::new();
        let ks: Vec<usize> = (0..groups.len()).filter(|&g| groups[g].0 == 'K').collect();
        for (gi, (c, tabs)) in groups.iter().enumerate() {
            let mut mult: BTreeMap<&str, usize> = BTreeMap::new();
            for t in tabs {
                *mult.entry(t.0.as_str()).or_default() += 1;
            }
            let list = class_list(*c);
            for (k, n) in &mult {
                let cap = list.iter().find(|x| x.0 == *k).map(|x| x.1);
                match cap {
                    None if !matches!(c, 'K' | 'C' | 'E') => {
                        refuse.push(format!("{c}{gi}: {k} not in the {c} list"));
                    }
                    Some(cap) if *n > cap => {
                        refuse.push(format!("{c}{gi}: {k} {n} > list {cap}"));
                    }
                    _ => {}
                }
            }
            if *c == 'K' {
                let rnd = mult.get("KECCAK_RND").copied().unwrap_or(0);
                if rnd < 5 && Some(&gi) != ks.last() {
                    refuse.push(format!("K{gi}: partial K ({rnd}) before the last"));
                }
            }
            if *c == 'F' {
                let (mut fw, mut cw, mut cells) = (0usize, 0usize, 0u128);
                for t in tabs {
                    fw += t.2;
                    cw += t.3;
                    cells += t.4;
                    if let Some(r) = T2_BANK_REF.iter().find(|x| x.0 == t.0) {
                        *heavy.entry(r.0).or_default() += 1;
                        if t.1 > r.1 {
                            over.push(format!("F{gi}: {} at log {} > reference {}", t.0, t.1, r.1));
                        }
                    }
                }
                if fw > T2_WORD_CAP || cw > T2_WORD_CAP {
                    over.push(format!(
                        "F{gi}: words {fw} factors / {cw} columns > {T2_WORD_CAP}"
                    ));
                }
                if cells > F_CERT_G {
                    refuse.push(format!("F{gi}: {cells} raw cells > G"));
                }
            }
        }
        for (k, cap) in T2_BANK {
            let n = heavy.get(k).copied().unwrap_or(0);
            if n > cap {
                over.push(format!("bank {k} {n} > {cap}"));
            }
        }
        match (refuse.is_empty(), over.is_empty()) {
            (true, true) => Ok(()),
            (true, false) => Err((true, over)),
            (false, _) => Err((false, refuse.into_iter().chain(over).collect())),
        }
    }

    /// A frame's table as a [`BankTab`] at its stated height.
    fn bank_tab(frame: &Frame, air: usize) -> BankTab {
        let refs = frame.airs.air_refs();
        let h = frame.shapes[air].1;
        let sh =
            crate::lfm::whir_block::Shapes::build(&refs, &frame.shapes, &[air]).expect("shape");
        let ts = sh.table_shapes();
        let arg = stark::multilinear_table::ArgueShape::of(&sh.layouts[0].statement());
        let (_, factors, _) = crate::lfm::whir_batch::priced_table_rest(&ts[0], arg.shifted, h);
        (
            kind_of(refs[air].name()),
            h,
            factors,
            ts[0].num_columns,
            (frame.shapes[air].0 as u128) << h,
        )
    }

    /// Route-2 e2e A2: the fresh-statement census. Each file (`CENSUS_FILES`, route-2 proofs of fresh
    /// blocks under the release ELF `CENSUS_ELF`, already canonical) goes through the host verifier's
    /// admission, its slot schedule and descriptor (B1), the frozen bank entry (normal / overflow /
    /// refusal) and the counted ladder steps by class. Prints a line a block, then the tuples (how
    /// many distinct, how many blocks each), the class sequences, the directory size at normal +
    /// overflow a tuple, and each limit's observed maximum against its cap.
    /// Route-2 B4b pricing: the bins a tuple program must route. Per admitted statement, per group
    /// and stream, the planner's units (a table's chunks), bins and trees a bin; over the corpus,
    /// per class and stream, the maxima U (units), B (bins), T (trees a bin), and the routing bound
    /// `Σ_{β<B, π<T} (U − max(β, π))` of a one-hot unit → bin-position selection (first-fit in unit
    /// order puts unit u at bin β ≤ u and position π ≤ u).
    #[test]
    #[ignore = "route-2 B4b: needs CENSUS_ELF + CENSUS_FILES (fresh route-2 proofs)"]
    fn route2_b4_bin_routing_census() {
        use crate::lfm::levels_file::BlockLevelsFile;
        use stark::multilinear_table::batched::ClassTables;
        use stark::multilinear_table::{ArgueShape, argue_plan_packed};
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        // (class, local) -> (U max, B max, T max, groups seen, blocks where U, B or T hit its max)
        let mut maxima: BTreeMap<(char, bool), (usize, usize, usize, usize)> = BTreeMap::new();
        let mut zero_bins = 0usize;
        // (class, local, bin ordinal) -> (most trees, most ladder slots)
        let mut per_bin: BTreeMap<(char, bool, usize), (usize, usize)> = BTreeMap::new();
        let mut min_bin_height = usize::MAX;
        let files = std::env::var("CENSUS_FILES").expect("CENSUS_FILES");
        for path in files.split(':') {
            let block = block_of(path);
            let bytes = std::fs::read(path).expect("proof");
            let st = BlockLevelsFile::from_published(&bytes, None)
                .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
                .expect("decode")
                .1
                .statement;
            let (frame, _) =
                crate::block_whir::admit_block_statement(st.view(), &elf, &opts, &format)
                    .expect("admitted");
            let multilinear::whir_chain::ArgueFormat::Batched {
                bin_log_cells,
                pack,
                ..
            } = frame.config.format.argue
            else {
                panic!("batched")
            };
            let buses: &[u64] = if frame.local_base.is_some() {
                &crate::tables::local_bytes::LOCAL_BUSES
            } else {
                &[]
            };
            let refs = frame.airs.air_refs();
            let classes = frame_classes(&frame);
            let mut at = 0usize;
            let mut line = String::new();
            for (g, &size) in frame.sizes.iter().enumerate() {
                let members = &frame.order[at..at + size];
                at += size;
                let class = classes[g].expect("class");
                let layouts: Vec<_> = members
                    .iter()
                    .map(|&air| {
                        let (w, v) = frame.shapes[air];
                        crate::multilinear_prove::layout_of(refs[air], w, v).expect("layout")
                    })
                    .collect();
                let statements: Vec<_> = layouts.iter().map(|l| l.statement()).collect();
                let streams: Vec<(bool, ClassTables<'_>)> =
                    if stark::multilinear_block::group_is_local(&statements, buses) {
                        vec![
                            (true, ClassTables::split(&statements, buses, true)),
                            (false, ClassTables::split(&statements, buses, false)),
                        ]
                    } else {
                        vec![(false, ClassTables::all(&statements))]
                    };
                for (local, split) in &streams {
                    let cs = split.statements(&statements).expect("class statements");
                    let shapes: Vec<ArgueShape> = cs.iter().map(ArgueShape::of).collect();
                    let plan = argue_plan_packed(&shapes, bin_log_cells, pack);
                    let units: usize = plan.chunks.iter().map(|c| c.count).sum();
                    let bins = plan.bins.len();
                    let trees = plan
                        .bins
                        .iter()
                        .map(|b| b.iter().map(|&t| plan.chunks[t].count).sum::<usize>())
                        .max()
                        .unwrap_or(0);
                    // A bin whose trees all have zero input variables (no ladder step): B3's
                    // refused case.
                    let flat = plan
                        .bins
                        .iter()
                        .filter(|b| b.iter().all(|&t| plan.tree_vars(t) == 0))
                        .count();
                    let short = plan
                        .bins
                        .iter()
                        .map(|b| b.iter().map(|&t| plan.tree_vars(t)).max().unwrap_or(0))
                        .min()
                        .unwrap_or(0);
                    zero_bins += flat;
                    min_bin_height = min_bin_height.min(short);
                    for (k, bin) in plan.bins.iter().enumerate() {
                        let trees: usize = bin.iter().map(|&t| plan.chunks[t].count).sum();
                        let tall = bin.iter().map(|&t| plan.tree_vars(t)).max().unwrap_or(0);
                        let e = per_bin.entry((class, *local, k)).or_default();
                        e.0 = e.0.max(trees);
                        e.1 = e.1.max(tall.div_ceil(2));
                    }
                    let e = maxima.entry((class, *local)).or_default();
                    e.0 = e.0.max(units);
                    e.1 = e.1.max(bins);
                    e.2 = e.2.max(trees);
                    e.3 += 1;
                    line.push_str(&format!(
                        " {class}{}:{units}/{bins}/{trees}",
                        if *local { "l" } else { "" }
                    ));
                }
            }
            println!("R2B4 {block} units/bins/max-trees-a-bin{line}");
        }
        let mut total = 0usize;
        for ((class, local), (u, b, t, n)) in &maxima {
            let mut bound = 0usize;
            for beta in 0..*b {
                for pi in 0..*t {
                    bound += u.saturating_sub(beta.max(pi));
                }
            }
            total += bound;
            println!(
                "R2B4 class {class}{} groups {n}: U max {u}, B max {b}, T max {t}; routing bound {bound} selections a group",
                if *local { " local" } else { "" }
            );
        }
        println!("R2B4 routing bound summed over class streams (one group each): {total}");
        println!(
            "R2B4 bins of zero-height trees only: {zero_bins}; lowest tallest-tree height of any bin: {min_bin_height}"
        );
        for ((class, local, k), (t, steps)) in &per_bin {
            println!(
                "R2B4 bin {class}{} #{k}: trees <= {t}, slots <= {steps}",
                if *local { " local" } else { "" }
            );
        }
    }

    #[test]
    #[ignore = "route-2 e2e A2: needs CENSUS_ELF + CENSUS_FILES (fresh route-2 proofs)"]
    fn route2_e2e_fresh_census() {
        use crate::lfm::levels_file::BlockLevelsFile;
        use crate::lfm::route2_descriptor as desc;
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let mut tuples: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut seqs: BTreeMap<String, usize> = BTreeMap::new();
        let mut verdicts: BTreeMap<&str, usize> = BTreeMap::new();
        let mut heavy_max: BTreeMap<String, usize> = BTreeMap::new();
        let mut words_max = (0usize, 0usize);
        let mut f_kind_max: BTreeMap<String, usize> = BTreeMap::new();
        let mut steps_max: BTreeMap<char, usize> = BTreeMap::new();
        let mut slots_range = (usize::MAX, 0usize);
        let files = std::env::var("CENSUS_FILES").expect("CENSUS_FILES");
        for path in files.split(':') {
            let block = block_of(path);
            let bytes = std::fs::read(path).expect("proof");
            let st = BlockLevelsFile::from_published(&bytes, None)
                .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
                .expect("decode")
                .1
                .statement;
            let frame =
                match crate::block_whir::admit_block_statement(st.view(), &elf, &opts, &format) {
                    Ok((frame, _)) => frame,
                    Err(e) => {
                        println!("R2A2 {block} REFUSED at admission: {e:?}");
                        *verdicts.entry("refused at admission").or_default() += 1;
                        continue;
                    }
                };
            // A statement proved under an older class rule can hold its groups out of today's
            // canonical order (KEY_VERSION 4: a short walk group ahead of an E group): counted, not
            // a panic.
            let sched = match slot_schedule(&frame) {
                Ok(s) => s,
                Err(e) => {
                    println!("R2A2 {block} REFUSED at the schedule: {e:?}");
                    *verdicts.entry("refused at the schedule").or_default() += 1;
                    continue;
                }
            };
            let d = desc::descriptor_of(&sched).expect("descriptor");
            let tuple = desc::tuple_of(&d.classes).expect("tuple");
            let slots = d.words.len() / desc::RECORD_WORDS;
            slots_range = (slots_range.0.min(slots), slots_range.1.max(slots));
            let present = d
                .words
                .chunks_exact(desc::RECORD_WORDS)
                .filter(|r| r[1] == 1)
                .count();
            // The bank's view of the groups.
            let classes = frame_classes(&frame);
            let mut at = 0usize;
            let groups: Vec<(char, Vec<BankTab>)> = frame
                .sizes
                .iter()
                .zip(&classes)
                .map(|(&size, c)| {
                    let m: Vec<BankTab> = frame.order[at..at + size]
                        .iter()
                        .map(|&a| bank_tab(&frame, a))
                        .collect();
                    at += size;
                    (c.expect("class"), m)
                })
                .collect();
            for (c, tabs) in &groups {
                if *c != 'F' {
                    continue;
                }
                let mut mult: BTreeMap<String, usize> = BTreeMap::new();
                let (mut fw, mut cw) = (0usize, 0usize);
                for t in tabs {
                    *mult.entry(t.0.clone()).or_default() += 1;
                    fw += t.2;
                    cw += t.3;
                    if T2_BANK_REF.iter().any(|r| r.0 == t.0) {
                        let e = heavy_max.entry(t.0.clone()).or_default();
                        *e = (*e).max(t.1);
                    }
                }
                words_max = (words_max.0.max(fw), words_max.1.max(cw));
                for (k, n) in mult {
                    let e = f_kind_max.entry(k).or_default();
                    *e = (*e).max(n);
                }
            }
            let verdict = match bank_admit(&groups) {
                Ok(()) => ("normal", Vec::new()),
                Err((true, why)) => ("overflow", why),
                Err((false, why)) => ("refusal", why),
            };
            *verdicts.entry(verdict.0).or_default() += 1;
            let bins = crate::lfm::route2_counts::counted_bins(&frame, &format).expect("bins");
            let mut steps: BTreeMap<char, usize> = BTreeMap::new();
            for bin in &bins {
                let e = steps.entry(bin.class).or_default();
                *e = (*e).max(bin.steps.len());
            }
            for (&c, &n) in &steps {
                let e = steps_max.entry(c).or_default();
                *e = (*e).max(n);
            }
            let key = format!("{tuple:?}");
            if verdict.0 != "refusal" {
                tuples.entry(key.clone()).or_default().push(block.clone());
            }
            *seqs.entry(d.classes.clone()).or_default() += 1;
            println!(
                "R2A2 {block} classes {} tuple {key} slots {slots} present {present} bank {} {:?} steps {steps:?} descriptor {:02x?}",
                d.classes,
                verdict.0,
                verdict.1,
                &d.digest[..6]
            );
        }
        println!("R2A2 VERDICTS {verdicts:?}");
        let mut hist: Vec<(usize, &String)> = tuples.iter().map(|(t, b)| (b.len(), t)).collect();
        hist.sort_by(|a, b| b.cmp(a));
        println!(
            "R2A2 TUPLES {} distinct over {} admitted blocks; directory at normal + overflow a tuple: {} entries",
            tuples.len(),
            tuples.values().map(Vec::len).sum::<usize>(),
            2 * tuples.len()
        );
        for (n, t) in &hist {
            println!("R2A2 TUPLE {t} blocks {n}: {:?}", tuples[*t]);
        }
        println!("R2A2 CLASS SEQUENCES {} distinct: {seqs:?}", seqs.len());
        println!(
            "R2A2 SLOTS a statement {}..={}",
            slots_range.0, slots_range.1
        );
        println!("R2A2 HEAVY max log heights {heavy_max:?} against reference {T2_BANK_REF:?}");
        println!(
            "R2A2 F WORDS max factors {} columns {} against cap {T2_WORD_CAP}",
            words_max.0, words_max.1
        );
        let over_list: Vec<String> = f_kind_max
            .iter()
            .filter_map(|(k, &n)| {
                let cap = FINISH_LIST
                    .iter()
                    .chain(&[("LOCAL_BYTES", 1)])
                    .find(|x| x.0 == k)
                    .map_or(0, |x| x.1);
                (n > cap).then(|| format!("{k} {n} > {cap}"))
            })
            .collect();
        println!("R2A2 F KINDS a group max {f_kind_max:?}; past FINISH_LIST: {over_list:?}");
        let caps: BTreeMap<char, Option<usize>> = steps_max
            .keys()
            .map(|&c| (c, crate::lfm::route2_counts::class_step_cap(c)))
            .collect();
        println!("R2A2 LADDER steps max {steps_max:?} against caps {caps:?}");
    }

    /// D-ROUTE2-KINDS slice 3: release coverage of the frozen bank entry. The run-5 statements
    /// (`CENSUS_ELF`, `CENSUS_FILES`: the release ELF and packer) with their own groups; the
    /// historical corpus (`T2_INV_ELF`, `T2_HIST_FILES`) slot-packed by piece 1's packer (a proxy:
    /// pair/cluster statements, an earlier ELF). Counts normal / overflow / refusal with reasons and
    /// the tuples; then cap, cap + 1 and a heavy member at an F rank the training never filled.
    #[test]
    #[ignore = "route-2 kinds slice 3: needs CENSUS_ELF + CENSUS_FILES, T2_INV_ELF + T2_HIST_FILES"]
    #[allow(clippy::too_many_lines)]
    fn route2_kinds_bank_coverage() {
        use crate::lfm::levels_file::BlockLevelsFile;
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let decode = |path: &str| {
            let bytes = std::fs::read(path).expect("proof");
            BlockLevelsFile::from_published(&bytes, None)
                .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
                .expect("decode")
                .1
                .statement
        };
        let tuple_of = |g: &[(char, Vec<BankTab>)]| -> String {
            "KCEWFP"
                .chars()
                .map(|c| format!("{c}{}", g.iter().filter(|x| x.0 == c).count()))
                .collect::<Vec<_>>()
                .join(" ")
        };
        let mut tally: BTreeMap<(&str, &str), usize> = BTreeMap::new();
        let mut tuples: BTreeMap<(&str, String), usize> = BTreeMap::new();
        let mut verdict = |set: &'static str, name: &str, g: &[(char, Vec<BankTab>)]| {
            let r = bank_admit(g);
            let what = match &r {
                Ok(()) => "normal",
                Err((true, _)) => "overflow",
                Err((false, _)) => "refusal",
            };
            *tally.entry((set, what)).or_default() += 1;
            if what != "refusal" {
                *tuples.entry((set, tuple_of(g))).or_default() += 1;
            }
            println!(
                "R2K3 {set} {name} tuple [{}] -> {what} {:?}",
                tuple_of(g),
                r.err().map(|e| e.1).unwrap_or_default()
            );
        };
        // Run 5: the release frames' own groups, canonical order.
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let mut run5: Vec<(String, BankGroups)> = Vec::new();
        for path in std::env::var("CENSUS_FILES")
            .expect("CENSUS_FILES")
            .split(':')
        {
            let mut st = decode(path);
            let frame0 =
                crate::block_whir::block_frame(st.view(), &elf, &opts, &format).expect("frame");
            let canon = super::canonical_order(&super::frame_labels(&frame0));
            st.groups =
                super::stated_groups(&st.groups, &canon, frame0.local_base.unwrap_or(usize::MAX));
            let frame =
                crate::block_whir::block_frame(st.view(), &elf, &opts, &format).expect("frame");
            let classes = super::frame_classes(&frame);
            let mut at = 0usize;
            let groups: Vec<(char, Vec<BankTab>)> = frame
                .sizes
                .iter()
                .zip(&classes)
                .map(|(&size, c)| {
                    let m: Vec<BankTab> = frame.order[at..at + size]
                        .iter()
                        .map(|&a| bank_tab(&frame, a))
                        .collect();
                    at += size;
                    (c.expect("class"), m)
                })
                .collect();
            verdict("run5", &block_of(path), &groups);
            run5.push((block_of(path), groups));
        }
        // The historical corpus through piece 1's packer.
        if let (Ok(ielf), Ok(hfiles)) =
            (std::env::var("T2_INV_ELF"), std::env::var("T2_HIST_FILES"))
        {
            let ielf = std::fs::read(ielf).expect("inventory elf");
            for path in hfiles.split(':') {
                let st = decode(path);
                let frame = crate::block_whir::block_frame(st.view(), &ielf, &opts, &format)
                    .expect("frame");
                let refs = frame.airs.air_refs();
                let census: Vec<Tab> = frame
                    .order
                    .iter()
                    .take(frame.sizes.iter().sum())
                    .map(|&air| Tab {
                        air,
                        kind: kind_of(refs[air].name()),
                        width: frame.shapes[air].0,
                        vars: frame.shapes[air].1,
                    })
                    .collect();
                let sp = match slot_pack(&census) {
                    Ok(sp) => sp,
                    Err(e) => {
                        // No groups at all: a refusal with the packer's reason.
                        println!("R2K3 corpus {} packer: {e}", block_of(path));
                        let none = ("(no slot plan)".to_owned(), 0, 0, 0, 0);
                        verdict("corpus", &block_of(path), &[('-', vec![none])]);
                        continue;
                    }
                };
                let class_of_group = |g: &[Tab]| -> char {
                    let tl: Vec<(String, usize)> =
                        g.iter().map(|t| (t.kind.clone(), t.vars)).collect();
                    let polys = layout(
                        &g.iter().map(|t| (t.width, t.vars)).collect::<Vec<_>>(),
                        None,
                    )
                    .1;
                    class_of(&tl, polys).unwrap_or('-')
                };
                let groups: Vec<(char, Vec<BankTab>)> = sp
                    .full_groups
                    .iter()
                    .map(|g| {
                        let c = if g.iter().any(|t| t.kind == "KECCAK_RND") {
                            'K'
                        } else {
                            'C'
                        };
                        (c, g.iter().map(|t| bank_tab(&frame, t.air)).collect())
                    })
                    .chain(sp.tail.iter().chain(std::iter::once(&sp.page)).map(|g| {
                        (
                            class_of_group(g),
                            g.iter().map(|t| bank_tab(&frame, t.air)).collect(),
                        )
                    }))
                    .collect();
                verdict("corpus", &block_of(path), &groups);
            }
        }
        // Cap, cap + 1 and an unseen F rank, on 26427147's groups: ECREC_W copies into other F
        // groups; ECDAS_BN254 moved to the first F rank, where no training statement held it.
        let (name, base) = run5.last().expect("a run-5 statement").clone();
        let f: Vec<usize> = (0..base.len()).filter(|&g| base[g].0 == 'F').collect();
        let find = |g: &[(char, Vec<BankTab>)], k: &str| {
            f.iter()
                .find_map(|&gi| g[gi].1.iter().position(|t| t.0 == k).map(|ti| (gi, ti)))
        };
        let ecrec = |g: &[(char, Vec<BankTab>)]| {
            g.iter()
                .flat_map(|x| &x.1)
                .filter(|t| t.0 == "ECREC_W")
                .count()
        };
        let (gi, ti) = find(&base, "ECREC_W").expect("an ECREC_W");
        let tab = base[gi].1[ti].clone();
        let mut cap = base.clone();
        for &g in &f {
            if ecrec(&cap) < 2 && g != gi {
                cap[g].1.push(tab.clone());
            }
        }
        // The third copy in an F group without one (the F list holds one ECREC_W a group).
        let mut cap1 = cap.clone();
        let other = *f
            .iter()
            .filter(|&&g| cap[g].1.iter().all(|t| t.0 != "ECREC_W"))
            .min_by_key(|&&g| cap[g].1.iter().map(|t| t.4).sum::<u128>())
            .expect("an F group without ECREC_W");
        cap1[other].1.push(tab.clone());
        println!(
            "R2K3 synthetic {name}: ECREC_W {} / {} / {}",
            ecrec(&base),
            ecrec(&cap),
            ecrec(&cap1)
        );
        verdict("synthetic", "ECREC_W at cap", &cap);
        verdict("synthetic", "ECREC_W at cap+1", &cap1);
        assert!(bank_admit(&cap).is_ok(), "the bank's cap admits");
        assert!(
            matches!(bank_admit(&cap1), Err((true, _))),
            "cap + 1 selects the overflow"
        );
        // The F ranks that held ECDAS_BN254 in training (run 5).
        let mut seen_rank = std::collections::BTreeSet::new();
        for (_, g) in &run5 {
            let fr: Vec<usize> = (0..g.len()).filter(|&x| g[x].0 == 'F').collect();
            for (rank, &gi) in fr.iter().enumerate() {
                if g[gi].1.iter().any(|t| t.0 == "ECDAS_BN254") {
                    seen_rank.insert(rank);
                }
            }
        }
        let unseen = (0..f.len()).find(|r| !seen_rank.contains(r));
        if let (Some(rank), Some((gi, ti))) = (unseen, find(&base, "ECDAS_BN254")) {
            let mut moved = base.clone();
            let t = moved[gi].1.remove(ti);
            moved[f[rank]].1.push(t);
            println!(
                "R2K3 synthetic {name}: ECDAS_BN254 moved from F rank {} to rank {rank} (training ranks {seen_rank:?})",
                f.iter().position(|&x| x == gi).expect("rank")
            );
            verdict("synthetic", "ECDAS_BN254 at an unseen F rank", &moved);
            assert!(bank_admit(&moved).is_ok(), "the bank is rank-free");
        }
        println!("R2K3 TALLY {tally:?}");
        let normal_tuples: Vec<_> = tuples.iter().filter(|x| x.0.0 != "synthetic").collect();
        println!(
            "R2K3 TUPLES admitted {} distinct (run5 + corpus): {normal_tuples:?}; directory entries at normal + overflow a tuple: {}",
            normal_tuples.len(),
            2 * normal_tuples.len()
        );
    }

    /// One F kind's argue metadata at one height: per stream (global, local) the table's unit as the
    /// host chunks it: (trees, tree input vars, unit input cells, chunk-combine vars, halves).
    type StreamUnit = Option<(usize, usize, u128, usize, usize)>;

    /// An F kind's AIR metadata: (width, factors, degree, global and local interactions).
    type FMeta = (usize, usize, usize, usize, usize);

    /// One admitted AIR variant of an F kind: (width, factors, degree, global and local interactions)
    /// and its units at every height `n` the cell budget allows (`w · 2^n ≤ G`).
    #[derive(Clone, Debug, PartialEq, Eq)]
    struct FKindCert {
        meta: FMeta,
        units: Vec<(usize, [StreamUnit; 2])>,
    }

    /// The F certificate's raw-cell budget G (four polynomials under the 2^27 stack cap) and bin cap C.
    const F_CERT_G: u128 = 1 << 29;
    const F_CERT_C: u128 = 1 << 26;

    /// The F admission premises of the certificate: every table a FINISH_LIST kind (or the closer)
    /// within its multiplicity, its metadata one certified variant, the closer at log 16, and the
    /// group's raw cells at most G. `tables` = (kind, metadata, height).
    fn f_cert_admits(
        tables: &[(&str, FMeta, usize)],
        pinned: &BTreeMap<String, Vec<FKindCert>>,
    ) -> Result<(), String> {
        let mut seen: BTreeMap<&str, usize> = BTreeMap::new();
        let mut cells = 0u128;
        for &(kind, meta, n) in tables {
            let cap = FINISH_LIST
                .iter()
                .chain(&[("LOCAL_BYTES", 1)])
                .find(|k| k.0 == kind)
                .ok_or(format!("{kind}: not an F kind"))?
                .1;
            let e = seen.entry(kind).or_default();
            *e += 1;
            if *e > cap {
                return Err(format!("{kind}: more than {cap} slots"));
            }
            if !pinned
                .get(kind)
                .is_some_and(|v| v.iter().any(|c| c.meta == meta))
            {
                return Err(format!(
                    "{kind}: AIR variant {meta:?} outside the certificate"
                ));
            }
            if kind == "LOCAL_BYTES" && n != 16 {
                return Err("the closer is not at log 16".into());
            }
            cells += (meta.0 as u128) << n;
        }
        if cells > F_CERT_G {
            return Err(format!("{cells} raw cells over G"));
        }
        Ok(())
    }

    /// Piece 8b′.2: the integer F certificate (D-ROUTE2-PIECE8-astra, "A tighter F certificate").
    /// Metadata from the release AIRs of the three statements' frames (every F-kind instance, as a
    /// variant), every integer height the cell budget allows, host chunking on each stream. Scores in
    /// units of 1/G: `a·G + Σ_kind mult · max(0, max_n [f·G − a·w·2^n])`.
    #[test]
    #[ignore = "route-2 piece 8b'.2: needs CENSUS_ELF + CENSUS_FILES (slot-packed proofs)"]
    fn route2_piece8b2_f_certificate() {
        use crate::lfm::levels_file::BlockLevelsFile;
        use multilinear::gkr_lockstep::{GkrLadder, ladder_steps};
        use stark::multilinear_table::batched::ClassTables;
        use stark::multilinear_table::{ArgueShape, chunking};
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let buses = &crate::tables::local_bytes::LOCAL_BUSES;
        // A tree's halves across the double ladder: the most it adds to any taller bin.
        let lone = |iv: &[usize]| -> usize {
            ladder_steps(iv, GkrLadder::Double)
                .iter()
                .map(|s| s.halves())
                .sum()
        };
        let halves_of = |h: usize| {
            (h..=32)
                .map(|top| lone(&[top, h]) - lone(&[top]))
                .max()
                .unwrap_or(0)
        };
        let mut pinned: BTreeMap<String, Vec<FKindCert>> = BTreeMap::new();
        let mut stack = None;
        for path in std::env::var("CENSUS_FILES")
            .expect("CENSUS_FILES")
            .split(':')
        {
            let bytes = std::fs::read(path).expect("proof");
            let st = BlockLevelsFile::from_published(&bytes, None)
                .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
                .expect("decode")
                .1
                .statement;
            let frame =
                crate::block_whir::block_frame(st.view(), &elf, &opts, &format).expect("frame");
            let multilinear::whir_chain::ArgueFormat::Batched {
                bin_log_cells,
                pack,
                ..
            } = frame.config.format.argue
            else {
                panic!("batched")
            };
            assert_eq!(1u128 << bin_log_cells, F_CERT_C, "bin cap");
            stack = Some(frame.config.format.stack);
            let refs = frame.airs.air_refs();
            for (a, air) in refs.iter().enumerate() {
                let kind = kind_of(air.name());
                if !FINISH_LIST.iter().any(|k| k.0 == kind) && kind != "LOCAL_BYTES" {
                    continue;
                }
                let (w, v0) = frame.shapes[a];
                let heights: Vec<usize> = if kind == "LOCAL_BYTES" {
                    vec![16]
                } else {
                    (0..=30).filter(|&n| (w as u128) << n <= F_CERT_G).collect()
                };
                let mut meta = None;
                let mut units = Vec::new();
                for n in heights {
                    let layout = crate::multilinear_prove::layout_of(*air, w, n).expect("layout");
                    let s = layout.statement();
                    let ss = [s];
                    let (il, ig) = stark::multilinear_table::batched::split_by_class(
                        ss[0].interactions,
                        buses,
                    );
                    meta = Some((
                        w,
                        ss[0].kinds.len(),
                        ArgueShape::of(&ss[0]).degree,
                        ig.len(),
                        il.len(),
                    ));
                    let mut su: [StreamUnit; 2] = [None, None];
                    for (i, local) in [false, true].into_iter().enumerate() {
                        let split = ClassTables::split(&ss, buses, local);
                        if split.members.is_empty() {
                            continue;
                        }
                        let cs = split.statements(&ss).expect("class statements");
                        let shape = ArgueShape::of(&cs[0]);
                        let ch = chunking(&shape, pack);
                        let tv = shape.num_vars + ch.slot_vars;
                        su[i] = Some((
                            ch.count,
                            tv,
                            (ch.count as u128) << tv,
                            ch.combine_vars(),
                            ch.count * halves_of(tv),
                        ));
                    }
                    units.push((n, su));
                }
                let _ = v0;
                let cert = FKindCert {
                    meta: meta.expect("a height"),
                    units,
                };
                let e = pinned.entry(kind).or_default();
                if !e.contains(&cert) {
                    e.push(cert);
                }
            }
        }
        println!("R2P8B2 stack cap {:?}", stack);
        let mult = |k: &str| {
            FINISH_LIST
                .iter()
                .chain(&[("LOCAL_BYTES", 1)])
                .find(|x| x.0 == k)
                .map_or(0, |x| x.1) as u128
        };
        for k in FINISH_LIST.iter().map(|k| k.0).chain(["LOCAL_BYTES"]) {
            let v = pinned.get(k).map_or(0, Vec::len);
            println!(
                "R2P8B2 kind {k} x{} variants {v} meta {:?}",
                mult(k),
                pinned
                    .get(k)
                    .map(|v| v.iter().map(|c| c.meta).collect::<Vec<_>>())
            );
            assert!(v >= 1, "{k}: no release AIR seen");
        }
        // The additive bound for score f (in units of 1/G) at price a.
        let bound = |a: u128, f: &dyn Fn(usize, &[StreamUnit; 2]) -> u128| -> u128 {
            let mut total = a * F_CERT_G;
            for (k, variants) in &pinned {
                let mut best = 0u128;
                for c in variants {
                    for (n, su) in &c.units {
                        let cost = a * ((c.meta.0 as u128) << n);
                        best = best.max(f(*n, su).saturating_sub(cost));
                    }
                }
                total += mult(k) * best;
            }
            total
        };
        let g = F_CERT_G;
        let floor = |x: u128| x / g;
        let frac = |x: u128| x as f64 / g as f64;
        // Global bins: f = min(1, 2u/C) on the global stream.
        let gb = bound(16, &|_, su| match su[0] {
            Some((_, _, u, _, _)) => (2 * u * (g / F_CERT_C)).min(g),
            _ => 0,
        });
        let global_bins = floor(gb) + 1;
        let local_units: u128 = pinned
            .iter()
            .filter(|(_, v)| {
                v.iter()
                    .any(|c| c.units.iter().any(|(_, su)| su[1].is_some()))
            })
            .map(|(k, _)| mult(k))
            .sum();
        let trees = floor(bound(21, &|_, su| {
            su.iter().flatten().map(|u| u.0 as u128).sum::<u128>() * g
        }));
        let halves = floor(bound(630, &|_, su| {
            su.iter().flatten().map(|u| u.4 as u128).sum::<u128>() * g
        }));
        let combine = floor(bound(18, &|_, su| {
            su.iter().flatten().map(|u| u.3 as u128).sum::<u128>() * g
        }));
        let (mut tree_h, mut row_h) = (0usize, 0usize);
        for v in pinned.values() {
            for c in v {
                for (n, su) in &c.units {
                    row_h = row_h.max(*n);
                    for u in su.iter().flatten() {
                        tree_h = tree_h.max(u.1);
                    }
                }
            }
        }
        println!(
            "R2P8B2 global bin score {:.9} (a=16) -> global bins <= {global_bins}; local units {local_units} -> local bins <= {local_units}; trees <= {trees} halves <= {halves} combine draws <= {combine}; tree height <= {tree_h} row height <= {row_h}",
            frac(gb)
        );
        // Steps and rounds: for each even parent j, bins running it <= min(bin bound, tall units)
        // on each stream. Local tall units: the local kinds' multiplicities with a unit taller than j.
        let (mut steps, mut rounds) = (0u128, 0u128);
        let mut j = 0usize;
        while j < tree_h {
            // Global units with a tree taller than j: f = 1 for each, the additive bound at its best
            // price (for j >= 24 such a unit is at least C/2, so this is the bin score's own f).
            let mut best_g = global_bins;
            for a in [1u128, 2, 4, 8, 16, 32, 64] {
                let tall = bound(a, &|_, su| match su[0] {
                    Some((_, tv, ..)) if tv > j => g,
                    _ => 0,
                });
                best_g = best_g.min(floor(tall));
            }
            let tall_l: u128 = pinned
                .iter()
                .filter(|(_, v)| {
                    v.iter()
                        .any(|c| c.units.iter().any(|(_, su)| su[1].is_some_and(|u| u.1 > j)))
                })
                .map(|(k, _)| mult(k))
                .sum();
            let count = best_g + tall_l.min(local_units);
            println!(
                "R2P8B2 parent {j}: bins <= {best_g} global + {} local",
                tall_l.min(local_units)
            );
            steps += count;
            rounds += count * j as u128;
            j += 2;
        }
        let claims: u128 = FINISH_LIST.iter().map(|k| k.1 as u128).sum::<u128>() + local_units;
        let factors: u128 = pinned
            .iter()
            .map(|(k, v)| mult(k) * v.iter().map(|c| c.meta.1 as u128).max().unwrap_or(0))
            .sum();
        // The degree premise: the observed maximum over every admitted variant, at most the
        // certificate's literal (admission enforces it on every F member: `check_f_degrees`).
        let observed = pinned
            .values()
            .flat_map(|v| v.iter().map(|c| c.meta.2))
            .max()
            .expect("F kinds");
        println!("R2P8B2 F degree observed max {observed} (certificate {F_CERT_DMAX})");
        assert!(
            observed <= F_CERT_DMAX,
            "an F variant past the certificate's degree"
        );
        let dmax = F_CERT_DMAX as u128;
        let payloads =
            2 * trees + 5 * rounds + 4 * halves + 2 * claims + row_h as u128 * dmax + factors;
        let draws = 3 * steps + rounds + combine + 2 * row_h as u128 + 1;
        println!(
            "R2P8B2 steps {steps} rounds {rounds} claims {claims} factors {factors} -> payloads {payloads} draws {draws} (v0.3.1: 327 / 3,974 / 45,335 / 5,031)"
        );
        // The note's bounds, recomputed on the v0.3.1 statements (A2 pass 2, 51 statements): the
        // finish list gained BSWAP64 x1 and MEMW_W 5 -> 8, SHIFT 3 -> 4 (packer slot-full rule).
        // trees 109 -> 114, halves 2,173 -> 2,265, payloads 44,875 -> 45,335; the rest unchanged.
        let gate = global_bins <= 21
            && local_units <= 4
            && tree_h <= 28
            && row_h <= 26
            && trees <= 114
            && halves <= 2_265
            && combine <= 23
            && payloads <= 45_335
            && draws <= 5_031;
        println!(
            "R2P8B2 GATE certificate within the note's bounds: {}",
            if gate { "PASS" } else { "FAIL" }
        );
        // Premises: a certified layout is admitted; a variant, an over-budget layout, an extra slot,
        // a non-F kind and a moved closer are refused.
        let meta = |k: &str| pinned[k][0].meta;
        let ok: Vec<(&str, _, usize)> = vec![
            ("KECCAK_RND", meta("KECCAK_RND"), 16),
            ("LOCAL_BYTES", meta("LOCAL_BYTES"), 16),
            ("SHIFT", meta("SHIFT"), 20),
        ];
        assert_eq!(f_cert_admits(&ok, &pinned), Ok(()));
        let mut variant = ok.clone();
        variant[2].1.0 += 1;
        assert!(
            f_cert_admits(&variant, &pinned).is_err(),
            "a wider SHIFT variant"
        );
        let mut variant = ok.clone();
        variant[2].1.3 += 1;
        assert!(
            f_cert_admits(&variant, &pinned).is_err(),
            "an extra interaction"
        );
        let w = meta("SHIFT").0;
        let n_over = (0..40)
            .find(|&n| (w as u128) << n > F_CERT_G)
            .expect("height");
        let over = vec![("SHIFT", meta("SHIFT"), n_over)];
        assert!(f_cert_admits(&over, &pinned).is_err(), "over G");
        let four = vec![("KECCAK_RND", meta("KECCAK_RND"), 10); 4];
        assert!(
            f_cert_admits(&four, &pinned).is_err(),
            "a fourth KECCAK_RND"
        );
        assert!(
            f_cert_admits(&[("NOT_A_KIND", (1, 0, 2, 1, 0), 10)], &pinned).is_err(),
            "a kind outside FINISH_LIST"
        );
        let mut moved = ok.clone();
        moved[1].2 = 17;
        assert!(
            f_cert_admits(&moved, &pinned).is_err(),
            "the closer off log 16"
        );
        assert!(gate, "the F certificate exceeds the note's bounds");
    }

    #[test]
    fn route2_refusal_regression_nine_private_pages_fit_p() {
        use crate::lfm::route2_open::{carried_caps, opening_envelope};
        use crate::tables::{bitwise, decode, halt, keccak_rc, page_w, register, sha256_k};
        use stark::multilinear_table::global_layout;

        let kinds = [
            ("PAGE_W", 52, page_w::cols::NUM_COLUMNS, 15),
            // Keep the full column count while fitting the P group's single opening.
            ("PAGE_Z", 26, page_w::zero_cols::NUM_COLUMNS, 18),
            ("PAGE_P", 9, page_w::cols::NUM_COLUMNS, 19),
            ("DECODE", 1, decode::cols::NUM_COLUMNS, 21),
            ("BITWISE", 1, bitwise::cols::NUM_COLUMNS, 20),
            ("REGISTER", 1, register::inrow::cols::NUM_COLUMNS, 6),
            ("HALT", 1, halt::cols::NUM_COLUMNS, 0),
            ("KECCAK_RC", 1, keccak_rc::cols::NUM_COLUMNS, 5),
            ("SHA256_K", 1, sha256_k::WIDTH, 6),
        ];
        let mut tables: Vec<_> = kinds
            .into_iter()
            .flat_map(|(kind, count, width, vars)| std::iter::repeat_n((kind, width, vars), count))
            .enumerate()
            .map(|(air, (kind, width, vars))| Tab {
                air,
                kind: kind.to_string(),
                width,
                vars,
            })
            .collect();
        let plan = slot_pack(&tables).expect("nine private page tables fit the P slot list");
        let shapes: Vec<_> = plan.page.iter().map(|t| (t.width, t.vars)).collect();
        let cap = multilinear::whir_chain::StackVars::new(CAP).unwrap();
        let stack = global_layout(&shapes, cap).expect("a native P stack");
        let (heights, polys) = opening_envelope('P', false).unwrap();
        assert!(heights.contains(&stack.n_stack()) && polys.contains(&stack.num_polys()));

        let cols: Vec<_> = shapes.iter().map(|(width, _)| *width).collect();
        let column_budget = 643;
        assert_eq!(cols.iter().sum::<usize>(), column_budget);
        assert_eq!(
            carried_caps(&[Some('P')], &[cols]),
            Ok(vec![Some(column_budget)])
        );

        let mut extra = tables.iter().find(|t| t.kind == "PAGE_P").unwrap().clone();
        extra.air = tables.len();
        tables.push(extra);
        let err = slot_pack(&tables).expect_err("ten private page tables exceed the slot list");
        assert!(err.contains("page slot PAGE_P"), "{err}");
    }

    #[test]
    fn route2_wide_arithmetic_has_one_typed_finish_slot() {
        use crate::call_tables::ARITHMETIC_ROWS_PER_TABLE;
        use crate::lfm::{route2_descriptor, route2_phase_c};

        let kind = crate::tables::arith256_wide::NAME;
        let table = (kind.to_string(), 5);
        assert_eq!(class_of(std::slice::from_ref(&table), 1), Some('F'));
        assert_eq!(class_of(&[table.clone(), table], 1), None);
        let slots = route2_descriptor::slots_of("FW").expect("registered slot kinds");
        let wide_slots: Vec<char> = slots
            .into_iter()
            .filter_map(|(class, id)| (RECORD_KINDS[id as usize] == kind).then_some(class))
            .collect();
        assert_eq!(wide_slots, ['F']);
        assert_eq!(route2_phase_c::kind_degree(kind), Some(3));
        assert_eq!(
            route2_phase_c::kind_capacity(kind),
            Some(ARITHMETIC_ROWS_PER_TABLE.ilog2() as usize)
        );
    }

    #[test]
    fn a_kind_past_every_class_list_has_no_class() {
        let t = |k: &str, v: usize| (k.to_string(), v);
        assert_eq!(class_of(&vec![t("CPU", 21); 6], 4), Some('C'));
        assert_eq!(class_of(&vec![t("ECDAS", 17); 7], 4), Some('E'));
        assert_eq!(
            class_of(&[t("KECCAK_RND", 16), t("LOCAL_BYTES", 16)], 4),
            Some('K')
        );
        assert_eq!(class_of(&[t("MEMW_W", 21), t("SHIFT", 21)], 4), Some('W'));
        // KEY_VERSION 4: walk kinds below the walk's 4 polynomials keep the walk class (a walk group
        // the packer closes short), at 1, 2, 3 and 4 polynomials.
        for polys in 1..=MAXP {
            assert_eq!(
                class_of(&[t("MEMW_W", 21), t("SHIFT", 21)], polys),
                Some('W'),
                "{polys}"
            );
        }
        // One non-walk table makes it F; a walk kind past WALK_LIST makes it F.
        assert_eq!(
            class_of(&[t("MEMW_W", 21), t("SHIFT", 21), t("BRANCH", 20)], 3),
            Some('F')
        );
        let w_load8 = WALK_LIST.iter().find(|l| l.0 == "MEM_LOAD8").unwrap().1;
        assert_eq!(class_of(&vec![t("MEM_LOAD8", 16); w_load8], 3), Some('W'));
        // 2 LT at 3 polynomials: past the walk list (1), so F (the finish list holds 2).
        assert_eq!(class_of(&[t("LT", 19), t("LT", 18)], 3), Some('F'));
        // 2 LT: past the walk list (1), inside the finish list (2).
        assert_eq!(class_of(&[t("LT", 19), t("LT", 18)], 4), Some('F'));
        // 9 BYTEWISE: past the finish list (8), and no other class takes it.
        assert_eq!(class_of(&vec![t("BYTEWISE", 18); 9], 4), None);
        // A kind no list names.
        assert_eq!(class_of(&[t("NOT_A_KIND", 10)], 4), None);
    }

    /// The F certificate's cell budget is enforced at classification: a finish group over [`MAXP`]
    /// stack polynomials has no class, so `slot_schedule` refuses it and the packer labels it outside F,
    /// on both sides; at [`MAXP`] it is F.
    #[test]
    fn an_f_group_over_the_cell_budget_has_no_class() {
        let t = |k: &str, v: usize| (k.to_string(), v);
        // (One SHIFT at most MAXP polynomials is a walk group; two LT are past the walk list.)
        assert_eq!(class_of(&[t("SHIFT", 20)], 2), Some('W'));
        assert_eq!(class_of(&[t("LT", 19), t("LT", 18)], MAXP), Some('F'));
        assert_eq!(class_of(&[t("SHIFT", 26)], MAXP + 1), None);
        assert_eq!(class_of(&[t("LT", 19), t("LT", 18)], MAXP + 1), None);
        let cap = multilinear::whir_chain::StackVars::new(27).expect("cap");
        // SHIFT is 29 columns: 29 · 2^22 cells fit one 2^27 polynomial; 29 · 2^26 need 15.
        let small = labels_of_groups(&[vec![("SHIFT".to_string(), 29, 22)]], cap).expect("labels");
        assert_eq!(small, vec![class_label('W', 0).expect("label")]);
        let big = labels_of_groups(&[vec![("SHIFT".to_string(), 29, 26)]], cap).expect("labels");
        assert!(
            big[0] < 1 << CLASS_RANK_BITS,
            "no class: below the class labels"
        );
        // The certificate's G is exactly MAXP polynomials of the widest stack.
        assert_eq!(
            (MAXP as u128) << multilinear::whir_chain::StackVars::WIDEST,
            1u128 << 29
        );
    }

    /// The packer never cuts a group past its class list: a walk run of more MEM_LOAD8 than the walk
    /// list holds closes the walk group at the list's count (a W group below four polynomials since
    /// KEY_VERSION 4), and more BRANCH than the finish list holds open a second finish group. Every
    /// closed group has a class.
    #[test]
    fn the_packer_closes_a_group_when_its_kind_slots_are_full() {
        let mut s = SlotStream::new(CAP, MAXP);
        let mut groups: Vec<Vec<usize>> = Vec::new();
        // MEM_LOAD8 is 16 columns at 2^16 rows: small, so only the list can close the walk group.
        for id in 0..9 {
            groups.extend(s.place(id, "MEM_LOAD8", (16, 16), true));
        }
        // The rest: six BRANCH tables (finish list 4).
        for id in 9..15 {
            groups.extend(s.place(id, "BRANCH", (20, 16), false));
        }
        groups.extend(s.finish());
        let w_cap = class_list('W')
            .iter()
            .find(|l| l.0 == "MEM_LOAD8")
            .unwrap()
            .1;
        let f_cap = class_list('F').iter().find(|l| l.0 == "BRANCH").unwrap().1;
        for (class, kinds, polys) in &s.closed {
            let tables: Vec<(String, usize)> = kinds
                .iter()
                .flat_map(|(k, &n)| std::iter::repeat_n((k.clone(), 16usize), n))
                .collect();
            assert!(
                class_of(&tables, *polys).is_some(),
                "{class} {kinds:?} at {polys} polynomials has a class"
            );
            assert!(kinds.get("MEM_LOAD8").is_none_or(|&n| n <= w_cap));
            assert!(kinds.get("BRANCH").is_none_or(|&n| n <= f_cap));
        }
        let loads: usize = s
            .closed
            .iter()
            .map(|g| g.1.get("MEM_LOAD8").copied().unwrap_or(0))
            .sum();
        let branches: usize = s
            .closed
            .iter()
            .map(|g| g.1.get("BRANCH").copied().unwrap_or(0))
            .sum();
        assert_eq!((loads, branches), (9, 6), "every table placed once");
        assert!(
            s.closed.len() >= 3,
            "the lists cut the runs: {:?}",
            s.closed
        );
    }

    /// The pair prefix's short last K goes to the finish class table by table. Without the hold, the
    /// finish list's three KECCAK_RND slots close a finish group of KECCAK_RND tables alone, which
    /// (with its closer) classifies as a short K ahead of the terminal's last K: admission refuses
    /// it ("a K group before the last is not full", slot 3 absent). Under the hold every closed group
    /// holding a KECCAK_RND also holds another kind, so none classifies as K.
    #[test]
    fn the_prefix_short_k_never_forms_a_k_group_of_its_own() {
        let classes = |s: &SlotStream| -> Vec<(Option<char>, usize)> {
            s.closed
                .iter()
                .map(|(_, kinds, polys)| {
                    let mut tables: Vec<(String, usize)> = kinds
                        .iter()
                        .flat_map(|(k, &n)| std::iter::repeat_n((k.clone(), 16usize), n))
                        .collect();
                    let kr = kinds.get("KECCAK_RND").copied().unwrap_or(0);
                    if kr > 0 {
                        tables.push(("LOCAL_BYTES".to_string(), 16));
                    }
                    (class_of(&tables, *polys), kr)
                })
                .collect()
        };
        let run = |s: &mut SlotStream| {
            // The prefix's short last own K: four KECCAK_RND tables, before the rest begins.
            for id in 0..4 {
                s.place(id, "KECCAK_RND", (1480, 16), true);
            }
            // The rest: six BRANCH tables (finish list 4).
            for id in 4..10 {
                s.place(id, "BRANCH", (20, 16), false);
            }
            s.finish();
            let placed: usize = s.closed.iter().map(|g| g.1.values().sum::<usize>()).sum();
            assert_eq!(placed, 10, "every table placed once: {:?}", s.closed);
        };
        let mut plain = SlotStream::new(CAP, MAXP);
        run(&mut plain);
        assert!(
            classes(&plain).contains(&(Some('K'), 3)),
            "without the hold, three KECCAK_RND close as a K group: {:?}",
            plain.closed
        );
        let mut held = SlotStream::new(CAP, MAXP).holding_keccak();
        run(&mut held);
        let got = classes(&held);
        assert!(
            got.iter().all(|&(c, _)| c == Some('F')),
            "under the hold every group is F: {got:?} {:?}",
            held.closed
        );
        assert_eq!(got.iter().map(|g| g.1).sum::<usize>(), 4);
    }

    /// Labels sort into the canonical order: no class first, then K C W E F P, each class in close
    /// order; the order of the closes across classes does not move a label.
    #[test]
    fn labels_sort_into_the_canonical_order() {
        let label = |classes: &str| {
            let mut l = Labeler::default();
            classes
                .chars()
                .map(|c| l.label((c != '-').then_some(c)))
                .collect::<Vec<_>>()
        };
        let a = label("KCKCWCFEFP");
        let canon = canonical_order(&a);
        let mut sorted = [' '; 10];
        for (g, c) in "KCKCWCFEFP".chars().enumerate() {
            sorted[canon[g]] = c;
        }
        assert_eq!(sorted.iter().collect::<String>(), "KKCCCWEFFP");
        // The same groups closed in another order (C held back): each group's label is the same.
        let b = label("KKWEFFCCCP");
        let mut by_a: Vec<usize> = a.clone();
        by_a.sort();
        let mut by_b = b.clone();
        by_b.sort();
        assert_eq!(by_a, by_b);
        assert_eq!(class_label('K', 1), Some(a[2]));
        assert_eq!(label("-K-")[2], 1, "no class: rank among such groups");
    }
}

#[cfg(test)]
mod wclass_probe {
    use super::*;

    /// Plan-only probe (lever A, W class for short walk groups): per census statement, the groups a
    /// walk-kind group closed below [`MAXP`] polynomials would move from F to W.
    #[test]
    #[ignore = "plan probe: needs CENSUS_ELF + CENSUS_FILES"]
    fn route2_wclass_probe() {
        use crate::lfm::levels_file::BlockLevelsFile;
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let files = std::env::var("CENSUS_FILES").expect("CENSUS_FILES");
        let (mut with, mut total, mut moved_all) = (0usize, 0usize, 0usize);
        let mut hist: BTreeMap<usize, usize> = BTreeMap::new();
        let mut cols_old: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
        let mut cols_new: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
        let (mut w_cols_true, mut w_cols_moved) = (0usize, 0usize);
        for path in files.split(':') {
            let block = super::tests::block_of(path);
            let bytes = std::fs::read(path).expect("proof");
            let st = BlockLevelsFile::from_published(&bytes, None)
                .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
                .expect("decode")
                .1
                .statement;
            let mut frame = crate::block_whir::block_frame_laps(
                st.view(),
                elf.as_slice().into(),
                &opts,
                &format,
                None,
            )
            .expect("frame");
            total += 1;
            let tabs = frame_group_tables(&frame);
            {
                let mut at = 0usize;
                let mut gcols = Vec::new();
                for &size in &frame.sizes {
                    gcols.push(
                        frame.order[at..at + size]
                            .iter()
                            .map(|&a| frame.shapes[a].0)
                            .sum::<usize>(),
                    );
                    at += size;
                }
                let new: Vec<char> = tabs
                    .iter()
                    .enumerate()
                    .map(|(g, t)| class_of(t, frame.stack_layouts[g].num_polys()).unwrap_or('-'))
                    .collect();
                let old: Vec<char> = new
                    .iter()
                    .enumerate()
                    .map(|(g, &c)| {
                        if c == 'W' && frame.stack_layouts[g].num_polys() < MAXP {
                            'F'
                        } else {
                            c
                        }
                    })
                    .collect();
                for (g, &c) in new.iter().enumerate() {
                    if c == 'W' {
                        if old[g] == 'F' {
                            w_cols_moved = w_cols_moved.max(gcols[g]);
                        } else {
                            w_cols_true = w_cols_true.max(gcols[g]);
                        }
                    }
                }
                for (classes, cells) in [(&old, &mut cols_old), (&new, &mut cols_new)] {
                    let nf = classes.iter().filter(|&&c| c == 'F').count();
                    let mut pos = 0usize;
                    for (g, &c) in classes.iter().enumerate() {
                        if c == 'F' {
                            cells.entry((nf, pos)).or_default().push(gcols[g]);
                            pos += 1;
                        }
                    }
                }
            }
            let mut old_s = String::new();
            let mut moves = Vec::new();
            let mut has_e = false;
            for (g, t) in tabs.iter().enumerate() {
                let polys = frame.stack_layouts[g].num_polys();
                let old = match class_of(t, polys) {
                    Some('W') if polys < MAXP => 'F',
                    c => c.unwrap_or('-'),
                };
                old_s.push(old);
                has_e |= old == 'E';
                let walk = t.iter().all(|x| WALK_KINDS.contains(&x.0.as_str()));
                if old == 'F' && walk && polys < MAXP {
                    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
                    for x in t {
                        *counts.entry(x.0.as_str()).or_default() += 1;
                    }
                    let fits_w = counts.iter().all(|(k, &c)| {
                        class_list('W')
                            .iter()
                            .find(|l| l.0 == *k)
                            .is_some_and(|l| c <= l.1)
                    });
                    moves.push(format!(
                        "g{g} polys {polys} tables {} fitsW {fits_w} kinds {counts:?}",
                        t.len()
                    ));
                }
            }
            if !moves.is_empty() {
                with += 1;
            }
            // A statement of the old rule can hold a short walk group after an E group: its groups
            // put into today's canonical order (class rank, then statement order) for the counts.
            let bins = match crate::lfm::route2_counts::counted_bins(&frame, &format) {
                Ok(b) => b,
                Err(e) => {
                    println!("R2WC {block} reordered for the counts ({e})");
                    let classes = frame_classes(&frame);
                    let rank =
                        |c: Option<char>| c.and_then(|c| CLASS_ORDER.iter().position(|&k| k == c));
                    let mut perm: Vec<usize> = (0..frame.sizes.len()).collect();
                    perm.sort_by_key(|&g| rank(classes[g]));
                    let mut starts = Vec::new();
                    let mut at = 0usize;
                    for &sz in &frame.sizes {
                        starts.push(at);
                        at += sz;
                    }
                    let sizes: Vec<usize> = perm.iter().map(|&g| frame.sizes[g]).collect();
                    let order: Vec<usize> = perm
                        .iter()
                        .flat_map(|&g| frame.order[starts[g]..starts[g] + frame.sizes[g]].to_vec())
                        .collect();
                    let layouts: Vec<_> = perm
                        .iter()
                        .map(|&g| frame.stack_layouts[g].clone())
                        .collect();
                    frame.sizes = sizes;
                    frame.order = order;
                    frame.stack_layouts = layouts;
                    crate::lfm::route2_counts::counted_bins(&frame, &format).expect("bins")
                }
            };
            let w_steps = bins
                .iter()
                .filter(|b| b.class == 'W')
                .map(|b| b.steps.len())
                .max();
            if !moves.is_empty() {
                println!("R2WC {block} W ladder steps max {w_steps:?}");
            }
            moved_all += moves.len();
            *hist.entry(moves.len()).or_default() += 1;
            println!(
                "R2WC {block} classes {old_s} E {has_e} moves {}: {moves:?}",
                moves.len()
            );
        }
        println!(
            "R2WC SUMMARY statements {total} with a short walk group {with} groups {moved_all} per-statement {hist:?}"
        );
        // D7's tight F caps re-derived: per (F count, position) max + 25 % (ceil) where the cell
        // holds 5 samples or more, else the position's max over every F count + 25 %.
        for (name, cells) in [("old", &cols_old), ("new", &cols_new)] {
            let mut by_pos: BTreeMap<usize, usize> = BTreeMap::new();
            for (&(_, pos), v) in cells.iter() {
                let e = by_pos.entry(pos).or_default();
                *e = (*e).max(*v.iter().max().unwrap());
            }
            let up = |c: usize| (c * 5).div_ceil(4);
            println!(
                "R2WC TIGHT {name} BY_POS {:?}",
                by_pos.values().map(|&c| up(c)).collect::<Vec<_>>()
            );
            for (&(nf, pos), v) in cells.iter() {
                if v.len() >= 5 {
                    println!(
                        "R2WC TIGHT {name} ({nf}, {pos}) => {} samples {} max {}",
                        up(*v.iter().max().unwrap()),
                        v.len(),
                        v.iter().max().unwrap()
                    );
                }
            }
        }
        println!("R2WC W COLUMNS max true {w_cols_true} moved {w_cols_moved}");
        // The census rule, applied: the derived table must be the one in force (KEY_VERSION 4's
        // classes) and, from the version-3 classes, the version-3 table.
        let derive = |cells: &BTreeMap<(usize, usize), Vec<usize>>, nf: usize, pos: usize| {
            let up = |c: usize| (c * 5).div_ceil(4);
            match cells.get(&(nf, pos)) {
                Some(v) if v.len() >= 5 => up(*v.iter().max().unwrap()),
                _ => cells
                    .iter()
                    .filter(|(k, _)| k.1 == pos)
                    .flat_map(|(_, v)| v.iter().copied())
                    .max()
                    .map_or(10_240, up),
            }
        };
        let v3 = |nf: usize, pos: usize| -> usize {
            const BY_POS: [usize; 13] = [
                7_169, 9_622, 7_365, 5_735, 4_022, 3_567, 2_588, 1_944, 93, 1_663, 13, 13, 1_944,
            ];
            match (nf, pos) {
                (3, 0) => 5_690,
                (3, 1) => 9_622,
                (3, 2) => 5_903,
                (4, 0) => 334,
                (4, 1) => 7_133,
                (4, 2) => 7_365,
                (4, 3) => 5_735,
                _ => BY_POS.get(pos).copied().unwrap_or(10_240),
            }
        };
        for nf in 1..=16 {
            for pos in 0..nf {
                assert_eq!(
                    derive(&cols_new, nf, pos),
                    crate::lfm::route2_open::tight_f_column_cap(nf, pos),
                    "v4 ({nf}, {pos})"
                );
                assert_eq!(derive(&cols_old, nf, pos), v3(nf, pos), "v3 ({nf}, {pos})");
            }
        }
        println!("R2WC TIGHT tables equal the census rule (v3 and v4)");
    }
}

#[cfg(test)]
mod pair_label_tests {
    use super::*;

    /// A canonical class sequence of a pair: per class `n[X]` groups, the last `t[X]` owner 1, one P.
    fn classes_of(n: &[usize; 5]) -> Vec<Option<char>> {
        let mut out = Vec::new();
        for (x, &k) in SPLIT_CLASSES.iter().zip(n) {
            out.extend(std::iter::repeat_n(Some(*x), k));
        }
        out.push(Some('P'));
        out
    }

    /// The prover's labels: owner 0 labels its groups, then owner 1 its own (P owner 0), merged in label order.
    fn prover_labels(n: &[usize; 5], t: &[u8; 5]) -> Vec<usize> {
        let (mut a, mut b) = (OwnedLabeler::new(0), OwnedLabeler::new(1));
        let mut labels = Vec::new();
        for (x, (&k, &tk)) in SPLIT_CLASSES.iter().zip(n.iter().zip(t)) {
            for i in 0..k {
                let l = if i < k - usize::from(tk) {
                    &mut a
                } else {
                    &mut b
                };
                labels.push(l.label(Some(*x)).expect("label"));
            }
        }
        labels.push(b.label(Some('P')).expect("P"));
        labels.sort_unstable();
        labels
    }

    /// F3 / F5: for every tuple and split up to small maxima the labels are distinct and strictly
    /// increasing in canonical order, equal to the prover's, and the split is read back from them; no
    /// split gives today's labels.
    #[test]
    fn pair_labels_are_distinct_increasing_and_the_provers() {
        let ranges = [0..=3usize, 0..=4, 0..=3, 0..=2, 0..=3];
        let mut cases = 0;
        let mut n = [0usize; 5];
        let mut tuples = vec![];
        for k in ranges[0].clone() {
            for c in ranges[1].clone() {
                for w in ranges[2].clone() {
                    for e in ranges[3].clone() {
                        for f in ranges[4].clone() {
                            tuples.push([k, c, w, e, f]);
                        }
                    }
                }
            }
        }
        for tuple in tuples {
            n.copy_from_slice(&tuple);
            let classes = classes_of(&n);
            let mut today = Labeler::default();
            let plain: Vec<usize> = classes.iter().map(|&c| today.label(c)).collect();
            assert_eq!(split_labels(&classes, None).unwrap(), plain);
            let splits = n.iter().map(|&k| 0..=k as u8).fold(vec![vec![]], |acc, r| {
                acc.iter()
                    .flat_map(|p: &Vec<u8>| {
                        r.clone().map(move |v| {
                            let mut q = p.clone();
                            q.push(v);
                            q
                        })
                    })
                    .collect()
            });
            for t in splits {
                let t: Split = t.try_into().unwrap();
                if t == [0; 5] {
                    assert!(
                        split_labels(&classes, Some(&t)).is_err(),
                        "all-zero refused"
                    );
                    continue;
                }
                let labels = split_labels(&classes, Some(&t)).expect("labels");
                assert!(labels.windows(2).all(|p| p[0] < p[1]), "{n:?} {t:?}");
                assert_eq!(labels, prover_labels(&n, &t), "{n:?} {t:?}");
                assert_eq!(split_of_labels(&labels).unwrap(), Some(t));
                // The P group's label never moves.
                assert_eq!(*labels.last().unwrap(), class_label('P', 0).unwrap());
                cases += 1;
            }
        }
        assert!(cases > 1000, "{cases}");
    }

    /// F3: a count past the class's groups is refused by name; F5: owner 2 and rank 2^23 have no label.
    #[test]
    fn pair_split_and_owner_bounds_are_refused() {
        let classes = classes_of(&[2, 3, 1, 0, 1]);
        let e = split_labels(&classes, Some(&[0, 4, 0, 0, 0])).unwrap_err();
        assert!(e.contains("4 owner-1 groups of class C, of 3"), "{e}");
        assert!(split_labels(&classes, Some(&[0, 0, 0, 1, 0])).is_err());
        assert!(owned_class_label('C', 2, 0).is_none());
        assert!(owned_class_label('C', 1, 1 << OWNER_BIT).is_none());
        assert!(owned_class_label('P', 1, 0).is_none());
        assert_eq!(owned_class_label('K', 1, 0), Some((1 << 24) | (1 << 23)));
        // An unclassed group under a split is refused (its rank would alias across owners).
        let mut bad = classes.clone();
        bad[0] = None;
        assert!(split_labels(&bad, Some(&[1, 0, 0, 0, 0])).is_err());
        // The owner-bit mutant: dropping the bit makes two groups share a label.
        let labels = split_labels(&classes, Some(&[0, 1, 0, 0, 0])).unwrap();
        let dropped: std::collections::BTreeSet<usize> =
            labels.iter().map(|l| l & !(1 << OWNER_BIT)).collect();
        assert!(dropped.len() < labels.len());
    }
}
