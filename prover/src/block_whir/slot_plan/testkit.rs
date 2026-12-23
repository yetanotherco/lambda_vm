//! Test-only helpers of the parent module, kept out of its shipped code.

use super::*;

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

/// Route 2: the tuple's LAST K group, by POSITION (the one K group whose KECCAK_RND count is
/// data; every K group before it is full). ONE rule for every consumer: the routed groups, the
/// carried cap, the opening envelope and the leaf's flags (review R-ROUTE2-LASTK L2).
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
pub(crate) fn last_k(classes: &str) -> Option<usize> {
    last_k_by(classes.chars().map(Some))
}

/// [`last_k_by`] over a frame's per-group classes.
pub(crate) fn last_k_of(classes: &[Option<char>]) -> Option<usize> {
    last_k_by(classes.iter().copied())
}

pub(crate) fn tail_slots_per_group() -> usize {
    TAIL_SLOTS.iter().map(|s| s.1).sum::<usize>() + 1
}

pub(crate) fn page_slots_total() -> usize {
    PAGE_SLOTS.iter().map(|s| s.1).sum()
}

/// Split into full groups (nominal height only, first tables in statement order) and the rest.
/// LOCAL_BYTES is dropped (regenerated a sender group).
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

pub(super) fn full_committed(full: &BTreeMap<&'static str, usize>) -> u128 {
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
pub(super) enum Order {
    Height,
    Cells,
    Width,
}

pub(super) fn pack_tail_one(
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

pub(super) fn pack_tail(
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

/// Labels a pair owner's groups one after another, by class and owner ([`owned_class_label`]); a group no
/// class admits is refused (a pair statement has none: its rank would alias the other owner's).
/// Tests only: the pair's packer is gone; the verifier's [`split_labels`] is held to it.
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

/// Each statement group's commit-time label, the verifier's own: its class from its tables, its rank
/// among the earlier groups of that class in statement order.
/// With a pair's split record the labels are [`split_labels`]'; a split it refuses gives today's
/// labels here (which no proof under the split matches): [`l1_admit`] is the refusing entry.
pub(crate) fn frame_labels(frame: &crate::block_whir::BlockFrame) -> Vec<usize> {
    let classes = frame_classes(frame);
    split_labels(&classes, frame.split.as_ref())
        .or_else(|_| split_labels(&classes, None))
        .expect("labels without a split never fail")
}

/// The schedule of a statement's groups, recomputed by the host from what `block_frame` derived
/// (its exact partition over the ELF's and the runtime's pages, its stacks). Refuses a group no class
/// admits, a group not in canonical order (log heights non-increasing, a LOCAL_BYTES closer last), and a
/// kind past its class list.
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

/// ★ Route 2's statement rules (governance, D14; they were route-2 admission's until then): under
/// a governed format ([`route2_governs`]) the statement's groups must pass [`slot_schedule`]:
/// every group a class (an F over the cell budget has none), its members within the class's slot
/// multiplicities and in canonical order, the classes sorted `K* C* W* E* F* P` with exactly one
/// P, last; the F certificate's degree premise ([`check_f_degrees`]); no table reads a shifted row
/// (`l1_phase_c::check_no_shift`: the fixed entry has no claim reduction); the CPU tables in
/// record order are the CPU AIR order ([`check_cpu_record_order`], D10); the page bases
/// ([`check_page_bases`]); and D10's instance check (`whir_block::r2_admit_d10_instances`).
/// Returns the slot schedule. Every caller is governance or one of its parts (the ladder counts).
pub(crate) fn r2_statement_checks(
    frame: &crate::block_whir::BlockFrame,
    format: &crate::block_whir::BlockFormat,
) -> Result<SlotSchedule, String> {
    if !route2_governs(format) {
        return Err("route 2: the format is not route 2's".into());
    }
    let schedule = slot_schedule(frame)?;
    check_f_degrees(frame, &schedule.classes)?;
    crate::lfm::l1_phase_c::check_no_shift(frame)?;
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

/// [`page_base_admitted`] over every page table of the statement.
pub(crate) fn check_page_bases(frame: &crate::block_whir::BlockFrame) -> Result<(), String> {
    for t in &frame.page_tables {
        page_base_admitted(t.base).map_err(|e| format!("{}: {e}", t.name()))?;
    }
    Ok(())
}

/// The page base B1's aux word stands for under [`page_base_admitted`]: bits 12..43 from `aux`,
/// bits 44..63 copies of bit 43 (aux's bit 31).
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

/// The F certificate's degree premise at admission: every member of an F group has a batched-rule
/// degree at most [`F_CERT_DMAX`] at its stated height. (The cell premise is [`class_of`]'s
/// four-polynomial limit.)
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
pub(crate) fn today_committed(groups: &[Vec<(usize, usize)>]) -> u128 {
    groups.iter().map(|g| layout(g, None).2).sum()
}

impl Tab {
    pub(super) fn cells(&self) -> u128 {
        (self.width as u128) << self.vars
    }
}

impl SlotStream {
    /// The pair's prefix range: hold KECCAK_RND finish tables until a finish group with another kind
    /// can take them (see `hold_keccak`).
    pub(crate) fn holding_keccak(mut self) -> Self {
        self.hold_keccak = true;
        self
    }
}
