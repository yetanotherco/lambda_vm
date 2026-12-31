//! Test-only items of the design B host side: the per-leaf schedule, its flat evaluation and the reference.

use super::*;

pub(super) const CHIP_NAMES: [&str; NUM_CHIPS] = [
    "CONST", "BALU", "XALU", "SELECT", "BITDEC", "LANES", "HINT", "PUBLIC", "B3L", "MUX", "CAP",
    "CAP_READ", "B2L",
];

/// A gap's label: its scope's, then the sibling scope it follows (`^` at the start).
pub(super) fn gap_label(parent: &'static str, prev: &'static str) -> &'static str {
    static NAMES: Mutex<Option<HashMap<(&'static str, &'static str), &'static str>>> =
        Mutex::new(None);
    let mut g = NAMES.lock().unwrap();
    let map = g.get_or_insert_with(HashMap::new);
    if let Some(&n) = map.get(&(parent, prev)) {
        return n;
    }
    let n: &'static str = Box::leak(format!("{parent}>{prev}").into_boxed_str());
    map.insert((parent, prev), n);
    n
}

pub(crate) struct Schedule {
    pub(super) entries: Vec<Entry>,
    /// Rows per chip (the program's).
    pub(super) rows: [usize; NUM_CHIPS],
    /// Per segment: its body and its first row per chip (for the reference only).
    pub(crate) seg_body: Vec<u128>,
}

/// Scopes larger than this are always cut (never one body).
pub(super) const NODE_CAP: usize = 2_000_000;

pub(super) fn for_each_addr(instr: &mut Instr, f: &mut impl FnMut(&mut Addr)) {
    match instr {
        Instr::Const { out, .. } | Instr::Hint { out, .. } => f(out),
        Instr::BaseAlu { out, a, b, c, .. } | Instr::ExtAlu { out, a, b, c, .. } => {
            f(out);
            f(a);
            f(b);
            f(c);
        }
        Instr::Select {
            bit,
            out_l,
            out_r,
            in_l,
            in_r,
            ..
        } => {
            f(bit);
            f(out_l);
            f(out_r);
            f(in_l);
            f(in_r);
        }
        Instr::Mux {
            bit,
            out,
            in_l,
            in_r,
            ..
        } => {
            f(bit);
            f(out);
            f(in_l);
            f(in_r);
        }
        Instr::CapTable(t) => {
            t.nodes.iter_mut().for_each(&mut *f);
            f(&mut t.handle);
        }
        Instr::CapRead {
            handle, index, out, ..
        } => {
            f(handle);
            f(index);
            f(out);
        }
        Instr::BitDec {
            input,
            bits,
            halves,
        } => {
            f(input);
            bits.iter_mut().for_each(|(a, _)| f(a));
            if let Some(h) = halves {
                h.iter_mut().for_each(|(a, _)| f(a));
            }
        }
        Instr::Pack { lanes, out, .. } => {
            lanes.iter_mut().for_each(&mut *f);
            f(out);
        }
        Instr::Unpack { input, outs, .. } => {
            f(input);
            outs.iter_mut().for_each(&mut *f);
        }
        Instr::B3l(k) => {
            if let B3lCv::Words(w) = &mut k.cv {
                w.iter_mut().for_each(&mut *f);
            }
            match &mut k.block {
                B3lBlock::Lanes(w) => w.iter_mut().for_each(&mut *f),
                B3lBlock::Felts(w) => w.iter_mut().for_each(&mut *f),
            }
            k.outs.iter_mut().for_each(&mut *f);
            if let Some(rev) = &mut k.rev {
                rev.outs.iter_mut().for_each(&mut *f);
            }
        }
        Instr::B2l(k) => {
            if let B2lCv::Words(w) = &mut k.cv {
                w.iter_mut().for_each(&mut *f);
            }
            for half in &mut k.halves {
                match half {
                    B2lHalf::Lanes(w) => w.iter_mut().for_each(&mut *f),
                    B2lHalf::Felts(w) => w.iter_mut().for_each(&mut *f),
                }
            }
            // The data-counter mode's counter word is a read like any other.
            if let Some(c) = &mut k.ctr {
                f(c);
            }
            k.outs.iter_mut().for_each(&mut *f);
            if let Some((a, _)) = &mut k.tail {
                f(a);
            }
            if let Some(rev) = &mut k.rev {
                rev.outs.iter_mut().for_each(&mut *f);
            }
        }
        Instr::Public { addr, .. } => f(addr),
    }
}

/// Positional ROM: bodies ordered by (instructions, template bytes); one blake3 digest over
/// every body in that order: its position, the id it is stored under and its cells, then the
/// format constants a key carries (the canonical tier rule's, the release constant list). Also
/// the ids in positional order. The release build writes it into the ROM file
/// (`tests::save_rom`); the verifier's reader ([`verify::parse_rom`]) recomputes it.
pub(crate) fn rom_digest_of<'a>(
    bodies: impl Iterator<Item = (u128, &'a Body)>,
) -> ([u8; 32], Vec<u128>) {
    let ser = |b: &Body| -> Vec<u8> {
        // No label: a template seen first under two labels keeps the first thread's
        // (a race), so the label is a diagnostic, not ROM content.
        let mut v = Vec::with_capacity(b.cells() * 12 + 64);
        for c in 0..NUM_CHIPS {
            v.extend_from_slice(&b.rows[c].to_le_bytes());
            v.extend_from_slice(&(b.width[c] as u32).to_le_bytes());
            for (x, w) in b.cst[c].iter().zip(&b.word[c]) {
                v.extend_from_slice(&canon(x).to_le_bytes());
                v.extend_from_slice(&w.to_le_bytes());
            }
        }
        v.extend_from_slice(&b.n_words.to_le_bytes());
        v.extend_from_slice(&b.val0.to_le_bytes());
        v
    };
    let mut items: Vec<(u32, Vec<u8>, u128)> =
        bodies.map(|(h, b)| (b.n_instrs, ser(b), h)).collect();
    items.sort_by(|a, b| (a.0, &a.1).cmp(&(b.0, &b.1)));
    let mut hs = blake3::Hasher::new();
    hs.update(b"design-b release rom v2");
    hs.update(&(items.len() as u64).to_le_bytes());
    for (pos, it) in items.iter().enumerate() {
        hs.update(&(pos as u64).to_le_bytes());
        hs.update(&it.2.to_le_bytes());
        hs.update(&(it.1.len() as u64).to_le_bytes());
        hs.update(&it.1);
    }
    hs.update(&super::super::wlfm::canon_tiers::rule_digest());
    let release = super::super::l1_release::release_words();
    hs.update(&(release.len() as u64).to_le_bytes());
    for w in release.iter() {
        for x in w.iter() {
            hs.update(&canon(x).to_le_bytes());
        }
    }
    (
        *hs.finalize().as_bytes(),
        items.iter().map(|x| x.2).collect(),
    )
}

/// The schedule's segments tile the program: they start at instruction 0 and follow each other,
/// and their own write ranges (`[least, greatest]` address written) are disjoint, so two bodies
/// placed at their write bases never write one cell.
pub(crate) fn check_tiling(instrs: &[Instr], seg_lo: &[usize]) -> Result<(), String> {
    if seg_lo.first().is_some_and(|&l| l != 0) {
        return Err("the first segment does not start at instruction 0".into());
    }
    if let Some(w) = seg_lo.windows(2).find(|w| w[0] >= w[1]) {
        return Err(format!("segments at {} and {} out of order", w[0], w[1]));
    }
    let ends: Vec<usize> = seg_lo
        .iter()
        .skip(1)
        .copied()
        .chain(std::iter::once(instrs.len()))
        .collect();
    let mut spans: Vec<(u64, u64, usize)> = seg_lo
        .par_iter()
        .zip(ends.par_iter())
        .enumerate()
        .filter_map(|(k, (&lo, &hi))| {
            let mut tmp = Vec::new();
            let (mut a, mut b) = (u64::MAX, 0u64);
            for ins in &instrs[lo..hi] {
                tmp.clear();
                ins.writes_into(&mut tmp);
                for x in &tmp {
                    a = a.min(x.0);
                    b = b.max(x.0);
                }
            }
            (a <= b).then_some((a, b, k))
        })
        .collect();
    spans.sort_unstable();
    if let Some(w) = spans.windows(2).find(|w| w[1].0 <= w[0].1) {
        return Err(format!(
            "segments {} and {} write overlapping ranges [{}, {}] and [{}, {}]",
            w[0].2, w[1].2, w[0].0, w[0].1, w[1].0, w[1].1
        ));
    }
    Ok(())
}

pub(crate) struct Derived {
    pub(crate) sched: Schedule,
    pub(crate) instrs: Vec<Instr>,
    pub(crate) plan_s: f64,
    pub(crate) emit_s: f64,
    pub(crate) tpl_s: f64,
    pub(crate) segs: usize,
    pub(crate) words_total: u64,
    pub(crate) new_bodies: usize,
    pub(crate) new_instrs: u64,
    /// New bodies per scope label: (label, bodies, instructions), largest first.
    pub(crate) new_by: Vec<(&'static str, usize, u64)>,
    /// The largest new bodies: label, instructions, kinds.
    pub(crate) new_detail: Vec<String>,
    /// Per leaf, in program order: its body and its words (schedule v2 compares against it).
    pub(crate) per: Vec<(u128, Vec<u64>)>,
    /// Every body this block added to the ROM (its digest).
    pub(crate) new_ids: Vec<u128>,
}

/// Emits today's leaf of `statement` (production finish, multiplicities filled) with the census
/// scopes on.
pub(crate) fn emit(
    elf: &[u8],
    statement: &crate::block_whir::OwnedBlockStatement,
) -> Result<(Vec<Instr>, Vec<(usize, &'static str, bool)>, f64, f64), String> {
    use crate::block_whir::BlockFormat;
    let format = BlockFormat::DEFAULT;
    let presets = super::super::whir_block::verifier_presets(format);
    let opts = presets.base_options.clone();
    let t = Instant::now();
    let plan = super::super::levels::level_plan_with(
        elf.into(),
        &opts,
        &format,
        statement.view(),
        super::super::whir_block::PreparedRootsFrom::Commit,
        super::super::j2_tests::cap(),
        false,
    )?;
    let plan_s = t.elapsed().as_secs_f64();
    PREP_DUMP.with(|d| *d.borrow_mut() = prep_dump(&plan, statement, None));
    // The base proof's prepared (fixed) columns: what binding their roots costs the host.
    let split = super::super::whir_block::take_plan_split().unwrap_or_default();
    let names = plan.table_names();
    KINDS.with(|k| {
        let mut v: Vec<String> = names
            .iter()
            .map(|n| n.split('[').next().unwrap_or(n).to_string())
            .collect();
        v.sort();
        v.dedup();
        *k.borrow_mut() = v;
    });
    let (mut stacks, mut dec, mut pages, mut cells, mut dec_cells) =
        (0usize, 0usize, 0usize, 0u64, 0u64);
    let mut heights: HashMap<(String, usize, usize), usize> = HashMap::new();
    PREP_ROOTS.with(|r| {
        *r.borrow_mut() = plan
            .prepared()
            .iter()
            .flat_map(|p| p.roots.iter().map(|c| c.to_vec()))
            .collect()
    });
    for p in plan.prepared() {
        stacks += 1;
        for (i, &(_, air, prefix)) in p.tables.iter().enumerate() {
            let c = (1u64 << p.vars[i]) * prefix as u64;
            cells += c;
            let name = names.get(air).cloned().unwrap_or_default();
            if name.contains("DECODE") {
                dec += 1;
                dec_cells += c;
            } else {
                pages += 1;
            }
            *heights.entry((name, p.vars[i], prefix)).or_default() += 1;
        }
    }
    let mut hv: Vec<_> = heights.into_iter().collect();
    hv.sort();
    PREP.with(|x| {
        *x.borrow_mut() = format!(
            "base fixed columns {:.3}s (plan {plan_s:.3}s) | prepared stacks {stacks}, decode tables {dec} \
             ({dec_cells} cells), page tables {pages}, prepared cells {cells} | (air, vars, cols) x n: {}",
            split[2],
            hv.iter()
                .map(|((n, v, c), k)| format!("{n}/{v}/{c}x{k}"))
                .collect::<Vec<_>>()
                .join(" ")
        )
    });
    let t = Instant::now();
    let mut b = plan.closed_block_builder();
    if !b.uniform_literals() {
        return Err("today's leaf without the uniform literals".into());
    }
    hook::ON.with(|o| o.set(true));
    hook::N.with(|n| n.set(0));
    hook::MARKS.with(|m| m.borrow_mut().clear());
    hook::NOTES.with(|m| m.borrow_mut().clear());
    let r = plan.emit_closed_block_parts(&mut b, |_, _| Ok(()));
    hook::ON.with(|o| o.set(false));
    r?;
    let counted = hook::N.with(|n| n.get());
    let marks = hook::MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
    if counted != b.emitted() || b.instrs().len() != b.emitted() {
        return Err("census count differs from the emitted program".into());
    }
    // Production finish (the readers' one-output pass as the prover runs it), then the
    // multiplicity backfill exactly as `compiler::compile` does it.
    let source = b.finish();
    let mut instrs = source.instrs;
    let mut counts = source.read_counts;
    let mut written = vec![false; counts.len()];
    {
        let mut take = |addr: Addr| -> u64 {
            let slot = &mut written[addr.0 as usize];
            assert!(!*slot, "address {} written twice", addr.0);
            *slot = true;
            core::mem::take(&mut counts[addr.0 as usize])
        };
        for ins in &mut instrs {
            compiler::backfill(ins, &mut take);
        }
    }
    let emit_s = t.elapsed().as_secs_f64();
    Ok((instrs, marks, plan_s, emit_s))
}

/// `schedule_of`: the schedule (and the ROM bodies it uses, added to `rom`) of `statement`.
pub(crate) fn schedule_of(
    elf: &[u8],
    statement: &crate::block_whir::OwnedBlockStatement,
    rom: &Rom,
    mask: &[Vec<bool>; NUM_CHIPS],
    hier: bool,
) -> Result<Derived, String> {
    let (instrs, marks, plan_s, emit_s) = emit(elf, statement)?;
    let notes = hook::NOTES.with(|m| std::mem::take(&mut *m.borrow_mut()));
    LAST_NOTES.with(|l| {
        let mut v: Vec<String> = notes.iter().map(|n| n.1.clone()).collect();
        v.sort();
        v.dedup();
        *l.borrow_mut() = v;
    });
    let release_pos = release_mark(&marks)?;
    schedule_of_program_notes(
        instrs,
        &marks,
        release_pos,
        (plan_s, emit_s),
        rom,
        mask,
        hier,
        &notes,
    )
}

/// Design B release key, two cards: the schedules of a statement's range leaves under the leaf map
/// `map` (the two-card verifier's plan, `cluster_levels::cluster_plan_from`; each leaf in emission
/// order with its census scopes, as `cluster_levels::paged_leaf_digest` pages it), their bodies
/// added to `rom`, the plan's prepared roots in `PREP_ROOTS`, and a dump of its prepared stacks.
pub(crate) fn schedule_range_leaves(
    elf: &[u8],
    statement: &crate::block_whir::OwnedBlockStatement,
    map: &super::super::cluster_levels::LeafMap,
    rom: &Rom,
    mask: &[Vec<bool>; NUM_CHIPS],
) -> Result<(Vec<Derived>, String), String> {
    use crate::block_whir::BlockFormat;
    let format = BlockFormat::DEFAULT;
    let opts = super::super::proof::block_base_options_under(&format.zf);
    let plan = super::super::cluster_levels::cluster_plan_from(
        elf.into(),
        &opts,
        &format,
        statement.view(),
        super::super::whir_block::PreparedRootsFrom::Commit,
        Some(map),
    )?;
    let roots: Vec<Vec<u8>> = plan
        .prepared()
        .iter()
        .flat_map(|p| p.roots.iter().map(|c| c.to_vec()))
        .collect();
    let dump = prep_dump(&plan, statement, Some(map.as_bytes()));
    PREP_DUMP.with(|d| *d.borrow_mut() = dump.clone());
    let mut out = Vec::new();
    for leaf in 0..map.num_leaves() {
        let (program, census) = super::super::cluster_levels::range_leaf_census(&plan, leaf)?;
        let release_pos = release_mark(&census)?;
        hook::NOTES.with(|m| m.borrow_mut().clear());
        out.push(schedule_of_program_notes(
            program.instrs,
            &census,
            release_pos,
            (0.0, 0.0),
            rom,
            mask,
            true,
            &[],
        )?);
    }
    PREP_ROOTS.with(|r| *r.borrow_mut() = roots);
    Ok((out, dump))
}

/// A plan's prepared stacks: per stack its group (and leaf, under a map), its tables (name / vars
/// / prefix) and its roots' first bytes; then the statement's group count and the map.
pub(crate) fn prep_dump(
    plan: &super::super::whir_block::WhirBlockPlan,
    statement: &crate::block_whir::OwnedBlockStatement,
    map: Option<&[u8]>,
) -> String {
    let names = plan.table_names();
    let stacks: Vec<String> = plan
        .prepared()
        .iter()
        .map(|p| {
            let tabs: Vec<String> = p
                .tables
                .iter()
                .zip(&p.vars)
                .map(|(&(_, air, prefix), v)| {
                    format!(
                        "{}/{v}/{prefix}",
                        names.get(air).map_or("?", |n| n.as_str())
                    )
                })
                .collect();
            let roots: Vec<String> = p
                .roots
                .iter()
                .map(|c| c.iter().take(6).map(|b| format!("{b:02x}")).collect())
                .collect();
            format!(
                "g{}{} [{}] roots {}",
                p.group,
                map.map_or(String::new(), |m| format!("@L{}", m[p.group])),
                tabs.join(" "),
                roots.join(",")
            )
        })
        .collect();
    let leaves: String = map.map_or("-".into(), |m| {
        let mut v = vec![0usize; m.iter().map(|&x| x as usize + 1).max().unwrap_or(0)];
        for &x in m {
            v[x as usize] += 1;
        }
        format!("{v:?}")
    });
    let groups: Vec<String> = statement
        .groups
        .iter()
        .enumerate()
        .map(|(g, tabs)| {
            let t: Vec<String> = tabs
                .iter()
                .map(|&i| {
                    format!(
                        "{}/{}",
                        names.get(i as usize).map_or("?", |n| n.as_str()),
                        statement
                            .table_num_vars
                            .get(i as usize)
                            .copied()
                            .unwrap_or(255)
                    )
                })
                .collect();
            format!(
                "g{g}{}[{}]",
                map.map_or(String::new(), |m| format!("@L{}", m[g])),
                t.join(" ")
            )
        })
        .collect();
    format!(
        "groups {} map leaves {leaves} split {:?} | stacks {}: {} || GROUPS {}",
        statement.groups.len(),
        statement.split,
        stacks.len(),
        stacks.join(" | "),
        groups.join(" ")
    )
}

pub(super) fn release_mark(marks: &[(usize, &'static str, bool)]) -> Result<usize, String> {
    Ok(marks
        .iter()
        .find(|m| m.1 == "release_end")
        .map(|m| m.0)
        .ok_or("no release mark")?)
}

/// The schedule of an emitted program `instrs` cut by its census `marks`: the constants written
/// before `release_pos` are absolute (part of a body), every other outside read is a word.
/// `notes`: the emission's census notes (a report only).
#[allow(clippy::too_many_arguments)]
pub(super) fn schedule_of_program_notes(
    instrs: Vec<Instr>,
    marks: &[(usize, &'static str, bool)],
    release_pos: usize,
    (plan_s, emit_s): (f64, f64),
    rom: &Rom,
    mask: &[Vec<bool>; NUM_CHIPS],
    hier: bool,
    notes: &[(usize, String)],
) -> Result<Derived, String> {
    let note_at = |lo: usize| -> String {
        let k = notes.partition_point(|n| n.0 <= lo);
        if k == 0 {
            String::new()
        } else {
            format!(" <{}>", notes[k - 1].1)
        }
    };
    let t = Instant::now();
    let mut n_addr = 0u64;
    let mut tmp = Vec::new();
    for ins in &instrs {
        tmp.clear();
        ins.writes_into(&mut tmp);
        for a in &tmp {
            n_addr = n_addr.max(a.0 + 1);
        }
    }
    let mut absolute = vec![false; n_addr as usize];
    for ins in &instrs[..release_pos] {
        if let Instr::Const { out, .. } = ins {
            absolute[out.0 as usize] = true;
        }
    }
    // B3L / B2L rows before every instruction.
    let mut pre3 = Vec::with_capacity(instrs.len() + 1);
    let mut pre2 = Vec::with_capacity(instrs.len() + 1);
    let (mut b3, mut b2) = (0u32, 0u32);
    for ins in &instrs {
        pre3.push(b3);
        pre2.push(b2);
        match ins {
            Instr::B3l(_) => b3 += 1,
            Instr::B2l(_) => b2 += 1,
            _ => {}
        }
    }
    pre3.push(b3);
    pre2.push(b2);
    // Outside reads: grouping them by producer segment was measured to split bodies (576 -> 49,588
    // on 25481021: the offsets inside a producer vary per instance); a contiguous run is one word.
    // The scope tree.
    struct Node {
        lo: usize,
        hi: usize,
        label: &'static str,
        kids: Vec<usize>,
    }
    let mut nodes = vec![Node {
        lo: 0,
        hi: instrs.len(),
        label: "root",
        kids: Vec::new(),
    }];
    let mut stack = vec![0usize];
    for &(pos, label, enter) in marks {
        if enter {
            let id = nodes.len();
            nodes.push(Node {
                lo: pos,
                hi: pos,
                label,
                kids: Vec::new(),
            });
            let parent = *stack.last().unwrap();
            nodes[parent].kids.push(id);
            stack.push(id);
        } else {
            let id = stack.pop().ok_or("unbalanced scopes")?;
            nodes[id].hi = pos;
        }
    }
    let new = Mutex::new((0usize, 0u64));
    let new_by = Mutex::new(HashMap::<&'static str, (usize, u64)>::new());
    let new_detail = Mutex::new(Vec::<(u32, String)>::new());
    let new_ids = Mutex::new(Vec::<u128>::new());
    let der = |lo: usize, hi: usize, label: &'static str| {
        derive(
            &instrs[lo..hi],
            pre3[lo] as usize,
            pre2[lo] as usize,
            &absolute,
            mask,
            label,
        )
    };
    // A gap's runs of hints are cut one hint a leaf (a hint is a call: it advances the address
    // and the arena cursor by one); the rest of the gap stays one leaf per run.
    let gap = |lo: usize, hi: usize| -> Vec<(usize, usize, bool)> {
        let mut v = Vec::new();
        let mut i = lo;
        while i < hi {
            if matches!(instrs[i], Instr::Hint { .. }) {
                v.push((i, i + 1, true));
                i += 1;
            } else {
                let mut j = i + 1;
                while j < hi && !matches!(instrs[j], Instr::Hint { .. }) {
                    j += 1;
                }
                v.push((i, j, false));
                i = j;
            }
        }
        v
    };
    let leaf = |lo: usize, hi: usize, label: &'static str| -> (usize, u128, Vec<u64>) {
        let (h, words, body) = der(lo, hi, label);
        let mut r = rom.lock().unwrap();
        if !matches!(r.get(&h), Some(Some(_))) {
            let mut n = new.lock().unwrap();
            n.0 += 1;
            n.1 += body.n_instrs as u64;
            let mut nb = new_by.lock().unwrap();
            let e = nb.entry(label).or_default();
            e.0 += 1;
            e.1 += body.n_instrs as u64;
            new_detail.lock().unwrap().push((
                body.n_instrs,
                format!(
                    "{label}#{} [{}] words {} (outside {}, values {}) abs-reads {}{}",
                    body.n_instrs,
                    kinds(&instrs[lo..hi]),
                    body.n_words,
                    body.val0 - W_EXT0,
                    body.n_words - body.val0,
                    {
                        let mut v = Vec::new();
                        let mut n = 0usize;
                        for ins in &instrs[lo..hi] {
                            let mut i2 = ins.clone();
                            for_each_addr(&mut i2, &mut |x: &mut Addr| {
                                if x.0 == 0 || absolute.get(x.0 as usize).copied().unwrap_or(false)
                                {
                                    n += 1;
                                }
                            });
                        }
                        v.push(n);
                        v[0]
                    },
                    note_at(lo)
                ) + &if body.n_instrs <= 6 {
                    format!(" INSTRS {:?}", &instrs[lo..hi])
                } else {
                    String::new()
                },
            ));
            new_ids.lock().unwrap().push(h);
            r.insert(h, Some(Arc::new(body)));
        }
        (lo, h, words)
    };
    // Hierarchical: a scope whose whole template is known (seen before, in this block or an
    // earlier one) is one segment; otherwise it is registered and cut into its scopes and gaps.
    fn visit<'a>(
        id: usize,
        nodes: &[Node],
        hier: bool,
        rom: &Rom,
        der: &(dyn Fn(usize, usize, &'static str) -> (u128, Vec<u64>, Body) + Sync),
        leaf: &(dyn Fn(usize, usize, &'static str) -> (usize, u128, Vec<u64>) + Sync),
        gap: &(dyn Fn(usize, usize) -> Vec<(usize, usize, bool)> + Sync),
        new: &Mutex<(usize, u64)>,
        _p: std::marker::PhantomData<&'a ()>,
    ) -> Vec<(usize, u128, Vec<u64>)> {
        let gap_leaves = |lo: usize, hi: usize, label: &'static str| {
            gap(lo, hi)
                .into_iter()
                .map(|(a, z, h)| leaf(a, z, if h { "hint" } else { label }))
                .collect::<Vec<_>>()
        };
        let n = &nodes[id];
        if n.hi == n.lo {
            return Vec::new();
        }
        if n.kids.is_empty() {
            return vec![leaf(n.lo, n.hi, n.label)];
        }
        if hier && id != 0 && n.hi - n.lo <= NODE_CAP {
            let (h, words, body) = der(n.lo, n.hi, n.label);
            let mut r = rom.lock().unwrap();
            match r.get(&h) {
                Some(Some(_)) => return vec![(n.lo, h, words)],
                Some(None) => {
                    let mut c = new.lock().unwrap();
                    c.0 += 1;
                    c.1 += body.n_instrs as u64;
                    r.insert(h, Some(Arc::new(body)));
                    return vec![(n.lo, h, words)];
                }
                None => {
                    r.insert(h, None);
                }
            }
        }
        let kids: Vec<Vec<(usize, u128, Vec<u64>)>> = n
            .kids
            .par_iter()
            .map(|&k| {
                visit(
                    k,
                    nodes,
                    hier,
                    rom,
                    der,
                    leaf,
                    gap,
                    new,
                    std::marker::PhantomData,
                )
            })
            .collect();
        let mut out = Vec::new();
        let mut at = n.lo;
        let mut prev: &'static str = "^";
        for (&k, ko) in n.kids.iter().zip(kids) {
            let kn = &nodes[k];
            if kn.hi == kn.lo {
                continue;
            }
            if kn.lo > at {
                out.extend(gap_leaves(at, kn.lo, gap_label(n.label, prev)));
            }
            out.extend(ko);
            at = kn.hi;
            prev = kn.label;
        }
        if n.hi > at {
            out.extend(gap_leaves(at, n.hi, gap_label(n.label, prev)));
        }
        out
    }
    // Leaves: the innermost scopes and the gaps between them (no composite bodies: measured, a
    // composite body costs its cells at every point and most repeat only twice).
    let per: Vec<(usize, u128, Vec<u64>)> = visit(
        0,
        &nodes,
        false,
        rom,
        &der,
        &leaf,
        &gap,
        &new,
        std::marker::PhantomData,
    );
    debug_assert!(per.windows(2).all(|w| w[0].0 < w[1].0));
    let seg_lo: Vec<usize> = per.iter().map(|p| p.0).collect();
    check_tiling(&instrs, &seg_lo)?;
    let per: Vec<(u128, Vec<u64>)> = per.into_iter().map(|p| (p.1, p.2)).collect();
    let segs_n = per.len();
    // Each scope's leaf range and key (its leaves' bodies in order).
    let range = |lo: usize, hi: usize| {
        (
            seg_lo.partition_point(|&x| x < lo),
            seg_lo.partition_point(|&x| x < hi),
        )
    };
    let keyed: Vec<(usize, usize, u128)> = nodes
        .par_iter()
        .map(|n| {
            let (a, b) = range(n.lo, n.hi);
            let mut h = H2::new();
            for p in &per[a..b] {
                h.u(p.0 as u64);
                h.u((p.0 >> 64) as u64);
            }
            (a, b, h.fin())
        })
        .collect();
    // Entries. Hierarchical (transposed): a run of sibling scopes with one key is laid out position
    // by position, one entry per position over the run (count = run length, segment stride = the
    // scope's leaves); everything else is cut into runs of one body with affine words.
    let mut entries = Vec::new();
    let mut words_total = 0u64;
    let affine_runs = |idx: &[usize], seg_stride: usize, out: &mut Vec<Entry>, wt: &mut u64| {
        let mut i = 0usize;
        while i < idx.len() {
            let (h, w0) = &per[idx[i]];
            let mut count = 1usize;
            let mut stride: Vec<i64> = vec![0; w0.len()];
            if i + 1 < idx.len() && per[idx[i + 1]].0 == *h {
                let d: Vec<i64> = per[idx[i + 1]]
                    .1
                    .iter()
                    .zip(w0)
                    .map(|(b, a)| (*b as i64).wrapping_sub(*a as i64))
                    .collect();
                let fits = |q: usize, ws: &[u64]| {
                    ws.iter()
                        .zip(w0)
                        .zip(&d)
                        .all(|((b, a), d)| aff(*a, *b, *d, q as i64))
                };
                if fits(1, &per[idx[i + 1]].1) {
                    stride = d.clone();
                    count = 2;
                    while i + count < idx.len()
                        && per[idx[i + count]].0 == *h
                        && fits(count, &per[idx[i + count]].1)
                    {
                        count += 1;
                    }
                }
            }
            *wt += w0.len() as u64;
            out.push(Entry {
                body: *h,
                first_seg: idx[i],
                count: count as u32,
                seg_stride: if count > 1 { seg_stride as u32 } else { 1 },
                base: w0.clone(),
                stride,
            });
            i += count;
        }
    };
    if !hier {
        let all: Vec<usize> = (0..per.len()).collect();
        affine_runs(&all, 1, &mut entries, &mut words_total);
    } else {
        // Items of a scope: its child scopes and the leaves between them, in order.
        fn plan(
            id: usize,
            nodes: &[Node],
            keyed: &[(usize, usize, u128)],
            per: &[(u128, Vec<u64>)],
            affine_runs: &dyn Fn(&[usize], usize, &mut Vec<Entry>, &mut u64),
            out: &mut Vec<Entry>,
            wt: &mut u64,
        ) {
            let (a, b, _) = keyed[id];
            // (leaf lo, leaf hi, key, child scope)
            let mut items: Vec<(usize, usize, u128, Option<usize>)> = Vec::new();
            let mut at = a;
            for &k in &nodes[id].kids {
                let (ka, kb, kk) = keyed[k];
                if kb == ka {
                    continue;
                }
                for s in at..ka {
                    items.push((s, s + 1, per[s].0, None));
                }
                items.push((ka, kb, kk, Some(k)));
                at = kb;
            }
            for s in at..b {
                items.push((s, s + 1, per[s].0, None));
            }
            let mut i = 0usize;
            while i < items.len() {
                let (lo, hi, key, kid) = items[i];
                let n = hi - lo;
                let mut j = i + 1;
                while j < items.len() && items[j].2 == key && items[j].1 - items[j].0 == n {
                    j += 1;
                }
                let r = j - i;
                if r >= 2 && n > 1 {
                    for pos in 0..n {
                        let idx: Vec<usize> = (0..r).map(|q| lo + pos + q * n).collect();
                        affine_runs(&idx, n, out, wt);
                    }
                } else if r >= 2 {
                    let idx: Vec<usize> = (lo..lo + r).collect();
                    affine_runs(&idx, 1, out, wt);
                } else if let Some(k) = kid {
                    plan(k, nodes, keyed, per, affine_runs, out, wt);
                } else {
                    affine_runs(&[lo], 1, out, wt);
                }
                i = j;
            }
        }
        plan(
            0,
            &nodes,
            &keyed,
            &per,
            &affine_runs,
            &mut entries,
            &mut words_total,
        );
    }
    // Every segment in exactly one entry instance.
    {
        let mut seen = vec![false; per.len()];
        for e in &entries {
            for q in 0..e.count as usize {
                let s = e.first_seg + q * e.seg_stride as usize;
                if std::mem::replace(&mut seen[s], true) {
                    return Err(format!("segment {s} in two entries"));
                }
            }
        }
        if seen.iter().any(|x| !x) {
            return Err("a segment in no entry".into());
        }
    }
    let tpl_s = t.elapsed().as_secs_f64();
    let r = rom.lock().unwrap();
    let mut rows = [0usize; NUM_CHIPS];
    for e in &entries {
        let b = r[&e.body].as_ref().expect("a used body is held");
        for c in 0..NUM_CHIPS {
            rows[c] += b.rows[c] as usize * e.count as usize;
        }
    }
    drop(r);
    let (new_bodies, new_instrs) = *new.lock().unwrap();
    let mut new_by: Vec<(&'static str, usize, u64)> = new_by
        .into_inner()
        .unwrap()
        .into_iter()
        .map(|(l, (n, i))| (l, n, i))
        .collect();
    new_by.sort_by_key(|x| std::cmp::Reverse(x.2));
    let mut new_detail = new_detail.into_inner().unwrap();
    new_detail.sort_by_key(|x| std::cmp::Reverse(x.0));
    let new_detail: Vec<String> = new_detail.into_iter().take(8).map(|x| x.1).collect();
    Ok(Derived {
        sched: Schedule {
            entries,
            rows,
            seg_body: per.iter().map(|p| p.0).collect(),
        },
        per,
        instrs,
        plan_s,
        emit_s,
        tpl_s,
        segs: segs_n,
        words_total,
        new_bodies,
        new_instrs,
        new_by,
        new_detail,
        new_ids: new_ids.into_inner().unwrap(),
    })
}

/// Every chip's pages, largest first (each page aligned to its size).
pub(super) fn layout(entries: &[Entry], rom: &RomMap) -> Vec<Vec<Page>> {
    let bodies: Vec<&Body> = entries.iter().map(|e| &*rom[&e.body]).collect();
    (0..NUM_CHIPS)
        .into_par_iter()
        .map(|c| {
            // Largest first, stable: a bucket per page size.
            let mut buckets: Vec<Vec<Page>> = vec![Vec::new(); 64];
            for (ei, e) in entries.iter().enumerate() {
                let r = bodies[ei].rows[c] as usize;
                if r == 0 {
                    continue;
                }
                for (start, d) in bits_desc(r) {
                    for (q0, k) in bits_desc(e.count as usize) {
                        buckets[63 - (k + d)].push(Page {
                            e: ei as u32,
                            d: d as u8,
                            k: k as u8,
                            start: start as u32,
                            q0: q0 as u32,
                            offset: 0,
                        });
                    }
                }
            }
            let mut pages = Vec::with_capacity(buckets.iter().map(Vec::len).sum());
            let mut at = 0u64;
            for b in buckets {
                for mut p in b {
                    p.offset = at;
                    at += 1u64 << (p.k + p.d);
                    pages.push(p);
                }
            }
            pages
        })
        .collect()
}

pub(super) fn log2_ceil(n: usize) -> usize {
    n.max(2).next_power_of_two().trailing_zeros() as usize
}

pub(super) fn random_point(n: usize, seed: u64) -> Vec<FEE> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        FE::from(x)
    };
    (0..n)
        .map(|_| FEE::new(core::array::from_fn(|_| next())))
        .collect()
}

/// The reference: the real program's rows of chip `c`, placed by the true layout, at `r`.
pub(super) fn reference_chip(
    c: usize,
    real: &compiler::ColumnGroup,
    seg_first: &[usize],
    entries: &[Entry],
    pages: &[Page],
    r: &[FEE],
    mask: &[bool],
) -> Vec<FEE> {
    let eq = multilinear::eq::eq_evals(r);
    let w = real.width;
    pages
        .par_iter()
        .map(|p| {
            let e = &entries[p.e as usize];
            let mut out = vec![FEE::zero(); w];
            let rows_d = 1usize << p.d;
            for q in 0..(1usize << p.k) {
                let seg = e.first_seg + (p.q0 as usize + q) * e.seg_stride as usize;
                let base_row = seg_first[seg] + p.start as usize;
                for j in 0..rows_d {
                    let i = p.offset as usize + q * rows_d + j;
                    let row = base_row + j;
                    for col in 0..w {
                        if mask[col] {
                            continue;
                        }
                        let v = &real.data[row * w + col];
                        if *v != FE::zero() {
                            out[col] += v * &eq[i];
                        }
                    }
                }
            }
            let _ = c;
            out
        })
        .reduce(
            || vec![FEE::zero(); w],
            |mut x, y| {
                for (a, b) in x.iter_mut().zip(y) {
                    *a += b;
                }
                x
            },
        )
}

/// Piece 5 (the prover's side of the paged level 1): each chip's row order, `order[c][i]` = the
/// emission-order row the layout places at row `i` (pages instance-major, as `reference_chip` reads
/// them). Real rows only; padding rows stay where they are.
pub(crate) fn page_order(
    entries: &[Entry],
    rom: &RomMap,
    pages: &[Vec<Page>],
    seg_body: &[u128],
) -> Vec<Vec<u32>> {
    let mut seg_first: Vec<Vec<u32>> = (0..NUM_CHIPS)
        .map(|_| Vec::with_capacity(seg_body.len()))
        .collect();
    let mut at = [0u32; NUM_CHIPS];
    let mut last: Option<(u128, &Body)> = None;
    for h in seg_body {
        let b = match last {
            Some((lh, lb)) if lh == *h => lb,
            _ => {
                let b: &Body = &rom[h];
                last = Some((*h, b));
                b
            }
        };
        for c in 0..NUM_CHIPS {
            seg_first[c].push(at[c]);
            at[c] += b.rows[c];
        }
    }
    (0..NUM_CHIPS)
        .into_par_iter()
        .map(|c| {
            let mut order = vec![u32::MAX; at[c] as usize];
            // Pages are placed back to back in offset order: cut the order into one slice a page
            // and fill the pages in parallel.
            let mut slices: Vec<(&Page, &mut [u32])> = Vec::with_capacity(pages[c].len());
            let mut rest: &mut [u32] = &mut order;
            let mut next = 0u64;
            for p in &pages[c] {
                assert_eq!(p.offset, next, "pages back to back");
                let len = 1usize << (p.k + p.d);
                let (s, tail) = rest.split_at_mut(len);
                slices.push((p, s));
                rest = tail;
                next += len as u64;
            }
            slices.into_par_iter().with_min_len(64).for_each(|(p, s)| {
                let e = &entries[p.e as usize];
                let rows_d = 1usize << p.d;
                for q in 0..(1usize << p.k) {
                    let seg = e.first_seg + (p.q0 as usize + q) * e.seg_stride as usize;
                    let base = seg_first[c][seg] + p.start;
                    for (j, o) in s[q * rows_d..(q + 1) * rows_d].iter_mut().enumerate() {
                        *o = base + j as u32;
                    }
                }
            });
            order
        })
        .collect()
}

/// `group`'s columns with its real rows taken through `order` (the paged form of
/// `wlfm::group_columns_tiled_par`: tiles of rows, each tile writing its rows of every column),
/// zero padded to `padded_rows`.
pub(crate) fn columns_paged(group: &compiler::ColumnGroup, order: &[u32]) -> Vec<Vec<FE>> {
    const TILE: usize = 1 << 12;
    let (w, real, padded) = (group.width, order.len(), group.padded_rows);
    if w == 0 {
        return Vec::new();
    }
    let mut columns: Vec<Vec<FE>> = (0..w).map(|_| vec![FE::zero(); padded]).collect();
    let mut tiles: Vec<Vec<&mut [FE]>> = (0..real.div_ceil(TILE))
        .map(|_| Vec::with_capacity(w))
        .collect();
    for column in columns.iter_mut() {
        for (t, cells) in column[..real].chunks_mut(TILE).enumerate() {
            tiles[t].push(cells);
        }
    }
    tiles.into_par_iter().enumerate().for_each(|(t, mut outs)| {
        let rows = &order[t * TILE..((t + 1) * TILE).min(real)];
        for (i, &r) in rows.iter().enumerate() {
            let row = &group.data[r as usize * w..(r as usize + 1) * w];
            for (column, out) in outs.iter_mut().enumerate() {
                out[i] = row[column];
            }
        }
    });
    columns
}

/// The level-1 program as the PROVER builds it (production emission, the parallel compile, the
/// admission validator in emission order), with its walk and compile seconds.
pub(super) fn prover_program(
    elf: &[u8],
    statement: &crate::block_whir::OwnedBlockStatement,
) -> Result<(compiler::LfmProgram, f64, f64), String> {
    use crate::block_whir::BlockFormat;
    let format = BlockFormat::DEFAULT;
    let presets = super::super::whir_block::verifier_presets(format);
    let opts = presets.base_options.clone();
    let plan = super::super::levels::level_plan_with(
        elf.into(),
        &opts,
        &format,
        statement.view(),
        super::super::whir_block::PreparedRootsFrom::Commit,
        None,
        false,
    )?;
    let (program, _, (walk, compiled)) = plan.closed_block_program_marked_timed(true)?;
    super::super::validator::validate(&program).map_err(|e| format!("not admissible: {e:?}"))?;
    Ok((program, walk, compiled))
}

pub(super) fn vm_hwm_kb() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))
                .and_then(|l| l.split_whitespace().nth(1)?.parse().ok())
        })
        .unwrap_or(0)
}

pub(super) fn pct(v: &mut [f64], q: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if v.is_empty() {
        return 0.0;
    }
    v[((v.len() as f64 - 1.0) * q).round() as usize]
}

impl Body {
    /// A body known by its rows per chip only (the prover's page order reads nothing else).
    pub(crate) fn rows_only(rows: [u32; NUM_CHIPS]) -> Self {
        Self {
            rows,
            width: [0; NUM_CHIPS],
            cst: Default::default(),
            word: Default::default(),
            n_words: 0,
            val0: 0,
            #[cfg(test)]
            n_instrs: 0,
            #[cfg(test)]
            label: "",
            #[cfg(any(test, feature = "canon-tiers"))]
            nz: Default::default(),
        }
    }

    pub(crate) fn cells(&self) -> usize {
        self.cst.iter().map(|c| c.len()).sum()
    }
}

/// An instruction kind histogram of `seg` (a diagnostic of new bodies).
pub(super) fn kinds(seg: &[Instr]) -> String {
    let mut h: std::collections::BTreeMap<&'static str, usize> = Default::default();
    for i in seg {
        let k = match i {
            Instr::Const { .. } => "const",
            Instr::BaseAlu { .. } => "balu",
            Instr::ExtAlu { .. } => "xalu",
            Instr::Select { .. } => "sel",
            Instr::Mux { .. } => "mux",
            Instr::CapTable(_) => "cap",
            Instr::CapRead { .. } => "capr",
            Instr::BitDec { .. } => "bitdec",
            Instr::Hint { .. } => "hint",
            Instr::Pack { .. } => "pack",
            Instr::Unpack { .. } => "unpack",
            Instr::B3l(_) => "b3l",
            Instr::B2l(_) => "b2l",
            Instr::Public { .. } => "pub",
        };
        *h.entry(k).or_default() += 1;
    }
    h.iter()
        .map(|(k, n)| format!("{k}{n}"))
        .collect::<Vec<_>>()
        .join(",")
}

/// [`affine_runs`] of each stretch between the units and of each unit on its own (leaf indices of
/// the whole program): no entry crosses a unit edge, and those outside the units are EXACTLY each
/// stretch's affine runs, as [`page_order_v2`] pages them.
pub(crate) fn affine_runs_v2<T: Sync>(
    per: &[T],
    class: impl Fn(&T) -> u128 + Sync + Copy,
    words: impl Fn(&T) -> &[u64] + Sync + Copy,
    units: &[(usize, usize)],
) -> Result<Vec<Entry>, String> {
    let mut cuts: Vec<(usize, usize)> = Vec::with_capacity(2 * units.len() + 1);
    let mut at = 0usize;
    for &(lo, hi) in units {
        if lo < at || hi < lo || hi > per.len() {
            return Err(format!(
                "a unit ({lo}..{hi}) is not after the leaves before it"
            ));
        }
        cuts.push((at, lo));
        cuts.push((lo, hi));
        at = hi;
    }
    cuts.push((at, per.len()));
    let parts: Vec<Vec<Entry>> = cuts
        .par_iter()
        .map(|&(lo, hi)| {
            let mut es = affine_runs(&per[lo..hi], class, words);
            for e in &mut es {
                e.first_seg += lo;
            }
            es
        })
        .collect();
    Ok(parts.concat())
}
