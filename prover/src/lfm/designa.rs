//! Design A census (128, compression 4): the route-2 leaf's group bodies, every class, with
//! constants inside group bodies emitted fresh (never interned, [`LfmBuilder::set_fresh_consts`]).
//! Per class: are the repeats one affine body (`base + stride·i`) in every instruction column,
//! and is that body, frame-normalised, the same on every block (one ROM)?
//!
//! Box CPU only. Inputs in `TILED_P3_FIXTURES` (as tiled P3).

use super::*;

/// How constants inside group bodies are emitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Lits {
    /// Today's: one pool for the whole program.
    Today,
    /// Every constant a fresh row.
    Fresh,
    /// A pool per group body, keyed by call site and value.
    Site,
}

/// The tests' mode: `DESIGNA_LITS` = `fresh` or `site` (default).
fn lits_mode() -> Lits {
    match std::env::var("DESIGNA_LITS").as_deref() {
        Ok("fresh") => Lits::Fresh,
        Ok("today") => Lits::Today,
        _ => Lits::Site,
    }
}

/// The closed level-1 program of `plan`, part by part, constants inside group bodies as `lits`
/// says.
pub(super) fn emit_a(plan: &WhirBlockPlan, lits: Lits) -> Emitted {
    let classes: Vec<char> = plan
        .r2_classes()
        .map(|c| c.chars().collect())
        .unwrap_or_else(|| plan.leaf_classes_for_test());
    let mut b = plan.closed_block_builder();
    let mut parts = Vec::new();
    let (mut i, mut a) = (b.emitted(), b.next_addr());
    let mut g = 0usize;
    // Site mode also takes the group index into the transcript as a cell (`DESIGNA_INDEX=const`
    // keeps today's constant bytes).
    super::super::super::whir_block::designa_runtime_index::set(
        lits == Lits::Site && std::env::var("DESIGNA_INDEX").as_deref() != Ok("const"),
    );
    let t = Instant::now();
    let mut tp = Instant::now();
    plan.emit_closed_block_parts(&mut b, |b, part| {
        let class = match part {
            ClosedPart::Front => 'f',
            ClosedPart::Group { .. } => {
                g += 1;
                classes[g - 1]
            }
            ClosedPart::Tail => 't',
        };
        let (i1, a1) = (b.emitted(), b.next_addr());
        parts.push(Part {
            class,
            i0: i,
            i1,
            a0: a,
            a1,
            emit_s: tp.elapsed().as_secs_f64(),
        });
        tp = Instant::now();
        (i, a) = (i1, a1);
        match (lits, class) {
            (Lits::Today, _) | (_, 't') => {}
            (Lits::Fresh, 'f') => b.set_fresh_consts(true),
            (Lits::Fresh, _) if g == classes.len() => b.set_fresh_consts(false),
            (Lits::Fresh, _) => {}
            (Lits::Site, _) if g == classes.len() => b.set_site_consts(false),
            // After the front and after every group: a new body, a new pool.
            (Lits::Site, _) => b.set_site_consts(true),
        }
        Ok(())
    })
    .unwrap();
    super::super::super::whir_block::designa_runtime_index::set(false);
    let emit_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let program = compiler::compile(b.finish());
    let compile_s = t.elapsed().as_secs_f64();
    assert_eq!(program.instrs.len(), parts.last().unwrap().i1);
    Emitted {
        program,
        parts,
        emit_s,
        compile_s,
    }
}

/// One normalised cell of a body: `(tag, value, stride)`. Tags: 0 raw, 1 own address (relative
/// to the repeat's first address), 2 front address (relative to the front's first), 3 an earlier
/// group's address (value = offset in that group; the group's class in the high byte).
type Cell = (u8, u64, u64);

pub(super) struct Body {
    pub reps: usize,
    pub instrs: usize,
    pub frame: u64,
    /// Per chip: rows per repeat, width, cells (row-major) or `None` when rows differ.
    pub chips: Vec<Option<(usize, usize, Vec<Cell>)>>,
    pub nonaffine: usize,
    pub rows_differ: Vec<&'static str>,
}

fn canon(v: FE) -> u64 {
    GoldilocksField::canonical(v.value())
}

/// The body of `reps` (parts of one class key), normalised against `parts`.
fn body_of(program: &LfmProgram, parts: &[Part], reps: &[&Part]) -> Body {
    let r = reps.len();
    let frame = reps[0].a1 - reps[0].a0;
    // Lean-head counters relative to the first repeat.
    let mut firsts = Vec::new();
    let (mut b3, mut b2) = (0usize, 0usize);
    let mut at = reps[0].i0;
    for p in reps {
        for instr in &program.instrs[at..p.i0] {
            match instr {
                Instr::B3l(_) => b3 += 1,
                Instr::B2l(_) => b2 += 1,
                _ => {}
            }
        }
        at = p.i0;
        firsts.push((b3, b2));
    }
    let cols: Vec<compiler::LfmColumnGroups> = reps
        .par_iter()
        .zip(firsts.par_iter())
        .map(|(p, &(b3, b2))| {
            compiler::emit_rows(&program.instrs[p.i0..p.i1], b3, b2).take_groups()
        })
        .collect();
    let front = parts.iter().find(|p| p.class == 'f').unwrap();
    let earlier: Vec<&Part> = parts
        .iter()
        .filter(|p| p.class != 'f' && p.class != 't' && p.i1 <= reps[0].i0)
        .collect();
    let (a0, a1) = (reps[0].a0, reps[0].a1);
    let frames_equal = reps.iter().all(|p| p.a1 - p.a0 == frame);
    let mut chips = Vec::new();
    let mut nonaffine = 0usize;
    let mut rows_differ = Vec::new();
    for c in 0..NUM_CHIPS {
        let gs: Vec<&compiler::ColumnGroup> = cols.iter().map(|g| g.as_array()[c]).collect();
        let rows: Vec<usize> = gs.iter().map(|g| g.real_rows).collect();
        if rows.iter().any(|&x| x != rows[0]) {
            rows_differ.push(CHIP_NAMES[c]);
            chips.push(None);
            continue;
        }
        let width = gs[0].width;
        let n = rows[0] * width;
        let out: Vec<(Cell, bool)> = (0..n)
            .into_par_iter()
            .map(|x| {
                let v0 = canon(gs[0].data[x]);
                let s = if r >= 2 {
                    gs[1].data[x] - gs[0].data[x]
                } else {
                    FE::zero()
                };
                let mut affine = true;
                for (i, g) in gs.iter().enumerate().skip(2) {
                    if g.data[x] != gs[0].data[x] + s * FE::from(i as u64) {
                        affine = false;
                        break;
                    }
                }
                let s = canon(s);
                let own = v0 >= a0 && v0 < a1 && (r == 1 || (frames_equal && s == frame));
                let cell = if own {
                    (1u8, v0 - a0, s)
                } else if s == 0 && v0 >= front.a0 && v0 < front.a1 && v0 >= 1 << 10 {
                    (2u8, v0 - front.a0, s)
                } else if let Some(p) = (s == 0 && v0 >= 1 << 10)
                    .then(|| earlier.iter().find(|p| v0 >= p.a0 && v0 < p.a1))
                    .flatten()
                {
                    (3u8, ((p.class as u64) << 56) | (v0 - p.a0), s)
                } else {
                    (0u8, v0, s)
                };
                (cell, affine)
            })
            .collect();
        nonaffine += out.iter().filter(|(_, a)| !a).count();
        chips.push(Some((
            rows[0],
            width,
            out.into_iter().map(|(c, _)| c).collect(),
        )));
    }
    Body {
        reps: r,
        instrs: reps[0].i1 - reps[0].i0,
        frame,
        chips,
        nonaffine,
        rows_differ,
    }
}

fn body_digest(b: &Body) -> String {
    let mut h = blake3::Hasher::new();
    for (c, chip) in b.chips.iter().enumerate() {
        h.update(&(c as u64).to_le_bytes());
        match chip {
            None => {
                h.update(b"rows-differ");
            }
            Some((rows, width, cells)) => {
                h.update(&(*rows as u64).to_le_bytes());
                h.update(&(*width as u64).to_le_bytes());
                for (t, v, s) in cells {
                    h.update(&[*t]);
                    h.update(&v.to_le_bytes());
                    h.update(&s.to_le_bytes());
                }
            }
        }
    }
    h.finalize().to_hex()[..16].to_string()
}

fn rom_cells(b: &Body) -> usize {
    b.chips
        .iter()
        .flatten()
        .map(|(_, _, cells)| cells.iter().filter(|(_, v, s)| *v != 0 || *s != 0).count())
        .sum()
}

/// The class key of each part: the class char, `k` for the last K group; with
/// `DESIGNA_FIRST=1` the first repeat of a class that repeats is a body of its own (a digit).
pub(super) fn keys_of(parts: &[Part]) -> Vec<char> {
    let last_k = parts.iter().rposition(|p| p.class == 'K');
    let mut keys: Vec<char> = parts
        .iter()
        .enumerate()
        .map(|(i, p)| if Some(i) == last_k { 'k' } else { p.class })
        .collect();
    if std::env::var("DESIGNA_FIRST").as_deref() == Ok("1") {
        let firsts = ['K', 'C', 'W', 'E', 'F', 'P'];
        for (n, c) in firsts.iter().enumerate() {
            let at: Vec<usize> = (0..keys.len()).filter(|&i| keys[i] == *c).collect();
            if at.len() >= 2 {
                keys[at[0]] = char::from(b'0' + n as u8);
            }
        }
    }
    keys
}

#[test]
#[ignore = "design A census: needs TILED_P3_FIXTURES; box CPU only"]
fn designa_rom_census() {
    let blocks: Vec<u64> = std::env::var("DESIGNA_BLOCKS")
        .map(|s| s.split(',').map(|x| x.trim().parse().unwrap()).collect())
        .unwrap_or_else(|_| BLOCKS.to_vec());
    let mut all: Vec<(u64, Vec<(char, Body)>)> = Vec::new();
    for &height in &blocks {
        let t = Instant::now();
        let plan = plan_of(height);
        let plan_s = t.elapsed().as_secs_f64();
        assert!(plan.r2_classes().is_some(), "the route-2 leaf expected");
        let today = emit_a(&plan, Lits::Today);
        let fresh = emit_a(&plan, Lits::Fresh);
        eprintln!(
            "A EMIT {height}: fresh constants instrs {} ({:+.3} %)",
            fresh.program.instrs.len(),
            100.0 * (fresh.program.instrs.len() as f64 / today.program.instrs.len() as f64 - 1.0)
        );
        drop(fresh);
        let e = emit_a(&plan, lits_mode());
        let keys = keys_of(&e.parts);
        let tuple: String = keys.iter().collect();
        eprintln!(
            "A EMIT {height}: plan {plan_s:.2}s | today instrs {} (emit {:.2}s compile {:.2}s) | {:?} instrs {} ({:+.3} %, emit {:.2}s compile {:.2}s) | parts {tuple}",
            today.program.instrs.len(),
            today.emit_s,
            today.compile_s,
            lits_mode(),
            e.program.instrs.len(),
            100.0 * (e.program.instrs.len() as f64 / today.program.instrs.len() as f64 - 1.0),
            e.emit_s,
            e.compile_s,
        );
        let mut order: Vec<char> = Vec::new();
        for &k in &keys {
            if !order.contains(&k) {
                order.push(k);
            }
        }
        let mut bodies = Vec::new();
        for key in order {
            let reps: Vec<&Part> = e
                .parts
                .iter()
                .zip(&keys)
                .filter(|(_, k)| **k == key)
                .map(|(p, _)| p)
                .collect();
            let lens: Vec<usize> = reps.iter().map(|p| p.i1 - p.i0).collect();
            let frames: Vec<u64> = reps.iter().map(|p| p.a1 - p.a0).collect();
            let uniform =
                lens.iter().all(|&l| l == lens[0]) && frames.iter().all(|&f| f == frames[0]);
            let t = Instant::now();
            let body = body_of(&e.program, &e.parts, &reps);
            eprintln!(
                "A BODY {height} {key}: repeats {} instrs {:?} frames {:?} uniform {uniform} | nonaffine cells {} | rows differ on {:?} | ROM nonzero cells {} | digest {} ({:.2}s)",
                reps.len(),
                lens.iter().take(4).collect::<Vec<_>>(),
                frames.iter().take(4).collect::<Vec<_>>(),
                body.nonaffine,
                body.rows_differ,
                rom_cells(&body),
                body_digest(&body),
                t.elapsed().as_secs_f64()
            );
            bodies.push((key, body));
        }
        all.push((height, bodies));
    }
    // Cross-block: the same body on every block?
    let (h0, b0) = &all[0];
    let mut rom_total = 0usize;
    let mut one = true;
    let mut digests = Vec::new();
    for (key, body) in b0 {
        rom_total += rom_cells(body);
        let d0 = body_digest(body);
        let mut line = format!("A CROSS {key}: {h0} {d0} R{}", body.reps);
        for (h, bs) in &all[1..] {
            let Some((_, b)) = bs.iter().find(|(k, _)| k == key) else {
                line += &format!(" | {h} absent");
                continue;
            };
            let d = body_digest(b);
            if d != d0 {
                one = false;
            }
            line += &format!(" | {h} {d} R{}", b.reps);
            // Cell differences per chip.
            let mut diffs = Vec::new();
            for c in 0..NUM_CHIPS {
                match (&body.chips[c], &b.chips[c]) {
                    (Some((r0, w0, c0)), Some((r1, w1, c1))) => {
                        if r0 != r1 || w0 != w1 {
                            diffs.push(format!("{} rows {r0}/{r1}", CHIP_NAMES[c]));
                            continue;
                        }
                        let mut n = [0usize; 3];
                        let mut deltas: HashMap<(u8, u64), usize> = HashMap::new();
                        for (x, y) in c0.iter().zip(c1) {
                            if x == y {
                                continue;
                            }
                            if x.0 != y.0 {
                                n[0] += 1;
                            } else if x.2 != y.2 {
                                n[1] += 1;
                            } else {
                                n[2] += 1;
                                *deltas.entry((x.0, y.1.wrapping_sub(x.1))).or_default() += 1;
                            }
                        }
                        if n.iter().sum::<usize>() > 0 {
                            let mut top: Vec<_> = deltas.into_iter().collect();
                            top.sort_by_key(|x| std::cmp::Reverse(x.1));
                            let shown: Vec<String> = top
                                .iter()
                                .take(4)
                                .map(|((t, d), k)| format!("t{t}:{}:{k}", *d as i64))
                                .collect();
                            diffs.push(format!(
                                "{} tag {} stride {} base {} ({} deltas: {})",
                                CHIP_NAMES[c],
                                n[0],
                                n[1],
                                n[2],
                                top.len(),
                                shown.join(" ")
                            ));
                        }
                    }
                    (None, None) => {}
                    _ => diffs.push(format!("{} rows-differ on one side", CHIP_NAMES[c])),
                }
            }
            if !diffs.is_empty() {
                line += &format!(" [{}]", diffs.join("; "));
            }
        }
        digests.push(format!("{key}:{d0}"));
        eprintln!("{line}");
    }
    eprintln!(
        "A ROM: one ROM across {} blocks: {one} | ROM nonzero cells (block {h0}) {rom_total} | bodies {}",
        all.len(),
        digests.join(" ")
    );
}

/// Design A3, one ROM across tuples (feature 3): one repeat's cells with every FRONT read (an
/// address in the front's range, any stride) replaced by its IMPORT ordinal, the order in which the
/// body first reads that front cell (row-major, chip by chip). If the same class's body is then equal
/// across tuples, the cross-tuple stamp is the body plus a per-group import table (what the
/// symbolic front-cell map must produce from the new tuple's front). Returns per chip the normalised
/// cells and the import list (front offsets).
fn body_imports(
    program: &LfmProgram,
    parts: &[Part],
    rep: &Part,
) -> (Vec<Option<(usize, usize, Vec<Cell>)>>, Vec<u64>) {
    let (b3, b2) = program.instrs[..rep.i0]
        .iter()
        .fold((0usize, 0usize), |(x, y), i| match i {
            Instr::B3l(_) => (x + 1, y),
            Instr::B2l(_) => (x, y + 1),
            _ => (x, y),
        });
    let cols = compiler::emit_rows(&program.instrs[rep.i0..rep.i1], b3, b2).take_groups();
    let front = parts.iter().find(|p| p.class == 'f').unwrap();
    let earlier: Vec<&Part> = parts
        .iter()
        .filter(|p| p.class != 'f' && p.class != 't' && p.i1 <= rep.i0)
        .collect();
    let mut imports: Vec<u64> = Vec::new();
    let mut seen: HashMap<u64, u64> = HashMap::new();
    let mut chips = Vec::new();
    for c in 0..NUM_CHIPS {
        let g = cols.as_array()[c];
        let n = g.real_rows * g.width;
        let mut out = Vec::with_capacity(n);
        for x in 0..n {
            let v0 = canon(g.data[x]);
            let cell = if v0 >= rep.a0 && v0 < rep.a1 {
                (1u8, v0 - rep.a0, 0)
            } else if v0 >= front.a0 && v0 < front.a1 && v0 >= 1 << 10 {
                let k = *seen.entry(v0).or_insert_with(|| {
                    imports.push(v0 - front.a0);
                    imports.len() as u64 - 1
                });
                (2u8, k, 0)
            } else if let Some(p) = (v0 >= 1 << 10)
                .then(|| earlier.iter().find(|p| v0 >= p.a0 && v0 < p.a1))
                .flatten()
            {
                (3u8, ((p.class as u64) << 56) | (v0 - p.a0), 0)
            } else {
                (0u8, v0, 0)
            };
            out.push(cell);
        }
        chips.push(Some((g.real_rows, g.width, out)));
    }
    (chips, imports)
}

#[test]
#[ignore = "design A3 probe: needs TILED_P3_FIXTURES; box CPU only"]
fn designa_imports() {
    let blocks: Vec<u64> = std::env::var("DESIGNA_BLOCKS")
        .map(|s| s.split(',').map(|x| x.trim().parse().unwrap()).collect())
        .unwrap_or_else(|_| BLOCKS.to_vec());
    // Per block: per class key, the LAST repeat (an interior one where the class repeats) as
    // (instrs, frame, cells, imports).
    type One = (usize, u64, Vec<Option<(usize, usize, Vec<Cell>)>>, Vec<u64>);
    let mut all: Vec<(u64, Vec<(char, One)>)> = Vec::new();
    for &height in &blocks {
        let plan = plan_of(height);
        let _ = super::super::super::whir_block::stage_marks::take();
        let e = emit_a(&plan, Lits::Site);
        let marks = super::super::super::whir_block::stage_marks::take();
        let keys = keys_of(&e.parts);
        let front = e.parts.iter().find(|p| p.class == 'f').unwrap();
        // Feature 4: instructions per emission stage, per class key (summed over its repeats).
        {
            let mut by: HashMap<(char, &'static str), usize> = HashMap::new();
            for (p, k) in e.parts.iter().zip(&keys) {
                let mut cur = marks
                    .iter()
                    .filter(|(_, a)| *a <= p.i0)
                    .last()
                    .map_or("start", |(n, _)| *n);
                let mut at = p.i0;
                for (n, a) in marks.iter().filter(|(_, a)| *a > p.i0 && *a < p.i1) {
                    *by.entry((*k, cur)).or_default() += a - at;
                    (cur, at) = (n, *a);
                }
                *by.entry((*k, cur)).or_default() += p.i1 - at;
            }
            let total = e.program.instrs.len();
            let mut v: Vec<_> = by.into_iter().collect();
            v.sort_by_key(|x| std::cmp::Reverse(x.1));
            eprintln!(
                "A3 STAGES {height}: total {total} | {}",
                v.iter()
                    .take(24)
                    .map(|((k, n), c)| format!(
                        "{k}/{n} {c} ({:.1}%)",
                        100.0 * *c as f64 / total as f64
                    ))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
        eprintln!(
            "A3 TUPLE {height}: {} | front instrs {} addrs {}",
            keys.iter().collect::<String>(),
            front.i1 - front.i0,
            front.a1 - front.a0
        );
        let mut order: Vec<char> = Vec::new();
        for &k in &keys {
            if k != 'f' && k != 't' && !order.contains(&k) {
                order.push(k);
            }
        }
        let mut per = Vec::new();
        for key in order {
            let reps: Vec<&Part> = e
                .parts
                .iter()
                .zip(&keys)
                .filter(|(_, k)| **k == key)
                .map(|(p, _)| p)
                .collect();
            // Every repeat's import list, to see how they move within the tuple.
            let mut lists = Vec::new();
            for p in &reps {
                let (_, imp) = body_imports(&e.program, &e.parts, p);
                lists.push(imp);
            }
            let p = *reps.last().unwrap();
            let (cells, imports) = body_imports(&e.program, &e.parts, p);
            eprintln!(
                "A3 IMPORTS {height} {key}: repeats {} | imports per repeat {:?} | last repeat's first 12 front offsets {:?}",
                reps.len(),
                lists.iter().map(|l| l.len()).collect::<Vec<_>>(),
                imports.iter().take(12).collect::<Vec<_>>()
            );
            if reps.len() >= 2 {
                let (a, b) = (&lists[0], &lists[1]);
                let d: Vec<i64> = a
                    .iter()
                    .zip(b)
                    .map(|(x, y)| *y as i64 - *x as i64)
                    .collect();
                let mut h: HashMap<i64, usize> = HashMap::new();
                for x in &d {
                    *h.entry(*x).or_default() += 1;
                }
                let mut top: Vec<_> = h.into_iter().collect();
                top.sort_by_key(|x| std::cmp::Reverse(x.1));
                eprintln!(
                    "A3 IMPORTSTEP {height} {key}: repeat 1 - repeat 0 per import: {} distinct, top {:?}",
                    top.len(),
                    top.iter().take(6).collect::<Vec<_>>()
                );
            }
            per.push((key, (p.i1 - p.i0, p.a1 - p.a0, cells, imports)));
        }
        all.push((height, per));
    }
    let (h0, b0) = &all[0];
    for (key, (n0, f0, c0, i0)) in b0 {
        for (h, bs) in &all[1..] {
            let Some((_, (n1, f1, c1, i1))) = bs.iter().find(|(k, _)| k == key) else {
                eprintln!("A3 CROSS {key}: {h0} vs {h}: absent");
                continue;
            };
            let mut diff = [0usize; 4];
            let mut tagdiff = 0usize;
            let mut rows = Vec::new();
            for c in 0..NUM_CHIPS {
                match (&c0[c], &c1[c]) {
                    (Some((r0, w0, x0)), Some((r1, w1, x1))) if r0 == r1 && w0 == w1 => {
                        for (x, y) in x0.iter().zip(x1) {
                            if x == y {
                                continue;
                            }
                            if x.0 != y.0 {
                                tagdiff += 1;
                            } else {
                                diff[x.0 as usize] += 1;
                            }
                        }
                    }
                    (Some((r0, _, _)), Some((r1, _, _))) => {
                        rows.push(format!("{} {r0}/{r1}", CHIP_NAMES[c]))
                    }
                    _ => {}
                }
            }
            let same_imports = i0.len() == i1.len();
            let d: Vec<i64> = i0
                .iter()
                .zip(i1)
                .map(|(x, y)| *y as i64 - *x as i64)
                .collect();
            let mut h2: HashMap<i64, usize> = HashMap::new();
            for x in &d {
                *h2.entry(*x).or_default() += 1;
            }
            eprintln!(
                "A3 CROSS {key}: {h0} vs {h}: instrs {n0}/{n1} frame {f0}/{f1} | rows differ {:?} | cells differing after import ordinals: tag {tagdiff} raw {} own {} front {} earlier {} | imports {}/{} ({}) distinct import shifts {}",
                rows,
                diff[0],
                diff[1],
                diff[2],
                diff[3],
                i0.len(),
                i1.len(),
                if same_imports {
                    "same count"
                } else {
                    "COUNT DIFFERS"
                },
                h2.len()
            );
        }
    }
}

/// Design A3 probe, instruction level: a part's instructions with every ADDRESS field normalised
/// (own: offset in the part; front: import ordinal, the order the part first touches that front
/// address; an earlier group: its class and offset; else raw). Non-address fields stay raw.
fn norm_part(program: &LfmProgram, parts: &[Part], rep: &Part) -> (Vec<Instr>, Vec<u64>) {
    let front = parts.iter().find(|p| p.class == 'f').unwrap();
    let earlier: Vec<&Part> = parts
        .iter()
        .filter(|p| p.class != 'f' && p.class != 't' && p.i1 <= rep.i0)
        .collect();
    let mut imports: Vec<u64> = Vec::new();
    let mut seen: HashMap<u64, u64> = HashMap::new();
    let mut out = Vec::with_capacity(rep.i1 - rep.i0);
    // Probe 3: hint indices relative to the part's first hint index in that arena; cap tags
    // relative to the part's first cap tag.
    let mut hint_base: HashMap<u32, u32> = HashMap::new();
    let mut tag_base: Option<u32> = None;
    for i in &program.instrs[rep.i0..rep.i1] {
        let mut x = i.clone();
        match &mut x {
            Instr::Hint { arena, index, .. } => {
                let b = *hint_base.entry(*arena).or_insert(*index);
                *index = index.wrapping_sub(b);
            }
            Instr::CapTable(t) => {
                let b = *tag_base.get_or_insert(t.tag);
                t.tag = t.tag.wrapping_sub(b);
            }
            _ => {}
        }
        for_each_addr(&mut x, &mut |a: &mut Addr| {
            let v = a.0;
            a.0 = if v >= rep.a0 && v < rep.a1 {
                (1 << 62) | (v - rep.a0)
            } else if v >= front.a0 && v < front.a1 {
                let k = *seen.entry(v).or_insert_with(|| {
                    imports.push(v - front.a0);
                    imports.len() as u64 - 1
                });
                (2 << 62) | k
            } else if let Some(p) = earlier.iter().find(|p| v >= p.a0 && v < p.a1) {
                (3 << 62) | ((p.class as u64) << 40) | (v - p.a0)
            } else {
                v
            };
        });
        out.push(x);
    }
    (out, imports)
}

#[test]
#[ignore = "design A3 probe: needs TILED_P3_FIXTURES; box CPU only"]
fn designa_imports2() {
    let blocks: Vec<u64> = std::env::var("DESIGNA_BLOCKS")
        .map(|s| s.split(',').map(|x| x.trim().parse().unwrap()).collect())
        .unwrap_or_else(|_| BLOCKS.to_vec());
    // Per block, per class key: (first repeat, last repeat) normalised, with their imports.
    type Norm = (Vec<Instr>, Vec<u64>);
    let mut all: Vec<(u64, Vec<(char, Norm, Norm)>)> = Vec::new();
    for &height in &blocks {
        let plan = plan_of(height);
        let e = emit_a(&plan, Lits::Site);
        let keys = keys_of(&e.parts);
        let front = e.parts.iter().find(|p| p.class == 'f').unwrap();
        eprintln!(
            "A3N TUPLE {height}: {} | front instrs {} addrs {} (a0 {})",
            keys.iter().collect::<String>(),
            front.i1 - front.i0,
            front.a1 - front.a0,
            front.a0
        );
        let mut order: Vec<char> = Vec::new();
        for &k in &keys {
            if k != 'f' && k != 't' && !order.contains(&k) {
                order.push(k);
            }
        }
        let mut per = Vec::new();
        for key in order {
            let reps: Vec<&Part> = e
                .parts
                .iter()
                .zip(&keys)
                .filter(|(_, k)| **k == key)
                .map(|(p, _)| p)
                .collect();
            let first = norm_part(&e.program, &e.parts, reps[0]);
            let last = norm_part(&e.program, &e.parts, reps[reps.len() - 1]);
            eprintln!(
                "A3N IMPORTS {height} {key}: repeats {} | front addresses read: first repeat {}, last {} | last's first 10 offsets {:?}",
                reps.len(),
                first.1.len(),
                last.1.len(),
                last.1.iter().take(10).collect::<Vec<_>>()
            );
            per.push((key, first, last));
        }
        all.push((height, per));
    }
    let cmp = |a: &Norm, b: &Norm| -> String {
        if a.0.len() != b.0.len() {
            return format!("LENGTH {} vs {}", a.0.len(), b.0.len());
        }
        let diff: Vec<usize> = (0..a.0.len()).filter(|&j| a.0[j] != b.0[j]).collect();
        let mut kinds: HashMap<String, usize> = HashMap::new();
        for &j in &diff {
            let d = format!("{:?}", a.0[j]);
            let k: String = d.chars().take_while(|c| c.is_alphanumeric()).collect();
            *kinds.entry(k).or_default() += 1;
        }
        let mut kinds: Vec<_> = kinds.into_iter().collect();
        kinds.sort_by_key(|x| std::cmp::Reverse(x.1));
        let shown: Vec<String> = diff
            .iter()
            .take(3)
            .map(|&j| format!("@{j}: {} | {}", short(&a.0[j]), short(&b.0[j])))
            .collect();
        let mut h: HashMap<i64, usize> = HashMap::new();
        if a.1.len() == b.1.len() {
            for (x, y) in a.1.iter().zip(&b.1) {
                *h.entry(*y as i64 - *x as i64).or_default() += 1;
            }
        }
        let mut top: Vec<_> = h.into_iter().collect();
        top.sort_by_key(|x| std::cmp::Reverse(x.1));
        format!(
            "instrs {} differ {} by kind {:?} | imports {}/{} | import shifts {} distinct, top {:?} | {}",
            a.0.len(),
            diff.len(),
            kinds,
            a.1.len(),
            b.1.len(),
            top.len(),
            top.iter().take(8).collect::<Vec<_>>(),
            shown.join(" ;; ")
        )
    };
    let (h0, b0) = &all[0];
    for (key, f0, l0) in b0 {
        for (h, bs) in &all[1..] {
            let Some((_, f1, l1)) = bs.iter().find(|(k, _, _)| k == key) else {
                continue;
            };
            eprintln!("A3N CROSS first {key}: {h0} vs {h}: {}", cmp(f0, f1));
            eprintln!("A3N CROSS last {key}: {h0} vs {h}: {}", cmp(l0, l1));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Design A host check: every instruction column of the route-2 leaf (fresh constants) from the
// bodies (base + stride per cell) and the schedule (repeat counts), laid out in pages with NO
// padding: a body's rows in a chip are cut by the binary digits of its row count (row piece
// `2^p` from row `j0`), its repeats by the binary digits of its count (repeat piece `2^k` from
// `q0`); page (j0, p, q0, k) holds rows `(i, j)` at `offset + i·2^p + j`, pages largest first.

/// One body's chip: rows, width, per column the base (dense) and the stride (dense).
struct BodyChip {
    key: char,
    chip: usize,
    reps: usize,
    rows: usize,
    width: usize,
    base: Vec<Vec<FE>>,
    stride: Vec<Vec<FE>>,
    /// Per column, the nonzero strides `(row, stride)` (what the host reads).
    stride_sparse: Vec<Vec<(u32, FE)>>,
}

fn sparse(stride: &[Vec<FE>]) -> Vec<Vec<(u32, FE)>> {
    stride
        .iter()
        .map(|c| {
            c.iter()
                .enumerate()
                .filter(|(_, v)| **v != FE::zero())
                .map(|(j, v)| (j as u32, *v))
                .collect()
        })
        .collect()
}

#[derive(Clone, Copy, Debug)]
struct APage {
    bc: usize,
    j0: usize,
    p: usize,
    q0: usize,
    k: usize,
    offset: usize,
}

fn bits_of(x: usize) -> Vec<(usize, usize)> {
    // (start, log size), largest first.
    let mut v = Vec::new();
    let mut at = 0usize;
    for bit in (0..usize::BITS as usize).rev() {
        if x & (1 << bit) != 0 {
            v.push((at, bit));
            at += 1 << bit;
        }
    }
    v
}

fn a_layout(bcs: &[BodyChip], reps: &[usize], chip: usize) -> (Vec<APage>, usize) {
    let mut pages = Vec::new();
    for (i, bc) in bcs.iter().enumerate().filter(|(_, b)| b.chip == chip) {
        for (j0, p) in bits_of(bc.rows) {
            for (q0, k) in bits_of(reps[i]) {
                pages.push(APage {
                    bc: i,
                    j0,
                    p,
                    q0,
                    k,
                    offset: 0,
                });
            }
        }
    }
    pages.sort_by_key(|pg| std::cmp::Reverse(pg.p + pg.k));
    let mut at = 0usize;
    for pg in &mut pages {
        pg.offset = at;
        at += 1usize << (pg.p + pg.k);
    }
    (pages, at)
}

/// The host's value of every column of `chip` at `r`: per (body, row piece) the base and stride
/// sums at the low `p` coordinates, then per page O(width) work.
fn a_page_sum(
    bcs: &[BodyChip],
    reps: &[usize],
    pages: &[APage],
    r: &[FEE],
    width: usize,
) -> Vec<FEE> {
    let n = r.len();
    // Distinct (bc, j0, p): the piece sums.
    let mut pieces: Vec<(usize, usize, usize)> =
        pages.iter().map(|pg| (pg.bc, pg.j0, pg.p)).collect();
    pieces.sort_unstable();
    pieces.dedup();
    let mut eqs: HashMap<usize, Vec<FEE>> = HashMap::new();
    for &(_, _, p) in &pieces {
        eqs.entry(p)
            .or_insert_with(|| multilinear::eq::eq_evals(&r[n - p..]));
    }
    let work: Vec<(usize, usize)> = pieces
        .iter()
        .enumerate()
        .flat_map(|(i, &(bc, _, _))| (0..bcs[bc].width).map(move |col| (i, col)))
        .collect();
    let flat: Vec<(FEE, FEE)> = work
        .par_iter()
        .map(|&(i, col)| {
            let (bc, j0, p) = pieces[i];
            let b = &bcs[bc];
            let eq = &eqs[&p];
            let (mut sb, mut ss) = (FEE::zero(), FEE::zero());
            let base = &b.base[col][j0..j0 + (1 << p)];
            for j in 0..(1usize << p) {
                if base[j] != FE::zero() {
                    sb += &base[j] * &eq[j];
                }
            }
            for (j, v) in &b.stride_sparse[col] {
                let j = *j as usize;
                if j >= j0 && j < j0 + (1 << p) {
                    ss += v * &eq[j - j0];
                }
            }
            (sb, ss)
        })
        .collect();
    let mut sums: HashMap<(usize, usize, usize), Vec<(FEE, FEE)>> = HashMap::new();
    for (&(i, _), v) in work.iter().zip(flat) {
        sums.entry(pieces[i]).or_default().push(v);
    }
    let mut out = vec![FEE::zero(); width];
    for pg in pages {
        let b = &bcs[pg.bc];
        let h = n - pg.p - pg.k;
        let top = super::eq_bits(&r[..h], pg.offset >> (pg.p + pg.k));
        let mid = &r[h..h + pg.k];
        let mut index = FEE::from(pg.q0 as u64);
        let mut weight = FEE::one();
        for bit in mid.iter().rev() {
            index += &weight * bit;
            weight = &weight + &weight;
        }
        let _ = reps;
        let s = &sums[&(pg.bc, pg.j0, pg.p)];
        for (col, o) in out.iter_mut().enumerate().take(b.width) {
            let v = &s[col].0 + &s[col].1 * &index;
            *o += &top * &v;
        }
    }
    out
}

#[test]
#[ignore = "design A host check: needs TILED_P3_FIXTURES; box CPU only"]
fn designa_page_sum() {
    let blocks: Vec<u64> = std::env::var("DESIGNA_BLOCKS")
        .map(|s| s.split(',').map(|x| x.trim().parse().unwrap()).collect())
        .unwrap_or_else(|_| BLOCKS.to_vec());
    let pool12 = rayon::ThreadPoolBuilder::new()
        .num_threads(12)
        .build()
        .unwrap();
    let pool1 = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    for height in blocks {
        let plan = plan_of(height);
        let e = emit_a(&plan, lits_mode());
        let keys = keys_of(&e.parts);
        let mut order: Vec<char> = Vec::new();
        for &k in &keys {
            if !order.contains(&k) {
                order.push(k);
            }
        }
        // Every part's columns, absolute lean-head counters (the program's own).
        let ranges: Vec<(usize, usize)> = e.parts.iter().map(|p| (p.i0, p.i1)).collect();
        let t = Instant::now();
        let cols = super::range_columns(&e.program, &ranges);
        eprintln!(
            "A2 COLUMNS {height}: {} parts in {:.2}s",
            cols.len(),
            t.elapsed().as_secs_f64()
        );
        // The ROM of this block: per key, per chip, base (repeat 0) and stride (repeat 1 - 0).
        let mut bcs: Vec<BodyChip> = Vec::new();
        let mut members: Vec<Vec<usize>> = Vec::new();
        let mut nonaffine_total = 0usize;
        let mut rows_bad = Vec::new();
        for &key in &order {
            let idx: Vec<usize> = (0..keys.len()).filter(|&i| keys[i] == key).collect();
            for c in 0..NUM_CHIPS {
                let gs: Vec<&compiler::ColumnGroup> =
                    idx.iter().map(|&i| cols[i].as_array()[c]).collect();
                let rows = gs[0].real_rows;
                if rows == 0 && gs.iter().all(|g| g.real_rows == 0) {
                    continue;
                }
                if gs.iter().any(|g| g.real_rows != rows) {
                    rows_bad.push(format!("{key}:{}", CHIP_NAMES[c]));
                    continue;
                }
                let width = gs[0].width;
                let mut base = vec![vec![FE::zero(); rows]; width];
                let mut stride = vec![vec![FE::zero(); rows]; width];
                let mut nonaffine = 0usize;
                for j in 0..rows {
                    for col in 0..width {
                        let x = j * width + col;
                        let v0 = gs[0].data[x];
                        let s = if gs.len() >= 2 {
                            gs[1].data[x] - v0
                        } else {
                            FE::zero()
                        };
                        for (i, g) in gs.iter().enumerate().skip(2) {
                            if g.data[x] != v0 + s * FE::from(i as u64) {
                                nonaffine += 1;
                                break;
                            }
                        }
                        base[col][j] = v0;
                        stride[col][j] = s;
                    }
                }
                nonaffine_total += nonaffine;
                let stride_sparse = sparse(&stride);
                bcs.push(BodyChip {
                    key,
                    chip: c,
                    reps: idx.len(),
                    rows,
                    width,
                    base,
                    stride,
                    stride_sparse,
                });
                members.push(idx.clone());
            }
        }
        let reps: Vec<usize> = bcs.iter().map(|b| b.reps).collect();
        let rom_cells: usize = bcs
            .iter()
            .map(|b| {
                b.base
                    .iter()
                    .map(|c| c.iter().filter(|v| **v != FE::zero()).count())
                    .sum::<usize>()
                    + b.stride_sparse.iter().map(Vec::len).sum::<usize>()
            })
            .sum();
        // Per chip: layout, point, reference (the real rows placed in the page layout).
        let mut chips: Vec<Option<(Vec<FEE>, Vec<APage>, usize, Vec<FEE>)>> = Vec::new();
        let mut page_terms = 0usize;
        let mut real_rows = 0usize;
        let mut padded_rows = 0usize;
        let t = Instant::now();
        for c in 0..NUM_CHIPS {
            let (pages, total) = a_layout(&bcs, &reps, c);
            if pages.is_empty() {
                chips.push(None);
                continue;
            }
            page_terms += pages.len();
            real_rows += total;
            let n = total.next_power_of_two().max(4).trailing_zeros() as usize;
            padded_rows += 1usize << n;
            let width = bcs
                .iter()
                .filter(|b| b.chip == c)
                .map(|b| b.width)
                .max()
                .unwrap();
            let r = random_point(n, height ^ ((c as u64) << 20));
            let reference: Vec<FEE> = (0..width)
                .map(|col| {
                    let mut table = vec![FE::zero(); 1usize << n];
                    for pg in &pages {
                        let b = &bcs[pg.bc];
                        if col >= b.width {
                            continue;
                        }
                        for i in 0..(1usize << pg.k) {
                            let part = members[pg.bc][pg.q0 + i];
                            let g = cols[part].as_array()[c];
                            for j in 0..(1usize << pg.p) {
                                table[pg.offset + (i << pg.p) + j] =
                                    g.data[(pg.j0 + j) * b.width + col];
                            }
                        }
                    }
                    eval_base(&table, &r)
                })
                .collect();
            chips.push(Some((r, pages, width, reference)));
        }
        eprintln!(
            "A2 REFERENCE {height}: built in {:.2}s | rows {real_rows} padded {padded_rows} | today's chip rows {} padded {}",
            t.elapsed().as_secs_f64(),
            e.program
                .groups
                .as_array()
                .iter()
                .map(|g| g.real_rows)
                .sum::<usize>(),
            e.program
                .groups
                .as_array()
                .iter()
                .map(|g| g.real_rows.next_power_of_two().max(4))
                .sum::<usize>(),
        );
        let run = |bcs: &[BodyChip],
                   reps: &[usize],
                   chips: &[Option<(Vec<FEE>, Vec<APage>, usize, Vec<FEE>)>]|
         -> Vec<Option<Vec<FEE>>> {
            chips
                .iter()
                .map(|x| {
                    x.as_ref()
                        .map(|(r, pages, width, _)| a_page_sum(bcs, reps, pages, r, *width))
                })
                .collect()
        };
        let mut times = Vec::new();
        let mut values = Vec::new();
        for pool in [&pool12, &pool1, &pool12] {
            let t = Instant::now();
            values = pool.install(|| run(&bcs, &reps, &chips));
            times.push(t.elapsed().as_secs_f64() * 1e3);
        }
        let differ = |vals: &[Option<Vec<FEE>>]| -> (usize, usize) {
            let mut d = (0usize, 0usize);
            for (x, v) in chips.iter().zip(vals) {
                if let (Some((_, _, _, reference)), Some(v)) = (x, v) {
                    for (a, b) in reference.iter().zip(v) {
                        d.1 += 1;
                        if a != b {
                            d.0 += 1;
                        }
                    }
                }
            }
            d
        };
        let (bad, total) = differ(&values);
        eprintln!(
            "A2 PAGESUM {height}: {} of {total} columns equal | page sum 12 threads {:.2} ms (cold {:.2}), 1 thread {:.2} ms | page-terms {page_terms} | ROM nonzero cells {rom_cells} | bodies x chips {} | nonaffine cells {nonaffine_total} | rows differ {rows_bad:?}",
            total - bad,
            times[2],
            times[0],
            times[1],
            bcs.len()
        );
        // Faults.
        let k = bcs.iter().position(|b| b.key == 'K').unwrap_or(0);
        let mut faulty: Vec<BodyChip> = bcs
            .iter()
            .map(|b| BodyChip {
                key: b.key,
                chip: b.chip,
                reps: b.reps,
                rows: b.rows,
                width: b.width,
                base: b.base.clone(),
                stride: b.stride.clone(),
                stride_sparse: b.stride_sparse.clone(),
            })
            .collect();
        faulty[k].base[0][0] += FE::one();
        let v = pool12.install(|| run(&faulty, &reps, &chips));
        let (d, _) = differ(&v);
        eprintln!(
            "A2 FAULT {height} body-cell ({} {} col 0 row 0 +1): {d} columns differ -> {}",
            bcs[k].key,
            CHIP_NAMES[bcs[k].chip],
            if d > 0 { "REFUSED" } else { "ACCEPTED" }
        );
        let f = bcs.iter().position(|b| b.reps >= 2).unwrap_or(0);
        let mut reps2 = reps.clone();
        reps2[f] -= 1;
        let chips2: Vec<_> = chips
            .iter()
            .enumerate()
            .map(|(c, x)| {
                x.as_ref().map(|(r, _, w, reference)| {
                    (
                        r.clone(),
                        a_layout(&bcs, &reps2, c).0,
                        *w,
                        reference.clone(),
                    )
                })
            })
            .collect();
        let v = pool12.install(|| run(&bcs, &reps2, &chips2));
        let (d, _) = differ(&v);
        eprintln!(
            "A2 FAULT {height} count ({} {} repeats {} -> {}): {d} columns differ -> {}",
            bcs[f].key,
            CHIP_NAMES[bcs[f].chip],
            reps[f],
            reps2[f],
            if d > 0 { "REFUSED" } else { "ACCEPTED" }
        );
        let c = bcs[f].chip;
        let mut chips3 = chips.clone();
        if let Some((_, pages, _, _)) = chips3[c].as_mut() {
            let pg = pages.iter_mut().find(|pg| pg.bc == f).unwrap();
            pg.offset += 1usize << (pg.p + pg.k);
        }
        let v = pool12.install(|| run(&bcs, &reps, &chips3));
        let (d, _) = differ(&v);
        eprintln!(
            "A2 FAULT {height} page-base ({} {} first page +size): {d} columns differ -> {}",
            bcs[f].key,
            CHIP_NAMES[c],
            if d > 0 { "REFUSED" } else { "ACCEPTED" }
        );
    }
}

// ---------------------------------------------------------------------------------------------
// Design A diagnosis: where a class's repeats stop being one affine body, by emission stage.

fn lin_of(i: &Instr) -> (Instr, Vec<u64>) {
    let mut x = i.clone();
    let mut v = Vec::new();
    super::for_each_lin(&mut x, &mut |f| {
        v.push(*f);
        *f = 0;
    });
    // A constant's value is a column too: affine across repeats is fine.
    if let Instr::Const { value, .. } = &mut x {
        for lane in value.iter_mut() {
            v.push(canon(*lane));
            *lane = FE::zero();
        }
    }
    (x, v)
}

#[test]
#[ignore = "design A diagnosis: needs TILED_P3_FIXTURES; box CPU only"]
fn designa_diag() {
    let blocks: Vec<u64> = std::env::var("DESIGNA_BLOCKS")
        .map(|s| s.split(',').map(|x| x.trim().parse().unwrap()).collect())
        .unwrap_or_else(|_| vec![25481021]);
    for height in blocks {
        let plan = plan_of(height);
        let _ = super::super::super::whir_block::stage_marks::take();
        let e = emit_a(&plan, lits_mode());
        let marks = super::super::super::whir_block::stage_marks::take();
        let keys = keys_of(&e.parts);
        let stage_at = |idx: usize| -> String {
            match marks.iter().filter(|(_, a)| *a <= idx).last() {
                Some((n, a)) => format!("{n}+{}", idx - a),
                None => format!("?+{idx}"),
            }
        };
        let stage_name = |idx: usize| -> &'static str {
            marks
                .iter()
                .filter(|(_, a)| *a <= idx)
                .last()
                .map_or("?", |(n, _)| *n)
        };
        for key in ['C', 'F', 'K', 'W'] {
            let reps: Vec<&Part> = e
                .parts
                .iter()
                .zip(&keys)
                .filter(|(_, k)| **k == key)
                .map(|(p, _)| p)
                .collect();
            if reps.len() < 2 {
                continue;
            }
            let body = |p: &Part| &e.program.instrs[p.i0..p.i1];
            // First structural difference between repeat 0 and repeat 1.
            let (b0, b1) = (body(reps[0]), body(reps[1]));
            let first = (0..b0.len().min(b1.len())).find(|&j| lin_of(&b0[j]).0 != lin_of(&b1[j]).0);
            match first {
                Some(j) => {
                    eprintln!(
                        "A3 FIRSTDIFF {height} {key}: rep0 len {} rep1 len {} first structural difference at {j} ({})",
                        b0.len(),
                        b1.len(),
                        stage_at(reps[0].i0 + j)
                    );
                    for d in 0..3 {
                        if j + d < b0.len().min(b1.len()) {
                            eprintln!("A3   r0 {} | r1 {}", short(&b0[j + d]), short(&b1[j + d]));
                        }
                    }
                }
                None => eprintln!(
                    "A3 FIRSTDIFF {height} {key}: rep0 len {} rep1 len {}: no structural difference over the common length",
                    b0.len(),
                    b1.len()
                ),
            }
            // From the repeats of equal length (from repeat 1 when repeat 0 differs): per stage, the
            // instructions whose non-linear fields differ, and those whose linear fields are not affine.
            let base = if b0.len() == b1.len() { 0 } else { 1 };
            if reps.len() < base + 3 {
                continue;
            }
            let r0: Vec<(Instr, Vec<u64>)> = body(reps[base]).par_iter().map(lin_of).collect();
            let r1: Vec<(Instr, Vec<u64>)> = body(reps[base + 1]).par_iter().map(lin_of).collect();
            let mut hist: HashMap<(&'static str, &'static str), usize> = HashMap::new();
            let mut resid: Vec<HashMap<u64, usize>> = vec![HashMap::new(); reps.len()];
            let mut shown = 0usize;
            for m in (base + 2)..reps.len() {
                let rm = body(reps[m]);
                if rm.len() != r0.len() {
                    eprintln!(
                        "A3 {height} {key}: repeat {m} length {} != {}",
                        rm.len(),
                        r0.len()
                    );
                    continue;
                }
                let bad: Vec<(usize, &'static str)> = (0..rm.len())
                    .into_par_iter()
                    .filter_map(|j| {
                        let (x, v) = lin_of(&rm[j]);
                        if x != r0[j].0 {
                            return Some((j, "value"));
                        }
                        let k = (m - base) as u64;
                        let ok = v.len() == r0[j].1.len()
                            && v.iter().zip(&r0[j].1).zip(&r1[j].1).all(|((vm, v0), v1)| {
                                *vm == v0.wrapping_add(k.wrapping_mul(v1.wrapping_sub(*v0)))
                            });
                        (!ok).then_some((j, "address"))
                    })
                    .collect();
                for &(j, what) in &bad {
                    if what != "address" {
                        continue;
                    }
                    let (_, v) = lin_of(&rm[j]);
                    let k = (m - base) as u64;
                    for ((vm, v0), v1) in v.iter().zip(&r0[j].1).zip(&r1[j].1) {
                        let want = v0.wrapping_add(k.wrapping_mul(v1.wrapping_sub(*v0)));
                        if *vm != want {
                            *resid[m].entry(vm.wrapping_sub(want)).or_default() += 1;
                        }
                    }
                }
                for &(j, what) in &bad {
                    *hist
                        .entry((stage_name(reps[base].i0 + j), what))
                        .or_default() += 1;
                    if shown < 6 {
                        shown += 1;
                        eprintln!(
                            "A3   {key} rep{m} {what} at {j} ({}): r{base} {} | r{m} {}",
                            stage_at(reps[base].i0 + j),
                            short(&body(reps[base])[j]),
                            short(&rm[j])
                        );
                    }
                }
            }
            for (m, r) in resid.iter().enumerate() {
                if r.is_empty() {
                    continue;
                }
                let mut top: Vec<_> = r.iter().collect();
                top.sort_by_key(|x| std::cmp::Reverse(*x.1));
                eprintln!(
                    "A3 RESIDUAL {height} {key} rep{m}: {} non-affine fields, {} distinct residuals, top {}",
                    r.values().sum::<usize>(),
                    r.len(),
                    top.iter()
                        .take(5)
                        .map(|(d, n)| format!("{}:{n}", **d as i64))
                        .collect::<Vec<_>>()
                        .join(" ")
                );
            }
            let mut h: Vec<_> = hist.into_iter().collect();
            h.sort_by_key(|x| std::cmp::Reverse(x.1));
            eprintln!(
                "A3 NONAFFINE {height} {key} (repeats {}..{}): {}",
                base,
                reps.len(),
                h.iter()
                    .map(|((s, w), n)| format!("{s}/{w} {n}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
        // Front and tail: instruction counts per stage are block-shaped; print the front's stage marks.
        let front = e.parts.iter().find(|p| p.class == 'f').unwrap();
        let fm: Vec<String> = marks
            .iter()
            .filter(|(_, a)| *a < front.i1)
            .map(|(n, a)| format!("{n}@{a}"))
            .collect();
        eprintln!(
            "A3 FRONT {height}: instrs {} marks {fm:?}",
            front.i1 - front.i0
        );
    }
}

// ---------------------------------------------------------------------------------------------
// Design A's prover build: level 1 stamped from the bodies (repeat 0 and the per-repeat step of
// every linear field and constant value), against emitting it. Single-instance parts are copied.

fn set_lin(i: &Instr, vals: &[u64]) -> Instr {
    let mut x = i.clone();
    let mut it = vals.iter();
    super::for_each_lin(&mut x, &mut |f| *f = *it.next().unwrap());
    if let Instr::Const { value, .. } = &mut x {
        for lane in value.iter_mut() {
            *lane = FE::from(*it.next().unwrap());
        }
    }
    x
}

#[test]
#[ignore = "design A stamping: needs TILED_P3_FIXTURES; box CPU only"]
fn designa_stamp() {
    let blocks: Vec<u64> = std::env::var("DESIGNA_BLOCKS")
        .map(|s| s.split(',').map(|x| x.trim().parse().unwrap()).collect())
        .unwrap_or_else(|_| BLOCKS.to_vec());
    for height in blocks {
        let plan = plan_of(height);
        let e = emit_a(&plan, lits_mode());
        let keys = keys_of(&e.parts);
        // The ROM: per key, the first repeat as its own body, and the interior body: repeat 1's
        // instructions and per-instruction linear steps (repeat 2 - repeat 1).
        struct Rom {
            first: Vec<Instr>,
            r0: Vec<Instr>,
            v0: Vec<Vec<u64>>,
            step: Vec<Vec<u64>>,
        }
        let mut roms: HashMap<char, Rom> = HashMap::new();
        for k in keys.iter() {
            if roms.contains_key(k) {
                continue;
            }
            let reps: Vec<&Part> = e
                .parts
                .iter()
                .zip(&keys)
                .filter(|(_, kk)| *kk == k)
                .map(|(p, _)| p)
                .collect();
            let first = e.program.instrs[reps[0].i0..reps[0].i1].to_vec();
            // Interior from repeat 1 (two repeats or more); a single part is its own body.
            let reps: Vec<&Part> = if reps.len() >= 2 {
                reps[1..].to_vec()
            } else {
                reps
            };
            let p = reps[0];
            let r0 = e.program.instrs[p.i0..p.i1].to_vec();
            let l0: Vec<(Instr, Vec<u64>)> = r0.par_iter().map(lin_of).collect();
            let step: Vec<Vec<u64>> = if reps.len() >= 2 && reps[1].i1 - reps[1].i0 == r0.len() {
                let r1 = &e.program.instrs[reps[1].i0..reps[1].i1];
                r1.par_iter()
                    .zip(l0.par_iter())
                    .map(|(x, (_, v0))| {
                        let (_, v1) = lin_of(x);
                        v1.iter().zip(v0).map(|(a, b)| a.wrapping_sub(*b)).collect()
                    })
                    .collect()
            } else {
                l0.iter().map(|(_, v)| vec![0; v.len()]).collect()
            };
            roms.insert(
                *k,
                Rom {
                    first,
                    r0,
                    v0: l0.into_iter().map(|(_, v)| v).collect(),
                    step,
                },
            );
        }
        // Stamp every part: repeat m of key k = r0 with v0 + m * step (single parts: a copy).
        let mut ordinal: HashMap<char, u64> = HashMap::new();
        let jobs: Vec<(char, u64, &Part)> = keys
            .iter()
            .zip(&e.parts)
            .map(|(k, p)| {
                let m = ordinal.entry(*k).or_default();
                let out = (*k, *m, p);
                *m += 1;
                out
            })
            .collect();
        let t = Instant::now();
        let stamped: Vec<Vec<Instr>> = jobs
            .par_iter()
            .map(|(k, m, p)| {
                let rom = &roms[k];
                if *m == 0 {
                    return rom.first.clone();
                }
                let m = &(*m - 1);
                if rom.r0.len() != p.i1 - p.i0 {
                    return Vec::new();
                }
                rom.r0
                    .par_iter()
                    .zip(rom.v0.par_iter().zip(rom.step.par_iter()))
                    .map(|(i, (v0, st))| {
                        if *m == 0 || st.iter().all(|s| *s == 0) {
                            return i.clone();
                        }
                        let vals: Vec<u64> = v0
                            .iter()
                            .zip(st)
                            .map(|(a, s)| a.wrapping_add(m.wrapping_mul(*s)))
                            .collect();
                        set_lin(i, &vals)
                    })
                    .collect()
            })
            .collect();
        let stamp_s = t.elapsed().as_secs_f64();
        // Compare with the emitted parts.
        let mut report = Vec::new();
        let mut bad_total = 0usize;
        for ((k, m, p), s) in jobs.iter().zip(&stamped) {
            let real = &e.program.instrs[p.i0..p.i1];
            let bad = if s.len() != real.len() {
                real.len()
            } else {
                s.par_iter()
                    .zip(real.par_iter())
                    .filter(|(a, b)| {
                        // Multiplicities are the compiler's; compare the rest.
                        let (mut a, mut b) = ((*a).clone(), (*b).clone());
                        zero_mult(&mut a);
                        zero_mult(&mut b);
                        a != b
                    })
                    .count()
            };
            bad_total += bad;
            if bad > 0 {
                report.push(format!("{k}{m}:{bad}"));
            }
        }
        let n: usize = stamped.iter().map(Vec::len).sum();
        eprintln!(
            "A4 STAMP {height} {:?}: {n} instrs stamped in {:.1} ms (emitted in {:.2} s; the emission's compile {:.2} s) | instrs differing from the emitted program {bad_total} ({:.3} %) | by part {}",
            lits_mode(),
            stamp_s * 1e3,
            e.emit_s,
            e.compile_s,
            100.0 * bad_total as f64 / e.program.instrs.len() as f64,
            report
                .iter()
                .take(20)
                .cloned()
                .collect::<Vec<_>>()
                .join(" ")
        );
    }
}

fn zero_mult(i: &mut Instr) {
    match i {
        Instr::Const { mult, .. } | Instr::BaseAlu { mult, .. } | Instr::ExtAlu { mult, .. } => {
            *mult = 0
        }
        _ => {}
    }
}

/// Design A9 (cross-tuple store, step 1): over many tuples (`DESIGNA_BLOCKS`, fixed files as
/// `exact-<block>.bin`), every repeat of the classes in `DESIGNA_CLASSES` (default `KC`, `k` the
/// last K) normalised as [`norm_part`] does, compared with the class's first body seen (instrs
/// differing, by kind), and its import table cut into regions: a maximal run of import ordinals
/// whose shift against the reference body's imports is one value. One line per repeat with the
/// group index and the plan's `root_start` / `answer_start` of that group, to fit each region's base
/// as a function of the plan (what the cross-tuple stamp must compute without emitting).
#[test]
#[ignore = "design A9 probe: needs TILED_P3_FIXTURES; box CPU only"]
fn designa_fleet_imports() {
    let blocks: Vec<u64> = std::env::var("DESIGNA_BLOCKS")
        .map(|s| s.split(',').map(|x| x.trim().parse().unwrap()).collect())
        .unwrap_or_else(|_| BLOCKS.to_vec());
    let classes: Vec<char> = std::env::var("DESIGNA_CLASSES")
        .unwrap_or_else(|_| "KC".into())
        .chars()
        .collect();
    // Per class: the reference (block, group, normalised instrs, imports).
    let mut refs: HashMap<char, (u64, usize, Vec<Instr>, Vec<u64>)> = HashMap::new();
    for &height in &blocks {
        let plan = plan_of(height);
        let e = emit_a(&plan, Lits::Site);
        let keys = keys_of(&e.parts);
        let front = e.parts.iter().find(|p| p.class == 'f').unwrap();
        eprintln!(
            "A9X TUPLE {height}: {} | front instrs {} addrs {} | groups {}",
            keys.iter().collect::<String>(),
            front.i1 - front.i0,
            front.a1 - front.a0,
            plan.num_groups()
        );
        for (pi, (part, &key)) in e.parts.iter().zip(&keys).enumerate() {
            if !classes.contains(&key) {
                continue;
            }
            let g = pi - 1;
            let (norm, imports) = norm_part(&e.program, &e.parts, part);
            let (rb, rg, r_norm, r_imp) = refs
                .entry(key)
                .or_insert_with(|| (height, g, norm.clone(), imports.clone()));
            let (rb, rg) = (*rb, *rg);
            let line = if norm.len() != r_norm.len() {
                format!("LENGTH {} vs {}", norm.len(), r_norm.len())
            } else {
                let mut kinds: HashMap<String, usize> = HashMap::new();
                let mut first: Vec<String> = Vec::new();
                for j in 0..norm.len() {
                    if norm[j] != r_norm[j] {
                        let d = format!("{:?}", norm[j]);
                        let k: String = d.chars().take_while(|c| c.is_alphanumeric()).collect();
                        *kinds.entry(k).or_default() += 1;
                        if first.len() < 2 {
                            first.push(format!(
                                "@{j}: {} | ref {}",
                                short(&norm[j]),
                                short(&r_norm[j])
                            ));
                        }
                    }
                }
                let mut kinds: Vec<_> = kinds.into_iter().collect();
                kinds.sort();
                format!("differ {kinds:?} {}", first.join(" ;; "))
            };
            // Regions: runs of import ordinals with one shift against the reference.
            let regions = if imports.len() == r_imp.len() {
                let mut out: Vec<(usize, usize, i64)> = Vec::new();
                for (k, (x, y)) in imports.iter().zip(r_imp.iter()).enumerate() {
                    let s = *x as i64 - *y as i64;
                    match out.last_mut() {
                        Some((_, n, s0)) if *s0 == s => *n += 1,
                        _ => out.push((k, 1, s)),
                    }
                }
                out.iter()
                    .map(|(k, n, s)| format!("{k}+{n}:{s}"))
                    .collect::<Vec<_>>()
                    .join(" ")
            } else {
                format!("IMPORTS {} vs {}", imports.len(), r_imp.len())
            };
            eprintln!(
                "A9X PART {height} g {g} {key} | instrs {} | vs {rb} g {rg}: {line} | own a0-front.a1 {} | \
                 root_start {} answer_start {} | ref root_start/answer_start of its group n/a | imports {} \
                 first {:?} | regions {regions}",
                norm.len(),
                part.a0 - front.a1,
                plan.root_start(g),
                plan.answer_start(g),
                imports.len(),
                imports.iter().take(6).collect::<Vec<_>>()
            );
        }
    }
}

/// Design A9 (cross-tuple store, step 2): can a class body's imports be named by the FRONT alone?
/// Each import of a part (a front cell it reads) gets a name: a front cell the front records by
/// name (`z`, `alpha`, `beta`, `state[i]`, `carried[i]`, `answers[i]`, `labels[i]`), else a hint
/// `(arena, index)`, else a computed cell at a fixed distance from the front's start or end. Trained
/// on the first `DESIGNA_TRAIN` blocks (default 3): per class variant (`K0` / `C0` the first K / C
/// of a tuple, `K1` / `C1` the others) and import ordinal one name, its index fitted exactly as
/// `c + a·x + b·T` (`x` one of none, `g`, `root_start(g)`, `answer_start(g)`; `T` one of none, the
/// tuple's groups `n`, its roots `R`, its answers `A`). Tested on the other blocks: every part's
/// imports PREDICTED from its tuple's front and plan against the imports its emission read; its
/// normalised body against the variant's reference with the group-index constant patched; its own
/// span, hints per arena and cap tags against the reference (what accumulation needs).
#[test]
#[ignore = "design A9 probe: needs TILED_P3_FIXTURES; box CPU only"]
fn designa_fleet_stampeq() {
    #[derive(Clone, Debug, PartialEq)]
    enum Sym {
        Ix {
            kind: String,
            idx: i64,
        },
        Head {
            i: usize,
            slot: usize,
        },
        Tail {
            d: usize,
            slot: usize,
        },
        /// A computed cell `d` instructions after the writer of a named cell (operand `slot`).
        Anch {
            anchor: (&'static str, usize),
            d: usize,
            slot: usize,
        },
        Absent,
    }
    #[derive(Clone, Debug)]
    enum Model {
        Ix {
            kind: String,
            x: u8,
            a: i64,
            t: u8,
            b: i64,
            c: i64,
        },
        Fixed(Sym),
        Unfit(String),
    }
    // A training point: the name, the group's x values [g, rs, as], the tuple's T values [n, R, A]
    // and the tuple's position (to take differences within a tuple).
    type Pt = (Sym, [i64; 3], [i64; 3], usize);
    let blocks: Vec<u64> = std::env::var("DESIGNA_BLOCKS")
        .map(|s| s.split(',').map(|x| x.trim().parse().unwrap()).collect())
        .unwrap_or_else(|_| BLOCKS.to_vec());
    let train: usize = std::env::var("DESIGNA_TRAIN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    let classes: Vec<char> = std::env::var("DESIGNA_CLASSES")
        .unwrap_or_else(|_| "KC".into())
        .chars()
        .collect();
    let slots = |i: &Instr| -> Vec<u64> {
        let mut x = i.clone();
        let mut v = Vec::new();
        for_each_addr(&mut x, &mut |a: &mut Addr| v.push(a.0));
        v
    };
    let fit = |pts: &[Pt]| -> Model {
        let s0 = &pts[0].0;
        let Sym::Ix { kind, .. } = s0 else {
            return if pts.iter().all(|p| &p.0 == s0) {
                Model::Fixed(s0.clone())
            } else {
                Model::Unfit(format!(
                    "names differ {:?}",
                    pts.iter().map(|p| &p.0).take(3).collect::<Vec<_>>()
                ))
            };
        };
        let mut idx = Vec::new();
        for p in pts {
            match &p.0 {
                Sym::Ix { kind: k, idx: i } if k == kind => idx.push(*i),
                other => return Model::Unfit(format!("kinds differ {kind} vs {other:?}")),
            }
        }
        for x in 0..4u8 {
            let xv = |p: &Pt| if x == 0 { 0 } else { p.1[x as usize - 1] };
            // a from two points of one tuple with different x.
            let mut a = None;
            'find: for i in 0..pts.len() {
                for j in i + 1..pts.len() {
                    if pts[i].3 == pts[j].3 && xv(&pts[i]) != xv(&pts[j]) {
                        let (dl, dx) = (idx[j] - idx[i], xv(&pts[j]) - xv(&pts[i]));
                        if dl % dx == 0 {
                            a = Some(dl / dx);
                        }
                        break 'find;
                    }
                }
            }
            // No two points of one tuple differ in x: a from any two points (T's term then fitted).
            if a.is_none() {
                if let Some((i, j)) = (0..pts.len())
                    .flat_map(|i| (i + 1..pts.len()).map(move |j| (i, j)))
                    .find(|&(i, j)| xv(&pts[i]) != xv(&pts[j]))
                {
                    let (dl, dx) = (idx[j] - idx[i], xv(&pts[j]) - xv(&pts[i]));
                    if dl % dx == 0 {
                        a = Some(dl / dx);
                    }
                }
            }
            let a = match (x, a) {
                (0, _) => 0,
                (_, Some(a)) => a,
                (_, None) => continue,
            };
            let r: Vec<i64> = (0..pts.len()).map(|j| idx[j] - a * xv(&pts[j])).collect();
            for t in 0..4u8 {
                let tv = |p: &Pt| if t == 0 { 0 } else { p.2[t as usize - 1] };
                let b = match (0..pts.len()).find(|&j| tv(&pts[j]) != tv(&pts[0])) {
                    None => 0,
                    Some(j) => {
                        let (dr, dt) = (r[j] - r[0], tv(&pts[j]) - tv(&pts[0]));
                        if dr % dt != 0 {
                            continue;
                        }
                        dr / dt
                    }
                };
                if t != 0 && b == 0 {
                    continue;
                }
                let c = r[0] - b * tv(&pts[0]);
                if (0..pts.len()).all(|j| r[j] == c + b * tv(&pts[j])) {
                    return Model::Ix {
                        kind: kind.clone(),
                        x,
                        a,
                        t,
                        b,
                        c,
                    };
                }
            }
        }
        Model::Unfit(format!(
            "{kind} idx {:?} x {:?} T {:?}",
            idx.iter().take(6).collect::<Vec<_>>(),
            pts.iter().map(|p| p.1).take(6).collect::<Vec<_>>(),
            pts.iter().map(|p| p.2).take(6).collect::<Vec<_>>()
        ))
    };
    let mut refs: HashMap<String, (u64, usize, Vec<Instr>, u64, Vec<(u32, u32)>, u32)> =
        HashMap::new();
    let mut points: HashMap<String, Vec<Vec<Pt>>> = HashMap::new();
    let mut models: HashMap<String, Vec<Model>> = HashMap::new();
    let mut tally: HashMap<String, [usize; 6]> = HashMap::new();
    // Per variant: the reference's class ordinal and, per body position, the learned step of the
    // ordinal patch family.
    let mut ref_ord: HashMap<String, i128> = HashMap::new();
    let mut steps: HashMap<String, HashMap<usize, i128>> = HashMap::new();
    let mut gpos: HashMap<String, std::collections::HashSet<usize>> = HashMap::new();
    let mut raw_eq: HashMap<String, (usize, usize)> = HashMap::new();
    for (bi, &height) in blocks.iter().enumerate() {
        let testing = bi >= train;
        if testing && models.is_empty() {
            let mut vars: Vec<&String> = points.keys().collect();
            vars.sort();
            for var in vars {
                let ms: Vec<Model> = points[var].iter().map(|pts| fit(pts)).collect();
                let unfit = ms.iter().filter(|m| matches!(m, Model::Unfit(_))).count();
                eprintln!(
                    "A9S MODEL {var}: imports {} unfit {unfit} | {:?}",
                    ms.len(),
                    ms
                );
                models.insert(var.clone(), ms);
            }
        }
        let plan = plan_of(height);
        let _ = super::super::super::whir_block::front_symbols::take();
        let e = emit_a(&plan, Lits::Site);
        let named: HashMap<u64, (&'static str, usize)> =
            super::super::super::whir_block::front_symbols::take()
                .into_iter()
                .map(|(n, i, a)| (a, (n, i)))
                .collect();
        let by_name: HashMap<(&'static str, usize), u64> =
            named.iter().map(|(a, k)| (*k, *a)).collect();
        let keys = keys_of(&e.parts);
        let front = e.parts.iter().find(|p| p.class == 'f').unwrap();
        let n = plan.num_groups();
        let tv = [
            n as i64,
            plan.root_start(n) as i64,
            plan.answer_start(n) as i64,
        ];
        // The front's writers: address -> (instr index, slot) at its first appearance; hints by (arena, index).
        let mut writer: HashMap<u64, (usize, usize)> = HashMap::new();
        let mut hints: HashMap<(u32, u32), u64> = HashMap::new();
        for i in front.i0..front.i1 {
            let ins = &e.program.instrs[i];
            if let Instr::Hint {
                arena, index, out, ..
            } = ins
            {
                hints.insert((*arena, *index), out.0);
            }
            for (s, v) in slots(ins).into_iter().enumerate() {
                writer.entry(v).or_insert((i, s));
            }
        }
        // Every named cell's writer (its first appearance), in program order.
        let mut anchors: Vec<(usize, (&'static str, usize))> = named
            .iter()
            .filter(|(_, (n, _))| matches!(*n, "z" | "alpha" | "beta" | "state"))
            .filter_map(|(a, k)| writer.get(a).map(|&(i, _)| (i, *k)))
            .collect();
        anchors.sort();
        let anchor_at: HashMap<(&'static str, usize), usize> =
            anchors.iter().map(|&(i, k)| (k, i)).collect();
        // The front's Unpack of each cell (its first).
        let mut unpack_of: HashMap<u64, usize> = HashMap::new();
        for i in front.i0..front.i1 {
            if let Instr::Unpack { input, .. } = &e.program.instrs[i] {
                unpack_of.entry(input.0).or_insert(i);
            }
        }
        let name = |v: u64| -> Sym {
            if let Some(&(n, i)) = named.get(&v) {
                return Sym::Ix {
                    kind: n.to_string(),
                    idx: i as i64,
                };
            }
            let Some(&(i, slot)) = writer.get(&v) else {
                return Sym::Absent;
            };
            if let Instr::Hint { arena, index, .. } = &e.program.instrs[i] {
                return Sym::Ix {
                    kind: format!("hint{arena}"),
                    idx: *index as i64,
                };
            }
            if let Instr::Unpack { input, .. } = &e.program.instrs[i]
                && let Some(&(n, k)) = named.get(&input.0)
            {
                return Sym::Ix {
                    kind: format!("unpack.{n}.{slot}"),
                    idx: k as i64,
                };
            }
            // The latest named cell written at or before `i`.
            let k = anchors.partition_point(|&(w, _)| w <= i);
            if k > 0 {
                let (w, a) = anchors[k - 1];
                return Sym::Anch {
                    anchor: a,
                    d: i - w,
                    slot,
                };
            }
            if i - front.i0 < (front.i1 - front.i0) / 2 {
                Sym::Head {
                    i: i - front.i0,
                    slot,
                }
            } else {
                Sym::Tail {
                    d: front.i1 - i,
                    slot,
                }
            }
        };
        let resolve = |m: &Model, xs: [i64; 3]| -> Option<u64> {
            match m {
                Model::Ix {
                    kind,
                    x,
                    a,
                    t,
                    b,
                    c,
                } => {
                    let xv = if *x == 0 { 0 } else { xs[*x as usize - 1] };
                    let t_ = if *t == 0 { 0 } else { tv[*t as usize - 1] };
                    let ix = c + a * xv + b * t_;
                    if let Some(arena) = kind.strip_prefix("hint") {
                        hints.get(&(arena.parse().ok()?, ix as u32)).copied()
                    } else if let Some(rest) = kind.strip_prefix("unpack.") {
                        // The Unpack of the named cell: its operand slot `slot`.
                        let (n, slot) = rest.rsplit_once('.')?;
                        let k: &'static str = match n {
                            "state" => "state",
                            "z" => "z",
                            "alpha" => "alpha",
                            "beta" => "beta",
                            "carried" => "carried",
                            "answers" => "answers",
                            "labels" => "labels",
                            _ => return None,
                        };
                        let cell = *by_name.get(&(k, ix as usize))?;
                        let slot: usize = slot.parse().ok()?;
                        unpack_of
                            .get(&cell)
                            .and_then(|&i| slots(&e.program.instrs[i]).get(slot).copied())
                    } else {
                        let k: &'static str = match kind.as_str() {
                            "z" => "z",
                            "alpha" => "alpha",
                            "beta" => "beta",
                            "state" => "state",
                            "carried" => "carried",
                            "answers" => "answers",
                            "labels" => "labels",
                            _ => return None,
                        };
                        by_name.get(&(k, ix as usize)).copied()
                    }
                }
                Model::Fixed(Sym::Head { i, slot }) => {
                    slots(&e.program.instrs[front.i0 + i]).get(*slot).copied()
                }
                Model::Fixed(Sym::Tail { d, slot }) => {
                    slots(&e.program.instrs[front.i1 - d]).get(*slot).copied()
                }
                Model::Fixed(Sym::Anch { anchor, d, slot }) => {
                    let w = *anchor_at.get(anchor)?;
                    slots(&e.program.instrs[w + d]).get(*slot).copied()
                }
                _ => None,
            }
        };
        let first_of: HashMap<char, usize> = keys
            .iter()
            .enumerate()
            .rev()
            .map(|(i, &k)| (k, i))
            .collect();
        let mut line_vars: Vec<String> = Vec::new();
        for (pi, (part, &key)) in e.parts.iter().zip(&keys).enumerate() {
            if !classes.contains(&key) {
                continue;
            }
            let g = pi - 1;
            let var = format!(
                "{key}{}",
                if first_of.get(&key) == Some(&pi) {
                    0
                } else {
                    1
                }
            );
            let (norm, imports) = norm_part(&e.program, &e.parts, part);
            let mut hc: HashMap<u32, u32> = HashMap::new();
            let mut tags = 0u32;
            for ins in &e.program.instrs[part.i0..part.i1] {
                match ins {
                    Instr::Hint { arena, .. } => *hc.entry(*arena).or_default() += 1,
                    Instr::CapTable(_) => tags += 1,
                    _ => {}
                }
            }
            let mut hcv: Vec<(u32, u32)> = hc.into_iter().collect();
            hcv.sort();
            let span = part.a1 - part.a0;
            let xs = [
                g as i64,
                plan.root_start(g) as i64,
                plan.answer_start(g) as i64,
            ];
            let syms: Vec<Sym> = imports.iter().map(|&o| name(front.a0 + o)).collect();
            let r = refs
                .entry(var.clone())
                .or_insert_with(|| (height, g, norm.clone(), span, hcv.clone(), tags));
            // The body against the reference, the group-index constant patched (a Const whose
            // first lane is the reference's g and the part's g, the other lanes equal).
            // The part's ordinal within its class (0 the class's first part), the reference's.
            let ord = keys[..pi].iter().filter(|&&k| k == key).count() as i128;
            let r_ord = *ref_ord.entry(var.clone()).or_insert(ord);
            let (body, equal) = if norm.len() != r.2.len() {
                (format!("LENGTH {} vs {}", norm.len(), r.2.len()), false)
            } else {
                let mut patched = 0usize;
                let mut stepped = 0usize;
                let steps = steps.entry(var.clone()).or_default();
                let d: Vec<usize> = (0..norm.len())
                    .filter(|&j| {
                        if norm[j] == r.2[j] {
                            return false;
                        }
                        if let (
                            Instr::Const {
                                out: o1,
                                value: v1,
                                mult: m1,
                            },
                            Instr::Const {
                                out: o2,
                                value: v2,
                                mult: m2,
                            },
                        ) = (&norm[j], &r.2[j])
                        {
                            if o1 == o2 && m1 == m2 && v1[1..] == v2[1..] {
                                if v1[0] == FE::from(g as u64) && v2[0] == FE::from(r.1 as u64) {
                                    let gp = gpos.entry(var.clone()).or_default();
                                    if !testing {
                                        gp.insert(j);
                                    }
                                    if gp.contains(&j) {
                                        patched += 1;
                                        return false;
                                    }
                                }
                                // The second patch family: lane 0 moves by a step per class ordinal,
                                // learned in training, checked in testing.
                                let dv = canon(v1[0]) as i128 - canon(v2[0]) as i128;
                                let dj = ord - r_ord;
                                if dj != 0 && dv % dj == 0 {
                                    let st = dv / dj;
                                    match (testing, steps.get(&j)) {
                                        (false, None) => {
                                            steps.insert(j, st);
                                            stepped += 1;
                                            return false;
                                        }
                                        (_, Some(&s0)) if s0 == st => {
                                            stepped += 1;
                                            return false;
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                        true
                    })
                    .collect();
                let shown: Vec<String> = d
                    .iter()
                    .take(2)
                    .map(|&j| format!("@{j} {} | ref {}", short(&norm[j]), short(&r.2[j])))
                    .collect();
                (
                    format!(
                        "differ {} after {patched} g patches, {stepped} ordinal steps {}",
                        d.len(),
                        shown.join(" ;; ")
                    ),
                    d.is_empty(),
                )
            };
            let same_shape = span == r.3 && hcv == r.4 && tags == r.5;
            // RAW STAMPEQ (testing): the reference body denormalised for this part from its
            // predicted imports, the learned constant patches, its first address, its first hint
            // index per arena and its first cap tag, compared instruction by instruction with
            // the emission.
            if testing && let Some(ms) = models.get(&var) {
                let pred: Vec<u64> = ms
                    .iter()
                    .map(|m| resolve(m, xs).unwrap_or(u64::MAX))
                    .collect();
                let mut hb: HashMap<u32, u32> = HashMap::new();
                let mut tb: Option<u32> = None;
                for ins in &e.program.instrs[part.i0..part.i1] {
                    match ins {
                        Instr::Hint { arena, index, .. } => {
                            hb.entry(*arena).or_insert(*index);
                        }
                        Instr::CapTable(t) => {
                            tb.get_or_insert(t.tag);
                        }
                        _ => {}
                    }
                }
                let earlier: Vec<&Part> = e.parts[..pi]
                    .iter()
                    .filter(|p| p.class != 'f' && p.class != 't')
                    .collect();
                let gp = gpos.get(&var).cloned().unwrap_or_default();
                let st = steps.get(&var).cloned().unwrap_or_default();
                let mut bad = 0usize;
                let mut first = String::new();
                for (j, ins) in r.2.iter().enumerate() {
                    let mut x = ins.clone();
                    match &mut x {
                        Instr::Hint { arena, index, .. } => {
                            *index = index.wrapping_add(*hb.get(arena).unwrap_or(&0))
                        }
                        Instr::CapTable(t) => t.tag = t.tag.wrapping_add(tb.unwrap_or(0)),
                        Instr::Const { value, .. } => {
                            if gp.contains(&j) {
                                value[0] = FE::from(g as u64);
                            } else if let Some(s) = st.get(&j) {
                                value[0] =
                                    FE::from((canon(value[0]) as i128 + (ord - r_ord) * s) as u64);
                            }
                        }
                        _ => {}
                    }
                    for_each_addr(&mut x, &mut |a: &mut Addr| {
                        let v = a.0;
                        a.0 = match v >> 62 {
                            1 => part.a0 + (v & ((1 << 62) - 1)),
                            2 => pred
                                .get((v & ((1 << 62) - 1)) as usize)
                                .copied()
                                .unwrap_or(u64::MAX),
                            3 => {
                                let class = ((v >> 40) & 0xff) as u8 as char;
                                let off = v & ((1 << 40) - 1);
                                earlier
                                    .iter()
                                    .rev()
                                    .find(|p| p.class == class)
                                    .map_or(u64::MAX, |p| p.a0 + off)
                            }
                            _ => v,
                        };
                    });
                    if x != e.program.instrs[part.i0 + j] {
                        bad += 1;
                        if first.is_empty() {
                            first = format!(
                                "@{j} stamped {} | emitted {}",
                                short(&x),
                                short(&e.program.instrs[part.i0 + j])
                            );
                        }
                    }
                }
                let t = raw_eq.entry(var.clone()).or_default();
                t.0 += 1;
                if bad == 0 && norm.len() == r.2.len() {
                    t.1 += 1;
                } else {
                    eprintln!("A9S RAW {height} g {g} {var}: {bad} instructions differ {first}");
                }
            }
            if !testing {
                let per = points.entry(var.clone()).or_default();
                if per.is_empty() {
                    per.resize(syms.len(), Vec::new());
                }
                if per.len() == syms.len() {
                    for (k, s) in syms.iter().enumerate() {
                        per[k].push((s.clone(), xs, tv, bi));
                    }
                }
                line_vars.push(format!("{var}@{g}"));
                continue;
            }
            let t = tally.entry(var.clone()).or_default();
            t[0] += 1;
            let Some(ms) = models.get(&var) else {
                eprintln!("A9S PART {height} g {g} {var}: no model");
                continue;
            };
            let mut bad: Vec<String> = Vec::new();
            if ms.len() != imports.len() {
                bad.push(format!("IMPORTS {} vs model {}", imports.len(), ms.len()));
            } else {
                for (k, (m, &o)) in ms.iter().zip(&imports).enumerate() {
                    let p = resolve(m, xs);
                    if p != Some(front.a0 + o) {
                        bad.push(format!(
                            "#{k} {:?} predicted {:?} read {} ({:?})",
                            m,
                            p.map(|v| v as i64 - front.a0 as i64),
                            o,
                            syms[k]
                        ));
                    }
                }
            }
            if bad.is_empty() {
                t[1] += 1;
            }
            if equal {
                t[2] += 1;
            }
            if same_shape {
                t[3] += 1;
            }
            if bad.is_empty() && equal && same_shape {
                t[4] += 1;
            }
            eprintln!(
                "A9S PART {height} g {g} {var} | imports {} predicted {} | body vs {} g {}: {body} | span {span} hints {hcv:?} tags {tags} same-shape {same_shape} | {}",
                imports.len(),
                if bad.is_empty() {
                    "ALL".to_string()
                } else {
                    format!("{} BAD", bad.len())
                },
                r.0,
                r.1,
                bad.iter().take(3).cloned().collect::<Vec<_>>().join(" ;; ")
            );
        }
        if !testing {
            eprintln!(
                "A9S TRAIN {height}: n {} R {} A {} | {}",
                tv[0],
                tv[1],
                tv[2],
                line_vars.join(" ")
            );
        }
    }
    let mut rv: Vec<_> = raw_eq.iter().collect();
    rv.sort();
    for (var, (n, ok)) in rv {
        eprintln!("A9S RAW STAMPEQ {var}: {ok} of {n} parts EQUAL instruction for instruction");
    }
    let mut vars: Vec<_> = tally.iter().collect();
    vars.sort();
    for (var, t) in vars {
        eprintln!(
            "A9S SUMMARY {var}: tested {} | imports all predicted {} | body equal (g patched) {} | same span/hints/tags {} | ALL THREE {}",
            t[0], t[1], t[2], t[3], t[4]
        );
    }
}

/// Design A10 (cross-tuple store in the prover's emission, CPU check): the closed level-1 leaf of
/// each block emitted through the stamping emission (`ZF_A10_XSTORE=1`): the first
/// `ZF_A10_TRAIN` blocks (default 3) walk whole and train the store, the others stamp their K and
/// C groups from it; with `ZF_A10_CHECK=1` each stamped leaf is emitted whole beside it and
/// compared (`A10 STAMPEQ`). One line per block: walk (+ stamp) seconds, compile seconds.
#[test]
#[ignore = "design A10 probe: needs TILED_P3_FIXTURES; box CPU only"]
fn designa10_xstore() {
    let blocks: Vec<u64> = std::env::var("DESIGNA_BLOCKS")
        .map(|s| s.split(',').map(|x| x.trim().parse().unwrap()).collect())
        .unwrap_or_else(|_| BLOCKS.to_vec());
    assert!(super::super::super::xstore::on(), "set ZF_A10_XSTORE=1");
    for &height in &blocks {
        let plan = plan_of(height);
        let t = Instant::now();
        let (program, walk, compile_s) = plan.a10_closed_leaf().unwrap();
        eprintln!(
            "A10X BLOCK {height}: instrs {} | walk {walk:.3} s compile {compile_s:.3} s | total {:.3} s",
            program.instrs.len(),
            t.elapsed().as_secs_f64()
        );
    }
}

/// Design A10 (CPU timing): a first visit's leaf 0 as the worker makes it: the place rule's cuts
/// (its count pass), then [`twoleaf::leaf_programmed`] (walk, compile, validate, setup), each
/// timed; the first `ZF_A10_TRAIN` blocks train the store when `ZF_A10_XSTORE=1`.
#[test]
#[ignore = "design A10 probe: needs TILED_P3_FIXTURES; box CPU only"]
fn designa10_leaf0() {
    let blocks: Vec<u64> = std::env::var("DESIGNA_BLOCKS")
        .map(|s| s.split(',').map(|x| x.trim().parse().unwrap()).collect())
        .unwrap_or_else(|_| BLOCKS.to_vec());
    for &height in &blocks {
        let plan = plan_of(height);
        if std::env::var("ZF_A10_LAZYCUT").as_deref() == Ok("1") {
            // The lazy-cut leaf 0 against the leaf emitted on its counted cuts.
            let t = Instant::now();
            let (lazy, cuts) = super::super::twoleaf::leaf0_programmed_lazy(&plan).unwrap();
            let lazy_s = t.elapsed().as_secs_f64();
            let t = Instant::now();
            let made = super::super::twoleaf::leaf_programmed(&plan, &cuts, 0).unwrap();
            let plain_s = t.elapsed().as_secs_f64();
            eprintln!(
                "A10LZ BLOCK {height}: cuts {cuts:?} | lazy leaf 0 in {lazy_s:.3} s (cuts inside) vs on known cuts {plain_s:.3} s | program {} marks {}",
                if lazy.0.instrs == made.0.instrs && lazy.0.num_addrs == made.0.num_addrs {
                    "EQUAL"
                } else {
                    "DIFFERENT"
                },
                lazy.1 == made.1
            );
            continue;
        }
        let t = Instant::now();
        let cuts = super::super::twoleaf::cuts(&plan).unwrap();
        let cuts_s = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let made = super::super::twoleaf::leaf_programmed(&plan, &cuts, 0).unwrap();
        let leaf_s = t.elapsed().as_secs_f64();
        eprintln!(
            "A10L BLOCK {height}: cuts {cuts:?} in {cuts_s:.3} s | leaf 0 {} instrs in {leaf_s:.3} s",
            made.0.instrs.len()
        );
    }
}
