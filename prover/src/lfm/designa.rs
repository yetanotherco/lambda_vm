//! Design A census (128, compression 4): the route-2 leaf's group bodies, every class, with
//! constants inside group bodies emitted fresh (never interned, [`LfmBuilder::set_fresh_consts`]).
//! Per class: are the repeats one affine body (`base + stride·i`) in every instruction column,
//! and is that body, frame-normalised, the same on every block (one ROM)?
//!
//! Box CPU only. Inputs in `TILED_P3_FIXTURES` (as tiled P3).

use super::*;

/// The closed level-1 program of `plan`, part by part; with `fresh`, every constant emitted after
/// the front and before the tail is a fresh row.
pub(super) fn emit_a(plan: &WhirBlockPlan, fresh: bool) -> Emitted {
    let classes: Vec<char> = plan
        .r2_classes()
        .map(|c| c.chars().collect())
        .unwrap_or_else(|| plan.leaf_classes_for_test());
    let mut b = plan.closed_block_builder();
    let mut parts = Vec::new();
    let (mut i, mut a) = (b.emitted(), b.next_addr());
    let mut g = 0usize;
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
        if fresh {
            match class {
                'f' => b.set_fresh_consts(true),
                't' => {}
                _ if g == classes.len() => b.set_fresh_consts(false),
                _ => {}
            }
        }
        Ok(())
    })
    .unwrap();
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
        chips.push(Some((rows[0], width, out.into_iter().map(|(c, _)| c).collect())));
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

/// The class key of each part: the class char, `k` for the last K group.
pub(super) fn keys_of(parts: &[Part]) -> Vec<char> {
    let last_k = parts.iter().rposition(|p| p.class == 'K');
    parts
        .iter()
        .enumerate()
        .map(|(i, p)| if Some(i) == last_k { 'k' } else { p.class })
        .collect()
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
        let today = emit_a(&plan, false);
        let e = emit_a(&plan, true);
        let keys = keys_of(&e.parts);
        let tuple: String = keys.iter().collect();
        eprintln!(
            "A EMIT {height}: plan {plan_s:.2}s | today instrs {} (emit {:.2}s compile {:.2}s) | fresh instrs {} ({:+.3} %, emit {:.2}s compile {:.2}s) | parts {tuple}",
            today.program.instrs.len(),
            today.emit_s,
            today.compile_s,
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
            let uniform = lens.iter().all(|&l| l == lens[0]) && frames.iter().all(|&f| f == frames[0]);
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
