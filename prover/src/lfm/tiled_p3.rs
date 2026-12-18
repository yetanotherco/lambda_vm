//! Tiled routines P3 (128 suite, compression 4): the K and C group bodies of a REAL level 1,
//! repeat by repeat, against the tiled form of every instruction column,
//! `body[j] + stride[j]·i + first[j]·[i = 0] + last[j]·[i = R − 1]`
//! ([`stark::multilinear_air::TiledColumnRows`]).
//!
//! Box CPU only (the plan and the level-1 program of a block: several GiB). Inputs in
//! `TILED_P3_FIXTURES`: `ethrex_gp2.elf` and `exact-<block>.bin` (the c4 fixed proofs, for their
//! statements).

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

use rayon::prelude::*;
use stark::multilinear_air::TiledColumnRows;

use super::super::compiler::{self, LfmProgram, NUM_CHIPS};
use super::super::instr::{Addr, B2lCv, B2lHalf, B3lBlock, B3lCv, Instr};
use super::super::levels_file::BlockLevelsFile;
use super::super::whir_block::ClosedPart;
use super::*;
use crate::tables::types::{FE, FEE, GoldilocksExtension, GoldilocksField};
use math::field::traits::IsPrimeField;

const BLOCKS: [u64; 3] = [25475471, 25481021, 26427147];
const CHIP_NAMES: [&str; NUM_CHIPS] = [
    "CONST", "BALU", "XALU", "SELECT", "BITDEC", "LANES", "HINT", "PUBLIC", "B3L", "MUX", "CAP",
    "CAP_READ", "B2L",
];

/// One part of the closed level-1 stream: its class (`f` front, `t` tail, else the group's), its
/// instruction range and its address range.
#[derive(Clone, Debug)]
struct Part {
    class: char,
    i0: usize,
    i1: usize,
    a0: u64,
    a1: u64,
    /// Seconds the part took to emit (0 where not emitted here).
    emit_s: f64,
    /// The census's constant log range of the part ([`super::super::builder::CONST_LOG`]).
    c0: usize,
    c1: usize,
}

struct Emitted {
    program: LfmProgram,
    parts: Vec<Part>,
    emit_s: f64,
    compile_s: f64,
}

fn fixtures() -> PathBuf {
    PathBuf::from(std::env::var_os("TILED_P3_FIXTURES").expect("TILED_P3_FIXTURES"))
}

fn plan_of(height: u64) -> WhirBlockPlan {
    plan_with(height, PreparedRootsFrom::KeyBuild)
}

/// The plan of `height`'s statement derived by `roots`: `KeyBuild` the route-2 leaf, `Commit`
/// today's leaf (governance in `Ladders`).
fn plan_with(height: u64, roots: PreparedRootsFrom<'_>) -> WhirBlockPlan {
    let path = fixtures();
    let elf = std::fs::read(path.join("ethrex_gp2.elf")).unwrap();
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let options = super::super::proof::block_base_options_under(&format.zf);
    let bytes = std::fs::read(path.join(format!("exact-{height}.bin"))).unwrap();
    let (_, file) =
        BlockLevelsFile::from_fixed_published(&bytes, Some(ProofCompression::Four)).unwrap();
    level_plan_with(
        elf.as_slice().into(),
        &options,
        &format,
        file.statement.view(),
        roots,
        None,
        false,
    )
    .unwrap()
}

/// The closed level-1 program of `plan`, emitted part by part on one builder. With `local`, every
/// group interns its own literals (the pool is emptied before each group and the front's pool is
/// put back for the tail): body-local literals.
fn emit(plan: &WhirBlockPlan, local: bool) -> Emitted {
    let classes: Vec<char> = plan
        .r2_classes()
        .map(|c| c.chars().collect())
        .unwrap_or_else(|| plan.leaf_classes_for_test());
    let mut b = plan.closed_block_builder();
    let mut parts = Vec::new();
    let log_len =
        || super::super::builder::CONST_LOG.with(|l| l.borrow().as_ref().map_or(0, |v| v.len()));
    let mut c = log_len();
    let (mut i, mut a) = (b.emitted(), b.next_addr());
    let mut front_pool = None;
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
        let c1 = log_len();
        parts.push(Part {
            class,
            i0: i,
            i1,
            a0: a,
            a1,
            emit_s: tp.elapsed().as_secs_f64(),
            c0: c,
            c1,
        });
        c = c1;
        tp = Instant::now();
        (i, a) = (i1, a1);
        if local {
            match class {
                'f' => front_pool = Some(b.take_const_pool()),
                't' => {}
                _ => {
                    b.take_const_pool();
                    if g == classes.len() {
                        b.set_const_pool(front_pool.take().unwrap());
                    }
                }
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

/// The full repeats of `class`: every group of the class, less the last K (a body of its own).
fn repeats(parts: &[Part], class: char) -> Vec<Part> {
    let mut v: Vec<Part> = parts.iter().filter(|p| p.class == class).cloned().collect();
    if class == 'K' {
        v.pop();
    }
    v
}

/// Each repeat's instruction columns, chip by chip (row-major `rows × width`).
fn repeat_columns(program: &LfmProgram, reps: &[Part]) -> Vec<compiler::LfmColumnGroups> {
    let mut b3 = 0usize;
    let mut b2 = 0usize;
    let mut at = 0usize;
    let mut firsts = Vec::new();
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
    reps.par_iter()
        .zip(firsts.par_iter())
        .map(|(p, &(b3, b2))| {
            compiler::emit_rows(&program.instrs[p.i0..p.i1], b3, b2).take_groups()
        })
        .collect()
}

const CATS: [&str; 13] = [
    "fixed",
    "strideF",
    "strideX",
    "fixed+first",
    "strideF+first",
    "strideX+first",
    "fixed+last",
    "strideF+last",
    "strideX+last",
    "fixed+both",
    "strideF+both",
    "strideX+both",
    "nonaffine",
];
const NONAFFINE: usize = 12;

/// The per-row terms of one cell across the repeats, or `None` when the interior is not affine.
fn terms(v: &[FE]) -> Option<(FE, FE, FE, FE)> {
    let r = v.len();
    let s = v[2] - v[1];
    for (i, vi) in v.iter().enumerate().take(r - 1).skip(3) {
        if *vi - v[1] != s * FE::from((i - 1) as u64) {
            return None;
        }
    }
    let base = v[1] - s;
    let first = v[0] - base;
    let last = v[r - 1] - (v[1] + s * FE::from((r - 2) as u64));
    Some((base, s, first, last))
}

fn category(v: &[FE], frame: u64) -> usize {
    match terms(v) {
        None => NONAFFINE,
        Some((_, s, f, l)) => {
            let kind = if s == FE::zero() {
                0
            } else if s == FE::from(frame) {
                1
            } else {
                2
            };
            kind + 3 * ((f != FE::zero()) as usize) + 6 * ((l != FE::zero()) as usize)
        }
    }
}

fn eval_base(values: &[FE], point: &[FEE]) -> FEE {
    let n = point.len();
    assert_eq!(values.len(), 1usize << n);
    let half = values.len() / 2;
    let r0 = &point[0];
    let mut cur: Vec<FEE> = (0..half)
        .into_par_iter()
        .map(|i| {
            let lo = values[i].to_extension::<GoldilocksExtension>();
            let hi = values[i + half].to_extension::<GoldilocksExtension>();
            &lo + r0 * (hi - &lo)
        })
        .collect();
    for r in &point[1..] {
        let h = cur.len() / 2;
        cur = (0..h)
            .into_par_iter()
            .map(|i| &cur[i] + r * (&cur[i + h] - &cur[i]))
            .collect();
    }
    cur.pop().unwrap()
}

fn ext_mle(values: &[FE]) -> multilinear::mle::Mle<GoldilocksExtension> {
    multilinear::mle::Mle::new(values.iter().map(|v| v.to_extension()).collect()).unwrap()
}

fn random_point(n: usize, seed: u64) -> Vec<FEE> {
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

/// The census of one class on one block: per chip, cells by category; the per-row terms of
/// repeat 1 (frame-normalised) for the cross-block comparison; the identity check and its time.
#[allow(clippy::type_complexity)]
fn census_class(
    height: u64,
    class: char,
    e: &Emitted,
    check_identity: bool,
) -> Option<(u64, Vec<Vec<FE>>)> {
    let reps = repeats(&e.parts, class);
    let r = reps.len();
    let lens: Vec<usize> = reps.iter().map(|p| p.i1 - p.i0).collect();
    let frames: Vec<u64> = reps.iter().map(|p| p.a1 - p.a0).collect();
    eprintln!(
        "P3 CLASS {height} {class}: repeats {r} instrs {lens:?} frames {frames:?} first addrs {:?}",
        reps.iter().map(|p| p.a0).collect::<Vec<_>>()
    );
    if r < 4 {
        eprintln!("P3 CLASS {height} {class}: fewer than 4 repeats, no affine census");
        return None;
    }
    let frame = frames[1];
    let t = Instant::now();
    let cols = repeat_columns(&e.program, &reps);
    eprintln!(
        "P3 COLUMNS {height} {class}: built in {:.3}s",
        t.elapsed().as_secs_f64()
    );
    let mut normalised = Vec::new();
    let mut total = [0usize; 13];
    let mut rows_total = (0usize, 0usize);
    let mut eval_tiled_s = 0.0;
    let mut eval_unrolled_s = 0.0;
    let mut identity = (0usize, 0usize);
    for c in 0..NUM_CHIPS {
        let groups: Vec<&compiler::ColumnGroup> = cols.iter().map(|g| g.as_array()[c]).collect();
        let rows: Vec<usize> = groups.iter().map(|g| g.real_rows).collect();
        let width = groups[0].width;
        if rows.iter().all(|&x| x == 0) {
            normalised.push(Vec::new());
            continue;
        }
        if rows.iter().any(|&x| x != rows[0]) {
            eprintln!(
                "P3 CHIP {height} {class} {}: rows differ {rows:?}",
                CHIP_NAMES[c]
            );
            normalised.push(Vec::new());
            continue;
        }
        let n = rows[0] * width;
        let counts = (0..n)
            .into_par_iter()
            .fold(
                || [0usize; 13],
                |mut acc, x| {
                    let v: Vec<FE> = groups.iter().map(|g| g.data[x]).collect();
                    acc[category(&v, frame)] += 1;
                    acc
                },
            )
            .reduce(
                || [0usize; 13],
                |mut a, b| {
                    for k in 0..13 {
                        a[k] += b[k];
                    }
                    a
                },
            );
        for k in 0..13 {
            total[k] += counts[k];
        }
        let shown: Vec<String> = (0..13)
            .filter(|&k| counts[k] > 0)
            .map(|k| format!("{} {}", CATS[k], counts[k]))
            .collect();
        let padded = rows[0].next_power_of_two();
        rows_total.0 += rows[0];
        rows_total.1 += padded;
        eprintln!(
            "P3 CHIP {height} {class} {}: body rows {} (pow2 {}) width {width}: {}",
            CHIP_NAMES[c],
            rows[0],
            padded,
            shown.join(", ")
        );
        // Frame-normalised repeat-1 row terms: (base − a0·[stride = F], stride, first, last).
        let a0 = FE::from(reps[0].a0);
        let fe_frame = FE::from(frame);
        let terms_of: Vec<(FE, FE, FE, FE)> = (0..n)
            .into_par_iter()
            .map(|x| {
                let v: Vec<FE> = groups.iter().map(|g| g.data[x]).collect();
                terms(&v).unwrap_or((v[1], FE::from(u64::MAX), FE::zero(), FE::zero()))
            })
            .collect();
        let mut norm = Vec::with_capacity(4 * n);
        for &(base, s, f, l) in &terms_of {
            norm.push(if s == fe_frame { base - a0 } else { base });
            norm.push(s);
            norm.push(f);
            norm.push(l);
        }
        normalised.push(norm);
        if !check_identity {
            continue;
        }
        // The identity on the real body: each column's unrolled table (the repeats' rows, each
        // repeat padded to 2^b with zeros) against TiledColumnRows at a random point, for each
        // power-of-two piece of the repeat count (11 = 8 + 2 + 1).
        let b = padded.trailing_zeros() as usize;
        let mut q = 0usize;
        let mut pieces = Vec::new();
        for bit in (0..usize::BITS).rev() {
            if r & (1 << bit) != 0 {
                pieces.push((q, 1usize << bit));
                q += 1 << bit;
            }
        }
        for &(q, size) in &pieces {
            let k = size.trailing_zeros() as usize;
            let point = random_point(b + k, height ^ ((c as u64) << 8) ^ (q as u64));
            for col in 0..width {
                let mut unrolled = vec![FE::zero(); size << b];
                for i in 0..size {
                    let g = groups[q + i];
                    for j in 0..rows[0] {
                        unrolled[(i << b) + j] = g.data[j * width + col];
                    }
                }
                let t = Instant::now();
                let direct = eval_base(&unrolled, &point);
                eval_unrolled_s += t.elapsed().as_secs_f64();
                let mut body = vec![FE::zero(); 1 << b];
                let mut stride = vec![FE::zero(); 1 << b];
                let mut first = vec![FE::zero(); 1 << b];
                let mut last = vec![FE::zero(); 1 << b];
                for j in 0..rows[0] {
                    let (base, s, f, l) = terms_of[j * width + col];
                    body[j] = base + s * FE::from(q as u64);
                    stride[j] = s;
                    if q == 0 {
                        first[j] = f;
                    }
                    if q + size == r {
                        last[j] = l;
                    }
                }
                let t = Instant::now();
                let tiled = TiledColumnRows {
                    body: ext_mle(&body),
                    stride: ext_mle(&stride),
                    first: ext_mle(&first),
                    last: ext_mle(&last),
                }
                .evaluate(&point)
                .unwrap();
                eval_tiled_s += t.elapsed().as_secs_f64();
                identity.1 += 1;
                if tiled == direct {
                    identity.0 += 1;
                }
            }
        }
    }
    let shown: Vec<String> = (0..13)
        .filter(|&k| total[k] > 0)
        .map(|k| format!("{} {}", CATS[k], total[k]))
        .collect();
    let cells: usize = total.iter().sum();
    eprintln!(
        "P3 SUMMARY {height} {class}: repeats {r} frame {frame} cells/repeat {cells} nonaffine {} ({:.4} %) body rows {} padded {} | {}",
        total[NONAFFINE],
        100.0 * total[NONAFFINE] as f64 / cells.max(1) as f64,
        rows_total.0,
        rows_total.1,
        shown.join(", ")
    );
    if check_identity {
        eprintln!(
            "P3 IDENTITY {height} {class}: {} of {} (piece, column) evaluations equal; host eval tiled {:.3}s unrolled {:.3}s",
            identity.0, identity.1, eval_tiled_s, eval_unrolled_s
        );
    }
    Some((frame, normalised))
}

fn digest(normalised: &[Vec<FE>]) -> String {
    let mut h = blake3::Hasher::new();
    for chip in normalised {
        h.update(&(chip.len() as u64).to_le_bytes());
        for v in chip {
            h.update(&GoldilocksField::canonical(v.value()).to_le_bytes());
        }
    }
    h.finalize().to_hex()[..16].to_string()
}

#[test]
#[ignore = "tiled P3: needs TILED_P3_FIXTURES; box CPU only"]
fn tiled_p3_body_census() {
    let local = std::env::var("TILED_P3_LOCAL")
        .map(|v| v == "1")
        .unwrap_or(false);
    let identity = std::env::var("TILED_P3_IDENTITY")
        .map(|v| v == "1")
        .unwrap_or(false);
    let mut per_class: HashMap<char, Vec<(u64, u64, Vec<Vec<FE>>)>> = HashMap::new();
    for height in BLOCKS {
        let t = Instant::now();
        let plan = plan_of(height);
        let plan_s = t.elapsed().as_secs_f64();
        let e = emit(&plan, local);
        let classes: String = e.parts.iter().map(|p| p.class).collect();
        eprintln!(
            "P3 EMIT {height} local {local}: plan {plan_s:.3}s emit {:.3}s compile {:.3}s instrs {} addrs {} parts {classes}",
            e.emit_s,
            e.compile_s,
            e.program.instrs.len(),
            e.program.num_addrs
        );
        for p in &e.parts {
            eprintln!(
                "P3 PART {height} {} instrs {} addrs {} at {}",
                p.class,
                p.i1 - p.i0,
                p.a1 - p.a0,
                p.a0
            );
        }
        for class in ['K', 'C'] {
            if let Some((frame, norm)) = census_class(height, class, &e, identity) {
                eprintln!(
                    "P3 DIGEST {height} {class}: {} (frame {frame})",
                    digest(&norm)
                );
                per_class
                    .entry(class)
                    .or_default()
                    .push((height, frame, norm));
            }
        }
    }
    for (class, v) in &per_class {
        let (h0, f0, n0) = &v[0];
        for (h, f, n) in &v[1..] {
            let mut same = 0usize;
            let mut differ = 0usize;
            let mut by_chip = Vec::new();
            for (c, (a, b)) in n0.iter().zip(n.iter()).enumerate() {
                if a.len() != b.len() {
                    by_chip.push(format!("{} len {} vs {}", CHIP_NAMES[c], a.len(), b.len()));
                    differ += a.len().max(b.len());
                    continue;
                }
                let d = a.iter().zip(b.iter()).filter(|(x, y)| x != y).count();
                if d > 0 {
                    by_chip.push(format!("{} {d}", CHIP_NAMES[c]));
                }
                differ += d;
                same += a.len() - d;
            }
            eprintln!(
                "P3 CROSS {class} {h0} vs {h}: frames {f0} / {f}; normalised terms equal {same}, differ {differ} [{}]",
                by_chip.join(", ")
            );
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Round 3, step 3 (design/D-ROUND3-fable.md): the host page-sum on real bodies of TODAY's leaf.
// A family is a set of equal-length instruction ranges (whole K groups, whole C groups, the
// opening stage of the other groups). Each chip's rows of a family are laid out as pages: the
// repeats cut by the binary digits of their count, a piece of 2^k repeats at 2^b rows each on an
// aligned run of 2^(b+k) rows. A page's value at the table's point is the body's four sums at the
// low b coordinates, combined with the piece's index weights and the page's eq at the top bits.

/// One family's chip: its repeat rows `rows` (padded to 2^b), its width, and per column the
/// tiled terms: the base dense, stride / first / last sparse.
struct FamChip {
    fam: char,
    chip: usize,
    repeats: usize,
    /// The family's ranges this chip's repeats are, in order.
    members: Vec<usize>,
    rows: usize,
    b: usize,
    width: usize,
    base: Vec<Vec<FE>>,
    stride: Vec<Vec<(u32, FE)>>,
    first: Vec<Vec<(u32, FE)>>,
    last: Vec<Vec<(u32, FE)>>,
}

/// A page: `chip`'s rows of family entry `fc` (index into the family chips), repeats
/// `q0..q0 + 2^k`, at row `offset`.
#[derive(Clone, Copy, Debug)]
struct Page {
    fc: usize,
    q0: usize,
    k: usize,
    offset: usize,
}

fn pieces_of(r: usize) -> Vec<(usize, usize)> {
    let mut q = 0usize;
    let mut v = Vec::new();
    for bit in (0..usize::BITS).rev() {
        if r & (1 << bit) != 0 {
            v.push((q, bit as usize));
            q += 1 << bit;
        }
    }
    v
}

/// One chip's pages for `counts[fc]` repeats of each family chip on it, largest first (so every
/// page is aligned to its size).
fn layout(fcs: &[FamChip], counts: &[usize], chip: usize) -> Vec<Page> {
    let mut pages: Vec<Page> = Vec::new();
    for (fc, _) in fcs.iter().enumerate().filter(|(_, f)| f.chip == chip) {
        for (q0, k) in pieces_of(counts[fc]) {
            pages.push(Page {
                fc,
                q0,
                k,
                offset: 0,
            });
        }
    }
    pages.sort_by_key(|p| std::cmp::Reverse(p.k + fcs[p.fc].b));
    let mut at = 0usize;
    for p in &mut pages {
        p.offset = at;
        at += 1usize << (p.k + fcs[p.fc].b);
    }
    pages
}

fn eq_bits(r: &[FEE], idx: usize) -> FEE {
    let h = r.len();
    let one = FEE::one();
    let mut acc = FEE::one();
    for (t, rt) in r.iter().enumerate() {
        if (idx >> (h - 1 - t)) & 1 == 1 {
            acc *= rt;
        } else {
            acc *= &one - rt;
        }
    }
    acc
}

/// The four body sums of every column of `f` at the low point `lo` (b coordinates).
fn body_sums(f: &FamChip, lo: &[FEE]) -> Vec<[FEE; 4]> {
    let eq = multilinear::eq::eq_evals(lo);
    (0..f.width)
        .into_par_iter()
        .map(|col| {
            let mut s = [FEE::zero(), FEE::zero(), FEE::zero(), FEE::zero()];
            for (j, v) in f.base[col].iter().enumerate() {
                if *v != FE::zero() {
                    s[0] += v * &eq[j];
                }
            }
            for (t, list) in [&f.stride[col], &f.first[col], &f.last[col]]
                .into_iter()
                .enumerate()
            {
                for (j, v) in list {
                    s[t + 1] += v * &eq[*j as usize];
                }
            }
            s
        })
        .collect()
}

/// The page sum of one chip: every column's value over its pages at the table point `r`
/// (`n` coordinates), from the family chips' body sums.
fn page_sum(
    fcs: &[FamChip],
    counts: &[usize],
    pages: &[Page],
    sums: &[Vec<[FEE; 4]>],
    r: &[FEE],
    width: usize,
) -> Vec<FEE> {
    let n = r.len();
    let mut out = vec![FEE::zero(); width];
    for p in pages {
        let f = &fcs[p.fc];
        let h = n - f.b - p.k;
        let top = eq_bits(&r[..h], p.offset >> (f.b + p.k));
        let mid = &r[h..h + p.k];
        let one = FEE::one();
        let mut index = FEE::from(p.q0 as u64);
        let mut weight = FEE::one();
        let mut first = FEE::one();
        let mut last = FEE::one();
        for bit in mid.iter().rev() {
            index += &weight * bit;
            weight = &weight + &weight;
            first *= &one - bit;
            last *= bit;
        }
        let is_first = p.q0 == 0;
        let is_last = p.q0 + (1 << p.k) == counts[p.fc];
        for (col, o) in out.iter_mut().enumerate().take(f.width) {
            let s = &sums[p.fc][col];
            let mut v = &s[0] + &s[1] * &index;
            if is_first {
                v += &s[2] * &first;
            }
            if is_last {
                v += &s[3] * &last;
            }
            *o += &top * &v;
        }
    }
    out
}

fn majority(lens: &[usize]) -> Option<usize> {
    let mut count: HashMap<usize, usize> = HashMap::new();
    for &l in lens {
        *count.entry(l).or_default() += 1;
    }
    count
        .into_iter()
        .max_by_key(|&(l, c)| (c, l))
        .map(|(l, _)| l)
}

/// The columns of each range of `ranges`, chip by chip.
fn range_columns(
    program: &LfmProgram,
    ranges: &[(usize, usize)],
) -> Vec<compiler::LfmColumnGroups> {
    let parts: Vec<Part> = ranges
        .iter()
        .map(|&(i0, i1)| Part {
            class: '?',
            i0,
            i1,
            a0: 0,
            a1: 0,
            emit_s: 0.0,
            c0: 0,
            c1: 0,
        })
        .collect();
    repeat_columns(program, &parts)
}

#[test]
#[ignore = "round 3 step 3: needs TILED_P3_FIXTURES; box CPU only"]
fn tiled_p3_page_sum() {
    let pool12 = rayon::ThreadPoolBuilder::new()
        .num_threads(12)
        .build()
        .unwrap();
    #[allow(clippy::type_complexity)]
    let mut cross: HashMap<(char, usize), Vec<(u64, usize, Vec<[FE; 4]>)>> = HashMap::new();
    let pool1 = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    for height in BLOCKS {
        let t = Instant::now();
        let plan = plan_with(height, PreparedRootsFrom::Commit);
        let plan_s = t.elapsed().as_secs_f64();
        assert!(
            plan.r2_classes().is_none(),
            "today's leaf expected (Ladders)"
        );
        let _ = super::super::whir_block::stage_marks::take();
        let e = emit(&plan, false);
        let marks = super::super::whir_block::stage_marks::take();
        let classes: String = e.parts.iter().map(|p| p.class).collect();
        eprintln!(
            "S3 EMIT {height}: plan {plan_s:.3}s emit {:.3}s compile {:.3}s instrs {} parts {classes} marks {}",
            e.emit_s,
            e.compile_s,
            e.program.instrs.len(),
            marks.len()
        );
        // Families.
        let groups: Vec<&Part> = e
            .parts
            .iter()
            .filter(|p| p.class != 'f' && p.class != 't')
            .collect();
        let mut fams: Vec<(char, Vec<(usize, usize)>)> = Vec::new();
        let mut strict: Vec<Vec<bool>> = Vec::new();
        let mut range_a0: Vec<Vec<u64>> = Vec::new();
        let mut in_body = vec![false; groups.len()];
        for class in ['K', 'C'] {
            let idx: Vec<usize> = (0..groups.len())
                .filter(|&g| groups[g].class == class)
                .collect();
            let lens: Vec<usize> = idx.iter().map(|&g| groups[g].i1 - groups[g].i0).collect();
            let Some(len) = majority(&lens) else { continue };
            // K: every group within 0.1 % of the full body's length (the first K's literals; not
            // the last K); a chip whose rows or terms do not close falls back to the strict set.
            let close = |l: usize| {
                if class == 'K' {
                    l.abs_diff(len) * 1000 <= len
                } else {
                    l == len
                }
            };
            let chosen: Vec<usize> = idx
                .iter()
                .copied()
                .filter(|&g| close(groups[g].i1 - groups[g].i0))
                .collect();
            strict.push(
                chosen
                    .iter()
                    .map(|&g| groups[g].i1 - groups[g].i0 == len)
                    .collect(),
            );
            range_a0.push(chosen.iter().map(|&g| groups[g].a0).collect());
            eprintln!(
                "S3 FAMILY {height} {class}: groups {} lens {lens:?} chosen {} of len {len}",
                idx.len(),
                chosen.len()
            );
            for &g in &chosen {
                in_body[g] = true;
            }
            fams.push((
                class,
                chosen
                    .iter()
                    .map(|&g| (groups[g].i0, groups[g].i1))
                    .collect(),
            ));
        }
        let mut open: Vec<(char, (usize, usize))> = Vec::new();
        for (g, p) in groups.iter().enumerate() {
            let ood = marks
                .iter()
                .filter(|(n, a)| *n == "ood-point" && *a > p.i0 && *a <= p.i1)
                .map(|m| m.1)
                .last();
            let op = marks
                .iter()
                .filter(|(n, a)| *n == "opening" && *a > p.i0 && *a <= p.i1)
                .map(|m| m.1)
                .next();
            match (ood, op) {
                (Some(o0), Some(o1)) if o1 > o0 => {
                    if !in_body[g] {
                        open.push((p.class, (o0, o1)));
                    }
                }
                _ => eprintln!("S3 GROUP {height} {g} {}: no opening marks", p.class),
            }
        }
        let open_lens: Vec<usize> = open.iter().map(|(_, (a, b))| b - a).collect();
        let open_desc: Vec<String> = open
            .iter()
            .map(|(c, (a, b))| format!("{c}{}", b - a))
            .collect();
        if let Some(len) = majority(&open_lens) {
            let chosen: Vec<(usize, usize)> = open
                .iter()
                .filter(|(_, (a, b))| b - a == len)
                .map(|x| x.1)
                .collect();
            eprintln!(
                "S3 FAMILY {height} O: openings outside K/C bodies {open_desc:?}; chosen {} of len {len}",
                chosen.len()
            );
            strict.push(vec![true; chosen.len()]);
            range_a0.push(Vec::new());
            fams.push(('O', chosen));
        }
        // Family chips: the ROM.
        let mut fcs: Vec<FamChip> = Vec::new();
        let mut refs: Vec<Vec<compiler::LfmColumnGroups>> = Vec::new();
        let mut fc_ref: Vec<(usize, usize)> = Vec::new(); // (family, chip) per family chip
        let mut covered = 0usize;
        for (fi, (fam, ranges)) in fams.iter().enumerate() {
            let r = ranges.len();
            if r < 3 {
                eprintln!("S3 FAMILY {height} {fam}: {r} repeats, too few to tile here");
                refs.push(Vec::new());
                continue;
            }
            let cols = range_columns(&e.program, ranges);
            for c in 0..NUM_CHIPS {
                let all_rows: Vec<usize> = cols.iter().map(|g| g.as_array()[c].real_rows).collect();
                let Some(rows) = majority(&all_rows) else {
                    continue;
                };
                let width = cols[0].as_array()[c].width;
                if rows == 0 {
                    continue;
                }
                let mut found = None;
                for strict_only in [false, true] {
                    let members: Vec<usize> = (0..r)
                        .filter(|&m| all_rows[m] == rows && (!strict_only || strict[fi][m]))
                        .collect();
                    if members.len() < 3 {
                        continue;
                    }
                    let gs: Vec<&compiler::ColumnGroup> =
                        members.iter().map(|&m| cols[m].as_array()[c]).collect();
                    let n = rows * width;
                    let terms_of: Vec<Option<(FE, FE, FE, FE)>> = (0..n)
                        .into_par_iter()
                        .map(|x| {
                            let v: Vec<FE> = gs.iter().map(|g| g.data[x]).collect();
                            terms(&v)
                        })
                        .collect();
                    let bad = terms_of.iter().filter(|t| t.is_none()).count();
                    if bad > 0 {
                        eprintln!(
                            "S3 CHIP {height} {fam} {} ({} members{}): {bad} of {n} cells not affine",
                            CHIP_NAMES[c],
                            members.len(),
                            if strict_only { ", strict" } else { "" }
                        );
                        continue;
                    }
                    found = Some((members, terms_of));
                    break;
                }
                let Some((members, terms_of)) = found else {
                    eprintln!(
                        "S3 CHIP {height} {fam} {}: rows {all_rows:?} -> remainder",
                        CHIP_NAMES[c]
                    );
                    continue;
                };
                let r = members.len();
                let n = rows * width;
                // Affinity is checked only from 5 repeats on (4 values fit any column).
                if r < 5 {
                    eprintln!(
                        "S3 CHIP {height} {fam} {}: {r} repeats, affinity not tested in-block",
                        CHIP_NAMES[c]
                    );
                }
                // Cross-block: each cell's value at member 1 (frame-normalised) and its terms.
                if fam != &'O' {
                    let a1 = FE::from(range_a0[fi][members[1]]);
                    let frame = FE::from(range_a0[fi][members[2]] - range_a0[fi][members[1]]);
                    let norm: Vec<[FE; 4]> = terms_of
                        .iter()
                        .map(|t| {
                            let (b0, st, f, l) = t.unwrap();
                            let v1 = b0 + st;
                            [if st == frame { v1 - a1 } else { v1 }, st, f, l]
                        })
                        .collect();
                    cross.entry((*fam, c)).or_default().push((height, r, norm));
                }
                let b = rows.next_power_of_two().trailing_zeros() as usize;
                let mut base = vec![vec![FE::zero(); 1 << b]; width];
                let mut stride = vec![Vec::new(); width];
                let mut first = vec![Vec::new(); width];
                let mut last = vec![Vec::new(); width];
                for j in 0..rows {
                    for col in 0..width {
                        let (b0, s, f, l) = terms_of[j * width + col].unwrap();
                        base[col][j] = b0;
                        if s != FE::zero() {
                            stride[col].push((j as u32, s));
                        }
                        if f != FE::zero() {
                            first[col].push((j as u32, f));
                        }
                        if l != FE::zero() {
                            last[col].push((j as u32, l));
                        }
                    }
                }
                covered += r * n;
                fcs.push(FamChip {
                    fam: *fam,
                    chip: c,
                    repeats: r,
                    members,
                    rows,
                    b,
                    width,
                    base,
                    stride,
                    first,
                    last,
                });
                fc_ref.push((fi, c));
            }
            refs.push(cols);
        }
        let total_cells: usize = e
            .program
            .groups
            .as_array()
            .iter()
            .map(|g| g.real_rows * g.width)
            .sum();
        let rom_cells: usize = fcs
            .iter()
            .map(|f| {
                f.base
                    .iter()
                    .map(|c| c.iter().filter(|v| **v != FE::zero()).count())
                    .sum::<usize>()
                    + f.stride
                        .iter()
                        .chain(&f.first)
                        .chain(&f.last)
                        .map(Vec::len)
                        .sum::<usize>()
            })
            .sum();
        let counts: Vec<usize> = fcs.iter().map(|f| f.repeats).collect();
        // Per chip: the point, the reference (each page's unrolled rows at the point), the page sum.
        let mut equal = (0usize, 0usize);
        let mut page_terms = 0usize;
        let mut chip_points: Vec<Option<(Vec<FEE>, Vec<Page>, Vec<FEE>)>> = Vec::new();
        for c in 0..NUM_CHIPS {
            let pages = layout(&fcs, &counts, c);
            if pages.is_empty() {
                chip_points.push(None);
                continue;
            }
            page_terms += pages.len();
            let paged: usize = pages.iter().map(|p| 1usize << (p.k + fcs[p.fc].b)).sum();
            let tiled_rows: usize = fcs
                .iter()
                .filter(|f| f.chip == c)
                .map(|f| f.repeats * f.rows)
                .sum();
            let rest = e.program.groups.as_array()[c].real_rows - tiled_rows;
            let n = (paged + rest).next_power_of_two().trailing_zeros() as usize;
            let r = random_point(n, height ^ ((c as u64) << 12));
            let width = fcs
                .iter()
                .filter(|f| f.chip == c)
                .map(|f| f.width)
                .max()
                .unwrap();
            let mut reference = vec![FEE::zero(); width];
            for p in &pages {
                let f = &fcs[p.fc];
                let (fi, _) = fc_ref[p.fc];
                let h = n - f.b - p.k;
                let top = eq_bits(&r[..h], p.offset >> (f.b + p.k));
                for col in 0..f.width {
                    let mut unrolled = vec![FE::zero(); 1 << (f.b + p.k)];
                    for i in 0..(1usize << p.k) {
                        let g = refs[fi][f.members[p.q0 + i]].as_array()[c];
                        for j in 0..g.real_rows {
                            unrolled[(i << f.b) + j] = g.data[j * f.width + col];
                        }
                    }
                    reference[col] += &top * &eval_base(&unrolled, &r[h..]);
                }
            }
            chip_points.push(Some((r, pages, reference)));
        }
        let run = |fcs: &[FamChip],
                   counts: &[usize],
                   pts: &[Option<(Vec<FEE>, Vec<Page>, Vec<FEE>)>]|
         -> Vec<Option<Vec<FEE>>> {
            let sums: Vec<Vec<[FEE; 4]>> = fcs
                .iter()
                .map(|f| {
                    let (r, _, _) = pts[f.chip].as_ref().unwrap();
                    body_sums(f, &r[r.len() - f.b..])
                })
                .collect();
            pts.iter()
                .enumerate()
                .map(|(_, x)| {
                    x.as_ref().map(|(r, pages, reference)| {
                        page_sum(fcs, counts, pages, &sums, r, reference.len())
                    })
                })
                .collect()
        };
        let mut times = Vec::new();
        let mut values = Vec::new();
        for pool in [&pool12, &pool1, &pool12] {
            let t = Instant::now();
            values = pool.install(|| run(&fcs, &counts, &chip_points));
            times.push(t.elapsed().as_secs_f64() * 1e3);
        }
        for (c, x) in chip_points.iter().enumerate() {
            if let (Some((_, _, reference)), Some(v)) = (x, &values[c]) {
                for (a, b) in reference.iter().zip(v) {
                    equal.1 += 1;
                    if a == b {
                        equal.0 += 1;
                    }
                }
            }
        }
        let fam_desc: Vec<String> = fcs
            .iter()
            .map(|f| format!("{}:{}x{}r{}", f.fam, CHIP_NAMES[f.chip], f.repeats, f.b))
            .collect();
        eprintln!(
            "S3 PAGESUM {height}: {} of {} columns equal | page sum 12 threads {:.2} ms (cold {:.2}), 1 thread {:.2} ms | page-terms {page_terms} | ROM nonzero cells {rom_cells} | tiled cells {covered} of {total_cells} ({:.1} %) | {}",
            equal.0,
            equal.1,
            times[2],
            times[0],
            times[1],
            100.0 * covered as f64 / total_cells as f64,
            fam_desc.join(" ")
        );
        // What is not tiled, by part class.
        let all_parts: Vec<(usize, usize)> = e.parts.iter().map(|p| (p.i0, p.i1)).collect();
        let part_cols = range_columns(&e.program, &all_parts);
        let mut untiled: Vec<i64> = part_cols
            .iter()
            .map(|g| {
                g.as_array()
                    .iter()
                    .map(|c| (c.real_rows * c.width) as i64)
                    .sum()
            })
            .collect();
        for (k, f) in fcs.iter().enumerate() {
            let (fi, _) = fc_ref[k];
            for &m in &f.members {
                let (i0, _) = fams[fi].1[m];
                let part = e
                    .parts
                    .iter()
                    .position(|p| p.i0 <= i0 && i0 < p.i1)
                    .unwrap();
                untiled[part] -= (f.rows * f.width) as i64;
            }
        }
        let mut by_class: Vec<(char, i64, usize)> = Vec::new();
        for (p, u) in e.parts.iter().zip(&untiled) {
            match by_class.iter_mut().find(|(c, _, _)| *c == p.class) {
                Some(x) => {
                    x.1 += u;
                    x.2 += 1;
                }
                None => by_class.push((p.class, *u, 1)),
            }
        }
        eprintln!(
            "S3 REMAINDER {height}: untiled cells by part class (class cells parts): {}",
            by_class
                .iter()
                .map(|(c, u, n)| format!("{c} {:.2}M x{n}", *u as f64 / 1e6))
                .collect::<Vec<_>>()
                .join(", ")
        );
        // Faults: each must change some column's value (the host's value then differs from the
        // claimed one: refused).
        let refused = |vals: &[Option<Vec<FEE>>]| -> usize {
            chip_points
                .iter()
                .zip(vals)
                .map(|(x, v)| match (x, v) {
                    (Some((_, _, reference)), Some(v)) => {
                        reference.iter().zip(v).filter(|(a, b)| a != b).count()
                    }
                    _ => 0,
                })
                .sum()
        };
        if let Some(k) = fcs.iter().position(|f| f.fam == 'K') {
            // (1) a body cell.
            let mut faulty: Vec<FamChip> = Vec::new();
            for (i, f) in fcs.iter().enumerate() {
                let mut base = f.base.clone();
                if i == k {
                    base[0][0] += FE::one();
                }
                faulty.push(FamChip {
                    fam: f.fam,
                    chip: f.chip,
                    repeats: f.repeats,
                    members: f.members.clone(),
                    rows: f.rows,
                    b: f.b,
                    width: f.width,
                    base,
                    stride: f.stride.clone(),
                    first: f.first.clone(),
                    last: f.last.clone(),
                });
            }
            let v = pool12.install(|| run(&faulty, &counts, &chip_points));
            eprintln!(
                "S3 FAULT {height} body-cell (K {} col 0 row 0 +1): {} columns differ -> {}",
                CHIP_NAMES[fcs[k].chip],
                refused(&v),
                if refused(&v) > 0 {
                    "REFUSED"
                } else {
                    "ACCEPTED"
                }
            );
            // (2) a count: one K repeat fewer in the schedule.
            let mut c2 = counts.clone();
            for (i, f) in fcs.iter().enumerate() {
                if f.fam == 'K' {
                    c2[i] -= 1;
                }
            }
            let pts2: Vec<_> = chip_points
                .iter()
                .enumerate()
                .map(|(c, x)| {
                    x.as_ref().map(|(r, _, reference)| {
                        (r.clone(), layout(&fcs, &c2, c), reference.clone())
                    })
                })
                .collect();
            let v = pool12.install(|| run(&fcs, &c2, &pts2));
            eprintln!(
                "S3 FAULT {height} count (K repeats {} -> {}): {} columns differ -> {}",
                fcs[k].repeats,
                fcs[k].repeats - 1,
                refused(&v),
                if refused(&v) > 0 {
                    "REFUSED"
                } else {
                    "ACCEPTED"
                }
            );
            // (3) a page base: K's largest page moved up by its own size.
            let c = fcs[k].chip;
            let mut pts3: Vec<_> = chip_points.clone();
            if let Some((_, pages, _)) = pts3[c].as_mut() {
                let p = pages.iter_mut().find(|p| p.fc == k).unwrap();
                p.offset += 1usize << (p.k + fcs[k].b);
            }
            let v = pool12.install(|| run(&fcs, &counts, &pts3));
            eprintln!(
                "S3 FAULT {height} page-base (K {} first page +size): {} columns differ -> {}",
                CHIP_NAMES[c],
                refused(&v),
                if refused(&v) > 0 {
                    "REFUSED"
                } else {
                    "ACCEPTED"
                }
            );
        }
    }
    // Cross-block: the same terms on every block? (value at member 1, frame-normalised; stride;
    // first; last). A base that differs with the same stride is an address the body reads
    // outside its own frame (the front, a literal): it needs a base of its own in the schedule.
    let mut keys: Vec<&(char, usize)> = cross.keys().collect();
    keys.sort();
    for key in keys {
        let v = &cross[key];
        let (h0, r0, n0) = &v[0];
        for (h, r, n) in &v[1..] {
            if n.len() != n0.len() {
                eprintln!(
                    "S3 CROSS {} {}: {h0} vs {h}: cells {} vs {}",
                    key.0,
                    CHIP_NAMES[key.1],
                    n0.len(),
                    n.len()
                );
                continue;
            }
            let mut diff = [0usize; 4];
            let mut deltas: HashMap<u64, usize> = HashMap::new();
            for (a, b) in n0.iter().zip(n) {
                for t in 0..4 {
                    if a[t] != b[t] {
                        diff[t] += 1;
                    }
                }
                if a[0] != b[0] && a[1] == b[1] {
                    *deltas
                        .entry(GoldilocksField::canonical((b[0] - a[0]).value()))
                        .or_default() += 1;
                }
            }
            let mut top: Vec<(u64, usize)> = deltas.into_iter().collect();
            top.sort_by_key(|x| std::cmp::Reverse(x.1));
            let shown: Vec<String> = top
                .iter()
                .take(4)
                .map(|(d, c)| format!("{d}:{c}"))
                .collect();
            eprintln!(
                "S3 CROSS {} {}: {h0} (R {r0}) vs {h} (R {r}): cells {} | differ base {} stride {} first {} last {} | base deltas {} distinct, top {}",
                key.0,
                CHIP_NAMES[key.1],
                n0.len(),
                diff[0],
                diff[1],
                diff[2],
                diff[3],
                top.len(),
                shown.join(" ")
            );
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Stamping (D-KEYS-ROOTCAUSE path 5): a fixed level-1 body stamped from two emitted repeats.
// Every linear field (addresses, hint arenas and indices, public indices, cap-table tags) of
// repeat m is repeat 1's plus (m - 1) times the repeat-2-minus-repeat-1 difference; every other
// field must be equal.

/// Every linear field of `instr`, mutably.
fn for_each_lin(instr: &mut Instr, f: &mut impl FnMut(&mut u64)) {
    fn via(x: &mut u32, f: &mut impl FnMut(&mut u64)) {
        let mut v = u64::from(*x);
        f(&mut v);
        *x = v as u32;
    }
    for_each_addr(instr, &mut |a: &mut Addr| f(&mut a.0));
    match instr {
        Instr::Hint { arena, index, .. } => {
            via(arena, f);
            via(index, f);
        }
        Instr::Public { index, .. } => via(index, f),
        Instr::CapTable(t) => via(&mut t.tag, f),
        Instr::B2l(k) => {
            if let Some(c) = &mut k.ctr {
                f(&mut c.0);
            }
        }
        _ => {}
    }
}

struct Stamp {
    t1: Vec<Instr>,
    start: Vec<u32>,
    flat: Vec<u64>,
}

fn short(i: &Instr) -> String {
    let s = format!("{i:?}");
    s.chars().take(240).collect()
}

fn learn(t1: &[Instr], t2: &[Instr]) -> Result<Stamp, String> {
    if t1.len() != t2.len() {
        return Err(format!("lengths {} vs {}", t1.len(), t2.len()));
    }
    let mut start = vec![u32::MAX; t1.len()];
    let mut flat = Vec::new();
    for j in 0..t1.len() {
        let (mut a, mut b) = (t1[j].clone(), t2[j].clone());
        let mut fa = Vec::new();
        for_each_lin(&mut a, &mut |v| {
            fa.push(*v);
            *v = 0;
        });
        let mut fb = Vec::new();
        for_each_lin(&mut b, &mut |v| {
            fb.push(*v);
            *v = 0;
        });
        if fa.len() != fb.len() || a != b {
            return Err(format!("instr {j}: {} vs {}", short(&t1[j]), short(&t2[j])));
        }
        if fa != fb {
            start[j] = flat.len() as u32;
            flat.extend(fa.iter().zip(&fb).map(|(x, y)| y.wrapping_sub(*x)));
        }
    }
    Ok(Stamp {
        t1: t1.to_vec(),
        start,
        flat,
    })
}

impl Stamp {
    /// Repeat `1 + m` (wrapping: `m = u64::MAX` is repeat 0).
    fn stamp(&self, m: u64) -> Vec<Instr> {
        self.t1
            .par_iter()
            .zip(self.start.par_iter())
            .map(|(ins, &s)| {
                let mut x = ins.clone();
                if s != u32::MAX {
                    let mut i = s as usize;
                    for_each_lin(&mut x, &mut |v| {
                        *v = v.wrapping_add(m.wrapping_mul(self.flat[i]));
                        i += 1;
                    });
                }
                x
            })
            .collect()
    }
}

#[test]
#[ignore = "stamping: needs TILED_P3_FIXTURES; box CPU only"]
fn tiled_p3_stamp() {
    for height in [25481021u64] {
        let plan = plan_of(height);
        let e = emit(&plan, false);
        eprintln!(
            "S5 EMIT {height}: emit {:.3}s compile {:.3}s instrs {} (route-2 leaf)",
            e.emit_s,
            e.compile_s,
            e.program.instrs.len()
        );
        for class in ['K', 'C', 'F'] {
            let reps = repeats(&e.parts, class);
            if reps.len() < 4 {
                continue;
            }
            let body = |p: &Part| &e.program.instrs[p.i0..p.i1];
            let t = Instant::now();
            let learned = learn(body(&reps[1]), body(&reps[2]));
            let learn_s = t.elapsed().as_secs_f64();
            let st = match learned {
                Err(why) => {
                    eprintln!("S5 STAMP {height} {class}: not stampable from repeats 1-2: {why}");
                    continue;
                }
                Ok(st) => st,
            };
            let moving = st.start.iter().filter(|&&s| s != u32::MAX).count();
            let t = Instant::now();
            let stamped: Vec<Vec<Instr>> =
                (3..reps.len()).map(|i| st.stamp((i - 1) as u64)).collect();
            let stamp_s = t.elapsed().as_secs_f64();
            let emitted_s: f64 = reps[3..].iter().map(|p| p.emit_s).sum();
            let mut report = Vec::new();
            for (k, s) in stamped.iter().enumerate() {
                let p = &reps[3 + k];
                let real = body(p);
                let bad = s.iter().zip(real).filter(|(a, b)| a != b).count()
                    + s.len().abs_diff(real.len());
                if bad > 0 && report.len() < 3 {
                    if let Some((a, b)) = s.iter().zip(real).find(|(a, b)| a != b) {
                        eprintln!(
                            "S5 MISMATCH {height} {class} repeat {}: stamped {} | emitted {}",
                            3 + k,
                            short(a),
                            short(b)
                        );
                    }
                }
                report.push(bad);
            }
            let r0 = st.stamp(u64::MAX);
            let r0_bad = r0
                .iter()
                .zip(body(&reps[0]))
                .filter(|(a, b)| a != b)
                .count()
                + r0.len().abs_diff(reps[0].i1 - reps[0].i0);
            eprintln!(
                "S5 STAMP {height} {class}: {} repeats stamped in {:.1} ms (emitted in {:.1} ms; learn {:.1} ms); instrs with moving fields {moving} of {}; mismatched instrs per stamped repeat {report:?}; repeat 0 from the same law: {r0_bad} mismatched",
                reps.len() - 3,
                stamp_s * 1e3,
                emitted_s * 1e3,
                learn_s * 1e3,
                st.t1.len()
            );
        }
    }
}

/// Every address operand of `instr`, mutably (as `route2_cache_tests`).
#[allow(dead_code)]
fn for_each_addr(instr: &mut Instr, f: &mut impl FnMut(&mut Addr)) {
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

// ---------------------------------------------------------------------------------------------
// L1 uniform (round 3, step 5 prep): today's leaf (Ladders) census of the constant call sites and
// of affinity per class (K, C, W, F, P), on the program as the builder emits it now.

use super::super::builder::ConstLogEntry as LogEntry;

fn site(l: &std::panic::Location<'_>) -> String {
    format!("{}:{}", l.file().rsplit('/').next().unwrap_or(""), l.line())
}

#[test]
#[ignore = "l1 uniform: needs TILED_P3_FIXTURES; box CPU only"]
fn l1u_census() {
    use std::collections::{BTreeMap, BTreeSet};
    let mut per_class: HashMap<char, Vec<(u64, u64, Vec<Vec<FE>>)>> = HashMap::new();
    let mut release: Option<BTreeSet<[u64; 4]>> = None;
    for height in BLOCKS {
        let t = Instant::now();
        let plan = plan_with(height, PreparedRootsFrom::Commit);
        let plan_s = t.elapsed().as_secs_f64();
        super::super::builder::CONST_LOG.with(|l| *l.borrow_mut() = Some(Vec::new()));
        let e = emit(&plan, false);
        let log: Vec<LogEntry> =
            super::super::builder::CONST_LOG.with(|l| l.borrow_mut().take().unwrap());
        let classes: String = e.parts.iter().map(|p| p.class).collect();
        let rows = e.program.instrs.len();
        let called: BTreeSet<[u64; 4]> = e
            .parts
            .iter()
            .filter(|p| p.class != 'f' && p.class != 't')
            .flat_map(|p| log[p.c0..p.c1].iter().map(|x| x.1))
            .collect();
        release = Some(match release.take() {
            None => called,
            Some(r) => r.intersection(&called).copied().collect(),
        });
        eprintln!(
            "L1U EMIT {height}: plan {plan_s:.3}s emit {:.3}s compile {:.3}s instrs {rows} addrs {} parts {classes} const calls {}",
            e.emit_s,
            e.compile_s,
            e.program.num_addrs,
            log.len()
        );
        for p in &e.parts {
            let consts = e.program.instrs[p.i0..p.i1]
                .iter()
                .filter(|i| matches!(i, Instr::Const { .. }))
                .count();
            eprintln!(
                "L1U PART {height} {} instrs {} addrs {} at {} consts {} calls {} misses {}",
                p.class,
                p.i1 - p.i0,
                p.a1 - p.a0,
                p.a0,
                consts,
                p.c1 - p.c0,
                log[p.c0..p.c1].iter().filter(|x| x.2).count()
            );
        }
        // Constant call sites per class: a site whose value sequence differs between repeats is
        // per-instance; a structural site's misses after the front are release candidates.
        let mut class_set: Vec<char> = e.parts.iter().map(|p| p.class).collect();
        class_set.sort_unstable();
        class_set.dedup();
        for &class in &class_set {
            let reps: Vec<&Part> = e.parts.iter().filter(|p| p.class == class).collect();
            let mut sites: BTreeMap<String, Vec<Vec<([u64; 4], bool)>>> = BTreeMap::new();
            for (q, p) in reps.iter().enumerate() {
                for (loc, v, miss) in &log[p.c0..p.c1] {
                    let seqs = sites
                        .entry(site(loc))
                        .or_insert_with(|| vec![Vec::new(); reps.len()]);
                    seqs[q].push((*v, *miss));
                }
            }
            for (name, seqs) in &sites {
                let vals: Vec<Vec<[u64; 4]>> = seqs
                    .iter()
                    .map(|s| s.iter().map(|x| x.0).collect())
                    .collect();
                let varies = vals.iter().any(|v| *v != vals[0]);
                let misses: Vec<usize> = seqs
                    .iter()
                    .map(|s| s.iter().filter(|x| x.1).count())
                    .collect();
                let calls: Vec<usize> = seqs.iter().map(|s| s.len()).collect();
                if varies {
                    let mut distinct: Vec<u64> = vals.iter().flatten().map(|v| v[0]).collect();
                    distinct.sort_unstable();
                    distinct.dedup();
                    let missed: Vec<Vec<u64>> = seqs
                        .iter()
                        .map(|s| s.iter().filter(|x| x.1).map(|x| x.0[0]).take(4).collect())
                        .collect();
                    // The first call whose value differs from repeat 0's, per repeat.
                    let first_diff: Vec<Option<usize>> = vals
                        .iter()
                        .map(|v| v.iter().zip(vals[0].iter()).position(|(x, y)| x != y))
                        .collect();
                    eprintln!(
                        "L1U SITE {height} {class} PER-INSTANCE {name}: calls {calls:?} misses {misses:?} distinct {} e.g. {:?} missed {missed:?} first diff {first_diff:?}",
                        distinct.len(),
                        &distinct[..distinct.len().min(6)]
                    );
                } else if class != 'f' && misses.iter().any(|&m| m > 0) {
                    eprintln!(
                        "L1U SITE {height} {class} STRUCT-MISS {name}: calls {calls:?} misses {misses:?}"
                    );
                }
            }
        }
        // The data-shaped groups' tables: a kind is a (kind, log height) list.
        let tables = plan.leaf_group_tables_for_test();
        let groups: Vec<&Part> = e
            .parts
            .iter()
            .filter(|p| p.class != 'f' && p.class != 't')
            .collect();
        for (g, p) in groups.iter().enumerate() {
            if matches!(p.class, 'F' | 'W' | 'P' | 'E') {
                let rows = compiler::emit_rows(&e.program.instrs[p.i0..p.i1], 0, 0)
                    .take_groups()
                    .as_array()
                    .iter()
                    .map(|c| c.real_rows)
                    .collect::<Vec<_>>();
                eprintln!(
                    "L1U KIND {height} {} instrs {} tables {:?} chip rows {rows:?}",
                    p.class,
                    p.i1 - p.i0,
                    tables[g]
                );
            }
        }
        for class in ['K', 'C', 'W', 'F', 'P'] {
            if let Some((frame, norm)) = census_class(height, class, &e, false) {
                eprintln!(
                    "L1U DIGEST {height} {class}: {} (frame {frame})",
                    digest(&norm)
                );
                per_class
                    .entry(class)
                    .or_default()
                    .push((height, frame, norm));
            }
        }
    }
    let release = release.unwrap_or_default();
    eprintln!("L1U RELEASE candidates {}", release.len());
    if let Some(out) = std::env::var_os("L1U_RELEASE_OUT") {
        let mut text = String::new();
        for v in &release {
            text.push_str(&format!(
                "    [{:#x}, {:#x}, {:#x}, {:#x}],\n",
                v[0], v[1], v[2], v[3]
            ));
        }
        std::fs::write(out, text).unwrap();
    }
    for (class, v) in &per_class {
        let (h0, f0, n0) = &v[0];
        for (h, f, n) in &v[1..] {
            let mut same = 0usize;
            let mut differ = 0usize;
            let mut by_chip = Vec::new();
            for (c, (a, b)) in n0.iter().zip(n.iter()).enumerate() {
                if a.len() != b.len() {
                    by_chip.push(format!("{} len {} vs {}", CHIP_NAMES[c], a.len(), b.len()));
                    differ += a.len().max(b.len());
                    continue;
                }
                // Base deltas of the differing cells (every 4th entry is a base).
                let mut deltas: BTreeMap<i128, usize> = BTreeMap::new();
                let mut d = 0usize;
                for (k, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                    if x != y {
                        d += 1;
                        if k % 4 == 0 {
                            let (x, y) = (
                                GoldilocksField::canonical(x.value()) as i128,
                                GoldilocksField::canonical(y.value()) as i128,
                            );
                            *deltas.entry(y - x).or_default() += 1;
                        }
                    }
                }
                if d > 0 {
                    let mut top: Vec<(i128, usize)> = deltas.into_iter().collect();
                    top.sort_by_key(|x| std::cmp::Reverse(x.1));
                    by_chip.push(format!(
                        "{} {d} (deltas {}: {:?})",
                        CHIP_NAMES[c],
                        top.len(),
                        &top[..top.len().min(5)]
                    ));
                }
                differ += d;
                same += a.len() - d;
            }
            eprintln!(
                "L1U CROSS {class} {h0} vs {h}: frames {f0} / {f}; normalised terms equal {same}, differ {differ} [{}]",
                by_chip.join(", ")
            );
        }
    }
}
