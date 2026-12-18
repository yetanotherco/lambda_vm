//! Design A (PoC): the fixed chain's level 1 stamped from bodies, never emitted.
//!
//! A level-1 program of the route-2 leaf is a front, the groups and a tail. With every route-2
//! group's constants in a pool of its own (`LfmBuilder::set_site_consts`) and the group index a
//! cell of the body, every repeat of a class after its first is one affine body: repeat `j` of the
//! interior is `r0` with every linear field (addresses, hint and public indices, cap tags, B2L
//! counters, constant values) `v0 + j * step`. Here the bodies are cut from an emitted program
//! (per tuple, PoC: one ROM across tuples is design A's coverage step) and a later block of the
//! tuple is stamped from them: front, tail, one-off parts and first repeats copied, interiors
//! stamped, read counts recounted, then the real compile.

use std::collections::HashMap;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use math::field::traits::IsPrimeField;
use rayon::prelude::*;

use super::builder::ArenaSchema;
use super::compiler::LfmProgram;
use super::instr::{Addr, B2lCv, B2lHalf, B3lBlock, B3lCv, Instr};
use super::program_cache::ProgramKey;
use crate::tables::types::{FE, GoldilocksField};

static ON: AtomicBool = AtomicBool::new(false);

/// Design A's level-1 route for this process (`prove --fixed=stamp`).
pub fn set_on(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

pub(crate) fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

fn cache() -> &'static Mutex<HashMap<ProgramKey, Arc<L1Bodies>>> {
    static C: OnceLock<Mutex<HashMap<ProgramKey, Arc<L1Bodies>>>> = OnceLock::new();
    C.get_or_init(Default::default)
}

pub(crate) fn check_out(key: &ProgramKey) -> Option<Arc<L1Bodies>> {
    cache().lock().ok()?.get(key).cloned()
}

pub(crate) fn check_in(key: ProgramKey, bodies: L1Bodies) {
    if let Ok(mut c) = cache().lock() {
        c.insert(key, Arc::new(bodies));
    }
}

enum Body {
    /// Copied as is: the front, the tail, a one-off part, a first repeat, or a repeat that is
    /// not affine.
    Copy(Vec<Instr>),
    /// The interior of a class: repeat 0 and, per instruction that moves, its linear fields'
    /// `(v0, step)` pairs from `start[i]` in `flat` (`u32::MAX`: the instruction does not move).
    Affine {
        r0: Vec<Instr>,
        start: Vec<u32>,
        flat: Vec<u64>,
    },
}

/// One chip's rows of a part: rows, width, the cells (row-major).
type ChipData = (usize, usize, Vec<FE>);

/// A body's columns, chip by chip.
enum Cols {
    /// A copied part's rows.
    One(Vec<ChipData>),
    /// An affine interior: repeat 0's rows and the per-cell step.
    Affine(Vec<ChipData>, Vec<Vec<FE>>),
    /// An interior whose rows are not affine: every repeat's.
    PerRep(Vec<Vec<ChipData>>),
}

/// One tuple's level 1 as bodies and a schedule.
pub(crate) struct L1Bodies {
    /// Per part in emission order: the body, the interior repeat `j`, the part's length.
    parts: Vec<(usize, u64, usize)>,
    bodies: Vec<Body>,
    cols: Vec<Cols>,
    greedy_lean_tail: bool,
    lean_tail: Option<u32>,
    num_addrs: u64,
    arena_schema: ArenaSchema,
    public_len: u32,
    /// The program's arena marks (front, each group).
    pub(crate) marks: Vec<u32>,
    /// Each part's (instruction end, address end): front, each group, tail.
    pub(crate) part_ends: Vec<(usize, u64)>,
    total: usize,
    /// For the log: bodies, affine interiors, copied repeats, instructions in the ROM.
    pub(crate) stats: String,
}

pub(crate) fn for_each_addr(instr: &mut Instr, f: &mut impl FnMut(&mut Addr)) {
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

/// Every linear field of `instr`, in one fixed order (constant values last).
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
        Instr::Const { value, .. } => {
            for lane in value.iter_mut() {
                let mut v = GoldilocksField::canonical(lane.value());
                f(&mut v);
                *lane = FE::from(v);
            }
        }
        _ => {}
    }
}

/// `instr`'s linear fields, and `instr` with them zeroed (its multiplicities kept: a body's
/// multiplicities must be the same in every repeat).
fn split_lin(instr: &Instr) -> (Instr, Vec<u64>) {
    let mut x = instr.clone();
    let mut v = Vec::new();
    for_each_lin(&mut x, &mut |f| {
        v.push(*f);
        *f = 0;
    });
    (x, v)
}

/// The interior body of `reps` (two or more parts of one class): repeat 0 and the step to repeat
/// 1, every further repeat checked against it. `None` when a repeat is not that affine body.
fn learn(reps: &[&[Instr]]) -> Option<Body> {
    let (t0, t1) = (reps[0], reps[1]);
    if reps.iter().any(|r| r.len() != t0.len()) {
        return None;
    }
    type Moves = Option<Vec<(u64, u64)>>;
    let pairs: Option<Vec<Moves>> = t0
        .par_iter()
        .zip(t1.par_iter())
        .map(|(a, b)| {
            let (xa, va) = split_lin(a);
            let (xb, vb) = split_lin(b);
            if xa != xb || va.len() != vb.len() {
                return None;
            }
            Some((va != vb).then(|| {
                va.iter()
                    .zip(&vb)
                    .map(|(x, y)| (*x, y.wrapping_sub(*x)))
                    .collect()
            }))
        })
        .collect();
    let pairs = pairs?;
    let mut start = vec![u32::MAX; t0.len()];
    let mut flat = Vec::new();
    for (i, p) in pairs.iter().enumerate() {
        if let Some(p) = p {
            start[i] = flat.len() as u32;
            for (v0, s) in p {
                flat.push(*v0);
                flat.push(*s);
            }
        }
    }
    let r0: Vec<Instr> = t0.to_vec();
    let body = Body::Affine { r0, start, flat };
    // Every further repeat must be the stamp of the body.
    let ok = reps.iter().enumerate().skip(2).all(|(j, r)| {
        r.par_iter()
            .enumerate()
            .all(|(i, x)| stamp_one(&body, i, j as u64) == *x)
    });
    ok.then_some(body)
}

fn stamp_one(body: &Body, i: usize, j: u64) -> Instr {
    match body {
        Body::Copy(v) => v[i].clone(),
        Body::Affine { r0, start, flat } => {
            let mut x = r0[i].clone();
            if start[i] != u32::MAX && j != 0 {
                let mut at = start[i] as usize;
                for_each_lin(&mut x, &mut |f| {
                    *f = flat[at].wrapping_add(j.wrapping_mul(flat[at + 1]));
                    at += 2;
                });
            }
            x
        }
    }
}

/// The bodies of `program` (a closed level-1 program) whose parts end at `ends` (front, each
/// group, tail) with body keys `keys` ([`super::whir_block::WhirBlockPlan::l1_part_keys`]).
pub(crate) fn extract(
    program: &LfmProgram,
    part_ends: &[(usize, u64)],
    keys: &[u8],
    marks: Vec<u32>,
) -> Result<L1Bodies, String> {
    let ends: Vec<usize> = part_ends.iter().map(|e| e.0).collect();
    if ends.len() != keys.len() || ends.last().copied() != Some(program.instrs.len()) {
        return Err(format!(
            "design A: {} part ends for {} keys, last {:?} of {} instructions",
            ends.len(),
            keys.len(),
            ends.last(),
            program.instrs.len()
        ));
    }
    let ranges: Vec<(usize, usize)> = ends
        .iter()
        .enumerate()
        .map(|(i, &e)| (if i == 0 { 0 } else { ends[i - 1] }, e))
        .collect();
    let slice = |i: usize| &program.instrs[ranges[i].0..ranges[i].1];
    let mut order: Vec<u8> = Vec::new();
    let mut by_key: HashMap<u8, Vec<usize>> = HashMap::new();
    for (i, k) in keys.iter().enumerate() {
        by_key.entry(*k).or_insert_with(|| {
            order.push(*k);
            Vec::new()
        });
        by_key.get_mut(k).unwrap().push(i);
    }
    let mut bodies = Vec::new();
    let mut parts = vec![(0usize, 0u64, 0usize); keys.len()];
    let (mut affine, mut copied, mut rom) = (0usize, 0usize, 0usize);
    for k in order {
        let at = &by_key[&k];
        let interior = k & 0x80 == 0 && !matches!(k, b'f' | b't' | b'k') && at.len() >= 2;
        let learned = if interior {
            let reps: Vec<&[Instr]> = at.iter().map(|&i| slice(i)).collect();
            learn(&reps)
        } else {
            None
        };
        match learned {
            Some(body) => {
                if let Body::Affine { r0, .. } = &body {
                    rom += r0.len();
                }
                let b = bodies.len();
                bodies.push(body);
                affine += 1;
                for (j, &i) in at.iter().enumerate() {
                    parts[i] = (b, j as u64, slice(i).len());
                }
            }
            None => {
                for &i in at {
                    let v: Vec<Instr> = slice(i).to_vec();
                    rom += v.len();
                    parts[i] = (bodies.len(), 0, v.len());
                    bodies.push(Body::Copy(v));
                    copied += 1;
                }
            }
        }
    }
    // Every part's rows per chip (the compile's rows, from the lean heads' ordinals before it).
    let firsts: Vec<(usize, usize)> = {
        let counts: Vec<(usize, usize)> = ranges
            .par_iter()
            .map(|&(a, b)| {
                let p = &program.instrs[a..b];
                (
                    p.iter().filter(|i| matches!(i, Instr::B3l(_))).count(),
                    p.iter().filter(|i| matches!(i, Instr::B2l(_))).count(),
                )
            })
            .collect();
        let mut at = (0, 0);
        counts
            .iter()
            .map(|c| {
                let f = at;
                at.0 += c.0;
                at.1 += c.1;
                f
            })
            .collect()
    };
    let rows: Vec<Vec<ChipData>> = ranges
        .par_iter()
        .zip(firsts.par_iter())
        .map(|(&(a, b), &(b3, b2))| {
            let g = super::compiler::emit_rows(&program.instrs[a..b], b3, b2).take_groups();
            g.as_array()
                .iter()
                .map(|c| {
                    (
                        c.real_rows,
                        c.width,
                        c.data[..c.real_rows * c.width].to_vec(),
                    )
                })
                .collect()
        })
        .collect();
    // Each body's columns: a copy's own rows; an affine interior's repeat 0 and step, checked on
    // every repeat (else every repeat's rows kept).
    let mut cols: Vec<Cols> = Vec::with_capacity(bodies.len());
    let mut col_fallbacks = 0usize;
    for (b, body) in bodies.iter().enumerate() {
        let reps: Vec<usize> = (0..parts.len()).filter(|&i| parts[i].0 == b).collect();
        match body {
            Body::Copy(_) => cols.push(Cols::One(rows[reps[0]].clone())),
            Body::Affine { .. } => {
                let r0 = &rows[reps[0]];
                let r1 = &rows[reps[1]];
                let same_shape = reps.iter().all(|&i| {
                    rows[i]
                        .iter()
                        .zip(r0)
                        .all(|(x, y)| x.0 == y.0 && x.1 == y.1)
                });
                let step: Vec<Vec<FE>> = r0
                    .iter()
                    .zip(r1)
                    .map(|(x, y)| {
                        x.2.par_iter()
                            .zip(y.2.par_iter())
                            .map(|(a, b)| *b - *a)
                            .collect()
                    })
                    .collect();
                let affine = same_shape
                    && reps.iter().enumerate().skip(2).all(|(j, &i)| {
                        let jf = FE::from(j as u64);
                        rows[i].iter().zip(r0).zip(&step).all(|((x, y), st)| {
                            x.2.par_iter()
                                .zip(y.2.par_iter().zip(st.par_iter()))
                                .all(|(v, (a, s))| *v == *a + jf * *s)
                        })
                    });
                if affine {
                    cols.push(Cols::Affine(r0.clone(), step));
                } else {
                    col_fallbacks += 1;
                    cols.push(Cols::PerRep(
                        reps.iter().map(|&i| rows[i].clone()).collect(),
                    ));
                }
            }
        }
    }
    let stats = format!(
        "parts {} | affine interiors {affine} (column fallbacks {col_fallbacks}) | copied parts \
         {copied} | ROM instrs {rom} of {}",
        keys.len(),
        program.instrs.len()
    );
    Ok(L1Bodies {
        parts,
        bodies,
        cols,
        greedy_lean_tail: program.greedy_lean_tail,
        lean_tail: program.lean_tail,
        num_addrs: program.num_addrs,
        arena_schema: program.arena_schema.clone(),
        public_len: program.public_len,
        marks,
        part_ends: part_ends.to_vec(),
        total: program.instrs.len(),
        stats,
    })
}

impl L1Bodies {
    pub(crate) fn num_addrs(&self) -> u64 {
        self.num_addrs
    }
}

/// Level 1 stamped whole from `bodies`: instructions (multiplicities included) and every chip's
/// columns, written in place, no compile. The executor's setup is the caller's.
pub(crate) fn stamp_program(bodies: &L1Bodies) -> LfmProgram {
    let (instrs, groups) = rayon::join(|| stamp_instrs(bodies), || stamp_columns(bodies));
    assemble(bodies, instrs, groups)
}

/// The program of `bodies` from its stamped instructions and columns.
pub(crate) fn assemble(
    bodies: &L1Bodies,
    instrs: Vec<Instr>,
    groups: super::compiler::LfmColumnGroups,
) -> LfmProgram {
    LfmProgram {
        instrs,
        num_addrs: bodies.num_addrs,
        arena_schema: bodies.arena_schema.clone(),
        public_len: bodies.public_len,
        groups,
        greedy_lean_tail: bodies.greedy_lean_tail,
        lean_tail: bodies.lean_tail,
    }
}

/// Level 1's instructions stamped from `bodies` (multiplicities included).
pub(crate) fn stamp_instrs(bodies: &L1Bodies) -> Vec<Instr> {
    {
        {
            let mut instrs: Vec<Instr> = Vec::with_capacity(bodies.total);
            {
                let spare = &mut instrs.spare_capacity_mut()[..bodies.total];
                let mut slots: Vec<&mut [MaybeUninit<Instr>]> =
                    Vec::with_capacity(bodies.parts.len());
                let mut rest = spare;
                for &(_, _, len) in &bodies.parts {
                    let (head, tail) = rest.split_at_mut(len);
                    slots.push(head);
                    rest = tail;
                }
                slots.into_par_iter().zip(bodies.parts.par_iter()).for_each(
                    |(slot, &(b, j, _))| {
                        let body = &bodies.bodies[b];
                        slot.par_iter_mut().enumerate().for_each(|(i, s)| {
                            s.write(stamp_one(body, i, j));
                        });
                    },
                );
            }
            // SAFETY: every one of the first `total` slots was written above.
            unsafe { instrs.set_len(bodies.total) };
            instrs
        }
    }
}

/// Design A4 (PoC): level 1's instructions stamped over `old`, the buffer of the last stamped
/// program of the tuple (same length): every slot overwritten (the old one dropped as it goes), no
/// allocation. Another length: a fresh stamp.
pub(crate) fn stamp_instrs_in(bodies: &L1Bodies, mut old: Vec<Instr>) -> Vec<Instr> {
    if old.len() != bodies.total {
        return stamp_instrs(bodies);
    }
    {
        let mut slots: Vec<&mut [Instr]> = Vec::with_capacity(bodies.parts.len());
        let mut rest = &mut old[..];
        for &(_, _, len) in &bodies.parts {
            let (head, tail) = rest.split_at_mut(len);
            slots.push(head);
            rest = tail;
        }
        slots
            .into_par_iter()
            .zip(bodies.parts.par_iter())
            .for_each(|(slot, &(b, j, _))| {
                let body = &bodies.bodies[b];
                slot.par_iter_mut().enumerate().for_each(|(i, s)| {
                    *s = stamp_one(body, i, j);
                });
            });
    }
    old
}

/// Level 1's columns stamped from `bodies`, chip by chip, written in place.
pub(crate) fn stamp_columns(bodies: &L1Bodies) -> super::compiler::LfmColumnGroups {
    stamp_columns_in(bodies, None)
}

/// Level 1's columns stamped from `bodies`, each chip into `old`'s buffer of that chip when given
/// (Design A4: the last stamped program of the tuple; its cells are all overwritten).
pub(crate) fn stamp_columns_in(
    bodies: &L1Bodies,
    old: Option<super::compiler::LfmColumnGroups>,
) -> super::compiler::LfmColumnGroups {
    use super::compiler::{ColumnGroup, LfmColumnGroups, NUM_CHIPS};
    let olds: Vec<Option<Vec<FE>>> = match old {
        Some(g) => g
            .into_array_owned()
            .into_iter()
            .map(|g| Some(g.data))
            .collect(),
        None => (0..NUM_CHIPS).map(|_| None).collect(),
    };
    {
        {
            let chips: Vec<ColumnGroup> = (0..NUM_CHIPS)
                .into_par_iter()
                .zip(olds)
                .map(|(c, old)| {
                    // Each part's rows of chip `c`: (body cols, repeat).
                    let of = |b: usize, j: u64| -> (usize, usize) {
                        match &bodies.cols[b] {
                            Cols::One(v) | Cols::Affine(v, _) => (v[c].0, v[c].1),
                            Cols::PerRep(v) => (v[j as usize][c].0, v[j as usize][c].1),
                        }
                    };
                    let width = of(bodies.parts[0].0, bodies.parts[0].1).1;
                    let real_rows: usize = bodies.parts.iter().map(|&(b, j, _)| of(b, j).0).sum();
                    let padded = super::layout::padded_rows(real_rows);
                    let total = padded * width;
                    let mut data: Vec<FE> = match old {
                        Some(mut v) => {
                            v.clear();
                            v.reserve(total);
                            v
                        }
                        None => Vec::with_capacity(total),
                    };
                    {
                        let mut rest = &mut data.spare_capacity_mut()[..total];
                        type Job<'a> = (&'a mut [MaybeUninit<FE>], Option<(usize, u64)>);
                        let mut jobs: Vec<Job<'_>> = Vec::with_capacity(bodies.parts.len() + 1);
                        for &(b, j, _) in &bodies.parts {
                            let (rows, w) = of(b, j);
                            let (head, tail) = rest.split_at_mut(rows * w);
                            jobs.push((head, Some((b, j))));
                            rest = tail;
                        }
                        jobs.push((rest, None));
                        jobs.into_par_iter().for_each(|(dst, src)| match src {
                            None => dst.par_chunks_mut(1 << 15).for_each(|d| {
                                for x in d {
                                    x.write(FE::zero());
                                }
                            }),
                            Some((b, j)) => match &bodies.cols[b] {
                                Cols::One(v) => {
                                    for (x, y) in dst.iter_mut().zip(&v[c].2) {
                                        x.write(*y);
                                    }
                                }
                                Cols::PerRep(v) => {
                                    for (x, y) in dst.iter_mut().zip(&v[j as usize][c].2) {
                                        x.write(*y);
                                    }
                                }
                                Cols::Affine(v, step) => {
                                    let jf = FE::from(j);
                                    dst.par_chunks_mut(1 << 15)
                                        .zip(
                                            v[c].2
                                                .par_chunks(1 << 15)
                                                .zip(step[c].par_chunks(1 << 15)),
                                        )
                                        .for_each(|(d, (a, st))| {
                                            for ((x, a), s) in d.iter_mut().zip(a).zip(st) {
                                                x.write(*a + jf * *s);
                                            }
                                        });
                                }
                            },
                        });
                    }
                    // SAFETY: the parts' rows and the padding tile the first `total` cells.
                    unsafe { data.set_len(total) };
                    ColumnGroup {
                        width,
                        real_rows,
                        padded_rows: padded,
                        data,
                    }
                })
                .collect();
            let arr: [ColumnGroup; NUM_CHIPS] = chips
                .try_into()
                .unwrap_or_else(|_| unreachable!("one group a chip"));
            LfmColumnGroups::from_array(arr)
        }
    }
}
