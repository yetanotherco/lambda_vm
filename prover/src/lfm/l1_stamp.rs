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
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use math::field::traits::IsPrimeField;
use rayon::prelude::*;

use super::builder::{ArenaSchema, LfmProgramSource};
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

/// One tuple's level 1 as bodies and a schedule.
pub(crate) struct L1Bodies {
    /// Per part in emission order: the body, the interior repeat `j`, the part's length.
    parts: Vec<(usize, u64, usize)>,
    bodies: Vec<Body>,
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

/// `instr` with its multiplicities zeroed (the compile writes them).
fn zero_mults(instr: &Instr) -> Instr {
    let mut x = instr.clone();
    super::compiler::backfill(&mut x, &mut |_| 0);
    x
}

/// `instr`'s linear fields, and `instr` with them and its multiplicities zeroed.
fn split_lin(instr: &Instr) -> (Instr, Vec<u64>) {
    let mut x = zero_mults(instr);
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
    let pairs: Option<Vec<Option<Vec<(u64, u64)>>>> = t0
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
    let r0: Vec<Instr> = t0.par_iter().map(zero_mults).collect();
    let body = Body::Affine { r0, start, flat };
    // Every further repeat must be the stamp of the body.
    let ok = reps.iter().enumerate().skip(2).all(|(j, r)| {
        r.par_iter()
            .enumerate()
            .all(|(i, x)| stamp_one(&body, i, j as u64) == zero_mults(x))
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
                    let v: Vec<Instr> = slice(i).par_iter().map(zero_mults).collect();
                    rom += v.len();
                    parts[i] = (bodies.len(), 0, v.len());
                    bodies.push(Body::Copy(v));
                    copied += 1;
                }
            }
        }
    }
    let stats = format!(
        "parts {} | affine interiors {affine} | copied parts {copied} | ROM instrs {rom} of {}",
        keys.len(),
        program.instrs.len()
    );
    Ok(L1Bodies {
        parts,
        bodies,
        num_addrs: program.num_addrs,
        arena_schema: program.arena_schema.clone(),
        public_len: program.public_len,
        marks,
        part_ends: part_ends.to_vec(),
        total: program.instrs.len(),
        stats,
    })
}

/// Level 1's source stamped from `bodies`: every part in parallel, then the read counts.
pub(crate) fn stamp(bodies: &L1Bodies) -> LfmProgramSource {
    let mut instrs: Vec<Instr> = Vec::with_capacity(bodies.total);
    {
        let spare = &mut instrs.spare_capacity_mut()[..bodies.total];
        let mut slots: Vec<&mut [MaybeUninit<Instr>]> = Vec::with_capacity(bodies.parts.len());
        let mut rest = spare;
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
                    s.write(stamp_one(body, i, j));
                });
            });
    }
    // SAFETY: every one of the first `total` slots was written above (the parts tile them).
    unsafe { instrs.set_len(bodies.total) };
    let counts: Vec<AtomicU64> = (0..bodies.num_addrs)
        .into_par_iter()
        .map(|_| AtomicU64::new(0))
        .collect();
    instrs.par_chunks(1 << 14).for_each(|chunk| {
        let mut reads = Vec::new();
        for i in chunk {
            reads.clear();
            i.reads_into(&mut reads);
            for a in &reads {
                counts[a.0 as usize].fetch_add(1, Ordering::Relaxed);
            }
        }
    });
    let read_counts: Vec<u64> = counts.into_par_iter().map(AtomicU64::into_inner).collect();
    LfmProgramSource {
        instrs,
        num_addrs: bodies.num_addrs,
        read_counts,
        arena_schema: bodies.arena_schema.clone(),
        public_len: bodies.public_len,
    }
}
