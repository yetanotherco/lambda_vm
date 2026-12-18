//! Design B (128, round 3), the host side: every level-1 instruction column at a point, from a ROM
//! of bodies and a per-block schedule, against the unrolled program's columns (test only, box CPU).
//!
//! * `schedule_of`: today's leaf (Ladders, uniform literals) emitted with the census scopes on, cut
//!   at the innermost scope into segments; each segment becomes (body, context words). A body is the
//!   segment's column template: every prefix cell is a constant or `word + offset`, where the
//!   words are the segment's write base, its B3L / B2L row bases and one word per outside address
//!   it reads (release constants and address 0 are absolute, so they are part of the body).
//!   Consecutive segments of one body whose words are affine in the repeat index are one entry
//!   (body, count, base and stride per word). The ROM is keyed by the template's digest.
//! * Layout (the paged level 1): per chip, each entry's rows are cut by the binary digits of the
//!   body's rows (pieces of `2^d` rows) and of the count (blocks of `2^k` repeats); a page is one
//!   (piece, block), `2^(k+d)` rows, instance-major; pages are placed largest first, so every page
//!   is aligned. No padding inside a chip.
//! * Evaluator: per chip point `r`, each used body piece is evaluated once at the low `d`
//!   coordinates (its constant part and one sum per (word, column)); a page adds `eq(top, page)`
//!   times the piece, and `eq(top, page)·(base + stride·(q0 + index(mid)))` per word pair.
//!   Multiplicity columns are left out (the B1 witness-multiplicity change frees them).
//! * Check: equal to the MLE of the real program's rows placed by the same layout, at a random
//!   point per chip; four faults refused (a body cell, a repeat count, a page base, a context word).

// Test-only measurement tool: lint relaxations for its analysis code.
#![allow(
    dead_code,
    clippy::needless_range_loop,
    clippy::type_complexity,
    clippy::too_many_arguments,
    clippy::needless_lifetimes
)]

use std::collections::HashMap;
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

use rayon::prelude::*;

use super::builder::census_hook as hook;
use super::compiler::{self, NUM_CHIPS};
use super::instr::{Addr, B2lCv, B2lHalf, B3lBlock, B3lCv, Instr};
use crate::tables::types::{FE, FEE, GoldilocksField};
use math::field::traits::IsPrimeField;

const NONE: u32 = u32::MAX;
thread_local! {
    /// The last emitted plan's prepared-columns line (a report).
    static PREP: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
    /// The last emitted plan's table kinds (AIR names without an index suffix).
    static KINDS: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
}
const W_LOCAL: u32 = 0;
const W_B3: u32 = 1;
const W_B2: u32 = 2;
const W_EXT0: u32 = 3;
const L0: u64 = 1 << 40;
const X0: u64 = 1 << 42;
const SPAN: u64 = 1 << 24;
/// Rule 1 (value slots): a `Const` row that is not a release constant carries its four value lanes
/// as words. In the relocated copies its lane `j` of slot `k` holds `VB + 4k + j` (copy a) and
/// `VB + 4k + j + VMOVE` (copy b), so its cells move by `VMOVE`.
const VB: u64 = 1 << 50;
const VMOVE: u64 = 16;
/// Rule 1 on (the default); the census turns it off to compare.
static VALUE_SLOTS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
fn value_slots() -> bool {
    VALUE_SLOTS.load(std::sync::atomic::Ordering::Relaxed)
}
/// `b` is repeat `q` of an affine word from `a` by `d`, in the integers and in the field.
fn aff(a: u64, b: u64, d: i64, q: i64) -> bool {
    (b as i64).wrapping_sub(a as i64) == d.wrapping_mul(q)
        && ((a < 1 << 62 && b < 1 << 62) || FE::from(b) == FE::from(a) + fe_i64(d) * fe_i64(q))
}
const CHIP_NAMES: [&str; NUM_CHIPS] = [
    "CONST", "BALU", "XALU", "SELECT", "BITDEC", "LANES", "HINT", "PUBLIC", "B3L", "MUX", "CAP",
    "CAP_READ", "B2L",
];

/// A gap's label: its scope's, then the sibling scope it follows (`^` at the start).
fn gap_label(parent: &'static str, prev: &'static str) -> &'static str {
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

/// An instruction kind histogram of `seg` (a diagnostic of new bodies).
fn kinds(seg: &[Instr]) -> String {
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

fn canon(x: &FE) -> u64 {
    GoldilocksField::canonical(x.value())
}

/// One body of the ROM: per chip, its rows' template (row-major), a constant per cell and the word
/// the cell adds (`NONE` for a constant cell).
pub(crate) struct Body {
    rows: [u32; NUM_CHIPS],
    width: [usize; NUM_CHIPS],
    cst: [Vec<FE>; NUM_CHIPS],
    word: [Vec<u32>; NUM_CHIPS],
    n_words: u32,
    /// The first value-slot word (rule 1); `n_words` when the body has none.
    val0: u32,
    n_instrs: u32,
    label: &'static str,
}

impl Body {
    fn cells(&self) -> usize {
        self.cst.iter().map(|c| c.len()).sum()
    }
}

/// One schedule entry: `count` repeats of `body`, word `w` of repeat `q` = `base[w] + q·stride[w]`.
#[derive(Clone)]
pub(crate) struct Entry {
    body: u128,
    first_seg: usize,
    count: u32,
    /// Repeat `q` is segment `first_seg + q·seg_stride`.
    seg_stride: u32,
    base: Vec<u64>,
    stride: Vec<i64>,
}

pub(crate) struct Schedule {
    entries: Vec<Entry>,
    /// Rows per chip (the program's).
    rows: [usize; NUM_CHIPS],
    /// Per segment: its body and its first row per chip (for the reference only).
    seg_body: Vec<u128>,
}

type Rom = Mutex<HashMap<u128, Option<Arc<Body>>>>;
/// Scopes larger than this are always cut (never one body).
const NODE_CAP: usize = 2_000_000;

/// The multiplicity columns per chip (the columns the B1 change takes out of the digest).
fn mult_mask() -> [Vec<bool>; NUM_CHIPS] {
    let g = compiler::emit_rows(&[], 0, 0).take_groups();
    let arr = g.as_array();
    let mut mask: [Vec<bool>; NUM_CHIPS] = arr.map(|c| vec![false; c.width]);
    for (_, grp, cols) in super::validator::mult_columns(&g) {
        let c = arr
            .iter()
            .position(|x| std::ptr::eq(*x, grp))
            .expect("a chip");
        for col in cols {
            mask[c][col] = true;
        }
    }
    mask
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

struct H2(
    std::collections::hash_map::DefaultHasher,
    std::collections::hash_map::DefaultHasher,
);
impl H2 {
    fn new() -> Self {
        use std::hash::Hash;
        let mut b = std::collections::hash_map::DefaultHasher::new();
        0xd5b0u64.hash(&mut b);
        Self(std::collections::hash_map::DefaultHasher::new(), b)
    }
    fn u(&mut self, v: u64) {
        use std::hash::Hasher;
        self.0.write_u64(v);
        self.1.write_u64(v);
    }
    fn fin(&self) -> u128 {
        use std::hash::Hasher;
        ((self.0.finish() as u128) << 64) | self.1.finish() as u128
    }
}

/// Relocates `seg`'s addresses: own writes to `L0 + dl + (a − a_lo)`, absolute ones kept, the rest
/// to `X0 + dx + slot·SPAN + offset`: an outside address one past an outside address the segment
/// already read joins that address's slot at the next offset (a contiguous run read is one word);
/// any other opens a slot whose word is the address. Slots by first appearance, recorded in `ext`
/// on the first call; the offsets are part of the body.
#[allow(clippy::too_many_arguments)]
fn relocate(
    seg: &[Instr],
    wr: &[u64],
    a_lo: u64,
    absolute: &[bool],
    slots: &mut HashMap<u64, (u64, u64), impl std::hash::BuildHasher>,
    ext: &mut Vec<u64>,
    dl: u64,
    dx: u64,
) -> Vec<Instr> {
    let mut out = seg.to_vec();
    for ins in &mut out {
        for_each_addr(ins, &mut |x: &mut Addr| {
            let a = x.0;
            x.0 = if wr.binary_search(&a).is_ok() {
                L0 + dl + (a - a_lo)
            } else if a == 0 || absolute.get(a as usize).copied().unwrap_or(false) {
                a
            } else {
                let (k, off) = match slots.get(&a) {
                    Some(&ko) => ko,
                    None => {
                        let ko = match a.checked_sub(1).and_then(|p| slots.get(&p)) {
                            Some(&(k, o)) if o + 1 < SPAN => (k, o + 1),
                            _ => {
                                ext.push(a);
                                ((ext.len() - 1) as u64, 0)
                            }
                        };
                        slots.insert(a, ko);
                        ko
                    }
                };
                assert!(k < (1 << 18), "outside slots");
                X0 + dx + k * SPAN + off
            };
        });
    }
    out
}

/// A segment's body template, digest and words.
#[allow(clippy::too_many_arguments)]
fn derive(
    seg: &[Instr],
    b3: usize,
    b2: usize,
    absolute: &[bool],
    mask: &[Vec<bool>; NUM_CHIPS],
    label: &'static str,
) -> (u128, Vec<u64>, Body) {
    let mut wr: Vec<u64> = Vec::new();
    let mut tmp = Vec::new();
    for ins in seg {
        tmp.clear();
        ins.writes_into(&mut tmp);
        wr.extend(tmp.iter().map(|a| a.0));
    }
    wr.sort_unstable();
    wr.dedup();
    let a_lo = wr.first().copied().unwrap_or(0);
    let mut ext_map = HashMap::new();
    let mut ext = Vec::new();
    let mut na = relocate(seg, &wr, a_lo, absolute, &mut ext_map, &mut ext, 0, 0);
    let mut nb = relocate(seg, &wr, a_lo, absolute, &mut ext_map, &mut ext, 1, 2);
    // Rule 1: the value lanes of a constant row that is not a release constant are words.
    let mut vals: Vec<u64> = Vec::new();
    if value_slots() {
        let mut k = 0u64;
        for ((ins, a), b) in seg.iter().zip(&mut na).zip(&mut nb) {
            if let (
                Instr::Const { out, value, .. },
                Instr::Const { value: va, .. },
                Instr::Const { value: vb, .. },
            ) = (ins, a, b)
            {
                if out.0 == 0 || absolute.get(out.0 as usize).copied().unwrap_or(false) {
                    continue;
                }
                for j in 0..4 {
                    vals.push(canon(&value[j]));
                    va[j] = FE::from(VB + 4 * k + j as u64);
                    vb[j] = FE::from(VB + 4 * k + j as u64 + VMOVE);
                }
                k += 1;
            }
        }
    }
    let w_val0 = W_EXT0 + ext.len() as u32;
    let ga = compiler::emit_rows(&na, 0, 0).take_groups();
    let gb = compiler::emit_rows(&nb, 4, 8).take_groups();
    let (aa, ab) = (ga.as_array(), gb.as_array());
    let mut h = H2::new();
    let mut rows = [0u32; NUM_CHIPS];
    let mut width = [0usize; NUM_CHIPS];
    let mut cst: [Vec<FE>; NUM_CHIPS] = Default::default();
    let mut word: [Vec<u32>; NUM_CHIPS] = Default::default();
    for c in 0..NUM_CHIPS {
        let w = aa[c].width;
        let r = aa[c].real_rows;
        rows[c] = r as u32;
        width[c] = w;
        h.u(r as u64);
        let mut cs = Vec::with_capacity(r * w);
        let mut ws = Vec::with_capacity(r * w);
        for i in 0..r * w {
            let col = i % w;
            if mask[c][col] {
                cs.push(FE::zero());
                ws.push(NONE);
                h.u(0);
                h.u(NONE as u64);
                continue;
            }
            let va = canon(&aa[c].data[i]);
            let vb = canon(&ab[c].data[i]);
            let (v, wd) = match vb.wrapping_sub(va) {
                0 => (va, NONE),
                1 => (va - L0, W_LOCAL),
                2 => ((va - X0) % SPAN, W_EXT0 + ((va - X0) / SPAN) as u32),
                4 => (va, W_B3),
                8 => (va, W_B2),
                VMOVE => (0, w_val0 + (va - VB) as u32),
                d => panic!("{label}: chip {c} col {col}: a cell moved by {d}, not a word"),
            };
            h.u(v);
            h.u(wd as u64);
            cs.push(FE::from(v));
            ws.push(wd);
        }
        cst[c] = cs;
        word[c] = ws;
    }
    let mut words = vec![a_lo, b3 as u64, b2 as u64];
    words.extend_from_slice(&ext);
    words.extend_from_slice(&vals);
    let body = Body {
        rows,
        width,
        cst,
        word,
        n_words: words.len() as u32,
        val0: w_val0,
        n_instrs: seg.len() as u32,
        label,
    };
    (h.fin(), words, body)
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
}

#[cfg(test)]
/// Emits today's leaf of `statement` (production finish, multiplicities filled) with the census
/// scopes on.
fn emit(
    elf: &[u8],
    statement: &crate::block_whir::OwnedBlockStatement,
) -> Result<(Vec<Instr>, Vec<(usize, &'static str, bool)>, f64, f64), String> {
    use crate::block_whir::BlockFormat;
    let format = BlockFormat::DEFAULT;
    let presets = super::whir_block::verifier_presets(format);
    let opts = presets.base_options.clone();
    let t = Instant::now();
    let plan = super::levels::level_plan_with(
        elf.into(),
        &opts,
        &format,
        statement.view(),
        super::whir_block::PreparedRootsFrom::Commit,
        None,
        false,
    )?;
    let plan_s = t.elapsed().as_secs_f64();
    // The base proof's prepared (fixed) columns: what binding their roots costs the host.
    let split = super::whir_block::take_plan_split().unwrap_or_default();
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

#[cfg(test)]
/// `schedule_of`: the schedule (and the ROM bodies it uses, added to `rom`) of `statement`.
pub(crate) fn schedule_of(
    elf: &[u8],
    statement: &crate::block_whir::OwnedBlockStatement,
    rom: &Rom,
    mask: &[Vec<bool>; NUM_CHIPS],
    hier: bool,
) -> Result<Derived, String> {
    let (instrs, marks, plan_s, emit_s) = emit(elf, statement)?;
    schedule_from(instrs, marks, plan_s, emit_s, rom, mask, hier)
}

/// [`schedule_of`] over an emitted stream and its census marks.
#[allow(clippy::too_many_arguments)]
pub(crate) fn schedule_from(
    instrs: Vec<Instr>,
    marks: Vec<(usize, &'static str, bool)>,
    plan_s: f64,
    emit_s: f64,
    rom: &Rom,
    mask: &[Vec<bool>; NUM_CHIPS],
    hier: bool,
) -> Result<Derived, String> {
    let t = Instant::now();
    let release_pos = marks
        .iter()
        .find(|m| m.1 == "release_end")
        .map(|m| m.0)
        .ok_or("no release mark")?;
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
    for &(pos, label, enter) in &marks {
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
                format!("{label}#{} [{}]", body.n_instrs, kinds(&instrs[lo..hi])),
            ));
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
    })
}

/// A page of one chip: entry `e`'s piece (`d`, rows from `start`), repeats `q0..q0 + 2^k`.
#[derive(Clone, Copy, Debug)]
struct Page {
    e: u32,
    d: u8,
    k: u8,
    start: u32,
    q0: u32,
    offset: u64,
}

fn bits_desc(r: usize) -> Vec<(usize, usize)> {
    // (start, log size) of r's binary digits, largest first.
    let mut v = Vec::new();
    let mut at = 0usize;
    for bit in (0..usize::BITS as usize).rev() {
        if r & (1 << bit) != 0 {
            v.push((at, bit));
            at += 1 << bit;
        }
    }
    v
}

/// Every chip's pages, largest first (each page aligned to its size).
fn layout(entries: &[Entry], rom: &HashMap<u128, Arc<Body>>) -> Vec<Vec<Page>> {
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

fn log2_ceil(n: usize) -> usize {
    n.max(2).next_power_of_two().trailing_zeros() as usize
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

fn fe_i64(x: i64) -> FE {
    if x >= 0 {
        FE::from(x as u64)
    } else {
        FE::zero() - FE::from(x.unsigned_abs())
    }
}

/// One body piece at its point: the constant part per column and one sum per (word, column).
struct PieceSums {
    s0: Vec<FEE>,
    pairs: Vec<(u32, u32, FEE)>,
}

fn piece_sums(b: &Body, c: usize, start: usize, d: usize, eqd: &[FEE]) -> PieceSums {
    let w = b.width[c];
    let mut s0 = vec![FEE::zero(); w];
    let mut pairs: HashMap<(u32, u32), FEE> = HashMap::new();
    for j in 0..(1usize << d) {
        let row = start + j;
        let e = &eqd[j];
        for col in 0..w {
            let i = row * w + col;
            let v = &b.cst[c][i];
            if *v != FE::zero() {
                s0[col] += v * e;
            }
            let wd = b.word[c][i];
            if wd != NONE {
                *pairs.entry((wd, col as u32)).or_insert_with(FEE::zero) += *e;
            }
        }
    }
    let mut pairs: Vec<(u32, u32, FEE)> = pairs.into_iter().map(|((a, b), v)| (a, b, v)).collect();
    pairs.sort_by_key(|p| (p.0, p.1));
    PieceSums { s0, pairs }
}

/// The host evaluation of one chip: every column at `r` from the ROM and the schedule.
fn eval_chip(
    c: usize,
    entries: &[Entry],
    pages: &[Page],
    rom: &HashMap<u128, Arc<Body>>,
    r: &[FEE],
    width: usize,
) -> Vec<FEE> {
    let n = r.len();
    // Group pages by piece (body, start, d).
    let mut keys: HashMap<(u128, u32, u8), Vec<usize>> = HashMap::new();
    for (pi, p) in pages.iter().enumerate() {
        keys.entry((entries[p.e as usize].body, p.start, p.d))
            .or_default()
            .push(pi);
    }
    let keys: Vec<((u128, u32, u8), Vec<usize>)> = keys.into_iter().collect();
    let max_d = pages.iter().map(|p| p.d as usize).max().unwrap_or(0);
    let eqs: Vec<Vec<FEE>> = (0..=max_d)
        .into_par_iter()
        .map(|d| multilinear::eq::eq_evals(&r[n - d..]))
        .collect();
    // eq(top, page) by two table lookups: the top `half` coordinates once, the rest per page size.
    let half = n / 2;
    let hi_tab = multilinear::eq::eq_evals(&r[..half]);
    let tops: Vec<Vec<FEE>> = (0..=n)
        .into_par_iter()
        .map(|s| {
            let h = n - s;
            if h == 0 {
                vec![FEE::one()]
            } else if h <= half {
                multilinear::eq::eq_evals(&r[..h])
            } else {
                multilinear::eq::eq_evals(&r[half..h])
            }
        })
        .collect();
    let top_of = |s: usize, idx: u64| -> FEE {
        let h = n - s;
        if h == 0 {
            FEE::one()
        } else if h <= half {
            tops[s][idx as usize]
        } else {
            let lo_bits = h - half;
            &hi_tab[(idx >> lo_bits) as usize] * &tops[s][(idx & ((1u64 << lo_bits) - 1)) as usize]
        }
    };
    let sums: Vec<PieceSums> = keys
        .par_iter()
        .map(|((body, start, d), _)| {
            piece_sums(
                &rom[body],
                c,
                *start as usize,
                *d as usize,
                &eqs[*d as usize],
            )
        })
        .collect();
    let work: Vec<(usize, &[usize])> = keys
        .iter()
        .enumerate()
        .flat_map(|(ki, (_, pis))| pis.chunks(1024).map(move |ch| (ki, ch)))
        .collect();
    work.par_iter()
        .map(|&(ki, pis)| {
            let ps = &sums[ki];
            let mut a = FEE::zero();
            let mut acc = vec![FEE::zero(); ps.pairs.len()];
            for &pi in pis {
                let p = &pages[pi];
                let (k, d) = (p.k as usize, p.d as usize);
                let h = n - k - d;
                let top = top_of(k + d, p.offset >> (k + d));
                let mid = &r[h..h + k];
                let mut index = FEE::from(p.q0 as u64);
                let mut weight = FE::one();
                for bit in mid.iter().rev() {
                    index += &weight * bit;
                    weight = &weight + &weight;
                }
                let ti = &top * &index;
                let e = &entries[p.e as usize];
                for (slot, (wd, _, _)) in acc.iter_mut().zip(&ps.pairs) {
                    let w = *wd as usize;
                    *slot += &FE::from(e.base[w]) * &top + &fe_i64(e.stride[w]) * &ti;
                }
                a += top;
            }
            let mut out = vec![FEE::zero(); width];
            for (o, s) in out.iter_mut().zip(&ps.s0) {
                *o += s * &a;
            }
            for ((_, col, s), v) in ps.pairs.iter().zip(&acc) {
                out[*col as usize] += s * v;
            }
            out
        })
        .reduce(
            || vec![FEE::zero(); width],
            |mut x, y| {
                for (a, b) in x.iter_mut().zip(y) {
                    *a += b;
                }
                x
            },
        )
}

/// The reference: the real program's rows of chip `c`, placed by the true layout, at `r`.
fn reference_chip(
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
    rom: &HashMap<u128, Arc<Body>>,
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

/// [`page_order`] with each segment's rows per chip given (no body lookups), each chip's segment
/// starts made inside its own task.
pub(crate) fn page_order_rows(
    entries: &[Entry],
    pages: &[Vec<Page>],
    seg_rows: &[[u32; NUM_CHIPS]],
) -> Vec<Vec<u32>> {
    (0..NUM_CHIPS)
        .into_par_iter()
        .map(|c| {
            let mut seg_first: Vec<u32> = Vec::with_capacity(seg_rows.len());
            let mut at = 0u32;
            for r in seg_rows {
                seg_first.push(at);
                at += r[c];
            }
            let mut order = vec![u32::MAX; at as usize];
            let mut slices: Vec<(&Page, &mut [u32])> = Vec::with_capacity(pages[c].len());
            let mut rest: &mut [u32] = &mut order;
            for p in &pages[c] {
                let len = 1usize << (p.k + p.d);
                let (s, tail) = rest.split_at_mut(len);
                slices.push((p, s));
                rest = tail;
            }
            slices.into_par_iter().with_min_len(64).for_each(|(p, s)| {
                let e = &entries[p.e as usize];
                let rows_d = 1usize << p.d;
                for q in 0..(1usize << p.k) {
                    let seg = e.first_seg + (p.q0 as usize + q) * e.seg_stride as usize;
                    let base = seg_first[seg] + p.start;
                    for (j, o) in s[q * rows_d..(q + 1) * rows_d].iter_mut().enumerate() {
                        *o = base + j as u32;
                    }
                }
            });
            order
        })
        .collect()
}

/// Prover's schedule (piece 5, feature 1): the leaves cut as [`schedule_from`] cuts them (the
/// innermost census scopes, the gaps between them, a gap's hints one a leaf), each leaf relocated
/// ONCE (copy a of [`derive`]) and compiled once into unpadded rows, its body id a digest of those
/// rows' non-multiplicity cells and its rows per chip read off them: no second copy, no per-cell
/// classification, no ROM lock. Then the same affine runs, layout and page order. B3L is kept in
/// emission order (its head values come from the lean fill in emission order).
pub(crate) fn order_fast(
    instrs: &[Instr],
    marks: &[(usize, &'static str, bool)],
    num_addrs: u64,
) -> Result<Vec<Vec<u32>>, String> {
    let (order, leaves, seg_rows) = order_fast_full(instrs, marks, num_addrs)?;
    std::thread::spawn(move || drop((leaves, seg_rows)));
    Ok(order)
}

/// The leaves (instruction ranges, a partition of the program in order) and each leaf's rows per
/// chip, beside the page order: what lever (a)'s row pass needs to place each row.
pub(crate) type LeafRows = (Vec<(usize, usize)>, Vec<[u32; NUM_CHIPS]>);

/// [`order_fast`] with the leaves and their rows per chip.
pub(crate) fn order_fast_full(
    instrs: &[Instr],
    marks: &[(usize, &'static str, bool)],
    num_addrs: u64,
) -> Result<(Vec<Vec<u32>>, Vec<(usize, usize)>, Vec<[u32; NUM_CHIPS]>), String> {
    let t0 = Instant::now();
    let mut stamps: Vec<(&'static str, f64)> = Vec::new();
    let lap = |name: &'static str, stamps: &mut Vec<(&'static str, f64)>| {
        stamps.push((name, t0.elapsed().as_secs_f64()));
    };
    let release_pos = marks
        .iter()
        .find(|m| m.1 == "release_end")
        .map(|m| m.0)
        .ok_or("no release mark")?;
    let mut absolute = vec![false; num_addrs as usize + 1];
    for ins in &instrs[..release_pos] {
        if let Instr::Const { out, .. } = ins {
            absolute[out.0 as usize] = true;
        }
    }
    lap("prefix passes", &mut stamps);
    // The scope tree as flat arrays (no allocation a node): first child, last child, next sibling.
    const NIL: u32 = u32::MAX;
    let enters = marks.iter().filter(|m| m.2).count() + 1;
    let mut lo_of: Vec<u32> = Vec::with_capacity(enters);
    let mut hi_of: Vec<u32> = Vec::with_capacity(enters);
    let mut first: Vec<u32> = Vec::with_capacity(enters);
    let mut last: Vec<u32> = Vec::with_capacity(enters);
    let mut next: Vec<u32> = Vec::with_capacity(enters);
    lo_of.push(0);
    hi_of.push(instrs.len() as u32);
    first.push(NIL);
    last.push(NIL);
    next.push(NIL);
    let mut stack: Vec<u32> = vec![0];
    for &(pos, _, enter) in marks {
        if enter {
            let id = lo_of.len() as u32;
            lo_of.push(pos as u32);
            hi_of.push(pos as u32);
            first.push(NIL);
            last.push(NIL);
            next.push(NIL);
            let parent = *stack.last().unwrap() as usize;
            if last[parent] == NIL {
                first[parent] = id;
            } else {
                next[last[parent] as usize] = id;
            }
            last[parent] = id;
            stack.push(id);
        } else {
            let id = stack.pop().ok_or("unbalanced scopes")?;
            hi_of[id as usize] = pos as u32;
        }
    }
    let gap = |lo: usize, hi: usize, out: &mut Vec<(usize, usize)>| {
        let mut i = lo;
        while i < hi {
            if matches!(instrs[i], Instr::Hint { .. }) {
                out.push((i, i + 1));
                i += 1;
            } else {
                let mut j = i + 1;
                while j < hi && !matches!(instrs[j], Instr::Hint { .. }) {
                    j += 1;
                }
                out.push((i, j));
                i = j;
            }
        }
    };
    struct Tree<'t> {
        lo: &'t [u32],
        hi: &'t [u32],
        first: &'t [u32],
        next: &'t [u32],
    }
    fn cut(
        id: usize,
        t: &Tree<'_>,
        gap: &dyn Fn(usize, usize, &mut Vec<(usize, usize)>),
        out: &mut Vec<(usize, usize)>,
    ) {
        const NIL: u32 = u32::MAX;
        let (lo, hi) = (t.lo[id] as usize, t.hi[id] as usize);
        if hi == lo {
            return;
        }
        if t.first[id] == NIL {
            out.push((lo, hi));
            return;
        }
        let mut at = lo;
        let mut k = t.first[id];
        while k != NIL {
            let ku = k as usize;
            let (klo, khi) = (t.lo[ku] as usize, t.hi[ku] as usize);
            if khi != klo {
                if klo > at {
                    gap(at, klo, out);
                }
                cut(ku, t, gap, out);
                at = khi;
            }
            k = t.next[ku];
        }
        if hi > at {
            gap(at, hi, out);
        }
    }
    lap("tree", &mut stamps);
    let tree = Tree {
        lo: &lo_of,
        hi: &hi_of,
        first: &first,
        next: &next,
    };
    // The root's children cut in parallel, stitched in order with the root's gaps.
    let mut kids = Vec::new();
    let mut k = first[0];
    while k != NIL {
        if hi_of[k as usize] != lo_of[k as usize] {
            kids.push(k as usize);
        }
        k = next[k as usize];
    }
    let parts: Vec<Vec<(usize, usize)>> = kids
        .par_iter()
        .map(|&k| {
            let mut out = Vec::new();
            cut(k, &tree, &gap, &mut out);
            out
        })
        .collect();
    let mut leaves = Vec::with_capacity(instrs.len() / 4);
    if first[0] == NIL {
        leaves.push((0, instrs.len()));
    } else {
        let mut at = 0usize;
        for (&k, part) in kids.iter().zip(parts) {
            let klo = lo_of[k] as usize;
            if klo > at {
                gap(at, klo, &mut leaves);
            }
            leaves.extend(part);
            at = hi_of[k] as usize;
        }
        if instrs.len() > at {
            gap(at, instrs.len(), &mut leaves);
        }
    }
    lap("leaf cut", &mut stamps);
    let mask = mult_mask();
    let mut per: Vec<(u128, Vec<u64>, [u32; NUM_CHIPS])> = leaves
        .par_iter()
        .with_min_len(256)
        .map(|&(lo, hi)| derive_fast(&instrs[lo..hi], 0, 0, &absolute, &mask))
        .collect();
    // Each leaf's B3L / B2L row bases: the rows the leaves before it hold.
    let (mut b3, mut b2) = (0u64, 0u64);
    for p in per.iter_mut() {
        p.1[1] = b3;
        p.1[2] = b2;
        b3 += p.2[compiler::chip::B3L] as u64;
        b2 += p.2[compiler::chip::B2L] as u64;
    }
    lap("leaves derived", &mut stamps);
    // Lever (c): the entries cut in parallel. Chunks start where the body changes, so no run
    // crosses a chunk edge: the same entries as one serial pass.
    let n = per.len();
    let mut cuts: Vec<usize> = vec![0];
    let parts = 128usize;
    for k in 1..parts {
        let mut c = (k * n / parts).max(*cuts.last().unwrap());
        while c > 0 && c < n && per[c].0 == per[c - 1].0 {
            c += 1;
        }
        if c < n && c > *cuts.last().unwrap() {
            cuts.push(c);
        }
    }
    cuts.push(n);
    let chunks: Vec<(Vec<Entry>, HashMap<u128, [u32; NUM_CHIPS]>)> = cuts
        .par_windows(2)
        .map(|w| {
            let (lo, hi) = (w[0], w[1]);
            let mut bodies: HashMap<u128, [u32; NUM_CHIPS]> = HashMap::new();
            let mut entries = Vec::new();
            let mut i = lo;
            let mut last_h: Option<u128> = None;
            while i < hi {
                let (h, w0, rows) = &per[i];
                if last_h != Some(*h) {
                    bodies.entry(*h).or_insert(*rows);
                    last_h = Some(*h);
                }
                let mut count = 1usize;
                let mut stride: Vec<i64> = vec![0; w0.len()];
                if i + 1 < hi && per[i + 1].0 == *h {
                    let d: Vec<i64> = per[i + 1]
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
                    if fits(1, &per[i + 1].1) {
                        stride = d.clone();
                        count = 2;
                        while i + count < hi
                            && per[i + count].0 == *h
                            && fits(count, &per[i + count].1)
                        {
                            count += 1;
                        }
                    }
                }
                entries.push(Entry {
                    body: *h,
                    first_seg: i,
                    count: count as u32,
                    seg_stride: 1,
                    base: w0.clone(),
                    stride,
                });
                i += count;
            }
            (entries, bodies)
        })
        .collect();
    let mut romv: HashMap<u128, Arc<Body>> = HashMap::new();
    let mut entries = Vec::with_capacity(chunks.iter().map(|c| c.0.len()).sum());
    for (es, bodies) in chunks {
        entries.extend(es);
        for (h, rows) in bodies {
            romv.entry(h).or_insert_with(|| {
                Arc::new(Body {
                    rows,
                    width: [0; NUM_CHIPS],
                    cst: Default::default(),
                    word: Default::default(),
                    n_words: 0,
                    val0: 0,
                    n_instrs: 0,
                    label: "",
                })
            });
        }
    }
    lap("rom + entries", &mut stamps);
    let pages = layout(&entries, &romv);
    lap("layout", &mut stamps);
    let seg_rows: Vec<[u32; NUM_CHIPS]> = per.par_iter().map(|p| p.2).collect();
    let mut order = page_order_rows(&entries, &pages, &seg_rows);
    order[compiler::chip::B3L] = (0..order[compiler::chip::B3L].len() as u32).collect();
    lap("page order", &mut stamps);
    let (n_per, n_bodies, n_entries) = (per.len(), romv.len(), entries.len());
    // Millions of small buffers: freed off the schedule's path.
    std::thread::spawn(move || drop((per, entries, romv, pages)));
    eprintln!(
        "PAGED L1 STAGES: {} leaves {} bodies {} entries | {}",
        n_per,
        n_bodies,
        n_entries,
        stamps
            .iter()
            .map(|(n, t)| format!("{n} @{t:.3}s"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    Ok((order, leaves, seg_rows))
}

/// A folded-multiply hasher for u64 keys (the schedule's address maps; SipHash was the cost).
#[derive(Default)]
pub(crate) struct FoldHash(u64);
impl std::hash::Hasher for FoldHash {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(b as u64);
        }
    }
    fn write_u64(&mut self, v: u64) {
        let x = ((v ^ self.0) as u128).wrapping_mul(0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c835);
        self.0 = (x >> 64) as u64 ^ x as u64;
    }
}

/// [`derive`]'s copy a only: the leaf relocated once and compiled once (unpadded), digested over
/// its non-multiplicity cells; its words and its rows per chip.
fn derive_fast(
    seg: &[Instr],
    b3: usize,
    b2: usize,
    absolute: &[bool],
    mask: &[Vec<bool>; NUM_CHIPS],
) -> (u128, Vec<u64>, [u32; NUM_CHIPS]) {
    let mut wr: Vec<u64> = Vec::new();
    let mut tmp = Vec::new();
    for ins in seg {
        tmp.clear();
        ins.writes_into(&mut tmp);
        wr.extend(tmp.iter().map(|a| a.0));
    }
    wr.sort_unstable();
    wr.dedup();
    let a_lo = wr.first().copied().unwrap_or(0);
    let mut ext_map: HashMap<u64, (u64, u64), std::hash::BuildHasherDefault<FoldHash>> =
        HashMap::default();
    let mut ext = Vec::new();
    let mut na = relocate(seg, &wr, a_lo, absolute, &mut ext_map, &mut ext, 0, 0);
    let mut vals: Vec<u64> = Vec::new();
    let mut k = 0u64;
    for (ins, a) in seg.iter().zip(&mut na) {
        if let (Instr::Const { out, value, .. }, Instr::Const { value: va, .. }) = (ins, a) {
            if out.0 == 0 || absolute.get(out.0 as usize).copied().unwrap_or(false) {
                continue;
            }
            for j in 0..4 {
                vals.push(canon(&value[j]));
                va[j] = FE::from(VB + 4 * k + j as u64);
            }
            k += 1;
        }
    }
    let ga = compiler::emit_rows(&na, 0, 0).into_array();
    // Two multiply-rotate lanes (128 bits): a cache key over host-derived cells, PoC.
    let (mut h0, mut h1) = (0x9e37_79b9_7f4a_7c15u64, 0xc2b2_ae3d_27d4_eb4fu64);
    let mut mix = |v: u64| {
        h0 = (h0 ^ v).wrapping_mul(0xff51_afd7_ed55_8ccd).rotate_left(31);
        h1 = (h1 ^ v.rotate_left(23))
            .wrapping_mul(0xc4ce_b9fe_1a85_ec53)
            .rotate_left(27);
    };
    let mut rows = [0u32; NUM_CHIPS];
    for (c, g) in ga.iter().enumerate() {
        let (w, r) = (g.width, g.real_rows);
        rows[c] = r as u32;
        mix(r as u64 ^ ((c as u64) << 56));
        for row in 0..r {
            for col in 0..w {
                if !mask[c][col] {
                    mix(canon(&g.data[row * w + col]));
                }
            }
        }
    }
    let h = ((h0 as u128) << 64) | h1 as u128;
    let mut words = vec![a_lo, b3 as u64, b2 as u64];
    words.extend_from_slice(&ext);
    words.extend_from_slice(&vals);
    (h, words, rows)
}

/// PoC (piece 5 on the card): the page order the prover applies to level 1, set by the walk's
/// thread once the program is paged and read by the fill to gather the records the same way.
static PAGED: Mutex<Option<Arc<Vec<Vec<u32>>>>> = Mutex::new(None);
/// PoC A/B arm: derive the order but leave level 1 in emission order (prices the schedule alone).
const SCHEDULE_ONLY: bool = false;

/// PoC: level 1's program paged in place of its emission order, from the census marks its walk
/// recorded: every chip's real rows placed by the host layout, except `B3L` (kept in emission
/// order: its head values come from the lean fill in emission order). The order is kept for
/// [`page_records`]. Returns the seconds of the schedule, layout + order, and the permute.
pub(crate) fn page_program(
    program: &mut compiler::LfmProgram,
    marks: Vec<(usize, &'static str, bool)>,
) -> Result<(f64, f64, f64), String> {
    let t = Instant::now();
    let rom: Rom = Mutex::new(HashMap::new());
    let mask = mult_mask();
    let instrs = std::mem::take(&mut program.instrs);
    let d = schedule_from(instrs, marks, 0.0, 0.0, &rom, &mask, false);
    let d = match d {
        Ok(d) => d,
        Err(e) => return Err(format!("paged level 1: {e}")),
    };
    let Derived { sched, instrs, .. } = d;
    program.instrs = instrs;
    let sched_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let romv: HashMap<u128, Arc<Body>> = rom
        .into_inner()
        .unwrap()
        .into_iter()
        .filter_map(|(k, v)| v.map(|b| (k, b)))
        .collect();
    let pages = layout(&sched.entries, &romv);
    let mut order = page_order(&sched.entries, &romv, &pages, &sched.seg_body);
    order[compiler::chip::B3L] = (0..order[compiler::chip::B3L].len() as u32).collect();
    let order_s = t.elapsed().as_secs_f64();
    if SCHEDULE_ONLY {
        return Ok((sched_s, order_s, 0.0));
    }
    let t = Instant::now();
    let groups = std::mem::replace(
        &mut program.groups,
        compiler::emit_rows(&[], 0, 0).take_groups(),
    );
    let arr = groups.into_array_owned();
    let paged: Vec<compiler::ColumnGroup> = arr
        .into_par_iter()
        .enumerate()
        .map(|(c, g)| {
            if c == compiler::chip::B3L || g.real_rows == 0 {
                g
            } else {
                permute_group(&g, &order[c])
            }
        })
        .collect();
    let paged: [compiler::ColumnGroup; NUM_CHIPS] =
        paged.try_into().unwrap_or_else(|_| panic!("13 groups"));
    program.groups = compiler::LfmColumnGroups::from_array(paged);
    *PAGED.lock().unwrap() = Some(Arc::new(order));
    Ok((sched_s, order_s, t.elapsed().as_secs_f64()))
}

/// PoC: drop a kept order (a verifier has no records to gather).
pub(crate) fn clear_paged() {
    *PAGED.lock().unwrap() = None;
}

/// PoC: keep `order` for [`page_records`].
pub(crate) fn set_paged(order: Arc<Vec<Vec<u32>>>) {
    *PAGED.lock().unwrap() = Some(order);
}

/// PoC lever (b): level 1's inverse page order (`inv[c][emission row]` = its paged row), keyed by
/// the address of the program's instruction buffer; the executor writes each record at its paged
/// row through it, so no gather follows the execution.
static PAGED_INV: RwLock<Option<(usize, Arc<Vec<Vec<u32>>>)>> = RwLock::new(None);
static INV_USED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// PoC: `order`'s inverse per chip (`order` is a permutation of each chip's real rows).
pub(crate) fn inverse(order: &[Vec<u32>]) -> Vec<Vec<u32>> {
    order
        .par_iter()
        .map(|o| {
            let mut inv = vec![0u32; o.len()];
            let at = inv.as_mut_ptr() as usize;
            o.par_iter().enumerate().with_min_len(1 << 14).for_each(|(i, &e)| {
                assert!((e as usize) < o.len());
                // SAFETY: `o` is a permutation of 0..len, so every write is in bounds and the
                // writes are to distinct cells.
                unsafe { *(at as *mut u32).add(e as usize) = i as u32 };
            });
            inv
        })
        .collect()
}

/// PoC: keep `inv` for the execution of the program whose instructions start at `key`.
pub(crate) fn set_paged_inv(key: usize, inv: Arc<Vec<Vec<u32>>>) {
    *PAGED_INV.write().unwrap() = Some((key, inv));
}

/// PoC: the inverse page order for `instrs`' program, if it is level 1's paged program.
pub(crate) fn paged_inv(instrs: &[Instr]) -> Option<Arc<Vec<Vec<u32>>>> {
    let g = PAGED_INV.read().unwrap();
    match &*g {
        Some((k, inv)) if *k == instrs.as_ptr() as usize => {
            INV_USED.store(true, std::sync::atomic::Ordering::Relaxed);
            Some(Arc::clone(inv))
        }
        _ => None,
    }
}

/// PoC: the record row `slot` of `instr` moved to its paged row (B3L and PUBLIC stay put).
#[inline]
pub(crate) fn paged_slot(inv: &[Vec<u32>], instr: &Instr, slot: u32) -> u32 {
    use compiler::chip;
    let c = match instr {
        Instr::BaseAlu { .. } => chip::BALU,
        Instr::ExtAlu { .. } => chip::XALU,
        Instr::Select { .. } => chip::SELECT,
        Instr::BitDec { .. } => chip::BITDEC,
        Instr::Mux { .. } => chip::MUX,
        Instr::Hint { .. } => chip::HINT,
        Instr::Pack { .. } | Instr::Unpack { .. } => chip::LANES,
        _ => return slot,
    };
    inv[c][slot as usize]
}

/// PoC: level 1's records gathered by the order [`page_program`] kept (taken: once a prove).
pub(crate) fn page_records(records: &mut super::executor::LfmRecords) -> f64 {
    let Some(order) = PAGED.lock().unwrap().take() else {
        return 0.0;
    };
    let t = Instant::now();
    *PAGED_INV.write().unwrap() = None;
    if INV_USED.swap(false, std::sync::atomic::Ordering::Relaxed) {
        // The executor wrote every paged chip's records at its paged row; PUBLIC (52 rows) only.
        let o = &order[compiler::chip::PUBLIC];
        if !o.is_empty() && records.public.len() == o.len() {
            records.public = o.iter().map(|&i| records.public[i as usize]).collect();
        }
        return t.elapsed().as_secs_f64();
    }
    fn gather<T: Clone + Send + Sync>(v: &mut Vec<T>, o: &[u32]) {
        if !o.is_empty() && v.len() == o.len() {
            let g: Vec<T> = o.par_iter().map(|&i| v[i as usize].clone()).collect();
            *v = g;
        }
    }
    use compiler::chip;
    rayon::scope(|s| {
        s.spawn(|_| gather(&mut records.balu, &order[chip::BALU]));
        s.spawn(|_| gather(&mut records.xalu, &order[chip::XALU]));
        s.spawn(|_| gather(&mut records.select, &order[chip::SELECT]));
        s.spawn(|_| gather(&mut records.lanes, &order[chip::LANES]));
        s.spawn(|_| gather(&mut records.hint, &order[chip::HINT]));
        s.spawn(|_| gather(&mut records.public, &order[chip::PUBLIC]));
        s.spawn(|_| gather(&mut records.mux, &order[chip::MUX]));
    });
    *PAGED_BITDEC.lock().unwrap() = Some(Arc::clone(&order));
    t.elapsed().as_secs_f64()
}

/// PoC: the order `LFM_BITDEC`'s values take once folded to one word a row (one 8-byte gather
/// instead of a 66-cell one), taken by `chip_records::LfmChipValues::take`.
static PAGED_BITDEC: Mutex<Option<Arc<Vec<Vec<u32>>>>> = Mutex::new(None);

/// PoC: `values` (BITDEC's, one word a row) gathered by the kept order, if any.
pub(crate) fn page_bitdec_values(values: Vec<u64>) -> Vec<u64> {
    match PAGED_BITDEC.lock().unwrap().take() {
        Some(order) if order[compiler::chip::BITDEC].len() == values.len() => order
            [compiler::chip::BITDEC]
            .par_iter()
            .map(|&i| values[i as usize])
            .collect(),
        _ => values,
    }
}

/// `group`'s real rows placed by `order` (`order[i]` = the source row of row `i`), padding rows
/// copied as they are.
pub(crate) fn permute_group(group: &compiler::ColumnGroup, order: &[u32]) -> compiler::ColumnGroup {
    let w = group.width;
    let mut data = Vec::with_capacity(group.data.len());
    // SAFETY-free form: fill every cell (the real part by gather, the padding by copy).
    data.resize(group.data.len(), FE::zero());
    let real = order.len() * w;
    data[..real]
        .par_chunks_mut(w.max(1))
        .zip(order.par_iter())
        .for_each(|(out, &o)| {
            let o = o as usize * w;
            out.copy_from_slice(&group.data[o..o + w]);
        });
    data[real..].copy_from_slice(&group.data[real..]);
    compiler::ColumnGroup {
        width: w,
        real_rows: group.real_rows,
        padded_rows: group.padded_rows,
        data,
    }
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

#[cfg(test)]
/// The level-1 program as the PROVER builds it (production emission, the parallel compile, the
/// admission validator in emission order), with its walk and compile seconds.
fn prover_program(
    elf: &[u8],
    statement: &crate::block_whir::OwnedBlockStatement,
) -> Result<(compiler::LfmProgram, f64, f64), String> {
    use crate::block_whir::BlockFormat;
    let format = BlockFormat::DEFAULT;
    let presets = super::whir_block::verifier_presets(format);
    let opts = presets.base_options.clone();
    let plan = super::levels::level_plan_with(
        elf.into(),
        &opts,
        &format,
        statement.view(),
        super::whir_block::PreparedRootsFrom::Commit,
        None,
        false,
    )?;
    let (program, _, (walk, compiled)) = plan.closed_block_program_marked_timed(true)?;
    super::validator::validate(&program).map_err(|e| format!("not admissible: {e:?}"))?;
    Ok((program, walk, compiled))
}

fn vm_hwm_kb() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))
                .and_then(|l| l.split_whitespace().nth(1)?.parse().ok())
        })
        .unwrap_or(0)
}

fn pct(v: &mut [f64], q: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if v.is_empty() {
        return 0.0;
    }
    v[((v.len() as f64 - 1.0) * q).round() as usize]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn statement_of(path: &std::path::Path) -> crate::block_whir::OwnedBlockStatement {
        let bytes = std::fs::read(path).expect("proof file");
        use crate::lfm::levels_file::BlockLevelsFile as F;
        let (_, f) = F::from_fixed_published(&bytes, None)
            .or_else(|_| F::from_published(&bytes, None))
            .or_else(|_| F::from_range_published(&bytes, None))
            .expect("a block file");
        let mut s = f.statement;
        s.split = None;
        s
    }

    struct Out {
        block: u64,
        line: String,
        eval12_ms: f64,
        eval1_ms: f64,
        ew: u64,
        pages: u64,
        ok: bool,
    }

    /// The whole run of one block: schedule, check, faults, timing.
    fn one_block(
        block: u64,
        elf: &[u8],
        path: &std::path::Path,
        rom: &Rom,
        mask: &[Vec<bool>; NUM_CHIPS],
        gate: &RwLock<()>,
        pools: &(rayon::ThreadPool, rayon::ThreadPool),
        hier: bool,
    ) -> Out {
        let st = statement_of(path);
        let heavy = gate.read().unwrap();
        let d = schedule_of(elf, &st, rom, mask, hier).expect("schedule_of");
        let romg = rom.lock().unwrap();
        let romv: HashMap<u128, Arc<Body>> = d
            .sched
            .entries
            .iter()
            .map(|e| (e.body, romg[&e.body].clone().expect("a used body is held")))
            .collect();
        drop(romg);
        let entries = &d.sched.entries;
        let pages = layout(entries, &romv);
        let real = compiler::emit_rows(&d.instrs, 0, 0).take_groups();
        let real = real.as_array();
        // Per segment, its first row per chip.
        let mut seg_first: Vec<Vec<usize>> =
            (0..NUM_CHIPS).map(|_| Vec::with_capacity(d.segs)).collect();
        let mut at = [0usize; NUM_CHIPS];
        for h in &d.sched.seg_body {
            let b = &romv[h];
            for c in 0..NUM_CHIPS {
                seg_first[c].push(at[c]);
                at[c] += b.rows[c] as usize;
            }
        }
        for c in 0..NUM_CHIPS {
            assert_eq!(at[c], real[c].real_rows, "{block}: chip {c} rows");
            assert_eq!(d.sched.rows[c], real[c].real_rows);
            let paged: u64 = pages[c].iter().map(|p| 1u64 << (p.k + p.d)).sum();
            assert_eq!(paged as usize, real[c].real_rows);
        }
        let points: Vec<Vec<FEE>> = (0..NUM_CHIPS)
            .map(|c| random_point(log2_ceil(real[c].real_rows), block ^ (c as u64 * 7919)))
            .collect();
        let refs: Vec<Vec<FEE>> = (0..NUM_CHIPS)
            .map(|c| {
                reference_chip(
                    c,
                    real[c],
                    &seg_first[c],
                    entries,
                    &pages[c],
                    &points[c],
                    &mask[c],
                )
            })
            .collect();
        let widths: Vec<usize> = (0..NUM_CHIPS).map(|c| real[c].width).collect();
        let eval_all = |pages: &[Vec<Page>], entries: &[Entry], romv: &HashMap<u128, Arc<Body>>| {
            (0..NUM_CHIPS)
                .into_par_iter()
                .map(|c| {
                    if pages[c].is_empty() {
                        vec![FEE::zero(); widths[c]]
                    } else {
                        eval_chip(c, entries, &pages[c], romv, &points[c], widths[c])
                    }
                })
                .collect::<Vec<_>>()
        };
        let diff = |got: &[Vec<FEE>]| -> (usize, usize) {
            let (mut eq, mut n) = (0, 0);
            for c in 0..NUM_CHIPS {
                if real[c].real_rows == 0 {
                    continue;
                }
                for col in 0..widths[c] {
                    if mask[c][col] {
                        continue;
                    }
                    n += 1;
                    if got[c][col] == refs[c][col] {
                        eq += 1;
                    }
                }
            }
            (eq, n)
        };
        let got = eval_all(&pages, entries, &romv);
        let (eq, ncols) = diff(&got);
        let mut bad_chips = Vec::new();
        for c in 0..NUM_CHIPS {
            let b = (0..widths[c])
                .filter(|&col| !mask[c][col] && got[c][col] != refs[c][col])
                .count();
            if b > 0 {
                bad_chips.push(format!("{}:{b}", CHIP_NAMES[c]));
            }
        }
        // Faults.
        let refused = |got: &[Vec<FEE>]| {
            let (e, n) = diff(got);
            format!(
                "{} cols differ -> {}",
                n - e,
                if e < n { "REFUSED" } else { "ACCEPTED" }
            )
        };
        // (1) a body cell: the first non-mult constant cell of the largest entry's body, +1.
        let big = (0..entries.len())
            .max_by_key(|&i| romv[&entries[i].body].cells() * entries[i].count as usize)
            .unwrap();
        let f_cell = {
            let mut rv = romv.clone();
            let b = &romv[&entries[big].body];
            let mut nb = Body {
                rows: b.rows,
                width: b.width,
                cst: b.cst.clone(),
                word: b.word.clone(),
                n_words: b.n_words,
                val0: b.val0,
                n_instrs: b.n_instrs,
                label: b.label,
            };
            let c = (0..NUM_CHIPS).find(|&c| nb.rows[c] > 0).unwrap();
            let col = (0..nb.width[c]).find(|&col| !mask[c][col]).unwrap();
            nb.cst[c][col] += FE::one();
            rv.insert(entries[big].body, Arc::new(nb));
            refused(&eval_all(&pages, entries, &rv))
        };
        // (2) a repeat count: the first entry with count >= 2 loses one repeat.
        let f_count = match entries.iter().position(|e| e.count >= 2) {
            Some(i) => {
                let mut es = entries.clone();
                es[i].count -= 1;
                let p2 = layout(&es, &romv);
                refused(&eval_all(&p2, &es, &romv))
            }
            None => "no entry with 2 repeats".into(),
        };
        // (3) a page base: the largest chip's first two pages of different pieces swap offsets.
        let f_base = {
            let c = (0..NUM_CHIPS).max_by_key(|&c| pages[c].len()).unwrap();
            let mut p2 = pages.clone();
            let pc = &mut p2[c];
            let i = (1..pc.len()).find(|&i| {
                pc[i].k + pc[i].d == pc[0].k + pc[0].d
                    && (entries[pc[i].e as usize].body != entries[pc[0].e as usize].body
                        || pc[i].start != pc[0].start)
            });
            match i {
                Some(i) => {
                    let o = pc[0].offset;
                    pc[0].offset = pc[i].offset;
                    pc[i].offset = o;
                    refused(&eval_all(&p2, entries, &romv))
                }
                None => {
                    pc[0].offset += 1u64 << (pc[0].k + pc[0].d);
                    refused(&eval_all(&p2, entries, &romv))
                }
            }
        };
        // (4) a context word: the first entry with an outside word, its base + 1.
        let f_word = match entries.iter().position(|e| e.base.len() > W_EXT0 as usize) {
            Some(i) => {
                let mut es = entries.clone();
                es[i].base[W_EXT0 as usize] += 1;
                refused(&eval_all(&pages, &es, &romv))
            }
            None => "no outside word".into(),
        };
        // (5) a value slot (rule 1): the first entry whose body has a value word, that word + 1.
        let f_value = match entries
            .iter()
            .position(|e| romv[&e.body].val0 < romv[&e.body].n_words)
        {
            Some(i) => {
                let mut es = entries.clone();
                let w = romv[&es[i].body].val0 as usize;
                es[i].base[w] = es[i].base[w].wrapping_add(1);
                refused(&eval_all(&pages, &es, &romv))
            }
            None => "no value word".into(),
        };
        drop(heavy);
        // Timing: exclusive, 12 threads then 1 thread, three runs each, best.
        let timed = gate.write().unwrap();
        let mut t12 = f64::MAX;
        let mut t1 = f64::MAX;
        for _ in 0..3 {
            let t = Instant::now();
            let g = pools.0.install(|| eval_all(&pages, entries, &romv));
            t12 = t12.min(t.elapsed().as_secs_f64() * 1e3);
            assert_eq!(diff(&g).0, eq);
        }
        for _ in 0..2 {
            let t = Instant::now();
            let g = pools.1.install(|| eval_all(&pages, entries, &romv));
            t1 = t1.min(t.elapsed().as_secs_f64() * 1e3);
            assert_eq!(diff(&g).0, eq);
        }
        // The layout itself (host derives it from the schedule): timed apart.
        let t = Instant::now();
        let _ = pools.0.install(|| layout(entries, &romv));
        let lay_ms = t.elapsed().as_secs_f64() * 1e3;
        drop(timed);
        let npages: u64 = pages.iter().map(|p| p.len() as u64).sum();
        let used_instrs: u64 = romv.values().map(|b| b.n_instrs as u64).sum();
        let used_cells: u64 = romv.values().map(|b| b.cells() as u64).sum();
        let ew = entries.len() as u64 + d.words_total;
        let ok = eq == ncols;
        let line = format!(
            "DBH BLOCK {block}: instrs {} segs {} | entries {} words {} E+W {ew} pages {npages} | \
             bodies used {} ({used_instrs} instrs, {used_cells} cells) new {} ({} instrs) | \
             cols equal {eq} / {ncols} {} | eval 12thr {t12:.2} ms 1thr {t1:.2} ms layout {lay_ms:.2} ms | \
             derive: plan {:.2}s emit {:.2}s tpl+sched {:.2}s | faults: body-cell {f_cell}; count {f_count}; \
             page-base {f_base}; context-word {f_word}; value-slot {f_value} | bad {}",
            d.instrs.len(),
            d.segs,
            entries.len(),
            d.words_total,
            romv.len(),
            d.new_bodies,
            d.new_instrs,
            if ok { "PASS" } else { "FAIL" },
            d.plan_s,
            d.emit_s,
            d.tpl_s,
            bad_chips.join(",")
        );
        println!("{line}");
        println!(
            "DBH PREPARED {block}: {}",
            PREP.with(|x| x.borrow().clone())
        );
        Out {
            block,
            line,
            eval12_ms: t12,
            eval1_ms: t1,
            ew,
            pages: npages,
            ok,
        }
    }

    /// `DBH_JOBS`: lines `block<TAB>elf<TAB>proof`. `DBH_WORKERS` (default 3).
    #[test]
    #[ignore = "design B host evaluator: needs DBH_JOBS; box CPU only"]
    fn designb_host_eval() {
        let jobs = std::fs::read_to_string(std::env::var("DBH_JOBS").expect("DBH_JOBS")).unwrap();
        let workers: usize = std::env::var("DBH_WORKERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(3);
        let jobs: Vec<(u64, String, String)> = jobs
            .lines()
            .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
            .map(|l| {
                let f: Vec<&str> = l.split('\t').collect();
                (f[0].parse().unwrap(), f[1].to_string(), f[2].to_string())
            })
            .collect();
        let mask = mult_mask();
        // `DBH_FLAT=1`: the innermost-scope schedule only (no scope is one entry).
        let hier = std::env::var("DBH_FLAT").map_or(true, |v| v != "1");
        let evaluated: Vec<String> = (0..NUM_CHIPS)
            .map(|c| {
                format!(
                    "{} {}/{}",
                    CHIP_NAMES[c],
                    mask[c].iter().filter(|m| !**m).count(),
                    mask[c].len()
                )
            })
            .collect();
        println!(
            "DBH COLUMNS evaluated (non-multiplicity / all): {}",
            evaluated.join(", ")
        );
        let rom: Rom = Mutex::new(HashMap::new());
        let gate = RwLock::new(());
        let pools = (
            rayon::ThreadPoolBuilder::new()
                .num_threads(12)
                .build()
                .unwrap(),
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .unwrap(),
        );
        let elfs: Mutex<HashMap<String, Arc<Vec<u8>>>> = Mutex::new(HashMap::new());
        let next = std::sync::atomic::AtomicUsize::new(0);
        let outs = Mutex::new(Vec::new());
        std::thread::scope(|sc| {
            for _ in 0..workers {
                sc.spawn(|| {
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        if i >= jobs.len() {
                            break;
                        }
                        let (block, elf, proof) = &jobs[i];
                        let elf = {
                            let mut m = elfs.lock().unwrap();
                            m.entry(elf.clone())
                                .or_insert_with(|| Arc::new(std::fs::read(elf).expect("elf")))
                                .clone()
                        };
                        let o = one_block(
                            *block,
                            &elf,
                            std::path::Path::new(proof),
                            &rom,
                            &mask,
                            &gate,
                            &pools,
                            hier,
                        );
                        outs.lock().unwrap().push(o);
                    }
                });
            }
        });
        let outs = outs.into_inner().unwrap();
        let r = rom.lock().unwrap();
        let held: Vec<&Arc<Body>> = r.values().flatten().collect();
        let rom_instrs: u64 = held.iter().map(|b| b.n_instrs as u64).sum();
        let rom_cells: u64 = held.iter().map(|b| b.cells() as u64).sum();
        let mut e12: Vec<f64> = outs.iter().map(|o| o.eval12_ms).collect();
        let mut e1: Vec<f64> = outs.iter().map(|o| o.eval1_ms).collect();
        let mut ew: Vec<f64> = outs.iter().map(|o| o.ew as f64).collect();
        let mut pg: Vec<f64> = outs.iter().map(|o| o.pages as f64).collect();
        let fails: Vec<u64> = outs.iter().filter(|o| !o.ok).map(|o| o.block).collect();
        println!(
            "DBH SUMMARY blocks {} pass {} fail {:?} | eval 12thr ms p50 {:.2} p90 {:.2} max {:.2} | \
             1thr ms p50 {:.2} p90 {:.2} max {:.2} | E+W p50 {:.0} p90 {:.0} max {:.0} | pages p50 {:.0} \
             p90 {:.0} max {:.0} | ROM bodies {} instrs {rom_instrs} cells {rom_cells} ({:.1} MB) | VmHWM {} MB",
            outs.len(),
            outs.len() - fails.len(),
            fails,
            pct(&mut e12, 0.5),
            pct(&mut e12, 0.9),
            pct(&mut e12, 1.0),
            pct(&mut e1, 0.5),
            pct(&mut e1, 0.9),
            pct(&mut e1, 1.0),
            pct(&mut ew, 0.5),
            pct(&mut ew, 0.9),
            pct(&mut ew, 1.0),
            pct(&mut pg, 0.5),
            pct(&mut pg, 0.9),
            pct(&mut pg, 1.0),
            held.len(),
            rom_cells as f64 * 12.0 / 1e6,
            vm_hwm_kb() / 1024,
        );
        assert!(
            fails.is_empty(),
            "blocks whose evaluation differs: {fails:?}"
        );
    }

    /// Piece 5, the binding check on the prover's own rows. Per job: the host schedule and layout,
    /// the PROVER's level-1 program (production walk, parallel compile, validator), its rows checked
    /// equal to the host's emission rows, permuted by the page order, and the host evaluation
    /// compared with the MLE of the prover's paged columns at a random point per chip (every
    /// non-multiplicity column). Two controls: the prover's UNPAGED columns must differ from the
    /// host's evaluation, and the admission validator is run on the paged program (B3L check 10
    /// reads the tag as the row ordinal). Prints the prover-side costs of paging.
    #[test]
    #[ignore = "design B piece 5 (paged level 1): needs DBH_JOBS; box CPU only"]
    fn designb_paged() {
        let jobs = read_jobs();
        let mask = mult_mask();
        let rom: Rom = Mutex::new(HashMap::new());
        let mut fails = Vec::new();
        for (block, elf_path, proof) in &jobs {
            let block = *block;
            let elf = std::fs::read(elf_path).expect("elf");
            let st = statement_of(std::path::Path::new(proof));
            let d = schedule_of(&elf, &st, &rom, &mask, false).expect("schedule_of");
            let romg = rom.lock().unwrap();
            let romv: HashMap<u128, Arc<Body>> = d
                .sched
                .seg_body
                .iter()
                .map(|h| (*h, romg[h].clone().expect("a used body is held")))
                .collect();
            drop(romg);
            let entries = &d.sched.entries;
            let t = Instant::now();
            let pages = layout(entries, &romv);
            let lay_ms = t.elapsed().as_secs_f64() * 1e3;
            let t = Instant::now();
            let order = page_order(entries, &romv, &pages, &d.sched.seg_body);
            let ord_ms = t.elapsed().as_secs_f64() * 1e3;
            let t = Instant::now();
            let (program, walk, compiled) = prover_program(&elf, &st).expect("prover program");
            let prog_s = t.elapsed().as_secs_f64();
            // (1) The prover's rows in emission order equal the host's emission rows.
            let mut host_rows = compiler::emit_rows(&d.instrs, 0, 0);
            let host_rows = host_rows.take_groups();
            let ha = host_rows.as_array();
            let pa = program.groups.as_array();
            let mut same_chips = 0;
            for c in 0..NUM_CHIPS {
                let (h, p) = (ha[c], pa[c]);
                let n = h.real_rows * h.width;
                if h.real_rows == p.real_rows && h.width == p.width && h.data[..n] == p.data[..n] {
                    same_chips += 1;
                }
            }
            // Every order is a permutation of the chip's real rows.
            for c in 0..NUM_CHIPS {
                assert_eq!(order[c].len(), pa[c].real_rows, "{block}: chip {c} order");
                let mut seen = vec![false; order[c].len()];
                for &o in &order[c] {
                    assert!(
                        !std::mem::replace(&mut seen[o as usize], true),
                        "{block}: chip {c} row twice"
                    );
                }
            }
            // (2) The prover's columns paged.
            let t = Instant::now();
            let paged: Vec<compiler::ColumnGroup> = (0..NUM_CHIPS)
                .map(|c| permute_group(pa[c], &order[c]))
                .collect();
            let perm_ms = t.elapsed().as_secs_f64() * 1e3;
            let pad_nonzero: usize = (0..NUM_CHIPS)
                .map(|c| {
                    let g = &paged[c];
                    g.data[g.real_rows * g.width..]
                        .iter()
                        .filter(|v| **v != FE::zero())
                        .count()
                })
                .sum();
            // (3) Host evaluation against the MLE of the prover's paged (and unpaged) columns.
            let points: Vec<Vec<FEE>> = (0..NUM_CHIPS)
                .map(|c| random_point(log2_ceil(pa[c].real_rows), block ^ (c as u64 * 7919) ^ 0x5a))
                .collect();
            let mle = |g: &compiler::ColumnGroup, r: &[FEE]| -> Vec<FEE> {
                let eq = multilinear::eq::eq_evals(r);
                let w = g.width;
                (0..w)
                    .into_par_iter()
                    .map(|col| {
                        let mut acc = FEE::zero();
                        for i in 0..g.real_rows {
                            let v = &g.data[i * w + col];
                            if *v != FE::zero() {
                                acc += v * &eq[i];
                            }
                        }
                        acc
                    })
                    .collect()
            };
            let t = Instant::now();
            let host: Vec<Vec<FEE>> = (0..NUM_CHIPS)
                .into_par_iter()
                .map(|c| {
                    if pages[c].is_empty() {
                        vec![FEE::zero(); pa[c].width]
                    } else {
                        eval_chip(c, entries, &pages[c], &romv, &points[c], pa[c].width)
                    }
                })
                .collect();
            let eval_ms = t.elapsed().as_secs_f64() * 1e3;
            let (mut eq_paged, mut eq_unpaged, mut ncols) = (0usize, 0usize, 0usize);
            let mut bad = Vec::new();
            for c in 0..NUM_CHIPS {
                if pa[c].real_rows == 0 {
                    continue;
                }
                let got_p = mle(&paged[c], &points[c]);
                let got_u = mle(pa[c], &points[c]);
                let mut b = 0;
                for col in 0..pa[c].width {
                    if mask[c][col] {
                        continue;
                    }
                    ncols += 1;
                    if got_p[col] == host[c][col] {
                        eq_paged += 1;
                    } else {
                        b += 1;
                    }
                    if got_u[col] == host[c][col] {
                        eq_unpaged += 1;
                    }
                }
                if b > 0 {
                    bad.push(format!("{}:{b}", CHIP_NAMES[c]));
                }
            }
            // (3b) Fused-gather costs (what a production prover adds if it gathers in passes it
            // already makes): the build's row-major -> column transpose (`group_columns_tiled_par`,
            // the evaluated / packed prefix) in emission order vs through the page order; and a
            // records-sized buffer per chip (value words a row) copied in order vs gathered.
            let timing = std::env::var("DBH_TIME").is_ok_and(|v| v == "1");
            let mut fused = String::new();
            if timing {
                let vals: [usize; NUM_CHIPS] = [0, 4, 12, 17, 1, 4, 1, 1, 16, 4, 0, 0, 0];
                let best = |f: &dyn Fn()| {
                    let mut b = f64::MAX;
                    for _ in 0..3 {
                        let t = Instant::now();
                        f();
                        b = b.min(t.elapsed().as_secs_f64() * 1e3);
                    }
                    b
                };
                let tr_base = best(&|| {
                    for c in 0..NUM_CHIPS {
                        let g = pa[c];
                        std::hint::black_box(super::super::wlfm::group_columns_tiled_par(
                            &g.data,
                            g.width,
                            0..g.real_rows,
                            g.padded_rows,
                        ));
                    }
                });
                let tr_paged = best(&|| {
                    for c in 0..NUM_CHIPS {
                        std::hint::black_box(columns_paged(pa[c], &order[c]));
                    }
                });
                let bufs: Vec<Vec<u64>> = (0..NUM_CHIPS)
                    .map(|c| (0..(pa[c].real_rows * vals[c]) as u64).collect())
                    .collect();
                let rec_copy = best(&|| {
                    for c in 0..NUM_CHIPS {
                        let n = vals[c];
                        let mut out = vec![0u64; bufs[c].len()];
                        if n > 0 {
                            out.par_chunks_mut(n * 4096)
                                .zip(bufs[c].par_chunks(n * 4096))
                                .for_each(|(o, i)| o.copy_from_slice(i));
                        }
                        std::hint::black_box(out);
                    }
                });
                let rec_gather = best(&|| {
                    for c in 0..NUM_CHIPS {
                        let n = vals[c];
                        let mut out = vec![0u64; bufs[c].len()];
                        if n > 0 {
                            out.par_chunks_mut(n)
                                .zip(order[c].par_iter())
                                .for_each(|(o, &r)| {
                                    let r = r as usize * n;
                                    o.copy_from_slice(&bufs[c][r..r + n]);
                                });
                        }
                        std::hint::black_box(out);
                    }
                });
                fused = format!(
                    " | fused: prefix transpose {tr_base:.1} -> {tr_paged:.1} ms (+{:.1}), records copy \
                     {rec_copy:.1} -> gather {rec_gather:.1} ms (+{:.1})",
                    tr_paged - tr_base,
                    rec_gather - rec_copy
                );
            }
            // (4) Admission on the paged program.
            let rows: Vec<usize> = (0..NUM_CHIPS).map(|c| pa[c].real_rows).collect();
            let padded: Vec<usize> = (0..NUM_CHIPS).map(|c| pa[c].padded_rows).collect();
            let mut program = program;
            let arr: [compiler::ColumnGroup; NUM_CHIPS] =
                paged.try_into().unwrap_or_else(|_| panic!("13 groups"));
            program.groups = compiler::LfmColumnGroups::from_array(arr);
            let admitted = match super::super::validator::validate(&program) {
                Ok(()) => "admitted".to_string(),
                Err(e) => format!("refused {e:?}"),
            };
            let npages: usize = pages.iter().map(Vec::len).sum();
            let ok = eq_paged == ncols && same_chips == NUM_CHIPS && eq_unpaged < ncols;
            if !ok {
                fails.push(block);
            }
            println!(
                "PAGED BLOCK {block}: prover rows = host emission rows on {same_chips} / {NUM_CHIPS} chips | \
                 host eval = prover PAGED columns {eq_paged} / {ncols} {} | control: = UNPAGED columns \
                 {eq_unpaged} / {ncols} | bad {} | real rows {rows:?} padded {padded:?} pad nonzero cells \
                 {pad_nonzero} | entries {} pages {npages} | paged admission: {admitted} | costs: schedule \
                 (bridge: plan {:.3}s emit {:.3}s tpl {:.3}s) layout {lay_ms:.1} ms order {ord_ms:.1} ms \
                 permute prefix {perm_ms:.1} ms host eval {eval_ms:.1} ms | prover program {prog_s:.3}s \
                 (walk {walk:.3}s compile {compiled:.3}s){fused}",
                if eq_paged == ncols { "PASS" } else { "FAIL" },
                bad.join(","),
                entries.len(),
                d.plan_s,
                d.emit_s,
                d.tpl_s,
            );
        }
        assert!(
            fails.is_empty(),
            "blocks that fail the paged binding: {fails:?}"
        );
    }

    fn read_jobs() -> Vec<(u64, String, String)> {
        let jobs = std::fs::read_to_string(std::env::var("DBH_JOBS").expect("DBH_JOBS")).unwrap();
        jobs.lines()
            .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
            .map(|l| {
                let f: Vec<&str> = l.split('\t').collect();
                (f[0].parse().unwrap(), f[1].to_string(), f[2].to_string())
            })
            .collect()
    }

    /// Runs `f` on every job, `workers` at a time; results in job order.
    fn run_jobs<T: Send>(
        jobs: &[(u64, String, String)],
        workers: usize,
        f: &(dyn Fn(u64, &[u8], &std::path::Path) -> T + Sync),
    ) -> Vec<T> {
        let elfs: Mutex<HashMap<String, Arc<Vec<u8>>>> = Mutex::new(HashMap::new());
        let next = std::sync::atomic::AtomicUsize::new(0);
        let outs: Mutex<Vec<(usize, T)>> = Mutex::new(Vec::new());
        std::thread::scope(|sc| {
            for _ in 0..workers {
                sc.spawn(|| {
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        if i >= jobs.len() {
                            break;
                        }
                        let (block, elf, proof) = &jobs[i];
                        let elf = {
                            let mut m = elfs.lock().unwrap();
                            m.entry(elf.clone())
                                .or_insert_with(|| Arc::new(std::fs::read(elf).expect("elf")))
                                .clone()
                        };
                        let o = f(*block, &elf, std::path::Path::new(proof));
                        outs.lock().unwrap().push((i, o));
                    }
                });
            }
        });
        let mut v = outs.into_inner().unwrap();
        v.sort_by_key(|x| x.0);
        v.into_iter().map(|x| x.1).collect()
    }

    fn by_label(v: &[(&'static str, usize, u64)], top: usize) -> String {
        v.iter()
            .take(top)
            .map(|(l, n, i)| format!("{l}:{n}/{i}"))
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Held-out closure of the ROM: learn on the first `DBH_LEARN` jobs (default 60), then count
    /// per held-out job the bodies the frozen ROM lacks and their instructions (each new body once
    /// a block). `DBH_VALSLOTS=0` turns rule 1 (value slots) off. `DBH_WORKERS` (default 8).
    #[test]
    #[ignore = "design B ROM closure census: needs DBH_JOBS; box CPU only"]
    fn designb_host_close() {
        let jobs = read_jobs();
        let learn: usize = std::env::var("DBH_LEARN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(60)
            .min(jobs.len());
        let workers: usize = std::env::var("DBH_WORKERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8);
        let slots = std::env::var("DBH_VALSLOTS").map_or(true, |v| v != "0");
        VALUE_SLOTS.store(slots, std::sync::atomic::Ordering::Relaxed);
        let mask = mult_mask();
        let rom: Rom = Mutex::new(HashMap::new());
        let t0 = Instant::now();
        println!(
            "DBH CLOSE value slots {slots}, learn {learn} of {} jobs",
            jobs.len()
        );
        let seen = Mutex::new(std::collections::BTreeSet::<String>::new());
        run_jobs(&jobs[..learn], workers, &|block, elf, path| {
            let st = statement_of(path);
            let d = schedule_of(elf, &st, &rom, &mask, true).expect("schedule_of");
            KINDS.with(|k| seen.lock().unwrap().extend(k.borrow().iter().cloned()));
            println!(
                "DBH LEARN {block}: instrs {} segs {} entries {} words {} new {} ({} instrs) | {}",
                d.instrs.len(),
                d.segs,
                d.sched.entries.len(),
                d.words_total,
                d.new_bodies,
                d.new_instrs,
                by_label(&d.new_by, 6)
            );
        });
        let frozen: HashMap<u128, Option<Arc<Body>>> = rom.lock().unwrap().clone();
        let held: Vec<&Arc<Body>> = frozen.values().flatten().collect();
        let mut fam: HashMap<&'static str, (usize, u64)> = HashMap::new();
        for b in &held {
            let e = fam.entry(b.label).or_default();
            e.0 += 1;
            e.1 += b.n_instrs as u64;
        }
        let mut fam: Vec<(&'static str, usize, u64)> =
            fam.into_iter().map(|(l, (n, i))| (l, n, i)).collect();
        fam.sort_by_key(|x| std::cmp::Reverse(x.2));
        let rom_instrs: u64 = held.iter().map(|b| b.n_instrs as u64).sum();
        let rom_cells: u64 = held.iter().map(|b| b.cells() as u64).sum();
        println!(
            "DBH ROM after learning: bodies {} instrs {rom_instrs} cells {rom_cells} ({:.1} MB at 12 B) | \
             learn {:.0}s | families {}",
            held.len(),
            rom_cells as f64 * 12.0 / 1e6,
            t0.elapsed().as_secs_f64(),
            by_label(&fam, 20)
        );
        let tested = run_jobs(&jobs[learn..], workers, &|block, elf, path| {
            let st = statement_of(path);
            let local: Rom = Mutex::new(frozen.clone());
            hook::POOL_MISSES.with(|m| m.borrow_mut().clear());
            hook::AFFINE_ZERO.with(|a| a.set((0, 0)));
            let d = schedule_of(elf, &st, &local, &mask, true).expect("schedule_of");
            let misses = hook::POOL_MISSES.with(|m| std::mem::take(&mut *m.borrow_mut()));
            let unseen: Vec<String> = KINDS.with(|k| {
                let s = seen.lock().unwrap();
                k.borrow()
                    .iter()
                    .filter(|x| !s.contains(*x))
                    .cloned()
                    .collect()
            });
            println!("DBH KINDS {block}: unseen in training {:?}", unseen);
            let mut mv: Vec<(String, u64)> = misses.into_iter().collect();
            mv.sort_by_key(|x| std::cmp::Reverse(x.1));
            let total: u64 = mv.iter().map(|x| x.1).sum();
            let (az, anz) = hook::AFFINE_ZERO.with(|a| a.get());
            println!(
                "DBH MISSES {block}: {total} (affines: zero constant skipped {az}, carried {anz}) | {}",
                mv.iter()
                    .take(8)
                    .map(|(k, n)| format!("{k}={n}"))
                    .collect::<Vec<_>>()
                    .join(" ")
            );
            if !d.new_detail.is_empty() {
                println!("DBH NEWBODIES {block}: {}", d.new_detail.join(" | "));
            }
            println!(
                "DBH TEST {block}: instrs {} entries {} words {} E+W {} new {} ({} instrs) | {}{}",
                d.instrs.len(),
                d.sched.entries.len(),
                d.words_total,
                d.sched.entries.len() as u64 + d.words_total,
                d.new_bodies,
                d.new_instrs,
                by_label(&d.new_by, 8),
                if d.new_instrs == 0 { " CLOSED" } else { "" }
            );
            (
                block,
                d.new_instrs,
                d.sched.entries.len() as u64 + d.words_total,
            )
        });
        let n = tested.len();
        let zero = tested.iter().filter(|t| t.1 == 0).count();
        let mut ni: Vec<f64> = tested.iter().map(|t| t.1 as f64).collect();
        let mut ew: Vec<f64> = tested.iter().map(|t| t.2 as f64).collect();
        let maxb = tested.iter().max_by_key(|t| t.1).map(|t| t.0).unwrap_or(0);
        let pass = n > 0 && zero * 100 >= 95 * n && pct(&mut ni.clone(), 1.0) <= 3000.0;
        println!(
            "DBH CLOSE SUMMARY value slots {slots}: tested {n}, closed (0 new) {zero} ({:.1} %) | new instrs p50 \
             {:.0} p90 {:.0} max {:.0} (block {maxb}) | E+W p50 {:.0} max {:.0} | {} | {:.0}s",
            100.0 * zero as f64 / n.max(1) as f64,
            pct(&mut ni, 0.5),
            pct(&mut ni, 0.9),
            pct(&mut ni, 1.0),
            pct(&mut ew, 0.5),
            pct(&mut ew, 1.0),
            if pass { "PASS" } else { "FAIL" },
            t0.elapsed().as_secs_f64()
        );
    }
}
