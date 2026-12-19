//! fpwexp (test only, `#[ignore]`d, CPU, harness branch): E-a's census export for design B's
//! F / W / P groups at the current head. Per job (one-card closed files only) it builds the plan
//! and writes, per group, its class, its tables in group order (family, width, log height, page
//! position, AIR, first column's stack cell) and a hash of today's `s2_group_key` (JSONL, the
//! statements-128 schema plus `key`, `instrs`, `cell`), so the train / test key census runs on
//! the same script as Astra's 464 statements. With `FP_SEGS=1` every F / W / P group is emitted
//! with its scope marks and its stream is cut at depth 1, 2, 3 under the group's scope (the
//! segment census's cut): each segment named twice, by the full segment-relative digest
//! (release constants by address, literal values) and by its structure only (literal values
//! zeroed, release-constant reads as imports by first-seen index), to attribute the misses.

use super::super::super::super::{Item, Page, UNIT_BIT, layout_items_chip};
use super::*;
use rayon::prelude::*;

/// One segment's two names: (depth, label, instructions, full digest, structure digest).
type SegRow = (u8, &'static str, u32, u128, u128);

fn seg_digests(
    instrs: &[Instr],
    marks: &[(usize, &'static str, bool)],
    absolute: &Arc<[bool]>,
    blind: &Arc<[bool]>,
) -> Vec<SegRow> {
    let digest = |lo: usize,
                  hi: usize,
                  inner: &[(usize, &'static str, bool)],
                  label: &'static str,
                  gap: bool,
                  structure: bool|
     -> u128 {
        let mut seg: Vec<Instr> = instrs[lo..hi].to_vec();
        let mut w = Vec::new();
        let mut first = u64::MAX;
        let mut last = 0u64;
        let mut bases: HashMap<u64, u32> = HashMap::new();
        for ins in seg.iter_mut() {
            w.clear();
            ins.writes_into(&mut w);
            for a in &w {
                first = first.min(a.0);
                last = last.max(a.0);
            }
            if let Instr::Hint { arena, index, .. } = ins {
                let base = *bases.entry(*arena as u64).or_insert(*index);
                *index -= base;
            }
            if structure {
                if let Instr::Const { value, .. } = ins {
                    *value = [FE::zero(); 4];
                }
            }
        }
        let addrs = if first == u64::MAX {
            0
        } else {
            last + 1 - first
        };
        let rel: Vec<(usize, &'static str, bool)> =
            inner.iter().map(|&(p, l, e)| (p - lo, l, e)).collect();
        let abs = if structure { blind } else { absolute };
        let mut d = hook::StreamDigest::new(first, 0, 0, &[], &[], abs.clone());
        d.imports = Some(HashMap::new());
        let body = d.of_emission(&seg, &rel, addrs, &[]);
        let mut h = blake3::Hasher::new();
        h.update(b"FPWEXP SEG");
        h.update(label.as_bytes());
        h.update(&[gap as u8, structure as u8]);
        h.update(&body);
        u128::from_le_bytes(h.finalize().as_bytes()[..16].try_into().unwrap())
    };
    let mut out = Vec::new();
    for depth in [1usize, 2, 3] {
        let mut stack: Vec<&'static str> = Vec::new();
        let mut start = 0usize;
        let mut label = "top";
        let mut gap = true;
        let mut inner: Vec<(usize, &'static str, bool)> = Vec::new();
        let mut push = |lo: usize, hi: usize, inner: &[_], label, gap| {
            out.push((
                depth as u8,
                label,
                (hi - lo) as u32,
                digest(lo, hi, inner, label, gap, false),
                digest(lo, hi, inner, label, gap, true),
            ));
        };
        for &(pos, l, enter) in marks {
            let k = if enter {
                stack.len()
            } else {
                stack.len().saturating_sub(1)
            };
            if k <= depth {
                if pos > start {
                    push(start, pos, &inner, label, gap);
                }
                inner.clear();
                start = pos;
            } else {
                inner.push((pos, l, enter));
            }
            if enter {
                stack.push(l);
            } else {
                stack.pop();
            }
            if k <= depth {
                label = stack.last().copied().unwrap_or("top");
                gap = !enter;
            }
        }
        if instrs.len() > start {
            push(start, instrs.len(), &inner, label, gap);
        }
    }
    out
}

/// Every scope instance of the stream as its own segment (inclusive of its inner scopes), named
/// as [`seg_digests`] names a segment: (depth, label, instructions, full digest, structure
/// digest). The pieces each label's code emits, wherever they sit.
fn inst_digests(
    instrs: &[Instr],
    marks: &[(usize, &'static str, bool)],
    absolute: &Arc<[bool]>,
    blind: &Arc<[bool]>,
) -> Vec<SegRow> {
    let mut out = Vec::new();
    let mut stack: Vec<(usize, &'static str, usize)> = Vec::new();
    for (mi, &(pos, l, enter)) in marks.iter().enumerate() {
        if enter {
            stack.push((pos, l, mi));
            continue;
        }
        let Some((s, lab, m0)) = stack.pop() else {
            continue;
        };
        if pos <= s {
            continue;
        }
        let inner = &marks[m0 + 1..mi];
        out.push((stack.len() as u8, lab, (pos - s) as u32, 0, 0));
        let k = out.len() - 1;
        let (f, st) = inst_pair(&instrs[s..pos], &rebase(inner, s), lab, absolute, blind);
        out[k].3 = f;
        out[k].4 = st;
    }
    out
}

fn rebase(m: &[(usize, &'static str, bool)], s: usize) -> Vec<(usize, &'static str, bool)> {
    m.iter().map(|&(p, l, e)| (p - s, l, e)).collect()
}

/// One whole span's two digests (full, structure only).
fn inst_pair(
    seg0: &[Instr],
    rel: &[(usize, &'static str, bool)],
    label: &'static str,
    absolute: &Arc<[bool]>,
    blind: &Arc<[bool]>,
) -> (u128, u128) {
    let mut r = [0u128; 2];
    for (i, structure) in [false, true].into_iter().enumerate() {
        let mut seg: Vec<Instr> = seg0.to_vec();
        let mut w = Vec::new();
        let mut first = u64::MAX;
        let mut last = 0u64;
        let mut bases: HashMap<u64, u32> = HashMap::new();
        for ins in seg.iter_mut() {
            w.clear();
            ins.writes_into(&mut w);
            for a in &w {
                first = first.min(a.0);
                last = last.max(a.0);
            }
            if let Instr::Hint { arena, index, .. } = ins {
                let base = *bases.entry(*arena as u64).or_insert(*index);
                *index -= base;
            }
            if structure && let Instr::Const { value, .. } = ins {
                *value = [FE::zero(); 4];
            }
        }
        let addrs = if first == u64::MAX {
            0
        } else {
            last + 1 - first
        };
        let abs = if structure { blind } else { absolute };
        let mut d = hook::StreamDigest::new(first, 0, 0, &[], &[], abs.clone());
        d.imports = Some(HashMap::new());
        let body = d.of_emission(&seg, rel, addrs, &[]);
        let mut h = blake3::Hasher::new();
        h.update(b"FPWEXP INST");
        h.update(label.as_bytes());
        h.update(&[structure as u8]);
        h.update(&body);
        r[i] = u128::from_le_bytes(h.finalize().as_bytes()[..16].try_into().unwrap());
    }
    (r[0], r[1])
}

#[test]
#[ignore = "fpwexp census: needs FP_JOBS and FP_OUT; box CPU only"]
fn fpwexp_census() {
    use super::super::super::super::tests::{read_jobs_from, statement_and_map};
    use crate::lfm;
    use lfm::whir_block::s2::SHAPES;
    use std::io::Write as _;
    let jobs = read_jobs_from(&std::env::var("FP_JOBS").expect("FP_JOBS"));
    let seg_mode = std::env::var("FP_SEGS").unwrap_or_default();
    let segs = seg_mode == "1" || seg_mode == "2";
    let mut out = std::io::BufWriter::new(
        std::fs::File::create(std::env::var("FP_OUT").expect("FP_OUT")).expect("FP_OUT file"),
    );
    let mut seg_out = segs.then(|| {
        std::io::BufWriter::new(
            std::fs::File::create(std::env::var("FP_SEG_OUT").expect("FP_SEG_OUT"))
                .expect("FP_SEG_OUT file"),
        )
    });
    let mut tables: HashMap<String, &'static ShapeTable> = HashMap::new();
    let mut elfs: HashMap<String, Vec<u8>> = HashMap::new();
    for (block, elf_path, proof) in &jobs {
        let elf = elfs
            .entry(elf_path.clone())
            .or_insert_with(|| std::fs::read(elf_path).expect("elf"))
            .clone();
        #[allow(clippy::explicit_auto_deref)]
        let table: &'static ShapeTable = *tables.entry(elf_path.clone()).or_insert_with(|| {
            Box::leak(Box::new(
                ShapeTable::from_release(&elf).expect("shape table"),
            ))
        });
        let loaded = std::panic::catch_unwind(|| statement_and_map(std::path::Path::new(proof)));
        let (stm, map) = match loaded {
            Ok(v) => v,
            Err(_) => {
                println!("FP {block}: SKIP (the statement does not load at this head)");
                continue;
            }
        };
        if map.is_some() {
            println!("FP {block}: SKIP (a range file)");
            continue;
        }
        SHAPES.with(|s| s.set(Some(table)));
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = lfm::proof::block_base_options_under(&format.zf);
        let made = lfm::levels::level_plan_with(
            elf.as_slice().into(),
            &opts,
            &format,
            stm.view(),
            lfm::whir_block::PreparedRootsFrom::Commit,
            None,
            false,
        );
        let plan = match made {
            Ok(p) => p,
            Err(e) => {
                SHAPES.with(|s| s.set(None));
                println!("FP {block}: SKIP (plan: {e:?})");
                continue;
            }
        };
        let groups = plan.s2_groups_of(PartsOf::Closed).expect("groups");
        let classes = plan.group_classes_of(&groups);
        // The front once (its release constants name the absolute cells), then each F / W / P
        // group on a fresh builder after it.
        let (absolute, blind) = if segs {
            let mut bf = plan.closed_block_builder();
            let mut at0 = 0u32;
            hook::ON.with(|x| x.set(true));
            hook::N.with(|n| n.set(0));
            hook::MARKS.with(|m| m.borrow_mut().clear());
            let _front = plan
                .s2_emit_front_of(PartsOf::Closed, &mut bf, &mut at0)
                .expect("front");
            hook::ON.with(|x| x.set(false));
            let fm = hook::MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
            let fp = bf.seal();
            let rel = fm
                .iter()
                .find(|m| m.1 == "release_end")
                .map(|m| m.0)
                .expect("release mark");
            let mut abs = vec![false; fp.end_addr as usize + 1];
            for ins in &fp.instrs[..rel] {
                if let Instr::Const { out, .. } = ins {
                    abs[out.0 as usize] = true;
                }
            }
            let n = abs.len();
            let a: Arc<[bool]> = abs.into();
            let bl: Arc<[bool]> = vec![false; n].into();
            (a, bl)
        } else {
            let e: Arc<[bool]> = Vec::new().into();
            (e.clone(), e)
        };
        let mut gjson = Vec::new();
        for (pos, (&g, &c)) in groups.iter().zip(&classes).enumerate() {
            let tabs = plan.fpwexp_tables(g).expect("tables");
            let key = plan.s2_group_key(g).expect("key");
            let kh = blake3::hash(key.as_bytes());
            let mut instrs = 0usize;
            if segs && matches!(c, 'F' | 'W' | 'P') {
                let mut b = plan.closed_block_builder();
                let mut at = 0u32;
                let fr = plan
                    .s2_emit_front_of(PartsOf::Closed, &mut b, &mut at)
                    .expect("front");
                let _ = b.seal();
                let first = b.next_addr();
                b.resume_at(first, 0, &[]).expect("resume");
                hook::ON.with(|o| o.set(true));
                hook::N.with(|n| n.set(0));
                hook::MARKS.with(|m| m.borrow_mut().clear());
                let mut at2 = 0u32;
                let r = plan.s2_emit_group(&mut b, &fr, g, &mut at2);
                hook::ON.with(|o| o.set(false));
                r.expect("group emission");
                let marks = hook::MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
                let piece = b.seal();
                instrs = piece.instrs.len();
                let rows = if seg_mode == "2" {
                    inst_digests(&piece.instrs, &marks, &absolute, &blind)
                } else {
                    seg_digests(&piece.instrs, &marks, &absolute, &blind)
                };
                let so = seg_out.as_mut().unwrap();
                for (d, l, n, hf, hs) in rows {
                    writeln!(so, "SEG {block} {c} {pos} {d} {l} {n} {hf:032x} {hs:032x}").unwrap();
                }
            }
            let ts: Vec<String> = tabs
                .iter()
                .map(|(fam, w, v, page, air, cell)| {
                    format!(
                        "{{\"kind\":\"{fam}\",\"width\":{w},\"log_height\":{v},\"air\":{air},\"page\":{},\"cell\":{}}}",
                        page.map_or("null".into(), |p| p.to_string()),
                        cell.map_or("null".into(), |p| p.to_string())
                    )
                })
                .collect();
            gjson.push(format!(
                "{{\"kind\":\"{c}\",\"position\":{pos},\"key\":\"{}\",\"instrs\":{instrs},\"tables\":[{}]}}",
                &kh.to_hex()[..32],
                ts.join(",")
            ));
        }
        SHAPES.with(|s| s.set(None));
        writeln!(
            out,
            "{{\"suite\":128,\"block\":{block},\"verdict\":\"ADMITTED\",\"source\":\"{proof}\",\"groups\":[{}]}}",
            gjson.join(",")
        )
        .unwrap();
        out.flush().unwrap();
        println!("FP {block}: {} groups", groups.len());
    }
}

/// E-b's tag for a frozen K / C replay item in the mixed item list (units carry `UNIT_BIT`,
/// front / tail entries their entry index).
const HYB_BIT: u32 = 1 << 30;

/// [`super::super::super::super::verify`]'s page placement: `p` cut in halves until each part
/// lies inside one table (`(from, padded)` in row order) at an offset its size divides.
fn place_real(p: Page, tabs: &[(u64, u64)], out: &mut [Vec<Page>]) {
    let size = 1u64 << (p.k + p.d);
    let i = tabs.partition_point(|t| t.0 <= p.offset);
    assert!(i > 0, "a page before the chip's tables");
    let (from, padded) = tabs[i - 1];
    let local = p.offset - from;
    if p.offset + size <= from + padded && local.is_multiple_of(size) {
        out[i - 1].push(Page { offset: local, ..p });
        return;
    }
    assert!(size > 1, "row {} lies past the chip's tables", p.offset);
    let half = size / 2;
    let (a, b) = if p.k > 0 {
        (
            Page { k: p.k - 1, ..p },
            Page {
                k: p.k - 1,
                q0: p.q0 + (1 << (p.k - 1)),
                offset: p.offset + half,
                ..p
            },
        )
    } else {
        (
            Page { d: p.d - 1, ..p },
            Page {
                d: p.d - 1,
                start: p.start + (1 << (p.d - 1)),
                offset: p.offset + half,
                ..p
            },
        )
    };
    place_real(a, tabs, out);
    place_real(b, tabs, out);
}

/// E-b follow-up: a greedy oracle F / W / P item tag in the mixed item list.
const GBIT: u32 = 1 << 29;

/// The desc1t descriptor (greedy period search, pmax 256) of one walked group's leaves: its top
/// items into `items` (templates deduplicated in `tmpls` by `tmpl_ix`), `leaf0` the group's
/// first leaf in the block's leaf order, the lane kinds from the group's record (own / B3 / B2
/// / import / value / literal) for the base-relative reduction.
#[allow(clippy::too_many_arguments)]
fn greedy_items(
    ar: &mut Arena,
    fl: &Flat,
    rec: &GroupRec,
    leaf0: usize,
    rom: &HashMap<u128, Arc<Body>>,
    tmpl_ix: &mut HashMap<[u8; 32], usize>,
    tmpls: &mut Vec<Tmpl>,
    items: &mut Vec<It>,
) -> usize {
    let per: Vec<(u128, &[u64])> = (0..fl.len())
        .map(|k| (fl.bodies[k], fl.words_of(k)))
        .collect();
    let mut kinds_of: Vec<u8> = Vec::with_capacity(fl.words.len());
    for r in &rec.runs {
        for _ in 0..r.count {
            for x in &r.base {
                kinds_of.push(match x {
                    Rc::Own(_) => 0,
                    Rc::B3(_) => 1,
                    Rc::B2(_) => 2,
                    Rc::Carried(_) | Rc::Answer(_) | Rc::FrontEnd(_) => 3,
                    Rc::Val(_) | Rc::Aff(..) => 4,
                    Rc::Slot(_) => 5,
                });
            }
        }
    }
    assert_eq!(kinds_of.len(), fl.words.len(), "kinds of a part");
    let ents = affine_runs(&per, |p| p.0, |p| p.1);
    let seq: Vec<u32> = ents.iter().map(|e| ar.tok(e)).collect();
    let (top, offs) = compress(ar, &seq, &[], 256);
    let first = items.len();
    let mut leaf = leaf0;
    for (&tn, &o) in top.iter().zip(&offs) {
        let node = &ar.nodes[tn as usize];
        let (key, kids_tmpl, n, delta, per_inst) = match &node.kind {
            Kind::Tok {
                body,
                count,
                stride,
            } => (
                tmpl_id(ar, None, None, *body),
                None,
                *count,
                stride.clone(),
                1usize,
            ),
            Kind::Rep {
                kids,
                off,
                n,
                delta,
            } => {
                let pi: u64 = kids.iter().map(|k| ar.nodes[*k as usize].leaves).sum();
                (
                    tmpl_id(ar, Some(kids), Some(off), 0),
                    Some(kids.clone()),
                    *n,
                    delta.clone(),
                    pi as usize,
                )
            }
        };
        let lanes = ar.lanes_of(tn).to_vec();
        let ti = match tmpl_ix.get(&key) {
            Some(&t) => t,
            None => {
                let t = match &kids_tmpl {
                    None => {
                        let Kind::Tok { body, .. } = &node.kind else {
                            unreachable!()
                        };
                        let nl = node.nl;
                        let r = rom[body].rows;
                        let mut t = Tmpl {
                            bodies: vec![*body],
                            woff: vec![0, nl as u32],
                            lane: (0..nl as u32).collect(),
                            cst_off: vec![0; nl],
                            first: vec![[0; NUM_CHIPS], r],
                            rows: [0; NUM_CHIPS],
                            nl,
                        };
                        for c in 0..NUM_CHIPS {
                            t.rows[c] = r[c] as u64;
                        }
                        t
                    }
                    Some(k) => tmpl_of(ar, k, rom),
                };
                tmpls.push(t);
                tmpl_ix.insert(key, tmpls.len() - 1);
                tmpls.len() - 1
            }
        };
        let mut pos = Vec::new();
        lane_positions(ar, tn, o as usize, &mut pos);
        let mut kinds = Vec::with_capacity(lanes.len());
        for t in pos {
            let l = ents[t].first_seg;
            kinds.extend_from_slice(&kinds_of[fl.off[l] as usize..fl.off[l + 1] as usize]);
        }
        assert_eq!(kinds.len(), lanes.len(), "lane kinds");
        items.push(It {
            tmpl: ti,
            n,
            lanes,
            delta,
            leaf0: leaf,
            per: per_inst,
            kinds,
            red: Vec::new(),
        });
        leaf += per_inst * n as usize;
    }
    assert_eq!(leaf, leaf0 + fl.len(), "the items cover the group's leaves");
    items.len() - first
}

/// Where a mixed item's rows come from, for the reference: a replay item (its oracle leaves), a
/// unit (its group's leaves), an entry (one leaf a repeat).
#[derive(Clone, Copy)]
enum Src {
    Rep {
        leaf0: usize,
        per: usize,
    },
    /// A unit: its rows in page order version 2's inner layout (`umap[(unit, chip)]`: per inner
    /// row its leaf and the body's row).
    Unit {
        u: usize,
    },
    Ent {
        first: usize,
        stride: usize,
    },
}

/// The direct MLE of chip `c`'s rows under `pages` (one table) at `r`.
#[allow(clippy::too_many_arguments)]
fn ref_mixed(
    c: usize,
    srcs: &[Src],
    umap: &HashMap<(usize, usize), Vec<(usize, u32)>>,
    pages: &[Page],
    per: &[(u128, &[u64])],
    rom: &HashMap<u128, Arc<Body>>,
    r: &[FEE],
    w: usize,
) -> Vec<FEE> {
    let n = r.len();
    let h = n / 2;
    let hi = multilinear::eq::eq_evals(&r[..n - h]);
    let lo = multilinear::eq::eq_evals(&r[n - h..]);
    pages
        .par_iter()
        .fold(
            || vec![FEE::zero(); w],
            |mut acc, p| {
                let rows_d = 1usize << p.d;
                let (s, e) = (p.start as usize, p.start as usize + rows_d);
                if let Src::Unit { u } = srcs[p.e as usize] {
                    assert_eq!(p.k, 0, "a unit is one instance");
                    let m = &umap[&(u, c)];
                    for row in s..e {
                        let (l, br) = m[row];
                        let (body, words) = per[l];
                        let b = &rom[&body];
                        let i = p.offset as usize + (row - s);
                        let eqv = &hi[i >> h] * &lo[i & ((1 << h) - 1)];
                        for col in 0..w {
                            let k = br as usize * w + col;
                            let mut x = b.cst[c][k];
                            if b.word[c][k] != NONE {
                                x += FE::from(words[b.word[c][k] as usize]);
                            }
                            if x != FE::zero() {
                                acc[col] += &x * &eqv;
                            }
                        }
                    }
                    return acc;
                }
                for q in 0..(1usize << p.k) {
                    let inst = p.q0 as usize + q;
                    let leaves: Vec<usize> = match srcs[p.e as usize] {
                        Src::Rep { leaf0, per } => {
                            (leaf0 + inst * per..leaf0 + (inst + 1) * per).collect()
                        }
                        Src::Unit { .. } => unreachable!("handled above"),
                        Src::Ent { first, stride } => vec![first + inst * stride],
                    };
                    let mut at = 0usize;
                    for l in leaves {
                        let (body, words) = per[l];
                        let b = &rom[&body];
                        let rr = b.rows[c] as usize;
                        let (lo_r, hi_r) = (at.max(s), (at + rr).min(e));
                        for row in lo_r..hi_r {
                            let i = p.offset as usize + q * rows_d + (row - s);
                            let eqv = &hi[i >> h] * &lo[i & ((1 << h) - 1)];
                            let br = row - at;
                            for col in 0..w {
                                let k = br * w + col;
                                let mut x = b.cst[c][k];
                                if b.word[c][k] != NONE {
                                    x += FE::from(words[b.word[c][k] as usize]);
                                }
                                if x != FE::zero() {
                                    acc[col] += &x * &eqv;
                                }
                            }
                        }
                        at += rr;
                        if at >= e {
                            break;
                        }
                    }
                }
                acc
            },
        )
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

/// E-b (`KC_HYBRID=1`, closed jobs): the hybrid layout on the proof's own level-1 points and
/// table cuts. Today's verifier runs on the file once (1 thread; its level-1 tables, digested
/// tables and points captured: [`L1_SEEN`]); the walk's v2 units come from
/// [`verify::level1_schedule`]. The mixed list is today's v2 item list with each K / C unit
/// replaced by the group's frozen replay items; F / W / P units, the front's and the tail's
/// entries stay; B3L stays unpaged (today's emission order, not evaluated here). Timed at 1
/// thread (best of `reps`): today's paged part (v2 items: layout, placement, units' evaluation)
/// and the hybrid's (layout, placement, replay items by `eval_rel`, the rest by today's
/// `eval_v2`). Checked: every paged table's hybrid value EQUAL to the direct MLE of the mixed
/// layout's rows at the same point.
#[allow(clippy::too_many_arguments)]
pub(super) fn hybrid(
    block: u64,
    elf_path: &str,
    proof: &str,
    plan: &WhirBlockPlan,
    walk_classes: &[char],
    flats: &[Flat],
    parts: &WalkParts,
    items: &[It],
    gitems: &[(usize, usize, usize, u64, u64, u64)],
    tmpls: &[Tmpl],
    reds: &[Red],
    rom: &HashMap<u128, Arc<Body>>,
    widths: &[usize],
    pool1: &rayon::ThreadPool,
    pool: &rayon::ThreadPool,
    reps: usize,
) {
    use super::super::super::super::verify;
    use crate::lfm::levels_file::BlockLevelsFile;
    use crate::lfm::wlfm::TableSource;
    let body_w: Vec<usize> = {
        let b = rom.values().next().expect("a body");
        (0..NUM_CHIPS).map(|c| b.width[c] as usize).collect()
    };
    if body_w != widths {
        println!(
            "KC {block} HYB: chip widths: the bodies' {body_w:?}, the mask's {widths:?}: using the bodies'"
        );
    }
    let widths: &[usize] = &body_w;
    let elf = std::fs::read(elf_path).expect("elf");
    let bytes = std::fs::read(proof).expect("proof file");
    let (comp, file) = BlockLevelsFile::from_published(&bytes, None).expect("a one-card file");
    *verify::L1_SEEN.lock().unwrap() = None;
    let t = Instant::now();
    let r = pool1.install(|| file.verify_compression(&elf, comp));
    let verify_ms = t.elapsed().as_secs_f64() * 1e3;
    println!("KC {block} HYB: today's verify, 1 thread: {verify_ms:.0} ms, {r:?}");
    let Some((trows, tables, points)) = verify::L1_SEEN.lock().unwrap().take() else {
        println!("KC {block} HYB: SKIP (the verifier did not reach level 1's evaluation)");
        return;
    };
    let key = verify::release_key()
        .expect("key")
        .expect("LAMBDA_DESIGNB_KEY");
    let sched = verify::level1_schedule(plan, PartsOf::Closed, key).expect("schedule");
    let v2 = sched.v2.as_ref().expect("the walk's units");
    let mut point_of: Vec<Option<usize>> = vec![None; trows.len()];
    for (k, &(t, nv, _)) in tables.iter().enumerate() {
        assert_eq!(points[k].len(), nv as usize);
        point_of[t] = Some(k);
    }
    // Per paged chip its tables (from, padded) and their table indices.
    let b3 = super::super::super::super::compiler::chip::B3L;
    let chips: Vec<usize> = (0..NUM_CHIPS)
        .filter(|&c| c != b3 || super::super::super::super::B3L_PAGED)
        .collect();
    let tabs_of: Vec<(Vec<usize>, Vec<(u64, u64)>)> = (0..NUM_CHIPS)
        .map(|c| {
            let mut ids = Vec::new();
            let mut tabs = Vec::new();
            for (t, tr) in trows.iter().enumerate() {
                if let TableSource::Chip { chip, from, .. } = tr.source
                    && chip == c
                {
                    ids.push(t);
                    tabs.push((from as u64, tr.padded as u64));
                }
            }
            (ids, tabs)
        })
        .collect();
    let cut_note: Vec<String> = chips
        .iter()
        .filter(|&&c| !tabs_of[c].0.is_empty())
        .map(|&c| {
            let pads: Vec<String> = tabs_of[c]
                .1
                .iter()
                .map(|t| format!("2^{}", t.1.trailing_zeros()))
                .collect();
            format!("chip {c}: {}", pads.join(","))
        })
        .collect();
    println!(
        "KC {block} HYB: {} level-1 tables, {} digested points; paged cuts {}",
        trows.len(),
        tables.len(),
        cut_note.join(" | ")
    );
    // The mixed list: v2's items, each K / C unit replaced by its group's frozen items.
    let mut by_group: HashMap<usize, (usize, usize)> = HashMap::new();
    for &(i, first, cnt, ..) in gitems {
        by_group.insert(i, (first, cnt));
    }
    let mut leaf_at = vec![0usize; flats.len() + 1];
    for (pi, fl) in flats.iter().enumerate() {
        leaf_at[pi + 1] = leaf_at[pi] + fl.len();
    }
    let mut mixed: Vec<Item> = Vec::with_capacity(v2.items.len() + items.len());
    let mut srcs: Vec<Src> = Vec::new();
    let (mut n_rep, mut n_unit_kc, mut n_unit_fwp, mut n_ent) = (0usize, 0usize, 0usize, 0usize);
    for it in &v2.items {
        if it.e & UNIT_BIT != 0 {
            let u = (it.e & !UNIT_BIT) as usize;
            let cls = walk_classes.get(u).copied().unwrap_or('?');
            if matches!(cls, 'K' | 'C')
                && let Some(&(first, cnt)) = by_group.get(&u)
            {
                n_unit_kc += 1;
                for (j, ri) in items[first..first + cnt].iter().enumerate() {
                    mixed.push(Item {
                        rows: tmpls[ri.tmpl].rows,
                        count: ri.n,
                        e: HYB_BIT | (first + j) as u32,
                    });
                    n_rep += 1;
                }
                continue;
            }
            n_unit_fwp += 1;
        } else {
            n_ent += 1;
        }
        mixed.push(Item {
            rows: it.rows,
            count: it.count,
            e: it.e,
        });
    }
    // The full list (E-b follow-up): every unit left in the mixed list (F / W / P / E, a K group
    // no replay macro holds) replaced by its greedy oracle descriptor items; entries stay.
    let mut gar = Arena::default();
    let mut g_ix: HashMap<[u8; 32], usize> = HashMap::new();
    let mut g_tmpls: Vec<Tmpl> = Vec::new();
    let mut g_items: Vec<It> = Vec::new();
    let mut full: Vec<Item> = Vec::with_capacity(mixed.len() * 4);
    let t_g = Instant::now();
    for m in &mixed {
        if m.e & UNIT_BIT == 0 {
            full.push(Item {
                rows: m.rows,
                count: m.count,
                e: m.e,
            });
            continue;
        }
        let u = (m.e & !UNIT_BIT) as usize;
        let first = g_items.len();
        greedy_items(
            &mut gar,
            &flats[u + 1],
            &parts.groups[u].rec,
            leaf_at[u + 1],
            rom,
            &mut g_ix,
            &mut g_tmpls,
            &mut g_items,
        );
        for (j, gi) in g_items.iter().enumerate().skip(first) {
            full.push(Item {
                rows: g_tmpls[gi.tmpl].rows,
                count: gi.n,
                e: GBIT | j as u32,
            });
        }
    }
    let g_reds = reductions(&mut g_items, &g_tmpls);
    let g_ms = t_g.elapsed().as_secs_f64() * 1e3;
    for c in 0..NUM_CHIPS {
        let a: u64 = mixed.iter().map(|i| i.rows[c] * i.count as u64).sum();
        let b: u64 = full.iter().map(|i| i.rows[c] * i.count as u64).sum();
        assert_eq!(a, b, "chip {c}: the full list's rows");
    }
    println!(
        "KC {block} HYB: full list {} items = replay items + {} greedy F / W / P / E items ({} templates; built from the oracle in {g_ms:.0} ms, not timed) + entries",
        full.len(),
        g_items.len(),
        g_tmpls.len()
    );
    // The reference's sources, by the page's `e` mapped to a dense index.
    let mut dense: HashMap<u32, u32> = HashMap::new();
    for m in mixed.iter().chain(full.iter()) {
        if dense.contains_key(&m.e) {
            continue;
        }
        let src = if m.e & GBIT != 0 && m.e & (UNIT_BIT | HYB_BIT) == 0 {
            let gi = &g_items[(m.e & !GBIT) as usize];
            Src::Rep {
                leaf0: gi.leaf0,
                per: gi.per,
            }
        } else if m.e & HYB_BIT != 0 && m.e & UNIT_BIT == 0 {
            let ri = &items[(m.e & !HYB_BIT) as usize];
            Src::Rep {
                leaf0: ri.leaf0,
                per: ri.per,
            }
        } else if m.e & UNIT_BIT != 0 {
            let u = (m.e & !UNIT_BIT) as usize;
            Src::Unit { u }
        } else {
            let en = &v2.entries[m.e as usize];
            Src::Ent {
                first: en.first_seg,
                stride: en.seg_stride as usize,
            }
        };
        dense.insert(m.e, srcs.len() as u32);
        srcs.push(src);
    }
    // Rows per chip: the mixed list holds the v2 list's.
    for c in 0..NUM_CHIPS {
        let a: u64 = v2.items.iter().map(|i| i.rows[c] * i.count as u64).sum();
        let b: u64 = mixed.iter().map(|i| i.rows[c] * i.count as u64).sum();
        assert_eq!(a, b, "chip {c}: the mixed list's rows");
    }
    println!(
        "KC {block} HYB: mixed list {} items = {n_rep} replay items (for {n_unit_kc} K / C units) + {n_unit_fwp} F / W / P / E units + {n_ent} front / tail entries; v2 list {} items",
        mixed.len(),
        v2.items.len()
    );
    // One evaluation of every paged table under `list`; `hyb` routes replay pages to eval_rel.
    // Per walk position its class (F / W / P / E / K / C), for the split of the units' time.
    let pcls = plan.leaf_classes_for_test();
    let slot_of = |p: &Page| -> usize {
        if p.e & UNIT_BIT == 0 {
            return 6;
        }
        match pcls.get((p.e & !UNIT_BIT) as usize).copied().unwrap_or('?') {
            'F' => 0,
            'W' => 1,
            'P' => 2,
            'E' => 3,
            'K' => 4,
            'C' => 5,
            _ => 7,
        }
    };
    let run = |list: &[Item],
               mode: u8,
               ph: &mut [f64; 3],
               split: &mut [f64; 8]|
     -> (f64, f64, Vec<(usize, Vec<FEE>, Vec<Page>)>) {
        let hyb = mode >= 1;
        let t = Instant::now();
        let pages: Vec<Vec<Page>> = (0..NUM_CHIPS).map(|c| layout_items_chip(list, c)).collect();
        let mut jobs: Vec<(usize, usize, Vec<Page>)> = Vec::new();
        for &c in &chips {
            let (ids, tabs) = &tabs_of[c];
            if ids.is_empty() {
                continue;
            }
            let mut out: Vec<Vec<Page>> = vec![Vec::new(); ids.len()];
            for p in &pages[c] {
                place_real(*p, tabs, &mut out);
            }
            for (t, ps) in ids.iter().zip(out) {
                if point_of[*t].is_some() {
                    jobs.push((c, *t, ps));
                }
            }
        }
        let lay_ms = t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        let mut vals = Vec::with_capacity(jobs.len());
        for (c, tt, ps) in jobs {
            let k = point_of[tt].unwrap();
            let w = widths[c];
            let mut v = vec![FEE::zero(); w];
            let (rep, rest): (Vec<Page>, Vec<Page>) = if hyb {
                ps.iter()
                    .copied()
                    .partition(|p| p.e & HYB_BIT != 0 && p.e & UNIT_BIT == 0)
            } else {
                (Vec::new(), ps.clone())
            };
            // Greedy F / W / P items (mode 2) by eval_rel over their own templates, timed in slot 7.
            let (gp, rest): (Vec<Page>, Vec<Page>) = if mode == 2 {
                rest.iter()
                    .copied()
                    .partition(|p| p.e & GBIT != 0 && p.e & (UNIT_BIT | HYB_BIT) == 0)
            } else {
                (Vec::new(), rest)
            };
            if !gp.is_empty() {
                let t1 = Instant::now();
                let gp: Vec<Page> = gp
                    .iter()
                    .map(|p| Page {
                        e: p.e & !GBIT,
                        ..*p
                    })
                    .collect();
                let (x, _) = eval_rel(c, &g_items, &g_tmpls, &g_reds, &gp, rom, &points[k], w, ph);
                split[7] += t1.elapsed().as_secs_f64() * 1e3;
                for (a, b) in v.iter_mut().zip(x) {
                    *a += b;
                }
            }
            if !rep.is_empty() {
                let rep: Vec<Page> = rep
                    .iter()
                    .map(|p| Page {
                        e: p.e & !HYB_BIT,
                        ..*p
                    })
                    .collect();
                let (x, _) = eval_rel(c, items, tmpls, reds, &rep, rom, &points[k], w, ph);
                for (a, b) in v.iter_mut().zip(x) {
                    *a += b;
                }
            }
            // The units' and entries' pages by class (each its own eval_v2 call, timed).
            let mut by: [Vec<Page>; 8] = Default::default();
            for p in &rest {
                by[slot_of(p)].push(*p);
            }
            for (si, pp) in by.iter().enumerate() {
                if pp.is_empty() {
                    continue;
                }
                let t1 = Instant::now();
                let x = super::super::super::units::eval_v2(v2, rom, c, pp, &points[k], w)
                    .expect("units");
                split[si] += t1.elapsed().as_secs_f64() * 1e3;
                for (a, b) in v.iter_mut().zip(x) {
                    *a += b;
                }
            }
            vals.push((tt, v, ps));
        }
        (lay_ms, t.elapsed().as_secs_f64() * 1e3, vals)
    };
    let mut best = [[f64::MAX; 3]; 3];
    let mut best_split = [[0f64; 8]; 3];
    let mut keep: Option<Vec<(usize, Vec<FEE>, Vec<Page>)>> = None;
    for _ in 0..reps {
        for arm in 0..3usize {
            let list: &[Item] = match arm {
                0 => &v2.items,
                1 => &mixed,
                _ => &full,
            };
            let mut ph = [0f64; 3];
            let mut split = [0f64; 8];
            let (lay, ev, vals) = pool1.install(|| run(list, arm as u8, &mut ph, &mut split));
            if lay + ev < best[arm][0] + best[arm][1] {
                best[arm] = [lay, ev, ph[1] / 1e6 + ph[2] / 1e6];
                best_split[arm] = split;
            }
            if arm == 2 {
                keep = Some(vals);
            }
        }
    }
    println!(
        "KC {block} HYB: paged chips, 1 thread best of {reps}: TODAY (v2 units) layout {:.2} + eval {:.2} = {:.2} ms | HYBRID layout {:.2} + eval {:.2} = {:.2} ms (replay items' template sums + pages {:.2} ms)",
        best[0][0],
        best[0][1],
        best[0][0] + best[0][1],
        best[1][0],
        best[1][1],
        best[1][0] + best[1][1],
        best[1][2]
    );
    println!(
        "KC {block} HYB: FULL (replay K / C + greedy F / W / P / E items + entries), 1 thread best of {reps}: layout {:.2} + eval {:.2} = {:.2} ms (greedy items {:.2} ms; replay template sums + pages {:.2} ms)",
        best[2][0],
        best[2][1],
        best[2][0] + best[2][1],
        best_split[2][7],
        best[2][2]
    );
    for (arm, name) in [(0usize, "TODAY"), (1usize, "HYBRID"), (2usize, "FULL")] {
        let x = &best_split[arm];
        println!(
            "KC {block} HYB: {name} eval_v2 split (ms, its best run): units F {:.2} W {:.2} P {:.2} E {:.2} K {:.2} C {:.2} | front / tail entries {:.2} | other units (FULL: greedy items) {:.2}",
            x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]
        );
    }
    // The reference: each paged table's direct MLE of the mixed layout's rows.
    let mut per_all: Vec<(u128, &[u64])> = Vec::new();
    for fl in flats {
        for k in 0..fl.len() {
            per_all.push((fl.bodies[k], fl.words_of(k)));
        }
    }
    // Each unit's inner layout (page order version 2: runs of one body, laid out per chip as
    // the outer items are), as a row map: inner row -> (leaf, body row).
    let mut umap: HashMap<(usize, usize), Vec<(usize, u32)>> = HashMap::new();
    for m in &mixed {
        if m.e & UNIT_BIT == 0 {
            continue;
        }
        let u = (m.e & !UNIT_BIT) as usize;
        let (l0, n) = (leaf_at[u + 1], flats[u + 1].len());
        let mut run0: Vec<usize> = Vec::new();
        let mut its: Vec<Item> = Vec::new();
        for l in l0..l0 + n {
            let body = per_all[l].0;
            match its.last_mut() {
                Some(it) if per_all[*run0.last().unwrap()].0 == body => it.count += 1,
                _ => {
                    run0.push(l);
                    its.push(Item {
                        rows: rom[&body].rows.map(|x| x as u64),
                        count: 1,
                        e: (run0.len() - 1) as u32,
                    });
                }
            }
        }
        for &c in &chips {
            let total: u64 = its.iter().map(|i| i.rows[c] * i.count as u64).sum();
            let mut map = vec![(usize::MAX, 0u32); total as usize];
            for p in layout_items_chip(&its, c) {
                let rd = 1usize << p.d;
                for q in 0..(1usize << p.k) {
                    let leaf = run0[p.e as usize] + p.q0 as usize + q;
                    for r in 0..rd {
                        map[p.offset as usize + q * rd + r] = (leaf, p.start + r as u32);
                    }
                }
            }
            assert!(
                map.iter().all(|x| x.0 != usize::MAX),
                "unit {u} chip {c}: every inner row placed"
            );
            umap.insert((u, c), map);
        }
    }
    let vals = keep.expect("a hybrid run");
    let (mut eq, mut df) = (0usize, 0usize);
    pool.install(|| {
        for (tt, v, ps) in &vals {
            let k = point_of[*tt].unwrap();
            let c = match trows[*tt].source {
                TableSource::Chip { chip, .. } => chip,
                _ => unreachable!(),
            };
            let dps: Vec<Page> = ps
                .iter()
                .map(|p| Page {
                    e: dense[&p.e],
                    ..*p
                })
                .collect();
            let want = ref_mixed(c, &srcs, &umap, &dps, &per_all, rom, &points[k], widths[c]);
            if &want == v {
                eq += 1;
            } else {
                df += 1;
                // Which side: the replay pages (eval_rel) or the units' / entries' (eval_v2).
                let is_rep = |p: &Page| p.e & HYB_BIT != 0 && p.e & UNIT_BIT == 0;
                let (rp, op): (Vec<Page>, Vec<Page>) = ps.iter().copied().partition(is_rep);
                let dense_of = |v: &[Page]| -> Vec<Page> {
                    v.iter().map(|p| Page { e: dense[&p.e], ..*p }).collect()
                };
                let mut ph = [0f64; 3];
                let rep_mine = if rp.is_empty() {
                    vec![FEE::zero(); widths[c]]
                } else {
                    let r2: Vec<Page> = rp.iter().map(|p| Page { e: p.e & !HYB_BIT, ..*p }).collect();
                    eval_rel(c, items, tmpls, reds, &r2, rom, &points[k], widths[c], &mut ph).0
                };
                let rep_ref = ref_mixed(c, &srcs, &umap, &dense_of(&rp), &per_all, rom, &points[k], widths[c]);
                let oth_mine = if op.is_empty() {
                    vec![FEE::zero(); widths[c]]
                } else {
                    super::super::super::units::eval_v2(v2, rom, c, &op, &points[k], widths[c]).expect("units")
                };
                let oth_ref = ref_mixed(c, &srcs, &umap, &dense_of(&op), &per_all, rom, &points[k], widths[c]);
                let n_unit = op.iter().filter(|p| p.e & UNIT_BIT != 0).count();
                let (up, ep): (Vec<Page>, Vec<Page>) = op.iter().copied().partition(|p| p.e & UNIT_BIT != 0);
                let side = |v: &[Page]| -> &'static str {
                    if v.is_empty() {
                        return "-";
                    }
                    let a = super::super::super::units::eval_v2(v2, rom, c, v, &points[k], widths[c]).expect("units");
                    let b = ref_mixed(c, &srcs, &umap, &dense_of(v), &per_all, rom, &points[k], widths[c]);
                    if a == b { "EQUAL" } else { "DIFFER" }
                };
                println!("KC {block} HYB: table {tt}: units alone {}, entries alone {}", side(&up), side(&ep));
                println!(
                    "KC {block} HYB: table {tt} (chip {c}, width {}) DIFFERS: replay pages {} {} | unit pages {n_unit} + entry pages {} {}",
                    widths[c],
                    rp.len(),
                    if rep_mine == rep_ref { "EQUAL" } else { "DIFFER" },
                    op.len() - n_unit,
                    if oth_mine == oth_ref { "EQUAL" } else { "DIFFER" },
                );
            }
        }
    });
    println!(
        "KC {block} HYB: reference (direct MLE of the FULL layout's rows at the proof's points): EQUAL {eq} / DIFFER {df} paged tables"
    );
}
