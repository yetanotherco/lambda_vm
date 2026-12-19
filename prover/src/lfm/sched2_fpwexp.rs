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
        // FP_PIECE_LIB (test switch): every F / W / P group's live piece calls, each its exact
        // key, appended to the file (the harness's KC_PIECE_LIB library, from statements).
        if let Ok(path) = std::env::var("FP_PIECE_LIB") {
            let mut f = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)
                .expect("FP_PIECE_LIB file");
            let (mut n, mut units) = (0usize, 0usize);
            for (&g, &c) in groups.iter().zip(&classes) {
                if !matches!(c, 'F' | 'W' | 'P') {
                    continue;
                }
                let Ok(pc) = piece_cut(&plan, table, g, PIECE_LABELS, true, false) else {
                    continue;
                };
                units += 1;
                for (si, key) in pc.keys.iter().enumerate() {
                    if let Some(k) = key {
                        let sp = pc.spans[si];
                        let hex: String = k.iter().map(|x| format!("{x:02x}")).collect();
                        writeln!(f, "{hex} {} {}", sp.2, sp.1 - sp.0).expect("write");
                        n += 1;
                    }
                }
            }
            println!("FP {block}: PIECE LIB {n} live calls over {units} F / W / P units");
            SHAPES.with(|s| s.set(None));
            continue;
        }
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
    table: &'static ShapeTable,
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
    piece_lib_load();
    // KC_PIECE_TRAIN=rest (test switch): every job but the held-out blocks trains the library
    // (the piece arm below); with KC_PIECE_LIB_OUT its keys are also written out.
    if piece_rest() && !PIECE_HELD.contains(&block) && std::env::var("KC_PIECE_LIB_OUT").is_ok() {
        piece_train(block, plan, table, flats, parts);
    }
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
    let mut g_range: HashMap<usize, (usize, usize)> = HashMap::new();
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
        g_range.insert(u, (first, g_items.len()));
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
    // piece: every F / W / P unit cut at its pieces; the other units keep the FULL list's items.
    // KC_PIECE=1: spans from the scope marks (the oracle cut); KC_PIECE=2: the live piece calls
    // (the builder's itemized calls, keyed by their exact lookup keys) plus the hint calls.
    let piece_mode = std::env::var("KC_PIECE").unwrap_or_default();
    // KC_PIECE=3: as 2, and each unit's v3 cut (boundary marks at the shift claims) checked
    // against the v2 cut split at those calls' edges; the instructions it recovers counted.
    let piece_on = matches!(piece_mode.as_str(), "1" | "2" | "3");
    let live = matches!(piece_mode.as_str(), "2" | "3");
    let v3 = piece_mode == "3";
    let (mut v3_calls, mut v3_differ, mut v3_rec) = (0usize, 0usize, 0usize);
    let mut live_bodies: HashMap<[u8; 32], Vec<u128>> = HashMap::new();
    let (mut live_splits, mut live_calls, mut live_partial) = (0usize, 0usize, 0usize);
    let mut plist: Vec<Item> = Vec::new();
    let mut p_items: Vec<It> = Vec::new();
    let mut p_tmpls: Vec<Tmpl> = Vec::new();
    let mut p_reds: Vec<Red> = Vec::new();
    if piece_on {
        let pcls0 = plan.leaf_classes_for_test();
        let groups = plan.s2_groups_of(PartsOf::Closed).expect("groups");
        assert_eq!(groups.len(), parts.groups.len(), "one walk part a group");
        // KC_PIECE_TRAIN=none (test switch): no job trains, the library is the preloaded file's
        // (KC_PIECE_LIB) alone, so every job is out of sample.
        let train = if std::env::var("KC_PIECE_TRAIN").is_ok_and(|v| v == "none") {
            false
        } else if piece_rest() {
            !PIECE_HELD.contains(&block)
        } else {
            PIECE_TRAIN.contains(&block)
        };
        let mut piece_t: HashMap<[u8; 32], usize> = HashMap::new();
        let mut same_body: HashMap<(Vec<u128>, Vec<u32>), usize> = HashMap::new();
        let mut body_t: HashMap<u128, usize> = HashMap::new();
        let mut p_units: Vec<(usize, Vec<GCall>, Vec<u8>, Vec<[u8; 32]>)> = Vec::new();
        let mut tot = 0usize;
        let mut tot_cls: HashMap<char, [usize; 4]> = HashMap::new();
        let mut hit: HashMap<&'static str, (usize, usize)> = HashMap::new();
        let mut miss: HashMap<&'static str, (usize, usize)> = HashMap::new();
        let mut glue: HashMap<&'static str, usize> = HashMap::new();
        let (mut emit_ms, mut cut_ms, mut straddle, mut skipped) = (0f64, 0f64, 0usize, 0usize);
        let mut n_gcalls = 0usize;
        let mut glue_leaves = 0usize;
        let mut sstat: HashMap<&'static str, [u64; 13]> = HashMap::new();
        let mut all_leaves = 0usize;
        let t_cut = Instant::now();
        for m in &mixed {
            if m.e & UNIT_BIT == 0 {
                continue;
            }
            let u = (m.e & !UNIT_BIT) as usize;
            let cls = pcls0.get(u).copied().unwrap_or('?');
            if !matches!(cls, 'F' | 'W' | 'P') {
                continue;
            }
            let fl = &flats[u + 1];
            let pc = match piece_cut(plan, table, groups[u], PIECE_LABELS, live, false) {
                Ok(pc) => pc,
                Err(e) => {
                    println!("KC {block} PIECE: unit {u} ({cls}) cut failed: {e}: greedy items");
                    skipped += 1;
                    continue;
                }
            };
            if pc.leaves.len() != fl.len() {
                println!(
                    "KC {block} PIECE: unit {u} ({cls}): the cut's {} leaves vs the walk's {}: greedy items",
                    pc.leaves.len(),
                    fl.len()
                );
                skipped += 1;
                continue;
            }
            if v3 {
                let pc3 = piece_cut(plan, table, groups[u], PIECE_LABELS, true, true)
                    .expect("the v3 cut");
                let n = pc.instrs;
                let mut want: std::collections::BTreeSet<usize> =
                    pc.leaves.iter().map(|l| l.0).collect();
                want.insert(n);
                for (si, sp) in pc.spans.iter().enumerate() {
                    if !crate::lfm::builder::kc_piece::BOUNDARY.contains(&sp.2) {
                        continue;
                    }
                    let Some(key) = pc.keys[si] else { continue };
                    v3_calls += 1;
                    want.insert(sp.0);
                    want.insert(sp.1);
                    // A training block's boundary calls join the library (under v2 they own no
                    // leaf, so the leaf loop never trains them).
                    let known = {
                        let mut lib = PIECE_LIB.lock().unwrap();
                        if train {
                            let en = lib.entry(key).or_insert((sp.2, 0, 0));
                            en.1 += 1;
                            en.2 += (sp.1 - sp.0) as u64;
                        }
                        lib.contains_key(&key)
                    };
                    if !known {
                        continue;
                    }
                    for (x, l) in pc.leaves.iter().enumerate() {
                        if pc.of[x].is_none() && l.0 < sp.1 && l.1 > sp.0 {
                            v3_rec += l.1.min(sp.1) - l.0.max(sp.0);
                        }
                    }
                }
                let mut got: std::collections::BTreeSet<usize> =
                    pc3.leaves.iter().map(|l| l.0).collect();
                got.insert(pc3.instrs);
                v3_differ += want.symmetric_difference(&got).count();
            }
            emit_ms += pc.emit_ms;
            all_leaves += fl.len();
            live_partial += pc.partial;
            for (sp, st) in pc.spans.iter().zip(&pc.stats) {
                let e = sstat.entry(sp.2).or_insert([0u64; 13]);
                for x in 0..9 {
                    e[x] += st[x];
                }
                e[9] += 1;
                e[10] += (st[2] > 0) as u64;
                e[11] += (st[3] > 0) as u64;
                e[12] += (st[7] > 0) as u64;
            }
            cut_ms += pc.cut_ms;
            straddle += pc.straddle;
            tot += pc.instrs;
            let tc = tot_cls.entry(cls).or_default();
            tc[0] += pc.instrs;
            let kinds = word_kinds(&parts.groups[u].rec);
            assert_eq!(kinds.len(), fl.words.len(), "kinds of a part");
            let kinds4: Vec<u8> = kinds.iter().map(|&k| if k == 6 { 4 } else { k }).collect();
            let mut calls: Vec<GCall> = Vec::new();
            let mut keys: Vec<[u8; 32]> = Vec::new();
            let mut pend: Option<(usize, usize)> = None;
            let mut k = 0usize;
            while k < fl.len() {
                let mut e = k + 1;
                while e < fl.len() && pc.of[e] == pc.of[k] {
                    e += 1;
                }
                let ins: usize = (k..e).map(|x| pc.leaves[x].1 - pc.leaves[x].0).sum();
                let mut tmpl = None;
                match pc.of[k] {
                    Some(si) => {
                        let label = pc.spans[si as usize].2;
                        let key = match pc.keys[si as usize] {
                            Some(key) => {
                                // A live call: its template is its exact key's; every call of
                                // one key must hold the same leaves (else a split).
                                live_calls += 1;
                                let bodies: Vec<u128> = fl.bodies[k..e].to_vec();
                                match live_bodies.get(&key) {
                                    Some(b0) if *b0 != bodies => live_splits += 1,
                                    Some(_) => {}
                                    None => {
                                        live_bodies.insert(key, bodies);
                                    }
                                }
                                key
                            }
                            None => piece_key(label, fl, &kinds, k, e),
                        };
                        let known = {
                            let mut lib = PIECE_LIB.lock().unwrap();
                            if train {
                                let en = lib.entry(key).or_insert((label, 0, 0));
                                en.1 += 1;
                                en.2 += ins as u64;
                                true
                            } else {
                                lib.contains_key(&key)
                            }
                        };
                        if known && label == "hint" {
                            let h = hit.entry(label).or_default();
                            h.0 += 1;
                            h.1 += ins;
                            tc[1] += ins;
                            pend = Some(match pend {
                                Some((a, b)) if b == k => (a, e),
                                Some((a, b)) => {
                                    hint_runs(
                                        fl,
                                        &kinds,
                                        a,
                                        b,
                                        rom,
                                        &mut piece_t,
                                        &mut p_tmpls,
                                        &mut calls,
                                        &mut keys,
                                    );
                                    (k, e)
                                }
                                None => (k, e),
                            });
                            k = e;
                            continue;
                        }
                        if known {
                            // A key's template, shared with every earlier key whose calls are the
                            // same leaf bodies (keys that differ only in their port pattern or a
                            // literal): the library's key -> template map, built once.
                            let ti = match piece_t.get(&key) {
                                Some(&ti) => ti,
                                None => {
                                    let t = piece_tmpl(fl, k, e, rom);
                                    let ti = *same_body
                                        .entry((t.bodies.clone(), t.woff.clone()))
                                        .or_insert_with(|| {
                                            p_tmpls.push(t);
                                            p_tmpls.len() - 1
                                        });
                                    piece_t.insert(key, ti);
                                    ti
                                }
                            };
                            let h = hit.entry(label).or_default();
                            h.0 += 1;
                            h.1 += ins;
                            tc[1] += ins;
                            tmpl = Some(ti);
                            keys.push(key);
                        } else {
                            let h = miss.entry(label).or_default();
                            h.0 += 1;
                            h.1 += ins;
                            tc[2] += ins;
                            glue_leaves += e - k;
                        }
                    }
                    None => {
                        for x in k..e {
                            *glue.entry(pc.leaves[x].2).or_default() +=
                                pc.leaves[x].1 - pc.leaves[x].0;
                        }
                        glue_leaves += e - k;
                        tc[3] += ins;
                    }
                }
                if let Some((a, b)) = pend.take() {
                    hint_runs(
                        fl,
                        &kinds,
                        a,
                        b,
                        rom,
                        &mut piece_t,
                        &mut p_tmpls,
                        &mut calls,
                        &mut keys,
                    );
                }
                match (tmpl, calls.last_mut()) {
                    (None, Some(last)) if last.tmpl.is_none() && last.hi == k => last.hi = e,
                    _ => calls.push(GCall {
                        lo: k,
                        hi: e,
                        tmpl,
                        run: None,
                    }),
                }
                k = e;
            }
            if let Some((a, b)) = pend.take() {
                hint_runs(
                    fl,
                    &kinds,
                    a,
                    b,
                    rom,
                    &mut piece_t,
                    &mut p_tmpls,
                    &mut calls,
                    &mut keys,
                );
            }
            n_gcalls += calls.iter().filter(|c| c.tmpl.is_some()).count();
            for c in calls.iter().filter(|c| c.tmpl.is_none()) {
                for x in c.lo..c.hi {
                    let body = fl.bodies[x];
                    let nl = fl.words_of(x).len();
                    body_t.entry(body).or_insert_with(|| {
                        let r = rom[&body].rows;
                        let mut t = Tmpl {
                            bodies: vec![body],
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
                        p_tmpls.push(t);
                        p_tmpls.len() - 1
                    });
                }
            }
            p_units.push((u, calls, kinds4, keys));
        }
        let cut_wall = t_cut.elapsed().as_secs_f64() * 1e3;
        let mut p_range: HashMap<usize, (usize, usize)> = HashMap::new();
        for (u, calls, kinds4, _) in &p_units {
            let first = p_items.len();
            assemble(
                &flats[u + 1],
                kinds4,
                calls,
                leaf_at[u + 1],
                &body_t,
                &mut p_items,
                0,
            );
            p_range.insert(*u, (first, p_items.len()));
        }
        // The two halves alone (best of `reps`): the piece calls (bind + rule M), the glue's runs.
        let mut half = [f64::MAX; 2];
        for _ in 0..reps {
            for (hi_, mode) in [(0usize, 1u8), (1, 2)] {
                let ms = pool1.install(|| {
                    let mut sc: Vec<It> = Vec::with_capacity(p_items.len());
                    let t = Instant::now();
                    let mut found = 0usize;
                    for (u, calls, kinds4, keys) in &p_units {
                        if mode == 1 {
                            for key in keys {
                                found += piece_t.get(key).is_some() as usize;
                            }
                        }
                        assemble(
                            &flats[u + 1],
                            kinds4,
                            calls,
                            leaf_at[u + 1],
                            &body_t,
                            &mut sc,
                            mode,
                        );
                    }
                    std::hint::black_box(found);
                    t.elapsed().as_secs_f64() * 1e3
                });
                half[hi_] = half[hi_].min(ms);
            }
        }
        // Timed: bind (the key's template lookup) + rule M over the calls, and the glue's runs.
        let mut asm_best = f64::MAX;
        let mut scratch: Vec<It> = Vec::with_capacity(p_items.len());
        for _ in 0..reps {
            let ms = pool1.install(|| {
                scratch.clear();
                let t = Instant::now();
                let mut found = 0usize;
                for (u, calls, kinds4, keys) in &p_units {
                    for key in keys {
                        found += piece_t.get(key).is_some() as usize;
                    }
                    assemble(
                        &flats[u + 1],
                        kinds4,
                        calls,
                        leaf_at[u + 1],
                        &body_t,
                        &mut scratch,
                        0,
                    );
                }
                std::hint::black_box(found);
                t.elapsed().as_secs_f64() * 1e3
            });
            asm_best = asm_best.min(ms);
        }
        assert_eq!(scratch.len(), p_items.len(), "the timed assembly's items");
        for m in &mixed {
            if m.e & UNIT_BIT != 0 {
                let u = (m.e & !UNIT_BIT) as usize;
                let (src, (a, b), bit) = match p_range.get(&u) {
                    Some(&r) => (&p_items, r, PBIT),
                    None => (&g_items, g_range[&u], GBIT),
                };
                for (j, it) in src.iter().enumerate().take(b).skip(a) {
                    let rows = if bit == PBIT {
                        p_tmpls[it.tmpl].rows
                    } else {
                        g_tmpls[it.tmpl].rows
                    };
                    plist.push(Item {
                        rows,
                        count: it.n,
                        e: bit | j as u32,
                    });
                }
                continue;
            }
            plist.push(Item {
                rows: m.rows,
                count: m.count,
                e: m.e,
            });
        }
        for c in 0..NUM_CHIPS {
            let a: u64 = mixed.iter().map(|i| i.rows[c] * i.count as u64).sum();
            let b: u64 = plist.iter().map(|i| i.rows[c] * i.count as u64).sum();
            assert_eq!(a, b, "chip {c}: the piece list's rows");
        }
        p_reds = reductions(&mut p_items, &p_tmpls);
        let s =
            |m: &HashMap<&'static str, (usize, usize)>| -> usize { m.values().map(|x| x.1).sum() };
        let (h, mi) = (s(&hit), s(&miss));
        let g: usize = glue.values().sum();
        let pct = |x: usize| 100.0 * x as f64 / tot.max(1) as f64;
        let ncalls: usize =
            hit.values().map(|x| x.0).sum::<usize>() + miss.values().map(|x| x.0).sum::<usize>();
        let npiece_items = p_range.values().map(|r| r.1 - r.0).sum::<usize>();
        println!(
            "KC {block} PIECE: {} | F / W / P instructions {tot} over {} units ({skipped} skipped); piece hits {h} ({:.2} %), misses {mi} ({:.2} %), glue {g} ({:.2} %); GLUE + MISSES {:.2} %",
            if train {
                "LIBRARY block (in sample)"
            } else {
                "OUT OF SAMPLE"
            },
            p_units.len(),
            pct(h),
            pct(mi),
            pct(g),
            pct(g + mi)
        );
        for (cls, tc) in {
            let mut v: Vec<_> = tot_cls.iter().collect();
            v.sort();
            v
        } {
            let q = |x: usize| 100.0 * x as f64 / tc[0].max(1) as f64;
            println!(
                "KC {block} PIECE: class {cls}: instructions {} hits {:.2} % misses {:.2} % glue {:.2} %",
                tc[0],
                q(tc[1]),
                q(tc[2]),
                q(tc[3])
            );
        }
        println!(
            "KC {block} PIECE: {ncalls} piece calls -> {npiece_items} items ({} templates, {} piece keys this block, library {} keys); straddling spans {straddle}; emission {emit_ms:.0} ms + cut {cut_ms:.0} ms (untimed; cut pass wall {cut_wall:.0} ms)",
            p_tmpls.len(),
            piece_t.len(),
            PIECE_LIB.lock().unwrap().len()
        );
        println!(
            "KC {block} PIECE: glue + miss leaves {glue_leaves} of {all_leaves} F / W / P leaves"
        );
        if v3 {
            println!(
                "KC {block} PIECE V3: {v3_calls} boundary calls; the v3 cut vs the v2 cut split at their edges: {v3_differ} leaf boundaries differ; the v3 cut gives the calls {v3_rec} glue instructions ({:.2} %): COVERAGE v2 {:.2} % -> v3 {:.2} %",
                pct(v3_rec),
                pct(h),
                pct(h + v3_rec)
            );
        }
        if live {
            println!(
                "KC {block} PIECE LIVE: {live_calls} live piece calls over {} exact keys, KEY SPLITS {live_splits} (calls of one key holding other leaves); {live_partial} leaves straddle a call's edge (glue)",
                live_bodies.len()
            );
        }
        println!(
            "KC {block} PIECE: TIMED ASSEMBLY, 1 thread best of {reps}: {asm_best:.2} ms (MEASURED: piece calls alone {:.2} ms over {n_gcalls} calls, hint runs one call each; glue's affine runs alone {:.2} ms) + glue cut + identify {:.2}-{:.2} ms (MODEL: {} glue + miss instructions at 60-80 ns)",
            half[0],
            half[1],
            (g + mi) as f64 * 60e-6,
            (g + mi) as f64 * 80e-6,
            g + mi
        );
        let mut lab: Vec<(&'static str, usize, usize, usize, usize)> = Vec::new();
        let mut names: Vec<&'static str> = hit.keys().chain(miss.keys()).copied().collect();
        names.sort();
        names.dedup();
        for l in names {
            let a = hit.get(l).copied().unwrap_or_default();
            let b = miss.get(l).copied().unwrap_or_default();
            lab.push((l, a.0, a.1, b.0, b.1));
        }
        lab.sort_by_key(|x| std::cmp::Reverse(x.2 + x.4));
        for (l, hc, hi, mc, mi) in lab {
            println!(
                "KC {block} PIECE: label {l:<26} hit {hc:>7} calls {:>6.2} % | miss {mc:>6} calls {:>6.2} %",
                pct(hi),
                pct(mi)
            );
        }
        let mut sv: Vec<(&'static str, [u64; 13])> = sstat.into_iter().collect();
        sv.sort_by_key(|x| std::cmp::Reverse(x.1[0]));
        for (l, e) in &sv {
            println!(
                "KC {block} PSTATE {l:<26} spans {:>7} instrs {:>8} | consts {:>7} | earlier-const reads {:>7} (spans {:>6}) | consts read after {:>6} (spans {:>6}) | front reads {:>7} | port reads {:>8} | out-wires {:>7} | selects unread inside {:>6} (spans {:>6}) | hints {:>7}",
                e[9], e[0], e[1], e[2], e[10], e[3], e[11], e[4], e[5], e[6], e[7], e[12], e[8]
            );
        }
        let mut gl: Vec<(&'static str, usize)> = glue.into_iter().collect();
        gl.sort_by_key(|x| std::cmp::Reverse(x.1));
        for (l, n) in gl.iter().take(30) {
            println!("KC {block} PIECE: glue under {l:<26} {:>6.2} %", pct(*n));
        }
    }
    // The reference's sources, by the page's `e` mapped to a dense index.
    let mut dense: HashMap<u32, u32> = HashMap::new();
    for m in mixed.iter().chain(full.iter()).chain(plist.iter()) {
        if dense.contains_key(&m.e) {
            continue;
        }
        let src = if m.e & PBIT != 0 && m.e & (UNIT_BIT | HYB_BIT | GBIT) == 0 {
            let pi = &p_items[(m.e & !PBIT) as usize];
            Src::Rep {
                leaf0: pi.leaf0,
                per: pi.per,
            }
        } else if m.e & GBIT != 0 && m.e & (UNIT_BIT | HYB_BIT) == 0 {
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
            // Piece items (mode 3) by eval_rel over their own templates, timed in slot 7.
            let (pp3, rest): (Vec<Page>, Vec<Page>) = if mode == 3 {
                rest.iter()
                    .copied()
                    .partition(|p| p.e & PBIT != 0 && p.e & (UNIT_BIT | HYB_BIT | GBIT) == 0)
            } else {
                (Vec::new(), rest)
            };
            if !pp3.is_empty() {
                let t1 = Instant::now();
                let gp: Vec<Page> = pp3
                    .iter()
                    .map(|p| Page {
                        e: p.e & !PBIT,
                        ..*p
                    })
                    .collect();
                let (x, _) = eval_rel(c, &p_items, &p_tmpls, &p_reds, &gp, rom, &points[k], w, ph);
                split[7] += t1.elapsed().as_secs_f64() * 1e3;
                for (a, b) in v.iter_mut().zip(x) {
                    *a += b;
                }
            }
            // Greedy F / W / P items (mode 2) by eval_rel over their own templates, timed in slot 7.
            let (gp, rest): (Vec<Page>, Vec<Page>) = if mode >= 2 {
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
    let mut best = [[f64::MAX; 3]; 4];
    let mut best_split = [[0f64; 8]; 4];
    let mut keep: Option<Vec<(usize, Vec<FEE>, Vec<Page>)>> = None;
    let mut keep3: Option<Vec<(usize, Vec<FEE>, Vec<Page>)>> = None;
    let narms = if piece_on { 4 } else { 3 };
    for _ in 0..reps {
        for arm in 0..narms {
            let list: &[Item] = match arm {
                0 => &v2.items,
                1 => &mixed,
                2 => &full,
                _ => &plist,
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
            } else if arm == 3 {
                keep3 = Some(vals);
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
    if piece_on {
        println!(
            "KC {block} PIECE: paged chips, 1 thread best of {reps}: PIECE layout {:.2} + eval {:.2} = {:.2} ms (piece / greedy items {:.2} ms; replay template sums + pages {:.2} ms) | FULL (greedy) {:.2} ms",
            best[3][0],
            best[3][1],
            best[3][0] + best[3][1],
            best_split[3][7],
            best[3][2],
            best[2][0] + best[2][1]
        );
    }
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
    if let Some(vals3) = keep3 {
        let (mut eq3, mut df3) = (0usize, 0usize);
        pool.install(|| {
            for (tt, v, ps) in &vals3 {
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
                    eq3 += 1;
                } else {
                    df3 += 1;
                }
            }
        });
        println!(
            "KC {block} PIECE: reference (direct MLE of the PIECE layout's rows at the proof's points): EQUAL {eq3} / DIFFER {df3} paged tables"
        );
    }
}

// ---------------------------------------------------------------------------------------------
// piece (D-DESIGNB-FPW-DIRECT-fable.md section 5): F / W / P items cut at the pieces' scope
// instances (the query body between the chain probes), keyed by (label, structure, port
// pattern), the library from the three named blocks, repeats by rule M, the rest glue.

/// A piece-cut item tag in the piece list.
const PBIT: u32 = 1 << 28;

/// The library's blocks (every other block is out of sample).
const PIECE_TRAIN: [u64; 3] = [25475471, 25481021, 26427147];

/// The held-out blocks under `KC_PIECE_TRAIN=rest`: every other job of the run trains.
const PIECE_HELD: [u64; 4] = [26655060, 25475471, 25481021, 26427147];

/// `KC_PIECE_LIB=<file>` (test switch): the census's live piece keys (FP_PIECE_LIB, from
/// statements) added to the library once, before the first job.
fn piece_lib_load() {
    static DONE: std::sync::Once = std::sync::Once::new();
    DONE.call_once(|| {
        let Ok(path) = std::env::var("KC_PIECE_LIB") else {
            return;
        };
        let text = std::fs::read_to_string(&path).expect("KC_PIECE_LIB file");
        let mut lib = PIECE_LIB.lock().unwrap();
        let mut labels: HashMap<String, &'static str> = HashMap::new();
        let mut n = 0usize;
        for line in text.lines() {
            let mut w = line.split(' ');
            let (Some(hex), Some(label), Some(ins)) = (w.next(), w.next(), w.next()) else {
                continue;
            };
            let mut key = [0u8; 32];
            for (i, b) in key.iter_mut().enumerate() {
                *b = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).expect("hex");
            }
            let label: &'static str = labels
                .entry(label.to_string())
                .or_insert_with(|| Box::leak(label.to_string().into_boxed_str()));
            let en = lib.entry(key).or_insert((label, 0, 0));
            en.1 += 1;
            en.2 += ins.parse::<u64>().unwrap_or(0);
            n += 1;
        }
        println!("KC PIECE LIB: {n} census calls, library {} keys", lib.len());
    });
}

/// Whether the library trains on every job but [`PIECE_HELD`] (`KC_PIECE_TRAIN=rest`).
fn piece_rest() -> bool {
    std::env::var("KC_PIECE_TRAIN").is_ok_and(|v| v == "rest")
}

/// A training job under `KC_PIECE_TRAIN=rest`: every F / W / P unit's live piece calls (and its
/// hint spans) added to the library by key, as the full harness's training does.
fn piece_train(
    block: u64,
    plan: &WhirBlockPlan,
    table: &'static ShapeTable,
    flats: &[Flat],
    parts: &WalkParts,
) {
    let t = Instant::now();
    let pcls0 = plan.leaf_classes_for_test();
    let groups = plan.s2_groups_of(PartsOf::Closed).expect("groups");
    let (mut units, mut calls, mut skipped) = (0usize, 0usize, 0usize);
    // KC_PIECE_LIB_OUT=<file> (test switch): this job's keys appended, in KC_PIECE_LIB's form.
    let mut out = std::env::var("KC_PIECE_LIB_OUT").ok().map(|path| {
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .expect("KC_PIECE_LIB_OUT file")
    });
    for (u, &g) in groups.iter().enumerate() {
        if !matches!(pcls0.get(u).copied().unwrap_or('?'), 'F' | 'W' | 'P') {
            continue;
        }
        let fl = &flats[u + 1];
        let pc = match piece_cut(plan, table, g, PIECE_LABELS, true, false) {
            Ok(pc) if pc.leaves.len() == fl.len() => pc,
            _ => {
                skipped += 1;
                continue;
            }
        };
        units += 1;
        let kinds = word_kinds(&parts.groups[u].rec);
        let mut lib = PIECE_LIB.lock().unwrap();
        // The boundary calls (a v3 cut's; under v2 they own no leaf).
        for (si, sp) in pc.spans.iter().enumerate() {
            if let (Some(key), true) = (
                pc.keys[si],
                crate::lfm::builder::kc_piece::BOUNDARY.contains(&sp.2),
            ) {
                let en = lib.entry(key).or_insert((sp.2, 0, 0));
                en.1 += 1;
                en.2 += (sp.1 - sp.0) as u64;
                if let Some(f) = out.as_mut() {
                    use std::io::Write as _;
                    let hex: String = key.iter().map(|x| format!("{x:02x}")).collect();
                    writeln!(f, "{hex} {} {}", sp.2, sp.1 - sp.0).expect("write");
                }
            }
        }
        let mut k = 0usize;
        while k < fl.len() {
            let mut e = k + 1;
            while e < fl.len() && pc.of[e] == pc.of[k] {
                e += 1;
            }
            if let Some(si) = pc.of[k] {
                let label = pc.spans[si as usize].2;
                let key =
                    pc.keys[si as usize].unwrap_or_else(|| piece_key(label, fl, &kinds, k, e));
                let ins: usize = (k..e).map(|x| pc.leaves[x].1 - pc.leaves[x].0).sum();
                let en = lib.entry(key).or_insert((label, 0, 0));
                en.1 += 1;
                en.2 += ins as u64;
                calls += 1;
                if let Some(f) = out.as_mut() {
                    use std::io::Write as _;
                    let hex: String = key.iter().map(|x| format!("{x:02x}")).collect();
                    writeln!(f, "{hex} {label} {ins}").expect("write");
                }
            }
            k = e;
        }
    }
    println!(
        "KC {block} PIECE TRAIN: {units} F / W / P units ({skipped} skipped), {calls} calls; library {} keys ({:.0} ms)",
        PIECE_LIB.lock().unwrap().len(),
        t.elapsed().as_secs_f64() * 1e3
    );
}

/// The piece labels (outermost wins; the query body comes from the chain probes).
const PIECE_LABELS: &[&str] = &[
    "hint",
    "emit_shift_claims",
    "emit_shift_weight",
    "emit_sumcheck_round",
    "counted_round",
    "counted_half",
    "counted_rel",
    "counted_pad_sel",
    "emit_table_term_at_with",
    "gamma_value_absorb",
    "xi_factor_absorb",
    "power_step",
    "emit_eq_eval",
    "weight_pair",
    "weight_column",
    "claimed_term",
    "emit_power_coefficients",
    "xi_round",
    "emit_combine",
    "emit_fraction",
    "emit_line",
    "emit_newton_step",
    "emit_verify_opening_at",
    "merkle_walk",
    "emit_fold_coset_lean",
    "emit_joint_block_leaf",
    "emit_block_leaf",
    "wrap_block",
];

/// The library: piece key -> (label, calls, instructions) over the named blocks.
static PIECE_LIB: std::sync::LazyLock<Mutex<HashMap<[u8; 32], (&'static str, u64, u64)>>> =
    std::sync::LazyLock::new(Default::default);

/// One group's piece cut: its leaves (instruction range, innermost label), per leaf the
/// outermost piece span holding its first instruction (or none: glue), the spans.
struct PCut {
    leaves: Vec<(usize, usize, &'static str)>,
    of: Vec<Option<u32>>,
    spans: Vec<(usize, usize, &'static str)>,
    /// Per span its live key (the builder's exact lookup key, digested), or none (a scope span).
    keys: Vec<Option<[u8; 32]>>,
    /// Leaves straddling a live call's edge (given to glue).
    partial: usize,
    instrs: usize,
    straddle: usize,
    emit_ms: f64,
    cut_ms: f64,
    /// Per span the builder state a replay must reproduce: instructions, constants, reads of
    /// earlier constants (pool hits or constant ports), constants read after the span, front
    /// reads, other port reads, out-wires (writes read after), selects with an output not read
    /// inside the span (their unread decision lies outside), hints.
    stats: Vec<[u64; 9]>,
}

/// Group `g` emitted after the front with its scope marks and the chain probes' steps, cut into
/// leaves as the walk cuts it, each leaf given to its outermost piece span.
fn piece_cut(
    plan: &WhirBlockPlan,
    table: &'static ShapeTable,
    g: usize,
    labels: &[&str],
    live: bool,
    marks: bool,
) -> Result<PCut, String> {
    use crate::lfm::builder::kc_piece::{PieceLib, PieceMode};
    use crate::lfm::whir_block::s2::SHAPES;
    use crate::lfm::whir_chain::onechain_steps::{self, Step};
    SHAPES.with(|s| s.set(Some(table)));
    let mut b = plan.closed_block_builder();
    let mut at = 0u32;
    let fr = plan.s2_emit_front_of(PartsOf::Closed, &mut b, &mut at)?;
    let _ = b.seal();
    let first = b.next_addr();
    b.resume_at(first, 0, &[])?;
    let t = Instant::now();
    hook::ON.with(|o| o.set(true));
    hook::N.with(|n| n.set(0));
    hook::MARKS.with(|m| m.borrow_mut().clear());
    let mut at2 = 0u32;
    if live {
        let mut lib = PieceLib::new(PieceMode::Itemize);
        lib.marks = marks;
        b.set_pieces(Some(Box::new(lib)));
    }
    let (r, steps) = onechain_steps::record(|| plan.s2_emit_group(&mut b, &fr, g, &mut at2));
    hook::ON.with(|o| o.set(false));
    SHAPES.with(|s| s.set(None));
    r?;
    let lib = b.take_pieces();
    let marks = hook::MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
    let piece = b.seal();
    let emit_ms = t.elapsed().as_secs_f64() * 1e3;
    let n = piece.instrs.len();
    let t = Instant::now();
    let leaves = cut(&piece.instrs, &marks)?;
    let cut_ms = t.elapsed().as_secs_f64() * 1e3;
    let mut inst: Vec<(usize, usize, &'static str)> = Vec::new();
    let mut stack: Vec<(usize, &'static str)> = Vec::new();
    for &(pos, l, enter) in &marks {
        if enter {
            stack.push((pos, l));
        } else if let Some((s, lab)) = stack.pop() {
            inst.push((s, pos, lab));
        }
    }
    // Live: the builder's itemized calls (each its exact key) and the hint calls; else every
    // scope instance of a piece label and the query bodies below.
    let mut live_key: HashMap<(usize, usize), [u8; 32]> = HashMap::new();
    let mut spans: Vec<(usize, usize, &'static str)> = if let Some(lib) = &lib {
        let mut words: Vec<&[u64]> = vec![&[]; lib.key_ids.len()];
        for (k, &id) in &lib.key_ids {
            words[id as usize] = k;
        }
        let mut v: Vec<(usize, usize, &'static str)> = inst
            .iter()
            .copied()
            .filter(|s| s.1 > s.0 && s.2 == "hint")
            .collect();
        for &(lo, hi, label, id) in &lib.calls {
            if hi > lo {
                let mut h = blake3::Hasher::new();
                h.update(label.as_bytes());
                for w in words[id as usize] {
                    h.update(&w.to_le_bytes());
                }
                live_key.insert((lo, hi), *h.finalize().as_bytes());
                v.push((lo, hi, label));
            }
        }
        v
    } else {
        inst.iter()
            .copied()
            .filter(|s| s.1 > s.0 && labels.contains(&s.2))
            .collect()
    };
    // Query bodies: tree 0's opening of query q to the next query's; the last to the end of the
    // innermost scope holding its start.
    let opens: Vec<(usize, usize, usize)> = steps
        .iter()
        .filter_map(|(s, p)| match s {
            Step::Opening {
                round,
                query,
                tree: 0,
            } => Some((*round, *query, *p)),
            _ => None,
        })
        .collect();
    for (i, &(r, q, p)) in opens.iter().enumerate().filter(|_| !live) {
        let end = match opens.get(i + 1) {
            Some(&(r2, q2, p2)) if r2 == r && q2 == q + 1 => p2,
            _ => inst
                .iter()
                .filter(|s| s.0 < p && p < s.1)
                .map(|s| s.1)
                .min()
                .unwrap_or(n),
        };
        if end > p {
            spans.push((p, end, "query_body"));
        }
    }
    spans.sort_by_key(|s| (s.0, std::cmp::Reverse(s.1)));
    let mut kept: Vec<(usize, usize, &'static str)> = Vec::new();
    let mut straddle = 0usize;
    for s in spans {
        match kept.last() {
            Some(k) if s.0 < k.1 => {
                if s.1 > k.1 {
                    straddle += 1;
                }
            }
            _ => kept.push(s),
        }
    }
    let end = piece.end_addr;
    let na = end.saturating_sub(first) as usize;
    let mut first_read = vec![u32::MAX; na];
    let mut last_read = vec![0u32; na];
    let mut wpos = vec![u32::MAX; na];
    let mut wconst = vec![false; na];
    let (mut rv, mut wv) = (Vec::new(), Vec::new());
    for (i, ins) in piece.instrs.iter().enumerate() {
        rv.clear();
        ins.reads_into(&mut rv);
        for a in &rv {
            if a.0 >= first && a.0 < end {
                let k = (a.0 - first) as usize;
                if first_read[k] == u32::MAX {
                    first_read[k] = i as u32;
                }
                last_read[k] = i as u32;
            }
        }
        wv.clear();
        ins.writes_into(&mut wv);
        for a in &wv {
            if a.0 >= first && a.0 < end {
                let k = (a.0 - first) as usize;
                wpos[k] = i as u32;
                wconst[k] = matches!(ins, Instr::Const { .. });
            }
        }
    }
    let mut stats = Vec::with_capacity(kept.len());
    for &(lo, hi, _) in &kept {
        let mut st = [0u64; 9];
        let read_after = |k: usize| first_read[k] != u32::MAX && last_read[k] as usize >= hi;
        let unread_in = |k: usize| first_read[k] == u32::MAX || first_read[k] as usize >= hi;
        for ins in &piece.instrs[lo..hi] {
            st[0] += 1;
            rv.clear();
            ins.reads_into(&mut rv);
            for a in &rv {
                if a.0 < first {
                    st[4] += 1;
                } else if a.0 < end {
                    let k = (a.0 - first) as usize;
                    if (wpos[k] as usize) < lo {
                        if wconst[k] {
                            st[2] += 1;
                        } else {
                            st[5] += 1;
                        }
                    }
                }
            }
            wv.clear();
            ins.writes_into(&mut wv);
            let ks: Vec<usize> = wv
                .iter()
                .filter(|a| a.0 >= first && a.0 < end)
                .map(|a| (a.0 - first) as usize)
                .collect();
            match ins {
                Instr::Const { .. } => {
                    st[1] += 1;
                    st[3] += ks.iter().filter(|&&k| read_after(k)).count() as u64;
                }
                Instr::Select { .. } => {
                    st[7] += ks.iter().any(|&k| unread_in(k)) as u64;
                }
                Instr::Hint { .. } => st[8] += 1,
                _ => {}
            }
            st[6] += ks.iter().filter(|&&k| read_after(k)).count() as u64;
        }
        stats.push(st);
    }
    // A leaf goes to the outermost span holding its first instruction; a live call takes only
    // the leaves wholly inside it (a leaf over its edge is glue).
    let mut of = Vec::with_capacity(leaves.len());
    let mut partial = 0usize;
    let mut j = 0usize;
    for &(lo, hi, _) in &leaves {
        while j < kept.len() && kept[j].1 <= lo {
            j += 1;
        }
        let inside = j < kept.len() && kept[j].0 <= lo;
        let whole = inside && (!live_key.contains_key(&(kept[j].0, kept[j].1)) || hi <= kept[j].1);
        if inside && !whole {
            partial += 1;
        } else if live
            && !inside
            && j < kept.len()
            && kept[j].0 < hi
            && live_key.contains_key(&(kept[j].0, kept[j].1))
        {
            partial += 1;
        }
        of.push(whole.then_some(j as u32));
    }
    let keys = kept
        .iter()
        .map(|s| live_key.get(&(s.0, s.1)).copied())
        .collect();
    Ok(PCut {
        leaves,
        of,
        keys,
        partial,
        spans: kept,
        instrs: n,
        straddle,
        emit_ms,
        cut_ms,
        stats,
    })
}

/// Per word of a group's leaves its recipe kind: 0 own, 1 B3, 2 B2, 3 outside cell (carried,
/// answer, front), 4 value, 5 literal lane, 6 label-affine value.
fn word_kinds(rec: &GroupRec) -> Vec<u8> {
    let mut k = Vec::new();
    for r in &rec.runs {
        for _ in 0..r.count {
            for x in &r.base {
                k.push(match x {
                    Rc::Own(_) => 0,
                    Rc::B3(_) => 1,
                    Rc::B2(_) => 2,
                    Rc::Carried(_) | Rc::Answer(_) | Rc::FrontEnd(_) => 3,
                    Rc::Val(_) => 4,
                    Rc::Slot(_) => 5,
                    Rc::Aff(..) => 6,
                });
            }
        }
    }
    k
}

/// A piece call's key: its label, its leaves' bodies, every word's structure (own and B3 / B2
/// words relative to the piece's anchors, values by value, literal lanes not at all) and the
/// port pattern (outside reads by first-seen rank, and which distinct ports are adjacent).
fn piece_key(label: &str, fl: &Flat, kinds: &[u8], lo: usize, hi: usize) -> [u8; 32] {
    let mut v: Vec<u8> = Vec::with_capacity(64 + 40 * (hi - lo));
    v.extend_from_slice(b"piece key v1");
    v.extend_from_slice(label.as_bytes());
    v.push(0);
    v.extend_from_slice(&((hi - lo) as u32).to_le_bytes());
    let anchor = (lo..hi)
        .find(|&k| kinds[fl.off[k] as usize] == 0)
        .map(|k| fl.words_of(k)[0])
        .unwrap_or(u64::MAX);
    let w0 = fl.words_of(lo);
    let (b3a, b2a) = (w0[1], w0[2]);
    let mut ports: Vec<u64> = Vec::new();
    let mut rank: HashMap<u64, u32> = HashMap::new();
    for k in lo..hi {
        v.extend_from_slice(&fl.bodies[k].to_le_bytes());
        let o = fl.off[k] as usize;
        for (j, &x) in fl.words_of(k).iter().enumerate() {
            let kd = kinds[o + j];
            let (c, p): (u8, i128) = match kd {
                5 | 6 => (kd, 0),
                4 => (4, x as i128),
                1 => (1, x as i128 - b3a as i128),
                2 => (2, x as i128 - b2a as i128),
                0 if x >= anchor => (0, x as i128 - anchor as i128),
                _ => {
                    let nr = rank.len() as u32;
                    let r = *rank.entry(x).or_insert_with(|| {
                        ports.push(x);
                        nr
                    });
                    (3, r as i128)
                }
            };
            v.push(c);
            v.extend_from_slice(&(p as i64).to_le_bytes());
        }
    }
    for w in ports.windows(2) {
        v.push((w[1] == w[0].wrapping_add(1)) as u8);
    }
    *blake3::hash(&v).as_bytes()
}

/// A group's call: a piece call with its template (leaves `lo..hi`), or glue (a miss included).
struct GCall {
    lo: usize,
    hi: usize,
    tmpl: Option<usize>,
    /// A hint run (the crate's one call for `hi - lo` hints): its per-hint stride.
    run: Option<Vec<i64>>,
}

/// A run of hint calls as the crate's hint-run calls: one call per affine run of one body
/// (template: one hint; `n` = its count, delta = its stride), each with its key.
#[allow(clippy::too_many_arguments)]
fn hint_runs(
    fl: &Flat,
    kinds: &[u8],
    lo: usize,
    hi: usize,
    rom: &HashMap<u128, Arc<Body>>,
    piece_t: &mut HashMap<[u8; 32], usize>,
    p_tmpls: &mut Vec<Tmpl>,
    calls: &mut Vec<GCall>,
    keys: &mut Vec<[u8; 32]>,
) {
    let per: Vec<(u128, &[u64])> = (lo..hi).map(|k| (fl.bodies[k], fl.words_of(k))).collect();
    for e in affine_runs(&per, |p| p.0, |p| p.1) {
        let l = lo + e.first_seg;
        let key = piece_key("hint", fl, kinds, l, l + 1);
        let ti = *piece_t.entry(key).or_insert_with(|| {
            p_tmpls.push(piece_tmpl(fl, l, l + 1, rom));
            p_tmpls.len() - 1
        });
        calls.push(GCall {
            lo: l,
            hi: l + e.count as usize,
            tmpl: Some(ti),
            run: Some(e.stride.clone()),
        });
        keys.push(key);
    }
}

/// A piece template: the call's leaves, every word its own lane.
fn piece_tmpl(fl: &Flat, lo: usize, hi: usize, rom: &HashMap<u128, Arc<Body>>) -> Tmpl {
    let mut t = Tmpl {
        bodies: Vec::new(),
        woff: Vec::new(),
        lane: Vec::new(),
        cst_off: Vec::new(),
        first: Vec::new(),
        rows: [0; NUM_CHIPS],
        nl: 0,
    };
    let mut acc = [0u32; NUM_CHIPS];
    for k in lo..hi {
        t.bodies.push(fl.bodies[k]);
        t.woff.push(t.lane.len() as u32);
        for _ in fl.words_of(k) {
            t.lane.push(t.nl as u32);
            t.cst_off.push(0);
            t.nl += 1;
        }
        t.first.push(acc);
        let r = &rom[&fl.bodies[k]].rows;
        for c in 0..NUM_CHIPS {
            acc[c] += r[c];
        }
    }
    t.woff.push(t.lane.len() as u32);
    t.first.push(acc);
    for c in 0..NUM_CHIPS {
        t.rows[c] = acc[c] as u64;
    }
    t
}

/// Rule M: the call joins the open item iff its lanes are repeat 0's + n x delta, exactly in the
/// integers (the second repeat sets the delta).
fn rule_m(it: &mut It, lanes: &[u64]) -> bool {
    if it.n == 1 {
        let mut d = Vec::with_capacity(lanes.len());
        for (a, b) in it.lanes.iter().zip(lanes) {
            match diff(*a, *b) {
                Some(x) => d.push(x),
                None => return false,
            }
        }
        it.delta = d;
        it.n = 2;
        return true;
    }
    let n = it.n as i128;
    for ((a, b), d) in it.lanes.iter().zip(lanes).zip(&it.delta) {
        if *a as i128 + n * *d as i128 != *b as i128 {
            return false;
        }
    }
    it.n += 1;
    true
}

/// One group's items from its calls: piece calls by rule M, glue by its leaves' affine runs.
fn assemble(
    fl: &Flat,
    kinds4: &[u8],
    calls: &[GCall],
    leaf0: usize,
    body_t: &HashMap<u128, usize>,
    items: &mut Vec<It>,
    mode: u8,
) {
    let mut open: Option<usize> = None;
    for c in calls {
        if (mode == 1 && c.tmpl.is_none()) || (mode == 2 && c.tmpl.is_some()) {
            open = None;
            continue;
        }
        match c.tmpl {
            Some(ti) if c.run.is_some() => {
                open = None;
                let a = fl.off[c.lo] as usize;
                let b = fl.off[c.lo + 1] as usize;
                items.push(It {
                    tmpl: ti,
                    n: (c.hi - c.lo) as u32,
                    lanes: fl.words[a..b].to_vec(),
                    delta: c.run.clone().unwrap(),
                    leaf0: leaf0 + c.lo,
                    per: 1,
                    kinds: kinds4[a..b].to_vec(),
                    red: Vec::new(),
                });
            }
            Some(ti) => {
                let (a, b) = (fl.off[c.lo] as usize, fl.off[c.hi] as usize);
                let lanes = &fl.words[a..b];
                if let Some(oi) = open
                    && items[oi].tmpl == ti
                    && rule_m(&mut items[oi], lanes)
                {
                    continue;
                }
                items.push(It {
                    tmpl: ti,
                    n: 1,
                    lanes: lanes.to_vec(),
                    delta: vec![0; lanes.len()],
                    leaf0: leaf0 + c.lo,
                    per: c.hi - c.lo,
                    kinds: kinds4[a..b].to_vec(),
                    red: Vec::new(),
                });
                open = Some(items.len() - 1);
            }
            None => {
                open = None;
                let per: Vec<(u128, &[u64])> = (c.lo..c.hi)
                    .map(|k| (fl.bodies[k], fl.words_of(k)))
                    .collect();
                for e in affine_runs(&per, |p| p.0, |p| p.1) {
                    let l = c.lo + e.first_seg;
                    let a = fl.off[l] as usize;
                    items.push(It {
                        tmpl: body_t[&e.body],
                        n: e.count,
                        lanes: e.base.clone(),
                        delta: e.stride.clone(),
                        leaf0: leaf0 + l,
                        per: 1,
                        kinds: kinds4[a..fl.off[l + 1] as usize].to_vec(),
                        red: Vec::new(),
                    });
                }
            }
        }
    }
}
