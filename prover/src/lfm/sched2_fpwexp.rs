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

use super::*;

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

#[test]
#[ignore = "fpwexp census: needs FP_JOBS and FP_OUT; box CPU only"]
fn fpwexp_census() {
    use super::super::super::super::super as lfm;
    use super::super::super::super::tests::{read_jobs_from, statement_and_map};
    use std::io::Write as _;
    use lfm::whir_block::s2::SHAPES;
    let jobs = read_jobs_from(&std::env::var("FP_JOBS").expect("FP_JOBS"));
    let segs = std::env::var("FP_SEGS").is_ok_and(|v| v == "1");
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
                let rows = seg_digests(&piece.instrs, &marks, &absolute, &blind);
                let so = seg_out.as_mut().unwrap();
                for (d, l, n, hf, hs) in rows {
                    writeln!(so, "SEG {block} {c} {pos} {d} {l} {n} {hf:032x} {hs:032x}")
                        .unwrap();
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
