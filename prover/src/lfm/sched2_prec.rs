//! The piece release's recording (piece review F4): at release (`lean_plan kcbundle`, the K / C
//! bundle's census) every census proof's closed-block F / W / P groups run under one piece
//! library ([`PieceMode::Full`]: each call's template recorded, a key's later records checked
//! against its first by body digest), and each group's piece cut over the walk's own leaves gives
//! the release's hint keys (a run of leaves given to a hint span is a hint call, its structural
//! key over the walk's words, [`piece_key`]). No cut is frozen: layout v3 takes each group's cut
//! from the walk's own emission ([`super::pcut::live_cut`]). Recorded on the verifier's own plan
//! and walk ([`on_walk`], from the verifier's walk), so the library holds the verifier builder's
//! modes. Off (no recorder begun) nothing here runs.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Mutex;

use rayon::prelude::*;

use super::super::super::builder::kc_piece::{CutCall, KeyRef, PieceLib, PieceMode, piece_digest};
use super::super::super::whir_block::lean_plan::ShapeTable;
use super::super::super::whir_block::{PartsOf, WhirBlockPlan};
use super::pcut::{PCut, PIECE_LABELS, piece_cut, piece_key, word_kinds};
use super::stamp::{Emission, Stamp, of_call};
use super::{
    Ctx, Disk, Flat, Memo, Rc, Stats, WalkParts, cut, expand_parts, hook, kcclose, walk_parts,
};

/// A group's calls from its piece cut over the walk's leaves `fl` (word kinds `kinds`), as the
/// harness's hybrid reads a cut: each run of leaves given to one span is one call (a live span:
/// its exact key; a span without one: a hint span, keyed over the run); leaves of no span are
/// glue. Adjacent hint spans of one key are one hint run (hybrid's pending run, which its hint
/// runs then split by body).
pub(crate) fn cut_calls(pc: &PCut, fl: &Flat, kinds: &[u8]) -> Vec<CutCall> {
    let mut calls: Vec<CutCall> = Vec::new();
    let mut k = 0usize;
    while k < pc.of.len() {
        let mut e = k + 1;
        while e < pc.of.len() && pc.of[e] == pc.of[k] {
            e += 1;
        }
        if let Some(si) = pc.of[k] {
            let si = si as usize;
            let key = match pc.keys[si] {
                Some(d) => KeyRef::Piece(d),
                None => KeyRef::Hint(piece_key(pc.spans[si].2, fl, kinds, k, e)),
            };
            if let (KeyRef::Hint(_), Some(prev)) = (key, calls.last_mut())
                && prev.key == key
                && prev.hi as usize == k
            {
                prev.hi = e as u32;
                k = e;
                continue;
            }
            calls.push(CutCall {
                lo: k as u32,
                hi: e as u32,
                key,
            });
        }
        k = e;
    }
    calls
}

/// The walk of program `of` of `plan` on `ctx`'s ROM and maps, on an empty, frozen memo without
/// capture (every group emitted, its leaves exact, no K / C shadow or bundle collection rerun):
/// its parts and every leaf list expanded (front, each group, tail).
pub(crate) fn closed_walk(
    ctx: &Ctx<'_>,
    plan: &WhirBlockPlan,
    of: PartsOf,
) -> Result<(WalkParts, Vec<Flat>), String> {
    let workers = rayon::current_num_threads();
    let memo: Memo = Mutex::new(Default::default());
    let walk = Ctx {
        rom: ctx.rom,
        dmap: ctx.dmap,
        memo: &memo,
        mask: ctx.mask,
        table: ctx.table,
        scratch: ctx.scratch,
        learn: false,
        lean: false,
        disk: Disk::None,
        capture: false,
        kc: super::KcWalk::Off,
    };
    let mut st = Stats::default();
    let parts = walk_parts(&walk, plan, of, workers, &mut st, super::Span::ALL)?;
    let flats = expand_parts(&parts, workers, &mut st);
    Ok((parts, flats))
}

/// One itemized call's key digest, label and leaf form (`Err`: why its template has none).
pub(crate) type CallStamp = ([u8; 32], &'static str, Result<Stamp, &'static str>);

/// Every F / W / P group of program `of` of `plan`: its index, its calls (`Err`: the piece cut's
/// leaves are not the walk's) and its calls' leaf forms, on [`closed_walk`]'s leaves.
#[allow(clippy::type_complexity)]
pub(crate) fn closed_cuts(
    ctx: &Ctx<'_>,
    plan: &WhirBlockPlan,
    of: PartsOf,
    marks: bool,
) -> Result<Vec<(usize, Result<Vec<CutCall>, String>, Vec<CallStamp>)>, String> {
    let (parts, flats) = closed_walk(ctx, plan, of)?;
    let groups = plan.s2_groups_of(of)?;
    let classes = plan.group_classes_of(&groups);
    if parts.groups.len() != groups.len() || flats.len() != groups.len() + 2 {
        return Err(format!(
            "the piece recording: the walk has {} groups and {} leaf lists, the plan {} groups",
            parts.groups.len(),
            flats.len(),
            groups.len()
        ));
    }
    // The groups beside each other (each on its own builder, its hooks its thread's), in order.
    groups
        .par_iter()
        .zip(&classes)
        .enumerate()
        .filter(|(_, (_, c))| matches!(c, 'F' | 'W' | 'P'))
        .map(|(u, (&g, _))| {
            let fl = &flats[u + 1];
            let pc = piece_cut(plan, of, ctx.table, g, PIECE_LABELS, true, marks)?;
            let kinds = word_kinds(&parts.groups[u].rec);
            let calls = if pc.leaves.len() != fl.len() || kinds.len() != fl.words.len() {
                Err(format!(
                    "the piece cut has {} leaves, the walk {}",
                    pc.leaves.len(),
                    fl.len()
                ))
            } else {
                Ok(cut_calls(&pc, fl, &kinds))
            };
            let stamps = group_stamps(plan, of, ctx.table, g, (&parts, u), marks)?;
            Ok((g, calls, stamps))
        })
        .collect()
}

/// Group `g` emitted after the front, every call itemized, and each call's leaf form from the
/// walk's record of the group ([`of_call`]).
fn group_stamps(
    plan: &WhirBlockPlan,
    of: PartsOf,
    table: &'static ShapeTable,
    g: usize,
    (parts, u): (&WalkParts, usize),
    marks: bool,
) -> Result<Vec<CallStamp>, String> {
    use super::super::super::whir_block::s2::SHAPES;
    let (gp, front_end) = (&parts.groups[u], parts.front_end);
    SHAPES.with(|s| s.set(Some(table)));
    let run = || -> Result<Vec<CallStamp>, String> {
        let mut b = plan.closed_block_builder();
        let mut at = 0u32;
        let fr = plan.s2_emit_front_of(of, &mut b, &mut at)?;
        let _ = b.seal();
        let first = b.next_addr();
        b.resume_at(first, 0, &[])?;
        hook::ON.with(|o| o.set(true));
        hook::N.with(|n| n.set(0));
        hook::MARKS.with(|m| m.borrow_mut().clear());
        let mut lib = PieceLib::new(PieceMode::Itemize);
        lib.marks = marks;
        lib.keep = true;
        b.set_pieces(Some(Box::new(lib)));
        let mut at2 = 0u32;
        let r = plan.s2_emit_group(&mut b, &fr, g, &mut at2);
        hook::ON.with(|o| o.set(false));
        let lib = b
            .take_pieces()
            .ok_or("the piece recording: the library is gone")?;
        r?;
        let marks = hook::MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
        let piece = b.seal();
        let leaves: Vec<(usize, usize)> = cut(&piece.instrs, &marks)?
            .into_iter()
            .map(|(lo, hi, _)| (lo, hi))
            .collect();
        let recipes = kcclose::recipe_leaves(&gp.rec);
        if leaves.len() != recipes.len() || lib.kept.len() != lib.calls.len() {
            return Err(format!(
                "the piece recording: group {g} has {} leaves, its record {}; {} calls, {} kept",
                leaves.len(),
                recipes.len(),
                lib.calls.len(),
                lib.kept.len()
            ));
        }
        let slots = gp.slots();
        let lane0 = first_lanes(&recipes, slots)
            .map_err(|e| format!("the piece recording: group {g}: {e}: refused"))?;
        let arg = |r: &Rc| match *r {
            Rc::Carried(i) => gp.args.carried.get(i as usize).copied(),
            Rc::Answer(i) => gp.args.answers.get(i as usize).copied(),
            Rc::FrontEnd(o) => front_end.checked_sub(o),
            _ => None,
        };
        let abs = |a: u64| b.is_release(a);
        for k in &lib.kept {
            same_release(&abs, &parts.absolute, &k.ports)
                .map_err(|e| format!("the piece recording: group {g}: {e}: refused"))?;
        }
        let e = Emission {
            instrs: &piece.instrs,
            first,
            leaves: &leaves,
            rec: &gp.rec,
            slots,
            recipes: &recipes,
            lane0: &lane0,
            arg: &arg,
            abs: &abs,
        };
        let mut digests = vec![[0u8; 32]; lib.key_ids.len()];
        for (k, &id) in &lib.key_ids {
            digests[id as usize] = piece_digest(k).ok_or("a piece key without its label")?;
        }
        Ok(lib
            .calls
            .iter()
            .zip(&lib.kept)
            .map(|(&(i0, i1, label, id), k)| {
                let outs = |o: u64| k.outs.contains(&o);
                let s = of_call(&e, (i0, i1), k.anchor, k.n_addrs, &k.ports, &outs);
                (digests[id as usize], label, s)
            })
            .collect())
    };
    let r = run();
    SHAPES.with(|s| s.set(None));
    r
}

/// Each leaf's first literal lane among the group's (`slots`), which are as many as its leaves'
/// literal words. Another count is a fault of the walk, never a reason to leave a call's template out
/// of a bundle, so it ends the recording.
fn first_lanes(recipes: &[(u128, Vec<Rc>)], slots: &[u64]) -> Result<Vec<usize>, String> {
    let mut lane0 = Vec::with_capacity(recipes.len());
    let mut n = 0usize;
    for (_, w) in recipes {
        lane0.push(n);
        n += w.iter().filter(|r| matches!(r, Rc::Slot(_))).count();
    }
    if n != slots.len() {
        return Err(format!(
            "its leaves take {n} literal lanes and it holds {}",
            slots.len()
        ));
    }
    Ok(lane0)
}

/// Whether the recording and the walk take the same ports for release constants (or the zero
/// cell): a leaf's body holds such a port by address, any other as a word.
fn same_release(abs: &dyn Fn(u64) -> bool, absolute: &[bool], ports: &[u64]) -> Result<(), String> {
    let walk = |p: u64| {
        p == 0
            || usize::try_from(p)
                .ok()
                .and_then(|p| absolute.get(p))
                .is_some_and(|&a| a)
    };
    match ports.iter().find(|&&p| abs(p) != walk(p)) {
        None => Ok(()),
        Some(&p) => Err(format!(
            "the port at address {p} is a release constant for the {} only",
            if walk(p) { "walk" } else { "recording" }
        )),
    }
}

/// The leaf forms the census gave each key: the calls that agree, by which of their ports are
/// release constants; or why the key has none (its body runs at a hit).
#[derive(Default)]
struct Stamps {
    forms: BTreeMap<[u8; 32], (&'static str, Vec<(Stamp, usize)>)>,
    refused: BTreeMap<[u8; 32], (&'static str, &'static str)>,
}

impl Stamps {
    fn add(&mut self, (d, label, s): CallStamp) {
        let s = match s {
            Ok(s) => s,
            Err(why) => {
                self.refused.entry(d).or_insert((label, why));
                return;
            }
        };
        let v = &mut self.forms.entry(d).or_insert((label, Vec::new())).1;
        match v.iter_mut().find(|(t, _)| t.same_reads(&s)) {
            Some((t, n)) if *t == s => *n += 1,
            Some(_) => {
                self.refused
                    .entry(d)
                    .or_insert((label, "two calls of one key leave other leaves"));
            }
            None => v.push((s, 1)),
        }
    }

    /// Each key's form (the one most calls have, the first such by its bytes), and a summary.
    fn finish(self) -> (HashMap<[u8; 32], Stamp>, String) {
        let mut why: BTreeMap<(&str, &str), usize> = BTreeMap::new();
        for (label, w) in self.refused.values() {
            *why.entry((label, w)).or_default() += 1;
        }
        let mut more = 0usize;
        let mut out = HashMap::new();
        for (d, (_, v)) in self.forms {
            if self.refused.contains_key(&d) {
                continue;
            }
            more += usize::from(v.len() > 1);
            let best = v.into_iter().min_by_key(|(s, n)| {
                let mut b = Vec::new();
                s.encode(&mut b);
                (std::cmp::Reverse(*n), b)
            });
            out.extend(best.map(|(s, _)| (d, s)));
        }
        let mut why: Vec<_> = why.into_iter().collect();
        why.sort_by_key(|x| std::cmp::Reverse(x.1));
        let line = format!(
            "{} keys with their leaves ({more} also seen with other ports at release constants), {} \
             without: {}",
            out.len(),
            self.refused.len(),
            why.iter()
                .map(|((l, w), n)| format!("{l} {n} ({w})"))
                .collect::<Vec<_>>()
                .join(", ")
        );
        (out, line)
    }
}

/// Group `g` of program `of` on a fresh builder after the front, under `lib` (a full run:
/// every call's template recorded or checked); the library back.
fn record_group(
    plan: &WhirBlockPlan,
    of: PartsOf,
    table: &'static ShapeTable,
    g: usize,
    lib: Box<PieceLib>,
) -> Result<Box<PieceLib>, String> {
    use super::super::super::whir_block::s2::SHAPES;
    SHAPES.with(|s| s.set(Some(table)));
    let run = || -> Result<Box<PieceLib>, String> {
        let mut b = plan.closed_block_builder();
        let mut at = 0u32;
        let fr = plan.s2_emit_front_of(of, &mut b, &mut at)?;
        let _ = b.seal();
        let first = b.next_addr();
        b.resume_at(first, 0, &[])?;
        b.set_pieces(Some(lib));
        let mut at2 = 0u32;
        let r = plan.s2_emit_group(&mut b, &fr, g, &mut at2);
        let lib = b
            .take_pieces()
            .ok_or("the piece recording: the library is gone")?;
        r?;
        Ok(lib)
    };
    let r = run();
    SHAPES.with(|s| s.set(None));
    r
}

/// The recording's counts.
#[derive(Default)]
struct Counts {
    proofs: usize,
    groups: usize,
    calls: usize,
    hint_calls: usize,
    /// Groups whose piece cut's leaves are not the walk's (no hint keys taken from them).
    uncut: usize,
    /// Range programs (a two-card block's leaves).
    ranges: usize,
}

/// The release generation's recording: the library, the hint keys and the counts.
struct Record {
    order: u8,
    lib: Box<PieceLib>,
    hints: BTreeSet<[u8; 32]>,
    stamps: Stamps,
    n: Counts,
}

enum Recorder {
    Record(Record),
}

static RECORDER: Mutex<Option<Recorder>> = Mutex::new(None);

fn recorder() -> std::sync::MutexGuard<'static, Option<Recorder>> {
    RECORDER
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Starts the release generation's recording under level 1's page order `order` (3: the
/// boundary marks).
pub(crate) fn begin_record(order: u8) {
    let mut lib = PieceLib::new(PieceMode::Full);
    lib.marks = crate::lfm::builder::kc_piece::RELEASE_MARKS;
    *recorder() = Some(Recorder::Record(Record {
        order,
        lib: Box::new(lib),
        hints: BTreeSet::new(),
        stamps: Stamps::default(),
        n: Counts::default(),
    }));
}

/// The verifier's walk of program `of` (from the verifier's own walk, `ctx` its context): while
/// a recorder runs, the program's F / W / P groups recorded; else nothing.
pub(crate) fn on_walk(ctx: &Ctx<'_>, plan: &WhirBlockPlan, of: PartsOf) -> Result<(), String> {
    let mut guard = recorder();
    let Some(rec) = guard.as_mut() else {
        return Ok(());
    };
    match rec {
        Recorder::Record(r) => {
            match of {
                PartsOf::Closed => r.n.proofs += 1,
                PartsOf::Leaf(_) => r.n.ranges += 1,
            }
            let cuts = closed_cuts(ctx, plan, of, r.lib.marks)?;
            for (g, calls, stamps) in cuts {
                r.n.groups += 1;
                stamps.into_iter().for_each(|s| r.stamps.add(s));
                let lib = std::mem::replace(&mut r.lib, Box::new(PieceLib::new(PieceMode::Full)));
                r.lib = record_group(plan, of, ctx.table, g, lib)?;
                match calls {
                    Ok(c) => {
                        r.n.calls += c.len();
                        for x in &c {
                            if let KeyRef::Hint(d) = x.key {
                                r.n.hint_calls += 1;
                                r.hints.insert(d);
                            }
                        }
                    }
                    Err(_) => r.n.uncut += 1,
                }
            }
        }
    }
    Ok(())
}

/// Ends the recording: section (d)'s release form (the replayable templates and the hint keys)
/// and a summary.
pub(crate) fn finish_record() -> Result<(Vec<u8>, String), String> {
    let Some(Recorder::Record(r)) = recorder().take() else {
        return Err("the piece recording was not begun".into());
    };
    let hints: Vec<[u8; 32]> = r.hints.into_iter().collect();
    let (stamps, forms) = r.stamps.finish();
    let bytes = r.lib.release_bytes(r.order, &hints, &stamps);
    let (all, replayable) = r.lib.sizes();
    let out = r.lib.left_out();
    let n = &r.n;
    let line = format!(
        "PIECES order {} closed blocks {} range leaves {} groups {} calls {} (hint {}) | \
         templates {all} keys, {} shipped, {out} left out, {} unstable | {} groups uncut | \
         hint keys {} | section (d) {} bytes | LEAVES: {forms}",
        r.order,
        n.proofs,
        n.ranges,
        n.groups,
        n.calls,
        n.hint_calls,
        replayable - out,
        r.lib.unstable.len(),
        n.uncut,
        hints.len(),
        bytes.len()
    );
    Ok((bytes, line))
}

#[cfg(test)]
mod tests {
    use super::super::Flat;
    use super::super::pcut::{PCut, piece_key};
    use super::{cut_calls, same_release};
    use crate::lfm::builder::kc_piece::{CutCall, KeyRef};

    /// A port the recording and the walk do not both take for a release constant is refused.
    #[test]
    fn a_port_only_one_side_holds_by_address_is_refused() {
        let walk = [false, true, false, true];
        let abs = |a: u64| matches!(a, 0 | 1 | 3);
        assert_eq!(same_release(&abs, &walk, &[0, 1, 2, 3, 9]), Ok(()));
        let e = same_release(&|a| a == 1, &walk, &[1, 3]).unwrap_err();
        assert!(e.contains("address 3") && e.contains("walk only"), "{e}");
        let e = same_release(&|a| a <= 3, &walk, &[1, 2]).unwrap_err();
        assert!(
            e.contains("address 2") && e.contains("recording only"),
            "{e}"
        );
    }

    /// A group whose literal lanes are not as many as its leaves' literal words ends the recording.
    #[test]
    fn a_missing_literal_lane_ends_the_recording() {
        use super::{Rc, first_lanes};
        let leaves = [
            (1u128, vec![Rc::Slot(0), Rc::Own(0)]),
            (2, vec![Rc::Own(1)]),
            (1, vec![Rc::Slot(0), Rc::Slot(0)]),
        ];
        assert_eq!(first_lanes(&leaves, &[7, 8, 9]), Ok(vec![0, 1, 1]));
        for held in [&[][..], &[7, 8], &[7, 8, 9, 10]] {
            let e = first_lanes(&leaves, held).unwrap_err();
            assert_eq!(
                e,
                format!(
                    "its leaves take 3 literal lanes and it holds {}",
                    held.len()
                )
            );
        }
    }

    /// ★ The literal lanes that a walked group holds beside its record reach the templates cut from its
    /// calls.
    #[cfg(feature = "designb-v3")]
    #[test]
    fn a_groups_own_lanes_reach_its_calls_templates() {
        use super::super::super::super::whir_block::lean_plan::release_table;
        use super::super::super::tests::Spec;
        use super::{Ctx, Disk, PartsOf, Stamp, closed_cuts};
        let elf = crate::lfm::output_slot::tests::digest_guest();
        let plan = super::super::super::verify::tests::plan_of_spec(&elf, &Spec::Gov { h: 0 });
        let (rom, dmap, memo, scratch) = Default::default();
        let mask = super::super::super::mult_mask();
        let ctx = Ctx {
            rom: &rom,
            dmap: &dmap,
            memo: &memo,
            mask: &mask,
            table: release_table(plan.elf_bytes()).expect("a shape table"),
            scratch: &scratch,
            learn: false,
            lean: false,
            disk: Disk::None,
            capture: false,
            kc: super::super::KcWalk::Apart,
        };
        let cuts = closed_cuts(&ctx, &plan, PartsOf::Closed, true).expect("the cuts");
        let stamps = cuts.into_iter().flat_map(|c| c.2);
        let with = stamps.filter(|(_, _, s)| s.as_ref().is_ok_and(Stamp::has_lanes));
        assert!(with.count() > 0, "a template with a literal lane");
    }

    /// A recorded cut is the piece cut's runs of leaves of one span: a live span its exact key, a
    /// hint span its structural key over the run; leaves of no span are glue.
    #[test]
    fn a_cut_is_the_runs_of_one_span() {
        let mut fl = Flat::default();
        for (i, body) in [0u128, 1, 0, 1, 1, 0, 1, 0].into_iter().enumerate() {
            fl.push(body, &[10 + i as u64, 0, 0]);
        }
        let kinds = vec![0u8; fl.words.len()];
        let d = [7u8; 32];
        // Spans: a live call (leaves 1..3), a two-leaf hint span (3..5), two one-leaf hint spans
        // of other keys (5, 6), then glue.
        let pc = PCut {
            leaves: (0..8).map(|i| (i, i + 1, "x")).collect(),
            of: vec![
                None,
                Some(0),
                Some(0),
                Some(1),
                Some(1),
                Some(2),
                Some(3),
                None,
            ],
            spans: vec![
                (1, 3, "emit_line"),
                (3, 5, "hint"),
                (5, 6, "hint"),
                (6, 7, "hint"),
            ],
            keys: vec![Some(d), None, None, None],
            measures: super::super::pcut::CutMeasures {
                partial: 0,
                instrs: 6,
                straddle: 0,
                emit_ms: 0.0,
                cut_ms: 0.0,
                stats: vec![[0; 9]; 4],
            },
        };
        let calls = cut_calls(&pc, &fl, &kinds);
        assert_eq!(
            calls[..2],
            [
                CutCall {
                    lo: 1,
                    hi: 3,
                    key: KeyRef::Piece(d),
                },
                CutCall {
                    lo: 3,
                    hi: 5,
                    key: KeyRef::Hint(piece_key("hint", &fl, &kinds, 3, 5)),
                },
            ]
        );
        // Leaves 5 and 6 differ in body: two hint calls; the same two of one key: one run.
        assert_eq!(calls.len(), 4, "{calls:?}");
        let mut same = Flat::default();
        for i in 0..8u64 {
            same.push(0, &[10 + i, 0, 0]);
        }
        let runs = cut_calls(&pc, &same, &kinds);
        assert_eq!(runs.len(), 3, "{runs:?}");
        assert_eq!(
            runs[2],
            CutCall {
                lo: 5,
                hi: 7,
                key: KeyRef::Hint(piece_key("hint", &same, &kinds, 5, 6)),
            }
        );
        assert_ne!(
            piece_key("hint", &fl, &kinds, 3, 5),
            piece_key("hint", &fl, &kinds, 3, 4),
            "a hint call's key covers its run"
        );
    }
}
