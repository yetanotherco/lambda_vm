//! The piece release's recording (piece review F4): at release (`lean_plan kcbundle`, the K / C
//! bundle's census) every census proof's closed-block F / W / P groups run under one piece
//! library ([`PieceMode::Full`]: each call's template recorded, a key's later records checked
//! against its first by body digest), and each group's frozen call cut is taken from its piece
//! cut over the walk's own leaves: a run of leaves given to one live call is that call (its exact
//! key's digest), a run given to a hint span is a hint call (its structural key over the walk's
//! words, [`piece_key`]). A group key whose proofs disagree on its cut gets none (every leaf
//! glue); a call whose template is not replayable is glue. Recorded on the verifier's own plan
//! and walk ([`on_walk`], from the verifier's walk), so the library holds the verifier builder's
//! modes. Off (no recorder begun) nothing here runs.
//!
//! The same walk checks a pinned release's cuts ([`begin_check`]): each group's fresh cut, its
//! calls without a pinned template as glue (the release's own filter), must equal the frozen one.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::Mutex;

use super::super::super::builder::kc_piece::{
    CutCall, KeyRef, PieceLib, PieceMode, PieceModes, PieceRelease,
};
use super::super::super::whir_block::lean_plan::ShapeTable;
use super::super::super::whir_block::{PartsOf, WhirBlockPlan};
use super::pcut::{PCut, PIECE_LABELS, piece_cut, piece_key, word_kinds};
use super::{Ctx, Disk, Flat, Memo, Stats, WalkParts, expand_parts, walk_parts};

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

/// The walk of `plan`'s closed block on `ctx`'s ROM and maps, on an empty, frozen memo without
/// capture (every group emitted, its leaves exact, no K / C shadow or bundle collection rerun):
/// its parts and every leaf list expanded (front, each group, tail).
pub(crate) fn closed_walk(
    ctx: &Ctx<'_>,
    plan: &WhirBlockPlan,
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
    };
    let mut st = Stats::default();
    let parts = walk_parts(&walk, plan, PartsOf::Closed, workers, &mut st)?;
    let flats = expand_parts(&parts, workers, &mut st);
    Ok((parts, flats))
}

/// Every F / W / P group of `plan`'s closed block: its index, its key and its calls (`Err`: the
/// piece cut's leaves are not the walk's, so no cut is frozen), on [`closed_walk`]'s leaves.
#[allow(clippy::type_complexity)]
pub(crate) fn closed_cuts(
    ctx: &Ctx<'_>,
    plan: &WhirBlockPlan,
    marks: bool,
) -> Result<Vec<(usize, String, Result<Vec<CutCall>, String>)>, String> {
    let (parts, flats) = closed_walk(ctx, plan)?;
    let groups = plan.s2_groups_of(PartsOf::Closed)?;
    let classes = plan.group_classes_of(&groups);
    if parts.groups.len() != groups.len() || flats.len() != groups.len() + 2 {
        return Err(format!(
            "the piece recording: the walk has {} groups and {} leaf lists, the plan {} groups",
            parts.groups.len(),
            flats.len(),
            groups.len()
        ));
    }
    let mut out = Vec::new();
    for (u, (&g, &c)) in groups.iter().zip(&classes).enumerate() {
        if !matches!(c, 'F' | 'W' | 'P') {
            continue;
        }
        let key = plan.s2_group_key(g)?;
        let fl = &flats[u + 1];
        let pc = piece_cut(plan, ctx.table, g, PIECE_LABELS, true, marks)?;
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
        out.push((g, key, calls));
    }
    Ok(out)
}

/// Group `g` of the closed block on a fresh builder after the front, under `lib` (a full run:
/// every call's template recorded or checked); the library back.
fn record_group(
    plan: &WhirBlockPlan,
    table: &'static ShapeTable,
    g: usize,
    lib: Box<PieceLib>,
) -> Result<Box<PieceLib>, String> {
    use super::super::super::whir_block::s2::SHAPES;
    SHAPES.with(|s| s.set(Some(table)));
    let run = || -> Result<Box<PieceLib>, String> {
        let mut b = plan.closed_block_builder();
        let mut at = 0u32;
        let fr = plan.s2_emit_front_of(PartsOf::Closed, &mut b, &mut at)?;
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
    /// Groups whose piece cut's leaves are not the walk's (no cut frozen for their key).
    uncut: usize,
    /// Group keys whose proofs disagree on the cut.
    conflicts: usize,
    /// Range programs (no closed block): not recorded.
    ranges: usize,
}

/// The release generation's recording: the library, each group key's cut (`None`: the proofs
/// disagree, or one could not cut it) and the counts.
struct Record {
    order: u8,
    lib: Box<PieceLib>,
    cuts: BTreeMap<String, Option<Vec<CutCall>>>,
    n: Counts,
}

/// A pinned release's check: groups compared, equal, differing (first few named), and groups
/// whose key the release holds no cut for.
struct Check {
    release: PieceRelease,
    compared: usize,
    equal: usize,
    differ: Vec<String>,
    no_cut: usize,
    proofs: usize,
}

enum Recorder {
    Record(Record),
    Check(Box<Check>),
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
    lib.marks = order == 3;
    *recorder() = Some(Recorder::Record(Record {
        order,
        lib: Box::new(lib),
        cuts: BTreeMap::new(),
        n: Counts::default(),
    }));
}

/// Starts checking `release`'s frozen cuts against each walked proof's fresh ones.
pub(crate) fn begin_check(release: PieceRelease) {
    *recorder() = Some(Recorder::Check(Box::new(Check {
        release,
        compared: 0,
        equal: 0,
        differ: Vec::new(),
        no_cut: 0,
        proofs: 0,
    })));
}

/// The verifier's walk of program `of` (from the verifier's own walk, `ctx` its context): while
/// a recorder runs, the closed block's F / W / P groups recorded (or checked); else nothing.
pub(crate) fn on_walk(ctx: &Ctx<'_>, plan: &WhirBlockPlan, of: PartsOf) -> Result<(), String> {
    let mut guard = recorder();
    let Some(rec) = guard.as_mut() else {
        return Ok(());
    };
    match rec {
        Recorder::Record(r) => {
            if of != PartsOf::Closed {
                r.n.ranges += 1;
                return Ok(());
            }
            r.n.proofs += 1;
            let cuts = closed_cuts(ctx, plan, r.order == 3)?;
            for (g, key, calls) in cuts {
                r.n.groups += 1;
                let lib = std::mem::replace(&mut r.lib, Box::new(PieceLib::new(PieceMode::Full)));
                r.lib = record_group(plan, ctx.table, g, lib)?;
                let calls = match calls {
                    Ok(c) => {
                        r.n.calls += c.len();
                        r.n.hint_calls += c
                            .iter()
                            .filter(|x| matches!(x.key, KeyRef::Hint(_)))
                            .count();
                        Some(c)
                    }
                    Err(_) => {
                        r.n.uncut += 1;
                        None
                    }
                };
                match r.cuts.get_mut(&key) {
                    None => {
                        r.cuts.insert(key, calls);
                    }
                    Some(prev) => {
                        if prev.is_some() && *prev != calls {
                            r.n.conflicts += 1;
                            *prev = None;
                        }
                    }
                }
            }
        }
        Recorder::Check(c) => {
            if of != PartsOf::Closed {
                return Ok(());
            }
            c.proofs += 1;
            let modes = PieceModes::of(&plan.closed_block_builder());
            if modes != c.release.modes {
                return Err(format!(
                    "the piece cut check: the release was recorded under {:?}, this plan's builder \
                     runs {modes:?}",
                    c.release.modes
                ));
            }
            let marks = c.release.order == 3;
            for (_, key, calls) in closed_cuts(ctx, plan, marks)? {
                match cut_difference(&c.release, &key, calls) {
                    None => c.no_cut += 1,
                    Some(Ok(())) => {
                        c.compared += 1;
                        c.equal += 1;
                    }
                    Some(Err(why)) => {
                        c.compared += 1;
                        c.differ.push(if c.differ.len() < 8 {
                            why
                        } else {
                            String::new()
                        });
                    }
                }
            }
        }
    }
    Ok(())
}

/// A group's fresh calls against `release`'s frozen cut of its key `key`: `None` when the release
/// holds none; else equal, or the difference named. The fresh calls without a pinned template are
/// glue (the release's own filter); a group not cut as the walk has no calls.
fn cut_difference(
    release: &PieceRelease,
    key: &str,
    calls: Result<Vec<CutCall>, String>,
) -> Option<Result<(), String>> {
    let frozen = release.cut_for(key)?;
    let fresh: Vec<CutCall> = calls
        .map(|v| {
            v.into_iter()
                .filter(|x| match x.key {
                    KeyRef::Piece(d) => release.template_by_digest(&d).is_some(),
                    KeyRef::Hint(_) => true,
                })
                .collect()
        })
        .unwrap_or_default();
    if fresh.as_slice() == frozen {
        return Some(Ok(()));
    }
    Some(Err(format!(
        "group key {}: frozen {} calls, fresh {} (first difference at call {})",
        &key[..key.len().min(48)],
        frozen.len(),
        fresh.len(),
        frozen
            .iter()
            .zip(&fresh)
            .position(|(a, b)| a != b)
            .unwrap_or(frozen.len().min(fresh.len()))
    )))
}

/// Ends the recording: section (d)'s release form (the replayable templates, the hint keys of
/// the kept cuts, each agreed group key's cut with its unreplayable calls as glue) and a summary.
pub(crate) fn finish_record() -> Result<(Vec<u8>, String), String> {
    let Some(Recorder::Record(r)) = recorder().take() else {
        return Err("the piece recording was not begun".into());
    };
    let ok: HashSet<[u8; 32]> = r.lib.replayable_digests();
    let mut cuts: BTreeMap<String, Vec<CutCall>> = BTreeMap::new();
    let mut hints: BTreeSet<[u8; 32]> = BTreeSet::new();
    let (mut kept, mut glued) = (0usize, 0usize);
    for (key, calls) in &r.cuts {
        let Some(calls) = calls else {
            continue;
        };
        let v: Vec<CutCall> = calls
            .iter()
            .filter(|x| match x.key {
                KeyRef::Piece(d) => ok.contains(&d),
                KeyRef::Hint(_) => true,
            })
            .copied()
            .collect();
        glued += calls.len() - v.len();
        kept += v.len();
        for x in &v {
            if let KeyRef::Hint(d) = x.key {
                hints.insert(d);
            }
        }
        if !v.is_empty() {
            cuts.insert(key.clone(), v);
        }
    }
    let hints: Vec<[u8; 32]> = hints.into_iter().collect();
    let bytes = r.lib.release_bytes(r.order, &hints, &cuts);
    let (all, replayable) = r.lib.sizes();
    let n = &r.n;
    let line = format!(
        "PIECES order {} proofs {} (ranges {} not recorded) groups {} calls {} (hint {}) | \
         templates {all} keys, {replayable} replayable, {} unstable | cuts {} group keys \
         ({} conflicting, {} groups uncut), {kept} calls kept, {glued} unreplayable as glue | \
         hint keys {} | section (d) {} bytes",
        r.order,
        n.proofs,
        n.ranges,
        n.groups,
        n.calls,
        n.hint_calls,
        r.lib.unstable.len(),
        cuts.len(),
        n.conflicts,
        n.uncut,
        hints.len(),
        bytes.len()
    );
    Ok((bytes, line))
}

/// Ends a check: `Err` naming the first differing groups when any frozen cut is not the fresh
/// one; else the counts.
pub(crate) fn finish_check() -> Result<String, String> {
    let Some(Recorder::Check(c)) = recorder().take() else {
        return Err("the piece cut check was not begun".into());
    };
    let line = format!(
        "PIECE CUTS proofs {} groups compared {} equal {} differ {} (no frozen cut: {})",
        c.proofs,
        c.compared,
        c.equal,
        c.differ.len(),
        c.no_cut
    );
    if c.differ.is_empty() {
        Ok(line)
    } else {
        let named: Vec<&String> = c.differ.iter().filter(|s| !s.is_empty()).collect();
        Err(format!("{line}: {named:?}"))
    }
}

#[cfg(test)]
mod tests {
    use super::super::Flat;
    use super::super::pcut::{PCut, piece_key};
    use super::{cut_calls, cut_difference};
    use crate::lfm::builder::kc_piece::{CutCall, KeyRef, PieceLib, PieceMode, PieceRelease};

    /// A frozen cut is the piece cut's runs of leaves of one span: a live span its exact key, a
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
            partial: 0,
            instrs: 6,
            straddle: 0,
            emit_ms: 0.0,
            cut_ms: 0.0,
            stats: vec![[0; 9]; 4],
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

    /// The cut check: a fresh cut equal to the frozen one passes, a moved edge or a group not cut
    /// is a difference, a fresh call without a pinned template is glue, and a key the release
    /// holds no cut for is not compared.
    #[test]
    fn the_cut_check_names_a_moved_edge() {
        let h = [3u8; 32];
        let call = |lo, hi, key| CutCall { lo, hi, key };
        let cuts = std::collections::BTreeMap::from([(
            "g".to_string(),
            vec![call(0, 2, KeyRef::Hint(h)), call(4, 5, KeyRef::Hint(h))],
        )]);
        let lib = PieceLib::new(PieceMode::Full);
        let release = PieceRelease::parse(&lib.release_bytes(2, &[h], &cuts)).expect("parses");
        let frozen = cuts["g"].clone();
        assert_eq!(
            cut_difference(&release, "g", Ok(frozen.clone())),
            Some(Ok(()))
        );
        let mut unpinned = frozen.clone();
        unpinned.insert(1, call(2, 3, KeyRef::Piece([9; 32])));
        assert_eq!(cut_difference(&release, "g", Ok(unpinned)), Some(Ok(())));
        let mut moved = frozen.clone();
        moved[1].lo = 3;
        assert!(matches!(
            cut_difference(&release, "g", Ok(moved)),
            Some(Err(_))
        ));
        assert!(matches!(
            cut_difference(&release, "g", Err("uncut".into())),
            Some(Err(_))
        ));
        assert_eq!(cut_difference(&release, "other", Ok(frozen)), None);
    }
}
