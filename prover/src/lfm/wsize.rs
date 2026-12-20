//! Tool branch only (zf/designB-wsize, never merged): the bytes of a host-verified last level by
//! part, exact on a real file ([`report`], run by the native verifier on the proof it accepted) and
//! bounded by shape over a release tier file ([`census`]), under three changes of the last level:
//! `B` (heads and selects in one table each, rounds in full 2^18 chunks and one rounded
//! remainder), `T` (the 2^16 lean tail) and `C` (each tree's missing siblings only: no cap, no
//! bitmap, no reference).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;

use super::b3l_tables::B3lShape;
use super::designb_tier::{TierEntry, TierFile};
use super::last_level::{LastLevel, ProofCompression};
use super::levels::{ChainKind, fits_wrap, levers_bound, tier_last_artifacts};
use super::route2_key::LastShape;
use super::wire::{TightParts, TightShape};
use super::wlfm::{WlfmArtifacts, WlfmProof, closing_artifacts_from_shape};
use super::word::LfmWord;
use multilinear::whir_commit::Commitment;

struct Body {
    bytes: Vec<u8>,
    shape: TightShape,
    words: Vec<LfmWord>,
    state: std::ops::Range<usize>,
}

static BODY: Mutex<Option<Body>> = Mutex::new(None);

pub(crate) fn stash(
    bytes: &[u8],
    shape: &TightShape,
    words: &[LfmWord],
    state: &std::ops::Range<usize>,
) {
    *BODY.lock().expect("probe body") = Some(Body {
        bytes: bytes.to_vec(),
        shape: shape.clone(),
        words: words.to_vec(),
        state: state.clone(),
    });
}

fn parts_line(p: &TightParts) -> String {
    p.named()
        .iter()
        .map(|(n, b)| format!("{n}={b}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn chunks(l: &[u32]) -> String {
    l.iter().map(u32::to_string).collect::<Vec<_>>().join(",")
}

fn shape_line(s: &LastShape) -> String {
    format!(
        "lfm={} R={} H={} M={} C={} CR={}",
        s.lfm_chunks
            .iter()
            .map(|c| chunks(c))
            .collect::<Vec<_>>()
            .join("/"),
        chunks(&s.b3l[0]),
        chunks(&s.b3l[1]),
        chunks(&s.b3l[2]),
        chunks(&s.b3l[3]),
        chunks(&s.b3l[4]),
    )
}

/// One tree's frontier from its authenticated openings: `(siblings sent, of them with content not
/// sent before in this tree, distinct leaves)`. A sibling above the cap counts as new content.
fn frontier(openings: &[&multilinear::wsize_probe::Opening]) -> (usize, usize, usize) {
    let depth = openings[0].depth;
    let cap = &openings[0].cap;
    let cap_at = depth - cap.len().trailing_zeros() as usize;
    let mut node: BTreeMap<(usize, usize), Commitment> = BTreeMap::new();
    for o in openings {
        for (h, d) in o.siblings.iter().enumerate() {
            node.insert((h, (o.index >> h) ^ 1), *d);
        }
    }
    for (i, d) in cap.iter().enumerate() {
        node.insert((cap_at, i), *d);
    }
    let mut known: BTreeSet<usize> = openings.iter().map(|o| o.index).collect();
    let leaves = known.len();
    let (mut sent, mut content, mut unnamed) = (0, BTreeSet::new(), 0);
    for h in 0..depth {
        for &p in &known {
            if !known.contains(&(p ^ 1)) {
                sent += 1;
                match node.get(&(h, p ^ 1)) {
                    Some(d) => {
                        content.insert(*d);
                    }
                    None => unnamed += 1,
                }
            }
        }
        known = known.iter().map(|p| p >> 1).collect();
    }
    (sent, content.len() + unnamed, leaves)
}

/// Prints the accepted proof's bytes by part (they must sum to the body and re-encode to it) and
/// its Merkle bytes under `C`, exact from the authenticated positions.
pub(crate) fn report(a: &WlfmArtifacts, proof: &WlfmProof) -> Result<(), String> {
    let openings = multilinear::wsize_probe::take();
    let Some(body) = BODY.lock().expect("probe body").take() else {
        return Ok(());
    };
    let (again, parts) =
        super::wire::encode_tight_parts(proof, &body.shape, &body.words, body.state.clone())?;
    if again != body.bytes || parts.total() != body.bytes.len() {
        return Err(format!(
            "WSZ the parts do not give the body back: {} of {} bytes, equal {}",
            parts.total(),
            body.bytes.len(),
            again == body.bytes
        ));
    }
    let bound = super::wire::tight_bytes_max(&body.shape, body.state.len(), None)?;
    let mut trees: BTreeMap<usize, Vec<&multilinear::wsize_probe::Opening>> = BTreeMap::new();
    let mut order = Vec::new();
    for o in &openings {
        let t = trees.entry(o.tree).or_default();
        if t.is_empty() {
            order.push(o.tree);
        }
        t.push(o);
    }
    let mut want: Vec<(usize, usize)> = super::wire::wsize_trees(&body.shape)?
        .into_iter()
        .map(|(_, depth, queries, n)| (depth, queries * n))
        .filter(|&(_, queries)| queries != 0)
        .collect();
    let mut got: Vec<(usize, usize)> = order.iter().map(|t| (trees[t][0].depth, trees[t].len())).collect();
    let (mut front, mut content) = (0, 0);
    let mut per_tree = Vec::new();
    for t in &order {
        let (sent, distinct, leaves) = frontier(&trees[t]);
        front += sent;
        content += distinct;
        per_tree.push(format!(
            "{}:{}:{}:{}",
            trees[t][0].depth,
            trees[t].len(),
            leaves,
            sent
        ));
    }
    want.sort_unstable();
    got.sort_unstable();
    if want != got {
        return Err(format!("WSZ the recorded openings are {got:?}, the shape's {want:?}"));
    }
    println!(
        "WSZ body={} {} | boundC0={} | merkle_now={} merkle_C={} merkle_C_content={} | trees {} | {}",
        body.bytes.len(),
        parts_line(&parts),
        bound.total(),
        parts.path_bitmaps + parts.merkle,
        32 * front,
        32 * content,
        per_tree.join(" "),
        shape_line(&LastShape::of(a)),
    );
    Ok(())
}

/// The most siblings a frontier of `queries` leaf draws in a tree of `depth` levels can need: with
/// `u` distinct leaves, `sum_h (2 K_{h-1} - K_h)` over the known nodes `K_h <= min(u, 2^h)`.
fn frontier_max(depth: usize, queries: usize) -> usize {
    (1..=queries)
        .map(|u| {
            let inner: usize = (1..depth)
                .map(|h| u.min(1usize.checked_shl(h as u32).unwrap_or(usize::MAX)))
                .sum();
            (2 + inner).saturating_sub(u)
        })
        .max()
        .unwrap_or(0)
}

/// `B` on one tier's last shape (rows from the stated chunks, so at least the program's).
fn coalesce(s: &LastShape) -> LastShape {
    let mut out = s.clone();
    let rows: u32 = s.b3l[0].iter().sum();
    let full = 1u32 << 18;
    out.b3l[0] = vec![full; (rows / full) as usize];
    if rows % full != 0 {
        out.b3l[0].push((rows % full).next_power_of_two());
    }
    for family in &mut out.b3l[1..3] {
        let rows: u32 = family.iter().sum();
        if rows != 0 {
            *family = vec![rows.next_power_of_two()];
        }
    }
    out
}

/// `H`: `B` on the heads and selects alone, the round tables as they are.
fn coalesce_small(s: &LastShape) -> LastShape {
    let mut out = coalesce(s);
    out.b3l[0] = s.b3l[0].clone();
    out
}

/// `T`: each lean family's chunks under 2^16 in one padded chunk.
fn lean_tail(s: &LastShape) -> LastShape {
    let mut out = s.clone();
    for family in &mut out.b3l[..5] {
        let low: u32 = family.iter().filter(|&&n| n < 1 << 16).sum();
        family.retain(|&n| n >= 1 << 16);
        if low != 0 {
            family.push(low.next_power_of_two());
        }
    }
    out
}

fn recut(e: &TierEntry, s: &LastShape, last: LastLevel) -> Result<WlfmArtifacts, String> {
    let levers = levers_bound(last, ChainKind::TierClosing, usize::from(e.levels), true);
    let u = |l: &[u32]| l.iter().map(|&n| n as usize).collect::<Vec<usize>>();
    closing_artifacts_from_shape(
        s.lfm_chunks.iter().map(|c| u(c)).collect(),
        B3lShape {
            rounds: u(&s.b3l[0]),
            heads: u(&s.b3l[1]),
            muxes: u(&s.b3l[2]),
            caps: u(&s.b3l[3]),
            cap_reads: u(&s.b3l[4]),
        },
        last.rate,
        levers,
        s.rounds,
        e.last_roots.clone(),
    )
}

/// One last-level shape's size bound by part, cells and polynomials.
fn priced(e: &TierEntry, shape: &LastShape, last: LastLevel) -> Result<String, String> {
                let a = recut(e, shape, last)?;
                let airs = a.airs();
                let full = a.shapes(&airs);
                let stacked = a.stacked_shapes(&airs)?;
                let cells = |v: &[(usize, usize)]| v.iter().map(|&(w, h)| w << h).sum::<usize>();
                let layout = stark::multilinear_table::global_layout(&stacked, a.config.format.stack)
                    .map_err(|e| format!("{e:?}"))?;
                let t = TightShape::of(&a)?;
                let p = super::wire::tight_bytes_max(&t, 2, None)?;
                let trees = super::wire::wsize_trees(&t)?;
                let front: usize = trees.iter().map(|&(_, d, q, n)| n * frontier_max(d, q)).sum();
                let (gkr, bins, argues) = super::wire::wsize_argue(&t);
                let now = p.path_bitmaps + p.merkle;
                Ok(format!(
                    "bound={} boundC={} merkle={now} merkleC={} tables={} groups={} polys={} \
                     n_stack={} fixed_vars={} fixed_polys={} main_cells={} fixed_cells={} \
                     gkr_trees={gkr} bins={bins} argues={argues} fits_wrap_full={} {}",
                    p.total(),
                    p.total() - now + 32 * front,
                    32 * front,
                    full.len(),
                    a.sizes.len(),
                    layout.num_polys(),
                    layout.n_stack(),
                    a.stacks[0].layout.n_stack(),
                    a.stacks[0].layout.num_polys(),
                    cells(&stacked),
                    cells(&full) - cells(&stacked),
                    fits_wrap(&a, last.rate, 2)?,
                    parts_line(&p),
                ))
            }

/// Prints, for every distinct last shape of the tier file `bytes` under compression `code`, the
/// size bound by part, the committed cells and the polynomials, as released and under each change.
/// The released shape's artifacts are the verifier's own ([`tier_last_artifacts`]).
pub fn census(name: &str, bytes: &[u8], code: &str) -> Result<(), String> {
    let compression: ProofCompression = code.parse()?;
    let last = compression.last();
    let file = TierFile::from_bytes(bytes)?;
    let mut seen: Vec<(LastShape, usize, BTreeMap<u8, usize>, &TierEntry)> = Vec::new();
    for e in &file.entries {
        let at = seen.iter().position(|s| s.0 == e.last).unwrap_or_else(|| {
            seen.push((e.last.clone(), 0, BTreeMap::new(), e));
            seen.len() - 1
        });
        seen[at].1 += 1;
        *seen[at].2.entry(e.levels).or_default() += 1;
    }
    println!("WSC file {name} entries {} shapes {}", file.entries.len(), seen.len());
    for (i, (s, n, levels, e)) in seen.iter().enumerate() {
        tier_last_artifacts(e, last)?;
        let b = coalesce(s);
        for (tag, shape) in [
            ("base", s.clone()),
            ("B", b.clone()),
            ("T", lean_tail(s)),
            ("BT", lean_tail(&b)),
            ("H", coalesce_small(s)),
        ] {
            // The same last level at blowup 16, for a chain that takes the one-card last format.
            if compression == ProofCompression::Three {
                println!(
                    "WSC {name}@c4 shape {i} n={n} levels={levels:?} {tag} {} | {}",
                    priced(e, &shape, ProofCompression::Four.last())
                        .unwrap_or_else(|e| format!("REFUSED {e}")),
                    shape_line(&shape)
                );
            }
            println!(
                "WSC {name} shape {i} n={n} levels={levels:?} {tag} {} | {}",
                priced(e, &shape, last).unwrap_or_else(|e| format!("REFUSED {e}")),
                shape_line(&shape)
            );
        }
    }
    Ok(())
}

/// The wrap of list entry `e` rebuilt from its stated shape at `rate` (its identity is then not
/// the list's: a census input, never a proof's).
pub(crate) fn wrap_at(e: &TierEntry, rate: super::wlfm::WlfmRate) -> Result<WlfmArtifacts, String> {
    let levers = levers_bound(ProofCompression::Four.last(), ChainKind::TierClosing, 2, false);
    let u = |l: &[u32]| l.iter().map(|&n| n as usize).collect::<Vec<usize>>();
    let s = &e.last;
    closing_artifacts_from_shape(
        s.lfm_chunks.iter().map(|c| u(c)).collect(),
        B3lShape {
            rounds: u(&s.b3l[0]),
            heads: u(&s.b3l[1]),
            muxes: u(&s.b3l[2]),
            caps: u(&s.b3l[3]),
            cap_reads: u(&s.b3l[4]),
        },
        rate,
        levers,
        s.rounds,
        e.last_roots.clone(),
    )
}

/// Prints the last level of shape `s` under compression 3 and at blowup 16 (stacks of 2^26, the
/// format's, and of 2^27), as it is, under `B` and under `T`.
pub(crate) fn price_join(s: &LastShape, id: usize, wraps: usize) {
    use super::wlfm::{WLFM_B16_STACK, WSIZE_B16_STACK};
    use std::sync::atomic::Ordering::Relaxed;
    for (c, stack) in [
        (ProofCompression::Three, WLFM_B16_STACK),
        (ProofCompression::Four, WLFM_B16_STACK),
        (ProofCompression::Four, 27),
    ] {
        WSIZE_B16_STACK.store(stack, Relaxed);
        for (tag, shape) in [("base", s.clone()), ("B", coalesce(s)), ("T", lean_tail(s))] {
            let e = TierEntry {
                l1: s.clone(),
                levels: 3,
                upper_ids: Vec::new(),
                last: shape.clone(),
                last_roots: vec![[0u8; 32]],
            };
            println!(
                "WSJ {id} wraps 1/{wraps} last c{} stack {} {tag} {} | {}",
                c.code(),
                if c == ProofCompression::Three { 27 } else { stack },
                priced(&e, &shape, c.last()).unwrap_or_else(|e| format!("REFUSED {e}")),
                shape_line(&shape)
            );
        }
    }
    WSIZE_B16_STACK.store(WLFM_B16_STACK, Relaxed);
}

/// The chain schedule the format gives the wrap of list entry `e` at `rate`: at blowup 2 the
/// wrap's own; above it, where the format has no in-guest chain, a host-verified level's of the
/// same shape (the round form at the level's shrink), for a model of the join over it.
pub(crate) fn schedule_at(e: &TierEntry, rate: super::wlfm::WlfmRate) -> Result<String, String> {
    use super::wlfm::{WlfmPrep, WlfmRate};
    let mut a = wrap_at(e, WlfmRate::Two)?;
    let airs = a.airs();
    let stacked = a.stacked_shapes(&airs)?;
    if rate != WlfmRate::Two {
        let levers = super::wlfm::WlfmLevers {
            prep: WlfmPrep::ClosingHost,
            ..a.levers()
        };
        a.config = super::wlfm::wlfm_config_levers(rate, &levers, a.rounds, &a.shapes(&airs))?;
    }
    let c = &a.config;
    let chain = |what: &str, vars: usize, polys: usize| {
        format!(
            "{what} vars={vars} polys={polys} folds={:?} queries={:?} domains={:?} caps={:?}",
            c.schedule(vars),
            c.round_queries(vars),
            c.round_domain_logs(vars),
            c.tree_caps(vars)
        )
        .replace(", ", ",")
    };
    let mut out = format!("rate={}", rate.factor());
    for l in stark::multilinear_table::global_layouts(&stacked, &a.sizes, c.format.stack)
        .map_err(|e| format!("{e:?}"))?
    {
        out += &format!(" ; {}", chain("main", l.n_stack(), l.num_polys()));
    }
    let l = &a.stacks[0].layout;
    Ok(out + &format!(" ; {}", chain("fixed", l.n_stack(), l.num_polys())))
}
