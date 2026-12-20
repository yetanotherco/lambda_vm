//! Design B's K / C replay, stage 1: the shared, fallible classifier of a group
//! ([`WhirBlockPlan::kc_classify`]). It gathers the admission facts ([`kc_shape::kc_admit`]) and,
//! for an admitted K or C group, its canonical structural key ([`KcShape`]) with every
//! value-dependent emission decision lifted into it, and the values the body's literal lanes take
//! (the commit label, the fork's native index, every affine literal source of the group's shapes).
//!
//! The key holds, in order: the class; the builder settings a body reads back (wrap hash, literal
//! form, pool, lean tables, cap check, gate); which shape source the body takes (the release shape
//! table or the AIRs); each table's kind, shape and route; the stack layout; the tree, answer and
//! digest counts and the ladder cap; the local classes (members, argue plan, every class bus's
//! decisions by digest); every own bus's decisions by digest ([`kc_shape::put_shape`]'s bytes,
//! BLAKE3); the fork's entry transcript
//! structure ([`super::super::whir_transcript::WhirTranscript::kc_shape`]); the release
//! prologue's digest; each table's constraint DAG digest; and the body's inputs from the format
//! and the frame ([`super::KcConfigIn`]).
//! Values never enter it: they are literal lanes.

// Stage 1: the walk reads the admission ([`WhirBlockPlan::kc_facts`]); the key is the harness's
// until the replay (stage 4) reads it.
#![cfg_attr(not(test), allow(dead_code))]

use super::super::kc_shape::{self, AffId, KcFacts, KcShape, KeyR, KeyW, RouteTag};
use super::super::whir_bus::{KeyAffine, KeyShape};
use super::*;

/// An admitted K or C group: its key and the values its literal lanes are built from.
pub(crate) struct KcCall {
    pub(crate) class: char,
    pub(crate) shape: KcShape,
    /// The commit label the group's commit-time prefix absorbs ([`WhirBlockPlan::commit_label`]).
    pub(crate) label: u64,
    /// The fork's native index (the group's plan index `g`, never its walk position).
    pub(crate) fork: u64,
    /// Every affine literal source of the group's shapes, read from the shapes the body takes
    /// (a CPU table's timestamp base, `cpu_start` included, is the AIR's own constant here).
    pub(crate) lanes: Vec<(AffId, [u64; 4])>,
}

/// The classifier's answer.
pub(crate) enum KcVerdict {
    Eligible(Box<KcCall>),
    /// Not a replay candidate: the group takes today's checked emission. The fact that excludes it.
    NotEligible(&'static str),
}

fn route_tag(r: &Route) -> RouteTag {
    match r {
        Route::None => RouteTag::None,
        Route::Bitwise => RouteTag::Bitwise,
        Route::ConstMle(_) => RouteTag::ConstMle,
        Route::Page(_) => RouteTag::Page,
        Route::Prepared { .. } => RouteTag::Prepared,
        Route::Timestamp => RouteTag::Timestamp,
        Route::LocalBytes => RouteTag::LocalBytes,
        Route::JumpdestStep => RouteTag::JumpdestStep,
    }
}

fn put_argue_plan(w: &mut KeyW, p: &stark::multilinear_table::ArguePlan) {
    w.usize(p.shapes.len());
    for s in &p.shapes {
        w.usize(s.num_vars);
        w.usize(s.input_vars);
        w.usize(s.degree);
        w.bool(s.shifted);
        w.usize(s.interactions);
    }
    w.usize(p.chunks.len());
    for c in &p.chunks {
        w.usize(c.slot_vars);
        w.usize(c.count);
    }
    w.usize(p.bins.len());
    for bin in &p.bins {
        w.usize(bin.len());
        for &u in bin {
            w.usize(u);
        }
    }
    w.usize(p.num_vars);
    w.usize(p.degree);
}

fn put_list(w: &mut KeyW, xs: &[usize]) {
    w.usize(xs.len());
    for &x in xs {
        w.usize(x);
    }
}

/// A chain shape, every field (an exhaustive pattern: a new field fails to compile here until it
/// is keyed).
fn put_chain_shape(w: &mut KeyW, s: &ChainShape) {
    use multilinear::whir_chain::{NonceLayout, Round0Trees, RoundForm};
    use multilinear::whir_commit::LeafOrder;
    let ChainShape {
        query,
        schedule,
        domain_log,
        num_vars,
        num_queries,
        form,
        round_queries,
        grind,
        caps,
        nonces,
        group,
        trees,
        leaves,
        round0,
        digest_words,
        final_at,
    } = s;
    w.tag(match query {
        LeafQuery::V1 => 0,
        LeafQuery::Lean => 1,
    });
    put_list(w, schedule);
    put_list(w, domain_log);
    w.usize(*num_vars);
    w.usize(*num_queries);
    match form {
        RoundForm::Unset => w.tag(0),
        RoundForm::Whir(r) => {
            w.tag(1);
            w.usize(r.shrink());
            w.u64(u64::from(r.security_bits()));
            w.usize(r.union_rounds());
            w.bool(r.caps_by_queries());
            w.opt_usize(r.max_vars());
        }
    }
    put_list(w, round_queries);
    w.usize(grind.0);
    w.usize(grind.1);
    w.usize(grind.2);
    put_list(w, caps);
    w.tag(match nonces {
        NonceLayout::Three => 0,
        NonceLayout::Spent => 1,
    });
    w.tag(match group {
        multilinear::whir_chain::GroupFold::PerPoly => 0,
        multilinear::whir_chain::GroupFold::Indexed => 1,
    });
    w.usize(*trees);
    w.tag(match leaves {
        LeafOrder::Natural => 0,
        LeafOrder::Coset => 1,
    });
    w.tag(match round0 {
        Round0Trees::Each => 0,
        Round0Trees::One => 1,
    });
    w.usize(*digest_words);
    match final_at {
        None => w.bool(false),
        Some((at, left)) => {
            w.bool(true);
            w.usize(*at);
            w.usize(*left);
        }
    }
}

/// [`super::KcConfigIn`], every field (an exhaustive pattern, as [`put_chain_shape`]).
pub(crate) fn put_config_in(w: &mut KeyW, c: &super::KcConfigIn) {
    use multilinear::whir_chain::{GkrLadder, GkrPack};
    let super::KcConfigIn {
        planning,
        log_blowup,
        fold_word,
        chain,
        domain,
        trees,
        logup_label,
        digests,
    } = c;
    let BatchedPlanning {
        bin_log_cells,
        pack,
        ladder,
    } = planning;
    w.u64(u64::from(*bin_log_cells));
    match pack {
        GkrPack::Off => w.tag(0),
        GkrPack::Chunks { tree_log_cells } => {
            w.tag(1);
            w.u64(u64::from(*tree_log_cells));
        }
    }
    w.tag(match ladder {
        GkrLadder::Single => 0,
        GkrLadder::Double => 1,
        GkrLadder::DoubleC2 => 2,
    });
    w.usize(*log_blowup);
    w.u64(*fold_word);
    put_chain_shape(w, chain);
    w.usize(domain.log_size());
    w.u64(domain.generator().canonical());
    w.usize(trees.len());
    for r in trees {
        w.usize(r.start);
        w.usize(r.end);
    }
    w.bytes(logup_label.as_slice());
    w.usize(digests.len());
    for d in digests {
        w.bytes(d.as_slice());
    }
}

fn get_list(r: &mut KeyR<'_>) -> Option<Vec<usize>> {
    let n = r.usize()?;
    (0..n).map(|_| r.usize()).collect()
}

/// [`put_chain_shape`]'s inverse.
fn get_chain_shape(r: &mut KeyR<'_>) -> Option<ChainShape> {
    use multilinear::whir_chain::{GroupFold, NonceLayout, Round0Trees, RoundForm, WhirRounds};
    use multilinear::whir_commit::LeafOrder;
    let query = match r.tag()? {
        0 => LeafQuery::V1,
        1 => LeafQuery::Lean,
        _ => return None,
    };
    let schedule = get_list(r)?;
    let domain_log = get_list(r)?;
    let num_vars = r.usize()?;
    let num_queries = r.usize()?;
    let form = match r.tag()? {
        0 => RoundForm::Unset,
        1 => {
            let shrink = r.usize()?;
            let security_bits = u8::try_from(r.u64()?).ok()?;
            let union_rounds = r.usize()?;
            let mut rounds = WhirRounds::new(shrink, security_bits, union_rounds)?;
            if r.bool()? {
                rounds = rounds.with_caps_by_queries();
            }
            if let Some(vars) = r.opt_usize()? {
                rounds = rounds.with_max_vars(vars)?;
            }
            RoundForm::Whir(rounds)
        }
        _ => return None,
    };
    let round_queries = get_list(r)?;
    let grind = (r.usize()?, r.usize()?, r.usize()?);
    let caps = get_list(r)?;
    let nonces = match r.tag()? {
        0 => NonceLayout::Three,
        1 => NonceLayout::Spent,
        _ => return None,
    };
    let group = match r.tag()? {
        0 => GroupFold::PerPoly,
        1 => GroupFold::Indexed,
        _ => return None,
    };
    let trees = r.usize()?;
    let leaves = match r.tag()? {
        0 => LeafOrder::Natural,
        1 => LeafOrder::Coset,
        _ => return None,
    };
    let round0 = match r.tag()? {
        0 => Round0Trees::Each,
        1 => Round0Trees::One,
        _ => return None,
    };
    let digest_words = r.usize()?;
    let final_at = if r.bool()? {
        Some((r.usize()?, r.usize()?))
    } else {
        None
    };
    Some(ChainShape {
        query,
        schedule,
        domain_log,
        num_vars,
        num_queries,
        form,
        round_queries,
        grind,
        caps,
        nonces,
        group,
        trees,
        leaves,
        round0,
        digest_words,
        final_at,
    })
}

/// A table's constraint DAG as the body reads it ([`kc_body::argue::TableIn`]: its variables and
/// columns, every step with each pooled constant's value, the batched roots, the public selectors'
/// exempt tails and the factor list), in the key's grammar.
fn put_table_in<T: kc_body::argue::TableIn<FEE>>(w: &mut KeyW, t: &T) {
    use kc_body::air::Step;
    w.usize(t.num_vars());
    w.usize(t.num_columns());
    let steps = t.steps();
    w.usize(steps.len());
    for step in steps {
        match step {
            Step::Fixed(c) => {
                w.tag(0);
                let v = match c {
                    kc_body::ConstUse::Release(addr, v) => {
                        w.tag(0);
                        w.u64(addr);
                        v
                    }
                    kc_body::ConstUse::Fresh(v) => {
                        w.tag(1);
                        v
                    }
                    kc_body::ConstUse::Pool(v) => {
                        w.tag(2);
                        v
                    }
                };
                for lane in super::super::word::ext_word(&v) {
                    w.u64(lane.canonical());
                }
            }
            Step::Var(s) => {
                w.tag(1);
                w.u64(u64::from(s));
            }
            Step::Add(a, c) | Step::Sub(a, c) | Step::Mul(a, c) => {
                w.tag(match step {
                    Step::Add(..) => 2,
                    Step::Sub(..) => 3,
                    _ => 4,
                });
                w.u64(u64::from(a));
                w.u64(u64::from(c));
            }
            Step::Neg(a) => {
                w.tag(5);
                w.u64(u64::from(a));
            }
        }
    }
    let roots = t.roots();
    w.usize(roots.len());
    for (step, selector) in roots {
        w.u64(u64::from(step));
        w.opt_usize(selector);
    }
    let selectors = t.selectors();
    w.usize(selectors.len());
    for tail in selectors {
        w.usize(tail);
    }
    let kinds = t.kinds();
    w.usize(kinds.len());
    for kind in kinds {
        match kind {
            None => w.bool(false),
            Some(source) => {
                w.bool(true);
                w.usize(source.column);
                w.usize(source.offset);
            }
        }
    }
}

/// A table's constraint DAG digest: BLAKE3 of [`put_table_in`]'s bytes (the key holds the digest,
/// not the DAG: a K group's DAG runs to thousands of steps).
pub(crate) fn table_in_digest<T: kc_body::argue::TableIn<FEE>>(t: &T) -> [u8; 32] {
    let mut w = KeyW::new();
    put_table_in(&mut w, t);
    w.finish().digest()
}

/// ★ A key's format and frame inputs ([`KcShape::config_section`]), decoded: [`put_config_in`]'s
/// inverse (`None` for a malformed section, trailing bytes included).
pub(crate) fn decode_config_in(section: &[u8]) -> Option<super::KcConfigIn> {
    use multilinear::whir_chain::{GkrLadder, GkrPack};
    let mut r = KeyR::new(section);
    if r.tag()? != 11 {
        return None;
    }
    let bin_log_cells = u8::try_from(r.u64()?).ok()?;
    let pack = match r.tag()? {
        0 => GkrPack::Off,
        1 => GkrPack::Chunks {
            tree_log_cells: u8::try_from(r.u64()?).ok()?,
        },
        _ => return None,
    };
    let ladder = match r.tag()? {
        0 => GkrLadder::Single,
        1 => GkrLadder::Double,
        2 => GkrLadder::DoubleC2,
        _ => return None,
    };
    let log_blowup = r.usize()?;
    let fold_word = r.u64()?;
    let chain = get_chain_shape(&mut r)?;
    let domain = Domain::<GoldilocksField>::new(r.usize()?).ok()?;
    if domain.generator().canonical() != r.u64()? {
        return None;
    }
    let n = r.usize()?;
    let trees = (0..n)
        .map(|_| Some(r.usize()?..r.usize()?))
        .collect::<Option<Vec<_>>>()?;
    let logup_label: [u8; 32] = r.bytes()?.try_into().ok()?;
    let n = r.usize()?;
    let digests = (0..n)
        .map(|_| r.bytes()?.try_into().ok())
        .collect::<Option<Vec<_>>>()?;
    r.done().then_some(super::KcConfigIn {
        planning: BatchedPlanning {
            bin_log_cells,
            pack,
            ladder,
        },
        log_blowup,
        fold_word,
        chain,
        domain,
        trees,
        logup_label,
        digests,
    })
}

/// One row list in the key's grammar: its count, then each row a presence byte and the row.
fn put_row_list(w: &mut KeyW, rs: &[Option<u64>]) {
    w.usize(rs.len());
    for r in rs {
        match *r {
            None => w.bool(false),
            Some(addr) => {
                w.bool(true);
                w.u64(addr);
            }
        }
    }
}

/// ★ Item 3: the decoded arm's map from a table's fixed-rows digest ([`fixed_rows_digest`]) to the
/// rows it names, filled wherever a digest is taken (a process).
static KC_FIXED_ROWS: std::sync::LazyLock<
    std::sync::Mutex<std::collections::HashMap<[u8; 32], std::sync::Arc<Vec<Option<u64>>>>>,
> = std::sync::LazyLock::new(Default::default);

/// ★ Item 3: the decoded arm's map from a table's bus-decisions digest ([`bus_bytes_digest`]) to
/// the decision bytes it names (tag 8's form of one bus), filled wherever a digest is taken.
static KC_BUS_BYTES: std::sync::LazyLock<
    std::sync::Mutex<std::collections::HashMap<[u8; 32], std::sync::Arc<Vec<u8>>>>,
> = std::sync::LazyLock::new(Default::default);

/// A table's own bus decisions (its interaction count, then each [`kc_shape::put_shape`] on the
/// closed prologue `pool`) as the key names them: BLAKE3 of those bytes. The digest and the bytes
/// go into [`KC_BUS_BYTES`].
fn bus_bytes_digest(
    bus: &[stark::multilinear_logup::InteractionShape<crate::tables::types::GoldilocksExtension>],
    pool: &dyn Fn(&[u64; 4]) -> Option<u64>,
) -> [u8; 32] {
    let mut w = KeyW::new();
    w.usize(bus.len());
    for s in bus {
        kc_shape::put_shape(&mut w, s, pool);
    }
    let bytes = w.finish();
    let digest = bytes.digest();
    KC_BUS_BYTES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .entry(digest)
        .or_insert_with(|| {
            std::sync::Arc::new(bytes.as_bytes()[kc_shape::KC_SHAPE_DOMAIN.len()..].to_vec())
        });
    digest
}

/// ★ Item 3: per release entry, kept a process. A table whose shape is its release entry's
/// (`(kind, width, height)` in the release shape table, [`super::lean_plan::ShapeTable::holds`])
/// has the entry's DAG, so its tag-12 digest ([`table_in_digest`]) is the entry's (`irs`, by table
/// and entry) and its fixed rows on a closed pool are the entry's on that pool (`fixed`, their
/// digest by table, entry and pool identity, [`LfmBuilder::closed_pool_digest`]).
///
/// `classes`: per closed-pool identity, per split source ([`ClassSrc`]: its buses its release
/// entries'), the classes' bus decision digests and literal lanes ([`KcClassBuses`]). `lanes`: per
/// release entry whose bus a table takes (`holds_bus`), that bus's literal lanes
/// ([`kc_shape::affine_lanes`], set 0, kept at table 0; a function of the bus alone).
#[derive(Default)]
struct KcEntryCache {
    irs: std::collections::HashMap<(usize, String, usize, usize), [u8; 32]>,
    buses: std::collections::HashMap<([u8; 32], usize, String, usize, usize), [u8; 32]>,
    fixed: std::collections::HashMap<([u8; 32], usize, String, usize, usize), [u8; 32]>,
    classes: std::collections::HashMap<
        [u8; 32],
        std::collections::HashMap<ClassSrc, std::sync::Arc<KcClassBuses>>,
    >,
    lanes: std::collections::HashMap<
        (usize, String, usize, usize),
        std::sync::Arc<Vec<(AffId, [u64; 4])>>,
    >,
}

/// A group's local classes' buses as its key takes them (tag 7): each class bus's decisions
/// digest ([`bus_bytes_digest`]; the global class's buses, then the local class's) and their
/// literal lanes ([`kc_shape::affine_lanes`], sets 1 and 2, in that order).
struct KcClassBuses {
    digests: Vec<[u8; 32]>,
    lanes: Vec<(AffId, [u64; 4])>,
}

impl KcClassBuses {
    /// `c`'s class buses' digests on the closed prologue `pool` and their lanes, computed.
    fn of(c: &GroupClasses, pool: &dyn Fn(&[u64; 4]) -> Option<u64>) -> Self {
        let mut digests = Vec::new();
        let mut lanes = Vec::new();
        for (set, cs) in [(1u8, &c.global), (2u8, &c.local)] {
            for (k, bus) in cs.buses.iter().enumerate() {
                digests.push(bus_bytes_digest(bus, pool));
                kc_shape::affine_lanes(set, k as u32, bus, &mut lanes);
            }
        }
        Self { digests, lanes }
    }
}

static KC_ENTRY_CACHE: std::sync::LazyLock<std::sync::Mutex<KcEntryCache>> =
    std::sync::LazyLock::new(Default::default);

/// A table's fixed rows (its DAG constants' rows, [`super::KcRows::fixed`]) as the key names them:
/// BLAKE3 of their list ([`put_row_list`] under tag 14). The digest and its rows go into
/// [`KC_FIXED_ROWS`].
pub(crate) fn fixed_rows_digest(rows: &[Option<u64>]) -> [u8; 32] {
    let mut w = KeyW::new();
    w.tag(14);
    put_row_list(&mut w, rows);
    let digest = w.finish().digest();
    KC_FIXED_ROWS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .entry(digest)
        .or_insert_with(|| std::sync::Arc::new(rows.to_vec()));
    digest
}

/// A group's pooled-request rows ([`super::KcRows`]) in the key's grammar (tag 13): each table's
/// fixed rows by digest ([`fixed_rows_digest`]), then the bus ids', the chain's and the codes'
/// rows, each list its count, then each row a presence byte and the row.
pub(crate) fn put_rows(w: &mut KeyW, rows: &super::KcRows) {
    let fixed: Vec<[u8; 32]> = rows.fixed.iter().map(|r| fixed_rows_digest(r)).collect();
    put_rows_keyed(w, &fixed, rows);
}

/// [`put_rows`] with the tables' fixed-rows digests given (`fixed`; `rows.fixed` unread).
pub(crate) fn put_rows_keyed(w: &mut KeyW, fixed: &[[u8; 32]], rows: &super::KcRows) {
    let list = put_row_list;
    w.usize(fixed.len());
    for digest in fixed {
        w.bytes(digest);
    }
    for lists in [&rows.own, &rows.global, &rows.local] {
        w.usize(lists.len());
        lists.iter().for_each(|rs| list(w, rs));
    }
    list(w, &rows.chain);
    w.usize(rows.codes.len());
    for (word, r) in &rows.codes {
        word.iter().for_each(|&lane| w.u64(lane));
        match *r {
            None => w.bool(false),
            Some(addr) => {
                w.bool(true);
                w.u64(addr);
            }
        }
    }
}

/// ★ A key's pooled-request rows ([`KcShape::rows_section`]), decoded: [`put_rows`]'s inverse
/// (`None` for a malformed section, trailing bytes included).
pub(crate) fn decode_rows(section: &[u8]) -> Option<super::KcRows> {
    let mut r = KeyR::new(section);
    if r.tag()? != 13 {
        return None;
    }
    fn list(r: &mut KeyR<'_>) -> Option<Vec<Option<u64>>> {
        let n = r.usize()?;
        (0..n)
            .map(|_| Some(if r.bool()? { Some(r.u64()?) } else { None }))
            .collect()
    }
    // Each table's fixed rows from their digest (a digest no classifier took is refused).
    let n = r.usize()?;
    let fixed = (0..n)
        .map(|_| {
            let digest: [u8; 32] = r.bytes()?.try_into().ok()?;
            let rows = super::super::kc_bundle::fixed_rows(&digest, &|d| {
                KC_FIXED_ROWS
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .get(d)
                    .cloned()
            })?;
            Some(rows.to_vec())
        })
        .collect::<Option<Vec<_>>>()?;
    let mut lists = || -> Option<Vec<Vec<Option<u64>>>> {
        let n = r.usize()?;
        (0..n).map(|_| list(&mut r)).collect()
    };
    let (own, global, local) = (lists()?, lists()?, lists()?);
    let chain = list(&mut r)?;
    let n = r.usize()?;
    let codes = (0..n)
        .map(|_| {
            let mut word = [0u64; 4];
            for lane in &mut word {
                *lane = r.u64()?;
            }
            Some((word, if r.bool()? { Some(r.u64()?) } else { None }))
        })
        .collect::<Option<Vec<_>>>()?;
    r.done().then_some(super::KcRows {
        fixed,
        own,
        global,
        local,
        chain,
        codes,
    })
}

/// ★ A K / C group's head (key tags 1-6), decoded: its class, builder settings (wrap hash,
/// literal form, pool, lean tables, cap check, gate), shape source, each table's kind, shape
/// `(width, variables)` and route, its stacked layout (rebuilt from its columns' heights and
/// checked against every placement) and its counts (round-0 trees, answer slots, digest words,
/// ladder capacity).
#[derive(Clone, Debug)]
pub(crate) struct KcHead {
    pub(crate) class: u8,
    pub(crate) settings: [u8; 6],
    pub(crate) from_table: bool,
    pub(crate) tables: Vec<(String, (usize, usize), u8)>,
    pub(crate) layout: multilinear::stacking::StackedLayout,
    pub(crate) trees: usize,
    pub(crate) answer_slots: usize,
    pub(crate) digest_words: usize,
    pub(crate) ladder_cap: Option<usize>,
}

/// ★ A key's head ([`KcHead`]), decoded from its first bytes; `None` for a malformed head (a
/// layout its heights do not rebuild included).
pub(crate) fn decode_head(key: &[u8]) -> Option<KcHead> {
    decode_head_at(key).map(|(head, _)| head)
}

/// [`decode_head`] and where its tag 7 starts.
fn decode_head_at(key: &[u8]) -> Option<(KcHead, usize)> {
    use multilinear::stacking::{Placement, StackedLayout};
    let mut r = KeyR::new(key);
    if r.raw(super::super::kc_shape::KC_SHAPE_DOMAIN.len())?
        != super::super::kc_shape::KC_SHAPE_DOMAIN
    {
        return None;
    }
    let tag = |r: &mut KeyR<'_>, t: u8| (r.tag()? == t).then_some(());
    tag(&mut r, 1)?;
    let class = r.tag()?;
    tag(&mut r, 2)?;
    let wrap = r.tag()?;
    let (uniform, closed, lean) = (r.bool()?, r.bool()?, r.bool()?);
    let mux = r.tag()?;
    let gated = r.bool()?;
    if wrap != 0 || mux > 3 {
        return None;
    }
    let settings = [
        wrap,
        u8::from(uniform),
        u8::from(closed),
        u8::from(lean),
        mux,
        u8::from(gated),
    ];
    tag(&mut r, 3)?;
    let from_table = r.bool()?;
    tag(&mut r, 4)?;
    let n = r.usize()?;
    let mut tables = Vec::new();
    for _ in 0..n {
        let kind = String::from_utf8(r.bytes()?.to_vec()).ok()?;
        let shape = (r.usize()?, r.usize()?);
        tables.push((kind, shape, r.tag()?));
    }
    tag(&mut r, 5)?;
    let n_stack = r.usize()?;
    let num_polys = r.usize()?;
    let n = r.usize()?;
    let mut placements = Vec::new();
    for _ in 0..n {
        placements.push(Placement {
            poly: r.usize()?,
            offset: r.usize()?,
            num_vars: r.usize()?,
            n_stack: r.usize()?,
        });
    }
    let heights: Vec<usize> = placements.iter().map(|p| p.num_vars).collect();
    let layout = StackedLayout::build(&heights, n_stack).ok()?;
    if layout.placements() != placements || layout.num_polys() != num_polys {
        return None;
    }
    tag(&mut r, 6)?;
    let trees = r.usize()?;
    let answer_slots = r.usize()?;
    let digest_words = r.usize()?;
    let ladder_cap = r.opt_usize()?;
    // Tag 7 (the local classes) follows.
    let at = r.at();
    tag(&mut r, 7)?;
    let head = KcHead {
        class,
        settings,
        from_table,
        tables,
        layout,
        trees,
        answer_slots,
        digest_words,
        ladder_cap,
    };
    Some((head, at))
}

fn get_affine(r: &mut KeyR<'_>) -> Option<KeyAffine> {
    let n = r.usize()?;
    let mut terms = Vec::new();
    for _ in 0..n {
        terms.push((r.usize()?, r.bool()?));
    }
    let tail = r.tag()?;
    (tail <= 2).then_some(KeyAffine { terms, tail })
}

/// One bus by its decisions' digest ([`bus_bytes_digest`]): the bytes [`KC_BUS_BYTES`] holds for
/// it, decoded; a digest no classifier took is refused.
fn get_bus_by_digest(r: &mut KeyR<'_>) -> Option<Vec<KeyShape>> {
    let digest: [u8; 32] = r.bytes()?.try_into().ok()?;
    let bytes = super::super::kc_bundle::bus_bytes(&digest, &|d| {
        KC_BUS_BYTES
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(d)
            .cloned()
    })?;
    decode_bus_bytes(&bytes)
}

/// One bus's decision bytes (tag 8's form: [`bus_bytes_digest`]'s bytes after the domain),
/// decoded; `None` when malformed or overlong (the K / C bundle's check of a bus entry).
pub(crate) fn decode_bus_bytes(bytes: &[u8]) -> Option<Vec<KeyShape>> {
    let mut br = KeyR::new(bytes);
    let bus = get_bus_list_of(&mut br, 1)?.pop()?;
    br.done().then_some(bus)
}

/// A table's fixed rows as the K / C bundle stores them: [`fixed_rows_digest`]'s bytes after the
/// domain (tag 14, then [`put_row_list`]).
pub(crate) fn fixed_rows_bytes(rows: &[Option<u64>]) -> Vec<u8> {
    let mut w = KeyW::new();
    w.tag(14);
    put_row_list(&mut w, rows);
    w.finish().as_bytes()[kc_shape::KC_SHAPE_DOMAIN.len()..].to_vec()
}

/// [`fixed_rows_bytes`]'s inverse (`None` when malformed or overlong).
pub(crate) fn decode_fixed_rows_bytes(bytes: &[u8]) -> Option<Vec<Option<u64>>> {
    let mut r = KeyR::new(bytes);
    if r.tag()? != 14 {
        return None;
    }
    let n = r.usize()?;
    let rows = (0..n)
        .map(|_| Some(if r.bool()? { Some(r.u64()?) } else { None }))
        .collect::<Option<Vec<_>>>()?;
    r.done().then_some(rows)
}

/// A list of buses by digest ([`get_bus_by_digest`]), after its count.
fn get_bus_list(r: &mut KeyR<'_>) -> Option<Vec<Vec<KeyShape>>> {
    let n = r.usize()?;
    (0..n).map(|_| get_bus_by_digest(r)).collect()
}

/// `n` buses in full ([`bus_bytes_digest`]'s bytes), after their count.
fn get_bus_list_of(r: &mut KeyR<'_>, n: usize) -> Option<Vec<Vec<KeyShape>>> {
    let mut buses = Vec::new();
    for _ in 0..n {
        let m = r.usize()?;
        let mut bus = Vec::new();
        for _ in 0..m {
            let id = match r.tag()? {
                0 => None,
                1 => Some(r.u64()?),
                _ => return None,
            };
            let numerator = get_affine(r)?;
            let e = r.usize()?;
            let mut elements = Vec::new();
            for _ in 0..e {
                elements.push(get_affine(r)?);
            }
            bus.push(KeyShape {
                id,
                numerator,
                elements,
            });
        }
        buses.push(bus);
    }
    Some(buses)
}

fn get_argue_plan(r: &mut KeyR<'_>) -> Option<stark::multilinear_table::ArguePlan> {
    use stark::multilinear_table::{ArgueShape, Chunking};
    let n = r.usize()?;
    let mut shapes = Vec::new();
    for _ in 0..n {
        shapes.push(ArgueShape {
            num_vars: r.usize()?,
            input_vars: r.usize()?,
            degree: r.usize()?,
            shifted: r.bool()?,
            interactions: r.usize()?,
        });
    }
    let n = r.usize()?;
    let mut chunks = Vec::new();
    for _ in 0..n {
        chunks.push(Chunking {
            slot_vars: r.usize()?,
            count: r.usize()?,
        });
    }
    let n = r.usize()?;
    let mut bins = Vec::new();
    for _ in 0..n {
        bins.push(get_list(r)?);
    }
    Some(stark::multilinear_table::ArguePlan {
        shapes,
        chunks,
        bins,
        num_vars: r.usize()?,
        degree: r.usize()?,
    })
}

/// A local class as its key holds it (tag 7): its members, its argue plan and its buses'
/// decisions.
#[derive(Clone, Debug)]
pub(crate) struct KeyClass {
    pub(crate) members: Vec<usize>,
    pub(crate) plan: stark::multilinear_table::ArguePlan,
    pub(crate) buses: Vec<Vec<KeyShape>>,
}

/// ★ A K / C group's buses as its key holds them (tags 7 and 8), decoded: under local lookups the
/// table count and the global and local classes, and each table's own bus's decisions.
#[derive(Clone, Debug)]
pub(crate) struct KcBusesIn {
    pub(crate) local: Option<(usize, KeyClass, KeyClass)>,
    pub(crate) own: Vec<Vec<KeyShape>>,
}

/// ★ A key's buses ([`KcBusesIn`], tags 7 and 8, after the head), decoded; `None` when malformed.
pub(crate) fn decode_buses(key: &[u8]) -> Option<KcBusesIn> {
    decode_buses_at(key).map(|(buses, _)| buses)
}

/// [`decode_buses`] and where tag 9's payload starts.
fn decode_buses_at(key: &[u8]) -> Option<(KcBusesIn, usize)> {
    let (_, at) = decode_head_at(key)?;
    let mut r = KeyR::new(key.get(at..)?);
    if r.tag()? != 7 {
        return None;
    }
    let local = if r.bool()? {
        let tables = r.usize()?;
        let mut class = || -> Option<KeyClass> {
            let members = get_list(&mut r)?;
            let plan = get_argue_plan(&mut r)?;
            let buses = get_bus_list(&mut r)?;
            Some(KeyClass {
                members,
                plan,
                buses,
            })
        };
        let global = class()?;
        let local = class()?;
        Some((tables, global, local))
    } else {
        None
    };
    if r.tag()? != 8 {
        return None;
    }
    // Each table's own bus from its decisions' digest (a digest no classifier took is refused).
    let own = get_bus_list(&mut r)?;
    // Tag 9 (the entry transcript) follows.
    (r.tag()? == 9).then_some((KcBusesIn { local, own }, at + r.at()))
}

/// ★ A K / C group's fork entry as its key holds it (tags 9 and 10): the entry transcript's
/// structure ([`super::super::transcript_replay::TranscriptReplay::kc_shape`]: the pending
/// segment's length, the cursor, each append's kind and length, the buffer and its cached
/// unpacks, the bounded tail, live cell and front seed flags) and the release prologue's digest.
/// The transcript's wires and the constant bytes' values are ports (the front's).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct KcEntry {
    pub(crate) segment_len: usize,
    pub(crate) out_pos: usize,
    pub(crate) appends: Vec<(u8, usize)>,
    pub(crate) buf: Option<Vec<bool>>,
    pub(crate) flags: [bool; 3],
    pub(crate) prologue: [u8; 32],
}

/// The entry transcript's structure (tag 9's payload) from `r`.
fn get_entry_transcript(
    r: &mut KeyR<'_>,
) -> Option<(usize, usize, Vec<(u8, usize)>, Option<Vec<bool>>, [bool; 3])> {
    let segment_len = r.usize()?;
    let out_pos = r.usize()?;
    let n = r.usize()?;
    let appends = (0..n)
        .map(|_| {
            let kind = r.tag()?;
            (kind <= 2).then_some(())?;
            Some((kind, r.usize()?))
        })
        .collect::<Option<Vec<_>>>()?;
    let buf = if r.bool()? {
        Some(
            (0..super::super::layout::b3l::DIGEST_WORDS)
                .map(|_| r.bool())
                .collect::<Option<Vec<_>>>()?,
        )
    } else {
        None
    };
    let flags = [r.bool()?, r.bool()?, r.bool()?];
    Some((segment_len, out_pos, appends, buf, flags))
}

/// ★ A key's fork entry ([`KcEntry`], tags 9 and 10), decoded; `None` when malformed.
pub(crate) fn decode_entry(key: &[u8]) -> Option<KcEntry> {
    let (_, at) = decode_buses_at(key)?;
    let mut r = KeyR::new(key.get(at..)?);
    let (segment_len, out_pos, appends, buf, flags) = get_entry_transcript(&mut r)?;
    if r.tag()? != 10 {
        return None;
    }
    let prologue: [u8; 32] = r.bytes()?.try_into().ok()?;
    // The DAG digests (tag 12) follow.
    (r.tag()? == 12).then_some(KcEntry {
        segment_len,
        out_pos,
        appends,
        buf,
        flags,
        prologue,
    })
}

/// A fork entry transcript's structure, as a key would hold it ([`KcEntry`] without its
/// prologue): the front's transcript checked against its key's.
pub(crate) fn entry_transcript_of(
    t: &super::super::whir_transcript::WhirTranscript,
) -> Option<(usize, usize, Vec<(u8, usize)>, Option<Vec<bool>>, [bool; 3])> {
    let mut w = KeyW::new();
    t.kc_shape(&mut w);
    let bytes = w.finish();
    let mut r = KeyR::new(&bytes.as_bytes()[super::super::kc_shape::KC_SHAPE_DOMAIN.len()..]);
    let out = get_entry_transcript(&mut r)?;
    r.done().then_some(out)
}

/// A key's tables' DAG digests ([`KcShape::irs_section`]), decoded (`None` when malformed).
pub(crate) fn decode_irs(section: &[u8]) -> Option<Vec<[u8; 32]>> {
    let mut r = KeyR::new(section);
    if r.tag()? != 12 {
        return None;
    }
    let n = r.usize()?;
    let irs = (0..n)
        .map(|_| r.bytes()?.try_into().ok())
        .collect::<Option<Vec<[u8; 32]>>>()?;
    r.done().then_some(irs)
}

/// Test only: a K / C group's body inputs decoded from its key (the classifier's, on the builder
/// the body runs on): the head (tags 1-6), the tables' DAG digests (12), the pooled-request rows
/// (13) and the format and frame inputs (11). The K / C arm takes them under
/// [`super::KC_DECODED`].
pub(crate) struct KcDecodedIn {
    pub(crate) label: u64,
    pub(crate) head: KcHead,
    pub(crate) buses: KcBusesIn,
    pub(crate) irs: Vec<[u8; 32]>,
    pub(crate) rows: super::KcRows,
    pub(crate) config: super::KcConfigIn,
}

impl WhirBlockPlan {
    /// Group `g`'s admission facts ([`KcFacts`]), on the builder as its body would find it and
    /// the front it forks from: the classifier's first half, cheap (no shape is built). `class` is
    /// the plan's own class of `g` (`slot_plan::frame_classes`), which a walk holds already.
    pub(crate) fn kc_facts(
        &self,
        front: &LeafFront,
        g: usize,
        b: &LfmBuilder,
        class: Option<char>,
    ) -> Result<KcFacts, String> {
        let frame = &self.frame;
        let tables = self
            .groups
            .get(g)
            .ok_or_else(|| format!("group {g}: no such group"))?;
        let refs = frame.airs.air_refs();
        let kinds: Vec<String> = tables
            .iter()
            .map(|&t| crate::block_whir::slot_plan::kind_of(refs[t].name()))
            .collect();
        let routes: Vec<RouteTag> = tables
            .iter()
            .map(|&t| route_of(self, refs[t], t, front.first_page).map(|r| route_tag(&r)))
            .collect::<Result<_, _>>()?;
        let r2_front = front.r2_desc.is_some()
            || front.r2_out.is_some()
            || front.r2_digest.is_some()
            || front.r2_ts.is_some()
            || front.r2_page.is_some()
            || front.r2_labels.is_some()
            || front.r2_presence.is_some();
        Ok(KcFacts {
            class,
            kinds,
            routes,
            route2: self.route2_leaf.is_some() || self.routed(g).is_some() || r2_front,
            gated: b.gate().is_some(),
            uniform: b.uniform_literals(),
            pool_closed: b.pool_closed(),
            prepared: self.prepared.iter().any(|p| p.group == g),
            entry_values: front.front.transcript.kc_holds_values(),
        })
    }

    /// ★ The shared classifier of group `g` (stage 1): run on the builder as the group's body
    /// would find it (`b`, after the front, sealed) and the front it forks from. `prologue` is the
    /// release prologue's digest (its constants and addresses in order). `Err` only for a
    /// malformed plan; a group outside replay is [`KcVerdict::NotEligible`].
    pub(crate) fn kc_classify(
        &self,
        front: &LeafFront,
        g: usize,
        b: &LfmBuilder,
        prologue: &[u8; 32],
    ) -> Result<KcVerdict, String> {
        let class = crate::block_whir::slot_plan::frame_class(&self.frame, g);
        let facts = self.kc_facts(front, g, b, class)?;
        let class = match kc_shape::kc_admit(&facts) {
            Ok(c) => c,
            Err(why) => return Ok(KcVerdict::NotEligible(why)),
        };
        let Ok(config_in) = self.kc_config_in(g) else {
            return Ok(KcVerdict::NotEligible(
                "a per-table argue (no batched planning)",
            ));
        };
        let frame = &self.frame;
        let tables = &self.groups[g];
        let refs = frame.airs.air_refs();
        // The shapes as the body takes them (`emit_leaf_group_inner`): by reference into the
        // release table when it holds every table's shape (`shape_refs`, nothing cloned), else
        // built as the body builds them (`shapes_for`, `Shapes::build`).
        let release = s2::SHAPES.with(|s| s.get());
        let from_table = release.is_some();
        let held = match release {
            Some(table) => table.shape_refs(&refs, &frame.shapes, tables)?,
            None => None,
        };
        let built = match (&held, release) {
            (Some(_), _) => None,
            (None, Some(table)) => Some(table.shapes_for(&refs, &frame.shapes, tables)?),
            (None, None) => Some(Shapes::build(&refs, &frame.shapes, tables)?),
        };
        let (layouts, own_buses): (
            Vec<&TableLayout<'_, _, _>>,
            Vec<&[InteractionShape<GoldilocksExtension>]>,
        ) = match &held {
            Some(parts) => parts.iter().map(|(l, b)| (*l, &**b)).unzip(),
            None => {
                let built = built.as_ref().expect("a built shape");
                (built.layouts.iter().collect(), built.buses_ref())
            }
        };
        // Each table's release entry, when its shape is the entry's (the table by address: one
        // kept a process per release and ELF): the key of its cached facts ([`KcEntryCache`]).
        let entries: Vec<Option<(usize, String, usize, usize)>> = tables
            .iter()
            .map(|&t| {
                let table = release?;
                let name = refs[t].name();
                let kind = name.split(['[', ':']).next().unwrap_or(name);
                let (w, h) = frame.shapes[t];
                table
                    .holds(kind, w, h)
                    .then(|| (core::ptr::from_ref(table) as usize, kind.to_string(), w, h))
            })
            .collect();
        let pool = |k: &[u64; 4]| b.pool_lookup(k);
        // The caches below key on the closed pool's identity; none is read or filled without it
        // (or, in a test, under `KC_CACHE_OFF`).
        #[cfg(test)]
        let pool_id = b
            .closed_pool_digest()
            .filter(|_| !super::KC_CACHE_OFF.with(std::cell::Cell::get));
        #[cfg(not(test))]
        let pool_id = b.closed_pool_digest();
        let mut w = KeyW::new();
        w.tag(1);
        w.tag(class as u8);
        w.tag(2);
        b.kc_settings(&mut w);
        w.tag(3);
        w.bool(from_table);
        w.tag(4);
        w.usize(tables.len());
        for (i, &t) in tables.iter().enumerate() {
            w.bytes(facts.kinds[i].as_bytes());
            let (a, h) = frame.shapes[t];
            w.usize(a);
            w.usize(h);
            w.tag(facts.routes[i].byte());
        }
        let layout = &frame.stack_layouts[g];
        w.tag(5);
        w.usize(layout.n_stack());
        w.usize(layout.num_polys());
        w.usize(layout.placements().len());
        for p in layout.placements() {
            w.usize(p.poly);
            w.usize(p.offset);
            w.usize(p.num_vars);
            w.usize(p.n_stack);
        }
        w.tag(6);
        w.usize(self.trees(layout).len());
        w.usize(self.answer_slots(g));
        w.usize(self.digest_words());
        w.opt_usize(self.ladder_cap(g));
        #[cfg(test)]
        let cache_on = !super::KC_CACHE_OFF.with(std::cell::Cell::get);
        #[cfg(not(test))]
        let cache_on = true;
        let mut lanes = Vec::new();
        w.tag(7);
        match self.local_classes(g) {
            None => w.bool(false),
            Some(c) => {
                w.bool(true);
                w.usize(c.tables);
                // Each class bus by its decisions' digest: a split whose buses are its release
                // entries' ([`ClassSrc`]) on this pool from the cache, else written and digested.
                let n = c.global.buses.len() + c.local.buses.len();
                let key = pool_id.zip(c.src.as_ref());
                let cached = key.and_then(|(p, src)| {
                    KC_ENTRY_CACHE
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .classes
                        .get(&p)
                        .and_then(|m| m.get(src))
                        .filter(|b| b.digests.len() == n)
                        .cloned()
                });
                let buses = cached.unwrap_or_else(|| {
                    let b = std::sync::Arc::new(KcClassBuses::of(c, &pool));
                    if let Some((p, src)) = key {
                        KC_ENTRY_CACHE
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .classes
                            .entry(p)
                            .or_default()
                            .insert(src.clone(), b.clone());
                    }
                    b
                });
                let mut digests = buses.digests.iter();
                for cs in [&c.global, &c.local] {
                    w.usize(cs.members.len());
                    for &m in &cs.members {
                        w.usize(m);
                    }
                    put_argue_plan(&mut w, &cs.plan);
                    w.usize(cs.buses.len());
                    for digest in digests.by_ref().take(cs.buses.len()) {
                        w.bytes(digest);
                    }
                }
                lanes.extend_from_slice(&buses.lanes);
            }
        }
        // Each table's own bus by its decisions' digest: an entry's (its bus the entry's) on this
        // pool from the cache, else written and digested.
        w.tag(8);
        w.usize(own_buses.len());
        {
            let mut cache = KC_ENTRY_CACHE
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for (i, &bus) in own_buses.iter().enumerate() {
                // The table's entry when its bus is the entry's (not an instance kind's).
                let own =
                    entries
                        .get(i)
                        .and_then(Option::as_ref)
                        .filter(|(_, kind, width, height)| {
                            release.is_some_and(|t| t.holds_bus(kind, *width, *height))
                        });
                let key = pool_id
                    .zip(own)
                    .map(|(p, (at, kind, width, height))| (p, *at, kind.clone(), *width, *height));
                let digest = match key.as_ref().and_then(|k| cache.buses.get(k)) {
                    Some(digest) => *digest,
                    None => {
                        let digest = bus_bytes_digest(bus, &pool);
                        if let Some(k) = key {
                            cache.buses.insert(k, digest);
                        }
                        digest
                    }
                };
                w.bytes(&digest);
                // Its literal lanes: an entry's bus's from the cache (kept at table 0, set to the
                // table's position here), else read off the bus.
                let own = own.filter(|_| cache_on);
                match own.and_then(|e| cache.lanes.get(e)) {
                    Some(held) => lanes.extend(held.iter().map(|&(id, lane)| {
                        (
                            AffId {
                                table: i as u32,
                                ..id
                            },
                            lane,
                        )
                    })),
                    None => {
                        let at = lanes.len();
                        kc_shape::affine_lanes(0, i as u32, bus, &mut lanes);
                        if let Some(e) = own {
                            let held = lanes[at..]
                                .iter()
                                .map(|&(id, lane)| (AffId { table: 0, ..id }, lane))
                                .collect();
                            cache.lanes.insert(e.clone(), std::sync::Arc::new(held));
                        }
                    }
                }
            }
        }
        w.tag(9);
        front.front.transcript.kc_shape(&mut w);
        w.tag(10);
        w.bytes(prologue);
        // Each table's constraint DAG as the body reads it (tag 12; before tag 11, which ends the
        // key ahead of its trailer).
        let irs_at = w.written();
        w.tag(12);
        let table_shapes: Vec<TableShape<'_>> = layouts
            .iter()
            .zip(&own_buses)
            .map(|(layout, bus)| Shapes::table_shape(layout, bus))
            .collect();
        w.usize(table_shapes.len());
        {
            let mut cache = KC_ENTRY_CACHE
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for (shape, entry) in table_shapes.iter().zip(&entries) {
                let entry = entry.as_ref().filter(|_| cache_on);
                let digest = match entry.map(|e| (e, cache.irs.get(e).copied())) {
                    Some((_, Some(digest))) => digest,
                    Some((e, None)) => {
                        let digest = table_in_digest(shape);
                        cache.irs.insert(e.clone(), digest);
                        digest
                    }
                    None => table_in_digest(shape),
                };
                w.bytes(&digest);
            }
        }
        let irs_len = w.written() - irs_at;
        w.usize(irs_len);
        // Every pooled request of the body, decided over the closed pool (tag 13; the admission
        // holds only a closed pool), then the section's length ([`KcShape::rows_section`]).
        let runs = super::super::whir_stacked::stacked_runs(
            b,
            layout,
            &config_in.chain,
            &config_in.domain,
        );
        let local = self.local_classes(g).map(|c| &**c);
        let argue_plan = Shapes::argue_plan_of(layouts.iter().copied(), config_in.planning);
        let totals = super::super::whir_batch::counted_totals(
            &core::iter::once(local.map_or(&argue_plan, |c| &c.global.plan))
                .chain(local.map(|c| &c.local.plan))
                .collect::<Vec<_>>(),
            config_in.planning.ladder(),
            self.ladder_cap(g),
        );
        let Some(rows) = super::KcRows::of(b, &table_shapes, local, &runs, &totals, false) else {
            return Ok(KcVerdict::NotEligible("an open pool"));
        };
        if let Err(why) = rows.admit() {
            return Ok(KcVerdict::NotEligible(why));
        }
        // Each table's fixed rows by digest: an entry's on this pool from the cache, else taken
        // from the pool (as `KcRows::of` takes them) and digested.
        let fixed: Vec<[u8; 32]> = {
            let mut cache = KC_ENTRY_CACHE
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            table_shapes
                .iter()
                .zip(&entries)
                .map(|(shape, entry)| {
                    let key = pool_id
                        .zip(entry.as_ref())
                        .map(|(p, (at, kind, width, height))| {
                            (p, *at, kind.clone(), *width, *height)
                        });
                    if let Some(digest) = key.as_ref().and_then(|k| cache.fixed.get(k)) {
                        return *digest;
                    }
                    let rows: Vec<Option<u64>> = shape
                        .ir
                        .fixed_values()
                        .map(|v| {
                            b.closed_row(super::super::word::ext_word(v))
                                .expect("a closed pool")
                        })
                        .collect();
                    let digest = fixed_rows_digest(&rows);
                    if let Some(k) = key {
                        cache.fixed.insert(k, digest);
                    }
                    digest
                })
                .collect()
        };
        let rows_at = w.written();
        w.tag(13);
        put_rows_keyed(&mut w, &fixed, &rows);
        let rows_len = w.written() - rows_at;
        w.usize(rows_len);
        let section = w.written();
        w.tag(11);
        put_config_in(&mut w, &config_in);
        // The trailer: the section's length ([`KcShape::config_section`]).
        let len = w.written() - section;
        w.usize(len);
        // The commit label as the emitter takes it ([`super::group_commit_label`]): a constant.
        let Ok(super::super::route2_open::CommitLabel::Const(label)) =
            super::group_commit_label(self, Some(front), g)
        else {
            return Ok(KcVerdict::NotEligible("a commit label cell"));
        };
        Ok(KcVerdict::Eligible(Box::new(KcCall {
            class,
            shape: w.finish(),
            label,
            fork: g as u64,
            lanes,
        })))
    }
}

impl WhirBlockPlan {
    /// Test only (the stage-2 port tests): each admitted K / C group of this plan's closed block,
    /// emitted after the front as the walk emits it: its class, its instructions and its scope
    /// marks.
    #[cfg(test)]
    #[allow(clippy::type_complexity)]
    pub(crate) fn kc_bodies(
        &self,
    ) -> Result<
        Vec<(
            char,
            u32,
            Vec<super::super::instr::Instr>,
            Vec<(usize, &'static str, bool)>,
        )>,
        String,
    > {
        use super::super::builder::census_hook;
        let classes = crate::block_whir::slot_plan::frame_classes(&self.frame);
        let mut b = self.closed_block_builder();
        let mut at = 0u32;
        let front = self.s2_emit_front_of(PartsOf::Closed, &mut b, &mut at)?;
        let _ = b.seal();
        let mut out = Vec::new();
        for g in 0..self.groups.len() {
            let facts = self.kc_facts(&front, g, &b, classes.get(g).copied().flatten())?;
            let Ok(class) = kc_shape::kc_admit(&facts) else {
                continue;
            };
            let first = b.next_addr();
            b.resume_at(first, 0, &[])?;
            let before = b.instrs().len();
            census_hook::ON.with(|o| o.set(true));
            census_hook::N.with(|n| n.set(0));
            census_hook::MARKS.with(|m| m.borrow_mut().clear());
            let mut at = 0u32;
            let body = self.s2_emit_group(&mut b, &front, g, &mut at);
            census_hook::ON.with(|o| o.set(false));
            let marks = census_hook::MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
            body?;
            out.push((class, at, b.instrs()[before..].to_vec(), marks));
            let _ = b.seal();
        }
        Ok(out)
    }

    /// Test only (`lfm::kc_gates_tests`): each admitted K / C group of this plan's closed block,
    /// its index and its key (the classifier on the builder after the front; a zero prologue).
    #[cfg(test)]
    pub(crate) fn kc_keys(&self) -> Result<Vec<(usize, KcShape)>, String> {
        let mut b = self.closed_block_builder();
        let mut at = 0u32;
        let front = self.s2_emit_front_of(PartsOf::Closed, &mut b, &mut at)?;
        let _ = b.seal();
        let mut out = Vec::new();
        for g in 0..self.groups.len() {
            if let KcVerdict::Eligible(call) = self.kc_classify(&front, g, &b, &[0; 32])? {
                out.push((g, call.shape));
            }
        }
        Ok(out)
    }

    /// Test only (`lfm::kc_gates_tests`): each split's first local group and whether its split
    /// names a source, which must be [`ClassSrc::of`] its tables under the release table on this
    /// thread; and every group holding an instance-kind table whose shape that table holds (so
    /// only the instance rule keeps it out), with [`ClassSrc::of`] of its tables (`None` by the
    /// rule).
    #[cfg(test)]
    #[allow(clippy::type_complexity)]
    pub(crate) fn kc_class_sources(&self) -> (Vec<(usize, bool)>, Vec<(usize, Option<ClassSrc>)>) {
        let refs = self.frame.airs.air_refs();
        let release = s2::SHAPES.with(|s| s.get());
        let buses = crate::tables::local_bytes::LOCAL_BUSES;
        let src_of =
            |g: usize| ClassSrc::of(release, &refs, &self.frame.shapes, &self.groups[g], &buses);
        let mut seen: Vec<*const GroupClasses> = Vec::new();
        let splits = (0..self.groups.len())
            .filter_map(|g| {
                let c = self.local_classes(g)?;
                if seen.contains(&std::sync::Arc::as_ptr(c)) {
                    return None;
                }
                seen.push(std::sync::Arc::as_ptr(c));
                assert_eq!(c.src, src_of(g), "group {g}: its split's source");
                Some((g, c.src.is_some()))
            })
            .collect();
        let instances = (0..self.groups.len())
            .filter(|&g| {
                self.groups[g].iter().any(|&t| {
                    let name = refs[t].name();
                    let kind = name.split(['[', ':']).next().unwrap_or(name);
                    let (w, h) = self.frame.shapes[t];
                    R2_INSTANCE_KINDS.contains(&kind)
                        && release.is_some_and(|r| r.holds(kind, w, h))
                })
            })
            .map(|g| (g, src_of(g)))
            .collect();
        (splits, instances)
    }

    /// Test only (`lfm::kc_gates_tests`): [`Self::kc_keys`] with each group's literal lanes.
    #[cfg(test)]
    #[allow(clippy::type_complexity)]
    pub(crate) fn kc_calls(&self) -> Result<Vec<(usize, KcShape, Vec<(AffId, [u64; 4])>)>, String> {
        let mut b = self.closed_block_builder();
        let mut at = 0u32;
        let front = self.s2_emit_front_of(PartsOf::Closed, &mut b, &mut at)?;
        let _ = b.seal();
        let mut out = Vec::new();
        for g in 0..self.groups.len() {
            if let KcVerdict::Eligible(call) = self.kc_classify(&front, g, &b, &[0; 32])? {
                out.push((g, call.shape, call.lanes));
            }
        }
        Ok(out)
    }

    /// Test only (`lfm::kc_gates_tests`): [`Self::kc_keys`] with each table's constraint DAG
    /// digest ([`table_in_digest`]) from the shapes the body takes.
    #[cfg(test)]
    #[allow(clippy::type_complexity)]
    pub(crate) fn kc_keys_with_irs(&self) -> Result<Vec<(usize, KcShape, Vec<[u8; 32]>)>, String> {
        let refs = self.frame.airs.air_refs();
        self.kc_keys()?
            .into_iter()
            .map(|(g, key)| {
                let owned = Shapes::build(&refs, &self.frame.shapes, &self.groups[g])?;
                let digests = owned.table_shapes().iter().map(table_in_digest).collect();
                Ok((g, key, digests))
            })
            .collect()
    }

    /// Test only (`lfm::kc_gates_tests`): each admitted K / C group of this plan's closed block,
    /// emitted after the front as the walk emits it, with its body's pooled requests by form
    /// ([`super::super::kc_adapter::CONST_ASKS`]).
    #[cfg(test)]
    pub(crate) fn kc_body_asks(&self) -> Result<Vec<(usize, char, [u64; 6])>, String> {
        use super::super::kc_adapter::CONST_ASKS;
        let classes = crate::block_whir::slot_plan::frame_classes(&self.frame);
        let mut b = self.closed_block_builder();
        let mut at = 0u32;
        let front = self.s2_emit_front_of(PartsOf::Closed, &mut b, &mut at)?;
        let _ = b.seal();
        let mut out = Vec::new();
        for g in 0..self.groups.len() {
            let facts = self.kc_facts(&front, g, &b, classes.get(g).copied().flatten())?;
            let Ok(class) = kc_shape::kc_admit(&facts) else {
                continue;
            };
            let first = b.next_addr();
            b.resume_at(first, 0, &[])?;
            CONST_ASKS.with(|c| c.set([0; 6]));
            let mut at = 0u32;
            let body = self.s2_emit_group(&mut b, &front, g, &mut at);
            let asks = CONST_ASKS.with(std::cell::Cell::get);
            body?;
            let _ = b.seal();
            out.push((g, class, asks));
        }
        Ok(out)
    }

    /// Test only (the census tripwire, `lfm::kc_gates_tests`): each admitted K / C group of this
    /// plan's closed block, emitted after the front as the walk emits it, with every literal or
    /// pooled-constant request's call site ([`super::super::builder::census_hook::LIT_SITES`]).
    #[cfg(test)]
    pub(crate) fn kc_literal_sites(
        &self,
    ) -> Result<Vec<(char, super::super::builder::census_hook::LitSites)>, String> {
        use super::super::builder::census_hook::LIT_SITES;
        let classes = crate::block_whir::slot_plan::frame_classes(&self.frame);
        let mut b = self.closed_block_builder();
        let mut at = 0u32;
        let front = self.s2_emit_front_of(PartsOf::Closed, &mut b, &mut at)?;
        let _ = b.seal();
        let mut out = Vec::new();
        for g in 0..self.groups.len() {
            let facts = self.kc_facts(&front, g, &b, classes.get(g).copied().flatten())?;
            let verdict = kc_shape::kc_admit(&facts);
            println!(
                "KC TRIPWIRE group {g}: kinds {:?} class {:?} -> {verdict:?}",
                facts.kinds, facts.class
            );
            let Ok(class) = verdict else {
                continue;
            };
            let first = b.next_addr();
            b.resume_at(first, 0, &[])?;
            LIT_SITES.with(|m| *m.borrow_mut() = Some(Default::default()));
            let mut at = 0u32;
            let body = self.s2_emit_group(&mut b, &front, g, &mut at);
            let sites = LIT_SITES
                .with(|m| m.borrow_mut().take())
                .unwrap_or_default();
            body?;
            let _ = b.seal();
            out.push((class, sites));
        }
        Ok(out)
    }
}

impl WhirBlockPlan {
    /// Group `g`'s body inputs decoded from its key ([`KcDecodedIn`]): `None` for a group the
    /// classifier does not admit; `Err` when an admitted key does not decode.
    pub(crate) fn kc_decoded_in(
        &self,
        front: &LeafFront,
        g: usize,
        b: &LfmBuilder,
    ) -> Result<Option<KcDecodedIn>, String> {
        // The release prologue as the builder holds it (tag 10's digest).
        #[cfg(not(feature = "blake2b-320"))]
        let prologue = super::super::designb_host::sched2::prologue_digest_of(
            &b.closed_prologue()
                .ok_or_else(|| format!("group {g}: an open pool"))?,
        );
        #[cfg(feature = "blake2b-320")]
        let prologue = [0u8; 32];
        let KcVerdict::Eligible(call) = self.kc_classify(front, g, b, &prologue)? else {
            return Ok(None);
        };
        let key = &call.shape;
        let bad = |what: &str| format!("group {g}: its key's {what} does not decode");
        #[cfg_attr(not(test), allow(unused_mut))]
        let mut entry = decode_entry(key.as_bytes()).ok_or_else(|| bad("fork entry"))?;
        #[cfg_attr(not(test), allow(unused_mut))]
        let mut label = call.label;
        #[cfg(test)]
        match super::KC_ENTRY_FLIP.with(std::cell::Cell::get) {
            1 => entry.prologue[0] ^= 1,
            2 => entry.out_pos ^= 1,
            3 => label ^= 1,
            _ => {}
        }
        // The key's prologue and entry transcript are the builder's and the front's (else
        // refused): the transcript's wires are ports, its structure the key's.
        if entry.prologue != prologue {
            return Err(format!("group {g}: the prologue differs from its key's"));
        }
        let front_entry = entry_transcript_of(&front.front.transcript)
            .ok_or_else(|| format!("group {g}: the front's transcript has no key form"))?;
        if front_entry
            != (
                entry.segment_len,
                entry.out_pos,
                entry.appends.clone(),
                entry.buf.clone(),
                entry.flags,
            )
        {
            return Err(format!("group {g}: the fork entry differs from its key's"));
        }
        #[cfg_attr(not(test), allow(unused_mut))]
        let mut irs = key
            .irs_section()
            .and_then(decode_irs)
            .ok_or_else(|| bad("table digests"))?;
        #[cfg(test)]
        if super::KC_IR_FLIP.with(std::cell::Cell::get)
            && let Some(d) = irs.first_mut()
        {
            d[0] ^= 1;
        }
        #[cfg_attr(not(test), allow(unused_mut))]
        let mut buses = decode_buses(key.as_bytes()).ok_or_else(|| bad("buses"))?;
        #[cfg(test)]
        if super::KC_AFF_FLIP.with(std::cell::Cell::get)
            && let Some(term) = buses
                .own
                .iter_mut()
                .flatten()
                .flat_map(|s| core::iter::once(&mut s.numerator).chain(&mut s.elements))
                .flat_map(|a| a.terms.iter_mut())
                .next()
        {
            term.1 = !term.1;
        }
        Ok(Some(KcDecodedIn {
            label,
            head: decode_head(key.as_bytes()).ok_or_else(|| bad("head"))?,
            buses,
            irs,
            rows: key
                .rows_section()
                .and_then(decode_rows)
                .ok_or_else(|| bad("rows"))?,
            config: key
                .config_section()
                .and_then(decode_config_in)
                .ok_or_else(|| bad("config"))?,
        }))
    }

    /// The local classes of a decoded key: each class's members and argue plan the key's, its
    /// interactions' values (ports) the group's own `classes`; a key and a group that disagree on
    /// local lookups are refused.
    pub(crate) fn kc_classes_from_key(
        d: &KcDecodedIn,
        classes: Option<&GroupClasses>,
    ) -> Result<Option<GroupClasses>, String> {
        match (&d.buses.local, classes) {
            (None, None) => Ok(None),
            (Some((tables, global, local)), Some(c)) => {
                // The release generation (`census_hook::OVR_AFF`): each class bus with its affine
                // values as markers (sets 1 and 2, as the classifier's lanes name them).
                #[cfg(any(test, feature = "canon-tiers"))]
                let marked = super::super::builder::census_hook::OVR_AFF.with(std::cell::Cell::get);
                #[cfg(not(any(test, feature = "canon-tiers")))]
                let marked = false;
                let class =
                    |set: u8, k: &KeyClass, real: &super::super::whir_batch::ClassShapes| {
                        super::super::whir_batch::ClassShapes {
                            members: k.members.clone(),
                            buses: if marked {
                                real.buses
                                    .iter()
                                    .enumerate()
                                    .map(|(b, bus)| kc_shape::marked_bus(set, b as u32, bus))
                                    .collect()
                            } else {
                                real.buses.clone()
                            },
                            plan: k.plan.clone(),
                        }
                    };
                Ok(Some(GroupClasses {
                    tables: *tables,
                    global: class(1, global, &c.global),
                    local: class(2, local, &c.local),
                    src: None,
                }))
            }
            _ => Err("a key and its group disagree on local lookups".into()),
        }
    }

    /// The preprocessed legs of a decoded key: each table's from its keyed route (tag 4: none,
    /// LOCAL_BYTES or the CPU timestamp; any other route, or a LOCAL_BYTES table off its height, is
    /// refused) over its rebuilt layout's slots and factor list.
    pub(crate) fn kc_legs_from_key(
        d: &KcDecodedIn,
        rebuilt: &Shapes<'_>,
        shapes: &[TableShape<'_>],
    ) -> Result<Vec<kc_body::pre::Leg>, String> {
        use kc_body::pre::Leg;
        let targets = |t: usize, columns: usize| {
            super::super::whir_epoch::preprocessed_targets(
                rebuilt.layouts[t].slot_of(),
                shapes[t].kinds,
                columns,
            )
        };
        d.head
            .tables
            .iter()
            .enumerate()
            .map(|(t, (kind, _, route))| match *route {
                r if r == RouteTag::None.byte() => Ok(Leg::None),
                r if r == RouteTag::LocalBytes.byte()
                    && shapes[t].num_vars == crate::tables::local_bytes::LOG_ROWS =>
                {
                    Ok(Leg::LocalBytes {
                        log_rows: crate::tables::local_bytes::LOG_ROWS,
                        targets: targets(t, crate::tables::local_bytes::NUM_PRECOMPUTED_COLS),
                    })
                }
                r if r == RouteTag::Timestamp.byte() => Ok(Leg::Timestamp {
                    stride: crate::tables::cpu::TIMESTAMP_STRIDE,
                    target: targets(t, crate::tables::cpu::NUM_PRECOMPUTED_COLS)[0],
                }),
                r => Err(format!(
                    "table {t} ({kind}): a keyed route {r} outside replay"
                )),
            })
            .collect()
    }

    /// Test only: group `g`'s stacked layout, digest words, ladder capacity and table count, as the
    /// K / C arm reads them off the plan (what its key's head must decode to).
    #[cfg(test)]
    pub(crate) fn kc_head_expect(
        &self,
        g: usize,
    ) -> (
        multilinear::stacking::StackedLayout,
        usize,
        Option<usize>,
        usize,
    ) {
        (
            self.frame.stack_layouts[g].clone(),
            self.digest_words(),
            self.ladder_cap(g),
            self.groups[g].len(),
        )
    }

    /// The tables of a decoded key, each built from the release's AIR of its kind at its keyed
    /// shape and checked against its keyed DAG digest: a table whose DAG differs is refused
    /// (`Err`), never taken from elsewhere.
    pub(crate) fn kc_shapes_from_key(&self, d: &KcDecodedIn) -> Result<Shapes<'_>, String> {
        let refs = self.frame.airs.air_refs();
        let mut airs = Vec::with_capacity(d.head.tables.len());
        let mut dims = Vec::with_capacity(d.head.tables.len());
        for (kind, dim, _) in &d.head.tables {
            let air = refs
                .iter()
                .find(|a| crate::block_whir::slot_plan::kind_of(a.name()) == *kind)
                .ok_or_else(|| format!("a keyed kind {kind} is not in the release"))?;
            airs.push(*air);
            dims.push(*dim);
        }
        let tables: Vec<usize> = (0..airs.len()).collect();
        let shapes = Shapes::build(&airs, &dims, &tables)?;
        if d.irs.len() != airs.len() {
            return Err("a DAG digest per keyed table".into());
        }
        for (t, shape) in shapes.table_shapes().iter().enumerate() {
            if table_in_digest(shape) != d.irs[t] {
                return Err(format!(
                    "table {t} ({}): its DAG differs from its key's digest",
                    d.head.tables[t].0
                ));
            }
        }
        Ok(shapes)
    }
}
