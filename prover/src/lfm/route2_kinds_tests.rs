//! D-ROUTE2-KINDS slice 4: one typed route. Two ECREC_W occurrences in distinct F groups, each with
//! its own `λ`, constraint point `r`, `ξ`, `β`, bus challenges and factor words, are evaluated by
//! two typed bank slots away from their groups' forks ([`emit_table_term`] over routed cells) and
//! returned through a results table the groups read by an inverse map in group order.
//!
//! The routing, as data:
//! - each group's heavy list positions `(g, j)` own a fixed context slot in one block-wide context
//!   table (the row point and `ξ` at the member's height, the `β` powers, `λ, λ², λ³`, `z`, the `α`
//!   powers, the claim point, the padding product), written by the group's serial path;
//! - each group's factor words sit in one segment table, in native member order;
//! - bank slot `k`'s descriptor `(g, j, factor start, variant)`: its context at
//!   `(g·J + j)·CTX`, its factors at `seg_base[g] + start`, its variant equal to the slot's;
//! - its result is `(term, tag = g·J + j)`; group `g`'s member at `j` reads the slot its inverse
//!   map names and asserts the tag and the term equal to its own (in place) term.
//!
//! Native equality: the routed term equals the in-place one (`emit_table_term` at the group's own
//! wires, the production C phase's) for both occurrences, and each group's next challenge after
//! absorbing the factor words the bank read equals the one after its native factor values. Every
//! tamper (a dropped or duplicated member, a wrong ordinal, a cross-fork context, swapped factor
//! ranges, a changed variant) makes execution refuse.
//!
//! Slice 5a: the same slots also produce each member's share of its group's stacked opening. The
//! slot's column claims are its direct factor words ([`emit_direct_columns`]); its batched claim
//! share is `γ^ord0 · (S[a + w] − S[a])` over the prefix sums `S` of `γ^i · column_i`, and its
//! weight share a piece at a time is [`emit_run_weight`] times the low equality at the claim point.
//! A piece's polynomial, subcube start and width are descriptor data; its ordinal is derived
//! (`ord0` plus the widths before it) and the widths must cover the kind's columns exactly. Each
//! piece's result is routed into one of `MAXP` polynomial accumulators by its polynomial's bits.
//! Native equality: per polynomial, the in-place opening (the production [`emit_weight_at`] and the
//! claimed sum over every column) equals the group's light part plus the routed member share.
//!
//! Slice 5b: the member's height `n` is descriptor data. The slot range-checks it into
//! `[HLO, NCAP]` (a one-hot over the admitted heights, derived from `n`'s bits, must sum to one)
//! and pays for `NCAP`: its selectors are the one-hot sum of the selector at each admitted height,
//! `eq(ξ, r)` and the bus pair's row `eq` are products masked by the active bits `[n > i]`, the bus
//! statements read the claim's interaction coordinates alone, and the opening's high/low split
//! of `at` is a one-hot shift by `n` (the run weight over `NSTACK_MAX − HLO` high coordinates, the
//! ones above the member's stack zero).
//!
//! Slice 5c: the descriptor words are prover-supplied cells (an arena), not constants. The program
//! publishes them, and the verifier path ([`derived_descriptor`] over the admitted statement, then
//! [`check_counts`]) compares them word by word with its own derivation from the statement: the
//! group's heavy position and factor start, the kind's variant, the member's height and its pieces
//! from the group's stacked layout (`StackedLayout::build` over the statement's column heights).
//! A self-consistent program for another statement executes and is refused there.
#![allow(
    clippy::needless_range_loop,
    reason = "index loops mirror the spec and walk several arrays"
)]

use crate::tables::types::{FE, FEE};

use super::builder::Felt;
use super::builder::{Ext, LfmBuilder};
use super::compiler::{NUM_CHIPS, compile};
use super::executor::execute;
use super::route2_counts::check_counts;
use super::whir_batch::{
    PairWires, TablePairWires, TermContext, emit_direct_columns, emit_table_term,
    emit_table_term_at,
};
use super::whir_poly::{emit_challenge_powers, emit_eq_eval};
use super::whir_stacked::{ColumnClaim, emit_weight_at};
use super::whir_table::TableShape;
use super::whir_transcript::WhirTranscript;
use multilinear::stacking::StackedLayout;

/// The ECREC_W variant a bank slot is compiled for (a stand-in for the release AIR's identity).
const ECREC_VARIANT: u64 = 0xEC;

/// Heavy list positions a group (`J`) and groups (`G`) in the fixture.
const J: usize = 2;
const G: usize = 2;

/// Polynomials a group's stack may hold (a piece routes into one of them), pieces a slot's opening
/// carries (production needs three at 2^27; the fixture's small stacks need four), the tallest
/// stack the typed body is compiled for (a group's 2^27) (its `at` vectors are left-padded with
/// zeros to this length, so the high/low split depends on the member's height alone), and the
/// bits of a column's batching ordinal.
const MAXP: usize = 4;
const NP: usize = 4;
const NSTACK_MAX: usize = 27;
const ORD_BITS: usize = 16;
/// A slot's result cells: term, tag, `MAXP` weight shares, `MAXP` claimed shares.
const RES: usize = 2 + 2 * MAXP;
/// 5b: the typed body's lowest admitted height (ECREC_W's smallest observed), its capacity (the
/// kind's reference height), the bits that range-check a height,
/// and the run weight's high coordinates (at the lowest height).
const HLO: usize = 5;
const NCAP: usize = 11;
const NBITS: usize = 4;
const PFIX: usize = NSTACK_MAX - HLO;

struct Rng(u64);
impl Rng {
    fn felt(&mut self) -> FE {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        FE::from(self.0 >> 1)
    }
    fn ext(&mut self) -> FEE {
        FEE::new([self.felt(), self.felt(), self.felt()])
    }
}

/// One occurrence's group-side values: `n_max` coordinates of `r` and `ξ` (the member at height
/// `n`), the `β` powers, `λ`, the bus challenges, the claim point and the factor values.
struct OccValues {
    n_max: usize,
    r: Vec<FEE>,
    xi: Vec<FEE>,
    beta: FEE,
    lambda: FEE,
    z: FEE,
    alpha: FEE,
    claim: Vec<FEE>,
    factors: Vec<FEE>,
}

/// The same as wires of the group's fork.
struct OccWires {
    beta: Ext,
    alpha: Ext,
    r: Vec<Ext>,
    xi: Vec<Ext>,
    betas: Vec<Ext>,
    lambdas: [Ext; 3],
    z: Ext,
    alphas: Vec<Ext>,
    claim: (Vec<Ext>, Ext, Ext),
    factors: Vec<Ext>,
    padding: Option<Ext>,
}

/// One group's stacked opening around its ECREC_W member (slice 5a): the stack's variables, the
/// light columns' heights ahead of and after the member, the batching challenge `γ`, one opening
/// point a polynomial (each chain its own), and each light column's claim point and value.
struct OpenValues {
    n_stack: usize,
    before: Vec<usize>,
    after: Vec<usize>,
    gamma: FEE,
    at: Vec<Vec<FEE>>,
    light_points: Vec<Vec<FEE>>,
    light_values: Vec<FEE>,
}

impl OpenValues {
    fn new(
        rng: &mut Rng,
        n: usize,
        cols: usize,
        n_stack: usize,
        before: Vec<usize>,
        after: Vec<usize>,
    ) -> Self {
        let heights = heights_of(&before, n, cols, &after);
        let polys = StackedLayout::build(&heights, n_stack)
            .expect("layout")
            .num_polys();
        let lights: Vec<usize> = before.iter().chain(&after).copied().collect();
        Self {
            n_stack,
            gamma: rng.ext(),
            at: (0..polys)
                .map(|_| (0..n_stack).map(|_| rng.ext()).collect())
                .collect(),
            light_points: lights
                .iter()
                .map(|&h| (0..h).map(|_| rng.ext()).collect())
                .collect(),
            light_values: lights.iter().map(|_| rng.ext()).collect(),
            before,
            after,
        }
    }
}

/// A group's column heights in native order: the light columns ahead, the member's `cols` columns
/// at height `n`, the light columns after.
fn heights_of(before: &[usize], n: usize, cols: usize, after: &[usize]) -> Vec<usize> {
    before
        .iter()
        .copied()
        .chain(std::iter::repeat_n(n, cols))
        .chain(after.iter().copied())
        .collect()
}

/// The group's opening in place, and what its serial path hands the bank.
struct OpenWires {
    gamma: Ext,
    /// Each polynomial's `at`, left-padded with zeros to `NSTACK_MAX`; zeros for the polynomials
    /// the stack does not hold.
    at_ctx: Vec<Ext>,
    num_polys: usize,
    /// Per polynomial: the production weight over every column, the same with the member's
    /// columns left out (its claims at weight zero), the claimed sum over every column and over
    /// the light columns.
    native_w: Vec<Ext>,
    light_w: Vec<Ext>,
    native_c: Vec<Ext>,
    light_c: Vec<Ext>,
    /// The member's first column ordinal and its pieces (polynomial, subcube start, width), padded
    /// to `NP` with empty pieces.
    ord0: u64,
    pieces: [(u64, u64, u64); NP],
}

fn open_in_place(
    b: &mut LfmBuilder,
    shape: &TableShape<'_>,
    w: &OccWires,
    o: &OpenValues,
) -> OpenWires {
    let (n, cols) = (shape.num_vars, shape.num_columns);
    let heights = heights_of(&o.before, n, cols, &o.after);
    let layout = StackedLayout::build(&heights, o.n_stack).expect("layout");
    let pl = layout.placements();
    let ord0 = o.before.len();
    let member = emit_direct_columns(b, &shape.sources(), &w.factors, cols);
    let light_points: Vec<Vec<Ext>> = o
        .light_points
        .iter()
        .map(|pt| pt.iter().map(|x| b.ext_const(x)).collect())
        .collect();
    let light_values: Vec<Ext> = o.light_values.iter().map(|x| b.ext_const(x)).collect();
    let is_member = |c: usize| (ord0..ord0 + cols).contains(&c);
    let light_of = |c: usize| if c < ord0 { c } else { c - cols };
    let values: Vec<Ext> = (0..heights.len())
        .map(|c| {
            if is_member(c) {
                member[c - ord0]
            } else {
                light_values[light_of(c)]
            }
        })
        .collect();
    let points: Vec<&[Ext]> = (0..heights.len())
        .map(|c| {
            if is_member(c) {
                &w.r[..n]
            } else {
                light_points[light_of(c)].as_slice()
            }
        })
        .collect();
    let gamma = b.ext_const(&o.gamma);
    let powers = emit_challenge_powers(b, gamma, values.len());
    let zero = b.ext_const(&FEE::zero());
    let claims = |light_only: bool| -> Vec<ColumnClaim<'_>> {
        (0..values.len())
            .map(|c| ColumnClaim {
                point: points[c],
                weight: if light_only && is_member(c) {
                    zero
                } else {
                    powers[c]
                },
            })
            .collect()
    };
    let (full, light) = (claims(false), claims(true));
    let at: Vec<Vec<Ext>> =
        o.at.iter()
            .map(|v| v.iter().map(|x| b.ext_const(x)).collect())
            .collect();
    let np = layout.num_polys();
    assert!(
        np <= MAXP,
        "the fixture's stack fits the body's polynomials"
    );
    let fold = |b: &mut LfmBuilder, q: usize, light_only: bool| -> Ext {
        let mut acc = zero;
        for c in (0..values.len()).filter(|&c| pl[c].poly == q && !(light_only && is_member(c))) {
            acc = b.emul_add(powers[c], values[c], acc);
        }
        acc
    };
    let mut out = OpenWires {
        gamma,
        at_ctx: Vec::with_capacity(MAXP * NSTACK_MAX),
        num_polys: np,
        native_w: Vec::new(),
        light_w: Vec::new(),
        native_c: Vec::new(),
        light_c: Vec::new(),
        ord0: ord0 as u64,
        pieces: [(0, 0, 0); NP],
    };
    for (q, at_q) in at.iter().enumerate() {
        out.native_w
            .push(emit_weight_at(b, &layout, q, &full, at_q));
        out.light_w
            .push(emit_weight_at(b, &layout, q, &light, at_q));
        out.native_c.push(fold(b, q, false));
        out.light_c.push(fold(b, q, true));
    }
    // The member's run cut at polynomial boundaries.
    let (mut c, mut k) = (ord0, 0usize);
    while c < ord0 + cols {
        let mut e = c;
        while e < ord0 + cols && pl[e].poly == pl[c].poly {
            e += 1;
        }
        out.pieces[k] = (
            pl[c].poly as u64,
            (pl[c].offset >> n) as u64,
            (e - c) as u64,
        );
        k += 1;
        c = e;
    }
    let pad = NSTACK_MAX - o.n_stack;
    for q in 0..MAXP {
        let row = at.get(q);
        for i in 0..NSTACK_MAX {
            out.at_ctx.push(match row {
                Some(v) if i >= pad => v[i - pad],
                _ => zero,
            });
        }
    }
    out
}

fn powers(b: &mut LfmBuilder, x: FEE, n: usize) -> Vec<Ext> {
    let mut out = Vec::with_capacity(n);
    let mut p = FEE::one();
    for _ in 0..n {
        out.push(b.ext_const(&p));
        p *= x;
    }
    out
}

fn wires(b: &mut LfmBuilder, shape: &TableShape<'_>, v: &OccValues) -> OccWires {
    let n = shape.num_vars;
    let ext =
        |b: &mut LfmBuilder, xs: &[FEE]| xs.iter().map(|x| b.ext_const(x)).collect::<Vec<_>>();
    let r = ext(b, &v.r);
    let padding = (v.n_max > n).then(|| {
        let mut acc = r[n];
        for &x in &r[n + 1..] {
            acc = b.emul(acc, x);
        }
        acc
    });
    let l = b.ext_const(&v.lambda);
    let l2 = b.emul(l, l);
    let l3 = b.emul(l2, l);
    let zero = b.ext_const(&FEE::zero());
    OccWires {
        beta: b.ext_const(&v.beta),
        alpha: b.ext_const(&v.alpha),
        xi: ext(b, &v.xi),
        betas: powers(b, v.beta, shape.ir.num_roots()),
        lambdas: [l, l2, l3],
        z: b.ext_const(&v.z),
        alphas: powers(b, v.alpha, super::whir_bus::alpha_powers_read(shape.bus)),
        claim: (ext(b, &v.claim), zero, zero),
        factors: ext(b, &v.factors),
        r,
        padding,
    }
}

fn term_of(
    b: &mut LfmBuilder,
    shape: &TableShape<'_>,
    w: &OccWires,
    factors: &[Ext],
    padding: Option<Ext>,
) -> Ext {
    emit_table_term(
        b,
        shape,
        TablePairWires {
            global: Some(PairWires {
                claim: &w.claim,
                bus: shape.bus,
                z: w.z,
                alpha_powers: &w.alphas,
            }),
            local: None,
        },
        factors,
        &TermContext {
            r: &w.r,
            xi: &w.xi,
            betas: &w.betas,
            lambdas: w.lambdas,
            lambda4: None,
        },
        padding,
    )
}

/// A member's context cells, in the order a bank slot reads them: slice 4's C-phase context at
/// the body's capacity (`r` and `ξ` to `NCAP` coordinates, the claim point split into its
/// interaction coordinates and its row coordinates zero-padded to `NCAP`; `β` and `α` as scalars,
/// the slot forms their powers), then the group's `γ`
/// and its padded opening points (slice 5a).
fn context_cells(b: &mut LfmBuilder, n: usize, w: &OccWires, o: &OpenWires) -> Vec<Ext> {
    let one = b.ext_const(&FEE::one());
    let zero = b.ext_const(&FEE::zero());
    let pad = |v: &[Ext]| -> Vec<Ext> {
        (0..NCAP)
            .map(|i| v.get(i).copied().unwrap_or(zero))
            .collect()
    };
    let k = w.claim.0.len() - n;
    pad(&w.r)
        .into_iter()
        .chain(pad(&w.xi))
        .chain([w.beta])
        .chain(w.lambdas)
        .chain([w.z, w.alpha])
        .chain(w.claim.0[..k].iter().copied())
        .chain(pad(&w.claim.0[k..]))
        .chain([w.padding.unwrap_or(one), o.gamma])
        .chain(o.at_ctx.iter().copied())
        .collect()
}

/// `Π_i (1 + a_i·(eq(x_i, y_i) − 1))`: `eq(x[..n], y[..n])` under the active bits `a_i = [n > i]`.
fn emit_counted_eq(b: &mut LfmBuilder, x: &[Ext], y: &[Ext], act: &[Felt]) -> Ext {
    let one = b.ext_const(&FEE::one());
    let mut acc = one;
    for ((x, y), a) in x.iter().zip(y).zip(act) {
        let e = emit_eq_eval(b, &[*x], &[*y]);
        let m = b.esub(e, one);
        let f = b.emul_base(m, *a);
        let f = b.eadd(one, f);
        acc = b.emul(acc, f);
    }
    acc
}

/// Rows by chip of the instructions `from..to`.
fn rows_of(b: &LfmBuilder, from: usize, to: usize) -> Rows {
    let mut rows = [0usize; NUM_CHIPS];
    for i in &b.instrs()[from..to] {
        let (c, n) = super::compiler::chip_rows_of(i);
        rows[c] += n;
    }
    rows
}

/// Rows by chip.
pub(crate) type Rows = [usize; NUM_CHIPS];

/// What one execution of the fixture returns: the published descriptor words (5c), each slot's
/// rows by chip (everything its iteration emits: descriptor cells and range checks, context and
/// factor reads, the counted term, the opening) and the rows of one piece of its opening.
#[derive(Debug)]
struct RouteOut {
    published: Vec<u64>,
    slots: Vec<Rows>,
    piece: Rows,
}

use super::route2_open::emit_pow_bits;

/// The admitted statement's view of one group (5c): its stack, its ECREC_W member's heavy list
/// position, factor start and height, and the heights of the light columns ahead of and after it.
struct GroupStatement {
    n_stack: usize,
    pos: u64,
    factor_start: u64,
    n: usize,
    before: Vec<usize>,
    after: Vec<usize>,
}

/// The verifier's derivation of group `g`'s bank slot descriptor from the admitted statement, in
/// the order a slot publishes it: group, heavy position, variant, factor start, first column
/// ordinal, height, then `NP` pieces (polynomial, subcube start, width) from the group's own
/// stacked layout, empty pieces zero.
fn derived_descriptor(g: usize, st: &GroupStatement, cols: usize) -> Vec<u64> {
    let heights = heights_of(&st.before, st.n, cols, &st.after);
    let layout = StackedLayout::build(&heights, st.n_stack).expect("the statement's layout");
    let ord0 = st.before.len();
    let mut pieces: Vec<(u64, u64, u64)> = Vec::new();
    for place in &layout.placements()[ord0..ord0 + cols] {
        let start = (place.offset >> st.n) as u64;
        match pieces.last_mut() {
            Some(last) if last.0 == place.poly as u64 => last.2 += 1,
            _ => pieces.push((place.poly as u64, start, 1)),
        }
    }
    assert!(pieces.len() <= NP, "the statement fits the slot's pieces");
    pieces.resize(NP, (0, 0, 0));
    [
        g as u64,
        st.pos,
        ECREC_VARIANT,
        st.factor_start,
        ord0 as u64,
        st.n as u64,
    ]
    .into_iter()
    .chain(pieces.into_iter().flat_map(|(p, s, w)| [p, s, w]))
    .collect()
}

/// A bank slot's descriptor (statement-bound cells in the real program): the member's group,
/// heavy position, factor start and variant (slice 4), and its opening (slice 5a): the first
/// column's batching ordinal and the pieces (polynomial, subcube start, width).
#[derive(Clone, Copy, Debug)]
struct Desc {
    g: u64,
    j: u64,
    start: u64,
    variant: u64,
    ord0: u64,
    pieces: [(u64, u64, u64); NP],
    /// 5b: the member's height.
    n: u64,
}

/// What a test tampers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tamper {
    None,
    /// Slot 1 names slot 0's member: group 1's member has no slot.
    Duplicate,
    /// Slot 1 names nobody (an empty position): group 1's member is dropped.
    Dropped,
    /// Slot 0 names its group's other heavy position.
    WrongOrdinal,
    /// Slot 0 reads group 1's context under its own tag.
    CrossFork,
    /// Slot 0 reads its factors from the neighbouring member's range.
    SwappedRange,
    /// Slot 1's variant is not the slot's.
    Variant,
    /// Group 0's inverse map names slot 1.
    SwappedInverse,
    /// 5a: slot 0's columns claimed at the light columns' batching range (ordinal 0, not 7).
    ColumnRange,
    /// 5a: slot 0's first piece one subcube later.
    WeightStart,
    /// 5a: slot 0's first two pieces split one column off the polynomial boundary.
    PieceSplit,
    /// 5a: slot 1's first two pieces routed to each other's polynomial.
    PolySwap,
    /// 5a: slot 1's pieces cover one column fewer than the kind has.
    WidthShort,
    /// 5b: slot 1's height one less than its member's (still admitted by the body).
    ForgedHeight,
    /// 5b: slot 1's height one past the body's capacity.
    PastCapacity,
    /// 5b: slot 0's height one below the body's lowest.
    BelowFloor,
}

/// Build the two-group fixture's program under `tamper`; `Ok(())` when it executes.
#[allow(clippy::too_many_lines)]
fn route(
    shape: [&TableShape<'_>; 2],
    vals: &[OccValues; 2],
    opens: &[OpenValues; 2],
    tamper: Tamper,
) -> Result<RouteOut, String> {
    // A lean BLAKE3 program: the cap tables are lean tables (the transcripts compress).
    let mut b = LfmBuilder::new()
        .with_wrap_hash(super::edsl::WrapHash::Blake3)
        .with_b3_lean(true);
    assert_eq!(shape[0].num_columns, shape[1].num_columns, "one kind");
    let w: Vec<OccWires> = (0..2).map(|g| wires(&mut b, shape[g], &vals[g])).collect();
    // In place: each group's own term, as its fork's C phase computes it, and its opening.
    let in_place: Vec<Ext> = (0..2)
        .map(|g| term_of(&mut b, shape[g], &w[g], &w[g].factors, w[g].padding))
        .collect();
    let open: Vec<OpenWires> = (0..2)
        .map(|g| open_in_place(&mut b, shape[g], &w[g], &opens[g]))
        .collect();
    // The members: group 0's ECREC_W at heavy position 1, group 1's at 0 (different ordinals).
    let pos = [1u64, 0];
    // Context table: G·J fixed slots, empty ones zero.
    let ctx_len = context_cells(&mut b, shape[0].num_vars, &w[0], &open[0]).len();
    let zero = b.ext_const(&FEE::zero());
    let mut ctx_nodes = vec![zero.as_cell(); G * J * ctx_len];
    for g in 0..G {
        let cells = context_cells(&mut b, shape[g].num_vars, &w[g], &open[g]);
        assert_eq!(cells.len(), ctx_len);
        let at = (g * J + pos[g] as usize) * ctx_len;
        for (i, c) in cells.iter().enumerate() {
            ctx_nodes[at + i] = c.as_cell();
        }
    }
    let ctx = b.cap_table(&ctx_nodes);
    // Factor segments: each group's words in native member order, a light member before the
    // ECREC_W in group 0 and after it in group 1.
    let mut rng = Rng(0xFAC7);
    let light = 7usize;
    let fcount = w[0].factors.len();
    let mut seg = Vec::new();
    let mut seg_base = [0u64; G];
    let mut start = [0u64; G];
    for g in 0..G {
        seg_base[g] = seg.len() as u64;
        let filler: Vec<Ext> = (0..light).map(|_| b.ext_const(&rng.ext())).collect();
        if g == 0 {
            seg.extend(filler.iter().map(|c| c.as_cell()));
            start[g] = light as u64;
            seg.extend(w[g].factors.iter().map(|c| c.as_cell()));
        } else {
            start[g] = 0;
            seg.extend(w[g].factors.iter().map(|c| c.as_cell()));
            seg.extend(filler.iter().map(|c| c.as_cell()));
        }
    }
    let segt = b.cap_table(&seg);
    // The bank: one descriptor a slot, canonical (group, member) order.
    let mut desc: [Desc; 2] = std::array::from_fn(|g| Desc {
        g: g as u64,
        j: pos[g],
        start: start[g],
        variant: ECREC_VARIANT,
        ord0: open[g].ord0,
        pieces: open[g].pieces,
        n: shape[g].num_vars as u64,
    });
    let mut inverse = [0u64, 1];
    // Where each slot's context base points: its own member, unless `CrossFork`.
    let mut ctx_at = [(desc[0].g, desc[0].j), (desc[1].g, desc[1].j)];
    match tamper {
        Tamper::None => {}
        Tamper::Duplicate => {
            desc[1] = desc[0];
            ctx_at[1] = ctx_at[0];
        }
        Tamper::Dropped => {
            desc[1].j = 1 - desc[1].j;
            ctx_at[1].1 = desc[1].j;
        }
        Tamper::WrongOrdinal => {
            desc[0].j = 1 - desc[0].j;
            ctx_at[0].1 = desc[0].j;
        }
        Tamper::CrossFork => ctx_at[0] = (1, pos[1]),
        Tamper::SwappedRange => desc[0].start = 0,
        Tamper::Variant => desc[1].variant ^= 1,
        Tamper::SwappedInverse => inverse = [1, 0],
        Tamper::ColumnRange => {
            assert!(desc[0].ord0 > 0, "light columns ahead of the member");
            desc[0].ord0 = 0;
        }
        Tamper::WeightStart => desc[0].pieces[0].1 += 1,
        Tamper::PieceSplit => {
            desc[0].pieces[0].2 -= 1;
            desc[0].pieces[1].2 += 1;
        }
        Tamper::PolySwap => {
            let (p0, p1) = (desc[1].pieces[0].0, desc[1].pieces[1].0);
            assert_ne!(p0, p1, "two pieces in two polynomials");
            desc[1].pieces[0].0 = p1;
            desc[1].pieces[1].0 = p0;
        }
        Tamper::WidthShort => desc[1].pieces[1].2 -= 1,
        Tamper::ForgedHeight => desc[1].n -= 1,
        Tamper::PastCapacity => desc[1].n = NCAP as u64 + 1,
        Tamper::BelowFloor => desc[0].n = HLO as u64 - 1,
    }
    let felt = |b: &mut LfmBuilder, v: u64| b.felt_const(FE::from(v));
    // 5c: every descriptor word is a prover-supplied cell, published in order for the verifier.
    let arena = b.declare_arena(0);
    let mut words: Vec<u64> = Vec::new();
    let mut hint = |b: &mut LfmBuilder, v: u64| -> Felt {
        let f = b.hint_felt(arena, words.len() as u32);
        words.push(v);
        b.public(f.as_cell());
        f
    };
    let mut results = Vec::new();
    let mut slot_rows: Vec<Rows> = Vec::new();
    let mut piece_rows: Rows = [0; NUM_CHIPS];
    let mut bank_factors: Vec<Vec<Ext>> = Vec::new();
    for (k, d) in desc.iter().enumerate() {
        let mark_slot = b.instrs().len();
        let (g, j) = (hint(&mut b, d.g), hint(&mut b, d.j));
        let variant = hint(&mut b, d.variant);
        let st = hint(&mut b, d.start);
        let ord0 = hint(&mut b, d.ord0);
        let nc = hint(&mut b, d.n);
        let dp: Vec<(Felt, Felt, Felt)> = d
            .pieces
            .iter()
            .map(|&(p, s, w)| (hint(&mut b, p), hint(&mut b, s), hint(&mut b, w)))
            .collect();
        // Range checks: g < G, j < J (one bit each here).
        b.bit_dec(g, 1);
        b.bit_dec(j, 1);
        let want = felt(&mut b, ECREC_VARIANT);
        b.assert_eq(variant, want);
        // The context base (g·J + j)·CTX by bounded arithmetic, from the descriptor's own cells;
        // `CrossFork` swaps the group cell the base reads (not the tag).
        let (gc, jc) = if ctx_at[k] == (d.g, d.j) {
            (g, j)
        } else {
            (felt(&mut b, ctx_at[k].0), felt(&mut b, ctx_at[k].1))
        };
        let jj = felt(&mut b, J as u64);
        let slot = b.mul_add(gc, jj, jc);
        let len = felt(&mut b, ctx_len as u64);
        let base = b.mul(slot, len);
        let read = |b: &mut LfmBuilder, i: usize| -> Ext {
            let off = felt(b, i as u64);
            let idx = b.add(base, off);
            b.cap_read_at(ctx, idx).as_ext()
        };
        let mut i = 0usize;
        let mut take = |b: &mut LfmBuilder, m: usize| -> Vec<Ext> {
            let out = (i..i + m).map(|x| read(b, x)).collect();
            i += m;
            out
        };
        let r = take(&mut b, NCAP);
        let xi = take(&mut b, NCAP);
        let beta = take(&mut b, 1)[0];
        let l = take(&mut b, 3);
        let z = take(&mut b, 1)[0];
        let alpha = take(&mut b, 1)[0];
        let claim = take(
            &mut b,
            super::whir_bus::claim_point_vars(shape[0].bus.len(), 0),
        );
        let claim_row = take(&mut b, NCAP);
        let padding = take(&mut b, 1)[0];
        let gamma = take(&mut b, 1)[0];
        // The opening points are read a piece at a time, by the piece's polynomial.
        let at_off = i;
        i += MAXP * NSTACK_MAX;
        assert_eq!(i, ctx_len, "the slot reads its whole context");
        // Factors from the group's segment at the descriptor's start.
        // seg_base[g] = seg_base[0] + g·(seg_base[1] − seg_base[0]) (two groups).
        let sb = {
            let diff = felt(&mut b, seg_base[1] - seg_base[0]);
            let b0 = felt(&mut b, seg_base[0]);
            b.mul_add(g, diff, b0)
        };
        let first = b.add(sb, st);
        let factors: Vec<Ext> = (0..fcount)
            .map(|x| {
                let off = felt(&mut b, x as u64);
                let idx = b.add(first, off);
                b.cap_read_at(segt, idx).as_ext()
            })
            .collect();
        let betas = emit_challenge_powers(&mut b, beta, shape[0].ir.num_roots());
        let alphas = emit_challenge_powers(&mut b, alpha, w[0].alphas.len());
        let slot_w = OccWires {
            beta,
            alpha,
            r,
            xi,
            betas,
            lambdas: [l[0], l[1], l[2]],
            z,
            alphas,
            claim: (claim, zero, zero),
            factors: Vec::new(),
            padding: None,
        };
        let mark_term = b.instrs().len();
        // 5b: the height's one-hot over [HLO, NCAP] from its bits, and the active bits.
        let one_f = felt(&mut b, 1);
        let nb = b.bit_dec(nc, NBITS);
        let oh: Vec<Felt> = (HLO..=NCAP)
            .map(|h| {
                let mut acc = one_f;
                for (i, bit) in nb.iter().enumerate() {
                    let x = bit.as_felt();
                    let f = if (h >> i) & 1 == 1 {
                        x
                    } else {
                        b.sub(one_f, x)
                    };
                    acc = b.mul(acc, f);
                }
                acc
            })
            .collect();
        let mut admitted = oh[0];
        for &o in &oh[1..] {
            admitted = b.add(admitted, o);
        }
        b.assert_eq(admitted, one_f);
        let act: Vec<Felt> = (0..NCAP)
            .map(|i| {
                let live: Vec<Felt> = (HLO.max(i + 1)..=NCAP).map(|h| oh[h - HLO]).collect();
                let mut acc = live[0];
                for &o in &live[1..] {
                    acc = b.add(acc, o);
                }
                acc
            })
            .collect();
        let mut public: Vec<Ext> = shape[0]
            .ir
            .public_selectors()
            .iter()
            .map(|sel| {
                let mut acc = zero;
                for h in HLO..=NCAP {
                    let v = super::whir_table::emit_selector(&mut b, *sel, &slot_w.r[..h]);
                    let t = b.emul_base(v, oh[h - HLO]);
                    acc = b.eadd(acc, t);
                }
                acc
            })
            .collect();
        public.push(emit_counted_eq(&mut b, &slot_w.xi, &slot_w.r, &act));
        public.push(emit_counted_eq(&mut b, &claim_row, &slot_w.r, &act));
        let term = emit_table_term_at(
            &mut b,
            shape[0],
            TablePairWires {
                global: Some(PairWires {
                    claim: &slot_w.claim,
                    bus: shape[0].bus,
                    z: slot_w.z,
                    alpha_powers: &slot_w.alphas,
                }),
                local: None,
            },
            &factors,
            &TermContext {
                r: &slot_w.r,
                xi: &slot_w.xi,
                betas: &slot_w.betas,
                lambdas: slot_w.lambdas,
                lambda4: None,
            },
            &public,
            0,
            Some(padding),
        );
        let mark_open = b.instrs().len();
        let tag = b.mul_add(g, jj, j);
        results.push(term.as_cell());
        results.push(tag.as_cell());
        // 5a, the member's opening share. Column claims: the direct factor words; prefix sums
        // S[i] = Σ_{c < i} γ^c · column_c in one table.
        let columns =
            emit_direct_columns(&mut b, &shape[0].sources(), &factors, shape[0].num_columns);
        let pw = emit_challenge_powers(&mut b, gamma, columns.len());
        let mut acc = zero;
        let mut prefix = vec![zero.as_cell()];
        for (p, v) in pw.iter().zip(&columns) {
            acc = b.emul_add(*p, *v, acc);
            prefix.push(acc.as_cell());
        }
        let sums = b.cap_table(&prefix);
        let g0 = emit_pow_bits(&mut b, gamma, ord0, ORD_BITS);
        let nsm = felt(&mut b, NSTACK_MAX as u64);
        let at_base = {
            let off = felt(&mut b, at_off as u64);
            b.add(base, off)
        };
        let mut a = felt(&mut b, 0);
        let mut acc_w = [zero; MAXP];
        let mut acc_c = [zero; MAXP];
        for &(pc, sc, wc) in &dp {
            let mark_piece = b.instrs().len();
            let pb = b.bit_dec(pc, 2);
            let row = b.mul_add(pc, nsm, at_base);
            let at: Vec<Ext> = (0..NSTACK_MAX)
                .map(|x| {
                    let off = felt(&mut b, x as u64);
                    let idx = b.add(row, off);
                    b.cap_read_at(ctx, idx).as_ext()
                })
                .collect();
            // 5b: the split at NSTACK_MAX − n by the height's one-hot. High: `n − HLO` zeros, then
            // at[..NSTACK_MAX − n]; low: at[NSTACK_MAX − n + i] for i < n.
            let at_high: Vec<Ext> = (0..PFIX)
                .map(|x| {
                    let mut acc = zero;
                    for h in HLO..=NCAP {
                        if x >= h - HLO {
                            let t = b.emul_base(at[x - (h - HLO)], oh[h - HLO]);
                            acc = b.eadd(acc, t);
                        }
                    }
                    acc
                })
                .collect();
            let at_low: Vec<Ext> = (0..NCAP)
                .map(|x| {
                    let mut acc = zero;
                    for h in (HLO..=NCAP).filter(|&h| x < h) {
                        let t = b.emul_base(at[NSTACK_MAX - h + x], oh[h - HLO]);
                        acc = b.eadd(acc, t);
                    }
                    acc
                })
                .collect();
            let ordk = b.add(ord0, a);
            let run = emit_run_weight(&mut b, &at_high, gamma, sc, wc, ordk, ORD_BITS);
            let low = emit_counted_eq(&mut b, &slot_w.r, &at_low, &act);
            let wk = b.emul(run, low);
            let hi = b.add(a, wc);
            let s_hi = b.cap_read_at(sums, hi).as_ext();
            let s_lo = b.cap_read_at(sums, a).as_ext();
            let diff = b.esub(s_hi, s_lo);
            let ck = b.emul(g0, diff);
            let (b0, b1) = (pb[0].as_felt(), pb[1].as_felt());
            let n0 = b.sub(one_f, b0);
            let n1 = b.sub(one_f, b1);
            let sel = [b.mul(n0, n1), b.mul(b0, n1), b.mul(n0, b1), b.mul(b0, b1)];
            for q in 0..MAXP {
                let x = b.emul_base(wk, sel[q]);
                acc_w[q] = b.eadd(acc_w[q], x);
                let y = b.emul_base(ck, sel[q]);
                acc_c[q] = b.eadd(acc_c[q], y);
            }
            a = hi;
            piece_rows = rows_of(&b, mark_piece, b.instrs().len());
        }
        // The pieces cover the kind's columns exactly.
        let total = felt(&mut b, columns.len() as u64);
        b.assert_eq(a, total);
        results.extend(acc_w.iter().chain(&acc_c).map(Ext::as_cell));
        slot_rows.push(rows_of(&b, mark_slot, b.instrs().len()));
        if tamper == Tamper::None {
            println!(
                "R2K5 ROWS slot: routing {:?} | term {:?} | opening {:?}",
                rows_of(&b, mark_slot, mark_term),
                rows_of(&b, mark_term, mark_open),
                rows_of(&b, mark_open, b.instrs().len())
            );
        }
        bank_factors.push(factors);
    }
    let res = b.cap_table(&results);
    // Each group, in group order: its member's result by the inverse map, the tag its own.
    for g in 0..G {
        let inv = felt(&mut b, inverse[g]);
        let resn = felt(&mut b, RES as u64);
        let base = b.mul(inv, resn);
        let cell = |b: &mut LfmBuilder, k: usize| -> Ext {
            let off = felt(b, k as u64);
            let idx = b.add(base, off);
            b.cap_read_at(res, idx).as_ext()
        };
        let term = cell(&mut b, 0);
        let tag = cell(&mut b, 1);
        let own = felt(&mut b, g as u64 * J as u64 + pos[g]);
        b.assert_eq_ext(tag, own.as_ext());
        b.assert_eq_ext(term, in_place[g]);
        // 5a: per polynomial, the light part plus the routed share is the in-place opening.
        let o = &open[g];
        for q in 0..MAXP {
            let rw = cell(&mut b, 2 + q);
            let rc = cell(&mut b, 2 + MAXP + q);
            if q < o.num_polys {
                let sw = b.eadd(o.light_w[q], rw);
                b.assert_eq_ext(sw, o.native_w[q]);
                let sc = b.eadd(o.light_c[q], rc);
                b.assert_eq_ext(sc, o.native_c[q]);
            } else {
                b.assert_eq_ext(rw, zero);
                b.assert_eq_ext(rc, zero);
            }
        }
        // The following native challenge at the fork: the factor words the bank read are the ones
        // the group absorbed.
        let mut native = WhirTranscript::for_builder(&mut b);
        let mut routed = WhirTranscript::for_builder(&mut b);
        for (x, y) in w[g].factors.iter().zip(&bank_factors[inverse[g] as usize]) {
            native.absorb_ext(&mut b, *x);
            routed.absorb_ext(&mut b, *y);
        }
        let (cn, cr) = (native.sample_ext(&mut b), routed.sample_ext(&mut b));
        b.assert_eq_ext(cn, cr);
    }
    b.set_arena_len(arena, words.len() as u32);
    let program = compile(b.finish());
    let arena_words: Vec<_> = words
        .iter()
        .map(|&v| super::word::base_word(FE::from(v)))
        .collect();
    let exec = execute(&program, &[arena_words]).map_err(|e| format!("{e:?}"))?;
    Ok(RouteOut {
        published: exec
            .public_words
            .iter()
            .map(|(_, w)| {
                super::word::word_as_base(w)
                    .expect("a base word")
                    .canonical()
            })
            .collect(),
        slots: slot_rows,
        piece: piece_rows,
    })
}

#[test]
fn route2_kinds_one_typed_route_for_two_ecrec_w() {
    run_fixture(true);
}

/// One ECREC_W bank slot's marginal rows at production geometry (stack 2^27, heights 5..=11, three
/// pieces): the second slot of the honest 5/7 fixture (constants already interned by the first)
/// less one measured piece. What the bank pricing charges under `T2_K5`.
pub(crate) fn ecrec_w_slot_rows() -> Rows {
    run_fixture(false)
}

/// Build and run the fixture; `full` adds the 5/5 run, the forgeries and every tamper. Returns the
/// marginal slot rows of [`ecrec_w_slot_rows`].
#[allow(clippy::too_many_lines)]
fn run_fixture(full: bool) -> Rows {
    use crate::lfm::whir_block::Shapes;
    let (elf, st) = super::whir_block::words_tests::default_level_1_fixture_statement();
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let opts = super::proof::block_base_options_under(&format.zf);
    let frame = crate::block_whir::block_frame(st.view(), elf, &opts, &format).expect("frame");
    let refs = frame.airs.air_refs();
    let air = (0..refs.len())
        .find(|&a| crate::block_whir::slot_plan::kind_of(refs[a].name()) == "ECREC_W")
        .unwrap_or_else(|| {
            panic!(
                "the fixture states an ECREC_W: {:?}",
                refs.iter().map(|r| r.name()).collect::<Vec<_>>()
            )
        });
    // Heights of the kind: 5 for both members (slices 4 and 5a), then 5 and 7 (5b); 6 for 5c's
    // self-consistent forgery.
    let built: Vec<Shapes> = [5usize, 7, 6]
        .iter()
        .map(|&n| {
            let mut shapes = frame.shapes.clone();
            shapes[air].1 = n;
            Shapes::build(&refs, &shapes, &[air]).expect("shape")
        })
        .collect();
    let ts: Vec<_> = built.iter().map(Shapes::table_shapes).collect();
    let (s5, s7, s6) = (&ts[0][0], &ts[1][0], &ts[2][0]);
    let fcount = s5.kinds.iter().filter(|k| k.source().is_some()).count();
    let cols = s5.num_columns;
    let mut rng = Rng(0x5EED);
    // Group 0 at n_max = n (no padding), group 1 at n_max = n + 3: different λ, r, ξ, β, z, α.
    let mut occ = |n: usize, n_max: usize| OccValues {
        n_max,
        r: (0..n_max).map(|_| rng.ext()).collect(),
        xi: (0..n_max).map(|_| rng.ext()).collect(),
        beta: rng.ext(),
        lambda: rng.ext(),
        z: rng.ext(),
        alpha: rng.ext(),
        claim: (0..super::whir_bus::claim_point_vars(s5.bus.len(), n))
            .map(|_| rng.ext())
            .collect(),
        factors: (0..fcount).map(|_| rng.ext()).collect(),
    };
    let same = [occ(5, 5), occ(5, 8)];
    let mixed = [occ(5, 5), occ(7, 10)];
    let forged = [occ(5, 5), occ(6, 10)];
    // 5a: group 0 stacks at 2^14 with seven light columns of mixed heights ahead of the member
    // (four polynomials, the member in all four); group 1 at 2^15 with the member first and five
    // light columns after it (two polynomials). 5b: group 1's member at height 7 in a 2^16 stack
    // (four polynomials, no padding of its points).
    let group0 = || vec![4, 5, 3, 5, 5, 2, 5];
    let group1 = || vec![3, 6, 2, 6, 4];
    let opens_same = [
        OpenValues::new(&mut rng, 5, cols, 14, group0(), vec![]),
        OpenValues::new(&mut rng, 5, cols, 15, vec![], group1()),
    ];
    let opens_mixed = [
        OpenValues::new(&mut rng, 5, cols, 14, group0(), vec![]),
        OpenValues::new(&mut rng, 7, cols, 16, vec![], group1()),
    ];
    // 5c's self-consistent forgeries of the 5/7 statement: group 1's member at height 6 throughout,
    // and group 1's light columns ahead of its member.
    let opens_h6 = [
        OpenValues::new(&mut rng, 5, cols, 14, group0(), vec![]),
        OpenValues::new(&mut rng, 6, cols, 16, vec![], group1()),
    ];
    let opens_moved = [
        OpenValues::new(&mut rng, 5, cols, 14, group0(), vec![]),
        OpenValues::new(&mut rng, 7, cols, 16, group1(), vec![]),
    ];
    // The admitted statements, as the verifier sees them.
    let statement = |n1: usize| {
        [
            GroupStatement {
                n_stack: 14,
                pos: 1,
                factor_start: 7,
                n: 5,
                before: group0(),
                after: vec![],
            },
            GroupStatement {
                n_stack: if n1 == 5 { 15 } else { 16 },
                pos: 0,
                factor_start: 0,
                n: n1,
                before: vec![],
                after: group1(),
            },
        ]
    };
    let expected = |n1: usize| -> Vec<u64> {
        let st = statement(n1);
        (0..G)
            .flat_map(|g| derived_descriptor(g, &st[g], cols))
            .collect()
    };
    println!(
        "R2K4 ECREC_W at log 5: {cols} columns, {fcount} factors, {} roots, {} interactions, {} α powers",
        s5.ir.num_roots(),
        s5.bus.len(),
        super::whir_bus::alpha_powers_read(s5.bus)
    );
    for (name, sh, opens) in [
        ("5/5", [s5, s5], &opens_same),
        ("5/7", [s5, s7], &opens_mixed),
    ] {
        for (g, o) in opens.iter().enumerate() {
            let n = sh[g].num_vars;
            let layout = StackedLayout::build(&heights_of(&o.before, n, cols, &o.after), o.n_stack)
                .expect("layout");
            println!(
                "R2K5 {name} group {g}: member height {n}, n_stack {}, {} polynomials, ordinals {}..{}",
                o.n_stack,
                layout.num_polys(),
                o.before.len(),
                o.before.len() + cols
            );
        }
    }
    if full {
        let published = route([s5, s5], &same, &opens_same, Tamper::None)
            .expect("heights 5/5: both terms and both openings equal in place")
            .published;
        check_counts("bank descriptors", &published, &expected(5))
            .expect("5/5: the published descriptors are the statement's");
    }
    let honest = route([s5, s7], &mixed, &opens_mixed, Tamper::None)
        .expect("heights 5/7 through one body: both terms and both openings equal in place");
    let published = honest.published;
    let marginal: Rows = core::array::from_fn(|i| honest.slots[1][i] - honest.piece[i]);
    println!(
        "R2K5 ROWS a slot (NP {NP}, NCAP {NCAP}, NSTACK_MAX {NSTACK_MAX}): {:?} = {}; a piece {:?} = {}; marginal at {} pieces {marginal:?} = {}",
        honest.slots[1],
        honest.slots[1].iter().sum::<usize>(),
        honest.piece,
        honest.piece.iter().sum::<usize>(),
        NP - 1,
        marginal.iter().sum::<usize>()
    );
    if !full {
        return marginal;
    }
    check_counts("bank descriptors", &published, &expected(7))
        .expect("5/7: the published descriptors are the statement's");
    println!(
        "R2K5C published {} descriptor words, equal to the statement's derivation",
        published.len()
    );
    // 5c: a program self-consistent for another statement executes; the verifier path refuses it.
    for (name, sh, vals, opens) in [
        ("height 6 for 7", [s5, s6], &forged, &opens_h6),
        ("light columns moved ahead", [s5, s7], &mixed, &opens_moved),
    ] {
        let published = route(sh, vals, opens, Tamper::None)
            .expect("a self-consistent program executes")
            .published;
        let e = check_counts("bank descriptors", &published, &expected(7))
            .expect_err("the verifier path refuses descriptors the statement does not admit");
        println!("R2K5C forgery ({name}) executes, refused at the verifier: {e}");
    }
    // A single descriptor word off the statement (the honest program's words, slot 1's height).
    let mut one_off = expected(7);
    one_off[expected(7).len() / 2 + 5] -= 1;
    let e = check_counts("bank descriptors", &one_off, &expected(7)).expect_err("refused");
    println!("R2K5C one word off: {e}");
    for t in [
        Tamper::Duplicate,
        Tamper::Dropped,
        Tamper::WrongOrdinal,
        Tamper::CrossFork,
        Tamper::SwappedRange,
        Tamper::Variant,
        Tamper::SwappedInverse,
        Tamper::ColumnRange,
        Tamper::WeightStart,
        Tamper::PieceSplit,
        Tamper::PolySwap,
        Tamper::WidthShort,
        Tamper::ForgedHeight,
        Tamper::PastCapacity,
        Tamper::BelowFloor,
    ] {
        let e = route([s5, s7], &mixed, &opens_mixed, t).expect_err("a tampered route is refused");
        println!(
            "R2K5 {t:?} refused: {}",
            e.chars().take(160).collect::<String>()
        );
    }
    marginal
}

pub(crate) use super::route2_open::emit_run_weight;

/// The ten heavy kinds of the bank and each one's capacity (the kind's reference height,
/// `T2_BANK_REF` of the slot-plan census).
const HEAVY_CAPS: [(&str, usize); 10] = [
    ("KECCAK_RND", 16),
    ("ECREC_W", 11),
    ("ECDAS", 17),
    ("KECCAK_W", 17),
    ("BN254", 10),
    ("ECDAS_BN254", 17),
    ("FP254", 15),
    ("FP2_254", 18),
    ("FP381", 18),
    ("FP2_381", 18),
];

/// The lowest admitted height of the test's typed bodies (ECREC_W's [`HLO`]; a kind's real floor is
/// an entry constant, C1).
const HEAVY_LO: usize = 5;

/// One heavy kind's B6 check on `frame`'s release AIR `air` (see
/// [`every_heavy_kinds_term_at_a_data_height_is_the_legs_term`]); returns the summary line.
fn heavy_term_check(
    frame: &crate::block_whir::BlockFrame,
    air: usize,
    kind: &str,
    cap: usize,
) -> String {
    term_check_from(frame, air, kind, HEAVY_LO, cap)
}

/// [`heavy_term_check`] from a given lowest admitted height `lo` (0 for a one-row kind: HALT).
fn term_check_from(
    frame: &crate::block_whir::BlockFrame,
    air: usize,
    kind: &str,
    lo: usize,
    cap: usize,
) -> String {
    use super::route2_phase_c::{TermMutation, emit_term_at_height_with};
    use super::whir_block::Shapes;
    use super::word::{base_word, ext_word, word_as_ext};
    let refs = frame.airs.air_refs();
    let heights: Vec<usize> = {
        let mut h = vec![lo, lo + 1, (lo + cap) / 2, cap - 1, cap];
        h.dedup();
        h
    };
    let built: Vec<Shapes> = heights
        .iter()
        .chain([cap].iter())
        .map(|&n| {
            let mut shapes = frame.shapes.clone();
            shapes[air].1 = n;
            Shapes::build(&refs, &shapes, &[air]).unwrap_or_else(|e| panic!("{kind} at {n}: {e}"))
        })
        .collect();
    let ts: Vec<_> = built.iter().map(Shapes::table_shapes).collect();
    let at_cap = &ts[heights.len()][0];
    let k = super::whir_bus::claim_point_vars(at_cap.bus.len(), 0);
    let nf = at_cap.sources().len();
    let roots = at_cap.ir.num_roots();
    let selectors = at_cap.ir.public_selectors().len();
    let mut rng = Rng(0xB6 + cap as u64 + 131 * kind.len() as u64);
    let r: Vec<FEE> = (0..cap).map(|_| rng.ext()).collect();
    let xi: Vec<FEE> = (0..cap).map(|_| rng.ext()).collect();
    let row: Vec<FEE> = (0..cap).map(|_| rng.ext()).collect();
    let interaction: Vec<FEE> = (0..k).map(|_| rng.ext()).collect();
    let factors: Vec<FEE> = (0..nf).map(|_| rng.ext()).collect();
    let (lambda, beta, z, alpha, pad) = (rng.ext(), rng.ext(), rng.ext(), rng.ext(), rng.ext());
    let program = |mutation: TermMutation| {
        let mut b = LfmBuilder::new()
            .with_wrap_hash(super::edsl::WrapHash::Blake3)
            .with_b3_lean(true);
        let arena = b.declare_arena(2 * cap as u32);
        let unary: Vec<Felt> = (0..cap as u32).map(|i| b.hint_felt(arena, i)).collect();
        let claim_row: Vec<Ext> = (0..cap as u32)
            .map(|i| b.hint_word(arena, cap as u32 + i).as_ext())
            .collect();
        let ext = |b: &mut LfmBuilder, xs: &[FEE]| -> Vec<Ext> {
            xs.iter().map(|x| b.ext_const(x)).collect()
        };
        let rw = ext(&mut b, &r);
        let xw = ext(&mut b, &xi);
        let roww = ext(&mut b, &row);
        let iw = ext(&mut b, &interaction);
        let fw = ext(&mut b, &factors);
        let l = b.ext_const(&lambda);
        let l2 = b.emul(l, l);
        let l3 = b.emul(l2, l);
        let betas = powers(&mut b, beta, roots);
        let zw = b.ext_const(&z);
        let alphas = powers(
            &mut b,
            alpha,
            super::whir_bus::alpha_powers_read(at_cap.bus).max(1),
        );
        let padw = b.ext_const(&pad);
        let ctx = TermContext {
            r: &rw,
            xi: &xw,
            betas: &betas,
            lambdas: [l, l2, l3],
            lambda4: None,
        };
        let floor = b.felt_const(FE::one());
        let counted = emit_term_at_height_with(
            &mut b,
            at_cap,
            &unary,
            lo,
            &iw,
            &claim_row,
            zw,
            &alphas,
            &fw,
            &ctx,
            Some(padw),
            floor,
            mutation,
        );
        b.public(counted.as_cell());
        let zero = b.ext_const(&FEE::zero());
        for (i, &n) in heights.iter().enumerate() {
            let shape = &ts[i][0];
            assert_eq!(shape.num_vars, n);
            let full: Vec<Ext> = iw.iter().chain(&roww[..n]).copied().collect();
            let claim = (full, zero, zero);
            let native = emit_table_term(
                &mut b,
                shape,
                TablePairWires {
                    global: Some(PairWires {
                        claim: &claim,
                        bus: shape.bus,
                        z: zw,
                        alpha_powers: &alphas,
                    }),
                    local: None,
                },
                &fw,
                &ctx,
                Some(padw),
            );
            b.public(native.as_cell());
        }
        compile(b.finish())
    };
    let words = |n: usize| -> Vec<super::word::LfmWord> {
        (0..cap)
            .map(|i| base_word(FE::from(u64::from(n > i))))
            .chain((0..cap).map(|i| ext_word(&if i < n { row[i] } else { FEE::zero() })))
            .collect()
    };
    let run = |p: &super::compiler::LfmProgram, n: usize| -> Result<Vec<FEE>, String> {
        execute(p, &[words(n)])
            .map(|e| {
                e.public_words
                    .iter()
                    .map(|(_, w)| word_as_ext(w).expect("ext"))
                    .collect()
            })
            .map_err(|e| format!("{e:?}"))
    };
    let honest = program(TermMutation::Honest);
    for (i, &n) in heights.iter().enumerate() {
        let got = run(&honest, n).unwrap_or_else(|e| panic!("{kind} at {n}: {e}"));
        assert_ne!(got[0], FEE::zero(), "{kind} at {n}: a term");
        assert_eq!(got[0], got[1 + i], "{kind} at {n}: the leg's term");
    }
    if lo >= 1 {
        assert!(run(&honest, lo - 1).is_err(), "{kind}: below the floor");
    }
    let mut moved = Vec::new();
    for mutation in [
        TermMutation::FreeXiEq,
        TermMutation::FreeRowEq,
        TermMutation::OneHotUp,
    ] {
        let p = program(mutation);
        let differs = heights
            .iter()
            .enumerate()
            .any(|(i, &n)| run(&p, n).map_or(true, |got| got[0] != got[1 + i]));
        // `eq(ξ, r)` weighs the kind's constraint roots only: a kind without roots (HALT) has no
        // ξ term to move; the one-hot reaches the public selectors only.
        let reaches = match mutation {
            TermMutation::OneHotUp => selectors > 0,
            TermMutation::FreeXiEq => roots > 0,
            _ => true,
        };
        if reaches {
            assert!(differs, "{kind}: {mutation:?} is load-bearing");
        }
        moved.push((mutation, differs));
    }
    format!(
        "B6 HEAVY {kind}: cap {cap}, heights {heights:?}, k {k}, factors {nf}, roots {roots}, \
         selectors {selectors}, {} instructions (honest), mutants {moved:?}",
        honest.instrs.len()
    )
}

/// ★ Route 2, B6 for every heavy kind (kinds slice 5b in production form, the release AIRs): ONE
/// program a kind evaluates the C-phase term of a member whose height is data (unary cells) and
/// whose claim row point is data (`cap` cells, zero past the height), with
/// [`super::route2_phase_c::emit_term_at_height`] compiled at the kind's capacity; at every
/// tested height `n` in `HEAVY_LO..=cap` it equals the leg's [`emit_table_term`] at `n` (the
/// release AIR's layout at `n`, same challenges, claim, factors and padding). A height below the
/// floor has no execution. Load-bearing mutants, each a kind: the `ξ` and the row `eq` products
/// without their active bits give another term below the cap; the one-hot one height up gives
/// another term wherever the kind has a public selector. The level-1 fixture's frame states four
/// heavy kinds; [`route2_b6_every_heavy_kind_on_real_statements`] covers all ten.
#[test]
fn every_heavy_kinds_term_at_a_data_height_is_the_legs_term() {
    let (elf, st) = super::whir_block::words_tests::default_level_1_fixture_statement();
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let opts = super::proof::block_base_options_under(&format.zf);
    let frame = crate::block_whir::block_frame(st.view(), elf, &opts, &format).expect("frame");
    let refs = frame.airs.air_refs();
    let mut done = 0;
    for (kind, cap) in HEAVY_CAPS {
        if let Some(air) =
            (0..refs.len()).find(|&a| crate::block_whir::slot_plan::kind_of(refs[a].name()) == kind)
        {
            println!("{}", heavy_term_check(&frame, air, kind, cap));
            done += 1;
        }
    }
    assert!(done >= 4, "the fixture's heavy kinds");
}

/// Review R-ROUTE2-SHARES M2 (the lead's ruling for a one-row kind): HALT's term at `lo = 0`
/// (presence as the one-hot's top, no floor) equals the leg's term at heights 0, 1 and 2 (the
/// release AIR's layout at each), on the level-1 fixture's frame.
#[test]
fn halts_term_at_height_zero_is_the_legs_term() {
    let (elf, st) = super::whir_block::words_tests::default_level_1_fixture_statement();
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let opts = super::proof::block_base_options_under(&format.zf);
    let frame = crate::block_whir::block_frame(st.view(), elf, &opts, &format).expect("frame");
    let refs = frame.airs.air_refs();
    let air = (0..refs.len())
        .find(|&a| crate::block_whir::slot_plan::kind_of(refs[a].name()) == "HALT")
        .expect("a HALT table");
    // The fixture states HALT at its own height; the check rebuilds the release AIR's layout at
    // heights 0, 1 and 2 (0 is the release v0.3.1 statements' HALT: census, 51 of 51).
    println!(
        "HALT in the fixture at height {}: {}",
        frame.shapes[air].1,
        term_check_from(&frame, air, "HALT", 0, 2)
    );
}

/// [`every_heavy_kinds_term_at_a_data_height_is_the_legs_term`] for all ten heavy kinds, each on
/// the first real statement that states it (`CENSUS_ELF`, `CENSUS_FILES`: the v0.3.1 statements).
#[test]
#[ignore = "needs CENSUS_ELF and CENSUS_FILES (real statements)"]
fn route2_b6_every_heavy_kind_on_real_statements() {
    use crate::lfm::levels_file::BlockLevelsFile;
    let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let opts = super::proof::block_base_options_under(&format.zf);
    let mut left: Vec<(&str, usize)> = HEAVY_CAPS.to_vec();
    for path in std::env::var("CENSUS_FILES")
        .expect("CENSUS_FILES")
        .split(':')
    {
        if left.is_empty() {
            break;
        }
        let bytes = std::fs::read(path).expect("proof");
        let st = BlockLevelsFile::from_published(&bytes, None)
            .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
            .expect("decode")
            .1
            .statement;
        let frame = crate::block_whir::block_frame(st.view(), &elf, &opts, &format).expect("frame");
        let refs = frame.airs.air_refs();
        left.retain(|&(kind, cap)| {
            let found = frame
                .order
                .iter()
                .copied()
                .find(|&a| crate::block_whir::slot_plan::kind_of(refs[a].name()) == kind);
            match found {
                Some(air) => {
                    println!("{} ({path})", heavy_term_check(&frame, air, kind, cap));
                    false
                }
                None => true,
            }
        });
    }
    assert!(left.is_empty(), "heavy kinds no statement states: {left:?}");
}

/// The phase-C program shape of [`phase_c_factor_reads_come_from_the_one_stream_table`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FactorRead {
    /// Production: every slot's factor values from the group's stream table.
    Stream,
    /// Mutant twin: every slot's factor values hinted per slot (the stream still hashed).
    Hinted,
    /// Production reads without the height bound at the kind's capacity.
    NoCapBound,
}

/// ★ Review R-ROUTE2-ADMISSION condition 8 (phase C's factor reads at data shape; R-ROUTE2-8C-R2
/// piece 10's "ONE stream producer"): a tuple group of four typed slots (kind-major: A, B, B, C;
/// three release AIRs of the level-1 fixture, unshifted, distinct widths) whose member order
/// (height-descending: slot 1, slot 0, slot 2; slot 3 absent) is not its slot order. ONE program
/// at data shape: the partition walk over the presence / ordinal cells gives the count, the
/// carried absorb hashes the doubled stream and draws `γ`, each slot's factor values are read from
/// that SAME stream table at its ordinal ([`super::route2_phase_c::emit_slot_terms_from_stream`]),
/// its term evaluated at its data height and padded by the counted padding, and the rebuilt sum
/// weighs each member at its native index ([`super::route2_phase_c::emit_rebuilt_sum_member_rank`]).
/// Native: the leg's [`emit_table_term`] of each member at its own height with its own columns
/// and `Π_{n ≤ j < nv} r_j`, summed at `λ^{3k}` in member order; `γ` after both occurrences.
///
/// Refused: a slot's ordinal at another slot's columns (the walk); a stream cell changed in one
/// occurrence (either: the copy check); a slot above its kind's capacity; a present slot below
/// its floor. A cell changed in BOTH occurrences executes with `γ` and the sum both moved (the
/// values phase C reads are the values hashed). Mutants: `Hinted` (per-slot hinted factor values,
/// the stream still hashed) executes with the native `γ` and a moved sum; `NoCapBound` executes a
/// slot one above its capacity with a sum other than the native one at that height.
#[test]
fn phase_c_factor_reads_come_from_the_one_stream_table() {
    use super::route2_open::{
        CarriedMutation, EntryMutation, MemberOpenCells, emit_carried_absorb,
        emit_member_partition, emit_stream_table,
    };
    use super::route2_phase_c::{
        PhaseCSlot, RankMutation, SlotTermMutation, emit_rebuilt_sum_member_rank, emit_slot_term,
        emit_slot_terms_from_stream,
    };
    use super::whir_block::Shapes;
    use super::word::{LfmWord, base_word, ext_word, word_as_ext};
    const K: usize = 8;
    const S: usize = 4;
    const LO: usize = 5;
    let (elf, st) = super::whir_block::words_tests::default_level_1_fixture_statement();
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let opts = super::proof::block_base_options_under(&format.zf);
    let frame = crate::block_whir::block_frame(st.view(), elf, &opts, &format).expect("frame");
    let refs = frame.airs.air_refs();
    let build = |air: usize, n: usize| {
        let mut shapes = frame.shapes.clone();
        shapes[air].1 = n;
        Shapes::build(&refs, &shapes, &[air]).unwrap_or_else(|e| panic!("air {air} at {n}: {e}"))
    };
    // Three narrow unshifted kinds of distinct widths (A cap 7, B and C cap 8).
    let mut kinds: Vec<usize> = Vec::new();
    for a in 0..refs.len() {
        let w = frame.shapes[a].0;
        let kind = crate::block_whir::slot_plan::kind_of(refs[a].name());
        if !(2..=24).contains(&w)
            || kinds.iter().any(|&k| {
                frame.shapes[k].0 == w
                    || crate::block_whir::slot_plan::kind_of(refs[k].name()) == kind
            })
        {
            continue;
        }
        let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let s = build(a, K);
            let ts = s.table_shapes();
            let direct: Vec<_> = (0..ts[0].num_columns)
                .map(multilinear::claim_reduce::FactorSource::direct)
                .collect();
            ts[0].sources() == direct && ts[0].num_columns == w && !ts[0].bus.is_empty()
        }))
        .unwrap_or(false);
        if ok {
            kinds.push(a);
        }
        if kinds.len() == 3 {
            break;
        }
    }
    assert_eq!(
        kinds.len(),
        3,
        "three narrow unshifted kinds in the fixture"
    );
    let slot_air = [kinds[0], kinds[1], kinds[1], kinds[2]];
    let caps = [7usize, K, K, K];
    let widths: Vec<usize> = slot_air.iter().map(|&a| frame.shapes[a].0).collect();
    let nmax: usize = widths.iter().sum();
    let at_cap: Vec<Shapes<'_>> = (0..S).map(|s| build(slot_air[s], caps[s])).collect();
    let cap_shapes: Vec<_> = at_cap.iter().map(|s| s.table_shapes()).collect();
    let ks: Vec<usize> = cap_shapes
        .iter()
        .map(|t| super::whir_bus::claim_point_vars(t[0].bus.len(), 0))
        .collect();
    let roots = cap_shapes
        .iter()
        .map(|t| t[0].ir.num_roots())
        .max()
        .unwrap();
    let alphas_n = cap_shapes
        .iter()
        .map(|t| super::whir_bus::alpha_powers_read(t[0].bus).max(1))
        .max()
        .unwrap();
    let mut rng = Rng(0xC8);
    let r: Vec<FEE> = (0..K).map(|_| rng.ext()).collect();
    let xi: Vec<FEE> = (0..K).map(|_| rng.ext()).collect();
    let interaction: Vec<Vec<FEE>> = ks
        .iter()
        .map(|&k| (0..k).map(|_| rng.ext()).collect())
        .collect();
    let rows: Vec<Vec<FEE>> = (0..S)
        .map(|_| (0..K).map(|_| rng.ext()).collect())
        .collect();
    let stream_vals: Vec<FEE> = (0..nmax).map(|_| rng.ext()).collect();
    let (lambda, beta, z, alpha, seed) = (rng.ext(), rng.ext(), rng.ext(), rng.ext(), rng.ext());
    let hinted_base = 2 * S + S * K + 2 * S + K + 2 * nmax;
    let arena_len = hinted_base + nmax;

    // A statement of the group: each slot's presence and height, the walk in member order.
    #[derive(Clone)]
    struct Case {
        present: [u64; S],
        height: [usize; S],
        walk: [u64; S],
    }
    let honest = Case {
        present: [1, 1, 1, 0],
        height: [6, 8, 5, 0],
        walk: [1, 0, 2, 0],
    };
    let order_of = |c: &Case| -> Vec<usize> {
        let live = c.present.iter().filter(|&&p| p == 1).count();
        c.walk[..live].iter().map(|&s| s as usize).collect()
    };
    let ord0_of = |c: &Case| -> [u64; S] {
        let mut o = [0u64; S];
        let mut pos = 0u64;
        for s in order_of(c) {
            o[s] = pos;
            pos += widths[s] as u64;
        }
        o
    };
    let count_of = |c: &Case| -> usize { order_of(c).iter().map(|&s| widths[s]).sum() };
    let nv_of = |c: &Case| -> usize { *c.height.iter().max().unwrap() };
    let arena = |c: &Case, ord0: [u64; S]| -> Vec<LfmWord> {
        let cnt = count_of(c);
        let mut a: Vec<LfmWord> = Vec::with_capacity(arena_len);
        a.extend(c.present.iter().map(|&p| base_word(FE::from(p))));
        a.extend(ord0.iter().map(|&o| base_word(FE::from(o))));
        for s in 0..S {
            a.extend((0..K).map(|j| base_word(FE::from(u64::from(c.height[s] > j)))));
        }
        a.extend(c.walk.iter().map(|&w| base_word(FE::from(w))));
        let live = c.present.iter().filter(|&&p| p == 1).count();
        a.extend((0..S).map(|i| base_word(FE::from(u64::from(i < live)))));
        a.extend((0..K).map(|j| base_word(FE::from(u64::from(nv_of(c) > j)))));
        // The doubled stream: the member-ordered columns, their C-periodic extension over
        // [C, C + nmax), canonical zeros after.
        let doubled: Vec<FEE> = (0..2 * nmax)
            .map(|i| {
                if i < cnt {
                    stream_vals[i]
                } else if i < cnt + nmax {
                    stream_vals[(i - cnt) % cnt]
                } else {
                    FEE::zero()
                }
            })
            .collect();
        a.extend(doubled.iter().map(ext_word));
        // The mutant's per-slot factor values (each slot's own columns).
        for s in 0..S {
            for j in 0..widths[s] {
                let v = if c.present[s] == 1 {
                    stream_vals[ord0[s] as usize + j]
                } else {
                    FEE::zero()
                };
                a.push(ext_word(&v));
            }
        }
        assert_eq!(a.len(), arena_len);
        a
    };
    let prefix = |b: &mut LfmBuilder| -> WhirTranscript {
        let mut tr = WhirTranscript::for_builder(b);
        let x = b.ext_const(&seed);
        tr.absorb_ext(b, x);
        let _ = tr.sample_ext(b);
        tr
    };
    let program = |read: FactorRead| -> super::compiler::LfmProgram {
        let mut b = LfmBuilder::new()
            .with_wrap_hash(super::edsl::WrapHash::Blake3)
            .with_b3_lean(true);
        let ar = b.declare_arena(arena_len as u32);
        let mut at = 0u32;
        let mut felt = |b: &mut LfmBuilder| {
            at += 1;
            b.hint_felt(ar, at - 1)
        };
        let present: Vec<Felt> = (0..S).map(|_| felt(&mut b)).collect();
        let ord0: Vec<Felt> = (0..S).map(|_| felt(&mut b)).collect();
        let heights: Vec<Vec<Felt>> = (0..S)
            .map(|_| (0..K).map(|_| felt(&mut b)).collect())
            .collect();
        let walk: Vec<Felt> = (0..S).map(|_| felt(&mut b)).collect();
        let live: Vec<Felt> = (0..S).map(|_| felt(&mut b)).collect();
        let nv: Vec<Felt> = (0..K).map(|_| felt(&mut b)).collect();
        let doubled: Vec<Ext> = (0..2 * nmax).map(|_| Ext(felt(&mut b).0)).collect();
        let hinted: Vec<Vec<Ext>> = widths
            .iter()
            .map(|&w| (0..w).map(|_| Ext(felt(&mut b).0)).collect())
            .collect();
        let cells: Vec<MemberOpenCells> = (0..S)
            .map(|s| MemberOpenCells {
                present: present[s],
                ord0: ord0[s],
                pieces: Vec::new(),
            })
            .collect();
        let open: Vec<(&MemberOpenCells, usize)> =
            cells.iter().zip(widths.iter().copied()).collect();
        let count = emit_member_partition(&mut b, &open, &walk, &live, EntryMutation::Honest);
        b.public(count.as_cell());
        let stream = emit_stream_table(&mut b, &doubled);
        let mut tr = prefix(&mut b);
        let gamma = emit_carried_absorb(&mut b, &mut tr, &stream, count, CarriedMutation::Honest);
        b.public(gamma.as_cell());
        let consts = |b: &mut LfmBuilder, xs: &[FEE]| -> Vec<Ext> {
            xs.iter().map(|x| b.ext_const(x)).collect()
        };
        let rw = consts(&mut b, &r);
        let xw = consts(&mut b, &xi);
        let iw: Vec<Vec<Ext>> = interaction.iter().map(|x| consts(&mut b, x)).collect();
        let rowsw: Vec<Vec<Ext>> = (0..S)
            .map(|s| consts(&mut b, &rows[s][..caps[s]]))
            .collect();
        let l = b.ext_const(&lambda);
        let l2 = b.emul(l, l);
        let l3 = b.emul(l2, l);
        let betas = powers(&mut b, beta, roots);
        let zw = b.ext_const(&z);
        let alphas = powers(&mut b, alpha, alphas_n);
        let ctx = TermContext {
            r: &rw,
            xi: &xw,
            betas: &betas,
            lambdas: [l, l2, l3],
            lambda4: None,
        };
        let slots: Vec<PhaseCSlot<'_, '_>> = (0..S)
            .map(|s| PhaseCSlot {
                shape: &cap_shapes[s][0],
                lo: LO,
                present: present[s],
                ord0: ord0[s],
                height: &heights[s],
                interaction: &iw[s],
                claim_row: &rowsw[s],
                pairs: None,
                extras: None,
            })
            .collect();
        let terms: Vec<Ext> = match read {
            FactorRead::Stream => {
                emit_slot_terms_from_stream(&mut b, &stream, &slots, &nv, zw, &alphas, &ctx)
            }
            FactorRead::Hinted | FactorRead::NoCapBound => slots
                .iter()
                .enumerate()
                .map(|(s, slot)| {
                    let (values, m) = if read == FactorRead::Hinted {
                        (hinted[s].clone(), SlotTermMutation::Honest)
                    } else {
                        let v = super::route2_open::emit_member_columns(
                            &mut b,
                            &stream,
                            slot.present,
                            slot.ord0,
                            widths[s],
                        );
                        (v, SlotTermMutation::NoCapBound)
                    };
                    emit_slot_term(&mut b, slot, &values, &nv, zw, &alphas, &ctx, m)
                })
                .collect(),
        };
        let sum = emit_rebuilt_sum_member_rank(
            &mut b,
            l,
            false,
            &terms,
            &walk,
            &live,
            RankMutation::Honest,
        );
        b.public(sum.as_cell());
        compile(b.finish())
    };
    // The leg's terms at each member's own height and columns, in member order, and the native
    // γ after both occurrences.
    let native = |c: &Case| -> (FEE, FEE) {
        let ord0 = ord0_of(c);
        let order = order_of(c);
        let nv = nv_of(c);
        let built: Vec<Shapes<'_>> = order
            .iter()
            .map(|&s| build(slot_air[s], c.height[s]))
            .collect();
        let shapes: Vec<_> = built.iter().map(|s| s.table_shapes()).collect();
        let mut b = LfmBuilder::new()
            .with_wrap_hash(super::edsl::WrapHash::Blake3)
            .with_b3_lean(true);
        let consts = |b: &mut LfmBuilder, xs: &[FEE]| -> Vec<Ext> {
            xs.iter().map(|x| b.ext_const(x)).collect()
        };
        let cnt = count_of(c);
        let vals = consts(&mut b, &stream_vals[..cnt]);
        let mut tr = prefix(&mut b);
        for v in vals.iter().chain(&vals) {
            tr.absorb_ext(&mut b, *v);
        }
        let gamma = tr.sample_ext(&mut b);
        b.public(gamma.as_cell());
        let rw = consts(&mut b, &r);
        let xw = consts(&mut b, &xi);
        let l = b.ext_const(&lambda);
        let l2 = b.emul(l, l);
        let l3 = b.emul(l2, l);
        let betas = powers(&mut b, beta, roots);
        let zw = b.ext_const(&z);
        let alphas = powers(&mut b, alpha, alphas_n);
        let ctx = TermContext {
            r: &rw,
            xi: &xw,
            betas: &betas,
            lambdas: [l, l2, l3],
            lambda4: None,
        };
        let zero = b.ext_const(&FEE::zero());
        for (k, &s) in order.iter().enumerate() {
            let shape = &shapes[k][0];
            let n = c.height[s];
            assert_eq!(shape.num_vars, n);
            let point: Vec<FEE> = interaction[s]
                .iter()
                .chain(&rows[s][..n])
                .copied()
                .collect();
            let claim = (consts(&mut b, &point), zero, zero);
            let fv = &vals[ord0[s] as usize..ord0[s] as usize + widths[s]];
            let pad: FEE = (n..nv).map(|j| r[j]).fold(FEE::one(), |a, x| a * x);
            let padw = b.ext_const(&pad);
            let term = emit_table_term(
                &mut b,
                shape,
                TablePairWires {
                    global: Some(PairWires {
                        claim: &claim,
                        bus: shape.bus,
                        z: zw,
                        alpha_powers: &alphas,
                    }),
                    local: None,
                },
                fv,
                &ctx,
                Some(padw),
            );
            b.public(term.as_cell());
        }
        let e = execute(&compile(b.finish()), &[]).expect("native executes");
        let words: Vec<FEE> = e
            .public_words
            .iter()
            .map(|(_, w)| word_as_ext(w).expect("ext"))
            .collect();
        let stride = lambda * lambda * lambda;
        let mut sum = FEE::zero();
        let mut w = FEE::one();
        for t in &words[1..] {
            sum += w * *t;
            w *= stride;
        }
        (words[0], sum)
    };
    let run =
        |p: &super::compiler::LfmProgram, a: Vec<LfmWord>| -> Result<(FE, FEE, FEE), String> {
            let e = execute(p, &[a]).map_err(|e| format!("{e:?}"))?;
            let count = e.public_words[0].1[0];
            let gamma = word_as_ext(&e.public_words[1].1).expect("ext");
            let sum = word_as_ext(&e.public_words[2].1).expect("ext");
            Ok((count, gamma, sum))
        };
    let stream_p = program(FactorRead::Stream);
    let (want_gamma, want_sum) = native(&honest);
    let ord0 = ord0_of(&honest);
    let cnt = count_of(&honest);
    let (count, gamma, sum) = run(&stream_p, arena(&honest, ord0)).expect("honest executes");
    assert_eq!(count, FE::from(cnt as u64), "the present widths");
    assert_eq!(gamma, want_gamma, "γ: the native carried entry");
    assert_eq!(
        sum, want_sum,
        "the rebuilt sum: the native one at the members' indices"
    );
    println!(
        "R2C8 kinds {:?} widths {widths:?} count {cnt} nmax {nmax}: {} instructions",
        slot_air.map(|a| refs[a].name()),
        stream_p.instrs.len()
    );

    // Refused: slot 0 reading slot 1's columns (ordinal 0).
    let mut o = ord0;
    o[0] = ord0[1];
    assert!(
        run(&stream_p, arena(&honest, o)).is_err(),
        "a slot at another slot's columns"
    );
    // Refused: a cell of slot 0's range changed in one occurrence (either).
    let j0 = ord0[0] as usize + 1;
    let ptr_doubled = 2 * S + S * K + 2 * S + K;
    for at in [j0, cnt + j0] {
        let mut a = arena(&honest, ord0);
        a[ptr_doubled + at] = ext_word(&(stream_vals[j0] + FEE::one()));
        assert!(
            run(&stream_p, a).is_err(),
            "a stream cell changed in one occurrence ({at})"
        );
    }
    // Every occurrence (the cell and its C-periodic copies below C + nmax): executes, γ and the
    // sum both move.
    let mut a = arena(&honest, ord0);
    for at in (j0..cnt + nmax).step_by(cnt) {
        a[ptr_doubled + at] = ext_word(&(stream_vals[j0] + FEE::one()));
    }
    let (_, g2, s2) = run(&stream_p, a).expect("a consistent stream executes");
    assert!(
        g2 != want_gamma && s2 != want_sum,
        "the values phase C reads are the values hashed"
    );
    // Refused: a present slot below its floor; slot 0 above its kind's capacity 7.
    let mut low = honest.clone();
    low.height[2] = LO - 1;
    assert!(
        run(&stream_p, arena(&low, ord0)).is_err(),
        "a present slot below its floor"
    );
    let mut tall = honest.clone();
    tall.height[0] = 8;
    assert!(
        run(&stream_p, arena(&tall, ord0)).is_err(),
        "a slot above its kind's capacity"
    );
    // Mutant NoCapBound: executes the tall slot with a sum other than the native one at 8.
    let nocap = program(FactorRead::NoCapBound);
    let (_, _, s_tall) = run(&nocap, arena(&tall, ord0)).expect("NoCapBound executes");
    let (_, want_tall) = native(&tall);
    assert_ne!(s_tall, want_tall, "NoCapBound: a wrong execution");
    assert_eq!(
        run(&nocap, arena(&honest, ord0))
            .expect("NoCapBound honest")
            .2,
        want_sum,
        "NoCapBound is the production program below the capacity"
    );
    // Mutant Hinted: the twin executes the honest data; with one slot's factor value changed
    // (stream untouched) it executes with the native γ and a moved sum.
    let hinted = program(FactorRead::Hinted);
    let (_, gh, sh) = run(&hinted, arena(&honest, ord0)).expect("Hinted executes");
    assert_eq!((gh, sh), (want_gamma, want_sum), "the twin on honest data");
    let mut a = arena(&honest, ord0);
    a[hinted_base + 1] = ext_word(&(stream_vals[ord0[0] as usize + 1] + FEE::one()));
    let (_, gh, sh) = run(&hinted, a).expect("Hinted executes a changed factor");
    assert_eq!(gh, want_gamma, "Hinted: the stream hashed unchanged");
    assert_ne!(sh, want_sum, "Hinted: a successful wrong execution");
}

/// Review R-ROUTE2-SLOTS M2 (the slot iteration's minimum evidence on the laptop): phase C's typed
/// terms ([`super::route2_phase_c::emit_typed_terms`]) over a SLOT LIST with an ABSENT slot before a
/// present one, a member order different from slot order and the descriptor-style cells by
/// position, rank and walk hinted: the rebuilt sum is the native one over the present tables
/// (the leg's terms at their own heights and columns), for the full list (4 positions, slot 0
/// absent) and for the present-only list (3 positions); junk in the absent slot's height cells
/// changes nothing (only live steps are read); a live step on the absent slot is refused (the
/// partition: a live step visits a present slot); the absent slot's rank nonzero is refused (the
/// rank binding).
#[test]
fn typed_terms_over_a_slot_list_with_an_absent_slot_are_the_native_sum() {
    use super::route2_descriptor::SlotCells;
    use super::route2_open::emit_stream_table;
    use super::route2_phase_c::{GroupCells, TypedPhaseC, emit_typed_terms};
    use super::route2_routing::{MemberClaim, RoutedMember};
    use super::whir_block::Shapes;
    use super::word::{LfmWord, base_word, ext_word, word_as_ext};
    const K: usize = 8;
    const LO: usize = 5;
    let (elf, st) = super::whir_block::words_tests::default_level_1_fixture_statement();
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let opts = super::proof::block_base_options_under(&format.zf);
    let frame = crate::block_whir::block_frame(st.view(), elf, &opts, &format).expect("frame");
    let refs = frame.airs.air_refs();
    let build = |air: usize, n: usize| {
        let mut shapes = frame.shapes.clone();
        shapes[air].1 = n;
        Shapes::build(&refs, &shapes, &[air]).unwrap_or_else(|e| panic!("air {air} at {n}: {e}"))
    };
    // Two narrow unshifted kinds of distinct widths (as the stream-table test picks them).
    let mut kinds: Vec<usize> = Vec::new();
    for a in 0..refs.len() {
        let w = frame.shapes[a].0;
        let kind = crate::block_whir::slot_plan::kind_of(refs[a].name());
        if !(2..=24).contains(&w)
            || kinds.iter().any(|&k| {
                frame.shapes[k].0 == w
                    || crate::block_whir::slot_plan::kind_of(refs[k].name()) == kind
            })
        {
            continue;
        }
        let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let s = build(a, K);
            let ts = s.table_shapes();
            let direct: Vec<_> = (0..ts[0].num_columns)
                .map(multilinear::claim_reduce::FactorSource::direct)
                .collect();
            ts[0].sources() == direct && !ts[0].bus.is_empty()
        }))
        .unwrap_or(false);
        if ok {
            kinds.push(a);
        }
        if kinds.len() == 2 {
            break;
        }
    }
    assert_eq!(kinds.len(), 2, "two narrow unshifted kinds in the fixture");
    // Slots (record order): 0 = A (ABSENT), 1 = A, 2 = B, 3 = B. Members (tables) in member order
    // visit slots 2, 1, 3 (member order != slot order; the absent slot before present ones).
    const S: usize = 4;
    let slot_air = [kinds[0], kinds[0], kinds[1], kinds[1]];
    let present = [0u64, 1, 1, 1];
    let height = [0usize, 6, 8, 5];
    let member_slots = [2usize, 1, 3];
    let _n = member_slots.len();
    let widths: Vec<usize> = slot_air.iter().map(|&a| frame.shapes[a].0).collect();
    let at_cap: Vec<Shapes<'_>> = (0..S).map(|s| build(slot_air[s], K)).collect();
    let cap_shapes: Vec<_> = at_cap
        .iter()
        .map(|s| s.table_shapes().swap_remove(0))
        .collect();
    let own: Vec<Shapes<'_>> = member_slots
        .iter()
        .map(|&s| build(slot_air[s], height[s]))
        .collect();
    let own_shapes: Vec<_> = own
        .iter()
        .map(|s| s.table_shapes().swap_remove(0))
        .collect();
    let ks: Vec<usize> = cap_shapes
        .iter()
        .map(|t| super::whir_bus::claim_point_vars(t.bus.len(), 0))
        .collect();
    let roots = cap_shapes.iter().map(|t| t.ir.num_roots()).max().unwrap();
    let alphas_n = cap_shapes
        .iter()
        .map(|t| super::whir_bus::alpha_powers_read(t.bus).max(1))
        .max()
        .unwrap();
    let mut rng = Rng(0x5107);
    let r: Vec<FEE> = (0..K).map(|_| rng.ext()).collect();
    let xi: Vec<FEE> = (0..K).map(|_| rng.ext()).collect();
    let interaction: Vec<Vec<FEE>> = ks
        .iter()
        .map(|&k| (0..k).map(|_| rng.ext()).collect())
        .collect();
    let rows: Vec<Vec<FEE>> = (0..S)
        .map(|_| (0..K).map(|_| rng.ext()).collect())
        .collect();
    let cnt: usize = member_slots.iter().map(|&s| widths[s]).sum();
    let stream_vals: Vec<FEE> = (0..cnt).map(|_| rng.ext()).collect();
    let (lambda, beta, z, alpha) = (rng.ext(), rng.ext(), rng.ext(), rng.ext());
    let mut ord0 = [0u64; S];
    {
        let mut pos = 0u64;
        for &s in &member_slots {
            ord0[s] = pos;
            pos += widths[s] as u64;
        }
    }
    let nv = *height.iter().max().unwrap();
    // The arena: per position presence, ord0, unary heights (K), rank; the walk and live (S);
    // nv (K); the doubled stream (2·cnt).
    #[derive(Clone)]
    struct Case {
        heights: [[u64; K]; S],
        walk: [u64; S],
        live: [u64; S],
        rank: [u64; S],
    }
    let honest = {
        let mut heights = [[0u64; K]; S];
        for s in 0..S {
            for j in 0..K {
                heights[s][j] = u64::from(height[s] > j);
            }
        }
        // Members visit 2, 1, 3; then the dead step on the absent slot 0.
        Case {
            heights,
            walk: [2, 1, 3, 0],
            live: [1, 1, 1, 0],
            rank: [0, 1, 0, 2],
        }
    };
    let program = |list: &[usize]| -> (super::compiler::LfmProgram, usize) {
        let ns = list.len();
        let mut b = LfmBuilder::new()
            .with_wrap_hash(super::edsl::WrapHash::Blake3)
            .with_b3_lean(true);
        let words = S * (3 + K) + 2 * S + K + 2 * cnt;
        let ar = b.declare_arena(words as u32);
        let mut at = 0u32;
        let mut felt = |b: &mut LfmBuilder| {
            at += 1;
            b.hint_felt(ar, at - 1)
        };
        let mut slots_c: Vec<SlotCells> = Vec::new();
        let mut ord0_c = Vec::new();
        let mut rank_c = Vec::new();
        for _ in 0..S {
            let presence = felt(&mut b);
            let o = felt(&mut b);
            let unary: Vec<Felt> = (0..K).map(|_| felt(&mut b)).collect();
            let rk = felt(&mut b);
            let zero = b.felt_const(FE::zero());
            slots_c.push(SlotCells {
                presence,
                height: zero,
                unary,
                offset: zero,
                aux: zero,
            });
            ord0_c.push(o);
            rank_c.push(rk);
        }
        let walk_all: Vec<Felt> = (0..S).map(|_| felt(&mut b)).collect();
        let live_all: Vec<Felt> = (0..S).map(|_| felt(&mut b)).collect();
        let nv_c: Vec<Felt> = (0..K).map(|_| felt(&mut b)).collect();
        let doubled: Vec<Ext> = (0..2 * cnt).map(|_| Ext(felt(&mut b).0)).collect();
        let stream = emit_stream_table(&mut b, &doubled);
        // The list's view of the cells: positions `list` of the class range.
        let pos_of = |s: usize| list.iter().position(|&x| x == s).expect("a listed slot");
        let slot: Vec<usize> = member_slots.iter().map(|&s| pos_of(s)).collect();
        // Walk / live / rank by list position (the dead step only when the absent slot is listed).
        let (walk, live, rank): (Vec<Felt>, Vec<Felt>, Vec<Felt>) = if ns == S {
            (walk_all.clone(), live_all.clone(), rank_c.clone())
        } else {
            let w: Vec<Felt> = member_slots
                .iter()
                .map(|&s| b.felt_const(FE::from(pos_of(s) as u64)))
                .collect();
            (
                w,
                live_all[..ns].to_vec(),
                list.iter().map(|&s| rank_c[s]).collect(),
            )
        };
        let consts = |b: &mut LfmBuilder, xs: &[FEE]| -> Vec<Ext> {
            xs.iter().map(|x| b.ext_const(x)).collect()
        };
        let zero_f = b.felt_const(FE::zero());
        let members: Vec<RoutedMember> = member_slots
            .iter()
            .map(|&s| RoutedMember {
                present: b.felt_const(FE::one()),
                slot: b.felt_const(FE::from(10 + s as u64)),
                chunks: vec![b.felt_const(FE::one())],
                leaf_at: vec![zero_f],
                draw_at: Vec::new(),
            })
            .collect();
        let claims: Vec<MemberClaim> = member_slots
            .iter()
            .map(|&s| {
                let point: Vec<FEE> = interaction[s]
                    .iter()
                    .chain(&rows[s][..K])
                    .copied()
                    .collect();
                let zero = b.ext_const(&FEE::zero());
                MemberClaim {
                    combine: Vec::new(),
                    point: consts(&mut b, &point),
                    p: zero,
                    q: zero,
                }
            })
            .collect();
        let cap_list: Vec<_> = list
            .iter()
            .map(|&s| at_cap[s].table_shapes().swap_remove(0))
            .collect();
        let lo = vec![LO; ns];
        let positions: Vec<usize> = list.to_vec();
        let records: Vec<usize> = list.iter().map(|&s| 10 + s).collect();
        let gmark = vec![true; ns];
        let lmark = vec![false; ns];
        let class_bus: Vec<(
            Vec<super::route2_phase_c::BusShape>,
            Vec<super::route2_phase_c::BusShape>,
        )> = (0..ns).map(|_| (Vec::new(), Vec::new())).collect();
        let ty = TypedPhaseC {
            cap_shapes: &cap_list,
            lo: &lo,
            gmark: &gmark,
            lmark: &lmark,
            class_bus: &class_bus,
            stream: &stream,
            slot: &slot,
            positions: &positions,
            rank: Some(&rank),
            walk: Some((&walk, &live)),
            records: &records,
            cpu: None,
            legs: None,
        };
        let kinds_s: Vec<&str> = (0..S).map(|_| "X").collect();
        let table_slot: Vec<usize> = member_slots.to_vec();
        let ord0_t: Vec<Felt> = member_slots.iter().map(|&s| ord0_c[s]).collect();
        let cells = GroupCells {
            slots: &slots_c,
            kinds: &kinds_s,
            table_slot: &table_slot,
            ord0: &ord0_t,
            ord0_all: &ord0_c,
        };
        let heights_t: Vec<Vec<Felt>> = member_slots
            .iter()
            .map(|&s| slots_c[s].unary.clone())
            .collect();
        let presence_t: Vec<Felt> = member_slots.iter().map(|&s| slots_c[s].presence).collect();
        let rw = consts(&mut b, &r);
        let xw = consts(&mut b, &xi);
        let l = b.ext_const(&lambda);
        let l2 = b.emul(l, l);
        let l3 = b.emul(l2, l);
        let betas = powers(&mut b, beta, roots);
        let zw = b.ext_const(&z);
        let alphas = powers(&mut b, alpha, alphas_n);
        let ctx = TermContext {
            r: &rw,
            xi: &xw,
            betas: &betas,
            lambdas: [l, l2, l3],
            lambda4: None,
        };
        let (_, rebuilt, count) = emit_typed_terms(
            &mut b,
            &ty,
            &members,
            &claims,
            &own_shapes,
            &heights_t,
            &presence_t,
            Some(&cells),
            &nv_c,
            &ctx,
            zw,
            &alphas,
            l,
            None,
            None,
            false,
        )
        .expect("typed terms emit");
        b.public(count.as_cell());
        b.public(rebuilt.as_cell());
        (compile(b.finish()), words)
    };
    let arena = |c: &Case| -> Vec<LfmWord> {
        let mut a = Vec::new();
        for s in 0..S {
            a.push(base_word(FE::from(present[s])));
            a.push(base_word(FE::from(ord0[s])));
            a.extend(c.heights[s].iter().map(|&h| base_word(FE::from(h))));
            a.push(base_word(FE::from(c.rank[s])));
        }
        a.extend(c.walk.iter().map(|&w| base_word(FE::from(w))));
        a.extend(c.live.iter().map(|&w| base_word(FE::from(w))));
        a.extend((0..K).map(|j| base_word(FE::from(u64::from(nv > j)))));
        a.extend(stream_vals.iter().chain(&stream_vals).map(ext_word));
        a
    };
    let run = |p: &super::compiler::LfmProgram, a: Vec<LfmWord>| -> Result<FEE, String> {
        let e = execute(p, &[a]).map_err(|e| format!("{e:?}"))?;
        Ok(word_as_ext(&e.public_words[1].1).expect("ext"))
    };
    // Native: the leg's terms at each member's own height and columns, member order, λ³ stride.
    let native = {
        let mut b = LfmBuilder::new()
            .with_wrap_hash(super::edsl::WrapHash::Blake3)
            .with_b3_lean(true);
        let consts = |b: &mut LfmBuilder, xs: &[FEE]| -> Vec<Ext> {
            xs.iter().map(|x| b.ext_const(x)).collect()
        };
        let vals = consts(&mut b, &stream_vals);
        let rw = consts(&mut b, &r);
        let xw = consts(&mut b, &xi);
        let l = b.ext_const(&lambda);
        let l2 = b.emul(l, l);
        let l3 = b.emul(l2, l);
        let betas = powers(&mut b, beta, roots);
        let zw = b.ext_const(&z);
        let alphas = powers(&mut b, alpha, alphas_n);
        let ctx = TermContext {
            r: &rw,
            xi: &xw,
            betas: &betas,
            lambdas: [l, l2, l3],
            lambda4: None,
        };
        let zero = b.ext_const(&FEE::zero());
        for (k, &s) in member_slots.iter().enumerate() {
            let shape = &own_shapes[k];
            let hk = height[s];
            let point: Vec<FEE> = interaction[s]
                .iter()
                .chain(&rows[s][..hk])
                .copied()
                .collect();
            let claim = (consts(&mut b, &point), zero, zero);
            let fv = &vals[ord0[s] as usize..ord0[s] as usize + widths[s]];
            let pad: FEE = (hk..nv).map(|j| r[j]).fold(FEE::one(), |a, x| a * x);
            let padw = b.ext_const(&pad);
            let term = emit_table_term(
                &mut b,
                shape,
                TablePairWires {
                    global: Some(PairWires {
                        claim: &claim,
                        bus: shape.bus,
                        z: zw,
                        alpha_powers: &alphas,
                    }),
                    local: None,
                },
                fv,
                &ctx,
                Some(padw),
            );
            b.public(term.as_cell());
        }
        let e = execute(&compile(b.finish()), &[]).expect("native executes");
        let stride = lambda * lambda * lambda;
        let (mut sum, mut w) = (FEE::zero(), FEE::one());
        for (_, t) in &e.public_words {
            sum += w * word_as_ext(t).expect("ext");
            w *= stride;
        }
        sum
    };
    let (full, _) = program(&[0, 1, 2, 3]);
    let (present_only, _) = program(&[1, 2, 3]);
    let got_full = run(&full, arena(&honest)).expect("the full slot list executes");
    assert_eq!(
        got_full, native,
        "an absent slot in the list: the native rebuilt sum"
    );
    let got_present = run(&present_only, arena(&honest)).expect("the present list executes");
    assert_eq!(
        got_present, native,
        "the present-only list: the native rebuilt sum"
    );
    // Junk in the absent slot's height cells: unread (no live step visits it).
    let mut junk = honest.clone();
    junk.heights[0] = [1, 1, 1, 0, 0, 0, 0, 0];
    let got_junk = run(&full, arena(&junk)).expect("junk heights at an absent slot execute");
    assert_eq!(got_junk, native, "the absent slot's term is never read");
    // A live step on the absent slot: refused (the partition).
    let mut live_absent = honest.clone();
    live_absent.live = [1, 1, 1, 1];
    assert!(
        run(&full, arena(&live_absent)).is_err(),
        "a live step on an absent slot"
    );
    // The absent slot's rank nonzero: refused (the rank binding).
    let mut rank_absent = honest.clone();
    rank_absent.rank[0] = 1;
    assert!(
        run(&full, arena(&rank_absent)).is_err(),
        "an absent slot's rank is zero"
    );
    println!(
        "R2SLOTS M2: kinds {:?}, list of 4 with slot 0 absent and member order 2 1 3: the native \
         rebuilt sum; present-only list equal; junk heights unread; live-on-absent and \
         rank-on-absent refused",
        kinds.iter().map(|&a| refs[a].name()).collect::<Vec<_>>()
    );
}
