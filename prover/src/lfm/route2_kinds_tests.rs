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

/// `γ^e` from `e`'s low `bits` bits: `Π (1 + bit_k·(γ^(2^k) − 1))` (range-checks `e`).
fn emit_pow_bits(b: &mut LfmBuilder, gamma: Ext, e: Felt, bits: usize) -> Ext {
    let eb = b.bit_dec(e, bits);
    let one = b.ext_const(&FEE::one());
    let mut pw = one;
    let mut gk = gamma;
    for (k, bit) in eb.iter().enumerate() {
        let m1 = b.esub(gk, one);
        let f = b.emul_base(m1, bit.as_felt());
        let f = b.eadd(one, f);
        pw = b.emul(pw, f);
        if k + 1 < bits {
            gk = b.emul(gk, gk);
        }
    }
    pw
}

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

/// D-ROUTE2-KINDS slice 2: the carry-safe weight of one run piece of a stacked polynomial, with
/// the piece's place as data. `at_high` = the stack's high coordinates (most significant first,
/// `p` of them, the piece's columns at height `n_stack − p`), `start` = the first column's
/// subcube index (`offset >> h`, `p` bits), `width` = its column count (`p + 1` bits), `ordinal`
/// = its first column's batching index (`ord_bits` bits). Returns
/// `γ^ordinal · Σ_{j < width, start + j < 2^p} γ^j · eq(bits(start + j), at_high)`: a low-to-high
/// scan over four states (address carry, `j < width` so far), each bit's factor `at` or `1 − at`
/// from the sum bit, `γ^(2^k)` when `j`'s bit is one. No inverse of γ; γ = 0 keeps γ⁰ = 1.
#[allow(clippy::too_many_lines)]
pub(crate) fn emit_run_weight(
    b: &mut crate::lfm::builder::LfmBuilder,
    at_high: &[crate::lfm::builder::Ext],
    gamma: crate::lfm::builder::Ext,
    start: crate::lfm::builder::Felt,
    width: crate::lfm::builder::Felt,
    ordinal: crate::lfm::builder::Felt,
    ord_bits: usize,
) -> crate::lfm::builder::Ext {
    use crate::lfm::builder::Ext;
    use crate::tables::types::FEE;
    let p = at_high.len();
    let sb = b.bit_dec(start, p);
    let wb = b.bit_dec(width, p + 1);
    let ob = b.bit_dec(ordinal, ord_bits);
    let one = b.ext_const(&FEE::one());
    let zero = b.ext_const(&FEE::zero());
    // v[c][l]: carry c out of the bits so far, l = (j's low bits < width's low bits).
    let mut v: [[Option<Ext>; 2]; 2] = [[Some(one), None], [None, None]];
    let mut g = gamma;
    let add = |b: &mut crate::lfm::builder::LfmBuilder, x: Option<Ext>, y: Option<Ext>| match (x, y)
    {
        (Some(x), Some(y)) => Some(b.eadd(x, y)),
        (x, None) => x,
        (None, y) => y,
    };
    for k in 0..p {
        let a = at_high[p - 1 - k];
        let (s_, u_) = (sb[k].as_felt(), wb[k].as_felt());
        // e(s) = (1 − a) + s·(2a − 1), e(1 − s) = 1 − e(s).
        let a2 = b.eadd(a, a);
        let d = b.esub(a2, one);
        let na = b.esub(one, a);
        let sd = b.emul_base(d, s_);
        let fs = b.eadd(na, sd);
        let fn_ = b.esub(one, fs);
        let (fs_g, fn_g) = (b.emul(fs, g), b.emul(fn_, g));
        // The factor of (carry c, j's bit): the sum bit is s ⊕ j ⊕ c.
        let factor = |c: usize, j: usize| match (c ^ j, j) {
            (0, 0) => fs,
            (0, _) => fs_g,
            (_, 0) => fn_,
            _ => fn_g,
        };
        let t = |b: &mut crate::lfm::builder::LfmBuilder, c: usize, l: usize, j: usize| {
            v[c][l].map(|x| b.emul(x, factor(c, j)))
        };
        // Destinations: carry c' = c when j = c, else s; l' = u when j = l, else 1 − j.
        let a_0u = t(b, 0, 0, 0);
        let a_01 = t(b, 0, 1, 0);
        let a_10 = t(b, 1, 0, 1);
        let a_1u = t(b, 1, 1, 1);
        let x = t(b, 1, 0, 0);
        let y = t(b, 0, 1, 1);
        let a_su = add(b, x, y);
        let a_s1 = t(b, 1, 1, 0);
        let a_s0 = t(b, 0, 0, 1);
        let split = |b: &mut crate::lfm::builder::LfmBuilder, x: Option<Ext>, bit| {
            x.map(|x| {
                let hi = b.emul_base(x, bit);
                (b.esub(x, hi), hi)
            })
            .map_or((None, None), |(lo, hi)| (Some(lo), Some(hi)))
        };
        let (q_su, p_su) = split(b, a_su, s_);
        let (q_s1, p_s1) = split(b, a_s1, s_);
        let (q_s0, p_s0) = split(b, a_s0, s_);
        let b0u = add(b, a_0u, q_su);
        let b1u = add(b, a_1u, p_su);
        let (b0_ge, b0_lt) = split(b, b0u, u_);
        let (b1_ge, b1_lt) = split(b, b1u, u_);
        let n00 = add(b, b0_ge, q_s0);
        let n01 = add(b, b0_lt, a_01);
        let n01 = add(b, n01, q_s1);
        let n10 = add(b, b1_ge, a_10);
        let n10 = add(b, n10, p_s0);
        let n11 = add(b, b1_lt, p_s1);
        v = [[n00, n01], [n10, n11]];
        if k + 1 < p.max(ord_bits) {
            g = b.emul(g, g);
        }
    }
    // width = 2^p (its bit p) takes every in-range j.
    let lt = v[0][1].unwrap_or(zero);
    let all = v[0][0].map(|x| b.emul_base(x, wb[p].as_felt()));
    let run = add(b, Some(lt), all).expect("a value");
    // γ^ordinal = Π (1 + bit·(γ^(2^k) − 1)).
    let mut pw = one;
    let mut gk = gamma;
    for (k, bit) in ob.iter().enumerate() {
        let m1 = b.esub(gk, one);
        let f = b.emul_base(m1, bit.as_felt());
        let f = b.eadd(one, f);
        pw = b.emul(pw, f);
        if k + 1 < ord_bits {
            gk = b.emul(gk, gk);
        }
    }
    b.emul(pw, run)
}
