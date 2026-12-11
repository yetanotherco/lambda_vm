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

use crate::tables::types::{FE, FEE};

use super::builder::{Ext, LfmBuilder};
use super::compiler::compile;
use super::executor::execute;
use super::whir_batch::{PairWires, TablePairWires, TermContext, emit_table_term};
use super::whir_table::TableShape;
use super::whir_transcript::WhirTranscript;

/// The ECREC_W variant a bank slot is compiled for (a stand-in for the release AIR's identity).
const ECREC_VARIANT: u64 = 0xEC;

/// Heavy list positions a group (`J`) and groups (`G`) in the fixture.
const J: usize = 2;
const G: usize = 2;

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

/// A member's context cells, in the order a bank slot reads them.
fn context_cells(b: &mut LfmBuilder, n: usize, w: &OccWires) -> Vec<Ext> {
    let one = b.ext_const(&FEE::one());
    w.r[..n]
        .iter()
        .chain(&w.xi[..n])
        .chain(&w.betas)
        .chain(&w.lambdas)
        .chain([&w.z])
        .chain(&w.alphas)
        .chain(&w.claim.0)
        .copied()
        .chain([w.padding.unwrap_or(one)])
        .collect()
}

/// A bank slot's descriptor (statement-bound cells in the real program).
#[derive(Clone, Copy, Debug)]
struct Desc {
    g: u64,
    j: u64,
    start: u64,
    variant: u64,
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
}

/// Build the two-group fixture's program under `tamper`; `Ok(())` when it executes.
fn route(shape: [&TableShape<'_>; 2], vals: &[OccValues; 2], tamper: Tamper) -> Result<(), String> {
    // A lean BLAKE3 program: the cap tables are lean tables (the transcripts compress).
    let mut b = LfmBuilder::new()
        .with_wrap_hash(super::edsl::WrapHash::Blake3)
        .with_b3_lean(true);
    let n = shape[0].num_vars;
    assert_eq!(n, shape[1].num_vars, "one typed body: one height");
    let w: Vec<OccWires> = (0..2).map(|g| wires(&mut b, shape[g], &vals[g])).collect();
    // In place: each group's own term, as its fork's C phase computes it.
    let in_place: Vec<Ext> = (0..2)
        .map(|g| term_of(&mut b, shape[g], &w[g], &w[g].factors, w[g].padding))
        .collect();
    // The members: group 0's ECREC_W at heavy position 1, group 1's at 0 (different ordinals).
    let pos = [1u64, 0];
    // Context table: G·J fixed slots, empty ones zero.
    let ctx_len = context_cells(&mut b, n, &w[0]).len();
    let zero = b.ext_const(&FEE::zero());
    let mut ctx_nodes = vec![zero.as_cell(); G * J * ctx_len];
    for g in 0..G {
        let cells = context_cells(&mut b, n, &w[g]);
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
    let mut desc = [
        Desc {
            g: 0,
            j: pos[0],
            start: start[0],
            variant: ECREC_VARIANT,
        },
        Desc {
            g: 1,
            j: pos[1],
            start: start[1],
            variant: ECREC_VARIANT,
        },
    ];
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
    }
    let felt = |b: &mut LfmBuilder, v: u64| b.felt_const(FE::from(v));
    let mut results = Vec::new();
    let mut bank_factors: Vec<Vec<Ext>> = Vec::new();
    for (k, d) in desc.iter().enumerate() {
        let (g, j) = (felt(&mut b, d.g), felt(&mut b, d.j));
        // Range checks: g < G, j < J (one bit each here).
        b.bit_dec(g, 1);
        b.bit_dec(j, 1);
        let variant = felt(&mut b, d.variant);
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
        let r = take(&mut b, n);
        let xi = take(&mut b, n);
        let betas = take(&mut b, shape[0].ir.num_roots());
        let l = take(&mut b, 3);
        let z = take(&mut b, 1)[0];
        let alphas = take(&mut b, w[0].alphas.len());
        let claim = take(&mut b, w[0].claim.0.len());
        let padding = take(&mut b, 1)[0];
        assert_eq!(i, ctx_len, "the slot reads its whole context");
        // Factors from the group's segment at the descriptor's start.
        // seg_base[g] = seg_base[0] + g·(seg_base[1] − seg_base[0]) (two groups).
        let sb = {
            let diff = felt(&mut b, seg_base[1] - seg_base[0]);
            let b0 = felt(&mut b, seg_base[0]);
            b.mul_add(g, diff, b0)
        };
        let st = felt(&mut b, d.start);
        let first = b.add(sb, st);
        let factors: Vec<Ext> = (0..fcount)
            .map(|x| {
                let off = felt(&mut b, x as u64);
                let idx = b.add(first, off);
                b.cap_read_at(segt, idx).as_ext()
            })
            .collect();
        let slot_w = OccWires {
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
        let term = term_of(&mut b, shape[0], &slot_w, &factors, Some(padding));
        let tag = b.mul_add(g, jj, j);
        results.push(term.as_cell());
        results.push(tag.as_cell());
        bank_factors.push(factors);
    }
    let res = b.cap_table(&results);
    // Each group, in group order: its member's result by the inverse map, the tag its own.
    for g in 0..G {
        let inv = felt(&mut b, inverse[g]);
        let two = felt(&mut b, 2);
        let at_term = b.mul(inv, two);
        let one = felt(&mut b, 1);
        let at_tag = b.add(at_term, one);
        let term = b.cap_read_at(res, at_term).as_ext();
        let tag = b.cap_read_at(res, at_tag).as_ext();
        let own = felt(&mut b, g as u64 * J as u64 + pos[g]);
        b.assert_eq_ext(tag, own.as_ext());
        b.assert_eq_ext(term, in_place[g]);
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
    let program = compile(b.finish());
    execute(&program, &[])
        .map(|_| ())
        .map_err(|e| format!("{e:?}"))
}

#[test]
fn route2_kinds_one_typed_route_for_two_ecrec_w() {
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
    let n = 5usize;
    let mut shapes = frame.shapes.clone();
    shapes[air].1 = n;
    let built = Shapes::build(&refs, &shapes, &[air]).expect("shape");
    let ts = built.table_shapes();
    let shape = [&ts[0], &ts[0]];
    let fcount = shape[0]
        .kinds
        .iter()
        .filter(|k| k.source().is_some())
        .count();
    let mut rng = Rng(0x5EED);
    // Group 0 at n_max = n (no padding), group 1 at n_max = n + 3: different λ, r, ξ, β, z, α.
    let mut occ = |n_max: usize| OccValues {
        n_max,
        r: (0..n_max).map(|_| rng.ext()).collect(),
        xi: (0..n_max).map(|_| rng.ext()).collect(),
        beta: rng.ext(),
        lambda: rng.ext(),
        z: rng.ext(),
        alpha: rng.ext(),
        claim: (0..super::whir_bus::claim_point_vars(shape[0].bus.len(), n))
            .map(|_| rng.ext())
            .collect(),
        factors: (0..fcount).map(|_| rng.ext()).collect(),
    };
    let vals = [occ(n), occ(n + 3)];
    println!(
        "R2K4 ECREC_W at log {n}: {} columns, {fcount} factors, {} roots, {} interactions, {} α powers",
        shape[0].num_columns,
        shape[0].ir.num_roots(),
        shape[0].bus.len(),
        super::whir_bus::alpha_powers_read(shape[0].bus)
    );
    route(shape, &vals, Tamper::None)
        .expect("the honest route executes: both terms equal in place");
    for t in [
        Tamper::Duplicate,
        Tamper::Dropped,
        Tamper::WrongOrdinal,
        Tamper::CrossFork,
        Tamper::SwappedRange,
        Tamper::Variant,
        Tamper::SwappedInverse,
    ] {
        let e = route(shape, &vals, t).expect_err("a tampered route is refused");
        println!(
            "R2K4 {t:?} refused: {}",
            e.chars().take(160).collect::<String>()
        );
    }
}
