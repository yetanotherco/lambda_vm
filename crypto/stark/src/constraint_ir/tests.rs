//! Unit tests for the field-generic constraint IR: hand-built programs checked
//! against direct `FieldElement` arithmetic, the prover/verifier entry points
//! against hand-constructed contexts, and a non-Goldilocks tower (`E = F`) that
//! exercises the reflexive `IsSubFieldOf` path — the point of the genericity.

use math::field::element::FieldElement;
use math::field::extensions_goldilocks::Degree3GoldilocksExtensionField as Ext;
use math::field::goldilocks::GoldilocksField as Fp;
use math::field::test_fields::u32_test_field::U32TestField;

use super::builder::IrBuilder;
use super::interp::{eval_program, eval_program_base, eval_program_verifier};
use super::ir::{Dim, Op};
use crate::frame::Frame;
use crate::table::TableView;
use crate::traits::TransitionEvaluationContext;

type FpE = FieldElement<Fp>;
type ExtE = FieldElement<Ext>;

fn fp(v: u64) -> FpE {
    FpE::from(v)
}

/// Build a degree-3 Goldilocks extension element from three `u64` components.
fn ext3(a: u64, b: u64, c: u64) -> ExtE {
    ExtE::from_raw([fp(a), fp(b), fp(c)])
}

// ------------------------------------------------------------------------
// id-0 convention + const dedup
// ------------------------------------------------------------------------

#[test]
fn id_zero_is_base_const_zero() {
    let b = IrBuilder::<Fp, Ext>::new();
    let prog = b.finish(0);
    // Node 0 is ConstBase(0); base_consts[0] is the base-field zero.
    assert_eq!(prog.nodes[0], Op::ConstBase(0));
    assert_eq!(prog.dims[0], Dim::Base);
    assert_eq!(prog.base_consts[0], FpE::zero());
    assert_eq!(prog.len(), 1);
    assert!(!prog.is_empty());
}

#[test]
fn const_signed_negative_reduces_and_dedups() {
    let mut b = IrBuilder::<Fp, Ext>::new();
    let neg = b.const_signed(-1);
    assert_eq!(neg.dim(), Dim::Base);
    let prog = b.finish(0);
    // -1 in the field is p - 1; matches FieldElement::from(-1i64).
    assert_eq!(prog.base_consts[1], FpE::from(-1i64));

    // Interning the same negative twice uses one slot and one node.
    let mut b2 = IrBuilder::<Fp, Ext>::new();
    b2.const_signed(-5);
    b2.const_signed(-5);
    let prog2 = b2.finish(0);
    assert_eq!(prog2.base_consts, vec![fp(0), FpE::from(-5i64)]);
    assert_eq!(prog2.nodes.len(), 2);

    // A positive i64 dedups against the same value interned via const_base.
    let mut b3 = IrBuilder::<Fp, Ext>::new();
    b3.const_base(9);
    b3.const_signed(9);
    let prog3 = b3.finish(0);
    assert_eq!(prog3.base_consts, vec![fp(0), fp(9)]);
    assert_eq!(prog3.nodes.len(), 2);
}

#[test]
fn const_ext_dedups_by_value() {
    let mut b = IrBuilder::<Fp, Ext>::new();
    let e1 = b.const_ext(ext3(1, 2, 3));
    b.const_ext(ext3(1, 2, 3));
    b.const_ext(ext3(4, 5, 6));
    assert_eq!(e1.dim(), Dim::Ext);
    let prog = b.finish(0);
    // ext_consts: two distinct values.
    assert_eq!(prog.ext_consts, vec![ext3(1, 2, 3), ext3(4, 5, 6)]);
    // nodes: ConstBase(0) [id-0] + ConstExt(0) + ConstExt(1).
    assert_eq!(prog.nodes.len(), 3);
    assert_eq!(prog.nodes[1], Op::ConstExt(0));
    assert_eq!(prog.nodes[2], Op::ConstExt(1));
}

// ------------------------------------------------------------------------
// CSE on (Op, Dim) still works with side-table constants.
// ------------------------------------------------------------------------

// ------------------------------------------------------------------------
// Every arithmetic Op over base-field leaves, checked against direct math.
// ------------------------------------------------------------------------

#[test]
fn base_arithmetic_add_sub_mul_neg() {
    // Roots: idx 0 = (x + y) - (x * y); idx 1 = its negation.
    let mut b = IrBuilder::<Fp, Ext>::new();
    let x = b.main(0, 0);
    let y = b.main(0, 1);
    let sum = b.add(x, y);
    let prod = b.mul(x, y);
    let diff = b.sub(sum, prod);
    let negd = b.neg(diff);
    assert_eq!(sum.dim(), Dim::Base);
    assert_eq!(prod.dim(), Dim::Base);
    assert_eq!(diff.dim(), Dim::Base);
    assert_eq!(negd.dim(), Dim::Base);
    b.emit(0, diff);
    b.emit(1, negd);
    let prog = b.finish(2);

    for (px, py) in [(3u64, 5u64), (0, 9), (100, 7), (1, 1)] {
        let row = vec![fp(px), fp(py)];
        let expected = (fp(px) + fp(py)) - (fp(px) * fp(py));
        assert_eq!(eval_program_base(&prog, 0, &row), expected);
        assert_eq!(eval_program_base(&prog, 1, &row), -expected);
    }
}

// ------------------------------------------------------------------------
// Frame offsets: reading the next row (offset 1).
// ------------------------------------------------------------------------

#[test]
fn frame_offset_reads_next_step() {
    // next - cur over main column 0.
    let mut b = IrBuilder::<Fp, Ext>::new();
    let cur = b.main(0, 0);
    let next = b.main(1, 0);
    let res = b.sub(next, cur);
    b.emit(0, res);
    let prog = b.finish(1);

    let step0 = TableView::<Fp, Ext>::new(vec![vec![fp(10)]], vec![vec![]]);
    let step1 = TableView::<Fp, Ext>::new(vec![vec![fp(17)]], vec![vec![]]);
    let frame = Frame::<Fp, Ext>::new(vec![step0, step1]);
    let rap: Vec<ExtE> = vec![];
    let alpha: Vec<ExtE> = vec![];
    let offset = ExtE::zero();
    let ctx = TransitionEvaluationContext::new_prover(frame.as_row_frame(), &rap, &alpha, &offset);

    let mut base_evals = vec![FpE::zero()];
    let mut ext_evals: Vec<ExtE> = vec![];
    eval_program(&prog, &ctx, &mut base_evals, &mut ext_evals);
    assert_eq!(base_evals[0], fp(17) - fp(10));
}

// ------------------------------------------------------------------------
// Mixed Base×Ext arithmetic with auto-embed, and the explicit Embed op.
// ------------------------------------------------------------------------

// ------------------------------------------------------------------------
// Every leaf kind: main, challenge, alpha_power, table_offset, aux.
// ------------------------------------------------------------------------

// ------------------------------------------------------------------------
// Prover & verifier full entry points on hand-built contexts (both variants).
// ------------------------------------------------------------------------

// ------------------------------------------------------------------------
// roots indexed by emit(constraint_idx), in any emission order.
// ------------------------------------------------------------------------

#[test]
fn roots_indexed_by_constraint_idx_any_order() {
    let mut b = IrBuilder::<Fp, Ext>::new();
    let x = b.main(0, 0);
    // Emit idx 2 before idx 0 — roots must still land in the right slots.
    let x2 = b.mul(x, x);
    b.emit(2, x2);
    b.emit(0, x);
    let one = b.one();
    let xp1 = b.add(x, one);
    b.emit(1, xp1);
    let prog = b.finish(3);
    assert_eq!(prog.roots.len(), 3);

    let row = vec![fp(4)];
    assert_eq!(eval_program_base(&prog, 0, &row), fp(4));
    assert_eq!(eval_program_base(&prog, 1, &row), fp(4) + fp(1));
    assert_eq!(eval_program_base(&prog, 2, &row), fp(4) * fp(4));
}

// ------------------------------------------------------------------------
// Non-Goldilocks tower: E = F over the Baby-Bear-prime U32 test field.
// Exercises the reflexive IsSubFieldOf<F> impl and proves the module is
// genuinely field-generic. (This trimmed math crate has no Stark252-style
// big field; U32TestField has a different modulus AND a different BaseType
// (u32), so it is a strict genericity check.)
// ------------------------------------------------------------------------

#[test]
fn non_goldilocks_reflexive_tower_builds_and_interprets() {
    type G = U32TestField;
    type GE = FieldElement<G>;
    fn g(v: u64) -> GE {
        GE::from(v)
    }

    // Base-only program for eval_program_base (which walks every node and
    // accepts main leaves only): x * y + 3.
    let mut b0 = IrBuilder::<G, G>::new();
    let x = b0.main(0, 0);
    let y = b0.main(0, 1);
    let prod = b0.mul(x, y);
    let three = b0.const_base(3);
    let base_res = b0.add(prod, three);
    b0.emit(0, base_res);
    let base_prog = b0.finish(1);
    let row = vec![g(6), g(7)];
    assert_eq!(eval_program_base(&base_prog, 0, &row), g(6) * g(7) + g(3));

    // Program: idx 0 (base) = x * y + 3; idx 1 (ext = same field) = aux0 + 10.
    let mut b = IrBuilder::<G, G>::new();
    let x = b.main(0, 0);
    let y = b.main(0, 1);
    let prod = b.mul(x, y);
    let three = b.const_base(3);
    let base_res = b.add(prod, three);
    b.emit(0, base_res);

    let au = b.aux(0, 0); // "Ext" (= G here)
    let ec = b.const_ext(g(10));
    let ext_res = b.add(au, ec);
    assert_eq!(ext_res.dim(), Dim::Ext);
    b.emit(1, ext_res);

    let prog = b.finish(1);
    // Const dedup with a non-u64 BaseType (u32) still works.
    assert_eq!(prog.base_consts, vec![g(0), g(3)]);
    assert_eq!(prog.ext_consts, vec![g(10)]);

    // Full prover entry point with F = E = G.
    let step = TableView::<G, G>::new(vec![vec![g(6), g(7)]], vec![vec![g(4)]]);
    let frame = Frame::<G, G>::new(vec![step]);
    let rap: Vec<GE> = vec![];
    let alpha: Vec<GE> = vec![];
    let offset = g(0);
    let ctx = TransitionEvaluationContext::<G, G>::new_prover(
        frame.as_row_frame(),
        &rap,
        &alpha,
        &offset,
    );
    let mut base_evals = vec![GE::zero()];
    let mut ext_evals = vec![GE::zero(), GE::zero()];
    eval_program(&prog, &ctx, &mut base_evals, &mut ext_evals);
    assert_eq!(base_evals[0], g(6) * g(7) + g(3));
    assert_eq!(ext_evals[1], g(4) + g(10));

    // Verifier entry point too (the frame is Frame<G, G> either way here).
    let vctx = TransitionEvaluationContext::<G, G>::new_verifier(&frame, &rap, &alpha, &offset);
    let mut v_evals = vec![GE::zero(), GE::zero()];
    eval_program_verifier(&prog, &vctx, &mut v_evals);
    assert_eq!(v_evals[0], g(6) * g(7) + g(3));
    assert_eq!(v_evals[1], g(4) + g(10));
}

// ------------------------------------------------------------------------
// Random-row differential fuzz: a nontrivial base program vs direct math.
// ------------------------------------------------------------------------
