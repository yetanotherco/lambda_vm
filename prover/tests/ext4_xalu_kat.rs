//! Known-answer test of the recursion VM's extension ALU (`LFM_XALU`) against
//! the host extension field, in whichever field the build selects: the cubic
//! `w^3 = 2` by default, the quartic `v^4 = 7` under the PoC feature `ext4`.
//!
//! Every operand has a nonzero top coordinate (lane `EXT_DEGREE - 1`), so a
//! chip that still reduced by the cubic rule, or dropped the fourth lane,
//! would fail the quartic run. An integration test so it builds under `ext4`
//! without the library's unit-test binary.
//!
//! ```text
//! cargo test -p lambda-vm-prover --test ext4_xalu_kat
//! cargo test -p lambda-vm-prover --features ext4 --test ext4_xalu_kat
//! ```

use lambda_vm_prover::lfm::chips::xalu::{XaluConstraints, cols};
use lambda_vm_prover::tables::types::{EXT_DEGREE, FE, FEE, GoldilocksExtension, GoldilocksField};
use stark::constraints::builder::{
    ConstraintBuilder, ConstraintSet, RowDomain, check_dense_index_set,
};

const D: usize = EXT_DEGREE;
/// add, sub, mul, div, mul-add, mul-base: `D` each; MulBase's B lanes 1..D;
/// the selector sum.
const NUM_CONSTRAINTS: usize = 6 * D + (D - 1) + 1;

/// Evaluates the chip body on one row (no next row, no aux): base
/// constraints only, which is all `LFM_XALU` emits.
struct RowEval<'a> {
    row: &'a [FE],
    out: Vec<Option<FE>>,
}

impl ConstraintBuilder<GoldilocksField, GoldilocksExtension> for RowEval<'_> {
    type Expr = FE;
    type ExprE = FEE;

    fn main(&self, offset: usize, col: usize) -> FE {
        assert_eq!(offset, 0, "LFM_XALU reads one row");
        self.row[col]
    }
    fn aux(&self, _: usize, _: usize) -> FEE {
        unreachable!("LFM_XALU has no aux constraint")
    }
    fn challenge(&self, _: usize) -> FEE {
        unreachable!()
    }
    fn alpha_pow(&self, _: usize) -> FEE {
        unreachable!()
    }
    fn table_offset(&self) -> FEE {
        unreachable!()
    }
    fn const_base(&self, v: u64) -> FE {
        FE::from(v)
    }
    fn const_signed(&self, v: i64) -> FE {
        if v < 0 {
            -FE::from(v.unsigned_abs())
        } else {
            FE::from(v as u64)
        }
    }
    fn emit_base_rows(&mut self, idx: usize, _: RowDomain, e: FE) {
        assert!(self.out[idx].is_none(), "constraint {idx} emitted twice");
        self.out[idx] = Some(e);
    }
    fn emit_ext_rows(&mut self, _: usize, _: RowDomain, _: FEE) {
        unreachable!("LFM_XALU has no ext constraint")
    }
}

fn eval(row: &[FE]) -> Vec<FE> {
    let mut b = RowEval {
        row,
        out: vec![None; NUM_CONSTRAINTS],
    };
    XaluConstraints.eval(&mut b);
    b.out
        .into_iter()
        .enumerate()
        .map(|(i, v)| v.unwrap_or_else(|| panic!("constraint {i} not emitted")))
        .collect()
}

/// A deterministic extension value with every coordinate nonzero.
fn ext(seed: u64) -> FEE {
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    FEE::new(core::array::from_fn(|_| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        FE::from(x % 0xffff_ffff_0000_0000 + 1)
    }))
}

#[derive(Clone, Copy, Debug)]
enum Op {
    Add,
    Sub,
    Mul,
    Div,
    MulAdd,
    MulBase,
}
const OPS: [Op; 6] = [Op::Add, Op::Sub, Op::Mul, Op::Div, Op::MulAdd, Op::MulBase];

/// One trace row as the executor fills it (`executor.rs`, `Instr::ExtAlu`):
/// the op's selector one-hot, `c` zero unless mul-add, MulBase's `b` a base
/// word `(b0, 0, ..)`.
fn row(op: Op, seed: u64) -> Vec<FE> {
    let a = ext(seed);
    let b = match op {
        Op::MulBase => {
            let b0 = ext(seed + 1).value()[0];
            FEE::new(core::array::from_fn(
                |i| if i == 0 { b0 } else { FE::zero() },
            ))
        }
        _ => ext(seed + 1),
    };
    let c = match op {
        Op::MulAdd => ext(seed + 2),
        _ => FEE::zero(),
    };
    let out = match op {
        Op::Add => &a + &b,
        Op::Sub => &a - &b,
        Op::Mul => &a * &b,
        Op::Div => &a * &b.inv().expect("nonzero"),
        Op::MulAdd => &a * &b + &c,
        Op::MulBase => FEE::new(a.value().map(|x| x * b.value()[0])),
    };
    // The operands the KAT relies on reach the top coordinate.
    assert_ne!(a.value()[D - 1], FE::zero());
    assert_ne!(out.value()[D - 1], FE::zero());
    let mut r = vec![FE::zero(); cols::NUM_COLUMNS];
    r[cols::SEL_ADD + op as usize] = FE::one();
    r[cols::A0..cols::A0 + D].copy_from_slice(a.value());
    r[cols::B0..cols::B0 + D].copy_from_slice(b.value());
    r[cols::C0..cols::C0 + D].copy_from_slice(c.value());
    r[cols::OUT0..cols::OUT0 + D].copy_from_slice(out.value());
    r
}

#[test]
fn xalu_shape_matches_the_extension_degree() {
    assert_eq!(cols::NUM_COLUMNS, cols::PREP_WIDTH + 4 * D);
    assert_eq!(cols::OUT0 + D, cols::NUM_COLUMNS);
    let meta = XaluConstraints.meta();
    assert_eq!(meta.len(), NUM_CONSTRAINTS);
    check_dense_index_set(&meta, NUM_CONSTRAINTS).expect("dense constraint indices");
    assert_eq!(XaluConstraints.max_degree(), 3);
    println!(
        "XALU: EXT_DEGREE {D}, {} columns ({} value), {NUM_CONSTRAINTS} constraints",
        cols::NUM_COLUMNS,
        4 * D
    );
}

#[test]
fn xalu_rows_hold_for_host_arithmetic() {
    for seed in [3u64, 17, 101, 4242] {
        for op in OPS {
            let r = row(op, seed);
            for (i, v) in eval(&r).into_iter().enumerate() {
                assert_eq!(v, FE::zero(), "{op:?} seed {seed}: constraint {i} = {v:?}");
            }
        }
    }
    // An all-zero (padding) row satisfies the chip too.
    let pad = vec![FE::zero(); cols::NUM_COLUMNS];
    assert!(eval(&pad).iter().all(|v| *v == FE::zero()));
}

#[test]
fn xalu_refuses_a_wrong_top_coordinate() {
    for op in OPS {
        let mut r = row(op, 7);
        r[cols::OUT0 + D - 1] = r[cols::OUT0 + D - 1] + FE::one();
        assert!(
            eval(&r).iter().any(|v| *v != FE::zero()),
            "{op:?}: a changed top output lane was accepted"
        );
    }
    // Mul-add's `c` reaches the top lane too.
    let mut r = row(Op::MulAdd, 7);
    r[cols::C0 + D - 1] = r[cols::C0 + D - 1] + FE::one();
    assert!(eval(&r).iter().any(|v| *v != FE::zero()));
    // MulBase's operand must be a base word: a nonzero high B lane is refused.
    for j in 1..D {
        let mut r = row(Op::MulBase, 7);
        r[cols::B0 + j] = FE::one();
        assert!(
            eval(&r).iter().any(|v| *v != FE::zero()),
            "MulBase accepted B lane {j} nonzero"
        );
    }
    // Two selectors at once fail the sum-boolean.
    let mut r = row(Op::Add, 7);
    r[cols::SEL_ADD + 1] = FE::one();
    assert_ne!(eval(&r)[NUM_CONSTRAINTS - 1], FE::zero());
}

/// Division is reversed multiplication (`B·OUT = A`): a nonzero divisor has
/// the host's one quotient (`xalu_rows_hold_for_host_arithmetic`, and a
/// changed top lane is refused above); `x / 0` with `x != 0` has no quotient;
/// `0 / 0` leaves every quotient free. So the equality gadget (`assert_eq_ext`
/// = `(a − b) / 0`) must never have its quotient read, and two values that
/// differ only in the top coordinate must not pass it.
#[test]
fn xalu_division_by_zero_and_the_equality_gadget() {
    use lambda_vm_prover::lfm::builder::LfmBuilder;
    use lambda_vm_prover::lfm::compiler::compile;
    use lambda_vm_prover::lfm::edsl::WrapHash;
    use lambda_vm_prover::lfm::executor::execute;
    use lambda_vm_prover::lfm::instr::{ExtOp, Instr};
    use lambda_vm_prover::lfm::validator::validate;
    use lambda_vm_prover::lfm::word::ext_word;

    let div_row = |a: &FEE, out: &FEE| {
        let mut r = vec![FE::zero(); cols::NUM_COLUMNS];
        r[cols::SEL_ADD + Op::Div as usize] = FE::one();
        r[cols::A0..cols::A0 + D].copy_from_slice(a.value());
        r[cols::OUT0..cols::OUT0 + D].copy_from_slice(out.value());
        r
    };
    // Nonzero / 0: no quotient satisfies the row.
    for seed in [5u64, 9, 13] {
        for q in [FEE::zero(), FEE::one(), ext(seed + 100)] {
            let r = div_row(&ext(seed), &q);
            assert!(
                eval(&r).iter().any(|v| *v != FE::zero()),
                "a nonzero numerator over a zero divisor was accepted"
            );
        }
    }
    // A numerator nonzero only in its top coordinate is refused too.
    let mut top = [FE::zero(); D];
    top[D - 1] = FE::one();
    assert!(
        eval(&div_row(&FEE::new(top), &ext(3)))
            .iter()
            .any(|v| *v != FE::zero())
    );
    // 0 / 0: every quotient satisfies (the freedom the gadget discards).
    assert!(
        eval(&div_row(&FEE::zero(), &ext(77)))
            .iter()
            .all(|v| *v == FE::zero())
    );

    // The equality gadget's quotient is never read.
    let mut b = LfmBuilder::new().with_wrap_hash(WrapHash::Blake3);
    let arena = b.declare_arena(2);
    let x = b.hint_word(arena, 0).as_ext();
    let y = b.hint_word(arena, 1).as_ext();
    b.assert_eq_ext(x, y);
    let program = compile(b.finish());
    validate(&program).expect("admissible");
    let div_mults: Vec<u64> = program
        .instrs
        .iter()
        .filter_map(|i| match i {
            Instr::ExtAlu {
                op: ExtOp::Div,
                mult,
                ..
            } => Some(*mult),
            _ => None,
        })
        .collect();
    assert_eq!(div_mults, vec![0], "the gadget's quotient has no reader");
    // Equal values execute; values differing only in the top coordinate do not.
    let v = ext(21);
    let mut w = *v.value();
    w[D - 1] = w[D - 1] + FE::one();
    let w = FEE::new(w);
    execute(&program, &[vec![ext_word(&v), ext_word(&v)]]).expect("equal values");
    assert!(
        execute(&program, &[vec![ext_word(&v), ext_word(&w)]]).is_err(),
        "values differing in the top coordinate passed assert_eq_ext"
    );
}
