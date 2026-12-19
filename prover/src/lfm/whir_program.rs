//! Emit the source DAG directly as extension ALU instructions. Sumcheck leaves the verifier
//! evaluating the constraint rule at supplied factor wires, with the program's roots fixing the
//! claimed outputs.

use multilinear::program::{Op, Program};

use crate::tables::types::{FEE, GoldilocksExtension};

use super::builder::{Ext, LfmBuilder};

/// INSTRUCTIONS [`emit_program`] emits for `program`.
///
/// One `LFM_XALU` row per operation node — `Add`, `Sub`, `Mul` and `Neg` — plus
/// one `LFM_CONST` row per DISTINCT `Fixed` value and one more for the zero a
/// `Neg` subtracts from, when the program has any. `Var` costs nothing: it is
/// already a wire.
///
/// Countable straight off `steps()` without simulating the walk, which is what
/// makes the pin independent of the emitter rather than a restatement of it.
pub fn program_rows(program: &Program<GoldilocksExtension>) -> usize {
    steps_rows(program.steps())
}

/// Count a shared DAG once, including when several constraint roots read its steps.
pub fn steps_rows(steps: &[Op<GoldilocksExtension>]) -> usize {
    let mut operations = 0;
    let mut negates = false;
    let mut constants: Vec<FEE> = Vec::new();
    for step in steps {
        match step {
            Op::Fixed(value) => {
                if !constants.contains(value) {
                    constants.push(*value);
                }
            }
            Op::Var(_) => {}
            Op::Add(_, _) | Op::Sub(_, _) | Op::Mul(_, _) => operations += 1,
            Op::Neg(_) => {
                operations += 1;
                negates = true;
            }
        }
    }
    // Pool the zero used by `Neg` with any existing zero constant. The host builder folds zero
    // identities but this count also handles a DAG that retains them.
    let zero_for_neg = usize::from(negates && !constants.contains(&FEE::zero()));
    operations + constants.len() + zero_for_neg
}

/// Evaluate the DAG in step order and return its root wire. Subtract from zero for `Neg`.
pub fn emit_program(
    b: &mut LfmBuilder,
    program: &Program<GoldilocksExtension>,
    values: &[Ext],
) -> Ext {
    let steps = decide_steps(b, program.steps());
    kc_body::air::emit_program(b, &steps, program.root(), values)
}

/// Every step's value as a wire, in step order.
///
/// [`emit_program`] is this and then one index. The zerocheck rule needs the
/// whole vector, because it reads one node per constraint root out of a single
/// DAG and batches them.
pub fn emit_steps(
    b: &mut LfmBuilder,
    steps: &[Op<GoldilocksExtension>],
    values: &[Ext],
) -> Vec<Ext> {
    let steps = decide_steps(b, steps);
    kc_body::air::emit_steps(b, &steps, values)
}

/// `steps` with each constant's pooled request resolved against `b`'s pool (the body's input,
/// [`kc_body::air::Step`]).
pub(crate) fn decide_steps(
    b: &LfmBuilder,
    steps: &[Op<GoldilocksExtension>],
) -> Vec<kc_body::air::Step<FEE>> {
    use kc_body::air::Step;
    steps
        .iter()
        .map(|step| match *step {
            Op::Fixed(value) => Step::Fixed(super::whir_bus::decide_const(b, value)),
            Op::Var(s) => Step::Var(s),
            Op::Add(a, c) => Step::Add(a, c),
            Op::Sub(a, c) => Step::Sub(a, c),
            Op::Mul(a, c) => Step::Mul(a, c),
            Op::Neg(a) => Step::Neg(a),
        })
        .collect()
}

/// The pre-port emitter, kept as the stage-2 test oracle.
#[cfg(test)]
fn legacy_emit_program(
    b: &mut LfmBuilder,
    program: &Program<GoldilocksExtension>,
    values: &[Ext],
) -> Ext {
    let _cs = super::builder::census_hook::Scope::new("emit_program");
    let wires = legacy_emit_steps(b, program.steps(), values);
    wires[program.root() as usize]
}

/// The pre-port emitter, kept as the stage-2 test oracle.
#[cfg(test)]
fn legacy_emit_steps(
    b: &mut LfmBuilder,
    steps: &[Op<GoldilocksExtension>],
    values: &[Ext],
) -> Vec<Ext> {
    let _cs = super::builder::census_hook::Scope::new("emit_steps");
    let mut wires: Vec<Ext> = Vec::with_capacity(steps.len());
    let mut zero: Option<Ext> = None;
    for (index, step) in steps.iter().enumerate() {
        let wire = match *step {
            Op::Fixed(value) => b.ext_const(&value),
            Op::Var(slot) => *values.get(slot as usize).unwrap_or_else(|| {
                panic!(
                    "step {index} reads factor {slot}, but only {} were supplied",
                    values.len()
                )
            }),
            Op::Add(a, c) => b.eadd(wires[a as usize], wires[c as usize]),
            Op::Sub(a, c) => b.esub(wires[a as usize], wires[c as usize]),
            Op::Mul(a, c) => b.emul(wires[a as usize], wires[c as usize]),
            Op::Neg(a) => {
                let unit = *zero.get_or_insert_with(|| b.ext_const(&FEE::zero()));
                b.esub(unit, wires[a as usize])
            }
        };
        wires.push(wire);
    }
    wires
}

/// The legacy steps, for [`super::whir_air`]'s oracle.
#[cfg(test)]
pub(crate) fn legacy_emit_steps_for_air(
    b: &mut LfmBuilder,
    steps: &[Op<GoldilocksExtension>],
    values: &[Ext],
) -> Vec<Ext> {
    legacy_emit_steps(b, steps, values)
}

#[cfg(test)]
mod kc_port_tests {
    use super::*;
    use crate::tables::types::{FE, GoldilocksExtension as GE};

    /// The ported DAG emission is the pre-port one instruction for instruction and scope mark for
    /// scope mark: constants pooled (a repeat, a zero, a release value), factors, every operation,
    /// a `Neg` with and without a zero constant before it.
    #[test]
    fn ported_steps_match_the_legacy_ones() {
        use super::super::builder::census_hook;
        let fee = |x: u64| FE::from(x).to_extension::<GE>();
        let progs: Vec<Vec<Op<GE>>> = vec![
            vec![
                Op::Var(0),
                Op::Neg(0),
                Op::Fixed(fee(3)),
                Op::Mul(1, 2),
                Op::Neg(3),
            ],
            vec![
                Op::Fixed(FEE::zero()),
                Op::Var(1),
                Op::Neg(1),
                Op::Add(0, 2),
                Op::Fixed(fee(3)),
                Op::Sub(3, 4),
            ],
            vec![
                Op::Fixed(fee(11)),
                Op::Fixed(fee(11)),
                Op::Var(2),
                Op::Mul(0, 2),
            ],
        ];
        for (uniform, closed) in [(false, false), (true, false), (true, true)] {
            let run = |legacy: bool| {
                census_hook::ON.with(|o| o.set(true));
                census_hook::N.with(|n| n.set(0));
                census_hook::MARKS.with(|m| m.borrow_mut().clear());
                let mut b = LfmBuilder::new().with_uniform_literals(uniform);
                b.intern_release(&[super::super::word::ext_word(&fee(11))]);
                if closed {
                    b.close_pool();
                }
                let v: Vec<Ext> = (0..3).map(|i| b.ext_lit(&fee(100 + i))).collect();
                for p in &progs {
                    let _ = if legacy {
                        legacy_emit_steps(&mut b, p, &v)
                    } else {
                        emit_steps(&mut b, p, &v)
                    };
                }
                census_hook::ON.with(|o| o.set(false));
                let marks = census_hook::MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
                format!("{:?} {:?}", b.instrs(), marks)
            };
            assert_eq!(run(true), run(false), "uniform {uniform} closed {closed}");
        }
    }
}
