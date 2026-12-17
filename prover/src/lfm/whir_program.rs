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
    let _cs = super::builder::census_hook::Scope::new("emit_program");
    let wires = emit_steps(b, program.steps(), values);
    wires[program.root() as usize]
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
