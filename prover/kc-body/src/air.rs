//! The AIR's constraint DAG and its batched roots (the prover's `lfm::whir_program` and
//! `lfm::whir_air`).

use alloc::vec::Vec;

use crate::{Code, ConstUse, KcBuild};

/// One step of a constraint DAG: a pooled constant (resolved before the body runs), a factor, or
/// an operation on earlier steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step<L> {
    Fixed(ConstUse<L>),
    Var(u32),
    Add(u32, u32),
    Sub(u32, u32),
    Mul(u32, u32),
    Neg(u32),
}

/// Every step's wire, in order; a `Neg` subtracts from one pooled zero, asked for once. The
/// steps are read once, in order (a caller outside K / C maps its DAG as it is read).
pub fn emit_steps<B: KcBuild>(
    b: &mut B,
    steps: impl ExactSizeIterator<Item = Step<B::LitExt>>,
    values: &[B::Ext],
) -> Vec<B::Ext> {
    b.enter("emit_steps");
    let mut wires: Vec<B::Ext> = Vec::with_capacity(steps.len());
    let mut zero: Option<B::Ext> = None;
    for (index, step) in steps.enumerate() {
        let wire = match step {
            Step::Fixed(c) => b.ext_const_use(c),
            Step::Var(slot) => match values.get(slot as usize) {
                Some(v) => *v,
                None => panic!(
                    "step {index} reads factor {slot}, but only {} were supplied",
                    values.len()
                ),
            },
            Step::Add(a, c) => b.eadd(wires[a as usize], wires[c as usize]),
            Step::Sub(a, c) => b.esub(wires[a as usize], wires[c as usize]),
            Step::Mul(a, c) => b.emul(wires[a as usize], wires[c as usize]),
            Step::Neg(a) => {
                let unit = match zero {
                    Some(z) => z,
                    None => {
                        let z = b.ext_code(Code::Zero);
                        zero = Some(z);
                        z
                    }
                };
                b.esub(unit, wires[a as usize])
            }
        };
        wires.push(wire);
    }
    b.leave("emit_steps");
    wires
}

/// A program's root step's wire.
pub fn emit_program<B: KcBuild>(
    b: &mut B,
    steps: impl ExactSizeIterator<Item = Step<B::LitExt>>,
    root: u32,
    values: &[B::Ext],
) -> B::Ext {
    b.enter("emit_program");
    let wires = emit_steps(b, steps, values);
    let out = wires[root as usize];
    b.leave("emit_program");
    out
}

/// `Σ_i β^i · node[root_i] · (selector_i ? v[slot_i] : 1)`: each root `(step, selector slot)`
/// batched with its `β` power; no root folds to one pooled zero.
pub fn emit_combine<B: KcBuild>(
    b: &mut B,
    steps: impl ExactSizeIterator<Item = Step<B::LitExt>>,
    roots: impl ExactSizeIterator<Item = (u32, Option<usize>)>,
    betas: &[B::Ext],
    values: &[B::Ext],
) -> B::Ext {
    b.enter("emit_combine");
    assert_eq!(
        betas.len(),
        roots.len(),
        "one beta power per batched root — the host's `beta_powers` length check"
    );
    let nodes = emit_steps(b, steps, values);
    let mut batched: Option<B::Ext> = None;
    for ((root, selector), &beta) in roots.zip(betas) {
        let mut term = nodes[root as usize];
        if let Some(slot) = selector {
            let gate = match values.get(slot) {
                Some(v) => *v,
                None => panic!(
                    "a root's selector reads factor {slot}, but only {} were supplied",
                    values.len()
                ),
            };
            term = b.emul(term, gate);
        }
        batched = Some(match batched {
            None => b.emul(beta, term),
            Some(accumulated) => b.emul_add(beta, term, accumulated),
        });
    }
    let out = match batched {
        Some(v) => v,
        None => b.ext_code(Code::Zero),
    };
    b.leave("emit_combine");
    out
}
