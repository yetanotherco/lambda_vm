//! The bus argument's per-interaction emission (the prover's `lfm::whir_bus`), over decided
//! affine expressions.

use alloc::vec;
use alloc::vec::Vec;

use crate::{Code, ConstUse, KcBuild};

/// One affine term: its factor slot and how it folds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Term<L> {
    /// Coefficient one: the factor read directly.
    Unit(usize),
    /// Any other coefficient: its literal, multiplied in.
    Scaled(usize, L),
}

/// The affine's constant, decided.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tail<L> {
    /// A termless affine: one literal, zero included (the wire must exist).
    Literal(L),
    /// A zero constant after at least one term: nothing emitted.
    Skip,
    /// A nonzero constant after at least one term: its literal, added.
    Add(L),
}

/// `Σ c_j·f_{s_j} + k` with every value-dependent branch decided.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Affine<L> {
    pub terms: Vec<Term<L>>,
    pub tail: Tail<L>,
}

/// One interaction: its numerator, its bus id's pooled request, its elements in fingerprint order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Interaction<L> {
    pub numerator: Affine<L>,
    pub bus_id: ConstUse<L>,
    pub elements: Vec<Affine<L>>,
}

fn read<E: Copy>(values: &[E], slot: usize) -> E {
    match values.get(slot) {
        Some(v) => *v,
        None => panic!(
            "the bus reads factor {slot}, but only {} were supplied",
            values.len()
        ),
    }
}

/// Fold the affine expression as the host does: a unit coefficient needs no literal and a
/// leading term no multiply; a skipped tail emits nothing.
pub fn emit_affine<B: KcBuild>(b: &mut B, affine: &Affine<B::LitExt>, values: &[B::Ext]) -> B::Ext {
    let mut accumulated: Option<B::Ext> = None;
    for term in &affine.terms {
        accumulated = Some(match (accumulated, *term) {
            (None, Term::Unit(slot)) => read(values, slot),
            (None, Term::Scaled(slot, c)) => {
                let value = read(values, slot);
                let c = b.ext_lit(c);
                b.emul(c, value)
            }
            (Some(acc), Term::Unit(slot)) => {
                let value = read(values, slot);
                b.eadd(value, acc)
            }
            (Some(acc), Term::Scaled(slot, c)) => {
                let value = read(values, slot);
                let c = b.ext_lit(c);
                b.emul_add(c, value, acc)
            }
        });
    }
    match (accumulated, affine.tail) {
        (None, Tail::Literal(k)) => b.ext_lit(k),
        (Some(acc), Tail::Skip) => acc,
        (Some(acc), Tail::Add(k)) => {
            let k = b.ext_lit(k);
            b.eadd(acc, k)
        }
        (None, _) => panic!("a termless affine's tail is its literal"),
        (Some(_), Tail::Literal(_)) => panic!("an affine with terms has no literal tail"),
    }
}

/// The signed multiplicity and `z − fingerprint`: `α⁰` for the bus id and `α^{p+1}` for
/// element `p`.
pub fn emit_interaction<B: KcBuild>(
    b: &mut B,
    shape: &Interaction<B::LitExt>,
    z: B::Ext,
    alpha_powers: &[B::Ext],
    values: &[B::Ext],
) -> (B::Ext, B::Ext) {
    let numerator = emit_affine(b, &shape.numerator, values);
    let mut fingerprint = b.ext_const_use(shape.bus_id);
    for (index, element) in shape.elements.iter().enumerate() {
        let value = emit_affine(b, element, values);
        let power = match alpha_powers.get(index + 1) {
            Some(p) => *p,
            None => panic!(
                "bus element {index} rides alpha^{}, but only {} powers were supplied",
                index + 1,
                alpha_powers.len()
            ),
        };
        fingerprint = b.emul_add(power, value, fingerprint);
    }
    let denominator = b.esub(z, fingerprint);
    (numerator, denominator)
}

/// `eq_evals`: the table extended in reverse variable order, each parent split into branches
/// weighted by `1 − r_i` and `r_i`.
pub fn emit_eq_evals<B: KcBuild>(b: &mut B, point: &[B::Ext]) -> Vec<B::Ext> {
    let one = b.ext_code(Code::One);
    let mut table = vec![one; 1usize << point.len()];
    for (level, r) in point.iter().rev().enumerate() {
        let one_minus = b.esub(one, *r);
        let half = 1usize << level;
        for index in 0..half {
            let live = table[index];
            table[half + index] = b.emul(live, *r);
            table[index] = b.emul(live, one_minus);
        }
    }
    table
}
