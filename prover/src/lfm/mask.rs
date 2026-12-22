//! Route-2 prototype, piece 6: mask primitives for a level-1 program fixed by its slot list.
//!
//! Every primitive has two forms. The constant form is today's emit-time specialisation and emits exactly
//! what the unmasked code emits (nothing for a pick, the plain assert for a present slot). The cell form
//! takes presence and height as hinted cells, so one program serves every block with the same tuple.
//!
//! - [`Presence`]: a slot is there (1) or absent (0). A cell is held boolean (`p·p = p`).
//! - [`Height`]: a slot's log height in unary over `max` levels, `u_k = 1` iff `height >= k`
//!   (`k = 1..=max`). Cells are held boolean and non-increasing (`u_{k+1}·(1 − u_k) = 0`), so the cells
//!   name exactly one height.
//! - [`one_hot`]: `e_0 = 1 − u_1`, `e_k = u_k − u_{k+1}`, `e_max = u_max`; one of them is 1.
//! - [`pick_by_height`]: `Σ_k e_k·v_k`, the value at the slot's height.
//! - [`masked_assert_ext`]: `p·(a − c) = 0`; [`mask_ext`]: `p·v`.

use crate::tables::types::{FE, FEE};

use super::builder::{Ext, Felt, LfmBuilder};

/// A slot's presence.
#[derive(Clone, Copy, Debug)]
pub enum Presence {
    Const(bool),
    Cell(Felt),
}

/// A slot's height: a constant `n <= max`, or unary cells `u_1..u_max`.
#[derive(Clone, Debug)]
pub enum Height {
    Const { n: usize, max: usize },
    Cell(Vec<Felt>),
}

impl Height {
    pub fn max(&self) -> usize {
        match self {
            Height::Const { max, .. } => *max,
            Height::Cell(bits) => bits.len(),
        }
    }
}

/// `x` held boolean: `x·x = x`.
fn assert_boolean(b: &mut LfmBuilder, x: Felt) {
    let sq = b.mul(x, x);
    b.assert_eq(sq, x);
}

/// A hinted presence cell, held boolean.
pub fn presence_cell(b: &mut LfmBuilder, x: Felt) -> Presence {
    assert_boolean(b, x);
    Presence::Cell(x)
}

/// Hinted unary height cells `u_1..u_max`, held boolean and non-increasing.
pub fn height_cells(b: &mut LfmBuilder, bits: Vec<Felt>) -> Height {
    for &u in &bits {
        assert_boolean(b, u);
    }
    if bits.len() >= 2 {
        let one = b.felt_const(FE::one());
        let zero = b.felt_const(FE::zero());
        for k in 1..bits.len() {
            // u_{k+1} · (1 − u_k) = 0
            let not_prev = b.sub(one, bits[k - 1]);
            let bad = b.mul(bits[k], not_prev);
            b.assert_eq(bad, zero);
        }
    }
    Height::Cell(bits)
}

/// The one-hot of a cell height: `e_0..e_max`. (The constant form has no cells: [`pick_by_height`] takes
/// the value at `n` directly.)
pub fn one_hot(b: &mut LfmBuilder, bits: &[Felt]) -> Vec<Felt> {
    let one = b.felt_const(FE::one());
    let mut e = Vec::with_capacity(bits.len() + 1);
    match bits.first() {
        None => e.push(one),
        Some(&u1) => e.push(b.sub(one, u1)),
    }
    for k in 0..bits.len() {
        e.push(match bits.get(k + 1) {
            Some(&next) => b.sub(bits[k], next),
            None => bits[k],
        });
    }
    e
}

/// The value at the slot's height: `values[height]`, `values.len() == max + 1`.
pub fn pick_by_height(b: &mut LfmBuilder, height: &Height, values: &[Ext]) -> Ext {
    assert_eq!(values.len(), height.max() + 1, "one value a height 0..=max");
    match height {
        Height::Const { n, .. } => values[*n],
        Height::Cell(bits) => {
            let e = one_hot(b, bits);
            let mut acc = b.emul_base(values[0], e[0]);
            for k in 1..values.len() {
                let term = b.emul_base(values[k], e[k]);
                acc = b.eadd(acc, term);
            }
            acc
        }
    }
}

/// `a = c` where the slot is present: the plain assert for a present constant slot, nothing for an absent
/// one, `p·(a − c) = 0` for a cell.
pub fn masked_assert_ext(b: &mut LfmBuilder, presence: Presence, a: Ext, c: Ext) {
    match presence {
        Presence::Const(true) => b.assert_eq_ext(a, c),
        Presence::Const(false) => {}
        Presence::Cell(p) => {
            let diff = b.esub(a, c);
            let masked = b.emul_base(diff, p);
            let zero = b.ext_const(&FEE::zero());
            b.assert_eq_ext(masked, zero);
        }
    }
}

/// `p·v`: `v` for a present constant slot, zero for an absent one.
pub fn mask_ext(b: &mut LfmBuilder, presence: Presence, v: Ext) -> Ext {
    match presence {
        Presence::Const(true) => v,
        Presence::Const(false) => b.ext_const(&FEE::zero()),
        Presence::Cell(p) => b.emul_base(v, p),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lfm::compiler::compile;
    use crate::lfm::executor::execute;
    use crate::lfm::word::{base_word, ext_word, word_as_ext};

    fn builder() -> LfmBuilder {
        LfmBuilder::new().with_wrap_hash(crate::lfm::edsl::WrapHash::Blake3)
    }

    fn ext(i: u64) -> FEE {
        let c = [i * 7 + 3, i + 11, i * i + 1, i * 5 + 2];
        FEE::new(core::array::from_fn(|k| FE::from(c[k])))
    }

    /// A program over hinted unary bits (arena 0) and `max + 1` hinted values (arena 1) that publishes
    /// the pick.
    fn pick_program(max: usize) -> crate::lfm::compiler::LfmProgram {
        let mut b = builder();
        let bits_arena = b.declare_arena(max as u32);
        let vals_arena = b.declare_arena((max + 1) as u32);
        let bits: Vec<Felt> = (0..max)
            .map(|i| b.hint_felt(bits_arena, i as u32))
            .collect();
        let values: Vec<Ext> = (0..=max)
            .map(|i| b.hint_word(vals_arena, i as u32).as_ext())
            .collect();
        let h = height_cells(&mut b, bits);
        let v = pick_by_height(&mut b, &h, &values);
        b.public(v.as_cell());
        compile(b.finish())
    }

    fn unary(n: usize, max: usize) -> Vec<u64> {
        (1..=max).map(|k| u64::from(k <= n)).collect()
    }

    fn arenas(bits: &[u64], max: usize) -> Vec<Vec<crate::lfm::word::LfmWord>> {
        vec![
            bits.iter().map(|&x| base_word(FE::from(x))).collect(),
            (0..=max as u64).map(|i| ext_word(&ext(i))).collect(),
        ]
    }

    #[test]
    fn the_cell_pick_is_the_value_at_every_height() {
        let max = 6;
        let program = pick_program(max);
        for n in 0..=max {
            let exec = execute(&program, &arenas(&unary(n, max), max))
                .expect("a monotone height executes");
            let got = word_as_ext(&exec.public_words[0].1).expect("an extension value");
            assert_eq!(got, ext(n as u64), "height {n}");
        }
    }

    #[test]
    fn non_monotone_or_non_boolean_height_bits_are_refused() {
        let max = 4;
        let program = pick_program(max);
        for bad in [
            vec![0, 1, 0, 0],
            vec![1, 0, 1, 0],
            vec![1, 1, 0, 1],
            vec![2, 0, 0, 0],
            vec![1, 1, 5, 0],
        ] {
            assert!(
                execute(&program, &arenas(&bad, max)).is_err(),
                "bits {bad:?} must be refused"
            );
        }
    }

    #[test]
    fn the_constant_forms_emit_what_the_unmasked_code_emits() {
        // A constant pick emits nothing.
        let mut b = builder();
        let vals: Vec<Ext> = (0..5).map(|i| b.ext_const(&ext(i))).collect();
        let before = b.emitted();
        let v = pick_by_height(&mut b, &Height::Const { n: 3, max: 4 }, &vals);
        assert_eq!(b.emitted(), before);
        assert_eq!(v.as_cell().addr(), vals[3].as_cell().addr());
        // A present constant slot's assert is the plain assert; an absent one emits nothing.
        let (x, y) = (vals[0], vals[1]);
        let mut plain = builder();
        let (px, py) = (plain.ext_const(&ext(0)), plain.ext_const(&ext(1)));
        let p0 = plain.emitted();
        plain.assert_eq_ext(px, py);
        let plain_rows = plain.emitted() - p0;
        let b0 = b.emitted();
        masked_assert_ext(&mut b, Presence::Const(true), x, y);
        assert_eq!(b.emitted() - b0, plain_rows);
        let b1 = b.emitted();
        masked_assert_ext(&mut b, Presence::Const(false), x, y);
        assert_eq!(b.emitted(), b1);
        assert_eq!(
            mask_ext(&mut b, Presence::Const(true), x).as_cell().addr(),
            x.as_cell().addr()
        );
    }

    /// A masked assert over a hinted presence: an absent slot passes a false equation, a present one
    /// is refused, a non-boolean presence is refused.
    #[test]
    fn a_masked_assert_binds_only_a_present_slot() {
        let mut b = builder();
        let arena = b.declare_arena(3);
        let p = b.hint_felt(arena, 0);
        let a = b.hint_word(arena, 1).as_ext();
        let c = b.hint_word(arena, 2).as_ext();
        let presence = presence_cell(&mut b, p);
        masked_assert_ext(&mut b, presence, a, c);
        let m = mask_ext(&mut b, presence, a);
        b.public(m.as_cell());
        let program = compile(b.finish());
        let run = |p: u64, a: FEE, c: FEE| {
            execute(
                &program,
                &[vec![base_word(FE::from(p)), ext_word(&a), ext_word(&c)]],
            )
        };
        // present, equal: passes and publishes a
        let exec = run(1, ext(4), ext(4)).expect("present and equal");
        assert_eq!(word_as_ext(&exec.public_words[0].1).unwrap(), ext(4));
        // absent, unequal: passes and publishes zero
        let exec = run(0, ext(4), ext(5)).expect("absent passes anything");
        assert_eq!(word_as_ext(&exec.public_words[0].1).unwrap(), FEE::zero());
        // present, unequal: refused
        assert!(
            run(1, ext(4), ext(5)).is_err(),
            "a present slot's false equation"
        );
        // non-boolean presence: refused
        assert!(run(2, ext(4), ext(4)).is_err(), "presence 2");
    }
}
