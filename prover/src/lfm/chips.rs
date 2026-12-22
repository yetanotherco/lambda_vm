//! The LFM chips: bus interactions and constraint sets.
//!
//! The fixed chip set's chips live here, and the lean tables' (`MUX`, `CAP`,
//! `CAP_READ`) beside them.
//!
//! Shared conventions (see `SOUNDNESS.md` and the design doc):
//! - each chip's trace = its instruction column group (preprocessed, leading
//!   columns, layout in [`super::layout`]) followed by the value columns
//!   defined here;
//! - one sign convention machine-wide: writes are senders with
//!   `Multiplicity::Column(mult)` (a preprocessed column), reads are
//!   receivers gated by selectors / `is_real` (also preprocessed); no
//!   `Negated` forms anywhere;
//! - the `LfmMem` token is `(addr, v0, v1, v2, v3)`; base values carry
//!   constant-zero high lanes *in the tuple*, so a base cell cannot smuggle
//!   extension lanes;
//! - in-AIR checks are per-op algebra plus belt-over-suspenders booleanity;
//!   uniqueness/acyclicity/mult-equality/one-hot-ness are the admission
//!   validator's (`SOUNDNESS.md` §2).

use stark::constraints::builder::{ConstraintBuilder, ConstraintSet};
use stark::lookup::{BusInteraction, BusValue, LinearTerm, Multiplicity, Packing};

use crate::tables::types::{BusId, EXT_DEGREE, GoldilocksExtension, GoldilocksField};

type F = GoldilocksField;
type E = GoldilocksExtension;

fn direct(col: usize) -> BusValue {
    BusValue::Packed {
        start_column: col,
        packing: Packing::Direct,
    }
}

fn zero() -> BusValue {
    BusValue::constant(0)
}

/// A word value spread over four adjacent columns.
fn word(cols_start: usize) -> [BusValue; 4] {
    [
        direct(cols_start),
        direct(cols_start + 1),
        direct(cols_start + 2),
        direct(cols_start + 3),
    ]
}

/// `Σ` of a run of selector columns, as a LogUp multiplicity (= is_real).
fn selector_sum(first: usize, count: usize) -> Multiplicity {
    Multiplicity::Linear(
        (0..count)
            .map(|i| LinearTerm::ColumnUnsigned {
                coefficient: 1,
                column: first + i,
            })
            .collect(),
    )
}

/// A base-value memory token: `(addr, v, 0, 0, 0)`.
fn base_token(addr_col: usize, val_col: usize) -> Vec<BusValue> {
    vec![direct(addr_col), direct(val_col), zero(), zero(), zero()]
}

/// An ext-value memory token: `(addr, v0, v1, v2, 0)` — lane 3 is a tuple
/// constant, which is exactly what pins ext cells to lane-3-zero. Under the
/// PoC feature `ext4` the quartic fills all four lanes (`(addr, v0..v3)`), so
/// that typing is gone (EXT4-MAP section 10).
fn ext_token(addr_col: usize, lanes_start: usize) -> Vec<BusValue> {
    let mut v = vec![direct(addr_col)];
    v.extend((0..EXT_DEGREE).map(|j| direct(lanes_start + j)));
    v.extend((EXT_DEGREE..4).map(|_| zero()));
    v
}

/// A full-word memory token: `(addr, v0..v3)`.
fn word_token(addr_col: usize, lanes_start: usize) -> Vec<BusValue> {
    let mut v = vec![direct(addr_col)];
    v.extend(word(lanes_start));
    v
}

// =========================================================================
// LFM_CONST — pooled constants (all instruction data preprocessed)
// =========================================================================

pub mod const_ {
    use super::*;

    pub mod cols {
        pub use crate::lfm::layout::const_::*;
        /// All-zero main column: the commit path expects a non-empty
        /// non-preprocessed subset (KECCAK_RC precedent).
        pub const PAD: usize = PREP_WIDTH;
        pub const NUM_COLUMNS: usize = PREP_WIDTH + 1;
    }

    pub fn bus_interactions() -> Vec<BusInteraction> {
        vec![BusInteraction::sender(
            BusId::LfmMem,
            Multiplicity::Column(cols::MULT),
            word_token(cols::ADDR, cols::V0),
        )]
    }
}

// =========================================================================
// LFM_BALU — Goldilocks ALU
// =========================================================================

pub mod balu {
    use super::*;

    pub mod cols {
        pub use crate::lfm::layout::balu::*;
        pub const A: usize = PREP_WIDTH;
        pub const B: usize = PREP_WIDTH + 1;
        pub const C: usize = PREP_WIDTH + 2;
        pub const OUT: usize = PREP_WIDTH + 3;
        pub const NUM_COLUMNS: usize = PREP_WIDTH + 4;
    }

    pub fn bus_interactions() -> Vec<BusInteraction> {
        vec![
            BusInteraction::receiver(
                BusId::LfmMem,
                selector_sum(cols::SEL_ADD, cols::NUM_SELECTORS),
                base_token(cols::A_ADDR, cols::A),
            ),
            BusInteraction::receiver(
                BusId::LfmMem,
                selector_sum(cols::SEL_ADD, cols::NUM_SELECTORS),
                base_token(cols::B_ADDR, cols::B),
            ),
            BusInteraction::receiver(
                BusId::LfmMem,
                Multiplicity::Column(cols::SEL_MULADD),
                base_token(cols::C_ADDR, cols::C),
            ),
            BusInteraction::sender(
                BusId::LfmMem,
                Multiplicity::Column(cols::MULT),
                base_token(cols::OUT_ADDR, cols::OUT),
            ),
        ]
    }

    /// `LFM_BALU`'s constraints. Every production build takes the default;
    /// the fields are test-only mutants, a constraint left out to show what
    /// refuses a forgery (`test_mutant`).
    #[derive(Clone, Copy, Debug, Default)]
    pub struct BaluConstraints {
        /// Test only: the multiplication `a·b − out` left out (a mutant).
        #[cfg(test)]
        pub drop_mul: bool,
        /// Test only: the division `b·out − a` left out (a mutant).
        #[cfg(test)]
        pub drop_div: bool,
    }

    impl ConstraintSet<F, E> for BaluConstraints {
        fn max_degree(&self) -> usize {
            3
        }

        fn eval<B: ConstraintBuilder<F, E>>(&self, b: &mut B) {
            let a = b.main(0, cols::A);
            let bb = b.main(0, cols::B);
            let c = b.main(0, cols::C);
            let out = b.main(0, cols::OUT);
            let sel = |b: &B, i: usize| b.main(0, cols::SEL_ADD + i);

            // idx 0: add — sel·(a + b − out)
            b.emit_base(0, sel(b, 0) * (a.clone() + bb.clone() - out.clone()));
            // idx 1: sub — sel·(a − b − out)
            b.emit_base(1, sel(b, 1) * (a.clone() - bb.clone() - out.clone()));
            // idx 2: mul — sel·(a·b − out)
            let mul = sel(b, 2) * (a.clone() * bb.clone() - out.clone());
            #[cfg(test)]
            let mul = if self.drop_mul {
                out.clone() - out.clone()
            } else {
                mul
            };
            b.emit_base(2, mul);
            // idx 3: div as reversed mul — sel·(b·out − a). With b = 0 this
            // forces a = 0 and leaves out free (the executor pins 0/0 = 1):
            // the assert-via-division mechanism, and the free quotient
            // `edsl::is_nonzero` multiplies back by zero.
            let div = sel(b, 3) * (bb.clone() * out.clone() - a.clone());
            #[cfg(test)]
            let div = if self.drop_div {
                out.clone() - out.clone()
            } else {
                div
            };
            b.emit_base(3, div);
            // idx 4: mul-add — sel·(a·b + c − out) (the Horner step)
            b.emit_base(4, sel(b, 4) * (a * bb + c - out));
            // idx 5: selector sum-boolean (belt; one-hot is the validator's)
            let sum = (1..cols::NUM_SELECTORS).fold(sel(b, 0), |acc, i| acc + sel(b, i));
            let one = b.one();
            b.emit_base(5, sum.clone() * (one - sum));
        }
    }
}

// =========================================================================
// LFM_XALU — extension ALU: Fp3 on word lanes 0–2 (w³ = 2), or Fp4 on all four
// lanes (v⁴ = 7) under the PoC feature `ext4`
// =========================================================================

pub mod xalu {
    use super::*;

    pub mod cols {
        pub use crate::lfm::layout::xalu::*;
        use crate::tables::types::EXT_DEGREE as D;
        // One column group of `D` lanes an operand (`D` = 3 on the cubic,
        // 4 under `ext4`).
        pub const A0: usize = PREP_WIDTH;
        pub const B0: usize = PREP_WIDTH + D;
        pub const C0: usize = PREP_WIDTH + 2 * D;
        pub const OUT0: usize = PREP_WIDTH + 3 * D;
        pub const NUM_COLUMNS: usize = PREP_WIDTH + 4 * D;
    }

    pub fn bus_interactions() -> Vec<BusInteraction> {
        vec![
            BusInteraction::receiver(
                BusId::LfmMem,
                selector_sum(cols::SEL_ADD, cols::NUM_SELECTORS),
                ext_token(cols::A_ADDR, cols::A0),
            ),
            BusInteraction::receiver(
                BusId::LfmMem,
                selector_sum(cols::SEL_ADD, cols::NUM_SELECTORS),
                ext_token(cols::B_ADDR, cols::B0),
            ),
            BusInteraction::receiver(
                BusId::LfmMem,
                Multiplicity::Column(cols::SEL_MULADD),
                ext_token(cols::C_ADDR, cols::C0),
            ),
            BusInteraction::sender(
                BusId::LfmMem,
                Multiplicity::Column(cols::MULT),
                ext_token(cols::OUT_ADDR, cols::OUT0),
            ),
        ]
    }

    #[derive(Clone, Copy)]
    pub struct XaluConstraints;

    impl XaluConstraints {
        /// The three product lanes of `X·Y` in `Fp[w]/(w³ − 2)`:
        /// `p0 = x0y0 + 2(x1y2 + x2y1)`, `p1 = x0y1 + x1y0 + 2·x2y2`,
        /// `p2 = x0y2 + x1y1 + x2y0` (matches `Degree3GoldilocksExtensionField::mul`).
        #[cfg(not(feature = "ext4"))]
        pub(crate) fn product<B: ConstraintBuilder<F, E>>(
            b: &B,
            x0: usize,
            y0: usize,
        ) -> [B::Expr; EXT_DEGREE] {
            let x = |i: usize| b.main(0, x0 + i);
            let y = |i: usize| b.main(0, y0 + i);
            let two = b.const_base(2);
            [
                x(0) * y(0) + two.clone() * (x(1) * y(2) + x(2) * y(1)),
                x(0) * y(1) + x(1) * y(0) + two * x(2) * y(2),
                x(0) * y(2) + x(1) * y(1) + x(2) * y(0),
            ]
        }

        /// The four product lanes of `X·Y` in `Fp[v]/(v⁴ − 7)` (feature `ext4`):
        /// `p0 = x0y0 + 7(x1y3 + x2y2 + x3y1)`, `p1 = x0y1 + x1y0 + 7(x2y3 + x3y2)`,
        /// `p2 = x0y2 + x1y1 + x2y0 + 7·x3y3`, `p3 = x0y3 + x1y2 + x2y1 + x3y0`
        /// (matches `Degree4GoldilocksExtensionField::mul`). Degree 2, like the cubic's.
        #[cfg(feature = "ext4")]
        pub(crate) fn product<B: ConstraintBuilder<F, E>>(
            b: &B,
            x0: usize,
            y0: usize,
        ) -> [B::Expr; EXT_DEGREE] {
            let x = |i: usize| b.main(0, x0 + i);
            let y = |i: usize| b.main(0, y0 + i);
            let seven = b.const_base(7);
            [
                x(0) * y(0) + seven.clone() * (x(1) * y(3) + x(2) * y(2) + x(3) * y(1)),
                x(0) * y(1) + x(1) * y(0) + seven.clone() * (x(2) * y(3) + x(3) * y(2)),
                x(0) * y(2) + x(1) * y(1) + x(2) * y(0) + seven * x(3) * y(3),
                x(0) * y(3) + x(1) * y(2) + x(2) * y(1) + x(3) * y(0),
            ]
        }
    }

    impl ConstraintSet<F, E> for XaluConstraints {
        fn max_degree(&self) -> usize {
            3
        }

        fn eval<B: ConstraintBuilder<F, E>>(&self, b: &mut B) {
            let sel = |b: &B, i: usize| b.main(0, cols::SEL_ADD + i);
            let lane = |b: &B, base: usize, j: usize| b.main(0, base + j);

            // `D` lanes an operand: on the cubic the indices below are
            // 0–2 add, 3–5 sub, 6–8 mul, 9–11 div, 12–14 mul-add, 15–17
            // mul-base, 18–19 MulBase's B lanes, 20 the selector (21 in all);
            // under `ext4` the same layout at `D` = 4 (28 in all).
            const D: usize = EXT_DEGREE;
            // idx [0, D) add / [D, 2D) sub: componentwise.
            for j in 0..D {
                let a = lane(b, cols::A0, j);
                let bb = lane(b, cols::B0, j);
                let out = lane(b, cols::OUT0, j);
                b.emit_base(j, sel(b, 0) * (a.clone() + bb.clone() - out.clone()));
                b.emit_base(D + j, sel(b, 1) * (a - bb - out));
            }
            // idx [2D, 3D) mul: P(A, B) = OUT.
            let p_ab = Self::product(b, cols::A0, cols::B0);
            for (j, p) in p_ab.into_iter().enumerate() {
                b.emit_base(2 * D + j, sel(b, 2) * (p - lane(b, cols::OUT0, j)));
            }
            // idx [3D, 4D) div as reversed mul: P(B, OUT) = A (0/0 = (1,0,..)
            // in the executor; x/0 unprovable — the ext assert mechanism).
            let p_bout = Self::product(b, cols::B0, cols::OUT0);
            for (j, p) in p_bout.into_iter().enumerate() {
                b.emit_base(3 * D + j, sel(b, 3) * (p - lane(b, cols::A0, j)));
            }
            // idx [4D, 5D) mul-add: P(A, B) + C = OUT.
            let p_ab = Self::product(b, cols::A0, cols::B0);
            for (j, p) in p_ab.into_iter().enumerate() {
                b.emit_base(
                    4 * D + j,
                    sel(b, 4) * (p + lane(b, cols::C0, j) - lane(b, cols::OUT0, j)),
                );
            }
            // idx [5D, 6D) mul-base: OUT_j = A_j · B0.
            for j in 0..D {
                b.emit_base(
                    5 * D + j,
                    sel(b, 5)
                        * (lane(b, cols::A0, j) * lane(b, cols::B0, 0) - lane(b, cols::OUT0, j)),
                );
            }
            // idx [6D, 7D − 1): MulBase's operand is a base word — the shared
            // B lanes 1..D must vanish on its rows or the received token
            // would not match any base writer's.
            for j in 1..D {
                b.emit_base(6 * D + j - 1, sel(b, 5) * lane(b, cols::B0, j));
            }
            // idx 7D − 1: selector sum-boolean.
            let sum = (1..cols::NUM_SELECTORS).fold(sel(b, 0), |acc, i| acc + sel(b, i));
            let one = b.one();
            b.emit_base(7 * D - 1, sum.clone() * (one - sum));
        }
    }
}

// =========================================================================
// LFM_SELECT — conditional cell swap
// =========================================================================

pub mod select {
    use super::*;

    pub mod cols {
        pub use crate::lfm::layout::select::*;
        pub const BIT: usize = PREP_WIDTH;
        pub const INL0: usize = PREP_WIDTH + 1; // ..+4
        pub const INR0: usize = PREP_WIDTH + 5; // ..+8
        pub const OUTL0: usize = PREP_WIDTH + 9; // ..+12
        pub const OUTR0: usize = PREP_WIDTH + 13; // ..+16
        pub const NUM_COLUMNS: usize = PREP_WIDTH + 17;
    }

    pub fn bus_interactions() -> Vec<BusInteraction> {
        vec![
            BusInteraction::receiver(
                BusId::LfmMem,
                Multiplicity::Column(cols::IS_REAL),
                base_token(cols::BIT_ADDR, cols::BIT),
            ),
            BusInteraction::receiver(
                BusId::LfmMem,
                Multiplicity::Column(cols::IS_REAL),
                word_token(cols::INL_ADDR, cols::INL0),
            ),
            BusInteraction::receiver(
                BusId::LfmMem,
                Multiplicity::Column(cols::IS_REAL),
                word_token(cols::INR_ADDR, cols::INR0),
            ),
            BusInteraction::sender(
                BusId::LfmMem,
                Multiplicity::Column(cols::MULT_L),
                word_token(cols::OUTL_ADDR, cols::OUTL0),
            ),
            BusInteraction::sender(
                BusId::LfmMem,
                Multiplicity::Column(cols::MULT_R),
                word_token(cols::OUTR_ADDR, cols::OUTR0),
            ),
        ]
    }

    #[derive(Clone, Copy)]
    pub struct SelectConstraints;

    impl ConstraintSet<F, E> for SelectConstraints {
        fn max_degree(&self) -> usize {
            2
        }

        fn eval<B: ConstraintBuilder<F, E>>(&self, b: &mut B) {
            // idx 0: bit booleanity (belt over suspenders — a witness bit
            // exists, so it is constrained here and not only vouched).
            let bit = b.main(0, cols::BIT);
            let one = b.one();
            b.emit_base(0, bit.clone() * (one - bit));
            // idx 1–4 / 5–8: out_l = in_l + bit·(in_r − in_l); out_r mirrored.
            // Trivially satisfied on zero-filled padding rows.
            for j in 0..4 {
                let bit = b.main(0, cols::BIT);
                let inl = b.main(0, cols::INL0 + j);
                let inr = b.main(0, cols::INR0 + j);
                let outl = b.main(0, cols::OUTL0 + j);
                b.emit_base(
                    1 + j,
                    outl - (inl.clone() + bit.clone() * (inr.clone() - inl.clone())),
                );
                let outr = b.main(0, cols::OUTR0 + j);
                b.emit_base(5 + j, outr - (inr.clone() + bit * (inl - inr)));
            }
        }
    }
}

// =========================================================================
// LEAN_MUX — a one-output select (the W-LFM prover's lean table)
// =========================================================================

pub mod mux {
    use super::*;

    pub mod cols {
        pub use crate::lfm::layout::mux::*;
        pub const BIT: usize = PREP_WIDTH;
        pub const INL0: usize = PREP_WIDTH + 1; // ..+4
        pub const INR0: usize = PREP_WIDTH + 5; // ..+8
        pub const OUT0: usize = PREP_WIDTH + 9; // ..+12
        pub const NUM_COLUMNS: usize = PREP_WIDTH + 13;
    }

    /// `LFM_SELECT`'s three receives and its left send: the bit and both arms
    /// read on every real row, the chosen arm written with its multiplicity.
    pub fn bus_interactions() -> Vec<BusInteraction> {
        vec![
            BusInteraction::receiver(
                BusId::LfmMem,
                Multiplicity::Column(cols::IS_REAL),
                base_token(cols::BIT_ADDR, cols::BIT),
            ),
            BusInteraction::receiver(
                BusId::LfmMem,
                Multiplicity::Column(cols::IS_REAL),
                word_token(cols::INL_ADDR, cols::INL0),
            ),
            BusInteraction::receiver(
                BusId::LfmMem,
                Multiplicity::Column(cols::IS_REAL),
                word_token(cols::INR_ADDR, cols::INR0),
            ),
            BusInteraction::sender(
                BusId::LfmMem,
                Multiplicity::Column(cols::MULT),
                word_token(cols::OUT_ADDR, cols::OUT0),
            ),
        ]
    }

    /// `LFM_SELECT`'s constraints with the right output gone: the bit
    /// boolean, `out = in_l + bit·(in_r − in_l)` lane by lane.
    #[derive(Clone, Copy, Debug, Default)]
    pub struct MuxConstraints {
        /// Test only: the choice `out = in_l + bit·(in_r − in_l)` left out
        /// (a mutant).
        #[cfg(test)]
        pub drop_choice: bool,
    }

    impl ConstraintSet<F, E> for MuxConstraints {
        fn max_degree(&self) -> usize {
            2
        }

        fn eval<B: ConstraintBuilder<F, E>>(&self, b: &mut B) {
            let bit = b.main(0, cols::BIT);
            let one = b.one();
            b.emit_base(0, bit.clone() * (one - bit));
            for j in 0..4 {
                let bit = b.main(0, cols::BIT);
                let inl = b.main(0, cols::INL0 + j);
                let inr = b.main(0, cols::INR0 + j);
                let out = b.main(0, cols::OUT0 + j);
                #[cfg(test)]
                if self.drop_choice {
                    b.emit_base(1 + j, out.clone() - out);
                    continue;
                }
                b.emit_base(1 + j, out - (inl.clone() + bit * (inr - inl)));
            }
        }
    }
}

// =========================================================================
// LEAN_CAP / LEAN_CAP_READ — an authenticated cap read at a computed index
// (the W-LFM prover's lean tables)
// =========================================================================

/// The `(tag, index, word)` tuple on `BusId::CapLookup`.
fn cap_tuple(tag: usize, index: usize, word0: usize) -> Vec<BusValue> {
    let mut v = vec![direct(tag), direct(index)];
    v.extend(word(word0));
    v
}

pub mod cap {
    use super::*;

    pub mod cols {
        pub use crate::lfm::layout::cap::*;
        /// The node's word, as its cell holds it.
        pub const W0: usize = PREP_WIDTH; // ..+3
        /// The reads of this node: a witness the prover sets, as the lean
        /// byte table's counts are.
        pub const M: usize = PREP_WIDTH + 4;
        pub const NUM_COLUMNS: usize = PREP_WIDTH + 5;
    }

    /// A table row's interactions: its node's cell read once (`IS_REAL`), the
    /// `(tag, index, word)` it offers received `M` times, and on a table's
    /// index-0 row the handle written (`(H_ADDR, TAG)`, `H_MULT` times).
    /// `drop_node_read` is a TEST mutant: the table's word no longer bound to
    /// the node's cell.
    pub fn bus_interactions_with(drop_node_read: bool) -> Vec<BusInteraction> {
        let mut v = Vec::with_capacity(3);
        if !drop_node_read {
            v.push(BusInteraction::receiver(
                BusId::LfmMem,
                Multiplicity::Column(cols::IS_REAL),
                word_token(cols::NODE_ADDR, cols::W0),
            ));
        }
        v.push(BusInteraction::receiver(
            BusId::CapLookup,
            Multiplicity::Column(cols::M),
            cap_tuple(cols::TAG, cols::INDEX, cols::W0),
        ));
        v.push(BusInteraction::sender(
            BusId::LfmMem,
            Multiplicity::Column(cols::H_MULT),
            base_token(cols::H_ADDR, cols::TAG),
        ));
        v
    }

    pub fn bus_interactions() -> Vec<BusInteraction> {
        bus_interactions_with(false)
    }

    /// `M · (1 − IS_REAL) = 0`: a row that is not a node's (padding) offers
    /// nothing. Its word is free (its node read is off), so a count there
    /// would offer a forged `(0, 0, word)`.
    #[derive(Clone, Copy, Debug, Default)]
    pub struct CapConstraints {
        /// Test only: the padding gate left out (a mutant).
        pub drop_real_gate: bool,
    }

    impl ConstraintSet<F, E> for CapConstraints {
        fn max_degree(&self) -> usize {
            2
        }

        fn eval<B: ConstraintBuilder<F, E>>(&self, b: &mut B) {
            let m = b.main(0, cols::M);
            let real = b.main(0, cols::IS_REAL);
            let one = b.one();
            if self.drop_real_gate {
                b.emit_base(0, m.clone() - m);
            } else {
                b.emit_base(0, m * (one - real));
            }
        }
    }
}

pub mod cap_read {
    use super::*;

    pub mod cols {
        pub use crate::lfm::layout::cap_read::*;
        /// The handle's value: the table's tag.
        pub const TAG: usize = PREP_WIDTH;
        /// The index cell's value.
        pub const INDEX: usize = PREP_WIDTH + 1;
        /// The word read.
        pub const OUT0: usize = PREP_WIDTH + 2; // ..+5
        pub const NUM_COLUMNS: usize = PREP_WIDTH + 6;
    }

    /// A read's interactions: the handle and the index cell read, the
    /// `(tag, index, out)` looked up once, and `out` written with its reads.
    /// No constraint: the lookup is the whole check.
    pub fn bus_interactions() -> Vec<BusInteraction> {
        vec![
            BusInteraction::receiver(
                BusId::LfmMem,
                Multiplicity::Column(cols::IS_REAL),
                base_token(cols::HANDLE_ADDR, cols::TAG),
            ),
            BusInteraction::receiver(
                BusId::LfmMem,
                Multiplicity::Column(cols::IS_REAL),
                base_token(cols::INDEX_ADDR, cols::INDEX),
            ),
            BusInteraction::sender(
                BusId::CapLookup,
                Multiplicity::Column(cols::IS_REAL),
                cap_tuple(cols::TAG, cols::INDEX, cols::OUT0),
            ),
            BusInteraction::sender(
                BusId::LfmMem,
                Multiplicity::Column(cols::MULT),
                word_token(cols::OUT_ADDR, cols::OUT0),
            ),
        ]
    }
}

// =========================================================================
// LFM_BITDEC — canonical 64-bit decomposition over p = 2^64 − 2^32 + 1
// =========================================================================

pub mod bitdec {
    use super::*;

    pub mod cols {
        pub use crate::lfm::layout::bitdec::*;
        pub const BITS0: usize = PREP_WIDTH; // 64 bit columns, low-to-high
        pub const Z: usize = PREP_WIDTH + NUM_BITS;
        pub const GINV: usize = PREP_WIDTH + NUM_BITS + 1;
        pub const NUM_COLUMNS: usize = PREP_WIDTH + NUM_BITS + 2;
    }

    pub fn bus_interactions() -> Vec<BusInteraction> {
        // The received value is the recomposition Σ 2^i·B_i, expressed as a
        // linear bus value over the bit columns — no input column needed.
        let recomposition = BusValue::Linear(
            (0..cols::NUM_BITS)
                .map(|i| LinearTerm::ColumnUnsigned {
                    coefficient: 1u64 << i,
                    column: cols::BITS0 + i,
                })
                .collect(),
        );
        let mut interactions = vec![BusInteraction::receiver(
            BusId::LfmMem,
            Multiplicity::Column(cols::IS_REAL),
            vec![direct(cols::IN_ADDR), recomposition, zero(), zero(), zero()],
        )];
        for i in 0..cols::NUM_BITS {
            interactions.push(BusInteraction::sender(
                BusId::LfmMem,
                Multiplicity::Column(cols::bit_mult(i)),
                base_token(cols::bit_addr(i), cols::BITS0 + i),
            ));
        }
        // The two BIG-ENDIAN halves, as linear forms over the SAME bit
        // columns booleanity and canonicity already pin: bit `8k + j` of
        // half-word `h` (h = 0 is the value's HIGH word — it leads in
        // big-endian order) lands at byte `3 − k`, so its weight is
        // `2^(j + 8(3 − k))`. No value column, no constraint: the senders
        // are functions of already-constrained columns.
        for (h, first) in [(0usize, 32usize), (1, 0)] {
            let half = BusValue::Linear(
                (0..4)
                    .flat_map(|k| (0..8).map(move |j| (k, j)))
                    .map(|(k, j)| LinearTerm::ColumnUnsigned {
                        coefficient: 1u64 << (j + 8 * (3 - k)),
                        column: cols::BITS0 + first + 8 * k + j,
                    })
                    .collect(),
            );
            let (addr, mult) = if h == 0 {
                (cols::HALF0_ADDR, cols::HALF0_MULT)
            } else {
                (cols::HALF1_ADDR, cols::HALF1_MULT)
            };
            interactions.push(BusInteraction::sender(
                BusId::LfmMem,
                Multiplicity::Column(mult),
                vec![direct(addr), half, zero(), zero(), zero()],
            ));
        }
        interactions
    }

    #[derive(Clone, Copy)]
    pub struct BitDecConstraints;

    impl ConstraintSet<F, E> for BitDecConstraints {
        fn max_degree(&self) -> usize {
            3
        }

        fn eval<B: ConstraintBuilder<F, E>>(&self, b: &mut B) {
            // idx 0–63: booleanity.
            for i in 0..cols::NUM_BITS {
                let bit = b.main(0, cols::BITS0 + i);
                let one = b.one();
                b.emit_base(i, bit.clone() * (one - bit));
            }
            // Canonicity: p − 1 = (2^32 − 1)·2^32, i.e. 32 ones ‖ 32 zeros,
            // so value < p ⟺ (top 32 bits all ones ⇒ bottom 32 bits zero).
            // G = (2^32 − 1) − Σ_{i=32..63} 2^{i−32}·B_i; witnesses Z ("top
            // all ones"), GINV (= G⁻¹ when G ≠ 0).
            let top = (0..32).fold(None::<B::Expr>, |acc, k| {
                let term = b.const_base(1u64 << k) * b.main(0, cols::BITS0 + 32 + k);
                Some(match acc {
                    None => term,
                    Some(a) => a + term,
                })
            });
            let g = b.const_base(0xFFFF_FFFF) - top.expect("nonempty");
            let z = b.main(0, cols::Z);
            let ginv = b.main(0, cols::GINV);
            // idx 64: Z·G = 0 — G ≠ 0 forces Z = 0.
            b.emit_base(64, z.clone() * g.clone());
            // idx 65: IS_REAL·(1 − Z − G·GINV) = 0 — G = 0 forces Z = 1.
            // Gated by IS_REAL so zero-filled padding rows satisfy it.
            let is_real = b.main(0, cols::IS_REAL);
            let one = b.one();
            b.emit_base(65, is_real * (one - z.clone() - g * ginv));
            // idx 66: Z·(Σ_{i<32} 2^i·B_i) = 0 — top all ones ⇒ bottom zero.
            let low = (0..32).fold(None::<B::Expr>, |acc, k| {
                let term = b.const_base(1u64 << k) * b.main(0, cols::BITS0 + k);
                Some(match acc {
                    None => term,
                    Some(a) => a + term,
                })
            });
            b.emit_base(66, z * low.expect("nonempty"));
        }
    }
}

// =========================================================================
// LFM_LANES — word ↔ lane conversion (Pack / Unpack)
// =========================================================================
//
// Discovered as a real ISA gap in Milestone C: challenges are squeezed from
// the sponge as *cells*, but the ALU consumes base/ext operands, and no
// composition of the original eight ops can cross that boundary. The chip
// has NO constraints — the shared value columns appearing in both the word
// token and the four lane tokens IS the semantics.

pub mod lanes {
    use super::*;

    pub mod cols {
        pub use crate::lfm::layout::lanes::*;
        pub const V0: usize = PREP_WIDTH; // ..V3
        pub const NUM_COLUMNS: usize = PREP_WIDTH + 4;
    }

    pub fn bus_interactions() -> Vec<BusInteraction> {
        let mut interactions = vec![
            // Pack rows write the assembled word; Unpack rows read one.
            BusInteraction::sender(
                BusId::LfmMem,
                Multiplicity::Column(cols::WORD_MULT),
                word_token(cols::WORD_ADDR, cols::V0),
            ),
            BusInteraction::receiver(
                BusId::LfmMem,
                Multiplicity::Column(cols::MODE_UNPACK),
                word_token(cols::WORD_ADDR, cols::V0),
            ),
        ];
        for i in 0..4 {
            // Unpack rows write the four lanes; Pack rows read them.
            interactions.push(BusInteraction::sender(
                BusId::LfmMem,
                Multiplicity::Column(cols::LANE_MULT0 + i),
                base_token(cols::LANE_ADDR0 + i, cols::V0 + i),
            ));
            interactions.push(BusInteraction::receiver(
                BusId::LfmMem,
                Multiplicity::Column(cols::MODE_PACK),
                base_token(cols::LANE_ADDR0 + i, cols::V0 + i),
            ));
        }
        interactions
    }

    /// `LFM_LANES`' constraints: none in today's format. Under witness
    /// multiplicities (`gate`, the level's `witness_mult` lever) the send
    /// counts are the prover's, and the chip's one address column per
    /// direction is a SEND address on one mode's rows and a RECEIVE address on
    /// the other's: an Unpack row that also sent its word `(WORD_ADDR, V)` once
    /// would cancel its own read of that word for ANY `V`. The gates
    /// `WORD_MULT·(1 − MODE_PACK) = 0` and `LANE_MULT_i·(1 − MODE_UNPACK) = 0`
    /// make a word a Pack row's send alone and a lane an Unpack row's alone
    /// (and both zero on padding rows).
    ///
    /// ⛔ SOUNDNESS: under witness multiplicities these five gates are
    /// load-bearing (`witness_mult_tests`).
    #[derive(Clone, Copy, Debug, Default)]
    pub struct LanesConstraints {
        /// The witness-multiplicity gates on (the level's lever).
        pub gate: bool,
    }

    /// The lanes constraints a chip set under witness multiplicities `witness_mult` takes (a
    /// test's mutant drops the gates).
    pub fn constraints(witness_mult: bool) -> LanesConstraints {
        #[cfg(test)]
        if test_gate::dropped() {
            return LanesConstraints { gate: false };
        }
        LanesConstraints { gate: witness_mult }
    }

    impl ConstraintSet<F, E> for LanesConstraints {
        fn eval<B: ConstraintBuilder<F, E>>(&self, b: &mut B) {
            if !self.gate {
                return;
            }
            let one = b.one();
            let word = b.main(0, cols::WORD_MULT);
            let pack = b.main(0, cols::MODE_PACK);
            b.emit_base(0, word * (one.clone() - pack));
            for i in 0..4 {
                let lane = b.main(0, cols::LANE_MULT0 + i);
                let unpack = b.main(0, cols::MODE_UNPACK);
                b.emit_base(1 + i, lane * (one.clone() - unpack));
            }
        }
    }

    /// Test mutant: on this thread, the lanes gates are left out of a chip set built under
    /// witness multiplicities (`witness_mult_prove_tests`: the gates are load-bearing).
    #[cfg(test)]
    pub(crate) mod test_gate {
        use std::cell::Cell;

        thread_local! {
            static DROP: Cell<bool> = const { Cell::new(false) };
        }

        pub(crate) struct Override(bool);

        impl Drop for Override {
            fn drop(&mut self) {
                DROP.with(|c| c.set(self.0));
            }
        }

        pub(crate) fn drop_gate() -> Override {
            Override(DROP.with(|c| c.replace(true)))
        }

        pub(crate) fn dropped() -> bool {
            DROP.with(Cell::get)
        }
    }
}

// =========================================================================
// LFM_HINT — arena ingestion (values unconstrained BY DESIGN; arena rule)
// =========================================================================

pub mod hint {
    use super::*;

    pub mod cols {
        pub use crate::lfm::layout::hint::*;
        pub const V0: usize = PREP_WIDTH; // ..V3
        pub const NUM_COLUMNS: usize = PREP_WIDTH + 4;
    }

    pub fn bus_interactions() -> Vec<BusInteraction> {
        vec![BusInteraction::sender(
            BusId::LfmMem,
            Multiplicity::Column(cols::MULT),
            word_token(cols::OUT_ADDR, cols::V0),
        )]
    }
}

// =========================================================================
// LFM_PUBLIC — attestation output (COMMIT-bus closure pattern)
// =========================================================================

pub mod public {
    use super::*;

    pub mod cols {
        pub use crate::lfm::layout::public::*;
        pub const V0: usize = PREP_WIDTH; // ..V3
        pub const NUM_COLUMNS: usize = PREP_WIDTH + 4;
    }

    pub fn bus_interactions() -> Vec<BusInteraction> {
        let mut send = vec![direct(cols::INDEX)];
        send.extend(word(cols::V0));
        vec![
            BusInteraction::receiver(
                BusId::LfmMem,
                Multiplicity::Column(cols::IS_REAL),
                word_token(cols::IN_ADDR, cols::V0),
            ),
            BusInteraction::sender(BusId::LfmPublic, Multiplicity::Column(cols::IS_REAL), send),
        ]
    }
}

// =========================================================================
// LFM_RANGE — fixed 2^16 lookup table (idle in v0; the future hash chip's
// byte/limb tables land here)
// =========================================================================

pub mod range {
    use super::*;

    pub mod cols {
        pub use crate::lfm::layout::range::*;
        pub const MU: usize = PREP_WIDTH;
        pub const NUM_COLUMNS: usize = PREP_WIDTH + 1;
    }

    pub fn bus_interactions() -> Vec<BusInteraction> {
        vec![BusInteraction::receiver(
            BusId::LfmRange,
            Multiplicity::Column(cols::MU),
            vec![direct(cols::VALUE)],
        )]
    }
}
