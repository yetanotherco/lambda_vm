//! Multi optimal-ate loop. Each pair keeps its own homogeneous twist point.
//! The Miller square and final exponentiation are shared across the product.
use super::constants::{ATE_DIGITS, HALF, TWIST_B};
use super::field::{Fp, Fp2};
use super::tower::Fp12;
use super::Affine;
use crate::curve::Field;

use crate::curve::Homogeneous;
type Line = (Fp2, Fp2, Fp2);

pub(super) struct Pair {
    p: Affine<Fp2>,
    q: Affine<Fp2>,
    neg_q: Affine<Fp2>,
    r: Homogeneous<Fp2>,
}

impl Pair {
    pub fn new(p: Affine<Fp>, q: Affine<Fp2>) -> Self {
        Self {
            p: Affine {
                x: Fp2(p.x, Fp::ZERO),
                y: Fp2(p.y, Fp::ZERO),
            },
            neg_q: Affine {
                x: q.x,
                y: q.y.neg(),
            },
            r: Homogeneous {
                x: q.x,
                y: q.y,
                z: Fp2::ONE,
            },
            q,
        }
    }

    fn evaluate(&self, f: &Fp12, (a, b, c): Line) -> Fp12 {
        f.mul_line(&a.mul(&self.p.y), &b.mul(&self.p.x), &c)
    }
}

pub(super) fn check(pairs: &mut [Pair]) -> bool {
    let mut f = Fp12::ONE;
    for (i, &digit) in ATE_DIGITS.iter().enumerate() {
        if i != 0 {
            f = f.square();
        }
        for pair in &mut *pairs {
            let line = pair.r.double_line(&TWIST_B, &HALF);
            f = pair.evaluate(&f, line);
            if digit != 0 {
                let line = pair
                    .r
                    .add_line(if digit == 1 { &pair.q } else { &pair.neg_q });
                f = pair.evaluate(&f, line);
            }
        }
    }
    for pair in pairs {
        let q1 = pair.q.psi();
        let mut q2 = q1.psi();
        q2.y = q2.y.neg();
        let line = pair.r.add_line(&q1);
        f = pair.evaluate(&f, line);
        let line = pair.r.add_line(&q2);
        f = pair.evaluate(&f, line);
    }
    f.final_exponent() == Fp12::ONE
}
