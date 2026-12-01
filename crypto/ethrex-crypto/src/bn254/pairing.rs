//! Multi optimal-ate loop. Each pair keeps its own homogeneous twist point.
//! The Miller square and final exponentiation are shared across the product.
use super::constants::{ATE_DIGITS, HALF, TWIST_B};
use super::field::{Field, Fp, Fp2};
use super::tower::Fp12;
use super::Affine;

struct Homogeneous {
    x: Fp2,
    y: Fp2,
    z: Fp2,
}
type Line = (Fp2, Fp2, Fp2);

impl Homogeneous {
    // D-twist line formulas of ePrint 2013/722, as in ark-ec models/bn/g2.
    fn double(&mut self) -> Line {
        let a = self.x.mul(&self.y).mul(&HALF);
        let b = self.y.square();
        let c = self.z.square();
        let e = TWIST_B.mul(&c.double().add(&c));
        let f = e.double().add(&e);
        let g = b.add(&f).mul(&HALF);
        let h = self.y.add(&self.z).square().sub(&b).sub(&c);
        let j = self.x.square();
        let ee = e.square();
        self.x = a.mul(&b.sub(&f));
        self.y = g.square().sub(&ee.double().add(&ee));
        self.z = b.mul(&h);
        (h.neg(), j.double().add(&j), e.sub(&b))
    }
    fn add(&mut self, q: &Affine<Fp2>) -> Line {
        let theta = self.y.sub(&q.y.mul(&self.z));
        let lambda = self.x.sub(&q.x.mul(&self.z));
        let d = lambda.square();
        let e = lambda.mul(&d);
        let g = self.x.mul(&d);
        let h = e.add(&self.z.mul(&theta.square())).sub(&g.double());
        self.x = lambda.mul(&h);
        self.y = theta.mul(&g.sub(&h)).sub(&e.mul(&self.y));
        self.z = self.z.mul(&e);
        (lambda, theta.neg(), theta.mul(&q.x).sub(&lambda.mul(&q.y)))
    }
}

pub(super) struct Pair {
    p: Affine<Fp2>,
    q: Affine<Fp2>,
    neg_q: Affine<Fp2>,
    r: Homogeneous,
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
            let line = pair.r.double();
            f = pair.evaluate(&f, line);
            if digit != 0 {
                let line = pair.r.add(if digit == 1 { &pair.q } else { &pair.neg_q });
                f = pair.evaluate(&f, line);
            }
        }
    }
    for pair in pairs {
        let q1 = pair.q.psi();
        let mut q2 = q1.psi();
        q2.y = q2.y.neg();
        let line = pair.r.add(&q1);
        f = pair.evaluate(&f, line);
        let line = pair.r.add(&q2);
        f = pair.evaluate(&f, line);
    }
    f.final_exponent() == Fp12::ONE
}
