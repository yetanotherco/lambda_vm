//! Short Weierstrass curves with a = 0 on the VM field calls.
pub(crate) trait Field: Copy + Eq {
    const ZERO: Self;
    const ONE: Self;
    fn op<const OP: u64>(&self, rhs: &Self) -> Self;

    #[inline(always)]
    fn mul(&self, rhs: &Self) -> Self {
        self.op::<0>(rhs)
    }
    #[inline(always)]
    fn add(&self, rhs: &Self) -> Self {
        self.op::<1>(rhs)
    }
    #[inline(always)]
    fn sub(&self, rhs: &Self) -> Self {
        self.op::<2>(rhs)
    }
    #[inline(always)]
    fn square(&self) -> Self {
        self.mul(self)
    }
    #[inline(always)]
    fn double(&self) -> Self {
        self.add(self)
    }
    #[inline(always)]
    fn neg(&self) -> Self {
        Self::ZERO.sub(self)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Affine<F> {
    pub(crate) x: F,
    pub(crate) y: F,
}

impl<F: Field> Affine<F> {
    pub(crate) fn infinity(&self) -> bool {
        self.x == F::ZERO && self.y == F::ZERO
    }
    pub(crate) fn on_curve(&self, b: &F) -> bool {
        self.infinity() || self.y.square() == self.x.square().mul(&self.x).add(b)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Jacobian<F> {
    pub(crate) x: F,
    pub(crate) y: F,
    pub(crate) z: F,
}

impl<F: Field> Jacobian<F> {
    pub(crate) fn from_affine(p: &Affine<F>) -> Self {
        Self {
            x: p.x,
            y: p.y,
            z: if p.infinity() { F::ZERO } else { F::ONE },
        }
    }
    pub(crate) fn double(&self) -> Self {
        // dbl-2009-l, a=0. Z=0 and Y=0 both yield infinity.
        let a = self.x.square();
        let b = self.y.square();
        let c = b.square();
        let d = self.x.add(&b).square().sub(&a).sub(&c).double();
        let e = a.double().add(&a);
        let x = e.square().sub(&d.double());
        Self {
            x,
            y: e.mul(&d.sub(&x)).sub(&c.double().double().double()),
            z: self.y.mul(&self.z).double(),
        }
    }
    pub(crate) fn add_mixed(&self, q: &Affine<F>) -> Self {
        if q.infinity() {
            return *self;
        }
        if self.z == F::ZERO {
            return Self::from_affine(q);
        }
        let zz = self.z.square();
        let h = q.x.mul(&zz).sub(&self.x);
        let r = q.y.mul(&zz).mul(&self.z).sub(&self.y);
        if h == F::ZERO && r == F::ZERO {
            return self.double();
        }
        // h=0, r!=0 gives Z=0 (opposite points).
        let hh = h.square();
        let hhh = hh.mul(&h);
        let v = self.x.mul(&hh);
        let x = r.square().sub(&hhh).sub(&v.double());
        Self {
            x,
            y: r.mul(&v.sub(&x)).sub(&self.y.mul(&hhh)),
            z: self.z.mul(&h),
        }
    }

    pub(crate) fn mul(p: &Affine<F>, scalar: &[u8]) -> Self {
        let mut acc = Self {
            x: F::ZERO,
            y: F::ONE,
            z: F::ZERO,
        };
        if p.infinity() {
            return acc;
        }
        if let Some(start) = scalar.iter().position(|&v| v != 0) {
            let first = scalar[start];
            let rest = &scalar[start + 1..];
            acc = Self::from_affine(p);
            for i in (0..7 - first.leading_zeros()).rev() {
                acc = acc.double();
                if first & (1 << i) != 0 {
                    acc = acc.add_mixed(p);
                }
            }
            for byte in rest {
                for i in (0..8).rev() {
                    acc = acc.double();
                    if byte & (1 << i) != 0 {
                        acc = acc.add_mixed(p);
                    }
                }
            }
        }
        acc
    }
}

impl<F: Field> Jacobian<F> {
    pub(crate) const IDENTITY: Self = Self {
        x: F::ZERO,
        y: F::ONE,
        z: F::ZERO,
    };
    /// Add two Jacobian points without normalizing either input.
    pub(crate) fn add(&self, q: &Self) -> Self {
        if self.z == F::ZERO {
            return *q;
        }
        if q.z == F::ZERO {
            return *self;
        }
        let z1z1 = self.z.square();
        let z2z2 = q.z.square();
        let u1 = self.x.mul(&z2z2);
        let u2 = q.x.mul(&z1z1);
        let s1 = self.y.mul(&z2z2).mul(&q.z);
        let s2 = q.y.mul(&z1z1).mul(&self.z);
        let h = u2.sub(&u1);
        let r = s2.sub(&s1);
        if h == F::ZERO && r == F::ZERO {
            return self.double();
        }
        let hh = h.square();
        let hhh = hh.mul(&h);
        let v = u1.mul(&hh);
        let x = r.square().sub(&hhh).sub(&v.double());
        Self {
            x,
            y: r.mul(&v.sub(&x)).sub(&s1.mul(&hhh)),
            z: self.z.mul(&q.z).mul(&h),
        }
    }

    pub(crate) fn equals_affine(&self, q: &Affine<F>) -> bool {
        if self.z == F::ZERO {
            return q.infinity();
        }
        let zz = self.z.square();
        !q.infinity() && self.x == q.x.mul(&zz) && self.y == q.y.mul(&zz).mul(&self.z)
    }
}
pub(crate) struct Homogeneous<F> {
    pub(crate) x: F,
    pub(crate) y: F,
    pub(crate) z: F,
}

impl<F: Field> Homogeneous<F> {
    // Homogeneous line steps from ePrint 2013/722. Return the y, x and constant coefficients.
    pub(crate) fn double_line(&mut self, twist_b: &F, half: &F) -> (F, F, F) {
        let a = self.x.mul(&self.y).mul(half);
        let b = self.y.square();
        let c = self.z.square();
        let e = twist_b.mul(&c.double().add(&c));
        let f = e.double().add(&e);
        let g = b.add(&f).mul(half);
        let h = self.y.add(&self.z).square().sub(&b).sub(&c);
        let j = self.x.square();
        let ee = e.square();
        self.x = a.mul(&b.sub(&f));
        self.y = g.square().sub(&ee.double().add(&ee));
        self.z = b.mul(&h);
        (h.neg(), j.double().add(&j), e.sub(&b))
    }
    pub(crate) fn add_line(&mut self, q: &Affine<F>) -> (F, F, F) {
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
