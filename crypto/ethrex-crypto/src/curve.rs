//! Short Weierstrass curves with a = 0 on the VM field calls.
pub(crate) trait Field: Copy + Eq {
    const ZERO: Self;
    const ONE: Self;
    const THREE_HALVES: Self;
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
    /// The inverse, one inversion call. Never asked of zero: each caller
    /// checks first (infinity, doubling at y = 0, opposite points, the SWU
    /// and isogeny denominators, a nonzero norm). On zero the executor
    /// refuses the call and the run stops; it never answers silently.
    #[inline(always)]
    fn inverse(&self) -> Self {
        self.op::<3>(self)
    }
    #[inline(always)]
    fn div(&self, rhs: &Self) -> Self {
        self.mul(&rhs.inverse())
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

#[derive(Clone, Copy, PartialEq, Eq)]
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

    pub(crate) const IDENTITY: Self = Self {
        x: F::ZERO,
        y: F::ZERO,
    };

    fn with_slope(&self, slope: F, q: &Self) -> Self {
        let x = slope.square().sub(&self.x).sub(&q.x);
        Self {
            x,
            y: slope.mul(&self.x.sub(&x)).sub(&self.y),
        }
    }

    pub(crate) fn double(&self) -> Self {
        // Includes infinity and the finite points of order two.
        if self.y == F::ZERO {
            return Self::IDENTITY;
        }
        // 3x²/(2y) = (3/2)x² · y⁻¹. Fold the two into the curve constant.
        let m = self.x.square().mul(&F::THREE_HALVES).div(&self.y);
        self.with_slope(m, self)
    }

    pub(crate) fn add(&self, q: &Self) -> Self {
        if self.infinity() {
            return *q;
        }
        if q.infinity() {
            return *self;
        }
        if self.x == q.x {
            return if self.y == q.y {
                self.double()
            } else {
                Self::IDENTITY
            };
        }
        let m = q.y.sub(&self.y).div(&q.x.sub(&self.x));
        self.with_slope(m, q)
    }

    /// Fixed, sparse subgroup and cofactor constants.
    pub(crate) fn mul_sparse(&self, scalar: &[u8]) -> Self {
        let mut acc = Self::IDENTITY;
        for byte in scalar {
            for bit in (0..8).rev() {
                acc = acc.double();
                if byte & (1 << bit) != 0 {
                    acc = acc.add(self);
                }
            }
        }
        acc
    }

    pub(crate) fn multiples(&self) -> [Self; 16] {
        let mut table = [Self::IDENTITY; 16];
        table[1] = *self;
        for i in 2..16 {
            table[i] = table[i - 1].add(self);
        }
        table
    }

    /// Four-bit digits of the entire big-endian scalar, including inputs
    /// longer than 32 bytes accepted by the direct BN provider interface.
    pub(crate) fn mul(&self, scalar: &[u8]) -> Self {
        let Some(start) = scalar.iter().position(|&b| b != 0) else {
            return Self::IDENTITY;
        };
        if self.infinity() {
            return *self;
        }
        let scalar = &scalar[start..];
        if scalar.len() <= 2 {
            return self.mul_sparse(scalar);
        }
        let table = self.multiples();
        let mut acc = Self::IDENTITY;
        for &byte in scalar {
            for digit in [byte >> 4, byte & 15] {
                for _ in 0..4 {
                    acc = acc.double();
                }
                if digit != 0 {
                    acc = acc.add(&table[usize::from(digit)]);
                }
            }
        }
        acc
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
