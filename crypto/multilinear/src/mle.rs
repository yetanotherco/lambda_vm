//! Multilinear extensions, held as their `2^n` hypercube evaluations.
//!
//! Index `i` is read with **variable 0 as the most significant bit**. Every
//! fold in this crate assumes that.

use math::field::{
    element::FieldElement,
    traits::{IsField, IsSubFieldOf},
};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::Error;

/// A multilinear polynomial held by its hypercube evaluations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mle<F: IsField> {
    evals: Vec<FieldElement<F>>,
    num_vars: usize,
}

impl<F: IsField + 'static> Mle<F> {
    /// Builds an MLE from `2^n` evaluations in hypercube order.
    pub fn new(evals: Vec<FieldElement<F>>) -> Result<Self, Error> {
        let len = evals.len();
        if !len.is_power_of_two() {
            return Err(Error::NotPowerOfTwo(len));
        }
        Ok(Self {
            num_vars: len.trailing_zeros() as usize,
            evals,
        })
    }

    /// The constant polynomial on zero variables.
    pub fn constant(value: FieldElement<F>) -> Self {
        Self {
            evals: vec![value],
            num_vars: 0,
        }
    }

    pub fn num_vars(&self) -> usize {
        self.num_vars
    }

    pub fn len(&self) -> usize {
        self.evals.len()
    }

    pub fn is_empty(&self) -> bool {
        self.evals.is_empty()
    }

    pub fn evals(&self) -> &[FieldElement<F>] {
        &self.evals
    }

    pub fn into_evals(self) -> Vec<FieldElement<F>> {
        self.evals
    }

    /// Fixes variable 0 to `r`, returning a polynomial on `n - 1` variables.
    ///
    /// `new[j] = (1 - r)·old[j] + r·old[j + 2^(n-1)]`, which is the multilinear
    /// interpolation between the two halves of the table.
    pub fn fix_first_variable(&self, r: &FieldElement<F>) -> Result<Self, Error> {
        if self.num_vars == 0 {
            return Err(Error::NoVariablesLeft);
        }
        let half = self.evals.len() / 2;
        let evals = (0..half)
            .map(|j| {
                let lo = &self.evals[j];
                let hi = &self.evals[j + half];
                // lo + r·(hi - lo) — one multiplication instead of two.
                lo + r * &(hi - lo)
            })
            .collect();
        Ok(Self {
            evals,
            num_vars: self.num_vars - 1,
        })
    }

    /// Fixes variable 0 in place. Same arithmetic as [`Self::fix_first_variable`],
    /// but reuses the allocation — sumcheck folds once per round.
    pub fn fix_first_variable_in_place(&mut self, r: &FieldElement<F>) -> Result<(), Error> {
        if self.num_vars == 0 {
            return Err(Error::NoVariablesLeft);
        }
        let half = self.evals.len() / 2;
        let (lo, hi) = self.evals.split_at_mut(half);
        // Every index is independent, and the halves are disjoint slices, so the
        // split is what lets the rows go out to the pool at all.
        let fold = |(a, b): (&mut FieldElement<F>, &FieldElement<F>)| *a = &*a + r * &(b - &*a);
        #[cfg(feature = "parallel")]
        if half >= crate::SERIAL_BELOW {
            lo.par_iter_mut().zip(hi.par_iter()).for_each(fold);
        } else {
            lo.iter_mut().zip(hi.iter()).for_each(fold);
        }
        #[cfg(not(feature = "parallel"))]
        lo.iter_mut().zip(hi.iter()).for_each(fold);
        self.evals.truncate(half);
        self.num_vars -= 1;
        Ok(())
    }

    /// Fixes the **last** variable to `r`, returning a polynomial on `n - 1`
    /// variables.
    ///
    /// The last variable is the low bit of the index, so this pairs `2j` with
    /// `2j + 1`. Codeword folding binds variables from this end, which is why
    /// it exists alongside [`Self::fix_first_variable_in_place`].
    pub fn fix_last_variable_in_place(&mut self, r: &FieldElement<F>) -> Result<(), Error> {
        if self.num_vars == 0 {
            return Err(Error::NoVariablesLeft);
        }
        let half = self.evals.len() / 2;
        for j in 0..half {
            let lo = self.evals[2 * j].clone();
            let delta = &self.evals[2 * j + 1] - &lo;
            self.evals[j] = lo + r * &delta;
        }
        self.evals.truncate(half);
        self.num_vars -= 1;
        Ok(())
    }

    /// Evaluates the extension at an arbitrary point in `F^n`. In a `cuda`
    /// build a big enough table is evaluated on the card: a PROVER's helper.
    /// A verifier calls [`evaluate_on_host`](Self::evaluate_on_host).
    pub fn evaluate(&self, point: &[FieldElement<F>]) -> Result<FieldElement<F>, Error> {
        if point.len() != self.num_vars {
            return Err(Error::VariableCountMismatch {
                expected: self.num_vars,
                got: point.len(),
            });
        }
        Self::evaluate_at(&self.evals, point)
    }

    /// [`evaluate`](Self::evaluate) with the device never asked, whatever
    /// the build and the table's size: a verifier's evaluation, which takes no
    /// value from a card.
    pub fn evaluate_on_host(&self, point: &[FieldElement<F>]) -> Result<FieldElement<F>, Error> {
        if point.len() != self.num_vars {
            return Err(Error::VariableCountMismatch {
                expected: self.num_vars,
                got: point.len(),
            });
        }
        Self::evaluate_at_on_host(&self.evals, point)
    }

    /// The extension of `evals` at `point`, without owning an [`Mle`].
    ///
    /// The first fold reads the slice and writes the half-size buffer the rest
    /// fold in place, so the table is never copied at full width. A caller
    /// holding a slice of a bigger table — a GKR layer's half, say — evaluates
    /// it without materializing it at all.
    pub fn evaluate_at(
        evals: &[FieldElement<F>],
        point: &[FieldElement<F>],
    ) -> Result<FieldElement<F>, Error> {
        if evals.len() != 1usize << point.len() {
            return Err(Error::VariableCountMismatch {
                expected: point.len(),
                got: evals.len().trailing_zeros() as usize,
            });
        }
        if let Some(value) = crate::gpu::evaluate_mle(evals, point) {
            return Ok(value);
        }
        Self::evaluate_at_on_host(evals, point)
    }

    /// [`evaluate_at`](Self::evaluate_at) with the device never asked.
    pub fn evaluate_at_on_host(
        evals: &[FieldElement<F>],
        point: &[FieldElement<F>],
    ) -> Result<FieldElement<F>, Error> {
        if evals.len() != 1usize << point.len() {
            return Err(Error::VariableCountMismatch {
                expected: point.len(),
                got: evals.len().trailing_zeros() as usize,
            });
        }
        let Some((first, rest)) = point.split_first() else {
            return Ok(evals[0].clone());
        };

        let half = evals.len() / 2;
        let (lo, hi) = evals.split_at(half);
        let combine = |(l, h): (&FieldElement<F>, &FieldElement<F>)| l + first * &(h - l);
        #[cfg(feature = "parallel")]
        let mut current: Vec<FieldElement<F>> = if half >= crate::SERIAL_BELOW {
            lo.par_iter().zip(hi.par_iter()).map(combine).collect()
        } else {
            lo.iter().zip(hi.iter()).map(combine).collect()
        };
        #[cfg(not(feature = "parallel"))]
        let mut current: Vec<FieldElement<F>> = lo.iter().zip(hi.iter()).map(combine).collect();

        for r in rest {
            let half = current.len() / 2;
            let (lo, hi) = current.split_at_mut(half);
            let fold = |(a, b): (&mut FieldElement<F>, &FieldElement<F>)| *a = &*a + r * &(b - &*a);
            #[cfg(feature = "parallel")]
            if half >= crate::SERIAL_BELOW {
                lo.par_iter_mut().zip(hi.par_iter()).for_each(fold);
            } else {
                lo.iter_mut().zip(hi.iter()).for_each(fold);
            }
            #[cfg(not(feature = "parallel"))]
            lo.iter_mut().zip(hi.iter()).for_each(fold);
            current.truncate(half);
        }
        Ok(current.swap_remove(0))
    }

    /// The extension at a point in a **larger** field.
    ///
    /// A trace column lives in the base field while the challenges do not, so
    /// this is how a committed column answers a claim: the first fold lifts,
    /// the rest stay up. Lifting the whole table first would instead cost its
    /// size times the extension degree.
    pub fn evaluate_in<E>(&self, point: &[FieldElement<E>]) -> Result<FieldElement<E>, Error>
    where
        F: IsSubFieldOf<E>,
        E: IsField + 'static,
    {
        if point.len() != self.num_vars {
            return Err(Error::VariableCountMismatch {
                expected: self.num_vars,
                got: point.len(),
            });
        }
        if let Some(value) = crate::gpu::evaluate_mle(&self.evals, point) {
            return Ok(value);
        }
        self.evaluate_in_on_host(point)
    }

    /// [`evaluate_in`](Self::evaluate_in) with the device never asked: the
    /// oracle a device value is checked against, whatever the table's size,
    /// and a verifier's evaluation (`stark::multilinear_table`'s check of the
    /// preprocessed columns), which takes no value from a card.
    pub fn evaluate_in_on_host<E>(
        &self,
        point: &[FieldElement<E>],
    ) -> Result<FieldElement<E>, Error>
    where
        F: IsSubFieldOf<E>,
        E: IsField + 'static,
    {
        if point.len() != self.num_vars {
            return Err(Error::VariableCountMismatch {
                expected: self.num_vars,
                got: point.len(),
            });
        }
        let Some((first, rest)) = point.split_first() else {
            return Ok(self.evals[0].clone().to_extension::<E>());
        };

        let half = self.evals.len() / 2;
        let mut current: Vec<FieldElement<E>> = (0..half)
            .map(|j| {
                let lo = &self.evals[j];
                let hi = &self.evals[j + half];
                // The base element on the left: the only direction the tower
                // gives.
                lo.clone().to_extension::<E>() + (hi - lo) * first
            })
            .collect();

        for r in rest {
            let half = current.len() / 2;
            for j in 0..half {
                let delta = &current[j + half] - &current[j];
                current[j] = &current[j] + r * &delta;
            }
            current.truncate(half);
        }
        Ok(current.into_iter().next().expect("one value remains"))
    }

    /// Every one of `columns` evaluated at `point` on the host, each value
    /// [`evaluate_in_on_host`](Self::evaluate_in_on_host)'s: the point's
    /// equality table is cut in a low half of at most 2^12 entries and a high
    /// half of the rest (2^(n−12) entries, 2^15 at 2^27 rows), and each
    /// column is one pass over its values against them, blocks of 2^12 values
    /// summed in parallel under the `parallel` feature. No temporary of a column's size is made, and no device is
    /// asked, in any build: a verifier's evaluation of the columns it holds
    /// (`stark::multilinear_table`'s check of the preprocessed columns).
    /// Refused, as `evaluate_in_on_host` refuses, for a column of another
    /// number of variables than the point's.
    pub fn evaluate_all_on_host<E>(
        columns: &[Self],
        point: &[FieldElement<E>],
    ) -> Result<Vec<FieldElement<E>>, Error>
    where
        F: IsSubFieldOf<E>,
        E: IsField + 'static,
        FieldElement<F>: Send + Sync,
        FieldElement<E>: Send + Sync,
    {
        let n = point.len();
        if let Some(c) = columns.iter().find(|c| c.num_vars != n) {
            return Err(Error::VariableCountMismatch {
                expected: c.num_vars,
                got: n,
            });
        }
        let low = n.min(12);
        let high = n - low;
        let eq_high = equality_table(&point[..high]);
        let eq_low = equality_table(&point[high..]);
        let one = |column: &Self| -> FieldElement<E> {
            let block = |a: usize| -> FieldElement<E> {
                let mut acc = FieldElement::<E>::zero();
                for (v, e) in column.evals[a << low..(a + 1) << low].iter().zip(&eq_low) {
                    acc += v.clone() * e;
                }
                &eq_high[a] * &acc
            };
            #[cfg(feature = "parallel")]
            {
                (0..eq_high.len())
                    .into_par_iter()
                    .map(block)
                    .reduce(FieldElement::<E>::zero, |a, b| a + b)
            }
            #[cfg(not(feature = "parallel"))]
            {
                (0..eq_high.len())
                    .map(block)
                    .fold(FieldElement::<E>::zero(), |a, b| a + b)
            }
        };
        #[cfg(feature = "parallel")]
        {
            Ok(columns.par_iter().map(one).collect())
        }
        #[cfg(not(feature = "parallel"))]
        {
            Ok(columns.iter().map(one).collect())
        }
    }

    /// The single remaining evaluation, once every variable has been fixed.
    pub fn as_constant(&self) -> Option<&FieldElement<F>> {
        (self.num_vars == 0).then(|| &self.evals[0])
    }
}

/// `eq(point, x)` for every `x` of the point's hypercube, `x`'s most
/// significant bit against `point[0]` (this crate's order).
fn equality_table<E: IsField>(point: &[FieldElement<E>]) -> Vec<FieldElement<E>> {
    let mut table = vec![FieldElement::<E>::one()];
    for r in point {
        let mut next = Vec::with_capacity(2 * table.len());
        for x in &table {
            let one = x * r;
            next.push(x - &one);
            next.push(one);
        }
        table = next;
    }
    table
}

/// The row weights `eq(point, j)` of a table at `point`, held as
/// [`Mle::evaluate_all_on_host`] holds them: the equality table of the
/// point's first `n − low` coordinates and that of its last `low`, `low` at
/// most 12, so row `j`'s weight is `eq_high[j >> low] · eq_low[j mod 2^low]`.
/// A column's value at the point is the sum of its rows times their weights;
/// [`Self::fold_rows`] adds any range of rows of a row-major matrix into
/// per-column running sums, so a column can be evaluated from its rows in
/// pieces, in any order, without being held. The same products as the
/// whole column's evaluation, grouped by block of `2^low` rows, so the same
/// value: the field is exact.
#[derive(Clone, Debug)]
pub struct PointWeights<E: IsField> {
    low: usize,
    eq_high: Vec<FieldElement<E>>,
    eq_low: Vec<FieldElement<E>>,
}

/// A sparse fold of one table. Cells can arrive in any order. Accumulate
/// the low row weights within a block, then apply its high weight once per
/// touched column.
pub struct SparseFold<E: IsField> {
    block: usize,
    acc: Vec<FieldElement<E>>,
    live: Vec<usize>,
    on: Vec<bool>,
}

impl<E: IsField> PointWeights<E> {
    /// The weights of a `2^point.len()`-row table at `point`, `point[0]`
    /// against the row index's most significant bit.
    pub fn new(point: &[FieldElement<E>]) -> Self {
        let n = point.len();
        let low = n.min(12);
        Self {
            low,
            eq_high: equality_table(&point[..n - low]),
            eq_low: equality_table(&point[n - low..]),
        }
    }

    /// The point's number of variables.
    pub fn num_vars(&self) -> usize {
        self.low + self.eq_high.len().trailing_zeros() as usize
    }

    /// The table's rows: `2^num_vars`.
    pub fn rows(&self) -> usize {
        self.eq_high.len() << self.low
    }

    /// The split behind [`Self::weight`]: row `j`'s weight is
    /// `high[j >> low] · low_table[j & (2^low - 1)]`, as `(low, high, low_table)`.
    /// For closed forms of structured columns (sums by block of `2^low` rows).
    pub fn parts(&self) -> (usize, &[FieldElement<E>], &[FieldElement<E>]) {
        (self.low, &self.eq_high, &self.eq_low)
    }

    /// Row `j`'s weight, zero past the table's last row.
    pub fn weight(&self, j: usize) -> FieldElement<E> {
        match self.eq_high.get(j >> self.low) {
            Some(high) => high * &self.eq_low[j & ((1 << self.low) - 1)],
            None => FieldElement::zero(),
        }
    }

    /// Starts a sparse fold for this table and `width` columns.
    pub fn sparse(&self, width: usize) -> SparseFold<E> {
        SparseFold {
            block: 0,
            acc: vec![FieldElement::zero(); width],
            live: Vec::new(),
            on: vec![false; width],
        }
    }

    /// Adds `value · weight(row)` to column `col` of the fold. A block
    /// change writes the preceding block into `sums`. Use the same weights
    /// and sums throughout the fold, and flush after the last cell.
    #[inline]
    pub fn sparse_add<F: IsSubFieldOf<E>>(
        &self,
        fold: &mut SparseFold<E>,
        row: usize,
        col: usize,
        value: &FieldElement<F>,
        sums: &mut [FieldElement<E>],
    ) -> Result<(), Error> {
        let block = row >> self.low;
        if block >= self.eq_high.len() {
            return Err(Error::VariableCountMismatch {
                expected: self.rows(),
                got: row.saturating_add(1),
            });
        }
        let width = fold.acc.len();
        if width != sums.len() {
            return Err(Error::VariableCountMismatch {
                expected: sums.len(),
                got: width,
            });
        }
        if col >= width {
            return Err(Error::VariableCountMismatch {
                expected: width,
                got: col.saturating_add(1),
            });
        }
        if block != fold.block {
            self.sparse_flush(fold, sums);
            fold.block = block;
        }
        if !fold.on[col] {
            fold.on[col] = true;
            fold.live.push(col);
        }
        let low = &self.eq_low[row & ((1 << self.low) - 1)];
        if *value == FieldElement::one() {
            fold.acc[col] += low.clone();
        } else {
            fold.acc[col] += value.clone() * low;
        }
        Ok(())
    }

    /// Adds the pending block to `sums`, of the width passed to [`Self::sparse`].
    pub fn sparse_flush(&self, fold: &mut SparseFold<E>, sums: &mut [FieldElement<E>]) {
        let high = &self.eq_high[fold.block];
        for col in fold.live.drain(..) {
            sums[col] += high * &fold.acc[col];
            fold.acc[col] = FieldElement::zero();
            fold.on[col] = false;
        }
    }

    /// Adds, for each of the `data.len() / width` rows of the row-major
    /// `data`, the table's rows `first, first + 1, …`, each cell times its
    /// row's weight into its column's running sum (`sums[c]` for column `c`).
    /// Zero cells are skipped. Refused, with nothing added, when `data` is
    /// not whole rows of `width == sums.len()` cells or its rows run past the
    /// table's last.
    pub fn fold_rows<F>(
        &self,
        first: usize,
        data: &[FieldElement<F>],
        width: usize,
        sums: &mut [FieldElement<E>],
    ) -> Result<(), Error>
    where
        F: IsSubFieldOf<E>,
    {
        if width != sums.len() || (width == 0 && !data.is_empty()) {
            return Err(Error::VariableCountMismatch {
                expected: sums.len(),
                got: width,
            });
        }
        if width == 0 {
            return Ok(());
        }
        if !data.len().is_multiple_of(width) {
            return Err(Error::VariableCountMismatch {
                expected: width,
                got: data.len() % width,
            });
        }
        let count = data.len() / width;
        let end = first
            .checked_add(count)
            .filter(|&end| end <= self.rows())
            .ok_or(Error::VariableCountMismatch {
                expected: self.rows(),
                got: first.saturating_add(count),
            })?;
        let zero = FieldElement::<F>::zero();
        let mask = (1usize << self.low) - 1;
        let mut acc: Vec<FieldElement<E>> = vec![FieldElement::zero(); width];
        let mut row = first;
        while row < end {
            let high = row >> self.low;
            let block_end = end.min((high + 1) << self.low);
            for a in acc.iter_mut() {
                *a = FieldElement::zero();
            }
            for r in row..block_end {
                let w = &self.eq_low[r & mask];
                let at = (r - first) * width;
                for (a, v) in acc.iter_mut().zip(&data[at..at + width]) {
                    if *v != zero {
                        *a += v.clone() * w;
                    }
                }
            }
            let h = &self.eq_high[high];
            for (sum, a) in sums.iter_mut().zip(&acc) {
                *sum += h * a;
            }
            row = block_end;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use math::field::goldilocks::GoldilocksField as F;

    type FE = FieldElement<F>;

    fn mle(vals: &[u64]) -> Mle<F> {
        Mle::new(vals.iter().map(|v| FE::from(*v)).collect()).unwrap()
    }

    /// ★ Every column evaluated at once on the host is each column's own
    /// host evaluation, at heights below, at and above the equality table's
    /// cut (12), at an extension point; a point of another length is refused
    /// as the one-column evaluation refuses it; and the evaluation asks no
    /// device (read from the source: no counter of card calls exists).
    #[test]
    fn every_column_at_once_on_the_host_is_each_columns_own_evaluation() {
        use math::field::extensions_goldilocks::Degree3GoldilocksExtensionField as Ext;
        type EE = FieldElement<Ext>;
        for num_vars in [0usize, 1, 5, 12, 13, 15] {
            let columns: Vec<Mle<F>> = (0..3u64)
                .map(|c| {
                    Mle::new(
                        (0..1u64 << num_vars)
                            .map(|i| FE::from(i.wrapping_mul(0x9E37_79B9) ^ (c << 40) ^ 5))
                            .collect(),
                    )
                    .unwrap()
                })
                .collect();
            let point: Vec<EE> = (0..num_vars as u64)
                .map(|k| EE::new([FE::from(3 + k), FE::from(11 * k + 1), FE::from(k * k + 2)]))
                .collect();
            let all = Mle::evaluate_all_on_host(&columns, &point).unwrap();
            assert_eq!(all.len(), columns.len());
            for (c, column) in columns.iter().enumerate() {
                assert_eq!(
                    all[c],
                    column.evaluate_in_on_host(&point).unwrap(),
                    "2^{num_vars} rows, column {c}"
                );
            }
            if num_vars > 0 {
                assert_eq!(
                    Mle::evaluate_all_on_host(&columns, &point[1..]).unwrap_err(),
                    columns[0].evaluate_in_on_host(&point[1..]).unwrap_err(),
                    "a point of another length"
                );
            }
        }
        let src = include_str!("mle.rs");
        let at = src
            .find("pub fn evaluate_all_on_host<")
            .expect("evaluate_all_on_host");
        let body = &src[at..at + src[at..].find("\n    }\n").expect("its end")];
        assert!(
            !body.contains("gpu::") && !body.contains(".evaluate_in("),
            "the host evaluation asks no device"
        );
    }

    /// ★ A table's columns folded from its rows in pieces (random splits,
    /// in any order, each a row-major block of some real rows) equal every
    /// column's evaluation at the point, at heights 0 to 15 (below, at and
    /// above the weights' cut); the rows past the real ones, zero, are never
    /// folded and change nothing. A piece running past the table, or not of
    /// whole rows, is refused with nothing added.
    #[test]
    fn rows_folded_in_pieces_are_the_columns_at_the_point() {
        use math::field::extensions_goldilocks::Degree3GoldilocksExtensionField as Ext;
        type EE = FieldElement<Ext>;
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let width = 5usize;
        for num_vars in 0..=15usize {
            let rows = 1usize << num_vars;
            // Real rows, then zero padding; one column all zero, one sparse.
            let real = if num_vars == 0 {
                1
            } else {
                rows - (next() as usize % (rows / 2 + 1))
            };
            let mut data = vec![FE::zero(); rows * width];
            for r in 0..real {
                for c in 0..width {
                    data[r * width + c] = match c {
                        0 => FE::zero(),
                        1 if next() % 3 != 0 => FE::zero(),
                        _ => FE::from(next()),
                    };
                }
            }
            let point: Vec<EE> = (0..num_vars)
                .map(|_| EE::new([FE::from(next()), FE::from(next()), FE::from(next())]))
                .collect();
            let columns: Vec<Mle<F>> = (0..width)
                .map(|c| Mle::new((0..rows).map(|r| data[r * width + c]).collect()).unwrap())
                .collect();
            let want = Mle::evaluate_all_on_host(&columns, &point).unwrap();
            let weights = PointWeights::new(&point);
            assert_eq!(weights.num_vars(), num_vars);
            assert_eq!(weights.rows(), rows);
            // Cut the real rows at random places, fold the pieces backwards.
            let mut cuts = vec![0usize, real];
            for _ in 0..(next() % 6) {
                cuts.push(next() as usize % (real + 1));
            }
            cuts.sort_unstable();
            let mut sums = vec![EE::zero(); width];
            for w in cuts.windows(2).rev() {
                weights
                    .fold_rows(w[0], &data[w[0] * width..w[1] * width], width, &mut sums)
                    .unwrap();
            }
            assert_eq!(sums, want, "2^{num_vars} rows, cuts {cuts:?}");
            for (j, expected) in [(0usize, 0usize), (rows - 1, rows - 1), (rows, usize::MAX)] {
                let one_hot: Vec<FE> = (0..rows)
                    .map(|r| if r == expected { FE::one() } else { FE::zero() })
                    .collect();
                let at = Mle::new(one_hot)
                    .unwrap()
                    .evaluate_in_on_host(&point)
                    .unwrap();
                assert_eq!(weights.weight(j), at, "row {j}'s weight");
            }
            let before = sums.clone();
            assert!(
                weights
                    .fold_rows(rows, &data[..width], width, &mut sums)
                    .is_err(),
                "past the table"
            );
            assert!(
                weights
                    .fold_rows(0, &data[..width - 1], width, &mut sums)
                    .is_err(),
                "not whole rows"
            );
            assert!(
                weights
                    .fold_rows(0, &data[..width], width - 1, &mut sums)
                    .is_err(),
                "a width other than the sums'"
            );
            assert_eq!(sums, before, "a refused fold adds nothing");
        }
    }

    #[test]
    fn sparse_cells_in_shuffled_order_match_their_weighted_sums() {
        use math::field::extensions_goldilocks::Degree3GoldilocksExtensionField as Ext;
        type EE = FieldElement<Ext>;
        let mut state = 0xa155_6f4d_8212_73b9u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let width = 5;
        for num_vars in 0..=15 {
            let rows = 1usize << num_vars;
            let point: Vec<EE> = (0..num_vars)
                .map(|_| EE::new([FE::from(next()), FE::from(next()), FE::from(next())]))
                .collect();
            let weights = PointWeights::new(&point);
            let mut cells: Vec<_> = (0..1024)
                .map(|_| {
                    let row = next() as usize % rows;
                    let col = next() as usize % width;
                    let value = FE::from(next() % 4);
                    (row, col, value)
                })
                .collect();
            for i in (1..cells.len()).rev() {
                cells.swap(i, next() as usize % (i + 1));
            }
            let mut fold = weights.sparse(width);
            let mut sums = vec![EE::zero(); width];
            let mut expected = sums.clone();
            for (row, col, value) in cells {
                expected[col] += value * &weights.weight(row);
                weights
                    .sparse_add(&mut fold, row, col, &value, &mut sums)
                    .unwrap();
            }
            assert!(
                weights
                    .sparse_add(&mut fold, rows, 0, &FE::one(), &mut sums)
                    .is_err()
            );
            weights.sparse_flush(&mut fold, &mut sums);
            assert_eq!(sums, expected, "2^{num_vars} rows");
            weights.sparse_flush(&mut fold, &mut sums);
            assert_eq!(sums, expected, "an empty flush adds nothing");
        }
    }

    #[test]
    fn the_equality_table_is_the_kernel_at_every_index() {
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        for n in 0..=8usize {
            let point: Vec<FE> = (0..n)
                .map(|_| {
                    x = x.wrapping_mul(0xD134_2543_DE82_EF95).wrapping_add(1);
                    FE::from(x)
                })
                .collect();
            let want: Vec<FE> = (0..1usize << n)
                .map(|i| {
                    point.iter().enumerate().fold(FE::one(), |acc, (k, r)| {
                        acc * if (i >> (n - 1 - k)) & 1 == 1 {
                            *r
                        } else {
                            FE::one() - r
                        }
                    })
                })
                .collect();
            assert_eq!(equality_table(&point), want, "{n} variables");
        }
    }

    #[test]
    fn rejects_non_power_of_two() {
        let evals: Vec<FE> = (0..3).map(FE::from).collect();
        assert_eq!(Mle::new(evals).unwrap_err(), Error::NotPowerOfTwo(3));
    }

    #[test]
    fn fixing_a_variable_matches_evaluating_it() {
        let f = mle(&[3, 5, 8, 13, 21, 34, 55, 89]);
        let r = FE::from(42);
        let folded = f.fix_first_variable(&r).unwrap();

        assert_eq!(folded.num_vars(), 2);
        for a in 0..2u64 {
            for b in 0..2u64 {
                let rest = [FE::from(a), FE::from(b)];
                let via_fold = folded.evaluate(&rest).unwrap();
                let direct = f.evaluate(&[r, FE::from(a), FE::from(b)]).unwrap();
                assert_eq!(via_fold, direct);
            }
        }
    }

    #[test]
    fn folding_a_constant_is_an_error() {
        let mut f = Mle::<F>::constant(FE::from(4));
        assert_eq!(
            f.fix_first_variable_in_place(&FE::from(1)).unwrap_err(),
            Error::NoVariablesLeft
        );
    }

    #[test]
    fn evaluate_rejects_a_point_of_the_wrong_arity() {
        let f = mle(&[1, 2, 3, 4]);
        assert_eq!(
            f.evaluate(&[FE::from(1)]).unwrap_err(),
            Error::VariableCountMismatch {
                expected: 2,
                got: 1
            }
        );
    }

    #[test]
    fn first_and_last_folds_bind_different_ends() {
        let f = mle(&[1, 2, 3, 4]);
        let r = FE::from(5);
        let mut by_first = f.clone();
        by_first.fix_first_variable_in_place(&r).unwrap();
        let mut by_last = f;
        by_last.fix_last_variable_in_place(&r).unwrap();
        assert_ne!(by_first, by_last);
    }
}
