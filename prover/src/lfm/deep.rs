//! Reconstruct the DEEP composition at the query point using authenticated row openings and the
//! same OOD frame as the constraint leg:
//!
//! ```text
//!   DEEP(υ) = Σ_r  (Σ_c coeff[c][r]·opened[c] − oodRowSum[r]) / (υ − g^r·z)
//!           +      (Σ_j γ^{T+j}·H_j(υ) − hSumZpow) / (υ − z^P)
//! ```
//!
//! Derive the coefficients from the transcript's one `γ`. In the host's column-major order, each
//! row folds via Horner in `γ^stride` scaled by `γ^start`. The block's row count determines the
//! stride. Reuse the OOD sums at `υ` and `−υ`. Base openings already occupy the extension layout.
//!
//! Invert each denominator against one before multiplying. The host rejects zero denominators; a
//! direct division could accept `0/0` under the machine convention.

use math::field::traits::IsFFTField;

use crate::tables::types::{FEE, GoldilocksField};

use super::builder::{Ext, Felt, LfmBuilder};

/// Fix the column set and part count in program shape. An arena-controlled shape could change which
/// sum the verifier checks.
#[derive(Clone, Debug)]
pub struct DeepShape {
    /// `AIR::step_size`. Rows below this open every column; rows at or above it
    /// open only the transition window.
    pub step_size: usize,
    /// `num_transition_offsets · step_size` — rows in the full OOD grid.
    pub num_eval_points: usize,
    /// Full `[main | aux]` trace width, precomputed columns included.
    pub num_total_cols: usize,
    /// The transition-window columns, sorted — the only ones a next row opens.
    pub next_row_cols: Vec<usize>,
    /// Composition-polynomial parts.
    pub num_composition_parts: usize,
    /// `log2` of the trace length, for `g^r` and `z^P`.
    pub log2_trace_length: u32,
    /// The columns that answered at the commitment-time point `z0`
    /// (`stark::commit_ood`), when the sub-proof is bound: each column's
    /// quotient at `z` becomes its two-point quotient, by the term
    /// `−c_c·(t_c(υ) − v_i)/(υ − z0)` under its current-row coefficient `c_c`.
    pub commit_ood: Option<CommitOodCols>,
}

/// The answered columns of a bound sub-proof, in `[precomputed | main | aux]`
/// order: `count` columns from `first` (the main columns past the precomputed
/// ones, `stark::commit_ood::answered_columns`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommitOodCols {
    pub first: usize,
    pub count: usize,
}

impl DeepShape {
    /// Terms the trace-term coefficient run covers — `OodLayout::num_surviving`.
    /// Also the exponent γ is raised to for the first composition gamma.
    pub fn num_surviving(&self) -> usize {
        let next_rows = self.num_eval_points - self.step_size;
        self.num_total_cols * self.step_size + self.next_row_cols.len() * next_rows
    }

    /// The host enumerates coefficients column-major within each block. At a fixed row the exponent
    /// stride equals that block's row count.
    pub(crate) fn block(&self, row: usize) -> (Vec<usize>, usize, usize) {
        let next_rows = self.num_eval_points - self.step_size;
        if row < self.step_size {
            ((0..self.num_total_cols).collect(), row, self.step_size)
        } else {
            let start = self.num_total_cols * self.step_size + (row - self.step_size);
            (self.next_row_cols.clone(), start, next_rows)
        }
    }

    /// [`Self::block`], exposed so the differential can check the emitter's
    /// exponent formula against the verifier's own coefficient table.
    #[cfg(test)]
    pub fn block_for_test(&self, row: usize) -> (Vec<usize>, usize, usize) {
        self.block(row)
    }
}

/// Share the query-invariant OOD sums and coefficients across both points and all queries.
pub struct DeepInvariants {
    /// `Σ_c coeff[c][r]·oodFull[r][c]`, one per OOD row.
    pub ood_row_sum: Vec<Ext>,
    /// `Σ_j γ^{T+j}·H_j(z^P)` over the claimed composition parts.
    pub h_sum_zpow: Ext,
    /// `z^P`.
    pub z_pow: Ext,
    /// `g^r·z`, one per OOD row.
    pub row_points: Vec<Ext>,
    /// `γ^T`, the exponent the composition gammas start at.
    pub gamma_pow_surviving: Ext,
    /// `γ^{start}` for each OOD row's block, so a block folds relative to its
    /// own start and is scaled once.
    pub gamma_pow_block: Vec<Ext>,
    /// `γ^{stride}` for each OOD row's block — the base its Horner runs in.
    pub gamma_stride: Vec<Ext>,
    /// The answers' query-invariant terms, on a bound sub-proof.
    pub commit_ood: Option<CommitOodInvariants>,
}

/// What every query point of a bound sub-proof reuses for its answers' terms:
/// `−(γ^s)^{first}·(H(υ) − Σ_i (γ^s)^i·v_i)/(υ − z0)`, `H(υ)` the answered
/// columns' run of row 0's own Horner fold — the same coefficients row 0 gives
/// those columns at `z`, negated.
pub struct CommitOodInvariants {
    /// `z0`.
    pub point: Ext,
    /// `Σ_i (γ^s)^i·v_i`.
    pub answers_sum: Ext,
    /// `−(γ^s)^{first}`: minus the answered run's scale inside row 0.
    pub scale: Ext,
    /// `(γ^s)^{first}`: where the answered run starts inside row 0.
    pub gamma_pow_first: Ext,
    /// `(γ^s)^{count}`: where the run after it starts, relative to it.
    pub gamma_pow_count: Ext,
}

/// `Σ_k terms[k]·γ^k`, terms low-to-high — one `MulAdd` per term after the
/// first, and no power table.
fn horner(b: &mut LfmBuilder, gamma: Ext, terms: &[Ext]) -> Ext {
    let mut iter = terms.iter().rev();
    let mut acc = *iter.next().expect("a fold needs at least one term");
    for t in iter {
        acc = b.emul_add(acc, gamma, *t);
    }
    acc
}

/// `x^n` for a compile-time `n`, square-and-multiply. `n` is shape, so the row
/// count is program text rather than data-dependent.
fn pow_const(b: &mut LfmBuilder, x: Ext, n: usize) -> Ext {
    assert!(n > 0, "pow_const is not defined at zero here");
    let mut result: Option<Ext> = None;
    let mut base = x;
    let mut bits = n;
    while bits > 0 {
        if bits & 1 == 1 {
            result = Some(match result {
                None => base,
                Some(acc) => b.emul(acc, base),
            });
        }
        bits >>= 1;
        if bits > 0 {
            base = b.emul(base, base);
        }
    }
    result.expect("n > 0 sets at least one bit")
}

/// Fold the same full-width OOD grid as the constraint leg. The verifier prunes next-row columns
/// and pairs their zero entries with zero coefficients, so fold only the opened window.
pub fn emit_deep_invariants(
    b: &mut LfmBuilder,
    shape: &DeepShape,
    gamma: Ext,
    zeta: Ext,
    ood_steps: &[Vec<Ext>],
    claimed_parts: &[Ext],
) -> DeepInvariants {
    emit_deep_invariants_bound(b, shape, gamma, zeta, ood_steps, claimed_parts, None)
}

/// [`emit_deep_invariants`] for a sub-proof whose shape carries
/// commitment-time answers: `commit_ood` is `(z0, answers)`, the cells Phase A
/// absorbed. Its presence must match the shape's.
pub fn emit_deep_invariants_bound(
    b: &mut LfmBuilder,
    shape: &DeepShape,
    gamma: Ext,
    zeta: Ext,
    ood_steps: &[Vec<Ext>],
    claimed_parts: &[Ext],
    commit_ood: Option<(Ext, &[Ext])>,
) -> DeepInvariants {
    assert_eq!(
        ood_steps.len(),
        shape.num_eval_points,
        "the OOD grid must have one row per evaluation point"
    );
    assert_eq!(
        claimed_parts.len(),
        shape.num_composition_parts,
        "the part count is shape and is never read off the proof"
    );

    let generator = <GoldilocksField as IsFFTField>::get_primitive_root_of_unity(
        shape.log2_trace_length as u64,
    )
    .expect("a power-of-two trace length has a root of unity");

    // Block scalars: γ^start for each row's coefficient run.
    let mut gamma_pow_block = Vec::with_capacity(shape.num_eval_points);
    let mut gamma_stride = Vec::with_capacity(shape.num_eval_points);
    let mut ood_row_sum = Vec::with_capacity(shape.num_eval_points);
    let mut row_points = Vec::with_capacity(shape.num_eval_points);

    #[allow(clippy::needless_range_loop)] // `row` indexes three parallel vectors, not one
    for row in 0..shape.num_eval_points {
        let (cols, start, stride) = shape.block(row);
        let scale = if start == 0 {
            None
        } else {
            Some(pow_const(b, gamma, start))
        };
        let base = if stride == 1 {
            gamma
        } else {
            pow_const(b, gamma, stride)
        };
        let terms: Vec<Ext> = cols.iter().map(|&c| ood_steps[row][c]).collect();
        let folded = horner(b, base, &terms);
        ood_row_sum.push(match scale {
            None => folded,
            Some(s) => b.emul(folded, s),
        });
        gamma_pow_block.push(scale.unwrap_or_else(|| b.ext_const(&FEE::one())));
        gamma_stride.push(base);

        // g^r·z. `g^r` is a program constant, so this is one MulBase per row
        // rather than a chain of multiplies whose length is data.
        let g_r = generator.pow(row as u64);
        row_points.push(if row == 0 {
            zeta
        } else {
            let c = b.felt_const(g_r);
            b.emul_base(zeta, c)
        });
    }

    let gamma_pow_surviving = pow_const(b, gamma, shape.num_surviving());
    let folded_parts = horner(b, gamma, claimed_parts);
    let h_sum_zpow = b.emul(folded_parts, gamma_pow_surviving);
    let z_pow = pow_const(b, zeta, shape.num_composition_parts);

    assert_eq!(
        commit_ood.is_some(),
        shape.commit_ood.is_some(),
        "a sub-proof's answers are present exactly when its shape answers"
    );
    let commit_ood = shape
        .commit_ood
        .zip(commit_ood)
        .map(|(cols, (point, answers))| {
            assert_eq!(answers.len(), cols.count, "one answer per answered column");
            assert!(
                cols.count > 0 && cols.first + cols.count <= shape.num_total_cols,
                "the answered columns lie inside the row"
            );
            let stride = gamma_stride[0];
            let answers_sum = horner(b, stride, answers);
            let one = b.ext_const(&FEE::one());
            // `z0` must avoid every point DEEP already has a quotient at (each
            // `g^r·z` and `z^P`), as the host verifier checks: the product of
            // the differences, inverted against one, is unprovable when any
            // difference is zero.
            let mut gap = b.esub(z_pow, point);
            for &row_point in &row_points {
                let d = b.esub(row_point, point);
                gap = b.emul(gap, d);
            }
            let _ = b.ediv(one, gap);
            let gamma_pow_first = match cols.first {
                0 => one,
                first => pow_const(b, stride, first),
            };
            let zero = b.ext_const(&FEE::zero());
            let scale = b.esub(zero, gamma_pow_first);
            let gamma_pow_count = pow_const(b, stride, cols.count);
            CommitOodInvariants {
                point,
                answers_sum,
                scale,
                gamma_pow_first,
                gamma_pow_count,
            }
        });

    DeepInvariants {
        ood_row_sum,
        h_sum_zpow,
        z_pow,
        row_points,
        gamma_pow_surviving,
        gamma_pow_block,
        gamma_stride,
        commit_ood,
    }
}

/// Preserve the verifier's `precomputed ‖ main ‖ aux` opening order. Base words already have the
/// extension layout.
pub struct DeepOpening {
    /// The query's domain point, a base-field element.
    pub point: Felt,
    /// `precomputed ‖ main ‖ aux`, one cell per full-width column.
    pub trace: Vec<Ext>,
    /// The composition parts opened at this point.
    pub parts: Vec<Ext>,
}

/// Reconstruct `DEEP(υ)` from the opened trace values and composition parts. The FRI leg checks the
/// result.
pub fn emit_deep_point(
    b: &mut LfmBuilder,
    shape: &DeepShape,
    gamma: Ext,
    inv: &DeepInvariants,
    opening: &DeepOpening,
) -> Ext {
    assert_eq!(
        opening.trace.len(),
        shape.num_total_cols,
        "an opening covers every trace column"
    );
    assert_eq!(opening.parts.len(), shape.num_composition_parts);

    let one = b.ext_const(&FEE::one());
    let point = opening.point.as_ext();

    let mut trace_term: Option<Ext> = None;
    // The answered columns' run of row 0's fold, kept for their quotients.
    let mut answered_run: Option<Ext> = None;
    for row in 0..shape.num_eval_points {
        let (cols, start, _) = shape.block(row);
        let terms: Vec<Ext> = cols.iter().map(|&c| opening.trace[c]).collect();
        let folded = match (row, shape.commit_ood, &inv.commit_ood) {
            // Row 0 of a bound sub-proof folds as three runs — before, the
            // answered columns, after — `before + γ^{first}·(run +
            // γ^{count}·after)`: the same MulAdds as one Horner, and the
            // middle run is the answers' quotients' fold.
            (0, Some(c), Some(ci)) => {
                let base = inv.gamma_stride[0];
                let run = horner(b, base, &terms[c.first..c.first + c.count]);
                answered_run = Some(run);
                let after = &terms[c.first + c.count..];
                let mut acc = if after.is_empty() {
                    run
                } else {
                    let tail = horner(b, base, after);
                    b.emul_add(tail, ci.gamma_pow_count, run)
                };
                if c.first > 0 {
                    let head = horner(b, base, &terms[..c.first]);
                    acc = b.emul_add(acc, ci.gamma_pow_first, head);
                }
                acc
            }
            _ => horner(b, inv.gamma_stride[row], &terms),
        };
        let scaled = if start == 0 {
            folded
        } else {
            b.emul(folded, inv.gamma_pow_block[row])
        };
        let numerator = b.esub(scaled, inv.ood_row_sum[row]);
        // υ − g^r·z, inverted against one so a vanishing denominator is
        // unprovable rather than silently 0/0 = 1.
        let denominator = b.esub(point, inv.row_points[row]);
        let den_inv = b.ediv(one, denominator);
        trace_term = Some(match trace_term {
            None => b.emul(numerator, den_inv),
            Some(acc) => b.emul_add(numerator, den_inv, acc),
        });
    }

    let folded_parts = horner(b, gamma, &opening.parts);
    let h_sum = b.emul(folded_parts, inv.gamma_pow_surviving);
    let h_numerator = b.esub(h_sum, inv.h_sum_zpow);
    let h_denominator = b.esub(point, inv.z_pow);
    let h_den_inv = b.ediv(one, h_denominator);

    let mut trace_term = trace_term.expect("at least one evaluation point");
    if let Some(ci) = inv.commit_ood.as_ref().filter(|_| answers_term_on()) {
        let run = answered_run.expect("row 0 folded the answered run");
        let numerator = b.esub(run, ci.answers_sum);
        let scaled = b.emul(numerator, ci.scale);
        // υ − z0, inverted against one like every other denominator here.
        let denominator = b.esub(point, ci.point);
        let den_inv = b.ediv(one, denominator);
        trace_term = b.emul_add(scaled, den_inv, trace_term);
    }
    b.emul_add(h_numerator, h_den_inv, trace_term)
}

#[cfg(test)]
thread_local! {
    /// A mutation for the leg's negative tests: emit DEEP without the answers'
    /// quotients, on this thread.
    pub(crate) static WITHOUT_ANSWERS_TERM: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether DEEP folds the answers' quotients: always, outside a test mutation.
fn answers_term_on() -> bool {
    #[cfg(test)]
    {
        !WITHOUT_ANSWERS_TERM.with(|c| c.get())
    }
    #[cfg(not(test))]
    {
        true
    }
}

/// Use the same OOD sums and coefficient run for `υ` and `−υ`. Only the denominators change with
/// the point.
pub fn emit_deep_query(
    b: &mut LfmBuilder,
    shape: &DeepShape,
    gamma: Ext,
    inv: &DeepInvariants,
    regular: &DeepOpening,
    symmetric: &DeepOpening,
) -> (Ext, Ext) {
    (
        emit_deep_point(b, shape, gamma, inv, regular),
        emit_deep_point(b, shape, gamma, inv, symmetric),
    )
}
