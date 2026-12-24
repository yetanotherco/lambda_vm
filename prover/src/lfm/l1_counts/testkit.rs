//! Test-only items of level 1's counts.

use super::*;

/// One bin's ladder counts, the host's own schedule from its tree heights alone: each step's
/// round count (its parent layer), in step order. The step count is the vector's length.
pub(crate) fn ladder_counts(input_vars: &[usize], form: GkrLadder) -> Vec<u64> {
    ladder_steps(input_vars, form)
        .iter()
        .map(|s| s.parent as u64)
        .collect()
}

/// A bin's relation descriptor over `cap` step slots: for slot `k` and tree `i` (the bin's
/// trees in order), the layers it descends there, `min(2, max(0, h_i − 2k))` (double ladder).
/// It fixes each step's active trees, degree, halves and leaf points; the step count alone does
/// not (heights 23 and 24 both run twelve steps).
pub(crate) fn relation_vector(input_vars: &[usize], cap: usize) -> Vec<u64> {
    (0..cap)
        .flat_map(|k| {
            input_vars
                .iter()
                .map(move |&h| h.saturating_sub(2 * k).min(2) as u64)
        })
        .collect()
}

/// The verifier's comparison of the counts a program stated against the statement's: same length,
/// equal at every position. The refusal names the first position that differs.
pub(crate) fn check_counts(what: &str, stated: &[u64], expected: &[u64]) -> Result<(), String> {
    if stated.len() != expected.len() {
        return Err(format!(
            "{what}: {} counts stated, the statement's schedule has {}",
            stated.len(),
            expected.len()
        ));
    }
    match stated.iter().zip(expected).position(|(s, e)| s != e) {
        Some(i) => Err(format!(
            "{what}: count {i} is {}, the statement's schedule says {}",
            stated[i], expected[i]
        )),
        None => Ok(()),
    }
}

/// In-program form: the count cell `m` equals the verifier-derived `expected`, a constant of the
/// program the verifier derives from the admitted statement.
pub(crate) fn emit_count_is(b: &mut LfmBuilder, m: Felt, expected: u64) {
    let want = b.felt_const(FE::from(expected));
    b.assert_eq(m, want);
}

/// `active[j] = [m > j]` for `j < cap`, and `[m > cap]` asserted zero, over a counter range-checked
/// to `bits` bits: `x_j = m + 2^bits − 1 − j < 2^(bits+1)`, whose bit `bits` is `[m ≥ j + 1]`. The
/// bounded routine's live prefix: fixing `m` fixes the mask to `1^m 0^(cap−m)`.
pub(crate) fn emit_active_bits(b: &mut LfmBuilder, m: Felt, cap: usize, bits: usize) -> Vec<Bit> {
    assert!(cap < (1 << bits), "the capacity fits the counter's bits");
    let low = b.bit_dec(m, bits);
    let mut acc = b.felt_const(FE::zero());
    for (i, bit) in low.iter().enumerate() {
        let w = b.felt_const(FE::from(1u64 << i));
        acc = b.mul_add(bit.as_felt(), w, acc);
    }
    b.assert_eq(acc, m);
    let mut active = Vec::with_capacity(cap);
    for j in 0..=cap {
        let shift = b.felt_const(FE::from((1u64 << bits) - 1 - j as u64));
        let x = b.add(m, shift);
        let a = b.bit_dec(x, bits + 1)[bits];
        if j < cap {
            active.push(a);
        } else {
            let zero = b.felt_const(FE::zero());
            b.assert_eq(a.as_felt(), zero);
        }
    }
    active
}

/// ★ Every bin of an admitted block, as the host verifier plans it: under a governed format the
/// frame must pass route 2's statement rules ([`crate::block_whir::slot_plan::r2_statement_checks`],
/// governance since D14); then per group, per stream (local
/// before global, as the verifier argues them), the packed plan at the format's cap and pack, and
/// each bin's ladder at the format's ladder. Refuses a frame admission refuses and a format whose
/// argue is not batched.
pub(crate) fn counted_bins(
    frame: &crate::block_whir::BlockFrame,
    format: &crate::block_whir::BlockFormat,
) -> Result<Vec<CountedBin>, String> {
    use stark::multilinear_table::batched::ClassTables;
    use stark::multilinear_table::{ArgueShape, argue_plan_packed};
    if crate::block_whir::slot_plan::route2_governs(format) {
        crate::block_whir::slot_plan::r2_statement_checks(frame, format)?;
    }
    let multilinear::whir_chain::ArgueFormat::Batched {
        bin_log_cells,
        pack,
        ladder,
    } = frame.config.format.argue
    else {
        return Err("route 2's counts take the batched argue".into());
    };
    let buses: &[u64] = if frame.local_base.is_some() {
        &crate::tables::local_bytes::LOCAL_BUSES
    } else {
        &[]
    };
    let refs = frame.airs.air_refs();
    let classes = crate::block_whir::slot_plan::frame_classes(frame);
    let mut out = Vec::new();
    let mut at = 0usize;
    for (g, &size) in frame.sizes.iter().enumerate() {
        let members = &frame.order[at..at + size];
        at += size;
        let class = classes[g].ok_or_else(|| format!("group {g}: no class"))?;
        let layouts = members
            .iter()
            .map(|&air| {
                let (w, v) = frame.shapes[air];
                crate::multilinear_prove::layout_of(refs[air], w, v)
                    .map_err(|e| format!("group {g}: {e:?}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let statements: Vec<_> = layouts.iter().map(|l| l.statement()).collect();
        let streams: Vec<(bool, ClassTables<'_>)> =
            if stark::multilinear_block::group_is_local(&statements, buses) {
                vec![
                    (true, ClassTables::split(&statements, buses, true)),
                    (false, ClassTables::split(&statements, buses, false)),
                ]
            } else {
                vec![(false, ClassTables::all(&statements))]
            };
        for (local, split) in &streams {
            let cs = split
                .statements(&statements)
                .map_err(|e| format!("group {g}: {e:?}"))?;
            let shapes: Vec<ArgueShape> = cs.iter().map(ArgueShape::of).collect();
            let plan = argue_plan_packed(&shapes, bin_log_cells, pack);
            for (k, bin) in plan.bins.iter().enumerate() {
                let input_vars: Vec<usize> = bin
                    .iter()
                    .flat_map(|&t| std::iter::repeat_n(plan.tree_vars(t), plan.chunks[t].count))
                    .collect();
                let steps = ladder_steps(&input_vars, ladder);
                out.push(CountedBin {
                    group: g,
                    class,
                    local: *local,
                    bin: k,
                    input_vars,
                    steps,
                });
            }
        }
    }
    Ok(out)
}

thread_local! {
    /// Test only: on this thread, one class's capacity replaced (the boundary refusal's test: a
    /// verifier cap of 13 against an admitted 14-step F bin).
    pub(crate) static CAP_OVERRIDE: std::cell::Cell<Option<(char, usize)>> =
        const { std::cell::Cell::new(None) };
}

/// Each group's ladder step capacity under the bounded form: its class's ([`class_step_cap`]),
/// `None` for the straight classes. Refuses a statement with a bin over its class's capacity.
pub(crate) fn ladder_caps(
    frame: &crate::block_whir::BlockFrame,
    format: &crate::block_whir::BlockFormat,
) -> Result<Vec<Option<usize>>, String> {
    let bins = counted_bins(frame, format)?;
    if let Some((over, cap)) = bins.iter().find_map(|b| {
        cap_of(b.class)
            .filter(|&cap| b.steps.len() > cap)
            .map(|cap| (b, cap))
    }) {
        return Err(format!(
            "route 2: group {} bin {} ({}) runs {} ladder steps, over the normal profile's {} capacity {cap} (no overflow profile)",
            over.group,
            over.bin,
            over.class,
            over.steps.len(),
            over.class
        ));
    }
    Ok(class_caps(frame))
}

/// Each group's class capacity ([`cap_of`]), `None` for the straight classes, without the bins'
/// check ([`ladder_caps`] = the check, then this).
pub(crate) fn class_caps(frame: &crate::block_whir::BlockFrame) -> Vec<Option<usize>> {
    crate::block_whir::slot_plan::frame_classes(frame)
        .into_iter()
        .map(|c| c.and_then(cap_of))
        .collect()
}

/// The count vector of the bins of `classes`, in [`counted_bins`]' order: per bin, its step
/// count, then each step's round count. What a bounded program over those bins states.
pub(crate) fn count_vector(bins: &[CountedBin], classes: &str) -> Vec<u64> {
    bins.iter()
        .filter(|b| classes.contains(b.class))
        .flat_map(|b| {
            std::iter::once(b.steps.len() as u64).chain(b.steps.iter().map(|s| s.parent as u64))
        })
        .collect()
}
