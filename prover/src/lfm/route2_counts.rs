//! Route 2 (review M-R2.1): the counts a bounded level-1 routine executes, derived by the
//! verifier, and the one comparison against what a program states.
//!
//! A bounded routine runs a fixed number of slots and derives its live prefix from a count `m`
//! (range-checked, its active bits derived from it). The program fixes how `m` is used, not its
//! value. The value must be the admitted statement's, derived by the verifier through the pinned
//! planner (the host's `argue_plan_packed` at the format's cap and pack, then
//! `gkr_lockstep::ladder_steps` over each bin's tree heights), never read from a proof. Two forms,
//! both here:
//! - verifier constant ([`emit_count_is`]): the program the verifier derives asserts the count
//!   cell equal to the derived value, so a program stating `m − 1` has no execution;
//! - public vector ([`check_counts`]): the program publishes its counts and the verifier compares
//!   them, position by position, against the derivation ([`ladder_counts`], [`counted_bins`]).
//!
//! Prototype: outside the tests only the bounded ladder's helpers have a caller yet; the
//! derivation and the comparisons are wired into a verifier entry with the class selection.
#![cfg_attr(not(test), allow(dead_code))]

use multilinear::gkr_lockstep::{LadderStep, ladder_steps};
use multilinear::whir_chain::GkrLadder;

use super::builder::{Bit, Felt, LfmBuilder};
use super::transcript_replay::SqueezedState;
use crate::tables::types::FE;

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

/// Select between two post-squeeze replay states at one cursor: `a ? new : old` on every carried
/// cell (the pending segment's halves, the output buffer's words).
pub(crate) fn mux_squeezed_state(
    b: &mut LfmBuilder,
    a: Bit,
    old: &SqueezedState,
    new: &SqueezedState,
) -> SqueezedState {
    assert_eq!(
        old.out_pos, new.out_pos,
        "a state selects only at one cursor"
    );
    assert_eq!(
        old.buf.is_some(),
        new.buf.is_some(),
        "both buffered or neither"
    );
    let halves = old
        .halves
        .iter()
        .zip(&new.halves)
        .map(|(o, n)| Felt(b.select(a, o.as_cell(), n.as_cell()).0.addr()))
        .collect();
    let buf = old.buf.zip(new.buf).map(|(o, n)| {
        let cells: Vec<_> = o
            .cells()
            .iter()
            .zip(n.cells())
            .map(|(x, y)| b.select(a, *x, *y).0)
            .collect();
        super::edsl::WrapDigest::from_cells(&cells)
    });
    SqueezedState {
        halves,
        buf,
        out_pos: new.out_pos,
    }
}

/// One bin of an admitted block's argue: where it is (group in statement order, its class, its
/// stream), the heights of its trees in member and chunk order, and the host's ladder schedule
/// over them.
#[derive(Clone, Debug)]
pub(crate) struct CountedBin {
    pub group: usize,
    pub class: char,
    /// The group's local stream (`true`) or its global one.
    pub local: bool,
    pub bin: usize,
    pub input_vars: Vec<usize>,
    pub steps: Vec<LadderStep>,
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

/// The normal profile's step capacity of an F bin: the most ladder steps (every one draws `c₂`
/// under [`GkrLadder::DoubleC2`]: the two-layer ones and a closing one-layer step) any F bin of
/// the three named run-5 statements runs, the first step included. A key constant
/// (`route2_counted_bins_are_the_host_planners` checks it against the statements). An F bin over
/// it is outside the normal profile; the overflow profile is not built.
pub(crate) const F_STEP_CAP: usize = 14;

/// The normal profile's step capacity of a W (walk) bin: the most ladder steps any W bin of the
/// three named run-5 statements runs (13: trees of height 25). A key constant from the census
/// (`route2_counted_bins_are_the_host_planners`); no W certificate yet, so a taller W bin is outside
/// the normal profile.
pub(crate) const W_STEP_CAP: usize = 13;

/// The normal profile's step capacity of the P (page) bin: the most ladder steps the page group's
/// bin runs on the three named run-5 statements (12: trees of height 24; its tree COUNT varies,
/// 48 / 53 / 54, which the counted-step form does not bound). A census key constant.
pub(crate) const P_STEP_CAP: usize = 12;

/// The bounded form's step capacity of a class's bins: F, W and P (the variable positions whose step
/// counts the statement moves); `None` for K, C and E, whose tables sit at fixed heights (their step
/// counts are the class's; a partial K group differs from a full one in its tree count only).
pub(crate) const fn class_step_cap(class: char) -> Option<usize> {
    match class {
        'F' => Some(F_STEP_CAP),
        'W' => Some(W_STEP_CAP),
        'P' => Some(P_STEP_CAP),
        _ => None,
    }
}

#[cfg(test)]
thread_local! {
    /// Test only: on this thread, one class's capacity replaced (the boundary refusal's test: a
    /// verifier cap of 13 against an admitted 14-step F bin).
    pub(crate) static CAP_OVERRIDE: std::cell::Cell<Option<(char, usize)>> =
        const { std::cell::Cell::new(None) };
}

/// [`class_step_cap`], or a test's override on this thread.
pub(crate) fn cap_of(class: char) -> Option<usize> {
    #[cfg(test)]
    if let Some((c, cap)) = CAP_OVERRIDE.with(std::cell::Cell::get)
        && c == class
    {
        return Some(cap);
    }
    // TEST FAULT (feature `r2-fault`; MUST NOT EXIST IN ANY PR): `gov-fcap-13` lowers the F
    // capacity to 13 on BOTH sides (governance runs in the prover's and the verifier's derivation),
    // so a real statement with a 14-step F bin (26427147) is NOT governed and proves and verifies
    // with straight ladders and today's leaf (D14's owed end to end on the card).
    #[cfg(feature = "r2-fault")]
    if class == 'F' && super::route2_open::r2_fault_word().as_deref() == Some("gov-fcap-13") {
        return Some(13);
    }
    class_step_cap(class)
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

#[cfg(all(test, not(feature = "blake2b-320")))]
mod tests {
    use super::*;

    /// The verifier's comparison: equal vectors pass; a changed count, a missing and an extra one
    /// are refused, the refusal naming the position.
    #[test]
    fn check_counts_names_the_first_difference() {
        assert_eq!(check_counts("t", &[0, 2, 4], &[0, 2, 4]), Ok(()));
        let e = check_counts("t", &[0, 1, 4], &[0, 2, 4]).unwrap_err();
        assert!(
            e.contains("count 1 is 1, the statement's schedule says 2"),
            "{e}"
        );
        assert!(check_counts("t", &[0, 2], &[0, 2, 4]).is_err());
        assert!(check_counts("t", &[0, 2, 4, 6], &[0, 2, 4]).is_err());
        assert_eq!(
            ladder_counts(&[3, 4, 4], GkrLadder::Double),
            vec![0, 2],
            "E2's bin"
        );
        assert_eq!(ladder_counts(&[5], GkrLadder::Single), vec![0, 1, 2, 3, 4]);
    }

    /// Parity (D-ROUTE2-PARITY): a bin of heights 23 and one of 24 run the same twelve steps (equal
    /// count vectors), so the count cannot bind parity; their relation descriptors differ at the
    /// closing step, and the comparison refuses either for the other.
    #[test]
    fn the_relation_descriptor_binds_parity_where_the_count_cannot() {
        let (odd, even) = ([23usize, 20], [24usize, 20]);
        assert_eq!(
            ladder_counts(&odd, GkrLadder::Double),
            ladder_counts(&even, GkrLadder::Double)
        );
        assert_eq!(ladder_counts(&odd, GkrLadder::Double).len(), 12);
        let (d_odd, d_even) = (relation_vector(&odd, 13), relation_vector(&even, 13));
        // Slot 11 (parent 22): 23 goes one layer, 24 two; 20 is done.
        assert_eq!(&d_odd[22..24], &[1, 0]);
        assert_eq!(&d_even[22..24], &[2, 0]);
        let e = check_counts("relations", &d_even, &d_odd).unwrap_err();
        assert!(
            e.contains("count 22 is 2, the statement's schedule says 1"),
            "{e}"
        );
        assert!(check_counts("relations", &d_odd, &d_even).is_err());
    }

    /// ★ On the three run-5 statements (canonical): [`counted_bins`] is the host planner's own
    /// schedule — its bins and ladder rounds equal piece 8a's (48+39 / 98+78 / 106+43 bins,
    /// 11,640 / 23,388 / 20,090 rounds); the raw commit-order statement is refused (admission);
    /// the F classes' count vector with one count lowered is refused by [`check_counts`].
    #[test]
    #[ignore = "needs CENSUS_ELF and CENSUS_FILES (the run-5 proofs)"]
    fn route2_counted_bins_are_the_host_planners() {
        use crate::lfm::levels_file::BlockLevelsFile;
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let frame_of = |st: &crate::block_whir::OwnedBlockStatement| {
            crate::block_whir::block_frame(st.view(), &elf, &opts, &format).expect("frame")
        };
        let want: std::collections::BTreeMap<&str, (usize, usize, usize)> = [
            ("25475471", (48, 39, 11_640)),
            ("25481021", (98, 78, 23_388)),
            ("26427147", (106, 43, 20_090)),
        ]
        .into_iter()
        .collect();
        let mut cap_seen = 0usize;
        let mut class_seen = std::collections::BTreeMap::<char, usize>::new();
        for path in std::env::var("CENSUS_FILES")
            .expect("CENSUS_FILES")
            .split(':')
        {
            let bytes = std::fs::read(path).expect("proof");
            let mut st = BlockLevelsFile::from_published(&bytes, None)
                .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
                .expect("decode")
                .1
                .statement;
            let raw = frame_of(&st);
            let refused = counted_bins(&raw, &format).expect_err("raw commit order");
            let sp = crate::block_whir::slot_plan::canonical_order(
                &crate::block_whir::slot_plan::frame_labels(&raw),
            );
            st.groups = crate::block_whir::slot_plan::stated_groups(
                &st.groups,
                &sp,
                raw.local_base.unwrap_or(usize::MAX),
            );
            let frame = frame_of(&st);
            let bins = counted_bins(&frame, &format).expect("admitted");
            let global = bins.iter().filter(|b| !b.local).count();
            let local = bins.len() - global;
            let rounds: usize = bins
                .iter()
                .flat_map(|b| b.steps.iter().map(|s| s.parent))
                .sum();
            let block = want
                .keys()
                .find(|k| path.contains(*k))
                .copied()
                .unwrap_or("?");
            let f = count_vector(&bins, "F");
            let most = bins
                .iter()
                .filter(|b| b.class == 'F')
                .map(|b| b.steps.len())
                .max()
                .expect("an F bin");
            println!("R2 COUNTS {block}: F bins run at most {most} ladder steps");
            assert!(
                most <= F_STEP_CAP,
                "{block}: F_STEP_CAP {F_STEP_CAP} < {most}"
            );
            cap_seen = cap_seen.max(most);
            let first = bins.iter().find(|b| b.class == 'F').expect("an F bin");
            println!(
                "R2 COUNTS {block}: first F bin: group {} bin {} local {} trees {:?} steps {}",
                first.group,
                first.bin,
                first.local,
                first.input_vars,
                first.steps.len()
            );
            for class in crate::block_whir::slot_plan::CLASS_ORDER {
                let of: Vec<&CountedBin> = bins.iter().filter(|b| b.class == class).collect();
                if let Some(most) = of.iter().map(|b| b.steps.len()).max() {
                    let seen = class_seen.entry(class).or_default();
                    *seen = (*seen).max(most);
                    if let Some(cap) = class_step_cap(class) {
                        assert!(most <= cap, "{block}: {class} capacity {cap} < {most}");
                    }
                }
                let groups: std::collections::BTreeSet<usize> =
                    of.iter().map(|b| b.group).collect();
                let steps: Vec<usize> = of.iter().map(|b| b.steps.len()).collect();
                let trees: Vec<usize> = of.iter().map(|b| b.input_vars.len()).collect();
                let heights: Vec<usize> = of
                    .iter()
                    .map(|b| b.input_vars.iter().copied().max().unwrap_or(0))
                    .collect();
                println!(
                    "R2 CLASS {block} {class}: groups {} bins {} (local {}) steps max {:?} {:?} trees {:?} tallest {:?}",
                    groups.len(),
                    of.len(),
                    of.iter().filter(|b| b.local).count(),
                    steps.iter().max(),
                    steps,
                    trees,
                    heights
                );
            }
            let f_bins = bins.iter().filter(|b| b.class == 'F').count();
            let f_steps: usize = bins
                .iter()
                .filter(|b| b.class == 'F')
                .map(|b| b.steps.len())
                .sum();
            let f_rounds: u64 = bins
                .iter()
                .filter(|b| b.class == 'F')
                .flat_map(|b| b.steps.iter().map(|s| s.parent as u64))
                .sum();
            println!(
                "R2 COUNTS {block}: bins {global}+{local} rounds {rounds} · F: {f_bins} bins {f_steps} steps {f_rounds} rounds, vector of {} counts · raw refused: {refused}",
                f.len()
            );
            if let Some(&(g, l, r)) = want.get(block) {
                assert_eq!((global, local, rounds), (g, l, r), "{block}: piece 8a's");
            }
            check_counts("F", &f, &count_vector(&bins, "F")).expect("its own derivation");
            // One count lowered: the last step of the first F bin with a round.
            let mut lowered = f.clone();
            let at = lowered
                .iter()
                .rposition(|&c| c > 0)
                .expect("an F step with a round");
            lowered[at] -= 1;
            let e = check_counts("F", &lowered, &f).expect_err("m − 1 refused");
            println!("R2 COUNTS {block}: m − 1 at position {at}: {e}");
        }
        assert_eq!(
            cap_seen, F_STEP_CAP,
            "the normal profile's F capacity is the statements' most"
        );
        for class in ['F', 'W', 'P'] {
            assert_eq!(
                class_seen.get(&class).copied(),
                class_step_cap(class),
                "the normal profile's {class} capacity is the statements' most"
            );
        }
        println!("R2 CLASS caps seen {class_seen:?}");
    }

    /// ★ Review L2 (R-ROUTE2-R3), under D14: the capacity is governance's boundary. On the
    /// admitted run-5 statements (census), 26427147 (an F bin of 14 steps, at the F capacity) is
    /// governed; under a verifier F cap of 13 it is NOT governed (the ladder rule names the bin)
    /// and the production L1 derivation (`WhirBlockPlan::derive`) still derives (straight ladders,
    /// today's leaf); likewise 25481021's 13-step W bins under a W cap of 12. Each cap restored
    /// governs again.
    #[test]
    #[ignore = "needs CENSUS_ELF and CENSUS_FILES (the run-5 proofs)"]
    fn route2_capacity_refusal_is_the_production_boundary() {
        use crate::lfm::levels_file::BlockLevelsFile;
        use crate::lfm::whir_block::WhirBlockPlan;
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let canonical = |block: &str| {
            let path = std::env::var("CENSUS_FILES")
                .expect("CENSUS_FILES")
                .split(':')
                .find(|p| p.contains(block))
                .map(str::to_owned)
                .unwrap_or_else(|| panic!("{block} in CENSUS_FILES"));
            let bytes = std::fs::read(path).expect("proof");
            let mut st = BlockLevelsFile::from_published(&bytes, None)
                .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
                .expect("decode")
                .1
                .statement;
            let raw =
                crate::block_whir::block_frame(st.view(), &elf, &opts, &format).expect("frame");
            let sp = crate::block_whir::slot_plan::canonical_order(
                &crate::block_whir::slot_plan::frame_labels(&raw),
            );
            st.groups = crate::block_whir::slot_plan::stated_groups(
                &st.groups,
                &sp,
                raw.local_base.unwrap_or(usize::MAX),
            );
            st
        };
        // (The census inputs' 25481021 has no W group; 26427147 has one.)
        for (block, class) in [("26427147", 'F'), ("26427147", 'W')] {
            let st = canonical(block);
            // The cap one below the statement's tallest bin of the class (the run-5 proofs had
            // 14-step F and 13-step W bins; the census inputs may differ).
            let frame =
                crate::block_whir::block_frame(st.view(), &elf, &opts, &format).expect("frame");
            let cap = counted_bins(&frame, &format)
                .expect("bins")
                .iter()
                .filter(|b| b.class == class)
                .map(|b| b.steps.len())
                .max()
                .unwrap_or_else(|| panic!("{block}: a {class} bin"))
                - 1;
            drop(frame);
            let derive =
                || WhirBlockPlan::derive(&elf, &opts, &format, st.view(), None).map(|_| ());
            let govern = || {
                let frame =
                    crate::block_whir::block_frame(st.view(), &elf, &opts, &format).expect("frame");
                crate::lfm::whir_block::r2_leaf_governs(
                    elf.as_slice().into(),
                    &frame,
                    &st.view(),
                    &format,
                    &opts,
                )
                .err()
            };
            derive().unwrap_or_else(|e| panic!("{block}: derives at the production caps: {e}"));
            assert_eq!(govern(), None, "{block}: governed at the production caps");
            // D14: over the capacity the statement is NOT GOVERNED (straight ladders, today's
            // leaf), named by the ladder rule; the derivation is no longer refused.
            CAP_OVERRIDE.with(|c| c.set(Some((class, cap))));
            let over = derive();
            let reason = govern();
            CAP_OVERRIDE.with(|c| c.set(None));
            over.unwrap_or_else(|e| panic!("{block}: derives over the capacity (D14): {e}"));
            let e = reason.expect("not governed over the capacity");
            println!("R2 L2 {block} {class} cap {cap}: not governed: {e}");
            assert!(
                e.starts_with(crate::lfm::whir_block::R2_GOV_RULES[4])
                    && e.contains(&format!(
                        "runs {} ladder steps, over the normal profile's {class} capacity {cap}",
                        cap + 1
                    )),
                "{block}: {e}"
            );
            derive().unwrap_or_else(|e| panic!("{block}: derives again: {e}"));
            assert_eq!(govern(), None, "{block}: governed again");
        }
    }
}
