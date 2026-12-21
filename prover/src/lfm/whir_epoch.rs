//! Emit the table and commitment-group checks of `multilinear_table::multi_verify`. Use the same
//! transcript and reduced claims across the two walks.
#![allow(
    clippy::too_many_arguments,
    reason = "PoC emitters take the transcript pieces explicitly"
)]

use multilinear::constraint_argument::FactorKind;
use multilinear::stacking::StackedLayout;
use multilinear::whir::Domain;

use crate::tables::bitwise::NUM_PRECOMPUTED_COLS;
use crate::tables::types::{FE, FEE, GoldilocksField};

use super::builder::{Cell, Ext, LfmBuilder};
use super::preprocessed::{emit_bitwise_preprocessed, emit_const_mle_at};
use super::whir_chain::ChainShape;
use super::whir_stacked::StackedChainWires;
use super::whir_table::{TableShape, TableVerdictWires};
use super::whir_transcript::WhirTranscript;
use super::word::LfmWord;

/// Derive one height per committed column. Columns from one table share a reduced point and
/// therefore a group ID.
pub fn group_columns(shapes: &[(usize, usize)]) -> (Vec<usize>, Vec<usize>) {
    let mut heights = Vec::new();
    let mut group_of = Vec::new();
    for (table, &(width, num_vars)) in shapes.iter().enumerate() {
        for _ in 0..width {
            heights.push(num_vars);
            group_of.push(table);
        }
    }
    (heights, group_of)
}

// =============================================================================
// The roots block
// =============================================================================

/// `multilinear_table::absorb_roots`, emitted: the carried roots, then the
/// derived ones. No draws: the block's front follows the roots with its
/// commit-time answers before it draws `z`, `alpha`, `beta`.
pub fn emit_absorb_roots(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    carried: &[Cell],
    derived: &[LfmWord],
) {
    let _cs = super::builder::census_hook::Scope::new("emit_absorb_roots");
    // A root is the builder's digest width in cells: one on the felt hashes
    // (each call below then absorbs one cell, as it always has), two words of
    // `u32` lanes under BLAKE3.
    let dw = super::edsl::digest_words(b) as usize;
    for root in carried.chunks(dw) {
        let _s = super::builder::census_hook::Scope::new("absorb_root_step");
        transcript.absorb_root(b, super::edsl::WrapDigest::from_cells(root));
    }
    for words in derived.chunks(dw) {
        let _s = super::builder::census_hook::Scope::new("absorb_root_step");
        let cells: Vec<Cell> = words.iter().map(|w| b.digest_const(*w).as_cell()).collect();
        transcript.absorb_root(b, super::edsl::WrapDigest::from_cells(&cells));
    }
}

/// `compute_commit_bus_offset`, emitted: `alpha^2` and `z - bus_id` once, then
/// per published byte two `MulAdd`s for `- index*alpha` and `- value*alpha^2`,
/// one `Div` for the inverse, and one `Add` into the running sum, which the
/// first byte does not need.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) fn emit_expected(
    b: &mut LfmBuilder,
    published: &[u8],
    start_index: u64,
    z: Ext,
    alpha: Ext,
) -> Ext {
    let _cs = super::builder::census_hook::Scope::new("emit_expected");
    if published.is_empty() {
        // ⛔ The host's own early return, and it reads NEITHER challenge.
        return b.ext_const(&FEE::zero());
    }
    let alpha_sq = b.emul(alpha, alpha);
    let bus_id = b.ext_const(&FEE::from(crate::tables::types::BusId::Commit as u64));
    let base = b.esub(z, bus_id);
    let one = b.ext_const(&FEE::one());
    let mut sum: Option<Ext> = None;
    for (offset, value) in published.iter().enumerate() {
        // The two coefficients are NEGATED at emit time, so the fingerprint is
        // two `MulAdd`s rather than two multiplies and two subtractions.
        let index = b.ext_const(&-FEE::from(start_index + offset as u64));
        let byte = b.ext_const(&-FEE::from(u64::from(*value)));
        let term = b.emul_add(index, alpha, base);
        let term = b.emul_add(byte, alpha_sq, term);
        let inverse = b.ediv(one, term);
        sum = Some(match sum {
            None => inverse,
            Some(running) => b.eadd(running, inverse),
        });
    }
    sum.expect("a non-empty public output")
}

// =============================================================================
// Each table's preprocessed leg and the walk's result
// =============================================================================

/// Select the preprocessing check by AIR name, as in the host's DECODE lookup. A table's position
/// need not identify its preprocessing layout.
pub enum PreprocessedRoute<'a> {
    /// Nothing left to check — either the table has no preprocessed columns, or
    /// a prepared opening settled all of them.
    None,
    /// BITWISE: the closed form, `O(NUM_VARS)` where the fold is `O(2^NUM_VARS)`.
    Bitwise,
    /// KECCAK_RC and REGISTER: one shared `eq(point, ·)` per table with each
    /// column folded against it, one row per NONZERO entry.
    ConstMle(&'a [&'a [FE]]),
    /// Check a page table's OFFSET ramp and its INIT columns at the table's reduced point. INIT is
    /// the ELF's genesis data with no prepared opening, so use
    /// [`super::preprocessed::emit_sparse_mle_at`]. PAGE_W has four 16-bit INIT columns.
    ///
    /// Determine whether INIT belongs in preprocessing from the page config and check the expected
    /// AIR width. Private-input pages commit INIT as main columns instead. Keep OFFSET in this
    /// check even for those pages.
    Page {
        offset: &'a [FE],
        init: &'a [&'a [FE]],
    },
    /// A CPU table's TIMESTAMP (main's preprocessed timestamp): the column
    /// `4·(i + 1)` of `2^num_vars` rows, whose extension is `4 + 4·Σ_k 2^k·r_k`
    /// ([`super::preprocessed::emit_timestamp_ramp`]) — no opening, no fold.
    Timestamp { num_vars: usize },
    /// LOCAL_BYTES (`tables::local_bytes`): `X`, `Y`, `X ∧ Y` and `X ⊕ Y` over
    /// the 16 index bits by closed form
    /// ([`super::preprocessed::emit_local_bytes_preprocessed`]): BITWISE's form
    /// on its byte pair, with no third operand.
    LocalBytes,
    /// JUMPDEST_STEP (`tables::jumpdest_step`): state, byte, next and hit over
    /// the 14 index bits by closed form
    /// ([`super::preprocessed::emit_jumpdest_step_preprocessed`]).
    JumpdestStep,
}

/// Use the same `settled` count as the prepared opening. An independent count could skip a column
/// without authenticating it.
pub struct PreprocessedPlan<'a> {
    /// Leading columns the prepared opening covers: `settled_out_of_band`.
    pub settled: usize,
    /// How the columns past those are checked.
    pub route: PreprocessedRoute<'a>,
}

/// Follow `check_preprocessed`'s indirection through each column's factor slot to its source
/// column. Require an unshifted source. Direct indexing could check the wrong claim when factor
/// order differs from column order.
pub fn preprocessed_targets(slot_of: &[usize], kinds: &[FactorKind], columns: usize) -> Vec<usize> {
    (0..columns)
        .map(|column| {
            let factor = *slot_of.get(column).unwrap_or_else(|| {
                panic!(
                    "preprocessed column {column} has no factor slot in a layout of {} columns",
                    slot_of.len()
                )
            });
            let source = kinds
                .get(factor)
                .and_then(FactorKind::source)
                .filter(|source| source.offset == 0)
                .unwrap_or_else(|| {
                    panic!(
                        "preprocessed column {column} rides factor {factor}, which is not an \
                         unshifted committed source"
                    )
                });
            source.column
        })
        .collect()
}

/// Keep one point per table, expanding it to one per column for each commitment group. The closure
/// sums the outputs.
pub struct TableWalk {
    /// `(p, q)` per table, in table order.
    pub outputs: Vec<(Ext, Ext)>,
    /// The reduced point, one per TABLE.
    pub points: Vec<Vec<Ext>>,
    /// Committed columns per table — what the group walk advances by.
    pub widths: Vec<usize>,
    /// Every table's reduced column values, concatenated in table order.
    pub values: Vec<Ext>,
    /// Route 2 (B7a mode, a routed group): the fork as phase C's last constraint round left it,
    /// before the factor values' absorb: the carried opening's entry (piece 10's differential).
    pub entry: Option<super::whir_transcript::WhirTranscript>,
    /// Route 2 (the `rect` differential): phase C's native values at the tap.
    pub(crate) native: Option<super::whir_batch::NativePhaseC>,
}

impl TableWalk {
    /// The host's `points`: one entry per COLUMN, a table's columns sharing that
    /// table's point.
    pub fn column_points(&self) -> Vec<&[Ext]> {
        let mut out = Vec::with_capacity(self.values.len());
        for (point, &width) in self.points.iter().zip(&self.widths) {
            for _ in 0..width {
                out.push(point.as_slice());
            }
        }
        out
    }

    /// Where table `index`'s columns start in the global column order — the
    /// host's `prepared_at` when `index` is the prepared table.
    pub fn column_at(&self, index: usize) -> usize {
        self.widths[..index].iter().sum()
    }
}

/// Whether a test's local mutant is on (a preprocessed leg keeps its pre-port form under one).
fn local_fault_any() -> bool {
    #[cfg(test)]
    {
        super::whir_block::local_faults::get() != super::whir_block::local_faults::Fault::None
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// A table's reduced point and column values, borrowed.
struct PointValues<'a> {
    point: &'a [Ext],
    column_values: &'a [Ext],
}

/// One table's preprocessed columns, checked against the values its own
/// argument settled on.
pub(crate) fn emit_preprocessed_leg(
    b: &mut LfmBuilder,
    plan: &PreprocessedPlan<'_>,
    slot_of: &[usize],
    shape: &TableShape<'_>,
    verdict: &TableVerdictWires,
) {
    let _cs = super::builder::census_hook::Scope::new("emit_preprocessed_leg");
    emit_preprocessed_leg_at(
        b,
        plan,
        slot_of,
        shape,
        &verdict.point,
        &verdict.column_values,
    );
}

/// A table's preprocessed leg as the value-blind body checks it ([`kc_body::pre::Leg`]), for the
/// routes K / C groups reach (no route, LOCAL_BYTES, a CPU table's TIMESTAMP) at a point of
/// `point_len` variables; `None` for every other route (the pre-port form checks it).
pub(crate) fn kc_leg(
    plan: &PreprocessedPlan<'_>,
    slot_of: &[usize],
    shape: &TableShape<'_>,
    point_len: usize,
) -> Option<kc_body::pre::Leg> {
    match &plan.route {
        PreprocessedRoute::None => Some(kc_body::pre::Leg::None),
        PreprocessedRoute::LocalBytes => {
            assert_eq!(
                plan.settled, 0,
                "LOCAL_BYTES' columns are covered by the closed form, not by an opening"
            );
            Some(kc_body::pre::Leg::LocalBytes {
                log_rows: crate::tables::local_bytes::LOG_ROWS,
                targets: preprocessed_targets(
                    slot_of,
                    shape.kinds,
                    crate::tables::local_bytes::NUM_PRECOMPUTED_COLS,
                ),
            })
        }
        PreprocessedRoute::Timestamp { num_vars } => {
            assert_eq!(
                plan.settled, 0,
                "a CPU table's TIMESTAMP is checked by its closed form, not settled by an opening"
            );
            assert_eq!(
                *num_vars, point_len,
                "the TIMESTAMP column is as tall as its table"
            );
            Some(kc_body::pre::Leg::Timestamp {
                stride: crate::tables::cpu::TIMESTAMP_STRIDE,
                target: preprocessed_targets(
                    slot_of,
                    shape.kinds,
                    crate::tables::cpu::NUM_PRECOMPUTED_COLS,
                )[0],
            })
        }
        _ => None,
    }
}

/// [`emit_preprocessed_leg`] at a table's reduced `point` and `column_values`,
/// whatever bus the table argued on.
pub(crate) fn emit_preprocessed_leg_at(
    b: &mut LfmBuilder,
    plan: &PreprocessedPlan<'_>,
    slot_of: &[usize],
    shape: &TableShape<'_>,
    point: &[Ext],
    column_values: &[Ext],
) {
    // The value-blind body's ([`kc_body::pre::emit_leg`]) for the routes K / C groups reach (no
    // route, LOCAL_BYTES, a CPU table's TIMESTAMP); every other route, a local mutant and
    // KC_LEGACY keep the pre-port form.
    if !local_fault_any()
        && !super::whir_block::kc_legacy()
        && let Some(leg) = kc_leg(plan, slot_of, shape, point.len())
    {
        kc_body::pre::emit_leg(b, &leg, point, column_values);
        return;
    }
    let _cs = super::builder::census_hook::Scope::new("emit_preprocessed_leg_at");
    let verdict = PointValues {
        point,
        column_values,
    };
    let columns: &[&[FE]] = match &plan.route {
        PreprocessedRoute::None => return,
        PreprocessedRoute::LocalBytes => {
            assert_eq!(
                plan.settled, 0,
                "LOCAL_BYTES' columns are covered by the closed form, not by an opening"
            );
            #[cfg(test)]
            if super::whir_block::local_faults::get()
                == super::whir_block::local_faults::Fault::NoLocalBytesRoute
            {
                return;
            }
            let targets = preprocessed_targets(
                slot_of,
                shape.kinds,
                crate::tables::local_bytes::NUM_PRECOMPUTED_COLS,
            );
            let values = super::preprocessed::emit_local_bytes_preprocessed(b, verdict.point);
            for (value, &target) in values.iter().zip(&targets) {
                b.assert_eq_ext(*value, verdict.column_values[target]);
            }
            return;
        }
        PreprocessedRoute::JumpdestStep => {
            assert_eq!(
                plan.settled, 0,
                "JUMPDEST_STEP's columns are covered by the closed form, not by an opening"
            );
            let targets = preprocessed_targets(
                slot_of,
                shape.kinds,
                crate::tables::jumpdest_step::NUM_PRECOMPUTED_COLS,
            );
            let values = super::preprocessed::emit_jumpdest_step_preprocessed(b, verdict.point);
            for (value, &target) in values.iter().zip(&targets) {
                b.assert_eq_ext(*value, verdict.column_values[target]);
            }
            return;
        }
        PreprocessedRoute::Bitwise => {
            // The closed form covers all eleven at once, so a settled prefix
            // over them would be two checks on one column rather than none.
            assert_eq!(
                plan.settled, 0,
                "BITWISE's columns are covered by the closed form, not by an opening"
            );
            let targets = preprocessed_targets(slot_of, shape.kinds, NUM_PRECOMPUTED_COLS);
            let values = emit_bitwise_preprocessed(b, verdict.point);
            for (value, &target) in values.iter().zip(&targets) {
                b.assert_eq_ext(*value, verdict.column_values[target]);
            }
            return;
        }
        PreprocessedRoute::Page { offset, init } => {
            assert_eq!(
                plan.settled, 0,
                "a cross-epoch page's columns are checked in the program, not settled \
                 by an opening the cross-epoch proof does not carry"
            );
            let columns = 1 + init.len();
            let targets = preprocessed_targets(slot_of, shape.kinds, columns);
            assert_eq!(
                offset.len(),
                1usize << verdict.point.len(),
                "OFFSET must have one entry per row of its table"
            );
            let ramp = super::preprocessed::emit_offset_ramp(b, verdict.point);
            b.assert_eq_ext(ramp, verdict.column_values[targets[0]]);
            if !init.is_empty() {
                // Each INIT column against its own claimed value, in the
                // table's preprocessed order after OFFSET.
                let values = super::preprocessed::emit_sparse_mle_at(b, init, verdict.point);
                for (value, &target) in values.iter().zip(&targets[1..]) {
                    b.assert_eq_ext(*value, verdict.column_values[target]);
                }
            }
            return;
        }
        PreprocessedRoute::Timestamp { num_vars } => {
            assert_eq!(
                plan.settled, 0,
                "a CPU table's TIMESTAMP is checked by its closed form, not settled by an opening"
            );
            assert_eq!(
                *num_vars,
                verdict.point.len(),
                "the TIMESTAMP column is as tall as its table"
            );
            let targets = preprocessed_targets(
                slot_of,
                shape.kinds,
                crate::tables::cpu::NUM_PRECOMPUTED_COLS,
            );
            let timestamp = super::preprocessed::emit_timestamp_ramp(b, verdict.point);
            b.assert_eq_ext(timestamp, verdict.column_values[targets[0]]);
            return;
        }
        PreprocessedRoute::ConstMle(columns) => columns,
    };

    // The host's own assert, at emit time: an opening may not cover more
    // columns than the table has (`multilinear_table.rs:1069`).
    assert!(
        plan.settled <= columns.len(),
        "a prepared opening settled {} of {} preprocessed columns",
        plan.settled,
        columns.len()
    );
    let remaining = &columns[plan.settled..];
    if remaining.is_empty() {
        return;
    }
    let targets = preprocessed_targets(slot_of, shape.kinds, columns.len());
    let values = emit_const_mle_at(b, remaining, verdict.point);
    for (value, &target) in values.iter().zip(&targets[plan.settled..]) {
        b.assert_eq_ext(*value, verdict.column_values[target]);
    }
}

// =============================================================================
// The commitment-group walk
// =============================================================================

/// One commitment group's wires by CHAIN: its layout, the domain the chains
/// run over, and one chain per run of the shape's split
/// ([`ChainShape::chains`]), which is one per polynomial under
/// `GroupFold::PerPoly` and a run of up to four under `Indexed` (D-ONECHAIN).
pub struct GroupChainWires<'a> {
    pub layout: &'a StackedLayout,
    pub chains: &'a [StackedChainWires<'a>],
    pub shape: &'a ChainShape,
    pub domain: &'a Domain<GoldilocksField>,
    /// The group's commit-time answers, where its proof carries them (the
    /// block's groups; an epoch's carry none).
    pub ood: Option<super::whir_stacked::OodWires<'a>>,
}

/// ★ The commitment-group walk, emitted over each group's chains
/// ([`GroupChainWires`]): `multi_verify`'s second loop
/// (`multilinear_table.rs:1254`), each group's opening
/// [`super::whir_stacked::emit_stacked_verify_chains`].
///
/// The three counters are the host's own: `statement_at` advances by the
/// group's table count, `column_at` by the sum of those tables' COLUMN counts,
/// and the roots by `layout.num_polys()`. A group handed the wrong column slice
/// settles one table's values against another table's commitment, which is
/// precisely what a counter that advanced by tables rather than columns would
/// do.
pub fn emit_group_walk_chains(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    groups: &[GroupChainWires<'_>],
    sizes: &[usize],
    walk: &TableWalk,
) -> Vec<Ext> {
    let _cs = super::builder::census_hook::Scope::new("emit_group_walk_chains");
    emit_group_walk_chains_gamma(b, transcript, groups, sizes, walk, None, None, None)
}

/// [`emit_group_walk_chains`] for ONE group whose column absorb and `γ` the caller's route-2
/// carried absorb already did on `transcript` (`gamma` given: route 2's replacing mode).
pub(crate) fn emit_group_walk_chains_gamma(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    groups: &[GroupChainWires<'_>],
    sizes: &[usize],
    walk: &TableWalk,
    gamma: Option<Ext>,
    mut after_gamma: Option<&mut Option<WhirTranscript>>,
    bounded: Option<&super::whir_stacked::BoundedChain<'_>>,
) -> Vec<Ext> {
    // The value-blind body's ([`kc_body::stacked::emit_group_walk`]) for native openings (route
    // 2's carried `γ`, its transcript after `γ` and its bounded run keep the pre-port walk, as
    // does the 160-bit suite).
    if !cfg!(any(feature = "blake2b-256", feature = "blake2b-320"))
        && gamma.is_none()
        && after_gamma.is_none()
        && bounded.is_none()
        && groups
            .iter()
            .all(|g| g.shape.digest_words == super::kc_adapter::KC_NODE_WORDS)
        && !super::whir_block::kc_legacy()
    {
        assert_eq!(groups.len(), sizes.len(), "one size per commitment group");
        assert_eq!(
            sizes.iter().sum::<usize>(),
            walk.widths.len(),
            "the groups' sizes must cover every table exactly once"
        );
        let points = walk.column_points();
        let mut statement_at = 0usize;
        let mut column_at = 0usize;
        let mut walk_groups = Vec::with_capacity(groups.len());
        for (group, &size) in groups.iter().zip(sizes) {
            let width: usize = walk.widths[statement_at..statement_at + size].iter().sum();
            assert_eq!(
                width,
                group.layout.placements().len(),
                "one claimed value per column of the layout"
            );
            assert_eq!(
                group.shape.num_vars,
                group.layout.n_stack(),
                "every stacked polynomial has the stack's variables"
            );
            walk_groups.push(kc_body::stacked::WalkGroup {
                plan: super::whir_stacked::stacked_plan(
                    b,
                    group.layout,
                    group.shape,
                    group.domain,
                    &points[column_at..column_at + width],
                ),
                chains: group.chains,
                ood: group.ood.map(|o| (o.point, o.answers)),
            });
            statement_at += size;
            column_at += width;
        }
        return kc_body::stacked::emit_group_walk(
            b,
            transcript,
            &mut super::whir_chain::ChainHooks,
            &walk_groups,
            sizes,
            &walk.widths,
            &points,
            &walk.values,
        );
    }
    let _cs = super::builder::census_hook::Scope::new("emit_group_walk_chains_gamma");
    assert!(
        gamma.is_none() || groups.len() == 1,
        "a carried gamma is one group's"
    );
    assert!(
        after_gamma.is_none() || groups.len() == 1,
        "a transcript after gamma is one group's"
    );
    assert_eq!(groups.len(), sizes.len(), "one size per commitment group");
    assert_eq!(
        sizes.iter().sum::<usize>(),
        walk.widths.len(),
        "the groups' sizes must cover every table exactly once"
    );
    let points = walk.column_points();
    let mut statement_at = 0usize;
    let mut column_at = 0usize;
    let mut gammas = Vec::with_capacity(groups.len());
    for (group, &size) in groups.iter().zip(sizes) {
        let _s = super::builder::census_hook::Scope::new("gamma_group");
        let width: usize = walk.widths[statement_at..statement_at + size].iter().sum();
        gammas.push(super::whir_stacked::emit_stacked_verify_chains_gamma(
            b,
            transcript,
            group.layout,
            group.chains,
            &points[column_at..column_at + width],
            &walk.values[column_at..column_at + width],
            group.ood,
            group.shape,
            group.domain,
            gamma,
            after_gamma.as_deref_mut(),
            bounded,
        ));
        statement_at += size;
        column_at += width;
    }
    gammas
}

/// The walk's cells a group's stack holds when each table's leading `outside[k]` columns are
/// left out: `(table k, global column)` for table `k`'s columns `outside[k]..widths[k]`, the
/// tables' columns laid end to end in table order. Refuses a count at or over its width.
pub fn kept_walk_columns(
    widths: &[usize],
    outside: &[usize],
) -> Result<Vec<(usize, usize)>, String> {
    if outside.len() != widths.len() {
        return Err(format!(
            "a group of {} tables and {} closing prefixes",
            widths.len(),
            outside.len()
        ));
    }
    let mut kept = Vec::new();
    let mut at = 0usize;
    for (k, (&width, &count)) in widths.iter().zip(outside).enumerate() {
        if count >= width {
            return Err(format!(
                "the group's table {k}: its closing prefix of {count} columns is its whole \
                 width {width}: refused"
            ));
        }
        kept.extend((at + count..at + width).map(|column| (k, column)));
        at += width;
    }
    Ok(kept)
}

/// [`emit_group_walk_chains`] for ONE group whose stack holds each table's columns
/// `outside[k]..width` (a closing child: the leading `outside[k]` columns, the instruction prefix,
/// are the closing stack's, read there from the same walk). The kept points and values are the
/// walk's own cells, selected: no new instruction. Refused at emit time: a count at or over its
/// table's width (a table keeps a column in its group), and a kept column count that is not the
/// layout's.
pub fn emit_group_walk_chains_kept(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    group: &GroupChainWires<'_>,
    walk: &TableWalk,
    outside: &[usize],
) -> Result<Ext, String> {
    let _cs = super::builder::census_hook::Scope::new("emit_group_walk_chains_kept");
    let kept = kept_walk_columns(&walk.widths, outside)?;
    let points: Vec<&[Ext]> = kept
        .iter()
        .map(|&(k, _)| walk.points[k].as_slice())
        .collect();
    let values: Vec<Ext> = kept.iter().map(|&(_, at)| walk.values[at]).collect();
    if values.len() != group.layout.placements().len() {
        return Err(format!(
            "the group keeps {} columns and its layout places {}",
            values.len(),
            group.layout.placements().len()
        ));
    }
    Ok(super::whir_stacked::emit_stacked_verify_chains_gamma(
        b,
        transcript,
        group.layout,
        group.chains,
        &points,
        &values,
        group.ood,
        group.shape,
        group.domain,
        None,
        None,
        None,
    ))
}

// =============================================================================
// The tables a verify settles by name
// =============================================================================

/// Refuse any unhandled AIR with preprocessed columns. Skipping it would omit `check_preprocessed`
/// without an opening to replace it.
pub const BITWISE_NAME: &str = "BITWISE";
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) const DECODE_NAME: &str = "DECODE";
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) const KECCAK_RC_NAME: &str = "KECCAK_RC";
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) const REGISTER_NAME: &str = "REGISTER";
/// What every CPU table's name starts with (`CPU[k]`): its TIMESTAMP takes the
/// closed-form route.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) const CPU_NAME_PREFIX: &str = "CPU[";

/// A group's chains, hinted for a stack of `polys` polynomials under `shape`: one
/// chain per run of [`ChainShape::chains`], each at its run's shape — the count
/// and the shapes the verifier's own layout and format give rather than the
/// proof's.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) fn hint_group_chains_shaped(
    b: &mut LfmBuilder,
    arena: super::instr::ArenaId,
    at: &mut u32,
    polys: usize,
    shape: &ChainShape,
) -> GroupChains {
    if shape.digest_words != super::kc_adapter::KC_NODE_WORDS {
        return hint_group_chains_any_width(b, arena, at, polys, shape);
    }
    let runs = shape.chains(polys);
    let layouts: Vec<_> = runs
        .iter()
        .map(|run| super::whir_chain::round_layout(&shape.run(run.len())))
        .collect();
    let mut cur = super::kc_adapter::ArenaAt::new(arena, *at);
    let (finals, storage) = kc_body::hint::hint_group_chains(b, &mut cur, &layouts);
    *at = cur.at;
    GroupChains {
        finals,
        storage: storage
            .into_iter()
            .map(super::whir_chain::RoundStorage)
            .collect(),
        runs,
    }
}

/// Whether a block group's opening takes the value-blind body ([`emit_group_opening`]): a native
/// opening (`native`: verified, no route-2 envelope, leaf or carried `γ`), two-word digests,
/// BLAKE3, not KC_LEGACY. Decided BEFORE the group's chains are hinted.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) fn opening_in_body(native: bool, shape: &ChainShape) -> bool {
    native
        && !cfg!(any(feature = "blake2b-256", feature = "blake2b-320"))
        && shape.digest_words == super::kc_adapter::KC_NODE_WORDS
        && !super::whir_block::kc_legacy()
}

/// A block group's opening plan ([`kc_body::stacked::OpeningPlan`]), from its layout, chain shape
/// and domain, its round-0 trees (`roots` root cells: two words a tree) and its columns' point
/// keys: each run's arena layout ([`hint_group_chains_shaped`]'s) and root slice, and the keyed
/// stacked plan.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) fn opening_plan(
    b: &LfmBuilder,
    layout: &StackedLayout,
    shape: &ChainShape,
    domain: &Domain<GoldilocksField>,
    trees: &[std::ops::Range<usize>],
    roots: usize,
    keys: (&[super::whir_stacked::PointKey], &[usize]),
) -> kc_body::stacked::OpeningPlan<FE> {
    assert_eq!(
        shape.num_vars,
        layout.n_stack(),
        "every stacked polynomial has the stack's variables"
    );
    let dw = super::kc_adapter::KC_NODE_WORDS;
    assert_eq!(roots, dw * trees.len(), "a two-word root per round-0 tree");
    let runs = shape.chains(layout.num_polys());
    kc_body::stacked::OpeningPlan {
        runs: runs
            .iter()
            .map(|run| super::whir_chain::round_layout(&shape.run(run.len())))
            .collect(),
        run_roots: runs
            .iter()
            .map(|run| {
                let at = super::whir_block::run_trees(trees, run);
                dw * at.start..dw * at.end
            })
            .collect(),
        stacked: super::whir_stacked::stacked_plan_keyed(b, layout, shape, domain, keys.0, keys.1),
    }
}

/// ★ A block group's opening through the value-blind body
/// ([`kc_body::stacked::emit_group_opening`]): its chains hinted from `arena` at `at`
/// ([`hint_group_chains_shaped`]'s layout), each run against its round-0 trees' slice of the
/// group's root cells `roots`, then the commitment-group walk over `walk` with the group's
/// commit-time point and answers. Its columns are grouped by `keys` (each column's
/// [`super::whir_stacked::PointKey`] and point size, from the shapes), checked against the walk's
/// points. Only for an opening [`opening_in_body`] admitted.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) fn emit_group_opening(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    arena: super::instr::ArenaId,
    at: &mut u32,
    group: &GroupChainWires<'_>,
    trees: &[std::ops::Range<usize>],
    roots: &[Cell],
    keys: (&[super::whir_stacked::PointKey], &[usize]),
    walk: &TableWalk,
) -> Ext {
    let (layout, shape) = (group.layout, group.shape);
    let ood = group
        .ood
        .as_ref()
        .expect("a block group carries its answers");
    let points = walk.column_points();
    assert_eq!(
        points.len(),
        layout.placements().len(),
        "one claimed value per column of the layout"
    );
    super::whir_stacked::assert_point_keys(layout, keys.0, keys.1, &points);
    let plan = opening_plan(b, layout, shape, group.domain, trees, roots.len(), keys);
    let mut cur = super::kc_adapter::ArenaAt::new(arena, *at);
    let gamma = kc_body::stacked::emit_group_opening(
        b,
        transcript,
        &mut cur,
        &mut super::whir_chain::ChainHooks,
        plan,
        roots,
        (ood.point, ood.answers),
        &walk.widths,
        &walk.points,
        &walk.values,
    );
    *at = cur.at;
    gamma
}

/// [`hint_group_chains_shaped`] at any digest width (the pre-port walk; the port test's
/// oracle at two words).
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) fn hint_group_chains_any_width(
    b: &mut LfmBuilder,
    arena: super::instr::ArenaId,
    at: &mut u32,
    polys: usize,
    shape: &ChainShape,
) -> GroupChains {
    let runs = shape.chains(polys);
    let mut finals = Vec::with_capacity(runs.len());
    let mut storage = Vec::with_capacity(runs.len());
    for run in &runs {
        let shape = shape.run(run.len());
        finals.push(b.hint_word(arena, *at).as_ext());
        *at += 1;
        storage.push(super::whir_chain::RoundStorage::hint_any_width(
            b, arena, *at, &shape,
        ));
        *at += super::whir_chain::RoundStorage::words(&shape);
    }
    GroupChains {
        finals,
        storage,
        runs,
    }
}

/// Store only the group's hinted chains. Pass the roots already absorbed by the transcript to
/// [`Self::polys`], so the Merkle walks cannot read independent hints.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) struct GroupChains {
    pub(crate) finals: Vec<Ext>,
    pub(crate) storage: Vec<super::whir_chain::RoundStorage>,
    /// Each chain's polynomials, a range of the stack's ([`ChainShape::chains`]).
    pub(crate) runs: Vec<std::ops::Range<usize>>,
}

#[cfg(test)]
mod kept_columns_tests {
    /// Review R-ROUTE2-F4 MED-1 (a): the leg's kept slice, by literal indices. Widths `[5, 3]`,
    /// outside `[2, 1]` keep global columns `[2, 3, 4, 6, 7]`.
    #[test]
    fn f4_the_legs_kept_slice_keeps_the_literal_range() {
        let kept = super::kept_walk_columns(&[5, 3], &[2, 1]).expect("keeps");
        assert_eq!(kept, vec![(0, 2), (0, 3), (0, 4), (1, 6), (1, 7)]);
        assert_eq!(
            super::kept_walk_columns(&[5, 3], &[0, 0]).expect("keeps"),
            (0..8).map(|c| (usize::from(c >= 5), c)).collect::<Vec<_>>()
        );
        assert!(super::kept_walk_columns(&[5, 3], &[5, 0]).is_err());
        assert!(super::kept_walk_columns(&[5, 3], &[1]).is_err());
    }
}
