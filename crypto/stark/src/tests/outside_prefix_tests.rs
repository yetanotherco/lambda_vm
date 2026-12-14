//! F4 (a closing level's instruction prefix committed once): the block path
//! with per-table `outside` counts, on the multi-table example's block. A
//! table's leading `outside` columns are in no group's stack; the argue still
//! reads every column and the observer hears every column's claim; each
//! group's opening settles only the columns its stack holds. (The closing
//! opening that settles the prefix is the level's, `prover::lfm::wlfm`.)

use math::field::{
    element::FieldElement, extensions_goldilocks::Degree3GoldilocksExtensionField as Ext,
    goldilocks::GoldilocksField as Fp,
};
use multilinear::{Error as MlError, whir::Domain, whir_chain::ArgueFormat, whir_commit::TreeDrop};

use super::phase_b_overlap_tests::{SIZES, airs, config, tables};
use crate::multilinear_air::Uniforms;
use crate::multilinear_block::{
    self, ArgueDeviation, BlockCommitted, BlockProved, Narrowing, outside_shape,
};
use crate::multilinear_table::{
    TableLayout, TableStatement, batched::VerifierChecks, global_layouts, settled_column_map,
    unsettled_claims,
};
use crate::traits::AIR;

/// Per table (CPU 5, ADD 4, MUL 4 columns, three copies; groups
/// `[1, 2, 1, 1, 1, 2, 1]`): group 0 none, group 1 a prefix on every table,
/// group 5 one on each of its two tables, the rest none or one.
const OUTSIDE: [usize; 9] = [0, 1, 2, 0, 0, 2, 2, 1, 0];

fn argue() -> ArgueFormat {
    ArgueFormat::BATCHED
}

/// The block proved with `outside` counts (empty: none), the table at
/// `fault` (if any) committing a changed copy of its last column.
fn prove(outside: &[usize], fault: Option<usize>) -> Result<BlockProved<Fp, Ext>, MlError> {
    let airs = airs();
    let config = config(argue());
    let tabs = tables(&airs)
        .into_iter()
        .enumerate()
        .map(|(t, table)| {
            let table = match outside.get(t) {
                Some(&count) => table.with_outside_prefix(count)?,
                None => table,
            };
            Ok(if fault == Some(t) {
                table.with_commit_differs_last()
            } else {
                table
            })
        })
        .collect::<Result<Vec<_>, MlError>>()?;
    let committed = BlockCommitted::commit::<multilinear::whir_hash::WhirSponge>(
        tabs,
        &SIZES,
        &config,
        TreeDrop::uniform(1),
        Narrowing::Wide,
        false,
    )?;
    let order: Vec<usize> = (0..SIZES.len()).collect();
    let mut transcript = multilinear::whir_hash::whir_sponge();
    multilinear_block::block_prove_in_order::<Fp, Ext, _>(
        committed,
        &config,
        &mut transcript,
        &[],
        &[],
        &|g| g,
        &ArgueDeviation::default(),
        &|_| {},
        &order,
        None,
    )
}

/// `(width, height in variables)` per table.
fn shapes() -> Vec<(usize, usize)> {
    let airs = airs();
    tables(&airs)
        .iter()
        .map(|t| (t.num_committed_columns(), t.num_vars()))
        .collect()
}

/// The verifier's reading of `proved` with `outside` counts, its group layouts
/// built over each table's `width - stacked_out[t]` columns. Returns what the
/// observer heard: per table, its count of claimed columns.
fn verify(
    proved: &BlockProved<Fp, Ext>,
    outside: &[usize],
    stacked_out: &[usize],
) -> Result<Vec<(usize, usize)>, MlError> {
    let airs = airs();
    let config = config(argue());
    let shapes = shapes();
    let layouts: Vec<TableLayout<'_, Fp, Ext>> = shapes
        .iter()
        .enumerate()
        .map(|(t, &(width, num_vars))| {
            let air = &airs[t % 3];
            TableLayout::new(
                air.constraint_program(),
                air.constraints_meta(),
                air.bus_interactions(),
                width,
                num_vars,
                Uniforms::default(),
            )
            .expect("a layout")
        })
        .collect();
    let statements: Vec<TableStatement<'_, Fp, Ext>> =
        layouts.iter().map(TableLayout::statement).collect();
    let stacked: Vec<(usize, usize)> = shapes
        .iter()
        .enumerate()
        .map(|(t, &(w, n))| (w - stacked_out.get(t).copied().unwrap_or(0), n))
        .collect();
    let stacks = global_layouts(&stacked, &SIZES, config.format.stack)?;
    let domains: Vec<Domain<Fp>> = stacks
        .iter()
        .map(|layout| Domain::new(layout.n_stack() + config.log_blowup).expect("a domain"))
        .collect();
    let mut heard = Vec::new();
    let mut transcript = multilinear::whir_hash::whir_sponge();
    multilinear_block::block_verify_observed::<Fp, Ext, _>(
        &proved.0,
        &proved.4,
        &proved.1,
        &proved.2,
        &[],
        &statements,
        &stacks,
        &domains,
        &SIZES,
        &FieldElement::<Ext>::zero(),
        &config,
        &mut transcript,
        VerifierChecks::ALL,
        None,
        None,
        outside,
        &mut |t, claim| heard.push((t, claim.column_values.len())),
    )?;
    Ok(heard)
}

/// T1: an honest proof with outside prefixes round-trips (a group with a
/// prefix on every table, one with none, one mixed), the observer hearing
/// every column's claim; and the block with none still round-trips through
/// the same entry point. Mutant M4 (the verifier hands the group's opening
/// the unfiltered claims) turns this red.
#[test]
fn f4_outside_prefixes_round_trip_and_the_observer_hears_every_column() {
    let proved = prove(&OUTSIDE, None).expect("the block proves with outside prefixes");
    let heard = verify(&proved, &OUTSIDE, &OUTSIDE).expect("the honest proof verifies");
    let widths: Vec<usize> = shapes().iter().map(|&(w, _)| w).collect();
    let mut by_table = heard.clone();
    by_table.sort_unstable();
    assert_eq!(
        by_table,
        widths.iter().copied().enumerate().collect::<Vec<_>>(),
        "the observer hears every table's full width"
    );
    let plain = prove(&[], None).expect("the block proves with none");
    verify(&plain, &[], &[]).expect("the block with none verifies");
}

/// M7: a group's stamp prices the store at FULL widths (the store holds every
/// column) and records the stack's own cells apart.
#[test]
fn f4_a_groups_stamp_prices_the_store_at_full_width() {
    let proved = prove(&OUTSIDE, None).expect("proves");
    // Group 1: ADD and MUL, four columns on two variables each, prefixes 1, 2.
    let g1 = &proved.3[1];
    assert_eq!(
        g1.cells,
        (4 << 2) + (4 << 2),
        "the store's cells, full widths"
    );
    assert_eq!(g1.stacked_cells, (3 << 2) + (2 << 2), "the stack's cells");
    // Group 0: no prefix out, the two agree.
    assert_eq!(proved.3[0].cells, proved.3[0].stacked_cells);
}

/// T2: the layout is the verifier's: a proof committed without outside counts
/// is refused under a verifier with them, and the reverse.
#[test]
fn f4_a_proof_read_under_the_other_layout_is_refused() {
    let plain = prove(&[], None).expect("proves");
    assert!(
        verify(&plain, &OUTSIDE, &OUTSIDE).is_err(),
        "a full-width proof must not verify under outside prefixes"
    );
    let outside = prove(&OUTSIDE, None).expect("proves");
    assert!(
        verify(&outside, &[], &[]).is_err(),
        "a prefix-out proof must not verify under full widths"
    );
}

/// T3a: a table keeps a column in its group: `count >= width` is refused.
#[test]
fn f4_a_prefix_as_wide_as_its_table_is_refused_at_commit() {
    let airs = airs();
    let table = tables(&airs).into_iter().next().expect("a table");
    let width = table.num_committed_columns();
    assert!(matches!(
        table.with_outside_prefix(width),
        Err(MlError::OutsidePrefix(_))
    ));
    let table = tables(&airs).into_iter().next().expect("a table");
    assert_eq!(
        table
            .with_outside_prefix(width - 1)
            .expect("one column kept")
            .stacked_columns(),
        1
    );
}

fn refusal(result: Result<impl std::fmt::Debug, MlError>) -> &'static str {
    match result {
        Err(MlError::OutsidePrefix(reason)) => reason,
        other => panic!("expected an outside-prefix refusal, got {other:?}"),
    }
}

/// T3b: each of the verifier's four outside checks refuses by name.
#[test]
fn f4_each_outside_check_refuses_by_name() {
    let proved = prove(&OUTSIDE, None).expect("proves");
    // 1. Not one count a statement.
    assert!(refusal(verify(&proved, &OUTSIDE[..8], &OUTSIDE)).contains("one a statement"));
    // 2. A count at its table's width.
    let mut whole = OUTSIDE;
    whole[0] = 5;
    assert!(refusal(verify(&proved, &whole, &OUTSIDE)).contains("whole width"));
    // 4. The verifier's layouts over the full widths while it leaves prefixes
    // out: its groups do not hold exactly the kept columns.
    assert!(refusal(verify(&proved, &OUTSIDE, &[])).contains("kept columns"));
    // 3. A table with both an outside count and a group-prepared stack (the
    // general entry point's rule; a closing level has no prepared stack).
    let airs = airs();
    let shapes = shapes();
    let layouts: Vec<TableLayout<'_, Fp, Ext>> = shapes
        .iter()
        .enumerate()
        .map(|(t, &(width, num_vars))| {
            let air = &airs[t % 3];
            TableLayout::new(
                air.constraint_program(),
                air.constraints_meta(),
                air.bus_interactions(),
                width,
                num_vars,
                Uniforms::default(),
            )
            .expect("a layout")
        })
        .collect();
    let statements: Vec<TableStatement<'_, Fp, Ext>> =
        layouts.iter().map(TableLayout::statement).collect();
    let mut settled = vec![0usize; 9];
    settled[1] = 1;
    let stacked: Vec<(usize, usize)> = shapes
        .iter()
        .zip(&OUTSIDE)
        .map(|(&(w, n), &c)| (w - c, n))
        .collect();
    let stacks = global_layouts(&stacked, &SIZES, config(argue()).format.stack).expect("stacks");
    assert!(
        refusal(outside_shape(
            &OUTSIDE,
            &statements,
            &settled,
            &stacks,
            &SIZES
        ))
        .contains("group-prepared stack")
    );
    // And the honest shape passes it.
    outside_shape(&OUTSIDE, &statements, &[0; 9], &stacks, &SIZES).expect("the honest shape");
}

/// T6b (review MED-1 (b)): a commit-differs fault. The group's stack holds a
/// changed copy of the LAST column of a table with a prefix (ADD, table 1,
/// prefix 1) while the argue reads the true one: the group's opening refuses.
/// Under mutant M5 (both sides keep `0..width - count`) that column is in no
/// stack, the fault changes nothing and the proof verifies: this turns red.
#[test]
fn f4_a_changed_last_main_column_of_a_prefixed_table_is_refused_by_its_group() {
    // The fault is live: without prefixes the same fault is refused too.
    match prove(&[], Some(1)) {
        Ok(proved) => assert!(
            verify(&proved, &[], &[]).is_err(),
            "a stack holding a changed column must not verify"
        ),
        Err(e) => panic!("the faulted prover should hand its proof out, got {e:?}"),
    }
    let proved = prove(&OUTSIDE, Some(1)).expect("the faulted prover hands its proof out");
    match verify(&proved, &OUTSIDE, &OUTSIDE) {
        Ok(_) => panic!("a changed last main column of a prefixed table must be refused"),
        Err(MlError::OutsidePrefix(reason)) => {
            panic!("refused by a shape check ({reason}), not by the group's opening")
        }
        Err(_) => {}
    }
}

/// Review MED-1 (a): the prover's store map, by literal indices. Widths
/// `[5, 3]`, outside `[2, 1]` keep `[2, 3, 4, 6, 7]`.
#[test]
fn f4_the_provers_column_map_keeps_the_literal_range() {
    assert_eq!(
        settled_column_map(&[5, 3], &[0, 5], &[2, 1]),
        vec![2, 3, 4, 6, 7]
    );
    assert_eq!(
        settled_column_map(&[5, 3], &[0, 5], &[0, 0]),
        (0..8).collect::<Vec<_>>()
    );
}

/// Review MED-1 (a): the verifier's claim filter, by literal indices.
#[test]
fn f4_the_verifiers_claim_filter_keeps_the_literal_range() {
    type EE = FieldElement<Ext>;
    let points: Vec<Vec<EE>> = (0..8u64).map(|k| vec![EE::from(100 + k)]).collect();
    let values: Vec<EE> = (0..8u64).map(EE::from).collect();
    let (kept_points, kept_values) =
        unsettled_claims(&[5, 3], &[0, 5], &[2, 1], &points, &values).expect("filters");
    let want: Vec<EE> = [2u64, 3, 4, 6, 7].iter().map(|&k| EE::from(k)).collect();
    assert_eq!(kept_values, want);
    let want_points: Vec<Vec<EE>> = [2u64, 3, 4, 6, 7]
        .iter()
        .map(|&k| vec![EE::from(100 + k)])
        .collect();
    assert_eq!(kept_points, want_points);
}
