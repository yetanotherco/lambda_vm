//! Phase B's overlap ([`PhaseBOverlap`]) on a small block of the multi-table
//! example: each group's openings run beside the next group's argue and the
//! proof is the one phase B proves one group at a time, byte for byte, in any
//! order and under either argue format; the observer hears the same groups,
//! in the same order, with the same shares; a failure on either thread is the
//! prove's error, never a panic; a refusal turns the rest of phase B serial.
//!
//! The block and its verifier here are shared with
//! [`super::block_commit_ood_tests`].

use std::sync::Mutex;

use math::field::{
    element::FieldElement, extensions_goldilocks::Degree3GoldilocksExtensionField as Ext,
    goldilocks::GoldilocksField as Fp,
};
use multilinear::{
    Error as MlError,
    gpu::OwnerBudget,
    mle::Mle,
    stacked_eval::StackedCommitment,
    whir::Domain,
    whir_chain::{ArgueFormat, ChainConfig, ChainFormat, GrindBits, GroupFold},
    whir_commit::TreeDrop,
};

use crate::constraints::builder::EmptyConstraints;
use crate::examples::multi_table_lookup::{
    new_add_air_with_lookup, new_cpu_air_with_lookup, new_mul_air_with_lookup,
};
use crate::lookup::{AirWithBuses, NullBoundaryConstraintBuilder};
use crate::multilinear_air::Uniforms;
use crate::multilinear_block::{
    self, ArgueDeviation, BlockCommitted, BlockPrepared, BlockPreparedCheck, BlockProved,
    GroupOpened, GroupStamps, Narrowing, OverlapFaults, PhaseBOverlap, PhaseBReorder,
    PreparedCommitment,
};
use crate::multilinear_table::{
    CommittedTable, TableLayout, TableStatement, batched::VerifierChecks, global_layout,
    global_layouts,
};
use crate::proof::options::ProofOptions;
use crate::traits::AIR;

type FE = FieldElement<Fp>;
pub(super) type Air = AirWithBuses<Fp, Ext, NullBoundaryConstraintBuilder, (), EmptyConstraints>;

/// The example's three tables (CPU, ADD, MUL), this many times over: the bus
/// balances in each copy, so it balances over the block.
const COPIES: usize = 3;

/// Tables a group: CPU | ADD MUL | CPU | ADD | MUL | CPU ADD | MUL.
pub(super) const SIZES: [usize; 7] = [1, 2, 1, 1, 1, 2, 1];

/// The prepared stacks: a group and its tables' prefixes, `(table, columns)`.
const PREPARED: [(usize, &[(usize, usize)]); 2] = [(1, &[(1, 1), (2, 2)]), (5, &[(6, 2), (7, 1)])];

pub(super) fn config(argue: ArgueFormat) -> ChainConfig {
    config_for(argue, GroupFold::PerPoly)
}

/// The block's config under `argue`, each group's stacked polynomials opened
/// per `group`.
pub(super) fn config_for(argue: ArgueFormat, group: GroupFold) -> ChainConfig {
    ChainConfig {
        log_blowup: 2,
        log_folding: 2,
        num_queries: 3,
        grind: GrindBits::default(),
        format: ChainFormat {
            argue,
            group,
            ..ChainFormat::DEFAULT
        },
    }
    .with_test_round_form(24)
}

pub(super) fn airs() -> [Air; 3] {
    let options = ProofOptions::default_test_options();
    [
        new_cpu_air_with_lookup(&options),
        new_add_air_with_lookup(&options),
        new_mul_air_with_lookup(&options),
    ]
}

fn base(values: &[u64]) -> Vec<FE> {
    values.iter().map(|v| FE::from(*v)).collect()
}

/// CPU (8 rows), ADD and MUL (4 rows each), as the multi-table example has
/// them.
fn columns() -> [Vec<Vec<FE>>; 3] {
    [
        vec![
            base(&[1, 0, 1, 0, 1, 1, 0, 0]),
            base(&[0, 1, 0, 1, 0, 0, 1, 1]),
            base(&[1, 2, 3, 4, 5, 6, 7, 8]),
            base(&[10, 20, 30, 40, 50, 60, 70, 80]),
            base(&[11, 40, 33, 160, 55, 66, 490, 640]),
        ],
        vec![
            base(&[1, 3, 5, 6]),
            base(&[10, 30, 50, 60]),
            base(&[11, 33, 55, 66]),
            base(&[1, 1, 1, 1]),
        ],
        vec![
            base(&[2, 4, 7, 8]),
            base(&[20, 40, 70, 80]),
            base(&[40, 160, 490, 640]),
            base(&[1, 1, 1, 1]),
        ],
    ]
}

/// Table `t` of the block: which of the three.
fn kind(t: usize) -> usize {
    t % 3
}

/// Table `t`'s height in variables.
fn num_vars(t: usize) -> usize {
    columns()[kind(t)][0].len().trailing_zeros() as usize
}

pub(super) fn tables(airs: &[Air; 3]) -> Vec<CommittedTable<'_, Fp, Ext>> {
    let columns = columns();
    (0..3 * COPIES)
        .map(|t| {
            let (air, cols) = (&airs[kind(t)], &columns[kind(t)]);
            CommittedTable::new(
                air.constraint_program(),
                air.constraints_meta(),
                air.bus_interactions(),
                cols.len(),
                cols[0].len().trailing_zeros() as usize,
                Uniforms::default(),
                |col| cols[col as usize].clone(),
            )
            .expect("a table")
        })
        .collect()
}

/// Each prepared stack's columns: its tables' prefixes, in its order.
fn prepared_columns() -> Vec<Vec<Mle<Fp>>> {
    let columns = columns();
    PREPARED
        .iter()
        .map(|(_, tables)| {
            tables
                .iter()
                .flat_map(|&(t, n)| columns[kind(t)][..n].iter())
                .map(|values| Mle::new(values.clone()).expect("a column"))
                .collect()
        })
        .collect()
}

/// Each prepared stack committed over its columns.
fn prepared_commitments(
    columns: &[Vec<Mle<Fp>>],
    config: &ChainConfig,
) -> Vec<StackedCommitment<Fp>> {
    PREPARED
        .iter()
        .zip(columns)
        .map(|((_, tables), columns)| {
            let shapes: Vec<(usize, usize)> =
                tables.iter().map(|&(t, n)| (n, num_vars(t))).collect();
            let layout = global_layout(&shapes, config.format.stack).expect("a layout");
            StackedCommitment::<Fp>::commit(
                layout,
                &multilinear::stacking::borrow(columns),
                None,
                config,
            )
            .expect("a prepared commitment")
        })
        .collect()
}

/// One group's share as the observer was handed it, serialized.
pub(super) type Heard = (usize, Vec<u8>);

/// The block proved under `overlap`, its groups taken in `order`, with a
/// test's `faults`: the proof and every group's stamps, or the prove's error,
/// and what the observer heard.
fn prove(
    argue: ArgueFormat,
    overlap: PhaseBOverlap,
    order: &[usize],
    faults: OverlapFaults,
) -> (Result<BlockProved<Fp, Ext>, MlError>, Vec<Heard>) {
    prove_block(&config(argue), overlap, order, faults, &|_| {})
}

/// [`prove`] under `config`, phase A's block handed to `fault` before phase B
/// (a test's fault in it, or nothing).
pub(super) fn prove_block(
    config: &ChainConfig,
    overlap: PhaseBOverlap,
    order: &[usize],
    faults: OverlapFaults,
    fault: &dyn Fn(&mut BlockCommitted<'_, Fp, Ext>),
) -> (Result<BlockProved<Fp, Ext>, MlError>, Vec<Heard>) {
    prove_block_reordered(config, overlap, order, faults, fault, None)
}

/// [`prove_block`] with phase B's re-ranking hook ([`PhaseBReorder`]).
fn prove_block_reordered(
    config: &ChainConfig,
    overlap: PhaseBOverlap,
    order: &[usize],
    faults: OverlapFaults,
    fault: &dyn Fn(&mut BlockCommitted<'_, Fp, Ext>),
    reorder: Option<&PhaseBReorder<'_>>,
) -> (Result<BlockProved<Fp, Ext>, MlError>, Vec<Heard>) {
    prove_block_placed(config, overlap, order, faults, fault, reorder, false)
}

pub(super) fn prove_block_under(
    config: &ChainConfig,
    overlap: PhaseBOverlap,
    order: &[usize],
    faults: OverlapFaults,
    fault: &dyn Fn(&mut BlockCommitted<'_, Fp, Ext>),
) -> (Result<BlockProved<Fp, Ext>, MlError>, Vec<Heard>) {
    prove_block_placed(config, overlap, order, faults, fault, None, false)
}

/// [`prove_block_reordered`] with the prepared stacks held (as committed) or,
/// when `retired`, committed and let go ([`PreparedCommitment::Retired`]):
/// each revived at its group's opening, after the group's own codewords have
/// gone.
fn prove_block_placed(
    config: &ChainConfig,
    overlap: PhaseBOverlap,
    order: &[usize],
    faults: OverlapFaults,
    fault: &dyn Fn(&mut BlockCommitted<'_, Fp, Ext>),
    reorder: Option<&PhaseBReorder<'_>>,
    retired: bool,
) -> (Result<BlockProved<Fp, Ext>, MlError>, Vec<Heard>) {
    prove_block_with(
        config, overlap, order, faults, fault, reorder, retired, None,
    )
}

/// A phase A of a test's own over the block's tables, in place of
/// [`BlockCommitted::commit`] one group after another.
pub(super) type PhaseA<'c> = dyn for<'a> Fn(Vec<CommittedTable<'a, Fp, Ext>>, &ChainConfig) -> BlockCommitted<'a, Fp, Ext>
    + 'c;

/// [`prove_block_placed`] with `phase_a` committing the block when given.
#[allow(clippy::too_many_arguments)]
pub(super) fn prove_block_with(
    config: &ChainConfig,
    overlap: PhaseBOverlap,
    order: &[usize],
    faults: OverlapFaults,
    fault: &dyn Fn(&mut BlockCommitted<'_, Fp, Ext>),
    reorder: Option<&PhaseBReorder<'_>>,
    retired: bool,
    phase_a: Option<&PhaseA<'_>>,
) -> (Result<BlockProved<Fp, Ext>, MlError>, Vec<Heard>) {
    let airs = airs();
    let config = *config;
    let columns = prepared_columns();
    let mut commitments = prepared_commitments(&columns, &config);
    let retired_stacks: Vec<multilinear::stacked_eval::RetiredStack<Fp>> = if retired {
        commitments
            .drain(..)
            .map(|c| c.retire(TreeDrop::uniform(1), &config).expect("retires"))
            .collect()
    } else {
        Vec::new()
    };
    let borrowed: Vec<Vec<&Mle<Fp>>> = columns
        .iter()
        .map(|c| multilinear::stacking::borrow(c))
        .collect();
    let prepared: Vec<BlockPrepared<'_, Fp>> = PREPARED
        .iter()
        .enumerate()
        .zip(&borrowed)
        .map(|((k, (group, tables)), columns)| BlockPrepared {
            joint_prefix: false,
            group: *group,
            tables: tables.to_vec(),
            commitment: if retired {
                PreparedCommitment::Retired(&retired_stacks[k])
            } else {
                (&commitments[k]).into()
            },
            columns,
            packed: None,
            card: 0,
        })
        .collect();
    let committed = match phase_a {
        Some(phase_a) => phase_a(tables(&airs), &config),
        None => BlockCommitted::commit::<multilinear::whir_hash::WhirSponge>(
            tables(&airs),
            &SIZES,
            &config,
            TreeDrop::uniform(1),
            Narrowing::Wide,
            false,
        )
        .expect("phase A"),
    };
    let mut block = committed
        .with_phase_b_overlap(overlap)
        .with_overlap_faults(faults);
    fault(&mut block);
    let heard: Mutex<Vec<Heard>> = Mutex::new(Vec::new());
    let on_group = |opened: GroupOpened<'_, Fp, Ext>| {
        let share = bincode::serialize(&(
            opened.roots,
            opened.commit_ood,
            opened.argue,
            opened.tables,
            opened.opening,
            opened.prepared,
        ))
        .expect("serialize");
        heard
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((opened.group, share));
    };
    let mut transcript = multilinear::whir_hash::whir_sponge();
    let proved = multilinear_block::block_prove_in_order::<Fp, Ext, _>(
        block,
        &config,
        &mut transcript,
        &prepared,
        &[],
        &|g| g,
        &ArgueDeviation::default(),
        &on_group,
        order,
        reorder,
    );
    (
        proved,
        heard.into_inner().unwrap_or_else(|e| e.into_inner()),
    )
}

pub(super) fn bytes(proved: &BlockProved<Fp, Ext>) -> Vec<u8> {
    bincode::serialize(&(&proved.0, &proved.1, &proved.2, &proved.4)).expect("serialize")
}

/// The verifier's reading of `proved`, against the shapes and the split it
/// rebuilds itself and the prepared stacks' roots.
pub(super) fn verify(argue: ArgueFormat, proved: &BlockProved<Fp, Ext>) -> Result<(), MlError> {
    verify_block(&config(argue), proved, &proved.4, VerifierChecks::ALL)
}

/// [`verify`] under `config`, reading `commit_ood` as the proof's commit-time
/// answers, with the verifier's `checks`.
pub(super) fn verify_block(
    config: &ChainConfig,
    proved: &BlockProved<Fp, Ext>,
    commit_ood: &[FieldElement<Ext>],
    checks: VerifierChecks,
) -> Result<(), MlError> {
    verify_block_under(config, proved, commit_ood, checks)
}

pub(super) fn verify_block_under(
    config: &ChainConfig,
    proved: &BlockProved<Fp, Ext>,
    commit_ood: &[FieldElement<Ext>],
    checks: VerifierChecks,
) -> Result<(), MlError> {
    let airs = airs();
    let config = *config;
    let columns = columns();
    let prepared_at = |t: usize| {
        PREPARED
            .iter()
            .flat_map(|(_, tables)| tables.iter())
            .find(|&&(table, _)| table == t)
            .map(|&(_, n)| n)
    };
    let layouts: Vec<TableLayout<'_, Fp, Ext>> = (0..3 * COPIES)
        .map(|t| {
            let (air, cols) = (&airs[kind(t)], &columns[kind(t)]);
            TableLayout::new(
                air.constraint_program(),
                air.constraints_meta(),
                air.bus_interactions(),
                cols.len(),
                cols[0].len().trailing_zeros() as usize,
                Uniforms::default(),
            )
            .expect("a layout")
        })
        .collect();
    let statements: Vec<TableStatement<'_, Fp, Ext>> = layouts
        .iter()
        .enumerate()
        .map(|(t, layout)| match prepared_at(t) {
            Some(n) => layout.statement_with_prepared_prefix(n),
            None => layout.statement(),
        })
        .collect();
    let shapes: Vec<(usize, usize)> = (0..3 * COPIES)
        .map(|t| {
            let cols = &columns[kind(t)];
            (cols.len(), cols[0].len().trailing_zeros() as usize)
        })
        .collect();
    let stacks = global_layouts(&shapes, &SIZES, config.format.stack).expect("the stacks");
    let domains: Vec<Domain<Fp>> = stacks
        .iter()
        .map(|layout| Domain::new(layout.n_stack() + config.log_blowup).expect("a domain"))
        .collect();
    let prepared = prepared_columns();
    let commitments = prepared_commitments(&prepared, &config);
    let roots: Vec<Vec<multilinear::whir_commit::Commitment>> =
        commitments.iter().map(StackedCommitment::roots).collect();
    let prepared_checks: Vec<BlockPreparedCheck<'_, Fp>> = PREPARED
        .iter()
        .zip(&commitments)
        .zip(&roots)
        .map(
            |(((group, tables), commitment), roots)| BlockPreparedCheck {
                joint_prefix: false,
                group: *group,
                tables: tables.to_vec(),
                roots,
                layout: commitment.layout(),
                domain: commitment.domain(),
            },
        )
        .collect();
    let mut transcript = multilinear::whir_hash::whir_sponge();
    multilinear_block::block_verify_with::<Fp, Ext, _>(
        &proved.0,
        commit_ood,
        &proved.1,
        &proved.2,
        &prepared_checks,
        &statements,
        &stacks,
        &domains,
        &SIZES,
        &FieldElement::<Ext>::zero(),
        &config,
        &mut transcript,
        checks,
        None,
    )
}

pub(super) fn in_order() -> Vec<usize> {
    (0..SIZES.len()).collect()
}

pub(super) const ARGUES: [ArgueFormat; 2] = [ArgueFormat::PerTable, ArgueFormat::BATCHED];

/// The block's proof in group order under each of [`ARGUES`], SHA3-256 of its
/// serialized bytes with its commit-time answers, as phase B proves it one
/// group at a time: re-pinned when every block proof gained those answers
/// (before them, at 76a950dc2, phase B proved the bytes the overlap was first
/// pinned against), and again under the BLAKE3 trees when the keccak
/// configuration was deleted, and under the WHIR round form at a test target
/// when the round-form-less config was retired. One group at a time still proves these bytes.
pub(super) const BEFORE_THE_OVERLAP: [&str; 2] = [
    "d31f45dc42d745d65bf17b2566827491787ef1ad95a2d4e08ecaf446b7eb3d84",
    "978c3cb125701c319053cd6439423ef554c8e271a74dfa22d234e326adb21155",
];

pub(super) fn digest(proved: &BlockProved<Fp, Ext>) -> String {
    use sha3::{Digest, Sha3_256};
    Sha3_256::digest(bytes(proved))
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn stamps(proved: &BlockProved<Fp, Ext>) -> &[GroupStamps] {
    &proved.3
}

/// ★ The overlap moves no byte: under either argue format, with each group's
/// openings beside the next group's argue, the groups taken in order,
/// reversed, or odd ones first, and with the openings' read-backs through
/// pinned staging ([`PhaseBOverlap::Pinned`]), the proof is the one phase B
/// proves one group at a time in group order — the bytes it proved before the
/// overlap existed ([`BEFORE_THE_OVERLAP`]) — and it verifies. Every group but the last one
/// taken opened beside an argue; the last opened alone.
#[test]
fn the_overlap_proves_the_bytes_of_one_group_at_a_time() {
    let n = SIZES.len();
    let reversed: Vec<usize> = (0..n).rev().collect();
    let odd_first: Vec<usize> = (1..n).step_by(2).chain((0..n).step_by(2)).collect();
    for (argue, before) in ARGUES.into_iter().zip(BEFORE_THE_OVERLAP) {
        let (serial, _) = prove(
            argue,
            PhaseBOverlap::Off,
            &in_order(),
            OverlapFaults::default(),
        );
        let serial = serial.expect("one group at a time");
        assert_eq!(digest(&serial), before, "{argue:?}: one group at a time");
        verify(argue, &serial).expect("one group at a time verifies");
        for (what, order, overlap) in [
            ("in order", in_order(), PhaseBOverlap::On),
            ("reversed", reversed.clone(), PhaseBOverlap::On),
            ("odd first", odd_first.clone(), PhaseBOverlap::On),
            ("in order, pinned", in_order(), PhaseBOverlap::Pinned),
            ("reversed, pinned", reversed.clone(), PhaseBOverlap::Pinned),
        ] {
            let (proved, _) = prove(argue, overlap, &order, OverlapFaults::default());
            let proved = proved.unwrap_or_else(|e| panic!("{argue:?} {what}: {e:?}"));
            assert_eq!(
                bytes(&proved),
                bytes(&serial),
                "{argue:?} {what}: the proof"
            );
            verify(argue, &proved).unwrap_or_else(|e| panic!("{argue:?} {what}: {e:?}"));
            let s = stamps(&proved);
            let last = *order.last().expect("a group");
            for &g in &order {
                assert_eq!(s[g].overlapped, g != last, "{argue:?} {what}: group {g}");
                assert!(!s[g].serial_after_refusal, "{argue:?} {what}: group {g}");
            }
            // Each transition's window is stamped on the group it argued:
            // every group taken after the first (0 without a device).
            assert_eq!(
                s[order[0]].transition_reserved, 0,
                "{argue:?} {what}: the first argue ran alone"
            );
        }
    }
}

/// ★ A block whose groups argue on the two-layer GKR ladder proves and
/// verifies, one group at a time and with the overlap in any order (the same
/// bytes), and differs from the one-layer block; neither ladder's verifier
/// takes the other's block.
#[test]
fn a_block_on_the_two_layer_ladder_proves_the_same_bytes_in_any_order() {
    use multilinear::whir_chain::GkrLadder;
    let double = ArgueFormat::BATCHED.with_ladder(GkrLadder::Double);
    let reversed: Vec<usize> = (0..SIZES.len()).rev().collect();
    let (serial, _) = prove(
        double,
        PhaseBOverlap::Off,
        &in_order(),
        OverlapFaults::default(),
    );
    let serial = serial.expect("one group at a time");
    verify(double, &serial).expect("the two-layer block verifies");
    for (what, order, overlap) in [
        ("in order", in_order(), PhaseBOverlap::On),
        ("reversed", reversed, PhaseBOverlap::On),
    ] {
        let (proved, _) = prove(double, overlap, &order, OverlapFaults::default());
        let proved = proved.unwrap_or_else(|e| panic!("{what}: {e:?}"));
        assert!(bytes(&proved) == bytes(&serial), "{what}: the proof");
    }
    let (single, _) = prove(
        ArgueFormat::BATCHED,
        PhaseBOverlap::Off,
        &in_order(),
        OverlapFaults::default(),
    );
    let single = single.expect("one layer a step");
    assert!(
        bytes(&single) != bytes(&serial),
        "the ladders' bytes differ"
    );
    assert!(
        verify(ArgueFormat::BATCHED, &serial).is_err(),
        "a two-layer block under the one-layer verifier"
    );
    assert!(
        verify(double, &single).is_err(),
        "a one-layer block under the two-layer verifier"
    );
}

/// ★ Retired prepared stacks move no byte: committed and let go, each revived
/// at its group's opening after the group's own codewords have gone, the
/// block proves the held stacks' proof (the bytes of [`BEFORE_THE_OVERLAP`])
/// under either argue format, alone and beside the next group's argue, in
/// group order and reversed, and it verifies; every group with a prepared
/// stack stamps its revive, and each that opened alone let its columns go
/// before it.
#[test]
fn retired_prepared_stacks_prove_the_held_stacks_bytes() {
    let n = SIZES.len();
    let reversed: Vec<usize> = (0..n).rev().collect();
    for (argue, before) in ARGUES.into_iter().zip(BEFORE_THE_OVERLAP) {
        for (what, order, overlap) in [
            ("alone", in_order(), PhaseBOverlap::Off),
            ("beside, in order", in_order(), PhaseBOverlap::On),
            ("beside, reversed", reversed.clone(), PhaseBOverlap::On),
        ] {
            let (proved, _) = prove_block_placed(
                &config(argue),
                overlap,
                &order,
                OverlapFaults::default(),
                &|_| {},
                None,
                true,
            );
            let proved = proved.unwrap_or_else(|e| panic!("{argue:?} {what}: {e:?}"));
            assert_eq!(digest(&proved), before, "{argue:?} {what}: the held bytes");
            verify(argue, &proved).unwrap_or_else(|e| panic!("{argue:?} {what}: {e:?}"));
            let s = stamps(&proved);
            for (group, _) in PREPARED {
                assert!(
                    s[group].prepared_revive > 0.0,
                    "{argue:?} {what}: group {group} revived its stack"
                );
            }
            // A group that opened alone let its columns go before its
            // retired stack came back; one beside an argue, or with no
            // prepared stack, kept them to the end of its turn.
            for (g, stamp) in s.iter().enumerate() {
                let retired = PREPARED.iter().any(|(group, _)| *group == g);
                assert_eq!(
                    stamp.columns_gone_before_revive,
                    retired && !stamp.overlapped,
                    "{argue:?} {what}: group {g}'s columns before its revive"
                );
            }
        }
    }
}

/// With the next group's columns uploaded at its own turn rather than beside
/// the argue, phase B proves the same bytes: held or retired prepared stacks,
/// under either argue format, alone and beside the next argue, and it
/// verifies.
#[test]
fn uploads_at_each_groups_turn_prove_the_same_bytes() {
    for (argue, before) in ARGUES.into_iter().zip(BEFORE_THE_OVERLAP) {
        for retired in [false, true] {
            for overlap in [PhaseBOverlap::Off, PhaseBOverlap::On] {
                let (proved, _) = prove_block_placed(
                    &config(argue),
                    overlap,
                    &in_order(),
                    OverlapFaults::default(),
                    &|block| block.set_phase_b_upload_beside(false),
                    None,
                    retired,
                );
                let what = format!("{argue:?} retired {retired} {overlap:?}");
                let proved = proved.unwrap_or_else(|e| panic!("{what}: {e:?}"));
                assert_eq!(digest(&proved), before, "{what}: the bytes");
                verify(argue, &proved).unwrap_or_else(|e| panic!("{what}: {e:?}"));
            }
        }
    }
}

/// Off, phase B is one group at a time: no group opens beside an argue, none
/// is counted serial after a refusal, and the driver pays every opening.
#[test]
fn with_the_overlap_off_every_group_opens_alone() {
    let (proved, _) = prove(
        ArgueFormat::PerTable,
        PhaseBOverlap::Off,
        &in_order(),
        OverlapFaults::default(),
    );
    let proved = proved.expect("prove");
    for (g, s) in stamps(&proved).iter().enumerate() {
        assert!(!s.overlapped, "group {g}");
        assert!(!s.serial_after_refusal, "group {g}");
        assert_eq!(s.transition_reserved, 0, "group {g}");
        assert!(s.open_paid >= s.open, "group {g}: paid {s:?}");
    }
}

/// ★ A failure is the prove's error, never a panic: an opening that fails
/// beside an argue, an argue that fails beside an opening (the opening
/// thread joined first), both in one transition (the opening's, the earlier
/// group's), and a panic on the opening thread (refused, not resumed). The
/// failed opening is the same error with the overlap off.
#[test]
fn a_failure_beside_an_argue_is_the_proves_error() {
    let failed_opening = MlError::DeviceFailed {
        stage: "a test's failed opening",
    };
    let failed_argue = MlError::DeviceFailed {
        stage: "a test's failed argue",
    };
    let panicked = MlError::DeviceFailed {
        stage: "the previous group's openings",
    };
    for (what, overlap, faults, expected, heard_groups) in [
        (
            "an opening fails",
            PhaseBOverlap::On,
            OverlapFaults {
                open_fails: Some(1),
                ..OverlapFaults::default()
            },
            &failed_opening,
            vec![0],
        ),
        (
            "an opening fails, one at a time",
            PhaseBOverlap::Off,
            OverlapFaults {
                open_fails: Some(1),
                ..OverlapFaults::default()
            },
            &failed_opening,
            vec![0],
        ),
        (
            "an argue fails",
            PhaseBOverlap::On,
            OverlapFaults {
                argue_fails: Some(3),
                ..OverlapFaults::default()
            },
            &failed_argue,
            vec![0, 1, 2],
        ),
        (
            "both, in one transition",
            PhaseBOverlap::On,
            OverlapFaults {
                open_fails: Some(2),
                argue_fails: Some(3),
                ..OverlapFaults::default()
            },
            &failed_opening,
            vec![0, 1],
        ),
        (
            "the opening thread panics",
            PhaseBOverlap::On,
            OverlapFaults {
                open_panics: Some(4),
                ..OverlapFaults::default()
            },
            &panicked,
            vec![0, 1, 2, 3],
        ),
    ] {
        let (proved, heard) = prove(ArgueFormat::PerTable, overlap, &in_order(), faults);
        let err = proved.expect_err(what);
        assert_eq!(format!("{err:?}"), format!("{expected:?}"), "{what}");
        // The groups opened before the failure were heard, and no other.
        let heard: Vec<usize> = heard.iter().map(|(g, _)| *g).collect();
        assert_eq!(heard, heard_groups, "{what}");
    }
}

/// An opening thread slower than the argue beside it moves no byte: what the
/// driver waits for is paid, at least the stall less that argue and the
/// upload beside it.
#[test]
fn a_stalled_opening_thread_is_paid_and_moves_no_byte() {
    let stall = std::time::Duration::from_millis(150);
    let (serial, _) = prove(
        ArgueFormat::PerTable,
        PhaseBOverlap::Off,
        &in_order(),
        OverlapFaults::default(),
    );
    let (proved, _) = prove(
        ArgueFormat::PerTable,
        PhaseBOverlap::On,
        &in_order(),
        OverlapFaults {
            open_stall: Some(stall),
            ..OverlapFaults::default()
        },
    );
    let (serial, proved) = (serial.expect("prove"), proved.expect("prove"));
    assert_eq!(bytes(&proved), bytes(&serial));
    let s = stamps(&proved);
    let order = in_order();
    for w in order.windows(2) {
        let (h, g) = (w[0], w[1]);
        assert!(s[h].overlapped, "group {h}");
        // The opening thread starts as the argue does, so the stall ends
        // within the argue, the upload's wait after it (no card here: none)
        // and what the driver paid.
        let covered = s[h].open_paid + s[g].argue + 0.05;
        assert!(
            covered >= stall.as_secs_f64(),
            "group {h}: paid {:.3} s beside an argue of {:.3} s",
            s[h].open_paid,
            s[g].argue
        );
    }
}

/// ★ A refusal turns the rest of phase B serial: the transition that sees one
/// keeps its overlap, every later group but the last opens alone and is
/// counted, and the proof is the same.
#[test]
fn a_refusal_turns_the_rest_of_phase_b_serial() {
    let n = SIZES.len();
    let (serial, _) = prove(
        ArgueFormat::PerTable,
        PhaseBOverlap::Off,
        &in_order(),
        OverlapFaults::default(),
    );
    let (proved, _) = prove(
        ArgueFormat::PerTable,
        PhaseBOverlap::On,
        &in_order(),
        OverlapFaults {
            refusal_at: Some(2),
            ..OverlapFaults::default()
        },
    );
    let (serial, proved) = (serial.expect("prove"), proved.expect("prove"));
    assert_eq!(bytes(&proved), bytes(&serial));
    let s = stamps(&proved);
    // Groups 0 and 1 opened beside the argues at places 1 and 2; the refusal
    // at place 2 sends groups 2..n-1 to the driver, the last one as always.
    let overlapped: Vec<usize> = (0..n).filter(|&g| s[g].overlapped).collect();
    let serial_after: Vec<usize> = (0..n).filter(|&g| s[g].serial_after_refusal).collect();
    assert_eq!(overlapped, vec![0, 1]);
    assert_eq!(serial_after, (2..n - 1).collect::<Vec<_>>());
}

/// ★ A pair owner's phase B ([`BlockCommitted::set_owner_phase_b`]) runs the
/// one-card policy, not the planned overlap: on a block whose plan would open
/// group 1 alone, every transition is opened beside the next argue and none is
/// planned out; a refusal turns the rest serial; the proof is the same. Under
/// `Off` on a block planned beforehand, no transition overlaps: the setter
/// clears the plan (without that, the plan alone would open the transitions
/// beside the next argue, as the planned overlap's own tests show).
#[test]
fn an_owners_phase_b_takes_the_one_card_overlap_not_the_plan() {
    let n = SIZES.len();
    let owner_under = |overlap: PhaseBOverlap, faults: OverlapFaults| {
        prove_block(
            &config(ArgueFormat::PerTable),
            PhaseBOverlap::Off,
            &in_order(),
            faults,
            &|block| {
                block.set_phase_b_overlap_planned(true);
                block.set_owner_phase_b(overlap);
            },
        )
        .0
        .expect("prove")
    };
    // The host's policy on any build: no card behind the admission.
    let owner = |faults: OverlapFaults| {
        owner_under(
            PhaseBOverlap::Pinned,
            OverlapFaults {
                owner_budget: Some(OwnerBudget::NoCard),
                ..faults
            },
        )
    };
    let (serial, _) = prove(
        ArgueFormat::PerTable,
        PhaseBOverlap::Off,
        &in_order(),
        OverlapFaults::default(),
    );
    let serial = serial.expect("prove");
    let planned_out_at_1 = OverlapFaults {
        overlap_refused_at: Some(1),
        ..OverlapFaults::default()
    };
    let proved = owner(planned_out_at_1);
    assert_eq!(bytes(&proved), bytes(&serial));
    let s = stamps(&proved);
    assert_eq!(s.iter().filter(|g| g.overlapped).count(), n - 1);
    assert!(
        s.iter()
            .all(|g| !g.overlap_planned_out && !g.serial_after_refusal)
    );
    let proved = owner(OverlapFaults {
        refusal_at: Some(2),
        ..planned_out_at_1
    });
    assert_eq!(bytes(&proved), bytes(&serial));
    let s = stamps(&proved);
    let overlapped: Vec<usize> = (0..n).filter(|&g| s[g].overlapped).collect();
    let serial_after: Vec<usize> = (0..n).filter(|&g| s[g].serial_after_refusal).collect();
    assert_eq!(overlapped, vec![0, 1]);
    assert_eq!(serial_after, (2..n - 1).collect::<Vec<_>>());
    // Off, on a block planned beforehand: every group opens alone.
    let proved = owner_under(PhaseBOverlap::Off, OverlapFaults::default());
    assert_eq!(bytes(&proved), bytes(&serial));
    let s = stamps(&proved);
    assert!(
        s.iter().all(|g| !g.overlapped && !g.overlap_planned_out),
        "Off clears the plan: no transition overlaps"
    );
}

/// ★ A pair owner's admission test: with room at every admission every
/// transition overlaps; a transition short of room opens its group alone,
/// the later ones with room overlap again (no latch), and the proof is the
/// serial proof.
#[test]
fn an_owners_short_transition_opens_alone_and_the_rest_overlap() {
    let n = SIZES.len();
    let owner_on = |budget: OwnerBudget, faults: OverlapFaults| {
        prove_block(
            &config(ArgueFormat::PerTable),
            PhaseBOverlap::Off,
            &in_order(),
            OverlapFaults {
                owner_budget: Some(budget),
                ..faults
            },
            &|block| block.set_owner_phase_b(PhaseBOverlap::Pinned),
        )
        .0
        .expect("prove")
    };
    // The host's policy on any build: no card behind the admission.
    let owner = |faults: OverlapFaults| owner_on(OwnerBudget::NoCard, faults);
    let (serial, _) = prove(
        ArgueFormat::PerTable,
        PhaseBOverlap::Off,
        &in_order(),
        OverlapFaults::default(),
    );
    let serial = serial.expect("prove");
    let roomy = owner(OverlapFaults::default());
    assert_eq!(bytes(&roomy), bytes(&serial));
    let s = stamps(&roomy);
    assert_eq!(s.iter().filter(|g| g.overlapped).count(), n - 1);
    assert!(s.iter().all(|g| !g.owner_room_short));
    let short = owner(OverlapFaults {
        owner_room_short_at: Some(2),
        ..OverlapFaults::default()
    });
    assert_eq!(bytes(&short), bytes(&serial));
    let s = stamps(&short);
    let overlapped: Vec<usize> = (0..n).filter(|&g| s[g].overlapped).collect();
    let expected: Vec<usize> = (0..n - 1).filter(|&g| g != 2).collect();
    assert_eq!(
        overlapped, expected,
        "only the short transition opens alone"
    );
    assert!(s[2].owner_room_short && !s[2].overlapped);
    assert!(
        s.iter().all(|g| !g.serial_after_refusal),
        "a short transition does not latch"
    );
    // On a card with ample room the per-table argue is a layout the price
    // does not describe: every group opens alone (the held prepared ones for
    // their held stack), and the proof is the serial proof.
    let carded = owner_on(OwnerBudget::Known(1 << 50), OverlapFaults::default());
    assert_eq!(bytes(&carded), bytes(&serial));
    let s = stamps(&carded);
    assert_eq!(s.iter().filter(|g| g.overlapped).count(), 0);
    let why: Vec<u8> = s[..n - 1].iter().map(|g| g.owner_why).collect();
    assert_eq!(
        why,
        vec![
            multilinear_block::OWNER_LAYOUT,
            multilinear_block::OWNER_HELD,
            multilinear_block::OWNER_LAYOUT,
            multilinear_block::OWNER_LAYOUT,
            multilinear_block::OWNER_LAYOUT,
            multilinear_block::OWNER_HELD,
        ]
    );
}

/// ★ Route 2's two-layer ladder that draws `c₂` on every step (`DoubleC2`)
/// builds the double ladder's trees, so a pair owner's admission prices it:
/// on a card with ample room no batched group under `Double` or `DoubleC2`
/// opens alone for its layout, and each proves its serial proof. A one-layer
/// batched group is still a layout the price does not describe.
#[test]
fn an_owner_prices_both_two_layer_ladders() {
    use multilinear::whir_chain::GkrLadder;
    for ladder in [GkrLadder::Double, GkrLadder::DoubleC2, GkrLadder::Single] {
        let argue = ArgueFormat::BATCHED.with_ladder(ladder);
        assert_eq!(
            multilinear_block::owner_prices_ladder(ladder),
            ladder.layers() == 2,
            "{ladder:?}: the guard"
        );
        let (serial, _) = prove(
            argue,
            PhaseBOverlap::Off,
            &in_order(),
            OverlapFaults::default(),
        );
        let serial = serial.expect("one group at a time");
        let carded = prove_block(
            &config(argue),
            PhaseBOverlap::Off,
            &in_order(),
            OverlapFaults {
                owner_budget: Some(OwnerBudget::Known(1 << 50)),
                ..OverlapFaults::default()
            },
            &|block| block.set_owner_phase_b(PhaseBOverlap::Pinned),
        )
        .0
        .expect("prove");
        assert_eq!(bytes(&carded), bytes(&serial), "{ladder:?}: the proof");
        let unpriced = stamps(&carded)
            .iter()
            .filter(|g| g.owner_why == multilinear_block::OWNER_LAYOUT)
            .count();
        if ladder.layers() == 2 {
            assert_eq!(unpriced, 0, "{ladder:?}: every layout is priced");
        } else {
            assert!(unpriced > 0, "{ladder:?}: one layer is not priced");
        }
    }
}

/// The order phase B takes under `reorder`, from group order: each turn's
/// re-ranking applied as the prover applies it.
fn taken_under(reorder: &PhaseBReorder<'_>) -> Vec<usize> {
    let mut order = in_order();
    for p in 0..order.len() {
        if let Some(rest) = reorder(p, &order) {
            order[p + 1..].copy_from_slice(&rest);
        }
    }
    order
}

/// ★ Re-ranking the groups still to come while phase B runs moves no byte:
/// under either argue format and with the overlap off, on or pinned, a hook
/// that reverses what is left at one turn, at every turn, or swaps the last
/// two late proves the bytes of one group at a time in group order (the pinned
/// [`BEFORE_THE_OVERLAP`]) and verifies — and phase B did take the re-ranked
/// order (the observer hears it), so the hook is not a no-op.
#[test]
fn a_re_ranked_phase_b_proves_the_bytes_of_group_order() {
    let n = SIZES.len();
    let at_turn_one = |p: usize, order: &[usize]| -> Option<Vec<usize>> {
        (p == 1).then(|| order[p + 1..].iter().rev().copied().collect())
    };
    let every_turn =
        |p: usize, order: &[usize]| Some(order[p + 1..].iter().rev().copied().collect());
    let late_swap = |p: usize, order: &[usize]| -> Option<Vec<usize>> {
        (p + 3 == order.len()).then(|| {
            let mut rest = order[p + 1..].to_vec();
            rest.swap(0, 1);
            rest
        })
    };
    let hooks: [(&str, &PhaseBReorder<'_>); 3] = [
        ("reversed at turn one", &at_turn_one),
        ("reversed at every turn", &every_turn),
        ("the last two swapped late", &late_swap),
    ];
    for (argue, before) in ARGUES.into_iter().zip(BEFORE_THE_OVERLAP) {
        for (what, hook) in hooks {
            let taken = taken_under(hook);
            assert_ne!(taken, in_order(), "{what}: the hook moves a group");
            for overlap in [PhaseBOverlap::Off, PhaseBOverlap::On, PhaseBOverlap::Pinned] {
                let (proved, heard) = prove_block_reordered(
                    &config(argue),
                    overlap,
                    &in_order(),
                    OverlapFaults::default(),
                    &|_| {},
                    Some(hook),
                );
                let proved =
                    proved.unwrap_or_else(|e| panic!("{argue:?} {what} {overlap:?}: {e:?}"));
                assert_eq!(digest(&proved), before, "{argue:?} {what} {overlap:?}");
                verify(argue, &proved)
                    .unwrap_or_else(|e| panic!("{argue:?} {what} {overlap:?}: {e:?}"));
                let groups: Vec<usize> = heard.iter().map(|(g, _)| *g).collect();
                assert_eq!(
                    groups, taken,
                    "{argue:?} {what} {overlap:?}: the order taken"
                );
                assert_eq!(groups.len(), n);
            }
        }
    }
}

/// A re-ranking that is not a permutation of the groups still to come — one
/// named twice, one left out, one already taken, one extra, one that does not
/// exist — is the prove's error, never a panic, with the overlap off, on or
/// pinned.
#[test]
fn a_re_ranking_that_is_not_a_permutation_is_refused() {
    let n = SIZES.len();
    let twice = |p: usize, order: &[usize]| -> Option<Vec<usize>> {
        (p == 1).then(|| {
            let mut rest = order[p + 1..].to_vec();
            rest[1] = rest[0];
            rest
        })
    };
    let left_out = |p: usize, order: &[usize]| -> Option<Vec<usize>> {
        (p == 1).then(|| order[p + 2..].to_vec())
    };
    let taken = |p: usize, order: &[usize]| -> Option<Vec<usize>> {
        (p == 1).then(|| {
            let mut rest = order[p + 1..].to_vec();
            rest[0] = order[p];
            rest
        })
    };
    let extra = |p: usize, order: &[usize]| -> Option<Vec<usize>> {
        (p == 1).then(|| {
            let mut rest = order[p + 1..].to_vec();
            rest.push(order[0]);
            rest
        })
    };
    let foreign = |p: usize, order: &[usize]| -> Option<Vec<usize>> {
        (p == 1).then(|| {
            let mut rest = order[p + 1..].to_vec();
            rest[0] = n;
            rest
        })
    };
    let hooks: [(&str, &PhaseBReorder<'_>); 5] = [
        ("a group twice", &twice),
        ("a group left out", &left_out),
        ("a group already taken", &taken),
        ("a group extra", &extra),
        ("no such group", &foreign),
    ];
    for (what, hook) in hooks {
        for overlap in [PhaseBOverlap::Off, PhaseBOverlap::On, PhaseBOverlap::Pinned] {
            let (proved, _) = prove_block_reordered(
                &config(ArgueFormat::PerTable),
                overlap,
                &in_order(),
                OverlapFaults::default(),
                &|_| {},
                Some(hook),
            );
            assert!(proved.is_err(), "{what} {overlap:?}: proved");
        }
    }
}

/// ★ The planned overlap (retired prepared stacks, the overlap otherwise off)
/// moves no byte: under either argue format, the block whose prepared stacks
/// are retired, opened group by group beside the next group's argue where the
/// plan fits (always, without a card), proves the bytes phase B proves one
/// group at a time, and verifies; every group but the last opened beside, and
/// none was planned out. Off (the default), every group opens alone.
#[test]
fn the_planned_overlap_under_retired_stacks_proves_the_same_bytes() {
    let n = SIZES.len();
    for (argue, before) in ARGUES.into_iter().zip(BEFORE_THE_OVERLAP) {
        for planned in [false, true] {
            let (proved, _) = prove_block_placed(
                &config(argue),
                PhaseBOverlap::Off,
                &in_order(),
                OverlapFaults::default(),
                &|block| block.set_phase_b_overlap_planned(planned),
                None,
                true,
            );
            let proved = proved.unwrap_or_else(|e| panic!("{argue:?} {planned}: {e:?}"));
            assert_eq!(
                digest(&proved),
                before,
                "{argue:?} {planned}: the held bytes"
            );
            verify(argue, &proved).unwrap_or_else(|e| panic!("{argue:?} {planned}: {e:?}"));
            let s = stamps(&proved);
            assert!(
                s.iter().all(|g| !g.overlap_planned_out),
                "{argue:?}: none planned out"
            );
            let beside = s.iter().filter(|g| g.overlapped).count();
            assert_eq!(
                beside,
                if planned { n - 1 } else { 0 },
                "{argue:?} {planned}"
            );
        }
    }
}

/// The planned overlap's fallbacks prove the same bytes: a transition the plan
/// refuses opens alone (that group only); a transition in which the card
/// refused a promise turns the rest of phase B serial (its own opening stands);
/// an opening that fails beside an argue is the prove's error, never a panic.
#[test]
fn the_planned_overlaps_fallbacks_prove_the_same_bytes() {
    let argue = ARGUES[0];
    let before = BEFORE_THE_OVERLAP[0];
    let planned = |faults: OverlapFaults| {
        prove_block_placed(
            &config(argue),
            PhaseBOverlap::Off,
            &in_order(),
            faults,
            &|block| block.set_phase_b_overlap_planned(true),
            None,
            true,
        )
        .0
    };
    // The plan refuses group 1's (a retired prepared stack's) transition.
    let proved = planned(OverlapFaults {
        overlap_refused_at: Some(1),
        ..Default::default()
    })
    .expect("proves with a transition planned out");
    assert_eq!(
        digest(&proved),
        before,
        "a planned-out transition: the same bytes"
    );
    let s = stamps(&proved);
    assert!(
        s[1].overlap_planned_out && !s[1].overlapped,
        "group 1 opened alone"
    );
    assert!(
        s[0].overlapped && s[2].overlapped && s[4].overlapped,
        "only group 1 alone"
    );
    // The card refused a promise in the transition that argues group 3 (group
    // 2's openings beside it): group 2's opening stands, every later group
    // opens alone.
    let proved = planned(OverlapFaults {
        refusal_at: Some(3),
        ..Default::default()
    })
    .expect("proves after a refusal");
    assert_eq!(digest(&proved), before, "after a refusal: the same bytes");
    let s = stamps(&proved);
    assert!(
        s[0].overlapped && s[1].overlapped && s[2].overlapped,
        "before the refusal: beside"
    );
    assert!(
        s[3..].iter().all(|g| !g.overlapped),
        "after the refusal: alone"
    );
    // Group 1's openings fail on the opening thread beside group 2's argue.
    assert!(
        planned(OverlapFaults {
            open_fails: Some(1),
            ..Default::default()
        })
        .is_err(),
        "a failed opening beside an argue is the prove's error"
    );
}

/// The planned argue reads a group's commit as the batched commit holds it: a
/// streamed commit's ledger growth plus what it did not hold
/// ([`GroupStamps::commit_streamed_not_held`]) plans the batched commit's
/// argue, 5/4 of its growth. A group of seven polynomials, codewords of
/// 2 GiB and 4 GiB of room: 18 GiB batched; 6 GiB streamed, plus
/// the six codewords it did not hold.
#[test]
fn a_streamed_commit_plans_the_batched_commits_argue() {
    const GIB: u64 = 1 << 30;
    let batched = GroupStamps {
        polys: 7,
        commit_base: 3 * GIB,
        commit_reserved: 21 * GIB,
        ..Default::default()
    };
    let streamed = GroupStamps {
        commit_reserved: 9 * GIB,
        commit_streamed_not_held: 12 * GIB,
        ..batched.clone()
    };
    let argue = multilinear_block::overlap_argue_bytes(&batched);
    assert_eq!(argue, 18 * GIB * 5 / 4, "5/4 of the batched growth");
    assert_eq!(
        multilinear_block::overlap_argue_bytes(&streamed),
        argue,
        "streamed: the batched commit's argue"
    );
}

/// Phase A stamps every group's card price (at least its codewords) and how
/// many commits fell back to the host while it committed: without a card,
/// every commit is a host fallback, so every group counts one or more; with
/// one, the count is what the planner reads to stand the price in.
#[test]
fn phase_a_stamps_each_groups_card_price_and_its_host_fallbacks() {
    let (proved, _) = prove(
        ArgueFormat::PerTable,
        PhaseBOverlap::Off,
        &in_order(),
        OverlapFaults::default(),
    );
    let proved = proved.expect("prove");
    for (g, s) in stamps(&proved).iter().enumerate() {
        assert!(s.polys > 0, "group {g}");
        assert!(s.commit_priced > 0, "group {g}: {s:?}");
        if multilinear::gpu::reserve_budget() == 0 {
            assert!(
                s.commit_host_fallbacks > 0,
                "group {g}: a card-less commit falls back"
            );
        }
    }
}

/// A pair owner's admission predicate, as the driver calls it: the floor, the
/// price, the next group's columns by their upload's outcome, the budget's
/// cases, the tree price pinned to the device's, and the review's shapes.
mod owner_admission {
    use multilinear::gpu::OwnerBudget;
    use multilinear::whir_chain::GkrPack;

    use crate::multilinear_block::{
        OVERLAP_MARGIN_BYTES, OWNER_OVERLAP_ARGUE_BYTES, next_columns_bytes, owner_bin_bytes,
        owner_class_tree_bytes_of, owner_columns_up, owner_overlap_admits, owner_transition_need,
        tree_first_promise, upload_price,
    };
    use crate::multilinear_table::batched::ArgueShape;

    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    /// A budget well above every need here.
    const BUDGET: u64 = 64 * GIB;
    /// A resident four-polynomial 2^27 stack's opening (four lean factor
    /// pairs and one lean opening's largest write).
    const RESIDENT_A: u64 = 3 * GIB + 281_448_640;

    fn known(free: u64) -> (OwnerBudget, u64) {
        (OwnerBudget::Known(BUDGET), BUDGET - free)
    }

    fn admits_at(free: u64, need: u64) -> bool {
        let (budget, reserved) = known(free);
        owner_overlap_admits(budget, reserved, need)
    }

    /// Free one byte short of, equal to and one byte over the need.
    fn boundary(need: u64) {
        assert!(!admits_at(need - 1, need), "one byte short is admitted");
        assert!(admits_at(need, need), "exactly the need is refused");
        assert!(admits_at(need + 1, need), "one byte over is refused");
    }

    fn shape(interactions: usize, num_vars: usize) -> ArgueShape {
        ArgueShape {
            num_vars,
            input_vars: num_vars + interactions.next_power_of_two().trailing_zeros() as usize,
            degree: 2,
            shifted: false,
            interactions,
        }
    }

    #[test]
    fn floor_margin_and_columns_by_upload_outcome() {
        let cells = 3usize << 28;
        let small = owner_transition_need(OWNER_OVERLAP_ARGUE_BYTES, 0, GIB, 2 * GIB, GIB);
        assert_eq!(small, OWNER_OVERLAP_ARGUE_BYTES + OVERLAP_MARGIN_BYTES);
        assert_eq!(small, 13 * GIB);
        boundary(small);
        let charge =
            |pre: Option<Option<()>>| next_columns_bytes(cells, owner_columns_up(&pre), true);
        let pending = charge(None);
        assert_eq!(pending, (cells as u64) * 8);
        assert_eq!(charge(Some(None)), pending);
        let resident = charge(Some(Some(())));
        assert_eq!(resident, 0);
        let need = owner_transition_need(OWNER_OVERLAP_ARGUE_BYTES, pending, GIB, 2 * GIB, GIB);
        assert_eq!(
            need,
            pending + OWNER_OVERLAP_ARGUE_BYTES + OVERLAP_MARGIN_BYTES
        );
        boundary(need);
        assert_eq!(
            owner_transition_need(OWNER_OVERLAP_ARGUE_BYTES, resident, GIB, 2 * GIB, GIB),
            small
        );
    }

    #[test]
    fn held_over_budget_zero_unknown_and_no_card() {
        assert!(!owner_overlap_admits(OwnerBudget::Known(BUDGET), BUDGET, 1));
        assert!(!owner_overlap_admits(
            OwnerBudget::Known(BUDGET),
            BUDGET + GIB,
            1
        ));
        // A card that promises nothing, or whose budget is not known: never.
        assert!(!owner_overlap_admits(OwnerBudget::Known(0), 0, 0));
        assert!(!owner_overlap_admits(OwnerBudget::Unknown, 0, 0));
        assert!(!owner_overlap_admits(OwnerBudget::Unknown, 0, 13 * GIB));
        // No card (host build, host test): the host's openings overlap.
        assert!(owner_overlap_admits(OwnerBudget::NoCard, 0, 13 * GIB));
        assert!(owner_overlap_admits(OwnerBudget::NoCard, BUDGET, u64::MAX));
    }

    /// The host's tree price is the device's, under both layouts, across odd
    /// and even heights and power-of-two counts and their neighbours, padded
    /// (`truncated_peak_bytes`) and whole (`carried_bytes`). Arithmetic only.
    #[test]
    fn the_host_tree_price_is_the_devices() {
        for skip in [false, true] {
            math_cuda::gkr::with_skip_middle(skip, || {
                for num_vars in [0usize, 1, 2, 15, 16, 17, 18, 19] {
                    for m in [
                        1usize, 2, 3, 4, 5, 7, 8, 9, 63, 64, 65, 127, 128, 129, 424, 443, 777,
                        1023, 1024, 1025,
                    ] {
                        let full = m.next_power_of_two() << num_vars;
                        let real = m << num_vars;
                        assert_eq!(
                            tree_first_promise(real as u128, full as u128, skip),
                            math_cuda::gkr::truncated_peak_bytes(real, full),
                            "truncated, m {m}, n {num_vars}, skip {skip}"
                        );
                        assert_eq!(
                            tree_first_promise(full as u128, full as u128, skip),
                            math_cuda::gkr::carried_bytes(full),
                            "carried, n {num_vars}, skip {skip}"
                        );
                    }
                }
            });
        }
    }

    /// Small units share a bin and hold their promises together: two FP2_381
    /// tables at height 16 in one 2^26-cell bin are priced at both trees.
    #[test]
    fn a_packed_bin_is_priced_at_its_members_together() {
        let one = math_cuda::gkr::with_skip_middle(true, || {
            math_cuda::gkr::truncated_peak_bytes(424 << 16, 512 << 16)
        });
        let two = owner_bin_bytes(&[shape(424, 16), shape(424, 16)], 26, GkrPack::Off);
        assert_eq!(two, 2 * one);
        assert!(two > 4 * GIB, "{two}");
    }

    /// Three successive groups of four full FP2_381 tables (443 columns, 424
    /// interactions, 2^18 rows): A resident opening beside B's argue while D's
    /// columns go up.
    #[test]
    fn fp2_381_shape_is_priced_over_the_floor() {
        let tree = owner_bin_bytes(&[shape(424, 18); 4], 26, GkrPack::PRODUCTION);
        assert_eq!(tree, 48 * ((424u64 << 18) + (1 << 26) + (1u64 << 26) / 3));
        let store = upload_price(4 * (443 << 18), 0);
        assert_eq!(store, 4 * 443 * (1u64 << 18) * 8);
        let need = owner_transition_need(OWNER_OVERLAP_ARGUE_BYTES, 0, RESIDENT_A, tree, store);
        eprintln!(
            "FP2_381 fixture: tree {:.5} GiB, need {:.5} GiB",
            tree as f64 / GIB as f64,
            need as f64 / GIB as f64
        );
        assert!(need - OVERLAP_MARGIN_BYTES > OWNER_OVERLAP_ARGUE_BYTES);
        assert!(!admits_at(13 * GIB, need));
        assert!(!admits_at(need - 1, need));
        assert!(admits_at(need, need));
    }

    /// The review's bin counterexample: one table of 777 interactions at
    /// 2^18 rows cut in seven 128-slot chunks, one bin; its trees promise
    /// 16.76 GiB together. With a resident A and nothing else to upload it is
    /// refused at 17.37 GiB free.
    #[test]
    fn a_chunked_table_is_priced_at_its_whole_bin() {
        let tree = owner_bin_bytes(&[shape(777, 18)], 26, GkrPack::PRODUCTION);
        eprintln!("777 fixture: bin {:.5} GiB", tree as f64 / GIB as f64);
        assert!(tree >= 16 * GIB + 779 * MIB, "{tree}");
        let need = owner_transition_need(OWNER_OVERLAP_ARGUE_BYTES, 0, RESIDENT_A, tree, 0);
        let free = 17 * GIB + 376 * MIB; // 17.367 GiB
        assert!(!admits_at(free, need));
        boundary(need);
    }

    /// The review's upload counterexample: the following group is 21 full
    /// packed EQ tables at 2^21 rows (12 columns: four words, four halfwords,
    /// four bytes), 4,032 MiB expanded and 1,176 MiB staged.
    #[test]
    fn a_following_upload_is_priced_with_its_staging() {
        let staging = 21u64 * (1 << 21) * (4 * 4 + 4 * 2 + 4);
        assert_eq!(staging, 1176 * MIB);
        let following = upload_price((21 * 12) << 21, staging);
        assert_eq!(following, (4032 + 1176) * MIB);
        let tree = owner_bin_bytes(&[shape(424, 18); 4], 26, GkrPack::PRODUCTION);
        let need = owner_transition_need(OWNER_OVERLAP_ARGUE_BYTES, 0, RESIDENT_A, tree, following);
        // A, B's tree, D and its staging: 17.31681 GiB at once, plus margin.
        assert!(need > 17 * GIB + 324 * MIB + OVERLAP_MARGIN_BYTES, "{need}");
        assert!(!admits_at(17 * GIB + 325 * MIB, need));
        // The staging counted is what the upload stages: packed bytes.
        let packed = multilinear::narrow::NarrowColumns::pack(&[
            &[1u64, 2, 3, 4][..],
            &[70_000u64, 1, 2, 3][..],
        ])
        .expect("packs");
        let views = [multilinear::gpu::TableColumns::<
            math::field::goldilocks::GoldilocksField,
        >::Narrow(&packed)];
        let bytes = packed.data().len() as u64;
        assert_eq!(multilinear::gpu::upload_staging(&views), bytes);
    }

    /// Trees by class: two tables at 2^16 rows with 512 local and 512 global
    /// interactions each share one bin in either class (5 GiB - 32 B at once),
    /// and one table at 2^18 rows with 896 global and one local interaction is
    /// cut in seven dense 128-slot trees in the global class (17.5 GiB).
    #[test]
    fn trees_are_priced_by_class() {
        let pack = GkrPack::PRODUCTION;
        let shared = owner_class_tree_bytes_of(&[(16, 512, 512), (16, 512, 512)], 26, pack);
        assert!(shared >= 5 * GIB - 32, "{shared}");
        let split = owner_class_tree_bytes_of(&[(18, 1, 896)], 26, pack);
        assert!(split >= 17 * GIB + 511 * MIB, "{split}");
        // Without local interactions, one class of all of them.
        let whole = owner_class_tree_bytes_of(&[(18, 0, 777)], 26, pack);
        assert_eq!(whole, owner_bin_bytes(&[shape(777, 18)], 26, pack));
        // KECCAK_RND's 1,008 local and 3 global interactions at 2^16 rows.
        let keccak = owner_class_tree_bytes_of(&[(16, 1008, 3)], 26, pack);
        eprintln!(
            "class fixtures: shared {:.5} GiB, split {:.5} GiB, keccak_rnd {:.5} GiB",
            shared as f64 / GIB as f64,
            split as f64 / GIB as f64,
            keccak as f64 / GIB as f64
        );
    }
}

/// ★ A pair owner's admission through the driver, its forced veto unset, on
/// a set ledger (the same decisions on any build): the price dominates a test
/// floor of 0, and each edge's stamped need is the next group's columns, the
/// pending group's openings, the next group's trees and the dearest upload
/// still to come, plus the margin; one byte short of the need opens the group
/// alone, the need exactly overlaps; a held prepared stack opens alone; a
/// refusal since phase B began opens every later group alone, unlatched.
#[test]
fn an_owners_admission_refuses_one_byte_short_through_the_driver() {
    use multilinear_block::{OWNER_ENTRY, OWNER_HELD, OWNER_ROOM};
    let n = SIZES.len();
    let config =
        config(ArgueFormat::BATCHED.with_ladder(multilinear::whir_chain::GkrLadder::Double));
    let owner = |faults: OverlapFaults| {
        prove_block(
            &config,
            PhaseBOverlap::Off,
            &in_order(),
            OverlapFaults {
                owner_budget: Some(OwnerBudget::Known(1 << 50)),
                owner_floor: Some(0),
                ..faults
            },
            &|block| block.set_owner_phase_b(PhaseBOverlap::Pinned),
        )
        .0
        .expect("prove")
    };
    let overlapped = |proved: &BlockProved<Fp, Ext>| -> Vec<usize> {
        let s = stamps(proved);
        (0..n).filter(|&g| s[g].overlapped).collect()
    };
    let roomy = owner(OverlapFaults::default());
    let s = stamps(&roomy);
    // Groups 1 and 5 hold prepared stacks.
    assert_eq!(overlapped(&roomy), vec![0, 2, 3, 4]);
    assert_eq!((s[1].owner_why, s[5].owner_why), (OWNER_HELD, OWNER_HELD));
    assert!(s[1].owner_held_alone && s[5].owner_held_alone);
    // The terms: B's columns (charged unless resident), the dearest upload
    // of the groups after B (a store: the tables stage nothing), B's trees.
    for g in 0..n - 1 {
        let t = s[g].owner_terms;
        assert_eq!(
            s[g].overlap_plan_need,
            t.iter().sum::<u64>() + multilinear_block::OVERLAP_MARGIN_BYTES,
            "edge {g}: need is its terms"
        );
        let columns = (s[g + 1].cells as u64) * 8;
        assert!(t[0] == 0 || t[0] == columns, "edge {g}: B's columns {t:?}");
        assert!(t[1] > 0, "edge {g}: A's openings {t:?}");
        assert_eq!(t[2], s[g].owner_tree);
        let dearest = (g + 2..n)
            .map(|h| (s[h].cells as u64) * 8)
            .max()
            .unwrap_or(0);
        assert_eq!(t[3], dearest, "edge {g}: the following upload {t:?}");
    }
    // Two CPU groups (0, 2) open the same way.
    assert_eq!(s[0].owner_terms[1], s[2].owner_terms[1]);
    // Edge g prices group g + 1's trees (CPU | ADD MUL | CPU | ADD | MUL | CPU
    // ADD | MUL); small trees add within a bin.
    let tree: Vec<u64> = s.iter().map(|g| g.owner_tree).collect();
    assert!(tree[..n - 1].iter().all(|&t| t > 0), "{tree:?}");
    assert_ne!(tree[1], tree[2], "two unequal successive shapes");
    assert_eq!(
        tree[0],
        tree[2] + tree[3],
        "edge 0 prices ADD MUL: {tree:?}"
    );
    assert_eq!(
        tree[4],
        tree[1] + tree[2],
        "edge 4 prices CPU ADD: {tree:?}"
    );
    assert_eq!(tree[3], tree[5], "edges 3 and 5 price MUL: {tree:?}");
    let need = s[2].overlap_plan_need;
    let at = |free| OverlapFaults {
        owner_free_at: Some((2, free)),
        ..OverlapFaults::default()
    };
    let short = owner(at(need - 1));
    assert_eq!(
        overlapped(&short),
        vec![0, 3, 4],
        "one byte short opens alone"
    );
    assert_eq!(stamps(&short)[2].owner_why, OWNER_ROOM);
    assert_eq!(bytes(&short), bytes(&roomy));
    let exact = owner(at(need));
    assert_eq!(
        overlapped(&exact),
        vec![0, 2, 3, 4],
        "the need exactly overlaps"
    );
    assert_eq!(bytes(&exact), bytes(&roomy));
    let entry = owner(OverlapFaults {
        owner_entry_refusal_at: Some(3),
        ..OverlapFaults::default()
    });
    let s = stamps(&entry);
    assert_eq!(overlapped(&entry), vec![0, 2]);
    assert_eq!((s[3].owner_why, s[4].owner_why), (OWNER_ENTRY, OWNER_ENTRY));
    assert!(s.iter().all(|g| !g.serial_after_refusal));
    assert_eq!(bytes(&entry), bytes(&roomy));
}

/// The overlap's latch counts a drain only when no bin's plan made it: nine
/// drains a planned hand-back made add nothing, while a tree's retry drain
/// (one of `build_trims`, not of the planned ones) and any other drain still
/// count. Driven through the readings the latch reads.
#[test]
fn latch_counts_only_planned_hand_back_drains_out() {
    use crate::multilinear_block::RefusalReadings;
    let before = RefusalReadings {
        drains: 3,
        ..RefusalReadings::default()
    };
    // Nine planned drains in the transition: no rise.
    let planned = RefusalReadings {
        drains: 12,
        planned_drains: 9,
        ..before
    };
    assert_eq!(planned.count(), before.count());
    // A retry's drain (the card refused or held up the planned build): rises.
    let retry = RefusalReadings {
        drains: 13,
        planned_drains: 9,
        ..before
    };
    assert!(retry.count() > before.count());
    // A refused promise still rises with any drains.
    let refused = RefusalReadings {
        gkr_tree: 1,
        ..planned
    };
    assert!(refused.count() > before.count());
}
