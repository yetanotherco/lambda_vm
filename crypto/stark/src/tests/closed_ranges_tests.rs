//! PoC (closed ranges, protocol level): two ranges of a toy machine, each
//! with its own lookups (the multi-table example's CPU, ADD, MUL), its own
//! memory accesses and its own edge page table; the block bus carries only
//! the pages handed from range 0 to range 1 and the final image.
//!
//! Honest proof accepted; the probes the brief names refused: an edge word
//! changed between the ranges, a page handed off twice, a page not handed
//! off, a range argued under the other range's challenge, a lookup moved from
//! one range to the other. Plus the mutant (final balance off) that accepts
//! the changed edge word, so the balance is the check that refuses it.

#![allow(clippy::needless_range_loop)]

use math::field::{
    element::FieldElement, extensions_goldilocks::Degree3GoldilocksExtensionField as Ext,
    goldilocks::GoldilocksField as Fp,
};
use multilinear::{
    Error as MlError,
    whir_chain::{ArgueFormat, ChainConfig, GroupFold},
};

use crate::closed_ranges::{
    self, BlockStatement, ClosedProof, Faults, Mutants, PartShape, RangeCommitted, RangeShape,
};
use crate::constraints::builder::EmptyConstraints;
use crate::examples::multi_table_lookup::{
    new_add_air_with_lookup, new_cpu_air_with_lookup, new_mul_air_with_lookup,
};
use crate::lookup::{
    AirWithBuses, AuxiliaryTraceBuildData, BusInteraction, BusValue, Multiplicity,
    NullBoundaryConstraintBuilder, Packing,
};
use crate::multilinear_air::Uniforms;
use crate::multilinear_table::{CommittedTable, CommittedTables};
use crate::proof::options::ProofOptions;
use crate::traits::AIR;

use super::phase_b_overlap_tests::config_for;

type FE = FieldElement<Fp>;
type Air = AirWithBuses<Fp, Ext, NullBoundaryConstraintBuilder, (), EmptyConstraints>;

/// The range bus's memory tokens `(address, word)`.
const MEM: u64 = 10;
/// The block bus: `(address, holder, word)`.
const BLOCK: u64 = 20;
/// The holder tag of the block's initial image.
const GENESIS: u64 = 1_000_000;

fn config() -> ChainConfig {
    config_for(ArgueFormat::PerTable, GroupFold::PerPoly)
}

/// `(address, old, new)`: consumes `(address, old)`, produces `(address, new)`.
fn access_air(options: &ProofOptions) -> Air {
    AirWithBuses::new(
        3,
        AuxiliaryTraceBuildData {
            interactions: vec![
                BusInteraction::receiver(MEM, Multiplicity::One, Packing::Direct.columns(&[0, 1])),
                BusInteraction::sender(MEM, Multiplicity::One, Packing::Direct.columns(&[0, 2])),
            ],
        },
        options,
        1,
        EmptyConstraints,
    )
}

/// The edge page table of the range whose previous holder is `prev` and whose
/// own tag is `own`: `(address, initial, final)`.
fn edge_air(options: &ProofOptions, prev: u64, own: u64) -> Air {
    let tagged = |tag: u64, word: usize| -> Vec<BusValue> {
        let mut v = Packing::Direct.columns(&[0]);
        v.push(BusValue::constant(tag));
        v.extend(Packing::Direct.columns(&[word]));
        v
    };
    AirWithBuses::new(
        3,
        AuxiliaryTraceBuildData {
            interactions: vec![
                BusInteraction::sender(MEM, Multiplicity::One, Packing::Direct.columns(&[0, 1])),
                BusInteraction::receiver(MEM, Multiplicity::One, Packing::Direct.columns(&[0, 2])),
                BusInteraction::receiver(BLOCK, Multiplicity::One, tagged(prev, 1)),
                BusInteraction::sender(BLOCK, Multiplicity::One, tagged(own, 2)),
            ],
        },
        options,
        1,
        EmptyConstraints,
    )
}

struct Airs {
    cpu: Air,
    add: Air,
    mul: Air,
    access: Air,
    edge: [Air; 2],
}

fn airs() -> Airs {
    let o = ProofOptions::default_test_options();
    Airs {
        cpu: new_cpu_air_with_lookup(&o),
        add: new_add_air_with_lookup(&o),
        mul: new_mul_air_with_lookup(&o),
        access: access_air(&o),
        edge: [edge_air(&o, GENESIS, 0), edge_air(&o, 0, 1)],
    }
}

fn table<'a>(air: &'a Air, columns: &[Vec<FE>]) -> CommittedTable<'a, Fp, Ext> {
    let num_vars = columns[0].len().trailing_zeros() as usize;
    assert!(columns[0].len().is_power_of_two());
    let owned = columns.to_vec();
    CommittedTable::new(
        air.constraint_program(),
        air.constraints_meta(),
        air.bus_interactions(),
        columns.len(),
        num_vars,
        Uniforms::default(),
        |col| owned[col as usize].clone(),
    )
    .expect("a table")
}

fn rows(rows: &[[u64; 3]]) -> Vec<Vec<FE>> {
    (0..3)
        .map(|c| rows.iter().map(|r| FE::from(r[c])).collect())
        .collect()
}

/// The data of one range, column-major.
#[derive(Clone)]
struct RangeData {
    cpu: Vec<Vec<FE>>,
    add: Vec<Vec<FE>>,
    mul: Vec<Vec<FE>>,
    access: Vec<[u64; 3]>,
    edge: Vec<[u64; 3]>,
}

/// CPU 8 rows (4 adds, 4 muls), ADD and MUL 4 rows each, operands offset by
/// the range so the two ranges' tuples differ.
fn lookups(r: u64) -> (Vec<Vec<FE>>, Vec<Vec<FE>>, Vec<Vec<FE>>) {
    let mut cpu = vec![Vec::new(); 5];
    let mut add = vec![Vec::new(); 4];
    let mut mul = vec![Vec::new(); 4];
    let push = |t: &mut Vec<Vec<FE>>, row: &[FE]| {
        for (c, v) in t.iter_mut().zip(row) {
            c.push(*v);
        }
    };
    for i in 0..4u64 {
        let (x, y) = (FE::from(i + 1 + 100 * r), FE::from(3 * i + 7));
        push(&mut cpu, &[FE::one(), FE::zero(), x, y, x + y]);
        push(&mut add, &[x, y, x + y, FE::one()]);
    }
    for i in 0..4u64 {
        let (x, y) = (FE::from(i + 2 + 100 * r), FE::from(5 * i + 3));
        push(&mut cpu, &[FE::zero(), FE::one(), x, y, x * y]);
        push(&mut mul, &[x, y, x * y, FE::one()]);
    }
    (cpu, add, mul)
}

const GENESIS_IMAGE: [(u64, u64); 4] = [(1, 10), (2, 20), (3, 30), (4, 40)];
const MID: [u64; 4] = [11, 21, 31, 40];
const FINAL: [u64; 4] = [12, 22, 33, 44];

fn honest() -> [RangeData; 2] {
    let mk = |r: u64, before: [u64; 4], after: [u64; 4]| {
        let (cpu, add, mul) = lookups(r);
        let pages: Vec<[u64; 3]> = (0..4)
            .map(|i| [GENESIS_IMAGE[i].0, before[i], after[i]])
            .collect();
        RangeData {
            cpu,
            add,
            mul,
            access: pages.clone(),
            edge: pages,
        }
    };
    let genesis = GENESIS_IMAGE.map(|(_, w)| w);
    [mk(0, genesis, MID), mk(1, MID, FINAL)]
}

fn statement() -> BlockStatement {
    BlockStatement {
        block_bus: BLOCK,
        genesis_tag: GENESIS,
        last_tag: 1,
        genesis: GENESIS_IMAGE.to_vec(),
        final_image: GENESIS_IMAGE
            .iter()
            .zip(FINAL)
            .map(|(&(a, _), w)| (a, w))
            .collect(),
        unbound: false,
    }
}

fn commit<'a>(airs: &'a Airs, data: &[RangeData; 2], cfg: &ChainConfig) -> Vec<RangeCommitted<'a>> {
    data.iter()
        .enumerate()
        .map(|(r, d)| RangeCommitted {
            header: format!("range {r}").into_bytes(),
            inner: CommittedTables::commit(
                vec![
                    table(&airs.cpu, &d.cpu),
                    table(&airs.add, &d.add),
                    table(&airs.mul, &d.mul),
                    table(&airs.access, &rows(&d.access)),
                ],
                cfg,
            )
            .expect("inner committed"),
            edge: CommittedTables::commit(vec![table(&airs.edge[r], &rows(&d.edge))], cfg)
                .expect("edge committed"),
        })
        .collect()
}

fn shape<'s>(c: &'s CommittedTables<'_, Fp, Ext>) -> PartShape<'s> {
    PartShape {
        statements: c.tables().iter().map(|t| t.statement()).collect(),
        layouts: c.groups().iter().map(|g| g.layout().clone()).collect(),
        domains: c.groups().iter().map(|g| g.domain().clone()).collect(),
        sizes: c.sizes().to_vec(),
    }
}

fn shapes<'s>(committed: &'s [RangeCommitted<'_>]) -> Vec<RangeShape<'s>> {
    committed
        .iter()
        .map(|c| RangeShape {
            header: c.header.clone(),
            inner: shape(&c.inner),
            edge: shape(&c.edge),
        })
        .collect()
}

fn run(data: [RangeData; 2], faults: Faults, mutants: Mutants) -> Result<ClosedProof, MlError> {
    let airs = airs();
    let cfg = config();
    let committed = commit(&airs, &data, &cfg);
    let proof = closed_ranges::prove(&committed, &cfg, &statement(), faults)?;
    closed_ranges::verify(&proof, &shapes(&committed), &statement(), &cfg, mutants)?;
    Ok(proof)
}

#[test]
fn closedr_honest_two_ranges_verify() {
    run(honest(), Faults::default(), Mutants::default()).expect("the honest proof verifies");
}

/// Range 1 starts page 1 from 99 instead of range 0's 11, and its own range
/// bus is consistent with that (it reads 99). Only the block bus sees it.
fn changed_edge_word() -> [RangeData; 2] {
    let mut d = honest();
    d[1].edge[0][1] = 99;
    d[1].access[0][1] = 99;
    d
}

#[test]
fn closedr_changed_edge_word_is_refused() {
    assert_eq!(
        run(changed_edge_word(), Faults::default(), Mutants::default()).unwrap_err(),
        MlError::BusImbalance
    );
}

#[test]
fn closedr_changed_edge_word_mutant_accepts_without_the_balance() {
    run(
        changed_edge_word(),
        Faults::default(),
        Mutants { skip_balance: true },
    )
    .expect("with the balance off the changed edge word passes: the balance is load-bearing");
}

/// Range 0 holds page 3 twice (and page 4 not at all), consistently on its own
/// range bus: page 3 is handed to range 1 twice.
#[test]
fn closedr_page_handed_off_twice_is_refused() {
    let mut d = honest();
    d[0].edge[3] = d[0].edge[2];
    d[0].access[3] = d[0].access[2];
    assert_eq!(
        run(d, Faults::default(), Mutants::default()).unwrap_err(),
        MlError::BusImbalance
    );
}

/// Range 1 never takes page 2 over (it holds page 1 twice instead, consistently
/// on its own range bus): range 0's hand-off of page 2 is never received.
#[test]
fn closedr_page_not_handed_off_is_refused() {
    let mut d = honest();
    d[1].edge[1] = d[1].edge[0];
    d[1].access[1] = d[1].access[0];
    assert_eq!(
        run(d, Faults::default(), Mutants::default()).unwrap_err(),
        MlError::BusImbalance
    );
}

/// Range 1's inner tables argued under range 0's challenge.
#[test]
fn closedr_range_under_the_other_ranges_challenge_is_refused() {
    let err = run(
        honest(),
        Faults {
            inner_under: Some((1, 0)),
        },
        Mutants::default(),
    )
    .unwrap_err();
    // The verifier recomputes the fingerprints under range 1's own challenge:
    // the GKR or constraint check refuses before any balance.
    eprintln!("closedr other-challenge refusal: {err:?}");
    assert_ne!(err, MlError::BusImbalance, "refused before the balance");
}

/// The ADD row of range 0's first add moves to range 1's ADD table: range 0's
/// CPU still sends it, range 1's ADD receives it.
#[test]
fn closedr_lookup_moved_across_ranges_is_refused() {
    let mut d = honest();
    let moved: Vec<FE> = d[0].add.iter().map(|c| c[0]).collect();
    for c in d[0].add.iter_mut() {
        c[0] = FE::zero();
    }
    for (c, v) in d[1].add.iter_mut().zip(&moved) {
        c.push(*v);
        c.extend([FE::zero(); 3]);
    }
    assert_eq!(
        run(d, Faults::default(), Mutants::default()).unwrap_err(),
        MlError::BusImbalance
    );
}

/// The same move, but checked under ONE challenge for both ranges (today's
/// rule: the bus balances over the block) — it balances, which is why the
/// per-range challenges are what refuse it above. (Sanity: this shows the
/// probe is a real cross-range lookup, not a malformed table.)
#[test]
fn closedr_lookup_moved_balances_under_one_challenge() {
    use crate::multilinear_table::{multi_prove, multi_verify};
    let airs = airs();
    let cfg = config();
    let mut d = honest();
    let moved: Vec<FE> = d[0].add.iter().map(|c| c[0]).collect();
    for c in d[0].add.iter_mut() {
        c[0] = FE::zero();
    }
    for (c, v) in d[1].add.iter_mut().zip(&moved) {
        c.push(*v);
        c.extend([FE::zero(); 3]);
    }
    let all: Vec<_> = d
        .iter()
        .flat_map(|d| {
            vec![
                table(&airs.cpu, &d.cpu),
                table(&airs.add, &d.add),
                table(&airs.mul, &d.mul),
            ]
        })
        .collect();
    let committed = CommittedTables::commit(all, &cfg).expect("committed");
    let mut t = multilinear::whir_hash::whir_sponge();
    let proof = multi_prove(&committed, &cfg, &mut t, None).expect("proves");
    let statements: Vec<_> = committed.tables().iter().map(|t| t.statement()).collect();
    let layouts: Vec<_> = committed
        .groups()
        .iter()
        .map(|g| g.layout().clone())
        .collect();
    let domains: Vec<_> = committed
        .groups()
        .iter()
        .map(|g| g.domain().clone())
        .collect();
    let mut t = multilinear::whir_hash::whir_sponge();
    multi_verify::<_, _, _>(
        &proof,
        &statements,
        &layouts,
        &domains,
        committed.sizes(),
        &FieldElement::<Ext>::zero(),
        &cfg,
        &mut t,
        None,
    )
    .expect("under one shared challenge the moved lookup balances");
}

/// The block statement is bound into the block transcript (R2): the honest
/// proof, verified against the same final image listed in another order (the
/// same residue, so the balance alone cannot tell), is refused because the
/// block challenge moved. The mutant that absorbs no statement on either side
/// accepts it, so the absorption is what binds the statement.
#[test]
fn closedr_block_statement_is_bound_before_the_block_challenge() {
    let airs = airs();
    let cfg = config();
    let data = honest();
    let committed = commit(&airs, &data, &cfg);
    let check = |unbound: bool| {
        let mut prover_side = statement();
        prover_side.unbound = unbound;
        let proof = closed_ranges::prove(&committed, &cfg, &prover_side, Faults::default())
            .expect("proves");
        let mut verifier_side = statement();
        verifier_side.unbound = unbound;
        verifier_side.final_image.reverse();
        closed_ranges::verify(
            &proof,
            &shapes(&committed),
            &verifier_side,
            &cfg,
            Mutants::default(),
        )
    };
    assert!(check(false).is_err(), "a different statement is refused");
    check(true).expect("mutant: with no statement absorbed the reordered image passes");
}
