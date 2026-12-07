//! One round-0 tree a grouped run ([`Round0Trees::One`]) under standard
//! 7-round BLAKE3 (`whir_hash`) on the host, through the stacked opening
//! the block's groups use: round trips, and the refusals — a wrong value in
//! any block of a leaf, two blocks swapped, a leaf of another width or query
//! count, a leaf hashed under another block count or with no prefix, a joint
//! proof under a per-tree verifier and the reverse — plus a retired tree
//! revived, the verifier's host commit, and what one path a query saves.

use math::field::{
    element::FieldElement, extensions_goldilocks::Degree3GoldilocksExtensionField as Ext,
    goldilocks::GoldilocksField as F,
};

use crate::{
    Error,
    mle::Mle,
    stacked_eval::StackedCommitment,
    stacking::{StackedLayout, borrow},
    whir_chain::{
        ChainConfig, ChainFormat, FirstFold, GrindBits, GroupFold, Round0Trees, WhirFolds,
        check_round0_trees,
    },
    whir_commit::LeafOrder,
};

type FE = FieldElement<F>;
type EE = FieldElement<Ext>;

/// Every stack here: 2^8 polynomials, round 0 folding 6 (blocks of 64 base
/// values, a 1,536-byte leaf over a run of three), uniform 4 after.
const N: usize = 8;

fn config(round0: Round0Trees, leaves: LeafOrder) -> ChainConfig {
    ChainConfig {
        log_blowup: 2,
        log_folding: 4,
        num_queries: 3,
        grind: GrindBits::default(),
        format: ChainFormat {
            folds: WhirFolds::First(FirstFold::new(6).unwrap()),
            group: GroupFold::Indexed,
            leaves,
            round0,
            ..ChainFormat::DEFAULT
        },
    }
}

fn one() -> ChainConfig {
    config(Round0Trees::One, LeafOrder::Coset)
}

fn each() -> ChainConfig {
    config(Round0Trees::Each, LeafOrder::Coset)
}

fn column(seed: u64) -> Mle<F> {
    Mle::new(
        (0..(1u64 << N))
            .map(|i| FE::from(i.wrapping_add(seed).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 11))
            .collect(),
    )
    .unwrap()
}

fn columns_and_claims(polys: usize, seed: u64) -> (Vec<Mle<F>>, Vec<Vec<EE>>, Vec<EE>) {
    let columns: Vec<Mle<F>> = (0..polys).map(|i| column(seed + 31 * i as u64)).collect();
    let points: Vec<Vec<EE>> = (0..polys)
        .map(|i| {
            (0..N)
                .map(|j| EE::from(7 + seed + 11 * i as u64 + 3 * j as u64))
                .collect()
        })
        .collect();
    let values = columns
        .iter()
        .zip(&points)
        .map(|(c, p)| c.evaluate_in(p).unwrap())
        .collect();
    (columns, points, values)
}

/// One tree a run is admitted for grouped chains, and refused under the
/// per-polynomial split.
#[test]
fn one_tree_a_run_is_admitted_under_blake3() {
    assert!(check_round0_trees(&one().format).is_ok());
    assert!(check_round0_trees(&each().format).is_ok());
    let mut per_poly = one();
    per_poly.format.group = GroupFold::PerPoly;
    assert!(matches!(
        check_round0_trees(&per_poly.format),
        Err(Error::JointTreeUnsupported { .. })
    ));
}

/// A verifier's host commit (`commit_on_host`) has the commit's roots under
/// either round-0 format and either leaf order.
#[test]
fn the_host_commit_has_the_commits_roots_under_blake3() {
    for round0 in [Round0Trees::Each, Round0Trees::One] {
        for leaves in [LeafOrder::Coset, LeafOrder::Natural] {
            let cfg = config(round0, leaves);
            for polys in [1usize, 3, 5] {
                let (columns, _, _) = columns_and_claims(polys, 41);
                let layout = StackedLayout::build(&vec![N; polys], N).unwrap();
                let committed =
                    StackedCommitment::<F>::commit(layout.clone(), &borrow(&columns), None, &cfg)
                        .unwrap();
                let on_host =
                    StackedCommitment::<F>::commit_on_host(layout, &borrow(&columns), &cfg)
                        .unwrap();
                assert_eq!(
                    on_host.roots(),
                    committed.roots(),
                    "{round0:?} {leaves:?} P={polys}"
                );
            }
        }
    }
}
