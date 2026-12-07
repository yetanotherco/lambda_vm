//! One WHIR chain per run of a group's stacked polynomials
//! ([`GroupFold::Indexed`]) on the host, through the stacked opening the
//! block's groups use. Each gate is named where it is tested.

use math::field::{
    element::FieldElement, extensions_goldilocks::Degree3GoldilocksExtensionField as Ext,
    goldilocks::GoldilocksField as F,
};

use crate::{
    Error,
    stacked_eval::index_chains,
    whir_chain::{
        ChainConfig, FirstFold, GrindBits, GroupFold, GroupedShape, MAX_INDEX_POLYS,
        MAX_INDEX_VARS, RoundOpenings, WhirFolds, check_index_domain, eq_index, index_vars,
    },
    whir_round::RoundProof,
};
type EE = FieldElement<Ext>;

/// The named shape a refusal carries.
fn shape(result: Result<(), Error>) -> GroupedShape {
    match result {
        Err(Error::GroupedShape(s)) => s,
        other => panic!("expected a named shape refusal, got {other:?}"),
    }
}

// ───────────────────────────── the split ─────────────────────────────

/// Consecutive runs of at most four, the remainder last; a
/// 38-polynomial singleton (CPU stated at 2^27) is nine runs of 4 and one of
/// 2, and nothing past `MAX_INDEX_VARS` index variables is ever cut.
#[test]
fn index_chains_cut_consecutive_runs_of_at_most_four() {
    let widths = |n: usize| -> Vec<usize> {
        index_chains(n, GroupFold::Indexed)
            .iter()
            .map(|r| r.len())
            .collect()
    };
    assert_eq!(widths(38), [vec![4; 9], vec![2]].concat());
    assert_eq!(index_chains(5, GroupFold::Indexed), vec![0..4, 4..5]);
    assert_eq!(index_chains(9, GroupFold::Indexed), vec![0..4, 4..8, 8..9]);
    assert_eq!(index_chains(3, GroupFold::Indexed), vec![0..3]);
    assert_eq!(MAX_INDEX_POLYS, 4);
    for n in 0..=64 {
        let chains = index_chains(n, GroupFold::Indexed);
        let mut next = 0;
        for (c, run) in chains.iter().enumerate() {
            assert_eq!(run.start, next, "n={n}: consecutive");
            assert!((1..=MAX_INDEX_POLYS).contains(&run.len()), "n={n}");
            assert!(index_vars(run.len()) <= MAX_INDEX_VARS, "n={n}");
            if c + 1 < chains.len() {
                assert_eq!(run.len(), MAX_INDEX_POLYS, "n={n}: only the last is short");
            }
            next = run.end;
        }
        assert_eq!(next, n, "n={n}: every polynomial in one chain");
        assert_eq!(
            index_chains(n, GroupFold::PerPoly),
            (0..n).map(|i| i..i + 1).collect::<Vec<_>>(),
            "n={n}: per polynomial is today's"
        );
    }
}

/// The runtime refusal when the virtual chain's domain does
/// not exist, `n + m + log_blowup` past the two-adicity.
#[test]
fn an_index_past_the_two_adicity_is_refused() {
    assert!(check_index_domain(27, 2, 2, 32).is_ok());
    assert!(check_index_domain(28, 2, 2, 32).is_ok());
    for (n, m, lb) in [(29, 2, 2), (27, 2, 4), (27, 6, 2), (32, 1, 0)] {
        assert_eq!(
            shape(check_index_domain(n, m, lb, 32)),
            GroupedShape::IndexDomain {
                num_vars: n,
                index_vars: m,
                log_blowup: lb,
                two_adicity: 32
            }
        );
    }
}

// ─────────────────────── exact shapes, by name ───────────────────────

// ─────────────────── one convention for the index ────────────────────

/// `eq_index` is `eq(ρ, bits(p))` with `ρ_0` against the high bit, and sums to
/// one over the slots.
#[test]
fn eq_index_reads_rho_against_the_high_bit() {
    let rho = [EE::from(5), EE::from(9)];
    let one = EE::one();
    assert_eq!(eq_index(&rho, 0), (&one - &rho[0]) * (&one - &rho[1]));
    assert_eq!(eq_index(&rho, 1), (&one - &rho[0]) * &rho[1]);
    assert_eq!(eq_index(&rho, 2), &rho[0] * (&one - &rho[1]));
    assert_eq!(eq_index(&rho, 3), &rho[0] * &rho[1]);
    let total = (0..4).fold(EE::zero(), |acc, p| acc + eq_index(&rho, p));
    assert_eq!(total, one);
    assert_eq!(eq_index::<Ext>(&[], 0), one);
}

// ──────────────────────── the grouped schedule ───────────────────────

/// `(k0, m, tail = schedule(n)[1..])` at the production
/// config — the round count, the folds and so the trees and their caps are
/// the per-polynomial chain's, `n + m` messages in all, Q 114 — and never
/// `schedule(n + m)`.
#[test]
fn the_grouped_schedule_widens_round_zero_only() {
    let production = |group: GroupFold| {
        let mut c = ChainConfig::with_security_folds(
            2,
            4,
            WhirFolds::First(FirstFold::new(6).unwrap()),
            27,
            128,
            GrindBits::query_only(18),
        );
        c.format.group = group;
        c
    };
    let (per_poly, grouped) = (
        production(GroupFold::PerPoly),
        production(GroupFold::Indexed),
    );
    assert_eq!((per_poly.num_queries, grouped.num_queries), (114, 114));
    for n in 1..=27usize {
        let folds = grouped.schedule(n);
        assert_eq!(folds, per_poly.schedule(n), "n={n}: the folds");
        for m in 0..=MAX_INDEX_VARS {
            let messages = grouped.index_schedule(n, m);
            assert_eq!(messages.len(), per_poly.rounds(n), "n={n} m={m}: R");
            assert_eq!(messages.iter().sum::<usize>(), n + m, "n={n} m={m}");
            assert_eq!(messages[0], folds[0] + m, "n={n} m={m}");
            assert_eq!(messages[1..], folds[1..], "n={n} m={m}: the tail");
        }
        assert_eq!(
            grouped.tree_caps(n),
            per_poly.tree_caps(n),
            "n={n}: tree caps"
        );
    }
    assert_eq!(grouped.index_schedule(27, 2), vec![8, 4, 4, 4, 4, 4, 1]);
    assert_ne!(grouped.index_schedule(27, 2), grouped.schedule(29));
    assert_eq!(grouped.schedule(29), vec![6, 4, 4, 4, 4, 4, 3]);
}

// ───────────────────────── the format word ───────────────────────────

// ──────────────────────── default bytes ─────────────────────────────

/// The appended variant does not grow the archived enum,
/// so a proof without it keeps its rkyv layout.
#[test]
fn the_grouped_variant_does_not_grow_the_archived_enum() {
    #[derive(rkyv::Archive)]
    #[allow(dead_code)]
    enum Before {
        Base(RoundProof<F, Ext>),
        Extension(RoundProof<Ext, Ext>),
    }
    assert_eq!(
        size_of::<rkyv::Archived<RoundOpenings<F, Ext>>>(),
        size_of::<rkyv::Archived<Before>>()
    );
    assert_eq!(
        align_of::<rkyv::Archived<RoundOpenings<F, Ext>>>(),
        align_of::<rkyv::Archived<Before>>()
    );
}

// ──────────────────── vectors and negatives ──────────────

// ─────────────────── from the code review ───────────────────

// ─────────── each binding of a grouped round 0, on its own ───────────

// ──────────────── the base code's rate (LAMBDA_VM_ZF_WHIR_BLOWUP) ───────────────
