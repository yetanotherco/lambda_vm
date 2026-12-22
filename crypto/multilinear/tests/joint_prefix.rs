#![cfg(all(feature = "blake2b-320", feature = "ext4"))]

use crypto::fiat_shamir::is_transcript::IsTranscript;
use math::field::{
    element::FieldElement, extensions_goldilocks::Degree4GoldilocksExtensionField,
    goldilocks::GoldilocksField,
};
use multilinear::{
    Error,
    mle::Mle,
    stacked_eval::{
        CommitOod, JointClaims, StackedCommitment, StackedProof, ood_claims, prove_joint_prefix,
        verify_joint_prefix,
    },
    stacking::StackedLayout,
    whir_chain::{ChainConfig, GrindBits, GroupFold, LeafOrder, Round0Trees, RoundOpenings},
    whir_commit::Commitment,
    whir_hash::whir_sponge,
};

#[test]
fn joint_prefix_preserves_claims_and_authenticates_both_native_roots() {
    type F = GoldilocksField;
    type E = Degree4GoldilocksExtensionField;

    let mut config = ChainConfig::with_security(3, 3, 7, 8, GrindBits::default());
    config.format.group = GroupFold::Indexed;
    config.format.round0 = Round0Trees::One;
    config.format.leaves = LeafOrder::Coset;
    let column = |vars, seed: u64| {
        Mle::<F>::new(
            (0..1u64 << vars)
                .map(|i| (i * i + i * seed + seed).into())
                .collect(),
        )
        .unwrap()
    };
    let main_layout = StackedLayout::build(&[5, 7, 7], 7).unwrap();
    let fixed_layout = StackedLayout::build(&[5], 5).unwrap();
    let main_columns = [&column(5, 21), &column(7, 41), &column(7, 53)];
    let fixed_columns = [&column(5, 67)];
    let main = StackedCommitment::commit_on_host(main_layout, &main_columns, &config).unwrap();
    let fixed = StackedCommitment::commit_on_host(fixed_layout, &fixed_columns, &config).unwrap();
    let widths = [(2, 1), (1, 0), (1, 0)];
    let point = |vars: usize, seed: u64| {
        (0..vars)
            .map(|j| FieldElement::<E>::from(seed + j as u64))
            .collect::<Vec<_>>()
    };
    let points = [point(5, 3), point(5, 3), point(7, 11), point(7, 19)];
    let full_columns = [
        fixed_columns[0],
        main_columns[0],
        main_columns[1],
        main_columns[2],
    ];
    let values: Vec<_> = full_columns
        .iter()
        .zip(&points)
        .map(|(column, at)| column.evaluate_in(at).unwrap())
        .collect();
    let z0 = FieldElement::<E>::from(29);
    let (ood, _) = ood_claims::<F, E, _>(main.layout(), &main_columns, None, &z0).unwrap();
    let mut transcript = whir_sponge();
    for answer in &ood.answers {
        transcript.append_field_element(answer);
    }
    let proof = prove_joint_prefix(
        &main,
        &main_columns,
        None,
        &fixed,
        &fixed_columns,
        None,
        JointClaims {
            widths: &widths,
            points: &points,
            values: &values,
        },
        Some(&ood),
        &config,
        &mut transcript.clone(),
    )
    .unwrap();

    let main_roots = main.roots();
    let fixed_roots = fixed.roots();
    let verify = |proof: &StackedProof<F, E>,
                  a: &[Commitment],
                  b: &[Commitment],
                  claims: &[FieldElement<E>]| {
        verify_joint_prefix(
            proof,
            main.layout(),
            a,
            main.domain(),
            fixed.layout(),
            b,
            fixed.domain(),
            JointClaims {
                widths: &widths,
                points: &points,
                values: claims,
            },
            Some(CommitOod {
                z0: &z0,
                answers: &ood.answers,
            }),
            &config,
            &mut transcript.clone(),
        )
    };

    verify(&proof, &main_roots, &fixed_roots, &values).unwrap();
    for tree in 0..2 {
        let mut bad = proof.clone();
        let RoundOpenings::BaseGrouped(round) = &mut bad.polys[0].rounds[0].openings else {
            panic!("joint opening does not carry two leaves");
        };
        // Leave the path and all other queries intact.
        round.current[0][tree].values[0] += FieldElement::<F>::one();
        assert_eq!(
            verify(&bad, &main_roots, &fixed_roots, &values),
            Err(Error::GroupedOpeningRejected { query: 0, tree }),
        );
    }
    assert!(verify(&proof, &fixed_roots, &main_roots, &values).is_err());
    assert!(verify(&proof, &main_roots, &fixed_roots, &values[1..]).is_err());
    let mut duplicated = values.clone();
    duplicated[1] = values[0];
    assert!(verify(&proof, &main_roots, &fixed_roots, &duplicated).is_err());
    duplicated.insert(1, values[0]);
    assert!(verify(&proof, &main_roots, &fixed_roots, &duplicated).is_err());
}
