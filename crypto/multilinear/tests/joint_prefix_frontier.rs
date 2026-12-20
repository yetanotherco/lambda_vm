//! A joint terminal's chain under [`PathForm::Frontier`] against the same chain under paths: the
//! same statement, the same transcript and the same opened values, the nodes sent once each.

#![cfg(not(any(feature = "blake2b-256", feature = "blake2b-320", feature = "ext4")))]

use crypto::fiat_shamir::is_transcript::IsTranscript;
use math::field::{
    element::FieldElement, extensions_goldilocks::Degree3GoldilocksExtensionField,
    goldilocks::GoldilocksField,
};
use multilinear::{
    Error,
    mle::Mle,
    stacked_eval::{
        Claimed, CommitOod, JointClaims, StackedCommitment, StackedProof, ood_claims, prove,
        prove_joint_prefix, verify, verify_joint_prefix,
    },
    stacking::StackedLayout,
    whir_chain::{
        ChainConfig, ChainFormat, GrindBits, GroupFold, LeafOrder, PathForm, Round0Trees,
        RoundOpenings,
    },
    whir_commit::Commitment,
    whir_hash::{WhirSponge, whir_sponge},
};

type F = GoldilocksField;
type E = Degree3GoldilocksExtensionField;
type Verdict = Result<(), Error>;

/// Two carried polynomials of nine variables and a fixed one of seven: the fixed tree is a
/// quarter of the main one, so its positions repeat.
struct Case {
    config: ChainConfig,
    main: StackedCommitment<F>,
    main_columns: Vec<Mle<F>>,
    fixed: StackedCommitment<F>,
    fixed_columns: Vec<Mle<F>>,
    points: Vec<Vec<FieldElement<E>>>,
    values: Vec<FieldElement<E>>,
    answers: Vec<FieldElement<E>>,
    z0: FieldElement<E>,
    start: WhirSponge,
}

const WIDTHS: [(usize, usize); 3] = [(2, 1), (1, 0), (1, 0)];

impl Case {
    fn new() -> Self {
        let mut config = ChainConfig::with_security(3, 3, 9, 24, GrindBits::default());
        config.format.group = GroupFold::Indexed;
        config.format.round0 = Round0Trees::One;
        config.format.leaves = LeafOrder::Coset;
        let column = |vars, seed: u64| {
            let evals = (0..1u64 << vars).map(|i| (i * i + i * seed + seed).into());
            Mle::<F>::new(evals.collect()).unwrap()
        };
        let main_columns = vec![column(7, 21), column(9, 41), column(9, 53)];
        let fixed_columns = vec![column(7, 67)];
        let commit = |layout, columns: &[Mle<F>]| {
            let columns: Vec<_> = columns.iter().collect();
            StackedCommitment::commit_on_host(layout, &columns, &config).unwrap()
        };
        let main = commit(StackedLayout::build(&[7, 9, 9], 9).unwrap(), &main_columns);
        let fixed = commit(StackedLayout::build(&[7], 7).unwrap(), &fixed_columns);
        let point = |vars: u64, seed: u64| (0..vars).map(|j| (seed + j).into()).collect();
        let points: Vec<Vec<_>> = vec![point(7, 3), point(7, 3), point(9, 11), point(9, 19)];
        let values = [
            &fixed_columns[0],
            &main_columns[0],
            &main_columns[1],
            &main_columns[2],
        ]
        .iter()
        .zip(&points)
        .map(|(column, at)| column.evaluate_in(at).unwrap())
        .collect();
        let z0 = FieldElement::<E>::from(29);
        let columns: Vec<_> = main_columns.iter().collect();
        let (ood, _) = ood_claims::<F, E, _>(main.layout(), &columns, None, &z0).unwrap();
        let answers = ood.answers.to_vec();
        let mut start = whir_sponge();
        for answer in &answers {
            start.append_field_element(answer);
        }
        Self {
            config,
            main,
            main_columns,
            fixed,
            fixed_columns,
            points,
            values,
            answers,
            z0,
            start,
        }
    }

    fn under(&self, paths: PathForm) -> ChainConfig {
        let mut config = self.config;
        config.format.paths = paths;
        config
    }

    /// The proof and the prover's transcript after it.
    fn prove(&self, paths: PathForm) -> (StackedProof<F, E>, WhirSponge) {
        let mut transcript = self.start.clone();
        let main: Vec<_> = self.main_columns.iter().collect();
        let fixed: Vec<_> = self.fixed_columns.iter().collect();
        let (ood, _) = ood_claims::<F, E, _>(self.main.layout(), &main, None, &self.z0).unwrap();
        let claims = JointClaims {
            widths: &WIDTHS,
            points: &self.points,
            values: &self.values,
        };
        let proof = prove_joint_prefix(
            &self.main,
            &main,
            None,
            &self.fixed,
            &fixed,
            None,
            claims,
            Some(&ood),
            &self.under(paths),
            &mut transcript,
        )
        .unwrap();
        (proof, transcript)
    }

    /// The verdict and the verifier's transcript after it.
    fn verify(&self, proof: &StackedProof<F, E>, paths: PathForm) -> (Verdict, WhirSponge) {
        let mut transcript = self.start.clone();
        let verdict = verify_joint_prefix(
            proof,
            self.main.layout(),
            &self.main.roots(),
            self.main.domain(),
            self.fixed.layout(),
            &self.fixed.roots(),
            self.fixed.domain(),
            JointClaims {
                widths: &WIDTHS,
                points: &self.points,
                values: &self.values,
            },
            Some(CommitOod {
                z0: &self.z0,
                answers: &self.answers,
            }),
            &self.under(paths),
            &mut transcript,
        );
        (verdict, transcript)
    }
}

/// Every opening's values, and its path's length, in proof order.
fn openings(proof: &StackedProof<F, E>) -> Vec<(String, usize)> {
    let mut out = Vec::new();
    for round in &proof.polys[0].rounds {
        match &round.openings {
            RoundOpenings::BaseGrouped(p) => out.extend(
                (p.current.iter().flatten())
                    .map(|o| (format!("{:?}", o.values), o.proof.merkle_path.len())),
            ),
            RoundOpenings::Extension(p) => out.extend(
                (p.current.iter().chain(&p.next))
                    .map(|o| (format!("{:?}", o.values), o.proof.merkle_path.len())),
            ),
            _ => panic!("a joint chain opens grouped, then extension blocks"),
        }
    }
    out
}

fn nodes(proof: &StackedProof<F, E>) -> Vec<Commitment> {
    proof.polys[0].frontier().unwrap().to_vec()
}

fn with_nodes(proof: &StackedProof<F, E>, nodes: Vec<Commitment>) -> StackedProof<F, E> {
    let mut out = proof.clone();
    let RoundOpenings::BaseGrouped(p) = &mut out.polys[0].rounds[0].openings else {
        panic!("round 0 opens both trees");
    };
    p.current[0][0].proof.merkle_path = nodes;
    out
}

#[test]
fn both_path_forms_prove_one_statement() {
    let case = Case::new();
    let (capped, after_capped) = case.prove(PathForm::Capped);
    let (frontier, after_frontier) = case.prove(PathForm::Frontier);
    // Nothing the transcript sees moved, and every opening has the same values.
    assert_eq!(after_capped.state(), after_frontier.state());
    let (a, b) = (openings(&capped), openings(&frontier));
    let values = |o: &[(String, usize)]| o.iter().map(|o| o.0.clone()).collect::<Vec<_>>();
    assert_eq!(values(&a), values(&b));
    let (sent, paths) = (b[0].1, a.iter().map(|o| o.1).sum::<usize>());
    assert!(b[1..].iter().all(|o| o.1 == 0), "one list of nodes");
    assert!(0 < sent && sent < paths, "{sent} nodes against {paths}");
    for (proof, form, after) in [
        (&capped, PathForm::Capped, &after_capped),
        (&frontier, PathForm::Frontier, &after_frontier),
    ] {
        let (verdict, transcript) = case.verify(proof, form);
        verdict.unwrap();
        assert_eq!(transcript.state(), after.state());
    }
    // The form is the verifier's: neither takes the other's proof.
    assert!(case.verify(&capped, PathForm::Frontier).0.is_err());
    assert!(case.verify(&frontier, PathForm::Capped).0.is_err());
}

#[test]
fn a_chain_takes_exactly_its_own_nodes() {
    let case = Case::new();
    let (proof, _) = case.prove(PathForm::Frontier);
    let honest = nodes(&proof);
    let refused = |nodes: Vec<Commitment>| {
        (case
            .verify(&with_nodes(&proof, nodes), PathForm::Frontier)
            .0)
            .expect_err("a changed frontier")
    };
    for i in 0..honest.len() {
        let mut bad = honest.clone();
        bad[i][3] ^= 1;
        assert!(
            matches!(refused(bad), Error::FrontierRejected { .. }),
            "{i}"
        );
        let mut bad = honest.clone();
        bad.remove(i);
        assert!(
            matches!(refused(bad), Error::FrontierRejected { .. }),
            "{i}"
        );
        if i > 0 {
            let mut bad = honest.clone();
            bad.swap(i - 1, i);
            assert!(
                matches!(refused(bad), Error::FrontierRejected { .. }),
                "{i}"
            );
        }
    }
    let mut bad = honest.clone();
    bad.push(honest[0]);
    assert_eq!(refused(bad), Error::FrontierLeftover { nodes: 1 });
    assert!(matches!(
        refused(Vec::new()),
        Error::FrontierRejected { .. }
    ));
}

/// A leaf changed at any query is refused, those at a position an earlier query opened included,
/// and a path on any opening but the first is refused whatever it holds.
#[test]
fn every_opening_is_checked() {
    let case = Case::new();
    let (proof, _) = case.prove(PathForm::Frontier);
    let RoundOpenings::BaseGrouped(round0) = &proof.polys[0].rounds[0].openings else {
        panic!("round 0 opens both trees");
    };
    let fixed: Vec<_> = (round0.current.iter())
        .map(|leaves| format!("{:?}", leaves[1].values))
        .collect();
    let distinct: std::collections::BTreeSet<_> = fixed.iter().collect();
    assert!(
        distinct.len() < fixed.len(),
        "the fixed tree's positions repeat"
    );
    for query in 0..round0.current.len() {
        for tree in 0..2 {
            let mut bad = proof.clone();
            let RoundOpenings::BaseGrouped(p) = &mut bad.polys[0].rounds[0].openings else {
                unreachable!()
            };
            p.current[query][tree].values[0] += FieldElement::<F>::one();
            let verdict = case.verify(&bad, PathForm::Frontier).0;
            assert!(
                matches!(verdict, Err(Error::FrontierRejected { .. })),
                "{query} {tree}"
            );
            if (query, tree) != (0, 0) {
                let mut bad = proof.clone();
                let RoundOpenings::BaseGrouped(p) = &mut bad.polys[0].rounds[0].openings else {
                    unreachable!()
                };
                p.current[query][tree].proof.merkle_path = vec![[0; 32]];
                let verdict = case.verify(&bad, PathForm::Frontier).0;
                assert!(
                    matches!(verdict, Err(Error::FrontierShape(_))),
                    "{query} {tree}"
                );
            }
        }
    }
}

/// The text of a config under paths is what it was before the form existed: release keys hash it.
#[test]
fn the_default_formats_text_does_not_name_the_path_form() {
    let mut format = ChainFormat::DEFAULT;
    let text = format!("{format:?}");
    assert!(text.starts_with("ChainFormat { cap: Off, folds: Uniform, stack: StackVars("));
    assert!(text.ends_with("final_poly: Off, rounds: Unset }"), "{text}");
    format.paths = PathForm::Frontier;
    assert!(!format.is_default());
    assert_eq!(
        format!("{format:?}"),
        text.replace("rounds: Unset }", "rounds: Unset, paths: Frontier }")
    );
}

/// Chains with no fixed prefix, as a last level that the verifier evaluates opens them: a run of
/// three polynomials under one tree, and a polynomial alone. One statement under both forms, the
/// nodes exact, every leaf of round 0 checked.
#[test]
fn chains_without_a_prefix_take_the_frontier_too() {
    let mut config = ChainConfig::with_security(3, 3, 9, 24, GrindBits::default());
    config.format.group = GroupFold::Indexed;
    config.format.round0 = Round0Trees::One;
    config.format.leaves = LeafOrder::Coset;
    for polys in [1usize, 3] {
        let columns: Vec<Mle<F>> = (0..polys as u64)
            .map(|p| {
                Mle::new((0..1u64 << 9).map(|i| (i * i + p * i + 5).into()).collect()).unwrap()
            })
            .collect();
        let columns: Vec<_> = columns.iter().collect();
        let points: Vec<Vec<FieldElement<E>>> = (0..polys as u64)
            .map(|p| (0..9).map(|j| (3 + 11 * p + j).into()).collect())
            .collect();
        let values: Vec<_> = (columns.iter().zip(&points))
            .map(|(column, at)| column.evaluate_in(at).unwrap())
            .collect();
        let layout = StackedLayout::build(&vec![9; polys], 9).unwrap();
        let stack = StackedCommitment::commit_on_host(layout, &columns, &config).unwrap();
        let claimed = Claimed::PerColumn(&points);
        let under = |paths| {
            let mut config = config;
            config.format.paths = paths;
            config
        };
        let check = |proof: &StackedProof<F, E>, paths| {
            let (roots, domain) = (stack.roots(), stack.domain());
            let mut t = whir_sponge();
            let config = under(paths);
            verify(
                proof,
                stack.layout(),
                &roots,
                &claimed,
                &values,
                domain,
                &config,
                &mut t,
            )
            .map(|()| t.state())
        };
        let proofs = [PathForm::Capped, PathForm::Frontier].map(|paths| {
            let mut t = whir_sponge();
            let config = under(paths);
            let proof = prove(&stack, &columns, None, &claimed, &values, &config, &mut t).unwrap();
            assert_eq!(check(&proof, paths), Ok(t.state()), "{polys} {paths:?}");
            (proof, t.state())
        });
        assert_eq!(proofs[0].1, proofs[1].1, "one transcript");
        let proof = &proofs[1].0;
        assert!(check(&proofs[0].0, PathForm::Frontier).is_err());
        let with = |nodes: Vec<Commitment>| {
            let mut bad = proof.clone();
            match &mut bad.polys[0].rounds[0].openings {
                RoundOpenings::Base(p) | RoundOpenings::BaseJoint(p) => {
                    p.current[0].proof.merkle_path = nodes;
                }
                _ => panic!("round 0 opens one tree"),
            }
            check(&bad, PathForm::Frontier)
        };
        let honest = nodes(proof);
        assert!(matches!(
            with(honest[1..].to_vec()),
            Err(Error::FrontierRejected { .. })
        ));
        let over = [honest.as_slice(), &honest[..1]].concat();
        assert_eq!(with(over), Err(Error::FrontierLeftover { nodes: 1 }));
        for query in 0..config.num_queries {
            let mut bad = proof.clone();
            match &mut bad.polys[0].rounds[0].openings {
                RoundOpenings::Base(p) | RoundOpenings::BaseJoint(p) => {
                    p.current[query].values[0] += FieldElement::<F>::one();
                }
                _ => unreachable!(),
            }
            let verdict = check(&bad, PathForm::Frontier);
            assert!(
                matches!(verdict, Err(Error::FrontierRejected { .. })),
                "{query}"
            );
        }
    }
}
