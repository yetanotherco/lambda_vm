//! A stack's commit-time out-of-domain claims ([`crate::commit_ood`]) through
//! the stacked opening: the answers are the stack's values at the point, an
//! opening carrying them verifies under every chain form the block runs — a
//! chain a polynomial, a chain a run with a round-0 tree a polynomial or one
//! tree a run, and the BLAKE3 base's production form (one tree a run, coset
//! leaves, the WHIR round form) — and a false, moved, missing or extra answer
//! is refused, as is a false answer the prover's own chain carries and a
//! verifier that leaves them out.

use crypto::fiat_shamir::is_transcript::IsTranscript;
use math::{
    field::{
        element::FieldElement, extensions_goldilocks::Degree3GoldilocksExtensionField as Ext,
        goldilocks::GoldilocksField as F,
    },
    traits::AsBytes,
};

use crate::{
    Error,
    mle::Mle,
    stacked_eval::{
        Claimed, CommitOod, OodClaims, OodCounts, StackedCommitment, StackedProof, ood_claims,
        prove_mapped_ood, verify_ood,
    },
    stacking::{StackedLayout, borrow},
    whir_chain::{
        ChainConfig, ChainFormat, FirstFold, GrindBits, GroupFold, Round0Trees, RoundForm,
        WhirFolds,
    },
    whir_commit::{Commitment, LeafOrder},
};

type EE = FieldElement<Ext>;

/// Mixed heights with gaps between them, seven polynomials of ten variables:
/// under `Indexed` a run of four and a run of three.
const HEIGHTS: [usize; 14] = [8, 9, 7, 9, 6, 9, 9, 8, 5, 9, 9, 4, 9, 7];
const N_STACK: usize = 10;

/// How the stack's polynomials are opened.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Form {
    /// One chain a polynomial.
    PerPoly,
    /// One chain a run, one round-0 tree a run (joint leaves, coset order),
    /// under the WHIR round form, its counts derived for
    /// the target: the BLAKE3 base's chains.
    Production,
}

fn config(form: Form) -> ChainConfig {
    let base = ChainConfig {
        log_blowup: 2,
        log_folding: 2,
        num_queries: 3,
        grind: GrindBits::default(),
        format: ChainFormat {
            folds: WhirFolds::First(FirstFold::new(3).unwrap()),
            group: match form {
                Form::PerPoly => GroupFold::PerPoly,
                _ => GroupFold::Indexed,
            },
            ..ChainFormat::DEFAULT
        },
    };
    let one_tree = ChainConfig {
        format: ChainFormat {
            round0: Round0Trees::One,
            leaves: LeafOrder::Coset,
            ..base.format
        },
        ..base
    };
    match form {
        Form::PerPoly => base,
        Form::Production => {
            let mut c = one_tree
                .with_whir_rounds(2, 32, N_STACK)
                .expect("a tested shrink");
            let RoundForm::Whir(w) = c.format.rounds else {
                unreachable!("the round form")
            };
            c.num_queries = crate::query_count::num_queries(
                c.log_blowup,
                w.union_rounds(),
                w.security_bits(),
                c.grind.query,
            );
            crate::whir_chain::check_round_form(&c).expect("the target sizes round 0");
            c
        }
    }
}

fn column(num_vars: usize, seed: u64) -> Mle<F> {
    Mle::new(
        (0..(1u64 << num_vars))
            .map(|i| {
                FieldElement::<F>::from(
                    i.wrapping_add(seed).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 11,
                )
            })
            .collect(),
    )
    .unwrap()
}

/// A stack committed, its claims answered at `z0`, and its opening proved
/// with them.
struct Opened {
    layout: StackedLayout,
    roots: Vec<Commitment>,
    domain: crate::whir::Domain<F>,
    points: Vec<Vec<EE>>,
    values: Vec<EE>,
    claims: OodClaims<Ext>,
    counts: OodCounts,
    proof: StackedProof<F, Ext>,
}

fn columns() -> Vec<Mle<F>> {
    HEIGHTS
        .iter()
        .enumerate()
        .map(|(i, &h)| column(h, 5 + 31 * i as u64))
        .collect()
}

/// The stack's opening proved from the true polynomials with the claims
/// `claims` stated and carried: the honest proof when they are the true ones.
fn prove_with<T>(
    form: Form,
    o: &Opened,
    values: &[EE],
    claims: &OodClaims<Ext>,
    transcript: fn() -> T,
) -> Result<StackedProof<F, Ext>, Error>
where
    T: IsTranscript<Ext>,
{
    let cfg = config(form);
    let columns = columns();
    let stacked = StackedCommitment::<F>::commit(o.layout.clone(), &borrow(&columns), None, &cfg)?;
    prove_mapped_ood::<F, Ext, T, _>(
        &stacked,
        &borrow(&columns),
        None,
        &Claimed::PerColumn(&o.points),
        values,
        Some(claims),
        &cfg,
        &mut transcript(),
    )
}

fn open<T>(form: Form, z0: &EE, transcript: fn() -> T) -> Opened
where
    T: IsTranscript<Ext>,
    EE: AsBytes,
{
    let cfg = config(form);
    let columns = columns();
    let points: Vec<Vec<EE>> = HEIGHTS
        .iter()
        .enumerate()
        .map(|(i, &h)| {
            (0..h)
                .map(|j| EE::from(7 + 11 * i as u64 + 3 * j as u64))
                .collect()
        })
        .collect();
    let values: Vec<EE> = columns
        .iter()
        .zip(&points)
        .map(|(c, p)| c.evaluate_in(p).unwrap())
        .collect();
    let layout = StackedLayout::build(&HEIGHTS, N_STACK).unwrap();
    assert_eq!(layout.num_polys(), 7, "the stack this test means");
    let stacked =
        StackedCommitment::<F>::commit(layout.clone(), &borrow(&columns), None, &cfg).unwrap();
    let (claims, counts) = ood_claims::<F, Ext, _>(&layout, &borrow(&columns), None, z0).unwrap();
    let proof = prove_mapped_ood::<F, Ext, T, _>(
        &stacked,
        &borrow(&columns),
        None,
        &Claimed::PerColumn(&points),
        &values,
        Some(&claims),
        &cfg,
        &mut transcript(),
    )
    .unwrap();
    Opened {
        layout,
        roots: stacked.roots(),
        domain: stacked.domain().clone(),
        points,
        values,
        claims,
        counts,
        proof,
    }
}

fn check<T>(
    o: &Opened,
    form: Form,
    ood: Option<CommitOod<'_, Ext>>,
    transcript: fn() -> T,
) -> Result<(), Error>
where
    T: IsTranscript<Ext>,
{
    check_proof::<T>(&o.proof, o, &o.values, form, ood, transcript)
}

/// [`check`] of `proof` with the column values `values`.
fn check_proof<T>(
    proof: &StackedProof<F, Ext>,
    o: &Opened,
    values: &[EE],
    form: Form,
    ood: Option<CommitOod<'_, Ext>>,
    transcript: fn() -> T,
) -> Result<(), Error>
where
    T: IsTranscript<Ext>,
{
    verify_ood::<F, Ext, T>(
        proof,
        &o.layout,
        &o.roots,
        &Claimed::PerColumn(&o.points),
        values,
        ood,
        &o.domain,
        &config(form),
        &mut transcript(),
    )
}

fn b3() -> crate::whir_hash::WhirSponge {
    let mut t = crate::whir_hash::whir_sponge();
    t.append_bytes(b"commit-ood");
    t
}

/// Every refusal the claims owe, and the honest opening's acceptance, under
/// one hash and one form.
fn every_way<T>(form: Form, transcript: fn() -> T)
where
    T: IsTranscript<Ext>,
{
    let z0 = EE::from(0x0005_eed0_f00d_u64);
    let o = open::<T>(form, &z0, transcript);
    let answers = &o.claims.answers;
    assert_eq!(answers.len(), o.layout.num_polys());
    assert_eq!(
        o.counts,
        OodCounts {
            on_card: 0,
            on_host: HEIGHTS.len()
        }
    );
    if form != Form::PerPoly {
        let runs = o.proof.polys.len();
        assert!(runs < answers.len(), "{form:?}: a run of two or more");
    }
    let with =
        |answers: &[EE]| check::<T>(&o, form, Some(CommitOod { z0: &z0, answers }), transcript);
    with(answers).unwrap_or_else(|e| panic!("{form:?}: the honest answers: {e:?}"));

    for at in 0..answers.len() {
        let mut wrong = answers.clone();
        wrong[at] += EE::one();
        assert!(with(&wrong).is_err(), "{form:?}: answer {at} false");
    }
    // ★ A false answer the prover states and its chain carries — absorbed
    // and proved as given, so every challenge is the one the verifier draws —
    // is refused by that chain: the binding itself, not the transcript.
    for at in 0..answers.len() {
        let mut claims = o.claims.clone();
        claims.answers[at] += EE::one();
        let proof = prove_with::<T>(form, &o, &o.values, &claims, transcript)
            .unwrap_or_else(|e| panic!("{form:?}: the prover proves a false answer {at}: {e:?}"));
        let refused = check_proof::<T>(
            &proof,
            &o,
            &o.values,
            form,
            Some(CommitOod {
                z0: &z0,
                answers: &claims.answers,
            }),
            transcript,
        );
        assert!(
            refused.is_err(),
            "{form:?}: a false answer {at} carried by its chain was accepted"
        );
    }
    // Two answers of one run (every run form puts polynomials 0..4 in one).
    let mut swapped = answers.clone();
    swapped.swap(1, 2);
    assert_ne!(answers[1], answers[2]);
    assert!(with(&swapped).is_err(), "{form:?}: two answers swapped");
    let n = answers.len();
    assert_eq!(
        with(&answers[..n - 1]),
        Err(Error::CommitOodCount {
            expected: n,
            got: n - 1
        }),
        "{form:?}: an answer missing"
    );
    let mut extra = answers.clone();
    extra.push(EE::one());
    assert_eq!(
        with(&extra),
        Err(Error::CommitOodCount {
            expected: n,
            got: n + 1
        }),
        "{form:?}: an answer too many"
    );
    let other = &z0 + EE::one();
    assert!(
        check::<T>(
            &o,
            form,
            Some(CommitOod {
                z0: &other,
                answers,
            }),
            transcript,
        )
        .is_err(),
        "{form:?}: the answers read at another point"
    );
    assert!(
        check::<T>(&o, form, None, transcript).is_err(),
        "{form:?}: a verifier that leaves the answers out"
    );
}

/// ★ The BLAKE3 base's chains: one tree a run under the WHIR round form.
#[test]
fn an_opening_carries_its_answers_and_refuses_them_altered_under_the_blake3_production_form() {
    every_way(Form::Production, b3);
}
