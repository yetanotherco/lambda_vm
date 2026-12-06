//! ★ The WHIR round form ([`RoundForm::Whir`]) on the host: a round that
//! commits a successor no longer opens it; each query's fold value becomes a
//! claim on the successor at `pow(y_j)`, weighted by `γ^{j+1}` for a `γ` drawn
//! after the openings, and the successor lives on a domain that shrinks by
//! `min(shrink, k)` bits a round, so the rate rises and later rounds query
//! fewer positions.
//!
//! What is pinned here, by the round form's soundness obligations:
//! 1. Each fold value is a claim on the successor at the folded domain's
//!    point: a false evaluation proved over another polynomial than the
//!    committed one is refused, and accepted only when the shift claims are
//!    dropped on both sides (the mutant); each convention of the claim (the
//!    point's domain, its squarings, `γ`'s powers) is load-bearing (a verifier
//!    that reads it otherwise refuses an honest proof).
//! 2. The successor is committed and its out-of-domain point answered before
//!    the round's positions are drawn, and `γ` after them: the transcript's
//!    order, pinned op by op on both sides; a verifier that draws the positions
//!    first refuses.
//! 3. Domains and counts are verifier constants: a proof under another shrink,
//!    another form or with one query too few is refused; one that takes the
//!    count from the proof accepts the short proof (the mutant).
//! 4. The final weight sums every out-of-domain and shift claim: leaving
//!    either out refuses an honest proof; a KAT pins a proof's bytes.
//! 5. The weakest round under the Johnson-radius list agreement theorem,
//!    with the slack fitted separately for each round and the shipped counts.
//!    The pin detects the ordinary agreement multiplier and a missing query.
//!
//! Today's form ([`RoundForm::Fri`], the default) moves no byte: its fold
//! word, counts and caps are pinned here, and the existing pins and KATs run
//! unchanged.

use crypto::fiat_shamir::is_transcript::IsTranscript;
use crypto::merkle_tree::cap::CapPolicy;
use math::field::{
    element::FieldElement, extensions_goldilocks::Degree3GoldilocksExtensionField as Ext,
    goldilocks::GoldilocksField as F,
};

use crate::{
    Error,
    mle::Mle,
    stacked_eval::{Claimed, Refusal, StackedCommitment, prove as prove_stacked, verify_traced},
    stacking::{StackedLayout, borrow},
    whir::Domain,
    whir_chain::{
        ChainConfig, ChainFormat, ChainProof, FOLD_WORD_TAG, FOLD_WORD_WHIR, FinalPoly, FirstFold,
        GrindBits, GroupFold, LeafOrder, Round0Trees, RoundForm, RoundOpenings, WhirFolds,
        WhirRounds, check_round_form, commit, prove, round_form_faults::Fault, verify,
    },
    whir_commit::{CodewordCommitment, CosetOpening},
    whir_hash::{Blake3Whir, KeccakWhir, WhirHash},
};

type FE = FieldElement<F>;
type EE = FieldElement<Ext>;
type H = KeccakWhir;

fn with<R>(fault: Fault, f: impl FnOnce() -> R) -> R {
    crate::whir_chain::round_form_faults::with(fault, f)
}

fn mle(num_vars: usize, seed: u64) -> Mle<F> {
    Mle::new(
        (0..(1u64 << num_vars))
            .map(|i| {
                FE::from(
                    i.wrapping_add(seed)
                        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        .wrapping_add(seed.wrapping_mul(6364136223846793005))
                        >> 11,
                )
            })
            .collect(),
    )
    .unwrap()
}

fn point(num_vars: usize, seed: u64) -> Vec<EE> {
    (0..num_vars as u64)
        .map(|i| {
            EE::new([
                FE::from(101 + 7 * i + seed),
                FE::from(3 + 11 * i + seed),
                FE::from(17 + 5 * i),
            ])
        })
        .collect()
}

fn folds(first: Option<usize>) -> WhirFolds {
    first.map_or(WhirFolds::Uniform, |k| {
        WhirFolds::First(FirstFold::new(k).expect("a tested first fold"))
    })
}

/// Today's config for a target of `bits` (no grind), FRI-style.
fn fri(
    log_blowup: usize,
    first: Option<usize>,
    log_folding: usize,
    n: usize,
    bits: u8,
) -> ChainConfig {
    ChainConfig::with_security_folds(
        log_blowup,
        log_folding,
        folds(first),
        n,
        bits,
        GrindBits::default(),
    )
}

/// The same config under the round form at `shrink`.
fn whir(
    log_blowup: usize,
    first: Option<usize>,
    log_folding: usize,
    shrink: usize,
    n: usize,
    bits: u8,
) -> ChainConfig {
    fri(log_blowup, first, log_folding, n, bits)
        .with_whir_rounds(shrink, bits, n)
        .expect("a tested shrink")
}

fn sponge() -> <H as WhirHash>::Sponge {
    let mut t = H::sponge();
    t.append_bytes(b"round-form");
    t
}

/// One chain: a polynomial, its claim, its commitment and a proof.
struct Single {
    z: Vec<EE>,
    y: EE,
    commitment: CodewordCommitment<F, H>,
    domain: Domain<F>,
    proof: ChainProof<F, Ext>,
}

fn single(cfg: &ChainConfig, n: usize, seed: u64) -> Single {
    let f = mle(n, seed);
    let z = point(n, seed);
    let y = f.evaluate_in(&z).unwrap();
    let (commitment, domain) = commit::<F, H>(&f, cfg, true).unwrap();
    let proof = prove::<F, Ext, _, H>(&f, &z, &commitment, &domain, cfg, &mut sponge()).unwrap();
    Single {
        z,
        y,
        commitment,
        domain,
        proof,
    }
}

fn check(s: &Single, proof: &ChainProof<F, Ext>, cfg: &ChainConfig) -> Result<(), Error> {
    verify::<F, Ext, _, H>(
        proof,
        &s.commitment.root(),
        &s.z,
        s.y,
        &s.domain,
        cfg,
        &mut sponge(),
    )
}

/// The current-tree blocks a round opened, and the successor blocks it
/// carries.
fn opened(openings: &RoundOpenings<F, Ext>) -> (usize, usize) {
    match openings {
        RoundOpenings::Base(p) => (p.current.len(), p.next.len()),
        RoundOpenings::Extension(p) => (p.current.len(), p.next.len()),
        RoundOpenings::BaseGrouped(p) => (p.current.len(), p.next.len()),
        RoundOpenings::BaseJoint(p) => (p.current.len(), p.next.len()),
    }
}

// ───────────────────────────── the format and its counts ─────────────────────

/// ★ Today's form is the default and moves nothing: the default format says
/// [`RoundForm::Fri`]; under it every round queries `num_queries`, the caps
/// are today's (`Q` for tree 0, `2Q` after), the domains fold by `k`, and the
/// fold word carries no round-form bit, at every fold schedule and format
/// field the word already encodes.
#[test]
fn the_fri_form_is_the_default_and_moves_no_count_cap_or_word() {
    assert_eq!(ChainFormat::DEFAULT.rounds, RoundForm::Fri);
    assert_eq!(RoundForm::default(), RoundForm::Fri);
    assert!(ChainFormat::DEFAULT.is_default());
    for first in [None, Some(4), Some(6)] {
        for n in [6usize, 13, 25, 27] {
            let cfg = fri(1, first, 4, n, 128);
            let schedule = cfg.schedule(n);
            assert_eq!(cfg.round_queries(n), vec![cfg.num_queries; schedule.len()]);
            assert_eq!(cfg.round_log_blowups(n), vec![1; schedule.len()]);
            let mut d = n + 1;
            let domains: Vec<usize> = schedule
                .iter()
                .map(|&k| {
                    let here = d;
                    d -= k;
                    here
                })
                .collect();
            assert_eq!(cfg.round_domain_logs(n), domains);
            assert_eq!(cfg.fold_word() & FOLD_WORD_WHIR, 0);
            for cap in [CapPolicy::Off, CapPolicy::Auto, CapPolicy::Fixed(3)] {
                let capped = ChainConfig {
                    format: ChainFormat { cap, ..cfg.format },
                    ..cfg
                };
                let mut depth = n + 1;
                let today: Vec<usize> = schedule
                    .iter()
                    .enumerate()
                    .map(|(t, &k)| {
                        depth -= k;
                        let openings = if t == 0 {
                            cfg.num_queries
                        } else {
                            2 * cfg.num_queries
                        };
                        cap.height(openings, depth)
                    })
                    .collect();
                assert_eq!(capped.tree_caps(n), today, "{cap:?} at {n}");
            }
        }
    }
    // The words the earlier format fields pinned are untouched.
    assert_eq!(fri(1, None, 4, 25, 128).fold_word(), 4);
    assert_eq!(
        fri(1, Some(6), 4, 25, 128).fold_word(),
        0x8041_0000_0000_0006
    );
}

/// The round form's fold word: tagged, its shrink, target and union in their
/// bits, distinct across shrinks, targets and unions, and from every
/// FRI-style word.
#[test]
fn the_round_form_moves_the_fold_word_by_shrink_and_target() {
    let base = fri(1, Some(6), 4, 27, 128);
    let mut words = std::collections::BTreeSet::new();
    words.insert(base.fold_word());
    for shrink in 1..=6usize {
        let cfg = base.with_whir_rounds(shrink, 128, 27).unwrap();
        let w = cfg.fold_word();
        assert_eq!(
            w & (FOLD_WORD_TAG | FOLD_WORD_WHIR),
            FOLD_WORD_TAG | FOLD_WORD_WHIR
        );
        assert_eq!((w >> 40) & 0x7, shrink as u64);
        assert_eq!((w >> 24) & 0xff, 128);
        assert_eq!(
            (w >> 16) & 0xff,
            7,
            "first6 then four a round: 7 rounds at 27"
        );
        assert_eq!(
            w & !(FOLD_WORD_WHIR | (0x7 << 40) | (0xffff << 16)),
            base.fold_word()
        );
        assert!(words.insert(w), "shrink {shrink}");
    }
    let other_target = ChainConfig {
        format: ChainFormat {
            rounds: RoundForm::Whir(WhirRounds::new(3, 100, 7).unwrap()),
            ..base.format
        },
        ..base
    };
    assert!(words.insert(other_target.fold_word()));
    let other_union = ChainConfig {
        format: ChainFormat {
            rounds: RoundForm::Whir(WhirRounds::new(3, 128, 8).unwrap()),
            ..base.format
        },
        ..base
    };
    assert!(words.insert(other_union.fold_word()));
    assert!(WhirRounds::new(0, 128, 7).is_none());
    assert!(WhirRounds::new(7, 128, 7).is_none());
    assert!(WhirRounds::new(3, 128, 0).is_none());
}

/// A round-form config whose target does not give its own round-0 count is
/// refused before anything is proved or read; the constructor's never is.
#[test]
fn a_target_that_does_not_size_round_zero_is_refused() {
    let c = whir(1, Some(4), 4, 3, 13, 40);
    check_round_form(&c).unwrap();
    let off = ChainConfig {
        num_queries: c.num_queries + 1,
        ..c
    };
    assert_eq!(
        check_round_form(&off),
        Err(Error::RoundFormTarget {
            expected: c.num_queries,
            got: c.num_queries + 1
        })
    );
    let f = mle(13, 3);
    let (commitment, domain) = commit::<F, H>(&f, &off, true).unwrap();
    let z = point(13, 3);
    assert!(matches!(
        prove::<F, Ext, _, H>(&f, &z, &commitment, &domain, &off, &mut sponge()),
        Err(Error::RoundFormTarget { .. })
    ));
    let s = single(&c, 13, 3);
    assert!(matches!(
        check(&s, &s.proof, &off),
        Err(Error::RoundFormTarget { .. })
    ));
}

// ───────────────────────────── round trips ───────────────────────────────────

/// A chain under the round form with a final polynomial: the final round
/// queries its own count against the sent polynomial, and the tail is
/// sumchecks alone.
#[test]
fn a_final_polynomial_round_trips_under_the_round_form() {
    let n = 15;
    for shrink in [2usize, 3] {
        let mut cfg = whir(1, Some(4), 4, shrink, n, 40);
        cfg.format.final_poly = FinalPoly::vars(4).unwrap();
        let (final_r, rem) = cfg.final_round(n).expect("a final round");
        let s = single(&cfg, n, 9);
        check(&s, &s.proof, &cfg).unwrap();
        let queries = cfg.round_queries(n);
        let (current, next) = opened(&s.proof.rounds[final_r].openings);
        assert_eq!(current, queries[final_r]);
        assert_eq!(next, 1, "the polynomial rides the successor slot");
        assert!(rem <= 4);
        for round in &s.proof.rounds[final_r + 1..] {
            assert_eq!(opened(&round.openings), (0, 0));
        }
    }
}

/// The round form over a stack: grouped runs (one tree a polynomial and one
/// joint tree a run), both leaf orders under 7-round BLAKE3, a final
/// polynomial; each verifies, and a run's round 0 carries no successor block.
#[test]
fn grouped_and_joint_runs_round_trip_under_the_round_form() {
    type B = Blake3Whir;
    let n_stack = 12;
    let heights = [12usize, 12, 11, 12, 10, 12, 12];
    for trees in [Round0Trees::Each, Round0Trees::One] {
        for leaves in [LeafOrder::Natural, LeafOrder::Coset] {
            for final_poly in [FinalPoly::Off, FinalPoly::vars(3).unwrap()] {
                let mut cfg = fri(1, Some(4), 4, n_stack, 40);
                cfg.format.group = GroupFold::Indexed;
                cfg.format.leaves = leaves;
                cfg.format.round0 = trees;
                cfg.format.final_poly = final_poly;
                cfg.format.cap = CapPolicy::Fixed(2);
                let cfg = cfg.with_whir_rounds(3, 40, n_stack).unwrap();
                let label = format!("{trees:?} {leaves:?} {final_poly:?}");
                let r = stacked_round_trip::<B>(&heights, n_stack, &cfg, |_| {});
                r.unwrap_or_else(|e| panic!("{label}: {e:?}"));
            }
        }
    }
}

/// Commits `heights` as one stack under `cfg`, proves every column at its own
/// point, lets `tamper` change the proof, and verifies.
fn stacked_round_trip<B: WhirHash>(
    heights: &[usize],
    n_stack: usize,
    cfg: &ChainConfig,
    tamper: impl FnOnce(&mut crate::stacked_eval::StackedProof<F, Ext>),
) -> Result<(), Refusal> {
    let columns: Vec<Mle<F>> = heights
        .iter()
        .enumerate()
        .map(|(i, &h)| mle(h, 5 + 31 * i as u64))
        .collect();
    let points: Vec<Vec<EE>> = heights
        .iter()
        .enumerate()
        .map(|(i, &h)| point(h, 13 * i as u64))
        .collect();
    let values: Vec<EE> = columns
        .iter()
        .zip(&points)
        .map(|(c, p)| c.evaluate_in(p).unwrap())
        .collect();
    let layout = StackedLayout::build(heights, n_stack).unwrap();
    let committed =
        StackedCommitment::<F, B>::commit(layout.clone(), &borrow(&columns), None, cfg).unwrap();
    let roots = committed.roots();
    let domain = committed.domain().clone();
    let label = |mut t: B::Sponge| {
        t.append_bytes(b"round-form-stack");
        t
    };
    let mut proof = prove_stacked::<F, Ext, _, B, _>(
        &committed,
        &borrow(&columns),
        None,
        &Claimed::PerColumn(&points),
        &values,
        cfg,
        &mut label(B::sponge()),
    )
    .unwrap();
    for chain in &proof.polys {
        for (r, round) in chain.rounds.iter().enumerate() {
            if round.next_root.is_some() {
                assert_eq!(opened(&round.openings).1, 0, "round {r} opens no successor");
            }
        }
    }
    tamper(&mut proof);
    verify_traced::<F, Ext, _, B>(
        &proof,
        &layout,
        &roots,
        &Claimed::PerColumn(&points),
        &values,
        &domain,
        cfg,
        &mut label(B::sponge()),
    )
}

// ───────────────────────────── obligation 1: the shift claims ─────────────────

/// ★★ A FALSE EVALUATION, refused: the prover commits `f` and proves the
/// claim of `f' = f + δ·e_a` (another value at one cube point, so another
/// value at `z`) — its sumcheck and every successor are `f'`'s, honest for
/// `f'`; only round 0's openings are `f`'s. The fold values of those openings
/// are `f`'s, so the shift claims of round 0 are false for the successor, and
/// the verifier refuses.
///
/// ★ THE MUTANT: with the shift claims dropped on both sides (the round form
/// without its one new check) the same forgery is ACCEPTED — the out-of-domain
/// point and the later rounds bind the successor to itself, nothing binds it
/// to the committed polynomial's fold. The honest proof verifies under the
/// mutant too, so the mutant is a complete protocol that is not sound.
#[test]
fn a_false_evaluation_is_refused_and_accepted_only_without_the_shift_claims() {
    let n = 13;
    for (first, shrink) in [(Some(4), 3usize), (Some(6), 2), (None, 1)] {
        let cfg = whir(1, first, 4, shrink, n, 40);
        let f = mle(n, 77);
        let z = point(n, 4);
        let (commitment, domain) = commit::<F, H>(&f, &cfg, true).unwrap();
        // f' = f + δ at cube point a: f'(z) = f(z) + δ·eq(z, a).
        let a = 5usize;
        let delta = FE::from(12345u64);
        let mut forged = f.evals().to_vec();
        forged[a] += delta;
        let forged = Mle::new(forged).unwrap();
        let y_forged = forged.evaluate_in(&z).unwrap();
        assert_ne!(
            y_forged,
            f.evaluate_in(&z).unwrap(),
            "a false claim about f"
        );

        let forge = || {
            prove::<F, Ext, _, H>(&forged, &z, &commitment, &domain, &cfg, &mut sponge()).unwrap()
        };
        let check = |proof: &ChainProof<F, Ext>| {
            verify::<F, Ext, _, H>(
                proof,
                &commitment.root(),
                &z,
                y_forged,
                &domain,
                &cfg,
                &mut sponge(),
            )
        };
        let label = format!("{first:?} shrink {shrink}");
        assert!(check(&forge()).is_err(), "{label}: the forgery is refused");
        with(Fault::DropShiftClaims, || {
            assert_eq!(
                check(&forge()),
                Ok(()),
                "{label}: without the shift claims the forgery is accepted"
            );
            let honest = single(&cfg, n, 77);
            check_single_ok(&honest, &cfg);
        });
    }
}

fn check_single_ok(s: &Single, cfg: &ChainConfig) {
    assert_eq!(check(s, &s.proof, cfg), Ok(()));
}

/// Each convention the shift claims hold to is load-bearing: a verifier that
/// takes a query's point in the round's own domain instead of the folded one,
/// a point one squaring short, or every claim weighted by `γ` itself, refuses
/// an honest proof — per polynomial and over a grouped run.
#[test]
fn every_convention_of_a_shift_claim_is_load_bearing() {
    let n = 13;
    let cfg = whir(1, Some(4), 4, 3, n, 40);
    let s = single(&cfg, n, 31);
    check_single_ok(&s, &cfg);
    let mut grouped = fri(1, Some(4), 4, 12, 40);
    grouped.format.group = GroupFold::Indexed;
    let grouped = grouped.with_whir_rounds(3, 40, 12).unwrap();
    stacked_round_trip::<Blake3Whir>(&[12, 12, 11], 12, &grouped, |_| {}).unwrap();
    for fault in [
        Fault::ShiftPointUnfolded,
        Fault::ShiftPointOneSquaringShort,
        Fault::ReuseGammaPower,
    ] {
        with(fault, || {
            assert!(
                check(&s, &s.proof, &cfg).is_err(),
                "{fault:?}: a single chain"
            );
            assert!(
                stacked_round_trip::<Blake3Whir>(&[12, 12, 11], 12, &grouped, |_| {}).is_err(),
                "{fault:?}: a grouped run"
            );
        });
    }
}

/// A later round's opened block, changed in one value, is refused by its
/// tree; so is a round-0 block. The claims are only as good as the openings
/// they come from.
#[test]
fn a_tampered_opening_is_refused_at_every_queried_round() {
    let n = 14;
    let cfg = whir(1, Some(4), 4, 3, n, 40);
    let s = single(&cfg, n, 8);
    for r in 0..s.proof.rounds.len() {
        let mut proof = s.proof.clone();
        let touched = match &mut proof.rounds[r].openings {
            RoundOpenings::Base(p) => {
                p.current[0].values[1] += FE::one();
                true
            }
            RoundOpenings::Extension(p) if !p.current.is_empty() => {
                p.current[0].values[0] += EE::one();
                true
            }
            _ => false,
        };
        assert!(touched, "every round of this chain is queried");
        assert!(
            matches!(
                check(&s, &proof, &cfg),
                Err(Error::OpeningRejected { query: 0 })
            ),
            "round {r}"
        );
    }
}

// ───────────────────────────── obligation 2: the order ───────────────────────

/// A transcript that records each operation's kind, around a real one.
struct Recording<T> {
    inner: T,
    ops: Vec<Op>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Op {
    Fe,
    Bytes(usize),
    SampleFe,
    SampleU64(u64),
}

impl<T: IsTranscript<Ext>> IsTranscript<Ext> for Recording<T> {
    fn append_field_element(&mut self, element: &EE) {
        self.ops.push(Op::Fe);
        self.inner.append_field_element(element);
    }
    fn append_bytes(&mut self, new_bytes: &[u8]) {
        self.ops.push(Op::Bytes(new_bytes.len()));
        self.inner.append_bytes(new_bytes);
    }
    fn state(&self) -> [u8; 32] {
        self.inner.state()
    }
    fn sample_field_element(&mut self) -> EE {
        self.ops.push(Op::SampleFe);
        self.inner.sample_field_element()
    }
    fn sample_u64(&mut self, upper_bound: u64) -> u64 {
        self.ops.push(Op::SampleU64(upper_bound));
        self.inner.sample_u64(upper_bound)
    }
}

/// ★ THE ORDER OF A ROUND, pinned op by op on both sides: after round 0's
/// sumcheck, the successor's root, the out-of-domain point, its answer, the
/// out-of-domain batching challenge, round 0's `Q_0` positions over its
/// blocks, and only then the shift claims' `γ` — then round 1's first
/// sumcheck message. The prover's and the verifier's logs are one log.
/// A verifier that draws the positions before it absorbs the root refuses
/// the honest proof.
#[test]
fn the_order_of_a_round_form_round_is_pinned() {
    let n = 12;
    let cfg = whir(1, Some(4), 4, 3, n, 40);
    let f = mle(n, 2);
    let z = point(n, 2);
    let y = f.evaluate_in(&z).unwrap();
    let (commitment, domain) = commit::<F, H>(&f, &cfg, true).unwrap();
    let mut t = Recording {
        inner: sponge(),
        ops: Vec::new(),
    };
    let proof = prove::<F, Ext, _, H>(&f, &z, &commitment, &domain, &cfg, &mut t).unwrap();
    let prover = t.ops;
    let mut t = Recording {
        inner: sponge(),
        ops: Vec::new(),
    };
    verify::<F, Ext, _, H>(&proof, &commitment.root(), &z, y, &domain, &cfg, &mut t).unwrap();
    assert_eq!(prover, t.ops, "the prover's and the verifier's transcripts");

    let q0 = cfg.round_queries(n)[0];
    let leaves0 = 1u64 << (n + 1 - 4);
    let root = prover
        .iter()
        .position(|op| *op == Op::Bytes(32))
        .expect("the successor's root");
    // Round 0's sumcheck: four rounds of two values and a challenge.
    assert_eq!(prover[..root], [Op::Fe, Op::Fe, Op::SampleFe].repeat(4));
    let mut want = vec![Op::Bytes(32), Op::SampleFe, Op::Fe, Op::SampleFe];
    want.extend(std::iter::repeat_n(Op::SampleU64(leaves0), q0));
    want.push(Op::SampleFe);
    want.push(Op::Fe);
    assert_eq!(prover[root..root + want.len()], want[..]);

    let s = Single {
        z,
        y,
        commitment,
        domain,
        proof,
    };
    with(Fault::PositionsBeforeSuccessor, || {
        assert!(check(&s, &s.proof, &cfg).is_err());
    });
}

// ───────────────────────────── obligation 3: constants ───────────────────────

/// ★ A proof under another shrink, another form, or another target is refused
/// — each side reads its own config, never the proof's.
#[test]
fn a_proof_under_another_round_form_is_refused() {
    let n = 13;
    let configs = [
        fri(1, Some(4), 4, n, 40),
        whir(1, Some(4), 4, 1, n, 40),
        whir(1, Some(4), 4, 2, n, 40),
        whir(1, Some(4), 4, 3, n, 40),
    ];
    let proofs: Vec<Single> = configs.iter().map(|c| single(c, n, 12)).collect();
    for (i, s) in proofs.iter().enumerate() {
        for (j, c) in configs.iter().enumerate() {
            let r = check(s, &s.proof, c);
            if i == j {
                assert_eq!(r, Ok(()), "{i} under its own config");
            } else {
                assert!(r.is_err(), "proof {i} under config {j}");
            }
        }
    }
    // The same shrink with a union of one more round: the later counts move.
    let c = &configs[3];
    let w = match c.format.rounds {
        RoundForm::Whir(w) => w,
        RoundForm::Fri => unreachable!(),
    };
    let wider = ChainConfig {
        format: ChainFormat {
            rounds: RoundForm::Whir(WhirRounds::new(3, 40, w.union_rounds() + 3).unwrap()),
            ..c.format
        },
        ..*c
    };
    assert!(check(&proofs[3], &proofs[3].proof, &wider).is_err());
}

/// ★ ONE QUERY TOO FEW: a proof whose rounds after round 0 query `Q_r − 1`
/// positions (a cheating prover) is refused by count, and a round carrying a
/// successor block is refused by name. THE MUTANT: a verifier that reads a
/// round's count from the proof accepts the short proof.
#[test]
fn a_round_short_of_its_count_is_refused() {
    let n = 14;
    let cfg = whir(1, Some(4), 4, 3, n, 40);
    let short = with(Fault::ProverQueriesShort, || single(&cfg, n, 44));
    let queries = cfg.round_queries(n);
    assert_eq!(opened(&short.proof.rounds[1].openings).0, queries[1] - 1);
    assert_eq!(
        check(&short, &short.proof, &cfg),
        Err(Error::QueryCountMismatch {
            expected: queries[1],
            got: queries[1] - 1
        })
    );
    with(Fault::QueriesFromProof, || {
        assert_eq!(
            check(&short, &short.proof, &cfg),
            Ok(()),
            "the mutant accepts"
        );
    });

    // A successor block where the round form has none.
    let s = single(&cfg, n, 44);
    let mut proof = s.proof.clone();
    match &mut proof.rounds[1].openings {
        RoundOpenings::Extension(p) => {
            let extra = p.current[0].clone();
            p.next.push(extra);
        }
        _ => panic!("round 1 is an extension round"),
    }
    assert_eq!(
        check(&s, &proof, &cfg),
        Err(Error::SuccessorOpened { round: 1 })
    );
    // An opening dropped from an honest proof.
    let mut proof = s.proof.clone();
    match &mut proof.rounds[2].openings {
        RoundOpenings::Extension(p) => {
            p.current.pop();
        }
        _ => panic!("round 2 is an extension round"),
    }
    assert!(matches!(
        check(&s, &proof, &cfg),
        Err(Error::QueryCountMismatch { .. })
    ));
}

/// A grouped run's round 0 under the round form carrying a successor block
/// is refused by the grouped shape check.
#[test]
fn a_grouped_round_zero_with_a_successor_block_is_refused() {
    let mut cfg = fri(1, Some(4), 4, 12, 40);
    cfg.format.group = GroupFold::Indexed;
    let cfg = cfg.with_whir_rounds(3, 40, 12).unwrap();
    let r = stacked_round_trip::<Blake3Whir>(&[12, 12, 11], 12, &cfg, |proof| {
        match &mut proof.polys[0].rounds[0].openings {
            RoundOpenings::BaseGrouped(p) => {
                let extra = CosetOpening {
                    values: vec![EE::zero(); 16],
                    proof: crypto::merkle_tree::proof::Proof {
                        merkle_path: Vec::new(),
                    },
                };
                p.next.push(extra);
            }
            other => panic!("round 0 of a run of three is grouped: {:?}", opened(other)),
        }
    });
    assert!(
        matches!(
            r,
            Err(Refusal::Chain {
                cause: Error::GroupedShape(crate::whir_chain::GroupedShape::SuccessorBlocks { .. }),
                ..
            })
        ),
        "{r:?}"
    );
}

// ───────────────────────────── obligation 4: the final weight ────────────────

/// The final weight sums every out-of-domain claim and every shift claim:
/// leaving either out refuses an honest proof.
#[test]
fn the_final_weight_takes_every_claim() {
    let n = 13;
    let cfg = whir(1, Some(4), 4, 3, n, 40);
    let s = single(&cfg, n, 61);
    check_single_ok(&s, &cfg);
    for fault in [Fault::ShiftClaimsNotInWeight, Fault::OodNotInWeight] {
        with(fault, || {
            assert_eq!(
                check(&s, &s.proof, &cfg),
                Err(Error::EvaluationMismatch),
                "{fault:?}"
            );
        });
    }
}

/// ★ KAT: a round-form proof's bytes, pinned (shrink 2, first fold 4, a
/// `2^12` polynomial, keccak trees, cap 2). Any change to the order, the
/// points, the powers or the counts moves it.
#[test]
fn a_round_form_proof_is_pinned() {
    let n = 12;
    let mut cfg = whir(1, Some(4), 4, 2, n, 40);
    cfg.format.cap = CapPolicy::Fixed(2);
    let s = single(&cfg, n, 1);
    check_single_ok(&s, &cfg);
    let mut h = crypto::hash::blake3::Blake3Chain::with_rounds(
        crypto::hash::blake3::BLAKE3_STANDARD_ROUNDS,
    );
    h.update(&s.commitment.root());
    h.update(
        rkyv::to_bytes::<rkyv::rancor::Error>(&s.proof)
            .unwrap()
            .as_slice(),
    );
    let digest: String = h
        .finalize_digest()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    println!("ROUND FORM KAT {digest}");
    assert_eq!(
        digest,
        "15a6f6b57f2125b070ecf3ae55438c676732ad0812b8fa50468477eab6b574ca"
    );
}

// ───────────────────────────── obligation 5: proven bits ─────────────────────

/// BCHKS25 Theorem 4.6 (list correlated agreement up to the Johnson radius)
/// bounds the exceptional scalars for a binary fold (a line, so M = 1).
/// The theorem's rate is the degree divided by the post-fold domain size.
fn fold_exceptions(domain: f64, degree: f64, agreement: f64, slack_factor: f64) -> f64 {
    if degree == 0.0 {
        // For a constant code, two distinct coordinate tuples can agree
        // after projection for at most one scalar per pair.
        return domain * (domain - 1.0) / 2.0;
    }
    let rate = degree / domain;
    let root_rate = rate.sqrt();
    let gamma = 1.0 - agreement;
    let eta = agreement - root_rate;
    let m = (root_rate / (slack_factor * eta)).ceil().max(3.0) + 0.5;
    (2.0 * m.powi(5) + 3.0 * m * gamma * rate) * domain / (3.0 * rate * root_rate) + m / root_rate
}

/// Minimum round-by-round soundness, in bits. Each round fits one slack for
/// its folds, queries, out-of-domain test and claim batching. The scan only
/// chooses a bound to evaluate. Query counts still come from the config.
fn per_round_floor(cfg: &ChainConfig, n: usize, index: usize, slack_factor: f64) -> f64 {
    let field_size = (math::field::goldilocks::GOLDILOCKS_PRIME as f64).powi(3);
    let schedule = cfg.schedule(n);
    let queries = cfg.round_queries(n);
    let domain_logs = cfg.round_domain_logs(n);
    let last = cfg.final_round(n).map_or(schedule.len() - 1, |(r, _)| r);
    let mut vars = n;
    let mut weakest = f64::INFINITY;
    for round in 0..=last {
        let index = if round == 0 { index } else { 0 };
        let root_rate = 2f64.powf(-((domain_logs[round] - vars) as f64) / 2.0);
        let fold_domains: Vec<_> = (1..=schedule[round] + index)
            .map(|fold| {
                let domain = (1u64 << (domain_logs[round] + index - fold)) as f64;
                let degree = ((1u64 << (vars + index - fold)) - 1) as f64;
                (domain, degree)
            })
            .collect();
        let best_error = (12..=1000)
            .map(|denominator| {
                let eta = 1.0 / f64::from(denominator);
                let agreement = root_rate + eta;
                let list_size = (1.0 / (2.0 * eta * root_rate)).floor();
                let fold = fold_domains
                    .iter()
                    .map(|&(domain, degree)| {
                        fold_exceptions(domain, degree, agreement, slack_factor)
                    })
                    .fold(0.0, f64::max);
                let fold_error = (fold + 3.0 * list_size) / field_size;
                let query_error =
                    agreement.powf(queries[round] as f64) * 2f64.powi(-i32::from(cfg.grind.query));
                let mut error = fold_error.max(query_error);
                if round > 0 {
                    let ood = (1u64 << vars) as f64 * list_size.powi(2) / (2.0 * field_size);
                    let batching = list_size * (queries[round - 1] + 2) as f64 / field_size;
                    error = error.max(ood).max(batching);
                }
                error
            })
            .fold(f64::INFINITY, f64::min);
        weakest = weakest.min(-best_error.log2());
        vars -= schedule[round];
    }
    weakest
}

const MAX_STACK_VARS: usize = crate::whir_chain::StackVars::WIDEST;
const LIST_THEOREM_SLACK_FACTOR: f64 = 1.0;
const SHIPPED_FLOOR: f64 = 129.057;

fn production(lb: usize, k0: usize, shrink: Option<usize>, g: u8, tallest: usize) -> ChainConfig {
    let mut cfg = ChainConfig::with_security_folds(
        lb,
        4,
        folds(Some(k0)),
        tallest,
        128,
        GrindBits::query_only(g),
    );
    cfg.format.final_poly = FinalPoly::vars(9).unwrap();
    match shrink {
        Some(s) => cfg.with_whir_rounds(s, 128, tallest).unwrap(),
        None => cfg,
    }
}

fn matches_floor(bits: f64, expected: f64) -> bool {
    (bits - expected).abs() < 0.0005
}

/// ★ The production-shaped config (first fold 6, then 4, the round form over
/// chains of at most 27 variables) runs seven rounds at 27 and at 28 to 30,
/// so the union bound alone admits those taller chains under counts derived
/// for 27. The chain's own guard refuses them by height; the bound changes
/// neither the fold word nor the program identity (it adds a refusal, no
/// count), and parameters built without it keep the union check alone.
#[test]
fn a_chain_taller_than_the_bound_its_counts_were_derived_for_is_refused() {
    use crate::whir_chain::check_round_form_union;
    let cfg = production(1, 6, Some(3), 18, 27);
    let RoundForm::Whir(w) = cfg.format.rounds else {
        panic!("the round form")
    };
    assert_eq!(w.max_vars(), Some(27));
    for n in [1, 12, 26, 27] {
        assert_eq!(check_round_form_union(&cfg, n), Ok(()), "{n}");
    }
    for n in 28..=30 {
        assert_eq!(
            cfg.rounds(n),
            cfg.rounds(27),
            "{n}: the union alone admits it"
        );
        assert_eq!(
            check_round_form_union(&cfg, n),
            Err(Error::RoundFormHeight {
                num_vars: n,
                max: 27
            }),
            "{n}"
        );
    }
    // One round more: the union check still answers first.
    assert!(matches!(
        check_round_form_union(&cfg, 31),
        Err(Error::RoundFormUnion { .. })
    ));
    let unbounded_rounds =
        WhirRounds::new(w.shrink(), w.security_bits(), w.union_rounds()).expect("parameters");
    let unbounded = ChainConfig {
        format: ChainFormat {
            rounds: RoundForm::Whir(unbounded_rounds),
            ..cfg.format
        },
        ..cfg
    };
    assert_eq!(unbounded.fold_word(), cfg.fold_word());
    assert_eq!(unbounded_rounds.max_vars(), None);
    assert_eq!(unbounded_rounds.identity_bytes(), w.identity_bytes());
    assert_eq!(check_round_form_union(&unbounded, 30), Ok(()));
}

#[test]
fn every_production_chain_shape_keeps_the_per_round_floor() {
    // Base uses the maximum stack height for its query union bound. Inner
    // and last levels derive it from the tallest stack actually in the level.
    let cases = [
        ("FRI, first6", 1, 6, None, true, false, SHIPPED_FLOOR),
        ("base", 1, 6, Some(3), true, false, SHIPPED_FLOOR),
        ("blowup 4, first6", 2, 6, Some(3), true, false, 129.450),
        ("blowup 4, first4", 2, 4, Some(3), true, false, 129.450),
        (
            "blowup 2, first4",
            1,
            4,
            Some(3),
            true,
            false,
            SHIPPED_FLOOR,
        ),
        ("inner", 1, 6, Some(3), false, true, SHIPPED_FLOOR),
        ("inner, first4", 1, 4, Some(3), false, true, SHIPPED_FLOOR),
        ("last, blowup 4", 2, 4, Some(2), true, true, 129.450),
        ("last, blowup 8", 3, 4, Some(2), true, true, 129.546),
        ("last, blowup 16", 4, 4, Some(2), true, true, 129.677),
    ];
    let mut floor = f64::INFINITY;
    for (label, lb, first, shrink, final_poly, level, expected) in cases {
        let mut case_floor = f64::INFINITY;
        let min_tallest = if level { 1 } else { MAX_STACK_VARS };
        for tallest in min_tallest..=MAX_STACK_VARS {
            let mut cfg = production(lb, first, shrink, 18, tallest);
            if !final_poly {
                cfg.format.final_poly = FinalPoly::Off;
            }
            for n in 1..=tallest {
                for polys in 1..=crate::whir_chain::MAX_INDEX_POLYS {
                    let index = crate::whir_chain::index_vars(polys);
                    let two_adicity = <F as math::field::traits::IsFFTField>::TWO_ADICITY as usize;
                    if crate::whir_chain::check_index_domain(n, index, lb, two_adicity).is_err() {
                        continue;
                    }
                    let bits = per_round_floor(&cfg, n, index, LIST_THEOREM_SLACK_FACTOR);
                    assert!(
                        bits >= 129.05,
                        "{label}, {n} vars, {polys} polys, tallest {tallest}: {bits:.6}"
                    );
                    case_floor = case_floor.min(bits);
                }
            }
        }
        assert!(
            matches_floor(case_floor, expected),
            "{label}: {case_floor:.6} vs {expected:.3}"
        );
        println!("{label}: {case_floor:.6} bits per round");
        floor = floor.min(case_floor);
    }
    assert!(matches_floor(floor, SHIPPED_FLOOR), "{floor:.6}");
}

/// Pin every query count, including the last query round when the chain has
/// no final polynomial.
#[test]
fn the_round_form_without_a_final_polynomial_keeps_its_query_counts() {
    let cases = [
        (6, [229, 57, 46, 39, 33, 29, 26]),
        (4, [229, 114, 76, 57, 46, 39, 33]),
    ];
    for (first, counts) in cases {
        let mut cfg = production(1, first, Some(3), 18, MAX_STACK_VARS);
        cfg.format.final_poly = FinalPoly::Off;
        assert_eq!(cfg.final_round(MAX_STACK_VARS), None);
        assert_eq!(cfg.round_queries(MAX_STACK_VARS), counts);
    }
}

#[test]
fn the_per_round_floor_detects_the_ordinary_agreement_factor_and_a_missing_query() {
    let mut cfg = production(1, 6, Some(3), 18, MAX_STACK_VARS);
    let index = crate::whir_chain::index_vars(4);
    let ordinary = per_round_floor(&cfg, MAX_STACK_VARS, index, 2.0);
    assert!(matches_floor(ordinary, 130.430), "{ordinary:.6}");
    assert!(!matches_floor(ordinary, SHIPPED_FLOOR), "{ordinary:.6}");

    cfg.num_queries -= 1;
    let fewer_queries = per_round_floor(&cfg, MAX_STACK_VARS, index, LIST_THEOREM_SLACK_FACTOR);
    assert!(matches_floor(fewer_queries, 128.740), "{fewer_queries:.6}");
    assert!(
        !matches_floor(fewer_queries, SHIPPED_FLOOR),
        "{fewer_queries:.6}"
    );
}

#[test]
fn a_rate_that_ignores_the_shrink_drops_a_round_below_the_target() {
    let cfg = production(1, 4, Some(3), 18, MAX_STACK_VARS);
    let worst = with(Fault::RateIgnoresShrink, || {
        per_round_floor(&cfg, MAX_STACK_VARS, 2, LIST_THEOREM_SLACK_FACTOR)
    });
    assert!(worst < 128.0, "{worst}");
}

// ───────────────────────────── the round form's grinds and OOD domain ────────

/// ★ A ROUND-FORM ROUND CHECKS ITS NONCES' WORK. Under nonzero grinds (5
/// out-of-domain bits, 6 query bits) an honest proof verifies; a prover that
/// skips the work at the round form's rounds — its out-of-domain nonces alone,
/// or its query nonces alone — is refused by that grind's bits; THE MUTANT, a
/// verifier that absorbs those nonces unchecked, accepts either cheat. A nonce
/// changed in an honest proof is refused too.
#[test]
fn a_round_form_round_checks_its_nonces_work() {
    let n = 13;
    let grind = GrindBits {
        folding: 0,
        ood: 5,
        query: 6,
    };
    let cfg = ChainConfig::with_security_folds(1, 4, folds(Some(4)), n, 40, grind)
        .with_whir_rounds(3, 40, n)
        .unwrap();
    check_round_form(&cfg).unwrap();
    let s = single(&cfg, n, 17);
    check_single_ok(&s, &cfg);
    let rounds = s.proof.rounds.len();
    assert!(rounds >= 3, "two rounds that commit a successor at least");
    for (fault, bits) in [
        (Fault::SpoilRoundFormOodNonces, 5u8),
        (Fault::SpoilRoundFormQueryNonces, 6),
    ] {
        let cheat = with(fault, || single(&cfg, n, 17));
        assert_eq!(
            check(&cheat, &cheat.proof, &cfg),
            Err(Error::GrindingRejected { bits }),
            "{fault:?}"
        );
        with(Fault::RoundFormNonceUnchecked, || {
            assert_eq!(
                check(&cheat, &cheat.proof, &cfg),
                Ok(()),
                "{fault:?}: the mutant accepts"
            );
        });
    }
    // An honest proof with one round-form nonce moved: refused at that round
    // (a moved nonce fails the work but for a chance of 2^-bits; one of the
    // first sixteen candidates past it fails).
    for r in 0..rounds - 1 {
        for slot in ["ood", "query"] {
            let refused = (1u64..=16).any(|d| {
                let mut proof = s.proof.clone();
                match slot {
                    "ood" => proof.rounds[r].nonces.ood ^= d,
                    _ => proof.rounds[r].nonces.query ^= d,
                }
                matches!(check(&s, &proof, &cfg), Err(Error::GrindingRejected { .. }))
            });
            assert!(refused, "round {r} {slot}");
        }
    }
}

/// ★ A chain that runs more rounds than its config's union bound is refused
/// on both sides: a config sized for chains of 8 variables proves no chain
/// of 13, and reads no proof of one (its counts would be charged too few
/// rounds).
#[test]
fn a_chain_past_the_union_bound_is_refused() {
    let small = whir(1, Some(4), 4, 3, 8, 40);
    check_round_form(&small).unwrap();
    let n = 13;
    let w = match small.format.rounds {
        RoundForm::Whir(w) => w,
        RoundForm::Fri => unreachable!(),
    };
    assert!(small.rounds(n) > w.union_rounds());
    let f = mle(n, 3);
    let z = point(n, 3);
    let (commitment, domain) = commit::<F, H>(&f, &small, true).unwrap();
    assert!(matches!(
        prove::<F, Ext, _, H>(&f, &z, &commitment, &domain, &small, &mut sponge()),
        Err(Error::RoundFormUnion { .. })
    ));
    let sized = whir(1, Some(4), 4, 3, n, 40);
    let s = single(&sized, n, 3);
    check_single_ok(&s, &sized);
    assert!(matches!(
        check(&s, &s.proof, &small),
        Err(Error::RoundFormUnion { .. })
    ));
}

/// A transcript that hands out `forced` at its `at`-th field-element draw and
/// the inner transcript's draws otherwise (the inner one still draws).
struct Forced<T> {
    inner: T,
    draws: usize,
    at: usize,
    forced: EE,
}

impl<T: IsTranscript<Ext>> IsTranscript<Ext> for Forced<T> {
    fn append_field_element(&mut self, element: &EE) {
        self.inner.append_field_element(element);
    }
    fn append_bytes(&mut self, new_bytes: &[u8]) {
        self.inner.append_bytes(new_bytes);
    }
    fn state(&self) -> [u8; 32] {
        self.inner.state()
    }
    fn sample_field_element(&mut self) -> EE {
        let drawn = self.inner.sample_field_element();
        self.draws += 1;
        if self.draws == self.at {
            self.forced
        } else {
            drawn
        }
    }
    fn sample_u64(&mut self, upper_bound: u64) -> u64 {
        self.inner.sample_u64(upper_bound)
    }
}

/// ★ The out-of-domain point is checked against the SUCCESSOR's domain, the
/// larger one under the round form (round `r`'s domain squared `shrink`
/// times, not `k` times): a verifier whose draw lands on a point of the
/// successor's domain that the folded domain does not hold refuses it as in
/// the domain. THE MUTANT: checked against the folded domain, the same point
/// passes that check (and the proof fails later, for another cause).
#[test]
fn the_out_of_domain_point_is_kept_off_the_successors_domain() {
    let n = 12;
    let cfg = whir(1, Some(4), 4, 3, n, 40);
    let s = single(&cfg, n, 2);
    check_single_ok(&s, &cfg);
    // Round 0's domain is 2^(n+1); its successor's 2^(n+1−3), its folded
    // domain 2^(n+1−4). The successor's generator lies off the folded domain.
    let successor = Domain::<F>::new(n + 1 - 3).unwrap();
    let z = successor.generator().to_extension::<Ext>();
    let mut folded_power = z;
    for _ in 0..(n + 1 - 4) {
        folded_power = folded_power.square();
    }
    assert_ne!(folded_power, EE::one(), "not in the folded domain");
    // Round 0's out-of-domain point is the fifth draw: four sumcheck
    // challenges first (`the_order_of_a_round_form_round_is_pinned`).
    let rigged = |s: &Single| {
        verify::<F, Ext, _, H>(
            &s.proof,
            &s.commitment.root(),
            &s.z,
            s.y,
            &s.domain,
            &cfg,
            &mut Forced {
                inner: sponge(),
                draws: 0,
                at: 5,
                forced: z,
            },
        )
    };
    assert_eq!(rigged(&s), Err(Error::OodPointInDomain));
    with(Fault::OodAgainstFoldedDomain, || {
        let r = rigged(&s);
        assert!(
            r.is_err() && r != Err(Error::OodPointInDomain),
            "the mutant passes the point: {r:?}"
        );
    });
}

// ───────────────────────────── caps by Q ─────────────────────────────────────

/// ★ CAPS BY Q, the counts: `cap_paid_by` is `⌈log2 Q⌉` levels, and at the
/// production shape (blowup 2, first fold 4, shrink 3, a `2^27` stack, 18
/// query-grind bits, cap 8) each tree's cap
/// is the design model's compression optimum, 8 · 7 · 7 · 6 · 6 over the
/// queried rounds — against 8 at every tree without it. Round 0's is today's
/// 8. The fold word differs by exactly [`FOLD_WORD_WHIR_CAPS_BY_Q`].
#[test]
fn caps_by_q_hold_each_tree_to_what_its_openings_pay_for() {
    use crate::whir_chain::{FOLD_WORD_WHIR_CAPS_BY_Q, cap_paid_by};
    for (q, want) in [
        (0usize, 0usize),
        (1, 0),
        (2, 1),
        (3, 2),
        (4, 2),
        (5, 3),
        (229, 8),
    ] {
        assert_eq!(cap_paid_by(q), want, "Q {q}");
    }
    assert_eq!(cap_paid_by(256), 8);
    assert_eq!(cap_paid_by(257), 9);

    let mut plain = production(1, 4, Some(3), 18, MAX_STACK_VARS);
    plain.format.cap = CapPolicy::Fixed(8);
    let by_q = plain.with_caps_by_queries().expect("a round-form config");
    check_round_form(&by_q).unwrap();
    assert_eq!(
        by_q.fold_word(),
        plain.fold_word() | FOLD_WORD_WHIR_CAPS_BY_Q
    );
    assert_ne!(by_q.fold_word(), plain.fold_word());
    let (final_r, _) = by_q.final_round(27).expect("a final round");
    let queried = final_r + 1;
    assert_eq!(&by_q.round_queries(27)[..queried], &[229, 114, 76, 57, 46]);
    assert_eq!(&by_q.tree_caps(27)[..queried], &[8, 7, 7, 6, 6]);
    assert_eq!(&plain.tree_caps(27)[..queried], &[8, 8, 8, 8, 8]);
    // The policy stays the ceiling: a lower fixed cap is never raised.
    let mut low = by_q;
    low.format.cap = CapPolicy::Fixed(6);
    assert_eq!(&low.tree_caps(27)[..queried], &[6, 6, 6, 6, 6]);
    // The FRI-style form has no caps by Q.
    assert!(fri(1, Some(4), 4, 27, 128).with_caps_by_queries().is_none());
}

/// ★ A proof under caps by Q verifies, carries each tree's cap at its own
/// height, and is refused under the same round form without caps by Q (and
/// the other way round). THE MUTANT: a verifier that takes the policy's caps
/// ([`Fault::CapsIgnoreQueries`]) refuses the honest proof — the rule is load-
/// bearing on the verifier's side.
#[test]
fn a_proof_under_caps_by_q_is_refused_without_them() {
    let n = 14;
    let mut plain = whir(1, Some(4), 4, 3, n, 48);
    plain.format.cap = CapPolicy::Fixed(8);
    let by_q = plain.with_caps_by_queries().unwrap();
    let caps = by_q.tree_caps(n);
    let plain_caps = plain.tree_caps(n);
    assert_ne!(caps, plain_caps, "the shape moves at least one cap");
    let s_q = single(&by_q, n, 71);
    let s_plain = single(&plain, n, 71);
    check_single_ok(&s_q, &by_q);
    check_single_ok(&s_plain, &plain);
    assert!(
        check(&s_q, &s_q.proof, &plain).is_err(),
        "caps by Q under plain"
    );
    assert!(
        check(&s_plain, &s_plain.proof, &by_q).is_err(),
        "plain under caps by Q"
    );
    with(Fault::CapsIgnoreQueries, || {
        assert!(
            check(&s_q, &s_q.proof, &by_q).is_err(),
            "the mutant refuses"
        );
    });
    // A grouped run of BLAKE3 trees in the coset order, one joint tree a run.
    let mut grouped = fri(1, Some(4), 4, 12, 40);
    grouped.format.group = GroupFold::Indexed;
    grouped.format.leaves = LeafOrder::Coset;
    grouped.format.round0 = Round0Trees::One;
    grouped.format.cap = CapPolicy::Fixed(8);
    let grouped = grouped
        .with_whir_rounds(3, 40, 12)
        .unwrap()
        .with_caps_by_queries()
        .unwrap();
    stacked_round_trip::<Blake3Whir>(&[12, 12, 11, 12], 12, &grouped, |_| {}).unwrap();
}

// ───────────────────────────── the card ──────────────────────────────────────

/// Runs `f` with every WHIR commit, re-encode, fold and opening declined by
/// the card: the host arm of a card parity test, in the same binary.
#[cfg(feature = "cuda")]
fn on_the_host<R>(f: impl FnOnce() -> R) -> R {
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            crate::gpu::force_host_whir_commit(false);
            crate::gpu::force_shared_open_declined(false);
        }
    }
    crate::gpu::force_host_whir_commit(true);
    crate::gpu::force_shared_open_declined(true);
    let _restore = Restore;
    f()
}

/// A value's rkyv bytes.
#[cfg(feature = "cuda")]
macro_rules! bytes {
    ($value:expr) => {
        rkyv::to_bytes::<rkyv::rancor::Error>($value)
            .unwrap()
            .to_vec()
    };
}

/// Commits, proves and verifies a stack under `cfg`, returning the proof's
/// bytes.
#[cfg(feature = "cuda")]
fn stacked_bytes<B: WhirHash>(heights: &[usize], n_stack: usize, cfg: &ChainConfig) -> Vec<u8> {
    let mut out = Vec::new();
    stacked_round_trip::<B>(heights, n_stack, cfg, |proof| out = bytes!(&*proof))
        .expect("the proof verifies");
    out
}

/// ★★ A ROUND-FORM PROOF ON THE CARD IS THE HOST'S, BYTE FOR BYTE: a chain
/// over a `2^16` polynomial (keccak trees, first fold 4, shrink 3) and a
/// grouped stack of `2^16` polynomials (7-round BLAKE3, the coset leaf order,
/// one joint round-0 tree a run, a final polynomial, shrink 2 and 3) proved
/// with the commits, the openings, the successors' encodes and the shift
/// claims' weights on the card, and again with the card declining all of it.
/// The card arm encoded every round-form successor there (none on the host)
/// and added the claims in batches; both proofs verify. Box tier: one
/// `#[test]`, since the arms switch process-wide overrides.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a card; box tier"]
fn a_round_form_proof_on_the_card_is_the_hosts_byte_for_byte() {
    let n = 16;
    let cfg = whir(1, Some(4), 4, 3, n, 48);
    let host = on_the_host(|| single(&cfg, n, 3));
    check_single_ok(&host, &cfg);
    crate::gpu::reset_call_counters();
    let card = single(&cfg, n, 3);
    assert!(
        card.commitment.codeword().on_device(),
        "the card took the commit"
    );
    let successors = cfg.rounds(n) as u64 - 1;
    assert_eq!(
        crate::gpu::round_form_host_encodes(),
        0,
        "no successor on the host"
    );
    assert_eq!(
        crate::gpu::encoded_successors(),
        successors,
        "every successor on the card"
    );
    assert_eq!(
        crate::gpu::shift_claim_batches(),
        successors,
        "one batch a successor"
    );
    check_single_ok(&card, &cfg);
    assert_eq!(bytes!(&card.proof), bytes!(&host.proof), "a single chain");
    assert_eq!(card.commitment.root(), host.commitment.root());

    let heights = [16usize, 16, 15, 16, 14, 16, 16];
    for shrink in [2usize, 3] {
        let mut stack = fri(1, Some(4), 4, 16, 48);
        stack.format.group = GroupFold::Indexed;
        stack.format.leaves = LeafOrder::Coset;
        stack.format.round0 = Round0Trees::One;
        stack.format.final_poly = FinalPoly::vars(5).unwrap();
        stack.format.cap = CapPolicy::Fixed(3);
        let stack = stack.with_whir_rounds(shrink, 48, 16).unwrap();
        let host = on_the_host(|| stacked_bytes::<Blake3Whir>(&heights, 16, &stack));
        crate::gpu::reset_call_counters();
        let card = stacked_bytes::<Blake3Whir>(&heights, 16, &stack);
        assert_eq!(crate::gpu::round_form_host_encodes(), 0, "shrink {shrink}");
        assert!(crate::gpu::shift_claim_batches() > 0, "shrink {shrink}");
        assert_eq!(card, host, "a grouped stack at shrink {shrink}");
    }
}
