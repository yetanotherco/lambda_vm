//! Gates for the batched argue's leg (D-BATCH B-4a), against REAL batched
//! argues from the host reference (`stark::multilinear_table::batched`).
//!
//! Three tables of different heights — two with a shifted read (so a claim
//! reduction), one without — argued in one bin and in several, the leg run
//! over the proof values, and its verdict compared with the host's
//! `verify_argue`, under the BLAKE3 transcript. The closed form is gated on
//! the BLAKE3 compressions against `batched_argue_cost`. Under BLAKE2b-320 the
//! module builds for its port tests (the hints and the ladders read no hash);
//! the tests that run the leg on the BLAKE3 host's draws are ignored there.
#![allow(
    clippy::type_complexity,
    reason = "route-2 PoC: tuple shapes kept as written"
)]

use crypto::fiat_shamir::default_transcript::DefaultTranscript;
use crypto::fiat_shamir::is_transcript::IsTranscript;
use crypto::fiat_shamir::transcript_hash::Blake3StdTranscriptHash;
use multilinear::whir_chain::{ArgueFormat, GkrLadder, GkrPack};
use stark::constraints::builder::{ConstraintBuilder, ConstraintSet, RowDomain};
use stark::lookup::{
    AirWithBuses, AuxiliaryTraceBuildData, BusInteraction, Multiplicity,
    NullBoundaryConstraintBuilder, Packing,
};
use stark::multilinear_air::Uniforms;
use stark::multilinear_logup::{InteractionShape, interaction_shapes};
use stark::multilinear_table::batched::{
    BatchedArgue, ProverFaults, VerifierChecks, Where, prove_argue, verify_argue,
};
use stark::multilinear_table::{
    ArguePlan, ArgueShape, CommittedTable, TableLayout, argue_plan, argue_plan_packed,
};
use stark::traits::AIR;

use crate::tables::types::{FE, FEE};

use super::builder::{Ext, LfmBuilder};
use super::compiler::{LfmProgram, compile};
use super::executor::execute;
use super::validator::validate;
use super::whir_batch::{
    BatchedArgueWires, LadderStepWires, batched_argue_cost, emit_batched_argue,
};
use super::whir_bus::alpha_powers_read;
use super::whir_reduce::ReduceWires;
use super::whir_table::TableShape;
use super::whir_transcript::{SpongeEntry, WhirTranscript};
use super::word::{LfmWord, ext_word, word_as_ext};

type F = crate::tables::types::GoldilocksField;
type E = crate::tables::types::GoldilocksExtension;
type HostTranscript = DefaultTranscript<E, Blake3StdTranscriptHash>;

/// One `Public` instruction per published value.
const PUBLISH_ROW: usize = 1;

fn pseudo(seed: u64, count: usize) -> Vec<FEE> {
    let mut state = seed | 1;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        FE::from(state >> 2)
    };
    (0..count)
        .map(|_| crate::tables::types::fee3([next(), next(), next()]))
        .collect()
}

/// `c = a·b`, `d = a + b` on every row and — when `shifted` — `next(a) = a + 1`
/// off the last row: a public selector and a shifted read.
struct Rules {
    shifted: bool,
}

const COLUMNS: usize = 4;

impl ConstraintSet<F, E> for Rules {
    fn max_degree(&self) -> usize {
        2
    }

    fn eval<B: ConstraintBuilder<F, E>>(&self, b: &mut B) {
        let a = b.main(0, 0);
        let y = b.main(0, 1);
        let c = b.main(0, 2);
        b.emit_base(0, a * y - c);
        let a = b.main(0, 0);
        let y = b.main(0, 1);
        let d = b.main(0, 3);
        b.emit_base(1, a + y - d);
        if self.shifted {
            let one = b.one();
            let next = b.main(1, 0);
            let here = b.main(0, 0);
            b.emit_base_rows(2, RowDomain::except_last(1), next - here - one);
        }
    }
}

fn buses() -> Vec<BusInteraction> {
    vec![
        BusInteraction::sender(
            0u64,
            Multiplicity::Column(1),
            Packing::Direct.columns(&[0, 2]),
        ),
        BusInteraction::receiver(
            0u64,
            Multiplicity::Column(1),
            Packing::Direct.columns(&[0, 3]),
        ),
    ]
}

fn columns(num_vars: usize) -> Vec<Vec<FE>> {
    let rows = 1usize << num_vars;
    let b = 7u64;
    vec![
        (0..rows).map(|i| FE::from(i as u64)).collect(),
        (0..rows).map(|_| FE::from(b)).collect(),
        (0..rows).map(|i| FE::from(i as u64 * b)).collect(),
        (0..rows).map(|i| FE::from(i as u64 + b)).collect(),
    ]
}

type Air = AirWithBuses<F, E, NullBoundaryConstraintBuilder, (), Rules>;

fn air(shifted: bool) -> Air {
    air_with(shifted, buses())
}

/// An unshifted table with `m` interactions, each `(a, c)` sent on its own
/// bus: enough of them for the GKR packing to cut. Its bus does not balance,
/// which the leg does not check (the caller's, as the host's).
fn fan(m: usize) -> Air {
    let interactions = (0..m)
        .map(|i| {
            BusInteraction::sender(
                10 + i as u64,
                Multiplicity::Column(1),
                Packing::Direct.columns(&[0, 2]),
            )
        })
        .collect();
    air_with(false, interactions)
}

fn air_with(shifted: bool, interactions: Vec<BusInteraction>) -> Air {
    AirWithBuses::new(
        COLUMNS,
        AuxiliaryTraceBuildData { interactions },
        &stark::proof::options::GoldilocksCubicProofOptions::with_params(4, 128, 20)
            .expect("valid options"),
        1,
        Rules { shifted },
    )
}

fn challenges() -> (FEE, FEE, FEE) {
    let drawn = pseudo(0xBA7C4, 3);
    (drawn[0], drawn[1], drawn[2])
}

/// The fixture: `(air, num_vars)` per table, and how its argue lays them
/// into trees.
struct Fixture {
    airs: Vec<(Air, usize)>,
    pack: GkrPack,
    ladder: GkrLadder,
}

/// The packed fixture's price: every fan below is cut.
const PACKED: GkrPack = GkrPack::Chunks { tree_log_cells: 2 };

impl Fixture {
    /// A shifted table of 2^3 rows, an unshifted one of 2^4, a shifted one of
    /// 2^5: every table shorter than another but the last.
    fn new() -> Self {
        Self {
            airs: vec![(air(true), 3), (air(false), 4), (air(true), 5)],
            pack: GkrPack::Off,
            ladder: GkrLadder::Single,
        }
    }

    /// This fixture with its ladders stepped per `ladder`.
    fn on(self, ladder: GkrLadder) -> Self {
        Self { ladder, ..self }
    }

    /// [`Self::new`]'s tables with three fans between them, packed at
    /// [`PACKED`]: FAN(5) and FAN(9) at 2^3 rows in chunks of two slots (the
    /// last of each one interaction, padded to its slots), FAN(7) at 2^5 in
    /// seven chunks of one, each with all-padding chunks after its last.
    fn packed() -> Self {
        Self {
            airs: vec![
                (air(true), 3),
                (fan(5), 3),
                (air(false), 4),
                (fan(9), 3),
                (fan(7), 5),
                (air(true), 5),
            ],
            pack: PACKED,
            ladder: GkrLadder::Single,
        }
    }

    fn layouts(&self) -> Vec<TableLayout<'_, F, E>> {
        self.airs
            .iter()
            .map(|(air, n)| {
                TableLayout::<F, E>::new(
                    air.constraint_program(),
                    air.constraints_meta(),
                    air.bus_interactions(),
                    COLUMNS,
                    *n,
                    Uniforms::default(),
                )
                .expect("the table lays out")
            })
            .collect()
    }

    fn buses(&self, layouts: &[TableLayout<'_, F, E>]) -> Vec<Vec<InteractionShape<E>>> {
        self.airs
            .iter()
            .zip(layouts)
            .map(|((air, _), layout)| {
                let slots = layout.slot_of().to_vec();
                interaction_shapes(air.bus_interactions(), COLUMNS, |column| {
                    slots
                        .get(column)
                        .copied()
                        .ok_or(multilinear::Error::UnknownPolynomial {
                            index: column,
                            len: slots.len(),
                        })
                })
                .expect("the bus probes")
            })
            .collect()
    }

    fn argue(&self, cap: u8) -> BatchedArgue<E> {
        let tables: Vec<CommittedTable<'_, F, E>> = self
            .airs
            .iter()
            .enumerate()
            .map(|(t, (air, n))| {
                let mut cols = columns(*n);
                if t == 1 && VIOLATE_TABLE_1.with(std::cell::Cell::get) {
                    cols[2][1] += FE::one();
                }
                CommittedTable::<F, E>::new(
                    air.constraint_program(),
                    air.constraints_meta(),
                    air.bus_interactions(),
                    COLUMNS,
                    *n,
                    Uniforms::default(),
                    move |col| cols[col as usize].clone(),
                )
                .expect("the table lays out")
            })
            .collect();
        let (z, alpha, beta) = challenges();
        let mut prover = HostTranscript::new(&[]);
        prove_argue(
            &tables,
            &z,
            &alpha,
            &beta,
            cap,
            self.pack,
            self.ladder,
            &mut prover,
            ARGUE_FAULTS.with(std::cell::Cell::get),
            Where::Host,
        )
        .expect("the tables argue")
        .0
    }
}

fn plan_packed(layouts: &[TableLayout<'_, F, E>], cap: u8, pack: GkrPack) -> ArguePlan {
    let shapes: Vec<ArgueShape> = layouts
        .iter()
        .map(|l| ArgueShape::of(&l.statement()))
        .collect();
    let plan = argue_plan_packed(&shapes, cap, pack);
    if pack == GkrPack::Off {
        assert_eq!(plan, argue_plan(&shapes, cap), "Off plans today's bins");
    }
    plan
}

fn alpha_ladder(buses: &[Vec<InteractionShape<E>>], alpha: FEE) -> Vec<FEE> {
    let count = buses
        .iter()
        .map(|b| alpha_powers_read(b))
        .max()
        .unwrap_or(0);
    let mut powers = Vec::with_capacity(count);
    let mut power = FEE::one();
    for _ in 0..count {
        powers.push(power);
        power *= alpha;
    }
    powers
}

/// Every value the program hints, in the order [`batched_program`] takes them.
fn flatten(argue: &BatchedArgue<E>, z: FEE, alpha_powers: &[FEE], beta: FEE) -> Vec<FEE> {
    let mut values = vec![z];
    values.extend_from_slice(alpha_powers);
    values.push(beta);
    for (p, q) in &argue.bus_outputs {
        values.extend([*p, *q]);
    }
    for ladder in &argue.gkr {
        for step in &ladder.layers {
            for round in &step.sumcheck.rounds {
                values.extend(round.evaluations.iter().copied());
            }
            for h in &step.halves {
                values.extend([h.p_lo, h.p_hi, h.q_lo, h.q_hi]);
            }
        }
    }
    for round in &argue.constraint.rounds {
        values.extend(round.evaluations.iter().copied());
    }
    for fv in &argue.factor_values {
        values.extend(fv.iter().copied());
    }
    for reduce in argue.reduces.iter().flatten() {
        for round in &reduce.sumcheck.rounds {
            values.extend(round.evaluations.iter().copied());
        }
        values.extend(reduce.column_values.iter().copied());
    }
    values
}

/// A reduction's rounds and column values, as wires.
type ReduceParts = (Vec<Vec<Ext>>, Vec<Ext>);

/// The assembled program over the hinted proof, or — with `leg` false — the
/// same arena with no leg, so the difference is the leg. With `stream`, the
/// transcript's next draw after the leg is published last. Built under
/// `hash`'s wrap hash, its transcript the one that hash's base runs
/// ([`WhirTranscript::for_builder`]: the felt sponge, or BLAKE3's byte sponge).
#[allow(clippy::too_many_arguments)]
fn batched_program(
    argue: &BatchedArgue<E>,
    shapes: &[TableShape<'_>],
    plan: &ArguePlan,
    ladder: GkrLadder,
    alpha_count: usize,
    total: usize,
    leg: bool,
    stream: bool,
    hash: super::edsl::WrapHash,
) -> LfmProgram {
    let mut b = LfmBuilder::new().with_wrap_hash(hash);
    let arena = b.declare_arena(total as u32);
    let mut index = 0u32;
    let mut take = |b: &mut LfmBuilder, count: usize| -> Vec<Ext> {
        (0..count)
            .map(|_| {
                let wire = b.hint_word(arena, index).as_ext();
                index += 1;
                wire
            })
            .collect()
    };
    let z = take(&mut b, 1)[0];
    let alpha_powers = take(&mut b, alpha_count);
    let beta = take(&mut b, 1)[0];
    let outputs: Vec<(Ext, Ext)> = argue
        .bus_outputs
        .iter()
        .map(|_| {
            let pq = take(&mut b, 2);
            (pq[0], pq[1])
        })
        .collect();
    let gkr: Vec<Vec<LadderStepWires>> = argue
        .gkr
        .iter()
        .map(|ladder| {
            ladder
                .layers
                .iter()
                .map(|step| LadderStepWires {
                    sumcheck: step
                        .sumcheck
                        .rounds
                        .iter()
                        .map(|round| take(&mut b, round.evaluations.len()))
                        .collect(),
                    halves: step
                        .halves
                        .iter()
                        .map(|_| {
                            let h = take(&mut b, 4);
                            [h[0], h[1], h[2], h[3]]
                        })
                        .collect(),
                })
                .collect()
        })
        .collect();
    let constraint: Vec<Vec<Ext>> = argue
        .constraint
        .rounds
        .iter()
        .map(|round| take(&mut b, round.evaluations.len()))
        .collect();
    let factor_values: Vec<Vec<Ext>> = argue
        .factor_values
        .iter()
        .map(|fv| take(&mut b, fv.len()))
        .collect();
    let reduce_parts: Vec<Option<ReduceParts>> = argue
        .reduces
        .iter()
        .map(|reduce| {
            reduce.as_ref().map(|reduce| {
                let rounds: Vec<Vec<Ext>> = reduce
                    .sumcheck
                    .rounds
                    .iter()
                    .map(|round| take(&mut b, round.evaluations.len()))
                    .collect();
                let columns = take(&mut b, reduce.column_values.len());
                (rounds, columns)
            })
        })
        .collect();

    if !leg {
        b.public(z.as_cell());
        b.public(beta.as_cell());
        return compile(b.finish());
    }
    let reduces: Vec<Option<ReduceWires<'_>>> = reduce_parts
        .iter()
        .map(|part| {
            part.as_ref().map(|(rounds, columns)| ReduceWires {
                sumcheck: rounds,
                column_values: columns,
            })
        })
        .collect();
    let mut transcript = WhirTranscript::for_builder(&mut b);
    let verdict = emit_batched_argue(
        &mut b,
        &mut transcript,
        &BatchedArgueWires {
            bus_outputs: &outputs,
            gkr: &gkr,
            constraint: &constraint,
            factor_values: &factor_values,
            reduces: &reduces,
        },
        shapes,
        plan,
        ladder,
        z,
        &alpha_powers,
        beta,
        TEST_LADDER_CAP.with(std::cell::Cell::get),
        None,
    );
    for (p, q) in &verdict.bus_outputs {
        b.public(p.as_cell());
        b.public(q.as_cell());
    }
    for (point, columns) in &verdict.tables {
        for wire in point.iter().chain(columns) {
            b.public(wire.as_cell());
        }
    }
    if stream {
        let next = transcript.sample_ext(&mut b);
        b.public(next.as_cell());
    }
    compile(b.finish())
}

fn words(values: &[FEE]) -> Vec<Vec<LfmWord>> {
    vec![values.iter().map(ext_word).collect()]
}

/// Everything one run needs, built from the fixture at `cap`.
fn with_run<R>(
    cap: u8,
    tamper: impl FnOnce(&mut BatchedArgue<E>),
    check: impl FnOnce(RunView<'_>) -> R,
) -> R {
    with_run_on(Fixture::new(), cap, tamper, check)
}

/// [`with_run`] over `fixture`.
fn with_run_on<R>(
    fixture: Fixture,
    cap: u8,
    tamper: impl FnOnce(&mut BatchedArgue<E>),
    check: impl FnOnce(RunView<'_>) -> R,
) -> R {
    let layouts = fixture.layouts();
    let buses = fixture.buses(&layouts);
    let plan = plan_packed(&layouts, cap, fixture.pack);
    let shapes: Vec<TableShape<'_>> = layouts
        .iter()
        .zip(&buses)
        .map(|(layout, bus)| TableShape {
            ir: layout.shape(),
            bus,
            kinds: layout.kinds(),
            num_columns: layout.num_columns(),
            num_vars: layout.num_vars(),
        })
        .collect();
    let mut argue = fixture.argue(cap);
    tamper(&mut argue);
    let (z, alpha, beta) = challenges();
    let alpha_powers = alpha_ladder(&buses, alpha);
    let statements: Vec<_> = layouts.iter().map(|l| l.statement()).collect();
    let mut verifier = HostTranscript::new(&[]);
    let host = verify_argue(
        &argue,
        &statements,
        cap,
        fixture.pack,
        fixture.ladder,
        &z,
        &alpha,
        &beta,
        &mut verifier,
        HOST_CHECKS.with(std::cell::Cell::get),
    )
    .map_err(|e| format!("{e:?}"));
    let host_next = verifier.sample_field_element();
    check(RunView {
        argue: &argue,
        shapes: &shapes,
        plan: &plan,
        ladder: fixture.ladder,
        z,
        beta,
        alpha_powers: &alpha_powers,
        host,
        host_next,
    })
}

struct RunView<'a> {
    argue: &'a BatchedArgue<E>,
    shapes: &'a [TableShape<'a>],
    plan: &'a ArguePlan,
    ladder: GkrLadder,
    z: FEE,
    beta: FEE,
    alpha_powers: &'a [FEE],
    host: Result<Vec<multilinear::claim_reduce::ReducedClaim<E>>, String>,
    /// The host verifier's transcript's next draw after `verify_argue`.
    host_next: FEE,
}

impl RunView<'_> {
    fn values(&self) -> Vec<FEE> {
        flatten(self.argue, self.z, self.alpha_powers, self.beta)
    }

    fn program_with(&self, leg: bool, stream: bool) -> LfmProgram {
        self.program_under(leg, stream, super::edsl::WrapHash::Blake3)
    }

    /// [`Self::program_with`] under `hash`.
    fn program_under(&self, leg: bool, stream: bool, hash: super::edsl::WrapHash) -> LfmProgram {
        batched_program(
            self.argue,
            self.shapes,
            self.plan,
            self.ladder,
            self.alpha_powers.len(),
            self.values().len(),
            leg,
            stream,
            hash,
        )
    }

    fn execute(&self) -> Result<Vec<FEE>, String> {
        self.execute_with(false)
    }

    /// The leg's published values, the transcript's next draw last with
    /// `stream`.
    fn execute_with(&self, stream: bool) -> Result<Vec<FEE>, String> {
        let program = self.program_with(true, stream);
        validate(&program).map_err(|e| format!("invalid: {e:?}"))?;
        execute(&program, &words(&self.values()))
            .map(|exec| {
                exec.public_words
                    .iter()
                    .map(|(_, word)| word_as_ext(word).expect("a published extension value"))
                    .collect()
            })
            .map_err(|e| format!("{e:?}"))
    }
}

/// Each table's bus output as the leg leaves it: its one tree's, or its
/// chunks' fractions added in chunk order, `(p·q_j + p_j·q, q·q_j)`.
fn table_outputs(run: &RunView<'_>) -> Vec<(FEE, FEE)> {
    (0..run.plan.shapes.len())
        .map(|t| {
            let first = run.plan.first_tree(t);
            let chunks = &run.argue.bus_outputs[first..first + run.plan.chunks[t].count];
            chunks[1..]
                .iter()
                .fold(chunks[0], |(p, q), (pj, qj)| (p * qj + pj * q, q * qj))
        })
        .collect()
}

/// ★ B-4a G1 — the leg computes what the host's `verify_argue` computes, in
/// one bin and with every table alone: the bus outputs, and every table's
/// column point and values.
#[test]
#[cfg_attr(
    feature = "blake2b-320",
    ignore = "executes the leg on a BLAKE3 host transcript's draws (BLAKE2b-320's leg draws its own)"
)]
fn the_batched_leg_computes_what_the_host_computes() {
    for cap in [27u8, 0] {
        with_run(
            cap,
            |_| {},
            |run| {
                let host = run.host.clone().expect("the host verifies its own argue");
                let got = run
                    .execute()
                    .unwrap_or_else(|e| panic!("cap {cap}: the leg must execute: {e}"));
                let mut want: Vec<FEE> = Vec::new();
                for (p, q) in table_outputs(&run) {
                    want.extend([p, q]);
                }
                for claim in &host {
                    want.extend(claim.point.iter().copied());
                    want.extend(claim.column_values.iter().copied());
                }
                assert_eq!(got, want, "cap {cap}: the leg's verdict is the host's");
                println!(
                    "batched leg cap={cap}: bins {:?}, n_max {}, D_max {}, reductions {}",
                    run.plan.bins,
                    run.plan.num_vars,
                    run.plan.degree,
                    run.argue.reduces.iter().flatten().count()
                );
            },
        );
    }
}

fn bump(value: &mut FEE) {
    *value += FEE::one();
}

/// ★ B-4a G3 — every tamper the host refuses, the leg refuses: the untouched
/// argue executes, the host rejects each forgery, and the machine cannot
/// execute it.
#[test]
#[cfg_attr(
    feature = "blake2b-320",
    ignore = "executes the leg on a BLAKE3 host transcript's draws (BLAKE2b-320's leg draws its own)"
)]
fn the_batched_leg_refuses_what_the_host_rejects() {
    type Site = (&'static str, fn(&mut BatchedArgue<E>));
    let sites: Vec<Site> = vec![
        ("a bus output", |a| bump(&mut a.bus_outputs[1].0)),
        ("a mid-step half", |a| {
            bump(&mut a.gkr[0].layers[2].halves[1].q_lo)
        }),
        ("a ladder round", |a| {
            bump(&mut a.gkr[0].layers[3].sumcheck.rounds[1].evaluations[0])
        }),
        ("a constraint round", |a| {
            bump(&mut a.constraint.rounds[1].evaluations[1])
        }),
        ("a factor value", |a| bump(&mut a.factor_values[1][0])),
        ("a reduced column value", |a| {
            bump(&mut a.reduces[2].as_mut().expect("shifted").column_values[0])
        }),
    ];
    with_run(
        27,
        |_| {},
        |run| {
            run.host
                .clone()
                .expect("the honest argue verifies on the host");
            run.execute().expect("the honest argue executes");
        },
    );
    for (name, tamper) in sites {
        with_run(27, tamper, |run| {
            assert!(run.host.is_err(), "{name}: the HOST accepted it");
            assert!(
                run.execute().is_err(),
                "{name}: the machine executed a forgery the host rejects"
            );
        });
    }
}

/// The format constant is what plans: `ArgueFormat::BATCHED`'s cap and
/// packing put these three tables in one bin, none of them cut.
#[test]
fn the_production_cap_bins_the_fixture_once() {
    let ArgueFormat::Batched {
        bin_log_cells,
        pack,
        ..
    } = ArgueFormat::BATCHED
    else {
        unreachable!()
    };
    let fixture = Fixture::new();
    let layouts = fixture.layouts();
    let plan = plan_packed(&layouts, bin_log_cells, pack);
    assert_eq!(plan.bins, vec![vec![0, 1, 2]]);
    assert_eq!(plan.trees(), 3);
}

// ─── The leaf's two asserts, each against a forgery only it refuses ──

thread_local! {
    static ARGUE_FAULTS: std::cell::Cell<ProverFaults> = std::cell::Cell::new(ProverFaults::default());
    static VIOLATE_TABLE_1: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static HOST_CHECKS: std::cell::Cell<VerifierChecks> = const { std::cell::Cell::new(VerifierChecks::ALL) };
}

/// The host verdict under `checks`, and whether the machine executes.
fn run_under(checks: VerifierChecks) -> (Result<(), String>, bool) {
    HOST_CHECKS.with(|c| c.set(checks));
    let out = with_run(
        27,
        |_| {},
        |run| (run.host.clone().map(|_| ()), run.execute().is_ok()),
    );
    HOST_CHECKS.with(|c| c.set(VerifierChecks::ALL));
    out
}

/// Table 1's output numerator moved (its ladder on the true tree): only the
/// ladder residual refuses it on the host, and the machine must refuse it.
#[test]
fn the_leaf_refuses_a_forgery_only_the_residual_catches() {
    ARGUE_FAULTS.with(|f| {
        f.set(ProverFaults {
            balance_with: Some(1),
            ..ProverFaults::default()
        })
    });
    let (all, executes) = run_under(VerifierChecks::ALL);
    let (inert, _) = run_under(VerifierChecks {
        residual: false,
        ..VerifierChecks::ALL
    });
    ARGUE_FAULTS.with(|f| f.set(ProverFaults::default()));
    assert!(all.is_err(), "the host refuses it");
    assert_eq!(inert, Ok(()), "premise: only the residual refuses it");
    assert!(
        !executes,
        "the machine executed a forgery only the residual catches"
    );
}

/// A violated constraint in table 1, argued honestly: only the constraint
/// equation refuses it on the host, and the machine must refuse it.
#[test]
fn the_leaf_refuses_a_forgery_only_the_constraint_equation_catches() {
    VIOLATE_TABLE_1.with(|v| v.set(true));
    let (all, executes) = run_under(VerifierChecks::ALL);
    let (inert, _) = run_under(VerifierChecks {
        constraint: false,
        ..VerifierChecks::ALL
    });
    VIOLATE_TABLE_1.with(|v| v.set(false));
    assert!(all.is_err(), "the host refuses it");
    assert_eq!(
        inert,
        Ok(()),
        "premise: only the constraint equation refuses it"
    );
    assert!(
        !executes,
        "the machine executed a forgery only the constraint equation catches"
    );
}

// ─── The GKR slot packing (`GkrPack::Chunks`), in-guest ──────────────────

/// The packed fixture cuts every fan, in one bin and with every table alone.
fn packed_cuts(cap: u8) -> Vec<(usize, usize)> {
    let fixture = Fixture::packed();
    let layouts = fixture.layouts();
    plan_packed(&layouts, cap, fixture.pack)
        .chunks
        .iter()
        .map(|c| (c.slot_vars, c.count))
        .collect()
}

/// ★ The leg computes what the host computes under the packing: each table's
/// claim from its chunks combined at `s'` (drawn after its bin's ladder), and
/// each table's output its chunks' fractions added — in one bin and with
/// every table alone.
#[test]
#[cfg_attr(
    feature = "blake2b-320",
    ignore = "executes the leg on a BLAKE3 host transcript's draws (BLAKE2b-320's leg draws its own)"
)]
fn the_packed_leg_computes_what_the_host_computes() {
    for cap in [27u8, 0] {
        assert_eq!(
            packed_cuts(cap),
            vec![(1, 1), (1, 3), (1, 1), (1, 5), (0, 7), (1, 1)],
            "cap {cap}: every fan is cut"
        );
        with_run_on(
            Fixture::packed(),
            cap,
            |_| {},
            |run| {
                assert_eq!(run.argue.bus_outputs.len(), run.plan.trees());
                assert_eq!(run.plan.trees(), 1 + 3 + 1 + 5 + 7 + 1);
                let host = run.host.clone().expect("the host verifies its own argue");
                let got = run
                    .execute()
                    .unwrap_or_else(|e| panic!("cap {cap}: the leg must execute: {e}"));
                let mut want: Vec<FEE> = Vec::new();
                for (p, q) in table_outputs(&run) {
                    want.extend([p, q]);
                }
                for claim in &host {
                    want.extend(claim.point.iter().copied());
                    want.extend(claim.column_values.iter().copied());
                }
                assert_eq!(got, want, "cap {cap}: the leg's verdict is the host's");
            },
        );
    }
}

/// ★ Every tamper the host refuses under the packing, the leg refuses: a cut
/// table's chunk output (either side), a chunk's halves at a mid step, two
/// chunks' outputs swapped, and a ladder round.
#[test]
#[cfg_attr(
    feature = "blake2b-320",
    ignore = "executes the leg on a BLAKE3 host transcript's draws (BLAKE2b-320's leg draws its own)"
)]
fn the_packed_leg_refuses_what_the_host_rejects() {
    // FAN(5) is table 1, its trees 1–3; FAN(9) is table 3, its trees 5–9.
    type Site = (&'static str, fn(&mut BatchedArgue<E>));
    let sites: Vec<Site> = vec![
        ("a chunk's output numerator", |a| {
            bump(&mut a.bus_outputs[2].0)
        }),
        ("a chunk's output denominator", |a| {
            bump(&mut a.bus_outputs[6].1)
        }),
        ("two chunks' outputs swapped", |a| a.bus_outputs.swap(1, 2)),
        ("a chunk's mid-step half", |a| {
            bump(&mut a.gkr[0].layers[2].halves[3].p_hi)
        }),
        ("a ladder round", |a| {
            bump(&mut a.gkr[0].layers[3].sumcheck.rounds[1].evaluations[2])
        }),
    ];
    with_run_on(
        Fixture::packed(),
        27,
        |_| {},
        |run| {
            run.host
                .clone()
                .expect("the honest packed argue verifies on the host");
            run.execute().expect("the honest packed argue executes");
        },
    );
    for (name, tamper) in sites {
        with_run_on(Fixture::packed(), 27, tamper, |run| {
            assert!(run.host.is_err(), "{name}: the HOST accepted it");
            assert!(
                run.execute().is_err(),
                "{name}: the machine executed a forgery the host rejects"
            );
        });
    }
}

/// A cut table's first two chunks traded by the prover (honest trees over the
/// chunks in the wrong order): the host's constraint equation refuses it, and
/// so must the machine.
#[test]
fn the_packed_leg_refuses_swapped_chunks() {
    for t in [1usize, 3, 4] {
        ARGUE_FAULTS.with(|f| {
            f.set(ProverFaults {
                swap_chunks: Some(t),
                ..ProverFaults::default()
            })
        });
        let (host, executes) = with_run_on(
            Fixture::packed(),
            27,
            |_| {},
            |run| (run.host.clone().map(|_| ()), run.execute().is_ok()),
        );
        ARGUE_FAULTS.with(|f| f.set(ProverFaults::default()));
        assert_eq!(
            host,
            Err(format!("{:?}", multilinear::Error::BatchMismatch)),
            "table {t}: the host's constraint equation"
        );
        assert!(!executes, "table {t}: the machine executed swapped chunks");
    }
}

/// A forged output on a cut table's first chunk (its ladder on the true
/// tree): only the ladder residual refuses it on the host, and the machine
/// must refuse it.
#[test]
fn the_packed_leg_refuses_a_forgery_only_the_residual_catches() {
    ARGUE_FAULTS.with(|f| {
        f.set(ProverFaults {
            balance_with: Some(3),
            ..ProverFaults::default()
        })
    });
    let run_with = |checks: VerifierChecks| {
        HOST_CHECKS.with(|c| c.set(checks));
        let out = with_run_on(
            Fixture::packed(),
            27,
            |_| {},
            |run| (run.host.clone().map(|_| ()), run.execute().is_ok()),
        );
        HOST_CHECKS.with(|c| c.set(VerifierChecks::ALL));
        out
    };
    let (all, executes) = run_with(VerifierChecks::ALL);
    let (inert, _) = run_with(VerifierChecks {
        residual: false,
        ..VerifierChecks::ALL
    });
    ARGUE_FAULTS.with(|f| f.set(ProverFaults::default()));
    assert!(all.is_err(), "the host refuses it");
    assert_eq!(inert, Ok(()), "premise: only the residual refuses it");
    assert!(
        !executes,
        "the machine executed a forgery only the residual catches"
    );
}

// ─── The two-layer ladder (`GkrLadder::Double`), in-guest ───────────────────

/// The run's verdict, the host's and the machine's, compared.
fn the_leg_is_the_host(run: &RunView<'_>, what: &str) {
    let host = run.host.clone().expect("the host verifies its own argue");
    let got = run
        .execute()
        .unwrap_or_else(|e| panic!("{what}: the leg must execute: {e}"));
    let mut want: Vec<FEE> = Vec::new();
    for (p, q) in table_outputs(run) {
        want.extend([p, q]);
    }
    for claim in &host {
        want.extend(claim.point.iter().copied());
        want.extend(claim.column_values.iter().copied());
    }
    assert_eq!(got, want, "{what}: the leg's verdict is the host's");
}

/// BLAKE3 compressions a program emits.
fn blake3_compressions(program: &LfmProgram) -> usize {
    program
        .instrs
        .iter()
        .filter(|i| matches!(i, super::instr::Instr::B3l(_)))
        .count()
}

/// ★ The cost form under BLAKE3: the leg built under the BLAKE3 wrap hash,
/// its transcript BLAKE3's byte sponge, emits exactly the BLAKE3 compressions
/// [`batched_argue_cost`]'s schedule counts from
/// `SpongeEntry::fresh_for(Blake3)`, on one-layer and two-layer ladders, plain
/// and packed, at both caps. Those permutations are what a BLAKE3 base's leaf
/// partition is planned from (`WhirBlockPlan`'s group costs read `perms()`
/// alone).
///
/// The form's ROWS are not pinned here: under BLAKE3 they count the felt
/// sponge's rows, not the byte sponge's lowering, so the leg emits several
/// times the rows the form names (printed below). Nothing plans from them
/// under BLAKE3.
#[test]
#[cfg_attr(
    feature = "blake2b-320",
    ignore = "executes the leg on a BLAKE3 host transcript's draws (BLAKE2b-320's leg draws its own)"
)]
fn the_leg_is_its_closed_form_under_blake3() {
    use super::edsl::WrapHash;
    for (name, fixture) in [
        ("plain", Fixture::new as fn() -> Fixture),
        ("packed", Fixture::packed),
    ] {
        for ladder in [GkrLadder::Single, GkrLadder::Double, GkrLadder::DoubleC2] {
            for cap in [27u8, 0] {
                with_run_on(
                    fixture().on(ladder),
                    cap,
                    |_| {},
                    |run| {
                        let what = format!("BLAKE3 {name} {ladder:?} cap {cap}");
                        let with = run.program_under(true, false, WrapHash::Blake3);
                        let without = run.program_under(false, false, WrapHash::Blake3);
                        let published = 2 * run.shapes.len()
                            + run
                                .host
                                .as_ref()
                                .expect("host")
                                .iter()
                                .map(|c| c.point.len() + c.column_values.len())
                                .sum::<usize>();
                        let measured = with.instrs.len()
                            - without.instrs.len()
                            - (published - 2) * PUBLISH_ROW;
                        let cost = batched_argue_cost(
                            run.shapes,
                            run.plan,
                            run.ladder,
                            SpongeEntry::fresh_for(WrapHash::Blake3),
                        );
                        let compressions =
                            blake3_compressions(&with) - blake3_compressions(&without);
                        assert!(compressions > 0, "{what}: the byte sponge compresses");
                        assert_eq!(
                            compressions,
                            cost.perms(),
                            "{what}: compressions emitted against the schedule"
                        );
                        println!(
                            "{what}: {compressions} compressions emitted and predicted; rows \
                             {measured} emitted, {} in the form (not planned from)",
                            cost.rows()
                        );
                    },
                );
            }
        }
    }
}

/// The schedule each bin of a run's ladders follows: the host's own.
fn schedules(run: &RunView<'_>) -> Vec<Vec<multilinear::gkr_lockstep::LadderStep>> {
    run.plan
        .bins
        .iter()
        .map(|bin| {
            let heights: Vec<usize> = bin
                .iter()
                .flat_map(|&t| std::iter::repeat_n(run.plan.tree_vars(t), run.plan.chunks[t].count))
                .collect();
            multilinear::gkr_lockstep::ladder_steps(&heights, run.ladder)
        })
        .collect()
}

/// ★ On the two-layer ladder the leg computes what the host computes — the
/// three tables in one bin and each
/// alone, and the packed fixture's cut tables — with steps of degree 5 and,
/// for the odd trees, mixed steps among them.
/// Under both draw rules (`Double`, `c₂` when used; `DoubleC2`, route 2's, `c₂` on every step),
/// and over bins that close on a two-layer step (even tallest tree), an all one-layer step (odd)
/// and a mixed one.
#[test]
#[cfg_attr(
    feature = "blake2b-320",
    ignore = "executes the leg on a BLAKE3 host transcript's draws (BLAKE2b-320's leg draws its own)"
)]
fn the_two_layer_leg_is_the_host() {
    use multilinear::gkr_lockstep::Relation;
    let mut closes = std::collections::HashMap::<(GkrLadder, &str), usize>::new();
    for ladder in [GkrLadder::Double, GkrLadder::DoubleC2] {
        for (name, fixture) in [
            ("plain", Fixture::new as fn() -> Fixture),
            ("packed", Fixture::packed),
        ] {
            for cap in [27u8, 0] {
                with_run_on(
                    fixture().on(ladder),
                    cap,
                    |_| {},
                    |run| {
                        let what = format!("two-layer {ladder:?} {name} cap {cap}");
                        for s in schedules(&run) {
                            let last = s.last().expect("a bin with a step");
                            let doubles = last
                                .relations
                                .iter()
                                .filter(|(_, r)| *r == Relation::Double)
                                .count();
                            let kind = match doubles {
                                0 => "odd",
                                d if d == last.relations.len() => "even",
                                _ => "mixed",
                            };
                            *closes.entry((ladder, kind)).or_default() += 1;
                        }
                        let steps: Vec<_> = schedules(&run).into_iter().flatten().collect();
                        assert!(
                            steps.iter().any(|s| s.degree == 5),
                            "{what}: a degree-5 step"
                        );
                        // In one bin, a mixed step: a two-layer tree beside an odd
                        // tree taking one layer to its input, which leaves at
                        // `(c₁, ρ)`.
                        assert!(
                            cap == 0
                                || steps.iter().any(|s| {
                                    s.relations.iter().any(|(_, r)| *r == Relation::Double)
                                        && s.relations.iter().any(|(_, r)| *r == Relation::Single)
                                }),
                            "{what}: a mixed step"
                        );
                        assert!(
                            run.argue.gkr.iter().flat_map(|l| &l.layers).any(|l| l
                                .sumcheck
                                .rounds
                                .iter()
                                .any(|r| r.evaluations.len() == 5)),
                            "{what}: a degree-5 round in the proof"
                        );
                        the_leg_is_the_host(&run, &what);
                    },
                );
            }
        }
    }
    println!("two-layer closing steps by kind: {closes:?}");
    for ladder in [GkrLadder::Double, GkrLadder::DoubleC2] {
        for kind in ["odd", "even", "mixed"] {
            assert!(
                closes.get(&(ladder, kind)).copied().unwrap_or(0) > 0,
                "{ladder:?}: a bin closing {kind}"
            );
        }
    }
}

/// The leg's words follow the ladder: a proof's words are its ladder's
/// count and not the other ladder's, so the leaf's arena builder (the
/// prover's side) refuses the other's proof by its count. In-guest it is the
/// constraints that refuse it: the leg reads every word by its own plan's
/// shape.
#[test]
fn the_two_layer_legs_words_are_its_own() {
    for ladder in [GkrLadder::Single, GkrLadder::Double, GkrLadder::DoubleC2] {
        let other = match ladder {
            GkrLadder::Single => GkrLadder::Double,
            GkrLadder::Double | GkrLadder::DoubleC2 => GkrLadder::Single,
        };
        with_run_on(
            Fixture::new().on(ladder),
            27,
            |_| {},
            |run| {
                let mut words = Vec::new();
                super::whir_batch::push_batched_words(&mut words, run.argue);
                assert_eq!(
                    words.len(),
                    super::whir_batch::batched_words(run.shapes, run.plan, ladder),
                    "{ladder:?}: the proof's words are its ladder's count"
                );
                assert_ne!(
                    words.len(),
                    super::whir_batch::batched_words(run.shapes, run.plan, other),
                    "{ladder:?}: and not the other ladder's"
                );
            },
        );
    }
}

/// kcsound batch 12: the batched and local argue hints through the value-blind body
/// ([`kc_body::hint`]) are the pre-port ones, instruction for instruction and wire for wire,
/// under each ladder, packed, with the constraint rounds at the block's shape and at a data
/// shape, and with a stream tail.
#[test]
fn ported_argue_hints_match_the_legacy_ones() {
    use super::whir_batch::legacy_hints::{
        legacy_hint_batched_after_g_stream, legacy_hint_batched_classed, legacy_hint_local_shaped,
        local_text, store_text,
    };
    use super::whir_batch::{hint_batched_after_g_stream, hint_batched_classed, hint_local_shaped};
    let fixtures = [
        Fixture::new(),
        Fixture::new().on(GkrLadder::Double),
        Fixture::new().on(GkrLadder::DoubleC2),
        Fixture::packed(),
    ];
    for fixture in fixtures {
        let ladder = fixture.ladder;
        with_run_on(
            fixture,
            27,
            |_| {},
            |run| {
                let sources: usize = run.shapes.iter().map(|s| s.sources().len()).sum();
                for (rounds_at, stream) in [
                    (None, None),
                    (Some((3, 5)), None),
                    (None, Some(sources + 3)),
                ] {
                    let go = |legacy: bool| {
                        let mut b = LfmBuilder::new();
                        let arena = b.declare_arena(1 << 20);
                        let mut at = 7u32;
                        let (s1, s2, l) = if legacy {
                            (
                                legacy_hint_batched_classed(
                                    &mut b, arena, &mut at, run.shapes, run.plan, run.plan, ladder,
                                ),
                                legacy_hint_batched_after_g_stream(
                                    &mut b, arena, &mut at, run.shapes, run.plan, rounds_at, stream,
                                ),
                                legacy_hint_local_shaped(&mut b, arena, &mut at, run.plan, ladder),
                            )
                        } else {
                            (
                                hint_batched_classed(
                                    &mut b, arena, &mut at, run.shapes, run.plan, run.plan, ladder,
                                ),
                                hint_batched_after_g_stream(
                                    &mut b, arena, &mut at, run.shapes, run.plan, rounds_at, stream,
                                ),
                                hint_local_shaped(&mut b, arena, &mut at, run.plan, ladder),
                            )
                        };
                        format!(
                            "{at} {:?} {} {} {}",
                            b.instrs(),
                            store_text(&s1),
                            store_text(&s2),
                            local_text(&l)
                        )
                    };
                    assert_eq!(go(true), go(false), "{ladder:?} {rounds_at:?} {stream:?}");
                }
            },
        );
    }
}

/// kcsound batch 14: the ladders through the value-blind body ([`kc_body::ladder`]) are the
/// pre-port ones, instruction for instruction and scope mark for scope mark, with the same
/// claims, outputs and outgoing draw: under each ladder, packed (cut tables combined), and the
/// bounded form's counted slots (`DoubleC2`, no and two inert slots).
#[test]
fn ported_ladders_match_the_legacy_ones() {
    use super::builder::census_hook;
    use super::whir_batch::legacy_ladders::legacy_emit_ladders;
    use super::whir_batch::{BOUNDED_DEAD_STEPS, emit_ladders, hint_batched_classed};
    let fixtures = [
        Fixture::new(),
        Fixture::new().on(GkrLadder::Double),
        Fixture::new().on(GkrLadder::DoubleC2),
        Fixture::packed(),
        Fixture::packed().on(GkrLadder::DoubleC2),
    ];
    for fixture in fixtures {
        let ladder = fixture.ladder;
        with_run_on(
            fixture,
            27,
            |_| {},
            |run| {
                for dead in [None, Some(0), Some(2)] {
                    let go = |legacy: bool| {
                        BOUNDED_DEAD_STEPS.with(|d| d.set(dead));
                        census_hook::ON.with(|o| o.set(true));
                        census_hook::N.with(|n| n.set(0));
                        census_hook::MARKS.with(|m| m.borrow_mut().clear());
                        let mut b = LfmBuilder::new();
                        let arena = b.declare_arena(1 << 20);
                        let mut at = 0u32;
                        let store = hint_batched_classed(
                            &mut b, arena, &mut at, run.shapes, run.plan, run.plan, ladder,
                        );
                        let mut t = WhirTranscript::for_builder(&mut b);
                        let (claims, outputs) = if legacy {
                            legacy_emit_ladders(
                                &mut b,
                                &mut t,
                                &store.bus_outputs,
                                &store.gkr,
                                run.plan,
                                ladder,
                                None,
                            )
                        } else {
                            emit_ladders(
                                &mut b,
                                &mut t,
                                &store.bus_outputs,
                                &store.gkr,
                                run.plan,
                                ladder,
                                None,
                            )
                        };
                        let next = t.sample_ext(&mut b);
                        census_hook::ON.with(|o| o.set(false));
                        BOUNDED_DEAD_STEPS.with(|d| d.set(None));
                        let marks =
                            census_hook::MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
                        format!("{:?} {marks:?} {claims:?} {outputs:?} {next:?}", b.instrs())
                    };
                    assert_eq!(go(true), go(false), "{ladder:?} dead {dead:?}");
                }
            },
        );
    }
}

/// A one-value edit of a batched argue, named by its site.
type ArgueTamper = Box<dyn Fn(&mut BatchedArgue<E>)>;

/// The first step of `schedule` past step 0 that `pick` takes: its index,
/// and where its relations' halves start, by relation kind (the first tree of
/// each kind).
fn step_sites(
    schedule: &[multilinear::gkr_lockstep::LadderStep],
    pick: impl Fn(&multilinear::gkr_lockstep::LadderStep) -> bool,
) -> (usize, Option<usize>, Option<usize>) {
    use multilinear::gkr_lockstep::Relation;
    let (j, s) = schedule
        .iter()
        .enumerate()
        .find(|(j, s)| *j > 0 && pick(s))
        .expect("the step the test needs");
    let mut at = 0;
    let (mut double_half, mut single_half) = (None, None);
    for &(_, relation) in &s.relations {
        match relation {
            Relation::Double => double_half.get_or_insert(at),
            Relation::Single => single_half.get_or_insert(at),
        };
        at += relation.halves();
    }
    (j, double_half, single_half)
}

/// Each of the four values of `bin`'s step `step`'s half `half`, +1.
fn half_sites(bin: usize, step: usize, half: usize, what: &str) -> Vec<(String, ArgueTamper)> {
    (0..4)
        .map(|value| {
            (
                format!("{what}: step {step} half {half} value {value}"),
                Box::new(move |a: &mut BatchedArgue<E>| {
                    let h = &mut a.gkr[bin].layers[step].halves[half];
                    bump([&mut h.p_lo, &mut h.p_hi, &mut h.q_lo, &mut h.q_hi][value]);
                }) as ArgueTamper,
            )
        })
        .collect()
}

/// Each value of `bin`'s step `step`'s first round, +1.
fn round_sites(bin: usize, step: usize, degree: usize, what: &str) -> Vec<(String, ArgueTamper)> {
    (0..degree)
        .map(|value| {
            (
                format!("{what}: step {step}'s first round value {value}"),
                Box::new(move |a: &mut BatchedArgue<E>| {
                    bump(&mut a.gkr[bin].layers[step].sumcheck.rounds[0].evaluations[value])
                }) as ArgueTamper,
            )
        })
        .collect()
}

/// ★ Every tamper the host refuses on the two-layer ladder, the leg refuses.
/// In one bin: each value of a two-layer tree's two halves at a step where
/// every tree descends two layers, and at the MIXED step (asserted mixed)
/// each value of its two-layer tree's halves and of its odd tree's one half,
/// each value of the mixed step's degree-5 first round, a bus output. Table 1
/// alone (heights `[5]`): each value of its final step's one half, where the
/// step is one layer for every tree (degree 3), and of that step's first round.
#[test]
#[cfg_attr(
    feature = "blake2b-320",
    ignore = "executes the leg on a BLAKE3 host transcript's draws (BLAKE2b-320's leg draws its own)"
)]
fn the_two_layer_leg_refuses_what_the_host_rejects() {
    use multilinear::gkr_lockstep::Relation;
    for cap in [27u8, 0] {
        with_run_on(
            Fixture::new().on(GkrLadder::Double),
            cap,
            |_| {},
            |run| {
                run.host
                    .clone()
                    .expect("the honest argue verifies on the host");
                run.execute().expect("the honest argue executes");
            },
        );
    }
    // The sites, from the host's schedule.
    let mut sites: Vec<(u8, String, ArgueTamper)> = Vec::new();
    let bin_schedule = with_run_on(
        Fixture::new().on(GkrLadder::Double),
        27,
        |_| {},
        |run| schedules(&run)[0].clone(),
    );
    let alone = with_run_on(
        Fixture::new().on(GkrLadder::Double),
        0,
        |_| {},
        |run| schedules(&run)[1].clone(),
    );
    let (all_double, double_half, _) = step_sites(&bin_schedule, |s| {
        s.relations.iter().all(|(_, r)| *r == Relation::Double)
    });
    let double_half = double_half.expect("a two-layer tree");
    for half in [double_half, double_half + 1] {
        for (name, tamper) in half_sites(0, all_double, half, "every tree two layers") {
            sites.push((27, name, tamper));
        }
    }
    let (mixed, double_half, single_half) = step_sites(&bin_schedule, |s| {
        s.relations.iter().any(|(_, r)| *r == Relation::Double)
            && s.relations.iter().any(|(_, r)| *r == Relation::Single)
    });
    assert_eq!(bin_schedule[mixed].degree, 5, "the mixed step is degree 5");
    assert!(bin_schedule[mixed].parent > 0, "the mixed step has rounds");
    let double_half = double_half.expect("the mixed step's two-layer tree");
    let single_half = single_half.expect("the mixed step's one-layer tree");
    for half in [double_half, double_half + 1, single_half] {
        for (name, tamper) in half_sites(0, mixed, half, "the mixed step") {
            sites.push((27, name, tamper));
        }
    }
    for (name, tamper) in round_sites(0, mixed, 5, "the mixed step") {
        sites.push((27, name, tamper));
    }
    sites.push((
        27,
        "a bus output".to_string(),
        Box::new(|a: &mut BatchedArgue<E>| bump(&mut a.bus_outputs[1].0)),
    ));
    let last = alone.len() - 1;
    assert!(
        alone[last]
            .relations
            .iter()
            .all(|(_, r)| *r == Relation::Single)
            && alone[last].degree == 3
            && alone[last].parent > 0,
        "table 1 alone ends on a one-layer step with rounds: {:?}",
        alone[last]
    );
    for (name, tamper) in half_sites(1, last, 0, "table 1's final one-layer step") {
        sites.push((0, name, tamper));
    }
    for (name, tamper) in round_sites(1, last, 3, "table 1's final one-layer step") {
        sites.push((0, name, tamper));
    }
    assert_eq!(sites.len(), 8 + 12 + 5 + 1 + 4 + 3, "every site is run");
    for (cap, name, tamper) in &sites {
        with_run_on(
            Fixture::new().on(GkrLadder::Double),
            *cap,
            |a| tamper(a),
            |run| {
                assert!(run.host.is_err(), "{name}: the HOST accepted it");
                assert!(
                    run.execute().is_err(),
                    "{name}: the machine executed a forgery the host rejects"
                );
            },
        );
    }
}

/// ★ A prover that departs at a tree's first two-layer step and steps
/// honestly after — its halves swapped, each half's lo and hi traded (both
/// pass that step's symmetric residual), or the next step proved at the plane
/// read the other way round — is refused by the host and by the machine.
#[test]
fn the_two_layer_leg_refuses_a_departing_step() {
    use multilinear::gkr_lockstep::StepFault;
    for fault in [
        StepFault::SwapHalves,
        StepFault::SwapLoHi,
        StepFault::SwapPlane,
    ] {
        for t in 0..3 {
            ARGUE_FAULTS.with(|f| {
                f.set(ProverFaults {
                    ladder: Some((t, fault, 2)),
                    ..ProverFaults::default()
                })
            });
            let (host, executes) = with_run_on(
                Fixture::new().on(GkrLadder::Double),
                27,
                |_| {},
                |run| (run.host.clone().map(|_| ()), run.execute().is_ok()),
            );
            ARGUE_FAULTS.with(|f| f.set(ProverFaults::default()));
            assert!(
                host.is_err(),
                "{fault:?} on table {t}: the HOST accepted it"
            );
            assert!(!executes, "{fault:?} on table {t}: the machine executed it");
        }
    }
}

/// A forged balance on table 1 (its ladder on the true tree) on the two-layer
/// ladder: only the ladder residual refuses it on the host, and the machine
/// must refuse it.
#[test]
fn the_two_layer_leg_refuses_a_forgery_only_the_residual_catches() {
    ARGUE_FAULTS.with(|f| {
        f.set(ProverFaults {
            balance_with: Some(1),
            ..ProverFaults::default()
        })
    });
    let run_with = |checks: VerifierChecks| {
        HOST_CHECKS.with(|c| c.set(checks));
        let out = with_run_on(
            Fixture::new().on(GkrLadder::Double),
            27,
            |_| {},
            |run| (run.host.clone().map(|_| ()), run.execute().is_ok()),
        );
        HOST_CHECKS.with(|c| c.set(VerifierChecks::ALL));
        out
    };
    let (all, executes) = run_with(VerifierChecks::ALL);
    let (inert, _) = run_with(VerifierChecks {
        residual: false,
        ..VerifierChecks::ALL
    });
    ARGUE_FAULTS.with(|f| f.set(ProverFaults::default()));
    assert!(all.is_err(), "the host refuses it");
    assert_eq!(inert, Ok(()), "premise: only the residual refuses it");
    assert!(
        !executes,
        "the machine executed a forgery only the residual catches"
    );
}

/// ★ The guest twin of the diagonal forgery: table `t`'s output forged to
/// balance the bus, and its first two-layer step's halves shifted along the
/// plane's diagonal so that step's residual holds for the forgery and the
/// plane at `c₂ = c₁` is the truth. A leg that took `c₂ := c₁` would carry the
/// true claim on and execute it; the leg draws `c₂` on its own, and the next
/// step refuses it — in the machine and on the host.
#[test]
#[cfg_attr(
    feature = "blake2b-320",
    ignore = "executes the leg on a BLAKE3 host transcript's draws (BLAKE2b-320's leg draws its own)"
)]
fn the_two_layer_leg_refuses_the_diagonal_forgery() {
    let step_zero = |run: &RunView<'_>| -> Vec<FEE> {
        run.argue.gkr[0].layers[0]
            .halves
            .iter()
            .flat_map(|h| [h.p_lo, h.p_hi, h.q_lo, h.q_hi])
            .collect()
    };
    let run_with = |faults: ProverFaults| {
        ARGUE_FAULTS.with(|f| f.set(faults));
        let out = with_run_on(
            Fixture::new().on(GkrLadder::Double),
            27,
            |_| {},
            |run| {
                (
                    run.host.clone().map(|_| ()),
                    run.execute().is_ok(),
                    step_zero(&run),
                )
            },
        );
        ARGUE_FAULTS.with(|f| f.set(ProverFaults::default()));
        out
    };
    let (honest, honest_executes, honest_values) = run_with(ProverFaults::default());
    assert_eq!(honest, Ok(()), "the honest argue verifies on the host");
    assert!(honest_executes, "the honest argue executes");
    for t in 0..3 {
        let (host, executes, values) = run_with(ProverFaults {
            diagonal: Some(t),
            ..ProverFaults::default()
        });
        let moved = values
            .iter()
            .zip(&honest_values)
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(moved, 2, "table {t}: the forgery moves p₀₁ and p₁₀ only");
        assert!(
            !executes,
            "table {t}: the machine executed the diagonal forgery"
        );
        assert_eq!(
            host,
            Err(format!(
                "{:?}",
                multilinear::Error::LayerRelationMismatch { layer: 1 }
            )),
            "table {t}: the host passes step 0 and refuses step 1"
        );
    }
}

/// ★ THE STREAM KAT for the ladders: after the leg, the machine's transcript
/// draws what the host verifier's draws after `verify_argue`, so every absorb
/// and every draw before it — each step's `μ`, its rounds' values and
/// challenges, its halves, `c₁` and, when a tree descends two layers (or on
/// every step, under `DoubleC2`), `c₂` — is the host's, in the host's order.
/// Every ladder and draw rule, plain and packed, one bin and every table
/// alone.
#[test]
#[cfg_attr(
    feature = "blake2b-320",
    ignore = "executes the leg on a BLAKE3 host transcript's draws (BLAKE2b-320's leg draws its own)"
)]
fn the_leg_draws_the_hosts_stream_on_both_ladders() {
    for ladder in [GkrLadder::Single, GkrLadder::Double, GkrLadder::DoubleC2] {
        for (name, fixture) in [
            ("plain", Fixture::new as fn() -> Fixture),
            ("packed", Fixture::packed),
        ] {
            for cap in [27u8, 0] {
                with_run_on(
                    fixture().on(ladder),
                    cap,
                    |_| {},
                    |run| {
                        let what = format!("{ladder:?} {name} cap {cap}");
                        run.host.clone().expect("the host verifies its own argue");
                        let published = run
                            .execute_with(true)
                            .unwrap_or_else(|e| panic!("{what}: the leg must execute: {e}"));
                        let machine_next = *published.last().expect("the next draw");
                        assert_eq!(
                            machine_next, run.host_next,
                            "{what}: the machine's next draw is the host's"
                        );
                    },
                );
            }
        }
    }
}

/// The host's verdict and whether the machine executes, under a prover that
/// departs from `table`'s ladder at its step over `layer` as `fault` says.
fn departing_at(
    ladder: GkrLadder,
    cap: u8,
    table: usize,
    fault: multilinear::gkr_lockstep::StepFault,
    layer: usize,
) -> (Result<(), String>, bool) {
    ARGUE_FAULTS.with(|f| {
        f.set(ProverFaults {
            ladder: Some((table, fault, layer)),
            ..ProverFaults::default()
        })
    });
    let out = with_run_on(
        Fixture::new().on(ladder),
        cap,
        |_| {},
        |run| (run.host.clone().map(|_| ()), run.execute().is_ok()),
    );
    ARGUE_FAULTS.with(|f| f.set(ProverFaults::default()));
    out
}

/// ★ The residual is load-bearing past a ladder's second step: a prover that
/// departs at a later step and steps honestly after passes that step's
/// residual and is refused only by the next one — the mixed step (table 2 in
/// one bin), a final step one layer for every tree (table 1 alone), and on
/// the one-layer ladder the step over layer 4 (table 2, in one bin and
/// alone). The host names that step; the machine refuses.
#[test]
fn a_departure_past_the_second_step_is_refused_by_the_next_residual() {
    use multilinear::gkr_lockstep::StepFault;
    let error = |layer| {
        Err(format!(
            "{:?}",
            multilinear::Error::LayerRelationMismatch { layer }
        ))
    };
    for (ladder, cap, table, fault, layer, refused_at, what) in [
        (
            GkrLadder::Double,
            27u8,
            2,
            StepFault::SwapHalves,
            4,
            2,
            "the mixed step",
        ),
        (
            GkrLadder::Double,
            0,
            1,
            StepFault::SwapHalves,
            4,
            2,
            "a final one-layer step",
        ),
        (
            GkrLadder::Single,
            27,
            2,
            StepFault::SwapLoHi,
            4,
            4,
            "the one-layer ladder's step 4",
        ),
        (
            GkrLadder::Single,
            0,
            2,
            StepFault::SwapLoHi,
            4,
            4,
            "the one-layer ladder's step 4, alone",
        ),
    ] {
        let (host, executes) = departing_at(ladder, cap, table, fault, layer);
        assert!(
            !executes,
            "{what}: the machine executed a departure at layer {layer} of table {table}"
        );
        assert_eq!(
            host,
            error(refused_at),
            "{what}: the host refuses at the next step"
        );
    }
}

/// Run `f` with the bounded counted-step ladder on this thread ([`super::whir_batch::BOUNDED_DEAD_STEPS`]).
fn bounded<R>(dead: usize, f: impl FnOnce() -> R) -> R {
    super::whir_batch::BOUNDED_DEAD_STEPS.with(|c| c.set(Some(dead)));
    let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    super::whir_batch::BOUNDED_DEAD_STEPS.with(|c| c.set(None));
    out.unwrap_or_else(|e| std::panic::resume_unwind(e))
}

/// ★ Route 2 (R3, parity option b): the production emitter with each bin's steps after the first
/// as the bounded counted form (slot `k` live iff `[m > k]`, the count a verifier constant; dead
/// slots executed and discarded; every step draws `c₂`, so a closing one-layer or mixed step is a
/// slot) computes what the host computes — plain and packed fixtures (cut tables combined after
/// the ladder), both caps, mixed and closing one-layer steps among the slots — with 0, 1 and 3
/// dead slots; the bounded program is larger than the straight one.
#[test]
#[cfg_attr(
    feature = "blake2b-320",
    ignore = "executes the leg on a BLAKE3 host transcript's draws (BLAKE2b-320's leg draws its own)"
)]
fn route2_bounded_ladder_steps_are_the_host() {
    for (name, fixture) in [
        ("plain", Fixture::new as fn() -> Fixture),
        ("packed", Fixture::packed),
    ] {
        for cap in [27u8, 0] {
            let straight = with_run_on(
                fixture().on(GkrLadder::DoubleC2),
                cap,
                |_| {},
                |run| run.program_with(true, false).instrs.len(),
            );
            for dead in [0usize, 1, 3] {
                let rows = bounded(dead, || {
                    with_run_on(
                        fixture().on(GkrLadder::DoubleC2),
                        cap,
                        |_| {},
                        |run| {
                            let what = format!("bounded {name} cap {cap} dead {dead}");
                            let counted: usize = schedules(&run)
                                .iter()
                                .map(|s| s.len().saturating_sub(1))
                                .sum();
                            assert!(counted > 0, "{what}: a bin with counted steps");
                            // Bins whose last slot is a closing one-layer or mixed step (odd
                            // tallest tree): a live slot like the others under (b).
                            let closing = schedules(&run)
                                .iter()
                                .filter(|s| {
                                    s.len() >= 2
                                        && !s.last().is_some_and(|x| {
                                            x.relations.iter().all(|(_, r)| {
                                                *r == multilinear::gkr_lockstep::Relation::Double
                                            })
                                        })
                                })
                                .count();
                            println!(
                                "R2 R3 {what}: {counted} counted steps, {closing} closing bins"
                            );
                            the_leg_is_the_host(&run, &what);
                            // The carried state is the host's: the next draw after the leg.
                            let published = run
                                .execute_with(true)
                                .unwrap_or_else(|e| panic!("{what}: the leg must execute: {e}"));
                            assert_eq!(
                                *published.last().expect("the next draw"),
                                run.host_next,
                                "{what}: the machine's next draw is the host's"
                            );
                            run.program_with(true, false).instrs.len()
                        },
                    )
                });
                assert!(
                    rows > straight,
                    "{name} cap {cap} dead {dead}: {rows} > {straight}"
                );
                println!(
                    "R2 R3 bounded {name} cap {cap} dead {dead}: host-equal, instrs {rows} (straight {straight})"
                );
            }
        }
    }
}

/// Route 2 (R3): under the bounded ladder the forgeries the residual alone catches are still
/// refused in the machine: the diagonal forgery (refused at step 1, a counted live slot, by its
/// gated residual) on each table.
#[test]
fn route2_bounded_ladder_refuses_the_diagonal_forgery() {
    for t in 0..3 {
        ARGUE_FAULTS.with(|f| {
            f.set(ProverFaults {
                diagonal: Some(t),
                ..ProverFaults::default()
            })
        });
        let (host, executes) = bounded(2, || {
            with_run_on(
                Fixture::new().on(GkrLadder::DoubleC2),
                27,
                |_| {},
                |run| (run.host.clone().map(|_| ()), run.execute().is_ok()),
            )
        });
        ARGUE_FAULTS.with(|f| f.set(ProverFaults::default()));
        assert!(host.is_err(), "table {t}: the host refuses");
        assert!(
            !executes,
            "table {t}: the bounded machine executed the diagonal forgery"
        );
    }
}

thread_local! {
    /// The bounded ladder's capacity [`batched_program`] passes ([`emit_batched_argue`]'s `cap`).
    static TEST_LADDER_CAP: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// ★ Route 2 (R3b): the bounded ladder at a capacity (every bin's two-layer steps in `cap` slots,
/// the caller's `cap` as the plan passes it) is host-equal, and its compressions are the cost
/// model's (`batched_argue_cost_capped`) exactly, dead slots included — plain and packed, caps 27
/// and 0, capacity the fixture's most two-layer steps and two past it.
#[test]
#[cfg_attr(
    feature = "blake2b-320",
    ignore = "executes the leg on a BLAKE3 host transcript's draws (BLAKE2b-320's leg draws its own)"
)]
fn route2_bounded_ladder_compressions_are_the_cost_models() {
    use super::edsl::WrapHash;
    use super::whir_batch::batched_argue_cost_capped;
    for (name, fixture) in [
        ("plain", Fixture::new as fn() -> Fixture),
        ("packed", Fixture::packed),
    ] {
        for bin_cap in [27u8, 0] {
            let most = with_run_on(
                fixture().on(GkrLadder::DoubleC2),
                bin_cap,
                |_| {},
                |run| schedules(&run).iter().map(Vec::len).max().unwrap_or(0),
            );
            for cap in [most, most + 2] {
                TEST_LADDER_CAP.with(|c| c.set(Some(cap)));
                let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    with_run_on(
                        fixture().on(GkrLadder::DoubleC2),
                        bin_cap,
                        |_| {},
                        |run| {
                            let what = format!("capped {name} bin cap {bin_cap} steps cap {cap}");
                            the_leg_is_the_host(&run, &what);
                            let with = run.program_under(true, false, WrapHash::Blake3);
                            let without = run.program_under(false, false, WrapHash::Blake3);
                            let compressions =
                                blake3_compressions(&with) - blake3_compressions(&without);
                            let cost = batched_argue_cost_capped(
                                run.shapes,
                                run.plan,
                                run.ladder,
                                SpongeEntry::fresh_for(WrapHash::Blake3),
                                Some(cap),
                            );
                            assert_eq!(compressions, cost.perms(), "{what}: compressions");
                            println!(
                                "R2 R3b {what}: host-equal, {compressions} compressions emitted and predicted"
                            );
                        },
                    )
                }));
                TEST_LADDER_CAP.with(|c| c.set(None));
                out.unwrap_or_else(|e| std::panic::resume_unwind(e));
            }
        }
    }
}

/// ★ Route 2, B7a: a routed group's walk. Phase G as the tuple program's routed stream (routing
/// cells read and held to the host's words, the real packer's wires at caps with a dead bin, a
/// dead position a bin, a dead ladder slot and spare units), `ξ` drawn on the stream's transcript
/// pair, then phase C onward as the leg's (`emit_argue_rest_xi`). The published verdict (each
/// table's output, point and columns) and the next draw equal the host's `verify_argue` under
/// `DoubleC2`, on the plain and the packed fixture (cut tables, a padding chunk) in one bin and
/// with every table alone. A nonzero word in the dead bin's wires has no execution (the packer's
/// canonical zeros are what level 1 accepts).
#[test]
#[cfg_attr(
    feature = "blake2b-320",
    ignore = "executes the leg on a BLAKE3 host transcript's draws (BLAKE2b-320's leg draws its own)"
)]
fn a_routed_group_walk_is_the_host() {
    use super::route2_routing::{
        RouteCaps, emit_route_cells, emit_routed_group_g, hint_routed_wires, push_routed_words,
        route_arena_at, route_of_plan,
    };
    use super::whir_batch::{
        PairWires, TablePairWires, emit_argue_rest_xi, hint_batched_after_g,
        push_batched_words_after_g,
    };
    use super::word::base_word;
    for (name, fixture) in [
        ("plain", Fixture::new as fn() -> Fixture),
        ("packed", Fixture::packed),
    ] {
        for cap in [27u8, 0] {
            with_run_on(
                fixture().on(GkrLadder::DoubleC2),
                cap,
                |_| {},
                |run| {
                    let what = format!("routed {name} cap {cap}");
                    let n = run.plan.shapes.len();
                    let ids: Vec<usize> = (0..n).collect();
                    let route = route_of_plan(0, 'F', run.plan, &ids, &ids, cap);
                    let coords = |c: usize| c.next_power_of_two().trailing_zeros() as usize;
                    let draws = run
                        .plan
                        .bins
                        .iter()
                        .map(|bin| bin.iter().map(|&t| coords(run.plan.chunks[t].count)).sum())
                        .max()
                        .unwrap_or(0);
                    let l_cap = (0..n)
                        .map(|t| coords(run.plan.chunks[t].count))
                        .max()
                        .unwrap_or(0)
                        .max(1);
                    let caps = RouteCaps {
                        units: route.units.len() + 2,
                        bins: route.bins.len() + 1,
                        trees: route.bins.iter().map(Vec::len).max().unwrap_or(0) + 1,
                        draws: draws + 1,
                        coords: l_cap,
                        chunks: 1 << l_cap,
                        slots: run
                            .argue
                            .gkr
                            .iter()
                            .map(|p| p.layers.len())
                            .max()
                            .unwrap_or(0)
                            + 1,
                        stair: None,
                    };
                    let (route_arena, hashed) = route_arena_at(&route, caps).expect("admitted");
                    let mut words: Vec<LfmWord> = vec![ext_word(&run.z)];
                    words.extend(run.alpha_powers.iter().map(ext_word));
                    words.push(ext_word(&run.beta));
                    let route_at = words.len();
                    words.extend(route_arena.iter().map(|&w| base_word(FE::from(w))));
                    let wires_at = words.len();
                    push_routed_words(&mut words, &run.argue.bus_outputs, &run.argue.gkr, caps)
                        .expect("packed");
                    let rest_at = words.len();
                    push_batched_words_after_g(&mut words, run.argue);
                    // The program.
                    let mut b = LfmBuilder::new()
                        .with_wrap_hash(super::edsl::WrapHash::Blake3)
                        .with_b3_lean(true);
                    let arena = b.declare_arena(words.len() as u32);
                    let mut at = 0u32;
                    let mut take = |b: &mut LfmBuilder| {
                        at += 1;
                        b.hint_word(arena, at - 1).as_ext()
                    };
                    let z = take(&mut b);
                    let alpha_powers: Vec<Ext> =
                        (0..run.alpha_powers.len()).map(|_| take(&mut b)).collect();
                    let beta = take(&mut b);
                    assert_eq!(at as usize, route_at);
                    let (heads, members, cells) =
                        emit_route_cells(&mut b, arena, &mut at, 0, 'F', caps).expect("cells");
                    for (&cell, &w) in cells.iter().zip(&hashed) {
                        let c = b.felt_const(FE::from(w));
                        b.assert_eq(cell, c);
                    }
                    assert_eq!(at as usize, wires_at);
                    let (outputs, bins) = hint_routed_wires(&mut b, arena, &mut at, heads, caps);
                    assert_eq!(at as usize, rest_at);
                    let store = hint_batched_after_g(&mut b, arena, &mut at, run.shapes, run.plan);
                    assert_eq!(at as usize, words.len());
                    let mut t = WhirTranscript::for_builder(&mut b);
                    let (claims, outs, mut dual) =
                        emit_routed_group_g(&mut b, &mut t, &outputs, &bins, &members, &route);
                    let xi: Vec<Ext> = (0..run.plan.num_vars)
                        .map(|_| dual.sample_ext(&mut b))
                        .collect();
                    let mut t = dual.collapse(&mut b);
                    let pairs: Vec<TablePairWires<'_>> = run
                        .shapes
                        .iter()
                        .zip(&claims)
                        .map(|(shape, claim)| TablePairWires {
                            global: Some(PairWires {
                                claim,
                                bus: shape.bus,
                                z,
                                alpha_powers: &alpha_powers,
                            }),
                            local: None,
                        })
                        .collect();
                    let reduces = store.reduces();
                    let tables = emit_argue_rest_xi(
                        &mut b,
                        &mut t,
                        &BatchedArgueWires {
                            bus_outputs: &store.bus_outputs,
                            gkr: &store.gkr,
                            constraint: &store.constraint,
                            factor_values: &store.factor_values,
                            reduces: &reduces,
                        },
                        run.shapes,
                        run.plan,
                        &pairs,
                        false,
                        beta,
                        Some(xi),
                        None,
                    );
                    for (p, q) in &outs {
                        b.public(p.as_cell());
                        b.public(q.as_cell());
                    }
                    for (point, columns) in &tables {
                        for w in point.iter().chain(columns) {
                            b.public(w.as_cell());
                        }
                    }
                    let next = t.sample_ext(&mut b);
                    b.public(next.as_cell());
                    let program = compile(b.finish());
                    let run_on = |a: Vec<LfmWord>| -> Result<Vec<FEE>, String> {
                        execute(&program, &[a])
                            .map(|exec| {
                                exec.public_words
                                    .iter()
                                    .map(|(_, w)| word_as_ext(w).expect("ext"))
                                    .collect()
                            })
                            .map_err(|e| format!("{e:?}"))
                    };
                    let host = run.host.clone().expect("the host verifies its own argue");
                    let mut want: Vec<FEE> = Vec::new();
                    for (p, q) in table_outputs(&run) {
                        want.extend([p, q]);
                    }
                    for claim in &host {
                        want.extend(claim.point.iter().copied());
                        want.extend(claim.column_values.iter().copied());
                    }
                    want.push(run.host_next);
                    let got = run_on(words.clone()).unwrap_or_else(|e| panic!("{what}: {e}"));
                    assert_eq!(got, want, "{what}: the routed walk is the host's");
                    println!(
                        "{what}: bins {:?}, caps {caps:?}, {} instructions",
                        route.bins,
                        program.instrs.len()
                    );
                    // The dead bin's first half piece (slot 0: no rounds, `2·T` pieces).
                    let dead: usize = (0..route.bins.len())
                        .map(|_| {
                            (0..caps.slots)
                                .map(|k| 10 * k + 8 * caps.trees)
                                .sum::<usize>()
                        })
                        .sum();
                    let mut f = words.clone();
                    f[wires_at + 2 * caps.units + dead] = ext_word(&FEE::from(7u64));
                    assert!(run_on(f).is_err(), "{what}: junk in the dead bin");
                },
            );
        }
    }
}

/// ★ Route 2, B6 (kinds slice 5b in production form): a table's C-phase term at a data height
/// (`route2_phase_c::emit_term_at_height`: unary height cells, admitted heights `2..=6`) equals
/// the leg's own `emit_table_term` at the table's height, for four kinds (a shifted table, an
/// unshifted one, fans of 5 and 7 interactions) at heights 2..=6, under pseudo-random challenges,
/// claim point, factor values and padding. A height below the kind's lowest admitted one has no
/// execution.
#[test]
fn a_term_at_a_data_height_is_the_legs_term() {
    use super::route2_phase_c::emit_term_at_height;
    use super::whir_batch::{PairWires, TablePairWires, TermContext, emit_table_term};
    use super::whir_poly::emit_challenge_powers;
    use super::word::base_word;
    const LO: usize = 2;
    const CAP: usize = 6;
    let kinds: [(&str, fn() -> Air); 4] = [
        ("shifted", || air(true)),
        ("unshifted", || air(false)),
        ("fan5", || fan(5)),
        ("fan7", || fan(7)),
    ];
    for (name, make) in kinds {
        for n in 1..=CAP {
            let fixture = Fixture {
                airs: vec![(make(), n)],
                pack: GkrPack::Off,
                ladder: GkrLadder::DoubleC2,
            };
            let layouts = fixture.layouts();
            let buses = fixture.buses(&layouts);
            let shape = TableShape {
                ir: layouts[0].shape(),
                bus: &buses[0],
                kinds: layouts[0].kinds(),
                num_columns: layouts[0].num_columns(),
                num_vars: layouts[0].num_vars(),
            };
            let v = pseudo(0x5B + 97 * n as u64 + name.len() as u64, 64);
            let mut it = v.into_iter();
            let mut next =
                |k: usize| -> Vec<FEE> { (0..k).map(|_| it.next().expect("values")).collect() };
            let r = next(CAP);
            let xi = next(CAP);
            let (lambda, beta, z, alpha, pad) = {
                let x = next(5);
                (x[0], x[1], x[2], x[3], x[4])
            };
            let k = super::whir_bus::claim_point_vars(shape.bus.len(), 0);
            let interaction = next(k);
            let row = next(n);
            let factors = pseudo(0xFAC + n as u64, shape.sources().len());
            let mut b = LfmBuilder::new()
                .with_wrap_hash(super::edsl::WrapHash::Blake3)
                .with_b3_lean(true);
            let arena = b.declare_arena(CAP as u32);
            let unary: Vec<_> = (0..CAP as u32).map(|i| b.hint_felt(arena, i)).collect();
            let ext = |b: &mut LfmBuilder, xs: &[FEE]| -> Vec<Ext> {
                xs.iter().map(|x| b.ext_const(x)).collect()
            };
            let rw = ext(&mut b, &r);
            let xw = ext(&mut b, &xi);
            let l = b.ext_const(&lambda);
            let l2 = b.emul(l, l);
            let l3 = b.emul(l2, l);
            let bw = b.ext_const(&beta);
            let betas = emit_challenge_powers(&mut b, bw, shape.ir.num_roots());
            let zw = b.ext_const(&z);
            let aw = b.ext_const(&alpha);
            let alphas = emit_challenge_powers(&mut b, aw, alpha_powers_read(shape.bus).max(1));
            let iw = ext(&mut b, &interaction);
            let roww = ext(&mut b, &row);
            let fw = ext(&mut b, &factors);
            let padw = b.ext_const(&pad);
            let ctx = TermContext {
                r: &rw,
                xi: &xw,
                betas: &betas,
                lambdas: [l, l2, l3],
                lambda4: None,
            };
            let zero = b.ext_const(&FEE::zero());
            let full: Vec<Ext> = iw.iter().chain(&roww).copied().collect();
            let claim = (full, zero, zero);
            let native = emit_table_term(
                &mut b,
                &shape,
                TablePairWires {
                    global: Some(PairWires {
                        claim: &claim,
                        bus: shape.bus,
                        z: zw,
                        alpha_powers: &alphas,
                    }),
                    local: None,
                },
                &fw,
                &ctx,
                Some(padw),
            );
            let claim_row: Vec<Ext> = (0..CAP)
                .map(|i| roww.get(i).copied().unwrap_or(zero))
                .collect();
            let counted = emit_term_at_height(
                &mut b,
                &shape,
                &unary,
                LO,
                &iw,
                &claim_row,
                zw,
                &alphas,
                &fw,
                &ctx,
                Some(padw),
            );
            b.public(native.as_cell());
            b.public(counted.as_cell());
            let program = compile(b.finish());
            let words: Vec<LfmWord> = (0..CAP)
                .map(|i| base_word(FE::from(u64::from(n > i))))
                .collect();
            let what = format!("{name} at height {n}");
            match execute(&program, &[words]) {
                Ok(exec) => {
                    assert!(n >= LO, "{what}: a height below the admitted ones executed");
                    let got: Vec<FEE> = exec
                        .public_words
                        .iter()
                        .map(|(_, w)| word_as_ext(w).expect("ext"))
                        .collect();
                    assert_ne!(got[0], FEE::zero(), "{what}: a term, not zero");
                    assert_eq!(got[0], got[1], "{what}: the term at a data height");
                }
                Err(e) => assert!(n < LO, "{what}: {e:?}"),
            }
        }
    }
}

/// ★ Route 2, B5 + B6 at data shape: a routed group's phase C from its routed stream, every count
/// a cell. After the routed phase G: phase C's entry (`ξ` over `K` slots counted by the group's
/// unary height, the present claims as one bounded segment, `λ`), the claimed sum over present
/// members, the counted constraint rounds (round values padded to the largest reachable degree,
/// dead slots zeros, the degree a one-hot), each member's term at its data height
/// (`emit_term_at_height` on unary height cells), the rebuilt sum with the counted padding asserted
/// equal to the residual (the host's `BatchMismatch`), the factor values absorbed by presence; then
/// the claim reductions as the leg's (per block: Rd at data height is not built). The verdict and
/// the next draw equal the host's `verify_argue`, on the plain and the packed fixture in one bin
/// and with every table alone, with spare (absent) members. A changed constraint round value has
/// no execution.
#[test]
#[cfg_attr(
    feature = "blake2b-320",
    ignore = "executes the leg on a BLAKE3 host transcript's draws (BLAKE2b-320's leg draws its own)"
)]
fn a_routed_group_phase_c_at_data_shape_is_the_host() {
    use super::route2_phase_c::{
        ClaimedMutation, RebuiltMutation, RoundsMutation, SplitMutation, emit_claim_split,
        emit_claimed_sum, emit_counted_rounds, emit_degree_onehot, emit_rebuilt_sum,
        emit_term_at_height,
    };
    use super::route2_routing::{
        RouteCaps, RouteMutation, emit_phase_c_entry, emit_route_cells, emit_routed_stream,
        hint_routed_wires, push_routed_words, route_arena_at, route_of_plan,
    };
    use super::whir_batch::{TermContext, emit_direct_columns, hint_batched_after_g};
    use super::whir_poly::emit_challenge_powers;
    use super::whir_reduce::emit_claim_reduce_verify;
    use super::word::base_word;
    const K: usize = 8;
    const DEGREES: [usize; 4] = [2, 3, 4, 6];
    let d_cap = *DEGREES.iter().max().expect("degrees");
    for (name, fixture) in [
        ("plain", Fixture::new as fn() -> Fixture),
        ("packed", Fixture::packed),
    ] {
        for cap in [27u8, 0] {
            with_run_on(
                fixture().on(GkrLadder::DoubleC2),
                cap,
                |_| {},
                |run| {
                    let what = format!("phase C at data shape, {name} cap {cap}");
                    let n = run.plan.shapes.len();
                    assert!(
                        DEGREES.contains(&run.plan.degree),
                        "{what}: a reachable degree"
                    );
                    assert!(run.plan.num_vars <= K, "{what}: K round slots");
                    let ids: Vec<usize> = (0..n).collect();
                    let route = route_of_plan(0, 'F', run.plan, &ids, &ids, cap);
                    let coords = |c: usize| c.next_power_of_two().trailing_zeros() as usize;
                    let draws = run
                        .plan
                        .bins
                        .iter()
                        .map(|bin| bin.iter().map(|&t| coords(run.plan.chunks[t].count)).sum())
                        .max()
                        .unwrap_or(0);
                    let l_cap = (0..n)
                        .map(|t| coords(run.plan.chunks[t].count))
                        .max()
                        .unwrap_or(0)
                        .max(1);
                    let caps = RouteCaps {
                        units: route.units.len() + 2,
                        bins: route.bins.len() + 1,
                        trees: route.bins.iter().map(Vec::len).max().unwrap_or(0) + 1,
                        draws: draws + 1,
                        coords: l_cap,
                        chunks: 1 << l_cap,
                        slots: run
                            .argue
                            .gkr
                            .iter()
                            .map(|p| p.layers.len())
                            .max()
                            .unwrap_or(0)
                            + 1,
                        stair: None,
                    };
                    // Members: the routed stream's (`caps.units`, present a prefix: the tables).
                    let m_cap = caps.units;
                    let heights: Vec<usize> = run.plan.shapes.iter().map(|s| s.num_vars).collect();
                    let (route_arena, hashed) = route_arena_at(&route, caps).expect("admitted");
                    let bit = |x: bool| base_word(FE::from(u64::from(x)));
                    let mut words: Vec<LfmWord> = vec![ext_word(&run.z)];
                    words.extend(run.alpha_powers.iter().map(ext_word));
                    words.push(ext_word(&run.beta));
                    words.extend(route_arena.iter().map(|&w| base_word(FE::from(w))));
                    // B1-like cells: each member's height in unary, the degree's one-hot.
                    for m in 0..m_cap {
                        let h = heights.get(m).copied().unwrap_or(0);
                        words.extend((0..K).map(|i| bit(h > i)));
                    }
                    words.extend(DEGREES.iter().map(|&d| bit(d == run.plan.degree)));
                    push_routed_words(&mut words, &run.argue.bus_outputs, &run.argue.gkr, caps)
                        .expect("packed");
                    let rounds_at = words.len();
                    for k in 0..K {
                        let evals = run
                            .argue
                            .constraint
                            .rounds
                            .get(k)
                            .map_or(&[][..], |r| r.evaluations.as_slice());
                        words.extend(evals.iter().map(ext_word));
                        words.extend(std::iter::repeat_n(
                            ext_word(&FEE::zero()),
                            d_cap - evals.len(),
                        ));
                    }
                    let rest_at = words.len();
                    super::whir_batch::push_batched_words_after_g(&mut words, run.argue);
                    // The program (the claim split under `split`).
                    let build = |split: SplitMutation| -> LfmProgram {
                        let mut b = LfmBuilder::new()
                            .with_wrap_hash(super::edsl::WrapHash::Blake3)
                            .with_b3_lean(true);
                        let arena = b.declare_arena(words.len() as u32);
                        let mut at = 0u32;
                        let take = |b: &mut LfmBuilder, at: &mut u32| {
                            *at += 1;
                            b.hint_word(arena, *at - 1).as_ext()
                        };
                        let z = take(&mut b, &mut at);
                        let alpha_powers: Vec<Ext> = (0..run.alpha_powers.len())
                            .map(|_| take(&mut b, &mut at))
                            .collect();
                        let beta = take(&mut b, &mut at);
                        let (heads, members, cells) =
                            emit_route_cells(&mut b, arena, &mut at, 0, 'F', caps).expect("cells");
                        for (&cell, &w) in cells.iter().zip(&hashed) {
                            let c = b.felt_const(FE::from(w));
                            b.assert_eq(cell, c);
                        }
                        let unary = |b: &mut LfmBuilder, cells: Vec<super::builder::Felt>| {
                            match super::mask::height_cells(b, cells) {
                                super::mask::Height::Cell(c) => c,
                                super::mask::Height::Const { .. } => unreachable!("cells"),
                            }
                        };
                        let member_heights: Vec<Vec<super::builder::Felt>> = (0..m_cap)
                            .map(|_| {
                                let cells = (0..K)
                                    .map(|_| {
                                        at += 1;
                                        b.hint_felt(arena, at - 1)
                                    })
                                    .collect();
                                unary(&mut b, cells)
                            })
                            .collect();
                        let bits: Vec<super::builder::Felt> = DEGREES
                            .iter()
                            .map(|_| {
                                at += 1;
                                b.hint_felt(arena, at - 1)
                            })
                            .collect();
                        let _ = emit_degree_onehot(&mut b, &bits, &DEGREES);
                        // The group's num_vars_max in unary: the OR of the members' heights.
                        let one = b.felt_const(FE::one());
                        let nv: Vec<super::builder::Felt> = (0..K)
                            .map(|i| {
                                let mut none = one;
                                for h in &member_heights {
                                    let not = b.sub(one, h[i]);
                                    none = b.mul(none, not);
                                }
                                b.sub(one, none)
                            })
                            .collect();
                        let (outputs, bins) =
                            hint_routed_wires(&mut b, arena, &mut at, heads, caps);
                        assert_eq!(at as usize, rounds_at);
                        let rounds: Vec<Vec<Ext>> = (0..K)
                            .map(|_| (0..d_cap).map(|_| take(&mut b, &mut at)).collect())
                            .collect();
                        assert_eq!(at as usize, rest_at);
                        let store =
                            hint_batched_after_g(&mut b, arena, &mut at, run.shapes, run.plan);
                        assert_eq!(at as usize, words.len());
                        // G.
                        let mut t = WhirTranscript::for_builder(&mut b);
                        let (claims, dual) = emit_routed_stream(
                            &mut b,
                            &mut t,
                            &outputs,
                            &bins,
                            &members,
                            RouteMutation::Honest,
                        );
                        // C: entry, claimed sum, counted rounds.
                        let (xis, lambda, mut t) = emit_phase_c_entry(
                            &mut b,
                            &dual,
                            &nv,
                            &members,
                            &claims,
                            RouteMutation::Honest,
                        );
                        let present: Vec<super::builder::Felt> =
                            members.iter().map(|m| m.present).collect();
                        let pairs: Vec<(Ext, Ext)> = claims.iter().map(|c| (c.p, c.q)).collect();
                        let claimed = emit_claimed_sum(
                            &mut b,
                            lambda,
                            &present,
                            &pairs,
                            None,
                            ClaimedMutation::Honest,
                        );
                        let (point, residual) = emit_counted_rounds(
                            &mut b,
                            &mut t,
                            claimed,
                            &nv,
                            (&bits, &DEGREES),
                            &rounds,
                            RoundsMutation::Honest,
                        );
                        // Terms at data height, each claim point split at data shape.
                        let l2 = b.emul(lambda, lambda);
                        let l3 = b.emul(l2, lambda);
                        let max_roots = run
                            .shapes
                            .iter()
                            .map(|s| s.ir.num_roots())
                            .max()
                            .unwrap_or(0);
                        let betas = emit_challenge_powers(&mut b, beta, max_roots);
                        let zero = b.ext_const(&FEE::zero());
                        let ctx = TermContext {
                            r: &point,
                            xi: &xis,
                            betas: &betas,
                            lambdas: [lambda, l2, l3],
                            lambda4: None,
                        };
                        let mut terms = Vec::with_capacity(m_cap);
                        for m in 0..m_cap {
                            if m >= n {
                                terms.push(zero);
                                continue;
                            }
                            let k = super::whir_bus::claim_point_vars(run.shapes[m].bus.len(), 0);
                            let (interaction, row) = emit_claim_split(
                                &mut b,
                                &claims[m],
                                &members[m].chunks,
                                k,
                                &member_heights[m],
                                split,
                            );
                            terms.push(emit_term_at_height(
                                &mut b,
                                &run.shapes[m],
                                &member_heights[m],
                                1,
                                &interaction,
                                &row,
                                z,
                                &alpha_powers,
                                &store.factor_values[m],
                                &ctx,
                                None,
                            ));
                        }
                        let rebuilt = emit_rebuilt_sum(
                            &mut b,
                            lambda,
                            false,
                            &present,
                            &terms,
                            &member_heights,
                            &nv,
                            &point,
                            RebuiltMutation::Honest,
                        );
                        b.assert_eq_ext(rebuilt, residual);
                        for (m, values) in store.factor_values.iter().enumerate() {
                            t.absorb_exts_if(&mut b, present[m], values);
                        }
                        // Rd as the leg's (per block).
                        let reduces = store.reduces();
                        let mut tables = Vec::with_capacity(n);
                        for (m, shape) in run.shapes.iter().enumerate() {
                            let at = &point[..shape.num_vars];
                            let sources = shape.sources();
                            match (run.plan.shapes[m].shifted, &reduces[m]) {
                                (true, Some(reduce)) => {
                                    let r = emit_claim_reduce_verify(
                                        &mut b,
                                        &mut t,
                                        reduce,
                                        &sources,
                                        &store.factor_values[m],
                                        at,
                                        shape.num_columns,
                                    );
                                    tables.push((r.point, r.column_values));
                                }
                                _ => {
                                    let cols = emit_direct_columns(
                                        &mut b,
                                        &sources,
                                        &store.factor_values[m],
                                        shape.num_columns,
                                    );
                                    tables.push((at.to_vec(), cols));
                                }
                            }
                        }
                        for (pt, cols) in &tables {
                            for w in pt.iter().chain(cols) {
                                b.public(w.as_cell());
                            }
                        }
                        let next = t.sample_ext(&mut b);
                        b.public(next.as_cell());
                        compile(b.finish())
                    };
                    let program = build(SplitMutation::Honest);
                    let run_on = |a: Vec<LfmWord>| -> Result<Vec<FEE>, String> {
                        execute(&program, &[a])
                            .map(|exec| {
                                exec.public_words
                                    .iter()
                                    .map(|(_, w)| word_as_ext(w).expect("ext"))
                                    .collect()
                            })
                            .map_err(|e| format!("{e:?}"))
                    };
                    let host = run.host.clone().expect("the host verifies its own argue");
                    let mut want: Vec<FEE> = Vec::new();
                    for claim in &host {
                        want.extend(claim.point.iter().copied());
                        want.extend(claim.column_values.iter().copied());
                    }
                    want.push(run.host_next);
                    let got = run_on(words.clone()).unwrap_or_else(|e| panic!("{what}: {e}"));
                    assert_eq!(got, want, "{what}: the verdict is the host's");
                    println!("{what}: {} instructions", program.instrs.len());
                    let mut f = words.clone();
                    f[rounds_at] =
                        ext_word(&(word_as_ext(&f[rounds_at]).expect("ext") + FEE::one()));
                    assert!(run_on(f).is_err(), "{what}: a changed round value");
                    for split in [SplitMutation::NoShift, SplitMutation::RowFromStart] {
                        let p = build(split);
                        let moved = execute(&p, &[words.clone()]).map_or(true, |exec| {
                            let got: Vec<FEE> = exec
                                .public_words
                                .iter()
                                .map(|(_, w)| word_as_ext(w).expect("ext"))
                                .collect();
                            got != want
                        });
                        let chunked = route.units.iter().any(|u| u.chunks > 1);
                        if split != SplitMutation::NoShift || chunked {
                            assert!(moved, "{what}: {split:?} is load-bearing");
                        }
                        println!(
                            "{what}: {split:?} moves the verdict: {moved} (chunked {chunked})"
                        );
                    }
                },
            );
        }
    }
}
