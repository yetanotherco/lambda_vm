//! Gates for the stacked-evaluation weight, and for the wrapper around it.
//!
//! `weight_at` is private to the multilinear crate, so the gate is against the
//! public pair that DEFINES it — `weight_table`, the table the prover actually
//! commits, evaluated at the same point. That is a stronger comparison than the
//! host's own closed form would be: it catches an error the two closed forms
//! could share.
//!
//! The wrapper's gates are further down and are against `stacked_eval::verify`
//! itself, on a real `stacked_eval::prove` proof.

use crypto::fiat_shamir::default_transcript::DefaultTranscript;
use crypto::fiat_shamir::is_transcript::IsTranscript;
use crypto::fiat_shamir::transcript_hash::Blake3StdTranscriptHash;
use multilinear::mle::Mle;
use multilinear::stacked_eval::{
    Claimed, StackedCommitment, StackedProof, WeightShare, weight_table,
};
use multilinear::stacking::StackedLayout;
use multilinear::whir::Domain;
use multilinear::whir_chain::{ChainConfig, GrindBits};
use multilinear::whir_hash::Blake3Whir;

use crate::tables::types::{FE, FEE, GoldilocksExtension, GoldilocksField};

use super::builder::{Cell, Ext, LfmBuilder};
use super::compiler::{LfmProgram, compile};
use super::edsl::WrapHash;
use super::executor::execute;
use super::instr::Instr;
use super::validator::validate;
use super::whir_chain::{ChainShape, RoundStorage, byte_digest_words, push_round_words};
use super::whir_chain_tests::hint_rows;
use super::whir_stacked::{
    ColumnClaim, StackedChainWires, emit_stacked_verify_chains, emit_weight_at,
    stacked_verify_cost, weight_at_consts, weight_at_rows,
};
use super::whir_transcript::{SpongeEntry, WhirTranscript};
use super::word::{LfmWord, ext_word, word_as_ext};

type F = GoldilocksField;
type E = GoldilocksExtension;
type HostTranscript = DefaultTranscript<E, Blake3StdTranscriptHash>;

fn fee(v: u64) -> FEE {
    FEE::new([
        FE::from(v.wrapping_mul(6364136223846793005) >> 11),
        FE::from(v ^ 0xA5A5),
        FE::from(v.wrapping_add(7)),
    ])
}

/// One shape under test: a layout, which claimed point each column shares, and
/// the number of variables each of those points carries.
struct Shape {
    name: &'static str,
    layout: StackedLayout,
    group_of: Vec<usize>,
    group_vars: Vec<usize>,
}

fn shape(name: &'static str, heights: &[usize], n_stack: usize, group_of: Vec<usize>) -> Shape {
    let layout = StackedLayout::build(heights, n_stack).expect("the layout packs");
    let groups = group_of.iter().copied().max().map(|g| g + 1).unwrap_or(0);
    let mut group_vars = vec![usize::MAX; groups];
    for (column, &group) in group_of.iter().enumerate() {
        let vars = layout.placements()[column].num_vars;
        if group_vars[group] == usize::MAX {
            group_vars[group] = vars;
        }
        assert_eq!(
            group_vars[group], vars,
            "{name}: columns sharing a point must share a height"
        );
    }
    Shape {
        name,
        layout,
        group_of,
        group_vars,
    }
}

/// The shapes: one polynomial with every column the same height and two
/// distinct points; columns of MIXED heights, so prefix lengths differ inside
/// one polynomial; and a stack that spills into more than one polynomial.
fn shapes() -> Vec<Shape> {
    vec![
        shape(
            "eight equal columns, two points",
            &[3; 8],
            6,
            (0..8).map(|c| c % 2).collect(),
        ),
        shape(
            "mixed heights, one point each",
            &[4, 3, 3, 2, 2, 5],
            6,
            vec![0, 1, 1, 2, 2, 3],
        ),
        shape(
            "twelve columns spilling into two polynomials",
            &[3; 12],
            6,
            (0..12).map(|c| c % 3).collect(),
        ),
        shape("one column filling the stack", &[5, 5], 5, vec![0, 1]),
    ]
}

fn arena_words(shape: &Shape) -> usize {
    shape.layout.n_stack() + shape.group_vars.iter().sum::<usize>() + shape.group_of.len()
}

/// Hints `at`, then each group's point, then every column's weight — the order
/// [`weight_arena`] fills.
fn weight_program(shape: &Shape, poly: usize) -> LfmProgram {
    let mut b = LfmBuilder::new().with_wrap_hash(WrapHash::Blake3);
    let arena = b.declare_arena(arena_words(shape) as u32);
    let mut idx = 0u32;
    let next = |b: &mut LfmBuilder, idx: &mut u32| -> Ext {
        let cell = b.hint_word(arena, *idx).as_ext();
        *idx += 1;
        cell
    };

    let mut at = Vec::with_capacity(shape.layout.n_stack());
    for _ in 0..shape.layout.n_stack() {
        at.push(next(&mut b, &mut idx));
    }
    let mut points: Vec<Vec<Ext>> = Vec::with_capacity(shape.group_vars.len());
    for &vars in &shape.group_vars {
        let mut point = Vec::with_capacity(vars);
        for _ in 0..vars {
            point.push(next(&mut b, &mut idx));
        }
        points.push(point);
    }
    let mut weights = Vec::with_capacity(shape.group_of.len());
    for _ in 0..shape.group_of.len() {
        weights.push(next(&mut b, &mut idx));
    }

    let claims: Vec<ColumnClaim<'_>> = shape
        .group_of
        .iter()
        .enumerate()
        .map(|(column, &group)| ColumnClaim {
            point: &points[group],
            weight: weights[column],
        })
        .collect();

    let weight = emit_weight_at(&mut b, &shape.layout, poly, &claims, &at);
    b.public(weight.as_cell());

    let program = compile(b.finish());
    validate(&program).expect("the weight leg must be admissible");
    program
}

fn weight_arena(at: &[FEE], points: &[Vec<FEE>], weights: &[FEE]) -> Vec<LfmWord> {
    let mut words: Vec<LfmWord> = at.iter().map(ext_word).collect();
    for point in points {
        words.extend(point.iter().map(ext_word));
    }
    words.extend(weights.iter().map(ext_word));
    words
}

/// ★ F1 for the weight, on every shape and every polynomial of it.
#[test]
fn the_weight_leg_emits_its_closed_form() {
    for shape in shapes() {
        for poly in 0..shape.layout.num_polys() {
            let program = weight_program(&shape, poly);
            let measured = program.instrs.len() - arena_words(&shape) - 1;
            let predicted =
                weight_at_rows(&shape.layout, poly, &shape.group_of) + weight_at_consts();
            println!(
                "weight [{}] poly {poly}: {measured:>4} rows emitted, {predicted:>4} predicted",
                shape.name
            );
            assert_eq!(
                measured, predicted,
                "{}: polynomial {poly} must emit its closed form",
                shape.name
            );
        }
    }
}

/// ★ The leg computes what the committed weight table evaluates to.
#[test]
fn the_weight_leg_computes_what_the_host_computes() {
    for shape in shapes() {
        let n_stack = shape.layout.n_stack();
        for seed in [0x31u64, 0x77] {
            let at: Vec<FEE> = (0..n_stack).map(|i| fee(seed + i as u64)).collect();
            let points: Vec<Vec<FEE>> = shape
                .group_vars
                .iter()
                .enumerate()
                .map(|(group, &vars)| {
                    (0..vars)
                        .map(|i| fee(seed * 13 + (group * 100 + i) as u64))
                        .collect()
                })
                .collect();
            let weights: Vec<FEE> = (0..shape.group_of.len())
                .map(|c| fee(seed * 29 + 1 + c as u64))
                .collect();

            for poly in 0..shape.layout.num_polys() {
                let shares: Vec<WeightShare<'_, _>> = shape
                    .layout
                    .placements()
                    .iter()
                    .enumerate()
                    .filter(|(_, place)| place.poly == poly)
                    .map(|(column, place)| WeightShare {
                        offset: place.offset,
                        point: &points[shape.group_of[column]],
                        scale: weights[column],
                    })
                    .collect();
                let table: Mle<_> =
                    weight_table(&shares, n_stack).expect("the weight table builds");
                let want = table
                    .evaluate(&at)
                    .expect("the table takes the stack's point");

                let program = weight_program(&shape, poly);
                let arena = weight_arena(&at, &points, &weights);
                let exec = execute(&program, &[arena], &crate::hash_pin::LEVELS_HASH_SOCKET)
                    .expect("the weight leg executes");
                let got = word_as_ext(&exec.public_words[0].1).expect("a published weight");
                assert_eq!(
                    got, want,
                    "{}: polynomial {poly} at seed {seed:#x} disagrees with the committed \
                     weight table",
                    shape.name
                );
            }
        }
    }
}

/// ★ `multilinear::challenge_powers` is REACHABLE from this crate, and means
/// what the batching weights need it to mean.
///
/// Without this, item 0's visibility change is a check that cannot fail: a
/// `pub` item with no consumer draws no warning and no test, so "the emitter
/// can gate against it" would be a claim nothing stands behind until the
/// stacked wiring lands. This is the cheapest thing that fails if the
/// visibility is reverted — it would not compile — and it pins the semantics
/// the γ-powers leg will be gated against: `[1, γ, γ², …]`, the FIRST weight
/// one and not γ, which is the end that is easy to get wrong.
#[test]
fn challenge_powers_is_reachable_and_starts_at_one() {
    let gamma = fee(0x51);
    let powers = multilinear::challenge_powers::<
        math::field::extensions_goldilocks::Degree3GoldilocksExtensionField,
    >(&gamma, 4);
    let want = [FEE::one(), gamma, gamma * gamma, gamma * gamma * gamma];
    assert_eq!(powers.len(), want.len(), "one weight per source");
    for (i, (got, expected)) in powers.iter().zip(&want).enumerate() {
        assert_eq!(got, expected, "gamma^{i}");
    }
}

// ───────────────────────── `stacked_eval::verify`, whole ─────────────────────
//
// The weight above is one closure inside it. What follows gates the wrapper:
// the column values absorbed, the batching draw, and one chain per stacked
// polynomial with the transcript THREADED through them.

/// One group under test: its columns' heights, the stack they pack into, which
/// columns settle at a shared point, and the chain posture.
struct Group {
    name: &'static str,
    heights: Vec<usize>,
    n_stack: usize,
    /// `group_of[column]` names the claimed point the column shares. Columns in
    /// one group must share a height, because a point is on the column's own
    /// cube.
    group_of: Vec<usize>,
    num_queries: usize,
    grind: u8,
}

/// The groups: one polynomial with a single shared point (the epoch's common
/// case — one table's sumcheck leaves all of its columns at one point); twelve
/// columns SPILLING into two polynomials, which is the only shape that pays the
/// threading twice; mixed heights, so prefix lengths differ inside one
/// polynomial and three distinct points are live at once; and one column
/// FILLING the stack, whose prefix indicator is empty.
///
/// ⚠ Grind 0 is not a smaller grind 8, for the chain suite's own reason: with no
/// query grind the query phase is entered with a candidate still in hand, which
/// is a branch of the schedule the production posture never takes.
fn groups() -> Vec<Group> {
    vec![
        Group {
            name: "six equal columns, one polynomial, one shared point",
            heights: vec![3; 6],
            n_stack: 6,
            group_of: vec![0; 6],
            num_queries: 3,
            grind: 8,
        },
        Group {
            name: "twelve columns spilling into two polynomials, three points",
            heights: vec![3; 12],
            n_stack: 6,
            group_of: (0..12).map(|c| c % 3).collect(),
            num_queries: 3,
            grind: 8,
        },
        Group {
            name: "mixed heights, three points, no grind",
            heights: vec![4, 3, 3, 2, 2],
            n_stack: 6,
            group_of: vec![0, 1, 1, 2, 2],
            num_queries: 3,
            grind: 0,
        },
        Group {
            name: "one column filling the stack",
            heights: vec![5],
            n_stack: 5,
            group_of: vec![0],
            num_queries: 3,
            grind: 8,
        },
    ]
}

fn group_config(group: &Group) -> ChainConfig {
    ChainConfig {
        log_blowup: 2,
        log_folding: 2,
        num_queries: group.num_queries,
        grind: GrindBits::uniform(group.grind),
        format: multilinear::whir_chain::ChainFormat::DEFAULT,
    }
}

fn pseudo_column(num_vars: usize, seed: u64) -> Mle<F> {
    Mle::new(
        (0..1u64 << num_vars)
            .map(|i| {
                FE::from(
                    i.wrapping_mul(0x2545_F491_4F6C_DD1D)
                        .wrapping_add(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15))
                        >> 13,
                )
            })
            .collect(),
    )
    .expect("a cube")
}

/// Everything one group's run needs on both sides.
struct Fixture {
    name: &'static str,
    layout: StackedLayout,
    group_of: Vec<usize>,
    /// One claimed point per GROUP; columns of a group share its wires, which
    /// is what `emit_weight_at` groups on.
    points: Vec<Vec<FEE>>,
    values: Vec<FEE>,
    /// Each polynomial's root, two words.
    root_words: Vec<[LfmWord; 2]>,
    proof: StackedProof<F, E>,
    domain: Domain<F>,
    shape: ChainShape,
    /// The batching challenge the HOST verifier draws first: its transcript
    /// fed the claimed values alone.
    gamma: FEE,
}

/// Commits, proves and verifies one group on the host under BLAKE3
/// (`Blake3Whir`, the `Blake3Std` transcript), one chain a polynomial.
fn fixture(group: &Group) -> Fixture {
    let config = group_config(group);
    let layout = StackedLayout::build(&group.heights, group.n_stack).expect("the layout packs");
    let columns: Vec<Mle<F>> = group
        .heights
        .iter()
        .enumerate()
        .map(|(c, &height)| pseudo_column(height, 17 + 13 * c as u64))
        .collect();
    let borrowed = multilinear::stacking::borrow(&columns);

    let count = group.group_of.iter().copied().max().map_or(0, |g| g + 1);
    let mut points: Vec<Vec<FEE>> = Vec::with_capacity(count);
    for g in 0..count {
        let first = group
            .group_of
            .iter()
            .position(|&x| x == g)
            .expect("every group has a column");
        let vars = group.heights[first];
        for (column, &of) in group.group_of.iter().enumerate() {
            assert!(
                of != g || group.heights[column] == vars,
                "{}: columns sharing a point share a height",
                group.name
            );
        }
        points.push(
            (0..vars)
                .map(|i| fee(0x5eed + (g * 37 + i) as u64))
                .collect(),
        );
    }
    let per_column: Vec<Vec<FEE>> = group.group_of.iter().map(|&g| points[g].clone()).collect();
    let values: Vec<FEE> = columns
        .iter()
        .enumerate()
        .map(|(c, column)| {
            column
                .evaluate_in::<E>(&per_column[c])
                .expect("a column takes its own point")
        })
        .collect();

    let stacked =
        StackedCommitment::<F, Blake3Whir>::commit(layout.clone(), &borrowed, None, &config)
            .expect("the group commits");
    let roots = stacked.roots();
    let mut proving = HostTranscript::new(&[]);
    let proof = multilinear::stacked_eval::prove::<F, E, _, Blake3Whir, _>(
        &stacked,
        &borrowed,
        None,
        &Claimed::PerColumn(&per_column),
        &values,
        &config,
        &mut proving,
    )
    .expect("the group proves");
    multilinear::stacked_eval::verify::<F, E, _, Blake3Whir>(
        &proof,
        stacked.layout(),
        &roots,
        &Claimed::PerColumn(&per_column),
        &values,
        stacked.domain(),
        &config,
        &mut HostTranscript::new(&[]),
    )
    .expect("the control proof must verify");
    let mut host = HostTranscript::new(&[]);
    for v in &values {
        host.append_field_element(v);
    }

    Fixture {
        name: group.name,
        shape: ChainShape::for_hash(&config, layout.n_stack(), WrapHash::Blake3),
        layout,
        group_of: group.group_of.clone(),
        points,
        values,
        root_words: roots.iter().map(byte_digest_words).collect(),
        proof,
        domain: stacked.domain().clone(),
        gamma: host.sample_field_element(),
    }
}

/// Where every wire of the wrapper lives. Built once and used by both the
/// program and the arena filler, so the two cannot drift.
struct Arena {
    group_at: Vec<u32>,
    values_at: u32,
    poly_at: Vec<u32>,
    total: u32,
}

impl Arena {
    fn new(fixture: &Fixture) -> Self {
        let mut at = 0u32;
        let mut group_at = Vec::with_capacity(fixture.points.len());
        for point in &fixture.points {
            group_at.push(at);
            at += point.len() as u32;
        }
        let values_at = at;
        at += fixture.values.len() as u32;
        let mut poly_at = Vec::with_capacity(fixture.layout.num_polys());
        for _ in 0..fixture.layout.num_polys() {
            poly_at.push(at);
            // The root's two words, the final value, then the chain's rounds.
            at += 3 + RoundStorage::words(&fixture.shape);
        }
        Self {
            group_at,
            values_at,
            poly_at,
            total: at,
        }
    }
}

/// The wrapper over one chain a polynomial
/// ([`emit_stacked_verify_chains`]), its batching challenge published.
fn stacked_program(fixture: &Fixture) -> LfmProgram {
    let at = Arena::new(fixture);
    let mut b = LfmBuilder::new().with_wrap_hash(WrapHash::Blake3);
    let arena = b.declare_arena(at.total);
    let mut transcript = WhirTranscript::for_builder(&mut b);

    let points: Vec<Vec<Ext>> = fixture
        .points
        .iter()
        .enumerate()
        .map(|(g, point)| {
            (0..point.len() as u32)
                .map(|i| b.hint_word(arena, at.group_at[g] + i).as_ext())
                .collect()
        })
        .collect();
    let values: Vec<Ext> = (0..fixture.values.len() as u32)
        .map(|i| b.hint_word(arena, at.values_at + i).as_ext())
        .collect();

    let mut roots: Vec<Vec<Cell>> = Vec::new();
    let mut finals: Vec<Ext> = Vec::new();
    let mut storage: Vec<RoundStorage> = Vec::new();
    for poly in 0..fixture.layout.num_polys() {
        let base = at.poly_at[poly];
        roots.push(vec![b.hint_word(arena, base), b.hint_word(arena, base + 1)]);
        finals.push(b.hint_word(arena, base + 2).as_ext());
        storage.push(RoundStorage::hint(&mut b, arena, base + 3, &fixture.shape));
    }

    let openings: Vec<_> = storage.iter().map(RoundStorage::openings).collect();
    let wires: Vec<Vec<_>> = storage
        .iter()
        .zip(&openings)
        .map(|(chain, (current, next))| chain.wires(current, next))
        .collect();
    let chains: Vec<StackedChainWires<'_>> = (0..fixture.layout.num_polys())
        .map(|poly| StackedChainWires {
            rounds: &wires[poly],
            roots: &roots[poly],
            final_value: finals[poly],
        })
        .collect();
    let claimed_at: Vec<&[Ext]> = fixture
        .group_of
        .iter()
        .map(|&g| points[g].as_slice())
        .collect();

    let gamma = emit_stacked_verify_chains(
        &mut b,
        &mut transcript,
        &fixture.layout,
        &chains,
        &claimed_at,
        &values,
        None,
        &fixture.shape,
        &fixture.domain,
    );
    b.public(gamma.as_cell());

    let program = compile(b.finish());
    validate(&program).expect("the stacked leg must be admissible");
    program
}

/// The arena in the order [`stacked_program`] hints it.
fn stacked_arena(fixture: &Fixture, proof: &StackedProof<F, E>) -> Vec<LfmWord> {
    let mut words: Vec<LfmWord> = Vec::new();
    for point in &fixture.points {
        words.extend(point.iter().map(ext_word));
    }
    words.extend(fixture.values.iter().map(ext_word));
    for (poly, chain) in proof.polys.iter().enumerate() {
        words.extend(fixture.root_words[poly]);
        words.push(ext_word(&chain.final_value));
        push_round_words(&mut words, &fixture.shape, chain);
    }
    words
}

/// ★ GATE ONE: the wrapper executes on a proof `stacked_eval::verify` accepts,
/// and draws the batching challenge the HOST drew.
///
/// Every challenge the machine derives feeds a refusal — the chain's final
/// check, its out-of-domain checks, its openings — so executing IS the stream
/// comparison. The published gamma turns the one thing that would otherwise
/// show up only as an absence of execution, the position of the draw relative
/// to the column absorbs, into a named assertion. And a chain's tamper — its
/// final value, in the LAST polynomial, so the threading reaches it — is
/// refused by both sides.
#[test]
fn the_stacked_verify_executes_on_a_proof_the_host_accepts() {
    for group in groups() {
        let fixture = fixture(&group);
        let program = stacked_program(&fixture);
        let arena = stacked_arena(&fixture, &fixture.proof);
        let exec = execute(&program, &[arena], &crate::hash_pin::LEVELS_HASH_SOCKET)
            .unwrap_or_else(|e| {
                panic!(
                    "{}: the machine must execute the host's proof: {e:?}",
                    fixture.name
                )
            });
        let gamma = word_as_ext(&exec.public_words[0].1).expect("a published challenge");
        assert_eq!(
            gamma, fixture.gamma,
            "{}: the batching challenge must be the one the host verifier sampled",
            fixture.name
        );
        let mut forged = fixture.proof.clone();
        let last = forged.polys.len() - 1;
        forged.polys[last].final_value += FEE::one();
        assert!(
            execute(
                &program,
                &[stacked_arena(&fixture, &forged)],
                &crate::hash_pin::LEVELS_HASH_SOCKET
            )
            .is_err(),
            "{}: the last chain's final value off must have no execution",
            fixture.name
        );
    }
}

/// ★ GATE TWO: the compressions against the program emitted, and every arena
/// word hinted once.
#[test]
fn the_stacked_verify_emits_its_closed_form() {
    for group in groups() {
        let fixture = fixture(&group);
        let program = stacked_program(&fixture);
        let at = Arena::new(&fixture);
        let cost = stacked_verify_cost(
            &fixture.layout,
            &fixture.group_of,
            &fixture.shape,
            SpongeEntry::fresh_for(WrapHash::Blake3),
        );
        assert_eq!(
            hint_rows(&program),
            at.total as usize,
            "{}: every arena word is hinted exactly once",
            fixture.name
        );
        let compressions = program
            .instrs
            .iter()
            .filter(|i| matches!(i, Instr::Blake3(_)))
            .count();
        println!(
            "stacked [{}]: {compressions} compressions, {} predicted; {} instructions",
            fixture.name,
            cost.perms(),
            program.instrs.len(),
        );
        assert_eq!(compressions, cost.perms(), "{}: compressions", fixture.name);
    }
}

/// ★★ THE PIN: what the routing rule CHARGES a carried page, against what the
/// stack BILLS for one — read off [`stacked_verify_cost`], never asserted
/// against the form's own arithmetic.
///
/// `genesis::marginal_stacked_rows` is part 1's whole term, and until this
/// ran it was four terms READ off this file's cost form by hand. Two earlier
/// readings of it disagreed, each missing a term the other had, so the form is
/// pinned here by DIFFERENCING the cost of one more carried page — the only
/// definition of "marginal" that cannot miss a term.
///
/// ⛔⛔ WHY IT IS A MAXIMUM AND NOT AN EQUALITY AT EVERY PAGE. The wrapper
/// absorbs `COORDINATES_PER_EXT` per column into ONE threaded sponge and
/// squeezes once, at `f.div_ceil(4) + f.div_ceil(8) + 1`. A page is two
/// columns, six felts, which divides neither 4 nor 8 — so the cost STEPS
/// irregularly as pages are added and the per-page marginal is a SPREAD, not a
/// number. The form charges the dearest position, which is what
/// `genesis::MAX_SPONGE_MARGINAL` bounds; this walks every position in a
/// bracket and reads the spread out loud.
///
/// ⛔ AND A MARGINAL IS ONLY DEFINED INSIDE A BRACKET. The prefix-indicator term
/// grows two rows per prefix bit, so the difference across a power-of-two
/// boundary carries a stack-height change that is not a page's cost at all.
/// Every difference here is taken between two page counts whose stack stands at
/// the SAME height and in ONE polynomial, both asserted per page count rather
/// than assumed from the range.
///
/// Every bracket a block-shaped run can stand in as ONE polynomial is walked:
/// from 24 variables (17..=32 genesis pages, where the block's thirty sit) to
/// the production format's stack, `whir_stack` (27: 129..=256 pages, the last
/// bracket that fits one polynomial).
#[test]
fn the_marginal_the_routing_rule_charges_is_the_one_the_stack_bills() {
    use crate::genesis::{
        BLOCK_STACK_VARS, MAX_SPONGE_MARGINAL, PAGE_NUM_VARS, PAGE_PREPROCESSED_COLUMNS,
        STACKED_ROWS_PER_COLUMN, candidate_threshold_entries, fixed_stack_vars,
        marginal_stacked_rows,
    };

    // The posture the whole VM proof runs at (`multilinear_prove.rs:93`), and a
    // deliberately different one: the marginal must not move with either, since
    // every chain term is per-POLYNOMIAL and there is one polynomial throughout.
    // Both stack under the production format's cap, so every single-chain
    // bracket under it is reachable.
    let stack = crate::zf_format::ZfFormat::DEFAULT.whir_stack;
    let at_stack = |mut config: ChainConfig| {
        config.format.stack = stack;
        config
    };
    let shipped = at_stack(ChainConfig::with_security(
        2,
        4,
        25,
        128,
        GrindBits::uniform(20),
    ));
    let other = at_stack(ChainConfig::with_security(
        1,
        3,
        25,
        100,
        GrindBits::uniform(16),
    ));
    // The most whole pages one polynomial holds: `2 * pages * 2^18` cells fit
    // `2^stack`.
    let widest = 1usize << (stack.get() - PAGE_NUM_VARS - 1);

    let cost_at = |pages: usize, config: &ChainConfig| -> (usize, usize) {
        let columns = pages * PAGE_PREPROCESSED_COLUMNS;
        let layout = stark::multilinear_table::global_layout(
            &[(columns, PAGE_NUM_VARS)],
            config.format.stack,
        )
        .expect("a stack of whole pages");
        // ⛔ THE BRACKET GUARD, PER PAGE COUNT. A difference taken across a
        // height change or a polynomial split is not a page's marginal.
        assert_eq!(
            layout.num_polys(),
            1,
            "{pages} pages spill into {} polynomials, so this difference would span \
             two chains",
            layout.num_polys()
        );
        // A page's two preprocessed columns settle at ONE point — its own
        // table's — so the groups are the pages.
        let group_of: Vec<usize> = (0..columns)
            .map(|column| column / PAGE_PREPROCESSED_COLUMNS)
            .collect();
        let shape = ChainShape::new(config, layout.n_stack());
        let cost = stacked_verify_cost(&layout, &group_of, &shape, SpongeEntry::fresh());
        (layout.n_stack(), cost.operations())
    };

    for bracket in BLOCK_STACK_VARS..=stack.get() {
        let counts: Vec<usize> = (1..=widest)
            .filter(|&pages| fixed_stack_vars(PAGE_NUM_VARS, pages) == bracket)
            .collect();
        assert!(
            counts.len() > MAX_SPONGE_MARGINAL + 1,
            "a bracket of {} page counts cannot show a spread of {MAX_SPONGE_MARGINAL} \
             values",
            counts.len()
        );

        // The deterministic part, which is every term but the sponge's.
        let deterministic = 5 * PAGE_NUM_VARS
            + PAGE_PREPROCESSED_COLUMNS * (bracket - PAGE_NUM_VARS)
            + PAGE_PREPROCESSED_COLUMNS * STACKED_ROWS_PER_COLUMN;

        let mut marginals: Vec<usize> = Vec::with_capacity(counts.len() - 1);
        let mut sponge: Vec<usize> = Vec::with_capacity(counts.len() - 1);
        let mut previous: Option<usize> = None;
        for &pages in &counts {
            let (n_stack, cost) = cost_at(pages, &shipped);
            assert_eq!(
                n_stack, bracket,
                "{pages} pages stand at {n_stack}, not the \
                 bracket being walked"
            );
            // ⚠ THE POSTURE MUST NOT MOVE THE DIFFERENCE, executed rather than
            // argued: the same page count under a different blowup, folding,
            // security level and grind.
            let (_, elsewhere) = cost_at(pages, &other);
            if let Some(before) = previous {
                marginals.push(cost - before);
                sponge.push(cost - before - deterministic);
            }
            previous = Some(cost);
            let _ = elsewhere;
        }

        // The same walk under the other posture, differenced on its own.
        let mut elsewhere_marginals: Vec<usize> = Vec::with_capacity(counts.len() - 1);
        let mut previous: Option<usize> = None;
        for &pages in &counts {
            let (_, cost) = cost_at(pages, &other);
            if let Some(before) = previous {
                elsewhere_marginals.push(cost - before);
            }
            previous = Some(cost);
        }
        assert_eq!(
            marginals, elsewhere_marginals,
            "the per-page marginal moved with the chain posture, so a term that is \
             supposed to be per-polynomial is being charged per page"
        );

        let charged = marginal_stacked_rows(PAGE_NUM_VARS, bracket);
        let measured_max = *marginals.iter().max().expect("a walked bracket");
        let measured_min = *marginals.iter().min().expect("a walked bracket");
        println!(
            "MARGINAL PIN at bracket {bracket} ({} pages, {} differences): charged \
             {charged}, measured {measured_min}..={measured_max}, deterministic \
             {deterministic}, sponge term s = {sponge:?}",
            counts.len(),
            marginals.len(),
        );

        // (i) THE FORM IS THE MAXIMUM THE STACK BILLS — the assertion the whole
        // rule rests on, and it is EXACT rather than a bound on a bound: the
        // charge is reached at some position in the bracket, not merely never
        // exceeded.
        assert_eq!(
            measured_max, charged,
            "at bracket {bracket} the form charges {charged} and the dearest page the \
             stack bills is {measured_max}. If this is LARGER, part 1 undercharges \
             and the form must move; if SMALLER, the bound is loose and the entry \
             threshold is one too eager"
        );

        // (ii) THE SPONGE TERM IS INSIDE ITS BOUND AT EVERY POSITION, and the
        // bound is reached: a bound never reached would be a charge no page can
        // justify.
        for (index, &s) in sponge.iter().enumerate() {
            assert!(
                (1..=MAX_SPONGE_MARGINAL).contains(&s),
                "the {}th page of the bracket adds {s} sponge rows, outside \
                 1..={MAX_SPONGE_MARGINAL}",
                counts[index + 1]
            );
        }
        assert_eq!(
            *sponge.iter().max().expect("a walked bracket"),
            MAX_SPONGE_MARGINAL
        );

        // (iii) τ IS INVARIANT ACROSS THE SPREAD, which is what makes charging
        // the maximum cost nothing the rule can see: every position in the
        // bracket yields the same entry threshold as the charged marginal does.
        let tau_of = |m: usize| m.saturating_sub(PAGE_NUM_VARS) / PAGE_NUM_VARS + 1;
        let tau = candidate_threshold_entries(PAGE_NUM_VARS, bracket);
        assert_eq!(
            tau_of(charged),
            tau,
            "the closure and the live function disagree"
        );
        for &m in &marginals {
            assert_eq!(
                tau_of(m),
                tau,
                "at bracket {bracket} a page billed {m} rows implies τ = {}, against \
                 the charged {charged}'s τ = {tau}: the choice of the maximum is no \
                 longer free",
                tau_of(m)
            );
        }
    }

    // ⛔ WHERE THIS PIN'S COVERAGE STOPS, READ RATHER THAN ASSUMED. One page
    // past `widest` the stack wants one variable more than the production cap,
    // `global_layout` caps it and the columns spill into a second polynomial —
    // which is a second chain, so part 2's single-chain price stops being the
    // cost. `whir_chain_tests::the_single_chain_term_prices_a_stack_of_at_most_
    // two_hundred_fifty_six_pages` is where that limit is stated; here it is
    // only the end of the range a marginal is defined on.
    let spilled = stark::multilinear_table::global_layout(
        &[((widest + 1) * PAGE_PREPROCESSED_COLUMNS, PAGE_NUM_VARS)],
        stack,
    )
    .expect("a stack of whole pages");
    assert_eq!(
        spilled.num_polys(),
        2,
        "{} genesis pages must spill, or the bracket walk above stopped one short of \
         its own boundary",
        widest + 1
    );
    assert_eq!(spilled.n_stack(), stack.get());
}
