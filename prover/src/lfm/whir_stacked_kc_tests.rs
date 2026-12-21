//! The stacked opening's port test in every test build, BLAKE2b-320 included: a native stacked
//! opening through the value-blind body ([`kc_body::stacked::emit_stacked_chains`]) is the older
//! emitter's ([`emit_stacked_verify_chains_any`], the 160-bit build's production form) instruction
//! for instruction, scope mark for scope mark, with its chain steps at the same places.
//!
//! The emission reads only the opening's shape (layout, chain shape, domain, the points' and
//! values' counts), never a value, so the arena is hinted from the shape alone: no host proof
//! (the BLAKE3 suite's twin, `whir_b3_tests::stacked`, proves one and is not built at 160).

use multilinear::stacking::StackedLayout;
use multilinear::whir::Domain;
use multilinear::whir_chain::{
    CapPolicy, ChainConfig, FirstFold, GrindBits, GroupFold, LeafOrder, Round0Trees, WhirFolds,
};

use crate::tables::types::GoldilocksField;

use super::builder::{Cell, Ext, LfmBuilder};
use super::edsl::{NODE_WORDS, WrapHash};
use super::whir_chain::{ChainShape, RoundStorage};
use super::whir_stacked::{
    StackedChainWires, emit_stacked_verify_chains, emit_stacked_verify_chains_any,
};
use super::whir_transcript::WhirTranscript;

/// One group opening: the columns' heights on a stack of `n_stack` variables, under the round form
/// at `(shrink, 20 bits)`.
#[derive(Clone)]
struct Case {
    heights: Vec<usize>,
    n_stack: usize,
    cap: CapPolicy,
    leaves: LeafOrder,
    round0: Round0Trees,
    shrink: usize,
}

/// The chain config of `whir_b3_tests::stacked`'s round-form cases: rate 1/4, folds of four after
/// a first fold of six, grind 4, one chain a run, the counts sized for 20 bits.
fn config(case: &Case) -> ChainConfig {
    let mut cfg = ChainConfig::with_security_folds(
        2,
        4,
        WhirFolds::First(FirstFold::new(6).expect("a tested first fold")),
        case.n_stack,
        20,
        GrindBits::uniform(4),
    );
    cfg.format.group = GroupFold::Indexed;
    cfg.format.leaves = case.leaves;
    cfg.format.round0 = case.round0;
    cfg.format.cap = case.cap;
    cfg.with_whir_rounds(case.shrink, 20, case.n_stack)
        .expect("a tested shrink")
}

/// `whir_b3_tests::stacked`'s round-form cases: one tree a polynomial or one a run, natural and
/// coset leaves, three polynomials under every cap policy (and at shrink 2 uncapped), two, four,
/// five split `[4, 1]`, mixed heights.
fn cases() -> Vec<(&'static str, Case)> {
    let base = |heights: &[usize], n_stack| Case {
        heights: heights.to_vec(),
        n_stack,
        cap: CapPolicy::Off,
        leaves: LeafOrder::Natural,
        round0: Round0Trees::Each,
        shrink: 3,
    };
    let mut cases = Vec::new();
    for round0 in [Round0Trees::Each, Round0Trees::One] {
        for leaves in [LeafOrder::Natural, LeafOrder::Coset] {
            let at = |c: Case| Case {
                round0,
                leaves,
                ..c
            };
            for cap in [CapPolicy::Off, CapPolicy::Fixed(2), CapPolicy::Auto] {
                if cap == CapPolicy::Off {
                    cases.push((
                        "three polys, shrink 2",
                        at(Case {
                            shrink: 2,
                            ..base(&[9; 3], 9)
                        }),
                    ));
                }
                cases.push((
                    "three polys",
                    at(Case {
                        cap,
                        ..base(&[9; 3], 9)
                    }),
                ));
            }
            cases.push(("two polys", at(base(&[9; 2], 9))));
            cases.push(("four polys", at(base(&[9; 4], 9))));
            cases.push(("five polys split [4, 1]", at(base(&[8; 5], 8))));
            cases.push(("mixed heights", at(base(&[8, 5, 8, 3, 7, 8], 8))));
        }
    }
    cases
}

/// The trees of each run: one a polynomial, or the run's one joint tree.
fn run_trees(
    layout: &StackedLayout,
    cfg: &ChainConfig,
    shape: &ChainShape,
) -> Vec<std::ops::Range<usize>> {
    let trees = multilinear::stacked_eval::round0_trees(layout.num_polys(), cfg);
    shape
        .chains(layout.num_polys())
        .iter()
        .map(|run| {
            let first = trees
                .iter()
                .position(|t| t.start == run.start)
                .expect("a tree starts the run");
            let last = trees
                .iter()
                .position(|t| t.end == run.end)
                .expect("a tree ends the run");
            first..last + 1
        })
        .collect()
}

/// The opening's program text: each column's point, the values, then per run its roots (a node's
/// words each), its final value and its rounds, hinted; the opening through the body, or
/// (`legacy`) through the older emitter.
fn emitted(case: &Case, legacy: bool) -> String {
    use super::builder::census_hook;
    use super::whir_chain::onechain_steps;
    let cfg = config(case);
    let layout = StackedLayout::build(&case.heights, case.n_stack).expect("the layout packs");
    let shape = ChainShape::for_hash(&cfg, layout.n_stack(), WrapHash::Blake3);
    let domain = Domain::<GoldilocksField>::new(shape.domain_log[0]).expect("the first domain");
    let runs = shape.chains(layout.num_polys());
    let trees = run_trees(&layout, &cfg, &shape);
    census_hook::ON.with(|o| o.set(true));
    census_hook::N.with(|n| n.set(0));
    census_hook::MARKS.with(|m| m.borrow_mut().clear());
    let (b, steps) = onechain_steps::record(|| {
        let mut b = LfmBuilder::new()
            .with_wrap_hash(WrapHash::Blake3)
            .with_b3_lean(true);
        let mut total: u32 = case.heights.iter().sum::<usize>() as u32 + case.heights.len() as u32;
        let mut chain_at = Vec::new();
        for (run, t) in runs.iter().zip(&trees) {
            chain_at.push(total);
            total += (NODE_WORDS * t.len()) as u32 + 1 + RoundStorage::words(&shape.run(run.len()));
        }
        let arena = b.declare_arena(total);
        let mut transcript = WhirTranscript::for_builder(&mut b);
        let mut next = 0u32;
        let mut hint = |b: &mut LfmBuilder| {
            let w = b.hint_word(arena, next).as_ext();
            next += 1;
            w
        };
        let points: Vec<Vec<Ext>> = case
            .heights
            .iter()
            .map(|&h| (0..h).map(|_| hint(&mut b)).collect())
            .collect();
        let values: Vec<Ext> = case.heights.iter().map(|_| hint(&mut b)).collect();
        let mut roots: Vec<Vec<Cell>> = Vec::new();
        let mut finals: Vec<Ext> = Vec::new();
        let mut storage: Vec<RoundStorage> = Vec::new();
        for ((run, t), &base) in runs.iter().zip(&trees).zip(&chain_at) {
            let n = (NODE_WORDS * t.len()) as u32;
            roots.push((0..n).map(|i| b.hint_word(arena, base + i)).collect());
            finals.push(b.hint_word(arena, base + n).as_ext());
            storage.push(RoundStorage::hint(
                &mut b,
                arena,
                base + n + 1,
                &shape.run(run.len()),
            ));
        }
        let openings: Vec<_> = storage.iter().map(RoundStorage::openings).collect();
        let rounds: Vec<Vec<_>> = storage
            .iter()
            .zip(&openings)
            .map(|(chain, (current, next))| chain.wires(current, next))
            .collect();
        let chains: Vec<StackedChainWires<'_>> = (0..runs.len())
            .map(|i| StackedChainWires {
                rounds: &rounds[i],
                roots: &roots[i],
                final_value: finals[i],
            })
            .collect();
        let claimed: Vec<&[Ext]> = points.iter().map(Vec::as_slice).collect();
        let gamma = if legacy {
            let _cs = census_hook::Scope::new("emit_stacked_verify_chains");
            emit_stacked_verify_chains_any(
                &mut b,
                &mut transcript,
                &layout,
                &chains,
                &claimed,
                &values,
                None,
                &shape,
                &domain,
                None,
                None,
                None,
            )
        } else {
            emit_stacked_verify_chains(
                &mut b,
                &mut transcript,
                &layout,
                &chains,
                &claimed,
                &values,
                None,
                &shape,
                &domain,
            )
        };
        b.public(gamma.as_cell());
        b
    });
    census_hook::ON.with(|o| o.set(false));
    let marks = census_hook::MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
    format!("{:?} {marks:?} {steps:?}", b.instrs())
}

/// The ported stacked opening is the older emitter's, on every round-form group case (one tree a
/// polynomial or one a run, natural and coset leaves, caps, a joint leaf), at this build's node
/// width: two words under BLAKE3, three under BLAKE2b-320 (where the older emitter is the
/// production form and the body is design B's).
#[test]
fn ported_stacked_opening_matches_the_older_one_at_the_build_width() {
    let cases = cases();
    assert!(cases.iter().any(|(_, c)| c.round0 == Round0Trees::One));
    for (name, case) in cases {
        assert_eq!(
            emitted(&case, true),
            emitted(&case, false),
            "{name} ({:?}, {:?}, {:?})",
            case.round0,
            case.leaves,
            case.cap
        );
    }
}
