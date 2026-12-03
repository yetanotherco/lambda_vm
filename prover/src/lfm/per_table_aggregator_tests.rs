//! The aggregation node over real child proofs: the child harvest the block
//! tree's tests share ([`real_child`], [`child_shape`], [`child_arena_words`]),
//! nodes emitted over STARK-proved epoch wraps and proved as the next level's
//! child, and the in-order pool the tree driver runs a level on.

use crate::tables::types::{FE, FEE};

use super::builder::LfmBuilder;
use super::compiler::compile;
use super::executor::execute;
use super::transcript_replay::TranscriptReplay;
use super::word::{LfmWord, base_word};

#[test]
fn the_aggregation_publish_profile_drops_only_diagnostics() {
    use super::epoch_tests::{Publishes, epoch_program_publishing, schema_words};

    let e = super::epoch_tests::real_epoch();
    let arenas = super::epoch_tests::epoch_arena_words(&e, true);

    let run = |publishes| {
        let program = epoch_program_publishing(&e, true, publishes);
        let exec = execute(&program, &arenas, &crate::hash_pin::BLOCK_HASHER)
            .expect("the assembled verifier must execute under either profile");
        (program.instrs.len(), exec.public_words)
    };
    let (diag_instrs, diag) = run(Publishes::Diagnostic);
    let (agg_instrs, agg) = run(Publishes::Aggregation);

    // ---- the head: the pair, the id and the schema, identical cells.
    let head = 2 + 2 + schema_words(&e);
    assert_eq!(
        diag[..head],
        agg[..head],
        "the binding head must not move with the profile"
    );
    // ---- the tail: the closure's total, which both profiles publish LAST.
    //
    // ⚠ Against PRODUCTION'S OWN TARGET, one profile at a time — never by
    // comparing the two lists' last entries to each other. A published word is
    // an `(index, value)` pair, and the two indices cannot be equal: making the
    // lists different lengths is the entire point of R2. That was this
    // assertion's first form, and it failed on box A with the four field
    // elements matching exactly and only the indices differing (307 against
    // 144) — the emitter doing precisely what it should, caught by a test
    // asserting something it never meant.
    //
    // The oracle here is also stronger than the one it replaces: production's
    // COMMIT-bus balance, rather than "the other profile agrees with me".
    for (label, words) in [("Diagnostic", &diag), ("Aggregation", &agg)] {
        let (index, word) = words.last().expect("a profile publishes words");
        assert_eq!(
            *index as usize,
            words.len() - 1,
            "{label}: publish indices auto-increment, so the last word's index \
             is len-1"
        );
        assert_eq!(
            super::word::word_as_ext(word).expect("the bus total is ext"),
            e.expected_bus_balance,
            "{label}: the closure's total must end the list and reach \
             production's own COMMIT-bus target"
        );
    }
    assert_eq!(agg.len(), head + 1, "Aggregation is the head and the total");

    // ---- what was dropped, from the epoch's own shapes rather than from a
    // literal: per sub-proof the composition, one terminal per query, the
    // (beta, z, gamma) triple, the DEEP zetas and one index per query.
    let dropped: usize = e
        .tables
        .iter()
        .zip(&e.legs)
        .map(|(h, leg)| 1 + leg.verify.num_queries + 3 + h.zetas.len() + h.shape.num_queries)
        .sum();
    assert_eq!(
        diag.len(),
        agg.len() + dropped,
        "Aggregation must drop exactly the per-sub-proof diagnostics"
    );

    println!(
        "★ publish profile over {} sub-proofs: Diagnostic {} words / {diag_instrs} instrs, \\
         Aggregation {} words / {agg_instrs} instrs ({:.1}% of the words, {:.1}% of the \\
         instructions)",
        e.tables.len(),
        diag.len(),
        agg.len(),
        100.0 * agg.len() as f64 / diag.len() as f64,
        100.0 * agg_instrs as f64 / diag_instrs as f64,
    );
}

// ======================= the child harvest and the node ===================

/// One child LFM proof, production-accepted, harvested for emission (the
/// reader lives in [`super::harvest`], where the block tree's driver uses it
/// too).
pub(super) use super::harvest::HarvestedChild as RealChild;

/// Harvest a child from a proof PRODUCTION ACCEPTS. Panics loudly otherwise —
/// nothing downstream may read a proof the verifier would reject.
pub(super) fn real_child(
    artifacts: super::registry::LfmArtifacts,
    opts: crate::ProofOptions,
    proved: &super::proof::LfmProof,
) -> RealChild {
    real_child_timed(artifacts, opts, proved).0
}

/// [`real_child`], and the seconds its opening assert cost.
///
/// ⛔ THE ASSERT IS TIMED, NOT SKIPPED, AND THERE IS NO KNOB THAT SKIPS IT.
/// It is a complete host STARK verify of the proof produced moments earlier,
/// and it is what the harness's trustworthiness rests on — a child read from a
/// proof production would reject describes nothing. It belongs on a line of
/// its own rather than inside a `harvest` figure that then gets quoted as the
/// cost of harvesting.
pub(super) fn real_child_timed(
    artifacts: super::registry::LfmArtifacts,
    opts: crate::ProofOptions,
    proved: &super::proof::LfmProof,
) -> (RealChild, f64) {
    super::harvest::harvest_child_verified(artifacts, opts, proved)
        .unwrap_or_else(|e| panic!("{e}"))
}

/// The child's shape, as the node's emitter reads it.
pub(super) fn child_shape(c: &RealChild) -> super::per_table_aggregator::ChildShape<'_> {
    super::per_table_aggregator::ChildShape {
        program_id: &c.artifacts.program_id,
        num_public_words: c.public_words.len(),
        fri_final_poly_log_degree: c.opts.fri_final_poly_log_degree,
        statement_tag: super::statement::LFM_STATEMENT_TAG,
        tables: c
            .tables
            .iter()
            .zip(&c.legs)
            .map(|(h, leg)| super::per_table_aggregator::ChildTable {
                challenge: &h.shape,
                verify: &leg.verify,
                analysis: &leg.analysis,
                precomputed_root: leg.precomputed_commitment.as_ref(),
            })
            .collect(),
    }
}

/// The child's arenas, in `declare_leg_arenas`' declaration order.
pub(super) fn child_arena_words(c: &RealChild) -> Vec<Vec<LfmWord>> {
    super::harvest::try_child_arena_words(c).unwrap_or_else(|e| panic!("{e}"))
}

/// The aggregation node over `children`, at any level and any arity.
#[test]
fn a_zero_bit_query_draw_consumes_what_the_host_does() {
    use crypto::fiat_shamir::is_transcript::IsTranscript;

    const SEED: &[u8] = b"lane-A zero-bit query draw v0";

    // ---- the HOST, exactly as `sample_query_indexes` drives it at a one-row
    // table: one `sample_u64(1)`, then the next thing the transcript would give.
    let mut host = crate::hash_pin::block_transcript(SEED);
    let index = host.sample_u64(1);
    assert_eq!(index, 0, "a two-leaf domain has exactly one query index");
    let host_after: FEE = host.sample_field_element();

    // ---- the EMITTER, same seed, same sequence.
    let mut b = LfmBuilder::new().with_wrap_hash(super::edsl::WrapHash::production());
    let mut t = TranscriptReplay::new(SEED);
    let bits = t.sample_u64_pow2(&mut b, 0);
    assert!(bits.is_empty(), "a zero-bit draw yields no bits");
    let after = t.sample_ext(&mut b);
    b.public(after.as_cell());
    let program = compile(b.finish());
    let exec = execute(&program, &[], &crate::hash_pin::BLOCK_HASHER)
        .expect("a zero-bit query draw must emit and execute");

    assert_eq!(
        super::word::word_as_ext(&exec.public_words[0].1).expect("an ext"),
        host_after,
        "the draw AFTER a zero-bit query index must equal the host's — if the \
         emitter skipped the squeeze, this is the ONLY place it shows"
    );
}

// ============================== the stage cache ==============================

/// The named experiment, applied to every cached stage of a run.
///
/// ⛔ ONE mode decision, read once, applied everywhere. Two independent
/// cache-if-present decisions is how a harness comes to load one stage and prove
/// another, and the run then answers a question nobody asked: an unconditional
/// `A_BUNDLE` export once made a relaunch load a base an earlier run had saved,
/// so `prove_continuation` never ran and the run answered the CONTROL having been
/// launched as the TEST. `A_BUNDLE_MODE` names the mode; nothing infers it from
/// the filesystem.
#[test]
fn a_depth_zero_walk_still_binds_leaf_to_root() {
    use super::sub_proof::{
        GroupCommitment, GroupOpening, GroupShape, emit_group_authentication, emit_leaf_hash,
    };

    const COLS: usize = 3;
    let shape = GroupShape {
        num_columns: COLS,
        is_ext: false,
    };
    let values: Vec<FE> = (0..shape.num_values() as u64)
        .map(|i| FE::from(7 * i + 1))
        .collect();

    // ---- the root, from the emitter's own leaf hash over those values.
    let mut b = LfmBuilder::new().with_wrap_hash(super::edsl::WrapHash::production());
    let arena = b.declare_arena(shape.num_values() as u32);
    let cells: Vec<_> = (0..shape.num_values() as u32)
        .map(|i| b.hint_word(arena, i))
        .collect();
    let leaf = emit_leaf_hash(&mut b, shape, &cells);
    for cell in leaf.cells() {
        b.public(*cell);
    }
    let leaf_program = compile(b.finish());
    let leaf_arena: Vec<LfmWord> = values.iter().map(|v| base_word(*v)).collect();
    let leaf_exec = execute(
        &leaf_program,
        std::slice::from_ref(&leaf_arena),
        &crate::hash_pin::BLOCK_HASHER,
    )
    .expect("the leaf hash must execute");
    let root_words: Vec<LfmWord> = leaf_exec.public_words.iter().map(|(_, w)| *w).collect();

    // ---- the authentication at depth ZERO: no bits, no siblings.
    let build = || {
        let mut b = LfmBuilder::new().with_wrap_hash(super::edsl::WrapHash::production());
        let a_vals = b.declare_arena(shape.num_values() as u32);
        let a_root = b.declare_arena(root_words.len() as u32);
        let vals: Vec<_> = (0..shape.num_values() as u32)
            .map(|i| b.hint_word(a_vals, i))
            .collect();
        let commitment = GroupCommitment::hint(&mut b, a_root, 0, shape);
        emit_group_authentication(
            &mut b,
            &commitment,
            &GroupOpening {
                values: vals,
                siblings: Vec::new(),
            },
            &[],
        );
        compile(b.finish())
    };
    let program = build();

    // ---- the honest arm: the leaf hash IS the root, so this must execute.
    execute(
        &program,
        &[leaf_arena.clone(), root_words.clone()],
        &crate::hash_pin::BLOCK_HASHER,
    )
    .expect("★ a one-leaf tree must authenticate against its own leaf hash");

    // ---- ★ THE REJECTION ARM — the one that proves the compare survives.
    let mut wrong = root_words.clone();
    wrong[0][0] += FE::one();
    assert!(
        execute(
            &program,
            &[leaf_arena, wrong],
            &crate::hash_pin::BLOCK_HASHER
        )
        .is_err(),
        "a depth-zero walk must still REJECT a root that is not the leaf hash — \
         if this passes, the walk stopped binding and the honest arm proves nothing"
    );
    println!(
        "   ✓ depth-0 walk: {} column pair binds to its root, and a moved root is rejected",
        COLS
    );
}

/// Both memory numbers at once — `(VmRSS, VmHWM)` in GiB, live and high-water.
///
/// ⚠ `VmHWM` alone cannot see a TROUGH, and the trough is half the model. A
/// high-water mark only rises, so a mark taken after a phase reports the largest
/// the process has EVER been, not what that phase left resident. That difference
/// decides whether the next phase's peak is `live + its own working set` or is
/// hidden under an earlier phase's mark entirely — and on this workload the two
/// diverge hard: box A measured `VmHWM` static at 72.50 GiB while `VmRSS`
/// oscillated between 19.98 and 58.13.
///
/// A `ps` sample of the LIVE figure once reached this lane as if it were a
/// high-water mark, and every derivation built on it was wrong by the gap
#[test]
fn the_tree_shape_matches_the_epoch_count() {
    use super::per_table_aggregator::{tree_node_count, tree_shape};

    // The real block, both postures. Epoch counts are `ceil(cycles / 2^k)` for
    // block 25368371's **23,935,913** cycles: the guest built with fat LTO over
    // one codegen unit, the runtime's own memcpy and the Keccak final block
    // absorbed without its buffer.
    //
    // ⚠ THREE stale figures now, and they went stale the same way.
    //
    // 74,819,518 is the JULY prebuilt guest; thin-LTO and the accelerators made
    // it ~47% cheaper at identical work — same block, same keccak 10,478, same
    // ECSM 116. The stale figure still sits in a table in
    // `real_block_benchmark_selection.md`, with the correction in an addendum
    // BELOW it. Reading the table row and stopping gives 18/36 epochs and a
    // tree two levels too deep.
    //
    // 39,631,559 is the 2026-09-07 guest, and it is what THIS comment said
    // until #894. That bump cost another ~23% at identical work, so the 2^21
    // posture went from 19 epochs to 15 and the 2^22 posture from 10 to 8 —
    // one whole level off the fan-in-2 tree in both.
    //
    // 30,498,818 is the #894 guest. The guest build that followed (fat LTO,
    // the runtime memcpy, the leaner Keccak final block) cost 21.5% less at
    // identical work: 15 epochs became 12 at 2^21 and 8 became 6 at 2^22.
    // Nothing failed when either changed: every number below is a literal, so
    // the test went on passing while describing a block this repository no
    // longer proves. Any epoch count, tree shape or IDENTITY-line count derived
    // from an old figure is stale, and that includes saved run logs.
    for (epochs, fan_in, levels, nodes) in [
        (6usize, 2usize, 3usize, 6usize), // 2^22: 6 -> 3 -> 2 -> 1
        (6, 3, 2, 3),                     // 2^22: 6 -> 2 -> 1
        (12, 2, 4, 12),                   // 2^21: 12 -> 6 -> 3 -> 2 -> 1
        (12, 3, 3, 7),                    // 2^21: 12 -> 4 -> 2 -> 1
        (12, 4, 2, 4),                    // 2^21, fan-in 4 (the WHIR tree's opt-out): 12 -> 3 -> 1
        (12, 5, 2, 4), // 2^21, pure WHIR's default (the WHIR tree only): 12 -> 3 -> 1
    ] {
        let shape = tree_shape(epochs, fan_in);
        assert_eq!(
            shape.len(),
            levels,
            "levels at {epochs} epochs, fan-in {fan_in}"
        );
        assert_eq!(
            tree_node_count(&shape),
            nodes,
            "aggregator proofs at {epochs} epochs, fan-in {fan_in}"
        );
        // Every node takes 1..=fan_in, and each level consumes exactly what the
        // one below produced — the invariant a carried leftover would break.
        let mut below = epochs;
        for (i, level) in shape.iter().enumerate() {
            assert!(
                level.arities.iter().all(|a| (1..=fan_in).contains(a)),
                "level {i} has an arity outside 1..={fan_in}: {:?}",
                level.arities
            );
            assert_eq!(
                level.arities.iter().sum::<usize>(),
                below,
                "level {i} must consume exactly the {below} proofs beneath it"
            );
            below = level.nodes();
        }
        assert_eq!(below, 1, "the tree must close to a single root proof");
    }

    // A degenerate block is a legal shape, not an error: one epoch is already
    // the root and the interior is empty.
    assert!(tree_shape(1, 2).is_empty(), "one epoch needs no interior");

    // ★ The leftover rule is EXERCISED, not merely permitted: a shape that
    // never produced a short node would pass every assertion above while
    // testing nothing about wrap-versus-carry.
    let short_levels = |epochs: usize, fan_in: usize| -> usize {
        tree_shape(epochs, fan_in)
            .iter()
            .filter(|l| l.arities.iter().any(|a| *a < fan_in))
            .count()
    };

    // The shipped posture. ⚠ It is WEAKER than it was: at 19 epochs this was 3
    // short levels (19, 5 and 3 all left one over), and at 12 it is 1 — the
    // 3 -> 2 level — because 12 and 6 are even. So the real block no longer
    // covers this rule on its own.
    assert_eq!(
        short_levels(12, 2),
        1,
        "12 at fan-in 2 must still exercise the leftover rule at least once"
    );
    assert_eq!(
        short_levels(8, 2),
        0,
        "8 at fan-in 2 is a perfect binary tree — recorded so the row below is \
         understood as necessary rather than redundant"
    );

    // ⇒ A SYNTHETIC row carries the coverage the guest bump took away. 19 is
    // kept as the shape, not because any block has 19 epochs now, but because
    // it is the smallest one that makes three separate levels carry a leftover,
    // which is what distinguishes wrapping from carrying.
    assert_eq!(
        short_levels(19, 2),
        3,
        "the synthetic shape must exercise the leftover rule on three levels"
    );
    assert!(
        short_levels(12, 3) >= 2,
        "fan-in 3 at the shipped epoch count must leave a short node on at \
         least two levels"
    );
    assert_eq!(
        short_levels(12, 4),
        1,
        "fan-in 4 fills level 1 (4 / 4 / 4); its short node is the root's level (3)"
    );
    assert_eq!(
        short_levels(12, 5),
        2,
        "pure WHIR's default leaves a short node at level 1 (5 / 5 / 2) and at the root's level (3)"
    );
}

// ======================= the tree's in-order pool =======================

pub(super) use super::tree_run::in_index_order;

/// ★★★ THE ORDERING GATE, with the completion order FORCED to the reverse of
/// the index order.
///
/// Index `j` sleeps for `(n - j)` ticks, so index 0 finishes LAST and index
/// `n-1` first. A drain in completion order returns the reverse; a drain by
/// index returns what the serial loop would have. Without the forcing this test
/// would pass on a scheduler that happens to finish in order, which is the
/// failure mode the permit's own first test had.
///
/// This is the assertion behind "scheduling is invisible to the bytes": a
/// level's children, layouts and labels are three parallel vectors and the
/// level above takes contiguous subslices of each, so a permuted drain builds a
/// different tree whose label pins still verify one subtree at a time.
#[test]
fn in_index_order_returns_index_order_when_completion_is_reversed() {
    const N: usize = 8;
    let finished: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
    let out = in_index_order(N, 4, |j| {
        std::thread::sleep(std::time::Duration::from_millis(20 * (N - j) as u64));
        finished.lock().expect("the order log").push(j);
        j * 10
    });
    assert_eq!(
        out,
        (0..N).map(|j| j * 10).collect::<Vec<_>>(),
        "results must arrive in INDEX order"
    );
    let finished = finished.into_inner().expect("the order log");
    assert_ne!(
        finished,
        (0..N).collect::<Vec<_>>(),
        "the test did not force a reordering, so it proved nothing: {finished:?}"
    );
}

/// One worker, and the same answer — the control arm runs `task` inline and
/// must not be a different computation from the parallel one.
#[test]
fn in_index_order_with_one_worker_matches_the_parallel_result() {
    let serial = in_index_order(6, 1, |j| j * j);
    let parallel = in_index_order(6, 3, |j| j * j);
    assert_eq!(serial, parallel);
}

/// ⚠ A worker panic must arrive with its MESSAGE, not as "a scoped thread
/// panicked". Eleven anonymous failures in one box suite run is what the
/// payload capture costs to omit.
#[test]
fn in_index_order_re_raises_a_worker_panic_with_its_message() {
    let caught = std::panic::catch_unwind(|| {
        in_index_order(4, 2, |j| {
            assert_ne!(j, 2, "NODE 2 SAYS SO");
            j
        })
    });
    let payload = caught.expect_err("a panicking task must panic the caller");
    let msg = payload
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| payload.downcast_ref::<&str>().copied())
        .unwrap_or("<not a string>");
    assert!(
        msg.contains("NODE 2 SAYS SO"),
        "the worker's own message must survive, got: {msg}"
    );
}
