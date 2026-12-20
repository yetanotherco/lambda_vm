//! Local lookups argued per group on real blocks
//! ([`BlockFormat::local_lookups`], KECCAK_RND's [`KeccakRndForm::LeanLocal`]):
//! the knob; a block with KECCAK_RND proves and verifies, each group with a
//! KECCAK_RND table closing with its LOCAL_BYTES table; each format's
//! verifier refuses the other's proof; and the frame refuses LOCAL_BYTES
//! tables out of place or at another height.
//!
//! Every test that proves a block is `#[ignore]`d (box tier): run them with
//! `--ignored --test-threads=1`, which shares one proof per format.
#![allow(
    clippy::type_complexity,
    reason = "route-2 PoC: tuple shapes kept as written"
)]

use crate::block_whir::{
    self, BlockFormat, BlockWhirProof, Deviations, block_format_tag, local_lane_retry_setting,
    local_lane_setting, prove_block_whir_local_with, prove_block_whir_with, verify_block_whir,
};
use crate::tables::keccak_rnd::KeccakRndForm;
use crate::tables::local_bytes;
use crate::test_utils::asm_elf_bytes;
use crate::tests::block_whir_b3_tests::{many_groups, options};
use multilinear::whir_chain::ArgueFormat;
use stark::proof::options::{BaseFormat, ProofOptions};

fn format(keccak_rnd: KeccakRndForm) -> BlockFormat {
    BlockFormat {
        argue: ArgueFormat::BATCHED,
        keccak_rnd,
        ..many_groups(BaseFormat::B3_WHIR)
    }
}

fn local() -> BlockFormat {
    format(KeccakRndForm::LeanLocal)
}

fn lean() -> BlockFormat {
    format(KeccakRndForm::Lean)
}

fn opts() -> ProofOptions {
    ProofOptions::default_test_options()
}

fn block_options() -> block_whir::BlockOptions {
    let mut o = options(0);
    o.window_log2 = Some(3);
    o
}

fn elf() -> Vec<u8> {
    asm_elf_bytes("test_keccak256")
}

/// The block proved once under local lookups, shared by every test here.
fn prove_local(_elf: &[u8]) -> BlockWhirProof {
    static PROOF: std::sync::OnceLock<BlockWhirProof> = std::sync::OnceLock::new();
    PROOF
        .get_or_init(|| {
            let t = std::time::Instant::now();
            let proof = prove_block_whir_local_with(
                &elf(),
                &[],
                &opts(),
                &local(),
                &block_options(),
                &Deviations::default(),
            )
            .expect("prove")
            .0;
            eprintln!("local prove: {:.1}s", t.elapsed().as_secs_f64());
            proof
        })
        .clone()
}

/// The block proved once in today's lean format, shared.
fn prove_lean(_elf: &[u8]) -> BlockWhirProof {
    static PROOF: std::sync::OnceLock<BlockWhirProof> = std::sync::OnceLock::new();
    PROOF
        .get_or_init(|| {
            let t = std::time::Instant::now();
            let proof = prove_block_whir_with(
                &elf(),
                &[],
                &opts(),
                &lean(),
                &block_options(),
                &Deviations::default(),
            )
            .expect("prove")
            .0;
            eprintln!("lean prove: {:.1}s", t.elapsed().as_secs_f64());
            proof
        })
        .clone()
}

fn verify(proof: &BlockWhirProof, elf: &[u8], f: &BlockFormat) -> bool {
    verify_block_whir(proof, elf, &opts(), f).unwrap_or(false)
}

/// The BLAKE3 base argues KECCAK_RND's byte lookups per group
/// (`B3_BASE_LOCAL_DEFAULT`): the standalone base command uses local lookups;
/// the verifier preset keeps the plain lean form.
#[test]
fn the_blake3_base_argues_its_byte_lookups_locally() {
    use crate::block_whir::{B3_BASE_KECCAK_RND, B3_BASE_LOCAL_DEFAULT};
    use crate::tables::keccak_rnd::KeccakRndForm;
    const { assert!(B3_BASE_LOCAL_DEFAULT) };
    assert_eq!(B3_BASE_KECCAK_RND, KeccakRndForm::LeanLocal);
    assert!(!BlockFormat::pinned().local_lookups());
    assert!(local().local_lookups());
    assert!(!lean().local_lookups());
    assert!(!BlockFormat::production().local_lookups());
    assert!(BlockFormat::base_production().local_lookups());
}

/// `LAMBDA_VM_LOCAL_LANE`: unset, empty or `1` is on (phase A's lane runs
/// the local argues); `0` is off (phase B runs them); anything else is
/// refused.
#[test]
fn the_local_lane_knob_reads_on_or_off() {
    assert_eq!(local_lane_setting(None), Ok(true));
    assert_eq!(local_lane_setting(Some("")), Ok(true));
    assert_eq!(local_lane_setting(Some(" 1 ")), Ok(true));
    assert_eq!(local_lane_setting(Some("0")), Ok(false));
    for bad in ["on", "off", "2", "true", "lane", "01"] {
        assert!(local_lane_setting(Some(bad)).is_err(), "{bad:?}");
    }
}

#[test]
fn the_local_lane_retry_knob_defaults_on_and_only_zero_turns_it_off() {
    for value in [None, Some(""), Some(" 1 "), Some("off"), Some("00")] {
        assert!(local_lane_retry_setting(value), "{value:?}");
    }
    for value in ["0", " \t0\n"] {
        assert!(!local_lane_retry_setting(Some(value)), "{value:?}");
    }
}

/// The statement tag names local lookups (`/LL1`), and today's does not;
/// the label regime's word (`/CL1` under route 2's class labels) follows it
/// on both, so the two tags differ exactly by `/LL1` before that word.
#[test]
fn the_tag_names_local_lookups() {
    let with = block_format_tag(&local());
    let without = block_format_tag(&lean());
    let regime: &[u8] = if block_whir::ROUTE2_SLOT_GROUPS {
        block_whir::CLASS_LABELS_TAG
    } else {
        b""
    };
    let (with, without) = (
        with.strip_suffix(regime)
            .expect("the regime word ends the tag"),
        without
            .strip_suffix(regime)
            .expect("the regime word ends the tag"),
    );
    assert!(with.ends_with(block_whir::LOCAL_LOOKUPS_TAG));
    assert!(!without.ends_with(block_whir::LOCAL_LOOKUPS_TAG));
    assert_eq!(
        with.len(),
        without.len() + block_whir::LOCAL_LOOKUPS_TAG.len()
    );
    assert_eq!(&with[..without.len()], without);
}

/// A block with KECCAK_RND proves and verifies under local lookups: each
/// group with a KECCAK_RND table ends with its LOCAL_BYTES table, the `j`-th
/// such group with table `N + j`, at 2^16 rows, and carries a non-empty
/// local argue; every other group an empty one. BITWISE no longer counts
/// KECCAK_RND's rounds, or the global bus would not balance.
#[test]
#[ignore = "proves a real block: box tier, run with --ignored --test-threads=1"]
fn a_block_with_local_lookups_proves_and_verifies() {
    let elf = elf();
    let proof = prove_local(&elf);
    let verdict = block_whir::verify_block_whir_traced(
        &proof,
        &elf,
        &opts(),
        &local(),
        stark::multilinear_table::batched::VerifierChecks::ALL,
    );
    assert!(
        matches!(verdict, Ok(Ok(()))),
        "the local verifier: {verdict:?}"
    );
    let frame = block_whir::block_frame(proof.statement(), &elf, &opts(), &local()).expect("frame");
    let base = frame.local_base.expect("a local frame");
    let refs = frame.airs.air_refs();
    let mut j = 0;
    for (g, group) in proof.groups.iter().enumerate() {
        let keccak = group
            .iter()
            .any(|&i| refs[i as usize].name().starts_with("KECCAK_RND["));
        if keccak {
            assert_eq!(*group.last().unwrap() as usize, base + j, "group {g}");
            assert!(!proof.local[g].is_empty(), "group {g}");
            j += 1;
        } else {
            assert!(group.iter().all(|&i| (i as usize) < base), "group {g}");
            assert!(proof.local[g].is_empty(), "group {g}");
        }
    }
    assert!(j > 0, "the block holds KECCAK_RND");
    assert_eq!(proof.table_num_vars.len(), base + j);
    assert!(
        proof.table_num_vars[base..]
            .iter()
            .all(|&n| usize::from(n) == local_bytes::LOG_ROWS)
    );
    eprintln!(
        "local keccak block: {} tables, {} groups, {j} with local lookups",
        proof.table_num_vars.len(),
        proof.groups.len()
    );
}

/// Format confusion both ways: today's verifier refuses a local proof (as
/// today's type, and carrying local argues), and the local verifier refuses
/// today's proof.
#[test]
#[ignore = "proves a real block: box tier, run with --ignored --test-threads=1"]
fn each_formats_verifier_refuses_the_others_proof() {
    let elf = elf();
    let local_proof = prove_local(&elf);
    assert!(!verify(&local_proof, &elf, &lean()), "today's verifier");
    let todays = prove_lean(&elf);
    assert!(verify(&todays, &elf, &lean()), "today's proof verifies");
    assert!(!verify(&todays, &elf, &local()), "the local verifier");
    // Today's proof carrying empty local argues is still today's statement.
    let mut padded = todays.clone();
    padded.local = vec![Default::default(); todays.groups.len()];
    assert!(!verify(&padded, &elf, &local()));
    assert!(!verify(&padded, &elf, &lean()));
    // A local format is proved by its own entry point only.
    assert!(
        prove_block_whir_with(
            &elf,
            &[],
            &opts(),
            &local(),
            &block_options(),
            &Deviations::default()
        )
        .is_err()
    );
}

/// The frame refuses LOCAL_BYTES tables out of place: a group with a local
/// sender and no LOCAL_BYTES, one not last, two in one group, one in a group
/// with no local sender, one at another height, and a LOCAL_BYTES too many
/// or too few.
#[test]
#[ignore = "proves a real block: box tier, run with --ignored --test-threads=1"]
fn the_frame_refuses_local_bytes_out_of_place() {
    let elf = elf();
    let honest = prove_local(&elf);
    let frame =
        block_whir::block_frame(honest.statement(), &elf, &opts(), &local()).expect("frame");
    let base = frame.local_base.expect("a local frame");
    let k: Vec<usize> = (0..honest.groups.len())
        .filter(|&g| honest.groups[g].iter().any(|&i| i as usize >= base))
        .collect();
    let plain = (0..honest.groups.len())
        .find(|g| !k.contains(g))
        .expect("a group with no local sender");
    let plan_of = |p: &BlockWhirProof| {
        crate::lfm::whir_block::WhirBlockPlan::derive(
            &elf,
            &opts(),
            &local(),
            p.statement(),
            Some(p.groups.len()),
        )
    };
    assert!(
        plan_of(&honest).is_ok(),
        "the honest statement's plan derives"
    );
    let refused = |edit: &dyn Fn(&mut BlockWhirProof), what: &str| {
        let mut p = honest.clone();
        edit(&mut p);
        assert!(
            block_whir::block_frame(p.statement(), &elf, &opts(), &local()).is_err(),
            "{what}"
        );
        assert!(!verify(&p, &elf, &local()), "{what}");
        // The recursion's plan derives through the same frame: no leaf is
        // derived over a statement the host verifier refuses.
        let plan = plan_of(&p);
        assert!(
            plan.as_ref().is_err_and(|e| e.starts_with("statement:")),
            "{what}: the recursion's plan, by its frame: {:?}",
            plan.err()
        );
    };
    let first = k[0];
    refused(
        &|p| {
            let local = p.groups[first].pop().unwrap();
            p.groups[plain].push(local);
        },
        "LOCAL_BYTES moved to a group with no local sender",
    );
    refused(
        &|p| {
            let local = p.groups[first].pop().unwrap();
            p.groups[first].insert(0, local);
        },
        "LOCAL_BYTES not last",
    );
    refused(
        &|p| {
            let last = p.table_num_vars.len() - 1;
            p.table_num_vars[last] = (local_bytes::LOG_ROWS - 1) as u8;
        },
        "LOCAL_BYTES at 2^15 rows",
    );
    refused(
        &|p| {
            let last = p.table_num_vars.len() - 1;
            p.table_num_vars[last] = (local_bytes::LOG_ROWS + 1) as u8;
        },
        "LOCAL_BYTES at 2^17 rows",
    );
    refused(
        &|p| {
            let extra = p.table_num_vars.len() as u32;
            p.table_num_vars.push(local_bytes::LOG_ROWS as u8);
            p.groups[first].push(extra);
        },
        "two LOCAL_BYTES in one group",
    );
    refused(
        &|p| {
            let local = p.groups[first].pop().unwrap();
            assert_eq!(local as usize, p.table_num_vars.len() - 1 - (k.len() - 1));
            p.table_num_vars.remove(local as usize);
            for group in p.groups.iter_mut() {
                for i in group.iter_mut() {
                    if *i > local {
                        *i -= 1;
                    }
                }
            }
        },
        "a group with a local sender and no LOCAL_BYTES",
    );
    if k.len() > 1 {
        refused(
            &|p| {
                let (a, b) = (k[0], k[1]);
                let la = p.groups[a].pop().unwrap();
                let lb = p.groups[b].pop().unwrap();
                p.groups[a].push(lb);
                p.groups[b].push(la);
            },
            "two groups' LOCAL_BYTES traded",
        );
    }
}

/// The recursion's plan derives over a base under local lookups (its leaf
/// verifies each group's local argue, `lfm::whir_block_local_tests`).
#[test]
#[ignore = "proves a real block: box tier, run with --ignored --test-threads=1"]
fn the_recursion_derives_a_plan_over_a_base_under_local_lookups() {
    let elf = elf();
    let proof = prove_local(&elf);
    // One group a leaf: the rule's leaf heights hold this small format's
    // KECCAK_W group in no leaf, whatever the format.
    let plan = crate::lfm::whir_block::WhirBlockPlan::derive(
        &elf,
        &opts(),
        &local(),
        proof.statement(),
        Some(proof.groups.len()),
    );
    assert!(plan.is_ok(), "{:?}", plan.err());
}

/// Phase A's lane moves no byte on a real block: the block proved with the
/// lane on and with it off ([`Deviations::local_lane`]) is the same proof,
/// and it verifies. Phase A takes every table's digest from its own layout,
/// and the prove refuses digests that are not the verifier's from its AIRs,
/// so both proves pin them. On a card the lane runs local bins beside the
/// commits and can retry memory-deferred jobs in gaps by default. On the
/// host a group has no store on the card and every job is
/// left to phase B. Needs `LAMBDA_VM_DETERMINISTIC_GRIND=1` (one grind
/// nonce for both proves).
#[test]
#[ignore = "box tier: proves a real block twice, run with --ignored --test-threads=1 and \
            LAMBDA_VM_DETERMINISTIC_GRIND=1"]
fn the_local_lane_moves_no_byte_on_a_real_block() {
    assert!(
        crypto::grinding::deterministic(),
        "export LAMBDA_VM_DETERMINISTIC_GRIND=1"
    );
    let elf = elf();
    let prove_with = |lane: bool| {
        let t = std::time::Instant::now();
        let proved = prove_block_whir_local_with(
            &elf,
            &[],
            &opts(),
            &local(),
            &block_options(),
            &Deviations {
                local_lane: Some(lane),
                ..Deviations::default()
            },
        )
        .expect("prove");
        eprintln!(
            "local prove, lane {lane}: {:.1}s\n{}",
            t.elapsed().as_secs_f64(),
            stark::multilinear_block::local_lane_lines(&proved.1.groups)
        );
        proved
    };
    let (on, on_stamps) = prove_with(true);
    let (off, off_stamps) = prove_with(false);
    let bytes = |proof: &BlockWhirProof| {
        rkyv::to_bytes::<rkyv::rancor::Error>(proof)
            .expect("serialize")
            .to_vec()
    };
    assert!(
        bytes(&on) == bytes(&off),
        "the lane moved the proof's bytes"
    );
    assert!(verify(&on, &elf, &local()), "the lane's proof verifies");
    let local_groups = on.local.iter().filter(|argue| !argue.is_empty()).count();
    assert!(local_groups > 0, "the block holds local groups");
    // Lane off: no job, every local group's bins in phase B.
    assert!(
        off_stamps
            .groups
            .iter()
            .all(|g| g.zc_lane.state == stark::multilinear_block::LaneState::Off)
    );
    assert_eq!(
        off_stamps
            .groups
            .iter()
            .filter(|g| !g.local_b.is_empty())
            .count(),
        local_groups
    );
    // Lane on: a job a local group; on a card, bins ran beside the commits.
    let jobs = on_stamps.groups.iter().filter(|g| g.zc_lane.local).count();
    assert_eq!(jobs, local_groups, "a lane job a local group");
    let ran: usize = on_stamps.groups.iter().map(|g| g.zc_lane.bins_ran).sum();
    if multilinear::gpu::reserve_budget() > 0 {
        assert!(ran > 0, "on a card the lane ran local bins");
    }
}

/// Phase A's place of a table and its block index under local lookups: each
/// LOCAL_BYTES table sent before a table moves its place one past its block
/// index, and a LOCAL_BYTES table has none (it is never dropped).
#[test]
fn a_tables_block_index_skips_the_local_bytes_tables_before_it() {
    let places = block_whir::LocalPlaces::default();
    assert_eq!(places.block_index_of(5), Some(5), "no LOCAL_BYTES yet");
    places.push(3);
    places.push(7);
    for (place, want) in [
        (0, Some(0)),
        (2, Some(2)),
        (3, None),
        (4, Some(3)),
        (6, Some(5)),
        (7, None),
        (8, Some(6)),
        (20, Some(18)),
    ] {
        assert_eq!(places.block_index_of(place), want, "place {place}");
    }
}

/// ★ Live regeneration under local lookups: phase A dropping every table it
/// can (streamed chunks, and the rest's KECCAK_RND and LT tables built at the
/// finish) and phase B rebuilding them proves the bytes of the prove without
/// regeneration, with no mismatch, under the word memory format, KECCAK_RND
/// at the finish or streamed, the lane on. A rebuilt table that
/// is not the one dropped refuses the prove ("the regenerated columns are not
/// the ones dropped"), so this pins that each kind of dropped table comes back
/// as it was.
#[test]
#[ignore = "box tier: proves a block twelve times, run with --ignored --test-threads=1 and \
            LAMBDA_VM_DETERMINISTIC_GRIND=1"]
fn local_lookups_survive_live_regeneration() {
    use crate::block_whir::regen::RegenMode;
    use crate::tests::block_whir_tests::{records_fill_lock, streamed};
    let _fills = records_fill_lock();
    assert!(
        crypto::grinding::deterministic(),
        "export LAMBDA_VM_DETERMINISTIC_GRIND=1"
    );
    let bytes = |proof: &BlockWhirProof| {
        rkyv::to_bytes::<rkyv::rancor::Error>(proof)
            .expect("serialize")
            .to_vec()
    };
    // The production's row forms (in-row registers, which the word format
    // needs; ECDAS' halves), pages one a table or in runs of 16 (the
    // production's).
    for (page_run, stream_keccak_rnd) in [
        (0, false),
        (0, true),
        (block_whir::BLOCK_PAGE_RUN_LOG2, false),
        (block_whir::BLOCK_PAGE_RUN_LOG2, true),
    ] {
        let format = BlockFormat {
            ecdas: crate::tables::ecdas::EcdasForm::Halves,
            ..local()
        }
        .with_page_run(page_run);
        // The word format proves keccak256's syscall, not the bare permutation.
        let elf = asm_elf_bytes("test_keccak256");
        let what = format!("page runs 2^{page_run}, KECCAK_RND streamed {stream_keccak_rnd}");
        let prove = |mode| {
            let mut o = streamed(crate::tables::MaxRowsConfig::small(), 5, 3);
            o.layout_workers = 3;
            o.drop_streamed_ops = true;
            o.regen = Some(mode);
            prove_block_whir_local_with(
                &elf,
                &[],
                &opts(),
                &format,
                &o,
                &Deviations {
                    card_fill: Some(false),
                    card_fill_streamed: Some(false),
                    stream_keccak_rnd: Some(stream_keccak_rnd),
                    word_stream: Some(true),
                    local_lane: Some(true),
                    regen_under_slots: true,
                    ..Deviations::default()
                },
            )
            .unwrap_or_else(|e| panic!("{what}, {mode:?}: {e:?}"))
        };
        let (plain, _) = prove(RegenMode::Off);
        let (dropped, stamps) = prove(RegenMode::Always);
        let r = stamps.regen.as_ref().expect("live regeneration's readout");
        eprintln!("{what}: {}", r.lines.join(" | "));
        assert_eq!((r.mismatches, r.failed), (0, 0), "{what}: {:?}", r.lines);
        assert!(r.error.is_none(), "{what}: {:?}", r.lines);
        assert!(r.dropped > 0, "{what}: nothing dropped: {:?}", r.lines);
        assert!(bytes(&dropped) == bytes(&plain), "{what}: the bytes moved");
        assert!(verify(&dropped, &elf, &format), "{what}: regenerated");
    }
}

/// ★ Live regeneration across KECCAK_RND's forms: regen=Always (every table
/// it can dropped and rebuilt) proves the bytes of the prove without
/// regeneration, and verifies, under today's lean form and under local
/// lookups, with KECCAK_RND built at the finish or streamed, memory in
/// words. The lean arms always held; the local ones refused until a
/// dropped table was named by its block index (each LOCAL_BYTES table sits in
/// its group but after every other table in the block).
#[test]
#[ignore = "box tier: proves a block sixteen times, run with --ignored --test-threads=1 and \
            LAMBDA_VM_DETERMINISTIC_GRIND=1"]
fn live_regeneration_proves_the_same_bytes_under_lean_and_local_lookups() {
    use crate::block_whir::regen::RegenMode;
    use crate::tests::block_whir_tests::{records_fill_lock, streamed};
    let _fills = records_fill_lock();
    assert!(
        crypto::grinding::deterministic(),
        "export LAMBDA_VM_DETERMINISTIC_GRIND=1"
    );
    for form in [KeccakRndForm::Lean, KeccakRndForm::LeanLocal] {
        for stream_keccak_rnd in [false, true] {
            let format = BlockFormat {
                ecdas: crate::tables::ecdas::EcdasForm::Halves,
                ..format(form)
            }
            .with_page_run(0);
            let elf = asm_elf_bytes("test_keccak256");
            let what = format!("{form:?}, KECCAK_RND streamed {stream_keccak_rnd}");
            let mut o = streamed(crate::tables::MaxRowsConfig::small(), 5, 3);
            o.layout_workers = 3;
            o.drop_streamed_ops = true;
            let deviations = Deviations {
                card_fill: Some(false),
                card_fill_streamed: Some(false),
                stream_keccak_rnd: Some(stream_keccak_rnd),
                word_stream: Some(true),
                regen_under_slots: true,
                ..Deviations::default()
            };
            // (bytes, regeneration's readout) of the prove under `mode`.
            let prove = |mode: RegenMode| -> (Vec<u8>, block_whir::BlockStamps) {
                let mut o = o.clone();
                o.regen = Some(mode);
                let fail = |e: crate::Error| -> ! { panic!("{what}, {mode:?}: {e:?}") };
                if form.byte_lookups_local() {
                    let (proof, stamps) =
                        prove_block_whir_local_with(&elf, &[], &opts(), &format, &o, &deviations)
                            .unwrap_or_else(|e| fail(e));
                    assert!(verify(&proof, &elf, &format), "{what}, {mode:?}: verifies");
                    let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&proof)
                        .expect("serialize")
                        .to_vec();
                    (bytes, stamps)
                } else {
                    let (proof, stamps) =
                        prove_block_whir_with(&elf, &[], &opts(), &format, &o, &deviations)
                            .unwrap_or_else(|e| fail(e));
                    assert!(verify(&proof, &elf, &format), "{what}, {mode:?}: verifies");
                    let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&proof)
                        .expect("serialize")
                        .to_vec();
                    (bytes, stamps)
                }
            };
            let (plain, _) = prove(RegenMode::Off);
            let (dropped, stamps) = prove(RegenMode::Always);
            let r = stamps.regen.as_ref().expect("live regeneration's readout");
            assert_eq!((r.mismatches, r.failed), (0, 0), "{what}: {:?}", r.lines);
            assert!(r.error.is_none(), "{what}: {:?}", r.lines);
            assert!(r.dropped > 0, "{what}: nothing dropped: {:?}", r.lines);
            assert!(dropped == plain, "{what}: the bytes moved");
            eprintln!("REGEN MATRIX {what}: {} dropped, the same bytes", r.dropped);
        }
    }
}

/// ★ Where the LOCAL_BYTES tables sit ([`block_whir::check_local_groups`]),
/// on hand-written groups (no proof): tables 0–3 the run's (0 and 2 send a
/// local lookup), 4 and 5 LOCAL_BYTES. The honest packing passes; each
/// misplacement is refused by its own message — two sending groups'
/// LOCAL_BYTES traded (the `base + j` rule: the j-th sending group ends with
/// table `base + j`), one not last, two in one group, a sending group with
/// none, one in a group with no sender, and a LOCAL_BYTES too many.
#[test]
fn local_bytes_tables_sit_last_in_their_groups_in_group_order() {
    let senders = [true, false, true, false, false, false];
    let check = |groups: &[&[u32]], senders: &[bool]| {
        let groups: Vec<Vec<u32>> = groups.iter().map(|g| g.to_vec()).collect();
        block_whir::check_local_groups(&groups, senders, 4).map_err(|e| format!("{e:?}"))
    };
    assert_eq!(check(&[&[0, 1, 4], &[2, 3, 5]], &senders), Ok(()));
    for (groups, want) in [
        (
            &[&[0u32, 1, 5][..], &[2, 3, 4]][..],
            "group 0 ends with LOCAL_BYTES table 5, not 4",
        ),
        (
            &[&[0, 4, 1], &[2, 3, 5]],
            "group 0 holds a local sender: it ends with exactly one LOCAL_BYTES table",
        ),
        (
            &[&[0, 1, 4, 5], &[2, 3]],
            "group 0 holds a local sender: it ends with exactly one LOCAL_BYTES table",
        ),
        (
            &[&[0, 1], &[2, 3, 4], &[5]],
            "group 0 holds a local sender: it ends with exactly one LOCAL_BYTES table",
        ),
        (
            &[&[0, 4], &[1, 5], &[2, 3]],
            "group 1 holds a LOCAL_BYTES table and no local sender",
        ),
    ] {
        let refused = check(groups, &senders);
        assert!(
            refused.as_ref().is_err_and(|e| e.contains(want)),
            "{groups:?}: {refused:?}"
        );
    }
    // A LOCAL_BYTES table stated for no sending group.
    let seven = [true, false, true, false, false, false, false];
    let refused = check(&[&[0, 1, 4], &[2, 3, 5], &[6]], &seven);
    assert!(
        refused
            .as_ref()
            .is_err_and(|e| e.contains("group 2 holds a LOCAL_BYTES table and no local sender")),
        "{refused:?}"
    );
}

/// ★ Which tables may receive a local bus ([`block_whir::check_local_airs`]),
/// on hand-built AIRs (no proof): the run's tables, then LOCAL_BYTES at 2^16
/// rows, passes; a LOCAL_BYTES before the base, a run table after it, a
/// LOCAL_BYTES at 2^15 rows and a run table receiving a local bus are each
/// refused by their own message.
#[test]
fn only_local_bytes_tables_after_the_base_receive_local_buses() {
    use crate::tables::types::BusId;
    use stark::lookup::{BusInteraction, BusValue, Multiplicity, Packing};
    use stark::traits::AIR;
    let opts = opts();
    let plain = crate::test_utils::create_plain_air(&opts, 4, Vec::new(), "PLAIN");
    let receiver = crate::test_utils::create_plain_air(
        &opts,
        4,
        vec![BusInteraction::receiver(
            BusId::LocalAreBytes,
            Multiplicity::Column(2),
            vec![
                BusValue::Packed {
                    start_column: 0,
                    packing: Packing::Direct,
                },
                BusValue::Packed {
                    start_column: 1,
                    packing: Packing::Direct,
                },
            ],
        )],
        "RECEIVER",
    );
    let fixed = crate::test_utils::create_local_bytes_air(&opts).with_name("LOCAL_BYTES[0]");
    type Air<'a> = &'a dyn AIR<
        Field = crate::tables::types::GoldilocksField,
        FieldExtension = crate::tables::types::GoldilocksExtension,
        PublicInputs = (),
    >;
    let check = |airs: &[Air<'_>], heights: &[u8], base: usize| {
        block_whir::check_local_airs(airs, heights, base).map_err(|e| format!("{e:?}"))
    };
    let lb = local_bytes::LOG_ROWS as u8;
    assert_eq!(check(&[&plain, &plain, &fixed], &[3, 3, lb], 2), Ok(()));
    for (airs, heights, base, want) in [
        (
            vec![&fixed as Air<'_>, &plain],
            vec![lb, 3],
            2,
            "LOCAL_BYTES[0] (table 0) receives a local bus: only LOCAL_BYTES does",
        ),
        (
            vec![&plain as Air<'_>, &plain],
            vec![3, 3],
            1,
            "table 1 after the run's tables is PLAIN, not LOCAL_BYTES",
        ),
        (
            vec![&plain as Air<'_>, &fixed],
            vec![3, lb - 1],
            1,
            "LOCAL_BYTES (table 1) states 2^15 rows — it has 2^16",
        ),
        (
            vec![&receiver as Air<'_>, &fixed],
            vec![3, lb],
            1,
            "RECEIVER (table 0) receives a local bus: only LOCAL_BYTES does",
        ),
    ] {
        let refused = check(&airs, &heights, base);
        assert!(
            refused.as_ref().is_err_and(|e| e.contains(want)),
            "{want}: {refused:?}"
        );
    }
}

/// ★ The verifier's digests ([`block_whir::local_digests`]) of two tables
/// with no interaction, of one shape and different preprocessed counts, in a
/// group with a local sender: each is the digest of its own inputs, and they
/// differ. Every table with no interaction shares the one empty list, so a
/// cache keyed by the list's address alone would give both one digest.
#[test]
fn local_digests_of_two_tables_without_interactions_differ_by_their_fixed_count() {
    use crate::tables::types::BusId;
    use stark::lookup::{BusInteraction, BusValue, Multiplicity, Packing};
    use stark::multilinear_block::table_digest;
    use stark::traits::AIR;
    type T = multilinear::whir_hash::WhirSponge;
    let opts = opts();
    let sender = crate::test_utils::create_plain_air(
        &opts,
        local_bytes::cols::NUM_COLUMNS,
        vec![BusInteraction::sender(
            BusId::LocalAreBytes,
            Multiplicity::One,
            vec![
                BusValue::Packed {
                    start_column: 0,
                    packing: Packing::Direct,
                },
                BusValue::Packed {
                    start_column: 1,
                    packing: Packing::Direct,
                },
            ],
        )],
        "SENDER",
    );
    let bare = crate::test_utils::create_plain_air(
        &opts,
        local_bytes::cols::NUM_COLUMNS,
        Vec::new(),
        "BARE",
    );
    let fixed = crate::test_utils::create_local_bytes_air_with(&opts, Vec::new());
    assert!(bare.bus_interactions().is_empty() && fixed.bus_interactions().is_empty());
    assert_eq!(
        fixed.num_precomputed_columns(),
        local_bytes::NUM_PRECOMPUTED_COLS
    );
    type Air<'a> = &'a dyn AIR<
        Field = crate::tables::types::GoldilocksField,
        FieldExtension = crate::tables::types::GoldilocksExtension,
        PublicInputs = (),
    >;
    let airs: [Air<'_>; 3] = [&sender, &bare, &fixed];
    let width = local_bytes::cols::NUM_COLUMNS;
    let shapes = vec![(width, 4); 3];
    let digests =
        block_whir::local_digests::<T>(&[vec![0, 1, 2]], &shapes, |i| airs.get(i).copied())
            .expect("the digests");
    let own = |preprocessed: usize| {
        table_digest::<crate::tables::types::GoldilocksExtension, T>(4, width, preprocessed, &[])
    };
    assert_eq!(digests[1], own(0), "the bare table's own digest");
    assert_eq!(
        digests[2],
        own(local_bytes::NUM_PRECOMPUTED_COLS),
        "the fixed table's own digest"
    );
    assert_ne!(digests[1], digests[2]);
}

/// Route 2 (D-ROUTE2-ORDER, O1): each group commits under its class label
/// (`(1 + class) · 2^24 + rank`, `slot_plan::class_label`), the verifier's own
/// derivation from the statement's groups; a group committed under another
/// class's label ([`Deviations::class_label_fault`]) is refused.
#[test]
#[ignore = "proves a real block: box tier, run with --ignored --test-threads=1"]
fn route2_groups_commit_under_class_labels() {
    use crate::block_whir::slot_plan;
    let elf = elf();
    let proof = prove_local(&elf);
    let frame = block_whir::block_frame(proof.statement(), &elf, &opts(), &local()).expect("frame");
    let classes: String = slot_plan::frame_classes(&frame)
        .iter()
        .map(|c| c.unwrap_or('-'))
        .collect();
    let labels = slot_plan::frame_labels(&frame);
    eprintln!("route2 classes {classes} labels {labels:x?}");
    assert!(
        labels.iter().enumerate().any(|(g, &l)| l != g),
        "every label is its index"
    );
    assert!(verify(&proof, &elf, &local()), "the class-labelled proof");
    let faulted = prove_block_whir_local_with(
        &elf,
        &[],
        &opts(),
        &local(),
        &block_options(),
        &Deviations {
            class_label_fault: true,
            ..Default::default()
        },
    )
    .expect("a prover lying about a class proves")
    .0;
    assert!(
        !verify(&faulted, &elf, &local()),
        "a group under another class's label"
    );
}

/// Route 2 (D-ROUTE2-ORDER O2): one block, one partition, two commit orders
/// (the F groups held back to the finish, [`Deviations::hold_class`]) prove
/// the same statement and the same bytes, and both verify; the stated groups'
/// classes are sorted. Needs `LAMBDA_VM_DETERMINISTIC_GRIND=1`.
#[test]
#[ignore = "box tier: proves a small block twice, LAMBDA_VM_DETERMINISTIC_GRIND=1"]
fn route2_two_close_orders_prove_the_same_bytes() {
    use crate::block_whir::slot_plan;
    assert!(
        crypto::grinding::deterministic(),
        "export LAMBDA_VM_DETERMINISTIC_GRIND=1"
    );
    let elf = elf();
    let prove = |hold: Option<char>| {
        prove_block_whir_local_with(
            &elf,
            &[],
            &opts(),
            &local(),
            &block_options(),
            &Deviations {
                hold_class: hold,
                ..Default::default()
            },
        )
        .expect("prove")
    };
    let (a, a_stamps) = prove(None);
    let (b, b_stamps) = prove(Some('F'));
    let tables =
        |s: &block_whir::BlockStamps| s.groups.iter().map(|g| g.tables).collect::<Vec<_>>();
    eprintln!(
        "route2 commit orders (tables a group): {:?} / {:?}",
        tables(&a_stamps),
        tables(&b_stamps)
    );
    assert_ne!(
        tables(&a_stamps),
        tables(&b_stamps),
        "holding F back moved no commit"
    );
    let bytes = |proof: &BlockWhirProof| {
        rkyv::to_bytes::<rkyv::rancor::Error>(proof)
            .expect("serialize")
            .to_vec()
    };
    assert_eq!(a.groups, b.groups, "the two statements' groups");
    assert!(
        bytes(&a) == bytes(&b),
        "two close orders moved the proof's bytes"
    );
    assert!(verify(&a, &elf, &local()), "the canonical proof verifies");
    let frame = block_whir::block_frame(a.statement(), &elf, &opts(), &local()).expect("frame");
    let rank = |c: Option<char>| {
        c.map_or(0, |c| {
            1 + slot_plan::CLASS_ORDER.iter().position(|&k| k == c).unwrap()
        })
    };
    let classes = slot_plan::frame_classes(&frame);
    eprintln!(
        "route2 stated classes {}",
        classes.iter().map(|c| c.unwrap_or('-')).collect::<String>()
    );
    assert!(
        classes.windows(2).all(|w| rank(w[0]) <= rank(w[1])),
        "the stated classes are sorted"
    );
}

/// Route 2 (O2): the early statement replays the same canonical order (no
/// mismatch, its groups the proof's), and the group observer numbers each
/// group by its stated place and hands every root in the proof's order.
#[test]
#[ignore = "box tier: proves a small block, run with --ignored --test-threads=1"]
fn route2_early_statement_and_observer_follow_the_canonical_order() {
    use std::sync::Mutex;
    let elf = elf();
    let mut o = block_options();
    o.layout_workers = 2;
    let early: Mutex<Option<(Vec<Vec<u32>>, Vec<block_whir::PreparedRoots>)>> = Mutex::new(None);
    let fin: Mutex<Option<(Vec<Vec<u32>>, Vec<block_whir::PreparedRoots>)>> = Mutex::new(None);
    let seen: Mutex<Vec<(usize, Vec<multilinear::whir_commit::Commitment>)>> =
        Mutex::new(Vec::new());
    let before = block_whir::early_statement_mismatches();
    let (proof, _) = block_whir::prove_block_whir_local_observed_early(
        elf.as_slice().into(),
        &[],
        &opts(),
        &local(),
        &o,
        &|st, roots| *fin.lock().unwrap() = Some((st.groups.to_vec(), roots.to_vec())),
        Some(&|st, roots| *early.lock().unwrap() = Some((st.groups.to_vec(), roots.to_vec()))),
        &|opened| {
            seen.lock()
                .unwrap()
                .push((opened.group, opened.roots.to_vec()))
        },
    )
    .expect("prove");
    assert_eq!(
        block_whir::early_statement_mismatches(),
        before,
        "the early statement matched"
    );
    let (early_groups, early_roots) = early.lock().unwrap().take().expect("an early statement");
    let (fin_groups, fin_roots) = fin.lock().unwrap().take().expect("the final statement");
    assert_eq!(early_groups, proof.groups);
    assert_eq!(fin_groups, proof.groups);
    assert_eq!(early_roots, fin_roots);
    let mut seen = seen.lock().unwrap().clone();
    seen.sort_by_key(|(g, _)| *g);
    assert_eq!(
        seen.iter().map(|(g, _)| *g).collect::<Vec<_>>(),
        (0..proof.groups.len()).collect::<Vec<_>>()
    );
    assert!(seen.iter().all(|(_, roots)| *roots == proof.proof.roots));
    assert!(verify(&proof, &elf, &local()));
}
