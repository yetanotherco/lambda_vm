//! Fixed multi-leaf join and independent CPU enrollment for the two giant blocks.

use std::path::Path;

use crate::block_whir::OwnedBlockStatement;
use crate::lfm::{
    LfmWord, last_level,
    levels_file::BlockLevelsFile,
    route2_fixed::{LoadedFixedKey, read_fixed_key_file},
    route2_key::FixedKeyEntry,
    route2_key_build,
    route2_key_catalog::{authenticate_entry, read_path},
    whir_block::fixed_leaf_partition,
};
use crate::tables::types::FE;

use super::super::giant_leaf::{check_children, join_program, prepare, prepare_wrap};
use super::*;

pub(super) struct Block {
    height: u64,
    pub cuts: &'static [usize],
}

impl Block {
    fn genuine_c5(&self) -> bool {
        REQUESTED == ProofCompression::Five && self.height == GIANT_C5_BLOCK
    }

    pub fn from_env() -> Result<Self, String> {
        match std::env::var("GIANT_BLOCK").as_deref() {
            Ok("26617684") => Ok(Self {
                height: 26617684,
                cuts: &[0, 21, 34],
            }),
            Ok("26622548") => Ok(Self {
                height: 26622548,
                cuts: &[0, 36, 57, 68, 79, 91],
            }),
            _ if super::super::twoleaf::on() => Ok(Self {
                height: 0,
                cuts: &[],
            }),
            _ => Err("GIANT_BLOCK must name 26617684 or 26622548".into()),
        }
    }
}

const BUILDER: &[u8] = b"ZF-FIXED-LEAF-JOIN-1";
const REQUESTED: ProofCompression = if cfg!(feature = "route2-160") {
    ProofCompression::Five
} else {
    ProofCompression::Four
};
const CHAIN_KIND: ChainKind = ChainKind::FixedClosingHost;
const GIANT_C5_BLOCK: u64 = 26622548;

#[derive(Default)]
pub(super) struct JoinCache(Option<JoinEntry>);

struct JoinEntry {
    key: ProgramKey,
    program: LfmProgram,
    prebuild: WlfmPrebuild,
}

fn join_key(plan: &WhirBlockPlan, children: &[&WlfmChild]) -> ProgramKey {
    // The ordered child program IDs bind their complete Closing shapes and
    // prepared roots. The plan key also pins the enrolled statement/layout.
    let settings = format!(
        "{:?}/{:?}/{:?}/{:?}/{:?}/{:?}/{:?}/{:?}",
        plan.cap_mux(),
        level_rate(),
        levers_bound(REQUESTED.last(), CHAIN_KIND, 1, false),
        level_rounds(plan),
        level_lean_tail(1),
        wlfm::chunk_log(),
        wlfm::narrow_commit(),
        wlfm::chip_records(),
    );
    let mut words: Vec<&[u8]> = vec![BUILDER, plan.id(), settings.as_bytes()];
    words.extend(
        children
            .iter()
            .map(|child| child.artifacts.program_id.as_slice()),
    );
    ProgramKey::of("giant-leaf-join-1", &words)
}

fn check_join_budget(
    plan: &WhirBlockPlan,
    program: &LfmProgram,
    budget: u64,
) -> Result<usize, String> {
    let cost = price(&shape(plan, program, ChainKind::FixedClosing)?, budget)?;
    if cost.rows > ROW_LIMIT || cost.peak > budget {
        return Err("the fixed join exceeds the row or card gate".into());
    }
    Ok(cost.rows)
}

fn prepare_join<'a>(
    plan: &WhirBlockPlan,
    children: &[&WlfmChild],
    budget: u64,
    cache: Option<&'a mut JoinCache>,
    fresh: &'a mut Option<LfmProgram>,
) -> Result<(&'a LfmProgram, WlfmPrebuild, usize), String> {
    check_children(plan, children)?;
    if let Some(cache) = cache {
        let key = join_key(plan, children);
        let hit = cache.0.as_ref().is_some_and(|entry| entry.key == key);
        println!("GIANT JOIN CACHE hit={hit}");
        let rows;
        let entry = if hit {
            let entry = cache.0.as_ref().expect("the matching join entry");
            rows = check_join_budget(plan, &entry.program, budget)?;
            entry
        } else {
            let program = join_program(plan, children)?;
            rows = check_join_budget(plan, &program, budget)?;
            let prebuild = prepare(plan, &program, 1, REQUESTED)?;
            cache.0.insert(JoinEntry {
                key,
                program,
                prebuild,
            })
        };
        return Ok((&entry.program, entry.prebuild.copy_closing_prebuild(), rows));
    }
    let program = fresh.insert(join_program(plan, children)?);
    let rows = check_join_budget(plan, program, budget)?;
    Ok((program, prepare(plan, program, 1, REQUESTED)?, rows))
}

fn execute(
    program: &LfmProgram,
    build: &WlfmBuild,
    arenas: &[Vec<LfmWord>],
) -> Result<WlfmProof, String> {
    let filled = wlfm::execute_and_fill(program, arenas, build.artifacts.hasher)?;
    wlfm::prove_wlfm_traces_as(build, filled, true, WlfmProving::Streamed)
}

fn check_refusals(
    plan: &WhirBlockPlan,
    program: &LfmProgram,
    arenas: &[Vec<LfmWord>],
    group_count: usize,
) -> Result<(), String> {
    let invalid_cuts: [(&str, &[usize]); 3] = [
        ("missing group", &[1, 21, group_count]),
        ("duplicate boundary", &[0, 21, 21, group_count]),
        ("reordered boundary", &[0, 22, 21, group_count]),
    ];
    for (name, cuts) in invalid_cuts {
        if fixed_leaf_partition(cuts, group_count).is_ok() {
            return Err(format!("the fixed join admitted a partition with {name}"));
        }
        println!("GIANT REFUSED {name} at partition admission");
    }
    let refused =
        |name, wrong: Vec<Vec<LfmWord>>| match crate::lfm::executor::execute(program, &wrong) {
            Ok(_) => Err(format!("the fixed join executed with {name}")),
            Err(why) => {
                println!("GIANT REFUSED {name} at join execution: {why:?}");
                Ok(())
            }
        };
    let mut reordered = arenas.to_vec();
    reordered.swap(0, 1);
    refused("reordered leaf arenas", reordered)?;
    let layout = plan.child_layout();
    for (name, index) in [
        ("mismatched descriptor", layout.desc(0)),
        ("mismatched root", layout.total()),
        ("wrong output", layout.out_half(0)),
        ("wrong carrier share", layout.sum()),
    ] {
        let mut wrong = arenas.to_vec();
        wrong[0][index][0] += FE::from(1u64);
        refused(name, wrong)?;
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "The test driver receives independently prepared leaves, output, timing, and cache."
)]
pub(super) fn prove(
    plan: &WhirBlockPlan,
    statement: &OwnedBlockStatement,
    leaves: Vec<(WlfmChild, WlfmProof)>,
    budget: u64,
    out: &Path,
    started: Instant,
    base_chains: usize,
    cache: Option<&mut JoinCache>,
) -> Result<(), String> {
    let genuine_c5 = Block::from_env()?.genuine_c5();
    let join_started = Instant::now();
    let before = Fallbacks::read();
    let leaf_chains: Vec<_> = leaves
        .iter()
        .map(|(_, p)| chains(&p.proof, &p.prepared))
        .collect();
    let children: Vec<_> = leaves.iter().map(|(child, _)| child).collect();
    let mut fresh = None;
    let (program, prebuild, rows) = prepare_join(plan, &children, budget, cache, &mut fresh)?;
    let setup_secs = join_started.elapsed().as_secs_f64();
    let stage = Instant::now();
    let arenas = leaves
        .iter()
        .map(|(child, proof)| wlfm_leg_arena(child, proof))
        .collect::<Result<Vec<_>, _>>()?;
    let arena_secs = stage.elapsed().as_secs_f64();
    let stage = Instant::now();
    let mut level = commit_level_staged(prebuild, 1, Clock::default())?;
    let commit_secs = stage.elapsed().as_secs_f64();
    let stage = Instant::now();
    let filled = wlfm::execute_and_fill(program, &arenas, level.artifacts.hasher)?;
    let fill_secs = stage.elapsed().as_secs_f64();
    let stage = Instant::now();
    let mut proof = wlfm::prove_wlfm_traces_as(&level, filled, true, WlfmProving::Streamed)?;
    let prove_secs = stage.elapsed().as_secs_f64();
    let join_chains = chains(&proof.proof, &proof.prepared);
    println!(
        "GIANT JOIN secs={:.3} rows={rows} chains={join_chains} setup={setup_secs:.3} arena={arena_secs:.3} commit={commit_secs:.3} execute_fill={fill_secs:.3} prove={prove_secs:.3}",
        join_started.elapsed().as_secs_f64(),
    );
    before.report("join");
    let refusals = std::env::var_os("GIANT_REFUSALS")
        .is_some()
        .then_some((program, arenas));
    drop(leaves);
    let mut upper_chains = Vec::new();

    // The joined level is the first of the usual one-parent wrapping chain.
    // The Closing leaf proofs stay beneath it, in the join's private witness.
    for index in 2..=MAX_LEVELS {
        let wrap_started = Instant::now();
        let before = Fallbacks::read();
        let child = child_of_build(plan, &level, index - 1);
        let (program, _) = next_program(&child, index, false)?;
        let arenas = [wlfm_leg_arena(&child, &proof)?];
        drop(level);
        let _ = crate::alloc_purge::purge_now();
        let pre = prepare_wrap(plan, &program, index, REQUESTED, genuine_c5)?;
        level = commit_level_staged(pre, index, Clock::default())?;
        let last_budget = LastLevelBudget::raise(level.artifacts.prep);
        proof = execute(&program, &level, &arenas)?;
        drop(last_budget);
        let count = chains(&proof.proof, &proof.prepared);
        upper_chains.push(count);
        println!(
            "GIANT WRAP index={index} secs={:.3} chains={count}",
            wrap_started.elapsed().as_secs_f64()
        );
        before.report(&format!("wrap={index}"));
        if !level_more(REQUESTED.stop(), index, &level) {
            let compression = chain_compression(REQUESTED, &level.artifacts);
            if level.artifacts.prep != WlfmPrep::ClosingHost {
                return Err("the fixed join requires a committed final".into());
            }
            let body = last_level::encode_wrap(plan, &level.artifacts, &proof, &[])?;
            let file = BlockLevelsFile {
                statement: statement.clone(),
                last_level: last_level::fixed_file_with_final(compression, &body, true)?,
            };
            let bytes = file.to_fixed_published_bytes(compression)?;
            write(out, &bytes)?;
            BlockLevelsFile::from_fixed_published(&read(out)?, Some(compression))?;
            let elapsed = started.elapsed().as_secs_f64();
            let m = base_chains
                + join_chains
                + leaf_chains.iter().sum::<usize>()
                + upper_chains.iter().sum::<usize>();
            println!(
                "GIANT CHAINS M={m} base={base_chains} leaves={leaf_chains:?} join={join_chains} upper={upper_chains:?}"
            );
            println!(
                "GIANT FILE compression={} bytes={} driver_secs={elapsed:.3} wraps={}",
                compression.word(),
                bytes.len(),
                index - 1
            );
            if let Some((program, arenas)) = refusals {
                check_refusals(plan, program, &arenas, statement.groups.len())?;
            }
            return Ok(());
        }
    }
    Err("the fixed join has no final wrap".into())
}

/// Design A7 (PoC): the two place leaves' fixed join at level 2, then the fixed chain from
/// level 3 to the evaluated final ([`super::super::twoleaf`]); each stage timed, the file written.
pub(super) fn prove_twoleaf(
    plan: &WhirBlockPlan,
    statement: &OwnedBlockStatement,
    leaves: Vec<(WlfmChild, WlfmProof)>,
    out: &Path,
    started: Instant,
    base_chains: usize,
) -> Result<(), String> {
    use super::super::twoleaf;
    let join_started = Instant::now();
    let before = Fallbacks::read();
    let leaf_chains: Vec<_> = leaves
        .iter()
        .map(|(_, p)| chains(&p.proof, &p.prepared))
        .collect();
    let children: Vec<_> = leaves.iter().map(|(child, _)| child).collect();
    let stage = Instant::now();
    let program = twoleaf::join_program(plan, &children)?;
    let emit_secs = stage.elapsed().as_secs_f64();
    let stage = Instant::now();
    let sl = (REQUESTED.stop(), REQUESTED.last());
    let pre = twoleaf::prepare_join(plan, &program, sl)?;
    let prepare_secs = stage.elapsed().as_secs_f64();
    let stage = Instant::now();
    let arenas = leaves
        .iter()
        .map(|(child, proof)| wlfm_leg_arena(child, proof))
        .collect::<Result<Vec<_>, _>>()?;
    let arena_secs = stage.elapsed().as_secs_f64();
    let stage = Instant::now();
    let mut level = commit_level_staged(pre, twoleaf::JOIN_LEVEL, Clock::default())?;
    let commit_secs = stage.elapsed().as_secs_f64();
    let stage = Instant::now();
    let filled = wlfm::execute_and_fill(&program, &arenas, level.artifacts.hasher)?;
    let fill_secs = stage.elapsed().as_secs_f64();
    let stage = Instant::now();
    let mut proof = wlfm::prove_wlfm_traces_as(&level, filled, true, WlfmProving::Streamed)?;
    let prove_secs = stage.elapsed().as_secs_f64();
    let join_chains = chains(&proof.proof, &proof.prepared);
    let rows = program.instrs.len();
    println!(
        "A7 JOIN secs={:.3} instrs={rows} chains={join_chains} polys={:?} emit={emit_secs:.3} prepare={prepare_secs:.3} arena={arena_secs:.3} commit={commit_secs:.3} execute_fill={fill_secs:.3} prove={prove_secs:.3}",
        join_started.elapsed().as_secs_f64(),
        level.artifacts.sizes,
    );
    before.report("join");
    drop((leaves, arenas, program));
    let mut upper_chains = Vec::new();
    let mut upper_secs = Vec::new();
    for index in twoleaf::JOIN_LEVEL + 1..=MAX_LEVELS {
        let level_started = Instant::now();
        let before = Fallbacks::read();
        let child = child_of_build(plan, &level, index - 1);
        let stage = Instant::now();
        let (program, pre) = twoleaf::prepare_upper(&child, index, sl)?;
        let prepare_secs = stage.elapsed().as_secs_f64();
        let arenas = [wlfm_leg_arena(&child, &proof)?];
        drop(level);
        let stage = Instant::now();
        level = commit_level_staged(pre, index, Clock::default())?;
        let commit_secs = stage.elapsed().as_secs_f64();
        let stage = Instant::now();
        let last_budget = LastLevelBudget::raise(level.artifacts.prep);
        proof = execute(&program, &level, &arenas)?;
        drop(last_budget);
        let prove_secs = stage.elapsed().as_secs_f64();
        let count = chains(&proof.proof, &proof.prepared);
        upper_chains.push(count);
        upper_secs.push(commit_secs + prove_secs);
        println!(
            "A7 LEVEL index={index} prep={:?} secs={:.3} prepare_emit={prepare_secs:.3} commit={commit_secs:.3} fill_prove={prove_secs:.3} chains={count}",
            level.artifacts.prep,
            level_started.elapsed().as_secs_f64(),
        );
        before.report(&format!("level={index}"));
        if !twoleaf::more(sl.0, index, &level) {
            let compression = chain_compression(REQUESTED, &level.artifacts);
            let body = last_level::encode_wrap(plan, &level.artifacts, &proof, &[])?;
            let file = BlockLevelsFile {
                statement: statement.clone(),
                last_level: last_level::fixed_file(compression, &body)?,
            };
            let bytes = file.to_fixed_published_bytes(compression)?;
            write(out, &bytes)?;
            BlockLevelsFile::from_fixed_published(&read(out)?, Some(compression))?;
            let m = base_chains
                + join_chains
                + leaf_chains.iter().sum::<usize>()
                + upper_chains.iter().sum::<usize>();
            println!(
                "A7 CHAIN levels={index} M={m} base={base_chains} leaves={leaf_chains:?} join={join_chains} upper={upper_chains:?} upper_secs={upper_secs:?}"
            );
            println!(
                "A7 FILE compression={} bytes={} driver_secs={:.3}",
                compression.word(),
                bytes.len(),
                started.elapsed().as_secs_f64(),
            );
            return Ok(());
        }
    }
    Err("two leaves: no final level".into())
}

fn catalog_root() -> Result<crate::lfm::route2_key_catalog::CatalogDigest, String> {
    use crate::lfm::route2_key_catalog::DIGEST_BYTES;

    let digits = 2 * DIGEST_BYTES;
    let word =
        std::env::var("GIANT_CATALOG_ROOT").map_err(|e| format!("GIANT_CATALOG_ROOT: {e}"))?;
    let error = || format!("GIANT_CATALOG_ROOT must be a {digits}-digit hexadecimal catalog root");
    if word.len() != digits || !word.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(error());
    }
    let mut root = [0; DIGEST_BYTES];
    for (i, byte) in root.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&word[2 * i..2 * i + 2], 16).map_err(|_| error())?;
    }
    Ok(root)
}

pub(super) fn enroll(elf: &[u8], ordinary: &Path, key: &Path, block: Block) -> Result<(), String> {
    let (_, file) = BlockLevelsFile::from_published(&read(ordinary)?, None)?;
    let (format, _, _) = default_block_base()?;
    let started = Instant::now();
    let (entry, _) = route2_key_build::build_entry_with_chain(
        elf,
        &format,
        &file.statement,
        block.genuine_c5().then_some(REQUESTED),
        true,
        false,
        block.cuts,
        block.height,
        BUILDER,
        || {
            super::super::giant_leaf::derive(
                elf,
                &format,
                file.statement.view(),
                block.cuts,
                REQUESTED,
                block.genuine_c5(),
            )
        },
    )?;
    let bytes = entry.to_bytes();
    write(key, &bytes)?;
    println!(
        "GIANT KEY secs={:.3} bytes={}",
        started.elapsed().as_secs_f64(),
        bytes.len()
    );
    Ok(())
}

pub(super) fn verify(elf: &[u8], path: &Path, key: &Path) -> Result<(), String> {
    let proof = read(path)?;
    let (format, _, _) = default_block_base()?;
    let started = Instant::now();
    let key = read_fixed_key_file(key)?;
    let path = read_path(&env_path("GIANT_CATALOG_PATH")?)?;
    let authenticated = authenticate_entry(&catalog_root()?, &key, &path)?;
    let entry = FixedKeyEntry::from_bytes(&key)?;
    if entry.provenance.block == GIANT_C5_BLOCK && entry.compression != REQUESTED {
        return Err(
            "block 26622548 requires an independently enrolled root at the requested compression"
                .into(),
        );
    }
    let loaded = LoadedFixedKey::load_resident_committed(authenticated, elf)?;
    println!(
        "GIANT KEY LOAD secs={:.6} keyed=true",
        started.elapsed().as_secs_f64()
    );
    let started = Instant::now();
    let accepted = loaded.verify(&proof, None)?;
    println!(
        "GIANT KEY PRIME secs={:.6}",
        started.elapsed().as_secs_f64()
    );
    for sample in 1..=5 {
        let started = Instant::now();
        loaded.verify(&proof, None)?;
        println!(
            "GIANT KEY VERIFY sample={sample} secs={:.6}",
            started.elapsed().as_secs_f64()
        );
    }

    let enrolled = crate::lfm::levels_file::statement_from_bytes(&entry.last_level)?;
    if accepted.output != enrolled.public_output {
        return Err("the proved output differs from the independently enrolled output".into());
    }
    let started = Instant::now();
    if loaded.proof_dispatch(&proof)? != loaded.dispatch_index() {
        return Err("the proof does not dispatch to its enrolled catalog entry".into());
    }
    println!(
        "GIANT DISPATCH secs={:.6} output_bytes={} matches_enrollment=true",
        started.elapsed().as_secs_f64(),
        accepted.output.len(),
    );

    let mut corrupt = proof.clone();
    let flip = corrupt.len() / 2;
    corrupt[flip] ^= 1;
    let why = loaded
        .verify(&corrupt, None)
        .expect_err("a corrupted proof verified");
    println!("GIANT REFUSED corrupt byte {flip}: {why}");
    let mut mismatched = entry;
    mismatched.last_id[0] ^= 1;
    if LoadedFixedKey::load_test_resident_committed(mismatched.to_bytes(), elf).is_ok() {
        return Err("the keyed loader accepted a mismatched root identity".into());
    }
    println!("GIANT REFUSED wrong root key at keyed load");
    if std::env::var_os("GIANT_REFUSALS").is_some() && mismatched.provenance.block == 26617684 {
        let (_, file) =
            BlockLevelsFile::from_fixed_published(&proof, Some(mismatched.compression))?;
        let (other, _) = route2_key_build::build_entry_with_chain(
            elf,
            &format,
            &file.statement,
            None,
            true,
            false,
            &[0, 20, 34],
            26617684,
            BUILDER,
            || {
                super::super::giant_leaf::derive(
                    elf,
                    &format,
                    file.statement.view(),
                    &[0, 20, 34],
                    REQUESTED,
                    false,
                )
            },
        )?;
        let wrong_key = LoadedFixedKey::load_test_resident_committed(other.to_bytes(), elf)?;
        let why = wrong_key
            .verify(&proof, None)
            .expect_err("the proof verified under the other cut");
        println!("GIANT REFUSED alternate key: {why}");
    }
    Ok(())
}

/// The join binds each leg through the child identity absorbed before its challenges.
#[cfg(all(feature = "cuda", feature = "route2-160"))]
#[test]
#[ignore = "prove a Closing leaf on the Box D card"]
fn route2_giant_join_refuses_same_shape_wrong_leaf_identity() -> Result<(), String> {
    use super::super::giant_leaf::emit_join;
    use crate::lfm::{
        block_node::BlockLayout,
        builder::{B3Block, B3Cv},
        executor::{LfmExecError, execute, locate_addr},
        whir_block::{R2_DESC_PUBLIC_WORDS, finish_program},
        wlfm::{build_wlfm_under, verify_wlfm},
        wlfm_leg::wlfm_leg_builder,
    };

    assert_eq!(crate::security_posture::name(), "production");
    let _permit = crate::lfm::device_permit::serial_for_test();
    let layout = BlockLayout::child(2, 2).with_desc(R2_DESC_PUBLIC_WORDS);
    let build_leaf = |salt: u64| -> Result<_, String> {
        let mut b = wlfm_leg_builder();
        let inputs =
            core::array::from_fn(|i| b.digest_const([FE::from(4 * i as u64 + salt); 4]).as_cell());
        b.b3_compress(
            B3Cv::Iv,
            B3Block::Lanes(inputs),
            64,
            crypto::hash::blake3::chain::FLAGS_ONE_BLOCK as u8,
        );
        let zero = b.felt_const(FE::zero()).as_cell();
        for _ in 0..layout.total() {
            b.public(zero);
        }
        let program = finish_program(b)?;
        let levers = levers_bound(DEFAULT_BLOCK_LAST, ChainKind::FixedClosing, 1, false);
        let build = build_wlfm_under(
            &program,
            crate::lfm::hash::HasherKind::Poseidon1W16,
            WlfmRate::Two,
            levers,
            true,
        )?;
        Ok((program, build))
    };
    let (program, proved) = build_leaf(13)?;
    let (_, wrong) = build_leaf(29)?;
    assert_eq!(proved.artifacts.prep, WlfmPrep::Closing);
    assert_eq!(wrong.artifacts.prep, WlfmPrep::Closing);
    assert_eq!(proved.artifacts.lfm_chunks, wrong.artifacts.lfm_chunks);
    assert_eq!(proved.artifacts.b3l, wrong.artifacts.b3l);
    assert_ne!(
        proved.artifacts.stacks[0].roots,
        wrong.artifacts.stacks[0].roots
    );
    assert_ne!(proved.artifacts.program_id, wrong.artifacts.program_id);
    let filled = wlfm::execute_and_fill(&program, &[], proved.artifacts.hasher)?;
    let proof = wlfm::prove_wlfm_traces_as(&proved, filled, true, WlfmProving::Streamed)?;
    verify_wlfm(&proved.artifacts, &proof, &proof.public_words)
        .map_err(|err| format!("honest Closing proof: {err:?}"))?;

    let proved = WlfmChild {
        artifacts: proved.artifacts.without_columns(),
        num_public_words: layout.total(),
        cap_mux: None,
    };
    let mut other = proved.clone();
    other.artifacts = wrong.artifacts.without_columns();
    let arena = wlfm_leg_arena(&proved, &proof)?;
    let arenas = [arena.clone(), arena];
    let honest = emit_join(layout, None, &[&proved, &proved])?;
    execute(&honest, &arenas).expect("the honest two-leg join executes");

    let refused = |child: &WlfmChild| -> Result<(u64, String), String> {
        let join = emit_join(layout, None, &[child, &proved])?;
        assert_eq!(join.arena_schema.lens, honest.arena_schema.lens);
        match execute(&join, &arenas) {
            Err(LfmExecError::DivByZero { addr }) => Ok((addr, locate_addr(&join, addr))),
            Err(err) => Err(format!("expected a transcript assertion, found {err:?}")),
            Ok(_) => Err("the join accepted a proof under another leaf's identity".into()),
        }
    };
    let real = refused(&other)?;
    // Keep the honest prepared roots and change only the identity in the transcript.
    let mut identity_only = proved.clone();
    identity_only.artifacts.program_id = other.artifacts.program_id;
    let control = refused(&identity_only)?;
    assert_eq!(real.0, control.0, "{}\n{}", real.1, control.1);
    println!(
        "GIANT JOIN REFUSED at leg 0's fixed child identity: {}",
        real.1
    );
    Ok(())
}
