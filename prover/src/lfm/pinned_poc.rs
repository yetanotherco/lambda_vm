//! G0 PoC (measure only, never merged): the pinned chain's verifier. Today its one live caller
//! is `cli prove --fixed`'s writer of route 2's fixed file ([`pinned_poc_report`] on a fixed
//! run, `LevelsRun::is_fixed`); the G0 chain itself has no selector left.
//!
//! Under the G0 chain every non-last level carries its instruction
//! columns in prepared stacks (the parent holds the child's prepared roots as
//! constants), and the last level is host-evaluated. This module builds a
//! PER-BLOCK key entry (statement id -> the top level's artifacts, i.e. its
//! identity and held columns) from the prover's own run, writes the file the
//! pinned chain would publish (statement + tight last proof, no digested
//! points), and times a verifier that does only: the statement admission
//! (`block_frame`, its AIR-free laps reported apart), the statement id, one
//! key lookup, the tight decode and the last proof. MEASURE ONLY: with a
//! per-block key the level derivation has moved to key build; no soundness is
//! claimed.
#![allow(
    clippy::too_many_arguments,
    reason = "PoC emitters take the transcript pieces explicitly"
)]

use std::collections::HashMap;
use std::time::Instant;

use super::levels::LevelsRun;
use super::wire::TightShape;
use super::wlfm::{WlfmArtifacts, verify_wlfm};
use crate::block_whir::{
    BlockFormat, BlockProgram, BlockStatement, OwnedBlockStatement, block_frame_laps,
    block_statement_bytes,
};

/// One key entry: the top level's identity (its artifacts with the columns
/// the host evaluates) and where the block's words sit.
#[derive(Clone)]
pub struct PinnedEntry {
    artifacts: WlfmArtifacts,
    shape: TightShape,
    top: usize,
    state: std::ops::Range<usize>,
}

pub type PinnedKey = HashMap<multilinear::whir_commit::Commitment, PinnedEntry>;

#[derive(Default, Clone, Copy, Debug)]
struct Laps {
    frame: f64,
    frame_airfree: f64,
    hash: f64,
    lookup: f64,
    decode: f64,
    last: f64,
}

impl Laps {
    fn total_airfree(&self) -> f64 {
        self.frame_airfree + self.hash + self.lookup + self.decode + self.last
    }
    fn total_as_is(&self) -> f64 {
        self.frame + self.hash + self.lookup + self.decode + self.last
    }
}

fn verify_pinned(
    elf: &[u8],
    parsed: &executor::elf::Elf,
    opts: &crate::ProofOptions,
    format: &BlockFormat,
    st: BlockStatement<'_>,
    body: &[u8],
    key: &PinnedKey,
    force: Option<&PinnedEntry>,
) -> Result<Laps, String> {
    let mut l = Laps::default();
    let t = Instant::now();
    let mut laps = Vec::new();
    let frame = block_frame_laps(
        st,
        BlockProgram::loaded(elf, parsed),
        opts,
        format,
        Some(&mut laps),
    )
    .map_err(|e| format!("admission: {e:?}"))?;
    l.frame = t.elapsed().as_secs_f64();
    l.frame_airfree = laps
        .iter()
        .filter(|(n, _)| matches!(*n, "pages" | "checks" | "stacks"))
        .map(|(_, s)| s)
        .sum();
    let t = Instant::now();
    let bytes = block_statement_bytes(st, &frame.tag, frame.decoded.elf_digest(), &frame.config);
    let id = crate::statement::elf_digest(&bytes);
    l.hash = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let entry = match force {
        Some(e) => e,
        None => key
            .get(&id)
            .ok_or("no key entry for this statement: refused whole")?,
    };
    l.lookup = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let mut words = Vec::with_capacity(entry.top);
    words.extend(super::whir_block::id_words(&id));
    words.resize(
        entry.state.end,
        super::word::base_word(crate::tables::types::FE::zero()),
    );
    words.extend(
        super::whir_block::out_halves(st.public_output)
            .into_iter()
            .map(super::word::base_word),
    );
    if words.len() != entry.top {
        return Err(format!(
            "the block's words are {}, the key's top layout {}",
            words.len(),
            entry.top
        ));
    }
    let proof = super::wire::decode_tight(body, &entry.shape, words, entry.state.clone())?;
    l.decode = t.elapsed().as_secs_f64();
    let t = Instant::now();
    verify_wlfm(&entry.artifacts, &proof, &proof.public_words)
        .map_err(|e| format!("the last proof does not verify against the key: {e}"))?;
    l.last = t.elapsed().as_secs_f64();
    Ok(l)
}

/// Lane r2e2e-28 (measure only): each level's own proof verified natively against its own
/// artifacts with the proof's own words (no statement binding: a timing of the check alone),
/// one thread and the global pool, the median of `reps`: the last level's is the fixed-key
/// verifier's last-proof check; a closing level's is what one more level would cost if it
/// were verified.
fn native_levels(run: &LevelsRun, reps: usize, one: &rayon::ThreadPool) {
    for (k, (level, proof)) in run.levels.iter().zip(&run.proofs).enumerate() {
        let a = &level.build.artifacts;
        let mut line = format!(
            "POC PINNED native level {} prep {:?} rows {}",
            k + 1,
            a.prep,
            a.table_num_vars.iter().map(|&v| 1u64 << v).sum::<u64>()
        );
        for (name, pool) in [("one", Some(one)), ("many", None)] {
            let mut secs = Vec::new();
            let mut verdict = Ok(());
            for _ in 0..reps {
                let t = Instant::now();
                let go = || super::wlfm::verify_wlfm(a, proof, &proof.public_words);
                verdict = match pool {
                    Some(p) => p.install(go),
                    None => go(),
                };
                secs.push(t.elapsed().as_secs_f64());
            }
            line.push_str(&format!(
                " | {name} first {} median {} ms {}",
                ms(secs[0]),
                ms(median(secs[1..].to_vec())),
                match &verdict {
                    Ok(()) => "ACCEPTED".to_string(),
                    Err(e) => format!("REFUSED ({e})"),
                }
            ));
        }
        println!("{line}");
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn ms(s: f64) -> String {
    format!("{:.2}", s * 1e3)
}

/// The pinned chain's published bytes for `run`, the per-block key built
/// from it, the verifier timed on one thread and on the global pool, and the
/// two refusal probes. Prints `POC PINNED ...` lines; returns the file bytes.
/// Route 2 pair, piece 5: the pair coordinator's fixed file (outer version 8, the statement carries
/// its split) from its run, as [`pinned_poc_report`] writes the one-machine fixed file. Read back
/// before it is returned.
pub(crate) fn pair_fixed_file(
    run: &LevelsRun<OwnedBlockStatement>,
    compression: super::last_level::ProofCompression,
) -> Result<Vec<u8>, String> {
    use super::wlfm::WlfmPrep;
    let (last, below) = run.levels.split_last().ok_or("no last level")?;
    if below.is_empty()
        || below
            .iter()
            .any(|l| l.build.artifacts.prep != WlfmPrep::Closing)
    {
        return Err("the pair's fixed chain: a level below the last is not closing".into());
    }
    let final_proof = run.proofs.last().ok_or("no last proof")?;
    let top = run.plan.top_layout().total();
    if final_proof.public_words.len() != top {
        return Err(format!(
            "the last proof publishes {} words, the block's are {top}",
            final_proof.public_words.len()
        ));
    }
    let body = super::last_level::encode_wrap(&run.plan, &last.build.artifacts, final_proof, &[])?;
    // The c5w3 selector's final, when the chain took it at level 4 (the file records it).
    let compression = super::levels::chain_compression(compression, &last.build.artifacts);
    let file = super::levels_file::BlockLevelsFile {
        statement: run.base_proof.clone(),
        last_level: super::last_level::fixed_file(compression, &body)?,
    };
    let bytes = file.to_fixed_published_bytes(compression)?;
    super::levels_file::BlockLevelsFile::from_fixed_published(&bytes, Some(compression))?;
    Ok(bytes)
}

pub fn pinned_poc_report(
    elf: &[u8],
    run: &LevelsRun,
    compression: super::last_level::ProofCompression,
) -> Result<Vec<u8>, String> {
    use super::wlfm::WlfmPrep;
    let preps: Vec<WlfmPrep> = run.levels.iter().map(|l| l.build.artifacts.prep).collect();
    println!("POC PINNED preps {preps:?} (measure only, per-block key)");
    if run.levels.len() < 2
        || run.levels[..run.levels.len() - 1].iter().any(|l| {
            !matches!(
                l.build.artifacts.prep,
                WlfmPrep::Stacked | WlfmPrep::Closing
            )
        })
    {
        return Err(format!(
            "POC PINNED: non-last levels are not all stacked: {preps:?}"
        ));
    }
    let final_level = &run.levels.last().ok_or("no last level")?.build.artifacts;
    let final_proof = run.proofs.last().ok_or("no last proof")?;
    let top = run.plan.top_layout().total();
    if final_proof.public_words.len() != top {
        return Err(format!(
            "the last proof publishes {} words, the block's are {top}",
            final_proof.public_words.len()
        ));
    }
    // The file: the published header and statement, then the last-level
    // header, no digested points, the tight last proof.
    let body = super::last_level::encode_wrap(&run.plan, final_level, final_proof, &[])?;
    // Route 2's fixed chain (closing levels, `prove --fixed`): the minimal piece-10 path writes
    // the fixed-chain FILE (piece 4, version 6) that piece 9's `verify --fixed-key` reads, and
    // stops here (this PoC's per-block verifier predates the descriptor words and refuses it).
    if run.levels[..run.levels.len() - 1]
        .iter()
        .all(|l| l.build.artifacts.prep == WlfmPrep::Closing)
    {
        // The c5w3 selector's final, when the chain took it at level 4 (the file and the key
        // record it).
        let compression = super::levels::chain_compression(compression, final_level);
        let bytes = super::levels::fixed_file_of(
            &run.plan,
            &run.base_proof.statement().to_owned(),
            &run.levels,
            &run.proofs,
            compression,
        )?;
        println!(
            "POC PINNED fixed file (version {}) file_bytes {} (last body {} B; gate 307200)",
            super::last_level::FIXED_FILE_VERSION,
            bytes.len(),
            body.len()
        );
        // Measure only, under the report's own `ZF_POC_VERIFY_REPS`: each closing level's proof
        // (made on the card path) verified natively against its artifacts, after the clock.
        if let Some(reps) = std::env::var("ZF_POC_VERIFY_REPS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
        {
            let one = rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .map_err(|e| format!("pool: {e}"))?;
            native_levels(run, reps.max(2), &one);
        }
        return Ok(bytes);
    }
    let mut last_file = super::last_level::LAST_FILE_MAGIC.to_vec();
    last_file.extend_from_slice(&[
        super::last_level::LAST_FILE_VERSION_COMPRESSION,
        compression.code(),
        super::last_level::TIGHT_WIRE_CODE,
    ]);
    super::last_level::put_group_point_sets(&mut last_file, &[])?;
    last_file.extend_from_slice(&body);
    let statement: OwnedBlockStatement = run.base_proof.statement().to_owned();
    let bytes = super::levels_file::BlockLevelsFile::write_published(
        &statement,
        &last_file,
        compression,
        super::last_level::LAST_FILE_VERSION_COMPRESSION,
    )?;
    println!(
        "POC PINNED file_bytes {} (last body {} B; gate 307200)",
        bytes.len(),
        body.len()
    );

    // The key: per block (measure only), the top level's artifacts.
    let t = Instant::now();
    let (_, state) = super::whir_block::tight_public_words(&run.plan, &[]);
    let entry = PinnedEntry {
        artifacts: final_level.clone(),
        shape: TightShape::of(final_level)?,
        top,
        state,
    };
    let mut key = PinnedKey::new();
    key.insert(*run.plan.id(), entry.clone());
    let cells: usize = final_level
        .evaluated
        .iter()
        .flatten()
        .map(|m| 1usize << m.num_vars())
        .sum();
    println!(
        "POC PINNED key_entry build_ms {} columns_cells {cells} (~{} B at 8 B a cell) tables {}",
        ms(t.elapsed().as_secs_f64()),
        cells * 8,
        final_level.sizes.len()
    );

    let format = BlockFormat::DEFAULT;
    let opts = super::proof::block_base_options_under(&format.zf);
    let parsed = executor::elf::Elf::load(elf).map_err(|e| format!("elf: {e:?}"))?;
    let st = statement.view();
    let reps: usize = std::env::var("ZF_POC_VERIFY_REPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(7);
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .map_err(|e| format!("pool: {e}"))?;
    native_levels(run, reps, &one);
    for (name, pool) in [("one", Some(&one)), ("many", None)] {
        let mut all = Vec::new();
        for _ in 0..reps {
            let go = || verify_pinned(elf, &parsed, &opts, &format, st, &body, &key, None);
            let l = match pool {
                Some(p) => p.install(go),
                None => go(),
            }?;
            all.push(l);
        }
        let first = all[0];
        let med = |f: fn(&Laps) -> f64| ms(median(all[1..].iter().map(f).collect()));
        println!(
            "POC PINNED verify {name} threads {} first_ms airfree {} as_is {} | warm median_ms airfree {} as_is {} | frame {} frame_airfree {} hash {} lookup {} decode {} last {}",
            pool.map_or(rayon::current_num_threads(), |p| p.current_num_threads()),
            ms(first.total_airfree()),
            ms(first.total_as_is()),
            med(Laps::total_airfree),
            med(Laps::total_as_is),
            med(|l| l.frame),
            med(|l| l.frame_airfree),
            med(|l| l.hash),
            med(|l| l.lookup),
            med(|l| l.decode),
            med(|l| l.last),
        );
    }

    // Probe 1: the key's identity differs from the proof's (one column cell
    // of the top level changed, its identity recomputed): refused.
    let mut other = entry.clone();
    let col = other
        .artifacts
        .evaluated
        .iter_mut()
        .flatten()
        .next()
        .ok_or("the top level holds no column")?;
    let mut evals = col.evals().to_vec();
    evals[0] += crate::tables::types::FE::one();
    *col = multilinear::mle::Mle::new(evals).map_err(|e| format!("{e:?}"))?;
    other.artifacts.program_id = super::wlfm::wlfm_program_id(&other.artifacts);
    let mut other_key = PinnedKey::new();
    other_key.insert(*run.plan.id(), other);
    let p1 = verify_pinned(elf, &parsed, &opts, &format, st, &body, &other_key, None);
    println!(
        "POC PINNED probe identity_differs: {}",
        match &p1 {
            Ok(_) => "ACCEPTED (BAD)".to_string(),
            Err(e) => format!("refused: {}", e.chars().take(160).collect::<String>()),
        }
    );
    // Probe 2: the statement mutated after keying (one public output byte):
    // no entry (refused whole), and forced onto the block's entry: refused.
    let mut mutated = statement.clone();
    let p2 = if mutated.public_output.is_empty() {
        Err("no public output to mutate".to_string())
    } else {
        mutated.public_output[0] ^= 1;
        verify_pinned(
            elf,
            &parsed,
            &opts,
            &format,
            mutated.view(),
            &body,
            &key,
            None,
        )
    };
    let p3 = verify_pinned(
        elf,
        &parsed,
        &opts,
        &format,
        mutated.view(),
        &body,
        &key,
        Some(&entry),
    );
    for (name, p) in [
        ("statement_mutated_lookup", &p2),
        ("statement_mutated_forced", &p3),
    ] {
        println!(
            "POC PINNED probe {name}: {}",
            match p {
                Ok(_) => "ACCEPTED (BAD)".to_string(),
                Err(e) => format!("refused: {}", e.chars().take(160).collect::<String>()),
            }
        );
    }
    // G2: each closing level's own proof verified natively (must accept). The tamper probes
    // live in the tests only (review R-G2 L4: no test switch in the production check;
    // `closing_tests`).
    let mut closing_ok = true;
    for (k, (level, proof)) in run.levels.iter().zip(&run.proofs).enumerate() {
        let a = &level.build.artifacts;
        if a.prep != WlfmPrep::Closing {
            continue;
        }
        let t = std::time::Instant::now();
        let honest = super::wlfm::verify_wlfm(a, proof, &proof.public_words);
        let secs = t.elapsed().as_secs_f64();
        println!(
            "POC PINNED closing level {}: honest {} ({secs:.3} s)",
            k + 1,
            match &honest {
                Ok(()) => "ACCEPTED".to_string(),
                Err(e) => format!("refused: {}", e.chars().take(120).collect::<String>()),
            }
        );
        closing_ok &= honest.is_ok();
    }
    let ok = p1.is_err() && p2.is_err() && p3.is_err() && closing_ok;
    println!("POC PINNED probes {}", if ok { "PASS" } else { "FAIL" });
    Ok(bytes)
}
