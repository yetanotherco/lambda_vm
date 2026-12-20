//! kcsound stage 3: design B's K / C bundle made at release (`lean_plan kcbundle`, `kcpin`).
//! The bundle is made by THIS build's classifier (the walk's shadow pass with the process maps as
//! its source) over the release's census proofs, and holds every digest some K / C key of those
//! proofs named ([`super::kc_bundle`]).

use super::verifier_key::VerifierKey;

/// The K / C bundle of `proofs` (published block proofs of `elf`), each verified under `key` (a
/// version-6 key pinning the release macros and the ROM; the caller sets the design B
/// environment as for a verify) with the collector on: the bundle's bytes and a summary line.
/// Any proof that does not verify fails the generation, and so does any release macro a verify
/// would refuse, used by `proofs` or not. Needs the walk (`canon-tiers`).
pub fn kc_bundle_of_proofs(
    elf: &[u8],
    key: &VerifierKey,
    proofs: &[Vec<u8>],
) -> Result<(Vec<u8>, String), String> {
    #[cfg(all(
        feature = "parallel",
        feature = "canon-tiers",
        not(feature = "blake2b-320")
    ))]
    {
        use super::designb_host::verify::{check_every_release_macro, release_key, release_macros};
        use super::kc_bundle::{ReleaseIds, collect_begin, collect_finish};
        use super::levels_file::BlockLevelsFile;
        let macros = check_every_release_macro().map_err(|e| format!("kcbundle: {e}"))?;
        collect_begin();
        // Section (d): the piece library, recorded on each census proof's walk.
        super::designb_host::sched2::prec::begin_record(super::designb_host::L1_ORDER_VERSION);
        for (i, bytes) in proofs.iter().enumerate() {
            let range = BlockLevelsFile::is_range_published(bytes);
            let (level, file) = if range {
                BlockLevelsFile::from_range_published(bytes, None)?
            } else {
                BlockLevelsFile::from_published(bytes, None)?
            };
            key.verify_ethrex(elf, &file, level, range, None)
                .map_err(|e| format!("census proof {i}: {e}"))?;
        }
        let ids = ReleaseIds {
            elf: *blake3::hash(elf).as_bytes(),
            shape_table: super::whir_block::lean_plan::release_table(elf)?.digest(),
            rom: release_key()?
                .ok_or("kcbundle: no ROM (LAMBDA_DESIGNB_KEY)")?
                .file_digest,
            macros: release_macros()?
                .ok_or("kcbundle: no release macros (LAMBDA_DESIGNB_MACROS)")?
                .1
                .digest,
        };
        let (pieces, pieces_line) = super::designb_host::sched2::prec::finish_record()?;
        super::kc_bundle::set_collected_pieces(pieces)?;
        let out = collect_finish(&ids)?;
        let t = std::time::Instant::now();
        let b = super::kc_bundle::KcBundle::parse(&out)?;
        let parse_ms = t.elapsed().as_secs_f64() * 1e3;
        let (templates, hints) = b.pieces.as_ref().map_or((0, 0), |p| p.sizes());
        let line = format!(
            "KCBUNDLE proofs {} release macros checked {macros} bus decisions {} fixed-row lists {} \
             bytes {} blake3 {} source {}\n\
             {pieces_line}\nKCBUNDLE section (d): {} bytes, {templates} templates, {hints} hint \
             keys; the bundle parsed in {parse_ms:.1} ms",
            proofs.len(),
            b.buses.len(),
            b.rows.len(),
            out.len(),
            super::kc_bundle::hex(&b.file_digest),
            super::kc_bundle::hex(&b.source),
            b.pieces_len
        );
        Ok((out, line))
    }
    #[cfg(not(all(
        feature = "parallel",
        feature = "canon-tiers",
        not(feature = "blake2b-320")
    )))]
    {
        let _ = (elf, key, proofs);
        Err("kcbundle needs the design B walk (build with --features canon-tiers)".into())
    }
}

/// The environment words the release gate accepts: `PATH` and the design B paths a verify reads
/// (the ROM, the release macros, the tier tables, design W's list, the K / C bundle). Anything
/// else refuses the gate, so it runs with the scrubbed environment it claims (review
/// R-KCREPLAY-RO C1).
pub const KC_GATE_ENV: [&str; 7] = [
    "PATH",
    "LAMBDA_DESIGNB_KEY",
    "LAMBDA_DESIGNB_MACROS",
    "LAMBDA_DESIGNB_TIERS",
    "LAMBDA_DESIGNB_RANGE_TIERS",
    "LAMBDA_DESIGNB_W_LIST",
    "LAMBDA_DESIGNB_KC_BUNDLE",
];

/// Review R-KCREPLAY-RO C1, the release gate, run by the shipped verifier binary (`cli
/// kc-release-gate`): each of `proofs` (name, published bytes) verified under `key` (a version-7
/// key pinning the bundle `LAMBDA_DESIGNB_KC_BUNDLE` names) with the K / C walk in its shadow arm
/// (capture, and the bundle's replay must equal it, else the proof is refused). Passes when every
/// proof verifies (0 differences), no group that has a release macro misses it
/// ([`super::kc_bundle::GateWalks`]), every walk's leaves are its full emission's (the piece
/// templates that stamped one are counted, the others named, which fails nothing: a template no
/// proof here takes rests on its recording), every record of the bundle is visited by some proof, every
/// release macro passes the checks a verify runs on the ones it uses, and the environment holds
/// only [`KC_GATE_ENV`]. `Ok`: the macros checked, per record its groups and the proofs that cover
/// it, then the summary line. Needs the walk (`canon-tiers`). First of all, `prover_bundle`, the
/// bundle the prover's build reads, must equal this build's in every byte but the stamp
/// ([`super::kc_bundle::same_after_the_stamp`]).
pub fn kc_release_gate(
    elf: &[u8],
    key: &VerifierKey,
    prover_bundle: &[u8],
    proofs: &[(String, Vec<u8>)],
) -> Result<Vec<String>, String> {
    let extra: Vec<String> = std::env::vars_os()
        .map(|(k, _)| k.to_string_lossy().into_owned())
        .filter(|k| !KC_GATE_ENV.contains(&k.as_str()))
        .collect();
    if !extra.is_empty() {
        return Err(format!(
            "KC RELEASE GATE: refused: the environment holds {} (run under `env -i` with only {})",
            extra.join(", "),
            KC_GATE_ENV.join(", ")
        ));
    }
    if key.designb_kc_bundle().is_none() {
        return Err("KC RELEASE GATE: refused: the verifier key pins no K / C bundle".into());
    }
    #[cfg(all(
        feature = "parallel",
        feature = "canon-tiers",
        not(feature = "blake2b-320")
    ))]
    {
        use super::kc_bundle::{
            GATE_HITS, GATE_WALKS, GateWalks, KC_SHADOW_ARM, gate_verdict, release_bundle,
        };
        use super::levels_file::BlockLevelsFile;
        use std::collections::BTreeMap;
        use std::sync::atomic::Ordering;
        let (path, own) = release_bundle()?.ok_or("KC RELEASE GATE: refused: no bundle named")?;
        let read = std::fs::read(path).map_err(|e| format!("KC RELEASE GATE: {path}: {e}"))?;
        if *blake3::hash(&read).as_bytes() != own.file_digest {
            return Err(format!(
                "KC RELEASE GATE: FAIL: {path} changed under the gate"
            ));
        }
        super::kc_bundle::same_after_the_stamp(prover_bundle, &read)
            .map_err(|e| format!("KC RELEASE GATE: FAIL: {e}"))?;
        let macros = super::designb_host::verify::check_every_release_macro()
            .map_err(|e| format!("KC RELEASE GATE: FAIL: {e}"))?;
        KC_SHADOW_ARM.store(true, Ordering::SeqCst);
        // Every walk against its full emission too: what cross-checks the stamped templates.
        super::designb_host::sched2::items::FULL_CHECK.store(true, Ordering::SeqCst);
        let take = || {
            GATE_HITS
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .replace((BTreeMap::new(), 0))
        };
        take();
        let walks = |f: &dyn Fn(&mut Option<GateWalks>)| {
            f(&mut GATE_WALKS
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner))
        };
        walks(&|w| *w = Some(GateWalks::default()));
        let mut visits = Vec::new();
        let mut uncovered = 0;
        for (name, bytes) in proofs {
            let range = BlockLevelsFile::is_range_published(bytes);
            let (level, file) = if range {
                BlockLevelsFile::from_range_published(bytes, None)?
            } else {
                BlockLevelsFile::from_published(bytes, None)?
            };
            key.verify_ethrex(elf, &file, level, range, None)
                .map_err(|e| format!("KC RELEASE GATE: FAIL: {name}: {e}"))?;
            let fits = std::cell::RefCell::new(Ok(()));
            walks(&|w| {
                *fits.borrow_mut() = w.as_ref().map_or(Ok(()), |w| w.every_macro_fits(name))
            });
            fits.into_inner()?;
            let (m, u) = take().unwrap_or_default();
            uncovered += u;
            visits.push((name.clone(), m));
        }
        let (_, b) = release_bundle()?.ok_or("KC RELEASE GATE: refused: no K / C bundle read")?;
        let records: Vec<[u8; 32]> = b.records.keys().copied().collect();
        let mut lines = gate_verdict(&records, &visits, uncovered)?;
        let templates = b.pieces.as_ref().map_or_else(Vec::new, |p| p.labels());
        let checked = std::cell::RefCell::new(Vec::new());
        walks(&|w| {
            let done = w.as_ref().map(|w| w.templates_checked(&templates));
            *checked.borrow_mut() = done.unwrap_or_default();
        });
        let at = lines.len() - 1;
        lines.splice(at..at, checked.into_inner());
        lines.insert(
            0,
            format!("KC RELEASE GATE: {macros} release macros checked, structure and premises"),
        );
        lines.insert(
            0,
            format!(
                "KC RELEASE GATE: the prover's bundle (digest {}) equals the verifier's (digest \
                 {}) after the stamp",
                blake3::hash(prover_bundle).to_hex(),
                super::kc_bundle::hex(&own.file_digest)
            ),
        );
        Ok(lines)
    }
    #[cfg(not(all(
        feature = "parallel",
        feature = "canon-tiers",
        not(feature = "blake2b-320")
    )))]
    {
        let _ = (elf, prover_bundle, proofs);
        Err(
            "the K / C release gate needs the design B walk (build with --features canon-tiers)"
                .into(),
        )
    }
}
