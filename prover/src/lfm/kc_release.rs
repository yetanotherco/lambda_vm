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
        // Section (e): every release macro's closed items, each searched and checked above
        // (`check_every_release_macro`), in their shipped form.
        let (_, file) = release_macros()?.ok_or("kcbundle: no release macros")?;
        let lib = super::designb_host::sched2::kcclose::closed_lib()?
            .ok_or("kcbundle: no release macros")?;
        super::kc_bundle::set_collected_closed(lib.shipped_section(file.keys())?)?;
        let out = collect_finish(&ids)?;
        let t = std::time::Instant::now();
        let b = super::kc_bundle::KcBundle::parse(&out)?;
        let parse_ms = t.elapsed().as_secs_f64() * 1e3;
        let (templates, hints) = b.pieces.as_ref().map_or((0, 0), |p| p.sizes());
        let line = format!(
            "KCBUNDLE proofs {} release macros checked {macros} bus decisions {} fixed-row lists {} \
             closed items of {} macros ({} bytes) bytes {} blake3 {} source {}\n\
             {pieces_line}\nKCBUNDLE section (d): {} bytes, {templates} templates, {hints} hint \
             keys; the bundle parsed in {parse_ms:.1} ms",
            proofs.len(),
            b.buses.len(),
            b.rows.len(),
            b.closed.len(),
            b.closed.values().map(Vec::len).sum::<usize>(),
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
        let _ = (elf, proofs);
        key.check_build()?;
        Err("kcbundle needs the design B walk (build with --features designb-v3)".into())
    }
}

/// The ROM pin a verifier key holds for the design B level-1 ROM file `rom` (`DBROM003`): its index
/// digest, which covers every body through the body's own digest in the index (`lean_plan
/// rompin`). Given only for a file the verifier's reader takes whole: the index (ids strictly
/// increasing, bodies tiling the file), every body held to its index digest, and every body's rules
/// (lengths, cells, words, canonical constants, the body under its own template id).
pub fn designb_rom_pin(rom: &[u8]) -> Result<[u8; 32], String> {
    #[cfg(all(feature = "parallel", not(feature = "blake2b-320")))]
    {
        use super::designb_host::verify::{parse_rom, rom_index};
        let index = rom_index(rom)?;
        let bodies = parse_rom(rom)?;
        if bodies.len() != index.bodies.len() {
            return Err("the ROM's bodies are not its index's".into());
        }
        Ok(index.digest)
    }
    #[cfg(not(all(feature = "parallel", not(feature = "blake2b-320"))))]
    {
        let _ = rom;
        Err("the design B ROM needs the parallel BLAKE3 build".into())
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

/// What the release gate refuses before it reads a release file or a proof: no proof at all (no
/// record would be visited and no template stamped, so nothing would be checked), a key that is
/// not this verifier's or not `elf`'s ([`VerifierKey::check`]), and a key that pins no bundle.
fn refused_up_front(elf: &[u8], key: &VerifierKey, proofs: usize) -> Result<(), String> {
    if proofs == 0 {
        return Err(
            "KC RELEASE GATE: refused: no proof given (a gate over no proof checks no record and \
             no template)"
                .into(),
        );
    }
    key.check(elf)
        .map_err(|e| format!("KC RELEASE GATE: refused: {e}"))?;
    if key.designb_kc_bundle().is_none() {
        return Err("KC RELEASE GATE: refused: the verifier key pins no K / C bundle".into());
    }
    Ok(())
}

/// Review R-KCREPLAY-RO C1, the release gate, run by the cli built with its `release-tools` feature
/// (`cli kc-release-gate`), which links the very prover library the shipped cli links: each of `proofs` (name, published bytes) verified under `key` (a version-7
/// key pinning the bundle `LAMBDA_DESIGNB_KC_BUNDLE` names) with the K / C walk in its shadow arm
/// (capture, and the bundle's replay must equal it, else the proof is refused). Passes when every
/// proof verifies (0 differences), the ROM holds every template a walk needed and no group that has
/// a release macro misses it ([`super::kc_bundle::GateWalks`]), every walk's leaves are its full emission's, every piece
/// template that holds leaves stamped a call of some such walk (a template without leaves is
/// never stamped, its calls run the body: named, and it fails nothing), every record of the
/// bundle is visited by some proof, every release macro passes the checks a verify runs on the
/// ones it uses, some verify closed a record from the bundle's shipped items, and the environment
/// holds only [`KC_GATE_ENV`]. `Ok`: the macros checked, per
/// record its groups and the proofs that cover it, then the summary line. Needs the walk
/// (`canon-tiers`). Before any proof is read: at least one proof is given, `key` is this
/// verifier's and `elf`'s and pins the ROM, the release macros and the bundle this process
/// loaded, the bundle was made for the key's release, and `prover_bundle`, the bundle the
/// prover's build reads, equals this build's in every byte but the stamp
/// ([`super::kc_bundle::same_after_the_stamp`]). One gate a process: a second one finds closed
/// already the records the first one's proofs used, and fails if its own proofs use no other (none
/// is then counted as closed from the bundle).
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
    refused_up_front(elf, key, proofs.len())?;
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
        let refused = |e: String| format!("KC RELEASE GATE: refused: {e}");
        // The release files are the key's before one of them is used: the ROM and the macros
        // (`check_every_release_macro` below reads both), then the bundle, which must also be of
        // the key's release. A verify holds each proof to the same pins; here they are asked
        // once, up front, so a wrong key or file is named before any proof is read.
        super::designb_host::verify::check_rom_pin(Some(key)).map_err(refused)?;
        super::designb_host::verify::check_macros_pin(Some(key)).map_err(refused)?;
        let (path, own) = release_bundle()?.ok_or("KC RELEASE GATE: refused: no bundle named")?;
        let pin = key.designb_kc_bundle().expect("checked up front");
        super::designb_host::verify::kc_pin_holds(path, own, pin, key).map_err(refused)?;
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
        // Section (e): every record searched here (above, never from the bundle) and the
        // bundle's shipped items required to be those, to decode and to pass the check.
        let (_, file) = super::designb_host::verify::release_macros()?
            .ok_or("KC RELEASE GATE: refused: no release macros")?;
        let lib = super::designb_host::sched2::kcclose::closed_lib()?
            .ok_or("KC RELEASE GATE: refused: no release macros")?;
        let shipped = lib
            .check_shipped(file.keys(), own)
            .map_err(|e| format!("KC RELEASE GATE: FAIL: {e}"))?;
        KC_SHADOW_ARM.store(true, Ordering::SeqCst);
        // Every walk against its full emission too: what cross-checks the stamped templates.
        super::designb_host::FULL_CHECK.store(true, Ordering::SeqCst);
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
        let taken = lib.made().shipped;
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
                *fits.borrow_mut() = w.as_ref().map_or(Ok(()), |w| {
                    w.every_template_held(name)?;
                    w.every_macro_fits(name)
                })
            });
            fits.into_inner()?;
            let (m, u) = take().unwrap_or_default();
            uncovered += u;
            visits.push((name.clone(), m));
        }
        let (_, b) = release_bundle()?.ok_or("KC RELEASE GATE: refused: no K / C bundle read")?;
        let records: Vec<[u8; 32]> = b.records.keys().copied().collect();
        let mut lines = gate_verdict(&records, &visits, uncovered)?;
        // The verifies ran on closed items decoded from the bundle, as a release verify does.
        let taken = lib.made().shipped - taken;
        if taken == 0 {
            return Err(
                "KC RELEASE GATE: FAIL: no verify closed a record from the K / C bundle".into(),
            );
        }
        let templates = b.pieces.as_ref().map_or_else(Vec::new, |p| p.labels());
        // Every template that holds leaves stamped a call under the full emission, or the gate
        // fails: the walks' tally is the only thing that compares a template's leaves with its
        // body's.
        let checked = std::cell::RefCell::new(Ok(Vec::new()));
        walks(&|w| {
            *checked.borrow_mut() = match w.as_ref() {
                Some(w) => w.templates_checked(&templates),
                None => Err("KC RELEASE GATE: FAIL: the walks' tally is gone".into()),
            };
        });
        let checked = checked.into_inner()?;
        let at = lines.len() - 1;
        lines.splice(at..at, checked);
        lines.insert(
            0,
            format!(
                "KC RELEASE GATE: {macros} release macros checked, structure and premises; the \
                 bundle's closed items of {shipped} macros equal the search's and pass the check; \
                 {taken} records closed from the bundle in the verifies"
            ),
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
        key.check_build()?;
        Err(
            "the K / C release gate needs the design B walk (build with --features designb-v3)"
                .into(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Test release files only (`--ignored`; never a release): a format-3 K / C bundle
    /// (`KCROM_BUNDLE_IN`) made format 4 by appending section (e), every release macro's closed
    /// items searched and checked here (`check_every_release_macro`, under LAMBDA_DESIGNB_KEY and
    /// LAMBDA_DESIGNB_MACROS), written to `KCROM_BUNDLE_OUT` with the ids of that ROM and those
    /// macros. The stamp is the caller's to set; the release gate then checks section (e) against
    /// its own search.
    #[cfg(all(
        feature = "parallel",
        feature = "canon-tiers",
        not(feature = "blake2b-320")
    ))]
    #[test]
    #[ignore = "makes a test bundle from the release files the environment names"]
    fn kcrom_test_bundle_with_closed_items() {
        let get = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k}"));
        let mut b = std::fs::read(get("KCROM_BUNDLE_IN")).expect("the bundle reads");
        assert_eq!(&b[..8], super::super::kc_bundle::KC_BUNDLE_MAGIC);
        assert_eq!(b[8..12], 3u32.to_le_bytes(), "a format-3 bundle");
        b[8..12].copy_from_slice(&4u32.to_le_bytes());
        let n = super::super::designb_host::verify::check_every_release_macro().expect("checked");
        let (_, file) = super::super::designb_host::verify::release_macros()
            .expect("read")
            .expect("given");
        // The ROM and the macros the bundle is for: the ones read here, whose pins (`DBROM003`'s and
        // `DBMAC004`'s) are not those a format-3 bundle states.
        let rom = super::super::designb_host::verify::release_key()
            .expect("read")
            .expect("given")
            .file_digest;
        super::super::kc_bundle::set_release_files(&mut b, &rom, &file.digest);
        let sec = super::super::designb_host::sched2::kcclose::closed_lib()
            .expect("a library")
            .expect("given")
            .shipped_section(file.keys())
            .expect("closed");
        b.extend_from_slice(&(sec.len() as u32).to_le_bytes());
        for (d, v) in &sec {
            b.extend_from_slice(d);
            b.extend_from_slice(&(v.len() as u32).to_le_bytes());
            b.extend_from_slice(v);
        }
        std::fs::write(get("KCROM_BUNDLE_OUT"), &b).expect("the bundle writes");
        println!(
            "KCROM BUNDLE: {n} macros checked, section (e) {} entries {} bytes, bundle {} bytes",
            sec.len(),
            sec.values().map(Vec::len).sum::<usize>(),
            b.len()
        );
    }

    /// A build without design B makes no K / C bundle: a key that pins design B release files is
    /// refused by name, one that pins none for the walk the build lacks.
    #[cfg(not(feature = "canon-tiers"))]
    #[test]
    fn a_build_without_design_b_names_the_key_it_makes_no_bundle_under() {
        let elf = b"the guest";
        let key = VerifierKey::new(elf);
        let why = kc_bundle_of_proofs(elf, &key, &[]).unwrap_err();
        assert!(why.contains("needs the design B walk"), "{why}");
        let key = key.with_designb_macros([1; 32]);
        let why = kc_bundle_of_proofs(elf, &key, &[]).unwrap_err();
        assert_eq!(Err(why), key.check_build());
    }

    /// The release gate refuses, before it reads a file or a proof: no proof at all, a key of
    /// another ELF, and a key that pins no K / C bundle. With one proof, the ELF's key and a
    /// pinned bundle it goes on.
    #[test]
    fn the_gate_refuses_no_proof_another_elf_and_a_key_without_a_bundle() {
        let elf = b"the guest";
        let key = VerifierKey::new(elf).with_designb_kc_bundle([7; 32]);
        assert_eq!(refused_up_front(elf, &key, 1), Ok(()));
        let why = refused_up_front(elf, &key, 0).unwrap_err();
        assert!(why.contains("refused: no proof given"), "{why}");
        let why = refused_up_front(b"another guest", &key, 1).unwrap_err();
        assert!(
            why.contains("refused: verifier key ELF digest differs"),
            "{why}"
        );
        let why = refused_up_front(elf, &VerifierKey::new(elf), 1).unwrap_err();
        assert!(why.contains("pins no K / C bundle"), "{why}");
        // No proof is refused first, whatever the key: nothing else is read for it.
        let why = refused_up_front(b"another guest", &VerifierKey::new(elf), 0).unwrap_err();
        assert!(why.contains("no proof given"), "{why}");
    }
}
