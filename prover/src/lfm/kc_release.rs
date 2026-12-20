//! kcsound stage 3: design B's K / C bundle made at release (`lean_plan kcbundle`, `kcpin`).
//! The bundle is made by THIS build's classifier (the walk's shadow pass with the process maps as
//! its source) over the release's census proofs, and holds every digest some K / C key of those
//! proofs named ([`super::kc_bundle`]).

use super::verifier_key::VerifierKey;

/// The K / C bundle of `proofs` (published block proofs of `elf`), each verified under `key` (a
/// version-6 key pinning the release macros and the ROM; the caller sets the design B
/// environment as for a verify) with the collector on: the bundle's bytes and a summary line.
/// Any proof that does not verify fails the generation. Needs the walk (`canon-tiers`).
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
        use super::designb_host::verify::{release_key, release_macros};
        use super::kc_bundle::{ReleaseIds, collect_begin, collect_finish};
        use super::levels_file::BlockLevelsFile;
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
                .2,
        };
        let (pieces, pieces_line) = super::designb_host::sched2::prec::finish_record()?;
        super::kc_bundle::set_collected_pieces(pieces)?;
        let out = collect_finish(&ids)?;
        let t = std::time::Instant::now();
        let b = super::kc_bundle::KcBundle::parse(&out)?;
        let parse_ms = t.elapsed().as_secs_f64() * 1e3;
        let (templates, hints, cuts) = b.pieces.as_ref().map_or((0, 0, 0), |p| p.sizes());
        let line = format!(
            "KCBUNDLE proofs {} bus decisions {} fixed-row lists {} bytes {} blake3 {} source {}\n\
             {pieces_line}\nKCBUNDLE section (d): {} bytes, {templates} templates, {hints} hint \
             keys, {cuts} cuts; the bundle parsed in {parse_ms:.1} ms",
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

/// The frozen cuts of `bundle`'s piece library (section (d)) against each proof's fresh piece
/// cuts: every proof verified under `key` (the design B environment set as for a verify, the
/// bundle not pinned), each closed-block F / W / P group's cut taken on the verifier's walk with
/// the release's filter and compared with the frozen cut of its group key. `Err` names the
/// first differing groups.
pub fn kc_piece_cut_check(
    elf: &[u8],
    key: &VerifierKey,
    bundle: &[u8],
    proofs: &[Vec<u8>],
) -> Result<String, String> {
    #[cfg(all(
        feature = "parallel",
        feature = "canon-tiers",
        not(feature = "blake2b-320")
    ))]
    {
        use super::levels_file::BlockLevelsFile;
        let b = super::kc_bundle::KcBundle::parse(bundle)?;
        let release = b.pieces.ok_or("the K / C bundle holds no piece library")?;
        super::designb_host::sched2::prec::begin_check(release);
        for (i, bytes) in proofs.iter().enumerate() {
            let range = BlockLevelsFile::is_range_published(bytes);
            let (level, file) = if range {
                BlockLevelsFile::from_range_published(bytes, None)?
            } else {
                BlockLevelsFile::from_published(bytes, None)?
            };
            key.verify_ethrex(elf, &file, level, range, None)
                .map_err(|e| format!("proof {i}: {e}"))?;
        }
        super::designb_host::sched2::prec::finish_check()
    }
    #[cfg(not(all(
        feature = "parallel",
        feature = "canon-tiers",
        not(feature = "blake2b-320")
    )))]
    {
        let _ = (elf, key, bundle, proofs);
        Err("kccuts needs the design B walk (build with --features canon-tiers)".into())
    }
}
