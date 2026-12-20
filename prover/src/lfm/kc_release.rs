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
        let (templates, hints) = b.pieces.as_ref().map_or((0, 0), |p| p.sizes());
        let line = format!(
            "KCBUNDLE proofs {} bus decisions {} fixed-row lists {} bytes {} blake3 {} source {}\n\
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
