//! The block statement and the last-level proof. Published version-9 files
//! use a flat statement encoding and extend the tight inner proof to EOF.

use super::last_level::{ProofCompression, compression_file};
use super::levels::{LevelsRun, verify_blake3_block_compression};
use super::wire::{Out, Reader, Wire};
use crate::block_whir::{
    BLOCK_MAX_GROUPS, BLOCK_MAX_TABLES, BLOCK_PAGE_RUN_LOG2, OwnedBlockStatement,
};
use executor::ethrex_output::{ChainConfigHash, EthrexOutput};
use executor::vm::memory::MAX_PUBLIC_OUTPUT_TOTAL_SIZE;

const FILE_MAGIC: &[u8; 8] = b"LVBLOCK3";

/// Maximum published proof size, including the statement.
pub const MAX_PUBLISHED_BYTES: usize = 8 << 20;

pub(crate) fn check_published_len(bytes: &[u8]) -> Result<(), String> {
    if bytes.len() > MAX_PUBLISHED_BYTES {
        return Err(format!(
            "the published proof exceeds {MAX_PUBLISHED_BYTES} bytes"
        ));
    }
    Ok(())
}

/// Reads a published proof from `source`, at most [`MAX_PUBLISHED_BYTES`]:
/// one byte past the limit is read to tell an oversized file, never the
/// rest. A caller holding only a path uses this rather than reading the
/// whole file and checking its length after.
pub fn read_published_bounded(source: impl std::io::Read) -> Result<Vec<u8>, String> {
    use std::io::Read as _;
    let mut bytes = Vec::new();
    source
        .take(MAX_PUBLISHED_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("failed to read the published proof: {e}"))?;
    check_published_len(&bytes)?;
    Ok(bytes)
}

fn put_statement(s: &OwnedBlockStatement, out: &mut Out) -> Result<(), String> {
    let put_bytes = |bytes: &[u8], out: &mut Out| {
        (bytes.len() as u64).put(out);
        out.extend_from_slice(bytes);
    };
    put_bytes(&s.table_num_vars, out);
    (s.runtime_page_ranges.len() as u64).put(out);
    for range in &s.runtime_page_ranges {
        if !range.base.is_multiple_of(4096) {
            return Err("a runtime page range is not page aligned".into());
        }
        (range.base / 4096).put(out);
        range.count.put(out);
    }
    crate::statement::table_count_values(&s.table_counts).put(out);
    put_bytes(&s.public_output, out);
    (s.num_private_input_pages as u64).put(out);
    s.groups.put(out);
    s.fused_memory.put(out);
    s.word_memory.put(out);
    s.call_tables.put(out);
    // Route 2 pair: the split record last, only when present; a reader knows it is there from the
    // file version ([`super::last_level::FIXED_PAIR_FILE_VERSION`]) or, for the statement alone,
    // from its five bytes left.
    if let Some(split) = &s.split {
        check_split(split)?;
        out.extend_from_slice(split);
    }
    Ok(())
}

/// A present split record is never all zero (one encoding of a one-machine statement).
fn check_split(split: &crate::block_whir::slot_plan::Split) -> Result<(), String> {
    if *split == [0; 5] {
        return Err("route 2 pair: a split record of all zeros".into());
    }
    Ok(())
}

/// The split record after a pair statement.
fn take_split(r: &mut Reader<'_>) -> Result<crate::block_whir::slot_plan::Split, String> {
    let split: crate::block_whir::slot_plan::Split = r
        .take(5)?
        .try_into()
        .map_err(|_| "a truncated split record".to_string())?;
    check_split(&split)?;
    Ok(split)
}

/// D-ROUTE2-DEPTH3-GUARD: the most statement bytes route 2's fixed route admits, a rule of the
/// fixed route (the depth guard charges the statement at this cap). A statement over it is not
/// fixed: it proves on today's chain. Costs completeness of route 2 only, never soundness.
pub(crate) const FIXED_STATEMENT_CAP: usize = 2_048;

/// [`FIXED_STATEMENT_CAP`]'s check: ONE function for the fixed route's admission (the verifier and
/// the key build, `route2_fixed::FixedRouteKey::fixed_route`) and the fixed file's writer.
pub(crate) fn fixed_statement_capped(s: &OwnedBlockStatement) -> Result<(), String> {
    let n = statement_bytes(s)?.len();
    if n > FIXED_STATEMENT_CAP {
        return Err(format!(
            "route 2: the statement is {n} B, over the fixed route's statement cap of \
             {FIXED_STATEMENT_CAP} B"
        ));
    }
    Ok(())
}

/// A statement's bytes alone (the published file's statement encoding): route 2's fixed-key entry
/// holds S0 this way (closing chain piece 6).
pub(crate) fn statement_bytes(s: &OwnedBlockStatement) -> Result<Vec<u8>, String> {
    let mut out = Out::new(false);
    put_statement(s, &mut out)?;
    Ok(out.into_bytes())
}

/// Measurement only (the lean plan's example): the statement of an ordinary published file of
/// any version, its proof not read (an earlier design B format's statement sets).
pub(crate) fn statement_of_any_version(bytes: &[u8]) -> Result<OwnedBlockStatement, String> {
    let mut reader = Reader::new(bytes);
    if reader.take(FILE_MAGIC.len())? != FILE_MAGIC {
        return Err("missing LVBLOCK3 header".into());
    }
    reader.take(2)?;
    take_statement(&mut reader)
}

/// [`statement_bytes`]' reader: refuses trailing bytes.
pub(crate) fn statement_from_bytes(bytes: &[u8]) -> Result<OwnedBlockStatement, String> {
    let mut r = Reader::new(bytes);
    let mut s = take_statement(&mut r)?;
    if r.left() == 5 {
        s.split = Some(take_split(&mut r)?);
    }
    if r.left() != 0 {
        return Err(format!("{} bytes after the statement", r.left()));
    }
    Ok(s)
}

fn take_statement(r: &mut Reader<'_>) -> Result<OwnedBlockStatement, String> {
    let n = r.length(BLOCK_MAX_TABLES.min(r.left()))?;
    let table_num_vars = r.take(n)?.to_vec();
    // Each nonempty runtime range uses at least one page, and every
    // published page table holds at most 2^BLOCK_PAGE_RUN_LOG2 pages.
    let max_ranges = table_num_vars.len() << BLOCK_PAGE_RUN_LOG2;
    let n = r.length(max_ranges.min(r.left() / 2))?;
    if n > r.left() / 2 {
        return Err("truncated runtime page ranges".into());
    }
    let runtime_page_ranges = (0..n)
        .map(|_| {
            let page = u64::get(r)?;
            let base = page
                .checked_mul(4096)
                .ok_or("a runtime page address is out of range")?;
            Ok(crate::RuntimePageRange {
                base,
                count: u64::get(r)?,
            })
        })
        .collect::<Result<_, String>>()?;
    let [
        cpu,
        lt,
        memw,
        memw_aligned,
        load,
        mul,
        dvrm,
        shift,
        branch,
        memw_register,
        eq,
        bytewise,
        store,
        cpu32,
        keccak,
        keccak_rnd,
        ecsm,
        ecdas,
        hint,
        copy,
        blake3,
        is_wh,
        ecrec,
    ] = <[u64; 23]>::get(r)?.map(|v| v as usize);
    let table_counts = crate::TableCounts {
        cpu,
        lt,
        memw,
        memw_aligned,
        load,
        mul,
        dvrm,
        shift,
        branch,
        memw_register,
        eq,
        bytewise,
        store,
        cpu32,
        keccak,
        keccak_rnd,
        ecsm,
        ecdas,
        hint,
        copy,
        blake3,
        is_wh,
        ecrec,
    };
    let n = r.length((MAX_PUBLIC_OUTPUT_TOTAL_SIZE as usize).min(r.left()))?;
    let public_output = r.take(n)?.to_vec();
    let num_private_input_pages = r.length(crate::tables::page::max_private_input_pages())?;
    let mut remaining_tables = table_num_vars.len();
    let group_count = r.length(BLOCK_MAX_GROUPS.min(remaining_tables).min(r.left()))?;
    let groups = (0..group_count)
        .map(|_| {
            let group = r.vec::<u32>(remaining_tables)?;
            if group.is_empty() {
                return Err("a published statement has an empty group".into());
            }
            remaining_tables -= group.len();
            Ok(group)
        })
        .collect::<Result<_, String>>()?;
    Ok(OwnedBlockStatement {
        table_num_vars,
        runtime_page_ranges,
        table_counts,
        public_output,
        num_private_input_pages,
        groups,
        fused_memory: Wire::get(r)?,
        word_memory: Wire::get(r)?,
        call_tables: r.vec(crate::call_tables::CallTable::ALL.len())?,
        split: None,
    })
}

/// The default block proof's file.
#[derive(Clone, Debug)]
pub struct BlockLevelsFile {
    /// The statement the prover claims; every field is checked by the
    /// verifier's frame and bound into the block's id.
    pub statement: OwnedBlockStatement,
    /// The last level's file: its header, then its proof's bytes.
    pub last_level: Vec<u8>,
}

impl BlockLevelsFile {
    /// The statement and version-9 last-level file for a compression profile.
    pub fn of_compression(run: &LevelsRun, compression: ProofCompression) -> Result<Self, String> {
        Ok(Self {
            statement: run.base_proof.statement().to_owned(),
            last_level: compression_file(run, compression)?,
        })
    }

    /// Publish a flat statement and the version-9 proof, with no padding.
    pub fn to_published_bytes(&self, compression: ProofCompression) -> Result<Vec<u8>, String> {
        Self::write_published(
            &self.statement,
            &self.last_level,
            compression,
            super::last_level::block_file_version(compression),
        )
    }

    pub(crate) fn write_published(
        statement: &OwnedBlockStatement,
        last_level: &[u8],
        compression: ProofCompression,
        version: u8,
    ) -> Result<Vec<u8>, String> {
        if statement.split.is_some() != super::last_level::is_fixed_pair_version(version) {
            return Err(format!(
                "a block file of version {version:#x} with{} a pair's split record",
                if statement.split.is_some() { "" } else { "out" }
            ));
        }
        let mut out = Out::new(false);
        out.extend_from_slice(FILE_MAGIC);
        out.extend_from_slice(&[version, compression.code()]);
        put_statement(statement, &mut out)?;
        out.extend_from_slice(last_level);
        let bytes = out.into_bytes();
        check_published_len(&bytes)?;
        Ok(bytes)
    }

    /// Read a published file using the compression profile named by its header.
    pub fn from_published(
        bytes: &[u8],
        expected: Option<ProofCompression>,
    ) -> Result<(ProofCompression, Self), String> {
        // The version of the profile the header names (design W's one-card file has its own).
        let version =
            super::last_level::block_file_version_of_code(bytes.get(FILE_MAGIC.len() + 1).copied());
        Self::read_published(bytes, expected, version)
    }

    /// Closing chain piece 4: publish route 2's fixed-chain file (outer version
    /// [`super::last_level::FIXED_FILE_VERSION`]; `last_level` from
    /// [`super::last_level::fixed_file`]).
    pub(crate) fn to_fixed_published_bytes(
        &self,
        compression: ProofCompression,
    ) -> Result<Vec<u8>, String> {
        fixed_statement_capped(&self.statement)?;
        Self::write_published(
            &self.statement,
            &self.last_level,
            compression,
            super::last_level::fixed_outer_version(
                self.committed_final(),
                self.statement.split.is_some(),
            ),
        )
    }

    /// Closing chain piece 4: read route 2's fixed-chain file. Refuses any other version (today's
    /// file among them); its last level is read by [`super::last_level::fixed_file_body`].
    pub(crate) fn from_fixed_published(
        bytes: &[u8],
        expected: Option<ProofCompression>,
    ) -> Result<(ProofCompression, Self), String> {
        use super::last_level::{
            FIXED_COMMITTED_FILE_VERSION, FIXED_COMMITTED_PAIR_FILE_VERSION, FIXED_FILE_VERSION,
            fixed_file_body, is_fixed_file_version,
        };
        let version = bytes
            .get(FILE_MAGIC.len())
            .copied()
            .unwrap_or(FIXED_FILE_VERSION);
        #[cfg(test)]
        let ignore_version = super::last_level::test_fixed::ignores_version();
        #[cfg(not(test))]
        let ignore_version = false;
        let version = if ignore_version || is_fixed_file_version(version) {
            version
        } else {
            FIXED_FILE_VERSION
        };
        let (compression, file) = Self::read_published(bytes, expected, version)?;
        fixed_file_body(&file.last_level, compression)?;
        let committed = matches!(
            version,
            FIXED_COMMITTED_FILE_VERSION | FIXED_COMMITTED_PAIR_FILE_VERSION
        );
        if !ignore_version && file.committed_final() != committed {
            return Err("the fixed proof's inner and outer versions disagree".into());
        }
        Ok((compression, file))
    }

    pub(crate) fn committed_final(&self) -> bool {
        self.last_level.get(4) == Some(&super::last_level::FIXED_COMMITTED_FILE_VERSION)
    }

    /// Read a version-0x85 published range archive.
    pub fn from_range_published(
        bytes: &[u8],
        expected: Option<ProofCompression>,
    ) -> Result<(ProofCompression, Self), String> {
        Self::read_published(
            bytes,
            expected,
            super::last_level::CLUSTER_COMPRESSION_FILE_VERSION,
        )
    }

    /// Whether the file begins with the flat published-proof header.
    pub fn is_published(bytes: &[u8]) -> bool {
        bytes.starts_with(FILE_MAGIC)
    }

    /// Whether the flat header identifies a current published range archive.
    pub fn is_range_published(bytes: &[u8]) -> bool {
        bytes.starts_with(FILE_MAGIC)
            && bytes.get(FILE_MAGIC.len())
                == Some(&super::last_level::CLUSTER_COMPRESSION_FILE_VERSION)
    }

    /// Verify the range map and each carried digest against the statement.
    ///
    /// Proof only: no chain configuration policy is applied. For the ethrex
    /// guest, [`Self::verify_range_compression_ethrex`] checks the chain
    /// configuration before the proof.
    pub(crate) fn verify_range_compression(
        &self,
        elf: &[u8],
        compression: ProofCompression,
    ) -> Result<(), String> {
        super::cluster_levels::verify_range_compression(
            elf,
            self.statement.view(),
            &self.last_level,
            compression,
        )
    }

    pub(crate) fn read_published(
        bytes: &[u8],
        expected: Option<ProofCompression>,
        version: u8,
    ) -> Result<(ProofCompression, Self), String> {
        check_published_len(bytes)?;
        let mut reader = Reader::new(bytes);
        if reader.take(FILE_MAGIC.len())? != FILE_MAGIC {
            return Err("missing LVBLOCK3 header".into());
        }
        let header = reader.take(2)?;
        if header[0] != version && !super::last_level::earlier_read_ok(header[0], version) {
            if let Some(refusal) = super::last_level::before_w_grind_refusal(header[0], header[1])
                .or_else(|| super::last_level::earlier_format_refusal(header[0]))
            {
                return Err(refusal);
            }
            return Err(format!(
                "block proof version {:#x}, expected {version:#x}",
                header[0]
            ));
        }
        // Only the fixed chain's files (one machine or a pair, by version) may name c5w3 (review
        // R-160-C5W3 F1); ordinary and range files never do.
        let compression = if super::last_level::is_fixed_file_version(version) {
            ProofCompression::from_fixed_compression_code(header[1])?
        } else {
            ProofCompression::from_compression_code(header[1])?
        };
        if let Some(expected) = expected
            && expected != compression
        {
            return Err(format!(
                "block proof compression level {compression}, expected {expected}"
            ));
        }
        let mut statement = take_statement(&mut reader)?;
        if super::last_level::is_fixed_pair_version(version) {
            statement.split = Some(take_split(&mut reader)?);
        }
        let last_level = reader.rest().to_vec();
        Ok((
            compression,
            Self {
                statement,
                last_level,
            },
        ))
    }

    /// Tight final body and point-sidecar lengths, for proof-size diagnostics.
    pub fn tight_body_sizes(&self) -> Result<(usize, usize), String> {
        use super::last_level::{LAST_FILE_HEADER, take_group_point_sets};
        let all = self
            .last_level
            .get(LAST_FILE_HEADER..)
            .ok_or("truncated last-level header")?;
        let (_, body) = take_group_point_sets(all, 1, super::levels::MAX_LEVELS - 1)?;
        Ok((body.len(), all.len() - body.len()))
    }

    /// Verify an ordinary version-9 proof under the compression profile, for
    /// any guest.
    ///
    /// Checks the proof only, never a chain configuration: a caller verifying
    /// a chain's block uses [`Self::verify_compression_ethrex`] or the
    /// `_with_chain_config` file verifiers.
    pub fn verify_compression(
        &self,
        elf: &[u8],
        compression: ProofCompression,
    ) -> Result<(), String> {
        verify_blake3_block_compression(elf, self.statement.view(), &self.last_level, compression)
    }

    pub(super) fn verify_prepared(
        &self,
        elf: &[u8],
        compression: ProofCompression,
        range: bool,
        key: super::verifier_key::KeyMode<'_>,
    ) -> Result<(), String> {
        let verify = if range {
            super::cluster_levels::verify_range_compression_using
        } else {
            super::levels::verify_blake3_block_compression_using
        };
        verify(
            elf,
            self.statement.view(),
            &self.last_level,
            compression,
            key,
        )
        .map_err(super::release_files::last_proof_refusal)
    }

    /// Verify the ethrex statement and the proof under the trusted guest ELF:
    /// the public output must be the ethrex guest's ([`EthrexOutput`]), and its
    /// chain configuration hash must pass [`EthrexOutput::check_chain_config`]
    /// (a known network's own hash, or `chain_config_hash` for any other chain
    /// ID) before the proof is checked ([`Self::verify_compression`]).
    pub fn verify_compression_ethrex(
        &self,
        elf: &[u8],
        compression: ProofCompression,
        chain_config_hash: Option<ChainConfigHash>,
    ) -> Result<EthrexOutput, String> {
        let output = EthrexOutput::decode(&self.statement.public_output)?;
        output.check_chain_config(chain_config_hash)?;
        self.verify_compression(elf, compression)?;
        Ok(output)
    }

    /// [`Self::verify_range_compression`] for the ethrex guest: its chain
    /// configuration is checked as [`Self::verify_compression_ethrex`] checks
    /// it, before the proof.
    pub fn verify_range_compression_ethrex(
        &self,
        elf: &[u8],
        compression: ProofCompression,
        chain_config_hash: Option<ChainConfigHash>,
    ) -> Result<EthrexOutput, String> {
        let output = EthrexOutput::decode(&self.statement.public_output)?;
        output.check_chain_config(chain_config_hash)?;
        self.verify_range_compression(elf, compression)?;
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::BlockLevelsFile;
    use crate::block_whir::OwnedBlockStatement;

    /// The header refuses, by name, a file of the format before the Pack-lane relocation rule
    /// (9, 0x85) and one of every other build (each tier rule, design B change U, each page order
    /// of layout v3), and takes its own version.
    #[test]
    fn the_header_names_the_pack_lane_and_tier_formats() {
        use crate::lfm::last_level::{
            CLUSTER_COMPRESSION_FILE_VERSION, CLUSTER_COMPRESSION_FILE_VERSION_PACK_SHARED,
            LAST_FILE_VERSION_COMPRESSION, LAST_FILE_VERSION_COMPRESSION_PACK_SHARED,
        };
        let outer = |version: u8| {
            let mut b = super::FILE_MAGIC.to_vec();
            b.extend_from_slice(&[version, 1]);
            b.extend_from_slice(&[0u8; 64]);
            b
        };
        assert_eq!(LAST_FILE_VERSION_COMPRESSION_PACK_SHARED, 9);
        let Err(e) = BlockLevelsFile::from_published(
            &outer(LAST_FILE_VERSION_COMPRESSION_PACK_SHARED),
            None,
        ) else {
            panic!("a version 9 file read");
        };
        assert!(e.contains("Pack-lane relocation rule"), "{e}");
        let Err(e) = BlockLevelsFile::from_range_published(
            &outer(CLUSTER_COMPRESSION_FILE_VERSION_PACK_SHARED),
            None,
        ) else {
            panic!("a 0x85 file read");
        };
        assert!(e.contains("Pack-lane relocation rule"), "{e}");
        // Every other build's file, refused by what that build does otherwise. The versions are
        // written out: a version that moves is read here and its refusal added, since a file no
        // rule names would be refused only as an unknown version, if at all.
        let tiers = "canonical tier rule";
        let change_u = "design B change U";
        let recut = "before its last level's tables were recut";
        let paths = "before each tree's canonical frontier";
        let pieces = "before the ladder's steps and the chain's rounds were piece calls";
        let grind = "before its last level's own query grind";
        let before_wm = "send counts are program text";
        let (own, others): (_, &[(u8, &str)]) =
            if cfg!(all(feature = "blake2b-320", feature = "canon-tiers")) {
                let other = "160-bit file of another design B build";
                let own = crate::lfm::last_level::LAST_FILE_VERSION_COMPRESSION;
                let all: &[(u8, &str)] = &[
                    (48, other),
                    (49, other),
                    (50, other),
                    (51, other),
                    (52, other),
                ];
                let mut v = vec![(14, tiers), (15, before_wm)];
                v.extend(all.iter().copied().filter(|(n, _)| *n != own));
                (own, v.leak())
            } else if cfg!(feature = "designb-v3") {
                let order = "paged in page order version 2";
                let glue = "before the K / C groups' closed items";
                (
                    44,
                    &[
                        (14, tiers),
                        (15, change_u),
                        (21, recut),
                        (22, glue),
                        (23, recut),
                        (27, paths),
                        (28, paths),
                        (32, order),
                        (33, pieces),
                        (40, order),
                        (41, pieces),
                    ],
                )
            } else if cfg!(feature = "tier-key") {
                let order = "paged in page order version 3";
                let glue = "before the K / C groups' closed items";
                (
                    32,
                    &[
                        (14, tiers),
                        (15, change_u),
                        (21, recut),
                        (22, glue),
                        (23, recut),
                        (27, paths),
                        (28, paths),
                        (33, pieces),
                        (41, pieces),
                        (44, order),
                        (45, order),
                    ],
                )
            } else if cfg!(feature = "canon-tiers") {
                (15, &[(14, tiers), (21, recut), (28, paths), (32, change_u)])
            } else {
                (14, &[(15, tiers)])
            };
        let (range_own, range_others): (_, &[(u8, &str)]) =
            if cfg!(all(feature = "blake2b-320", feature = "canon-tiers")) {
                let other = "160-bit file of another design B build";
                let own = crate::lfm::last_level::CLUSTER_COMPRESSION_FILE_VERSION;
                let mut v = vec![(0x88, tiers), (0x89, before_wm)];
                v.extend((0xb0..=0xb4).filter(|&n| n != own).map(|n| (n, other)));
                (own, v.leak())
            } else if cfg!(feature = "designb-v3") {
                let order = "paged in page order version 2";
                (
                    0xac,
                    &[
                        (0x88, tiers),
                        (0x89, change_u),
                        (0x95, recut),
                        (0x98, recut),
                        (0x99, recut),
                        (0x9a, recut),
                        (0x9b, paths),
                        (0x9d, paths),
                        (0x9e, paths),
                        (0x9f, paths),
                        (0xa0, order),
                        (0xa1, pieces),
                        (0xa2, grind),
                        (0xa3, grind),
                        (0xa5, pieces),
                        (0xa7, pieces),
                        (0xa8, order),
                        (0xa9, pieces),
                    ],
                )
            } else if cfg!(feature = "tier-key") {
                let order = "paged in page order version 3";
                (
                    0xa0,
                    &[
                        (0x88, tiers),
                        (0x89, change_u),
                        (0x95, recut),
                        (0x98, recut),
                        (0x99, recut),
                        (0x9a, recut),
                        (0x9b, paths),
                        (0x9d, paths),
                        (0x9e, paths),
                        (0x9f, paths),
                        (0xa1, pieces),
                        (0xa2, grind),
                        (0xa3, grind),
                        (0xa9, pieces),
                        (0xac, order),
                        (0xad, order),
                    ],
                )
            } else if cfg!(feature = "canon-tiers") {
                (
                    0x89,
                    &[
                        (0x88, tiers),
                        (0x95, recut),
                        (0x9e, paths),
                        (0xa0, change_u),
                    ],
                )
            } else {
                (0x88, &[(0x89, tiers)])
            };
        assert_eq!(LAST_FILE_VERSION_COMPRESSION, own);
        assert_eq!(CLUSTER_COMPRESSION_FILE_VERSION, range_own);
        for &(version, why) in others {
            let Err(e) = BlockLevelsFile::from_published(&outer(version), None) else {
                panic!("another build's version {version} file read");
            };
            assert!(e.contains(why), "version {version}: {e}");
        }
        for &(version, why) in range_others {
            let Err(e) = BlockLevelsFile::from_range_published(&outer(version), None) else {
                panic!("another build's {version:#x} range file read");
            };
            assert!(e.contains(why), "{version:#x}: {e}");
        }
    }

    /// Change L3: a file of level 1's page order version 1 (10 / 11, 0x86 / 0x87, the format
    /// before every group was one unit) is refused at the header by name, in either build.
    #[test]
    fn the_header_names_page_order_v1() {
        use crate::lfm::last_level::{
            CLUSTER_COMPRESSION_FILE_VERSION, CLUSTER_COMPRESSION_FILE_VERSION_ORDER_V1,
            LAST_FILE_VERSION_COMPRESSION, LAST_FILE_VERSION_COMPRESSION_ORDER_V1,
        };
        let outer = |version: u8| {
            let mut b = super::FILE_MAGIC.to_vec();
            b.extend_from_slice(&[version, 1]);
            b.extend_from_slice(&[0u8; 64]);
            b
        };
        assert_eq!(LAST_FILE_VERSION_COMPRESSION_ORDER_V1, [10, 11, 20]);
        assert_eq!(
            CLUSTER_COMPRESSION_FILE_VERSION_ORDER_V1,
            [0x86, 0x87, 0x94]
        );
        // This build's own file is of a later page order (its exact version, and the other
        // builds', are pinned by `the_header_names_the_pack_lane_and_tier_formats`).
        assert!(!LAST_FILE_VERSION_COMPRESSION_ORDER_V1.contains(&LAST_FILE_VERSION_COMPRESSION));
        assert!(
            !CLUSTER_COMPRESSION_FILE_VERSION_ORDER_V1.contains(&CLUSTER_COMPRESSION_FILE_VERSION)
        );
        for v in LAST_FILE_VERSION_COMPRESSION_ORDER_V1 {
            let Err(e) = BlockLevelsFile::from_published(&outer(v), None) else {
                panic!("a version {v} file read");
            };
            assert!(e.contains("page order version 1"), "{e}");
        }
        for v in CLUSTER_COMPRESSION_FILE_VERSION_ORDER_V1 {
            let Err(e) = BlockLevelsFile::from_range_published(&outer(v), None) else {
                panic!("a {v:#x} file read");
            };
            assert!(e.contains("page order version 1"), "{e}");
        }
    }

    /// ★ Review R-160-C5W3 F1: c5w3's code (6) is the fixed route's own. The ordinary reader and
    /// the range reader refuse a header naming it, by name, in the 160-bit build (and as an unknown
    /// code elsewhere), and so does an ordinary or range file's inner final header; the fixed
    /// reader alone takes it (in the 160-bit build).
    #[test]
    fn only_the_fixed_reader_takes_the_c5w3_code() {
        use crate::lfm::last_level::{
            CLUSTER_COMPRESSION_FILE_VERSION, FIXED_FILE_VERSION, LAST_FILE_MAGIC,
            LAST_FILE_VERSION_COMPRESSION, ProofCompression, SEC160_WIDE_C3,
            compression_file_parts,
        };
        let outer = |version: u8| {
            let mut b = super::FILE_MAGIC.to_vec();
            b.extend_from_slice(&[version, 6]);
            b.extend_from_slice(&[0u8; 64]);
            b
        };
        let named = |e: &str| {
            if SEC160_WIDE_C3 {
                e.contains("fixed route's own")
            } else {
                e.contains("unknown proof compression level 6")
            }
        };
        let Err(e) = BlockLevelsFile::from_published(&outer(LAST_FILE_VERSION_COMPRESSION), None)
        else {
            panic!("the ordinary reader takes code 6");
        };
        assert!(named(&e), "ordinary: {e}");
        let Err(e) =
            BlockLevelsFile::from_range_published(&outer(CLUSTER_COMPRESSION_FILE_VERSION), None)
        else {
            panic!("the range reader takes code 6");
        };
        assert!(named(&e), "range: {e}");
        let inner = |version: u8| {
            let mut b = LAST_FILE_MAGIC.to_vec();
            b.extend_from_slice(&[version, 6, 3]);
            b.extend_from_slice(&[0u8; 16]);
            b
        };
        for version in [
            LAST_FILE_VERSION_COMPRESSION,
            CLUSTER_COMPRESSION_FILE_VERSION,
        ] {
            let e = compression_file_parts(&inner(version), ProofCompression::Five, version)
                .expect_err("an ordinary or range inner final");
            assert!(named(&e), "inner {version}: {e}");
        }
        // The fixed reader's outer header reads code 6 in the 160-bit build (it fails later, on
        // this synthetic statement, never on the code).
        let fixed =
            BlockLevelsFile::read_published(&outer(FIXED_FILE_VERSION), None, FIXED_FILE_VERSION);
        match fixed {
            Ok((c, _)) => assert_eq!(Some(c), ProofCompression::WIDE),
            Err(e) => assert!(
                !e.contains("compression level 6") || !SEC160_WIDE_C3,
                "fixed: {e}"
            ),
        }
    }

    /// The pair's fixed file (outer version 8) is a fixed file: in the 160-bit build it carries
    /// c5w3's code and the fixed reader takes it (a two-host fixed chain closing on c5w3 was
    /// refused at the coordinator's read-back before the reader checked both fixed versions). The
    /// same bytes relabelled as an ordinary or range file are still refused by name.
    #[test]
    fn the_pair_fixed_file_carries_the_c5w3_code() {
        use crate::lfm::last_level::{
            CLUSTER_COMPRESSION_FILE_VERSION, FIXED_PAIR_FILE_VERSION,
            LAST_FILE_VERSION_COMPRESSION, ProofCompression, fixed_file, fixed_file_body,
        };
        let Some(wide) = ProofCompression::WIDE else {
            // No c5w3 outside the 160-bit build: the pair's fixed file refuses code 6 there.
            let mut b = super::FILE_MAGIC.to_vec();
            b.extend_from_slice(&[FIXED_PAIR_FILE_VERSION, 6]);
            b.extend_from_slice(&[0u8; 64]);
            let e = BlockLevelsFile::from_fixed_published(&b, None).unwrap_err();
            assert!(e.contains("unknown proof compression level 6"), "{e}");
            return;
        };
        let body: Vec<u8> = (0..200u32).map(|i| (i * 11 + 2) as u8).collect();
        let mut pair = BlockLevelsFile {
            statement: statement(),
            last_level: fixed_file(wide, &body).expect("inner"),
        };
        pair.statement.split = Some([1, 2, 0, 0, 1]);
        let bytes = pair.to_fixed_published_bytes(wide).expect("write");
        assert_eq!(bytes[super::FILE_MAGIC.len()], FIXED_PAIR_FILE_VERSION);
        assert_eq!(bytes[super::FILE_MAGIC.len() + 1], wide.code());
        let (c, read) = BlockLevelsFile::from_fixed_published(&bytes, Some(wide))
            .expect("the fixed reader takes the pair's c5w3 file");
        assert_eq!(c, wide);
        assert_eq!(read.statement.split, Some([1, 2, 0, 0, 1]));
        assert_eq!(fixed_file_body(&read.last_level, wide).unwrap(), &body[..]);
        assert_eq!(read.to_fixed_published_bytes(wide).unwrap(), bytes);
        // The same bytes under an ordinary or range version: refused, by the c5w3 name.
        for (version, reader) in [
            (
                LAST_FILE_VERSION_COMPRESSION,
                BlockLevelsFile::from_published
                    as fn(&[u8], Option<ProofCompression>) -> Result<_, String>,
            ),
            (
                CLUSTER_COMPRESSION_FILE_VERSION,
                BlockLevelsFile::from_range_published,
            ),
        ] {
            let mut relabelled = bytes.clone();
            relabelled[super::FILE_MAGIC.len()] = version;
            let e = reader(&relabelled, None).unwrap_err();
            assert!(e.contains("fixed route's own"), "version {version}: {e}");
        }
    }

    /// KEY_VERSION 4, design review L1: a base proof made under the version-3 class rule (a short
    /// walk group labelled F) of a statement with a short walk group is refused by today's default
    /// verifier (its commit labels, which open each group's OOD transcript, follow `class_of`);
    /// one with no short walk group still verifies. `CENSUS_ELF`; `L1_OLD_SHORT_WALK` (e.g.
    /// 25481021's base proof at 08cb2ebfb) and `L1_OLD_CONTROL` (25475471's at the same head).
    #[test]
    #[ignore = "needs CENSUS_ELF, L1_OLD_SHORT_WALK and L1_OLD_CONTROL (base proofs of the old rule)"]
    fn an_old_rule_base_proof_of_a_short_walk_block_is_refused() {
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let check = |var: &str| {
            let bytes = std::fs::read(std::env::var(var).expect(var)).expect("proof");
            let (level, file) = BlockLevelsFile::from_published(&bytes, None).expect("decode");
            file.verify_compression_ethrex(&elf, level, None)
        };
        let control = check("L1_OLD_CONTROL");
        assert!(
            control.is_ok(),
            "no short walk group: accepted ({:?})",
            control.err()
        );
        let short = check("L1_OLD_SHORT_WALK");
        println!(
            "R2L1 old-rule short-walk base proof: {:?}",
            short.as_ref().err()
        );
        assert!(
            short.is_err(),
            "a short-walk block's old-rule base proof must be refused"
        );
    }

    fn statement() -> OwnedBlockStatement {
        OwnedBlockStatement {
            table_num_vars: vec![21, 16, 6],
            runtime_page_ranges: vec![crate::RuntimePageRange {
                base: 0x7000_0000,
                count: 3,
            }],
            table_counts: crate::TableCounts {
                cpu: 3,
                lt: 1,
                memw: 0,
                memw_aligned: 0,
                load: 0,
                mul: 1,
                dvrm: 1,
                shift: 1,
                branch: 1,
                memw_register: 1,
                eq: 1,
                bytewise: 1,
                store: 0,
                cpu32: 1,
                keccak: 0,
                keccak_rnd: 0,
                ecsm: 0,
                ecdas: 0,
                hint: 0,
                copy: 1,
                blake3: 0,
                is_wh: 0,
                ecrec: 0,
            },
            public_output: vec![1, 2, 3, 4, 5],
            num_private_input_pages: 2,
            groups: vec![vec![0, 2], vec![1]],
            fused_memory: [0, 0],
            word_memory: [1, 1, 1, 1, 1, 1, 2],
            call_tables: vec![[1, 1], [4, 1]],
            split: None,
        }
    }

    /// Format cutovers: the files of the formats before route 2 (main's version 5 and range 0x83)
    /// and before design B's level-1 emitters (version 7 and range 0x84) and page order (range
    /// 0x85), kept as they shipped,
    /// are refused at the header, by both readers, as a proof of an earlier format version,
    /// before their statement is read.
    #[test]
    fn a_file_of_the_earlier_format_is_refused_at_the_header() {
        let earlier =
            "a proof of an earlier format version; verify it with the release that made it";
        let files = [
            (
                &include_bytes!("testdata/basic-program-levels-v5.wproof")[..],
                earlier,
            ),
            (
                &include_bytes!("testdata/range-levels-v83.wproof")[..],
                earlier,
            ),
            (
                &include_bytes!("testdata/basic-program-levels-v7.wproof")[..],
                earlier,
            ),
            (
                &include_bytes!("testdata/range-levels-v84.wproof")[..],
                earlier,
            ),
            (
                &include_bytes!("testdata/range-levels-v85.wproof")[..],
                "level 1 paged before the Pack-lane relocation rule",
            ),
        ];
        for (bytes, why) in files {
            for error in [
                BlockLevelsFile::from_published(bytes, None).unwrap_err(),
                BlockLevelsFile::from_range_published(bytes, None).unwrap_err(),
            ] {
                assert!(error.contains(why), "{error}");
            }
        }
    }

    /// Review feedback (one fixed-route decision): the decision before level 1 takes the fixed
    /// route only for a governed statement with no unkeyed call kind, a 192-byte output and a
    /// statement within the cap (exactly the cap admitted, one byte
    /// more refused). Every refusal sends the whole proof to today's leaf, chain and file.
    #[test]
    fn the_fixed_route_decision_takes_only_an_eligible_statement() {
        use super::super::levels::{FIXED_OUTPUT_BYTES, fixed_statement_decision};
        use super::{FIXED_STATEMENT_CAP, statement_bytes};
        let mut s = statement();
        s.public_output = vec![7; FIXED_OUTPUT_BYTES];
        let pad = FIXED_STATEMENT_CAP - statement_bytes(&s).expect("bytes").len();
        // One byte a table height (the count's varint stays two bytes past 127 entries).
        s.table_num_vars.extend(std::iter::repeat_n(1, pad - 1));
        assert_eq!(
            statement_bytes(&s).expect("bytes").len(),
            FIXED_STATEMENT_CAP
        );
        // Design B change U has no fixed route: the same statement is refused by name.
        if cfg!(feature = "tier-key") {
            let e = fixed_statement_decision(true, s.view()).expect_err("no fixed route under U");
            assert!(e.contains("is not in a design B change U build"), "{e}");
            return;
        }
        fixed_statement_decision(true, s.view()).expect("governed, keyed, 192 bytes, at the cap");
        let refused = |s: &OwnedBlockStatement, governed: bool, why: &str| {
            let e = fixed_statement_decision(governed, s.view()).expect_err(why);
            assert!(e.contains(why), "{why}: {e}");
        };
        refused(&s, false, "does not govern");
        let mut over = s.clone();
        over.table_num_vars.push(1);
        refused(&over, true, "statement cap");
        for kind in [9, 10] {
            let mut unkeyed = s.clone();
            unkeyed.call_tables.push([kind, 1]);
            unkeyed
                .table_num_vars
                .truncate(unkeyed.table_num_vars.len() - 2);
            refused(&unkeyed, true, &format!("call kind {kind}"));
        }
        for len in [0, FIXED_OUTPUT_BYTES - 1, FIXED_OUTPUT_BYTES + 1] {
            let mut output = s.clone();
            output.public_output = vec![7; len];
            output.table_num_vars.truncate(10);
            refused(&output, true, "the fixed route's is 192");
        }
    }

    #[test]
    fn route2_admits_a_two_kib_statement_with_the_fixed_output() {
        use super::super::levels::{FIXED_OUTPUT_BYTES, fixed_statement_decision};

        let mut s = statement();
        s.public_output = vec![7; FIXED_OUTPUT_BYTES];
        let len = super::statement_bytes(&s).expect("statement bytes").len();
        // Adding heights increases their count prefix from one byte to two.
        s.table_num_vars
            .extend(std::iter::repeat_n(1, 2_048 - len - 1));
        assert_eq!(
            super::statement_bytes(&s).expect("statement bytes").len(),
            2_048
        );
        let decision = fixed_statement_decision(true, s.view());
        // Design B change U has no fixed route: the same statement is refused by name.
        if cfg!(feature = "tier-key") {
            let e = decision.expect_err("no fixed route under U");
            assert!(e.contains("is not in a design B change U build"), "{e}");
        } else {
            decision.expect("the fixed route admits a 2 KiB statement");
        }
    }

    /// D-ROUTE2-DEPTH3-GUARD test (i): a statement of exactly the fixed route's cap is admitted;
    /// one byte more is refused by name, by the cap check and by the fixed file's writer.
    #[test]
    fn the_fixed_statement_cap_admits_the_cap_and_refuses_one_byte_more() {
        use super::{FIXED_STATEMENT_CAP, fixed_statement_capped, statement_bytes};
        let c = super::ProofCompression::Two;
        let mut s = statement();
        // An output of 128..16384 bytes keeps its length varint at 2 bytes.
        s.public_output = vec![7; 200];
        let base = statement_bytes(&s).expect("bytes").len();
        s.public_output = vec![7; 200 + FIXED_STATEMENT_CAP - base];
        assert_eq!(
            statement_bytes(&s).expect("bytes").len(),
            FIXED_STATEMENT_CAP
        );
        fixed_statement_capped(&s).expect("a statement at the cap is admitted");
        let file = |statement| BlockLevelsFile {
            statement,
            last_level: super::super::last_level::fixed_file(c, &[1, 2, 3]).expect("inner"),
        };
        file(s.clone())
            .to_fixed_published_bytes(c)
            .expect("a statement at the cap is written");
        s.public_output.push(7);
        assert_eq!(
            statement_bytes(&s).expect("bytes").len(),
            FIXED_STATEMENT_CAP + 1
        );
        let e = fixed_statement_capped(&s).expect_err("one byte over the cap");
        assert!(e.contains("statement cap"), "{e}");
        let e = file(s)
            .to_fixed_published_bytes(c)
            .expect_err("the writer refuses it too");
        assert!(e.contains("statement cap"), "{e}");
    }

    /// Closing chain piece 4: the fixed chain's file round trips (outer and inner version 6, zero
    /// point sets, the body); it is refused truncated, under another version, with a point set;
    /// today's reader (outer and inner) refuses the fixed file and the fixed reader refuses today's
    /// file, and the PoC's file (today's version, zero point sets). The mutant: a fixed reader that
    /// ignores the version accepts the PoC's file, so the version check is load-bearing.
    /// Route 2 pair: a statement with a split record round-trips in the pair's fixed file (version
    /// 8) and alone; the one-machine file keeps version 6 and its bytes; an all-zero record, a
    /// split in today's file and a version-6 header over a pair's statement are refused.
    #[test]
    fn a_pair_statement_round_trips_under_its_own_version() {
        use super::super::last_level::{FIXED_FILE_VERSION, FIXED_PAIR_FILE_VERSION, fixed_file};
        use super::{FILE_MAGIC, ProofCompression};
        let c = ProofCompression::Two;
        let body: Vec<u8> = (0..200u32).map(|i| (i * 5 + 1) as u8).collect();
        let one = BlockLevelsFile {
            statement: statement(),
            last_level: fixed_file(c, &body).expect("inner"),
        };
        let one_bytes = one.to_fixed_published_bytes(c).expect("write");
        assert_eq!(one_bytes[FILE_MAGIC.len()], FIXED_FILE_VERSION);
        let mut pair = one.clone();
        pair.statement.split = Some([1, 2, 0, 0, 1]);
        let bytes = pair.to_fixed_published_bytes(c).expect("write");
        assert_eq!(bytes[FILE_MAGIC.len()], FIXED_PAIR_FILE_VERSION);
        assert_eq!(bytes.len(), one_bytes.len() + 5);
        let (_, read) = BlockLevelsFile::from_fixed_published(&bytes, Some(c)).expect("read");
        assert_eq!(read.statement.split, Some([1, 2, 0, 0, 1]));
        assert_eq!(read.to_fixed_published_bytes(c).unwrap(), bytes);
        let alone = super::statement_bytes(&pair.statement).unwrap();
        assert_eq!(
            super::statement_from_bytes(&alone).unwrap().split,
            Some([1, 2, 0, 0, 1])
        );
        assert_eq!(
            super::statement_bytes(&one.statement).unwrap().len() + 5,
            alone.len()
        );
        // A version-6 header over the pair's statement: the split is read as the inner file.
        let mut relabelled = bytes.clone();
        relabelled[FILE_MAGIC.len()] = FIXED_FILE_VERSION;
        assert!(BlockLevelsFile::from_fixed_published(&relabelled, Some(c)).is_err());
        // An all-zero record is refused at write and at read.
        let mut zero = pair.clone();
        zero.statement.split = Some([0; 5]);
        assert!(zero.to_fixed_published_bytes(c).is_err());
        let mut zeroed = bytes.clone();
        let at = FILE_MAGIC.len() + 2 + super::statement_bytes(&one.statement).unwrap().len();
        zeroed[at..at + 5].fill(0);
        assert!(
            BlockLevelsFile::from_fixed_published(&zeroed, Some(c))
                .unwrap_err()
                .contains("all zeros")
        );
        // Today's file never carries a split.
        assert!(
            BlockLevelsFile::write_published(
                &pair.statement,
                &pair.last_level,
                c,
                super::super::last_level::LAST_FILE_VERSION_COMPRESSION
            )
            .is_err()
        );
    }

    #[test]
    fn the_fixed_file_round_trips_and_the_two_readers_refuse_each_others_files() {
        use super::super::last_level::{
            BLOCK_WIRE_CODE, FIXED_FILE_VERSION, LAST_FILE_MAGIC, LAST_FILE_VERSION_COMPRESSION,
            TIGHT_WIRE_CODE, compression_file_parts, fixed_file, fixed_file_body,
            put_group_point_sets, test_fixed,
        };
        use super::{FILE_MAGIC, ProofCompression};
        let c = ProofCompression::Two;
        let body: Vec<u8> = (0..200u32).map(|i| (i * 7 + 3) as u8).collect();
        let fixed = BlockLevelsFile {
            statement: statement(),
            last_level: fixed_file(c, &body).expect("the fixed inner file"),
        };
        let bytes = fixed.to_fixed_published_bytes(c).expect("write");
        assert_eq!(bytes[FILE_MAGIC.len()], FIXED_FILE_VERSION);
        let (level, read) = BlockLevelsFile::from_fixed_published(&bytes, Some(c)).expect("read");
        assert_eq!(level, c);
        assert_eq!(
            fixed_file_body(&read.last_level, c).expect("body"),
            &body[..]
        );
        assert_eq!(
            read.to_fixed_published_bytes(c).unwrap(),
            bytes,
            "byte-identical"
        );
        // Truncated: the body gone, or the header cut.
        let header = read.last_level.len() - body.len();
        assert!(
            fixed_file_body(&read.last_level[..header], c).is_err(),
            "no body"
        );
        assert!(
            fixed_file_body(&read.last_level[..5], c).is_err(),
            "cut header"
        );
        assert!(
            BlockLevelsFile::from_fixed_published(&bytes[..FILE_MAGIC.len() + 1], None).is_err()
        );
        // Another inner version, another compression.
        let mut other = read.last_level.clone();
        other[4] = LAST_FILE_VERSION_COMPRESSION;
        assert!(
            fixed_file_body(&other, c)
                .unwrap_err()
                .contains("LVLF version")
        );
        assert!(fixed_file_body(&read.last_level, ProofCompression::One).is_err());
        // A nonzero point-set count.
        let mut with_points = LAST_FILE_MAGIC.to_vec();
        with_points.extend_from_slice(&[FIXED_FILE_VERSION, c.code(), TIGHT_WIRE_CODE]);
        put_group_point_sets(&mut with_points, &[vec![vec![]]]).expect("one set");
        with_points.extend_from_slice(&body);
        let e = fixed_file_body(&with_points, c).unwrap_err();
        assert!(e.contains("group-point sets"), "{e}");
        // Today's reader refuses the fixed file, outer and inner.
        let e = BlockLevelsFile::from_published(&bytes, None).unwrap_err();
        assert!(
            e.contains(&format!(
                "version 0x6, expected {LAST_FILE_VERSION_COMPRESSION:#x}"
            )),
            "{e}"
        );
        assert!(
            compression_file_parts(&read.last_level, c, LAST_FILE_VERSION_COMPRESSION).is_err()
        );
        // The fixed reader refuses today's file and the PoC's (today's version, no points).
        let today = BlockLevelsFile {
            statement: statement(),
            last_level: vec![9; 13],
        }
        .to_published_bytes(c)
        .unwrap();
        assert!(BlockLevelsFile::from_fixed_published(&today, None).is_err());
        let mut poc_inner = LAST_FILE_MAGIC.to_vec();
        poc_inner.extend_from_slice(&[LAST_FILE_VERSION_COMPRESSION, c.code(), BLOCK_WIRE_CODE]);
        put_group_point_sets(&mut poc_inner, &[]).unwrap();
        poc_inner.extend_from_slice(&body);
        let poc = BlockLevelsFile {
            statement: statement(),
            last_level: poc_inner,
        }
        .to_published_bytes(c)
        .unwrap();
        let e = BlockLevelsFile::from_fixed_published(&poc, None).unwrap_err();
        assert!(
            e.contains(&format!(
                "version {LAST_FILE_VERSION_COMPRESSION:#x}, expected 0x6"
            )),
            "{e}"
        );
        // The mutant: ignore the version and the PoC's file is read as a fixed one.
        test_fixed::set_ignore_version(true);
        let accepted = BlockLevelsFile::from_fixed_published(&poc, None);
        test_fixed::set_ignore_version(false);
        accepted.expect("a reader that ignores the version takes today's file");
    }

    #[test]
    fn tight_statement_rejects_legacy_unknown_profiles_and_overlong_lengths() {
        use super::{FILE_MAGIC, ProofCompression};
        let file = BlockLevelsFile {
            statement: statement(),
            last_level: vec![9; 13],
        };
        let mut bytes = file
            .to_published_bytes(ProofCompression::Two)
            .expect("write flat file");
        let (level, read) = BlockLevelsFile::from_published(&bytes, None).expect("read flat file");
        assert_eq!(level, ProofCompression::Two);
        assert_eq!(read.statement.call_tables, vec![[1, 1], [4, 1]]);
        assert_eq!(read.last_level, file.last_level);
        assert_eq!(read.to_published_bytes(level).unwrap(), bytes);
        assert!(
            BlockLevelsFile::from_published(&bytes, Some(ProofCompression::One))
                .unwrap_err()
                .contains("compression level 2, expected 1")
        );
        bytes[FILE_MAGIC.len() + 1] = 9;
        assert!(
            BlockLevelsFile::from_published(&bytes, None)
                .unwrap_err()
                .contains("unknown proof compression level 9")
        );
        bytes[FILE_MAGIC.len() + 1] = 2;
        bytes[FILE_MAGIC.len() + 2] |= 0x80;
        bytes.insert(FILE_MAGIC.len() + 3, 0);
        assert!(
            BlockLevelsFile::from_published(&bytes, None)
                .unwrap_err()
                .contains("overlong varint")
        );
    }

    #[test]
    fn published_statements_refuse_many_empty_groups() {
        use super::{MAX_PUBLISHED_BYTES, ProofCompression};
        use crate::block_whir::BLOCK_MAX_GROUPS;

        let mut file = BlockLevelsFile {
            statement: statement(),
            last_level: Vec::new(),
        };
        let level = ProofCompression::One;
        file.statement.groups = vec![Vec::new(); BLOCK_MAX_GROUPS + 1];
        let bytes = file.to_published_bytes(level).unwrap();
        let err = BlockLevelsFile::from_published(&bytes, None).unwrap_err();
        assert!(
            err.contains(&format!(
                "a length of {}, past the limit",
                BLOCK_MAX_GROUPS + 1
            )),
            "{err}"
        );

        file.statement.groups = vec![Vec::new()];
        let mut bytes = file.to_published_bytes(level).unwrap();
        let err = BlockLevelsFile::from_published(&bytes, None).unwrap_err();
        assert!(err.contains("empty group"), "{err}");

        bytes.resize(MAX_PUBLISHED_BYTES + 1, 0);
        let err = BlockLevelsFile::from_published(&bytes, None).unwrap_err();
        assert!(err.contains("exceeds 8388608 bytes"), "{err}");
        let err = BlockLevelsFile::from_range_published(&bytes, None).unwrap_err();
        assert!(err.contains("exceeds 8388608 bytes"), "{err}");
    }

    /// The bounded read stops one byte past the published limit: an endless
    /// source is refused (reading it whole would never return), a file over
    /// the limit is refused, and one at the limit is returned whole.
    #[test]
    fn the_bounded_read_refuses_an_oversized_proof_before_reading_it_whole() {
        use super::{MAX_PUBLISHED_BYTES, read_published_bounded};
        use std::io::Read as _;

        let err = read_published_bounded(std::io::repeat(0x5a)).unwrap_err();
        assert!(err.contains("exceeds 8388608 bytes"), "{err}");

        // What the read takes from an oversized source: the limit plus one.
        struct Counted<R>(R, usize);
        impl<R: std::io::Read> std::io::Read for &mut Counted<R> {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                let n = self.0.read(buf)?;
                self.1 += n;
                Ok(n)
            }
        }
        let mut source = Counted(std::io::repeat(0).take(4 * MAX_PUBLISHED_BYTES as u64), 0);
        let err = read_published_bounded(&mut source).unwrap_err();
        assert!(err.contains("exceeds 8388608 bytes"), "{err}");
        assert_eq!(source.1, MAX_PUBLISHED_BYTES + 1);

        let path = std::env::temp_dir().join(format!(
            "lvm-bounded-read-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::write(&path, vec![0u8; MAX_PUBLISHED_BYTES + 2]).unwrap();
        let err = read_published_bounded(std::fs::File::open(&path).unwrap()).unwrap_err();
        assert!(err.contains("exceeds 8388608 bytes"), "{err}");
        std::fs::write(&path, vec![7u8; MAX_PUBLISHED_BYTES]).unwrap();
        let bytes = read_published_bounded(std::fs::File::open(&path).unwrap()).unwrap();
        assert_eq!(bytes.len(), MAX_PUBLISHED_BYTES);
        std::fs::remove_file(&path).unwrap();
    }

    /// The file's public verifiers: `verify_compression` for any guest (the
    /// proof only) and the two ethrex forms that check the chain
    /// configuration first. The other verifier stays crate-private.
    #[test]
    fn the_public_verifiers_are_pinned() {
        let src = include_str!("levels_file.rs");
        let named = |prefix: &str| -> Vec<&str> {
            src.lines()
                .filter_map(|line| line.strip_prefix(prefix))
                .map(|rest| rest.split(['(', '<']).next().unwrap())
                .filter(|name| name.starts_with("verify"))
                .collect()
        };
        assert_eq!(
            named("    pub fn "),
            [
                "verify_compression",
                "verify_compression_ethrex",
                "verify_range_compression_ethrex",
            ]
        );
        assert_eq!(named("    pub(crate) fn "), ["verify_range_compression"]);
    }

    /// ★ The ethrex entries check the chain configuration before the proof:
    /// a mainnet output under any other configuration hash is refused naming
    /// the network, with or without a supplied hash; an unknown chain ID is
    /// refused without the trusted hash and, with it, reaches the proof check
    /// (here a junk last level, refused for itself); ethrex's 160-byte output
    /// without the hash is refused. `verify`'s entries: version 9 and the 0x85
    /// range file.
    #[test]
    fn the_ethrex_entries_check_the_chain_configuration_before_the_proof() {
        use crate::lfm::last_level::ProofCompression;
        use executor::ethrex_output::{ChainConfigHash, KNOWN_CHAINS};

        let output = |chain_id: u64, hash: ChainConfigHash| {
            let mut bytes = vec![0x11; 96];
            bytes.extend_from_slice(&[0; 24]);
            bytes.extend_from_slice(&chain_id.to_be_bytes());
            bytes.extend_from_slice(&[0; 32]);
            bytes.extend_from_slice(&hash.0);
            bytes
        };
        let file = |public_output: Vec<u8>| BlockLevelsFile {
            statement: OwnedBlockStatement {
                public_output,
                ..statement()
            },
            last_level: vec![9; 13],
        };
        let all = |file: &BlockLevelsFile, flag: Option<ChainConfigHash>| {
            let level = ProofCompression::One;
            let one = file.verify_compression_ethrex(&[], level, flag).map(|_| ());
            let range = file
                .verify_range_compression_ethrex(&[], level, flag)
                .map(|_| ());
            [one, range]
        };
        let (_, _, mainnet) = KNOWN_CHAINS[0];
        let mut doctored = mainnet;
        doctored.0[0] ^= 0x80;
        let unknown = ChainConfigHash([0x5a; 32]);

        for flag in [None, Some(doctored), Some(mainnet)] {
            for verdict in all(&file(output(1, doctored)), flag) {
                let error = verdict.unwrap_err();
                assert!(
                    error.starts_with("mainnet (chain ID 1) chain configuration hash mismatch"),
                    "{error}"
                );
            }
        }
        for verdict in all(&file(output(65_536_999, unknown)), None) {
            let error = verdict.unwrap_err();
            assert!(
                error.starts_with("unknown chain ID 65536999")
                    && error.contains("--chain-config-hash"),
                "{error}"
            );
        }
        for flag in [Some(unknown), None] {
            let file = match flag {
                Some(_) => file(output(65_536_999, unknown)),
                None => file(output(1, mainnet)),
            };
            for verdict in all(&file, flag) {
                let error = verdict.unwrap_err();
                assert!(
                    !error.contains("chain configuration") && !error.contains("chain ID"),
                    "past the configuration: {error}"
                );
            }
        }
        let mut short = output(1, mainnet);
        short.truncate(160);
        for verdict in all(&file(short), None) {
            let error = verdict.unwrap_err();
            assert!(error.contains("192 bytes"), "{error}");
        }
    }
}
