//! The block statement and the last-level proof. Published version-5 files
//! use a flat statement encoding and extend the tight inner proof to EOF.

use super::last_level::{LAST_FILE_VERSION_COMPRESSION, ProofCompression, compression_file};
use super::levels::{
    LevelsRun, blake3_block_last_level_file, verify_blake3_block_compression,
    verify_blake3_block_levels_file,
};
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
    Ok(())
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
    })
}

/// The default block proof's file.
#[derive(Clone, Debug, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct BlockLevelsFile {
    pub magic: [u8; 8],
    /// The statement the prover claims; every field is checked by the
    /// verifier's frame and bound into the block's id.
    pub statement: OwnedBlockStatement,
    /// The last level's file: its header, then its proof's bytes.
    pub last_level: Vec<u8>,
}

/// The bytes the statement's call tables (`OwnedBlockStatement::call_tables`,
/// a `Vec<[u64; 2]>`) add to the file's root: their list head.
const CALLS_BYTES: usize = size_of::<<Vec<[u64; 2]> as rkyv::Archive>::Archived>();

impl BlockLevelsFile {
    /// The file's first field. `LVBLOCK2`: the statement states its call
    /// tables (`crate::call_tables`).
    pub const MAGIC: [u8; 8] = *b"LVBLOCK2";

    /// The first field of the layout before the statement's call tables,
    /// whose root is [`CALLS_BYTES`] shorter: a file of it is refused by name
    /// ([`Self::from_bytes`]).
    pub const MAGIC_BEFORE_CALLS: [u8; 8] = *b"LVBLOCK1";

    /// The file of a block proved by
    /// [`super::levels::prove_blake3_block_levels`]: its base's statement and
    /// its last level's file in the default last-level format and encoding,
    /// at the version the default block's binding reads
    /// ([`blake3_block_last_level_file`]).
    pub fn of_run(run: &LevelsRun) -> Result<Self, String> {
        Ok(Self {
            magic: Self::MAGIC,
            statement: run.base_proof.statement().to_owned(),
            last_level: blake3_block_last_level_file(run)?,
        })
    }

    /// The statement and version-5 last-level file for a compression profile.
    pub fn of_compression(run: &LevelsRun, compression: ProofCompression) -> Result<Self, String> {
        Ok(Self {
            magic: Self::MAGIC,
            statement: run.base_proof.statement().to_owned(),
            last_level: compression_file(run, compression)?,
        })
    }

    /// Publish a flat statement and the version-5 proof, with no padding.
    pub fn to_published_bytes(&self, compression: ProofCompression) -> Result<Vec<u8>, String> {
        Self::write_published(
            &self.statement,
            &self.last_level,
            compression,
            LAST_FILE_VERSION_COMPRESSION,
        )
    }

    pub(crate) fn write_published(
        statement: &OwnedBlockStatement,
        last_level: &[u8],
        compression: ProofCompression,
        version: u8,
    ) -> Result<Vec<u8>, String> {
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
        Self::read_published(bytes, expected, LAST_FILE_VERSION_COMPRESSION)
    }

    /// Read a version-0x83 published range archive.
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
            return Err(
                "missing LVBLOCK3 header; legacy LVLF versions 4 and 0x82 are refused".into(),
            );
        }
        let header = reader.take(2)?;
        if header[0] != version {
            return Err(format!(
                "block proof version {:#x}, expected {version:#x}",
                header[0]
            ));
        }
        let compression = ProofCompression::from_compression_code(header[1])?;
        if let Some(expected) = expected
            && expected != compression
        {
            return Err(format!(
                "block proof compression level {compression}, expected {expected}"
            ));
        }
        let statement = take_statement(&mut reader)?;
        let last_level = reader.rest().to_vec();
        Ok((
            compression,
            Self {
                magic: Self::MAGIC,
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

    /// Verify an ordinary version-5 proof under the compression profile, for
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

    /// The file's bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        rkyv::to_bytes::<rkyv::rancor::Error>(self)
            .map(|bytes| bytes.to_vec())
            .map_err(|e| format!("Failed to serialize the block proof: {e}"))
    }

    /// A file read from `bytes`, which need no alignment: a file of the
    /// layout before the call tables is refused by name first (its magic
    /// opens a root [`CALLS_BYTES`] shorter than this layout's), then rkyv
    /// validates the archive before anything is deserialized, then the magic
    /// is checked.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let root = size_of::<<Self as rkyv::Archive>::Archived>();
        let magic_at = |size: usize| {
            let at = bytes.len().checked_sub(size)?;
            bytes.get(at..at.checked_add(8)?)
        };
        if magic_at(root) != Some(&Self::MAGIC[..])
            && root.checked_sub(CALLS_BYTES).and_then(magic_at)
                == Some(&Self::MAGIC_BEFORE_CALLS[..])
        {
            return Err(format!(
                "the block proof file is of layout {}, before the statement's call tables; \
                 this build reads {}",
                String::from_utf8_lossy(&Self::MAGIC_BEFORE_CALLS),
                String::from_utf8_lossy(&Self::MAGIC)
            ));
        }
        let mut aligned = rkyv::util::AlignedVec::<16>::with_capacity(bytes.len());
        aligned.extend_from_slice(bytes);
        let file = rkyv::from_bytes::<Self, rkyv::rancor::Error>(&aligned)
            .map_err(|e| format!("Failed to read the block proof: {e}"))?;
        if file.magic != Self::MAGIC {
            return Err("the block proof has no BLAKE3 levels file header".into());
        }
        Ok(file)
    }

    /// Verify the file against the trusted `elf`
    /// ([`verify_blake3_block_levels_file`]).
    ///
    /// Proof only: it does not check the chain configuration the block was
    /// executed under. A consumer of an ethrex block calls
    /// [`Self::verify_ethrex`].
    pub(crate) fn verify(&self, elf: &[u8]) -> Result<(), String> {
        verify_blake3_block_levels_file(elf, self.statement.view(), &self.last_level)
    }

    /// Verify the ethrex statement and the proof under the trusted guest ELF:
    /// the public output must be the ethrex guest's ([`EthrexOutput`]), and its
    /// chain configuration hash must pass [`EthrexOutput::check_chain_config`]
    /// (a known network's own hash, or `chain_config_hash` for any other chain
    /// ID) before the proof is checked.
    pub fn verify_ethrex(
        &self,
        elf: &[u8],
        chain_config_hash: Option<ChainConfigHash>,
    ) -> Result<EthrexOutput, String> {
        let output = EthrexOutput::decode(&self.statement.public_output)?;
        output.check_chain_config(chain_config_hash)?;
        self.verify(elf)?;
        Ok(output)
    }

    /// [`Self::verify_compression`] for the ethrex guest: its chain
    /// configuration is checked as [`Self::verify_ethrex`] checks it, before
    /// the proof.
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
    /// configuration is checked as [`Self::verify_ethrex`] checks it, before
    /// the proof.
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
    use super::{BlockLevelsFile, CALLS_BYTES};
    use crate::block_whir::OwnedBlockStatement;

    /// [`OwnedBlockStatement`] before its call tables: every field but the
    /// last, in their order.
    #[derive(rkyv::Archive, rkyv::Serialize)]
    struct StatementBeforeCalls {
        table_num_vars: Vec<u8>,
        runtime_page_ranges: Vec<crate::RuntimePageRange>,
        table_counts: crate::TableCounts,
        public_output: Vec<u8>,
        num_private_input_pages: usize,
        groups: Vec<Vec<u32>>,
        fused_memory: [u64; 2],
        word_memory: [u64; 7],
    }

    /// [`BlockLevelsFile`] of that layout.
    #[derive(rkyv::Archive, rkyv::Serialize)]
    struct FileBeforeCalls {
        magic: [u8; 8],
        statement: StatementBeforeCalls,
        last_level: Vec<u8>,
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
        }
    }

    #[test]
    fn tight_statement_rejects_legacy_unknown_profiles_and_overlong_lengths() {
        use super::{FILE_MAGIC, ProofCompression};
        let file = BlockLevelsFile {
            magic: BlockLevelsFile::MAGIC,
            statement: statement(),
            last_level: vec![9; 13],
        };
        let mut bytes = file
            .to_published_bytes(ProofCompression::Two)
            .expect("write flat file");
        let (level, read) = BlockLevelsFile::from_published(&bytes, None).expect("read flat file");
        assert_eq!(level, ProofCompression::Two);
        assert_eq!(read.to_bytes().unwrap(), file.to_bytes().unwrap());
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
            magic: BlockLevelsFile::MAGIC,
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

    /// ★ The file reads back its statement, call tables included; a file of
    /// the layout before the call tables (`LVBLOCK1`, its root
    /// [`CALLS_BYTES`] shorter, pinned) is refused naming both layouts, before
    /// the archive check would refuse it for its shape alone; and a file of
    /// this layout under the old magic is refused by the archive's magic.
    #[test]
    fn a_file_before_the_call_tables_is_refused_naming_both_layouts() {
        use std::mem::size_of;
        assert_eq!(BlockLevelsFile::MAGIC, *b"LVBLOCK2");
        let file = BlockLevelsFile {
            magic: BlockLevelsFile::MAGIC,
            statement: statement(),
            last_level: vec![9; 13],
        };
        let back =
            BlockLevelsFile::from_bytes(&file.to_bytes().expect("serializes")).expect("reads back");
        assert_eq!(back.statement.call_tables, vec![[1, 1], [4, 1]]);
        assert_eq!(back.last_level, file.last_level);

        assert_eq!(
            size_of::<ArchivedFileBeforeCalls>() + CALLS_BYTES,
            size_of::<super::ArchivedBlockLevelsFile>(),
            "the root grew by the call tables' head alone"
        );
        let s = statement();
        let old = FileBeforeCalls {
            magic: BlockLevelsFile::MAGIC_BEFORE_CALLS,
            statement: StatementBeforeCalls {
                table_num_vars: s.table_num_vars,
                runtime_page_ranges: s.runtime_page_ranges,
                table_counts: s.table_counts,
                public_output: s.public_output,
                num_private_input_pages: s.num_private_input_pages,
                groups: s.groups,
                fused_memory: s.fused_memory,
                word_memory: s.word_memory,
            },
            last_level: vec![9; 13],
        };
        let old = rkyv::to_bytes::<rkyv::rancor::Error>(&old).expect("serializes");
        assert_eq!(
            BlockLevelsFile::from_bytes(&old).err().as_deref(),
            Some(
                "the block proof file is of layout LVBLOCK1, before the statement's call \
                 tables; this build reads LVBLOCK2"
            )
        );
        let mut renamed = file;
        renamed.magic = BlockLevelsFile::MAGIC_BEFORE_CALLS;
        assert_eq!(
            BlockLevelsFile::from_bytes(&renamed.to_bytes().expect("serializes"))
                .err()
                .as_deref(),
            Some("the block proof has no BLAKE3 levels file header")
        );
    }

    /// ★ The ethrex entries check the chain configuration before the proof:
    /// a mainnet output under any other configuration hash is refused naming
    /// the network, with or without a supplied hash; an unknown chain ID is
    /// refused without the trusted hash and, with it, reaches the proof check
    /// (here a junk last level, refused for itself); ethrex's 160-byte output
    /// without the hash is refused. `verify`'s entries (version 4,
    /// version 5 and the 0x83 range file), the two-machine library entry for
    /// a range file and the one for a replica file.
    /// The file's public verifiers: `verify_compression` for any guest (the
    /// proof only) and the three ethrex forms that check the chain
    /// configuration first. The other verifiers stay crate-private.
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
                "verify_ethrex",
                "verify_compression_ethrex",
                "verify_range_compression_ethrex",
            ]
        );
        assert_eq!(
            named("    pub(crate) fn "),
            ["verify_range_compression", "verify"]
        );
    }

    #[test]
    fn the_ethrex_entries_check_the_chain_configuration_before_the_proof() {
        use crate::lfm::cluster_levels::verify_cluster_block_levels_file_with_chain_config;
        use crate::lfm::last_level::ProofCompression;
        use crate::lfm::levels::verify_block_levels_file_with_chain_config;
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
            magic: BlockLevelsFile::MAGIC,
            statement: OwnedBlockStatement {
                public_output,
                ..statement()
            },
            last_level: vec![9; 13],
        };
        let all = |file: &BlockLevelsFile, flag: Option<ChainConfigHash>| {
            let levels = file.verify_ethrex(&[], flag).map(|_| ());
            let cluster = verify_cluster_block_levels_file_with_chain_config(
                &[],
                file.statement.view(),
                &file.last_level,
                flag,
            )
            .map(|_| ());
            let replica = verify_block_levels_file_with_chain_config(
                &[],
                file.statement.view(),
                &file.last_level,
                flag,
            )
            .map(|_| ());
            let level = ProofCompression::One;
            let one = file.verify_compression_ethrex(&[], level, flag).map(|_| ());
            let range = file
                .verify_range_compression_ethrex(&[], level, flag)
                .map(|_| ());
            [levels, cluster, replica, one, range]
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
