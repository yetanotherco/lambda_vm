//! The default block proof's file, as `prove-block` writes it and
//! `verify-block` reads it: the claimed statement and the last level's file
//! ([`super::levels::blake3_block_last_level_file`]: the version the default
//! block's binding names, with level 1's points under the evaluation
//! binding) in one rkyv archive under [`BlockLevelsFile::MAGIC`]. The file
//! carries no format: the verifier checks it against its own
//! ([`super::levels::verify_blake3_block_levels_file`]).

use super::levels::{LevelsRun, blake3_block_last_level_file, verify_blake3_block_levels_file};
use crate::block_whir::OwnedBlockStatement;
use executor::ethrex_output::{ChainConfigHash, EthrexOutput};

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
    pub fn verify(&self, elf: &[u8]) -> Result<(), String> {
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
    /// without the hash is refused. `verify-block`'s entry, the two-machine
    /// library entry for a range file and the one for a replica file.
    #[test]
    fn the_ethrex_entries_check_the_chain_configuration_before_the_proof() {
        use crate::lfm::cluster_levels::verify_cluster_block_levels_file_with_chain_config;
        use crate::lfm::levels::verify_block_levels_file_with_chain_config;
        use crate::lfm::wlfm::WlfmFamily;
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
                WlfmFamily::B3,
                &file.last_level,
                flag,
            )
            .map(|_| ());
            let replica = verify_block_levels_file_with_chain_config(
                &[],
                file.statement.view(),
                WlfmFamily::B3,
                &file.last_level,
                flag,
            )
            .map(|_| ());
            [levels, cluster, replica]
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
