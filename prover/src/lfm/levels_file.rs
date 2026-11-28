//! The default block proof's file, as `prove-block` writes it and
//! `verify-block` reads it: the claimed statement and the last level's file
//! ([`super::last_level::last_level_file`]) in one rkyv archive under
//! [`BlockLevelsFile::MAGIC`]. The file carries no format: the verifier
//! checks it against its own ([`super::levels::verify_blake3_block_levels_file`]).

use super::last_level::{LAST_WIRE_DEFAULT, last_level_file};
use super::levels::{DEFAULT_BLOCK_LAST, LevelsRun, verify_blake3_block_levels_file};
use crate::block_whir::OwnedBlockStatement;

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

impl BlockLevelsFile {
    /// The file's first field.
    pub const MAGIC: [u8; 8] = *b"LVBLOCK1";

    /// The file of a block proved by
    /// [`super::levels::prove_blake3_block_levels`]: its base's statement and
    /// its last level's proof in the default last-level format
    /// ([`DEFAULT_BLOCK_LAST`]) and encoding ([`LAST_WIRE_DEFAULT`]).
    pub fn of_run(run: &LevelsRun) -> Result<Self, String> {
        let last = run.proofs.last().ok_or("Block proof has no last level")?;
        Ok(Self {
            magic: Self::MAGIC,
            statement: run.base_proof.statement().to_owned(),
            last_level: last_level_file(last, DEFAULT_BLOCK_LAST, LAST_WIRE_DEFAULT)?,
        })
    }

    /// The file's bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        rkyv::to_bytes::<rkyv::rancor::Error>(self)
            .map(|bytes| bytes.to_vec())
            .map_err(|e| format!("Failed to serialize the block proof: {e}"))
    }

    /// A file read from `bytes`, which need no alignment: rkyv validates the
    /// archive before anything is deserialized, then the magic is checked.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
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
    pub fn verify(&self, elf: &[u8]) -> Result<(), String> {
        verify_blake3_block_levels_file(elf, self.statement.view(), &self.last_level)
    }
}
