//! Trusted prepared roots for the published block verifier.

use std::collections::BTreeMap;

use executor::elf::Elf;
use executor::ethrex_output::{ChainConfigHash, EthrexOutput};
use multilinear::whir_commit::Commitment;

use super::last_level::ProofCompression;
use super::levels_file::BlockLevelsFile;
use super::whir_block::stack_digest;
use super::wire::Reader;
use crate::block_whir::{
    BLOCK_MAX_RUNTIME_PAGES, BlockFormat, block_format_tag, commit_group_on_host, group_stacks,
};
use crate::genesis::genesis_stack_plan_with_count;
use crate::tables::{decode, page_w, trace_builder::Traces};

const MAGIC: &[u8; 8] = b"LVKEY\0\0\x01";

pub(crate) type KeyEntries = BTreeMap<[u8; 32], Vec<Commitment>>;

#[derive(Default)]
pub(crate) enum KeyMode<'a> {
    #[default]
    Host,
    Read(&'a VerifierKey),
    Capture(&'a mut KeyEntries),
}

/// A key file is trusted like the verifier binary and the guest ELF. A
/// wrong root can let a proof for another program pass. Never take roots
/// from a proof file. With a trusted key, reuse relies on BLAKE3 collision
/// resistance for the digest of the full stack (config, shapes and columns).
#[derive(Debug)]
pub struct VerifierKey {
    format: blake3::Hash,
    elf: blake3::Hash,
    entries: KeyEntries,
}

/// Both published envelopes and compression profiles use the same base
/// verifier and commitment format. Bump this domain if the interpretation
/// of the stack digest or the host commitment changes.
fn verifier_format() -> blake3::Hash {
    let format = BlockFormat::DEFAULT;
    let mut hash = blake3::Hasher::new();
    hash.update(b"lambda-vm/prepared-commitment/v1\0");
    hash.update(&block_format_tag(&format));
    hash.update(format!("{format:?}").as_bytes());
    hash.update(crate::security_posture::name().as_bytes());
    hash.finalize()
}

impl VerifierKey {
    /// Start an empty key for this ELF and the current verifier format.
    pub fn new(elf: &[u8]) -> Self {
        Self {
            format: verifier_format(),
            elf: blake3::hash(elf),
            entries: BTreeMap::new(),
        }
    }

    /// Commit the canonical prepared stacks for this ELF under the published format.
    pub fn from_elf(elf: &[u8]) -> Result<Self, String> {
        let mut key = Self::new(elf);
        let program = Elf::load(elf).map_err(|e| format!("ELF: {e}"))?;
        let instructions =
            decode::instructions_from_elf(&program).map_err(|e| format!("DECODE: {e:?}"))?;
        let pages = Traces::page_configs_from_elf(&program);

        // Runtime pages contribute to the charge but are zero-init. The
        // charge changes only at the next stack height, including the move
        // from 512 to 513 public pages that excludes six-byte candidates.
        // The shared chain cost also decides whether any candidates are used.
        let mut variants = Vec::new();
        let mut count = pages.len();
        let max_count = count + BLOCK_MAX_RUNTIME_PAGES as usize;
        while count <= max_count {
            let plan = genesis_stack_plan_with_count(&pages, page_w::NUM_VARS, count);
            let dense: Vec<_> = plan
                .routes
                .into_iter()
                .filter_map(|route| route.dense.then_some(route.table))
                .collect();
            if variants.last() != Some(&dense) {
                variants.push(dense);
            }
            count = count.next_power_of_two() + 1;
        }

        // The published format's round form uses a fixed union bound, so
        // this is the same configuration the verifier derives with all shapes.
        let config = BlockFormat::DEFAULT.chain_config(&[]);
        for dense in variants {
            // ELF pages are in base order. DECODE follows them in the one
            // prepared group. Only the shapes and columns enter its digest.
            let prepared: Vec<_> = dense
                .iter()
                .map(|&page| page_w::preprocessed_columns(&pages[page]))
                .chain(std::iter::once(decode::preprocessed_columns(&instructions)))
                .enumerate()
                .collect();
            let group = (0..prepared.len() as u32).collect();
            let mut stacks =
                group_stacks(prepared, &[group]).map_err(|e| format!("prepared stack: {e:?}"))?;
            let stack = stacks.pop().expect("the canonical stack includes DECODE");
            let digest = stack_digest(&config, &stack.shapes(), &stack.columns);
            let prepared = commit_group_on_host(stack, &config)
                .map_err(|e| format!("prepared stack: {e:?}"))?;
            key.entries.insert(*digest.as_bytes(), prepared.roots);
        }
        Ok(key)
    }

    /// The number of distinct prepared stacks in this key.
    pub fn stack_count(&self) -> usize {
        self.entries.len()
    }

    /// Read a trusted key. The header is followed by the format and ELF
    /// digests. Each entry to EOF has a 32-byte stack digest, a little-endian
    /// u32 root count and that many 32-byte roots.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut reader = Reader::new(bytes);
        if reader.take(MAGIC.len())? != MAGIC {
            return Err("unknown verifier key magic or version".into());
        }
        let digest = |reader: &mut Reader<'_>| -> Result<blake3::Hash, String> {
            Ok(blake3::Hash::from_bytes(
                reader.take(32)?.try_into().unwrap(),
            ))
        };
        let format = digest(&mut reader)?;
        let elf = digest(&mut reader)?;
        let mut entries = BTreeMap::new();
        while reader.left() != 0 {
            let stack = *digest(&mut reader)?.as_bytes();
            let count = u32::from_le_bytes(reader.take(4)?.try_into().unwrap()) as usize;
            let len = count.checked_mul(32).ok_or("too many verifier key roots")?;
            let roots = reader
                .take(len)?
                .chunks_exact(32)
                .map(|root| root.try_into().unwrap())
                .collect();
            if entries.insert(stack, roots).is_some() {
                return Err("duplicate stack digest in verifier key".into());
            }
        }
        Ok(Self {
            format,
            elf,
            entries,
        })
    }

    /// Encode the key, ordering the unique entries by stack digest.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = MAGIC.to_vec();
        bytes.extend_from_slice(self.format.as_bytes());
        bytes.extend_from_slice(self.elf.as_bytes());
        for (digest, roots) in &self.entries {
            bytes.extend_from_slice(digest);
            let count = u32::try_from(roots.len()).expect("a prepared stack's root count fits");
            bytes.extend_from_slice(&count.to_le_bytes());
            bytes.extend(roots.iter().flatten());
        }
        bytes
    }

    fn check(&self, elf: &[u8]) -> Result<(), String> {
        if self.format != verifier_format() {
            return Err("verifier key format differs from this verifier's".into());
        }
        if self.elf != blake3::hash(elf) {
            return Err("verifier key ELF digest differs from the guest ELF's".into());
        }
        Ok(())
    }

    pub(super) fn roots(&self, digest: &blake3::Hash) -> Option<&[Commitment]> {
        self.entries.get(digest.as_bytes()).map(Vec::as_slice)
    }

    /// Verify the entire published proof, then record its host-derived roots
    /// on acceptance. This checks the proof for any guest. Use `range` for a
    /// published range archive.
    pub fn add_proof(
        &mut self,
        elf: &[u8],
        file: &BlockLevelsFile,
        compression: ProofCompression,
        range: bool,
    ) -> Result<(), String> {
        self.check(elf)?;
        let mut entries = BTreeMap::new();
        file.verify_prepared(elf, compression, range, KeyMode::Capture(&mut entries))?;
        self.entries.append(&mut entries);
        Ok(())
    }

    /// Verify a published proof with this trusted key, for any guest.
    /// Returns the verified public output. Use `range` for a published range
    /// archive.
    pub fn verify<'a>(
        &self,
        elf: &[u8],
        file: &'a BlockLevelsFile,
        compression: ProofCompression,
        range: bool,
    ) -> Result<&'a [u8], String> {
        self.check(elf)?;
        file.verify_prepared(elf, compression, range, KeyMode::Read(self))?;
        Ok(&file.statement.public_output)
    }

    /// Verify the ethrex chain configuration and the proof with this trusted key.
    pub fn verify_ethrex(
        &self,
        elf: &[u8],
        file: &BlockLevelsFile,
        compression: ProofCompression,
        range: bool,
        chain_config_hash: Option<ChainConfigHash>,
    ) -> Result<EthrexOutput, String> {
        self.check(elf)?;
        let output = EthrexOutput::decode(&file.statement.public_output)?;
        output.check_chain_config(chain_config_hash)?;
        file.verify_prepared(elf, compression, range, KeyMode::Read(self))?;
        Ok(output)
    }
}

#[cfg(all(test, feature = "test-security"))]
pub(super) fn check_default_proof(
    elf: &[u8],
    file: &BlockLevelsFile,
    compression: ProofCompression,
    public_output: &[u8],
) {
    use super::verify_stamps::record_with_census;

    let mut proof_key = VerifierKey::new(elf);
    proof_key
        .add_proof(elf, file, compression, false)
        .expect("an accepted proof supplies the key's roots");
    let elf_key = VerifierKey::from_elf(elf).expect("the ELF supplies the key's roots");
    let stacks = elf_key.stack_count();
    assert_eq!(stacks, 1);
    assert_eq!(elf_key.entries, proof_key.entries);
    println!("DEFAULT BLOCK VERIFIER KEY: ELF and proof stack digests and roots match");
    let bytes = elf_key.to_bytes();
    let mut key = VerifierKey::from_bytes(&bytes).expect("the serialized key");
    let (verdict, _, census) = record_with_census(|| key.verify(elf, file, compression, false));
    assert_eq!(verdict.expect("the keyed verifier accepts"), public_output);
    assert!(
        census.contains(&format!(
            "plan prepared stacks: {stacks} (0 kept by the process, {stacks} from the verifier key)"
        )),
        "{census:?}"
    );
    println!("DEFAULT BLOCK VERIFIER KEY: all {stacks} prepared stacks taken from the ELF key");

    key.entries.values_mut().next().unwrap()[0][0] ^= 1;
    key.verify(elf, file, compression, false)
        .expect_err("a changed prepared root is refused");

    let wrong_elf = VerifierKey::new(b"another guest");
    assert!(
        wrong_elf
            .verify(elf, file, compression, false)
            .unwrap_err()
            .contains("ELF digest")
    );
    key.format = blake3::hash(b"another verifier format");
    assert!(
        key.verify(elf, file, compression, false)
            .unwrap_err()
            .contains("key format")
    );

    let mut empty = VerifierKey::new(elf);
    let (verdict, _, census) = record_with_census(|| empty.verify(elf, file, compression, false));
    assert_eq!(verdict.expect("a missing entry falls back"), public_output);
    assert!(
        census.contains(&format!(
            "plan prepared stacks: {stacks} (0 kept by the process, 0 from the verifier key)"
        )),
        "{census:?}"
    );

    let mut refused = file.clone();
    *refused.last_level.last_mut().unwrap() ^= 1;
    let (verdict, _, census) =
        record_with_census(|| empty.add_proof(elf, &refused, compression, false));
    verdict.expect_err("the damaged last proof is refused");
    assert!(
        census
            .iter()
            .any(|line| line.starts_with("plan prepared stacks:")),
        "refusal occurs after deriving the stacks: {census:?}"
    );
    assert!(empty.entries.is_empty(), "refusal records no entries");
    println!("DEFAULT BLOCK VERIFIER KEY: all checks passed ({stacks} stacks)");
}
