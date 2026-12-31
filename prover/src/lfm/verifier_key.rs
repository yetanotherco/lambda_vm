//! Trusted prepared roots for the published block verifier.

use std::collections::BTreeMap;

use executor::elf::Elf;
use executor::ethrex_output::{ChainConfigHash, EthrexOutput};
use multilinear::whir_chain::ChainConfig;
use multilinear::whir_commit::Commitment;

use super::last_level::ProofCompression;
use super::levels_file::BlockLevelsFile;
use super::whir_block::{stack_digest, stack_inputs_digest};
use super::wire::Reader;
use crate::block_whir::{
    BLOCK_MAX_RUNTIME_PAGES, BlockFormat, GroupStack, block_format_tag, commit_group_on_host,
    group_stacks,
};
use crate::genesis::genesis_stack_plan_with_count;
use crate::tables::{decode, page::PageConfig, page_w, trace_builder::Traces};

/// Version 1: entries only. Version 2 adds the inputs index
/// ([`VerifierKey::inputs`]). Version 3 adds, after the ELF digest, the digest
/// of the design B release macros the key pins ([`VerifierKey::designb_macros`]);
/// it is written only for a key that pins them. Every version, 1 to 7, is read.
const MAGIC_V1: &[u8; 8] = b"LVKEY\0\0\x01";
const MAGIC: &[u8; 8] = b"LVKEY\0\0\x02";
const MAGIC_V3: &[u8; 8] = b"LVKEY\0\0\x03";
/// Version 4 (design B change U, [`super::designb_tier`]): after the ELF digest a flags byte (bit 0:
/// a macro pin, bit 1: a tier-file pin), then the macros' digest and the tier file's digest, each
/// when flagged; the rest as version 2. Written only for a key that pins a tier file.
const MAGIC_V4: &[u8; 8] = b"LVKEY\0\0\x04";
/// Version 5 (design B change U on two cards): version 4's layout, its flags byte with bit 2 (a
/// RANGE tier-file pin, [`super::designb_tier::TierFile::range_rule`]) set and that file's digest
/// after the tier file's. Written only for a key that pins a range tier file.
const MAGIC_V5: &[u8; 8] = b"LVKEY\0\0\x05";
/// Version 6 (design B's level-1 ROM pinned): version 5's layout, its flags byte with bit 3 (a ROM
/// pin, [`VerifierKey::designb_rom`]) set and the ROM's index digest after the range tier file's;
/// bits 0 to 2 as version 5's, each optional. Written only for a key that pins a ROM.
const MAGIC_V6: &[u8; 8] = b"LVKEY\0\0\x06";
/// Version 7 (design B's K / C bundle pinned, kcsound stage 3): version 6's layout, its flags byte
/// with bit 4 (a K / C bundle pin, [`VerifierKey::designb_kc_bundle`]) set and the bundle file's
/// digest after the ROM's; bits 0 to 3 as version 6's, each optional. Written only for a key that
/// pins a bundle.
const MAGIC_V7: &[u8; 8] = b"LVKEY\0\0\x07";
/// Version 8, the suite-tagged key: the only version a 160-bit build (`blake2b-320`) reads or
/// writes, and one a 128-bit build refuses by name. After the magic: the suite byte
/// ([`SUITE_160`]), the digest width byte (the suite's, [`KEY_DIGEST_BYTES`]), then version 7's
/// layout with every digest at that width: the format and ELF digests, a flags byte (bits 0 to 4
/// as version 7's, each optional), the flagged pins, the inputs index and the entries (roots at
/// the build's node width, as every version). A 128-bit key is versions 1 to 7 alone, unchanged.
const MAGIC_V8: &[u8; 8] = b"LVKEY\0\0\x08";
/// A version-8 key's suite byte for the 128-bit suite (BLAKE3, 32-byte digests). Reserved: a
/// 128-bit build writes versions 1 to 7, and no build reads a version-8 key of this suite.
const SUITE_128: u8 = 0x01;
/// A version-8 key's suite byte for the 160-bit suite (BLAKE2b-320, 40-byte digests).
const SUITE_160: u8 = 0x02;

/// The width of every digest a verifier key holds but its roots (WHIR nodes): the format and ELF
/// digests, the pins of the release files (ROM, macros, tier files, K / C bundle), and the inputs
/// and stack digests. 32 bytes (BLAKE3) in the 128-bit suite; 40 (BLAKE2b-320, 160-bit collision
/// resistance) under `blake2b-320`.
#[cfg(not(feature = "blake2b-320"))]
pub const KEY_DIGEST_BYTES: usize = 32;
#[cfg(feature = "blake2b-320")]
pub const KEY_DIGEST_BYTES: usize = 40;

/// The name of the key suite's hash, for a tool's log.
pub const KEY_HASH: &str = if cfg!(feature = "blake2b-320") {
    "blake2b-320"
} else {
    "blake3"
};

/// This build's key suite, by its place in the magics.
pub(crate) const SUITE: usize = if cfg!(feature = "blake2b-320") { 1 } else { 0 };

/// Refuses the other key suite's `what` by name: `magic` is one of `magics` and not this build's.
pub(crate) fn other_suite(what: &str, magic: &[u8], magics: [&[u8; 8]; 2]) -> Result<(), String> {
    const NAMES: [&str; 2] = [
        "128-bit suite (32-byte digests)",
        "160-bit suite (40-byte digests)",
    ];
    if magic == magics[1 - SUITE] {
        return Err(format!(
            "a {what} of the {}, and this build is of the {}: refused",
            NAMES[1 - SUITE],
            NAMES[SUITE]
        ));
    }
    Ok(())
}

/// A digest of the key's suite ([`KEY_DIGEST_BYTES`], [`key_digest`]).
pub type KeyDigest = [u8; KEY_DIGEST_BYTES];

#[cfg(not(feature = "blake2b-320"))]
type SuiteHash = blake3::Hasher;
#[cfg(feature = "blake2b-320")]
type SuiteHash = crypto::hash::blake2b::Blake2b320;

/// The key suite's hash, streaming: BLAKE3 in the 128-bit suite, BLAKE2b-320 under
/// `blake2b-320`. Every digest a key holds or a pin is compared with is one of these.
#[derive(Clone, Default)]
pub struct KeyHasher(SuiteHash);

impl KeyHasher {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn update(&mut self, bytes: &[u8]) -> &mut Self {
        #[cfg(not(feature = "blake2b-320"))]
        self.0.update(bytes);
        #[cfg(feature = "blake2b-320")]
        digest::Update::update(&mut self.0, bytes);
        self
    }

    pub fn finalize(&self) -> KeyDigest {
        #[cfg(not(feature = "blake2b-320"))]
        return *self.0.finalize().as_bytes();
        #[cfg(feature = "blake2b-320")]
        digest::FixedOutput::finalize_fixed(self.0.clone()).into()
    }
}

/// Fed through `std::hash::Hash` (the stack digest's config and shapes, [`stack_digest`]).
impl std::hash::Hasher for KeyHasher {
    fn write(&mut self, bytes: &[u8]) {
        self.update(bytes);
    }

    fn finish(&self) -> u64 {
        u64::from_le_bytes(*self.finalize().first_chunk::<8>().unwrap())
    }
}

/// The key suite's digest of `bytes`: what a key pins a release file by (the ELF, the ROM, the
/// macros' records, a tier file, the K / C bundle).
pub fn key_digest(bytes: &[u8]) -> KeyDigest {
    KeyHasher::new().update(bytes).finalize()
}

/// The key suite's digest of `bytes` under the domain `context`: BLAKE3's key derivation in the 128-bit
/// suite; under `blake2b-320`, which has no such mode, the context's length and the context hashed before
/// the bytes.
#[cfg_attr(not(feature = "designb-v3"), allow(dead_code))]
pub(crate) fn derived_digest(context: &str, bytes: &[u8]) -> KeyDigest {
    #[cfg(not(feature = "blake2b-320"))]
    return blake3::derive_key(context, bytes);
    #[cfg(feature = "blake2b-320")]
    KeyHasher::new()
        .update(&[u8::try_from(context.len()).expect("a short context")])
        .update(context.as_bytes())
        .update(bytes)
        .finalize()
}

/// What a key pins a release macro file (`DBMAC006`) by: the digest of its header, in the key
/// suite's width, once the file's magic, width and header are checked against it (the records are
/// checked as a verifier reads them, each against its digest in the header).
#[cfg(feature = "canon-tiers")]
pub fn macro_file_pin(file: &[u8]) -> Result<KeyDigest, String> {
    super::designb_host::sched2::MacroTop::of_bytes(file.to_vec()).map(|m| m.digest)
}

/// A digest in lowercase hex.
pub fn key_hex(digest: &[u8]) -> String {
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

/// The words a refusal names suite `suite` by.
fn suite_words(suite: u8) -> String {
    match suite {
        SUITE_128 => "the 128-bit suite (32-byte BLAKE3 digests)".into(),
        SUITE_160 => "the 160-bit suite (40-byte BLAKE2b-320 digests)".into(),
        other => format!("an unknown suite {other:#04x}"),
    }
}

/// This build's suite: the one key suite it reads.
const THIS_SUITE: u8 = if cfg!(feature = "blake2b-320") {
    SUITE_160
} else {
    SUITE_128
};

pub(crate) type KeyEntries = BTreeMap<KeyDigest, Vec<Commitment>>;

#[derive(Default)]
pub(crate) enum KeyMode<'a> {
    #[default]
    Host,
    Read(&'a VerifierKey),
    Capture(&'a mut KeyEntries),
    /// Design B's key verifier: [`Self::Read`] by the stack's inputs alone, and a stack the
    /// key's inputs index lacks is refused by name (no column is built, nothing committed).
    Strict(&'a VerifierKey),
    /// Design B's release key build: a stack the key lacks is committed on the host and
    /// recorded in the key by its inputs and its column digest (the release sweep's statements,
    /// whatever their page-group order). Only that sweep, a test, makes it.
    #[cfg_attr(not(test), allow(dead_code))]
    CaptureInputs(&'a std::sync::Mutex<VerifierKey>),
}

impl KeyMode<'_> {
    /// The trusted key this mode reads, if any.
    #[cfg_attr(feature = "blake2b-320", allow(dead_code))]
    pub(crate) fn verifier_key(&self) -> Option<&VerifierKey> {
        match self {
            KeyMode::Read(k) | KeyMode::Strict(k) => Some(k),
            _ => None,
        }
    }
}

/// A key file is trusted like the verifier binary and the guest ELF. A
/// wrong root can let a proof for another program pass. Never take roots
/// from a proof file. A key entry is found by its stack's inputs (the ELF,
/// tag, config, shapes and page configs, [`stack_inputs_digest`]) without
/// building any column, or else by the digest of the full stack (config,
/// shapes and columns). Both rely on BLAKE3 second-preimage resistance
/// against the key's trusted entries: a proof can only lead the verifier to
/// a digest of verifier-built data, never choose an entry. The inputs lookup
/// also relies on this build's column builders being the ones that wrote the
/// key, which the inputs digest's bump rule keeps.
#[derive(Debug)]
pub struct VerifierKey {
    format: KeyDigest,
    elf: KeyDigest,
    entries: KeyEntries,
    /// The ELF's canonical stacks by their inputs ([`stack_inputs_digest`]):
    /// each to its entry's stack digest. A verifier that finds its stack here
    /// takes the entry's roots without building the stack's columns.
    inputs: BTreeMap<KeyDigest, KeyDigest>,
    /// The digest of the design B release macros this key pins (a `DBMAC006` file's header digest,
    /// `designb_host::sched2::MacroFile`); `None`: no macro file is accepted with it.
    designb_macros: Option<KeyDigest>,
    /// The digest of the design B change-U tier file this key pins (a `DBTIER02` file's,
    /// [`super::designb_tier::TierFile::digest`]); `None`: no tier file is accepted with it.
    designb_tiers: Option<KeyDigest>,
    /// The digest of the design B change-U RANGE tier file this key pins (a `DBTIERR2` file's:
    /// the chain above a two-card range join); `None`: no range tier file is accepted with it.
    designb_range_tiers: Option<KeyDigest>,
    /// The index digest of the design B level-1 ROM file (`DBROM005`, `LAMBDA_DESIGNB_KEY`) this key
    /// pins: the index the verifier reads is held to it, and each body to its index digest
    /// ([`super::designb_host::verify::check_rom_pin`]); `None`: no ROM is accepted with it.
    designb_rom: Option<KeyDigest>,
    /// The key suite's digest of the design B K / C bundle file (`LVKCB1`, `LAMBDA_DESIGNB_KC_BUNDLE`) this key
    /// pins: the bytes the verifier parses are held to it
    /// ([`super::designb_host::verify::check_kc_pin`]); `None`: no bundle is accepted with it.
    designb_kc_bundle: Option<KeyDigest>,
}

/// Both published envelopes and compression profiles use the same base
/// verifier and commitment format. Bump this domain if the interpretation
/// of the stack digest or the host commitment changes. A change to how the
/// prepared columns are built from their inputs bumps the inputs digest's
/// domain instead ([`stack_inputs_digest`]): old index entries then miss and
/// the column digest still finds their roots.
fn verifier_format() -> KeyDigest {
    let format = BlockFormat::DEFAULT;
    let mut hash = KeyHasher::new();
    hash.update(b"lambda-vm/prepared-commitment/v1\0");
    hash.update(&block_format_tag(&format));
    hash.update(format!("{format:?}").as_bytes());
    hash.update(crate::security_posture::name().as_bytes());
    hash.finalize()
}

/// [`verifier_format`]'s bytes, which a VM key states ([`super::program_key::VmKey`]).
#[cfg_attr(not(feature = "designb-v3"), allow(dead_code))]
pub(crate) fn format_digest() -> KeyDigest {
    verifier_format()
}

/// The ELF's canonical prepared stacks under `tag` and `config`: each one's
/// inputs digest, column digest and columns. For each set of dense pages, the
/// stack of a proof made as one range, and the stack of a proof made as
/// several when that is another one ([`handed_out_stack`]).
fn canonical_stacks(
    elf: &[u8],
    tag: &[u8],
    config: &ChainConfig,
) -> Result<Vec<(KeyDigest, KeyDigest, GroupStack)>, String> {
    let program = Elf::load(elf).map_err(|e| format!("ELF: {e}"))?;
    let instructions =
        decode::instructions_from_elf(&program).map_err(|e| format!("DECODE: {e:?}"))?;
    let pages = Traces::page_configs_from_elf(&program);
    let elf_digest = crate::statement::elf_digest(elf);

    // Runtime pages contribute to the charge but are zero-init. The
    // charge changes only at the next stack height, including the move
    // from 512 to 513 public pages that excludes six-byte candidates.
    // The shared chain cost also decides whether any candidates are used.
    let mut variants = Vec::new();
    let decode_vars = decode::decode_rows(instructions.len()).trailing_zeros() as usize;
    let mut count = pages.len();
    let max_count = count + BLOCK_MAX_RUNTIME_PAGES as usize;
    while count <= max_count {
        let plan = genesis_stack_plan_with_count(&pages, page_w::NUM_VARS, count);
        let dense: Vec<_> = plan
            .routes
            .into_iter()
            .filter_map(|route| route.dense.then_some(route.table))
            .collect();
        prepared_fit(decode_vars, dense.len(), config)?;
        if variants.last() != Some(&dense) {
            variants.push(dense);
        }
        count = count.next_power_of_two() + 1;
    }

    let mut stacks = Vec::new();
    for dense in variants {
        let dense: Vec<_> = dense.iter().map(|&page| &pages[page]).collect();
        let tables = prepared_tables(&dense, &instructions);
        let handed_out = handed_out_stack(&elf_digest, tag, config, &tables)?;
        stacks.push(prepared_stack(&elf_digest, tag, config, tables)?);
        stacks.extend(handed_out);
    }
    Ok(stacks)
}

/// Refuses a program whose prepared tables, DECODE of 2^`decode_vars` rows and `dense` pages, pass one
/// group of a proof: 6 x 2^`decode_vars` + 8 x 2^15 x `dense` cells against 4 x 2^27. They are opened as
/// one stack, so a proof has no place for them. DECODE has a row an instruction, and one more. Every
/// program of fewer than 2^24 instructions fits: there is room for 1,664 dense pages, and the 256 MiB that
/// an ELF loads touch fewer, in 256 segments that straddle pages too. One of 2^24 to 2^25 - 1 instructions
/// fits with at most 1,280 dense pages.
fn prepared_fit(decode_vars: usize, dense: usize, config: &ChainConfig) -> Result<(), String> {
    let budget = BlockFormat::DEFAULT.group_polys;
    let mut shapes = vec![(decode::cols::NUM_COLUMNS, decode_vars)];
    shapes.resize(1 + dense, (page_w::cols::NUM_COLUMNS, page_w::NUM_VARS));
    shapes.sort_by_key(|s| std::cmp::Reverse(s.1));
    match crate::block_whir::over_group_budget(&shapes, config.format.stack, budget) {
        Ok(false) => Ok(()),
        Ok(true) => Err(format!(
            "the program is too large for one proof group: its decoded code (2^{decode_vars} rows) and \
             its {dense} dense pages pass the format's {budget} polynomials: refused"
        )),
        Err(e) => Err(format!("the prepared tables: {e:?}")),
    }
}

/// A prepared table: its page (none for DECODE) and its columns.
type PreparedTable<'a> = (Option<&'a PageConfig>, Vec<Vec<crate::tables::types::FE>>);

/// A table's height in variables.
fn height((_, columns): &PreparedTable<'_>) -> usize {
    columns
        .first()
        .map_or(0, |c| c.len().trailing_zeros() as usize)
}

/// The prepared tables in the order the prover hands them out: the pages in base order, then DECODE.
fn prepared_tables<'a>(
    dense: &[&'a PageConfig],
    instructions: &decode::Instructions,
) -> Vec<PreparedTable<'a>> {
    dense
        .iter()
        .map(|&page| (Some(page), page_w::preprocessed_columns(page)))
        .chain(std::iter::once((
            None,
            decode::preprocessed_columns(instructions),
        )))
        .collect()
}

/// The prepared stack of a proof made as one range: `tables` in the page group's order
/// ([`crate::block_whir::slot_plan::page_group_order`]: tallest first, ties as handed out), the order the
/// verifier lists the statement's prepared group in (N1, the key miss). DECODE ties with a page in a
/// program of 2^14 to 2^15 - 1 instructions.
fn prepared_stack(
    elf_digest: &multilinear::whir_commit::Commitment,
    tag: &[u8],
    config: &ChainConfig,
    mut tables: Vec<PreparedTable<'_>>,
) -> Result<(KeyDigest, KeyDigest, GroupStack), String> {
    crate::block_whir::slot_plan::page_group_order(&mut tables, height);
    stack_as_listed(elf_digest, tag, config, tables)
}

/// The prepared stack of a proof made as several ranges, whose last range places `tables` as they are
/// handed out. `None` when that is [`prepared_stack`]'s order too, as in every program of fewer than
/// 2^15 instructions, whose DECODE is no taller than a page. Both orders take the same number of
/// polynomials, so [`prepared_fit`] answers for this one too: DECODE is aligned after the pages to a
/// multiple of its height, and a polynomial's size is one.
fn handed_out_stack(
    elf_digest: &multilinear::whir_commit::Commitment,
    tag: &[u8],
    config: &ChainConfig,
    tables: &[PreparedTable<'_>],
) -> Result<Option<(KeyDigest, KeyDigest, GroupStack)>, String> {
    if tables.is_sorted_by(|a, b| height(a) >= height(b)) {
        return Ok(None);
    }
    stack_as_listed(elf_digest, tag, config, tables.to_vec()).map(Some)
}

/// The stack of `tables` in their order. Only the shapes and columns enter its column digest.
fn stack_as_listed(
    elf_digest: &multilinear::whir_commit::Commitment,
    tag: &[u8],
    config: &ChainConfig,
    tables: Vec<PreparedTable<'_>>,
) -> Result<(KeyDigest, KeyDigest, GroupStack), String> {
    let pages: Vec<Option<&PageConfig>> = tables.iter().map(|(page, _)| *page).collect();
    let prepared: Vec<_> = tables
        .into_iter()
        .map(|(_, cols)| cols)
        .enumerate()
        .collect();
    let group = (0..prepared.len() as u32).collect();
    let mut stacks =
        group_stacks(prepared, &[group]).map_err(|e| format!("prepared stack: {e:?}"))?;
    let stack = stacks.pop().expect("the canonical stack includes DECODE");
    let shapes = stack.shapes();
    let digest = stack_digest(config, &shapes, &stack.columns);
    let inputs = stack_inputs_digest(elf_digest, tag, config, &shapes, pages);
    Ok((inputs, digest, stack))
}

impl VerifierKey {
    /// Start an empty key for this ELF and the current verifier format.
    pub fn new(elf: &[u8]) -> Self {
        Self {
            format: verifier_format(),
            elf: key_digest(elf),
            entries: BTreeMap::new(),
            inputs: BTreeMap::new(),
            designb_macros: None,
            designb_tiers: None,
            designb_range_tiers: None,
            designb_rom: None,
            designb_kc_bundle: None,
        }
    }

    /// The digest of the design B K / C bundle file this key pins, if any.
    pub fn designb_kc_bundle(&self) -> Option<KeyDigest> {
        self.designb_kc_bundle
    }

    /// This key pinning the design B K / C bundle file of BLAKE3 digest `digest` (a version-7 key).
    pub fn with_designb_kc_bundle(mut self, digest: KeyDigest) -> Self {
        self.designb_kc_bundle = Some(digest);
        self
    }

    /// The ELF digest this key was made for.
    pub fn elf_digest(&self) -> KeyDigest {
        self.elf
    }

    /// The index digest of the design B level-1 ROM file this key pins, if any: the suite's digest
    /// ([`key_digest`]'s hash) over the file's index (each body's id, length and digest) and the format
    /// constants, not over the whole file ([`super::designb_host::verify::rom_index`]).
    pub fn designb_rom(&self) -> Option<KeyDigest> {
        self.designb_rom
    }

    /// This key pinning the design B level-1 ROM file of index digest `digest`
    /// ([`super::kc_release::designb_rom_pin`]; a version-6 key).
    pub fn with_designb_rom(mut self, digest: KeyDigest) -> Self {
        self.designb_rom = Some(digest);
        self
    }

    /// The digest of the design B change-U range tier file this key pins, if any.
    pub fn designb_range_tiers(&self) -> Option<KeyDigest> {
        self.designb_range_tiers
    }

    /// This key pinning the design B range tier file of digest `digest` (a version-5 key).
    pub fn with_designb_range_tiers(mut self, digest: KeyDigest) -> Self {
        self.designb_range_tiers = Some(digest);
        self
    }

    /// The digest of the design B change-U tier file this key pins, if any.
    pub fn designb_tiers(&self) -> Option<KeyDigest> {
        self.designb_tiers
    }

    /// This key pinning the design B tier file of digest `digest` (a version-4 key).
    pub fn with_designb_tiers(mut self, digest: KeyDigest) -> Self {
        self.designb_tiers = Some(digest);
        self
    }

    /// The digest of the design B release macros this key pins, if any.
    pub fn designb_macros(&self) -> Option<KeyDigest> {
        self.designb_macros
    }

    /// This key pinning the design B release macros of digest `digest` (a version-3 key).
    pub fn with_designb_macros(mut self, digest: KeyDigest) -> Self {
        self.designb_macros = Some(digest);
        self
    }

    /// Commit the canonical prepared stacks for this ELF under the published format.
    pub fn from_elf(elf: &[u8]) -> Result<Self, String> {
        let mut key = Self::new(elf);
        // The published format's round form uses a fixed union bound, so
        // this is the same configuration the verifier derives with all shapes.
        let config = BlockFormat::DEFAULT.chain_config(&[]);
        let tag = block_format_tag(&BlockFormat::DEFAULT);
        for (inputs, digest, stack) in canonical_stacks(elf, &tag, &config)? {
            let prepared = commit_group_on_host(stack, &config)
                .map_err(|e| format!("prepared stack: {e:?}"))?;
            key.insert_by_inputs(&inputs, &digest, prepared.roots)?;
        }
        Ok(key)
    }

    /// Whether the key has an inputs index (version 2 from the ELF).
    pub(super) fn has_inputs(&self) -> bool {
        !self.inputs.is_empty()
    }

    /// The number of distinct prepared stacks in this key.
    pub fn stack_count(&self) -> usize {
        self.entries.len()
    }

    /// Refuses `given` unless it holds exactly this key's prepared stacks: the same inputs, each to
    /// the same stack and the same roots ([`super::program_key::check`]: this one from the ELF). One
    /// that holds some of them, each as here, and no other is refused as an older build's.
    #[cfg_attr(not(feature = "designb-v3"), allow(dead_code))]
    pub(crate) fn same_stacks(&self, given: &Self) -> Result<(), String> {
        if self.inputs == given.inputs && self.entries == given.entries {
            return Ok(());
        }
        let some = !given.entries.is_empty()
            && given
                .inputs
                .iter()
                .all(|i| self.inputs.get(i.0) == Some(i.1))
            && given
                .entries
                .iter()
                .all(|e| self.entries.get(e.0) == Some(e.1));
        if some {
            return Err(format!(
                "the key holds {} of the ELF's {} prepared stacks, each as the ELF gives it: it was \
                 made by an older build: make it again: refused",
                given.entries.len(),
                self.entries.len()
            ));
        }
        let of_elf = |id: &KeyDigest| self.entries.contains_key(id);
        Err(format!(
            "the key's prepared stacks are not the ELF's ({} stacks, {} of the ELF's {}; their roots \
             or inputs differ): refused",
            given.entries.len(),
            given.entries.keys().filter(|id| of_elf(id)).count(),
            self.entries.len()
        ))
    }

    /// Read a trusted key. The header is followed by the format and ELF
    /// digests. Version 2 then has a little-endian u32 count of inputs pairs,
    /// each an inputs digest and the stack digest of an entry. Each entry to
    /// EOF has a stack digest, a little-endian u32 root count and that many
    /// roots of the build's node width (32 bytes, 40 under `blake2b-320`).
    /// Every digest is the suite's width ([`KEY_DIGEST_BYTES`]): a 128-bit build
    /// reads versions 1 to 7 (32-byte BLAKE3 digests), a 160-bit build version 8
    /// of its own suite alone. A key of the other suite is refused by name here,
    /// before one of its digests is read, so before any pin is compared.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut reader = Reader::new(bytes);
        let magic = reader.take(MAGIC.len())?;
        let legacy = [
            MAGIC_V1, MAGIC, MAGIC_V3, MAGIC_V4, MAGIC_V5, MAGIC_V6, MAGIC_V7,
        ]
        .iter()
        .position(|m| magic == *m)
        .map(|at| at + 1);
        // `flagged`: the flags byte's version (4 to 8); 0: none.
        let (indexed, pinned, flagged) = match legacy {
            Some(version) if THIS_SUITE != SUITE_128 => {
                return Err(format!(
                    "a verifier key of {} (version {version}) under this verifier of {}: refused",
                    suite_words(SUITE_128),
                    suite_words(THIS_SUITE)
                ));
            }
            Some(1) => (false, false, 0),
            Some(2) => (true, false, 0),
            Some(3) => (true, true, 0),
            Some(version) => (true, false, version),
            None if magic == MAGIC_V8 => {
                let suite = reader.take(1)?[0];
                if suite != THIS_SUITE || suite == SUITE_128 {
                    let reserved = if suite == SUITE_128 {
                        "; that suite's keys are versions 1 to 7"
                    } else {
                        ""
                    };
                    return Err(format!(
                        "a verifier key of {} (version 8{reserved}) under this verifier of {}: \
                         refused",
                        suite_words(suite),
                        suite_words(THIS_SUITE)
                    ));
                }
                let width = reader.take(1)?[0];
                if usize::from(width) != KEY_DIGEST_BYTES {
                    return Err(format!(
                        "a verifier key of {} with {width}-byte digests (the suite's are \
                         {KEY_DIGEST_BYTES}): refused",
                        suite_words(suite)
                    ));
                }
                (true, false, 8)
            }
            None => return Err("unknown verifier key magic or version".into()),
        };
        let digest = |reader: &mut Reader<'_>| -> Result<KeyDigest, String> {
            Ok(reader.take(KEY_DIGEST_BYTES)?.try_into().unwrap())
        };
        let format = digest(&mut reader)?;
        let elf = digest(&mut reader)?;
        // Each flagged version's known bits and the one it must set (version 8: none).
        let flags = match flagged {
            0 => u8::from(pinned),
            version => {
                let (known, needed) = match version {
                    4 => (3, 2),
                    5 => (7, 4),
                    6 => (15, 8),
                    7 => (31, 16),
                    _ => (31, 0),
                };
                let f = reader.take(1)?[0];
                if f & !known != 0 || f & needed != needed {
                    return Err(format!(
                        "a version-{version} verifier key's flags byte {f:#x}"
                    ));
                }
                f
            }
        };
        let mut pin = |bit: u8| -> Result<Option<KeyDigest>, String> {
            (flags & bit != 0).then(|| digest(&mut reader)).transpose()
        };
        let designb_macros = pin(1)?;
        let designb_tiers = pin(2)?;
        let designb_range_tiers = pin(4)?;
        let designb_rom = pin(8)?;
        let designb_kc_bundle = pin(16)?;
        let mut inputs = BTreeMap::new();
        if indexed {
            let count = u32::from_le_bytes(reader.take(4)?.try_into().unwrap());
            for _ in 0..count {
                let by = digest(&mut reader)?;
                let stack = digest(&mut reader)?;
                if inputs.insert(by, stack).is_some() {
                    return Err("duplicate inputs digest in verifier key".into());
                }
            }
        }
        let mut entries = BTreeMap::new();
        while reader.left() != 0 {
            let stack = digest(&mut reader)?;
            let count = u32::from_le_bytes(reader.take(4)?.try_into().unwrap()) as usize;
            // A root is a whole WHIR node: 32 bytes, 40 under `blake2b-320`
            // ([`Self::to_bytes`] writes each root whole).
            let width = multilinear::whir_hash::WHIR_DIGEST_BYTES;
            let len = count
                .checked_mul(width)
                .ok_or("too many verifier key roots")?;
            let roots = reader
                .take(len)?
                .chunks_exact(width)
                .map(|root| root.try_into().unwrap())
                .collect();
            if entries.insert(stack, roots).is_some() {
                return Err("duplicate stack digest in verifier key".into());
            }
        }
        if let Some(stack) = inputs.values().find(|stack| !entries.contains_key(*stack)) {
            return Err(format!(
                "verifier key inputs index names a stack it has no entry for ({})",
                key_hex(stack)
            ));
        }
        Ok(Self {
            format,
            elf,
            entries,
            inputs,
            designb_macros,
            designb_tiers,
            designb_range_tiers,
            designb_rom,
            designb_kc_bundle,
        })
    }

    /// Encode the key, ordering the unique entries by stack digest: the lowest version that holds
    /// its pins in a 128-bit build (versions 2 to 7), version 8 of the suite in a 160-bit one.
    pub fn to_bytes(&self) -> Vec<u8> {
        let suited = THIS_SUITE != SUITE_128;
        let mut bytes = match (
            self.designb_macros,
            self.designb_tiers,
            self.designb_range_tiers,
            self.designb_rom,
        ) {
            _ if suited => {
                let mut v8 = MAGIC_V8.to_vec();
                v8.extend_from_slice(&[THIS_SUITE, KEY_DIGEST_BYTES as u8]);
                v8
            }
            _ if self.designb_kc_bundle.is_some() => MAGIC_V7.to_vec(),
            (_, _, _, Some(_)) => MAGIC_V6.to_vec(),
            (_, _, Some(_), None) => MAGIC_V5.to_vec(),
            (_, Some(_), None, None) => MAGIC_V4.to_vec(),
            (Some(_), None, None, None) => MAGIC_V3.to_vec(),
            (None, None, None, None) => MAGIC.to_vec(),
        };
        bytes.extend_from_slice(&self.format);
        bytes.extend_from_slice(&self.elf);
        if suited
            || self.designb_tiers.is_some()
            || self.designb_range_tiers.is_some()
            || self.designb_rom.is_some()
            || self.designb_kc_bundle.is_some()
        {
            bytes.push(
                u8::from(self.designb_macros.is_some())
                    | (u8::from(self.designb_tiers.is_some()) << 1)
                    | (u8::from(self.designb_range_tiers.is_some()) << 2)
                    | (u8::from(self.designb_rom.is_some()) << 3)
                    | (u8::from(self.designb_kc_bundle.is_some()) << 4),
            );
        }
        for pin in [
            &self.designb_macros,
            &self.designb_tiers,
            &self.designb_range_tiers,
            &self.designb_rom,
            &self.designb_kc_bundle,
        ]
        .into_iter()
        .flatten()
        {
            bytes.extend_from_slice(pin);
        }
        let count = u32::try_from(self.inputs.len()).expect("a key's inputs count fits");
        bytes.extend_from_slice(&count.to_le_bytes());
        for (by, stack) in &self.inputs {
            bytes.extend_from_slice(by);
            bytes.extend_from_slice(stack);
        }
        for (digest, roots) in &self.entries {
            bytes.extend_from_slice(digest);
            let count = u32::try_from(roots.len()).expect("a prepared stack's root count fits");
            bytes.extend_from_slice(&count.to_le_bytes());
            bytes.extend(roots.iter().flatten());
        }
        bytes
    }

    pub(crate) fn check(&self, elf: &[u8]) -> Result<(), String> {
        if self.format != verifier_format() {
            return Err("verifier key format differs from this verifier's".into());
        }
        if self.elf != key_digest(elf) {
            return Err("verifier key ELF digest differs from the guest ELF's".into());
        }
        Ok(())
    }

    /// Refuses, by name, a key that pins design B release files in a build without design B: it
    /// reads none of those files and verifies the general format only, so it would refuse the
    /// release's proofs later, for another reason.
    pub fn check_build(&self) -> Result<(), String> {
        let pins = [
            ("the release macros", self.designb_macros),
            ("a tier file", self.designb_tiers),
            ("a range tier file", self.designb_range_tiers),
            ("the level-1 ROM", self.designb_rom),
            ("a K / C bundle", self.designb_kc_bundle),
        ];
        let named: Vec<&str> = pins
            .iter()
            .filter_map(|&(what, pin)| pin.map(|_| what))
            .collect();
        if cfg!(feature = "canon-tiers") || named.is_empty() {
            return Ok(());
        }
        Err(format!(
            "a design B verifier key (it pins {}): this build has no design B and verifies the \
             general format only; use the build of the release the key ships with, or a key this \
             build makes (cli verifier-key): refused",
            named.join(", ")
        ))
    }

    pub(super) fn roots(&self, digest: &KeyDigest) -> Option<&[Commitment]> {
        self.entries.get(digest).map(Vec::as_slice)
    }

    /// Records a stack committed on the host: its roots under its column digest, and its
    /// inputs digest pointing at that entry ([`KeyMode::CaptureInputs`]).
    pub(crate) fn insert_by_inputs(
        &mut self,
        inputs: &KeyDigest,
        stack: &KeyDigest,
        roots: Vec<Commitment>,
    ) -> Result<(), String> {
        if let Some(old) = self.entries.get(stack)
            && *old != roots
        {
            return Err("one stack digest with two sets of roots".into());
        }
        if let Some(old) = self.inputs.get(inputs)
            && old != stack
        {
            return Err("one inputs digest for two stacks".into());
        }
        self.entries.insert(*stack, roots);
        self.inputs.insert(*inputs, *stack);
        Ok(())
    }

    /// The roots of the entry whose stack has these inputs
    /// ([`stack_inputs_digest`]).
    pub(super) fn roots_by_inputs(&self, inputs: &KeyDigest) -> Option<&[Commitment]> {
        let stack = self.inputs.get(inputs)?;
        self.entries.get(stack).map(Vec::as_slice)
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
        self.check_build()?;
        file.verify_prepared(elf, compression, range, self.read_mode())?;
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
        self.check_build()?;
        let output = EthrexOutput::decode(&file.statement.public_output)?;
        output.check_chain_config(chain_config_hash)?;
        file.verify_prepared(elf, compression, range, self.read_mode())?;
        Ok(output)
    }

    /// How a verification reads this key: by each stack's inputs, refusing a stack the key
    /// lacks by name, when the design B release key is given (its verifier builds no prepared
    /// column, [`KeyMode::Strict`]); else [`KeyMode::Read`]. The ROM file is not parsed here: a
    /// verify holds it to this key's pin first ([`super::designb_host::verify::check_rom_pin`]).
    pub(crate) fn read_mode(&self) -> KeyMode<'_> {
        #[cfg(all(
            feature = "parallel",
            any(not(feature = "blake2b-320"), feature = "canon-tiers")
        ))]
        if super::designb_host::verify::rom_given() {
            return KeyMode::Strict(self);
        }
        KeyMode::Read(self)
    }
}

/// Where the inputs index of a key with no pin starts in [`VerifierKey::to_bytes`]: after the
/// magic, version 8's suite and width bytes, the format and ELF digests and version 8's flags byte.
#[cfg(all(test, any(feature = "test-security", feature = "blake2b-320")))]
fn unpinned_index_at() -> usize {
    if THIS_SUITE == SUITE_128 {
        MAGIC.len() + 2 * KEY_DIGEST_BYTES
    } else {
        MAGIC_V8.len() + 2 + 2 * KEY_DIGEST_BYTES + 1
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
    assert!(
        census.contains(&format!(
            "plan prepared stacks found by their inputs: {stacks}"
        )),
        "the ELF key finds its stacks by their inputs, no column built: {census:?}"
    );
    println!("DEFAULT BLOCK VERIFIER KEY: all {stacks} prepared stacks taken from the ELF key");

    // A version-1 key (no inputs index) still verifies, by the column digest, in the 128-bit
    // suite; a 160-bit build refuses it by name.
    let index = unpinned_index_at();
    let mut v1 = MAGIC_V1.to_vec();
    v1.extend_from_slice(&elf_key.format);
    v1.extend_from_slice(&elf_key.elf);
    v1.extend_from_slice(&bytes[index + 4 + 2 * KEY_DIGEST_BYTES * elf_key.inputs.len()..]);
    if THIS_SUITE == SUITE_128 {
        let v1 = VerifierKey::from_bytes(&v1).expect("a version-1 key reads");
        assert!(v1.inputs.is_empty() && v1.entries == elf_key.entries);
        let (verdict, _, census) = record_with_census(|| v1.verify(elf, file, compression, false));
        assert_eq!(verdict.expect("a version-1 key verifies"), public_output);
        assert!(
            census.contains(&format!(
                "plan prepared stacks: {stacks} (0 kept by the process, {stacks} from the verifier key)"
            )) && census.contains(&"plan prepared stacks found by their inputs: 0".to_string()),
            "{census:?}"
        );
    } else {
        let refused = VerifierKey::from_bytes(&v1).unwrap_err();
        assert!(refused.contains("128-bit suite"), "{refused}");
    }
    // An index naming a stack with no entry is refused at read.
    let mut dangling = elf_key.to_bytes();
    dangling[index + 4 + KEY_DIGEST_BYTES] ^= 1;
    assert!(
        VerifierKey::from_bytes(&dangling)
            .unwrap_err()
            .contains("no entry")
    );
    // An index entry whose inputs are another stack's misses and falls back:
    // the inputs digest is the only way in.
    let mut moved = VerifierKey::from_bytes(&bytes).expect("the serialized key");
    let (_, stack) = moved.inputs.pop_first().expect("an indexed stack");
    moved.inputs.insert([7u8; KEY_DIGEST_BYTES], stack);
    let (verdict, _, census) = record_with_census(|| moved.verify(elf, file, compression, false));
    assert_eq!(verdict.expect("an index miss falls back"), public_output);
    assert!(
        census.contains(&"plan prepared stacks found by their inputs: 0".to_string()),
        "{census:?}"
    );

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
    key.format = key_digest(b"another verifier format");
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A key of this build's suite with no pin: two entries of distinct roots whose every byte,
    /// the tail of a 40-byte node included, is nonzero and differs, and one index pair.
    fn sample_key() -> VerifierKey {
        let root = |seed: u8| -> Commitment {
            core::array::from_fn(|i| seed.wrapping_mul(31).wrapping_add(i as u8 + 1))
        };
        let mut entries = KeyEntries::new();
        entries.insert([1u8; KEY_DIGEST_BYTES], vec![root(1), root(2), root(3)]);
        entries.insert([2u8; KEY_DIGEST_BYTES], vec![root(4)]);
        VerifierKey {
            format: key_digest(b"format"),
            elf: key_digest(b"elf"),
            entries,
            inputs: BTreeMap::from([([9u8; KEY_DIGEST_BYTES], [2u8; KEY_DIGEST_BYTES])]),
            designb_macros: None,
            designb_tiers: None,
            designb_range_tiers: None,
            designb_rom: None,
            designb_kc_bundle: None,
        }
    }

    /// ★ A program whose prepared tables pass one proof group is refused by its size when its key is
    /// made, exactly where the packer could no longer keep them together.
    #[test]
    fn a_program_past_one_groups_cells_is_refused_by_its_size() {
        use crate::block_whir::slot_plan::SlotStream;
        let format = BlockFormat::DEFAULT;
        let config = format.chain_config(&[]);
        let groups = |decode_vars: usize, dense: usize| {
            let mut s = SlotStream::new(config.format.stack.get(), format.group_polys);
            let pages = (0..dense).map(|_| ("PAGE_W", page_w::cols::NUM_COLUMNS, page_w::NUM_VARS));
            let decode = ("DECODE", decode::cols::NUM_COLUMNS, decode_vars);
            for (id, (kind, width, vars)) in pages.chain([decode]).enumerate() {
                s.prepare(id);
                s.place(id, kind, (width, vars), false);
            }
            s.finish().len()
        };
        // 2^26 rows leave room for 512 pages. 1,024 is all that an ELF loads.
        for (decode_vars, dense) in [(15, 1), (21, 52), (25, 1_024), (26, 512)] {
            prepared_fit(decode_vars, dense, &config).expect("fits");
            assert_eq!(groups(decode_vars, dense), 1, "{decode_vars} {dense}");
        }
        for (decode_vars, dense) in [(26, 513), (27, 0)] {
            let e = prepared_fit(decode_vars, dense, &config).unwrap_err();
            assert!(e.contains("too large for one proof group"), "{e}");
            assert!(e.contains(&format!("2^{decode_vars} rows")), "{e}");
        }
        assert_eq!(groups(26, 513), 2);
        assert_eq!(decode::decode_rows((1 << 25) - 1), 1 << 25);
    }

    /// A build without design B refuses a key that pins any design B release file, by name, from both
    /// verify entries and before it reads the proof; a key that pins none is not refused for it.
    #[cfg(all(
        feature = "parallel",
        not(feature = "canon-tiers"),
        not(feature = "blake2b-320")
    ))]
    #[test]
    fn a_build_without_design_b_refuses_a_design_b_key_by_name() {
        let elf = include_bytes!("testdata/basic-program.elf");
        let bytes = include_bytes!("testdata/basic-program-levels-v58.wproof");
        let (level, file) = BlockLevelsFile::from_published(bytes, None).expect("the fixture");
        let key = || VerifierKey::new(elf);
        assert_eq!(key().check_build(), Ok(()));
        // The order: a file no verifier takes, its last proof empty. Under a key that pins nothing
        // the proof's header refuses it, the first thing a verify reads: before any release file the
        // environment names, and in every security posture. Under a pinned key the key is named, so
        // the key is asked first.
        let mut empty = BlockLevelsFile::from_published(bytes, None)
            .expect("the fixture")
            .1;
        empty.last_level.clear();
        let e = key().verify(elf, &empty, level, false).unwrap_err();
        assert!(e.contains("truncated LVLF compression header"), "{e}");
        for (what, pinned) in [
            (
                "the release macros",
                key().with_designb_macros([1; KEY_DIGEST_BYTES]),
            ),
            (
                "a tier file",
                key().with_designb_tiers([2; KEY_DIGEST_BYTES]),
            ),
            (
                "a range tier file",
                key().with_designb_range_tiers([3; KEY_DIGEST_BYTES]),
            ),
            (
                "the level-1 ROM",
                key().with_designb_rom([4; KEY_DIGEST_BYTES]),
            ),
            (
                "a K / C bundle",
                key().with_designb_kc_bundle([5; KEY_DIGEST_BYTES]),
            ),
        ] {
            let want = format!(
                "a design B verifier key (it pins {what}): this build has no design B and verifies \
                 the general format only; use the build of the release the key ships with, or a key \
                 this build makes (cli verifier-key): refused"
            );
            for file in [&file, &empty] {
                let why = pinned.verify(elf, file, level, false).unwrap_err();
                assert_eq!(why, want);
            }
            let why = pinned.verify_ethrex(elf, &file, level, false, None);
            assert_eq!(why.err(), Some(want));
        }
    }

    /// A key round-trips its roots whole at the build's node width: several
    /// distinct roots whose every byte, the tail of a 40-byte node included,
    /// is nonzero and differs, come back equal (the reader once took 32 bytes
    /// a root while the writer wrote 40), and a cut last byte is refused.
    /// Versions 2 to 7, the 128-bit suite's.
    #[cfg(not(feature = "blake2b-320"))]
    #[test]
    fn a_key_round_trips_whole_node_width_roots() {
        let key = sample_key();
        let bytes = key.to_bytes();
        assert_eq!(
            &bytes[..8],
            MAGIC,
            "a key without a macro pin stays version 2"
        );
        let back = VerifierKey::from_bytes(&bytes).expect("a written key reads back");
        assert_eq!(back.entries, key.entries);
        assert_eq!(back.inputs, key.inputs);
        assert_eq!(back.designb_macros, None);
        assert_eq!(back.to_bytes(), bytes);
        assert!(VerifierKey::from_bytes(&bytes[..bytes.len() - 1]).is_err());
        // A version-3 key: the macro pin after the ELF digest, the rest as version 2.
        let pinned = VerifierKey::from_bytes(&bytes)
            .expect("the key")
            .with_designb_macros([7u8; 32]);
        let v3 = pinned.to_bytes();
        assert_eq!(&v3[..8], MAGIC_V3);
        assert_eq!(&v3[8 + 64..8 + 96], &[7u8; 32]);
        assert_eq!(&v3[8 + 96..], &bytes[8 + 64..]);
        let back = VerifierKey::from_bytes(&v3).expect("a version-3 key reads back");
        assert_eq!(back.designb_macros(), Some([7u8; 32]));
        assert_eq!((back.entries, back.inputs), (key.entries, key.inputs));
        assert!(VerifierKey::from_bytes(&v3[..8 + 80]).is_err());
        // A version-4 key: the flags byte, the macro pin, the tier pin, the rest as version 2;
        // with no macro pin, the tier pin alone.
        let v4 = VerifierKey::from_bytes(&v3)
            .expect("the key")
            .with_designb_tiers([9u8; 32])
            .to_bytes();
        assert_eq!(&v4[..8], MAGIC_V4);
        assert_eq!(v4[8 + 64], 3);
        assert_eq!(&v4[8 + 65..8 + 97], &[7u8; 32]);
        assert_eq!(&v4[8 + 97..8 + 129], &[9u8; 32]);
        assert_eq!(&v4[8 + 129..], &bytes[8 + 64..]);
        let back = VerifierKey::from_bytes(&v4).expect("a version-4 key reads back");
        assert_eq!(back.designb_macros(), Some([7u8; 32]));
        assert_eq!(back.designb_tiers(), Some([9u8; 32]));
        assert_eq!(back.to_bytes(), v4);
        let tiers_only = VerifierKey::from_bytes(&bytes)
            .expect("the key")
            .with_designb_tiers([9u8; 32])
            .to_bytes();
        assert_eq!(tiers_only[8 + 64], 2);
        let back = VerifierKey::from_bytes(&tiers_only).expect("reads back");
        assert_eq!(
            (back.designb_macros(), back.designb_tiers()),
            (None, Some([9u8; 32]))
        );
        // A flags byte with no tier pin, or an unknown bit, is refused.
        for f in [0u8, 1, 4, 6] {
            let mut bad = tiers_only.clone();
            bad[8 + 64] = f;
            assert!(VerifierKey::from_bytes(&bad).is_err(), "flags {f}");
        }
        // A version-5 key: the range tier pin after the tier pin; a version-4 key reads no range
        // pin, and a version-5 flags byte without bit 2 is refused.
        let v5 = VerifierKey::from_bytes(&v4)
            .expect("the key")
            .with_designb_range_tiers([5u8; 32])
            .to_bytes();
        assert_eq!(&v5[..8], MAGIC_V5);
        assert_eq!(v5[8 + 64], 7);
        assert_eq!(&v5[8 + 97..8 + 129], &[9u8; 32]);
        assert_eq!(&v5[8 + 129..8 + 161], &[5u8; 32]);
        assert_eq!(&v5[8 + 161..], &bytes[8 + 64..]);
        let back = VerifierKey::from_bytes(&v5).expect("a version-5 key reads back");
        assert_eq!(
            (
                back.designb_macros(),
                back.designb_tiers(),
                back.designb_range_tiers()
            ),
            (Some([7u8; 32]), Some([9u8; 32]), Some([5u8; 32]))
        );
        assert_eq!(back.to_bytes(), v5);
        assert_eq!(
            VerifierKey::from_bytes(&v4).unwrap().designb_range_tiers(),
            None
        );
        for f in [3u8, 8, 15] {
            let mut bad = v5.clone();
            bad[8 + 64] = f;
            assert!(VerifierKey::from_bytes(&bad).is_err(), "v5 flags {f}");
        }
        // A version-6 key: the ROM pin after the range tier pin; with the ROM pin alone, the flags
        // byte is 8 and the ROM digest follows it; a version-6 flags byte without bit 3, or with
        // an unknown bit, is refused; a version-5 key reads no ROM pin.
        let v6 = VerifierKey::from_bytes(&v5)
            .expect("the key")
            .with_designb_rom([3u8; 32])
            .to_bytes();
        assert_eq!(&v6[..8], MAGIC_V6);
        assert_eq!(v6[8 + 64], 15);
        assert_eq!(&v6[8 + 129..8 + 161], &[5u8; 32]);
        assert_eq!(&v6[8 + 161..8 + 193], &[3u8; 32]);
        assert_eq!(&v6[8 + 193..], &bytes[8 + 64..]);
        let back = VerifierKey::from_bytes(&v6).expect("a version-6 key reads back");
        assert_eq!(back.designb_rom(), Some([3u8; 32]));
        assert_eq!(back.designb_range_tiers(), Some([5u8; 32]));
        assert_eq!(back.to_bytes(), v6);
        assert_eq!(VerifierKey::from_bytes(&v5).unwrap().designb_rom(), None);
        let rom_only = VerifierKey::from_bytes(&bytes)
            .expect("the key")
            .with_designb_rom([3u8; 32])
            .to_bytes();
        assert_eq!((&rom_only[..8], rom_only[8 + 64]), (&MAGIC_V6[..], 8));
        assert_eq!(&rom_only[8 + 65..8 + 97], &[3u8; 32]);
        let back = VerifierKey::from_bytes(&rom_only).expect("reads back");
        assert_eq!(
            (
                back.designb_macros(),
                back.designb_tiers(),
                back.designb_rom()
            ),
            (None, None, Some([3u8; 32]))
        );
        for f in [7u8, 16, 24] {
            let mut bad = v6.clone();
            bad[8 + 64] = f;
            assert!(VerifierKey::from_bytes(&bad).is_err(), "v6 flags {f}");
        }
        // A version-7 key: the K / C bundle pin after the ROM pin (flags bit 4); a version-7
        // flags byte without bit 4, or with an unknown bit, is refused; a version-6 key reads no
        // bundle pin (and one with bit 4 set is refused above).
        let v7 = VerifierKey::from_bytes(&v6)
            .expect("the key")
            .with_designb_kc_bundle([6u8; 32])
            .to_bytes();
        assert_eq!(&v7[..8], MAGIC_V7);
        assert_eq!(v7[8 + 64], 31);
        assert_eq!(&v7[8 + 161..8 + 193], &[3u8; 32]);
        assert_eq!(&v7[8 + 193..8 + 225], &[6u8; 32]);
        assert_eq!(&v7[8 + 225..], &bytes[8 + 64..]);
        let back = VerifierKey::from_bytes(&v7).expect("a version-7 key reads back");
        assert_eq!(
            (back.designb_rom(), back.designb_kc_bundle()),
            (Some([3u8; 32]), Some([6u8; 32]))
        );
        assert_eq!(back.to_bytes(), v7);
        assert_eq!(
            VerifierKey::from_bytes(&v6).unwrap().designb_kc_bundle(),
            None
        );
        for f in [15u8, 32, 47] {
            let mut bad = v7.clone();
            bad[8 + 64] = f;
            assert!(VerifierKey::from_bytes(&bad).is_err(), "v7 flags {f}");
        }
        // A version-6 key relabelled version 7 (its flags byte lacks bit 4): refused.
        let mut mix = v6.clone();
        mix[..8].copy_from_slice(MAGIC_V7);
        assert!(
            VerifierKey::from_bytes(&mix).is_err(),
            "a v6 body under the v7 magic"
        );
    }

    /// The 128-bit verifier reads versions 1 to 7 alone: a version-8 key is refused by its suite's
    /// name, the 160-bit suite's, the reserved 128-bit tag's or an unknown one, before one of its
    /// digests is read.
    #[cfg(not(feature = "blake2b-320"))]
    #[test]
    fn a_128_verifier_refuses_a_version_8_key_by_its_suite() {
        let body = sample_key().to_bytes();
        for (suite, width, words) in [
            (
                SUITE_160,
                40u8,
                "the 160-bit suite (40-byte BLAKE2b-320 digests)",
            ),
            (SUITE_160, 32, "the 160-bit suite"),
            (SUITE_128, 32, "versions 1 to 7"),
            (0x07, 32, "an unknown suite 0x07"),
        ] {
            let mut v8 = MAGIC_V8.to_vec();
            v8.extend_from_slice(&[suite, width]);
            v8.extend_from_slice(&body[MAGIC.len()..]);
            let e = VerifierKey::from_bytes(&v8).unwrap_err();
            assert!(e.contains(words) && e.ends_with("refused"), "{e}");
        }
    }

    /// Every pin a 160-bit key may hold, each its own value.
    #[cfg(feature = "blake2b-320")]
    fn pinned_160() -> VerifierKey {
        sample_key()
            .with_designb_macros([0x11; KEY_DIGEST_BYTES])
            .with_designb_tiers([0x22; KEY_DIGEST_BYTES])
            .with_designb_range_tiers([0x33; KEY_DIGEST_BYTES])
            .with_designb_rom([0x44; KEY_DIGEST_BYTES])
            .with_designb_kc_bundle([0x55; KEY_DIGEST_BYTES])
    }

    /// Where a 160-bit key's flags byte lies: after the magic, the suite and width bytes and the
    /// format and ELF digests.
    #[cfg(feature = "blake2b-320")]
    const FLAGS_160: usize = 8 + 2 + 2 * KEY_DIGEST_BYTES;

    /// A 160-bit build writes version 8 of its suite, every digest 40 bytes (BLAKE2b-320): the
    /// suite and width bytes, the format and ELF digests, the flags byte, each flagged pin in
    /// version 7's order, the index and the entries; it reads back to the same key and bytes.
    #[cfg(feature = "blake2b-320")]
    #[test]
    fn a_160_key_names_its_suite_and_round_trips_its_pins() {
        use digest::Digest;
        assert_eq!(KEY_DIGEST_BYTES, 40);
        let want: [u8; 40] = crypto::hash::blake2b::Blake2b320::digest(b"some ELF").into();
        assert_eq!(VerifierKey::new(b"some ELF").elf_digest(), want);
        assert_eq!(key_digest(b"some ELF"), want);
        let key = sample_key();
        let bytes = key.to_bytes();
        assert_eq!(&bytes[..8], MAGIC_V8);
        assert_eq!((bytes[8], bytes[9]), (SUITE_160, 40));
        assert_eq!(&bytes[10..50], &key.format);
        assert_eq!(&bytes[50..90], &key.elf);
        assert_eq!(bytes[FLAGS_160], 0, "no pin");
        assert_eq!(FLAGS_160 + 1, unpinned_index_at());
        let back = VerifierKey::from_bytes(&bytes).expect("a written key reads back");
        assert_eq!((&back.entries, &back.inputs), (&key.entries, &key.inputs));
        assert_eq!(back.to_bytes(), bytes);
        assert!(VerifierKey::from_bytes(&bytes[..bytes.len() - 1]).is_err());
        let pinned = pinned_160();
        let p = pinned.to_bytes();
        assert_eq!(p[FLAGS_160], 31);
        for (i, b) in [0x11u8, 0x22, 0x33, 0x44, 0x55].into_iter().enumerate() {
            let at = FLAGS_160 + 1 + 40 * i;
            assert_eq!(&p[at..at + 40], &[b; 40]);
        }
        assert_eq!(&p[FLAGS_160 + 1 + 200..], &bytes[FLAGS_160 + 1..]);
        let back = VerifierKey::from_bytes(&p).expect("a pinned key reads back");
        assert_eq!(
            (
                back.designb_macros(),
                back.designb_tiers(),
                back.designb_range_tiers(),
                back.designb_rom(),
                back.designb_kc_bundle()
            ),
            (
                Some([0x11; 40]),
                Some([0x22; 40]),
                Some([0x33; 40]),
                Some([0x44; 40]),
                Some([0x55; 40])
            )
        );
        assert_eq!(back.to_bytes(), p);
        // One pin alone: its bit, its digest after the flags byte.
        let kc = sample_key().with_designb_kc_bundle([0x55; 40]).to_bytes();
        assert_eq!(kc[FLAGS_160], 16);
        assert_eq!(&kc[FLAGS_160 + 1..FLAGS_160 + 41], &[0x55; 40]);
        // An unknown flags bit is refused.
        for f in [32u8, 64, 128, 0xff] {
            let mut bad = p.clone();
            bad[FLAGS_160] = f;
            assert!(VerifierKey::from_bytes(&bad).is_err(), "flags {f:#x}");
        }
        // The ELF check holds the key's ELF digest to the BLAKE2b-320 of the ELF given.
        let elf_key = VerifierKey::new(b"some ELF");
        elf_key.check(b"some ELF").expect("its own ELF");
        assert!(
            elf_key
                .check(b"another ELF")
                .unwrap_err()
                .contains("ELF digest")
        );
    }

    /// A 160-bit verifier refuses by name, at read and so before any pin is compared: a 128-bit
    /// key (versions 1 to 7, whatever follows the magic), a version-8 key of another suite, a
    /// suite whose width byte is not its digests' width, a truncated pin, and 32-byte digests under
    /// the 160-bit header (as a 128-bit key's, with the width byte 40 or 32).
    #[cfg(feature = "blake2b-320")]
    #[test]
    fn a_160_verifier_refuses_every_mismatched_key_by_name() {
        let p = pinned_160().to_bytes();
        for (i, magic) in [
            MAGIC_V1, MAGIC, MAGIC_V3, MAGIC_V4, MAGIC_V5, MAGIC_V6, MAGIC_V7,
        ]
        .into_iter()
        .enumerate()
        {
            let mut k = magic.to_vec();
            k.extend_from_slice(&p[8..]);
            let e = VerifierKey::from_bytes(&k).unwrap_err();
            assert!(
                e.contains("the 128-bit suite (32-byte BLAKE3 digests)")
                    && e.contains(&format!("(version {})", i + 1))
                    && e.contains("under this verifier of the 160-bit suite")
                    && e.ends_with("refused"),
                "{e}"
            );
        }
        for (suite, words) in [
            (SUITE_128, "the 128-bit suite"),
            (0x00, "an unknown suite 0x00"),
            (0x03, "an unknown suite 0x03"),
            (0xff, "an unknown suite 0xff"),
        ] {
            let mut k = p.clone();
            k[8] = suite;
            let e = VerifierKey::from_bytes(&k).unwrap_err();
            assert!(
                e.contains(words) && e.contains("under this verifier of the 160-bit suite"),
                "{e}"
            );
        }
        for width in [0u8, 32, 39, 41, 64] {
            let mut k = p.clone();
            k[9] = width;
            let e = VerifierKey::from_bytes(&k).unwrap_err();
            assert!(
                e.contains(&format!("with {width}-byte digests (the suite's are 40)")),
                "{e}"
            );
        }
        // A truncated pin: 8 bytes cut out of one pin, the rest kept.
        for i in 0..5 {
            let at = FLAGS_160 + 1 + 40 * i;
            let mut k = p.clone();
            k.drain(at + 16..at + 24);
            assert!(
                VerifierKey::from_bytes(&k).is_err(),
                "pin {i} cut to 32 bytes"
            );
        }
        // Every header digest and pin 32 bytes wide (a 128-bit key's widths) under the 160 header.
        let narrow = |width: u8| {
            let mut k = p[..FLAGS_160 + 1].to_vec();
            k[9] = width;
            k.drain(50..58);
            k.drain(10..18);
            for i in 0..5 {
                let at = FLAGS_160 + 1 + 40 * i;
                k.extend_from_slice(&p[at..at + 32]);
            }
            k.extend_from_slice(&p[FLAGS_160 + 1 + 200..]);
            k
        };
        assert!(VerifierKey::from_bytes(&narrow(40)).is_err());
        assert!(
            VerifierKey::from_bytes(&narrow(32))
                .unwrap_err()
                .contains("32-byte digests")
        );
    }

    /// Every input of a prepared stack's columns moves its inputs digest:
    /// the ELF, the tag, the config, the shapes, the table order and kinds, and each
    /// page's base, privacy and bytes. A key hit is then a hit on the same
    /// columns.
    #[test]
    fn the_stack_inputs_digest_reads_every_input() {
        let elf = [5u8; multilinear::whir_hash::WHIR_DIGEST_BYTES];
        let tag = block_format_tag(&BlockFormat::DEFAULT);
        let config = BlockFormat::DEFAULT.chain_config(&[]);
        let page = PageConfig::with_data(0x1000, vec![1, 2, 3]);
        let other = PageConfig::with_data(0x2000, vec![4]);
        let shapes = [(4, 12), (4, 12), (5, 20)];
        let of = |tag: &[u8], config, shapes: &[(usize, usize)], pages: &[Option<&PageConfig>]| {
            stack_inputs_digest(&elf, tag, config, shapes, pages.iter().copied())
        };
        let base = of(&tag, &config, &shapes, &[Some(&page), Some(&other), None]);
        assert_eq!(
            base,
            of(&tag, &config, &shapes, &[Some(&page), Some(&other), None])
        );
        let mut changed = Vec::new();
        changed.push(stack_inputs_digest(
            &[6u8; multilinear::whir_hash::WHIR_DIGEST_BYTES],
            &tag,
            &config,
            &shapes,
            [Some(&page), Some(&other), None],
        ));
        changed.push(of(
            b"another tag",
            &config,
            &shapes,
            &[Some(&page), Some(&other), None],
        ));
        let mut config2 = config;
        config2.log_blowup += 1;
        changed.push(of(
            &tag,
            &config2,
            &shapes,
            &[Some(&page), Some(&other), None],
        ));
        changed.push(of(
            &tag,
            &config,
            &[(4, 12), (4, 12), (5, 21)],
            &[Some(&page), Some(&other), None],
        ));
        changed.push(of(
            &tag,
            &config,
            &shapes,
            &[Some(&other), Some(&page), None],
        ));
        changed.push(of(
            &tag,
            &config,
            &shapes,
            &[None, Some(&page), Some(&other)],
        ));
        changed.push(of(&tag, &config, &shapes, &[Some(&page), None]));
        let mut moved = page.clone();
        moved.page_base += 0x1000;
        changed.push(of(
            &tag,
            &config,
            &shapes,
            &[Some(&moved), Some(&other), None],
        ));
        let mut private = page.clone();
        private.is_private_input = true;
        changed.push(of(
            &tag,
            &config,
            &shapes,
            &[Some(&private), Some(&other), None],
        ));
        let mut byte = page.clone();
        byte.init_values.as_mut().unwrap()[1] ^= 1;
        changed.push(of(
            &tag,
            &config,
            &shapes,
            &[Some(&byte), Some(&other), None],
        ));
        let zero = PageConfig::zero_init(0x1000);
        changed.push(of(
            &tag,
            &config,
            &shapes,
            &[Some(&zero), Some(&other), None],
        ));
        for (k, digest) in changed.iter().enumerate() {
            assert_ne!(*digest, base, "change {k} kept the digest");
        }
    }

    const FIXTURES: [(&str, &[u8]); 2] = [
        (
            "basic-program",
            include_bytes!("testdata/basic-program.elf"),
        ),
        (
            "poc_rodata_commit",
            include_bytes!("testdata/poc_rodata_commit.elf"),
        ),
    ];

    /// The pinned `inputs digest -> column digest` pairs of two fixture
    /// ELFs' canonical stacks (DECODE alone: their pages are sparse) and of a
    /// stack with two dense pages beside a fixture's DECODE, under a fixed
    /// tag and config (so the pins do not depend on the security posture).
    const PINNED: [&str; 3] = [
        "basic-program: 7ddb741fe34963a8302a4a852c22ae336bc39df1139d89d99aba55241660a359 -> \
         1b1cf39291874d52395c1d3e7fac5d0dd629c39bf5f596ee0ed3d96f2548d613",
        "poc_rodata_commit: b89515366b1c60fbcf21e02d9f3a37c0ee7b70e35483de6e9443a326a0b5854b -> \
         89377acab95d7c712893f5301a2b14aec4983b66ca11d2186410692f019dcbae",
        "dense pages + basic-program DECODE: \
         799ee47672bd1bc3e2cf70b7848fc2421b68f1b1c87aa9cbc7ef45220ed70276 -> \
         a272a2a70cd573ded0aef598fe0e2c3cc2cd90bb2bdd4d51876bb2bf01c2e41d",
    ];

    /// A key entry is found by its inputs, so a change to how the prepared
    /// columns are built from those inputs (DECODE, the ELF pages, the stack
    /// layout) would let a key written by an older build keep hitting with
    /// the old columns' roots. Pin real column digests: such a change reds
    /// here, and its fix is to bump the inputs digest's domain word. The
    /// 128-bit suite's digests: the column builders are the same under
    /// `blake2b-320`, where only the key's hash (and the ELF's transcript
    /// digest) differ.
    #[cfg(not(feature = "blake2b-320"))]
    #[test]
    fn the_prepared_columns_of_a_fixture_elf_are_pinned() {
        let config = ChainConfig {
            log_blowup: 1,
            log_folding: 4,
            num_queries: 1,
            grind: multilinear::whir_chain::GrindBits::uniform(0),
            format: multilinear::whir_chain::ChainFormat::DEFAULT,
        };
        let pairs: Vec<String> = FIXTURES
            .iter()
            .map(|(name, elf)| {
                let stacks = canonical_stacks(elf, b"pinned tag", &config).expect("fixture stacks");
                let pairs: Vec<_> = stacks
                    .iter()
                    .map(|(inputs, digest, _)| {
                        format!("{} -> {}", key_hex(inputs), key_hex(digest))
                    })
                    .collect();
                format!("{name}: {}", pairs.join(", "))
            })
            .chain(std::iter::once({
                let program = Elf::load(FIXTURES[0].1).expect("fixture ELF");
                let instructions = decode::instructions_from_elf(&program).expect("DECODE");
                let bytes: Vec<u8> = (0..4096u32).map(|i| (i * 37 + 11) as u8).collect();
                let pages = [
                    PageConfig::with_data(0x1_0000, bytes.clone()),
                    PageConfig::with_data(0x5_0000, bytes[..1000].to_vec()),
                ];
                let (inputs, digest, _) = prepared_stack(
                    &[9; multilinear::whir_hash::WHIR_DIGEST_BYTES],
                    b"pinned tag",
                    &config,
                    prepared_tables(&[&pages[0], &pages[1]], &instructions),
                )
                .expect("the dense stack");
                format!(
                    "dense pages + basic-program DECODE: {} -> {}",
                    key_hex(&inputs),
                    key_hex(&digest)
                )
            }))
            .collect();
        assert_eq!(
            pairs, PINNED,
            "the prepared columns of a fixed ELF moved: bump the domain word in \
             `stack_inputs_digest` (whir_block.rs) so keys written by older builds \
             miss, then re-pin"
        );
    }

    /// Two distinct index destinations in one key: each inputs digest finds
    /// its own entry's roots, as committed independently from its own ELF.
    #[test]
    fn each_inputs_digest_finds_its_own_entry() {
        let keys: Vec<_> = FIXTURES
            .iter()
            .map(|(_, elf)| VerifierKey::from_elf(elf).expect("fixture key"))
            .collect();
        let mut both = VerifierKey::new(FIXTURES[0].1);
        for key in &keys {
            both.entries.extend(key.entries.clone());
            both.inputs.extend(key.inputs.clone());
        }
        let both = VerifierKey::from_bytes(&both.to_bytes()).expect("the merged key reads");
        let destinations: std::collections::BTreeSet<_> = both.inputs.values().collect();
        assert!(destinations.len() >= 2, "{destinations:?}");
        let mut checked = 0;
        for key in &keys {
            for (inputs, stack) in &key.inputs {
                let found = both.roots_by_inputs(inputs).expect("an indexed stack");
                assert_eq!(found, key.entries[stack].as_slice());
                checked += 1;
            }
        }
        assert_eq!(checked, both.inputs.len());
        let first = keys[0].entries.values().next().unwrap();
        let second = keys[1].entries.values().next().unwrap();
        assert_ne!(first, second, "the two fixtures share roots");
        assert!(both.roots_by_inputs(&[7; KEY_DIGEST_BYTES]).is_none());
    }

    /// A key that holds some of the ELF's stacks, each right, is refused as an older build's; one with
    /// another root, another inputs digest or no stack at all is refused as not the ELF's.
    #[test]
    fn a_key_short_of_the_elfs_stacks_is_refused_as_an_older_builds() {
        let digest = |n: u8| [n; KEY_DIGEST_BYTES];
        let key = |stacks: &[(u8, u8, u8)]| {
            let mut key = VerifierKey::new(b"an ELF");
            for &(inputs, stack, root) in stacks {
                let roots: Vec<Commitment> = vec![core::array::from_fn(|_| root)];
                key.insert_by_inputs(&digest(inputs), &digest(stack), roots)
                    .expect("a stack of its own");
            }
            key
        };
        let elf = key(&[(1, 2, 3), (4, 5, 6)]);
        elf.same_stacks(&key(&[(4, 5, 6), (1, 2, 3)]))
            .expect("its own");
        let said = |given: &[(u8, u8, u8)]| elf.same_stacks(&key(given)).unwrap_err();
        for one in [(1, 2, 3), (4, 5, 6)] {
            let e = said(&[one]);
            assert!(
                e.contains("1 of the ELF's 2") && e.contains("older build: make it again"),
                "{e}"
            );
        }
        let others: [&[_]; 4] = [
            &[(1, 2, 7)],
            &[(7, 2, 3)],
            &[(1, 2, 3), (4, 5, 6), (7, 8, 9)],
            &[],
        ];
        for given in others {
            let e = said(given);
            assert!(e.contains("are not the ELF's"), "{given:?}: {e}");
        }
    }

    /// N1 (D-ROUTE2-FIXED-ADMISSION section 3, the key miss): a key built from the ELF ALONE
    /// (`CENSUS_ELF`) holds two entries, its one set of dense pages in two orders, and finds each
    /// census proof's (`CENSUS_FILES`) prepared stack by its inputs (no column built, no host commit),
    /// and the keyed verifier accepts. Prints
    /// `N1KEY` with the warm median of the plan's `plan base fixed columns` part (`N1_ITERS` runs).
    #[test]
    #[ignore = "N1: needs CENSUS_ELF + CENSUS_FILES; verifies census proofs; box CPU"]
    fn an_elf_only_key_finds_the_census_stacks_by_their_inputs() {
        use super::super::verify_stamps::record_with_census;
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let iters: usize = std::env::var("N1_ITERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(5);
        let key = VerifierKey::from_elf(&elf).expect("the ELF key");
        let key = VerifierKey::from_bytes(&key.to_bytes()).expect("the serialized key");
        assert_eq!(key.stack_count(), 2, "one set of pages in two orders");
        println!(
            "N1KEY key: {} entries, {} inputs, {} B",
            key.stack_count(),
            key.inputs.len(),
            key.to_bytes().len()
        );
        for path in std::env::var("CENSUS_FILES")
            .expect("CENSUS_FILES")
            .split(':')
        {
            let bytes = std::fs::read(path).expect("proof");
            let (compression, file) =
                BlockLevelsFile::from_published(&bytes, None).expect("a block proof");
            let mut fixed = Vec::new();
            for it in 0..iters {
                let (verdict, stamps, census) =
                    record_with_census(|| key.verify(&elf, &file, compression, false));
                verdict.unwrap_or_else(|e| panic!("{path}: the keyed verifier accepts: {e}"));
                assert!(
                    census.contains(&"plan prepared stacks found by their inputs: 1".to_string()),
                    "{path}: found by inputs: {census:?}"
                );
                let part = stamps
                    .iter()
                    .find(|s| s.step == "plan base fixed columns")
                    .map(|s| s.secs)
                    .expect("the plan's base fixed columns part");
                if it > 0 || iters == 1 {
                    fixed.push(part);
                }
            }
            fixed.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!(
                "N1KEY {path}: found by inputs 1; plan base fixed columns warm median {:.4} s (n {})",
                fixed[fixed.len() / 2],
                fixed.len()
            );
        }
    }
}
