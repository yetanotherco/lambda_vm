//! Closing chain piece 5 (design D-ROUTE2-FIXED-ADMISSION 1.1, closing design 8): route 2's
//! fixed-key entry, its file and its load checks.
//!
//! One entry per (ELF, format, compression, tuple). It holds what the fixed-key verifier reads
//! instead of the statement's AIRs and the level derivation:
//! - the verifier format: [`block_format_tag`] AND the FULL [`BlockFormat`] as its `Debug` text
//!   (audit pin N4-5: the tag omits the KECCAK_RND and ECDAS forms, `format.rs:693`; the text
//!   names every field, the precedent of `verifier_key::verifier_format`);
//! - the ELF digest, the options' text and the compression code;
//! - the ELF frame (1.1 (a)): DECODE's log height and preprocessed count, the genesis pages;
//! - the kind templates (1.1 (b)), one a record kind, sorted by name, and their digest;
//! - the tuple entry (1.1 (c)): the tuple, the level count, the prepared stack's inputs digest and
//!   roots, the carried-root count a group, the provenance record (D-f);
//! - the last level: its IDENTITY digest (`WlfmArtifacts::program_id`) and its section, the
//!   program and levers the verifier re-derives the artifacts from at load (lead's ruling (b),
//!   12-13: no stored columns; the builder, piece 6, writes the section, and the loader refuses
//!   an entry whose re-derived identity is not the recorded one, [`FixedKeyEntry::check_last_identity`]).
//!
//! Every field is a verifier-side constant of the entry, never read from a proof. Load refuses an
//! entry whose format (tag or full text), ELF or compression is not the verifier's, and an entry
//! whose kinds digest is not its kinds' ([`FixedKeyEntry::load`]). The encoding is canonical:
//! [`FixedKeyEntry::to_bytes`] of a read entry gives the bytes read.
#![allow(
    dead_code,
    reason = "route-2 PoC: items kept for the staged pieces and their tests"
)]

use crate::block_whir::{BlockFormat, block_format_tag};
use crate::lfm::last_level::ProofCompression;
use crate::lfm::route2_admit::KindTemplate;
use crate::lfm::wire::Reader;

/// The entry file's magic.
pub(crate) const KEY_MAGIC: &[u8; 4] = b"R2FK";
/// The entry file's version. 2: the ELF frame's page list is the ELF's own pages only. 3: the kind
/// records are every kind the format can produce, from the canonical AIRs (not S0's present kinds).
/// 4: a walk group closed below four polynomials is class W (W's opening envelope at 1..=4
/// polynomials; W's caps unchanged), not F: the tuples and programs move. 5: the fixed chain's
/// depth rule (D-ROUTE2-DEPTH3-GUARD). 6: a closing level commits its instruction prefix once, in
/// the closing stack only (F4): its groups' stacks, cut and identity move, so every entry's level
/// programs and recorded identities move. 7: the fixed chain's levels from 3 on cut their lean
/// tables with tail 2^16 (`levels::chain_lean_tail`): the last level's tables, identity and depth
/// guard bound move, so every entry's last identity (and level 3's, at depth 4) moves.
/// 8: the 160-bit suite's entries ([`KEY_SUITE`]): protocol nodes (the ELF digest, prepared and
/// closing roots, S0's id, the level and last identities) at the suite's 40-byte width, and the
/// suite's name after the version. The 128-bit suite's entries stay version 7 byte for byte.
/// 9 (160-bit suite only): the entry's profile byte after the tuple (D-160-R2-COVERAGE piece 2:
/// tight or overflow; [`crate::lfm::route2_routing::R2Profile`]), and PAGE_Z's 26 slots move every
/// program.
/// 9 (lane 125, a separate branch): the 160-bit suite's entries state the shape of the level below
/// the last ([`PrevShape`]), so a verifier builds the last level's columns from it alone, with no
/// derivation of the chain below.
/// 10 (160-bit suite only, the integration of the two 9s): the profile byte after the tuple AND the
/// stated level below the last with the chain-code stamp; an entry of either 9 is refused by its
/// version.
/// 9 (128-bit suite, route 2 pair, lane 116 piece 3) / 11 (160-bit suite, the pair merged onto 10):
/// level 1 absorbs every group's commit-time label from descriptor v5's LABEL record (descriptor
/// version 7), so one program serves every two-machine split of a tuple: every level-1 program and
/// identity moves.
/// 12 (128-bit suite): suite tag, expanded typed slots and routes, profiles and a stamped level
/// shape.
/// 21-25 (128-bit suite) / 26-30 (160-bit suite), every entry kind at once: design B's emitters
/// (the stacked opening's weight as a prefix tree, the emitter's one-output selects) move every
/// level program and recorded identity of every entry. The kinds' earlier versions (128: 12, 16,
/// 17, 18, 20; 160: 11, 13, 14, 15, 19) are refused by their version.
#[cfg(not(feature = "blake2b-320"))]
pub(crate) const KEY_VERSION: u8 = 21;
#[cfg(feature = "blake2b-320")]
pub(crate) const KEY_VERSION: u8 = 26;
/// A committed terminal shape with a joint prefix opening.
const COMMITTED_KEY_VERSION: u8 = if cfg!(feature = "blake2b-320") {
    27
} else {
    22
};
/// The evaluated ceiling entry keeps its original format.
const EVALUATED_CEILING_KEY_VERSION: u8 = if cfg!(feature = "blake2b-320") {
    28
} else {
    23
};
/// The ceiling entry version with joint committed finals.
const CEILING_KEY_VERSION: u8 = if cfg!(feature = "blake2b-320") {
    29
} else {
    24
};
/// A committed fixed join with the original, ordered group partition.
const GIANT_KEY_VERSION: u8 = if cfg!(feature = "blake2b-320") {
    30
} else {
    25
};
const CEILING_FLAG: u8 = 1;
const COMMITTED_FLAG: u8 = 2;
/// The other suite's entry version: an entry of that version is refused by the suite's name, before
/// anything else is parsed.
#[cfg(not(feature = "blake2b-320"))]
const OTHER_SUITE: (&[u8], &str) = (&[26, 27, 28, 29, 30], "160-bit (BLAKE2b-320, quartic)");
#[cfg(feature = "blake2b-320")]
const OTHER_SUITE: (&[u8], &str) = (&[21, 22, 23, 24, 25], "128-bit (BLAKE3, cubic)");
/// The suite an entry belongs to, written after the version and compared during parsing.
#[cfg(not(feature = "blake2b-320"))]
pub(crate) const KEY_SUITE: &[u8] = b"lambda-vm/route2-fixed-key/suite/32-byte-nodes\0";
#[cfg(feature = "blake2b-320")]
pub(crate) const KEY_SUITE: &[u8] =
    b"lambda-vm/route2-fixed-key/suite/blake2b-320/ext4/security-160\0";

/// A protocol node of the entry: the suite's commitment width ([`NODE_BYTES`]).
pub(crate) type Node = multilinear::whir_commit::Commitment;
/// [`Node`]'s width: 32 bytes under BLAKE3, 40 under `blake2b-320`.
const NODE_BYTES: usize = multilinear::whir_hash::WHIR_DIGEST_BYTES;
/// The kinds digest's domain word.
const KINDS_DOMAIN: &[u8] = b"lambda-vm/route2-fixed-key/kinds/v1\0";

const MAX_TEXT: usize = 1 << 16;
const MAX_KINDS: usize = 256;
const MAX_PAGES: usize = 1 << 16;
const MAX_ROOTS: usize = 1 << 16;
const MAX_LEVELS: usize = 16;
const MAX_GROUPS: usize = crate::block_whir::BLOCK_MAX_GROUPS;

/// One ELF genesis page as the frame reads it: its base, whether it is a private-input page, its
/// count of nonzero entries and a digest of its config (the contents stay out of the per-proof
/// path, design section 3).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FramePage {
    pub base: u64,
    pub private: bool,
    pub nonzero: u32,
    pub config: [u8; 32],
}

/// What the frame takes from the ELF (1.1 (a)).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ElfFrame {
    pub decode_log: u8,
    pub decode_prep: u32,
    pub pages: Vec<FramePage>,
}

/// One record kind's template (1.1 (b)): [`KindTemplate`] plus the two facts the frame checks
/// read (whether it receives on a local bus; its preprocessed count).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct KindRecord {
    pub kind: String,
    pub tmpl: KindTemplate,
    pub receives_local: bool,
    pub prep: u32,
}

/// One level of the chain: its id and its closing roots (D-f's provenance).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LevelRecord {
    pub id: Node,
    pub roots: Vec<Node>,
}

/// D-f's provenance record: the statement S0 the entry was built from, the builder, level 1's
/// identity and each level's id and roots. At load (final reviews L3 / L1): `s0_id`, `levels` and
/// `level1_program` are compared with the re-derivation; `block` and `builder` are UNAUTHENTICATED
/// labels for people (any value loads; the verifier never reads them).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Provenance {
    pub s0_id: Node,
    /// Unauthenticated label: the block S0 came from, as the builder said.
    pub block: u64,
    /// Unauthenticated label: who built the entry, as the builder said.
    pub builder: Vec<u8>,
    /// Level 1's identity (`levels[0].id`), compared at load.
    pub level1_program: Node,
    pub levels: Vec<LevelRecord>,
}

/// Route 2's fixed-key entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FixedKeyEntry {
    pub format_tag: Vec<u8>,
    pub format_full: Vec<u8>,
    pub options: Vec<u8>,
    pub elf_digest: Node,
    pub compression: ProofCompression,
    pub tuple: [u8; 6],
    /// Piece 2: the tuple's entry profile (written from version 9, the 160-bit suite; the 128-bit
    /// suite's entries are tight and carry no byte).
    pub profile: crate::lfm::route2_routing::R2Profile,
    /// Admit statements within this tuple using the ceiling program.
    /// Boundaries of a fixed join's contiguous leaves, including zero and the group count.
    pub leaf_cuts: Vec<usize>,
    pub ceiling: bool,
    pub frame: ElfFrame,
    /// Sorted by kind, unique.
    pub kinds: Vec<KindRecord>,
    pub level_count: u8,
    /// v1 (the oracle): the prepared stack's inputs digest, page bytes hashed.
    pub inputs_digest: [u8; 32],
    /// v2 (piece 7's per-proof compare): the stack's digest over its shapes and page list, no page
    /// byte ([`statement_stacks_v2`]).
    pub stack_v2: [u8; 32],
    pub prepared_roots: Vec<Node>,
    pub carried_roots: Vec<u32>,
    pub provenance: Provenance,
    /// The last level's identity digest, recomputed after the re-derivation at load.
    pub last_id: Node,
    /// The last level's program and levers (piece 6 writes and reads it).
    pub last_level: Vec<u8>,
    /// The predecessor shape for an evaluated final. The keyed loader uses it to re-derive
    /// the final level ([`PrevShape::last_artifacts`]).
    pub prev_shape: Option<PrevShape>,
    /// Shape of the final level in the committed format.
    pub last_shape: Option<LastShape>,
    /// The writing build's chain-code stamp ([`chain_code`]). A keyed load requires a stamp match.
    pub chain_code: [u8; 32],
}

/// Lane 125 (review F1): this build's chain-code stamp, a BLAKE3 digest of the source that defines
/// the fixed chain (`prover/build.rs`).
pub(crate) fn chain_code() -> [u8; 32] {
    let hex = env!("LAMBDA_VM_CHAIN_CODE").as_bytes();
    let mut out = [0u8; 32];
    for (i, o) in out.iter_mut().enumerate() {
        let d = |c: u8| (c as char).to_digit(16).expect("a hex stamp") as u8;
        *o = d(hex[2 * i]) << 4 | d(hex[2 * i + 1]);
    }
    out
}

/// Lane 125 (review R-160-FV-FINAL, Fable L1): environment words that may move the fixed chain
/// (the format's `LAMBDA_VM_ZF_*` words, the last level's `LAMBDA_VM_LAST_LEVEL_*`, the levels'
/// and W-LFM knobs `LAMBDA_VM_LEVELS_*` / `LAMBDA_VM_WLFM_*`, the PoC words `ZF_R2_*` / `ZF_POC_*`,
/// and `DEFAULT_BLOCK_CHILD`). The stamp cannot fold the environment: with any of them set, the
/// keyed load is not taken (the derivation compares every field instead) and no key is built.
/// `LAMBDA_VM_COMPRESSION` is not one: the fixed verifier's profile is its flag or the entry's,
/// never the environment (route2_fixed `fixed_entry_compression`).
pub(crate) const CHAIN_ENV_PREFIXES: &[&str] = &[
    "LAMBDA_VM_ZF_",
    "LAMBDA_VM_LAST_LEVEL_",
    "LAMBDA_VM_LEVELS_",
    "LAMBDA_VM_WLFM_",
    "ZF_R2_",
    "ZF_POC_",
    "DEFAULT_BLOCK_CHILD",
];

/// The set (nonempty) environment words of [`CHAIN_ENV_PREFIXES`], sorted.
pub(crate) fn chain_env_words() -> Vec<String> {
    let mut v: Vec<String> = std::env::vars_os()
        .filter_map(|(k, val)| {
            let k = k.to_str()?.to_string();
            (!val.is_empty() && CHAIN_ENV_PREFIXES.iter().any(|p| k.starts_with(p))).then_some(k)
        })
        .collect();
    v.sort();
    v
}

/// Lane 125 (review R-160-FV-FINAL, Astra F5): the most bytes a fixed-key entry file may have
/// (real entries are 6-7 KB); a reader refuses a longer file before reading it whole.
pub const MAX_KEY_FILE_BYTES: u64 = 64 << 10;

/// The tuple as a manifest name stem: `K-C-W-E-F-P`.
pub(crate) fn tuple_name(t: &[u8; 6]) -> String {
    t.iter().map(u8::to_string).collect::<Vec<_>>().join("-")
}

/// ★ Lane 125 (reviews R-160-FV-FINAL Fable M1, R-160-C5W3 K1): the entry file `entry` is one a
/// key manifest publishes. The manifest is `sha256sum` output, one line per entry,
/// `<sha256 hex>  <name>` (a `*` before the name is allowed; blank lines and lines starting with
/// `#` are skipped). The entry is accepted exactly when its sha256 is one of the manifest's
/// digests. The names are advisory (`K-C-W-E-F-P.r2fk` by convention): one tuple may have several
/// entries (a tight and an overflow profile, other compressions or builds), and the entry's own
/// bytes carry its tuple, profile, compression, ELF digest and chain-code stamp, which the load
/// checks. A line that is not `<64 hex digits> <name>` is refused, and so is an entry whose
/// digest no line lists.
pub(crate) fn check_key_manifest(entry: &[u8], manifest: &str) -> Result<(), String> {
    use sha2::Digest;
    let want: String = sha2::Sha256::digest(entry)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let mut listed = false;
    for line in manifest.lines() {
        let line = line.trim_end();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (hex, rest) = line
            .split_once(char::is_whitespace)
            .ok_or_else(|| format!("key manifest: a line with no name: {line:?}"))?;
        if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) || rest.trim().is_empty()
        {
            return Err(format!("key manifest: not a sha256sum line: {line:?}"));
        }
        listed |= hex.eq_ignore_ascii_case(&want);
    }
    if listed {
        Ok(())
    } else {
        let tuple = FixedKeyEntry::from_bytes(entry)
            .map(|e| tuple_name(&e.tuple))
            .unwrap_or_else(|_| "?".into());
        Err(format!(
            "key manifest: the entry (tuple {tuple}, sha256 {want}) is not listed"
        ))
    }
}

/// Lane 125 (review R-160-C5W3 K5): the most bytes a key manifest file may have (one 70-byte line
/// an entry: a few thousand entries); a reader refuses a longer file before reading it whole.
pub const MAX_KEY_MANIFEST_BYTES: u64 = 1 << 20;

/// Lane 125 (review F3): the most tables a stated level may have. The fixed chain's closing levels
/// below the last have 17-73 (MEASURED on the named blocks); a hand-made key stating more is
/// refused before any program is emitted.
pub(crate) const MAX_STATED_TABLES: usize = 512;

/// ★ Lane 125: the stated shape of the fixed chain's level below the last (a closing level): each
/// LFM chip's table rows, the lean tables' chunks (rounds, heads, muxes, caps, cap reads, B2L
/// rounds, B2L heads), its chains' round form, and what its parent's leg reads beside it (the
/// public word count, the cap check). With the verifier's own levers and the provenance's closing
/// roots of that level it gives that level's shape-only artifacts, whose identity must be the
/// provenance's record; the last level is then emitted and built over them, and its identity must
/// be the entry's `last_id`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PrevShape {
    pub lfm_chunks: Vec<Vec<u32>>,
    pub b3l: [Vec<u32>; 7],
    pub rounds: Option<u8>,
    pub num_public_words: u32,
    /// 0 none, 1 plain, 2 packed, 3 indexed.
    pub cap_mux: u8,
}

impl PrevShape {
    /// The shape of `a` (the fixed chain's level below the last) and its parent's leg facts.
    pub(crate) fn of(
        a: &crate::lfm::wlfm::WlfmArtifacts,
        num_public_words: usize,
        cap_mux: Option<crate::lfm::merkle_cap::CapMux>,
    ) -> Self {
        use crate::lfm::merkle_cap::CapMux;
        let v = |x: &[usize]| x.iter().map(|&n| n as u32).collect::<Vec<u32>>();
        let b = &a.b3l;
        Self {
            lfm_chunks: a.lfm_chunks.iter().map(|c| v(c)).collect(),
            b3l: [
                v(&b.rounds),
                v(&b.heads),
                v(&b.muxes),
                v(&b.caps),
                v(&b.cap_reads),
                v(b.b2l_rounds()),
                v(b.b2l_heads()),
            ],
            rounds: a.rounds,
            num_public_words: num_public_words as u32,
            cap_mux: match cap_mux {
                None => 0,
                Some(CapMux::Plain) => 1,
                Some(CapMux::Packed) => 2,
                Some(CapMux::Indexed) => 3,
            },
        }
    }

    pub(crate) fn put(&self, out: &mut Vec<u8>) {
        let list = |out: &mut Vec<u8>, l: &[u32]| {
            put_u32(out, l.len());
            l.iter()
                .for_each(|&n| out.extend_from_slice(&n.to_le_bytes()));
        };
        put_u32(out, self.lfm_chunks.len());
        for c in &self.lfm_chunks {
            list(out, c);
        }
        for l in &self.b3l {
            list(out, l);
        }
        match self.rounds {
            None => out.push(0),
            Some(r) => out.extend_from_slice(&[1, r]),
        }
        put_u32(out, self.num_public_words as usize);
        out.push(self.cap_mux);
    }

    pub(crate) fn get(r: &mut Reader<'_>) -> Result<Self, String> {
        let list = |r: &mut Reader<'_>| -> Result<Vec<u32>, String> {
            let n = get_count(r, MAX_ROOTS, "level chunks")?;
            (0..n).map(|_| get_u32(r)).collect()
        };
        let n = get_count(r, 64, "level chips")?;
        let lfm_chunks: Vec<Vec<u32>> = (0..n).map(|_| list(r)).collect::<Result<_, _>>()?;
        let mut b3l: [Vec<u32>; 7] = Default::default();
        for l in &mut b3l {
            *l = list(r)?;
        }
        let rounds = match get_u8(r)? {
            0 => None,
            1 => Some(get_u8(r)?),
            b => return Err(format!("a round-form flag byte {b}")),
        };
        let num_public_words = get_count(r, 1 << 16, "public words")? as u32;
        let cap_mux = get_u8(r)?;
        if cap_mux > 3 {
            return Err(format!("a cap-check byte {cap_mux}"));
        }
        let tables: usize = lfm_chunks.iter().map(Vec::len).sum::<usize>()
            + b3l.iter().map(Vec::len).sum::<usize>();
        if tables > MAX_STATED_TABLES {
            return Err(format!(
                "the stated level has {tables} tables, past the limit {MAX_STATED_TABLES}"
            ));
        }
        Ok(Self {
            lfm_chunks,
            b3l,
            rounds,
            num_public_words,
            cap_mux,
        })
    }

    /// ★ The fixed chain's LAST level (level `level_count`) built from this shape alone: the level
    /// below's artifacts under the verifier's OWN rate and levers (code constants, never the
    /// entry's) and `roots` (the provenance's closing roots of that level), their identity
    /// required to be `prev_id`; then the last level's program emitted over them and its columns
    /// built ([`crate::lfm::levels::fixed_last_from_prev`]). No lower level is derived.
    pub(crate) fn last_artifacts(
        &self,
        compression: ProofCompression,
        level_count: usize,
        prev_id: &Node,
        roots: Vec<Node>,
    ) -> Result<crate::lfm::wlfm::WlfmArtifacts, String> {
        use crate::lfm::levels::{ChainKind, LEVEL_RATE, fixed_last_from_prev, levers_bound};
        use crate::lfm::merkle_cap::CapMux;
        if level_count < 2 {
            return Err("a fixed chain of one level has no level below its last".into());
        }
        let last = compression.last();
        let index = level_count - 1;
        let levers = levers_bound(last, ChainKind::FixedClosing, index, false);
        let u = |l: &[u32]| l.iter().map(|&n| n as usize).collect::<Vec<usize>>();
        let b3l = stated_hash_shape(&self.b3l)?;
        let prev = crate::lfm::wlfm::closing_artifacts_from_shape(
            self.lfm_chunks.iter().map(|c| u(c)).collect(),
            b3l,
            LEVEL_RATE,
            levers,
            self.rounds,
            roots,
        )?;
        if &prev.program_id != prev_id {
            return Err(
                "the entry's stated level below the last is not its recorded identity (KEY \
                 MISMATCH)"
                    .into(),
            );
        }
        let cap_mux = match self.cap_mux {
            0 => None,
            1 => Some(CapMux::Plain),
            2 => Some(CapMux::Packed),
            _ => Some(CapMux::Indexed),
        };
        fixed_last_from_prev(
            prev,
            self.num_public_words as usize,
            cap_mux,
            level_count,
            compression,
        )
    }
}

/// Rebuild only hash-table geometry supported by this suite.
fn stated_hash_shape(lists: &[Vec<u32>; 7]) -> Result<crate::lfm::b3l_tables::B3lShape, String> {
    let u = |l: &[u32]| l.iter().map(|&n| n as usize).collect::<Vec<usize>>();
    #[cfg_attr(
        not(any(feature = "blake2b-256", feature = "blake2b-320")),
        allow(unused_mut)
    )]
    // The BLAKE2b suites' shape has two more fields, set below.
    #[cfg_attr(
        not(any(feature = "blake2b-256", feature = "blake2b-320")),
        allow(clippy::needless_update)
    )]
    let mut b3l = crate::lfm::b3l_tables::B3lShape {
        rounds: u(&lists[0]),
        heads: u(&lists[1]),
        muxes: u(&lists[2]),
        caps: u(&lists[3]),
        cap_reads: u(&lists[4]),
        ..Default::default()
    };
    #[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
    {
        b3l.b2l_rounds = u(&lists[5]);
        b3l.b2l_heads = u(&lists[6]);
    }
    #[cfg(not(any(feature = "blake2b-256", feature = "blake2b-320")))]
    if !lists[5].is_empty() || !lists[6].is_empty() {
        return Err("B2L chunks in a suite with no BLAKE2b tables".into());
    }
    Ok(b3l)
}

/// Geometry of the committed final program. Its roots come from the last level record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LastShape {
    pub lfm_chunks: Vec<Vec<u32>>,
    pub b3l: [Vec<u32>; 7],
    pub rounds: Option<u8>,
}

impl LastShape {
    /// The shape of `a` (a host-verified closing level's artifacts).
    pub(crate) fn of(a: &crate::lfm::wlfm::WlfmArtifacts) -> Self {
        let v = |x: &[usize]| x.iter().map(|&n| n as u32).collect::<Vec<u32>>();
        let b = &a.b3l;
        Self {
            lfm_chunks: a.lfm_chunks.iter().map(|c| v(c)).collect(),
            b3l: [
                v(&b.rounds),
                v(&b.heads),
                v(&b.muxes),
                v(&b.caps),
                v(&b.cap_reads),
                v(b.b2l_rounds()),
                v(b.b2l_heads()),
            ],
            rounds: a.shrink.or(a.rounds),
        }
    }

    pub(crate) fn put(&self, out: &mut Vec<u8>) {
        let list = |out: &mut Vec<u8>, l: &[u32]| {
            put_u32(out, l.len());
            l.iter()
                .for_each(|&n| out.extend_from_slice(&n.to_le_bytes()));
        };
        put_u32(out, self.lfm_chunks.len());
        for c in &self.lfm_chunks {
            list(out, c);
        }
        for l in &self.b3l {
            list(out, l);
        }
        match self.rounds {
            None => out.push(0),
            Some(r) => out.extend_from_slice(&[1, r]),
        }
    }

    pub(crate) fn get(r: &mut Reader<'_>) -> Result<Self, String> {
        let list = |r: &mut Reader<'_>| -> Result<Vec<u32>, String> {
            let n = get_count(r, MAX_STATED_TABLES, "last-level chunks")?;
            (0..n).map(|_| get_u32(r)).collect()
        };
        let n = get_count(r, 64, "last-level chips")?;
        let lfm_chunks = (0..n).map(|_| list(r)).collect::<Result<_, _>>()?;
        let mut b3l: [Vec<u32>; 7] = Default::default();
        for l in &mut b3l {
            *l = list(r)?;
        }
        let rounds = match get_u8(r)? {
            0 => None,
            1 => Some(get_u8(r)?),
            b => return Err(format!("a round-form flag byte {b}")),
        };
        Ok(Self {
            lfm_chunks,
            b3l,
            rounds,
        })
    }

    /// ★ The last level's artifacts: this shape under the verifier's OWN rate and levers for the
    /// last level of a `level_count`-level fixed chain at `compression` (code constants, never the
    /// entry's), and `roots`, the provenance's last closing roots. No program is derived.
    pub(crate) fn artifacts(
        &self,
        compression: ProofCompression,
        level_count: usize,
        roots: Vec<Node>,
    ) -> Result<crate::lfm::wlfm::WlfmArtifacts, String> {
        use crate::lfm::levels::{ChainKind, levers_bound};
        let last = compression.last();
        let levers = levers_bound(last, ChainKind::FixedClosingHost, level_count, true);
        // The identity binds the effective round form, so the stored form must match it.
        if let Some(shrink) = levers.shrink
            && self.rounds != Some(shrink)
        {
            return Err(format!(
                "the committed final's round form must match its shrink {shrink} (KEY MISMATCH)"
            ));
        }
        let rate = last.rate;
        let u = |l: &[u32]| l.iter().map(|&n| n as usize).collect::<Vec<usize>>();
        let b3l = stated_hash_shape(&self.b3l)?;
        crate::lfm::wlfm::closing_artifacts_from_shape(
            self.lfm_chunks.iter().map(|c| u(c)).collect(),
            b3l,
            rate,
            levers,
            self.rounds,
            roots,
        )
    }
}

/// The verifier's own format words: the tag and the full text (N4-5).
pub(crate) fn format_words(format: &BlockFormat) -> (Vec<u8>, Vec<u8>) {
    (block_format_tag(format), format!("{format:?}").into_bytes())
}

/// The digest of a kinds list, in its stored order.
pub(crate) fn kinds_digest(kinds: &[KindRecord]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(KINDS_DOMAIN);
    let mut bytes = Vec::new();
    put_kinds(&mut bytes, kinds);
    h.update(&bytes);
    *h.finalize().as_bytes()
}

#[cfg(test)]
thread_local! {
    /// Test only: the full-format compare at load is skipped (piece 5's N4-5 mutant).
    pub(crate) static SKIP_FULL_FORMAT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn put_u32(out: &mut Vec<u8>, v: usize) {
    out.extend_from_slice(&u32::try_from(v).expect("a count fits u32").to_le_bytes());
}

fn put_text(out: &mut Vec<u8>, t: &[u8]) {
    put_u32(out, t.len());
    out.extend_from_slice(t);
}

fn put_kinds(out: &mut Vec<u8>, kinds: &[KindRecord]) {
    put_u32(out, kinds.len());
    for k in kinds {
        put_text(out, k.kind.as_bytes());
        for v in [k.tmpl.width, k.tmpl.local_m, k.tmpl.global_m, k.tmpl.degree] {
            put_u32(out, v);
        }
        out.push(u8::from(k.tmpl.shifted));
        out.push(u8::from(k.receives_local));
        put_u32(out, k.prep as usize);
    }
}

fn get_u8(r: &mut Reader<'_>) -> Result<u8, String> {
    Ok(r.take(1)?[0])
}

fn get_bool(r: &mut Reader<'_>) -> Result<bool, String> {
    match get_u8(r)? {
        0 => Ok(false),
        1 => Ok(true),
        b => Err(format!("a flag byte {b}")),
    }
}

fn get_u32(r: &mut Reader<'_>) -> Result<u32, String> {
    Ok(u32::from_le_bytes(r.take(4)?.try_into().unwrap()))
}

fn get_count(r: &mut Reader<'_>, max: usize, what: &str) -> Result<usize, String> {
    let n = get_u32(r)? as usize;
    if n > max {
        return Err(format!("{n} {what}, past the limit {max}"));
    }
    Ok(n)
}

fn get_32(r: &mut Reader<'_>) -> Result<[u8; 32], String> {
    Ok(r.take(32)?.try_into().unwrap())
}

fn get_text(r: &mut Reader<'_>, max: usize, what: &str) -> Result<Vec<u8>, String> {
    let n = get_count(r, max, what)?;
    Ok(r.take(n)?.to_vec())
}

/// One protocol node at the suite's width ([`NODE_BYTES`]).
fn get_node(r: &mut Reader<'_>) -> Result<Node, String> {
    Ok(r.take(NODE_BYTES)?.try_into().unwrap())
}

fn get_roots(r: &mut Reader<'_>) -> Result<Vec<Node>, String> {
    let n = get_count(r, MAX_ROOTS, "roots")?;
    (0..n).map(|_| get_node(r)).collect()
}

fn put_roots(out: &mut Vec<u8>, roots: &[Node]) {
    put_u32(out, roots.len());
    roots.iter().for_each(|x| out.extend_from_slice(x));
}

impl FixedKeyEntry {
    pub(crate) fn committed_final(&self) -> bool {
        self.last_shape.is_some()
    }

    pub(crate) fn version(&self) -> u8 {
        if !self.leaf_cuts.is_empty() {
            GIANT_KEY_VERSION
        } else if self.ceiling {
            if self.committed_final() {
                CEILING_KEY_VERSION
            } else {
                EVALUATED_CEILING_KEY_VERSION
            }
        } else if self.committed_final() {
            COMMITTED_KEY_VERSION
        } else {
            KEY_VERSION
        }
    }

    /// The entry's file: magic, version, then every field in declaration order (counts and lengths
    /// as little-endian u32, the last level's section with a u64 length), then the kinds digest.
    pub(crate) fn to_bytes(&self) -> Vec<u8> {
        let mut out = KEY_MAGIC.to_vec();
        out.push(self.version());
        put_text(&mut out, KEY_SUITE);
        put_text(&mut out, &self.format_tag);
        put_text(&mut out, &self.format_full);
        put_text(&mut out, &self.options);
        out.extend_from_slice(&self.elf_digest);
        out.push(self.compression.code());
        out.extend_from_slice(&self.tuple);
        out.push(self.profile.byte());
        if self.ceiling {
            out.push(CEILING_FLAG | (u8::from(self.committed_final()) * COMMITTED_FLAG));
        }
        out.push(self.frame.decode_log);
        put_u32(&mut out, self.frame.decode_prep as usize);
        put_u32(&mut out, self.frame.pages.len());
        for p in &self.frame.pages {
            out.extend_from_slice(&p.base.to_le_bytes());
            out.push(u8::from(p.private));
            put_u32(&mut out, p.nonzero as usize);
            out.extend_from_slice(&p.config);
        }
        put_kinds(&mut out, &self.kinds);
        out.push(self.level_count);
        out.extend_from_slice(&self.inputs_digest);
        out.extend_from_slice(&self.stack_v2);
        put_roots(&mut out, &self.prepared_roots);
        put_u32(&mut out, self.carried_roots.len());
        self.carried_roots
            .iter()
            .for_each(|&c| put_u32(&mut out, c as usize));
        let p = &self.provenance;
        out.extend_from_slice(&p.s0_id);
        out.extend_from_slice(&p.block.to_le_bytes());
        put_text(&mut out, &p.builder);
        out.extend_from_slice(&p.level1_program);
        put_u32(&mut out, p.levels.len());
        for l in &p.levels {
            out.extend_from_slice(&l.id);
            put_roots(&mut out, &l.roots);
        }
        out.extend_from_slice(&self.last_id);
        out.extend_from_slice(&(self.last_level.len() as u64).to_le_bytes());
        out.extend_from_slice(&self.last_level);
        if let Some(shape) = &self.last_shape {
            shape.put(&mut out);
        } else {
            match &self.prev_shape {
                Some(shape) => {
                    out.push(1);
                    shape.put(&mut out);
                }
                None => out.push(0),
            }
        }
        if !self.leaf_cuts.is_empty() {
            put_u32(&mut out, self.leaf_cuts.len());
            for &cut in &self.leaf_cuts {
                put_u32(&mut out, cut);
            }
        }
        out.extend_from_slice(&self.chain_code);
        out.extend_from_slice(&kinds_digest(&self.kinds));
        out
    }

    /// Parse an entry file. Refuses a wrong magic or version, an out-of-range count, a truncated
    /// or overlong file, kinds unsorted or repeated, a kinds digest that is not its kinds', and a
    /// level count or provenance level list that disagree. It does NOT compare the entry with the
    /// verifier (that is [`Self::load`]).
    pub(crate) fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut r = Reader::new(bytes);
        if r.take(KEY_MAGIC.len())? != KEY_MAGIC {
            return Err("not a route-2 fixed-key entry (magic)".into());
        }
        let version = get_u8(&mut r)?;
        if OTHER_SUITE.0.contains(&version) {
            return Err(format!(
                "a {} fixed-key entry (version {version}) in this build, whose entries are \
                 version {KEY_VERSION}",
                OTHER_SUITE.1
            ));
        }
        let ceiling = super::route2_fixed::INTEGRATED_FIXED_SUITE
            && matches!(version, CEILING_KEY_VERSION | EVALUATED_CEILING_KEY_VERSION);
        let giant = super::route2_fixed::INTEGRATED_FIXED_SUITE && version == GIANT_KEY_VERSION;
        let committed_exact = super::route2_fixed::INTEGRATED_FIXED_SUITE
            && (version == COMMITTED_KEY_VERSION || giant);
        if version != KEY_VERSION && !committed_exact && !ceiling {
            return Err(format!(
                "fixed-key entry version {version}, expected {KEY_VERSION}"
            ));
        }
        if get_text(&mut r, MAX_TEXT, "suite bytes")? != KEY_SUITE {
            return Err("the entry's suite is not this build's".into());
        }
        let format_tag = get_text(&mut r, MAX_TEXT, "format tag bytes")?;
        let format_full = get_text(&mut r, MAX_TEXT, "format text bytes")?;
        let options = get_text(&mut r, MAX_TEXT, "options bytes")?;
        let elf_digest = get_node(&mut r)?;
        let compression = ProofCompression::from_fixed_compression_code(get_u8(&mut r)?)?;
        let tuple: [u8; 6] = r.take(6)?.try_into().unwrap();
        let profile = crate::lfm::route2_routing::R2Profile::from_byte(get_u8(&mut r)?)?;
        if profile == crate::lfm::route2_routing::R2Profile::PairSix
            && usize::from(tuple[4]) != crate::lfm::route2_open::PAIR_SIX_F_CAPS.len()
        {
            return Err("a PairSix key requires exactly six F groups".into());
        }
        let committed = if ceiling {
            if profile.is_pair() {
                return Err("a ceiling entry requires a solo profile".into());
            }
            match get_u8(&mut r)? {
                CEILING_FLAG if version == EVALUATED_CEILING_KEY_VERSION => false,
                flags
                    if version == CEILING_KEY_VERSION && flags == CEILING_FLAG | COMMITTED_FLAG =>
                {
                    true
                }
                flags => return Err(format!("invalid ceiling key flags {flags}")),
            }
        } else {
            committed_exact
        };
        let decode_log = get_u8(&mut r)?;
        let decode_prep = get_u32(&mut r)?;
        let n = get_count(&mut r, MAX_PAGES, "pages")?;
        let mut pages = Vec::with_capacity(n.min(r.left() / 45));
        for _ in 0..n {
            pages.push(FramePage {
                base: u64::from_le_bytes(r.take(8)?.try_into().unwrap()),
                private: get_bool(&mut r)?,
                nonzero: get_u32(&mut r)?,
                config: get_32(&mut r)?,
            });
        }
        let n = get_count(&mut r, MAX_KINDS, "kinds")?;
        let mut kinds = Vec::with_capacity(n);
        for _ in 0..n {
            let kind = String::from_utf8(get_text(&mut r, 256, "kind name bytes")?)
                .map_err(|_| "a kind name is not UTF-8")?;
            let mut v = [0usize; 4];
            for x in &mut v {
                *x = get_u32(&mut r)? as usize;
            }
            kinds.push(KindRecord {
                kind,
                tmpl: KindTemplate {
                    width: v[0],
                    local_m: v[1],
                    global_m: v[2],
                    degree: v[3],
                    shifted: get_bool(&mut r)?,
                },
                receives_local: get_bool(&mut r)?,
                prep: get_u32(&mut r)?,
            });
        }
        if kinds.windows(2).any(|w| w[0].kind >= w[1].kind) {
            return Err("the entry's kinds are not sorted and unique".into());
        }
        let level_count = get_u8(&mut r)?;
        let inputs_digest = get_32(&mut r)?;
        let stack_v2 = get_32(&mut r)?;
        let prepared_roots = get_roots(&mut r)?;
        let n = get_count(&mut r, MAX_GROUPS, "groups")?;
        let carried_roots = (0..n)
            .map(|_| get_u32(&mut r))
            .collect::<Result<Vec<_>, _>>()?;
        let s0_id = get_node(&mut r)?;
        let block = u64::from_le_bytes(r.take(8)?.try_into().unwrap());
        let builder = get_text(&mut r, MAX_TEXT, "builder bytes")?;
        let level1_program = get_node(&mut r)?;
        let n = get_count(&mut r, MAX_LEVELS, "levels")?;
        let mut levels = Vec::with_capacity(n);
        for _ in 0..n {
            levels.push(LevelRecord {
                id: get_node(&mut r)?,
                roots: get_roots(&mut r)?,
            });
        }
        if usize::from(level_count) != levels.len() || level_count == 0 {
            return Err(format!(
                "the entry states {level_count} levels and records {}",
                levels.len()
            ));
        }
        let last_id = get_node(&mut r)?;
        let len = u64::from_le_bytes(r.take(8)?.try_into().unwrap());
        let len = usize::try_from(len).map_err(|_| "a last-level section past memory")?;
        let last_level = r.take(len)?.to_vec();
        let last_shape = if committed {
            Some(LastShape::get(&mut r)?)
        } else {
            None
        };
        let prev_shape = if committed {
            None
        } else {
            match get_u8(&mut r)? {
                0 => None,
                1 => Some(PrevShape::get(&mut r)?),
                b => return Err(format!("a level-shape flag byte {b}")),
            }
        };
        let leaf_cuts = if giant {
            let n = get_count(&mut r, MAX_GROUPS + 1, "fixed leaf cuts")?;
            let cuts = (0..n)
                .map(|_| get_u32(&mut r).map(|cut| cut as usize))
                .collect::<Result<Vec<_>, _>>()?;
            super::whir_block::validate_fixed_leaf_cuts(&cuts, carried_roots.len())?;
            cuts
        } else {
            Vec::new()
        };
        let chain_code = get_32(&mut r)?;
        let digest = get_32(&mut r)?;
        if r.left() != 0 {
            return Err(format!("{} bytes after the entry", r.left()));
        }
        if digest != kinds_digest(&kinds) {
            return Err("the entry's kinds digest is not its kinds'".into());
        }
        Ok(Self {
            format_tag,
            format_full,
            options,
            elf_digest,
            compression,
            tuple,
            profile,
            ceiling,
            leaf_cuts,
            frame: ElfFrame {
                decode_log,
                decode_prep,
                pages,
            },
            kinds,
            level_count,
            inputs_digest,
            stack_v2,
            prepared_roots,
            carried_roots,
            provenance: Provenance {
                s0_id,
                block,
                builder,
                level1_program,
                levels,
            },
            last_id,
            last_level,
            prev_shape,
            last_shape,
            chain_code,
        })
    }

    /// Parse an entry file and require it to be the verifier's: the format tag and the FULL
    /// format text equal to `format`'s (N4-5), the options' text, the ELF digest and the
    /// compression equal to the verifier's own. Any refusal is named.
    pub(crate) fn load(
        bytes: &[u8],
        format: &BlockFormat,
        options: &[u8],
        elf_digest: &Node,
        compression: ProofCompression,
    ) -> Result<Self, String> {
        let e = Self::from_bytes(bytes)?;
        let (tag, full) = format_words(format);
        if e.format_tag != tag {
            return Err("the entry's format tag is not the verifier's".into());
        }
        #[cfg(test)]
        let skip = SKIP_FULL_FORMAT.with(std::cell::Cell::get);
        #[cfg(not(test))]
        let skip = false;
        if !skip && e.format_full != full {
            return Err("the entry's full format is not the verifier's".into());
        }
        if e.options != options {
            return Err("the entry's proof options are not the verifier's".into());
        }
        if &e.elf_digest != elf_digest {
            return Err("the entry's ELF is not the verifier's".into());
        }
        if e.compression != compression {
            return Err(format!(
                "the entry's compression {} is not the verifier's {}{}",
                e.compression.word(),
                compression.word(),
                if Some(e.compression) == ProofCompression::WIDE {
                    " (c5w3 is selected by the fixed route: verify without --compression, the \
                     entry names its profile)"
                } else {
                    ""
                }
            ));
        }
        Ok(e)
    }

    /// After the loader re-derives the last level's artifacts from [`Self::last_level`] with the
    /// verifier's own code: their identity must be the recorded one, or the entry is refused.
    pub(crate) fn check_last_identity(&self, derived: &Node) -> Result<(), String> {
        if derived != &self.last_id {
            return Err(
                "the entry's re-derived last level is not its recorded identity (KEY MISMATCH)"
                    .into(),
            );
        }
        Ok(())
    }

    /// The entry's template of `kind`.
    pub(crate) fn kind(&self, kind: &str) -> Option<&KindRecord> {
        self.kinds
            .binary_search_by(|k| k.kind.as_str().cmp(kind))
            .ok()
            .map(|i| &self.kinds[i])
    }
}

/// Closing chain piece 7 (design section 3, the entry's record of D-f): the statement's prepared
/// stacks by their INPUTS digest ([`super::whir_block::stack_inputs_digest`]: the ELF digest, the
/// tag, the config, the shapes, DECODE or a page's whole config, table by table in stack order),
/// one per prepared group, from the admitted frame and the statement's groups. No column is built.
pub(crate) fn statement_inputs_digests(
    frame: &crate::block_whir::BlockFrame,
    groups: &[Vec<u32>],
    format: &BlockFormat,
) -> Result<Vec<(usize, [u8; 32])>, String> {
    use crate::block_whir::TableInput;
    let tables = crate::block_whir::prepared_table_list(&frame.airs, &frame.page_configs, format)
        .map_err(|e| format!("prepared tables: {e:?}"))?;
    let stacks = crate::block_whir::group_prepared(tables, groups)
        .map_err(|e| format!("prepared stacks: {e:?}"))?;
    let decode_vars = frame.decoded.num_vars();
    Ok(stacks
        .iter()
        .map(|stack| {
            let shapes: Vec<_> = stack
                .tables
                .iter()
                .map(|(_, _, t)| t.shape(decode_vars))
                .collect();
            let pages = stack.tables.iter().map(|(_, _, t)| match t {
                TableInput::Decode { .. } => None,
                TableInput::Page { config, .. } => Some(config.as_ref()),
            });
            let d = super::whir_block::stack_inputs_digest(
                frame.decoded.elf_digest(),
                &frame.tag,
                &frame.config,
                &shapes,
                pages,
            );
            (stack.group, *d.as_bytes())
        })
        .collect())
}

/// One prepared stack as piece 7's v2 compare reads it: its group, its digest, and its pages
/// (base, private flag) in stack order.
pub(crate) type StackV2 = (usize, [u8; 32], Vec<(u64, bool)>);

/// ★ Piece 7, v2 (the lead's ruling 12-13, after v1 measured 5.7 ms a statement): each prepared
/// group's stack digest over the ELF digest, the tag, the config, the shapes and, table by table
/// in stack order, DECODE or a page's base and private flag: NO page byte is hashed. Sound because
/// a page's contents are a function of (ELF, base): the ELF digest is checked when the entry loads,
/// the entry's per-page config digests are computed at key build from the ELF's own bytes
/// (`route2_key_build`), and [`FixedKeyEntry::prepared_roots_for`] requires every page of the
/// stack to be one of the entry's pages, not a private one. FOR THE FINAL SOUNDNESS REVIEW.
pub(crate) fn statement_stacks_v2(
    frame: &crate::block_whir::BlockFrame,
    groups: &[Vec<u32>],
    format: &BlockFormat,
) -> Result<Vec<StackV2>, String> {
    let tables = crate::block_whir::prepared_table_list(&frame.airs, &frame.page_configs, format)
        .map_err(|e| format!("prepared tables: {e:?}"))?;
    let stacks = crate::block_whir::group_prepared(tables, groups)
        .map_err(|e| format!("prepared stacks: {e:?}"))?;
    Ok(stacks
        .iter()
        .map(|stack| prepared_stack_v2(frame, stack))
        .collect())
}

/// The ordered prepared inputs of a stack already grouped by the statement.
pub(crate) fn prepared_stack_v2(
    frame: &crate::block_whir::BlockFrame,
    stack: &crate::block_whir::PreparedGroup<crate::block_whir::TableInput<'_>>,
) -> StackV2 {
    use crate::block_whir::TableInput;
    const DOMAIN: &[u8] = b"lambda-vm/route2-fixed-key/stack/v2\0";
    let decode_vars = frame.decoded.num_vars();
    let config = format!("{:?}", frame.config);
    let mut h = blake3::Hasher::new();
    h.update(DOMAIN);
    h.update(frame.decoded.elf_digest());
    h.update(&(frame.tag.len() as u64).to_le_bytes());
    h.update(&frame.tag);
    h.update(&(config.len() as u64).to_le_bytes());
    h.update(config.as_bytes());
    h.update(&(stack.tables.len() as u64).to_le_bytes());
    let mut pages = Vec::new();
    for (_, _, t) in &stack.tables {
        let (n, v) = t.shape(decode_vars);
        h.update(&(n as u64).to_le_bytes());
        h.update(&(v as u64).to_le_bytes());
        match t {
            TableInput::Decode { .. } => {
                h.update(&[0]);
            }
            TableInput::Page { config, .. } => {
                h.update(&[1]);
                h.update(&config.page_base.to_le_bytes());
                h.update(&[u8::from(config.is_private_input)]);
                pages.push((config.page_base, config.is_private_input));
            }
        }
    }
    (stack.group, *h.finalize().as_bytes(), pages)
}

/// A test-only deviation of [`FixedKeyEntry::prepared_roots_for`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum InputsMutation {
    Honest,
    /// The stack count alone is checked: the digest is not compared.
    CountOnly,
}

impl FixedKeyEntry {
    /// ★ Piece 7 (v2, the per-proof compare): the entry's prepared roots for a statement whose ONE
    /// prepared stack has the entry's v2 digest and whose every page is one of the entry's
    /// (ELF-derived) pages and not private. Otherwise a named refusal: the statement has no fixed
    /// entry and takes today's path (closing design D-f).
    pub(crate) fn prepared_roots_for(
        &self,
        stacks: &[StackV2],
        mutation: InputsMutation,
    ) -> Result<&[Node], String> {
        let [(_, digest, pages)] = stacks else {
            return Err(format!(
                "route 2: the statement has {} prepared stacks, the entry one",
                stacks.len()
            ));
        };
        if mutation == InputsMutation::CountOnly {
            return Ok(&self.prepared_roots);
        }
        if digest != &self.stack_v2 {
            return Err("route 2: the statement's prepared stack is not the entry's (v2)".into());
        }
        for &(base, private) in pages {
            let ok = !private
                && self
                    .frame
                    .pages
                    .iter()
                    .any(|p| p.base == base && !p.private);
            if !ok {
                return Err(format!(
                    "route 2: the prepared page {base:#x} is not one of the entry's ELF pages"
                ));
            }
        }
        Ok(&self.prepared_roots)
    }

    /// Piece 7 v1, kept as the oracle of v2 (the census test compares the two selections): the
    /// entry's roots for ONE stack with the entry's inputs digest (page bytes hashed).
    pub(crate) fn prepared_roots_for_v1(
        &self,
        digests: &[(usize, [u8; 32])],
        mutation: InputsMutation,
    ) -> Result<&[Node], String> {
        let [(_, digest)] = digests else {
            return Err(format!(
                "route 2: the statement has {} prepared stacks, the entry one",
                digests.len()
            ));
        };
        if mutation == InputsMutation::Honest && digest != &self.inputs_digest {
            return Err(
                "route 2: the statement's prepared stack is not the entry's (inputs digest)".into(),
            );
        }
        Ok(&self.prepared_roots)
    }
}

/// Tests (the census oracle): an entry holding a statement's v1 digest, v2 digest and pages.
#[cfg(all(test, not(feature = "blake2b-320")))]
pub(crate) fn tests_entry_for(
    v1: &[(usize, [u8; 32])],
    v2: &[StackV2],
    pages: &[FramePage],
) -> FixedKeyEntry {
    let mut e = tests::entry();
    e.inputs_digest = v1.first().map(|x| x.1).unwrap_or_default();
    e.stack_v2 = v2.first().map(|x| x.1).unwrap_or_default();
    e.frame.pages = pages.to_vec();
    e
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn entry() -> FixedKeyEntry {
        let format = BlockFormat::DEFAULT;
        let (format_tag, format_full) = format_words(&format);
        let t = |width, local_m, global_m, degree, shifted| KindTemplate {
            width,
            local_m,
            global_m,
            degree,
            shifted,
        };
        FixedKeyEntry {
            format_tag,
            format_full,
            options: b"opts".to_vec(),
            elf_digest: [7; NODE_BYTES],
            compression: ProofCompression::Four,
            tuple: [2, 1, 0, 0, 1, 1],
            profile: crate::lfm::route2_routing::R2Profile::Tight,
            ceiling: false,
            leaf_cuts: Vec::new(),
            frame: ElfFrame {
                decode_log: 17,
                decode_prep: 9,
                pages: vec![
                    FramePage {
                        base: 0x1000,
                        private: false,
                        nonzero: 300,
                        config: [3; 32],
                    },
                    FramePage {
                        base: 0x2000,
                        private: true,
                        nonzero: 0,
                        config: [4; 32],
                    },
                ],
            },
            kinds: vec![
                KindRecord {
                    kind: "ADD".into(),
                    tmpl: t(40, 2, 5, 3, false),
                    receives_local: false,
                    prep: 0,
                },
                KindRecord {
                    kind: "CPU".into(),
                    tmpl: t(120, 4, 20, 3, true),
                    receives_local: true,
                    prep: 0,
                },
                KindRecord {
                    kind: "DECODE".into(),
                    tmpl: t(30, 0, 1, 2, false),
                    receives_local: false,
                    prep: 9,
                },
            ],
            level_count: 4,
            inputs_digest: [5; 32],
            stack_v2: [11; 32],
            prepared_roots: vec![[6; NODE_BYTES], [8; NODE_BYTES]],
            carried_roots: vec![1, 0, 2],
            provenance: Provenance {
                s0_id: [9; NODE_BYTES],
                block: 25_481_021,
                builder: b"916fcba16".to_vec(),
                level1_program: [10; NODE_BYTES],
                levels: (0..4u8)
                    .map(|i| LevelRecord {
                        id: [20 + i; NODE_BYTES],
                        roots: vec![[30 + i; NODE_BYTES]; usize::from(i)],
                    })
                    .collect(),
            },
            last_id: [40; NODE_BYTES],
            last_level: (0..1000u32).map(|i| (i * 13) as u8).collect(),
            prev_shape: None,
            last_shape: None,
            chain_code: [0; 32],
        }
    }

    /// Piece 7 on the level-1 fixture: the statement's one prepared stack's inputs digest selects
    /// the entry's roots; the entry with that digest changed in one byte refuses by name, a page
    /// config changed in one byte moves the digest, and so does another tag. The mutant (count
    /// only, no digest compare) takes the entry for the changed page: the compare is load-bearing.
    /// Prints the per-statement time (box gate: at or under 0.5 ms on one thread).
    #[test]
    #[cfg(not(feature = "blake2b-320"))]
    fn the_entry_selects_its_roots_by_the_statements_inputs_digest() {
        // The fixture's genesis pages are small: force them dense, so the stack holds pages.
        crate::block_whir::DENSE_PAGES_FORCED.with(|c| c.set(true));
        let (elf, st) = crate::lfm::whir_block::words_tests::default_level_1_fixture_statement();
        let format = BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let mut frame =
            crate::block_whir::block_frame(st.view(), elf, &opts, &format).expect("frame");
        let groups: Vec<Vec<u32>> = st.view().groups.to_vec();
        let t = std::time::Instant::now();
        let digests = statement_inputs_digests(&frame, &groups, &format).expect("digests");
        let us = t.elapsed().as_secs_f64() * 1e6;
        println!("R2KEY inputs digest: {} stacks, {us:.1} us", digests.len());
        assert_eq!(digests.len(), 1, "one prepared stack");
        let mut e = entry();
        e.inputs_digest = digests[0].1;
        assert_eq!(
            e.prepared_roots_for_v1(&digests, InputsMutation::Honest)
                .unwrap(),
            &e.prepared_roots[..]
        );
        let mut other = e.clone();
        other.inputs_digest[0] ^= 1;
        let err = other
            .prepared_roots_for_v1(&digests, InputsMutation::Honest)
            .unwrap_err();
        assert!(err.contains("not the entry's"), "{err}");
        assert!(
            e.prepared_roots_for_v1(&[], InputsMutation::Honest)
                .is_err()
        );
        // One byte of a page in the stack: another digest.
        let pages = digests_with_a_page_changed(&mut frame, &groups, &format);
        assert_ne!(pages, digests, "a page config byte moves the digest");
        assert!(
            e.prepared_roots_for_v1(&pages, InputsMutation::Honest)
                .is_err()
        );
        // The mutant: count only, the changed page is taken.
        assert!(
            e.prepared_roots_for_v1(&pages, InputsMutation::CountOnly)
                .is_ok()
        );

        // v2: selected by the stack's shapes and pages, the entry's frame holding its pages.
        let t = std::time::Instant::now();
        let v2 = statement_stacks_v2(&frame, &groups, &format).expect("v2");
        println!("R2KEY v2: {:.1} us", t.elapsed().as_secs_f64() * 1e6);
        assert_eq!(v2.len(), 1);
        assert!(!v2[0].2.is_empty(), "the stack holds pages");
        e.stack_v2 = v2[0].1;
        e.frame.pages = crate::lfm::route2_key_build::elf_frame_pages(elf).expect("ELF pages");
        assert_eq!(
            e.prepared_roots_for(&v2, InputsMutation::Honest).unwrap(),
            &e.prepared_roots[..]
        );
        let mut moved = e.clone();
        moved.stack_v2[0] ^= 1;
        let err = moved
            .prepared_roots_for(&v2, InputsMutation::Honest)
            .unwrap_err();
        assert!(err.contains("not the entry's"), "{err}");
        // A stack page the entry does not hold (its page list without the stack's first page).
        let mut short = e.clone();
        short.frame.pages.retain(|p| p.base != v2[0].2[0].0);
        let err = short
            .prepared_roots_for(&v2, InputsMutation::Honest)
            .unwrap_err();
        assert!(err.contains("ELF pages"), "{err}");
        // A private page in the stack.
        let mut private = v2.clone();
        private[0].2[0].1 = true;
        assert!(
            e.prepared_roots_for(&private, InputsMutation::Honest)
                .is_err()
        );
        // Another page base in the stack: another v2 digest; the mutant (count only) takes it.
        let mut other_base = v2.clone();
        other_base[0].1[0] ^= 1;
        assert!(
            e.prepared_roots_for(&other_base, InputsMutation::Honest)
                .is_err()
        );
        assert!(
            e.prepared_roots_for(&other_base, InputsMutation::CountOnly)
                .is_ok()
        );
        crate::block_whir::DENSE_PAGES_FORCED.with(|c| c.set(false));
    }

    #[cfg(not(feature = "blake2b-320"))]
    fn digests_with_a_page_changed(
        frame: &mut crate::block_whir::BlockFrame,
        groups: &[Vec<u32>],
        format: &BlockFormat,
    ) -> Vec<(usize, [u8; 32])> {
        let before = statement_inputs_digests(frame, groups, format).unwrap();
        for i in 0..frame.page_configs.len() {
            let saved = frame.page_configs[i].clone();
            // One nonzero initial byte to another nonzero value (the page stays dense).
            let Some(at) = frame.page_configs[i]
                .init_values
                .as_ref()
                .and_then(|v| v.iter().position(|&x| x != 0))
            else {
                continue;
            };
            let v = frame.page_configs[i].init_values.as_mut().unwrap();
            v[at] = if v[at] == 0xff { 0x01 } else { v[at] + 1 };
            let after = statement_inputs_digests(frame, groups, format);
            frame.page_configs[i] = saved;
            if let Ok(after) = after
                && after.len() == 1
                && after != before
            {
                return after;
            }
        }
        panic!("no page of the fixture's prepared stack");
    }

    fn load(bytes: &[u8], format: &BlockFormat) -> Result<FixedKeyEntry, String> {
        FixedKeyEntry::load(
            bytes,
            format,
            b"opts",
            &[7; NODE_BYTES],
            ProofCompression::Four,
        )
    }

    #[test]
    fn route2_ceiling_key_mode_is_versioned() {
        let mut e = entry();
        e.provenance.builder = b"lane134 ceiling".to_vec();
        let exact = e.to_bytes();
        assert_eq!(exact[KEY_MAGIC.len()], KEY_VERSION);
        assert!(!FixedKeyEntry::from_bytes(&exact).unwrap().ceiling);

        e.ceiling = true;
        e.provenance.builder = b"shape builder".to_vec();
        let ceiling = e.to_bytes();
        assert_eq!(ceiling[KEY_MAGIC.len()], EVALUATED_CEILING_KEY_VERSION);
        assert_eq!(FixedKeyEntry::from_bytes(&ceiling).unwrap(), e);

        e.last_shape = Some(LastShape {
            lfm_chunks: Vec::new(),
            b3l: Default::default(),
            rounds: None,
        });
        let joint = e.to_bytes();
        assert_eq!(joint[KEY_MAGIC.len()], CEILING_KEY_VERSION);
        assert_eq!(FixedKeyEntry::from_bytes(&joint).unwrap(), e);

        let mut old = joint;
        old[KEY_MAGIC.len()] = EVALUATED_CEILING_KEY_VERSION;
        assert!(
            FixedKeyEntry::from_bytes(&old)
                .unwrap_err()
                .contains("flags")
        );
    }

    /// ★ fk-integ refusal lane, key flags (v13). A committed ceiling entry writes version 13 and
    /// flags `CEILING | COMMITTED`; the same body as an exact entry writes version 12 and no flags
    /// byte. Refused at parse: the ceiling bit cleared (flags 2), no bit (0), an unknown bit, the
    /// committed bit cleared on a committed body (1: the body no longer parses), version 13 over
    /// an exact entry's bytes (its next byte is no flag), version 12 over a ceiling entry's bytes
    /// (the flag is read as the frame), and a ceiling over a pair profile. The two well-formed
    /// encodings are different entries: each is refused by a catalog holding only the other.
    /// Mutation (scratch, reverted): a flag parse that takes any flags byte as "not committed"
    /// accepts flags 0 and 2.
    #[test]
    fn a_ceiling_flag_cleared_or_set_on_another_entry_is_refused() {
        use crate::lfm::route2_key_catalog::{FixedCatalog, authenticate_entry};
        let mut e = entry();
        e.last_shape = Some(LastShape {
            lfm_chunks: vec![vec![1 << 20], vec![1 << 16]],
            b3l: Default::default(),
            rounds: Some(3),
        });
        let exact = e.to_bytes();
        e.ceiling = true;
        let ceiling = e.to_bytes();
        assert_eq!(exact[KEY_MAGIC.len()], COMMITTED_KEY_VERSION);
        assert_eq!(ceiling[KEY_MAGIC.len()], CEILING_KEY_VERSION);
        assert_eq!(ceiling.len(), exact.len() + 1);
        let at = (KEY_MAGIC.len() + 1..exact.len())
            .find(|&i| exact[i] != ceiling[i])
            .unwrap();
        assert_eq!(ceiling[at], CEILING_FLAG | COMMITTED_FLAG);
        assert_eq!(exact[at..], ceiling[at + 1..], "one flags byte inserted");
        assert_eq!(FixedKeyEntry::from_bytes(&ceiling).unwrap(), e);
        assert!(!FixedKeyEntry::from_bytes(&exact).unwrap().ceiling);
        for flags in [0u8, COMMITTED_FLAG, 4, CEILING_FLAG | 4, 0xff] {
            let mut bad = ceiling.clone();
            bad[at] = flags;
            let err = FixedKeyEntry::from_bytes(&bad).unwrap_err();
            assert!(err.contains("invalid ceiling key flags"), "{flags}: {err}");
        }
        let mut uncommitted = ceiling.clone();
        uncommitted[at] = CEILING_FLAG;
        assert!(FixedKeyEntry::from_bytes(&uncommitted).is_err());
        let mut relabelled = exact.clone();
        relabelled[KEY_MAGIC.len()] = CEILING_KEY_VERSION;
        assert!(FixedKeyEntry::from_bytes(&relabelled).is_err());
        let mut relabelled = ceiling.clone();
        relabelled[KEY_MAGIC.len()] = COMMITTED_KEY_VERSION;
        assert!(FixedKeyEntry::from_bytes(&relabelled).is_err());
        let mut pair = e.clone();
        pair.profile = crate::lfm::route2_routing::R2Profile::Pair;
        let err = FixedKeyEntry::from_bytes(&pair.to_bytes()).unwrap_err();
        assert!(err.contains("solo profile"), "{err}");
        // The evaluated (v11) body under the ceiling: flags 1.
        let mut evaluated = entry();
        evaluated.ceiling = true;
        let bytes = evaluated.to_bytes();
        assert_eq!(FixedKeyEntry::from_bytes(&bytes).unwrap(), evaluated);
        // A catalog of one form refuses the other.
        for (enrolled, other) in [(&exact, &ceiling), (&ceiling, &exact)] {
            let catalog = FixedCatalog::build(std::slice::from_ref(enrolled)).unwrap();
            authenticate_entry(&catalog.root, enrolled, &catalog.paths[0]).unwrap();
            assert!(authenticate_entry(&catalog.root, other, &catalog.paths[0]).is_err());
        }
    }

    /// c5w3: an entry of the selected compression ([`ProofCompression::FiveWide`], code 6)
    /// round-trips and loads under it; a verifier expecting compression 5 refuses it (and a c5
    /// entry under c5w3); a compression byte no profile has (7) is refused at parse. The entry's
    /// layout is unchanged (version 10): one byte value more.
    #[cfg(feature = "security-160")]
    #[test]
    fn a_c5w3_entry_round_trips_and_its_compression_is_bound() {
        let format = BlockFormat::DEFAULT;
        let wide = FixedKeyEntry {
            compression: ProofCompression::FiveWide,
            ..entry()
        };
        let five = FixedKeyEntry {
            compression: ProofCompression::Five,
            ..entry()
        };
        let (wb, fb) = (wide.to_bytes(), five.to_bytes());
        let diff: Vec<usize> = (0..wb.len()).filter(|&i| wb[i] != fb[i]).collect();
        assert_eq!(diff.len(), 1, "one compression byte: {diff:?}");
        let at = diff[0];
        assert_eq!((wb[at], fb[at]), (6, 5));
        let load_as = |b: &[u8], c: ProofCompression| {
            FixedKeyEntry::load(b, &format, b"opts", &[7; NODE_BYTES], c)
        };
        assert_eq!(
            load_as(&wb, ProofCompression::FiveWide)
                .expect("c5w3")
                .compression,
            ProofCompression::FiveWide
        );
        assert!(
            load_as(&wb, ProofCompression::Five).is_err(),
            "c5w3 entry under c5"
        );
        assert!(
            load_as(&fb, ProofCompression::FiveWide).is_err(),
            "c5 entry under c5w3"
        );
        let mut bad = wb.clone();
        bad[at] = 7;
        let err = FixedKeyEntry::from_bytes(&bad).unwrap_err();
        assert!(err.contains("compression level 7"), "{err}");
        assert_eq!(
            ProofCompression::FiveWide.requested(),
            ProofCompression::Five
        );
        assert_eq!(ProofCompression::FiveWide.word(), "c5w3");
        assert_eq!(
            ProofCompression::FiveWide.stop(),
            crate::lfm::levels::LevelStop::Wrap { polys: 3 }
        );
        let last = ProofCompression::FiveWide.last();
        assert_eq!(
            (last.rate, last.argue_bin),
            (ProofCompression::Five.last().rate, None)
        );
        assert!(
            !ProofCompression::ALL.contains(&ProofCompression::FiveWide),
            "never asked for"
        );
    }

    /// Piece 5: two writes are byte-identical, a read gives the entry back and its write the bytes
    /// read; load refuses another format tag, another full format (N4-5: a KECCAK_RND or ECDAS
    /// form the tag does not name), options, ELF or compression; the file is refused truncated,
    /// overlong, under another version, with a kinds digest that is not its kinds', with kinds out
    /// of order and with a level count that disagrees. The mutant: a load that skips the full
    /// format accepts an entry of another ECDAS form, so the full-format compare is load-bearing.
    /// Piece 2: the entry carries its profile in ONE byte after the tuple. An
    /// overflow entry round-trips; it differs from its tight twin in exactly that byte; a byte no
    /// profile has is refused at parse. (The load's refusal of a tight byte on an overflow tuple,
    /// a KEY MISMATCH against the re-derivation, needs a real S0: the box gate's tamper step.)
    #[test]
    fn the_entry_profile_byte_round_trips_and_an_unknown_byte_is_refused() {
        use crate::lfm::route2_routing::R2Profile;
        let format = BlockFormat::DEFAULT;
        let tight = entry();
        let over = FixedKeyEntry {
            profile: R2Profile::Overflow,
            ..entry()
        };
        let (tb, ob) = (tight.to_bytes(), over.to_bytes());
        assert_eq!(tb.len(), ob.len());
        let diff: Vec<usize> = (0..tb.len()).filter(|&i| tb[i] != ob[i]).collect();
        assert_eq!(diff.len(), 1, "one profile byte: {diff:?}");
        let at = diff[0];
        assert_eq!((tb[at], ob[at]), (0, 1));
        let read = load(&ob, &format).expect("load the overflow entry");
        assert_eq!(read.profile, R2Profile::Overflow);
        assert_eq!(read, over);
        // The pair profile's entry: the same byte, 2.
        let pair = FixedKeyEntry {
            profile: R2Profile::Pair,
            ..entry()
        };
        let pb = pair.to_bytes();
        assert_eq!(pb[at], 2);
        assert_eq!(
            load(&pb, &format).expect("load the pair entry").profile,
            R2Profile::Pair
        );
        #[cfg(feature = "route2-160")]
        {
            let mut compact = pair;
            compact.profile = R2Profile::PairSix;
            let err = FixedKeyEntry::from_bytes(&compact.to_bytes()).unwrap_err();
            assert!(err.contains("requires exactly six F groups"), "{err}");
            compact.tuple[4] = 6;
            let bytes = compact.to_bytes();
            assert_eq!(bytes[at], 3);
            assert_eq!(FixedKeyEntry::from_bytes(&bytes).unwrap(), compact);
        }
        let mut bad = ob;
        let unknown = if cfg!(feature = "route2-160") { 4 } else { 3 };
        bad[at] = unknown;
        let err = FixedKeyEntry::from_bytes(&bad).unwrap_err();
        assert!(err.contains(&format!("profile byte {unknown}")), "{err}");
    }

    #[test]
    fn the_fixed_key_entry_round_trips_and_load_refuses_another_verifier() {
        let format = BlockFormat::DEFAULT;
        let e = entry();
        let bytes = e.to_bytes();
        assert_eq!(bytes, entry().to_bytes(), "two writes byte-identical");
        let read = load(&bytes, &format).expect("load");
        assert_eq!(read, e);
        assert_eq!(read.to_bytes(), bytes, "canonical");
        assert_eq!(read.kind("CPU").unwrap().prep, 0);
        assert!(read.kind("MUL").is_none());

        // N4-5: another ECDAS form or KECCAK_RND form keeps the tag and changes the full text.
        let other_ecdas = BlockFormat {
            ecdas: match format.ecdas {
                crate::tables::ecdas::EcdasForm::Halves => crate::tables::ecdas::EcdasForm::Bytes,
                crate::tables::ecdas::EcdasForm::Bytes => crate::tables::ecdas::EcdasForm::Halves,
            },
            ..format
        };
        assert_eq!(
            format_words(&other_ecdas).0,
            format_words(&format).0,
            "the tag omits the ECDAS form (format.rs:693)"
        );
        let e2 = load(&bytes, &other_ecdas).unwrap_err();
        assert!(e2.contains("full format"), "{e2}");
        let other_keccak = format.with_keccak_rnd(crate::tables::keccak_rnd::KeccakRndForm::Full);
        assert!(load(&bytes, &other_keccak).is_err());
        // Another tag: another group budget.
        let other_tag = BlockFormat {
            group_polys: format.group_polys + 1,
            ..format
        };
        assert!(load(&bytes, &other_tag).unwrap_err().contains("format tag"));
        // Options, ELF, compression.
        let r = FixedKeyEntry::load(
            &bytes,
            &format,
            b"other",
            &[7; NODE_BYTES],
            ProofCompression::Four,
        );
        assert!(r.unwrap_err().contains("options"));
        let r = FixedKeyEntry::load(
            &bytes,
            &format,
            b"opts",
            &[8; NODE_BYTES],
            ProofCompression::Four,
        );
        assert!(r.unwrap_err().contains("ELF"));
        let r = FixedKeyEntry::load(
            &bytes,
            &format,
            b"opts",
            &[7; NODE_BYTES],
            ProofCompression::Three,
        );
        assert!(r.unwrap_err().contains("compression"));

        // The file: truncated at every length, overlong, another version, the kinds tampered.
        for cut in 0..bytes.len() {
            assert!(
                FixedKeyEntry::from_bytes(&bytes[..cut]).is_err(),
                "cut {cut}"
            );
        }
        let mut long = bytes.clone();
        long.push(0);
        assert!(FixedKeyEntry::from_bytes(&long).is_err());
        // Version 5 (D-ROUTE2-DEPTH3-GUARD): the fixed chain's depth rule moved, so an entry
        // built under version 4's rule is refused by its version, not 20-30 s into the load.
        // Version 6 (F4): a closing level's prefix is committed once, so a version-5 entry (its
        // levels' identities from the old layout) is refused by its version the same way.
        // Version 7 (the fixed chain's lean tail 2^16 from level 3 on): a version-6 entry (its last
        // level cut at tail 2^12) is refused by its version the same way. Version 9 (the 160-bit
        // suite's profile byte): a version-8 entry (no profile byte) the same way. Versions 9
        // (128-bit) / 11 (160-bit), route 2 pair: level 1 reads every group's label from the
        // descriptor's LABEL record, so a version-7 / version-10 entry is refused the same way.
        // Versions 21 (128-bit) / 26 (160-bit): design B's emitters move every level program, so
        // every earlier entry (12 / 11) is refused the same way.
        assert_eq!(
            KEY_VERSION,
            if cfg!(feature = "blake2b-320") {
                26
            } else {
                21
            }
        );
        let next_unsupported = 31;
        let earlier = if cfg!(feature = "blake2b-320") {
            11
        } else {
            12
        };
        for other in [KEY_VERSION - 1, earlier, next_unsupported] {
            let mut v = bytes.clone();
            v[4] = other;
            assert!(
                FixedKeyEntry::from_bytes(&v)
                    .unwrap_err()
                    .contains("version")
            );
        }
        let mut tampered = e.clone();
        tampered.kinds[1].tmpl.width += 1;
        let mut t = tampered.to_bytes();
        let n = t.len();
        t[n - 32..].copy_from_slice(&kinds_digest(&e.kinds));
        assert!(
            FixedKeyEntry::from_bytes(&t)
                .unwrap_err()
                .contains("kinds digest")
        );
        let mut unsorted = e.clone();
        unsorted.kinds.swap(0, 1);
        let err = FixedKeyEntry::from_bytes(&unsorted.to_bytes()).unwrap_err();
        assert!(err.contains("sorted"), "{err}");
        let mut levels = e.clone();
        levels.level_count = 3;
        assert!(
            FixedKeyEntry::from_bytes(&levels.to_bytes())
                .unwrap_err()
                .contains("levels")
        );

        // The re-derived identity: the recorded one passes, one byte changed (one lever moved) is
        // refused by name.
        read.check_last_identity(&[40; NODE_BYTES])
            .expect("the recorded identity");
        let mut moved = [40; NODE_BYTES];
        moved[NODE_BYTES - 1] ^= 1;
        let err = read.check_last_identity(&moved).unwrap_err();
        assert!(err.contains("KEY MISMATCH"), "{err}");

        // The mutant: skip the full-format compare and the other ECDAS form is accepted.
        SKIP_FULL_FORMAT.with(|c| c.set(true));
        let accepted = load(&bytes, &other_ecdas);
        SKIP_FULL_FORMAT.with(|c| c.set(false));
        accepted.expect("a load that compares the tag alone takes another ECDAS form");
    }

    /// The suites' entries never cross: an entry of the other suite's version (a 128-bit key in a
    /// 160-bit build, or the reverse) is refused by the suite's name before any field is read,
    /// whatever follows its version byte; under the 160-bit suite, an entry whose suite word is not
    /// the build's is refused too, and the build's own entry carries the word right after its
    /// version.
    /// Lane 125: an entry's stated level below the last round-trips canonically; a bad flag
    /// byte, a bad cap-check byte and a truncated shape are refused.
    #[test]
    fn lane125_the_prev_shape_round_trips_and_a_bad_one_is_refused() {
        let format = BlockFormat::DEFAULT;
        let mut e = entry();
        let none = e.to_bytes();
        e.prev_shape = Some(PrevShape {
            lfm_chunks: vec![vec![1 << 20, 1 << 18], vec![1 << 16]],
            b3l: [
                vec![1 << 17],
                vec![1 << 15],
                vec![],
                vec![1 << 10],
                vec![1 << 11],
                vec![1 << 18, 1 << 12],
                vec![1 << 14],
            ],
            rounds: Some(3),
            num_public_words: 57,
            cap_mux: 2,
        });
        let bytes = e.to_bytes();
        let read = load(&bytes, &format).expect("load");
        assert_eq!(read, e);
        assert_eq!(read.to_bytes(), bytes, "canonical");
        // The flag byte, then the shape, then the 32-byte chain-code stamp, then the kinds digest.
        let at = none.len() - 32 - 32 - 1;
        assert_eq!(bytes[at], 1);
        let mut bad = bytes.clone();
        bad[at] = 2;
        assert!(
            FixedKeyEntry::from_bytes(&bad)
                .unwrap_err()
                .contains("level-shape flag")
        );
        let mut mux = bytes.clone();
        let m = bytes.len() - 32 - 32 - 1;
        assert_eq!(mux[m], 2, "the cap-check byte");
        mux[m] = 4;
        assert!(
            FixedKeyEntry::from_bytes(&mux)
                .unwrap_err()
                .contains("cap-check")
        );
        let mut short = bytes.clone();
        short.truncate(bytes.len() - 40);
        assert!(FixedKeyEntry::from_bytes(&short).is_err());
        // Review F3: a stated level past the table limit is refused at parse.
        let mut wide = e.clone();
        wide.prev_shape.as_mut().unwrap().lfm_chunks[0] = vec![1 << 10; MAX_STATED_TABLES + 1];
        let err = FixedKeyEntry::from_bytes(&wide.to_bytes()).unwrap_err();
        assert!(err.contains("past the limit"), "{err}");
        // Review F1: the stamp round-trips and is this build's when the builder writes it.
        let mut stamped = e.clone();
        stamped.chain_code = chain_code();
        assert_eq!(
            load(&stamped.to_bytes(), &format).expect("load").chain_code,
            chain_code()
        );
        assert_ne!(chain_code(), [0; 32]);
    }

    /// Lane 125 (reviews R-160-FV-FINAL Fable M1, R-160-C5W3 K1 / K5): the key manifest accepts
    /// an entry whose sha256 it lists, whatever the line's name (two entries of one tuple are both
    /// listed and both accepted), and refuses an unlisted digest and a line that is not sha256sum's;
    /// an oversized manifest and an oversized key file are refused before they are read whole.
    #[test]
    fn lane125_the_key_manifest_lists_the_entry_by_its_digest() {
        use sha2::Digest;
        let bytes = entry().to_bytes();
        let hex: String = sha2::Sha256::digest(&bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let name = format!("{}.r2fk", tuple_name(&entry().tuple));
        assert_eq!(name, "2-1-0-0-1-1.r2fk");
        let ok = format!(
            "# keys\n{}  6-8-2-1-5-1.r2fk\n{hex}  {name}\n",
            "0".repeat(64)
        );
        check_key_manifest(&bytes, &ok).expect("its own line");
        check_key_manifest(&bytes, &format!("{hex} *keys/{name}\n")).expect("binary-mode line");
        // K1: two entries of one tuple (another profile or compression) are both listed and both
        // accepted; the names are advisory.
        let mut other = entry();
        other.compression = ProofCompression::Three;
        let other_bytes = other.to_bytes();
        let other_hex: String = sha2::Sha256::digest(&other_bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let both = format!("{hex}  {name}\n{other_hex}  {name}\n");
        check_key_manifest(&bytes, &both).expect("the first of one tuple's two entries");
        check_key_manifest(&other_bytes, &both).expect("the second");
        check_key_manifest(&bytes, &format!("{hex}  any-name\n")).expect("an advisory name");
        // An entry whose digest no line lists is refused.
        let mut changed = bytes.clone();
        let n = changed.len();
        changed[n - 1] ^= 1;
        let e = check_key_manifest(&changed, &ok).unwrap_err();
        assert!(e.contains("not listed"), "{e}");
        let wrong = format!("{}  {name}\n", "1".repeat(64));
        assert!(
            check_key_manifest(&bytes, &wrong)
                .unwrap_err()
                .contains("not listed")
        );
        // A line that is not sha256sum's is refused.
        assert!(check_key_manifest(&bytes, &format!("{hex}\n")).is_err());
        assert!(check_key_manifest(&bytes, &format!("{}  {name}\n", &hex[..63])).is_err());
        let path = std::env::temp_dir().join(format!("r2fk-manifest-cap-{}", std::process::id()));
        std::fs::write(&path, vec![b'#'; MAX_KEY_MANIFEST_BYTES as usize + 1]).unwrap();
        let err = crate::lfm::route2_fixed::read_key_manifest_file(&path).unwrap_err();
        assert!(err.contains("over"), "{err}");
        std::fs::write(&path, &ok).unwrap();
        assert_eq!(
            crate::lfm::route2_fixed::read_key_manifest_file(&path).unwrap(),
            ok
        );
        let _ = std::fs::remove_file(&path);
        let dir = std::env::temp_dir().join(format!("r2fk-cap-{}", std::process::id()));
        std::fs::write(&dir, vec![0u8; MAX_KEY_FILE_BYTES as usize + 1]).unwrap();
        let err = crate::lfm::route2_fixed::read_fixed_key_file(&dir).unwrap_err();
        assert!(err.contains("over"), "{err}");
        std::fs::write(&dir, &bytes).unwrap();
        assert_eq!(
            crate::lfm::route2_fixed::read_fixed_key_file(&dir).unwrap(),
            bytes
        );
        let _ = std::fs::remove_file(&dir);
    }

    #[test]
    fn an_entry_of_the_other_suite_is_refused_by_name() {
        let bytes = entry().to_bytes();
        assert_eq!(bytes[4], KEY_VERSION);
        for &version in OTHER_SUITE.0 {
            let mut other = bytes.clone();
            other[4] = version;
            let err = FixedKeyEntry::from_bytes(&other).unwrap_err();
            assert!(err.contains(OTHER_SUITE.1), "{err}");
        }
        // The other suite's real header: its magic and version, then anything.
        let mut foreign = KEY_MAGIC.to_vec();
        foreign.push(OTHER_SUITE.0[0]);
        foreign.extend_from_slice(&[0u8; 64]);
        let err = FixedKeyEntry::from_bytes(&foreign).unwrap_err();
        assert!(err.contains(OTHER_SUITE.1), "{err}");
        let at = 5 + 4;
        assert_eq!(&bytes[at..at + KEY_SUITE.len()], KEY_SUITE);
        let mut renamed = bytes;
        renamed[at + KEY_SUITE.len() - 2] ^= 1;
        let err = FixedKeyEntry::from_bytes(&renamed).unwrap_err();
        assert!(err.contains("suite is not this build's"), "{err}");
    }

    /// Under the 160-bit suite route 2's fixed program is not built (its sponge, descriptor and
    /// openings are BLAKE3 and cubic): governance's first rule refuses every format by name, so no
    /// statement takes the fixed leaf and the fixed-key verifier refuses every file.
    #[test]
    #[cfg(all(feature = "blake2b-320", not(feature = "route2-160")))]
    fn no_format_is_route_2s_under_the_160_bit_suite() {
        let output = [0u8; crate::lfm::route2_front::FRONT_OUTPUT_LEN];
        let err =
            crate::lfm::whir_block::r2_rules_0_to_2(&BlockFormat::DEFAULT, &output, true, true)
                .unwrap_err();
        assert!(err.contains("not route 2's"), "{err}");
    }

    /// Lane 34 (final reviews L4 / L2, M3 / M2, L3): the load's cheap refusals come before the
    /// derivation (an ELF on which no derivation could run is refused by the compare's name), the
    /// cli's profile is the entry's own compression (never the environment), and the level-1
    /// identity is a re-derived record.
    #[test]
    fn lane34_the_cheap_refusals_come_before_the_derivation() {
        use crate::lfm::route2_key_build::{load_entry, options_text};
        let format = BlockFormat::DEFAULT;
        let elf = b"bytes no derivation can decode";
        let mut e = entry();
        e.options = options_text(&format);
        e.elf_digest = crate::statement::elf_digest(elf);
        let bytes = e.to_bytes();
        let err = load_entry(&bytes, elf, &format, ProofCompression::One)
            .expect_err("another compression");
        assert!(err.contains("compression"), "{err}");
        let err = load_entry(&bytes, b"another ELF", &format, ProofCompression::Four)
            .expect_err("another ELF");
        assert!(
            err.contains("the entry's ELF is not the verifier's"),
            "{err}"
        );
        let mut other = e.clone();
        other.options = b"other options".to_vec();
        let err = load_entry(&other.to_bytes(), elf, &format, ProofCompression::Four)
            .expect_err("other options");
        assert!(err.contains("proof options"), "{err}");
        assert_eq!(
            crate::lfm::route2_fixed::fixed_entry_compression(&bytes),
            Ok(ProofCompression::Four)
        );
        assert!(crate::lfm::route2_fixed::fixed_entry_compression(&bytes[..10]).is_err());
    }
}
