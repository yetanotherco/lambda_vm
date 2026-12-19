//! ★ Design B change U (feature `tier-key`): levels 2 on bound by level 1's TIER, not derived per
//! block.
//!
//! Level 2's program is a function of level 1's shape (its stated chunks, from the canonical
//! tiers) and of level 1's identity, which it read as eight program constants. Under U the leg
//! over a digested child hints the identity as cells ([`id_as_cells`]), absorbs those cells where
//! it absorbed the constants (the statement head and the columns-digest head) and publishes them
//! after the child's columns digest. Levels 2 on then depend on level 1's shape alone: they are
//! closing levels ([`super::levels::ChainKind::TierClosing`]: one closing stack each, the last
//! host-verified on its closing roots), and their identities and roots are a function of the tier.
//!
//! The release builds each tier's chain once and writes it to the TIER FILE ([`TierFile`],
//! `LAMBDA_DESIGNB_TIERS`): per level-1 shape, the last level's stated shape, its closing roots
//! and its identity (and, for audit, every upper level's identity). The verifier derives level
//! 1 from the statement as before (its schedule, rows, shape, identity and columns digest), looks
//! the shape up, rebuilds the last level's artifacts from the entry (its identity recomputed and
//! compared) and checks the final proof, whose public words are the block's, level 1's columns
//! digest and level 1's identity, all three derived by the verifier. Nothing of levels 2 on is
//! derived per block.
//!
//! Binding: the final proof's program is the entry's (its identity holds its closing roots, which
//! commit to its program, whose constants are the level below's identity and roots, down to level
//! 2, whose program holds no per-block constant); level 1's identity enters level 2's transcript
//! from cells the final proof publishes and the verifier compares with the one it derived.
//!
//! A level-1 shape with no entry is refused by name ([`TierFile::lookup`]); the prover pads such
//! a block to the least covering entry ([`TierFile::cover`]), so the verifier stays flat.

use multilinear::whir_commit::Commitment;

use super::route2_key::LastShape;
use super::wire::Reader;
use super::wlfm::{WlfmArtifacts, WlfmPrep};
use super::word::LfmWord;

/// Whether the build is under change U: a verifier constant (the `tier-key` feature, the 128-bit
/// BLAKE3 suite only).
pub(crate) const TIER_KEY: bool = cfg!(all(feature = "tier-key", not(feature = "blake2b-320")));

/// Under U, whether the tier chain's last level is evaluated by the host (feature `tier-eval`): its
/// program derived per block from the tier entry's level below it, its instruction columns
/// evaluated at the proof's points as today's last level is; the entry's `last` / `last_roots`
/// then state the level BELOW the last. Off: the last level is host-verified on its closing roots
/// ([`super::wlfm::WlfmPrep::ClosingHost`]), and the entry states the last level itself.
pub(crate) const TIER_LAST_EVALUATED: bool = TIER_KEY && cfg!(feature = "tier-eval");

/// The words level 1's identity is published as (a node's words of `u32` lanes).
pub(crate) const ID_WORDS: usize = super::wlfm_leg::DIGEST_PUBLIC_WORDS;

/// Whether a leg over a child with artifacts `a` takes the child's identity as hinted cells (and
/// publishes them): under U, a digested child.
pub(crate) fn id_as_cells(a: &WlfmArtifacts) -> bool {
    TIER_KEY && a.prep == WlfmPrep::Digested
}

/// An identity as the words a leg hints and publishes it as.
pub(crate) fn id_words(id: &Commitment) -> Vec<LfmWord> {
    super::proof_arena::commitment_words_for(&id[..], super::edsl::WrapHash::Blake3)
}

/// Level 1's tier: its stated shape (every LFM chip's chunks, the lean tables' chunks, the round
/// form). With the format constants of the file ([`TierFile::rule`]) it fixes every field of
/// level 1's artifacts but the identity and the bound statement.
pub(crate) fn level1_tier(a: &WlfmArtifacts) -> LastShape {
    let v = |x: &[usize]| x.iter().map(|&n| n as u32).collect::<Vec<u32>>();
    let b = &a.b3l;
    LastShape {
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
    }
}

/// A tier's canonical bytes (the file's order).
pub(crate) fn tier_bytes(t: &LastShape) -> Vec<u8> {
    let mut out = Vec::new();
    t.put(&mut out);
    out
}

/// Committed rows of a tier (every chunk's rows): the padding order's measure.
pub(crate) fn tier_rows(t: &LastShape) -> u64 {
    t.lfm_chunks
        .iter()
        .flatten()
        .chain(t.b3l.iter().flatten())
        .map(|&n| u64::from(n))
        .sum()
}

/// One tier's chain: what the verifier reads in place of deriving levels 2 on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TierEntry {
    /// Level 1's tier (the lookup key); in a pair-keyed range file ([`TierFile::pair`]), leaf 0's.
    pub l1: LastShape,
    /// ★ A pair-keyed range file only (`DBTIERR2`): the tiers of leaves 1 on, in leaf order (the
    /// key is the ordered `(L, T0, T1)`, L = 2); empty in a one-card or join-keyed file.
    pub more: Vec<LastShape>,
    /// The chain's level count (the last level's index).
    pub levels: u8,
    /// Each upper level's identity, level 2 first, the last's included (audit; the verifier reads
    /// the last's alone).
    pub upper_ids: Vec<Commitment>,
    /// The last level's stated shape.
    pub last: LastShape,
    /// The last level's closing roots.
    pub last_roots: Vec<Commitment>,
}

impl TierEntry {
    /// The last level's identity.
    pub fn last_id(&self) -> Result<Commitment, String> {
        self.upper_ids
            .last()
            .copied()
            .ok_or_else(|| "a tier entry with no upper level".to_string())
    }

    /// The entry's key bytes: its tier's, or in a pair-keyed file the leaf count and every leaf's
    /// tier in leaf order.
    pub fn key_bytes(&self) -> Vec<u8> {
        if self.more.is_empty() {
            return tier_bytes(&self.l1);
        }
        pair_key_bytes(std::iter::once(&self.l1).chain(&self.more))
    }

    /// Every leaf's tier in leaf order (a pair-keyed entry), or level 1's / the join's alone.
    pub fn key_tiers(&self) -> impl Iterator<Item = &LastShape> {
        std::iter::once(&self.l1).chain(&self.more)
    }

    fn put(&self, out: &mut Vec<u8>) {
        if !self.more.is_empty() {
            out.push((1 + self.more.len()) as u8);
        }
        self.l1.put(out);
        for t in &self.more {
            t.put(out);
        }
        out.push(self.levels);
        put_nodes(out, &self.upper_ids);
        self.last.put(out);
        put_nodes(out, &self.last_roots);
    }

    /// An entry of a file whose key level is level `first` (1: level 1's tier; 2: a range join's,
    /// [`TierFile::first`]): its upper identities are levels `first + 1` to its last. In a
    /// pair-keyed file (`pair`, `first` 1) the key is the leaf count, then each leaf's tier: the
    /// count must be [`PAIR_LEAVES`].
    fn get(r: &mut Reader<'_>, first: u8, pair: bool) -> Result<Self, String> {
        let mut more = Vec::new();
        if pair {
            let leaves = r.take(1)?[0];
            if usize::from(leaves) != PAIR_LEAVES {
                return Err(format!(
                    "a pair-keyed tier entry of {leaves} leaves: this format keys {PAIR_LEAVES}"
                ));
            }
        }
        let l1 = LastShape::get(r)?;
        if pair {
            for _ in 1..PAIR_LEAVES {
                more.push(LastShape::get(r)?);
            }
        }
        let levels = r.take(1)?[0];
        let upper_ids = get_nodes(r)?;
        let last = LastShape::get(r)?;
        let last_roots = get_nodes(r)?;
        if usize::from(levels) != upper_ids.len() + usize::from(first)
            || !(first + 1..=8).contains(&levels)
        {
            return Err(format!(
                "a tier entry of {levels} levels states {} upper identities",
                upper_ids.len()
            ));
        }
        Ok(Self {
            l1,
            more,
            levels,
            upper_ids,
            last,
            last_roots,
        })
    }
}

/// ★ The leaf count a pair-keyed range file keys (design B change U on two cards: the ordered
/// `(L, T0, T1)`, L = 2). A verifier constant of the format.
pub(crate) const PAIR_LEAVES: usize = 2;

/// The key bytes of the ordered leaf tiers `tiers`: their count, then each tier's bytes.
pub(crate) fn pair_key_bytes<'a>(tiers: impl Iterator<Item = &'a LastShape>) -> Vec<u8> {
    let tiers: Vec<&LastShape> = tiers.collect();
    let mut out = vec![tiers.len() as u8];
    for t in tiers {
        t.put(&mut out);
    }
    out
}

/// The tier file's magic and version.
const MAGIC: &[u8; 8] = b"DBTIER01";
/// ★ Design B change U on two cards: the RANGE tier file's magic. Its entries are keyed by the
/// range join's tier (level 2, [`TierFile::first`] = 2) and state the chain above the join.
const MAGIC_RANGE: &[u8; 8] = b"DBTIERR1";
/// ★ Design B change U on two cards, the PAIR-keyed range tier file's magic: its entries are keyed
/// by the ordered tiers of the two range leaves (`(L, T0, T1)`, [`PAIR_LEAVES`]) and state the
/// closing range join (level 2) and the chain above it ([`TierFile::pair_rule`]).
const MAGIC_PAIR: &[u8; 8] = b"DBTIERR2";
/// The most entries a tier file holds.
const MAX_ENTRIES: usize = 1 << 20;
/// The most roots or identities a list holds.
const MAX_NODES: usize = 4096;

/// ★ The release's tier file: every covered level-1 tier's chain, sorted by the tier's bytes, one
/// entry a tier, under the chain rule the verifier holds ([`TierFile::rule`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TierFile {
    /// The level the entries are keyed by: 1 (level 1's tier, one card) or 2 (the range join's
    /// tier, two cards: [`TierFile::range_rule`]). Set by the file's magic. A pair-keyed range
    /// file is keyed by level 1 too (its leaves' tiers): `first` 1, [`Self::pair`].
    pub first: u8,
    /// ★ A pair-keyed range file (`DBTIERR2`): each entry keyed by the ordered tiers of the range
    /// leaves, its upper identities levels 2 (the closing join) on.
    pub pair: bool,
    /// The chain rule the entries were built under (the compression's stop and last level, the
    /// canonical tier rule's digest, this module's version): compared with the verifier's own.
    pub rule: Vec<u8>,
    pub entries: Vec<TierEntry>,
}

impl TierFile {
    /// The chain rule of a chain stopping under `stop` with last level `last`: the words a tier
    /// file must state (review: the tier fixes level 1's shape only; the compression, the stop,
    /// the final levers and the lean-tail policy are the file's).
    pub fn rule(stop: super::levels::LevelStop, last: super::last_level::LastLevel) -> Vec<u8> {
        let tiers = super::wlfm::canon_tiers::rule_digest();
        format!(
            "design B tier chain v1 | stop {stop:?} | last {last:?} | levers {:?} | canon {} | \
             lean tail {:?} / {:?}{}",
            last.levers(),
            tiers.iter().map(|b| format!("{b:02x}")).collect::<String>(),
            super::levels::level_lean_tail(1),
            super::levels::level_lean_tail(2),
            if TIER_LAST_EVALUATED {
                " | last level evaluated (entries state the level below it)"
            } else {
                ""
            },
        )
        .into_bytes()
    }

    /// ★ The chain rule of the RANGE tier file (design B change U on two cards): the levels above
    /// a range join of `leaves` leaves (the join is level 2; its words are the block's, then each
    /// leaf's columns digest and identity), stopping under `stop` with last level `last`. The
    /// leaf count is part of the rule: the join's words, which level 3 reads, depend on it.
    pub fn range_rule(
        stop: super::levels::LevelStop,
        last: super::last_level::LastLevel,
        leaves: usize,
    ) -> Vec<u8> {
        let mut rule = Self::rule(stop, last);
        rule.extend_from_slice(format!(" | range join level 2 | leaves {leaves}").as_bytes());
        rule
    }

    /// ★ The chain rule of the PAIR-keyed range tier file (design B change U on two cards, the
    /// closing range join): [`Self::rule`], then the join's place and key (closing at level 2,
    /// keyed by the ordered leaf tiers), the leaf count, the child layout the join's legs read
    /// (`layout`: the state words, the output halves, the descriptor words: the join's emission
    /// depends on them and the leaf tiers do not record them) and the release's cut rule
    /// (`cut`: window, rule id, weights digest, fallback: the pairs the file covers are those the
    /// release's cuts give; not a soundness input).
    pub fn pair_rule(
        stop: super::levels::LevelStop,
        last: super::last_level::LastLevel,
        leaves: usize,
        layout: &super::block_node::BlockLayout,
        cut: &str,
    ) -> Vec<u8> {
        let mut rule = Self::rule(stop, last);
        rule.extend_from_slice(
            format!(
                " | range join closing at level 2, keyed by the ordered leaf tiers | leaves \
                 {leaves} | layout state {} out halves {} desc {} sum {} | {cut}",
                layout.state_words, layout.out_halves, layout.desc_words, layout.has_sum
            )
            .as_bytes(),
        );
        rule
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(if self.pair {
            MAGIC_PAIR
        } else if self.first == 2 {
            MAGIC_RANGE
        } else {
            MAGIC
        });
        out.extend_from_slice(&(self.rule.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.rule);
        out.extend_from_slice(&(self.entries.len() as u32).to_le_bytes());
        for e in &self.entries {
            e.put(&mut out);
        }
        let digest = blake3::hash(&out);
        out.extend_from_slice(digest.as_bytes());
        out
    }

    /// The file's BLAKE3 digest (the release pins it).
    pub fn digest(bytes: &[u8]) -> [u8; 32] {
        *blake3::hash(bytes).as_bytes()
    }

    /// Reads a tier file: its magic, its trailing digest, every entry, the order (strictly
    /// increasing tiers) and nothing after the digest. Every refusal is an error.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < MAGIC.len() + 32 {
            return Err("not a design B tier file (magic)".into());
        }
        let (first, pair) = match &bytes[..MAGIC.len()] {
            m if m == MAGIC => (1, false),
            m if m == MAGIC_RANGE => (2, false),
            m if m == MAGIC_PAIR => (1, true),
            _ => return Err("not a design B tier file (magic)".into()),
        };
        let (body, trailer) = bytes.split_at(bytes.len() - 32);
        if blake3::hash(body).as_bytes() != trailer {
            return Err("the tier file's digest is not its contents'".into());
        }
        let mut r = Reader::new(&body[MAGIC.len()..]);
        let n = u32::from_le_bytes(r.take(4)?.try_into().unwrap()) as usize;
        if n > 4096 {
            return Err("the tier file's rule is too long".into());
        }
        let rule = r.take(n)?.to_vec();
        let n = u32::from_le_bytes(r.take(4)?.try_into().unwrap()) as usize;
        if n > MAX_ENTRIES {
            return Err(format!("{n} tier entries, past the limit {MAX_ENTRIES}"));
        }
        let entries = (0..n)
            .map(|_| TierEntry::get(&mut r, first, pair))
            .collect::<Result<Vec<_>, _>>()?;
        if r.left() != 0 {
            return Err("bytes after the tier file's last entry".into());
        }
        // Strictly increasing keys: a duplicate key (one tier or pair with two chains) is refused.
        for w in entries.windows(2) {
            if w[0].key_bytes() >= w[1].key_bytes() {
                return Err("the tier file's entries are not in strictly increasing order".into());
            }
        }
        Ok(Self {
            first,
            pair,
            rule,
            entries,
        })
    }

    /// A one-card file of `entries` ([`Self::new_at`] level 1).
    pub fn new(rule: Vec<u8>, entries: Vec<TierEntry>) -> Result<Self, String> {
        Self::new_at(1, rule, entries)
    }

    /// A file keyed by level `first` (1 or 2) of `entries` (sorted, one a tier: a repeated tier
    /// must state the same chain).
    pub fn new_at(first: u8, rule: Vec<u8>, entries: Vec<TierEntry>) -> Result<Self, String> {
        if !(1..=2).contains(&first) {
            return Err(format!("a tier file keyed by level {first}"));
        }
        if entries.iter().any(|e| !e.more.is_empty()) {
            return Err("a pair-keyed entry in a file keyed by one tier".into());
        }
        Self::sorted(first, false, rule, entries)
    }

    /// ★ A pair-keyed range file of `entries` (each keyed by [`PAIR_LEAVES`] leaf tiers, its upper
    /// identities levels 2 on): sorted, one entry a key (a repeated pair must state the same chain).
    pub fn new_pair(rule: Vec<u8>, entries: Vec<TierEntry>) -> Result<Self, String> {
        if entries.iter().any(|e| e.more.len() + 1 != PAIR_LEAVES) {
            return Err(format!(
                "a pair-keyed range file's entry must key {PAIR_LEAVES} leaf tiers"
            ));
        }
        Self::sorted(1, true, rule, entries)
    }

    fn sorted(
        first: u8,
        pair: bool,
        rule: Vec<u8>,
        mut entries: Vec<TierEntry>,
    ) -> Result<Self, String> {
        entries.sort_by_key(TierEntry::key_bytes);
        let mut out: Vec<TierEntry> = Vec::with_capacity(entries.len());
        for e in entries {
            match out.last() {
                Some(p) if p.key_bytes() == e.key_bytes() => {
                    if *p != e {
                        return Err("one tier with two chains".into());
                    }
                }
                _ => out.push(e),
            }
        }
        Ok(Self {
            first,
            pair,
            rule,
            entries: out,
        })
    }

    /// ★ The entry of the ordered range leaf tiers `tiers` in a pair-keyed file, or a refusal by
    /// name (the pair is not covered; a file keyed by one tier).
    pub fn lookup_pair(&self, tiers: &[LastShape]) -> Result<&TierEntry, String> {
        if !self.pair {
            return Err("the range tier file is keyed by one tier, not by the leaves' pair".into());
        }
        if tiers.len() != PAIR_LEAVES {
            return Err(format!(
                "a range of {} leaves: the pair-keyed range file keys {PAIR_LEAVES}",
                tiers.len()
            ));
        }
        let key = pair_key_bytes(tiers.iter());
        self.entries
            .binary_search_by(|e| e.key_bytes().cmp(&key))
            .map(|i| &self.entries[i])
            .map_err(|_| {
                format!(
                    "the range leaves' tier pair is not in the release's pair tier file ({} \
                     entries): refused (leaf tier rows {})",
                    self.entries.len(),
                    tiers
                        .iter()
                        .map(|t| tier_rows(t).to_string())
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            })
    }

    /// The entry of tier `t`, or a refusal by name.
    pub fn lookup(&self, t: &LastShape) -> Result<&TierEntry, String> {
        if self.pair {
            return Err("a pair-keyed range tier file: no entry is keyed by one tier".into());
        }
        let key = tier_bytes(t);
        self.entries
            .binary_search_by(|e| tier_bytes(&e.l1).cmp(&key))
            .map(|i| &self.entries[i])
            .map_err(|_| {
                format!(
                    "level 1's tier is not in the release's tier file ({} entries): refused \
                     (tier rows {})",
                    self.entries.len(),
                    tier_rows(t)
                )
            })
    }

    /// The least entry that covers `needs` (each LFM chip's rows and each lean family's rows at
    /// most the entry's chunks' sum, the same round form): least by committed rows, then by the
    /// tier's bytes. `None` when no entry covers.
    pub fn cover(&self, needs: &TierNeeds) -> Option<&TierEntry> {
        if self.pair {
            return None;
        }
        self.entries
            .iter()
            .filter(|e| needs.fits(&e.l1))
            .min_by_key(|e| (tier_rows(&e.l1), tier_bytes(&e.l1)))
    }
}

/// What a level-1 program needs of a covering tier: each LFM group's rows, each lean family's
/// rows, the round form.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TierNeeds {
    pub lfm: Vec<u64>,
    pub lean: [u64; 7],
    pub rounds: Option<u8>,
}

impl TierNeeds {
    /// Whether tier `t` holds these rows: as many LFM groups, each with room, the same round form,
    /// each lean family with room (a family with no rows needs no chunk).
    pub fn fits(&self, t: &LastShape) -> bool {
        let sum = |l: &[u32]| l.iter().map(|&n| u64::from(n)).sum::<u64>();
        t.rounds == self.rounds
            && t.lfm_chunks.len() == self.lfm.len()
            && t.lfm_chunks
                .iter()
                .zip(&self.lfm)
                .all(|(c, &n)| sum(c) >= n && !c.is_empty())
            && t.b3l.iter().zip(&self.lean).all(|(c, &n)| sum(c) >= n)
    }
}

fn put_nodes(out: &mut Vec<u8>, nodes: &[Commitment]) {
    out.extend_from_slice(&(nodes.len() as u32).to_le_bytes());
    for n in nodes {
        out.extend_from_slice(&n[..]);
    }
}

fn get_nodes(r: &mut Reader<'_>) -> Result<Vec<Commitment>, String> {
    let n = u32::from_le_bytes(r.take(4)?.try_into().unwrap()) as usize;
    if n > MAX_NODES {
        return Err(format!("{n} roots, past the limit {MAX_NODES}"));
    }
    (0..n)
        .map(|_| Ok(r.take(32)?.try_into().unwrap()))
        .collect()
}

/// The environment word naming the one-card tier file.
const TIERS_ENV: &str = "LAMBDA_DESIGNB_TIERS";
/// ★ The environment word naming the RANGE tier file (design B change U on two cards: the chain
/// above the range join, keyed by the join's tier, [`TierFile::range_rule`], or the pair-keyed
/// file of the closing join, [`TierFile::pair_rule`]).
const RANGE_TIERS_ENV: &str = "LAMBDA_DESIGNB_RANGE_TIERS";

/// A tier file as read: the file and the digest of the exact bytes it was parsed from (the bytes
/// a verifier key's pin is held to, [`check_pin`]).
type Loaded = (TierFile, [u8; 32]);

/// Which files the environment word may name: a one-card file, or a range file (join-keyed or
/// pair-keyed: which one the verifier key decides, [`check_range_tiers_pin`]).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Slot {
    OneCard,
    Range,
}

/// The tier file at `env` for `slot`, read once a process; `None` when unset.
fn tiers_at(
    cell: &'static std::sync::OnceLock<Result<Option<Loaded>, String>>,
    env: &str,
    slot: Slot,
) -> Result<Option<&'static Loaded>, String> {
    cell.get_or_init(|| {
        let Some(path) = std::env::var_os(env) else {
            return Ok(None);
        };
        let bytes = std::fs::read(&path)
            .map_err(|e| format!("the tier file {}: {e}", path.to_string_lossy()))?;
        let file = TierFile::from_bytes(&bytes)?;
        let range = file.first == 2 || file.pair;
        if range != (slot == Slot::Range) {
            return Err(format!(
                "{env} names a {} tier file, not a {} one: refused",
                if range { "range" } else { "one-card" },
                if slot == Slot::Range {
                    "range"
                } else {
                    "one-card"
                }
            ));
        }
        let digest = TierFile::digest(&bytes);
        eprintln!(
            "DESIGNB TIERS ({env}): {} entries{}, digest {}",
            file.entries.len(),
            if file.pair { " (pair-keyed)" } else { "" },
            digest
                .iter()
                .take(8)
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        );
        Ok(Some((file, digest)))
    })
    .as_ref()
    .map(Option::as_ref)
    .map_err(Clone::clone)
}

fn one_card_cell() -> Result<Option<&'static Loaded>, String> {
    static FILE: std::sync::OnceLock<Result<Option<Loaded>, String>> = std::sync::OnceLock::new();
    tiers_at(&FILE, TIERS_ENV, Slot::OneCard)
}

fn range_cell() -> Result<Option<&'static Loaded>, String> {
    static FILE: std::sync::OnceLock<Result<Option<Loaded>, String>> = std::sync::OnceLock::new();
    tiers_at(&FILE, RANGE_TIERS_ENV, Slot::Range)
}

/// The release's tier file (`LAMBDA_DESIGNB_TIERS`), read once a process; `None` when unset.
pub(crate) fn release_tiers() -> Result<Option<&'static TierFile>, String> {
    Ok(one_card_cell()?.map(|(f, _)| f))
}

/// ★ The release's RANGE tier file (`LAMBDA_DESIGNB_RANGE_TIERS`), read once a process; `None`
/// when unset.
pub(crate) fn release_range_tiers() -> Result<Option<&'static TierFile>, String> {
    Ok(range_cell()?.map(|(f, _)| f))
}

/// The loaded file at `env` (`loaded`) held to the key's `pin`: the digest of the exact bytes the
/// process parsed (refused by name: unset, no pin, another file).
fn check_pin(
    env: &str,
    loaded: Option<&Loaded>,
    pin: Option<[u8; 32]>,
    needs: &str,
) -> Result<(), String> {
    let (_, digest) = loaded
        .ok_or_else(|| format!("design B change U reads the release's tier file: set {env}"))?;
    let path = std::env::var_os(env).unwrap_or_default();
    let hex = |d: &[u8; 32]| {
        d.iter()
            .take(8)
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    };
    match pin {
        Some(pin) if pin == *digest => Ok(()),
        Some(pin) => Err(format!(
            "the tier file {} (digest {}..) is not the one the verifier key pins ({}..): refused",
            path.to_string_lossy(),
            hex(digest),
            hex(&pin)
        )),
        None => Err(format!(
            "the tier file {} (digest {}..): the verifier key pins no such tier file (design B \
             change U needs {needs}): refused",
            path.to_string_lossy(),
            hex(digest)
        )),
    }
}

/// ★ Under U, the tier file is trusted only as the verifier key pins it (the release's digest,
/// as the macros are pinned): a verifier with no key, a key that pins no tier file or a key that
/// pins another file is refused by name. Outside U, nothing.
pub(crate) fn check_tiers_pin(
    key: Option<&super::verifier_key::VerifierKey>,
) -> Result<(), String> {
    if !TIER_KEY {
        return Ok(());
    }
    check_pin(
        TIERS_ENV,
        one_card_cell()?,
        key.and_then(|k| k.designb_tiers()),
        "a version-4 key",
    )
}

/// ★ The two-card format under U a verifier key states ([`check_range_tiers_pin`]): the range join
/// derived per block and the levels above it by the join's tier (a version-5 key, a `DBTIERR1`
/// file), or the closing join and its chain by the leaves' tier pair (a version-6 key, a `DBTIERR2`
/// file).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RangeFormat {
    JoinKeyed,
    PairKeyed,
}

/// ★ Under U on two cards, the RANGE tier file likewise: pinned by a version-5 verifier key (a
/// join-keyed file) or a version-6 key (a pair-keyed file); the key decides the format, the file
/// must be of that format. Outside U, `None`.
pub(crate) fn check_range_tiers_pin(
    key: Option<&super::verifier_key::VerifierKey>,
) -> Result<Option<RangeFormat>, String> {
    if !TIER_KEY {
        return Ok(None);
    }
    let loaded = range_cell()?;
    check_pin(
        RANGE_TIERS_ENV,
        loaded,
        key.and_then(|k| k.designb_range_tiers()),
        "a version-5 or version-6 key that pins the range tier file",
    )?;
    let format = key
        .and_then(|k| k.designb_range_format())
        .ok_or("the verifier key states no two-card range format")?;
    let pair = loaded.is_some_and(|(f, _)| f.pair);
    match (format, pair) {
        (RangeFormat::PairKeyed, true) | (RangeFormat::JoinKeyed, false) => Ok(Some(format)),
        (RangeFormat::PairKeyed, false) => Err(
            "a version-6 verifier key pins a range tier file that is not pair-keyed: refused"
                .into(),
        ),
        (RangeFormat::JoinKeyed, true) => Err(
            "a version-5 verifier key pins a pair-keyed range tier file (a version-6 key's): \
             refused"
                .into(),
        ),
    }
}

/// The tier file the verifier and the prover read under U: refused by name when unset.
pub(crate) fn required_tiers() -> Result<&'static TierFile, String> {
    release_tiers()?.ok_or_else(|| {
        "design B change U reads the release's tier file: set LAMBDA_DESIGNB_TIERS".to_string()
    })
}

/// The range tier file the two-card verifier reads under U: refused by name when unset.
pub(crate) fn required_range_tiers() -> Result<&'static TierFile, String> {
    release_range_tiers()?.ok_or_else(|| {
        "design B change U on two cards reads the release's range tier file: set \
         LAMBDA_DESIGNB_RANGE_TIERS"
            .to_string()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape(x: u32) -> LastShape {
        LastShape {
            lfm_chunks: vec![vec![x], vec![2 * x]],
            b3l: [vec![x], vec![], vec![], vec![], vec![], vec![], vec![]],
            rounds: Some(3),
        }
    }

    fn entry(x: u32) -> TierEntry {
        TierEntry {
            l1: shape(x),
            more: Vec::new(),
            levels: 3,
            upper_ids: vec![[x as u8; 32], [x as u8 + 1; 32]],
            last: shape(x / 2),
            last_roots: vec![[7; 32]],
        }
    }

    /// The file reads back what it wrote, and refuses a flipped byte, a wrong order and a
    /// missing tier by name.
    #[test]
    fn tier_file_round_trip_and_refusals() {
        let f = TierFile::new(b"rule".to_vec(), vec![entry(64), entry(16), entry(32)]).unwrap();
        let bytes = f.to_bytes();
        assert_eq!(TierFile::from_bytes(&bytes).unwrap(), f);
        for i in [0, 9, bytes.len() / 2, bytes.len() - 1] {
            let mut bad = bytes.clone();
            bad[i] ^= 1;
            assert!(TierFile::from_bytes(&bad).is_err(), "byte {i}");
        }
        assert_eq!(f.lookup(&shape(32)).unwrap().levels, 3);
        let e = f.lookup(&shape(8)).unwrap_err();
        assert!(e.contains("not in the release's tier file"), "{e}");
        // One tier with two chains is refused.
        let mut other = entry(16);
        other.last_roots = vec![[8; 32]];
        assert!(TierFile::new(b"r".to_vec(), vec![entry(16), other]).is_err());
    }

    /// A two-level entry under `tier-eval` (its last level stands on level 1: no level below
    /// stated, no roots) reads back as written; its level count must match its identities.
    #[test]
    fn a_two_level_entry_round_trips() {
        let two = TierEntry {
            l1: shape(4),
            more: Vec::new(),
            levels: 2,
            upper_ids: vec![[4; 32]],
            last: LastShape {
                lfm_chunks: Vec::new(),
                b3l: Default::default(),
                rounds: None,
            },
            last_roots: Vec::new(),
        };
        let f = TierFile::new(b"rule".to_vec(), vec![entry(16), two.clone()]).unwrap();
        let back = TierFile::from_bytes(&f.to_bytes()).unwrap();
        assert_eq!(back.lookup(&shape(4)).unwrap(), &two);
        assert_eq!(back.lookup(&shape(4)).unwrap().last_id().unwrap(), [4; 32]);
        let mut wrong = two;
        wrong.upper_ids.push([5; 32]);
        let bytes = TierFile::new(b"rule".to_vec(), vec![wrong])
            .unwrap()
            .to_bytes();
        let e = TierFile::from_bytes(&bytes).unwrap_err();
        assert!(e.contains("2 levels states 2 upper identities"), "{e}");
    }

    /// ★ A range tier file (keyed by the join, level 2): its entries' upper identities start at
    /// level 3; it reads back under its own magic with `first` 2, a one-card entry's count is
    /// refused in it, and the two files never read as each other.
    #[test]
    fn a_range_file_round_trips_keyed_by_the_join() {
        let mut e = entry(16);
        e.levels = 4;
        let f = TierFile::new_at(2, b"range rule".to_vec(), vec![e.clone()]).unwrap();
        let bytes = f.to_bytes();
        assert_eq!(&bytes[..8], MAGIC_RANGE);
        let back = TierFile::from_bytes(&bytes).unwrap();
        assert_eq!((back.first, back.lookup(&shape(16)).unwrap()), (2, &e));
        // The same entry counted as a one-card chain (levels = ids + 1) is refused here.
        let wrong = TierFile::new_at(2, b"r".to_vec(), vec![entry(16)])
            .unwrap()
            .to_bytes();
        let err = TierFile::from_bytes(&wrong).unwrap_err();
        assert!(err.contains("3 levels states 2 upper identities"), "{err}");
        // A one-card file with the range entry is refused the same way.
        let one = TierFile::new(b"r".to_vec(), vec![e]).unwrap().to_bytes();
        assert!(TierFile::from_bytes(&one).is_err());
        assert!(TierFile::new_at(3, b"r".to_vec(), Vec::new()).is_err());
    }

    /// ★ A pair-keyed range file (`DBTIERR2`, the closing join): keyed by the ORDERED leaf tiers
    /// (`(T0, T1)` and `(T1, T0)` are two keys), its entries' upper identities from level 2 (the
    /// join) on; it reads back under its own magic; a leaf count other than two, a conflicting or
    /// duplicate pair, an uncovered pair, a one-tier lookup and a flipped byte are refused, and the
    /// join-keyed file never reads as it.
    #[test]
    fn a_pair_file_round_trips_keyed_by_the_ordered_leaf_tiers() {
        let pair = |a: u32, b: u32, levels: u8| {
            let mut e = entry(a);
            e.more = vec![shape(b)];
            e.levels = levels;
            e.upper_ids = (0..levels - 1).map(|i| [a as u8 + i; 32]).collect();
            e
        };
        let (ab, ba, last) = (pair(16, 32, 3), pair(32, 16, 3), pair(8, 8, 2));
        let f = TierFile::new_pair(
            b"pair rule".to_vec(),
            vec![ab.clone(), ba.clone(), last.clone()],
        )
        .unwrap();
        let bytes = f.to_bytes();
        assert_eq!(&bytes[..8], MAGIC_PAIR);
        let back = TierFile::from_bytes(&bytes).unwrap();
        assert_eq!(back, f);
        assert!(back.pair && back.first == 1);
        assert_eq!(back.lookup_pair(&[shape(16), shape(32)]).unwrap(), &ab);
        assert_eq!(back.lookup_pair(&[shape(32), shape(16)]).unwrap(), &ba);
        // The join as the last level: a two-level entry whose last identity is the join's.
        assert_eq!(
            back.lookup_pair(&[shape(8), shape(8)])
                .unwrap()
                .last_id()
                .unwrap(),
            [8; 32]
        );
        let e = back.lookup_pair(&[shape(16), shape(16)]).unwrap_err();
        assert!(
            e.contains("tier pair is not in the release's pair tier file"),
            "{e}"
        );
        assert!(back.lookup_pair(&[shape(16)]).is_err());
        assert!(back.lookup(&shape(16)).is_err());
        for i in [0, 9, bytes.len() / 2, bytes.len() - 1] {
            let mut bad = bytes.clone();
            bad[i] ^= 1;
            assert!(TierFile::from_bytes(&bad).is_err(), "byte {i}");
        }
        // A pair stated twice with two chains.
        let mut other = ab.clone();
        other.last_roots = vec![[9; 32]];
        let e = TierFile::new_pair(b"r".to_vec(), vec![ab.clone(), other]).unwrap_err();
        assert!(e.contains("two chains"), "{e}");
        // An entry keying one tier, or three, is not a pair entry.
        assert!(TierFile::new_pair(b"r".to_vec(), vec![entry(16)]).is_err());
        let mut three = ab.clone();
        three.more.push(shape(64));
        assert!(TierFile::new_pair(b"r".to_vec(), vec![three]).is_err());
        // A leaf count byte of three in the file is refused by name; a duplicate key (the same
        // entry twice, bytes spliced) is refused by the order check.
        let one = TierFile::new_pair(b"r".to_vec(), vec![ab.clone()])
            .unwrap()
            .to_bytes();
        let body = &one[..one.len() - 32];
        let at = 8 + 4 + 1 + 4;
        let mut count3 = body.to_vec();
        assert_eq!(count3[at], 2);
        count3[at] = 3;
        let e = TierFile::from_bytes(&resealed(count3)).unwrap_err();
        assert!(e.contains("this format keys 2"), "{e}");
        let mut twice = body.to_vec();
        twice[8 + 4 + 1..8 + 4 + 1 + 4].copy_from_slice(&2u32.to_le_bytes());
        twice.extend_from_slice(&body[at..]);
        let e = TierFile::from_bytes(&resealed(twice)).unwrap_err();
        assert!(e.contains("strictly increasing"), "{e}");
        // The join-keyed range file and the pair file are told apart by their magic.
        let mut keyed_by_join = entry(16);
        keyed_by_join.levels = 4;
        let join = TierFile::new_at(2, b"r".to_vec(), vec![keyed_by_join])
            .unwrap()
            .to_bytes();
        assert!(!TierFile::from_bytes(&join).unwrap().pair);
        assert!(TierFile::new_at(2, b"r".to_vec(), vec![ab]).is_err());
    }

    /// A file body with its trailing digest recomputed.
    fn resealed(mut body: Vec<u8>) -> Vec<u8> {
        let digest = blake3::hash(&body);
        body.extend_from_slice(digest.as_bytes());
        body
    }

    /// A range leaf's last-level format is no published profile's (the range leaf test).
    #[test]
    fn no_compression_profile_takes_the_range_leaf_format() {
        use crate::lfm::last_level::{LastLevel, ProofCompression};
        // Design B change U: a range leaf is told from a one-card level 1 by its last-level format
        // (levels::is_range_leaf_format); no published profile's may equal it.
        for c in ProofCompression::ALL
            .into_iter()
            .chain(ProofCompression::WIDE)
        {
            assert!(
                !crate::lfm::levels::is_range_leaf_format(c.last()),
                "{c:?}'s last level is the range leaf format"
            );
        }
        assert!(crate::lfm::levels::is_range_leaf_format(LastLevel::pinned()));
    }

    /// The cover is the least entry with room for every chip and family, under the same round
    /// form; none when no entry has room.
    #[test]
    fn cover_takes_the_least_entry_with_room() {
        let f = TierFile::new(b"rule".to_vec(), vec![entry(64), entry(16), entry(32)]).unwrap();
        let needs = |a: u64, b: u64, l: u64| TierNeeds {
            lfm: vec![a, b],
            lean: [l, 0, 0, 0, 0, 0, 0],
            rounds: Some(3),
        };
        assert_eq!(f.cover(&needs(17, 20, 3)).unwrap().l1, shape(32));
        assert_eq!(f.cover(&needs(1, 1, 1)).unwrap().l1, shape(16));
        assert_eq!(f.cover(&needs(1, 129, 1)), None);
        let mut other_form = needs(1, 1, 1);
        other_form.rounds = None;
        assert_eq!(f.cover(&other_form), None);
    }
}
