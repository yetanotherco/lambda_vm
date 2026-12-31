//! ★ Design B change U (feature `designb-v3`): levels 2 on bound by level 1's TIER, not derived per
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

use super::l1_key::{LastShape, MAX_KEY_CHUNKS, MAX_STATED_TABLES};
use super::verifier_key::{KeyDigest, SUITE, other_suite};
use super::wire::Reader;
use super::wlfm::{WlfmArtifacts, WlfmPrep};
use super::word::LfmWord;

/// Whether the build is under change U: a verifier constant (the release format, feature
/// `designb-v3`; under the 160-bit suite (`blake2b-320`) one card only: two cards and design W are
/// the 128-bit suite's). The tier chain's last level is host-verified on its closing roots
/// ([`super::wlfm::WlfmPrep::ClosingHost`]), and a tier entry states the last level itself.
pub(crate) const TIER_KEY: bool = cfg!(feature = "designb-v3");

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
    /// Level 1's tier (the lookup key).
    pub l1: LastShape,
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

/// An entry a release tool rebuilds, under its file's rule: the entry is held at its own last
/// level ([`super::levels::holds_old_last`]), which is this build's or the one before its query
/// grind.
#[derive(Clone, Copy)]
pub(crate) struct OldEntry<'a> {
    pub entry: &'a TierEntry,
    pub last: super::last_level::LastLevel,
}

impl TierEntry {
    /// The last level's identity.
    pub fn last_id(&self) -> Result<Commitment, String> {
        self.upper_ids
            .last()
            .copied()
            .ok_or_else(|| "a tier entry with no upper level".to_string())
    }

    fn put(&self, out: &mut Vec<u8>) {
        self.l1.put(out);
        out.push(self.levels);
        put_nodes(out, &self.upper_ids);
        self.last.put(out);
        put_nodes(out, &self.last_roots);
    }

    /// An entry of a file whose key level is level `first` (1: level 1's tier; 2: a range join's,
    /// [`TierFile::first`]): its upper identities are levels `first + 1` to its last.
    fn get(r: &mut Reader<'_>, first: u8) -> Result<Self, String> {
        let l1 = LastShape::get(r, MAX_KEY_CHUNKS, "key chunks")?;
        let levels = r.take(1)?[0];
        let upper_ids = get_nodes(r)?;
        let last = LastShape::get(r, MAX_STATED_TABLES, "last-level chunks")?;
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
            levels,
            upper_ids,
            last,
            last_roots,
        })
    }
}

/// The recut last level's full round chunk, 2^18 rows ([`recut_lean`]).
const RECUT_ROUND_LOG: u32 = 18;

/// The body bound from which a last level is recut ([`last_recut`]): the 300 KiB file line less
/// 7,200 bytes for the block's statement, the header and level 1's points.
const RECUT_BODY_LINE: usize = 300 * 1024 - 7_200;

/// ★ The recut of a last level's lean tables: the heads in one table and the selects in one, each
/// its chunks' rows padded to a power of two, and the rounds in full 2^18 chunks and one remainder
/// padded to its own. Every row a chunk held has its place; the rows added are padding, under the
/// same constraints as any chunk's (`MU` 0, so no bus send). Fewer tables carry fewer factor
/// evaluations and shorter grand products.
fn recut_lean(b3l: &super::b3l_tables::B3lShape) -> super::b3l_tables::B3lShape {
    let full = 1usize << RECUT_ROUND_LOG;
    let rows = |l: &[usize]| l.iter().sum::<usize>();
    let one = |l: &[usize]| match rows(l) {
        0 => Vec::new(),
        n => vec![n.next_power_of_two()],
    };
    let rounds = rows(&b3l.rounds);
    let mut out = b3l.clone();
    out.rounds = vec![full; rounds / full];
    if !rounds.is_multiple_of(full) {
        out.rounds.push((rounds % full).next_power_of_two());
    }
    out.heads = one(&b3l.heads);
    out.muxes = one(&b3l.muxes);
    out
}

/// The body bound and main polynomials of a host-verified last level (level `index`) of these
/// tables under `last`, from the shape alone; an error where the format cannot prove that shape
/// (a table past its cut, a fixed prefix of two polynomials).
fn last_price(
    lfm: &[Vec<usize>],
    b3l: super::b3l_tables::B3lShape,
    last: super::last_level::LastLevel,
    index: usize,
    rounds: Option<u8>,
) -> Result<(usize, usize), String> {
    let levers =
        super::levels::levers_bound(last, super::levels::ChainKind::TierClosing, index, true);
    // The root is no part of the shape.
    let a = super::wlfm::closing_artifacts_from_shape(
        lfm.to_vec(),
        b3l,
        last.rate,
        levers,
        rounds,
        vec![[0; std::mem::size_of::<Commitment>()]],
    )?;
    let body = super::wire::tight_bytes_max(&super::wire::TightShape::of(&a)?, ID_WORDS)?.total();
    let stacked = a.stacked_shapes(&a.airs())?;
    let polys = stark::multilinear_table::global_layout(&stacked, a.config.format.stack)
        .map_err(|e| format!("the last level's layout: {e:?}"))?
        .num_polys();
    Ok((body, polys))
}

/// ★ The recut lean shape ([`recut_lean`]) of a tier chain's last level (level `index`, tables
/// `lfm` and `b3l`), or `None` where it stays as it is: its body bound is under
/// [`RECUT_BODY_LINE`], it is recut already, or the recut shape cannot be proved in the main
/// polynomials it has. A pure function of the shape and verifier constants. The prover's chain
/// driver and the tier builder cut the level by it ([`super::levels::prepare_as_level_bound`]),
/// after the stop decision, and the verifier refuses an entry it would still recut
/// ([`super::levels::tier_last_artifacts`]).
pub(crate) fn last_recut(
    lfm: &[Vec<usize>],
    b3l: &super::b3l_tables::B3lShape,
    last: super::last_level::LastLevel,
    index: usize,
    rounds: Option<u8>,
) -> Option<super::b3l_tables::B3lShape> {
    if !TIER_KEY {
        return None;
    }
    recut_from(RECUT_BODY_LINE, lfm, b3l, last, index, rounds)
}

/// [`last_recut`] with the body line `line`.
fn recut_from(
    line: usize,
    lfm: &[Vec<usize>],
    b3l: &super::b3l_tables::B3lShape,
    last: super::last_level::LastLevel,
    index: usize,
    rounds: Option<u8>,
) -> Option<super::b3l_tables::B3lShape> {
    let recut = recut_lean(b3l);
    if recut == *b3l {
        return None;
    }
    let (body, polys) = last_price(lfm, b3l.clone(), last, index, rounds).ok()?;
    if body < line {
        return None;
    }
    let (_, recut_polys) = last_price(lfm, recut.clone(), last, index, rounds).ok()?;
    (recut_polys <= polys).then_some(recut)
}

/// The tier file's magic and version (2: the public words hold the block's id and not its output, so
/// an entry serves every output), of the 128-bit suite and of the 160-bit one, whose nodes are 40 bytes.
const MAGICS: [&[u8; 8]; 2] = [b"DBTIER02", b"DBT160\x00\x02"];
const MAGIC: &[u8; 8] = MAGICS[SUITE];
/// ★ Design B change U on two cards: the RANGE tier file's magic. Its entries are keyed by the
/// range join's tier (level 2, [`TierFile::first`] = 2) and state the chain above the join.
const MAGICS_RANGE: [&[u8; 8]; 2] = [b"DBTIERR2", b"DBT160R\x02"];
const MAGIC_RANGE: &[u8; 8] = MAGICS_RANGE[SUITE];
/// The files of version 1, whose entries were made for one length of public output.
const MAGICS_OF_ONE_OUTPUT: [&[u8; 8]; 2] = [b"DBTIER01", b"DBTIERR1"];
/// The most entries a tier file holds.
const MAX_ENTRIES: usize = 1 << 20;
/// The most roots or identities a list holds.
const MAX_NODES: usize = 4096;

/// ★ The release's tier file: every covered level-1 tier's chain, sorted by the tier's bytes, one
/// entry a tier, under the chain rule the verifier holds ([`TierFile::rule`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TierFile {
    /// The level the entries are keyed by: 1 (level 1's tier, one card) or 2 (the range join's
    /// tier, two cards: [`TierFile::range_rule`]). Set by the file's magic.
    pub first: u8,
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
        let mut rule = Self::base_rule(stop, last);
        rule.extend_from_slice(Self::recut_words().as_bytes());
        rule
    }

    /// The last level's recut as the rule states it.
    fn recut_words() -> String {
        format!(
            " | last level recut v1: heads and selects one table each, rounds in \
             2^{RECUT_ROUND_LOG} chunks and one rounded remainder, where its body is bounded at \
             {RECUT_BODY_LINE} bytes or more"
        )
    }

    /// The release tools' test that a file of rule `old` states this build's chain rule `rule`,
    /// with or without the last level's recut: the only difference a rebuild of its last levels
    /// may have ([`super::lean_plan::TierBuilder::rebuild_entry`]). Never a verifier's: it holds
    /// a file to the whole rule.
    #[cfg(any(not(feature = "blake2b-320"), feature = "designb-v3"))]
    pub(crate) fn is_rule_or_before_recut(old: &[u8], rule: &[u8]) -> bool {
        let words = Self::recut_words();
        let before = rule
            .windows(words.len().max(1))
            .position(|w| w == words.as_bytes())
            .map(|i| [&rule[..i], &rule[i + words.len()..]].concat());
        old == rule || before.is_some_and(|b| old == b)
    }

    /// [`Self::rule`] before the last level's recut: the rule of a file whose entries state no
    /// last level (design W's leaf list, each entry one closing wrap).
    pub(crate) fn base_rule(
        stop: super::levels::LevelStop,
        last: super::last_level::LastLevel,
    ) -> Vec<u8> {
        let tiers = super::wlfm::canon_tiers::rule_digest();
        format!(
            "design B tier chain v2 | stop {stop:?} | last {last:?} | levers {:?} | canon {} | \
             lean tail {:?} / {:?}",
            last.levers(),
            tiers.iter().map(|b| format!("{b:02x}")).collect::<String>(),
            super::levels::level_lean_tail(1),
            super::levels::level_lean_tail(2),
        )
        .into_bytes()
    }

    /// The prover's check of this file against its own run before any card time is spent: a
    /// file built under another chain rule (a compression-4 file under compression 3, say) makes
    /// a proof the verifier refuses at [`super::levels::tier_upper_last`], so the prover refuses
    /// it by name first, in the verifier's words. Completeness only: the verifier's check stays.
    pub(crate) fn check_rule(
        &self,
        stop: super::levels::LevelStop,
        last: super::last_level::LastLevel,
    ) -> Result<(), String> {
        if self.rule == Self::rule(stop, last) {
            Ok(())
        } else {
            Err(
                "the tier file was built under another chain rule (compression, stop, last level, \
                 levers, tier rule or range join): refused"
                    .into(),
            )
        }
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

    /// Whether this range tier file states the chain of `leaves` leaves under `stop` and `last`:
    /// [`Self::range_rule`], which design W's rule starts with too.
    pub(crate) fn is_range_chain(
        &self,
        stop: super::levels::LevelStop,
        last: super::last_level::LastLevel,
        leaves: usize,
    ) -> bool {
        self.rule
            .strip_prefix(&Self::range_rule(stop, last, leaves)[..])
            .is_some_and(|rest| rest.first().is_none_or(|b| !b.is_ascii_digit()))
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(if self.first == 2 { MAGIC_RANGE } else { MAGIC });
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

    /// The file's digest in the key suite (the release pins it,
    /// [`super::verifier_key::key_digest`]): BLAKE3, BLAKE2b-320 under `blake2b-320`.
    pub fn digest(bytes: &[u8]) -> KeyDigest {
        super::verifier_key::key_digest(bytes)
    }

    /// Reads a tier file: its magic, its trailing digest, every entry, the order (strictly
    /// increasing tiers) and nothing after the digest. Every refusal is an error.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < MAGIC.len() + 32 {
            return Err("not a design B tier file (magic)".into());
        }
        other_suite("tier file", &bytes[..MAGIC.len()], MAGICS)?;
        other_suite("range tier file", &bytes[..MAGIC.len()], MAGICS_RANGE)?;
        let first = match &bytes[..MAGIC.len()] {
            m if m == MAGIC => 1,
            m if m == MAGIC_RANGE => 2,
            m if MAGICS_OF_ONE_OUTPUT.iter().any(|old| m == *old) => {
                return Err(
                    "a tier file of version 1, whose entries are for one length of public output: \
                     make it again: refused"
                        .into(),
                );
            }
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
            .map(|_| TierEntry::get(&mut r, first))
            .collect::<Result<Vec<_>, _>>()?;
        if r.left() != 0 {
            return Err("bytes after the tier file's last entry".into());
        }
        for w in entries.windows(2) {
            if tier_bytes(&w[0].l1) >= tier_bytes(&w[1].l1) {
                return Err("the tier file's entries are not in strictly increasing order".into());
            }
        }
        Ok(Self {
            first,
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
    pub fn new_at(first: u8, rule: Vec<u8>, mut entries: Vec<TierEntry>) -> Result<Self, String> {
        if !(1..=2).contains(&first) {
            return Err(format!("a tier file keyed by level {first}"));
        }
        entries.sort_by_key(|e| tier_bytes(&e.l1));
        let mut out: Vec<TierEntry> = Vec::with_capacity(entries.len());
        for e in entries {
            match out.last() {
                Some(p) if p.l1 == e.l1 => {
                    if *p != e {
                        return Err("one tier with two chains".into());
                    }
                }
                _ => out.push(e),
            }
        }
        Ok(Self {
            first,
            rule,
            entries: out,
        })
    }

    /// Refuses a one-card file with an entry whose last level publishes other words than a block's
    /// (its id and state, level 1's columns digest and identity), one row of its PUBLIC table each:
    /// an entry states that table's size, the power of two that holds them. The words are the same
    /// for every program and every public output.
    pub(crate) fn holds_public_words(&self) -> Result<(), String> {
        let words = super::block_node::BlockLayout::top(super::whir_block::STATE_WORDS).total()
            + super::wlfm_leg::DIGEST_PUBLIC_WORDS
            + ID_WORDS;
        self.holds_words(words)
    }

    /// Refuses a file with an entry whose last stated level has another PUBLIC table than one of `words`
    /// public words, a row each, padded to a power of two. The count is the file's kind's: a block's on
    /// one card, a wrap's in design W's list, a join's of so many leaves in a range file.
    pub(crate) fn holds_words(&self, words: usize) -> Result<(), String> {
        /// The PUBLIC table's place among an LFM level's groups.
        const PUBLIC: usize = 7;
        let want = words.next_power_of_two() as u64;
        for (i, e) in self.entries.iter().enumerate() {
            let rows = e.last.lfm_chunks.get(PUBLIC).into_iter().flatten();
            let rows: u64 = rows.map(|&n| u64::from(n)).sum();
            if rows != want {
                return Err(format!(
                    "tier entry {i} has {rows} rows for the public words, its {words} words take \
                     {want}: refused"
                ));
            }
        }
        Ok(())
    }

    /// The entry of tier `t`, or a refusal by name.
    pub fn lookup(&self, t: &LastShape) -> Result<&TierEntry, String> {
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
        .map(|_| {
            Ok(r.take(std::mem::size_of::<Commitment>())?
                .try_into()
                .unwrap())
        })
        .collect()
}

/// The environment word naming the one-card tier file.
const TIERS_ENV: &str = "LAMBDA_DESIGNB_TIERS";
/// ★ The environment word naming the RANGE tier file (design B change U on two cards: the chain
/// above the range join, keyed by the join's tier, [`TierFile::range_rule`]).
const RANGE_TIERS_ENV: &str = "LAMBDA_DESIGNB_RANGE_TIERS";

/// A tier file as this process parsed it: the file, the digest of the bytes parsed and its path.
pub(crate) struct LoadedTiers {
    pub(crate) file: TierFile,
    digest: KeyDigest,
    path: String,
}

/// The tier file at `path` (from `env`), keyed by level `first`; `None` when unset.
fn load_tiers(
    path: Option<std::path::PathBuf>,
    env: &str,
    first: u8,
) -> Result<Option<LoadedTiers>, String> {
    let Some(path) = path else {
        return Ok(None);
    };
    let read = std::fs::read(&path);
    let path = path.display().to_string();
    let bytes = read.map_err(|e| format!("the tier file {path}: {e}"))?;
    let file = TierFile::from_bytes(&bytes)?;
    if file.first != first {
        return Err(format!(
            "{env} names a tier file keyed by level {}, not level {first}: refused",
            file.first
        ));
    }
    let digest = TierFile::digest(&bytes);
    eprintln!(
        "DESIGNB TIERS ({env}): {} entries, digest {}",
        file.entries.len(),
        digest
            .iter()
            .take(8)
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    );
    Ok(Some(LoadedTiers { file, digest, path }))
}

/// The one-card tier file at `path`: [`load_tiers`]'s, with a block's public words in every entry
/// ([`TierFile::holds_public_words`]), which a prover and a verifier are held to alike. Design W's list
/// is held to a wrap's words where it is read ([`super::cluster_levels::WList::from_bytes`]); a range
/// file's words follow from its leaf count, so it is held to them where that count is known
/// ([`super::cluster_levels::range_file_words`]).
fn load_one_card_tiers(path: Option<std::path::PathBuf>) -> Result<Option<LoadedTiers>, String> {
    let loaded = load_tiers(path, TIERS_ENV, 1)?;
    if let Some(l) = &loaded {
        let named = |e| format!("the tier file {} ({TIERS_ENV}): {e}", l.path);
        l.file.holds_public_words().map_err(named)?;
    }
    Ok(loaded)
}

/// The tier file `load` reads at `env`, once a process; `None` when unset.
fn tiers_at(
    cell: &'static std::sync::OnceLock<Result<Option<LoadedTiers>, String>>,
    env: &str,
    load: impl Fn(Option<std::path::PathBuf>) -> Result<Option<LoadedTiers>, String>,
) -> Result<Option<&'static LoadedTiers>, String> {
    cell.get_or_init(|| load(super::bound_files::named(env)))
        .as_ref()
        .map(Option::as_ref)
        .map_err(Clone::clone)
}

/// The one-card tier file as parsed (`LAMBDA_DESIGNB_TIERS`), read once a process.
fn loaded_tiers() -> Result<Option<&'static LoadedTiers>, String> {
    static FILE: std::sync::OnceLock<Result<Option<LoadedTiers>, String>> =
        std::sync::OnceLock::new();
    tiers_at(&FILE, TIERS_ENV, load_one_card_tiers)
}

/// The range tier file as parsed (`LAMBDA_DESIGNB_RANGE_TIERS`), read once a process.
fn loaded_range_tiers() -> Result<Option<&'static LoadedTiers>, String> {
    static FILE: std::sync::OnceLock<Result<Option<LoadedTiers>, String>> =
        std::sync::OnceLock::new();
    tiers_at(&FILE, RANGE_TIERS_ENV, |path| {
        load_tiers(path, RANGE_TIERS_ENV, 2)
    })
}

/// The one-card tier file's digest (of the bytes parsed) in a build that reads it under U.
#[cfg(feature = "canon-tiers")]
pub(crate) fn tiers_digest() -> Result<Option<KeyDigest>, String> {
    if !TIER_KEY {
        return Ok(None);
    }
    Ok(loaded_tiers()?.map(|l| l.digest))
}

/// [`tiers_digest`] of the range tier file.
#[cfg(feature = "canon-tiers")]
pub(crate) fn range_tiers_digest() -> Result<Option<KeyDigest>, String> {
    if !TIER_KEY {
        return Ok(None);
    }
    Ok(loaded_range_tiers()?.map(|l| l.digest))
}

/// The release's tier file (`LAMBDA_DESIGNB_TIERS`), read once a process; `None` when unset.
pub(crate) fn release_tiers() -> Result<Option<&'static TierFile>, String> {
    Ok(loaded_tiers()?.map(|l| &l.file))
}

/// ★ The release's RANGE tier file (`LAMBDA_DESIGNB_RANGE_TIERS`), read once a process; `None`
/// when unset.
pub(crate) fn release_range_tiers() -> Result<Option<&'static TierFile>, String> {
    Ok(loaded_range_tiers()?.map(|l| &l.file))
}

/// The tier file in use (`loaded`, from `env`) held to the key's `pin` (refused by name: unset, no
/// pin, another file). The pin is compared with the digest of the bytes parsed, the ones every
/// lookup reads; the path is never read again.
fn check_pin(
    env: &str,
    loaded: Option<&LoadedTiers>,
    pin: Option<KeyDigest>,
    needs: &str,
) -> Result<(), String> {
    let loaded = loaded
        .ok_or_else(|| format!("design B change U reads the release's tier file: set {env}"))?;
    let hex = |d: &KeyDigest| {
        d.iter()
            .take(8)
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    };
    match pin {
        Some(pin) if pin == loaded.digest => Ok(()),
        Some(pin) => Err(format!(
            "the tier file {} as parsed (digest {}..) is not the one the verifier key pins \
             ({}..): refused",
            loaded.path,
            hex(&loaded.digest),
            hex(&pin)
        )),
        None => Err(format!(
            "the tier file {} (digest {}..): the verifier key pins no such tier file (design B \
             change U needs {needs}): refused",
            loaded.path,
            hex(&loaded.digest)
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
        loaded_tiers()?,
        key.and_then(|k| k.designb_tiers()),
        "a version-4 key",
    )
}

/// ★ Under U on two cards, the RANGE tier file likewise: pinned by a version-5 verifier key.
pub(crate) fn check_range_tiers_pin(
    key: Option<&super::verifier_key::VerifierKey>,
) -> Result<(), String> {
    if !TIER_KEY {
        return Ok(());
    }
    check_pin(
        RANGE_TIERS_ENV,
        loaded_range_tiers()?,
        key.and_then(|k| k.designb_range_tiers()),
        "a version-5 key that pins the range tier file",
    )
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

    /// The rows of a block's public words, and another count: a block has 8 words, and 12 where a
    /// digest takes three words in place of two (40 bytes).
    const OWN_ROWS: u32 = if cfg!(feature = "blake2b-320") { 16 } else { 8 };
    const OTHER_ROWS: u32 = 24 - OWN_ROWS;

    /// A node of the build's width, every byte `x`.
    fn node(x: u8) -> Commitment {
        [x; std::mem::size_of::<Commitment>()]
    }

    fn entry(x: u32) -> TierEntry {
        TierEntry {
            l1: shape(x),
            levels: 3,
            upper_ids: vec![node(x as u8), node(x as u8 + 1)],
            last: shape(x / 2),
            last_roots: vec![node(7)],
        }
    }

    /// A file is a package's only if ONE entry holds the most rows of every chip: not an entry a row short
    /// in one of them, nor two entries that hold them between them.
    #[cfg(all(
        feature = "designb-v3",
        not(any(feature = "test-security", feature = "blake2b-320"))
    ))]
    #[test]
    fn one_entry_holds_the_most_rows_of_every_chip() {
        use super::super::{ladder::MOST_ROWS as MOST, levels::holds_most_rows};
        use crate::lfm::last_level::ProofCompression;
        let level = ProofCompression::Four;
        let with = |change: &dyn Fn(&mut LastShape)| {
            let (chip, lean) = (|c: usize| vec![MOST[c] as u32], 1u32 << 28);
            let mut l1 = LastShape {
                lfm_chunks: (0..8).map(chip).chain([vec![1 << 16]]).collect(),
                b3l: std::array::from_fn(|_| vec![lean]),
                rounds: Some(3),
            };
            change(&mut l1);
            TierEntry { l1, ..entry(8) }
        };
        let asked = |entries: Vec<TierEntry>| {
            let file = TierFile::new(Vec::new(), entries).unwrap();
            holds_most_rows(&file, level.last(), level.stop())
        };
        asked(vec![with(&|_| ())]).expect("the most rows, whole");
        let short = |c: usize| with(&move |l1| l1.lfm_chunks[c][0] -= 1);
        let heads = with(&|l1| l1.b3l[1][0] = 1);
        for file in [
            vec![short(1)],
            vec![heads],
            vec![short(1), short(3)],
            Vec::new(),
        ] {
            let empty = file.is_empty();
            let e = asked(file);
            assert_eq!(e.is_err(), !empty, "an empty file is another rule's: {e:?}");
        }
    }

    /// A file of version 1 is refused by name, and an entry whose last level publishes another
    /// count of words than a block's is refused.
    #[test]
    fn a_tier_file_for_one_output_length_is_refused() {
        for (new, old) in [(MAGIC, b"DBTIER01"), (MAGIC_RANGE, b"DBTIERR1")] {
            let first = if new == MAGIC { 1 } else { 2 };
            let mut e = entry(64);
            e.levels = first + 2;
            let mut bytes = TierFile::new_at(first, b"rule".to_vec(), vec![e])
                .unwrap()
                .to_bytes();
            TierFile::from_bytes(&bytes).expect("this version");
            bytes[..8].copy_from_slice(old);
            let end = bytes.len() - 32;
            let digest = *blake3::hash(&bytes[..end]).as_bytes();
            bytes[end..].copy_from_slice(&digest);
            let e = TierFile::from_bytes(&bytes).unwrap_err();
            assert!(e.contains("a tier file of version 1"), "{e}");
        }
        for (rows, takes) in [(OWN_ROWS, true), (64, false), (OTHER_ROWS, false)] {
            let mut e = entry(64);
            e.last.lfm_chunks = vec![vec![rows]; 8];
            let file = TierFile::new(b"rule".to_vec(), vec![e]).unwrap();
            assert_eq!(file.holds_public_words().is_ok(), takes, "{rows}");
        }
    }

    /// ★ A tier file of the other key suite is refused by name, before anything of it is read.
    #[test]
    fn a_tier_file_of_the_other_suite_is_refused_by_name() {
        let theirs = ["32-byte", "40-byte"][1 - SUITE];
        for (first, magics) in [(1, MAGICS), (2, MAGICS_RANGE)] {
            let mut e = entry(64);
            e.levels = first + 2;
            let mut bytes = TierFile::new_at(first, b"rule".to_vec(), vec![e])
                .unwrap()
                .to_bytes();
            assert_eq!(&bytes[..8], magics[SUITE]);
            TierFile::from_bytes(&bytes).expect("this suite's");
            bytes[..8].copy_from_slice(magics[1 - SUITE]);
            let e = TierFile::from_bytes(&bytes).unwrap_err();
            assert!(e.contains("tier file of the") && e.contains(theirs), "{e}");
        }
    }

    /// ★ The one loader of the one-card tier file, which the prover's lookups and the verifier's pin
    /// check both ask, refuses an entry with another count of public words, also one no proof uses. A
    /// range file has a loader of its own, which does not ask.
    #[test]
    fn a_loaded_one_card_tier_file_has_a_blocks_public_words() {
        let path = |first: u8| {
            let name = format!("tiers-public-{}-{first}", std::process::id());
            std::env::temp_dir().join(name)
        };
        let written = |first: u8, last_rows: u32| {
            let entries = [(16, OWN_ROWS), (64, last_rows)].map(|(l1, rows)| {
                let mut e = entry(l1);
                e.levels = first + 2;
                e.last.lfm_chunks = vec![vec![rows]; 8];
                e
            });
            let file = TierFile::new_at(first, b"rule".to_vec(), entries.to_vec()).unwrap();
            std::fs::write(path(first), file.to_bytes()).unwrap();
            Some(path(first))
        };
        let good = load_one_card_tiers(written(1, OWN_ROWS)).expect("a block's words");
        assert_eq!(good.expect("a file").file.entries.len(), 2);
        let e = load_one_card_tiers(written(1, OTHER_ROWS)).err().expect("refused");
        assert!(e.contains(&format!("{OTHER_ROWS} rows for the public words")), "{e}");
        let range = load_tiers(written(2, OTHER_ROWS), RANGE_TIERS_ENV, 2).expect("a range file");
        assert!(range.is_some());
        std::fs::remove_file(path(2)).unwrap();

        // The process's own reader, in a process where the environment names the file.
        let name =
            "lfm::designb_tier::tests::a_loaded_one_card_tier_file_has_a_blocks_public_words";
        let env = "TIERS_PUBLIC_CHILD";
        if std::env::var_os(env).is_none() {
            let file = written(1, OTHER_ROWS).unwrap();
            let vars = [(env, "1".as_ref()), (TIERS_ENV, file.as_os_str())];
            assert!(!crate::lfm::bound_files::alone(name, &vars), "the parent");
            std::fs::remove_file(path(1)).unwrap();
            return;
        }
        for e in [release_tiers().err(), required_tiers().err()] {
            let e = e.expect("refused");
            assert!(e.contains(&format!("{OTHER_ROWS} rows for the public words")), "{e}");
        }
        std::fs::remove_file(path(1)).unwrap();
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
        other.last_roots = vec![node(8)];
        assert!(TierFile::new(b"r".to_vec(), vec![entry(16), other]).is_err());
    }

    /// A key list has its own bound (`MAX_KEY_CHUNKS`): a 600-chunk key list parses (the
    /// 160-bit ceiling rung 3 states 592), one past the bound is refused by name, and the last
    /// level keeps `MAX_STATED_TABLES`.
    #[test]
    fn key_lists_and_last_level_lists_have_their_own_bounds() {
        let with = |key: usize, last: usize| {
            let mut e = entry(64);
            e.l1.b3l[5] = vec![1; key];
            e.last.b3l[5] = vec![1; last];
            TierFile::from_bytes(&TierFile::new(b"r".to_vec(), vec![e]).unwrap().to_bytes())
        };
        assert_eq!(with(600, 4).unwrap().entries[0].l1.b3l[5].len(), 600);
        assert!(with(MAX_KEY_CHUNKS, MAX_STATED_TABLES).is_ok());
        let e = with(MAX_KEY_CHUNKS + 1, 4).unwrap_err();
        assert!(e.contains("2049 key chunks, past the limit 2048"), "{e}");
        let e = with(600, MAX_STATED_TABLES + 1).unwrap_err();
        assert!(
            e.contains("513 last-level chunks, past the limit 512"),
            "{e}"
        );
    }

    /// The shards of a rebuild merge to a file of the old file's keys, every one and no other.
    #[cfg(any(not(feature = "blake2b-320"), feature = "designb-v3"))]
    #[test]
    fn a_rebuild_merges_to_the_old_files_keys() {
        let file = |e: Vec<TierEntry>| TierFile::new(b"r".to_vec(), e).unwrap().to_bytes();
        let (old, one) = (file(vec![entry(16), entry(32)]), file(vec![entry(16)]));
        let merge = |files: &[Vec<u8>]| {
            crate::lfm::whir_block::lean_plan::merge_tier_files(files, Some(&old))
        };
        assert_eq!(merge(&[one.clone(), file(vec![entry(32)])]).unwrap().0, old);
        for files in [vec![one.clone()], vec![old.clone(), file(vec![entry(64)])]] {
            let e = merge(&files).unwrap_err();
            assert!(e.contains("not the old file's keys"), "{e}");
        }
        assert_eq!(
            crate::lfm::whir_block::lean_plan::merge_tier_files(std::slice::from_ref(&one), None),
            Ok((one, 1))
        );
    }

    /// ★ The pin is held to the bytes parsed, not to a re-read of the path: a file swapped on
    /// disk after the parse is refused under a key that pins the new file, and the parsed file
    /// stays accepted under the key that pins it.
    #[test]
    fn a_tier_file_swapped_after_the_parse_is_held_to_the_parsed_bytes() {
        let a = TierFile::new(b"rule".to_vec(), vec![entry(16)])
            .unwrap()
            .to_bytes();
        let b = TierFile::new(b"rule".to_vec(), vec![entry(32)])
            .unwrap()
            .to_bytes();
        let dir = std::env::temp_dir().join(format!("dbtiers-swap-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("u.tiers");
        std::fs::write(&path, &a).unwrap();
        let loaded = load_tiers(Some(path.clone()), "T", 1)
            .unwrap()
            .expect("the file");
        std::fs::write(&path, &b).unwrap();
        let e = check_pin("T", Some(&loaded), Some(TierFile::digest(&b)), "v4").unwrap_err();
        assert!(e.contains("as parsed"), "{e}");
        check_pin("T", Some(&loaded), Some(TierFile::digest(&a)), "v4").expect("the parsed file");
        assert!(loaded.file.lookup(&shape(16)).is_ok());
        assert!(check_pin("T", Some(&loaded), None, "v4").is_err());
        assert!(check_pin("T", None, Some(TierFile::digest(&a)), "v4").is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A two-level entry with no level below its last stated and no roots reads back as written; its level count must match its identities.
    #[test]
    fn a_two_level_entry_round_trips() {
        let two = TierEntry {
            l1: shape(4),
            levels: 2,
            upper_ids: vec![node(4)],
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
        assert_eq!(back.lookup(&shape(4)).unwrap().last_id().unwrap(), node(4));
        let mut wrong = two;
        wrong.upper_ids.push(node(5));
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

    /// A lean shape of these round, head and select chunks.
    // The BLAKE2b suites' shape has two more fields (empty here).
    #[cfg_attr(
        not(any(feature = "blake2b-256", feature = "blake2b-320")),
        allow(clippy::needless_update)
    )]
    fn lean(
        rounds: &[usize],
        heads: &[usize],
        muxes: &[usize],
    ) -> crate::lfm::b3l_tables::B3lShape {
        crate::lfm::b3l_tables::B3lShape {
            rounds: rounds.to_vec(),
            heads: heads.to_vec(),
            muxes: muxes.to_vec(),
            ..Default::default()
        }
    }

    /// The recut holds every row the chunks held, in one head table, one select table and round
    /// chunks of at most 2^18 rows, and a recut shape is left as it is.
    #[test]
    fn the_recut_holds_every_row_in_fewer_tables() {
        let k = 1024usize;
        for (from, to) in [
            (
                lean(
                    &[128 * k, 128 * k],
                    &[16 * k, 8 * k, 4 * k, 2 * k],
                    &[32 * k, 8 * k, 4 * k, 256],
                ),
                lean(&[256 * k], &[32 * k], &[64 * k]),
            ),
            (
                lean(
                    &[128 * k, 64 * k, 32 * k, 8 * k],
                    &[32 * k, 4 * k],
                    &[32 * k, 16 * k],
                ),
                lean(&[256 * k], &[64 * k], &[64 * k]),
            ),
            (
                lean(&[256 * k, 128 * k], &[32 * k, 16 * k], &[64 * k]),
                lean(&[256 * k, 128 * k], &[64 * k], &[64 * k]),
            ),
            // A chunk over 2^18 rows is cut, and a family with no rows keeps no table.
            (
                lean(&[512 * k, 4 * k], &[128 * k], &[]),
                lean(&[256 * k, 256 * k, 4 * k], &[128 * k], &[]),
            ),
        ] {
            let got = recut_lean(&from);
            assert_eq!(got, to);
            assert_eq!(recut_lean(&got), got);
            for (a, b) in [
                (&from.rounds, &got.rounds),
                (&from.heads, &got.heads),
                (&from.muxes, &got.muxes),
            ] {
                assert!(a.iter().sum::<usize>() <= b.iter().sum::<usize>());
            }
        }
    }

    /// ★ Compression 1 on a level that gives several chains is refused by name in the build that
    /// closes with frontiers, by the call that prepares the level and so before anything of it is
    /// committed or proved. The level is two cards' join, stated by its row counts alone; at a small
    /// block's counts the same call takes it, one chain with the frontier's form. Left out: a real
    /// program's columns and its proof, and one card's last level, which reaches the same check but
    /// cannot be prepared from counts alone.
    #[test]
    #[cfg(feature = "designb-v3")]
    fn compression_one_refuses_several_chains_before_it_proves() {
        use crate::lfm::last_level::ProofCompression;
        use crate::lfm::levels::{ChainKind, build_level_shape};
        use crate::lfm::wlfm::ProgramRows;
        let profile = ProofCompression::One;
        let join = |times: usize| {
            let rows = ProgramRows {
                real: [
                    249, 58797, 144129, 14324, 25065, 48777, 52638, 56, 16724, 24659, 0, 0, 0,
                ]
                .map(|n: usize| n * times),
                width: crate::lfm::compiler::emit_rows(&[], 0, 0)
                    .into_array()
                    .map(|b| b.width),
                greedy_lean_tail: false,
                lean_tail: None,
            };
            let kind = ChainKind::Bound([7; multilinear::whir_hash::WHIR_DIGEST_BYTES]);
            build_level_shape(&rows, Some(3), (profile.stop(), 2), profile.last(), kind)
                .map(|build| build.artifacts.config.format.paths)
        };
        assert_eq!(join(1), Ok(multilinear::whir_chain::PathForm::Frontier));
        let why = join(64).expect_err("several chains taken");
        for part in [
            "chains",
            "compression 1",
            "--compression",
            "LAMBDA_VM_COMPRESSION",
        ] {
            assert!(why.contains(part), "no {part}: {why}");
        }
    }

    /// ★ The path form is no part of a last level's identity, which is the first thing its transcript
    /// absorbs: the prover settles the identity after it stamps the form, the verifier before. And
    /// the verifier's frame takes the stamped level, with no other word of its config changed.
    #[test]
    fn a_last_level_keeps_its_identity_under_the_frontier() {
        use crate::lfm::wlfm::{check_verifier_frame, wlfm_program_id};
        use multilinear::whir_chain::PathForm;
        let last = crate::lfm::last_level::ProofCompression::Four.last();
        let kind = crate::lfm::levels::ChainKind::TierClosing;
        let levers = crate::lfm::levels::levers_bound(last, kind, 3, true);
        let lfm = [512, 131072, 262144, 32768, 32768, 65536, 131072, 64, 65536];
        let b3l = crate::lfm::b3l_tables::B3lShape {
            rounds: vec![1 << 18],
            heads: vec![1 << 15],
            muxes: vec![1 << 16],
            ..Default::default()
        };
        let roots = vec![node(0)];
        let capped = crate::lfm::wlfm::closing_artifacts_from_shape(
            lfm.map(|n| vec![n]).to_vec(),
            b3l,
            last.rate,
            levers,
            Some(3),
            roots,
        )
        .expect("a real file's last level");
        let frontier = capped.clone().with_frontier().expect("host-verified");
        assert_eq!(capped.config.format.paths, PathForm::Capped);
        assert_eq!(frontier.config.format.paths, PathForm::Frontier);
        assert_eq!(wlfm_program_id(&frontier), capped.program_id);
        check_verifier_frame(&capped).expect("the frame under paths");
        check_verifier_frame(&frontier).expect("the frame under the frontier");
        let mut other = frontier;
        other.config.grind.query += 1;
        assert!(
            check_verifier_frame(&other).is_err(),
            "another word of the config"
        );
    }

    /// ★ Which last levels are recut: one whose body bound reaches the line and no other, never a
    /// recut one, and never one the recut would push past the polynomials the format opens (the
    /// W join whose fixed prefix would take a second one).
    #[test]
    fn a_last_level_is_recut_at_the_line_and_only_where_the_format_proves_it() {
        use crate::lfm::last_level::ProofCompression;
        let k = 1024usize;
        let lfm = |rows: [usize; 9]| rows.map(|n| vec![n]).to_vec();
        let one_card = lfm([
            512,
            128 * k,
            256 * k,
            32 * k,
            32 * k,
            64 * k,
            128 * k,
            64,
            64 * k,
        ]);
        let cut = lean(
            &[128 * k, 128 * k],
            &[16 * k, 8 * k, 4 * k, 2 * k],
            &[32 * k, 8 * k, 4 * k, 256],
        );
        let four = ProofCompression::Four.last();
        let at = |line: usize, shape: &crate::lfm::b3l_tables::B3lShape| {
            recut_from(line, &one_card, shape, four, 3, Some(3))
        };
        let body = last_price(&one_card, cut.clone(), four, 3, Some(3))
            .expect("the released shape")
            .0;
        assert_eq!(at(body, &cut), Some(recut_lean(&cut)));
        assert_eq!(at(body + 1, &cut), None);
        assert_eq!(at(0, &recut_lean(&cut)), None);
        let recut_body = last_price(&one_card, recut_lean(&cut), four, 3, Some(3))
            .expect("the recut shape")
            .0;
        assert!(recut_body < body, "{recut_body} >= {body}");
        let w_join = lfm([
            512,
            256 * k,
            1024 * k,
            128 * k,
            64 * k,
            256 * k,
            256 * k,
            128,
            64 * k,
        ]);
        let wide = lean(
            &[256 * k, 128 * k, 64 * k, 32 * k],
            &[64 * k, 16 * k, 4 * k],
            &[64 * k, 32 * k, 16 * k, 2 * k],
        );
        let three = ProofCompression::Three.last();
        assert!(last_price(&w_join, wide.clone(), three, 3, Some(3)).is_ok());
        assert!(last_price(&w_join, recut_lean(&wide), three, 3, Some(3)).is_err());
        assert_eq!(recut_from(0, &w_join, &wide, three, 3, Some(3)), None);
    }

    /// ★ A level that fits the wrap but whose instruction columns nearly fill a power of two and spill
    /// into a second polynomial (33,265,760 cells of 2^25, in the table order) is not a chain's last:
    /// the last level opens them as one, so a prover fails on it after its tier entry was made. The
    /// same level with half as many select rows, which fit, is the last.
    #[test]
    fn a_level_whose_fixed_columns_spill_does_not_end_a_chain() {
        use crate::lfm::levels::{self, ChainKind, LevelStop};
        use crate::lfm::wlfm::{
            WlfmPrebuild, WlfmPrep, closing_artifacts_from_shape, closing_stack_layout,
        };
        let last = crate::lfm::last_level::ProofCompression::Four.last();
        let k = 1024usize;
        // The level's build under any levers, from its shape: as many roots as its stack has trees.
        let level = |muxes: usize| {
            let rows = [1, 512, 512, 64, 128, 128, 64, 0, 256];
            let lfm: Vec<Vec<usize>> = rows.map(|n| vec![(n * k).max(32)]).to_vec();
            let b3l = lean(&[64 * k, 64 * k], &[32 * k], &[muxes]);
            move |rate, levers| {
                (1..4)
                    .find_map(|roots| {
                        let roots = vec![node(0); roots];
                        closing_artifacts_from_shape(
                            lfm.clone(),
                            b3l.clone(),
                            rate,
                            levers,
                            Some(2),
                            roots,
                        )
                        .ok()
                    })
                    .map(WlfmPrebuild::of_shape)
                    .ok_or_else(|| "a level's shape".to_string())
            }
        };
        let decided = |muxes: usize| {
            let levers = levels::levers_bound(last, ChainKind::TierClosing, 2, true);
            let build = level(muxes)(last.rate, levers).expect("its shape");
            let a = build.artifacts();
            assert!(
                levels::fits_wrap(a, last.rate, 2).expect("a size"),
                "it fits"
            );
            let (_, fixed) =
                closing_stack_layout(&a.counts, &a.table_num_vars, &a.config).expect("a layout");
            let stop = LevelStop::Wrap { polys: 2 };
            let kind = ChainKind::TierClosing;
            let built = levels::prepare_as_level_bound(stop, 2, last, kind, level(muxes));
            let prep = built.expect("a level").artifacts().prep;
            (fixed.num_polys(), prep)
        };
        assert_eq!(
            decided(128 * k),
            (2, WlfmPrep::Closing),
            "closed by another"
        );
        assert_eq!(decided(64 * k), (1, WlfmPrep::ClosingHost), "the last");
    }

    /// Why a rebuild holds an entry past the wrap's stop
    /// ([`crate::lfm::levels::holds_old_last`]): the last level of entry 60 of design W's released
    /// one-card file fits the wrap as the chain's stop decision reads it, and does not once recut,
    /// its heads padded to twice their table. The entry states the recut shape.
    #[test]
    fn a_recut_last_level_may_not_fit_the_wrap_its_chain_took() {
        use crate::lfm::{last_level::ProofCompression, levels};
        let last = ProofCompression::Three.last();
        let levers = levels::levers_bound(last, levels::ChainKind::TierClosing, 2, true);
        let (k, m) = (1024usize, 1024 * 1024);
        let lfm = || {
            let rows = |n: &[usize]| n.to_vec();
            vec![
                rows(&[512]),
                rows(&[256 * k]),
                rows(&[512 * k, 64 * k]),
                rows(&[64 * k]),
                rows(&[128 * k]),
                rows(&[256 * k]),
                rows(&[m / 2]),
                rows(&[64]),
                rows(&[64 * k]),
            ]
        };
        let cut = lean(
            &[256 * k, 128 * k, 64 * k, 32 * k, 16 * k],
            &[64 * k, 8 * k, 4 * k],
            &[64 * k, 32 * k, 8 * k, 512],
        );
        let recut = recut_lean(&cut);
        assert_eq!(
            recut,
            lean(&[256 * k, 256 * k], &[128 * k], &[128 * k]),
            "the released entry's tables"
        );
        // The rule's price reads the query counts: the test posture's few stay under its line.
        if !crate::security_posture::TEST_POSTURE {
            let by_rule = last_recut(&lfm(), &cut, last, 2, Some(2));
            assert_eq!(by_rule.as_ref(), Some(&recut), "recut under the rule");
        }
        let fits = |b3l: &crate::lfm::b3l_tables::B3lShape| {
            let a = crate::lfm::wlfm::closing_artifacts_from_shape(
                lfm(),
                b3l.clone(),
                last.rate,
                levers,
                Some(2),
                vec![[0u8; std::mem::size_of::<Commitment>()]],
            )
            .expect("the released shape");
            levels::fits_wrap(&a, last.rate, 2).expect("a wrap")
        };
        assert!(fits(&cut), "the stop decision takes the level");
        assert!(!fits(&recut), "its recut tables would not be taken");
    }

    /// A range leaf's last-level format is no published profile's (the range leaf test).
    /// The prover's rule check: a one-card file built under compression 4 is refused under
    /// compression 3 (design W's release), in the verifier's words, and taken under its own.
    #[test]
    fn a_tier_file_of_another_compression_is_refused_before_proving() {
        use crate::lfm::last_level::ProofCompression;
        let (c3, c4) = (ProofCompression::Three, ProofCompression::Four);
        let f4 = TierFile::new(TierFile::rule(c4.stop(), c4.last()), vec![entry(16)]).unwrap();
        assert!(f4.check_rule(c4.stop(), c4.last()).is_ok());
        // A rebuild of the last levels reads a file of this rule or of the rule before the recut
        // (a one-card and a range file's), and of no other compression or leaf count.
        // Not under blake2b-320: that build has no tier file tools.
        #[cfg(any(not(feature = "blake2b-320"), feature = "designb-v3"))]
        {
            let range = |c: ProofCompression, n| TierFile::range_rule(c.stop(), c.last(), n);
            let of_two = String::from_utf8(range(c4, 2)).unwrap();
            let before = of_two.replace(&TierFile::recut_words(), "").into_bytes();
            let one_before = TierFile::base_rule(c4.stop(), c4.last());
            assert!(TierFile::is_rule_or_before_recut(&one_before, &f4.rule));
            for old in [&before, &range(c4, 2)] {
                assert!(TierFile::is_rule_or_before_recut(old, &range(c4, 2)));
                for other in [range(c3, 2), range(c4, 3), f4.rule.clone()] {
                    assert!(!TierFile::is_rule_or_before_recut(old, &other));
                }
            }
        }
        // The rule the key pins states the last level's recut: its chunk and its line.
        let rule = String::from_utf8(f4.rule.clone()).unwrap();
        for word in [
            format!("in 2^{RECUT_ROUND_LOG} chunks"),
            format!("bounded at {RECUT_BODY_LINE} bytes"),
        ] {
            assert!(rule.contains(&word), "{rule}");
        }
        let e = f4.check_rule(c3.stop(), c3.last()).unwrap_err();
        assert!(e.contains("another chain rule"), "{e}");
        let f3 = TierFile::new(TierFile::rule(c3.stop(), c3.last()), vec![entry(16)]).unwrap();
        assert!(f3.check_rule(c3.stop(), c3.last()).is_ok());
        assert!(f3.check_rule(c4.stop(), c4.last()).is_err());
    }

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
