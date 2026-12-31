//! The LFM eDSL: typed SSA handles over write-once cells.
//!
//! The builder is an ordinary Rust API that *emits instructions*; host-side
//! `for` loops unroll and nothing loop-shaped reaches the machine. Every
//! emitted destination gets the next dense address (SSA — uniqueness and
//! acyclicity by construction), every operand use bumps that cell's read
//! count, and the compiler later backfills the counts as the static
//! multiplicities the write-once memory argument needs.

use std::collections::HashMap;

use math::field::traits::IsPrimeField;

use crate::tables::types::{EXT_DEGREE, FE, FEE, GoldilocksField};

use super::edsl::WrapHash;
use super::instr::{Addr, ArenaId, BaseOp, ExtOp, Instr};
use super::layout;
use super::word::{LfmWord, base_word, ext_word};

/// A cell holding a base field value `(v, 0, 0, 0)`.
#[derive(Debug, Clone, Copy)]
pub struct Felt(pub(crate) Addr);
/// A cell holding an Fp3 value `(a0, a1, a2, 0)`.
#[derive(Debug, Clone, Copy)]
pub struct Ext(pub(crate) Addr);
/// A cell holding a digest (all four lanes).
#[derive(Debug, Clone, Copy)]
pub struct DigestVal(pub(crate) Addr);
/// An untyped word cell.
#[derive(Debug, Clone, Copy)]
pub struct Cell(pub(crate) Addr);
/// A cell holding a boolean `(b, 0, 0, 0)`, `b ∈ {0, 1}`.
#[derive(Debug, Clone, Copy)]
pub struct Bit(pub(crate) Addr);

/// A cap table's handle ([`LfmBuilder::cap_table`]): the cell its reads take
/// the table's tag from, and the table's node count.
#[derive(Debug, Clone, Copy)]
pub struct CapHandle {
    cell: Felt,
    nodes: usize,
}

impl CapHandle {
    /// The table's node count.
    pub fn nodes(&self) -> usize {
        self.nodes
    }
}

/// The chaining value of a [`LfmBuilder::b3_compress`].
#[derive(Debug, Clone, Copy)]
pub enum B3Cv {
    /// BLAKE3's IV: nothing read.
    Iv,
    /// Two words of four `u32` lanes: `h[0..4]`, then `h[4..8]` (a digest,
    /// or a midstate constant).
    Words([Cell; layout::b3l::DIGEST_WORDS]),
}

/// The chaining value of a [`LfmBuilder::b2_compress`].
#[derive(Debug, Clone, Copy)]
pub enum B2Cv {
    /// The parameter-block IV for the call's output length: nothing read.
    Iv,
    /// Four words of four `u32` lanes: `h[0..8]` as little-endian halves (a previous block's
    /// `h'`).
    Words([Cell; 4]),
}

/// One 64-byte half of a [`LfmBuilder::b2_compress`] block.
#[derive(Debug, Clone, Copy)]
pub enum B2Half {
    /// Four words of four `u32` lanes, each little-endian in the block.
    Lanes([Cell; 4]),
    /// Two words of four field elements, each its canonical value's eight big-endian bytes.
    Felts([Cell; 2]),
}

/// The byte counter of a [`LfmBuilder::b2_compress_at`].
#[derive(Debug, Clone, Copy)]
pub enum B2Count {
    /// A program constant: the immediate mode.
    Imm(u64),
    /// The count held by a word `(base_lo, base_hi, 0, 0)` (`u32` lanes) plus a constant
    /// transition `delta < 2^32`: the data-counter mode, for a counter the program computes
    /// (a resumed stream's length).
    Word { base: Cell, delta: u32 },
}

/// What a [`LfmBuilder::b2_compress`] writes: `h'` as four words, and when asked the tail word
/// `(h'_8, h'_9, 0, 0)` and the first 32 digest bytes reversed as two words.
#[derive(Debug, Clone, Copy)]
pub struct B2Out {
    pub words: [Cell; 4],
    pub tail: Option<Cell>,
    pub rev: Option<[Cell; 2]>,
}

/// The 64-byte block of a [`LfmBuilder::b3_compress`].
#[derive(Debug, Clone, Copy)]
pub enum B3Block {
    /// Four words of four `u32` lanes: `m[0..16]`, each little-endian in the
    /// block.
    Lanes([Cell; layout::b3l::LANE_WORDS]),
    /// Two words of four field elements: eight felts, each its canonical
    /// value's eight big-endian bytes in the block.
    Felts([Cell; layout::b3l::FELT_WORDS]),
}

macro_rules! handle_addr {
    ($($t:ty),*) => {$(
        impl $t {
            /// The underlying cell address.
            pub fn addr(&self) -> Addr { self.0 }
            /// Erase the type: any handle is a word cell.
            pub fn as_cell(&self) -> Cell { Cell(self.0) }
        }
    )*};
}
handle_addr!(Felt, Ext, DigestVal, Cell, Bit);

impl Bit {
    /// A bit is a valid base felt.
    pub fn as_felt(&self) -> Felt {
        Felt(self.0)
    }
}

impl Cell {
    /// Reinterpret as a digest cell.
    pub fn as_digest(&self) -> DigestVal {
        DigestVal(self.0)
    }

    /// Reinterpret as an ext value. Sound by construction: on the cubic every
    /// ext-typed bus receive carries a constant zero in lane 3, so a word whose
    /// lane 3 is nonzero makes the program unprovable (and the executor
    /// errors). Under the PoC feature `ext4` the quartic uses all four lanes:
    /// every word is an ext value and no lane is left free (EXT4-MAP section 10).
    pub fn as_ext(&self) -> Ext {
        Ext(self.0)
    }
}

impl Felt {
    /// A base cell `(v, 0, 0, 0)` is a valid ext cell `(v, 0, 0)`.
    pub fn as_ext(&self) -> Ext {
        Ext(self.0)
    }
}

/// Declared arena lengths (in words), fixed at build time. The executor
/// checks supplied arenas against this schema; the admission validator checks
/// every `Hint` lands inside it.
#[derive(Debug, Clone, Default)]
pub struct ArenaSchema {
    pub lens: Vec<u32>,
}

/// Everything the compiler needs: the emitted instructions plus the builder's
/// bookkeeping. Fields are public so tests can hand-build malformed sources
/// to exercise the compiler's invariant panics.
#[derive(Debug)]
pub struct LfmProgramSource {
    pub instrs: Vec<Instr>,
    pub num_addrs: u64,
    /// Count reads in a dense array because [`LfmBuilder::alloc`] assigns contiguous addresses.
    pub read_counts: Vec<u64>,
    pub arena_schema: ArenaSchema,
    pub public_len: u32,
}

#[cfg(all(test, feature = "parallel"))]
thread_local! {
    pub(super) static SEED_INSERT_TIME: std::cell::Cell<std::time::Duration> =
        const { std::cell::Cell::new(std::time::Duration::ZERO) };
}

/// The builder's maps' hasher: a folded multiply (`foldhash`'s mix) under a seed drawn once a
/// process, so a proof cannot aim its values at one bucket. No map of the builder is iterated in
/// an order that reaches the program (`outside` is sorted at the seal), so the hasher moves no
/// row; it replaces SipHash, which was most of a constant lookup's cost.
#[derive(Clone, Copy)]
pub(crate) struct WordState(u64);

impl Default for WordState {
    fn default() -> Self {
        static SEED: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        WordState(*SEED.get_or_init(|| {
            use std::hash::BuildHasher;
            std::collections::hash_map::RandomState::new().hash_one(0x5eed_u64) | 1
        }))
    }
}

impl std::hash::BuildHasher for WordState {
    type Hasher = WordH;
    #[inline(always)]
    fn build_hasher(&self) -> WordH {
        WordH(self.0)
    }
}

/// [`WordState`]'s hasher.
pub(crate) struct WordH(u64);

impl WordH {
    #[inline(always)]
    fn mix(&mut self, v: u64) {
        let p = u128::from(self.0 ^ v) * u128::from(0x9E37_79B9_7F4A_7C15_u64);
        self.0 = (p as u64) ^ ((p >> 64) as u64);
    }
}

impl std::hash::Hasher for WordH {
    #[inline(always)]
    fn finish(&self) -> u64 {
        let p = u128::from(self.0) * u128::from(0xA076_1D64_78BD_642F_u64);
        (p as u64) ^ ((p >> 64) as u64)
    }
    #[inline(always)]
    fn write(&mut self, b: &[u8]) {
        let mut c = b.chunks_exact(8);
        for w in &mut c {
            self.mix(u64::from_le_bytes(w.try_into().unwrap()));
        }
        let r = c.remainder();
        if !r.is_empty() {
            let mut w = [0u8; 8];
            w[..r.len()].copy_from_slice(r);
            self.mix(u64::from_le_bytes(w) ^ (r.len() as u64) << 59);
        }
    }
    #[inline(always)]
    fn write_u64(&mut self, v: u64) {
        self.mix(v);
    }
    #[inline(always)]
    fn write_usize(&mut self, v: usize) {
        self.mix(v as u64);
    }
    #[inline(always)]
    fn write_u32(&mut self, v: u32) {
        self.mix(u64::from(v));
    }
    #[inline(always)]
    fn write_u128(&mut self, v: u128) {
        self.mix(v as u64);
        self.mix((v >> 64) as u64);
    }
}

pub(crate) type WordMap<K, V> = HashMap<K, V, WordState>;
pub(crate) type WordSet<K> = std::collections::HashSet<K, WordState>;

#[derive(Default)]
pub struct LfmBuilder {
    instrs: Vec<Instr>,
    next_addr: u64,
    const_pool: WordMap<[u64; 4], Addr>,
    /// Parallel to the address space; see [`LfmProgramSource::read_counts`].
    read_counts: Vec<u64>,
    arena_schema: ArenaSchema,
    public_len: u32,
    /// The wrap hash belongs to the whole program. Every Merkle and transcript emitter reads this
    /// choice so commitments and replay stay aligned.
    wrap_hash: WrapHash,
    /// Whether the program takes the lean tables' one-output selects and
    /// indexed cap reads ([`Self::with_b3_lean`]). Every BLAKE3 compression is
    /// a lean table's ([`Self::b3_compress`]) either way. Off by default.
    b3_lean: bool,
    /// How a BLAKE3 opening is checked against its tree's cap, when the
    /// program's deriver names it ([`Self::with_cap_mux`]); `None` takes the
    /// packed check ([`super::merkle_cap::CapMux::Packed`]).
    cap_mux: Option<super::merkle_cap::CapMux>,
    /// Cap tables emitted so far ([`Self::cap_table`]): the next one's tag.
    cap_tables: u32,
    /// The first address [`Self::read_counts`] counts: 0, or where the last
    /// [`Self::seal`] left off. Reads below it are counted in `outside`.
    base: u64,
    /// Reads, since the last seal, of addresses below `base`, by address.
    outside: WordMap<u64, u64>,
    /// Instructions handed over by seals so far.
    sealed: usize,
    /// A count pass's counter, when the builder counts instead of holding
    /// ([`Self::count_from_here`]).
    #[cfg(feature = "parallel")]
    counting: Option<Box<super::pieces::ChunkCounter>>,
    /// A part's folder, when the builder folds instead of holding
    /// ([`Self::fold_from_here`]).
    #[cfg(feature = "parallel")]
    folding: Option<Box<super::pieces::PartFolder<std::sync::Arc<super::pieces::LevelFrame>>>>,
    /// Lane 134 (whole-group masks): while set, every division is GATED by the presence cell
    /// `p` ([`Self::set_gate`]): `a / b` is emitted as `(a·p) / (b + 1 − p)`, the same constraint
    /// at `p = 1` and a satisfiable one (`0 / (b + 1)`) at `p = 0`. Every assert is a division
    /// (`assert_eq` is `diff / 0`), so an absent position's checks are vacuous. Holds `p`, `1 − p`
    /// and `1 − p` as an extension element.
    gate: Option<(Felt, Felt, Ext)>,
    /// Lane 134: under a gate, the cells known boolean whatever the witness (bit decompositions'
    /// bits): a select or cap read on them needs no gating.
    gate_bits: WordSet<u64>,
    /// Lane 134: every interned constant's address.
    const_addrs: WordSet<u64>,
    /// Per-instance values are fresh rows ([`Self::with_uniform_literals`]).
    uniform: bool,
    /// The fresh constants' addresses since the last seal, ascending.
    fresh: Vec<u64>,
    /// Those of [`Self::fresh`] that answer a pooled request the closed pool lacked, ascending: a
    /// piece template's row there stands only while the pool still lacks its word.
    #[cfg(any(test, feature = "canon-tiers"))]
    pool_fresh: Vec<u64>,
    /// Rule 2 of the closed level 1 ([`Self::close_pool`]): past the release constants, a
    /// constant the pool lacks is a fresh row (a literal slot), never interned.
    pool_closed: bool,
    /// Where the release constants end ([`Self::close_pool`]: the next address when the pool
    /// closed; 0 while open). A piece template names a constant by address only below it.
    #[cfg(any(test, feature = "canon-tiers"))]
    release_end: u64,
    /// The program reserves address 0 as the witness multiplicities' sink
    /// ([`Self::with_witness_mult`]); a piece library's mode.
    #[cfg(any(test, feature = "canon-tiers"))]
    witness_mult: bool,
    /// While an admitted K / C body runs: each code constant's canonical word and its row as the
    /// body's key decides it ([`Self::set_kc_codes`], each checked against the pool there); the
    /// body's code requests read these, none the pool.
    kc_codes: Option<KcCodes>,
    /// The closed pool by address ([`Self::close_pool`]): the canonical word at each address from
    /// `closed_lo` on ([`NO_WORD`] where none), so [`Self::release_row`] checks a decided row by
    /// address. Empty when the pool is sparse; dropped on any pool change after the close.
    closed_words: Vec<[u64; 4]>,
    closed_lo: u64,
    /// [`Self::closed_pool_digest`] of the index as [`Self::index_closed_pool`] built it (read only
    /// while the index is held).
    #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
    closed_digest: Option<super::verifier_key::KeyDigest>,
    /// The body crate's pieces ([`kc_piece`]): `None` runs every piece's body as today.
    #[cfg(any(test, feature = "canon-tiers"))]
    pieces: Option<Box<kc_piece::PieceLib>>,
}

/// A slot of [`LfmBuilder::closed_words`] that holds no word: no canonical lane reaches `u64::MAX`.
const NO_WORD: [u64; 4] = [u64::MAX; 4];

/// An admitted K / C body's code rows ([`LfmBuilder::set_kc_codes`]): by word, and the rows of
/// zero and one (most code requests) apart, read without a lookup.
#[derive(Default)]
struct KcCodes {
    /// The decided rows' digest (BLAKE3 of every word and its row, ascending by word), in a piece's
    /// exact key ([`kc_piece`]: the builds that take pieces).
    #[cfg(any(test, feature = "canon-tiers"))]
    digest: [u64; 4],
    rows: WordMap<[u64; 4], u64>,
    zero: Option<u64>,
    one: Option<u64>,
}

#[cfg(any(test, feature = "canon-tiers"))]
impl KcCodes {
    /// [`Self::digest`] of these decided rows.
    fn digest_of(rows: &WordMap<[u64; 4], u64>) -> [u64; 4] {
        let mut sorted: Vec<(&[u64; 4], &u64)> = rows.iter().collect();
        sorted.sort_unstable();
        let mut h = blake3::Hasher::new();
        h.update(b"KCCODES1");
        for (word, row) in sorted {
            for x in word.iter().chain([row]) {
                h.update(&x.to_le_bytes());
            }
        }
        let d = h.finalize();
        core::array::from_fn(|i| {
            u64::from_le_bytes(core::array::from_fn(|k| d.as_bytes()[8 * i + k]))
        })
    }
}

#[cfg(any(test, feature = "canon-tiers"))]
pub(crate) mod kc_piece;

/// Census: one constant request, its caller, its canonical word and whether it made a row.
#[cfg(test)]
pub(crate) type ConstLogEntry = (&'static std::panic::Location<'static>, [u64; 4], bool);

#[cfg(test)]
thread_local! {
    /// Census: every constant asked for while set ([`ConstLogEntry`]).
    pub(crate) static CONST_LOG: std::cell::RefCell<Option<Vec<ConstLogEntry>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
#[track_caller]
fn const_log(key: [u64; 4], miss: bool) {
    let at = std::panic::Location::caller();
    CONST_LOG.with(|log| {
        if let Some(log) = log.borrow_mut().as_mut() {
            log.push((at, key, miss));
        }
    });
}

/// A builder's part folder ([`LfmBuilder::fold_from_here`]).
#[cfg(feature = "parallel")]
pub(crate) type BuilderFolder =
    Box<super::pieces::PartFolder<std::sync::Arc<super::pieces::LevelFrame>>>;

/// [`LfmBuilder::finish`]'s select pass over `instrs`, a whole program or a
/// part of one: each select of which exactly one output is `unread` becomes
/// the one-output select of the other ([`Instr::Mux`]). The caller decides
/// that the pass applies (a lean program with lean compressions).
pub(crate) fn one_output_selects(instrs: &mut [Instr], unread: impl Fn(Addr) -> bool) {
    for instr in instrs {
        if let Instr::Select {
            bit,
            out_l,
            out_r,
            in_l,
            in_r,
            ..
        } = *instr
        {
            *instr = match (unread(out_l), unread(out_r)) {
                (false, true) => Instr::Mux {
                    bit,
                    out: out_l,
                    in_l,
                    in_r,
                    mult: 0,
                },
                // `out_r = bit ? in_l : in_r`: the same mux, arms swapped.
                (true, false) => Instr::Mux {
                    bit,
                    out: out_r,
                    in_l: in_r,
                    in_r: in_l,
                    mult: 0,
                },
                _ => continue,
            };
        }
    }
}

impl LfmBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Choose the program's wrap hash before emitting instructions. Its leaf, parent and transcript
    /// constructions must use the same configuration.
    pub fn with_wrap_hash(mut self, wrap_hash: WrapHash) -> Self {
        assert!(
            self.instrs.is_empty() && self.sealed == 0 && self.next_addr == 0,
            "the wrap hash is program shape and must be chosen before emission"
        );
        self.wrap_hash = wrap_hash;
        self
    }

    /// ★ A program for a level under witness multiplicities
    /// ([`super::wlfm::WlfmLevers::witness_mult`]): address 0 is reserved as the
    /// SINK, written by no instruction and so read by none
    /// (`validator::check_witness_mult`). Padding rows and absent send slots
    /// carry address 0, so a count the prover puts there lands where no read
    /// can take it. Program shape, so chosen before emission.
    pub fn with_witness_mult(mut self) -> Self {
        assert!(
            self.instrs.is_empty() && self.sealed == 0 && self.next_addr == 0,
            "the sink is program shape and must be reserved before emission"
        );
        let sink = self.alloc();
        debug_assert_eq!(sink.0, 0);
        #[cfg(any(test, feature = "canon-tiers"))]
        {
            self.witness_mult = true;
        }
        self
    }

    /// Take the lean tables' one-output selects and indexed cap reads.
    pub fn with_b3_lean(mut self, lean: bool) -> Self {
        assert!(
            self.instrs.is_empty() && self.sealed == 0 && self.next_addr == 0,
            "the lean tables are program shape and must be chosen before emission"
        );
        self.b3_lean = lean;
        self
    }

    /// Check BLAKE3 openings against their caps in `mode`: a verifier's
    /// derivation names it, so nothing outside the derivation chooses the
    /// program a proof is checked against.
    /// Program shape, so chosen before emission like the wrap hash.
    pub fn with_cap_mux(mut self, mode: super::merkle_cap::CapMux) -> Self {
        assert!(
            self.instrs.is_empty() && self.sealed == 0 && self.next_addr == 0,
            "the cap check is program shape and must be chosen before emission"
        );
        self.cap_mux = Some(mode);
        self
    }

    /// The cap check this program's deriver named ([`Self::with_cap_mux`]).
    pub fn cap_mux(&self) -> Option<super::merkle_cap::CapMux> {
        self.cap_mux
    }

    /// Whether this program takes the lean tables' one-output selects and
    /// indexed cap reads: a program built [`Self::with_b3_lean`].
    pub fn b3_lean(&self) -> bool {
        self.b3_lean
    }

    /// The byte hash this program's commitment layer runs.
    pub fn wrap_hash(&self) -> WrapHash {
        self.wrap_hash
    }

    /// The instructions emitted so far (since the last [`Self::seal`], when
    /// the builder seals), in program order: what a part of the program
    /// spends by chip is the slice it emitted.
    pub fn instrs(&self) -> &[Instr] {
        &self.instrs
    }

    /// Pushes one instruction; a counting builder ([`Self::count_from_here`])
    /// seals and counts what it holds whenever it holds a chunk's worth.
    fn push_instr(&mut self, instr: Instr) {
        // Walk census (r3d): a stripped builder only counts what it is asked to push.
        #[cfg(any(test, feature = "canon-tiers"))]
        if census_hook::strip() {
            // Schedule v2's value capture: a stripped part's literal rows, in order.
            if let Instr::Const { value, .. } = &instr {
                #[cfg(test)]
                census_hook::branch("lit", true);
                census_hook::CAPTURE.with(|c| {
                    if let Some(v) = c.borrow_mut().as_mut() {
                        v.extend(value.iter().map(|x| GoldilocksField::canonical(x.value())));
                    }
                });
            }
            // Change L: the stripped part's structural stream, digested as it is emitted.
            census_hook::STREAM.with(|s| {
                if let Some(d) = s.borrow_mut().as_mut() {
                    d.instr(&instr);
                }
            });
            drop(instr);
            census_hook::bump_stripped();
            return;
        }
        self.instrs.push(instr);
        census_hook::bump();
        #[cfg(feature = "parallel")]
        if self
            .counting
            .as_ref()
            .is_some_and(|c| self.instrs.len() >= c.every())
        {
            let piece = self.seal();
            if let Some(c) = self.counting.as_mut() {
                c.absorb(piece);
            }
        }
        #[cfg(feature = "parallel")]
        if let Some(folder) = self.folding.as_mut()
            && self.instrs.len() >= folder.every()
        {
            folder.note_fresh(&self.fresh);
            self.fresh.clear();
            #[cfg(any(test, feature = "canon-tiers"))]
            self.pool_fresh.clear();
            folder.absorb(&self.instrs);
            self.sealed += self.instrs.len();
            self.instrs.clear();
        }
    }

    /// From here on, hands every `every` instructions emitted ([`super::pieces::PartFolder::every`])
    /// to `folder`, which checks and folds them, and drops them; the read
    /// counts and the reads below the part are kept for the part's end
    /// ([`Self::finish_folding`]). The emission is the same instruction for
    /// instruction. Refused unless the builder holds no instruction and
    /// neither counts nor folds.
    #[cfg(feature = "parallel")]
    pub(crate) fn fold_from_here(&mut self, folder: BuilderFolder) -> Result<(), String> {
        if !self.instrs.is_empty() || self.counting.is_some() || self.folding.is_some() {
            return Err("a builder folds a part from a seal, once".into());
        }
        self.folding = Some(folder);
        Ok(())
    }

    /// The folder, with what is still held handed to it, and the part sealed:
    /// its addresses, the builder's read counts of its cells and of the cells
    /// below it (no instruction).
    #[cfg(feature = "parallel")]
    pub(crate) fn finish_folding(&mut self) -> Option<(BuilderFolder, super::pieces::SealedPiece)> {
        let mut folder = self.folding.take()?;
        folder.note_fresh(&self.fresh);
        self.clear_fresh();
        folder.absorb(&self.instrs);
        self.sealed += self.instrs.len();
        self.instrs.clear();
        Some((folder, self.seal()))
    }

    /// From here on, counts what is emitted instead of holding it: what is
    /// held now (the front, counted apart) is sealed and dropped, then
    /// every `every` instructions are sealed and handed to a counter of the
    /// part from the next address on, after a front of `front_end`
    /// addresses ([`super::pieces::ChunkCounter`]): it keeps the part's
    /// counts and, a select, its outputs' reads so far, and drops the
    /// instructions. The emission is the same instruction for instruction
    /// (a seal only moves buffers). Once a builder.
    #[cfg(feature = "parallel")]
    pub(crate) fn count_from_here(&mut self, every: usize, front_end: u64) {
        assert!(
            self.counting.is_none(),
            "a builder counts one part: its counter is set once"
        );
        drop(self.seal());
        self.counting = Some(Box::new(super::pieces::ChunkCounter::new(
            every,
            front_end,
            self.next_addr,
        )));
    }

    /// The counter, with what is still held sealed and counted.
    #[cfg(feature = "parallel")]
    pub(crate) fn finish_counting(&mut self) -> Option<super::pieces::ChunkCounter> {
        let mut counter = self.counting.take()?;
        let piece = self.seal();
        counter.absorb(piece);
        Some(*counter)
    }

    /// Every instruction emitted, sealed or not.
    pub fn emitted(&self) -> usize {
        self.sealed + self.instrs.len()
    }

    /// The next address the builder hands out: the addresses so far.
    #[cfg(feature = "parallel")]
    pub(crate) fn next_addr(&self) -> u64 {
        self.next_addr
    }

    /// How often each address from the last seal on was read so far, by
    /// address from there.
    #[cfg(feature = "parallel")]
    pub(crate) fn read_counts(&self) -> &[u64] {
        &self.read_counts
    }

    /// The fresh constants' addresses since the last seal, ascending
    /// ([`Self::felt_lit`]).
    #[cfg(feature = "parallel")]
    pub(crate) fn fresh_addrs(&self) -> &[u64] {
        &self.fresh
    }

    /// The arenas declared so far, with their lengths.
    #[cfg(feature = "parallel")]
    pub(crate) fn arena_schema(&self) -> &ArenaSchema {
        &self.arena_schema
    }

    /// Seal the current instruction and address range, with its own reads and its reads below the
    /// range. Keep later reads of sealed outputs available for the final multiplicity recount.
    #[cfg(feature = "parallel")]
    pub(crate) fn seal(&mut self) -> super::pieces::SealedPiece {
        let first = self.base;
        let end = self.next_addr;
        let instrs = std::mem::take(&mut self.instrs);
        let reads = std::mem::take(&mut self.read_counts);
        let mut outside: Vec<(u64, u64)> = self.outside.drain().collect();
        outside.sort_unstable();
        self.sealed += instrs.len();
        self.base = end;
        let fresh = std::mem::take(&mut self.fresh);
        self.clear_fresh();
        super::pieces::SealedPiece {
            first_addr: first,
            end_addr: end,
            instrs,
            reads,
            outside,
            fresh,
        }
    }

    fn clear_fresh(&mut self) {
        self.fresh.clear();
        #[cfg(any(test, feature = "canon-tiers"))]
        self.pool_fresh.clear();
    }

    /// Schedule v2 (test only): hand the builder emptied buffers to fill again (their capacity
    /// kept), so a worker's parts reuse memory instead of growing fresh vectors.
    #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
    pub(crate) fn s2_recycle(&mut self, mut instrs: Vec<Instr>, mut reads: Vec<u64>) {
        if self.instrs.is_empty() && self.instrs.capacity() < instrs.capacity() {
            instrs.clear();
            self.instrs = instrs;
        }
        if self.read_counts.is_empty() && self.read_counts.capacity() < reads.capacity() {
            reads.clear();
            self.read_counts = reads;
        }
    }

    /// Moves a builder that just sealed (it holds no instruction) to where a
    /// later part of the program starts, for that part to be emitted on it
    /// alone: its first address `first` (at or past where the builder
    /// stands), the cap tables before it `cap_tables`, and the constants the
    /// parts between made `consts`, each `(value, address)`
    /// ([`super::pieces::const_seats`]), taken into its pool so the part
    /// reads them as the whole program's builder would. Refused when the
    /// builder holds instructions, `first` lies behind it, or a constant is
    /// already in its pool.
    #[cfg(feature = "parallel")]
    pub(crate) fn resume_at(
        &mut self,
        first: u64,
        cap_tables: u64,
        consts: &[([u64; 4], u64)],
    ) -> Result<(), String> {
        if !self.instrs.is_empty()
            || !self.read_counts.is_empty()
            || !self.outside.is_empty()
            || !self.fresh.is_empty()
        {
            return Err("a builder resumes only right after a seal".into());
        }
        if first < self.next_addr {
            return Err(format!(
                "a builder at address {} cannot resume at {first}",
                self.next_addr
            ));
        }
        #[cfg(test)]
        let seed_start = std::time::Instant::now();
        for &(value, addr) in consts {
            if addr >= first {
                return Err(format!(
                    "a constant at {addr} is not before the part's first address {first}"
                ));
            }
            self.const_addrs.insert(addr);
            self.closed_words = Vec::new();
            if self.const_pool.insert(value, Addr(addr)).is_some() {
                return Err(format!("the constant at {addr} is in the pool twice"));
            }
        }
        #[cfg(test)]
        SEED_INSERT_TIME.with(|time| time.set(seed_start.elapsed()));
        self.cap_tables =
            u32::try_from(cap_tables).map_err(|_| "a cap table count out of range".to_string())?;
        self.next_addr = first;
        self.base = first;
        Ok(())
    }

    fn alloc(&mut self) -> Addr {
        let addr = Addr(self.next_addr);
        self.next_addr += 1;
        #[cfg(any(test, feature = "canon-tiers"))]
        if census_hook::strip() {
            return addr;
        }
        // Keeps `read_counts` exactly as long as the address space, which is
        // what lets `read` index instead of hash.
        self.read_counts.push(0);
        addr
    }

    /// Called for every operand of every emitted instruction (about 44M calls in one block's
    /// verify): kept inline at every call site. When it is left to LLVM, growth elsewhere in the
    /// crate can flip it to an out-of-line call (each call then pays the call and the strip check
    /// apart), which cost about 20 ms a block at one thread (MEASURED, 12-19).
    #[inline(always)]
    fn read(&mut self, addr: Addr) {
        #[cfg(any(test, feature = "canon-tiers"))]
        if census_hook::strip() {
            return;
        }
        match addr.0.checked_sub(self.base) {
            Some(k) => self.read_counts[k as usize] += 1,
            None => *self.outside.entry(addr.0).or_insert(0) += 1,
        }
    }

    // ---- constants (interned; one LFM_CONST row per distinct word) ----

    #[track_caller]
    fn word_const(&mut self, value: LfmWord) -> Addr {
        #[cfg(test)]
        census_hook::lit_site(std::panic::Location::caller(), 0);
        let key: [u64; 4] = core::array::from_fn(|i| GoldilocksField::canonical(value[i].value()));
        if let Some(&addr) = self.const_pool.get(&key) {
            #[cfg(test)]
            const_log(key, false);
            #[cfg(test)]
            census_hook::branch("pool", true);
            return addr;
        }
        #[cfg(test)]
        const_log(key, true);
        #[cfg(test)]
        census_hook::branch("pool", false);
        if self.pool_closed {
            // Rule 2: the pool is the release constants; any other value is a literal slot, so
            // which part asks for a value first never moves a row.
            #[cfg(test)]
            census_hook::pool_miss(std::panic::Location::caller());
            let out = self.word_fresh(value);
            // (Noted only while the row's chunk is held: a folding builder may have handed it on.)
            #[cfg(any(test, feature = "canon-tiers"))]
            if self.fresh.last() == Some(&out.0) {
                self.pool_fresh.push(out.0);
            }
            return out;
        }
        let out = self.alloc();
        self.push_instr(Instr::Const {
            out,
            value,
            mult: 0,
        });
        self.const_pool.insert(key, out);
        self.const_addrs.insert(out.0);
        out
    }

    /// The K / C key's tag 10, decoded (tests and the walk's shadow mode): the closed pool as
    /// `(address, canonical word)`, by address: the release prologue every pooled request of a
    /// K / C body resolves against.
    #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
    pub(crate) fn closed_prologue(&self) -> Option<Vec<(u64, [u64; 4])>> {
        self.pool_closed.then(|| {
            let mut entries: Vec<(u64, [u64; 4])> =
                self.const_pool.iter().map(|(k, a)| (a.0, *k)).collect();
            entries.sort_unstable();
            entries
        })
    }

    /// Set the code constants' rows an admitted K / C body takes ([`Self::kc_codes`]; `None`
    /// outside such a body). Each decided row is checked to be the pool's row of its word here,
    /// once per word (the pool does not change while closed, and the body finds a code's row by
    /// its word, so this is the per-request check of [`Self::release_row`] taken once); a row the
    /// pool contradicts is an internal error, never an accepted program.
    pub(crate) fn set_kc_codes(&mut self, rows: Option<&[([u64; 4], u64)]>) {
        self.kc_codes = rows.map(|rows| {
            assert!(self.pool_closed, "code rows over an open pool");
            let rows: WordMap<[u64; 4], u64> = rows
                .iter()
                .map(|&(word, row)| {
                    assert_eq!(
                        self.const_pool.get(&word),
                        Some(&Addr(row)),
                        "a code constant's decided row is not the pool's"
                    );
                    (word, row)
                })
                .collect();
            KcCodes {
                #[cfg(any(test, feature = "canon-tiers"))]
                digest: KcCodes::digest_of(&rows),
                zero: rows.get(&[0; 4]).copied(),
                one: rows.get(&[1, 0, 0, 0]).copied(),
                rows,
            }
        });
    }

    /// The decided row of the code constant `value` inside an admitted K / C body (`None`
    /// outside one): its key's row ([`Self::set_kc_codes`]), read as the pool hit it is. A code
    /// constant the key's table lacks is an internal error there: the admission held every code
    /// word in the closed prologue, so the body cannot fall back to the pool.
    #[track_caller]
    pub(crate) fn kc_code(&mut self, value: LfmWord) -> Option<Addr> {
        let rows = self.kc_codes.as_ref()?;
        #[cfg(test)]
        census_hook::lit_site(std::panic::Location::caller(), 0);
        let key: [u64; 4] = core::array::from_fn(|i| GoldilocksField::canonical(value[i].value()));
        let held = match key {
            [0, 0, 0, 0] => rows.zero,
            [1, 0, 0, 0] => rows.one,
            _ => None,
        };
        let row = held
            .or_else(|| rows.rows.get(&key).copied())
            .unwrap_or_else(|| {
                panic!("a code constant {key:?} outside its key's table");
            });
        #[cfg(test)]
        const_log(key, false);
        #[cfg(test)]
        census_hook::branch("pool", true);
        Some(Addr(row))
    }

    /// Refuses a request left to the pool inside an admitted K / C body: its row is in no key, and
    /// whether the pool holds the value may differ between two programs that share the key. An
    /// internal error, never an accepted program: the admission decides every request's row.
    #[track_caller]
    pub(crate) fn no_undecided_request(&self) {
        assert!(
            self.kc_codes.is_none(),
            "a constant request with no decided row inside an admitted K / C body"
        );
    }

    /// A K / C body's decided release row ([`kc_body::ConstUse::Release`]): `addr`, checked to be
    /// the pool's row of `value` (a mismatch is an internal error, never an accepted program; a
    /// lacked value makes no fresh row here). Only over a closed pool. The census sees the request
    /// as the pool hit it is.
    #[track_caller]
    pub(crate) fn release_row(&mut self, addr: u64, value: LfmWord) -> Addr {
        #[cfg(test)]
        census_hook::lit_site(std::panic::Location::caller(), 0);
        let key: [u64; 4] = core::array::from_fn(|i| GoldilocksField::canonical(value[i].value()));
        assert!(self.pool_closed, "a release row over an open pool");
        // The pool holds `key` at `addr` exactly when the closed pool's word at `addr` is `key`
        // (one word an address, the index taken from the pool unchanged since).
        let held = match addr
            .checked_sub(self.closed_lo)
            .and_then(|k| self.closed_words.get(k as usize))
        {
            Some(word) => *word == key,
            None => self.const_pool.get(&key) == Some(&Addr(addr)),
        };
        assert!(
            held,
            "a pooled request resolved off its decision (release row)"
        );
        #[cfg(test)]
        const_log(key, false);
        #[cfg(test)]
        census_hook::branch("pool", true);
        Addr(addr)
    }

    #[track_caller]
    pub fn felt_const(&mut self, v: FE) -> Felt {
        Felt(self.word_const(base_word(v)))
    }

    #[track_caller]
    pub fn ext_const(&mut self, v: &FEE) -> Ext {
        Ext(self.word_const(ext_word(v)))
    }

    #[track_caller]
    pub fn digest_const(&mut self, v: LfmWord) -> DigestVal {
        DigestVal(self.word_const(v))
    }

    #[track_caller]
    pub fn bit_const(&mut self, b: bool) -> Bit {
        Bit(self.word_const(base_word(if b { FE::one() } else { FE::zero() })))
    }

    /// Whether this program emits its per-instance values as fresh constants
    /// ([`Self::with_uniform_literals`]).
    pub fn uniform_literals(&self) -> bool {
        self.uniform
    }

    /// Whether the constant pool is closed ([`Self::close_pool`]).
    #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
    pub(crate) fn pool_closed(&self) -> bool {
        self.pool_closed
    }

    /// The pool's row of the canonical word `key`, when it holds one: where a pooled request
    /// ([`Self::word_const`]) of that word reads, read-only (the K / C classifier's
    /// [`super::kc_shape::ConstUse`]).
    #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
    pub(crate) fn pool_lookup(&self, key: &[u64; 4]) -> Option<u64> {
        self.const_pool.get(key).map(|a| a.0)
    }

    /// A K / C body's pooled request of `value`, decided before the body runs
    /// ([`kc_body::ConstUse`]): under a closed pool `Some(Some(row))` when the pool holds the word
    /// (its row) and `Some(None)` when it lacks it (a fresh row, rule 2), whatever was asked
    /// before; `None` under an open pool, where a request's row depends on the requests before it
    /// and nothing is decided ahead (such a group is not replay-eligible and keeps the pool's own
    /// resolution).
    pub(crate) fn closed_row(&self, value: LfmWord) -> Option<Option<u64>> {
        self.pool_closed.then(|| {
            let key: [u64; 4] =
                core::array::from_fn(|i| GoldilocksField::canonical(value[i].value()));
            self.const_pool.get(&key).map(|a| a.0)
        })
    }

    /// The settings a body reads back from the builder, into a K / C key: the wrap hash, the
    /// literal form, the pool, the lean tables, the cap check, a gate.
    #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
    pub(crate) fn kc_settings(&self, w: &mut super::kc_shape::KeyW) {
        w.tag(match self.wrap_hash {
            WrapHash::Blake3 => 0,
        });
        w.bool(self.uniform);
        w.bool(self.pool_closed);
        w.bool(self.b3_lean);
        w.tag(match self.cap_mux {
            None => 0,
            Some(super::merkle_cap::CapMux::Plain) => 1,
            Some(super::merkle_cap::CapMux::Packed) => 2,
            Some(super::merkle_cap::CapMux::Indexed) => 3,
        });
        w.bool(self.gate.is_some());
    }

    /// Emit per-instance values ([`Self::felt_lit`], [`Self::ext_lit`]) as
    /// fresh constant rows, never interned, and nothing else: the program's
    /// own-cell layout then follows its code, not which values collide in the
    /// constant pool. Program shape, chosen before emission.
    pub fn with_uniform_literals(mut self, uniform: bool) -> Self {
        assert!(
            self.instrs.is_empty() && self.sealed == 0 && self.next_addr == 0,
            "the literal form is program shape and must be chosen before emission"
        );
        self.uniform = uniform;
        self
    }

    /// One fresh constant row of `value`, outside the pool (two rows may hold
    /// one value; addresses are what is unique).
    #[cfg_attr(test, track_caller)]
    fn word_fresh(&mut self, value: LfmWord) -> Addr {
        #[cfg(test)]
        census_hook::lit_site(std::panic::Location::caller(), 1);
        let out = self.alloc();
        // Noted before the push: a counting or folding builder may hand the
        // chunk this row closes over at once.
        self.fresh.push(out.0);
        // `const_addrs` is read only under a gate, and a uniform builder never takes one
        // ([`Self::set_gate`]): its literal rows (a block's worth) are not kept there.
        if !self.uniform {
            self.const_addrs.insert(out.0);
        }
        self.push_instr(Instr::Const {
            out,
            value,
            mult: 0,
        });
        out
    }

    /// A per-instance base value (a height, a count, an offset): a fresh row
    /// under [`Self::with_uniform_literals`], else interned as
    /// [`Self::felt_const`].
    #[track_caller]
    pub fn felt_lit(&mut self, v: FE) -> Felt {
        if self.uniform {
            Felt(self.word_fresh(base_word(v)))
        } else {
            self.felt_const(v)
        }
    }

    /// A base value as a fresh constant row whatever the literal form (never interned): a value
    /// a body reads as its own word, so the body does not follow the value.
    #[track_caller]
    pub fn felt_fresh(&mut self, v: FE) -> Felt {
        Felt(self.word_fresh(base_word(v)))
    }

    /// [`Self::felt_lit`] for an extension value.
    #[track_caller]
    pub fn ext_lit(&mut self, v: &FEE) -> Ext {
        if self.uniform {
            Ext(self.word_fresh(ext_word(v)))
        } else {
            self.ext_const(v)
        }
    }

    /// Intern `values` in order, before anything else of the program: release
    /// constants at fixed addresses, so a body reads them at the same address
    /// on every block.
    pub(crate) fn intern_release(&mut self, values: &[LfmWord]) {
        for v in values {
            self.word_const(*v);
        }
    }

    /// Close the constant pool after the release constants (rule 2 of the closed level 1): from
    /// here on a value the pool lacks is a fresh row ([`Self::word_fresh`]), never interned. Only
    /// under [`Self::with_uniform_literals`].
    pub(crate) fn close_pool(&mut self) {
        assert!(self.uniform, "a closed pool is the uniform literal form's");
        self.pool_closed = true;
        #[cfg(any(test, feature = "canon-tiers"))]
        {
            self.release_end = self.next_addr;
        }
        self.index_closed_pool();
    }

    /// The closed pool's identity while it is indexed ([`Self::closed_words`]): the key suite's digest of its
    /// first address and its word at every address from there (the whole pool, word by address);
    /// `None` without an index (an open pool, a sparse one, or one changed after the close).
    #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
    pub(crate) fn closed_pool_digest(&self) -> Option<super::verifier_key::KeyDigest> {
        self.closed_digest
            .filter(|_| self.pool_closed && !self.closed_words.is_empty())
    }

    /// The index's digest ([`Self::closed_pool_digest`]): the key suite's of its first address, its length
    /// and its word at every address, taken once when the index is built.
    #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
    fn closed_index_digest(lo: u64, words: &[[u64; 4]]) -> super::verifier_key::KeyDigest {
        let mut bytes = Vec::with_capacity(24 + 32 * words.len());
        bytes.extend_from_slice(b"KCPOOL01");
        bytes.extend_from_slice(&lo.to_le_bytes());
        bytes.extend_from_slice(&(words.len() as u64).to_le_bytes());
        for word in words {
            for lane in word {
                bytes.extend_from_slice(&lane.to_le_bytes());
            }
        }
        super::verifier_key::key_digest(&bytes)
    }

    /// [`Self::closed_words`] from the pool: every word at its address, when the addresses are
    /// dense and each holds one word; else empty (every check then reads the pool).
    fn index_closed_pool(&mut self) {
        self.closed_words = Vec::new();
        self.closed_lo = 0;
        let (Some(lo), Some(hi)) = (
            self.const_pool.values().map(|a| a.0).min(),
            self.const_pool.values().map(|a| a.0).max(),
        ) else {
            return;
        };
        let span = hi - lo + 1;
        if span > 4 * self.const_pool.len() as u64 + 64 {
            return;
        }
        let mut words = vec![NO_WORD; span as usize];
        for (word, addr) in &self.const_pool {
            let slot = &mut words[(addr.0 - lo) as usize];
            if *slot != NO_WORD {
                return;
            }
            *slot = *word;
        }
        #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
        {
            self.closed_digest = Some(Self::closed_index_digest(lo, &words));
        }
        self.closed_words = words;
        self.closed_lo = lo;
    }

    /// A per-instance digest word (a statement id word): a fresh row under
    /// [`Self::with_uniform_literals`], else interned as [`Self::digest_const`].
    #[track_caller]
    pub fn digest_lit(&mut self, v: LfmWord) -> DigestVal {
        if self.uniform {
            DigestVal(self.word_fresh(v))
        } else {
            self.digest_const(v)
        }
    }

    // ---- base ALU ----

    fn balu(&mut self, op: BaseOp, a: Felt, b: Felt, c: Option<Felt>) -> Felt {
        self.read(a.0);
        self.read(b.0);
        if let Some(c) = c {
            self.read(c.0);
        }
        let out = self.alloc();
        self.push_instr(Instr::BaseAlu {
            op,
            out,
            a: a.0,
            b: b.0,
            c: c.map_or(Addr(0), |c| c.0),
            mult: 0,
        });
        Felt(out)
    }

    pub fn add(&mut self, a: Felt, b: Felt) -> Felt {
        self.balu(BaseOp::Add, a, b, None)
    }
    pub fn sub(&mut self, a: Felt, b: Felt) -> Felt {
        self.balu(BaseOp::Sub, a, b, None)
    }
    pub fn mul(&mut self, a: Felt, b: Felt) -> Felt {
        self.balu(BaseOp::Mul, a, b, None)
    }
    /// `a / b`, constrained as `b · out = a`: `x/0` (x ≠ 0) has no proof, and at
    /// `0/0` the proof leaves `out` free (the executor writes 1, a convention
    /// the proof does not enforce). Never divide by a value that can be 0
    /// where `0/0` could be read.
    pub fn div(&mut self, a: Felt, b: Felt) -> Felt {
        if let Some((p, omp, _)) = self.gate {
            if self.const_addrs.contains(&a.0.0) && !self.is_const(a.0, [0; 4]) {
                let bp = self.balu(BaseOp::Mul, b, p, None);
                let b = self.balu(BaseOp::Add, bp, omp, None);
                return self.balu(BaseOp::Div, a, b, None);
            }
            let a = self.balu(BaseOp::Mul, a, p, None);
            let b = if self.is_const(b.0, [0; 4]) {
                omp
            } else {
                self.balu(BaseOp::Add, b, omp, None)
            };
            return self.balu(BaseOp::Div, a, b, None);
        }
        self.balu(BaseOp::Div, a, b, None)
    }

    /// Whether `addr` is the interned constant `key` (canonical lanes).
    fn is_const(&self, addr: Addr, key: [u64; 4]) -> bool {
        self.const_pool.get(&key) == Some(&addr)
    }

    /// Tests only: gate every later division by the boolean presence cell `p` (`None`: ungated).
    /// The caller binds `p`; an absent position's checks then hold whatever its witness, and its
    /// outputs must be masked by the caller. No shipped build sets a gate.
    #[cfg(test)]
    pub(crate) fn set_gate(&mut self, p: Option<Felt>) {
        // A gated division and `known_bool` see only pooled constants; a fresh row is not one.
        assert!(
            p.is_none() || !self.uniform,
            "a gate on a uniform-literal builder: its fresh rows are not pooled constants"
        );
        self.gate = None;
        self.gate_bits.clear();
        self.gate = p.map(|p| {
            let one = self.felt_const(FE::one());
            let omp = self.balu(BaseOp::Sub, one, p, None);
            let ext_one = self.ext_const(&FEE::one());
            let eomp = self.xalu(ExtOp::MulBase, ext_one.0, omp.0, None);
            (p, omp, eomp)
        });
    }

    /// Lane 134: whether `bit` is boolean whatever the witness (a decomposition's bit, or the
    /// constant zero or one).
    fn known_bool(&self, bit: Bit) -> bool {
        self.gate_bits.contains(&bit.0.0)
            || self.is_const(bit.0, [0; 4])
            || self.is_const(bit.0, [1, 0, 0, 0])
    }

    /// Lane 134: under a gate, a select's or cap read's bit that is not known boolean is taken
    /// as `bit · p`: the same bit at `p = 1`, zero (a boolean) at `p = 0`.
    fn gated_bit(&mut self, bit: Bit) -> Bit {
        match self.gate {
            Some((p, _, _)) if !self.known_bool(bit) => {
                Bit(self.balu(BaseOp::Mul, bit.as_felt(), p, None).0)
            }
            _ => bit,
        }
    }

    /// The gate's presence cell, when one is set (only a test sets one).
    #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
    pub(crate) fn gate(&self) -> Option<Felt> {
        self.gate.map(|g| g.0)
    }
    /// `a·b + c` — the Horner step, first-class.
    pub fn mul_add(&mut self, a: Felt, b: Felt, c: Felt) -> Felt {
        self.balu(BaseOp::MulAdd, a, b, Some(c))
    }

    // ---- Fp3 ALU (lanes 0–2, w³ = 2) ----

    fn xalu(&mut self, op: ExtOp, a: Addr, b: Addr, c: Option<Addr>) -> Ext {
        self.read(a);
        self.read(b);
        if let Some(c) = c {
            self.read(c);
        }
        let out = self.alloc();
        self.push_instr(Instr::ExtAlu {
            op,
            out,
            a,
            b,
            c: c.unwrap_or(Addr(0)),
            mult: 0,
        });
        Ext(out)
    }

    pub fn eadd(&mut self, a: Ext, b: Ext) -> Ext {
        self.xalu(ExtOp::Add, a.0, b.0, None)
    }
    pub fn esub(&mut self, a: Ext, b: Ext) -> Ext {
        self.xalu(ExtOp::Sub, a.0, b.0, None)
    }
    pub fn emul(&mut self, a: Ext, b: Ext) -> Ext {
        self.xalu(ExtOp::Mul, a.0, b.0, None)
    }
    /// `a / b`, constrained as `b · out = a`: `x/0` (x ≠ 0) has no proof, and at
    /// `0/0` the proof leaves `out` free (the executor writes `(1, 0, 0)`, a
    /// convention the proof does not enforce). A divisor that can be 0 takes
    /// `a · ediv(1, b)` instead (`whir_block::emit_share`).
    pub fn ediv(&mut self, a: Ext, b: Ext) -> Ext {
        if let Some((p, _, eomp)) = self.gate {
            // A nonzero constant numerator (`a · ediv(1, b)`: the only extension quotient a
            // program reads, validator check 12) keeps its numerator and takes the divisor
            // `b·p + 1 − p`: `a / b` at `p = 1`, `a / 1` at `p = 0`. Any other quotient is never
            // read: `(a·p) / (b + 1 − p)`, `0 / (b + 1)` at `p = 0` (0/0 proves).
            if self.const_addrs.contains(&a.0.0) && !self.is_const(a.0, [0; 4]) {
                let bp = self.xalu(ExtOp::MulBase, b.0, p.0, None);
                let b = self.xalu(ExtOp::Add, bp.0, eomp.0, None);
                return self.xalu(ExtOp::Div, a.0, b.0, None);
            }
            let a = self.xalu(ExtOp::MulBase, a.0, p.0, None);
            let b = if self.is_const(b.0, [0; 4]) {
                eomp
            } else {
                self.xalu(ExtOp::Add, b.0, eomp.0, None)
            };
            return self.xalu(ExtOp::Div, a.0, b.0, None);
        }
        self.xalu(ExtOp::Div, a.0, b.0, None)
    }
    pub fn emul_add(&mut self, a: Ext, b: Ext, c: Ext) -> Ext {
        self.xalu(ExtOp::MulAdd, a.0, b.0, Some(c.0))
    }
    /// Extension × base — 3 base multiplies instead of 9.
    pub fn emul_base(&mut self, a: Ext, b: Felt) -> Ext {
        self.xalu(ExtOp::MulBase, a.0, b.0, None)
    }

    // ---- assertions (lowered, no chip) ----

    /// `assert_eq` lowers to `diff = a − b; _ = diff / ZERO`: provable (and
    /// executable) iff `diff = 0` under the `0/0 = 1` convention.
    pub fn assert_eq(&mut self, a: Felt, b: Felt) {
        let diff = self.sub(a, b);
        let zero = self.felt_const(FE::zero());
        let _ = self.div(diff, zero);
    }

    pub fn assert_eq_ext(&mut self, a: Ext, b: Ext) {
        let diff = self.esub(a, b);
        let zero = self.ext_const(&FEE::zero());
        let _ = self.ediv(diff, zero);
    }

    // ---- select / bitdec ----

    /// Conditional swap: `bit = 0 ⇒ (l, r)`; `bit = 1 ⇒ (r, l)`.
    pub fn select(&mut self, bit: Bit, l: Cell, r: Cell) -> (Cell, Cell) {
        let bit = self.gated_bit(bit);
        self.read(bit.0);
        self.read(l.0);
        self.read(r.0);
        let out_l = self.alloc();
        let out_r = self.alloc();
        self.push_instr(Instr::Select {
            bit: bit.0,
            out_l,
            out_r,
            in_l: l.0,
            in_r: r.0,
            mult_l: 0,
            mult_r: 0,
        });
        (Cell(out_l), Cell(out_r))
    }

    /// `bit ? r : l` alone: the first output of [`Self::select`], chosen by the emitter. In a lean
    /// program it is the one-output select (`Instr::Mux`) whatever reads it, so an instruction's
    /// kind never depends on its readers; elsewhere a select whose second output nothing reads.
    /// Both output addresses are taken either way, so the program is the one `finish`'s
    /// one-output pass made of a read `select(..).0`.
    pub fn mux(&mut self, bit: Bit, l: Cell, r: Cell) -> Cell {
        if !self.b3_lean {
            return self.select(bit, l, r).0;
        }
        let bit = self.gated_bit(bit);
        self.read(bit.0);
        self.read(l.0);
        self.read(r.0);
        let out = self.alloc();
        let _unused = self.alloc();
        self.push_instr(Instr::Mux {
            bit: bit.0,
            out,
            in_l: l.0,
            in_r: r.0,
            mult: 0,
        });
        Cell(out)
    }

    /// Canonical 64-bit decomposition; returns the low `nbits` bits as cells
    /// (low-to-high). Only these become memory cells; all 64 bits exist as
    /// constrained witness columns either way.
    pub fn bit_dec(&mut self, x: Felt, nbits: usize) -> Vec<Bit> {
        assert!(nbits <= 64, "bit_dec: at most 64 bits");
        self.read(x.0);
        let bits: Vec<(Addr, u64)> = (0..nbits).map(|_| (self.alloc(), 0)).collect();
        if self.gate.is_some() {
            self.gate_bits.extend(bits.iter().map(|(a, _)| a.0));
        }
        let handles = bits.iter().map(|(a, _)| Bit(*a)).collect();
        self.push_instr(Instr::BitDec {
            input: x.0,
            bits,
            halves: None,
        });
        handles
    }

    /// Emit `byteswap32(hi)` and `byteswap32(lo)` via linear forms in the `BitDec` bus sends. This
    /// produces the felt's big-endian bytes without separate ALU rows.
    pub fn bit_dec_be_halves(&mut self, x: Felt) -> [Felt; 2] {
        self.read(x.0);
        let halves = [(self.alloc(), 0), (self.alloc(), 0)];
        if self.gate.is_some() {
            self.gate_bits.extend(halves.iter().map(|(a, _)| a.0));
        }
        self.push_instr(Instr::BitDec {
            input: x.0,
            bits: Vec::new(),
            halves: Some(halves),
        });
        [Felt(halves[0].0), Felt(halves[1].0)]
    }

    // ---- lane conversion (LFM_LANES) ----

    /// Split a word into its four lanes as base cells — the only route from
    /// a hash-state/digest cell into the ALU.
    pub fn unpack(&mut self, c: Cell) -> [Felt; 4] {
        self.read(c.0);
        let outs = [self.alloc(), self.alloc(), self.alloc(), self.alloc()];
        self.push_instr(Instr::Unpack {
            input: c.0,
            outs,
            mults: [0; 4],
        });
        outs.map(Felt)
    }

    /// Assemble a word from four base cells.
    pub fn pack_word(&mut self, lanes: [Felt; 4]) -> Cell {
        // Lane 134: under a gate a lane not known to be a `u32` (a decomposition's half, a
        // constant) is taken as `lane · p`: unchanged at `p = 1`, zero when absent.
        let lanes = match self.gate {
            Some((p, _, _)) => lanes.map(|l| {
                if self.gate_bits.contains(&l.0.0) || self.const_addrs.contains(&l.0.0) {
                    l
                } else {
                    self.balu(BaseOp::Mul, l, p, None)
                }
            }),
            None => lanes,
        };
        for l in &lanes {
            self.read(l.0);
        }
        let out = self.alloc();
        self.push_instr(Instr::Pack {
            lanes: lanes.map(|f| f.0),
            out,
            mult: 0,
        });
        Cell(out)
    }

    /// Assemble an ext cell from its `EXT_DEGREE` coordinates: `(a0, a1, a2,
    /// 0)` on the cubic (lane 3 is the shared zero constant), `(a0..a3)` under
    /// the PoC feature `ext4`.
    pub fn pack_ext(&mut self, coords: [Felt; EXT_DEGREE]) -> Ext {
        let zero = (EXT_DEGREE < 4).then(|| self.felt_const(FE::zero()));
        let lanes: [Felt; 4] = core::array::from_fn(|i| {
            if i < EXT_DEGREE {
                coords[i]
            } else {
                zero.unwrap()
            }
        });
        Ext(self.pack_word(lanes).0)
    }

    // ---- standard BLAKE3 on the lean tables (B3L) ----

    /// One standard 7-round BLAKE3 compression at counter 0, on the lean
    /// tables: `compress(h, m, 0, block_len, flags)`, returning the 256-bit
    /// digest `out[0..8]` as two words of four `u32` lanes — also the
    /// chaining value of a next block.
    ///
    /// `cv` is BLAKE3's IV or two words of `u32` lanes (a digest, a midstate
    /// constant); `block` is 16 `u32` lanes in four words, or 8 field elements
    /// in two words, each felt its canonical value's eight big-endian bytes.
    /// Every `u32` lane read must be below `2^32` (the executor refuses one
    /// that is not: the head recomposes each lane from range-checked bytes).
    ///
    /// Only the block prover (W-LFM) proves this instruction; the STARK path
    /// refuses a program that carries one.
    ///
    /// # Panics
    ///
    /// When `block_len` exceeds 64, a BLAKE3 block's length.
    pub fn b3_compress(
        &mut self,
        cv: B3Cv,
        block: B3Block,
        block_len: u8,
        flags: u8,
    ) -> [Cell; layout::b3l::DIGEST_WORDS] {
        self.emit_b3l(cv, block, block_len, flags, false).0
    }

    /// [`LfmBuilder::b3_compress`], additionally writing the byte-REVERSED
    /// digest as two more words — the transcript's `sample()`, which returns
    /// those bytes and re-absorbs them. Free on the bus.
    pub fn b3_compress_rev(
        &mut self,
        cv: B3Cv,
        block: B3Block,
        block_len: u8,
        flags: u8,
    ) -> (
        [Cell; layout::b3l::DIGEST_WORDS],
        [Cell; layout::b3l::DIGEST_WORDS],
    ) {
        let (digest, rev) = self.emit_b3l(cv, block, block_len, flags, true);
        (digest, rev.expect("requested"))
    }

    fn emit_b3l(
        &mut self,
        cv: B3Cv,
        block: B3Block,
        block_len: u8,
        flags: u8,
        want_rev: bool,
    ) -> (
        [Cell; layout::b3l::DIGEST_WORDS],
        Option<[Cell; layout::b3l::DIGEST_WORDS]>,
    ) {
        assert!(
            usize::from(block_len) <= crypto::hash::blake3::chain::BLOCK_LEN,
            "a BLAKE3 block holds at most 64 bytes, not {block_len}"
        );
        let cv = match cv {
            B3Cv::Iv => super::instr::B3lCv::Iv,
            B3Cv::Words(w) => super::instr::B3lCv::Words(w.map(|c| c.0)),
        };
        let block = match block {
            B3Block::Lanes(w) => super::instr::B3lBlock::Lanes(w.map(|c| c.0)),
            B3Block::Felts(w) => super::instr::B3lBlock::Felts(w.map(|c| c.0)),
        };
        let mut op = super::instr::B3lOperands {
            cv,
            block,
            block_len,
            flags,
            outs: [Addr(0); layout::b3l::DIGEST_WORDS],
            mults: [0; layout::b3l::DIGEST_WORDS],
            rev: None,
        };
        let reads: Vec<Addr> = op.read_words().collect();
        for a in reads {
            self.read(a);
        }
        op.outs = core::array::from_fn(|_| self.alloc());
        if want_rev {
            op.rev = Some(super::instr::B3lReversed {
                outs: core::array::from_fn(|_| self.alloc()),
                mults: [0; layout::b3l::DIGEST_WORDS],
            });
        }
        let outs = op.outs.map(Cell);
        let rev = op.rev.as_ref().map(|r| r.outs.map(Cell));
        self.push_instr(Instr::B3l(Box::new(op)));
        (outs, rev)
    }

    /// One RFC 7693 BLAKE2b compression ([`Instr::B2l`]): `cv` (the parameter-block IV for an
    /// `outlen`-byte digest, or four words), the 128-byte block as two halves, the byte counter
    /// `t` after this block and the final flag, all but the words program constants. Every `u32`
    /// lane read must be below `2^32` (the executor refuses one that is not).
    ///
    /// Only the block prover (W-LFM) proves this instruction.
    #[allow(clippy::too_many_arguments)]
    pub fn b2_compress(
        &mut self,
        outlen: u8,
        cv: B2Cv,
        halves: [B2Half; 2],
        t: u64,
        last: bool,
        want_tail: bool,
        want_rev: bool,
    ) -> B2Out {
        self.b2_compress_at(
            outlen,
            cv,
            halves,
            B2Count::Imm(t),
            last,
            want_tail,
            want_rev,
        )
    }

    /// [`Self::b2_compress`] with the byte counter as [`B2Count`]: a constant, or a counter
    /// word's count plus a constant transition (the data-counter mode, which reads the word).
    #[allow(clippy::too_many_arguments)]
    pub fn b2_compress_at(
        &mut self,
        outlen: u8,
        cv: B2Cv,
        halves: [B2Half; 2],
        count: B2Count,
        last: bool,
        want_tail: bool,
        want_rev: bool,
    ) -> B2Out {
        use super::instr::{B2lCv, B2lHalf, B2lOperands, B3lReversed};
        // `B2L_HEAD`'s IV constraint enforces the build's length alone and the compiled rows carry
        // none: an instruction naming the other would execute one IV and prove another.
        assert_eq!(
            usize::from(outlen),
            super::b3l_tables::b2l_outlen(),
            "the build's B2L digest length"
        );
        let cv = match cv {
            B2Cv::Iv => B2lCv::Iv,
            B2Cv::Words(w) => B2lCv::Words(w.map(|c| c.0)),
        };
        let halves = halves.map(|h| match h {
            B2Half::Lanes(w) => B2lHalf::Lanes(w.map(|c| c.0)),
            B2Half::Felts(w) => B2lHalf::Felts(w.map(|c| c.0)),
        });
        let (t, ctr) = match count {
            B2Count::Imm(t) => (t, None),
            B2Count::Word { base, delta } => (u64::from(delta), Some(base.0)),
        };
        let mut op = B2lOperands {
            outlen,
            cv,
            halves,
            t,
            ctr,
            last,
            outs: [Addr(0); 4],
            mults: [0; 4],
            tail: None,
            rev: None,
        };
        let reads: Vec<Addr> = op.read_words().collect();
        for a in reads {
            self.read(a);
        }
        op.outs = core::array::from_fn(|_| self.alloc());
        if want_tail {
            op.tail = Some((self.alloc(), 0));
        }
        if want_rev {
            op.rev = Some(B3lReversed {
                outs: core::array::from_fn(|_| self.alloc()),
                mults: [0; 2],
            });
        }
        let out = B2Out {
            words: op.outs.map(Cell),
            tail: op.tail.map(|(a, _)| Cell(a)),
            rev: op.rev.as_ref().map(|r| r.outs.map(Cell)),
        };
        self.push_instr(Instr::B2l(Box::new(op)));
        out
    }

    // ---- hints / public ----

    pub fn declare_arena(&mut self, len: u32) -> ArenaId {
        self.arena_schema.lens.push(len);
        (self.arena_schema.lens.len() - 1) as ArenaId
    }

    /// Sets a declared arena's length: for an emitter whose hint count is known
    /// only once it has hinted everything from its shapes.
    pub fn set_arena_len(&mut self, arena: ArenaId, len: u32) {
        self.arena_schema.lens[arena as usize] = len;
    }

    /// One arena word → one memory cell. Arena values are unconstrained by
    /// the reading chip; the arena rule (transitively hash-authenticate
    /// everything hinted; never derive challenges from arenas) is what makes
    /// this sound.
    #[track_caller]
    pub fn hint_word(&mut self, arena: ArenaId, index: u32) -> Cell {
        // Design B census (tests only): one scope per hinted word, so a run of hints is a run of
        // one body, not a body whose size is the run's length.
        let _s = census_hook::Scope::new("hint");
        #[cfg(test)]
        {
            let l = std::panic::Location::caller();
            census_hook::HINT_AT.with(|h| {
                if let Some(m) = h.borrow_mut().as_mut() {
                    *m.entry((l.file(), l.line())).or_default() += 1;
                }
            });
        }
        let out = self.alloc();
        self.push_instr(Instr::Hint {
            arena,
            index,
            out,
            mult: 0,
        });
        Cell(out)
    }

    /// `count` hints of `arena` from index `*at`, one after the other (`*at` advances by
    /// `count`): the same instructions as `count` calls of [`Self::hint_word`]. desc1t (tests
    /// only): with the census flag `DESC` on a stripped builder, the run is ONE repeat node
    /// (arena, first index, first cell, count). Its arguments are affine by construction: the
    /// API takes no per-repeat argument (index and cell both advance by one), so no repeat can
    /// differ.
    pub(crate) fn hint_run(&mut self, arena: ArenaId, at: &mut u32, count: usize) -> Vec<Ext> {
        // A stripped run on a builder that takes pieces ([`kc_piece`]): the run is one call (its
        // rows are a function of the arena, the first index and the count), one stream item.
        // The glue census (tests): the run is one call in a full run too (its rows unmaterialized).
        #[cfg(test)]
        let glue = self.pieces.as_ref().is_some_and(|l| l.glue);
        #[cfg(all(not(test), feature = "canon-tiers"))]
        let glue = false;
        #[cfg(any(test, feature = "canon-tiers"))]
        if self.pieces.is_some() && self.gate.is_none() && (census_hook::strip() || glue) {
            let first = self.next_addr;
            census_hook::STREAM.with(|s| {
                if let Some(d) = s.borrow_mut().as_mut() {
                    d.hint_run(arena, *at, count, first);
                }
            });
            if !census_hook::strip() {
                let n = self.read_counts.len() + count;
                self.read_counts.resize(n, 0);
            }
            self.next_addr += count as u64;
            census_hook::STRIPPED.with(|n| n.set(n.get() + count));
            *at += count as u32;
            return (0..count as u64).map(|i| Ext(Addr(first + i))).collect();
        }
        // The verifier's walk under a stamping library: one row for the run.
        #[cfg(any(test, feature = "canon-tiers"))]
        if self.pieces.is_some() && !census_hook::strip() {
            let first = self.next_addr;
            if self.stamp_hints(arena, *at, count) {
                *at += count as u32;
                return (0..count as u64).map(|i| Ext(Addr(first + i))).collect();
            }
        }
        #[cfg(test)]
        if census_hook::DESC.with(|d| d.get()) && census_hook::strip() {
            let first = self.next_addr;
            // The check run: the node's expansion fed to the structural stream digest.
            census_hook::STREAM.with(|s| {
                if let Some(d) = s.borrow_mut().as_mut() {
                    for i in 0..count {
                        d.mark("hint", true);
                        d.instr(&Instr::Hint {
                            arena,
                            index: *at + i as u32,
                            out: Addr(first + i as u64),
                            mult: 0,
                        });
                        d.mark("hint", false);
                    }
                }
            });
            // Consecutive runs merge into one node when they continue it exactly (checked at
            // run time): same arena, the next index, the next cell, and no instruction pushed
            // since the node's end.
            let pushed = census_hook::STRIPPED.with(|n| n.get());
            let cont = census_hook::LAST.with(|l| {
                l.get().is_some_and(|(a, ix, cell, p)| {
                    a == arena && ix == *at && cell == first && p == pushed
                })
            });
            census_hook::REPEATS.with(|r| {
                let (n, k) = r.get();
                r.set((n + u64::from(!cont), k + count as u64))
            });
            self.next_addr += count as u64;
            census_hook::LAST.with(|l| {
                l.set(Some((
                    arena,
                    *at + count as u32,
                    first + count as u64,
                    pushed,
                )))
            });
            *at += count as u32;
            return (0..count as u64).map(|i| Ext(Addr(first + i))).collect();
        }
        (0..count)
            .map(|_| {
                let w = self.hint_word(arena, *at).as_ext();
                *at += 1;
                w
            })
            .collect()
    }

    #[track_caller]
    pub fn hint_felt(&mut self, arena: ArenaId, index: u32) -> Felt {
        Felt(self.hint_word(arena, index).0)
    }

    /// Expose a cell on the public-output bus (auto-incrementing index).
    pub fn public(&mut self, c: Cell) {
        self.read(c.0);
        let index = self.public_len;
        self.public_len += 1;
        self.push_instr(Instr::Public { addr: c.0, index });
    }

    // ---- an authenticated cap read at a computed index (lean programs) ----

    /// Create cap table rows from the same packed nodes authenticated against the root. A separate
    /// node hint could decouple cap reads from authentication.
    pub fn cap_table(&mut self, nodes: &[Cell]) -> CapHandle {
        assert!(
            self.b3_lean(),
            "a cap table is a lean table: a lean BLAKE3 program only"
        );
        assert!(
            !nodes.is_empty() && nodes.len() <= 1 << 32,
            "a cap table holds 1..=2^32 nodes, got {}",
            nodes.len()
        );
        for node in nodes {
            self.read(node.0);
        }
        let handle = self.alloc();
        let tag = self.cap_tables;
        self.cap_tables += 1;
        self.push_instr(Instr::CapTable(Box::new(super::instr::CapTableOperands {
            tag,
            nodes: nodes.iter().map(|n| n.0).collect(),
            handle,
            handle_mult: 0,
        })));
        CapHandle {
            cell: Felt(handle),
            nodes: nodes.len(),
        }
    }

    /// ★ `nodes[index]` of `handle`'s table, the index from `bits` (LOW
    /// first, `log2(nodes)` of them, so it cannot pass the table's last
    /// node): one `LEAN_CAP_READ` row and `bits.len() − 1` `mul_add` rows for
    /// the index, whatever the table's size.
    pub fn cap_read(&mut self, handle: CapHandle, bits: &[Bit]) -> Cell {
        assert!(
            handle.nodes.is_power_of_two() && 1usize << bits.len() == handle.nodes,
            "{} index bits for a {}-node cap table",
            bits.len(),
            handle.nodes
        );
        let bits: Vec<Bit> = bits.iter().map(|&b| self.gated_bit(b)).collect();
        let index = match bits.split_last() {
            None => self.felt_const(FE::zero()),
            Some((top, rest)) => {
                let two = self.felt_const(FE::from(2u64));
                rest.iter().rev().fold(top.as_felt(), |acc, bit| {
                    self.mul_add(acc, two, bit.as_felt())
                })
            }
        };
        self.cap_read_raw(handle, index)
    }

    /// [`Self::cap_read`] at an index cell the caller built (a base felt). An
    /// index with no node makes the program unexecutable, and unprovable.
    /// Lane 134: under a gate the index is `index · p` (node 0 when absent).
    pub fn cap_read_at(&mut self, handle: CapHandle, index: Felt) -> Cell {
        let index = match self.gate {
            Some((p, _, _)) => self.balu(BaseOp::Mul, index, p, None),
            None => index,
        };
        self.cap_read_raw(handle, index)
    }

    fn cap_read_raw(&mut self, handle: CapHandle, index: Felt) -> Cell {
        self.read(handle.cell.0);
        self.read(index.0);
        let out = self.alloc();
        self.push_instr(Instr::CapRead {
            handle: handle.cell.0,
            index: index.0,
            out,
            mult: 0,
        });
        Cell(out)
    }

    pub fn finish(mut self) -> LfmProgramSource {
        assert!(
            self.base == 0 && self.sealed == 0,
            "a builder that sealed pieces hands its program over by its seals"
        );
        #[cfg(feature = "parallel")]
        assert!(
            self.counting.is_none(),
            "a counting builder hands its part over by its counter"
        );
        // A lean program's selects of which one output nothing reads become
        // one-output selects (`Instr::Mux`, the lean `LEAN_MUX` table): the
        // cap's and a slot's muxes keep one arm of each pair. Only in a
        // program with lean compressions, whose lean tables carry it: BLAKE3
        // or BLAKE2b ones, the same rule as the pieces' fold
        // (`pieces::PiecesFrame::lean_selects`), so a level built whole and
        // one a verifier folds from pieces agree on their `LEAN_MUX` rows.
        if self.b3_lean()
            && !census_hook::keep_selects()
            && self
                .instrs
                .iter()
                .any(|i| matches!(i, Instr::B3l(_) | Instr::B2l(_)))
        {
            let reads = &self.read_counts;
            one_output_selects(&mut self.instrs, |a| {
                reads.get(a.0 as usize).is_none_or(|&n| n == 0)
            });
        }
        LfmProgramSource {
            instrs: self.instrs,
            num_addrs: self.next_addr,
            read_counts: self.read_counts,
            arena_schema: self.arena_schema,
            public_len: self.public_len,
        }
    }
}

/// S0 census (scratch, test builds only): a thread-local count of instructions pushed and the
/// routine scopes entered and left at those counts. Outside `cfg(test)` every hook is an empty
/// inline stub and [`census_hook::Scope`] a zero-sized value with no drop, so the production
/// emitters carry nothing of it. Design B full: live in every build (the paged level 1 reads
/// the census marks of the production emission).
pub(crate) mod census_hook {
    use std::cell::{Cell, RefCell};

    #[cfg(any(test, feature = "canon-tiers"))]
    use super::super::verifier_key::{KeyDigest, KeyHasher};

    thread_local! {
        pub(crate) static ON: Cell<bool> = const { Cell::new(false) };
        pub(crate) static N: Cell<usize> = const { Cell::new(0) };
        pub(crate) static MARKS: RefCell<Vec<(usize, &'static str, bool)>> =
            const { RefCell::new(Vec::new()) };
        /// Census run 3: `finish` keeps every select (the emitter's kind, never the readers').
        pub(crate) static KEEP_SELECTS: Cell<bool> = const { Cell::new(false) };
        /// Census: `emit_affine` calls with terms whose constant is zero (skipped) and nonzero.
        pub(crate) static AFFINE_ZERO: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
        /// Rule-2 census: per caller, the constants the closed pool lacked (fresh rows).
        pub(crate) static POOL_MISSES: RefCell<std::collections::HashMap<String, u64>> =
            RefCell::new(std::collections::HashMap::new());
        /// Census notes: (instruction position, text), e.g. a table term's shape.
        pub(crate) static NOTES: RefCell<Vec<(usize, String)>> = const { RefCell::new(Vec::new()) };
    }
    /// kcsound probe: per literal call site, while set, its requests: (file, line, kind) with
    /// kind 0 a pooled constant request, 1 a fresh literal row, 2 absorbed constant bytes.
    #[cfg(test)]
    pub(crate) type LitSites = std::collections::HashMap<(&'static str, u32, u8), u64>;
    #[cfg(test)]
    thread_local! {
        pub(crate) static LIT_SITES: RefCell<Option<LitSites>> = const { RefCell::new(None) };
    }
    /// kcsound probe: one literal request at `at` ([`LIT_SITES`]).
    #[cfg(test)]
    pub(crate) fn lit_site(at: &'static std::panic::Location<'static>, kind: u8) {
        LIT_SITES.with(|m| {
            if let Some(m) = m.borrow_mut().as_mut() {
                *m.entry((at.file(), at.line(), kind)).or_default() += 1;
            }
        });
    }
    #[inline(always)]
    pub(crate) fn note(_f: impl FnOnce() -> String) {
        #[cfg(test)]
        if ON.with(|o| o.get()) {
            let at = N.with(|n| n.get());
            NOTES.with(|m| m.borrow_mut().push((at, _f())));
        }
    }
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn affine_zero(zero: bool) {
        if ON.with(|o| o.get()) {
            AFFINE_ZERO.with(|a| {
                let (z, n) = a.get();
                a.set(if zero { (z + 1, n) } else { (z, n + 1) })
            });
        }
    }
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn pool_miss(at: &'static std::panic::Location<'static>) {
        if ON.with(|o| o.get()) {
            POOL_MISSES.with(|m| {
                *m.borrow_mut()
                    .entry(format!("{}:{}", at.file(), at.line()))
                    .or_default() += 1
            });
        }
    }
    /// kcreplay (test only): a CPU timestamp base under [`OVR_TS`].
    #[cfg(test)]
    pub(crate) fn moved_ts(ts: u64) -> u64 {
        match OVR_TS.with(|o| o.get()) {
            Some((b, add)) if b == ts => ts + add,
            _ => ts,
        }
    }
    /// kcreplay: the commit label as its bytes are absorbed (the plan's, or a test override).
    #[inline(always)]
    pub(crate) fn absorbed_label(label: u64) -> u64 {
        #[cfg(any(test, feature = "canon-tiers"))]
        if let Some(v) = OVR_LABEL.with(|o| o.get()) {
            return v;
        }
        label
    }
    /// kcreplay: the fork's native index as its bytes are absorbed (the plan's, or a test
    /// override).
    #[inline(always)]
    pub(crate) fn absorbed_fork(g: u64) -> u64 {
        #[cfg(any(test, feature = "canon-tiers"))]
        if let Some(v) = OVR_FORK.with(|o| o.get()) {
            return v;
        }
        g
    }
    #[inline(always)]
    pub(crate) fn keep_selects() -> bool {
        KEEP_SELECTS.with(|k| k.get())
    }
    #[inline(always)]
    pub(crate) fn bump() {
        if ON.with(|o| o.get()) {
            N.with(|n| n.set(n.get() + 1));
        }
    }
    /// piece (test only): the stripped run's time inside each outermost piece span (a labelled
    /// scope, or a query body from the chain probes), by the time-stamp counter; hint runs counted
    /// as one call each. The floor of a replay of every piece is the time outside them.
    #[cfg(test)]
    pub(crate) mod ptime {
        use std::cell::RefCell;
        pub(crate) const LABELS: &[&str] = &[
            "query_body",
            "hint",
            "emit_shift_claims",
            "emit_shift_weight",
            "emit_sumcheck_round",
            "counted_round",
            "counted_half",
            "counted_rel",
            "counted_pad_sel",
            "emit_table_term_at_with",
            "gamma_value_absorb",
            "xi_factor_absorb",
            "power_step",
            "emit_eq_eval",
            "weight_pair",
            "weight_column",
            "claimed_term",
            "emit_power_coefficients",
            "xi_round",
            "emit_combine",
            "emit_fraction",
            "emit_line",
            "emit_newton_step",
            "emit_verify_opening_at",
            "merkle_walk",
            "emit_fold_coset_lean",
            "emit_joint_block_leaf",
            "emit_block_leaf",
            "wrap_block",
        ];
        const HINT: usize = 1;
        #[derive(Default)]
        pub(crate) struct St {
            on: bool,
            depth: u32,
            cur: usize,
            t0: u64,
            new_run: bool,
            last_hint: bool,
            in_query: bool,
            tq: u64,
            pub(crate) cyc: Vec<u64>,
            pub(crate) calls: Vec<u64>,
            pub(crate) runs: Vec<u64>,
        }
        std::thread_local! {
            static ST: RefCell<St> = RefCell::new(St::default());
            static EPOCH: std::time::Instant = std::time::Instant::now();
        }
        #[inline(always)]
        pub(crate) fn now() -> u64 {
            #[cfg(target_arch = "x86_64")]
            {
                // SAFETY: rdtsc has no preconditions on x86_64.
                unsafe { core::arch::x86_64::_rdtsc() }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                EPOCH.with(|e| e.elapsed().as_nanos() as u64)
            }
        }
        /// Whether a timed census runs ([`start`] to [`stop`], any thread).
        pub(crate) static ON: std::sync::atomic::AtomicBool =
            std::sync::atomic::AtomicBool::new(false);
        pub(crate) fn start() {
            ON.store(true, std::sync::atomic::Ordering::Relaxed);
            ST.with(|s| {
                *s.borrow_mut() = St {
                    on: true,
                    cyc: vec![0; LABELS.len()],
                    calls: vec![0; LABELS.len()],
                    runs: vec![0; LABELS.len()],
                    ..St::default()
                }
            });
        }
        /// (cycles, calls, calls with hint runs as one) per label; stops.
        pub(crate) fn stop() -> (Vec<u64>, Vec<u64>, Vec<u64>) {
            ON.store(false, std::sync::atomic::Ordering::Relaxed);
            ST.with(|s| {
                let s = std::mem::take(&mut *s.borrow_mut());
                (s.cyc, s.calls, s.runs)
            })
        }
        #[inline(always)]
        pub(crate) fn mark(label: &'static str, enter: bool) {
            ST.with(|s| {
                let mut s = s.borrow_mut();
                if !s.on || s.in_query {
                    return;
                }
                if s.depth > 0 {
                    if enter {
                        s.depth += 1;
                        return;
                    }
                    s.depth -= 1;
                    if s.depth == 0 {
                        let c = now() - s.t0;
                        let i = s.cur;
                        s.cyc[i] += c;
                        s.calls[i] += 1;
                        if i != HINT || s.new_run {
                            s.runs[i] += 1;
                        }
                        s.last_hint = i == HINT;
                    }
                    return;
                }
                if enter && let Some(i) = LABELS.iter().position(|l| *l == label) {
                    s.depth = 1;
                    s.cur = i;
                    s.new_run = !(i == HINT && s.last_hint);
                    s.t0 = now();
                    return;
                }
                s.last_hint = false;
            });
        }
        pub(crate) fn query_start() {
            ST.with(|s| {
                let mut s = s.borrow_mut();
                if s.on && !s.in_query && s.depth == 0 {
                    s.in_query = true;
                    s.last_hint = false;
                    s.tq = now();
                }
            });
        }
        pub(crate) fn query_end() {
            ST.with(|s| {
                let mut s = s.borrow_mut();
                if s.in_query {
                    let c = now() - s.tq;
                    s.cyc[0] += c;
                    s.calls[0] += 1;
                    s.runs[0] += 1;
                    s.in_query = false;
                }
            });
        }
    }

    #[inline(always)]
    pub(crate) fn mark(label: &'static str, enter: bool) {
        // The piece timer only while a timed census runs: an idle check per mark costs the
        // stripped runs this harness times (a thread-local borrow a mark, about 4 ms a block).
        #[cfg(test)]
        if ptime::ON.load(std::sync::atomic::Ordering::Relaxed) {
            ptime::mark(label, enter);
        }
        if ON.with(|o| o.get()) {
            let at = N.with(|n| n.get());
            MARKS.with(|m| m.borrow_mut().push((at, label, enter)));
        }
        // Change L: a stripped part's scope marks cut it into leaves, so they are structure.
        #[cfg(any(test, feature = "canon-tiers"))]
        STREAM.with(|s| {
            if let Some(d) = s.borrow_mut().as_mut() {
                d.mark(label, enter);
            }
        });
        #[cfg(test)]
        if TIMED.with(|o| o.get()) {
            walk::scope(label, enter);
        }
    }

    pub(crate) struct Scope(&'static str);
    impl Scope {
        #[inline(always)]
        pub(crate) fn new(label: &'static str) -> Self {
            mark(label, true);
            Scope(label)
        }
    }
    impl Drop for Scope {
        #[inline(always)]
        fn drop(&mut self) {
            mark(self.0, false);
        }
    }

    // Schedule v2 (the design B walk): also under `canon-tiers`, where a verifier walks.
    #[cfg(any(test, feature = "canon-tiers"))]
    thread_local! {
        /// Walk census (r3d): `push_instr`, `alloc`'s read-count slot and `read` do nothing but
        /// count; the emitter's own walk and host work run as before.
        pub(crate) static STRIP: Cell<bool> = const { Cell::new(false) };
        pub(crate) static STRIPPED: Cell<usize> = const { Cell::new(0) };
        /// Schedule v2: while set, a stripped builder appends each literal row's four lanes.
        pub(crate) static CAPTURE: RefCell<Option<Vec<u64>>> = const { RefCell::new(None) };
        /// The value the commit label's / the fork index's absorbed bytes take instead of the
        /// plan's, to locate each literal's bytes at release (tests, and the K / C bundle's
        /// generation, `sched2::kc_collect_record`; set by code only, never by a proof or env).
        pub(crate) static OVR_LABEL: Cell<Option<u64>> = const { Cell::new(None) };
        pub(crate) static OVR_FORK: Cell<Option<u64>> = const { Cell::new(None) };
        /// While set, the K / C decoded arm's buses (the group's own and its class buses) take
        /// every affine coefficient and constant as its marker (`kc_shape::marked_bus`), to
        /// locate each literal lane's affine source at release (the K / C bundle's generation;
        /// set by code only, never by a proof or env).
        pub(crate) static OVR_AFF: Cell<bool> = const { Cell::new(false) };
        /// kcreplay (test only): `(base, add)`: a CPU table whose timestamp base is `base` takes
        /// `base + add` when its interactions are built.
        #[cfg(test)]
        pub(crate) static OVR_TS: Cell<Option<(u64, u64)>> = const { Cell::new(None) };
        /// Change L: while set, a stripped builder digests every instruction and scope mark it
        /// is asked for ([`StreamDigest`]).
        pub(crate) static STREAM: RefCell<Option<Box<StreamDigest>>> = const { RefCell::new(None) };
    }

    /// ★ Change L: a group part's structural stream digest (BLAKE3, domain `DBSTREAM02`). It
    /// covers, in emission order, every instruction's kind and every field the record is derived
    /// from (operation, arena, hint index, tags, lengths, flags, B3L / B2L immediates), each
    /// operand by what the record names it (an own offset, a release constant or the zero cell by
    /// address, a carried root, an answer or a front cell by index), a vector operand's adjacent
    /// reads (the outside runs join them), every scope mark (label, enter or leave: the leaf cut),
    /// and at the end the part's instruction and address counts and bus outputs. It leaves out
    /// the literal rows' values (the group's literal lanes) and the multiplicities. So two parts
    /// with one digest have one record but for their literal lanes: a macro taken by a block's
    /// stripped run is the block's structure, whatever its values did to the emitter's branches
    /// or to the constant pool.
    ///
    /// The encoding is injective and prefix-free: every item (an instruction, a scope mark, the
    /// end) opens with its kind byte, which fixes the fields that follow; a list carries its
    /// length; numbers are LEB128 varints. An operand is its name's payload above its rule
    /// (3 bits) and its adjacency bit, in four bytes below 2^31, else escaped to a 128-bit
    /// varint ([`Self::op`]). A scope mark is its kind byte (enter, leave) and its label's index in
    /// the part's label table; a label's first use (by text) takes the next index and is
    /// followed by its length and bytes. A mark's position is the count of instruction items
    /// before it.
    #[cfg(any(test, feature = "canon-tiers"))]
    pub(crate) struct StreamDigest {
        first: u64,
        front_end: u64,
        hinted_end: u64,
        carried: Names,
        answers: Names,
        absolute: std::sync::Arc<[bool]>,
        /// The encoding not hashed yet: hashed once `BUF` bytes are held.
        buf: Box<[u8; StreamDigest::CAP]>,
        pos: usize,
        h: KeyHasher,
        n: u64,
        undeclared: u64,
        /// The part's label table (texts by index), and a label's index by its pointer.
        labels: Vec<Box<[u8]>>,
        label_cache: Box<[(usize, usize, u32); 256]>,
        /// Segment census (test only): an outside read none of the rules names is an import,
        /// named by its first-seen index.
        #[cfg(test)]
        pub(crate) imports: Option<std::collections::HashMap<u64, u32>>,
        /// Test census: 0 the digest, 1 its encoding without the hash, 2 no instruction encoded;
        /// bytes encoded, marks.
        #[cfg(test)]
        pub(crate) prof: u8,
        #[cfg(test)]
        pub(crate) bytes: u64,
        #[cfg(test)]
        pub(crate) marks: u64,
    }

    /// Declared cells by index, the index of a cell named twice its last: a dense table over the
    /// cells' span when it is at most a few times their count (the front's carried roots and
    /// answers are runs), else the cells sorted.
    #[cfg(any(test, feature = "canon-tiers"))]
    enum Names {
        Dense { lo: u64, idx: Vec<u32> },
        Sorted(Vec<(u64, u32)>),
    }

    #[cfg(any(test, feature = "canon-tiers"))]
    impl Names {
        fn new(cells: &[u64]) -> Self {
            let (Some(&lo), Some(&hi)) = (cells.iter().min(), cells.iter().max()) else {
                return Names::Sorted(Vec::new());
            };
            let span = hi - lo + 1;
            if span <= 4 * cells.len() as u64 + 64 {
                let mut idx = vec![u32::MAX; span as usize];
                for (i, &a) in cells.iter().enumerate() {
                    idx[(a - lo) as usize] = i as u32;
                }
                Names::Dense { lo, idx }
            } else {
                // Sorted by cell, then index: the last of a cell's run is its last index.
                let mut v: Vec<(u64, u32)> = cells
                    .iter()
                    .enumerate()
                    .map(|(i, &a)| (a, i as u32))
                    .collect();
                v.sort_unstable();
                v.reverse();
                v.dedup_by_key(|x| x.0);
                v.reverse();
                Names::Sorted(v)
            }
        }

        #[inline]
        fn get(&self, a: u64) -> Option<u32> {
            match self {
                Names::Dense { lo, idx } => a
                    .checked_sub(*lo)
                    .and_then(|k| idx.get(k as usize))
                    .copied()
                    .filter(|&i| i != u32::MAX),
                Names::Sorted(v) => v.binary_search_by_key(&a, |x| x.0).ok().map(|k| v[k].1),
            }
        }
    }

    #[cfg(test)]
    mod names_tests {
        use super::super::{Addr, Instr};
        use super::{KeyDigest, Names, StreamDigest};
        use std::collections::HashMap;

        fn digest(marks: &[&'static str], outs: &[u64]) -> KeyDigest {
            let mut d = StreamDigest::new(100, 0, 0, &[], &[], vec![false; 100].into());
            for (i, m) in marks.iter().enumerate() {
                d.mark(m, i % 2 == 0);
            }
            for &o in outs {
                d.instr(&Instr::Public {
                    addr: Addr(o),
                    index: 0,
                });
            }
            d.finish(0, &[])
        }

        /// Under the 160-bit suite the stream digest is BLAKE2b-320 of its encoding, 40 bytes: an
        /// empty part's, recomputed with the hash itself (the domain, the end item, then its zero
        /// counts of instructions, addresses, outputs and undeclared reads).
        #[cfg(feature = "blake2b-320")]
        #[test]
        fn a_160_stream_digest_is_blake2b_320() {
            use digest::Digest;
            let said = [&b"DBSTREAM02"[..], &[StreamDigest::END, 0, 0, 0, 0]].concat();
            let want: [u8; 40] = crypto::hash::blake2b::Blake2b320::digest(&said).into();
            assert_eq!(digest(&[], &[]), want);
        }

        /// A label is named by its text, whatever its pointer (a label table entry, its bytes
        /// at its first use only).
        #[test]
        fn the_stream_digest_names_a_label_by_its_text() {
            let (a, b) = (
                String::from("emit_steps").leak(),
                String::from("emit_steps").leak(),
            );
            assert_eq!(
                digest(&["emit_steps", "emit_steps", "hint"], &[]),
                digest(&[a, b, "hint"], &[])
            );
            assert_ne!(
                digest(&["emit_steps", "emit_steps"], &[]),
                digest(&["emit_steps", "emit_stepz"], &[])
            );
            assert_ne!(
                digest(&["emit_steps", "hint"], &[]),
                digest(&["hint", "emit_steps"], &[])
            );
        }

        /// Short (four bytes) and escaped operands: no two payloads, rules or adjacency bits
        /// share an encoding, across the 2^27 and 2^60 edges.
        #[test]
        fn the_stream_digest_encodes_every_payload_apart() {
            let own = |p: u64| digest(&[], &[100 + p]);
            let set = [
                own(0),
                own(1),
                own((1 << 27) - 1),
                own(1 << 27),
                own((1 << 27) + 1),
                own((1 << 60) - 1),
                own(1 << 60),
                own((1 << 60) + 1),
                own(u64::MAX - 100),
                digest(&[], &[0]),
                digest(&[], &[5]),
            ];
            for i in 0..set.len() {
                for j in 0..i {
                    assert_ne!(set[i], set[j], "{i} and {j}");
                }
            }
        }

        /// The tables name every cell as the map they replace did: its last index, nothing for
        /// a cell they do not hold.
        #[test]
        fn names_give_a_cell_its_last_index() {
            let cases: Vec<Vec<u64>> = vec![
                vec![],
                vec![7],
                (100..400).collect(),
                vec![5, 6, 5, 9, 6, 6],
                vec![3, 1 << 30, 3, 70, 1 << 40, 70],
                (0..50).map(|i| 1000 + 37 * i).chain([1000, 1037]).collect(),
            ];
            for cells in cases {
                let n = Names::new(&cells);
                let m: HashMap<u64, u32> = cells
                    .iter()
                    .enumerate()
                    .map(|(i, a)| (*a, i as u32))
                    .collect();
                let probe = cells
                    .iter()
                    .flat_map(|&a| [a.wrapping_sub(1), a, a + 1])
                    .chain([0, 2, u64::MAX >> 4]);
                for a in probe {
                    assert_eq!(n.get(a), m.get(&a).copied(), "cell {a} of {cells:?}");
                }
            }
        }
    }

    #[cfg(any(test, feature = "canon-tiers"))]
    impl StreamDigest {
        const OWN: u64 = 1;
        const ABS: u64 = 2;
        const CARRIED: u64 = 3;
        const ANSWER: u64 = 4;
        const FRONT_END: u64 = 5;
        const UNDECLARED: u64 = 6;
        /// Segment census only: an import by first-seen index.
        #[cfg(test)]
        const IMPORT: u64 = 7;
        /// Hashed once this many bytes are held; the buffer has room for one more varint.
        const BUF: usize = 1 << 16;
        const CAP: usize = Self::BUF + 32;
        /// Kind bytes of the items that are not instructions.
        const ENTER: u8 = 15;
        const END: u8 = 16;
        const LEAVE: u8 = 17;
        const PIECE: u8 = 18;
        const HINT_RUN: u8 = 19;

        /// A part from address `first` on, after a front ending at `front_end` whose cells from
        /// `hinted_end` on are transcript cells, with the declared `carried` roots and `answers`
        /// (cells; a cell named twice takes its last index, as the record names it) and the
        /// release constants `absolute` (by address).
        pub(crate) fn new(
            first: u64,
            front_end: u64,
            hinted_end: u64,
            carried: &[u64],
            answers: &[u64],
            absolute: std::sync::Arc<[bool]>,
        ) -> Self {
            let mut h = KeyHasher::new();
            h.update(b"DBSTREAM02");
            StreamDigest {
                first,
                front_end,
                hinted_end,
                carried: Names::new(carried),
                answers: Names::new(answers),
                absolute,
                buf: Box::new([0; Self::CAP]),
                pos: 0,
                h,
                n: 0,
                undeclared: 0,
                labels: Vec::new(),
                label_cache: Box::new([(0, 0, u32::MAX); 256]),
                #[cfg(test)]
                imports: None,
                #[cfg(test)]
                prof: 0,
                #[cfg(test)]
                bytes: 0,
                #[cfg(test)]
                marks: 0,
            }
        }

        #[cold]
        #[inline(never)]
        fn flush(&mut self) {
            #[cfg(test)]
            {
                self.bytes += self.pos as u64;
                if self.prof != 0 {
                    self.pos = 0;
                    return;
                }
            }
            self.h.update(&self.buf[..self.pos]);
            self.pos = 0;
        }

        #[inline(always)]
        fn byte(&mut self, x: u8) {
            self.buf[self.pos] = x;
            self.pos += 1;
            if self.pos >= Self::BUF {
                self.flush();
            }
        }

        /// A LEB128 varint.
        #[inline(always)]
        fn v(&mut self, mut x: u64) {
            let p = self.pos;
            let b = &mut self.buf[p..p + 10];
            let mut i = 0;
            while x >= 0x80 {
                b[i] = x as u8 | 0x80;
                x >>= 7;
                i += 1;
            }
            b[i] = x as u8;
            self.pos = p + i + 1;
            if self.pos >= Self::BUF {
                self.flush();
            }
        }

        /// An operand, `w = payload * 16 + rule * 2 + adj`: below 2^31 the four little-endian
        /// bytes of `2 w`, else the byte 1 and the varint of `w` (128-bit). The first byte's low bit
        /// tells the two forms apart.
        #[inline(always)]
        fn op(&mut self, rule: u64, payload: u64, adj: bool) {
            let low = rule << 1 | adj as u64;
            if payload < 1 << 27 {
                let p = self.pos;
                let w = ((payload << 4 | low) as u32) << 1;
                self.buf[p..p + 4].copy_from_slice(&w.to_le_bytes());
                self.pos = p + 4;
                if self.pos >= Self::BUF {
                    self.flush();
                }
            } else {
                self.op_wide(payload, low);
            }
        }

        #[cold]
        #[inline(never)]
        fn op_wide(&mut self, payload: u64, low: u64) {
            self.byte(1);
            let mut x = (payload as u128) << 4 | low as u128;
            while x >= 0x80 {
                self.byte(x as u8 | 0x80);
                x >>= 7;
            }
            self.byte(x as u8);
        }

        /// An address as the record names it, in the record's order of rules: own, then the
        /// zero cell or a release constant, then a carried root, an answer, a front cell.
        #[inline(always)]
        fn name(&mut self, a: super::Addr) -> (u64, u64) {
            let a = a.0;
            if a >= self.first {
                (Self::OWN, a - self.first)
            } else if a == 0 || self.absolute.get(a as usize).copied().unwrap_or(false) {
                (Self::ABS, a)
            } else if let Some(i) = self.carried.get(a) {
                (Self::CARRIED, i as u64)
            } else if let Some(i) = self.answers.get(a) {
                (Self::ANSWER, i as u64)
            } else if a >= self.hinted_end && a < self.front_end {
                (Self::FRONT_END, self.front_end - a)
            } else {
                #[cfg(test)]
                if let Some(m) = self.imports.as_mut() {
                    let k = m.len() as u32;
                    return (Self::IMPORT, *m.entry(a).or_insert(k) as u64);
                }
                self.undeclared += 1;
                (Self::UNDECLARED, a)
            }
        }

        #[inline(always)]
        fn r(&mut self, a: super::Addr) {
            let (rule, p) = self.name(a);
            self.op(rule, p, false);
        }

        /// The reads of one vector operand, each with whether it follows its previous one.
        #[inline(always)]
        fn rv(&mut self, v: &[super::Addr]) {
            let mut before = u64::MAX;
            for x in v {
                let (rule, p) = self.name(*x);
                self.op(rule, p, before != u64::MAX && x.0 == before + 1);
                before = x.0;
            }
        }

        /// One instruction (emission order).
        #[inline]
        pub(crate) fn instr(&mut self, ins: &super::Instr) {
            use super::super::instr::{B2lCv, B2lHalf, B3lBlock, B3lCv};
            use super::Instr;
            #[cfg(test)]
            if self.prof == 2 {
                return;
            }
            self.n += 1;
            match ins {
                Instr::Const { out, .. } => {
                    self.byte(1);
                    self.r(*out);
                }
                Instr::Hint {
                    arena, index, out, ..
                } => {
                    self.byte(2);
                    self.v(*arena as u64);
                    self.v(*index as u64);
                    self.r(*out);
                }
                Instr::BaseAlu {
                    op, out, a, b, c, ..
                } => {
                    self.byte(3);
                    self.v(*op as u64);
                    for x in [out, a, b, c] {
                        self.r(*x);
                    }
                }
                Instr::ExtAlu {
                    op, out, a, b, c, ..
                } => {
                    self.byte(4);
                    self.v(*op as u64);
                    for x in [out, a, b, c] {
                        self.r(*x);
                    }
                }
                Instr::Select {
                    bit,
                    out_l,
                    out_r,
                    in_l,
                    in_r,
                    ..
                } => {
                    self.byte(5);
                    for x in [bit, out_l, out_r, in_l, in_r] {
                        self.r(*x);
                    }
                }
                Instr::Mux {
                    bit,
                    out,
                    in_l,
                    in_r,
                    ..
                } => {
                    self.byte(6);
                    for x in [bit, out, in_l, in_r] {
                        self.r(*x);
                    }
                }
                Instr::CapTable(t) => {
                    self.byte(7);
                    self.v(t.tag as u64);
                    self.v(t.nodes.len() as u64);
                    for x in &t.nodes {
                        self.r(*x);
                    }
                    self.r(t.handle);
                }
                Instr::CapRead {
                    handle, index, out, ..
                } => {
                    self.byte(8);
                    for x in [handle, index, out] {
                        self.r(*x);
                    }
                }
                Instr::BitDec {
                    input,
                    bits,
                    halves,
                } => {
                    self.byte(9);
                    self.v(bits.len() as u64);
                    self.byte(halves.is_some() as u8);
                    self.r(*input);
                    for (a, _) in bits {
                        self.r(*a);
                    }
                    if let Some(hv) = halves {
                        for (a, _) in hv {
                            self.r(*a);
                        }
                    }
                }
                Instr::Pack { lanes, out, .. } => {
                    self.byte(10);
                    for x in lanes {
                        self.r(*x);
                    }
                    self.r(*out);
                }
                Instr::Unpack { input, outs, .. } => {
                    self.byte(11);
                    self.r(*input);
                    for x in outs {
                        self.r(*x);
                    }
                }
                Instr::B3l(k) => {
                    self.byte(12);
                    self.v(k.block_len as u64);
                    self.v(k.flags as u64);
                    match &k.cv {
                        B3lCv::Words(w) => {
                            self.byte(1);
                            self.rv(&w[..]);
                        }
                        B3lCv::Iv => self.byte(0),
                    }
                    match &k.block {
                        B3lBlock::Lanes(w) => {
                            self.byte(2);
                            self.rv(&w[..]);
                        }
                        B3lBlock::Felts(w) => {
                            self.byte(3);
                            self.rv(&w[..]);
                        }
                    }
                    for x in &k.outs {
                        self.r(*x);
                    }
                    self.byte(k.rev.is_some() as u8);
                    if let Some(rev) = &k.rev {
                        for x in &rev.outs {
                            self.r(*x);
                        }
                    }
                }
                Instr::B2l(k) => {
                    self.byte(13);
                    self.v(k.outlen as u64);
                    self.v(k.t);
                    self.byte(k.last as u8);
                    self.byte(k.ctr.is_some() as u8);
                    match &k.cv {
                        B2lCv::Words(w) => {
                            self.byte(1);
                            self.rv(&w[..]);
                        }
                        B2lCv::Iv => self.byte(0),
                    }
                    for half in &k.halves {
                        match half {
                            B2lHalf::Lanes(w) => {
                                self.byte(2);
                                self.rv(&w[..]);
                            }
                            B2lHalf::Felts(w) => {
                                self.byte(3);
                                self.rv(&w[..]);
                            }
                        }
                    }
                    if let Some(c) = k.ctr {
                        self.r(c);
                    }
                    for x in &k.outs {
                        self.r(*x);
                    }
                    self.byte(k.tail.is_some() as u8);
                    if let Some((a, _)) = &k.tail {
                        self.r(*a);
                    }
                    self.byte(k.rev.is_some() as u8);
                    if let Some(rev) = &k.rev {
                        for x in &rev.outs {
                            self.r(*x);
                        }
                    }
                }
                Instr::Public { addr, index } => {
                    self.byte(14);
                    self.v(*index as u64);
                    self.r(*addr);
                }
            }
        }

        /// A piece ([`super::LfmBuilder::kc_piece`], only on a builder that takes pieces) in place
        /// of its body's instructions and marks: its lookup key's words and its ports, each named
        /// as an operand (with its adjacency). One instruction item.
        pub(crate) fn piece(&mut self, key: &[u64], ports: &[u64]) {
            self.n += 1;
            self.byte(Self::PIECE);
            self.v(key.len() as u64);
            for &w in key {
                self.v(w);
            }
            self.v(ports.len() as u64);
            let mut before = u64::MAX;
            for &a in ports {
                let (rule, p) = self.name(super::Addr(a));
                self.op(rule, p, before != u64::MAX && a == before + 1);
                before = a;
            }
        }

        /// A hint run taken as one call ([`super::LfmBuilder::hint_run`], only on a builder that
        /// takes pieces): its arena, first index, count and first cell. One instruction item.
        pub(crate) fn hint_run(
            &mut self,
            arena: super::ArenaId,
            index: u32,
            count: usize,
            first: u64,
        ) {
            self.n += 1;
            self.byte(Self::HINT_RUN);
            self.v(arena as u64);
            self.v(index as u64);
            self.v(count as u64);
            self.r(super::Addr(first));
        }

        /// One scope mark, after the instructions digested so far. Labels are static, so a
        /// pointer names one text for the digest's life.
        #[inline]
        pub(crate) fn mark(&mut self, label: &'static str, enter: bool) {
            #[cfg(test)]
            {
                self.marks += 1;
            }
            self.byte(if enter { Self::ENTER } else { Self::LEAVE });
            let key = (label.as_ptr() as usize, label.len());
            let slot = ((key.0 >> 3) ^ (key.0 >> 11)) & 255;
            let c = self.label_cache[slot];
            if (c.0, c.1) == key && c.2 != u32::MAX {
                self.v(c.2 as u64);
            } else {
                self.new_label(label, slot);
            }
        }

        /// A label not under its pointer in the cache: its index by text, the text after a
        /// first use.
        #[cold]
        #[inline(never)]
        fn new_label(&mut self, label: &'static str, slot: usize) {
            let at = self.labels.iter().position(|t| **t == *label.as_bytes());
            let id = at.unwrap_or(self.labels.len()) as u32;
            self.v(id as u64);
            if at.is_none() {
                self.labels.push(label.as_bytes().into());
                self.v(label.len() as u64);
                for &c in label.as_bytes() {
                    self.byte(c);
                }
            }
            self.label_cache[slot] = (label.as_ptr() as usize, label.len(), id);
        }

        /// The reads so far that no rule names (`UNDECLARED`, by absolute address); the K / C
        /// generation refuses a record whose stream has any (review R-KCREPLAY-RO F2).
        pub(crate) fn undeclared(&self) -> u64 {
            self.undeclared
        }

        /// The digest, with the part's instruction and address counts and bus outputs (own
        /// offsets, in order).
        pub(crate) fn finish(mut self, addrs: u64, outputs: &[(u64, u64)]) -> KeyDigest {
            self.byte(Self::END);
            self.v(self.n);
            self.v(addrs);
            self.v(outputs.len() as u64);
            for &(a, b) in outputs {
                self.v(a);
                self.v(b);
            }
            self.v(self.undeclared);
            #[cfg(test)]
            {
                self.bytes += self.pos as u64;
            }
            self.h.update(&self.buf[..self.pos]);
            self.h.finalize()
        }

        /// The encoding's bytes so far (test census).
        #[cfg(test)]
        pub(crate) fn encoded(&self) -> u64 {
            self.bytes + self.pos as u64
        }

        #[cfg(test)]
        pub(crate) fn count(&self) -> u64 {
            self.n
        }

        /// The same digest of a whole emission: its instructions with its scope marks at their
        /// positions (each mark before the instruction at its position, as a stripped run meets
        /// them), then [`Self::finish`].
        pub(crate) fn of_emission(
            mut self,
            instrs: &[super::Instr],
            marks: &[(usize, &'static str, bool)],
            addrs: u64,
            outputs: &[(u64, u64)],
        ) -> KeyDigest {
            let mut m = 0;
            for (i, ins) in instrs.iter().enumerate() {
                while m < marks.len() && marks[m].0 <= i {
                    self.mark(marks[m].1, marks[m].2);
                    m += 1;
                }
                self.instr(ins);
            }
            for &(_, label, enter) in &marks[m..] {
                self.mark(label, enter);
            }
            self.finish(addrs, outputs)
        }
    }
    #[cfg(test)]
    thread_local! {
        /// Walk census: time every scope (innermost time, exclusive time per label).
        pub(crate) static TIMED: Cell<bool> = const { Cell::new(false) };
        /// Walk census: nanoseconds inside `Shapes::build` while set.
        pub(crate) static SHAPES_NS: Cell<u64> = const { Cell::new(0) };
        pub(crate) static SHAPES_N: Cell<u64> = const { Cell::new(0) };
    }
    #[cfg(any(test, feature = "canon-tiers"))]
    #[inline(always)]
    pub(crate) fn strip() -> bool {
        STRIP.with(|s| s.get())
    }
    #[cfg(any(test, feature = "canon-tiers"))]
    #[inline(always)]
    pub(crate) fn bump_stripped() {
        STRIPPED.with(|n| n.set(n.get() + 1));
        bump();
    }

    /// desc1t census (test only): value-dependent branch outcomes keyed by (kind, the scope on
    /// top of the timed walk's stack, fired).
    #[cfg(test)]
    pub(crate) type BranchCounts =
        std::collections::HashMap<(&'static str, &'static str, bool), u64>;
    // desc1t census (test only): the branch outcomes ([`BranchCounts`]), while set.
    #[cfg(test)]
    thread_local! {
        pub(crate) static BRANCHES: RefCell<Option<BranchCounts>> = const { RefCell::new(None) };
    }
    #[cfg(test)]
    thread_local! {
        /// desc1t: a stripped builder records a declared repeat ([`super::LfmBuilder::hint_run`])
        /// as one node; (nodes, repeats in them).
        pub(crate) static DESC: Cell<bool> = const { Cell::new(false) };
        pub(crate) static REPEATS: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
        /// desc1t: hints by caller (file, line), while set.
        pub(crate) static HINT_AT: RefCell<
            Option<std::collections::HashMap<(&'static str, u32), u64>>,
        > = const { RefCell::new(None) };
        /// The open node: (arena, next index, next cell, instructions pushed at its end).
        pub(crate) static LAST: Cell<Option<(u32, u32, u64, usize)>> = const { Cell::new(None) };
    }
    #[cfg(test)]
    pub(crate) fn branch(kind: &'static str, fired: bool) {
        BRANCHES.with(|b| {
            if let Some(m) = b.borrow_mut().as_mut() {
                let top = walk::STATE.with(|s| s.borrow().stack.last().map_or("-", |f| f.label));
                *m.entry((kind, top, fired)).or_default() += 1;
            }
        });
    }

    /// Walk census: `Shapes::build`'s time, summed while the timer lives.
    #[cfg(test)]
    pub(crate) struct ShapesTimer(std::time::Instant);
    #[cfg(test)]
    impl ShapesTimer {
        pub(crate) fn new() -> Self {
            ShapesTimer(std::time::Instant::now())
        }
    }
    #[cfg(test)]
    impl Drop for ShapesTimer {
        fn drop(&mut self) {
            let ns = self.0.elapsed().as_nanos() as u64;
            SHAPES_NS.with(|t| t.set(t.get() + ns));
            SHAPES_N.with(|t| t.set(t.get() + 1));
        }
    }

    /// Walk census: per-scope timing. An innermost scope (no scope entered inside it) adds its
    /// time to `INNER`; every scope adds its exclusive time (its own minus its children's) to its
    /// label.
    #[cfg(test)]
    pub(crate) mod walk {
        use std::cell::RefCell;
        use std::collections::HashMap;
        use std::time::Instant;
        pub(crate) struct Frame {
            pub(crate) label: &'static str,
            t0: Instant,
            kids_ns: u64,
            has_kid: bool,
        }
        #[derive(Default, Clone, Copy, Debug)]
        pub(crate) struct LabelTime {
            /// Times entered.
            pub(crate) n: u64,
            /// Exclusive nanoseconds.
            pub(crate) excl_ns: u64,
            /// Entries that were innermost, and their time.
            pub(crate) inner_n: u64,
            pub(crate) inner_ns: u64,
        }
        #[derive(Default)]
        pub(crate) struct State {
            pub(crate) stack: Vec<Frame>,
            pub(crate) labels: HashMap<&'static str, LabelTime>,
            pub(crate) inner_ns: u64,
            pub(crate) inner_n: u64,
        }
        thread_local! {
            pub(crate) static STATE: RefCell<State> = RefCell::new(State::default());
        }
        pub(crate) fn scope(label: &'static str, enter: bool) {
            STATE.with(|s| {
                let mut s = s.borrow_mut();
                if enter {
                    if let Some(p) = s.stack.last_mut() {
                        p.has_kid = true;
                    }
                    s.stack.push(Frame {
                        label,
                        t0: Instant::now(),
                        kids_ns: 0,
                        has_kid: false,
                    });
                } else {
                    let f = s.stack.pop().expect("balanced scopes");
                    let ns = f.t0.elapsed().as_nanos() as u64;
                    debug_assert_eq!(f.label, label);
                    if let Some(p) = s.stack.last_mut() {
                        p.kids_ns += ns;
                    }
                    if !f.has_kid {
                        s.inner_ns += ns;
                        s.inner_n += 1;
                    }
                    let e = s.labels.entry(f.label).or_default();
                    e.n += 1;
                    e.excl_ns += ns.saturating_sub(f.kids_ns);
                    if !f.has_kid {
                        e.inner_n += 1;
                        e.inner_ns += ns;
                    }
                }
            });
        }
        pub(crate) fn take() -> State {
            STATE.with(|s| std::mem::take(&mut *s.borrow_mut()))
        }
    }
}
