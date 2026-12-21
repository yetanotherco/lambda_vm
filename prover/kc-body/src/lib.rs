//! Design B's K / C group body, value-blind by construction.
//!
//! Every emitter here is generic over a builder `B:` [`KcBuild`]. A wire (`B::Felt`, `B::Ext`)
//! and a literal (`B::LitExt`) are associated types with no bound but `Copy` (a node,
//! `B::Digest`, also lends its words as wires): generic code can
//! neither compare, print, convert nor read them, so a body cannot branch on an instance value,
//! a concrete address or a pool's contents. Every structural decision the emitter used to take
//! from a value is an input here, computed before the body runs (the classifier's key), and
//! every builder operation returns an opaque wire, never a `bool`, a count or a `Result`.
//!
//! The crate has no features, no dependencies, no `cfg`, no `static` and no `unsafe` (checked by
//! the prover's `lfm::kc_gates_tests`, with a snapshot of the public API in `API.txt`).

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

use alloc::vec::Vec;

pub mod air;
pub mod argue;
pub mod b2;
pub mod b3;
pub mod block;
pub mod bus;
pub mod cap;
pub mod chain;
pub mod epoch;
pub mod fold;
pub mod hint;
pub mod ladder;
pub mod open;
pub mod piece;
pub mod poly;
pub mod pre;
pub mod stacked;
pub mod tr;

/// A constant the code itself fixes (never instance data): its pool resolution is a function of
/// the value and the release prologue alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Code {
    Zero,
    One,
    /// The base value `v` (as an extension element when asked for one).
    Value(u64),
    /// A Newton step's scale `1 / (j + 1)` (the sumcheck's `u_j = (r − j) / (j + 1)`).
    NewtonScale(u64),
    /// A Newton step's shift `−j / (j + 1)`.
    NewtonShift(u64),
    /// `1 / 2` in the base field.
    TwoInv,
}

/// The node hash a builder's programs prove with: a constant of the builder's type (the build's
/// hash), never instance data. A body picks its Merkle and leaf emitters by it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeHash {
    /// BLAKE3 over the lean tables: a node is two words (32 bytes).
    Blake3,
    /// BLAKE2b with an `n`-byte digest over the lean tables: a node is two words at 32 bytes,
    /// three at 40 (the third the tail `(h'8, h'9, 0, 0)`).
    Blake2b(u8),
}

impl NodeHash {
    /// Words one node (root, cap node, sibling) occupies.
    pub const fn node_words(self) -> usize {
        match self {
            NodeHash::Blake3 => 2,
            NodeHash::Blake2b(n) => (n as usize).div_ceil(16),
        }
    }
}

/// A pooled constant request. A K / C key resolves it before the body runs (`Release` or
/// `Fresh`); a caller outside K / C leaves it to the builder's pool (`Pool`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConstUse<L> {
    /// The closed prologue holds the value: its row at this address.
    Release(u64, L),
    /// The closed pool lacks it: a fresh row.
    Fresh(L),
    /// Not decided here: the builder's pool resolves it at the request (an open pool interns it,
    /// a closed one reads its row or makes a fresh one). The legacy emitters outside K / C pass
    /// this; a K / C key never holds it.
    Pool(L),
}

/// The builder a body emits through. Wires and literals are opaque; every operation returns a
/// wire.
pub trait KcBuild {
    /// The node hash of this builder's programs ([`NodeHash`]).
    const HASH: NodeHash;
    /// A base-field wire.
    type Felt: Copy;
    /// An extension-field wire.
    type Ext: Copy;
    /// A word cell (four lanes).
    type Cell: Copy;
    /// A boolean wire.
    type Bit: Copy;
    /// A base literal: a value the body passes through, never reads.
    type LitFelt: Copy;
    /// An extension literal: an instance value the body passes through, never reads.
    type LitExt: Copy;
    /// One byte of a constant byte run (a domain tag, a label, a fork index): passed through,
    /// never read; [`KcBuild::lit_le`] packs a literal from a few of them.
    type LitByte: Copy;
    /// A Merkle node ([`NodeHash::node_words`] words): passed through; it lends its words, as
    /// wires.
    type Digest: Copy + AsRef<[Self::Cell]>;
    /// A lookup table of authenticated cap nodes (the lean tables' indexed read).
    type CapTable: Copy;
    /// An arena read position (the arena and its next word). A body advances it by counts the
    /// plan fixes and never reads it.
    type Cursor: Copy;

    fn eadd(&mut self, a: Self::Ext, b: Self::Ext) -> Self::Ext;
    fn esub(&mut self, a: Self::Ext, b: Self::Ext) -> Self::Ext;
    fn emul(&mut self, a: Self::Ext, b: Self::Ext) -> Self::Ext;
    /// `a·b + c`.
    fn emul_add(&mut self, a: Self::Ext, b: Self::Ext, c: Self::Ext) -> Self::Ext;
    /// `a / b` in the extension, constrained as `b·out = a`.
    fn ediv(&mut self, a: Self::Ext, b: Self::Ext) -> Self::Ext;
    /// `a = b` in the extension, asserted (nothing flows back).
    fn assert_eq_ext(&mut self, a: Self::Ext, b: Self::Ext);
    /// A per-instance extension value as its literal row (fresh under the uniform literal form).
    fn ext_lit(&mut self, v: Self::LitExt) -> Self::Ext;
    /// A pooled extension constant, resolved as `c` says.
    fn ext_const_use(&mut self, c: ConstUse<Self::LitExt>) -> Self::Ext;
    /// A code constant as an extension element (pooled).
    fn ext_code(&mut self, c: Code) -> Self::Ext;
    /// `a·b` in the base field.
    fn mul(&mut self, a: Self::Felt, b: Self::Felt) -> Self::Felt;
    /// `a·b + c` in the base field.
    fn mul_add(&mut self, a: Self::Felt, b: Self::Felt, c: Self::Felt) -> Self::Felt;
    /// An extension wire times a base wire.
    fn emul_base(&mut self, a: Self::Ext, b: Self::Felt) -> Self::Ext;
    /// A code constant as a base element (pooled).
    fn felt_code(&mut self, c: Code) -> Self::Felt;
    /// A pooled base constant, resolved as `c` says.
    fn felt_const_use(&mut self, c: ConstUse<Self::LitFelt>) -> Self::Felt;
    /// A pooled word constant whose four lanes the code fixes (a midstate).
    fn word_code(&mut self, lanes: [u64; 4]) -> Self::Cell;
    /// `a + b` in the base field.
    fn add(&mut self, a: Self::Felt, b: Self::Felt) -> Self::Felt;
    /// `a − b` in the base field.
    fn sub(&mut self, a: Self::Felt, b: Self::Felt) -> Self::Felt;
    /// `a / b`, constrained as `b·out = a`.
    fn div(&mut self, a: Self::Felt, b: Self::Felt) -> Self::Felt;
    /// `a = b`, asserted (nothing flows back).
    fn assert_eq(&mut self, a: Self::Felt, b: Self::Felt);
    /// A per-instance base value as its literal row (fresh under the uniform literal form).
    fn felt_lit(&mut self, v: Self::LitFelt) -> Self::Felt;
    /// The little-endian value of up to four literal bytes, shifted up by `shift` bytes: a
    /// literal (the body never sees the value).
    fn lit_le(&mut self, bytes: &[Self::LitByte], shift: u32) -> Self::LitFelt;
    /// A base wire's 32 bits, low to high (one decomposition).
    fn bit_dec32(&mut self, x: Self::Felt) -> [Self::Bit; 32];
    /// A felt's canonical eight big-endian bytes as the transcript's two little-endian halves
    /// (one decomposition).
    fn be_halves(&mut self, v: Self::Felt) -> [Self::Felt; 2];
    /// A boolean wire read as a base wire (no instruction).
    fn bit_felt(&mut self, bit: Self::Bit) -> Self::Felt;
    /// A base wire read as a boolean wire (no instruction).
    fn felt_bit(&mut self, f: Self::Felt) -> Self::Bit;
    /// A base wire as a word cell (no instruction).
    fn felt_cell(&mut self, f: Self::Felt) -> Self::Cell;
    /// A base wire read as an extension wire (no instruction).
    fn felt_ext(&mut self, f: Self::Felt) -> Self::Ext;
    /// A word cell as a base wire (no instruction).
    fn cell_felt(&mut self, c: Self::Cell) -> Self::Felt;
    /// An extension wire as a word cell (no instruction).
    fn ext_cell(&mut self, e: Self::Ext) -> Self::Cell;
    /// A node's words as a node (no instruction): [`NodeHash::node_words`] of them.
    fn digest_of(&mut self, words: &[Self::Cell]) -> Self::Digest;
    /// An extension wire from its coordinates (the cubic's: three, its fourth lane the shared
    /// pooled zero).
    fn pack_ext(&mut self, coords: &[Self::Felt]) -> Self::Ext;
    /// A lookup table over the packed cap nodes `words` (one row a node).
    fn cap_table(&mut self, words: &[Self::Cell]) -> Self::CapTable;
    /// The table's node at the index `bits` (low first): one read.
    fn cap_read(&mut self, table: Self::CapTable, bits: &[Self::Bit]) -> Self::Cell;
    /// `(bit ? r : l, bit ? l : r)`.
    fn select(&mut self, bit: Self::Bit, l: Self::Cell, r: Self::Cell) -> [Self::Cell; 2];
    /// One BLAKE3 compression on the lean tables: the digest's two words.
    fn b3_compress(
        &mut self,
        cv: b3::Cv<Self::Cell>,
        block: b3::Block<Self::Cell>,
        block_len: u8,
        flags: u8,
    ) -> [Self::Cell; 2];
    /// [`KcBuild::b3_compress`] with the byte-reversed digest after it (four words).
    fn b3_compress_rev(
        &mut self,
        cv: b3::Cv<Self::Cell>,
        block: b3::Block<Self::Cell>,
        block_len: u8,
        flags: u8,
    ) -> [Self::Cell; 4];
    /// One RFC 7693 BLAKE2b compression on the lean tables ([`b2`]): `cv` (the IV for an
    /// `outlen`-byte digest, or four words), the 128-byte block as two halves, the byte counter,
    /// the final flag. `h'` as four words.
    fn b2_compress(
        &mut self,
        outlen: u8,
        cv: b2::Cv<Self::Cell>,
        halves: [b2::Half<Self::Cell>; 2],
        count: b2::Count<Self::Cell>,
        last: bool,
    ) -> [Self::Cell; 4];
    /// [`KcBuild::b2_compress`] that also writes the tail word `(h'8, h'9, 0, 0)` (a 40-byte
    /// output's last block): `h'`'s four words, then the tail.
    fn b2_compress_tail(
        &mut self,
        outlen: u8,
        cv: b2::Cv<Self::Cell>,
        halves: [b2::Half<Self::Cell>; 2],
        count: b2::Count<Self::Cell>,
        last: bool,
    ) -> [Self::Cell; 5];
    /// A word's four lanes.
    fn unpack(&mut self, w: Self::Cell) -> [Self::Felt; 4];
    /// Four lanes as one word.
    fn pack_word(&mut self, lanes: [Self::Felt; 4]) -> Self::Cell;
    /// `count` arena words from `*at`, in order, as extension wires (`*at` advances by `count`).
    fn hint_run(&mut self, at: &mut Self::Cursor, count: usize) -> Vec<Self::Ext>;
    /// One arena word at `*at` (`*at` advances by one).
    fn hint_word(&mut self, at: &mut Self::Cursor) -> Self::Cell;
    /// A word cell as an extension wire (no instruction).
    fn cell_ext(&mut self, c: Self::Cell) -> Self::Ext;
    /// `bit ? r : l`, one cell.
    fn mux(&mut self, bit: Self::Bit, l: Self::Cell, r: Self::Cell) -> Self::Cell;
    /// `x`'s low `n` bits, low first (`x < 2^n` enforced).
    fn bit_dec(&mut self, x: Self::Felt, n: usize) -> Vec<Self::Bit>;
    /// Enter the scope `label`. The design B walk cuts leaves at scope marks, so a scope is
    /// structure; it returns nothing.
    fn enter(&mut self, label: &'static str);
    /// Leave the scope `label` (the innermost one entered).
    fn leave(&mut self, label: &'static str);
    /// A pinned piece ([`piece`]): `body` run on `ports`, or replayed from the template a run of
    /// the same key and port pattern recorded, its out-wires rebuilt as `O`. `body` reads no wire
    /// but its ports (the builder's recorder refuses a template that does).
    fn piece<O: piece::PieceOut<Self>>(
        &mut self,
        key: &piece::PieceKey<Self::LitFelt, Self::LitExt>,
        ports: &piece::Ports<Self>,
        body: impl FnOnce(&mut Self, &piece::Ports<Self>) -> O,
    ) -> O
    where
        Self: Sized;
}
