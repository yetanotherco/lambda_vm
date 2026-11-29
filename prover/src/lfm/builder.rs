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

use crate::tables::types::{FE, FEE, GoldilocksField};

use super::edsl::WrapHash;
use super::instr::{Addr, ArenaId, BaseOp, ExtOp, HashMode, Instr, KeccakMode};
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
    /// Reinterpret as a digest cell (e.g. hint words feeding `compress`).
    pub fn as_digest(&self) -> DigestVal {
        DigestVal(self.0)
    }

    /// Reinterpret as an ext value. Sound by construction: every ext-typed
    /// bus receive carries a constant zero in lane 3, so a word whose lane 3
    /// is nonzero makes the program unprovable (and the executor errors).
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
    /// Reads per address, indexed BY address.
    ///
    /// Dense rather than a map because [`LfmBuilder::alloc`] hands out
    /// addresses sequentially from zero, so the key space is exactly
    /// `0..num_addrs` with no holes — a `HashMap` was paying ~16 bytes plus
    /// control per entry, and its bucket array is the emitter's second-largest
    /// allocation at production query counts.
    pub read_counts: Vec<u64>,
    pub arena_schema: ArenaSchema,
    pub public_len: u32,
}

#[derive(Default)]
pub struct LfmBuilder {
    instrs: Vec<Instr>,
    next_addr: u64,
    const_pool: HashMap<[u64; 4], Addr>,
    /// Parallel to the address space; see [`LfmProgramSource::read_counts`].
    read_counts: Vec<u64>,
    arena_schema: ArenaSchema,
    public_len: u32,
    /// The byte hash this program's commitment layer runs.
    ///
    /// ★ A property of the PROGRAM, held here rather than threaded through
    /// every construction, and that placement is the safety argument. The
    /// campaign's standing risk is that a missed emitter site keeps hashing
    /// keccak after the flip and produces a valid proof of the wrong digest;
    /// with the choice on the builder there is no site to miss, because every
    /// `edsl::wrap_*` construction reads this one value. What remains visible
    /// is the opposite and much smaller list: the emitters that must NOT follow
    /// it still name `keccak256` explicitly (`programs::emit_program_id`, the
    /// R1c instruments), so a grep for the pinned hash in `lfm/` returns
    /// exactly the deliberate exceptions.
    wrap_hash: WrapHash,
    /// D-HASH stage-0 census geometry (tests only; `None` everywhere else):
    /// the arena the width-16 walk's third sibling is hinted from. See
    /// [`LfmBuilder::with_p1w16_census`].
    p1w16_census: Option<ArenaId>,
    /// Whether a [`WrapHash::Blake3`] program's compressions are the lean
    /// tables' standard 7-round rows ([`Self::b3_compress`]) rather than
    /// `LFM_BLAKE3`'s. Off by default: every program today emits what it
    /// emitted. See [`Self::with_b3_lean`].
    b3_lean: bool,
    /// How a BLAKE3 opening is checked against its tree's cap, when the
    /// program's deriver names it ([`Self::with_cap_mux`]); `None` takes the
    /// process's knob (`merkle_cap::cap_mux`).
    cap_mux: Option<super::merkle_cap::CapMux>,
    /// Cap tables emitted so far ([`Self::cap_table`]): the next one's tag.
    cap_tables: u32,
    /// The first address [`Self::read_counts`] counts: 0, or where the last
    /// [`Self::seal`] left off. Reads below it are counted in `outside`.
    base: u64,
    /// Reads, since the last seal, of addresses below `base`, by address.
    outside: HashMap<u64, u64>,
    /// Instructions handed over by seals so far.
    sealed: usize,
    /// A count pass's counter, when the builder counts instead of holding
    /// ([`Self::count_from_here`]).
    #[cfg(feature = "parallel")]
    counting: Option<Box<super::pieces::ChunkCounter>>,
}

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

    /// Build under an explicitly chosen wrap hash.
    ///
    /// Program-level and set once, before anything is emitted: the hash decides
    /// what the program's Merkle and transcript constructions compute, so a
    /// program half-emitted under one and half under the other is not a
    /// program. It is taken by value for that reason — there is no setter that
    /// can run mid-emission.
    pub fn with_wrap_hash(mut self, wrap_hash: WrapHash) -> Self {
        assert!(
            self.instrs.is_empty() && self.sealed == 0 && self.next_addr == 0,
            "the wrap hash is program shape and must be chosen before emission"
        );
        self.wrap_hash = wrap_hash;
        self
    }

    /// Emit a [`WrapHash::Blake3`] program's BLAKE3 compressions as the lean
    /// tables' rows ([`Self::b3_compress`]): every hash the byte constructions
    /// emit (`edsl`'s chain, leaf and parent) computes the same standard
    /// 7-round digest either way; what moves is the chip that proves it. A
    /// leaf then takes its felts as `Felts` blocks (no `BitDec` a value) and a
    /// parent its two digests' words as one `Lanes` block. Program shape, so
    /// chosen before emission like the wrap hash; only the block prover
    /// (W-LFM) proves the lean rows.
    pub fn with_b3_lean(mut self, lean: bool) -> Self {
        assert!(
            self.instrs.is_empty() && self.sealed == 0 && self.next_addr == 0,
            "the BLAKE3 chip is program shape and must be chosen before emission"
        );
        self.b3_lean = lean;
        self
    }

    /// Check BLAKE3 openings against their caps in `mode`, whatever the
    /// process's knob says: a verifier's derivation names it, so its
    /// environment cannot choose the program a proof is checked against.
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

    /// Whether this program's BLAKE3 compressions are the lean tables' rows:
    /// a [`WrapHash::Blake3`] program built [`Self::with_b3_lean`].
    pub fn b3_lean(&self) -> bool {
        self.b3_lean && self.wrap_hash == WrapHash::Blake3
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
        self.instrs.push(instr);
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

    /// The arenas declared so far, with their lengths.
    #[cfg(feature = "parallel")]
    pub(crate) fn arena_schema(&self) -> &ArenaSchema {
        &self.arena_schema
    }

    /// ★ Hands over what was emitted since the last seal (or since the
    /// start) and keeps emitting: the instructions, the addresses they
    /// allocated, how often each of those was read so far, and how often
    /// each address below them was read since the last seal. Later reads of
    /// the sealed addresses are counted as reads from outside by the next
    /// seal. The pieces of one builder, in order, are the unsealed program:
    /// the same instructions, and each address's reads, its own piece's and
    /// the later pieces', are the unsealed builder's count. Constants stay
    /// interned across seals. A sealing builder is never finished
    /// ([`Self::finish`]).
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
        super::pieces::SealedPiece {
            first_addr: first,
            end_addr: end,
            instrs,
            reads,
            outside,
        }
    }

    /// ⚠ CENSUS ONLY — the emitted program is NOT executable. Emit the
    /// algebraic constructions in a Poseidon1 width-16 geometry (rate-12
    /// leaves and transcript, 4-ary Merkle walks and cap roots) so the
    /// program's per-chip rows are the ones that geometry would cost
    /// (D-HASH stage 0). The socket is still 12 felts wide, so each width-16
    /// hash is emitted as ONE stand-in `permute` row over three of its cells:
    /// the row counts are exact, the values are not. Test-only by
    /// construction: nothing outside `cfg(test)` can set it.
    #[cfg(test)]
    pub fn with_p1w16_census(mut self) -> Self {
        assert!(
            self.instrs.is_empty() && self.sealed == 0 && self.next_addr == 0,
            "the census geometry is program shape and must be chosen before emission"
        );
        let arena = self.declare_arena(1);
        self.p1w16_census = Some(arena);
        self
    }

    /// The census geometry's sibling arena, when the census geometry is on.
    pub fn p1w16_census(&self) -> Option<ArenaId> {
        self.p1w16_census
    }

    fn alloc(&mut self) -> Addr {
        let addr = Addr(self.next_addr);
        self.next_addr += 1;
        // Keeps `read_counts` exactly as long as the address space, which is
        // what lets `read` index instead of hash.
        self.read_counts.push(0);
        addr
    }

    fn read(&mut self, addr: Addr) {
        match addr.0.checked_sub(self.base) {
            Some(k) => self.read_counts[k as usize] += 1,
            None => *self.outside.entry(addr.0).or_insert(0) += 1,
        }
    }

    // ---- constants (interned; one LFM_CONST row per distinct word) ----

    fn word_const(&mut self, value: LfmWord) -> Addr {
        let key: [u64; 4] = core::array::from_fn(|i| GoldilocksField::canonical(value[i].value()));
        if let Some(&addr) = self.const_pool.get(&key) {
            return addr;
        }
        let out = self.alloc();
        self.push_instr(Instr::Const {
            out,
            value,
            mult: 0,
        });
        self.const_pool.insert(key, out);
        out
    }

    pub fn felt_const(&mut self, v: FE) -> Felt {
        Felt(self.word_const(base_word(v)))
    }

    pub fn ext_const(&mut self, v: &FEE) -> Ext {
        Ext(self.word_const(ext_word(v)))
    }

    pub fn digest_const(&mut self, v: LfmWord) -> DigestVal {
        DigestVal(self.word_const(v))
    }

    pub fn bit_const(&mut self, b: bool) -> Bit {
        Bit(self.word_const(base_word(if b { FE::one() } else { FE::zero() })))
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
    /// `a / b` under the machine convention `0/0 = 1`, `x/0 = error`.
    pub fn div(&mut self, a: Felt, b: Felt) -> Felt {
        self.balu(BaseOp::Div, a, b, None)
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
    /// `a / b` under `0/0 = (1, 0, 0)`, `x/0 = error`.
    pub fn ediv(&mut self, a: Ext, b: Ext) -> Ext {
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

    /// Canonical 64-bit decomposition; returns the low `nbits` bits as cells
    /// (low-to-high). Only these become memory cells; all 64 bits exist as
    /// constrained witness columns either way.
    pub fn bit_dec(&mut self, x: Felt, nbits: usize) -> Vec<Bit> {
        assert!(nbits <= 64, "bit_dec: at most 64 bits");
        self.read(x.0);
        let bits: Vec<(Addr, u64)> = (0..nbits).map(|_| (self.alloc(), 0)).collect();
        let handles = bits.iter().map(|(a, _)| Bit(*a)).collect();
        self.push_instr(Instr::BitDec {
            input: x.0,
            bits,
            halves: None,
        });
        handles
    }

    /// The two BIG-ENDIAN `u32` halves of `x`'s 8-byte rendering —
    /// `[byteswap32(high word), byteswap32(low word)]` — as one `BitDec` row
    /// and NOTHING else: the halves are bus sends that are linear forms over
    /// the row's own bit columns, so the 64 base-ALU rows the in-program
    /// recomposition used to cost are gone. Canonicity (`< p`) is enforced by
    /// the row, exactly as production renders `canonical_u64()`.
    pub fn bit_dec_be_halves(&mut self, x: Felt) -> [Felt; 2] {
        self.read(x.0);
        let halves = [(self.alloc(), 0), (self.alloc(), 0)];
        self.push_instr(Instr::BitDec {
            input: x.0,
            bits: Vec::new(),
            halves: Some(halves),
        });
        [Felt(halves[0].0), Felt(halves[1].0)]
    }

    // ---- hash ----

    /// Two digest cells → one digest cell.
    pub fn compress(&mut self, a: DigestVal, b: DigestVal) -> DigestVal {
        self.two_to_one(HashMode::Compress, a, b)
    }

    /// One step of a Merkle LEAF chain: absorb one cell, read as four FIELD
    /// ELEMENTS, into the running accumulator `acc`.
    ///
    /// The only mode whose second input is not a digest: each felt is split into
    /// a checked `lo`/`hi` `u32` pair inside the chip, so arbitrary Goldilocks
    /// data can be hashed by a socket whose lanes must be `u32`. The `"LFML"`
    /// domain keeps a leaf un-replayable as a parent whatever the tree's shape.
    ///
    /// **One call absorbs four felts AND chains**, because the accumulator rides
    /// in the message rather than being folded in afterwards: a wide leaf over
    /// `k` cells costs `k` hashes against the `2k − 1` a felts-only leaf plus a
    /// fold of the results costs (COMMIT.md §1.2). The chain binds cell ORDER
    /// for free; what it does not bind is the leaf's SHAPE, which is the header
    /// cell's job in the commitment layer above this.
    pub fn leaf(&mut self, acc: DigestVal, felts: Cell) -> DigestVal {
        self.read(acc.0);
        self.read(felts.0);
        let out = self.alloc();
        self.push_instr(Instr::Hash {
            mode: HashMode::Leaf,
            ins: [acc.0, felts.0, Addr(0)],
            outs: [out, Addr(0), Addr(0)],
            mults: [0, 0, 0],
        });
        DigestVal(out)
    }

    /// One step of the Fiat–Shamir transcript chain: two cells → one cell, in
    /// the TRANSCRIPT hash domain.
    ///
    /// The same socket and the same columns as [`LfmBuilder::compress`]; the
    /// row's preprocessed mode selects the domain tag, so a transcript step and
    /// a Merkle parent over the same two cells are different digests. Callers
    /// go through [`super::edsl::SpongeVar`] rather than here — the chain's
    /// operand sequence is what its security argument rests on, and a raw step
    /// is an easy way to break it.
    pub fn transcript_step(&mut self, a: DigestVal, b: DigestVal) -> DigestVal {
        self.two_to_one(HashMode::Transcript, a, b)
    }

    fn two_to_one(&mut self, mode: HashMode, a: DigestVal, b: DigestVal) -> DigestVal {
        debug_assert!(mode.is_two_to_one());
        self.read(a.0);
        self.read(b.0);
        let out = self.alloc();
        self.push_instr(Instr::Hash {
            mode,
            ins: [a.0, b.0, Addr(0)],
            outs: [out, Addr(0), Addr(0)],
            mults: [0, 0, 0],
        });
        DigestVal(out)
    }

    /// Full three-cell state permutation.
    pub fn permute(&mut self, state: [Cell; 3]) -> [Cell; 3] {
        for c in &state {
            self.read(c.0);
        }
        let outs = [self.alloc(), self.alloc(), self.alloc()];
        self.push_instr(Instr::Hash {
            mode: HashMode::Permute,
            ins: [state[0].0, state[1].0, state[2].0],
            outs,
            mults: [0, 0, 0],
        });
        outs.map(Cell)
    }

    /// One width-16 Poseidon1 permutation (`Instr::Hash16`): four cells in,
    /// all sixteen lanes permuted, four cells out. A program that emits one
    /// emits no twelve-felt hash row (the admission validator), and proves
    /// under `HasherKind::Poseidon1W16`.
    pub fn hash16(&mut self, ins: [Cell; 4]) -> [Cell; 4] {
        for c in &ins {
            self.read(c.0);
        }
        let outs = [self.alloc(), self.alloc(), self.alloc(), self.alloc()];
        self.push_instr(Instr::Hash16(Box::new(super::instr::Hash16Operands {
            ins: ins.map(|c| c.0),
            outs,
            mults: [0; 4],
        })));
        outs.map(Cell)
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

    /// Assemble an ext cell `(a0, a1, a2, 0)` from three base cells (lane 3
    /// is the shared zero constant).
    pub fn pack_ext(&mut self, a0: Felt, a1: Felt, a2: Felt) -> Ext {
        let zero = self.felt_const(FE::zero());
        Ext(self.pack_word([a0, a1, a2, zero]).0)
    }

    // ---- keccak-f[1600] (LFM_KECCAK) ----

    /// One `keccak-f[1600]` permutation over 13 state words.
    ///
    /// The 25 `u64` lanes travel as 50 `u32` halves packed four to a word:
    /// word `j` carries halves `4j..4j+3`, half `h` is the low (`h` even) or
    /// high (`h` odd) 32 bits of lane `h / 2`. The last word's top two lanes
    /// are unused and must be zero — the bus pins them as tuple constants, and
    /// the executor errors on a nonzero one. Every lane of every input word
    /// must be a canonical value below `2^32`.
    pub fn keccak_f(&mut self, state: [Cell; layout::keccak::NUM_WORDS]) -> [Cell; 13] {
        self.emit_keccak(KeccakMode::Permute, state, [Cell(Addr(0)); 9], false)
            .0
    }

    /// One sponge absorb step: XOR a 136-byte rate block (9 words of `u32`
    /// halves, the top two half slots unused and zero) into the state's rate
    /// region, then permute.
    pub fn keccak_absorb(
        &mut self,
        state: [Cell; layout::keccak::NUM_WORDS],
        block: [Cell; layout::keccak::BLOCK_WORDS],
    ) -> [Cell; 13] {
        self.emit_keccak(KeccakMode::Absorb, state, block, false).0
    }

    /// Absorb, and additionally materialize the byte-REVERSED digest of the
    /// resulting state as two words — the production transcript's `sample()`,
    /// which both returns those bytes and re-absorbs them as the next segment's
    /// prefix. Free on the bus (see `layout::keccak::REV_ADDR0`).
    pub fn keccak_absorb_rev(
        &mut self,
        state: [Cell; layout::keccak::NUM_WORDS],
        block: [Cell; layout::keccak::BLOCK_WORDS],
    ) -> ([Cell; 13], [Cell; 2]) {
        let (outs, rev) = self.emit_keccak(KeccakMode::Absorb, state, block, true);
        (outs, rev.expect("requested"))
    }

    fn emit_keccak(
        &mut self,
        mode: KeccakMode,
        state: [Cell; layout::keccak::NUM_WORDS],
        block: [Cell; layout::keccak::BLOCK_WORDS],
        want_rev: bool,
    ) -> ([Cell; 13], Option<[Cell; 2]>) {
        for c in &state {
            self.read(c.0);
        }
        if mode == KeccakMode::Absorb {
            for c in &block {
                self.read(c.0);
            }
        }
        let outs: [Addr; 13] = core::array::from_fn(|_| self.alloc());
        let rev_outs: Option<[Addr; 2]> = want_rev.then(|| core::array::from_fn(|_| self.alloc()));
        self.push_instr(Instr::KeccakF(Box::new(super::instr::KeccakOperands {
            mode,
            ins: state.map(|c| c.0),
            block: block.map(|c| c.0),
            outs,
            mults: [0; 13],
            rev: rev_outs.map(|outs| super::instr::KeccakReversedDigest {
                outs,
                mults: [0; 2],
            }),
        })));
        (outs.map(Cell), rev_outs.map(|r| r.map(Cell)))
    }

    // ---- BLAKE3 compression (LFM_BLAKE3) ----

    /// One BLAKE3 compression: `compress(h, m, t, block_len, flags)`, returning
    /// the full 16-word output as four machine words.
    ///
    /// `h` is the chaining value as two words of four `u32` lanes; `m` is the
    /// 64-byte message block as four; `params` is one word carrying
    /// `(t_lo, t_hi, block_len, flags)`. Every lane of every input must be a
    /// canonical value below `2^32` — the chip decomposes each into four
    /// BITWISE-range-checked byte columns, so no larger value exists on the AIR
    /// side and the executor errors rather than producing an unprovable witness.
    ///
    /// The digest of the compression is output words 0 and 1 (`out[0..8]`
    /// little-endian), so callers wanting a `Blake3Digest` take the first two of
    /// the four. The chaining value of the *next* block is the same two words,
    /// which is what makes [`super::edsl::blake3`]'s multi-block framing free of
    /// any repacking between blocks.
    ///
    /// Callers should go through [`super::edsl`]'s framing rather than here: the
    /// flag schedule and `block_len` convention are what `Blake3Chain` is, and a
    /// raw compression is an easy way to emit a different hash.
    pub fn blake3_compress(
        &mut self,
        h: [Cell; 2],
        m: [Cell; 4],
        params: Cell,
    ) -> [Cell; layout::blake3::OUT_WORDS] {
        self.emit_blake3(h, m, params, false).0
    }

    /// [`LfmBuilder::blake3_compress`], additionally materializing the
    /// byte-REVERSED digest as two more words — the production transcript's
    /// `sample()`, which both returns those bytes and re-absorbs them as the
    /// next segment's prefix. Free on the bus (see `layout::blake3::REV_ADDR0`).
    pub fn blake3_compress_rev(
        &mut self,
        h: [Cell; 2],
        m: [Cell; 4],
        params: Cell,
    ) -> ([Cell; layout::blake3::OUT_WORDS], [Cell; 2]) {
        let (outs, rev) = self.emit_blake3(h, m, params, true);
        (outs, rev.expect("requested"))
    }

    fn emit_blake3(
        &mut self,
        h: [Cell; 2],
        m: [Cell; 4],
        params: Cell,
        want_rev: bool,
    ) -> (
        [Cell; layout::blake3::OUT_WORDS],
        Option<[Cell; layout::blake3::DIGEST_WORDS]>,
    ) {
        // Machine order: `h` is `u32` words 0..8, `m` is 8..24, and `params` is
        // 24..28 — the layout `Blake3Operands` documents and `blake3_chip`'s
        // `input_words` builds.
        let ins: [Addr; layout::blake3::IN_WORDS] =
            [h[0].0, h[1].0, m[0].0, m[1].0, m[2].0, m[3].0, params.0];
        for a in &ins {
            self.read(*a);
        }
        let outs: [Addr; layout::blake3::OUT_WORDS] = core::array::from_fn(|_| self.alloc());
        let rev_outs: Option<[Addr; layout::blake3::DIGEST_WORDS]> =
            want_rev.then(|| core::array::from_fn(|_| self.alloc()));
        self.push_instr(Instr::Blake3(Box::new(super::instr::Blake3Operands {
            ins,
            outs,
            mults: [0; layout::blake3::OUT_WORDS],
            rev: rev_outs.map(|outs| super::instr::Blake3ReversedDigest {
                outs,
                mults: [0; layout::blake3::DIGEST_WORDS],
            }),
        })));
        (outs.map(Cell), rev_outs.map(|r| r.map(Cell)))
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

    // ---- hints / public ----

    pub fn declare_arena(&mut self, len: u32) -> ArenaId {
        self.arena_schema.lens.push(len);
        (self.arena_schema.lens.len() - 1) as ArenaId
    }

    /// How many arenas the program has declared so far.
    pub fn num_arenas(&self) -> usize {
        self.arena_schema.lens.len()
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
    pub fn hint_word(&mut self, arena: ArenaId, index: u32) -> Cell {
        let out = self.alloc();
        self.push_instr(Instr::Hint {
            arena,
            index,
            out,
            mult: 0,
        });
        Cell(out)
    }

    /// [`Self::hint_word`] reading arena word `alt` instead when `bit` is 1
    /// ([`Instr::HintOn`]). The bit is not read: it costs no row and adds
    /// nothing to its multiplicity, and it must be written before this hint
    /// (the validator checks).
    pub fn hint_word_on(&mut self, arena: ArenaId, index: u32, bit: Bit, alt: u32) -> Cell {
        let out = self.alloc();
        self.push_instr(Instr::HintOn {
            arena,
            index,
            alt,
            bit: bit.0,
            out,
            mult: 0,
        });
        Cell(out)
    }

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

    /// ★ `nodes` as a lookup table: one `LEAN_CAP` row a node, each reading
    /// its node's cell once, so every word a read returns IS one of these
    /// cells. Call it where the cap is authenticated, on the cells that were
    /// checked against the root (one word a node: a packed digest, or one
    /// word of each). Returns the handle reads name it by.
    ///
    /// Lean programs only ([`Self::with_b3_lean`] under BLAKE3, with lean
    /// compressions): the W-LFM prover's lean tables prove the table and its
    /// reads, and the admission validator refuses them anywhere else.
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
        let index = match bits.split_last() {
            None => self.felt_const(FE::zero()),
            Some((top, rest)) => {
                let two = self.felt_const(FE::from(2u64));
                rest.iter().rev().fold(top.as_felt(), |acc, bit| {
                    self.mul_add(acc, two, bit.as_felt())
                })
            }
        };
        self.cap_read_at(handle, index)
    }

    /// [`Self::cap_read`] at an index cell the caller built (a base felt). An
    /// index with no node makes the program unexecutable, and unprovable.
    pub fn cap_read_at(&mut self, handle: CapHandle, index: Felt) -> Cell {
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
        // program with lean compressions, whose lean tables carry it.
        if self.b3_lean() && self.instrs.iter().any(|i| matches!(i, Instr::B3l(_))) {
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
