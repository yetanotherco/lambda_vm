//! Straight-line LFM instructions. Dense addresses follow emission order, and the admission
//! validator checks that operands precede their writes. The compiler fills each output's static
//! read multiplicity.
//!
//! An equality assertion divides the difference by zero. The AIR equation `in2·out = in1` and the
//! executor require that numerator to vanish.

use crate::tables::types::FE;

use super::layout;

/// A write-once memory cell address (dense index into the address space).
#[cfg_attr(
    feature = "parallel",
    derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Addr(pub u64);

/// Identifies a host-supplied arena (id-addressed word sequence).
pub type ArenaId = u32;

/// Base-field ALU operations. `MulAdd` computes `a·b + c` (the Horner step).
#[cfg_attr(
    feature = "parallel",
    derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BaseOp {
    Add,
    Sub,
    Mul,
    Div,
    MulAdd,
}

/// Fp3 ALU operations, on word lanes 0–2. `MulAdd` is `a·b + c`; `MulBase`
/// multiplies an extension element by a base element (3 base muls, not 9).
#[cfg_attr(
    feature = "parallel",
    derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtOp {
    Add,
    Sub,
    Mul,
    Div,
    MulAdd,
    MulBase,
}

/// The chaining value an [`Instr::B3l`] compression starts from.
#[cfg_attr(
    feature = "parallel",
    derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum B3lCv {
    /// BLAKE3's IV: a constant of the row, nothing read.
    Iv,
    /// Two words of four `u32` lanes: `h[0..4]`, then `h[4..8]`.
    Words([Addr; layout::b3l::DIGEST_WORDS]),
}

/// The 64-byte block an [`Instr::B3l`] compression absorbs.
#[cfg_attr(
    feature = "parallel",
    derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum B3lBlock {
    /// Four words of four `u32` lanes: message words `m[0..16]` in order,
    /// each little-endian in the block.
    Lanes([Addr; layout::b3l::LANE_WORDS]),
    /// Two words of four field elements: eight felts in order, each its
    /// canonical value's eight BIG-endian bytes — what the block format's
    /// leaves hash (`whir_hash`, `blake3_joint`).
    Felts([Addr; layout::b3l::FELT_WORDS]),
}

/// [`Instr::B3l`] uses standard seven-round BLAKE3 at counter zero. It writes two digest words and
/// optionally two byte-reversed words. Program constants fix the frame's length and flags.
#[cfg_attr(
    feature = "parallel",
    derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)
)]
#[derive(Debug, Clone, PartialEq)]
pub struct B3lOperands {
    pub cv: B3lCv,
    pub block: B3lBlock,
    pub block_len: u8,
    pub flags: u8,
    pub outs: [Addr; layout::b3l::DIGEST_WORDS],
    pub mults: [u64; layout::b3l::DIGEST_WORDS],
    /// When set, the row ALSO writes the byte-reversed digest as two words —
    /// the transcript's `sample()`. Free on the bus.
    pub rev: Option<B3lReversed>,
}

/// The reversed-digest outputs of a [`B3lOperands`] row.
#[cfg_attr(
    feature = "parallel",
    derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)
)]
#[derive(Debug, Clone, PartialEq)]
pub struct B3lReversed {
    pub outs: [Addr; layout::b3l::DIGEST_WORDS],
    pub mults: [u64; layout::b3l::DIGEST_WORDS],
}

impl B3lOperands {
    /// The words this compression reads: the chaining value's (none under the
    /// IV), then the block's, in order.
    pub fn read_words(&self) -> impl Iterator<Item = Addr> + '_ {
        let cv: &[Addr] = match &self.cv {
            B3lCv::Iv => &[],
            B3lCv::Words(w) => w,
        };
        let block: &[Addr] = match &self.block {
            B3lBlock::Lanes(w) => w,
            B3lBlock::Felts(w) => w,
        };
        cv.iter().chain(block).copied()
    }
}

/// The chaining value an [`Instr::B2l`] compression starts from.
#[cfg_attr(
    feature = "parallel",
    derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum B2lCv {
    /// The parameter-block IV for the operands' output length: nothing read.
    Iv,
    /// Four words of four `u32` lanes: `h[0..8]` as little-endian halves.
    Words([Addr; 4]),
}

/// One 64-byte half of an [`Instr::B2l`] block.
#[cfg_attr(
    feature = "parallel",
    derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum B2lHalf {
    /// Four words of four `u32` lanes, each little-endian in the block.
    Lanes([Addr; 4]),
    /// Two words of four field elements, each its canonical value's eight big-endian bytes.
    Felts([Addr; 2]),
}

/// [`Instr::B2l`]: one RFC 7693 BLAKE2b compression (twelve rounds) on the lean tables
/// (`lfm::blake2b_lean`). Program constants fix the output length and the final flag; the byte
/// counter is a constant too (the immediate mode) or a counter word's count plus a constant
/// transition (the data-counter mode, `ctr`). It writes `h'` as four words, optionally the tail
/// word `(h'_8, h'_9, 0, 0)` and the first 32 digest bytes reversed as two words.
#[cfg_attr(
    feature = "parallel",
    derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)
)]
#[derive(Debug, Clone, PartialEq)]
pub struct B2lOperands {
    /// The digest length the parameter block names: 32 or 40.
    pub outlen: u8,
    pub cv: B2lCv,
    pub halves: [B2lHalf; 2],
    /// The byte counter after this block (the immediate mode), or the transition `Δ < 2^32`
    /// added to the counter word's count (the data-counter mode).
    pub t: u64,
    /// The data-counter mode's counter word `(base_lo, base_hi, 0, 0)` (`u32` lanes): the byte
    /// counter is `base + t`. `None`: the immediate mode.
    pub ctr: Option<Addr>,
    pub last: bool,
    pub outs: [Addr; 4],
    pub mults: [u64; 4],
    pub tail: Option<(Addr, u64)>,
    pub rev: Option<B3lReversed>,
}

impl B2lOperands {
    /// The words this compression reads: the chaining value's (none under the IV), then the
    /// block's, half by half, then the counter word (the data-counter mode only).
    pub fn read_words(&self) -> impl Iterator<Item = Addr> + '_ {
        let cv: &[Addr] = match &self.cv {
            B2lCv::Iv => &[],
            B2lCv::Words(w) => w,
        };
        let half = |h: &B2lHalf| -> Vec<Addr> {
            match h {
                B2lHalf::Lanes(w) => w.to_vec(),
                B2lHalf::Felts(w) => w.to_vec(),
            }
        };
        cv.iter()
            .copied()
            .chain(half(&self.halves[0]))
            .chain(half(&self.halves[1]))
            .chain(self.ctr)
    }
}

/// One authenticated Merkle cap as a lookup table ([`Instr::CapTable`]).
#[cfg_attr(
    feature = "parallel",
    derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)
)]
#[derive(Debug, Clone, PartialEq)]
pub struct CapTableOperands {
    /// The table's tag: its ordinal among the program's cap tables (`0, 1,
    /// …` in program order), unique to it, and the value its handle holds.
    pub tag: u32,
    /// The cap's node cells, one word each, index order: row `i` reads node
    /// `i` once and offers `(tag, i, word)` to the readers.
    pub nodes: Vec<Addr>,
    /// The handle cell this instruction writes (value: the tag as a base
    /// felt). A read takes the table's tag from it, which orders every read
    /// after the table in a schedule.
    pub handle: Addr,
    pub handle_mult: u64,
}

/// One LFM instruction. Operand-field conventions:
///
/// - `c` on the ALU ops is meaningful iff the op is `MulAdd` (and is emitted
///   as address 0 otherwise — the corresponding bus receive is gated by the
///   `MulAdd` selector, so the placeholder is never read).
/// - `BitDec.bits` lists, low-to-high from bit 0, exactly the bit cells the
///   program consumes; bits beyond `bits.len()` exist as constrained witness
///   columns but get no memory cell.
#[cfg_attr(
    feature = "parallel",
    derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)
)]
#[derive(Debug, Clone, PartialEq)]
pub enum Instr {
    Const {
        out: Addr,
        value: [FE; 4],
        mult: u64,
    },
    BaseAlu {
        op: BaseOp,
        out: Addr,
        a: Addr,
        b: Addr,
        c: Addr,
        mult: u64,
    },
    ExtAlu {
        op: ExtOp,
        out: Addr,
        a: Addr,
        b: Addr,
        c: Addr,
        mult: u64,
    },
    Select {
        bit: Addr,
        out_l: Addr,
        out_r: Addr,
        in_l: Addr,
        in_r: Addr,
        mult_l: u64,
        mult_r: u64,
    },
    /// A one-output select: `out = bit ? in_r : in_l`. Only the compiler makes
    /// it, from a [`Self::Select`] one of whose outputs nothing reads, in a
    /// program whose lean tables prove it (`LfmBuilder::with_b3_lean`): the
    /// W-LFM prover's `LEAN_MUX` table, not a fixed chip.
    Mux {
        bit: Addr,
        out: Addr,
        in_l: Addr,
        in_r: Addr,
        mult: u64,
    },
    /// An authenticated Merkle cap as a lookup table: one `LEAN_CAP` row a
    /// node, each reading its node's cell once (so the table's words ARE the
    /// cells the caller authenticated) and offering `(tag, index, word)` on
    /// `BusId::CapLookup` as often as the program reads it. Writes the handle
    /// cell. Lean programs only (`LfmBuilder::with_b3_lean`): the W-LFM
    /// prover's lean tables prove it, never a fixed chip.
    ///
    /// Boxed: the node list is the cap's length.
    CapTable(Box<CapTableOperands>),
    /// `out = nodes[index]` of the cap table whose handle is `handle`: one
    /// `LEAN_CAP_READ` row, reading the handle (the table's tag) and the
    /// index cell and looking `(tag, index, out)` up on `BusId::CapLookup`.
    /// An index with no table row has nothing to match and is unprovable.
    CapRead {
        handle: Addr,
        index: Addr,
        out: Addr,
        mult: u64,
    },
    BitDec {
        input: Addr,
        bits: Vec<(Addr, u64)>,
        /// The value's two BIG-ENDIAN `u32` halves as output cells —
        /// `[high-word half, low-word half]`, i.e. what
        /// `append_field_element` puts on the wire. `None` for a plain
        /// decomposition. The halves are linear forms over the bit columns,
        /// so they cost no extra row and no ALU work.
        halves: Option<[(Addr, u64); 2]>,
    },
    Hint {
        arena: ArenaId,
        index: u32,
        out: Addr,
        mult: u64,
    },
    /// Assemble a word from four base cells (unused lanes take the shared
    /// zero-constant cell). The lane↔word coupling is enforced purely by the
    /// `LFM_LANES` chip's bus tokens — no constraints.
    Pack {
        lanes: [Addr; 4],
        out: Addr,
        mult: u64,
    },
    /// Split a word into four base cells — the only way a hash-state or
    /// digest lane can reach the ALU (discovered as a real ISA gap in
    /// Milestone C: challenges are squeezed as cells but consumed as felts).
    Unpack {
        input: Addr,
        outs: [Addr; 4],
        mults: [u64; 4],
    },
    /// One standard 7-round BLAKE3 compression on the lean tables (`B3L_HEAD`,
    /// `B3L_ROUND`, `B3L_XOR`), which only the block prover (W-LFM) proves.
    ///
    /// Boxed: the operand arrays would grow every instruction in the program
    /// vector.
    B3l(Box<B3lOperands>),
    /// One BLAKE2b compression on the lean tables (`B2L_HEAD`, `B2L_ROUND`, `B3L_XOR`), which
    /// only the block prover (W-LFM) proves. Boxed, as [`Instr::B3l`].
    B2l(Box<B2lOperands>),
    Public {
        addr: Addr,
        index: u32,
    },
}

impl Instr {
    /// Append writes in ascending address order to the caller's buffer. Keep the operand
    /// conventions here so dependency walks avoid per-instruction allocations and use the same
    /// writes as [`Instr::writes`].
    pub fn writes_into(&self, out: &mut Vec<Addr>) {
        match self {
            Instr::Const { out: a, .. }
            | Instr::BaseAlu { out: a, .. }
            | Instr::ExtAlu { out: a, .. }
            | Instr::Hint { out: a, .. }
            | Instr::Pack { out: a, .. } => out.push(*a),
            Instr::Unpack { outs, .. } => out.extend_from_slice(outs),
            Instr::Select { out_l, out_r, .. } => {
                out.push(*out_l);
                out.push(*out_r);
            }
            Instr::Mux { out: o, .. } => out.push(*o),
            Instr::CapTable(t) => out.push(t.handle),
            Instr::CapRead { out: o, .. } => out.push(*o),
            Instr::BitDec { bits, halves, .. } => {
                out.extend(bits.iter().map(|(a, _)| *a));
                out.extend(halves.iter().flat_map(|hs| hs.iter().map(|(a, _)| *a)));
            }
            Instr::B3l(k) => {
                out.extend_from_slice(&k.outs);
                if let Some(rev) = &k.rev {
                    out.extend_from_slice(&rev.outs);
                }
            }
            Instr::B2l(k) => {
                out.extend_from_slice(&k.outs);
                if let Some((a, _)) = k.tail {
                    out.push(a);
                }
                if let Some(rev) = &k.rev {
                    out.extend_from_slice(&rev.outs);
                }
            }
            Instr::Public { .. } => {}
        }
    }

    /// The addresses this instruction reads (meaningful operands only, per the
    /// field conventions above), appended to `out`.
    ///
    /// The read half of [`Instr::writes_into`], and the same rule applies: this
    /// is the transcription, [`Instr::reads`] is the convenience wrapper.
    /// Does NOT clear `out`.
    pub fn reads_into(&self, out: &mut Vec<Addr>) {
        match self {
            Instr::Const { .. } | Instr::Hint { .. } => {}
            Instr::BaseAlu { op, a, b, c, .. } => {
                out.push(*a);
                out.push(*b);
                if *op == BaseOp::MulAdd {
                    out.push(*c);
                }
            }
            Instr::ExtAlu { op, a, b, c, .. } => {
                out.push(*a);
                out.push(*b);
                if *op == ExtOp::MulAdd {
                    out.push(*c);
                }
            }
            Instr::Select {
                bit, in_l, in_r, ..
            }
            | Instr::Mux {
                bit, in_l, in_r, ..
            } => {
                out.push(*bit);
                out.push(*in_l);
                out.push(*in_r);
            }
            Instr::BitDec { input, .. } => out.push(*input),
            // Every node, once: the table's rows are what bind its words.
            Instr::CapTable(t) => out.extend_from_slice(&t.nodes),
            Instr::CapRead { handle, index, .. } => {
                out.push(*handle);
                out.push(*index);
            }
            Instr::Pack { lanes, .. } => out.extend_from_slice(lanes),
            Instr::Unpack { input, .. } => out.push(*input),
            // The chaining value's words unless the IV, then the block's words:
            // exactly the head's memory receives, each gated by its mode.
            Instr::B3l(k) => out.extend(k.read_words()),
            Instr::B2l(k) => out.extend(k.read_words()),
            Instr::Public { addr, .. } => out.push(*addr),
        }
    }

    /// The addresses this instruction writes, in ascending order.
    pub fn writes(&self) -> Vec<Addr> {
        let mut v = Vec::new();
        self.writes_into(&mut v);
        v
    }

    /// The addresses this instruction reads (meaningful operands only, per
    /// the field conventions above).
    pub fn reads(&self) -> Vec<Addr> {
        let mut v = Vec::new();
        self.reads_into(&mut v);
        v
    }
}
