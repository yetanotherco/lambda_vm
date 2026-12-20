//! The transcript's byte packer and field-draw helpers (the prover's `lfm::transcript_replay`).
//! Constant bytes cross as opaque [`KcBuild::LitByte`]s: the packer follows their count and the
//! cursor, never their values.

use alloc::vec::Vec;

use crate::{Code, KcBuild};

/// The WHIR transcript as a body sees it (the caller's sponge, fresh, forked or live): every
/// absorb and draw, in its order. A draw returns wires; the transcript is an input, not a builder
/// operation.
pub trait Transcript<B: KcBuild> {
    /// A constant byte run (a domain prefix, a label, a digest, a fork index), passed through.
    fn absorb_const_bytes(&mut self, b: &mut B, bytes: &[B::LitByte]);
    /// An extension value's coordinates, big-endian, in order.
    fn absorb_ext(&mut self, b: &mut B, value: B::Ext);
    /// A node's lanes (one `[felt; 4]` a word).
    fn absorb_digest_lanes(&mut self, b: &mut B, lanes: &[[B::Felt; 4]]);
    /// A node, its words unpacked.
    fn absorb_root(&mut self, b: &mut B, root: &B::Digest);
    /// One extension challenge.
    fn sample_ext(&mut self, b: &mut B) -> B::Ext;
    /// A query index's low `nbits` bits, low first.
    fn sample_index(&mut self, b: &mut B, nbits: usize) -> Vec<B::Bit>;
    /// A spent grind (`bits ≥ 1`): the nonce checked against the state, then absorbed.
    fn grind(&mut self, b: &mut B, bits: u8, nonce: B::Felt);
    /// The transcript's binding state, wide (a node).
    fn state_digest_wide(&mut self, b: &mut B) -> B::Digest;
    /// Another transcript's binding state (a node from [`Transcript::state_digest_wide`]), its
    /// words unpacked: a group's fork absorbs its local argue's state.
    fn absorb_state(&mut self, b: &mut B, state: &B::Digest);
    /// The carried cells of a transcript standing just after a draw (a piece's port and output:
    /// its cells as wires, its cursor and shape as structure words).
    type State: Clone + crate::piece::PieceOut<B>;
    /// This transcript's state; it stands just after a draw (refused anywhere else).
    fn squeezed(&self) -> Self::State;
    /// A transcript resumed from a state.
    fn resumed(state: Self::State) -> Self
    where
        Self: Sized;
    /// `bit ? new : old` on every carried cell (the states at one cursor).
    fn mux_state(b: &mut B, bit: B::Bit, old: &Self::State, new: &Self::State) -> Self::State
    where
        Self: Sized;
}

/// Bytes in one `u32` half.
pub const BYTES_PER_HALF: usize = 4;
/// `2^32 − 1`: the only `hi` half that can put a candidate at or above `p`.
const HI_MAX: u64 = 0xFFFF_FFFF;

/// A 64-bit candidate as its two `u32` halves: `value = hi·2^32 + lo`.
#[derive(Clone, Copy, Debug)]
pub struct Candidate<F> {
    pub lo: F,
    pub hi: F,
}

/// Require a canonical candidate: `lo / (2^32 − 1 − hi)` forces `lo = 0` where `hi` is maximal.
pub fn assert_canonical<B: KcBuild>(b: &mut B, c: Candidate<B::Felt>) {
    let hi_max = b.felt_code(Code::Value(HI_MAX));
    let g = b.sub(hi_max, c.hi);
    let _ = b.div(c.lo, g);
}

/// Recombine a candidate after [`assert_canonical`].
pub fn candidate_to_felt<B: KcBuild>(b: &mut B, c: Candidate<B::Felt>) -> B::Felt {
    let two32 = b.felt_code(Code::Value(1u64 << 32));
    b.mul_add(c.hi, two32, c.lo)
}

/// `x ≠ 0` as a bit: `x · (x / x²)`.
pub fn is_nonzero<B: KcBuild>(b: &mut B, x: B::Felt) -> B::Bit {
    let s = b.mul(x, x);
    let q = b.div(x, s);
    let m = b.mul(x, q);
    b.felt_bit(m)
}

/// A candidate's reject bit: `hi` maximal and `lo` nonzero.
pub fn candidate_out_of_range<B: KcBuild>(b: &mut B, c: Candidate<B::Felt>) -> B::Bit {
    let hi_max = b.felt_code(Code::Value(HI_MAX));
    let one = b.felt_code(Code::One);
    let g = b.sub(hi_max, c.hi);
    let hi_not_max = is_nonzero(b, g);
    let hi_not_max = b.bit_felt(hi_not_max);
    let hi_is_max = b.sub(one, hi_not_max);
    let witness = b.mul(hi_is_max, c.lo);
    is_nonzero(b, witness)
}

fn select_candidate<B: KcBuild>(
    b: &mut B,
    bit: B::Bit,
    l: Candidate<B::Felt>,
    r: Candidate<B::Felt>,
) -> Candidate<B::Felt> {
    let (ll, rl) = (b.felt_cell(l.lo), b.felt_cell(r.lo));
    let [lo, _] = b.select(bit, ll, rl);
    let (lh, rh) = (b.felt_cell(l.hi), b.felt_cell(r.hi));
    let [hi, _] = b.select(bit, lh, rh);
    Candidate {
        lo: b.cell_felt(lo),
        hi: b.cell_felt(hi),
    }
}

/// The first in-range candidate of the draw group (the last on a total miss, so canonicity
/// refuses it); under `live`, a zero candidate where the cell is zero.
pub fn felt_of_candidates_live<B: KcBuild>(
    b: &mut B,
    candidates: &[Candidate<B::Felt>],
    live: Option<B::Felt>,
) -> B::Felt {
    let n = candidates.len();
    let mut chosen = match candidates.last() {
        Some(c) => *c,
        None => panic!("at least one candidate"),
    };
    for candidate in candidates[..n - 1].iter().rev() {
        let out_of_range = candidate_out_of_range(b, *candidate);
        chosen = select_candidate(b, out_of_range, *candidate, chosen);
    }
    if let Some(live) = live {
        let zero = b.felt_code(Code::Zero);
        let bit = b.felt_bit(live);
        let zero = Candidate { lo: zero, hi: zero };
        chosen = select_candidate(b, bit, zero, chosen);
    }
    assert_canonical(b, chosen);
    candidate_to_felt(b, chosen)
}

/// `Σ_i 2^i · bits[i]`, bits low to high, by Horner from the top.
pub fn bits_to_felt<B: KcBuild>(b: &mut B, bits: &[B::Bit]) -> B::Felt {
    let two = b.felt_code(Code::Value(2));
    let mut iter = bits.iter().rev();
    let mut acc = match iter.next() {
        Some(bit) => b.bit_felt(*bit),
        None => panic!("at least one bit"),
    };
    for bit in iter {
        let bit = b.bit_felt(*bit);
        acc = b.mul_add(acc, two, bit);
    }
    acc
}

/// A half split at byte `k`: its low `k` bytes and the rest, recomposed and asserted equal.
pub fn split_half<B: KcBuild>(b: &mut B, d: B::Felt, k: usize) -> (B::Felt, B::Felt) {
    assert!(
        (1..BYTES_PER_HALF).contains(&k),
        "split_half: k must be in 1..4, got {k}"
    );
    let bits = b.bit_dec32(d);
    let lo = bits_to_felt(b, &bits[..8 * k]);
    let hi = bits_to_felt(b, &bits[8 * k..]);
    let shift = b.felt_code(Code::Value(1u64 << (8 * k)));
    let recomposed = b.mul_add(hi, shift, lo);
    b.assert_eq(d, recomposed);
    (lo, hi)
}

/// One piece of a byte string: constant bytes (any length, any alignment) or machine halves.
#[derive(Clone, Copy, Debug)]
pub enum Piece<'a, L, F> {
    Const(&'a [L]),
    Halves(&'a [F]),
}

/// The half under construction: its constant bytes so far (fewer than four), or a machine
/// value in its low `filled` bytes (high bytes zero).
enum Partial<L, F> {
    Const(Vec<L>),
    Mixed(F, usize),
}

struct Packer<B: KcBuild> {
    out: Vec<B::Felt>,
    partial: Partial<B::LitByte, B::Felt>,
}

impl<B: KcBuild> Packer<B> {
    fn filled(&self) -> usize {
        match &self.partial {
            Partial::Const(v) => v.len(),
            Partial::Mixed(_, f) => *f,
        }
    }

    fn push_const(&mut self, b: &mut B, bytes: &[B::LitByte]) {
        for &byte in bytes {
            b.enter("pack_byte");
            match core::mem::replace(&mut self.partial, Partial::Const(Vec::new())) {
                Partial::Const(mut v) => {
                    v.push(byte);
                    if v.len() == BYTES_PER_HALF {
                        let lit = b.lit_le(&v, 0);
                        let c = b.felt_lit(lit);
                        self.out.push(c);
                        v.clear();
                    }
                    self.partial = Partial::Const(v);
                }
                Partial::Mixed(m, filled) => {
                    let lit = b.lit_le(&[byte], filled as u32);
                    let w = b.felt_lit(lit);
                    let m = b.add(m, w);
                    if filled + 1 == BYTES_PER_HALF {
                        self.out.push(m);
                        self.partial = Partial::Const(Vec::new());
                    } else {
                        self.partial = Partial::Mixed(m, filled + 1);
                    }
                }
            }
            b.leave("pack_byte");
        }
    }

    fn merge(&mut self, b: &mut B, v: B::Felt, filled: usize) -> B::Felt {
        let shift = b.felt_code(Code::Value(1u64 << (8 * filled)));
        match core::mem::replace(&mut self.partial, Partial::Const(Vec::new())) {
            Partial::Const(c) => {
                let lit = b.lit_le(&c, 0);
                let base = b.felt_lit(lit);
                b.mul_add(v, shift, base)
            }
            Partial::Mixed(m, _) => b.mul_add(v, shift, m),
        }
    }

    fn push_half(&mut self, b: &mut B, v: B::Felt) {
        let filled = self.filled();
        if filled == 0 {
            self.out.push(v);
            return;
        }
        let room = BYTES_PER_HALF - filled;
        // A whole half is wider than any room left: it finishes this half and opens the next.
        let (lo, hi) = split_half(b, v, room);
        let merged = self.merge(b, lo, filled);
        self.out.push(merged);
        self.partial = Partial::Mixed(hi, BYTES_PER_HALF - room);
    }

    fn finish(mut self, b: &mut B) -> Vec<B::Felt> {
        match core::mem::replace(&mut self.partial, Partial::Const(Vec::new())) {
            Partial::Const(v) if v.is_empty() => {}
            Partial::Const(v) => {
                let lit = b.lit_le(&v, 0);
                let c = b.felt_lit(lit);
                self.out.push(c);
            }
            Partial::Mixed(m, _) => self.out.push(m),
        }
        self.out
    }
}

/// A byte string's `u32` halves at the byte cursor: aligned machine halves pass through with no
/// instruction, constant runs pack into literal halves, an unaligned half is split and spliced.
pub fn pack_pieces<'a, B: KcBuild>(
    b: &mut B,
    pieces: impl IntoIterator<Item = Piece<'a, B::LitByte, B::Felt>>,
) -> Vec<B::Felt>
where
    B::LitByte: 'a,
    B::Felt: 'a,
{
    let mut p: Packer<B> = Packer {
        out: Vec::new(),
        partial: Partial::Const(Vec::new()),
    };
    for piece in pieces {
        b.enter("pack_piece");
        match piece {
            Piece::Const(bytes) => p.push_const(b, bytes),
            Piece::Halves(halves) => {
                for h in halves {
                    p.push_half(b, *h);
                }
            }
        }
        b.leave("pack_piece");
    }
    p.finish(b)
}
