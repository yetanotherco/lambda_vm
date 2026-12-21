//! A compact wire encoding of a W-LFM proof: no archive headers, no padding.
//!
//! The rkyv archive a proof file is written with carries an 8-byte relative
//! pointer and length for every vector and pads to alignment. A C1 proof is
//! mostly short vectors (a block of `2^k` values, a Merkle path, a sumcheck
//! round), so that framing is a few percent of its bytes. This encoding writes
//! every length as a LEB128 varint and every value at its width: a base field
//! element as its eight canonical little-endian bytes, an extension element as
//! its three, a digest as its 32 bytes.
//!
//! ★ AN ENCODING, NOT A FORMAT. The decoded proof is the same value the prover
//! made, and the verifier checks that value; nothing here reaches a
//! transcript. The decoder is strict so one proof has exactly one encoding:
//! a field element at or above the modulus, an overlong varint, an unknown tag,
//! a length that cannot fit in what is left, or a trailing byte is refused.

use math::field::element::FieldElement;
use multilinear::claim_reduce::ReduceProof;
use multilinear::constraint_argument::ConstraintCore;
use multilinear::gkr::{GkrProof, LayerProof};
use multilinear::gkr_lockstep::{LockstepLayer, LockstepProof, TreeHalves};
use multilinear::stacked_eval::StackedProof;
use multilinear::sumcheck::{RoundProof as SumcheckRound, SumcheckProof};
use multilinear::whir_chain::{ChainProof, ChainRound, PathForm, RoundNonces, RoundOpenings};
use multilinear::whir_commit::{Commitment, CosetOpening};
use multilinear::whir_round::{GroupedRoundProof, RoundProof};
use stark::multilinear_table::batched::BatchedArgue;
use stark::multilinear_table::{MultiProof, TableProof};

use super::wlfm::WlfmProof;
use crate::tables::types::{FE, FEE, GoldilocksExtension as E, GoldilocksField as F};

/// The Goldilocks modulus: a base element's canonical value is below it.
const GOLDILOCKS: u64 = 0xFFFF_FFFF_0000_0001;

/// Available encodings for W-LFM proofs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WireFormat {
    /// The rkyv archive (today's file).
    Rkyv,
    /// [`encode`]: varints and canonical values, no framing.
    Compact,
    /// [`encode_dedup`]: [`Compact`](Self::Compact) with every Merkle sibling
    /// already sent replaced by a reference to it, so the nodes many paths
    /// share travel once.
    Dedup,
}

/// The bytes being written, and under [`WireFormat::Dedup`] every Merkle
/// sibling written so far with its index.
pub struct Out {
    bytes: Vec<u8>,
    seen: Option<std::collections::BTreeMap<Commitment, u64>>,
    tight: bool,
    path_len: Option<usize>,
    /// Depth-3 guard probe: the tight body's bytes by part.
    pub(crate) acc: TightParts,
}

/// Depth-3 guard probe (D-ROUTE2-DEPTH3-GUARD piece 1): a tight body's bytes by part. The exact
/// side is measured while [`encode_tight`] writes; the bound side is [`tight_bytes_max`]'s walk
/// over the shape alone.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TightParts {
    pub state: usize,
    pub roots: usize,
    pub whir_msgs: usize,
    pub successor: usize,
    pub nonces: usize,
    pub open_values: usize,
    pub path_bitmaps: usize,
    pub merkle: usize,
    pub final_value: usize,
    pub bus_sparse: usize,
    pub gkr_sparse: usize,
    pub sumchecks: usize,
    pub factors: usize,
    pub reduces: usize,
    pub answers: usize,
    /// Diagnostics, not bytes: digests on the wire, new digests (exact) or the most that can be new
    /// (bound), trees, nonces, sparse and factor slots.
    pub merkle_slots: usize,
    pub merkle_new: usize,
    pub trees: usize,
    pub nonce_count: usize,
    pub chains: usize,
}

impl TightParts {
    pub(crate) fn total(&self) -> usize {
        self.state
            + self.roots
            + self.whir_msgs
            + self.successor
            + self.nonces
            + self.open_values
            + self.path_bitmaps
            + self.merkle
            + self.final_value
            + self.bus_sparse
            + self.gkr_sparse
            + self.sumchecks
            + self.factors
            + self.reduces
            + self.answers
    }

    pub(crate) fn named(&self) -> [(&'static str, usize); 15] {
        [
            ("state", self.state),
            ("roots", self.roots),
            ("whir_msgs", self.whir_msgs),
            ("successor", self.successor),
            ("nonces", self.nonces),
            ("open_values", self.open_values),
            ("path_bitmaps", self.path_bitmaps),
            ("merkle", self.merkle),
            ("final_value", self.final_value),
            ("bus_sparse", self.bus_sparse),
            ("gkr_sparse", self.gkr_sparse),
            ("sumchecks", self.sumchecks),
            ("factors", self.factors),
            ("reduces", self.reduces),
            ("answers", self.answers),
        ]
    }
}

macro_rules! part {
    ($out:expr, $f:ident, $e:expr) => {{
        let before = $out.bytes.len();
        let r = $e;
        $out.acc.$f += $out.bytes.len() - before;
        r
    }};
}

fn varint_len(v: u64) -> usize {
    (64 - v.leading_zeros() as usize).div_ceil(7).max(1)
}

/// A digest (a root or a Merkle node) on the tight wire: 32 bytes, 40 under `blake2b-320`
/// ([`Commitment`]'s [`Wire`]).
const NODE_BYTES: usize = multilinear::whir_hash::WHIR_DIGEST_BYTES;

/// An extension element on the wire: 24 bytes (cubic), 32 under `ext4` ([`FEE`]'s [`Wire`]).
const EXT_BYTES: usize = 8 * crate::tables::types::EXT_DEGREE;

/// A claim reduction's bytes on the wire (`ReduceProof`'s generic [`Wire`]) for a table of
/// `num_vars` variables and `columns` committed columns: a degree-2 sumcheck of `num_vars` rounds
/// (`claim_reduce::verify` checks two evaluations a round) and one value per column.
fn reduce_proof_bytes(num_vars: usize, columns: usize) -> usize {
    varint_len(num_vars as u64)
        + num_vars * (varint_len(2) + 2 * EXT_BYTES)
        + varint_len(columns as u64)
        + EXT_BYTES * columns
}

impl Out {
    pub(crate) fn new(dedup: bool) -> Self {
        Self {
            bytes: Vec::new(),
            seen: dedup.then(std::collections::BTreeMap::new),
            tight: false,
            path_len: None,
            acc: TightParts::default(),
        }
    }

    pub(crate) fn push(&mut self, byte: u8) {
        self.bytes.push(byte);
    }

    pub(crate) fn extend_from_slice(&mut self, bytes: &[u8]) {
        self.bytes.extend_from_slice(bytes);
    }
    pub(crate) fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

/// A cursor over encoded bytes, and under [`WireFormat::Dedup`] every Merkle
/// sibling read so far.
pub struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
    tight: bool,
    sparse_budget: usize,
    path_len: Option<usize>,
    /// Under [`WireFormat::Dedup`]: every distinct sibling read so far, by
    /// index, and the same set for the "already held" check.
    table: Option<(Vec<Commitment>, std::collections::BTreeSet<Commitment>)>,
}

/// The longest encoding a decoder reads: 64 MiB, five times the largest
/// level proof (a block's level 1, ≈ 11 MB). Longer input is refused before
/// any of it is read. This bounds the bytes read; the memory a decoded value
/// takes is a bounded multiple of them (a dedup reference of one byte
/// decodes to a 32-byte digest, so about 32 times at worst, 2 GiB at the
/// cap), and no length is allocated before the bytes it claims are present
/// ([`MAX_PATH_SIBLINGS`] for a Merkle path).
pub const MAX_WIRE_BYTES: usize = 64 << 20;

/// The most siblings a Merkle path may carry: a path of a tree of `2^64`
/// leaves, past any tree a proof commits. A longer path is refused before
/// anything is allocated for it.
pub const MAX_PATH_SIBLINGS: usize = 64;

pub(crate) fn check_wire_len(bytes: &[u8]) -> Result<(), String> {
    if bytes.len() > MAX_WIRE_BYTES {
        return Err(format!(
            "{} bytes, past the {MAX_WIRE_BYTES} an encoding may take",
            bytes.len()
        ));
    }
    Ok(())
}

impl<'a> Reader<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            at: 0,
            tight: false,
            path_len: None,
            sparse_budget: 1 << 20,
            table: None,
        }
    }

    fn dedup(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            at: 0,
            tight: false,
            path_len: None,
            sparse_budget: 1 << 20,
            table: Some((Vec::new(), std::collections::BTreeSet::new())),
        }
    }

    pub(crate) fn left(&self) -> usize {
        self.bytes.len() - self.at
    }

    pub(crate) fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if n > self.left() {
            return Err(format!(
                "the encoding ends at byte {} and {n} more were wanted",
                self.bytes.len()
            ));
        }
        let out = &self.bytes[self.at..self.at + n];
        self.at += n;
        Ok(out)
    }

    pub(crate) fn rest(&self) -> &'a [u8] {
        &self.bytes[self.at..]
    }

    pub(crate) fn length(&mut self, max: usize) -> Result<usize, String> {
        let n = usize::try_from(get_varint(self)?).map_err(|_| "a length out of range")?;
        if n > max {
            return Err(format!("a length of {n}, past the limit {max}"));
        }
        Ok(n)
    }

    /// Decode a list bounded by its format and by the bytes left.
    pub(crate) fn vec<T: Wire>(&mut self, max: usize) -> Result<Vec<T>, String> {
        let n = self.length(max.min(self.left() / T::MIN_BYTES.max(1)))?;
        if n > self.left() / T::MIN_BYTES.max(1) {
            return Err(format!("{n} elements in {} bytes", self.left()));
        }
        // Grow as complete elements arrive so invalid elements near the
        // front cannot force the full allocation.
        (0..n).map(|_| T::get(self)).collect()
    }

    /// Refused unless every byte was read.
    pub fn finish(self) -> Result<(), String> {
        if self.left() != 0 {
            return Err(format!("{} trailing bytes", self.left()));
        }
        Ok(())
    }
}

/// A value with one compact encoding.
pub trait Wire: Sized {
    const MIN_BYTES: usize = 1;

    fn put(&self, out: &mut Out);
    fn get(r: &mut Reader<'_>) -> Result<Self, String>;
}

/// LEB128, at most ten bytes, the shortest form only.
fn put_varint(mut v: u64, out: &mut Out) {
    loop {
        let byte = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}

fn get_varint(r: &mut Reader<'_>) -> Result<u64, String> {
    let mut v = 0u64;
    for i in 0..10 {
        let byte = r.take(1)?[0];
        let bits = u64::from(byte & 0x7f);
        if i == 9 && bits > 1 {
            return Err("a varint past 64 bits".into());
        }
        v |= bits << (7 * i);
        if byte & 0x80 == 0 {
            if i > 0 && byte == 0 {
                return Err("an overlong varint".into());
            }
            return Ok(v);
        }
    }
    Err("a varint past ten bytes".into())
}

impl Wire for u64 {
    fn put(&self, out: &mut Out) {
        put_varint(*self, out);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, String> {
        get_varint(r)
    }
}

impl Wire for u32 {
    fn put(&self, out: &mut Out) {
        put_varint(u64::from(*self), out);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, String> {
        u32::try_from(get_varint(r)?).map_err(|_| "a u32 out of range".to_string())
    }
}

impl Wire for Commitment {
    const MIN_BYTES: usize = multilinear::whir_hash::WHIR_DIGEST_BYTES;

    fn put(&self, out: &mut Out) {
        out.extend_from_slice(self);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, String> {
        // The node width: 32 bytes, 40 under `blake2b-320` (what `put` writes).
        let mut d = [0u8; multilinear::whir_hash::WHIR_DIGEST_BYTES];
        d.copy_from_slice(r.take(multilinear::whir_hash::WHIR_DIGEST_BYTES)?);
        Ok(d)
    }
}

impl Wire for FE {
    const MIN_BYTES: usize = 8;

    fn put(&self, out: &mut Out) {
        use math::field::traits::IsPrimeField;
        out.extend_from_slice(&F::canonical(self.value()).to_le_bytes());
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, String> {
        let mut b = [0u8; 8];
        b.copy_from_slice(r.take(8)?);
        let v = u64::from_le_bytes(b);
        if v >= GOLDILOCKS {
            return Err("a field element at or above the modulus".into());
        }
        Ok(FE::from(v))
    }
}

impl Wire for FEE {
    const MIN_BYTES: usize = 8 * crate::tables::types::EXT_DEGREE;

    fn put(&self, out: &mut Out) {
        for c in self.value() {
            c.put(out);
        }
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, String> {
        let mut c = [FE::zero(); crate::tables::types::EXT_DEGREE];
        for x in c.iter_mut() {
            *x = FE::get(r)?;
        }
        Ok(FieldElement::<E>::new(c))
    }
}

impl<A: Wire, B: Wire> Wire for (A, B) {
    const MIN_BYTES: usize = A::MIN_BYTES + B::MIN_BYTES;

    fn put(&self, out: &mut Out) {
        self.0.put(out);
        self.1.put(out);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, String> {
        Ok((A::get(r)?, B::get(r)?))
    }
}

impl<T: Wire, const N: usize> Wire for [T; N] {
    const MIN_BYTES: usize = N.saturating_mul(T::MIN_BYTES);

    fn put(&self, out: &mut Out) {
        for x in self {
            x.put(out);
        }
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, String> {
        let items = (0..N).map(|_| T::get(r)).collect::<Result<Vec<_>, _>>()?;
        items
            .try_into()
            .map_err(|_| "an array of the wrong length".to_string())
    }
}

impl<T: Wire> Wire for Vec<T> {
    fn put(&self, out: &mut Out) {
        put_varint(self.len() as u64, out);
        for x in self {
            x.put(out);
        }
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, String> {
        r.vec(usize::MAX)
    }
}

impl<T: Wire> Wire for Option<T> {
    fn put(&self, out: &mut Out) {
        match self {
            None => out.push(0),
            Some(x) => {
                out.push(1);
                x.put(out);
            }
        }
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, String> {
        match r.take(1)?[0] {
            0 => Ok(None),
            1 => Ok(Some(T::get(r)?)),
            t => Err(format!("an option tag {t}")),
        }
    }
}

/// A struct's fields in order, each through [`Wire`].
macro_rules! wire_struct {
    ($ty:ty { $($field:ident),+ $(,)? }) => {
        impl Wire for $ty {
            fn put(&self, out: &mut Out) {
                $(self.$field.put(out);)+
            }
            fn get(r: &mut Reader<'_>) -> Result<Self, String> {
                Ok(Self { $($field: Wire::get(r)?),+ })
            }
        }
    };
}

wire_struct!(SumcheckRound<E> { evaluations });
wire_struct!(SumcheckProof<E> { rounds });
wire_struct!(CosetOpening<F> { values, proof });
wire_struct!(CosetOpening<E> { values, proof });
wire_struct!(RoundProof<F, E> { current, next });
wire_struct!(RoundProof<E, E> { current, next });
wire_struct!(GroupedRoundProof<F, E> { current, next });
wire_struct!(RoundNonces {
    folding,
    ood,
    query
});
wire_struct!(ChainRound<F, E> { sumcheck, next_root, ood_value, nonces, openings });
wire_struct!(ChainProof<F, E> { rounds, final_value });
wire_struct!(StackedProof < F, E > { polys });
wire_struct!(LayerProof<E> { sumcheck, p_lo, p_hi, q_lo, q_hi });
wire_struct!(GkrProof<E> { layers });
wire_struct!(TreeHalves<E> { p_lo, p_hi, q_lo, q_hi });
wire_struct!(LockstepProof<E> { layers });
wire_struct!(ReduceProof<E> { sumcheck, column_values });
wire_struct!(ConstraintCore<E> { sumcheck, factor_values, reduce });
wire_struct!(TableProof<E> { gkr, bus_output, constraint });
wire_struct!(MultiProof<F, E> { roots, tables, columns, preprocessed });
wire_struct!(WlfmProof {
    proof,
    argues,
    prepared,
    commit_ood,
    public_words
});

struct Bitmap<'a>(&'a [u8]);

impl<'a> Bitmap<'a> {
    fn read(r: &mut Reader<'a>, len: usize) -> Result<Self, String> {
        let bits = r.take(len.div_ceil(8))?;
        if !len.is_multiple_of(8) && bits.last().is_some_and(|b| b >> (len % 8) != 0) {
            return Err("a bitmap sets bits past its vector".into());
        }
        Ok(Self(bits))
    }

    fn get(&self, i: usize) -> bool {
        self.0[i / 8] & (1 << (i % 8)) != 0
    }

    fn write(flags: impl Iterator<Item = bool>, len: usize, out: &mut Out) {
        let mut bits = vec![0; len.div_ceil(8)];
        for (i, flag) in flags.enumerate() {
            if flag {
                bits[i / 8] |= 1 << (i % 8);
            }
        }
        out.extend_from_slice(&bits);
    }
}

fn write_sparse(values: &[FEE], out: &mut Out) {
    Bitmap::write(values.iter().map(|v| *v != FEE::zero()), values.len(), out);
    for v in values.iter().filter(|v| **v != FEE::zero()) {
        v.put(out);
    }
}

fn spend_sparse(r: &mut Reader<'_>, len: usize) -> Result<(), String> {
    r.sparse_budget = r
        .sparse_budget
        .checked_sub(len)
        .ok_or("the sparse vectors exceed the tight proof's expansion limit")?;
    Ok(())
}

fn read_sparse(r: &mut Reader<'_>, len: usize) -> Result<Vec<FEE>, String> {
    let mask = Bitmap::read(r, len)?;
    (0..len)
        .map(|i| {
            if !mask.get(i) {
                return Ok(FEE::zero());
            }
            let value = FEE::get(r)?;
            if value == FEE::zero() {
                return Err("a set presence bit encodes zero".into());
            }
            Ok(value)
        })
        .collect()
}

fn factor_mode(values: &[FEE]) -> u8 {
    let zeroes = values.iter().filter(|v| **v == FEE::zero()).count();
    if zeroes == values.len() {
        0
    } else if 8 * crate::tables::types::EXT_DEGREE * zeroes > values.len().div_ceil(8) {
        1
    } else {
        2
    }
}

fn put_factors(values: &[FEE], out: &mut Out) {
    let mode = factor_mode(values);
    out.push(mode);
    match mode {
        0 => {}
        1 => write_sparse(values, out),
        _ => values.iter().for_each(|v| v.put(out)),
    }
}

fn take_factors(r: &mut Reader<'_>, len: usize) -> Result<Vec<FEE>, String> {
    spend_sparse(r, len)?;
    let mode = r.take(1)?[0];
    let values = match mode {
        0 => vec![FEE::zero(); len],
        1 => read_sparse(r, len)?,
        2 => (0..len).map(|_| FEE::get(r)).collect::<Result<_, _>>()?,
        _ => return Err(format!("unknown factor-vector mode {mode}")),
    };
    if mode != factor_mode(&values) {
        return Err("noncanonical factor-vector mode".into());
    }
    Ok(values)
}

wire_struct!(LockstepLayer<E> { sumcheck, halves });
wire_struct!(BatchedArgue<E> { bus_outputs, gkr, constraint, factor_values, reduces });

#[cfg(all(
    test,
    feature = "parallel",
    any(not(feature = "blake2b-320"), feature = "tier-key")
))]
thread_local! {
    static FIRST_TIGHT_PATH: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

#[cfg(all(
    test,
    feature = "parallel",
    any(not(feature = "blake2b-320"), feature = "tier-key")
))]
pub(crate) fn take_first_tight_path_offset() -> Option<usize> {
    FIRST_TIGHT_PATH.with(std::cell::Cell::take)
}

#[cfg(all(
    test,
    feature = "parallel",
    any(not(feature = "blake2b-320"), feature = "tier-key")
))]
thread_local! {
    /// Where each round's query nonce starts in the tight proofs decoded on this thread, in order.
    static QUERY_NONCES: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(all(
    test,
    feature = "parallel",
    any(not(feature = "blake2b-320"), feature = "tier-key")
))]
thread_local! {
    /// On this thread, the tight decoder leaves out the last opening of the `k`-th round that has a
    /// query grind (counted over the rounds it decodes from here on). No file states an opening
    /// count, so a proof with too few of them is made here and not in a file's bytes.
    pub(crate) static DROP_AN_OPENING: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

/// [`DROP_AN_OPENING`]: `openings` of the round decoded last.
#[cfg(all(
    test,
    feature = "parallel",
    any(not(feature = "blake2b-320"), feature = "tier-key")
))]
fn drop_an_opening(openings: &mut RoundOpenings<F, E>) {
    let last = match DROP_AN_OPENING.get() {
        Some(0) => match openings {
            RoundOpenings::Base(p) => p.current.pop().is_some(),
            RoundOpenings::Extension(p) => p.current.pop().is_some(),
            RoundOpenings::BaseGrouped(p) => p.current.pop().is_some(),
            RoundOpenings::BaseJoint(p) => p.current.pop().is_some(),
        },
        _ => true,
    };
    assert!(last, "an opening to leave out");
    DROP_AN_OPENING.set(DROP_AN_OPENING.get().and_then(|k| k.checked_sub(1)));
}

/// The query nonces' offsets since the last call.
#[cfg(all(
    test,
    feature = "parallel",
    any(not(feature = "blake2b-320"), feature = "tier-key")
))]
pub(crate) fn take_query_nonce_offsets() -> Vec<usize> {
    QUERY_NONCES.with(|at| std::mem::take(&mut *at.borrow_mut()))
}

/// A Merkle path. Under [`WireFormat::Dedup`] each sibling is a varint: 0 and
/// its 32 bytes for a digest not sent before, `i ≥ 1` for the `i`-th distinct
/// sibling sent so far. A sibling is referenced whenever it was sent before —
/// so the decoder refuses a "new" one it already holds, and a proof keeps one
/// encoding.
impl Wire for crypto::merkle_tree::proof::Proof<Commitment> {
    fn put(&self, out: &mut Out) {
        if out.seen.is_none() {
            self.merkle_path.put(out);
            return;
        }
        if out.path_len.is_none() {
            put_varint(self.merkle_path.len() as u64, out);
        }
        if out.tight {
            let seen = out.seen.as_mut().expect("dedup");
            let indices: Vec<_> = self
                .merkle_path
                .iter()
                .map(|d| {
                    if let Some(&i) = seen.get(d) {
                        Some(i)
                    } else {
                        seen.insert(*d, seen.len() as u64);
                        None
                    }
                })
                .collect();
            part!(
                out,
                path_bitmaps,
                Bitmap::write(indices.iter().map(Option::is_some), indices.len(), out)
            );
            out.acc.merkle_slots += indices.len();
            out.acc.merkle_new += indices.iter().filter(|i| i.is_none()).count();
            for (d, index) in self.merkle_path.iter().zip(indices) {
                if let Some(i) = index {
                    part!(out, merkle, i.put(out));
                } else {
                    part!(out, merkle, d.put(out));
                }
            }
            return;
        }
        for d in &self.merkle_path {
            let seen = out.seen.as_mut().expect("dedup");
            match seen.get(d) {
                Some(&i) => put_varint(i + 1, out),
                None => {
                    let i = seen.len() as u64;
                    seen.insert(*d, i);
                    out.push(0);
                    out.extend_from_slice(d);
                }
            }
        }
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, String> {
        if r.table.is_none() {
            let merkle_path: Vec<Commitment> = Wire::get(r)?;
            if merkle_path.len() > MAX_PATH_SIBLINGS {
                return Err(format!(
                    "a path of {} siblings, past {MAX_PATH_SIBLINGS}",
                    merkle_path.len()
                ));
            }
            return Ok(Self { merkle_path });
        }
        let n = match r.path_len {
            Some(len) => len,
            None => r.length(usize::MAX)?,
        };
        if n > MAX_PATH_SIBLINGS && !r.tight {
            return Err(format!("a path of {n} siblings, past {MAX_PATH_SIBLINGS}"));
        }
        if n > r.left() {
            return Err(format!("{n} siblings in {} bytes", r.left()));
        }
        #[cfg(all(
            test,
            feature = "parallel",
            any(not(feature = "blake2b-320"), feature = "tier-key")
        ))]
        if r.tight && n != 0 {
            FIRST_TIGHT_PATH.with(|first| first.set(first.get().or(Some(r.at))));
        }
        let tight = r.tight.then(|| Bitmap::read(r, n)).transpose()?;
        let mut merkle_path = Vec::with_capacity(n);
        for i in 0..n {
            let prior = match &tight {
                Some(bits) => bits.get(i).then(|| get_varint(r)).transpose()?,
                None => get_varint(r)?.checked_sub(1),
            };
            let d = if let Some(index) = prior {
                let (table, _) = r.table.as_ref().expect("dedup");
                *usize::try_from(index)
                    .ok()
                    .and_then(|i| table.get(i))
                    .ok_or_else(|| {
                        format!(
                            "a reference to sibling {} of {}",
                            index.saturating_add(1),
                            table.len()
                        )
                    })?
            } else {
                let d = Commitment::get(r)?;
                let (table, held) = r.table.as_mut().expect("dedup");
                if !held.insert(d) {
                    return Err("a sibling sent twice".into());
                }
                table.push(d);
                d
            };
            merkle_path.push(d);
        }
        Ok(Self { merkle_path })
    }
}

impl Wire for RoundOpenings<F, E> {
    fn put(&self, out: &mut Out) {
        match self {
            RoundOpenings::Base(p) => {
                out.push(0);
                p.put(out);
            }
            RoundOpenings::Extension(p) => {
                out.push(1);
                p.put(out);
            }
            RoundOpenings::BaseGrouped(p) => {
                out.push(2);
                p.put(out);
            }
            RoundOpenings::BaseJoint(p) => {
                out.push(3);
                p.put(out);
            }
        }
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, String> {
        Ok(match r.take(1)?[0] {
            0 => RoundOpenings::Base(Wire::get(r)?),
            1 => RoundOpenings::Extension(Wire::get(r)?),
            2 => RoundOpenings::BaseGrouped(Wire::get(r)?),
            3 => RoundOpenings::BaseJoint(Wire::get(r)?),
            t => return Err(format!("a round-openings tag {t}")),
        })
    }
}

/// `proof`'s compact bytes.
pub fn encode(proof: &WlfmProof) -> Vec<u8> {
    let mut out = Out::new(false);
    proof.put(&mut out);
    out.bytes
}

/// The proof `bytes` encode, refused unless they are exactly one proof's
/// encoding.
pub fn decode(bytes: &[u8]) -> Result<WlfmProof, String> {
    check_wire_len(bytes)?;
    let mut r = Reader::new(bytes);
    let proof = WlfmProof::get(&mut r)?;
    r.finish()?;
    Ok(proof)
}

/// `proof`'s compact bytes with every repeated Merkle sibling referenced
/// ([`WireFormat::Dedup`]).
pub fn encode_dedup(proof: &WlfmProof) -> Vec<u8> {
    let mut out = Out::new(true);
    proof.put(&mut out);
    out.bytes
}

/// [`decode`] for [`encode_dedup`]'s bytes.
pub fn decode_dedup(bytes: &[u8]) -> Result<WlfmProof, String> {
    check_wire_len(bytes)?;
    let mut r = Reader::dedup(bytes);
    let proof = WlfmProof::get(&mut r)?;
    r.finish()?;
    Ok(proof)
}

/// `proof` in `wire`'s encoding (`None` for [`WireFormat::Rkyv`], which the
/// file writes itself).
pub fn encode_as(proof: &WlfmProof, wire: WireFormat) -> Option<Vec<u8>> {
    match wire {
        WireFormat::Rkyv => None,
        WireFormat::Compact => Some(encode(proof)),
        WireFormat::Dedup => Some(encode_dedup(proof)),
    }
}

/// Only sizes derived by the block and WHIR verifiers. Neither the writer nor
/// the reader takes a shape from the proof.
#[derive(Clone)]
pub(crate) struct TightShape {
    roots: usize,
    answers: usize,
    groups: Vec<Vec<(usize, usize)>>,
    argues: Vec<TightArgue>,
    config: multilinear::whir_chain::ChainConfig,
    prefix: Option<multilinear::whir_chain::JointPrefix>,
}

impl TightShape {
    pub(crate) fn of(artifacts: &super::wlfm::WlfmArtifacts) -> Result<Self, String> {
        use multilinear::stacked_eval::{index_chains, round0_trees};
        use multilinear::whir_chain::{ArgueFormat, RoundForm};
        let config = artifacts.config;
        let ArgueFormat::Batched {
            bin_log_cells,
            pack,
            ladder,
        } = config.format.argue
        else {
            return Err("tight proof encoding needs batched argues".into());
        };
        let closing_host = artifacts.prep == super::wlfm::WlfmPrep::ClosingHost;
        if !(artifacts.prep.is_evaluated() && artifacts.stacks.is_empty()
            || closing_host && artifacts.stacks.len() <= 1)
            || !matches!(config.format.rounds, RoundForm::Whir(_))
        {
            return Err("tight proof encoding needs the evaluated BLAKE3 round form".into());
        }
        let airs = artifacts.airs();
        let refs = airs.air_refs();
        let shapes = artifacts.shapes(&airs);
        // The groups' layouts over what each group stacks (the full shapes but on a closing
        // level, whose prefix is on the closing stack only).
        let stacked = artifacts.stacked_shapes(&airs)?;
        let layouts = stark::multilinear_table::global_layouts(
            &stacked,
            &artifacts.sizes,
            config.format.stack,
        )
        .map_err(|e| format!("tight stack layout: {e:?}"))?;
        // The closing stack's layout from the shape alone (a prebuild has no stack yet; the
        // depth-3 guard sizes one), and the committed stack's when there is one.
        let prefix = if closing_host {
            use multilinear::whir::Domain;
            let [main] = layouts.as_slice() else {
                return Err("joint terminal needs a single carried group".into());
            };
            let (_, fixed) = super::wlfm::closing_stack_layout(
                &artifacts.counts,
                &artifacts.table_num_vars,
                &config,
            )?;
            if fixed.num_polys() != 1
                || artifacts.stacks.first().is_some_and(|stack| {
                    stack.layout.n_stack() != fixed.n_stack()
                        || stack.layout.placements() != fixed.placements()
                        || stack.roots.len() != 1
                })
            {
                return Err("joint terminal needs one native fixed polynomial".into());
            }
            let shape = multilinear::whir_chain::JointPrefix {
                main_width: main.num_polys(),
                fixed_vars: fixed.n_stack(),
            };
            let domain = |vars| {
                Domain::<F>::new(vars + config.log_blowup)
                    .map_err(|e| format!("joint terminal domain: {e:?}"))
            };
            shape
                .lift(
                    main.n_stack(),
                    &domain(main.n_stack())?,
                    &domain(fixed.n_stack())?,
                    &config,
                )
                .map_err(|e| format!("joint terminal layout: {e:?}"))?;
            Some(shape)
        } else {
            None
        };
        let mut roots = 0;
        let mut answers = 0;
        let mut groups = Vec::with_capacity(layouts.len());
        for layout in layouts {
            let polys = layout.num_polys();
            roots += round0_trees(polys, &config).len();
            answers += polys;
            let mut group: Vec<_> = index_chains(polys, config.format.group)
                .into_iter()
                .map(|run| (layout.n_stack(), run.len()))
                .collect();
            if prefix.is_some() {
                group[0].1 += 1;
            }
            groups.push(group);
        }
        if config.format.paths == PathForm::Frontier {
            check_one_frontier_chain(groups.iter().map(Vec::len).sum())?;
        }
        let argues = artifacts
            .groups()
            .into_iter()
            .map(|group| {
                use stark::multilinear_table::batched::{ArgueShape, argue_plan_packed};
                let mut shapes_of_argue = Vec::new();
                let mut factors = Vec::new();
                let mut reduce_bytes = 0;
                for t in group {
                    let (columns, vars) = shapes[t];
                    let layout = crate::multilinear_prove::layout_of(refs[t], columns, vars)
                        .map_err(|e| format!("tight table layout: {e:?}"))?;
                    let statement = layout.statement();
                    let shape = ArgueShape::of(&statement);
                    factors.push((
                        layout
                            .kinds()
                            .iter()
                            .filter_map(|kind| kind.source())
                            .count(),
                        shape.shifted,
                    ));
                    if shape.shifted {
                        reduce_bytes +=
                            reduce_proof_bytes(statement.num_vars, statement.slot_of.len());
                    }
                    shapes_of_argue.push(shape);
                }
                let plan = argue_plan_packed(&shapes_of_argue, bin_log_cells, pack);
                let bins = plan
                    .bins
                    .iter()
                    .map(|bin| {
                        let heights = bin
                            .iter()
                            .flat_map(|&t| {
                                std::iter::repeat_n(plan.tree_vars(t), plan.chunks[t].count)
                            })
                            .collect::<Vec<_>>();
                        multilinear::gkr_lockstep::ladder_steps(&heights, ladder)
                    })
                    .collect();
                let bin_trees = plan
                    .bins
                    .iter()
                    .map(|bin| {
                        bin.iter()
                            .flat_map(|&t| {
                                let first = plan.first_tree(t);
                                (0..plan.chunks[t].count).map(move |j| first + j)
                            })
                            .collect()
                    })
                    .collect();
                Ok(TightArgue {
                    trees: plan.trees(),
                    bin_trees,
                    bins,
                    rounds: plan.num_vars,
                    degree: plan.degree,
                    factors,
                    reduce_bytes,
                })
            })
            .collect::<Result<_, String>>()?;
        Ok(Self {
            roots,
            answers,
            groups,
            argues,
            config,
            prefix,
        })
    }

    fn rounds(&self, vars: usize, width: usize) -> Result<Vec<TightRound>, String> {
        let mut rounds = tight_rounds(&self.config, vars, width)?;
        if let Some(prefix) = self.prefix {
            let first = rounds
                .first_mut()
                .ok_or("joint terminal needs round zero")?;
            let depth = first.depth - (vars - prefix.fixed_vars);
            let cap_height = (first.depth - first.siblings).min(depth);
            let cap = if cap_height == 0 {
                0
            } else {
                crypto::merkle_tree::cap::cap_len(depth, cap_height)
                    .ok_or("the joint cap does not fit the native tree")?
            };
            first.prefix = Some(TightPath {
                depth,
                siblings: depth - cap_height,
                cap,
            });
        }
        Ok(rounds)
    }
}

/// Refused by name: a last level of several chains in a file that closes with Merkle frontiers. The
/// nodes carry no count, so the body holds one chain's. A wrap's last level is always one; only the
/// two-level profile, on a large block, gives more. Said by the prover when it prepares its last
/// level, by the writer and by the verifier.
pub(crate) fn check_one_frontier_chain(chains: usize) -> Result<(), String> {
    if chains != 1 {
        return Err(format!(
            "the last level opens {chains} chains, and a file that closes with Merkle frontiers \
             carries one: compression 1 (two levels, the default when neither --compression nor \
             LAMBDA_VM_COMPRESSION is set) does not take this block; set either to 3 or 4: refused"
        ));
    }
    Ok(())
}

impl TightShape {
    /// This shape under the frontier form, its chains not checked: what the writer and the reader
    /// must refuse by themselves.
    #[cfg(test)]
    pub(crate) fn under_frontiers(mut self) -> Self {
        self.config.format.paths = PathForm::Frontier;
        self
    }

    /// Whether the body carries each tree's canonical frontier ([`PathForm::Frontier`]), after
    /// everything else and up to its end, in place of a path at each opening.
    ///
    /// No count is sent, so one chain alone can own the nodes ([`check_one_frontier_chain`]): they
    /// end where the body ends, and the verifier takes exactly what its positions need.
    fn frontier(&self) -> bool {
        self.config.format.paths == PathForm::Frontier
    }

    /// The opening chains of every group.
    fn chains(&self) -> usize {
        self.groups.iter().map(Vec::len).sum()
    }
}

#[derive(Clone)]
struct TightArgue {
    trees: usize,
    /// Per bin, each ladder position's tree in bus-output order.
    bin_trees: Vec<Vec<usize>>,
    /// The claim reductions' bytes (every shifted table's [`reduce_proof_bytes`]): fixed by the
    /// table layouts for an honest proof.
    reduce_bytes: usize,
    bins: Vec<Vec<multilinear::gkr_lockstep::LadderStep>>,
    rounds: usize,
    degree: usize,
    factors: Vec<(usize, bool)>,
}

fn put_sumcheck(
    proof: &SumcheckProof<E>,
    rounds: usize,
    degree: usize,
    out: &mut Out,
) -> Result<(), String> {
    expect_size("sumcheck rounds", proof.rounds.len(), rounds)?;
    for round in &proof.rounds {
        put_exact(&round.evaluations, degree, out)?;
    }
    Ok(())
}

fn take_sumcheck(
    rounds: usize,
    degree: usize,
    r: &mut Reader<'_>,
) -> Result<SumcheckProof<E>, String> {
    Ok(SumcheckProof {
        rounds: (0..rounds)
            .map(|_| {
                Ok(SumcheckRound {
                    evaluations: take_exact(r, degree)?,
                })
            })
            .collect::<Result<_, String>>()?,
    })
}

impl TightArgue {
    fn put(&self, argue: &BatchedArgue<E>, out: &mut Out) -> Result<(), String> {
        expect_size("bus outputs", argue.bus_outputs.len(), self.trees)?;
        let values: Vec<_> = argue
            .bus_outputs
            .iter()
            .flat_map(|&(p, q)| [p, q])
            .collect();
        part!(out, bus_sparse, write_sparse(&values, out));
        expect_size("GKR bins", argue.gkr.len(), self.bins.len())?;
        for (proof, bin) in argue.gkr.iter().zip(&self.bins) {
            expect_size("GKR layers", proof.layers.len(), bin.len())?;
            for (layer, step) in proof.layers.iter().zip(bin) {
                part!(
                    out,
                    sumchecks,
                    put_sumcheck(&layer.sumcheck, step.parent, step.degree, out)
                )?;
                expect_size("GKR halves", layer.halves.len(), step.halves())?;
                let values: Vec<_> = layer
                    .halves
                    .iter()
                    .flat_map(|h| [h.p_lo, h.p_hi, h.q_lo, h.q_hi])
                    .collect();
                part!(out, gkr_sparse, write_sparse(&values, out));
            }
        }
        part!(
            out,
            sumchecks,
            put_sumcheck(&argue.constraint, self.rounds, self.degree, out)
        )?;
        expect_size(
            "factor vectors",
            argue.factor_values.len(),
            self.factors.len(),
        )?;
        expect_size("reductions", argue.reduces.len(), self.factors.len())?;
        for (values, &(width, _)) in argue.factor_values.iter().zip(&self.factors) {
            expect_size("factor vector", values.len(), width)?;
            part!(out, factors, put_factors(values, out));
        }
        for (reduce, &(_, shifted)) in argue.reduces.iter().zip(&self.factors) {
            match (shifted, reduce) {
                (true, Some(reduce)) => part!(out, reduces, reduce.put(out)),
                (false, None) => {}
                _ => return Err("claim reduction disagrees with the table shape".into()),
            }
        }
        Ok(())
    }

    fn take(&self, r: &mut Reader<'_>) -> Result<BatchedArgue<E>, String> {
        spend_sparse(r, self.trees * 2)?;
        let bus_outputs = read_sparse(r, self.trees * 2)?
            .chunks_exact(2)
            .map(|p| (p[0], p[1]))
            .collect();
        let gkr = self
            .bins
            .iter()
            .map(|bin| {
                let layers = bin
                    .iter()
                    .map(|step| {
                        let sumcheck = take_sumcheck(step.parent, step.degree, r)?;
                        let n = step.halves() * 4;
                        spend_sparse(r, n)?;
                        let halves = read_sparse(r, n)?
                            .chunks_exact(4)
                            .map(|h| TreeHalves {
                                p_lo: h[0],
                                p_hi: h[1],
                                q_lo: h[2],
                                q_hi: h[3],
                            })
                            .collect();
                        Ok(LockstepLayer { sumcheck, halves })
                    })
                    .collect::<Result<_, String>>()?;
                Ok(LockstepProof { layers })
            })
            .collect::<Result<_, String>>()?;
        let constraint = take_sumcheck(self.rounds, self.degree, r)?;
        let factor_values = self
            .factors
            .iter()
            .map(|&(width, _)| take_factors(r, width))
            .collect::<Result<_, _>>()?;
        let reduces = self
            .factors
            .iter()
            .map(|&(_, shifted)| shifted.then(|| Wire::get(r)).transpose())
            .collect::<Result<_, _>>()?;
        Ok(BatchedArgue {
            bus_outputs,
            gkr,
            constraint,
            factor_values,
            reduces,
        })
    }
}

#[derive(Clone, Copy)]
struct TightPath {
    depth: usize,
    siblings: usize,
    cap: usize,
}

impl TightPath {
    fn len(self, query: usize) -> usize {
        self.siblings + if query == 0 { self.cap } else { 0 }
    }

    fn bound(self, p: &mut TightParts, queries: usize, trees: usize) {
        if queries == 0 {
            return;
        }
        let bitmaps: usize = (0..queries).map(|i| self.len(i).div_ceil(8)).sum();
        let slots = queries * self.siblings + self.cap;
        let new = self.cap
            + (0..self.siblings)
                .map(|h| {
                    let level = self.depth - h;
                    queries.min(1usize.checked_shl(level as u32).unwrap_or(usize::MAX))
                })
                .sum::<usize>();
        p.trees += trees;
        p.path_bitmaps += trees * bitmaps;
        p.merkle_slots += trees * slots;
        p.merkle_new += trees * new.min(slots);
    }
}

struct TightRound {
    depth: usize,
    messages: usize,
    queries: usize,
    block: usize,
    siblings: usize,
    cap: usize,
    successor: bool,
    final_poly: usize,
    folding_nonce: bool,
    ood_nonce: bool,
    query_nonce: bool,
    prefix: Option<TightPath>,
    /// No opening carries a path ([`TightShape::frontier`]).
    frontier: bool,
}

fn tight_rounds(
    config: &multilinear::whir_chain::ChainConfig,
    num_vars: usize,
    width: usize,
) -> Result<Vec<TightRound>, String> {
    use crypto::merkle_tree::cap::cap_len;
    use multilinear::whir_chain::index_vars;
    let schedule = config.schedule(num_vars);
    let messages = config.index_schedule(num_vars, index_vars(width));
    let queries = config.round_queries(num_vars);
    let domains = config.round_domain_logs(num_vars);
    let caps = config.tree_caps(num_vars);
    let final_round = config.final_round(num_vars);
    schedule
        .iter()
        .enumerate()
        .map(|(r, &fold)| {
            let tail = final_round.is_some_and(|(at, _)| r > at);
            let successor = r + 1 < schedule.len() && final_round.is_none_or(|(at, _)| r < at);
            let depth = domains[r] - fold;
            let cap = if caps[r] == 0 {
                0
            } else {
                cap_len(depth, caps[r]).ok_or("a tight proof cap does not fit its tree")?
            };
            Ok(TightRound {
                depth,
                messages: messages[r],
                queries: if tail { 0 } else { queries[r] },
                block: 1 << fold,
                siblings: depth - caps[r],
                cap,
                successor,
                final_poly: final_round
                    .filter(|&(at, _)| r == at)
                    .map_or(0, |(_, rem)| 1 << rem),
                folding_nonce: config.grind.folding != 0,
                ood_nonce: successor && config.grind.ood != 0,
                query_nonce: !tail && config.grind.query != 0,
                prefix: None,
                frontier: config.format.paths == PathForm::Frontier,
            })
        })
        .collect()
}

fn expect_size(name: &str, got: usize, expected: usize) -> Result<(), String> {
    if got != expected {
        return Err(format!(
            "{name} has length {got}, expected {expected} from the tight proof layout"
        ));
    }
    Ok(())
}

fn put_exact<T: Wire>(items: &[T], n: usize, out: &mut Out) -> Result<(), String> {
    expect_size("proof vector", items.len(), n)?;
    for item in items {
        item.put(out);
    }
    Ok(())
}

fn take_exact<T: Wire>(r: &mut Reader<'_>, n: usize) -> Result<Vec<T>, String> {
    if n > r.left() {
        return Err(format!("{n} tight proof elements in {} bytes", r.left()));
    }
    (0..n).map(|_| T::get(r)).collect()
}

/// The path owner is the first opening of each tree in each WHIR round.
/// Path dimensions are independent of the sampled query indices. `None`: no path here, the
/// chain's frontiers close the body ([`encode_tight_parts`] checks that no other path is there).
fn put_open<T: math::field::traits::IsField>(
    opening: &CosetOpening<T>,
    values: usize,
    siblings: Option<usize>,
    out: &mut Out,
) -> Result<(), String>
where
    FieldElement<T>: Wire,
{
    part!(out, open_values, put_exact(&opening.values, values, out))?;
    let Some(siblings) = siblings else {
        return Ok(());
    };
    expect_size("Merkle path", opening.proof.merkle_path.len(), siblings)?;
    if siblings > 0 {
        out.path_len = Some(siblings);
        opening.proof.put(out);
        out.path_len = None;
    }
    Ok(())
}

fn take_open<T: math::field::traits::IsField>(
    r: &mut Reader<'_>,
    values: usize,
    siblings: Option<usize>,
) -> Result<CosetOpening<T>, String>
where
    FieldElement<T>: Wire,
{
    let values = take_exact(r, values)?;
    let siblings = siblings.unwrap_or(0);
    let proof = if siblings == 0 {
        crypto::merkle_tree::proof::Proof {
            merkle_path: Vec::new(),
        }
    } else {
        r.path_len = Some(siblings);
        let proof = Wire::get(r)?;
        r.path_len = None;
        proof
    };
    Ok(CosetOpening { values, proof })
}

impl TightRound {
    fn main_path(&self) -> TightPath {
        TightPath {
            depth: self.depth,
            siblings: self.siblings,
            cap: self.cap,
        }
    }

    /// The siblings the opening of `query` carries; `None` under the frontier.
    fn path(&self, query: usize) -> Option<usize> {
        self.path_of(self.main_path(), query)
    }

    fn path_of(&self, path: TightPath, query: usize) -> Option<usize> {
        (!self.frontier).then(|| path.len(query))
    }

    fn put_blocks<T: math::field::traits::IsField>(
        &self,
        blocks: &[CosetOpening<T>],
        width: usize,
        out: &mut Out,
    ) -> Result<(), String>
    where
        FieldElement<T>: Wire,
    {
        expect_size("query openings", blocks.len(), self.queries)?;
        for (query, block) in blocks.iter().enumerate() {
            put_open(block, self.block * width, self.path(query), out)?;
        }
        Ok(())
    }

    fn take_blocks<T: math::field::traits::IsField>(
        &self,
        r: &mut Reader<'_>,
        width: usize,
    ) -> Result<Vec<CosetOpening<T>>, String>
    where
        FieldElement<T>: Wire,
    {
        (0..self.queries)
            .map(|q| take_open(r, self.block * width, self.path(q)))
            .collect()
    }

    fn put(
        &self,
        round: &ChainRound<F, E>,
        first: bool,
        width: usize,
        joint: bool,
        out: &mut Out,
    ) -> Result<(), String> {
        expect_size("WHIR sumcheck", round.sumcheck.len(), self.messages)?;
        for message in &round.sumcheck {
            part!(out, whir_msgs, put_exact(&message.evaluations, 2, out))?;
        }
        match (self.successor, &round.next_root, &round.ood_value) {
            (true, Some(root), Some(value)) => {
                part!(out, successor, root.put(out));
                part!(out, successor, value.put(out));
            }
            (false, None, None) => {}
            _ => return Err("WHIR successor disagrees with the schedule".into()),
        }
        for (nonce, sent) in [
            (round.nonces.folding, self.folding_nonce),
            (round.nonces.ood, self.ood_nonce),
            (round.nonces.query, self.query_nonce),
        ] {
            if sent {
                part!(out, nonces, nonce.put(out));
                out.acc.nonce_count += 1;
            } else if nonce != 0 {
                return Err("an unspent WHIR nonce is nonzero".into());
            }
        }
        if let Some(prefix) = self.prefix {
            let RoundOpenings::BaseGrouped(openings) = &round.openings else {
                return Err("a joint terminal needs one opening from each root".into());
            };
            expect_size("joint queries", openings.current.len(), self.queries)?;
            expect_size("successor openings", openings.next.len(), 0)?;
            for (query, leaves) in openings.current.iter().enumerate() {
                let [main, fixed] = leaves.as_slice() else {
                    return Err("a joint terminal needs one opening from each root".into());
                };
                put_open(main, self.block * (width - 1), self.path(query), out)?;
                put_open(fixed, self.block, self.path_of(prefix, query), out)?;
            }
            return Ok(());
        }
        match (&round.openings, first, width, joint) {
            (RoundOpenings::Base(p), true, 1, _) => {
                self.put_blocks(&p.current, 1, out)?;
                expect_size("successor openings", p.next.len(), 0)?;
            }
            (RoundOpenings::BaseJoint(p), true, 2.., true) => {
                self.put_blocks(&p.current, width, out)?;
                expect_size("successor openings", p.next.len(), 0)?;
            }
            (RoundOpenings::BaseGrouped(p), true, 2.., false) => {
                expect_size("grouped openings", p.current.len(), self.queries)?;
                for (query, blocks) in p.current.iter().enumerate() {
                    expect_size("trees in grouped opening", blocks.len(), width)?;
                    for block in blocks {
                        put_open(block, self.block, self.path(query), out)?;
                    }
                }
                expect_size("successor openings", p.next.len(), 0)?;
            }
            (RoundOpenings::Extension(p), false, _, _) => {
                self.put_blocks(&p.current, 1, out)?;
                if self.final_poly != 0 {
                    expect_size("final polynomial", p.next.len(), 1)?;
                    put_open(&p.next[0], self.final_poly, Some(0), out)?;
                } else {
                    expect_size("successor openings", p.next.len(), 0)?;
                }
            }
            _ => return Err("WHIR opening variant disagrees with the schedule".into()),
        }
        Ok(())
    }

    fn take(
        &self,
        r: &mut Reader<'_>,
        first: bool,
        width: usize,
        joint: bool,
    ) -> Result<ChainRound<F, E>, String> {
        let sumcheck = (0..self.messages)
            .map(|_| {
                Ok(SumcheckRound {
                    evaluations: take_exact(r, 2)?,
                })
            })
            .collect::<Result<_, String>>()?;
        let next_root = self.successor.then(|| Commitment::get(r)).transpose()?;
        let ood_value = self.successor.then(|| FEE::get(r)).transpose()?;
        let mut nonce =
            |sent: bool| -> Result<u64, String> { if sent { u64::get(r) } else { Ok(0) } };
        let (folding, ood) = (nonce(self.folding_nonce)?, nonce(self.ood_nonce)?);
        #[cfg(all(
            test,
            feature = "parallel",
            any(not(feature = "blake2b-320"), feature = "tier-key")
        ))]
        if self.query_nonce {
            QUERY_NONCES.with(|at| at.borrow_mut().push(r.at));
        }
        let query = if self.query_nonce { u64::get(r)? } else { 0 };
        let nonces = RoundNonces {
            folding,
            ood,
            query,
        };
        #[cfg_attr(
            not(all(
                test,
                feature = "parallel",
                any(not(feature = "blake2b-320"), feature = "tier-key")
            )),
            allow(unused_mut)
        )]
        let mut openings = match (first, width, joint) {
            (true, _, _) if self.prefix.is_some() => {
                let prefix = self.prefix.ok_or("missing fixed path geometry")?;
                RoundOpenings::BaseGrouped(GroupedRoundProof {
                    current: (0..self.queries)
                        .map(|q| {
                            Ok(vec![
                                take_open(r, self.block * (width - 1), self.path(q))?,
                                take_open(r, self.block, self.path_of(prefix, q))?,
                            ])
                        })
                        .collect::<Result<_, String>>()?,
                    next: Vec::new(),
                })
            }
            (true, 1, _) => RoundOpenings::Base(RoundProof {
                current: self.take_blocks(r, 1)?,
                next: Vec::new(),
            }),
            (true, _, true) => RoundOpenings::BaseJoint(RoundProof {
                current: self.take_blocks(r, width)?,
                next: Vec::new(),
            }),
            (true, _, false) => RoundOpenings::BaseGrouped(GroupedRoundProof {
                current: (0..self.queries)
                    .map(|q| {
                        (0..width)
                            .map(|_| take_open(r, self.block, self.path(q)))
                            .collect()
                    })
                    .collect::<Result<_, String>>()?,
                next: Vec::new(),
            }),
            (false, _, _) => RoundOpenings::Extension(RoundProof {
                current: self.take_blocks(r, 1)?,
                next: (self.final_poly != 0)
                    .then(|| take_open(r, self.final_poly, Some(0)))
                    .transpose()?
                    .into_iter()
                    .collect(),
            }),
        };
        #[cfg(all(
            test,
            feature = "parallel",
            any(not(feature = "blake2b-320"), feature = "tier-key")
        ))]
        if self.query_nonce {
            drop_an_opening(&mut openings);
        }
        Ok(ChainRound {
            sumcheck,
            next_root,
            ood_value,
            nonces,
            openings,
        })
    }
}

pub(crate) fn encode_tight(
    proof: &WlfmProof,
    shape: &TightShape,
    words: &[super::word::LfmWord],
    state: std::ops::Range<usize>,
) -> Result<Vec<u8>, String> {
    encode_tight_parts(proof, shape, words, state).map(|(b, _)| b)
}

/// Depth-3 guard probe: [`encode_tight`] with its bytes by part (the exact walker; the parts sum
/// to the body's length).
pub(crate) fn encode_tight_parts(
    proof: &WlfmProof,
    shape: &TightShape,
    words: &[super::word::LfmWord],
    state: std::ops::Range<usize>,
) -> Result<(Vec<u8>, TightParts), String> {
    use math::field::traits::IsPrimeField;
    use multilinear::whir_chain::Round0Trees;
    if !proof.proof.tables.is_empty()
        || proof.proof.preprocessed.is_some()
        || !proof.prepared.is_empty()
    {
        return Err("tight proof carries data outside the evaluated batched format".into());
    }
    expect_size("tight public words", proof.public_words.len(), words.len())?;
    // By name and before anything else: the shape says how many chains the body would hold.
    if shape.frontier() {
        check_one_frontier_chain(shape.chains())?;
    }
    let mut out = Out::new(true);
    out.tight = true;
    for (i, (&(at, word), &derived)) in proof.public_words.iter().zip(words).enumerate() {
        if at as usize != i || (!state.contains(&i) && word != derived) {
            return Err("tight proof does not publish the derived words in order".into());
        }
        if state.contains(&i) {
            for lane in word {
                let compact = u32::try_from(F::canonical(lane.value()))
                    .map_err(|_| "a BLAKE3 state lane is wider than u32")?;
                part!(out, state, out.extend_from_slice(&compact.to_le_bytes()));
            }
        }
    }
    part!(
        out,
        roots,
        put_exact(&proof.proof.roots, shape.roots, &mut out)
    )?;
    expect_size(
        "opening groups",
        proof.proof.columns.len(),
        shape.groups.len(),
    )?;
    for (stack, group) in proof.proof.columns.iter().zip(&shape.groups) {
        expect_size("WHIR chains", stack.polys.len(), group.len())?;
        for (chain, &(vars, width)) in stack.polys.iter().zip(group) {
            let rounds = shape.rounds(vars, width)?;
            expect_size("WHIR rounds", chain.rounds.len(), rounds.len())?;
            let joint = shape.config.format.round0 == Round0Trees::One;
            for (r, (shape, round)) in rounds.iter().zip(&chain.rounds).enumerate() {
                shape.put(round, r == 0, width, joint, &mut out)?;
            }
            out.acc.chains += 1;
            part!(out, final_value, chain.final_value.put(&mut out));
        }
    }
    expect_size("batched argues", proof.argues.len(), shape.argues.len())?;
    for (argue, shape) in proof.argues.iter().zip(&shape.argues) {
        shape.put(argue, &mut out)?;
    }
    part!(
        out,
        answers,
        put_exact(&proof.commit_ood, shape.answers, &mut out)
    )?;
    if shape.frontier() {
        let nodes = (proof.proof.columns.iter().flat_map(|group| &group.polys))
            .next()
            .ok_or("a Merkle frontier without a chain")?
            .frontier()
            .map_err(|e| e.to_string())?;
        part!(out, merkle, put_exact(nodes, nodes.len(), &mut out))?;
        out.acc.merkle_slots += nodes.len();
        out.acc.merkle_new += nodes.len();
    }
    let acc = out.acc;
    Ok((out.into_bytes(), acc))
}

/// Depth-3 guard probe (D-ROUTE2-DEPTH3-GUARD piece 1): the most bytes a tight body of `shape`
/// can take, part by part, from the shape alone. Merkle siblings: per tree at most
/// `C + sum_h min(Q, 2^(depth-h))` new digests ([`NODE_BYTES`]), every other slot a reference of at most
/// `varint_len(new_total - 1)` B. Nonces 10 B; sparse values and factor vectors all nonzero / dense.
/// `state_words` is the tight state range's length; the claim reductions are charged at the
/// layouts' sizes ([`reduce_proof_bytes`]), which an honest proof meets exactly.
///
/// Merkle bytes are charged as paths to the caps whatever the shape's [`PathForm`]. It bounds a
/// frontier too (at most one node a query and level, and fewer above a cap than the cap holds), and
/// the recut rule of the last level ([`super::designb_tier::last_recut`]) is stated over this
/// price: charging frontiers less would move the rule, and with it the release's tier files.
pub(crate) fn tight_bytes_max(
    shape: &TightShape,
    state_words: usize,
    known_zero: Option<&KnownZeros>,
) -> Result<TightParts, String> {
    use multilinear::whir_chain::Round0Trees;
    let mut p = TightParts {
        state: state_words * 16,
        roots: NODE_BYTES * shape.roots,
        reduces: shape.argues.iter().map(|a| a.reduce_bytes).sum(),
        answers: EXT_BYTES * shape.answers,
        ..TightParts::default()
    };
    let joint = shape.config.format.round0 == Round0Trees::One;
    for group in &shape.groups {
        for &(vars, width) in group {
            p.chains += 1;
            for (r, round) in shape.rounds(vars, width)?.iter().enumerate() {
                p.whir_msgs += 2 * EXT_BYTES * round.messages;
                if round.successor {
                    p.successor += NODE_BYTES + EXT_BYTES;
                }
                let nonces = [round.folding_nonce, round.ood_nonce, round.query_nonce]
                    .iter()
                    .filter(|&&b| b)
                    .count();
                p.nonces += 10 * nonces;
                p.nonce_count += nonces;
                let q = round.queries;
                let (trees, values_per_open) = if r == 0 {
                    if width == 1 || joint {
                        (1, round.block * width * 8)
                    } else {
                        (width, round.block * 8)
                    }
                } else {
                    (1, round.block * EXT_BYTES)
                };
                p.open_values += trees * q * values_per_open;
                if round.final_poly != 0 {
                    p.open_values += EXT_BYTES * round.final_poly;
                }
                round.main_path().bound(&mut p, q, trees);
                if let Some(prefix) = round.prefix {
                    prefix.bound(&mut p, q, 1);
                }
            }
            p.final_value += EXT_BYTES;
        }
    }
    let idx = varint_len(p.merkle_new.saturating_sub(1) as u64);
    p.merkle = NODE_BYTES * p.merkle_new + idx * (p.merkle_slots - p.merkle_new);
    for (a, argue) in shape.argues.iter().enumerate() {
        let zero_tree = |tree: usize| {
            known_zero
                .and_then(|z| z.trees.get(a))
                .and_then(|z| z.get(tree))
                .copied()
                .unwrap_or(false)
        };
        let n = 2 * argue.trees;
        let pinned = (0..argue.trees).filter(|&t| zero_tree(t)).count();
        p.bus_sparse += n.div_ceil(8) + EXT_BYTES * (n - pinned);
        for (bin, trees) in argue.bins.iter().zip(&argue.bin_trees) {
            for step in bin {
                p.sumchecks += EXT_BYTES * step.parent * step.degree;
                let n = 4 * step.halves();
                let pinned: usize = step
                    .relations
                    .iter()
                    .filter(|&&(u, _)| trees.get(u).is_some_and(|&tree| zero_tree(tree)))
                    .map(|&(_, rel)| 2 * rel.halves())
                    .sum();
                p.gkr_sparse += n.div_ceil(8) + EXT_BYTES * (n - pinned);
            }
        }
        p.sumchecks += EXT_BYTES * argue.rounds * argue.degree;
        for (j, &(width, _)) in argue.factors.iter().enumerate() {
            // Values the verifier pins to zero (an all-zero held program column) cost nothing;
            // every other value is charged nonzero, the most expensive case (more zeros only
            // lower a vector's cost).
            let k = known_zero
                .and_then(|z| z.factors.get(a))
                .and_then(|z| z.get(j))
                .map_or(0, |m| m.iter().filter(|&&b| b).count());
            p.factors += if k == width {
                1
            } else if EXT_BYTES * k > width.div_ceil(8) {
                1 + width.div_ceil(8) + EXT_BYTES * (width - k)
            } else {
                1 + EXT_BYTES * width
            };
        }
    }
    Ok(p)
}

/// Depth-3 guard probe (tightened bound): the values pinned to zero by the program alone.
#[derive(Clone, Debug, Default)]
pub(crate) struct KnownZeros {
    /// Per argue, per factor vector, per value.
    pub factors: Vec<Vec<Vec<bool>>>,
    /// Per argue, per tree (bus-output order): every multiplicity of the tree's interactions is a
    /// held program column that is zero on every row, so its numerator layer is the zero
    /// polynomial: its bus output's numerator and every half's `p_lo`, `p_hi` are zero in an
    /// honest proof.
    pub trees: Vec<Vec<bool>>,
    /// Per argue, per tree: its table, chunk and multiplicities (probe print).
    pub tree_desc: Vec<Vec<String>>,
    /// Per argue, per factor vector, per value: the value reads a held program column (the
    /// verifier recomputes it).
    pub held: Vec<Vec<Vec<bool>>>,
}

/// A factor vector's bytes on the tight wire with `nonzero` of `n` values nonzero.
#[cfg(test)]
pub(crate) fn factor_vector_bytes(n: usize, nonzero: usize) -> usize {
    let zeroes = n - nonzero;
    if zeroes == n {
        1
    } else if EXT_BYTES * zeroes > n.div_ceil(8) {
        1 + n.div_ceil(8) + EXT_BYTES * nonzero
    } else {
        1 + EXT_BYTES * n
    }
}

impl KnownZeros {
    #[cfg(test)]
    pub(crate) fn count(&self) -> (usize, usize) {
        (
            self.factors
                .iter()
                .flatten()
                .flatten()
                .filter(|&&b| b)
                .count(),
            self.trees.iter().flatten().filter(|&&b| b).count(),
        )
    }
}

/// Senders and receivers per bus over `refs`' interactions.
pub(crate) fn bus_sides(
    refs: &[super::airs::DynLfmAir<'_>],
) -> std::collections::BTreeMap<u64, (usize, usize)> {
    let mut sides: std::collections::BTreeMap<u64, (usize, usize)> = Default::default();
    for air in refs {
        for i in air.bus_interactions() {
            let e = sides.entry(i.bus_id).or_default();
            if i.is_sender {
                e.0 += 1;
            } else {
                e.1 += 1;
            }
        }
    }
    sides
}

/// The idle buses of an AIR set: received by some table, sent by none, and with no public term
/// ([`super::proof::PUBLIC_TERM_BUSES`]). The balance leaves every multiplicity on such a bus
/// zero in an honest proof. Derived from the interactions, never from a bus's name: a future
/// sender un-pins the bus.
pub(crate) fn idle_buses(refs: &[super::airs::DynLfmAir<'_>]) -> std::collections::BTreeSet<u64> {
    bus_sides(refs)
        .into_iter()
        .filter(|&(bus, (senders, receivers))| {
            senders == 0
                && receivers > 0
                && !super::proof::PUBLIC_TERM_BUSES
                    .iter()
                    .any(|b| *b as u64 == bus)
        })
        .map(|(bus, _)| bus)
        .collect()
}

/// Depth-3 guard probe (tightened bound): per argue, per factor vector, whether the value is
/// pinned to zero for every proof the verifier accepts. Under an evaluated preparation the
/// verifier holds each table's program columns (`artifacts.evaluated`) and checks every
/// preprocessed factor value against its own evaluation at the table's point
/// (`statement_with_preprocessed`); a held column that is zero on every row evaluates to zero at
/// every point, so its factor value is zero in every accepted proof, whatever the witness.
pub(crate) fn known_zero_factors(
    artifacts: &super::wlfm::WlfmArtifacts,
) -> Result<KnownZeros, String> {
    use multilinear::whir_chain::ArgueFormat;
    use stark::lookup::Multiplicity;
    use stark::multilinear_table::batched::{ArgueShape, argue_plan_packed};
    let mut out = KnownZeros::default();
    if !artifacts.prep.is_evaluated() {
        return Ok(out);
    }
    let ArgueFormat::Batched {
        bin_log_cells,
        pack,
        ..
    } = artifacts.config.format.argue
    else {
        return Ok(out);
    };
    let airs = artifacts.airs();
    let refs = airs.air_refs();
    let shapes = artifacts.shapes(&airs);
    let idle = idle_buses(&refs);
    let one_sided = |bus: u64| idle.contains(&bus);
    for group in artifacts.groups() {
        let mut factors = Vec::new();
        let mut shapes_of_argue = Vec::new();
        let mut zero_mults = Vec::new();
        let mut helds = Vec::new();
        let mut descs: Vec<(usize, String, Vec<String>)> = Vec::new();
        for t in group {
            let (columns, vars) = shapes[t];
            let layout = crate::multilinear_prove::layout_of(refs[t], columns, vars)
                .map_err(|e| format!("tight table layout: {e:?}"))?;
            let held = artifacts.evaluated.get(t).map_or(&[][..], Vec::as_slice);
            let zero_col = |c: usize| {
                held.get(c)
                    .is_some_and(|m| m.evals().iter().all(|v| *v == FieldElement::<F>::zero()))
            };
            let statement0 = layout.statement();
            let idle_cols: Vec<usize> = statement0
                .interactions
                .iter()
                .filter(|i| one_sided(i.bus_id))
                .filter_map(|i| match i.multiplicity {
                    Multiplicity::Column(c) => Some(c),
                    _ => None,
                })
                .collect();
            factors.push(
                layout
                    .kinds()
                    .iter()
                    .filter_map(|kind| kind.source())
                    .map(|src| zero_col(src.column) || idle_cols.contains(&src.column))
                    .collect::<Vec<bool>>(),
            );
            helds.push(
                layout
                    .kinds()
                    .iter()
                    .filter_map(|kind| kind.source())
                    .map(|src| src.column < held.len())
                    .collect::<Vec<bool>>(),
            );
            let statement = layout.statement();
            let tag = |c: usize| {
                if c >= held.len() {
                    format!("{c}:main")
                } else if zero_col(c) {
                    format!("{c}:held0")
                } else {
                    format!("{c}:held")
                }
            };
            descs.push((
                t,
                refs[t].name().to_string(),
                statement
                    .interactions
                    .iter()
                    .map(|i| {
                        let cols: Vec<usize> = match &i.multiplicity {
                            Multiplicity::One => vec![],
                            Multiplicity::Column(c) | Multiplicity::Negated(c) => vec![*c],
                            Multiplicity::Sum(a, b) | Multiplicity::Diff(a, b) => vec![*a, *b],
                            Multiplicity::Sum3(a, b, c) => vec![*a, *b, *c],
                            Multiplicity::Linear(terms) => terms
                                .iter()
                                .filter_map(|t| match t {
                                    stark::lookup::LinearTerm::Column { column, .. }
                                    | stark::lookup::LinearTerm::ColumnUnsigned {
                                        column, ..
                                    } => Some(*column),
                                    _ => None,
                                })
                                .collect(),
                        };
                        let kind = format!("{:?}", i.multiplicity);
                        let kind = kind.split('(').next().unwrap_or("").to_string();
                        format!(
                            "{}{}[{}]",
                            if i.is_sender { "S" } else { "R" },
                            kind,
                            cols.into_iter().map(tag).collect::<Vec<_>>().join(",")
                        )
                    })
                    .collect::<Vec<String>>(),
            ));
            zero_mults.push(
                statement
                    .interactions
                    .iter()
                    .map(|i| {
                        matches!(i.multiplicity, Multiplicity::Column(c)
                            if zero_col(c) || one_sided(i.bus_id))
                    })
                    .collect::<Vec<bool>>(),
            );
            shapes_of_argue.push(ArgueShape::of(&statement));
        }
        let plan = argue_plan_packed(&shapes_of_argue, bin_log_cells, pack);
        let mut trees = Vec::new();
        let mut tree_desc = Vec::new();
        for (k, chunking) in plan.chunks.iter().enumerate() {
            let m = zero_mults[k].len();
            for j in 0..chunking.count {
                let range = chunking.range(j, m);
                tree_desc.push(format!(
                    "table {} {} rows 2^{} chunk {j}/{} interactions {range:?} of {m}: {}",
                    descs[k].0,
                    descs[k].1,
                    shapes_of_argue[k].num_vars,
                    chunking.count,
                    descs[k].2[range.clone()].join(" ")
                ));
                trees.push(!range.is_empty() && zero_mults[k][range].iter().all(|&z| z));
            }
        }
        out.factors.push(factors);
        out.trees.push(trees);
        out.tree_desc.push(tree_desc);
        out.held.push(helds);
    }
    Ok(out)
}

/// Depth-3 guard probe: one line per part, bound vs exact.
#[cfg(test)]
pub(crate) fn tight_parts_report(label: &str, exact: &TightParts, bound: &TightParts) -> String {
    let mut s = format!(
        "D3G {label} TOTAL exact {} bound {} slack {} | chains {} trees {} merkle slots {} new exact {} new max {} nonces {}\n",
        exact.total(),
        bound.total(),
        bound.total() as i64 - exact.total() as i64,
        bound.chains,
        bound.trees,
        exact.merkle_slots,
        exact.merkle_new,
        bound.merkle_new,
        bound.nonce_count,
    );
    for ((name, e), (_, b)) in exact.named().iter().zip(bound.named()) {
        s += &format!(
            "D3G {label} part {name:<12} exact {e:>7} bound {b:>7} slack {:>6}\n",
            b as i64 - *e as i64
        );
    }
    s
}

pub(crate) fn decode_tight(
    bytes: &[u8],
    shape: &TightShape,
    mut words: Vec<super::word::LfmWord>,
    state: std::ops::Range<usize>,
) -> Result<WlfmProof, String> {
    use multilinear::whir_chain::Round0Trees;
    check_wire_len(bytes)?;
    // By name and before anything else: the shape says how many chains the body would hold.
    if shape.frontier() {
        check_one_frontier_chain(shape.chains())?;
    }
    let mut r = Reader::dedup(bytes);
    r.tight = true;
    for i in state {
        for lane in &mut words[i] {
            let word = u32::from_le_bytes(r.take(4)?.try_into().expect("four bytes"));
            *lane = FE::from(word as u64);
        }
    }
    let public_words = words
        .into_iter()
        .enumerate()
        .map(|(i, w)| (i as u32, w))
        .collect();
    let roots = take_exact(&mut r, shape.roots)?;
    let joint = shape.config.format.round0 == Round0Trees::One;
    let mut columns = shape
        .groups
        .iter()
        .map(|group| {
            let polys = group
                .iter()
                .map(|&(vars, width)| {
                    let rounds = shape
                        .rounds(vars, width)?
                        .iter()
                        .enumerate()
                        .map(|(at, shape)| shape.take(&mut r, at == 0, width, joint))
                        .collect::<Result<_, _>>()?;
                    Ok(ChainProof {
                        rounds,
                        final_value: FEE::get(&mut r)?,
                    })
                })
                .collect::<Result<_, String>>()?;
            Ok(StackedProof { polys })
        })
        .collect::<Result<Vec<StackedProof<F, E>>, String>>()?;
    let argues = shape
        .argues
        .iter()
        .map(|shape| shape.take(&mut r))
        .collect::<Result<_, _>>()?;
    let commit_ood = take_exact(&mut r, shape.answers)?;
    if shape.frontier() {
        #[cfg(all(
            test,
            feature = "parallel",
            any(not(feature = "blake2b-320"), feature = "tier-key")
        ))]
        FIRST_TIGHT_PATH.with(|first| first.set(first.get().or(Some(r.at))));
        // Every byte left is a node, so nothing is allocated past the file's own size; how many
        // the chain's positions need is the verifier's to say.
        let left = r.left();
        if !left.is_multiple_of(NODE_BYTES) {
            return Err(format!(
                "a Merkle frontier of {left} bytes is not whole nodes"
            ));
        }
        let nodes = take_exact(&mut r, left / NODE_BYTES)?;
        (columns.iter_mut().flat_map(|group| &mut group.polys))
            .next()
            .ok_or("a Merkle frontier without a chain")?
            .set_frontier(nodes)
            .map_err(|e| e.to_string())?;
    }
    r.finish()?;
    Ok(WlfmProof {
        proof: MultiProof {
            roots,
            tables: Vec::new(),
            columns,
            preprocessed: None,
        },
        argues,
        prepared: Vec::new(),
        commit_ood,
        public_words,
    })
}
/// A W-LFM proof's bytes by component: each part's compact encoding
/// ([`encode`]'s, no framing), the parts summing to the compact total, beside
/// the whole proof's rkyv archive and dedup encoding. A measurement, off the
/// clock: nothing here reaches a proof.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Census {
    /// `(component, bytes)` in a fixed order; their sum is [`Self::compact`].
    pub parts: Vec<(&'static str, usize)>,
    /// The whole proof's compact bytes.
    pub compact: usize,
    /// The whole proof's dedup bytes ([`encode_dedup`]).
    pub dedup: usize,
    /// The whole proof's rkyv archive bytes (today's file).
    pub rkyv: usize,
    /// Per chain (main chains first, then prepared ones): each round's query
    /// count (its opened blocks; 0 for a round that opens nothing).
    pub queries: Vec<Vec<usize>>,
}

impl Census {
    /// `component bytes` pairs, space-separated, for one log line.
    pub fn line(&self) -> String {
        self.parts
            .iter()
            .map(|(k, v)| format!("{k} {v}"))
            .collect::<Vec<_>>()
            .join(" · ")
    }
}

fn bytes_of<T: Wire>(v: &T) -> usize {
    let mut out = Out::new(false);
    v.put(&mut out);
    out.bytes.len()
}

/// A chain's bytes split: round 0's opened values and paths, the later
/// rounds' values and paths, the sumcheck messages, the rest of each round
/// (successor root, out-of-domain answer, nonces, tags and lengths), the
/// final value; and each round's query count.
fn chain_census(chain: &ChainProof<F, E>, acc: &mut [usize; 7]) -> Vec<usize> {
    let mut queries = Vec::with_capacity(chain.rounds.len());
    for (r, round) in chain.rounds.iter().enumerate() {
        let (vals, paths, q) = match &round.openings {
            RoundOpenings::Base(p) | RoundOpenings::BaseJoint(p) => {
                openings_census(&p.current, &p.next)
            }
            RoundOpenings::Extension(p) => openings_census(&p.current, &p.next),
            RoundOpenings::BaseGrouped(p) => {
                let mut v = 0;
                let mut t = 0;
                let mut q = 0;
                for run in &p.current {
                    let (a, b, c) = openings_census::<F, E>(run, &[]);
                    v += a;
                    t += b;
                    q = q.max(c);
                }
                let (a, b, _) = openings_census::<E, E>(&[], &p.next);
                (v + a, t + b, q)
            }
        };
        let whole = bytes_of(round);
        let sumcheck = bytes_of(&round.sumcheck);
        let (vi, pi) = if r == 0 { (0, 1) } else { (2, 3) };
        acc[vi] += vals;
        acc[pi] += paths;
        acc[4] += sumcheck;
        acc[5] += whole - vals - paths - sumcheck;
        queries.push(q);
    }
    acc[6] += bytes_of(&chain.final_value) + bytes_of(&(chain.rounds.len() as u64));
    queries
}

/// The opened values' and the paths' bytes of one round's blocks, and its
/// query count (current blocks).
fn openings_census<C, N>(
    current: &[CosetOpening<C>],
    next: &[CosetOpening<N>],
) -> (usize, usize, usize)
where
    C: math::field::traits::IsField,
    N: math::field::traits::IsField,
    FieldElement<C>: Wire,
    FieldElement<N>: Wire,
{
    let mut vals = 0;
    let mut paths = 0;
    for o in current {
        vals += bytes_of(&o.values);
        paths += bytes_of(&o.proof);
    }
    for o in next {
        vals += bytes_of(&o.values);
        paths += bytes_of(&o.proof);
    }
    (vals, paths, current.len())
}

/// ★ The per-component byte census of a W-LFM proof ([`Census`]).
pub fn census(proof: &WlfmProof) -> Census {
    let mut parts: Vec<(&'static str, usize)> = Vec::new();
    let mut queries = Vec::new();
    for (name, stacks) in [
        ("main", &proof.proof.columns),
        ("prepared", &proof.prepared),
    ] {
        let mut acc = [0usize; 7];
        for stack in stacks.iter() {
            for chain in &stack.polys {
                queries.push(chain_census(chain, &mut acc));
            }
            // The stack's and its chain list's lengths.
            acc[5] += bytes_of(&(stack.polys.len() as u64));
        }
        acc[5] += bytes_of(&(stacks.len() as u64));
        let keys: [&'static str; 7] = if name == "main" {
            [
                "main r0 values",
                "main r0 paths",
                "main later values",
                "main later paths",
                "main sumcheck",
                "main round rest",
                "main final",
            ]
        } else {
            [
                "prepared r0 values",
                "prepared r0 paths",
                "prepared later values",
                "prepared later paths",
                "prepared sumcheck",
                "prepared round rest",
                "prepared final",
            ]
        };
        parts.extend(keys.into_iter().zip(acc));
    }
    let mut argue = [0usize; 6];
    for a in &proof.argues {
        argue[0] += bytes_of(&a.gkr);
        argue[1] += bytes_of(&a.constraint);
        argue[2] += bytes_of(&a.factor_values);
        argue[3] += bytes_of(&a.reduces);
        argue[4] += bytes_of(&a.bus_outputs);
    }
    argue[5] = bytes_of(&(proof.argues.len() as u64));
    parts.extend(
        [
            "argue gkr",
            "argue constraint",
            "argue factor values",
            "argue reduces",
            "argue bus outputs",
            "argue lengths",
        ]
        .into_iter()
        .zip(argue),
    );
    parts.push(("roots", bytes_of(&proof.proof.roots)));
    parts.push(("table proofs", bytes_of(&proof.proof.tables)));
    parts.push((
        "out-of-band preprocessed",
        bytes_of(&proof.proof.preprocessed),
    ));
    parts.push(("commit answers", bytes_of(&proof.commit_ood)));
    parts.push(("public words", bytes_of(&proof.public_words)));
    Census {
        parts,
        compact: encode(proof).len(),
        dedup: encode_dedup(proof).len(),
        rkyv: rkyv::to_bytes::<rkyv::rancor::Error>(proof).map_or(0, |b| b.len()),
        queries,
    }
}

/// Built under every hash, `blake2b-320` included (unlike [`tests`]).
#[cfg(test)]
mod state_width_tests {
    use super::*;

    /// The published transcript state travels the tight file whole at the
    /// build's state width (three words, a 40-byte BLAKE2b-320 state, under
    /// `blake2b-320`): it round-trips, and a byte changed in the state's last
    /// eight decodes to another public word, which the final proof's check
    /// then refuses (the state is no derived word: only the file carries it).
    #[test]
    fn a_node_width_state_round_trips_the_tight_file() {
        use super::super::edsl::WrapHash;
        use super::super::proof_arena::commitment_words_for;
        use super::super::whir_block::STATE_WORDS;
        let width = multilinear::whir_hash::WHIR_DIGEST_BYTES;
        let state_bytes: Vec<u8> = (0..width as u8)
            .map(|i| i.wrapping_mul(37).wrapping_add(11))
            .collect();
        let state_words = commitment_words_for(&state_bytes, WrapHash::Blake3);
        assert_eq!(
            state_words.len(),
            STATE_WORDS,
            "one word per 16 state bytes"
        );
        let id = [FE::from(7u64); 4];
        let out = [FE::from(9u64); 4];
        let mut published = vec![id, id];
        published.extend(&state_words);
        published.push(out);
        let state = 2..2 + STATE_WORDS;
        let mut derived = published.clone();
        for w in state.clone() {
            derived[w] = [FE::zero(); 4];
        }
        let proof = WlfmProof {
            proof: MultiProof {
                roots: Vec::new(),
                tables: Vec::new(),
                columns: Vec::new(),
                preprocessed: None,
            },
            argues: Vec::new(),
            prepared: Vec::new(),
            commit_ood: Vec::new(),
            public_words: published
                .iter()
                .enumerate()
                .map(|(i, w)| (i as u32, *w))
                .collect(),
        };
        let shape = TightShape {
            roots: 0,
            answers: 0,
            groups: Vec::new(),
            argues: Vec::new(),
            config: crate::block_whir::BlockFormat::DEFAULT.chain_config(&[]),
            prefix: None,
        };
        let file = encode_tight(&proof, &shape, &derived, state.clone()).expect("encodes");
        assert_eq!(
            file.len(),
            16 * STATE_WORDS,
            "the file carries every state lane"
        );
        let back = decode_tight(&file, &shape, derived.clone(), state.clone()).expect("decodes");
        assert_eq!(back.public_words, proof.public_words);
        // The state's last byte: byte 39 under `blake2b-320` (the tail word's
        // second lane), byte 31 at 32-byte nodes.
        let last = width - 1;
        let mut tampered = file.clone();
        tampered[4 * (last / 4) + last % 4] ^= 1;
        let moved = decode_tight(&tampered, &shape, derived, state).expect("decodes");
        assert_ne!(moved.public_words, proof.public_words);
    }
}

#[cfg(all(test, not(feature = "blake2b-320")))]
mod tests {
    /// The W-LFM AIR set's idle buses (received, never sent, no public term) are exactly
    /// LfmRange: the depth-3 guard probe charges their multiplicities as zero, so a new sender
    /// on LfmRange (or a new idle bus) must show up here.
    #[test]
    fn the_wlfm_idle_buses_are_lfm_range_only() {
        use crate::tables::types::BusId;
        let options = crate::lfm::wlfm::air_options();
        let b3l = crate::lfm::b3l_tables::B3lShape {
            muxes: vec![256],
            caps: vec![256],
            cap_reads: vec![256],
            ..crate::lfm::b3l_tables::B3lShape::of(1)
        };
        let airs = crate::lfm::wlfm::WlfmAirs {
            lfm: crate::lfm::wlfm::whir_lfm_airs(&options),
            lfm_chunks: Vec::new(),
            b3l: crate::lfm::b3l_tables::B3lAirs::new(&b3l, &options),
        };
        let refs = airs.air_refs();
        let sides = super::bus_sides(&refs);
        let one_sided: Vec<String> = sides
            .iter()
            .filter(|(_, (s, r))| (*s == 0) != (*r == 0))
            .map(|(b, (s, r))| {
                let name = BusId::try_from(*b).map_or("?", |id| id.name());
                format!("{name}({b}) senders {s} receivers {r}")
            })
            .collect();
        println!("one-sided buses: {one_sided:?}");
        assert_eq!(
            super::idle_buses(&refs).into_iter().collect::<Vec<_>>(),
            vec![BusId::LfmRange as u64],
            "{one_sided:?}"
        );
    }

    use super::*;

    fn get<T: Wire>(bytes: &[u8]) -> Result<T, String> {
        let mut r = Reader::new(bytes);
        let v = T::get(&mut r)?;
        r.finish()?;
        Ok(v)
    }

    fn put<T: Wire>(v: &T) -> Vec<u8> {
        let mut out = Out::new(false);
        v.put(&mut out);
        out.bytes
    }

    /// Varints round-trip at the edges, and an overlong, a too-long or a
    /// past-64-bit one is refused.
    #[test]
    fn varints_have_one_encoding() {
        for v in [0u64, 1, 127, 128, 300, u32::MAX as u64, u64::MAX] {
            assert_eq!(get::<u64>(&put(&v)), Ok(v), "{v}");
        }
        assert_eq!(put(&127u64), vec![0x7f]);
        assert_eq!(put(&128u64), vec![0x80, 0x01]);
        assert!(get::<u64>(&[0x80, 0x00]).is_err(), "overlong");
        assert!(get::<u64>(&[0xff; 11]).is_err(), "eleven bytes");
        let mut past = vec![0xff; 9];
        past.push(0x02);
        assert!(get::<u64>(&past).is_err(), "past 64 bits");
        assert!(get::<u32>(&put(&(u64::from(u32::MAX) + 1))).is_err());
    }

    /// Field elements: eight canonical bytes each; the modulus and above are
    /// refused, the largest canonical value is not.
    #[test]
    fn field_elements_are_canonical() {
        let x = FE::from(0x1234_5678_9abc_def0u64);
        assert_eq!(get::<FE>(&put(&x)), Ok(x));
        assert_eq!(put(&x).len(), 8);
        let e = crate::tables::types::fee3([FE::from(1u64), FE::from(2u64), FE::from(3u64)]);
        assert_eq!(get::<FEE>(&put(&e)), Ok(e));
        assert_eq!(put(&e).len(), 24);
        assert!(get::<FE>(&GOLDILOCKS.to_le_bytes()).is_err());
        assert!(get::<FE>(&u64::MAX.to_le_bytes()).is_err());
        assert!(get::<FE>(&(GOLDILOCKS - 1).to_le_bytes()).is_ok());
    }

    /// Containers: a length that cannot fit is refused before any
    /// allocation, an unknown option or openings tag is refused, and a
    /// trailing byte is refused.
    #[test]
    fn containers_refuse_lies_unknown_tags_and_trailing_bytes() {
        let v: Vec<FE> = vec![FE::from(5u64); 3];
        assert_eq!(get::<Vec<FE>>(&put(&v)), Ok(v.clone()));
        let mut huge = Out::new(false);
        put_varint(u64::MAX >> 1, &mut huge);
        assert!(get::<Vec<FE>>(&huge.bytes).is_err());
        assert!(get::<Option<FE>>(&[2]).is_err());
        assert!(get::<RoundOpenings<F, E>>(&[4]).is_err());
        let mut trailing = put(&v);
        trailing.push(0);
        assert!(get::<Vec<FE>>(&trailing).is_err());
        let truncated = &put(&v)[..10];
        assert!(get::<Vec<FE>>(truncated).is_err());
    }

    /// An encoding past [`MAX_WIRE_BYTES`] is refused by both decoders
    /// before any of it is read.
    #[test]
    fn an_encoding_past_the_cap_is_refused_unread() {
        let long = vec![0u8; MAX_WIRE_BYTES + 1];
        for e in [decode(&long).err(), decode_dedup(&long).err()] {
            let e = e.expect("refused");
            assert!(e.contains("past the"), "{e}");
        }
    }

    fn path(ds: &[u8]) -> crypto::merkle_tree::proof::Proof<Commitment> {
        crypto::merkle_tree::proof::Proof {
            merkle_path: ds.iter().map(|&b| [b; 32]).collect(),
        }
    }

    /// Dedup paths: a repeated sibling is one byte, the paths decode back,
    /// and a "new" sibling the table holds, a reference past the table and a
    /// zero-length lie are refused.
    #[test]
    fn dedup_paths_reference_repeats_and_refuse_lies() {
        let paths = vec![path(&[1, 2, 3]), path(&[4, 2, 3]), path(&[1, 5, 3])];
        let mut out = Out::new(true);
        paths.put(&mut out);
        let plain = put(&paths);
        assert!(
            out.bytes.len() < plain.len(),
            "{} vs {}",
            out.bytes.len(),
            plain.len()
        );
        // 1 (count) + per path 1 (len) + 5 new × 33 + 4 refs × 1.
        assert_eq!(out.bytes.len(), 1 + 3 + 5 * 33 + 4);
        let mut r = Reader::dedup(&out.bytes);
        let back = Vec::<crypto::merkle_tree::proof::Proof<Commitment>>::get(&mut r).unwrap();
        r.finish().unwrap();
        let flat = |v: &[crypto::merkle_tree::proof::Proof<Commitment>]| {
            v.iter().map(|p| p.merkle_path.clone()).collect::<Vec<_>>()
        };
        assert_eq!(flat(&back), flat(&paths));
        // A sibling sent new twice.
        let mut twice = vec![1u8, 2, 0];
        twice.extend_from_slice(&[7u8; 32]);
        twice.push(0);
        twice.extend_from_slice(&[7u8; 32]);
        let mut r = Reader::dedup(&twice);
        assert!(Vec::<crypto::merkle_tree::proof::Proof<Commitment>>::get(&mut r).is_err());
        // A reference past the table.
        let mut r = Reader::dedup(&[1, 1, 1]);
        assert!(Vec::<crypto::merkle_tree::proof::Proof<Commitment>>::get(&mut r).is_err());
    }

    #[test]
    fn tight_presence_bits_and_factor_modes_are_canonical() {
        let mut out = Out::new(false);
        put_factors(&[FEE::zero(); 329], &mut out);
        assert_eq!(out.bytes, [0]);
        let mixed = [FEE::zero(), FEE::from(1u64), FEE::zero()];
        let mut out = Out::new(false);
        put_factors(&mixed, &mut out);
        assert_eq!(out.bytes[..2], [1, 2]);
        assert_eq!(
            take_factors(&mut Reader::new(&out.bytes), 3).unwrap(),
            mixed
        );
        out.bytes[1] |= 0x80;
        assert!(
            take_factors(&mut Reader::new(&out.bytes), 3)
                .unwrap_err()
                .contains("bits past")
        );
        assert!(
            take_factors(&mut Reader::new(&[1, 0]), 3)
                .unwrap_err()
                .contains("noncanonical")
        );
    }

    #[test]
    fn tight_merkle_paths_refuse_noncanonical_encodings() {
        type Path = crypto::merkle_tree::proof::Proof<Commitment>;

        let a = [0u8; 32];
        let proof = Path {
            merkle_path: vec![crate::b2h::from32(a), a],
        };
        let mut out = Out::new(true);
        out.tight = true;
        out.path_len = Some(2);
        proof.put(&mut out);
        let honest = out.into_bytes();
        assert_eq!(honest, [&[2][..], &a, &[0]].concat());

        let decode = |bytes: &[u8]| {
            let mut reader = Reader::dedup(bytes);
            reader.tight = true;
            reader.path_len = Some(2);
            let proof = Path::get(&mut reader)?;
            reader.finish()?;
            Ok::<_, String>(proof)
        };
        assert_eq!(decode(&honest).unwrap().merkle_path, proof.merkle_path);

        let mut flipped = honest.clone();
        flipped[0] |= 1;
        let mut out_of_range = honest.clone();
        *out_of_range.last_mut().unwrap() = 1;
        let duplicated = [&[0][..], &a, &a].concat();
        let overlong = [&honest[..honest.len() - 1], &[0x80, 0]].concat();
        for (bytes, reason) in [
            (flipped, "reference to sibling 1 of 0"),
            (out_of_range, "reference to sibling 2 of 1"),
            (duplicated, "sibling sent twice"),
            (overlong, "overlong varint"),
        ] {
            let err = decode(&bytes).unwrap_err();
            assert!(err.contains(reason), "{err}");
        }
    }

    /// A Merkle path longer than [`MAX_PATH_SIBLINGS`] is refused by both
    /// decoders, under dedup before anything is allocated for it (the claimed
    /// length alone, its siblings unsent); the longest allowed reads back.
    #[test]
    fn a_path_past_the_sibling_cap_is_refused() {
        type P = crypto::merkle_tree::proof::Proof<Commitment>;
        let ds: Vec<u8> = (0..=MAX_PATH_SIBLINGS as u8).collect();
        let longest = path(&ds[..MAX_PATH_SIBLINGS]);
        let long = path(&ds);
        for dedup in [false, true] {
            let mut out = Out::new(dedup);
            longest.put(&mut out);
            let mut r = if dedup {
                Reader::dedup(&out.bytes)
            } else {
                Reader::new(&out.bytes)
            };
            assert_eq!(
                P::get(&mut r).expect("the longest path").merkle_path,
                longest.merkle_path
            );
            let mut out = Out::new(dedup);
            long.put(&mut out);
            let mut r = if dedup {
                Reader::dedup(&out.bytes)
            } else {
                Reader::new(&out.bytes)
            };
            let e = P::get(&mut r).expect_err("a path past the cap");
            assert!(e.contains("past 64"), "{e}");
        }
        // Under dedup the length is refused before any sibling is read.
        let mut claim = Out::new(true);
        put_varint(1 << 20, &mut claim);
        let mut r = Reader::dedup(&claim.bytes);
        let e = P::get(&mut r).expect_err("a claimed length past the cap");
        assert!(e.contains("past 64"), "{e}");
    }
}
