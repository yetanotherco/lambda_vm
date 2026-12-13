//! BLAKE2B_ROUND: BLAKE2b's rounds, one row a round (all eight G functions).
//!
//! A call's rounds are rows linked by the chain bus ([`BusId::Blake2bChain`]):
//! each row receives `(T, I, J, v, m)` and sends `(T, I + 1, J', v', m)`, where
//! `T` is the call's timestamp, `I` the round index, `J = I mod 10` (carried,
//! never computed), `v` the 16-word work vector before the round and `v'`
//! after it, `m` the 16 message words; every word is two 32-bit halves, so
//! the tuple holds 67 values. The call's row (BLAKE2B, `tables::blake2b`)
//! sends the start `(T, 0, 0, v0, m)` and receives the end `(T, R, JR, v_R,
//! m)`. Each `(T, I)` class then has one send and one receive, which forces
//! exactly one row at each index `0 ≤ I < R`, the terminal index `R` being
//! the call row's end and no round (D-BLAKE2F-ACCEL-PICK section 4).
//!
//! ## Words
//!
//! Words are bytes or 32-bit halves, never one field element. A G on
//! `(a, b, c, d)` with message words `x`, `y`:
//!
//! 1. `A1 = a + b + x`: two half identities with carries `K0`, `K1` in
//!    `{0, 1, 2}` (columns: `x` is a degree-two selection).
//! 2. `D1X = d ⊕ A1` (eight XOR lookups); `d1 = ROTR32(D1X)` is a byte move.
//! 3. `C1 = c + d1`: carries as expressions, `u = c_lo + d1_lo − C1_lo` with
//!    `u (u − 2^32) = 0`, and with `w = c_hi + d1_hi + u / 2^32 − C1_hi`,
//!    `w (w − 2^32) = 0` (`1 / 2^32` the field constant [`INV_2_32`]).
//! 4. `B1X = b ⊕ C1`; `b1 = ROTR24(B1X)`.
//! 5. `A2 = A1 + b1 + y`, as step 1 with `K2`, `K3`.
//! 6. `D2X = d1 ⊕ A2`; `d2 = ROTR16(D2X)`.
//! 7. `C2 = C1 + d2`, as step 3.
//! 8. `ZX = b1 ⊕ C2`; `b2 = ROTR63(ZX) = ROTL1(ZX)`: `TOP0`, `TOP1` bits and
//!    one `ARE_BYTES(2 ZX[3] − 256 TOP0, 2 ZX[7] − 256 TOP1)`, which holds only
//!    when each bit is its byte's top bit; then `b2_lo = 2 ZX_lo − 2^32 TOP0 +
//!    TOP1` and `b2_hi = 2 ZX_hi − 2^32 TOP1 + TOP0`.
//! 9. A column-step G also writes `b2` as bytes `B2`, tied to the two halves,
//!    because the diagonal step XORs it.
//!
//! Every byte column is an operand or a result of a XOR lookup, so each is a
//! byte with no other range check.
//!
//! ## The message schedule
//!
//! `E[0..10]` are bits with sum `MU`; round `I` selects `SIGMA[J]`, and G
//! number `g` takes `x = Σ_j E_j · m[SIGMA[j][2g]]` and `y = Σ_j E_j ·
//! m[SIGMA[j][2g + 1]]` on each half. The received `J = Σ j E_j` and the sent
//! `J' = Σ ((j + 1) mod 10) E_j`.
//!
//! ## Columns (717), constraints (132, degree 3), interactions (266)
//!
//! `MU`, `T`, `I`, `E[10]`; the input vector: `v0..3` and `v8..11` as halves,
//! `v4..7` and `v12..15` as bytes; `m` as halves; per column-step G `A1 D1X
//! C1 B1X A2 D2X C2 ZX` (bytes), `TOP[2]`, `K[4]`, `B2[8]` (78); per
//! diagonal-step G the same without `B2` (70). A padding row is all zero.

use super::{
    sha256_common::{TraceRows, col, lin, recv, send},
    types::{BusId, GoldilocksExtension as E, GoldilocksField as F, INV_2_32, alu_op},
};
use executor::blake2::{LANES, SIGMA};
use stark::{
    constraints::builder::{ConstraintBuilder, ConstraintSet},
    lookup::{BusInteraction, BusValue},
    trace::TraceTable,
};

/// The name the AIR set gives a BLAKE2B_ROUND table: `BLAKE2B_ROUND[i]`.
pub const NAME: &str = "BLAKE2B_ROUND";

/// A round on this row.
pub const MU: usize = 0;
/// The call's timestamp.
pub const T: usize = 1;
/// The round index within the call.
pub const I: usize = 2;
/// One-hot: the round index modulo 10.
pub const E_: usize = 3;
/// `v0..3` as halves (lane `i` at `VA + 2i`).
pub const VA: usize = 13;
/// `v8..11` as halves.
pub const VC: usize = 21;
/// `v4..7` as bytes (lane `4 + i` at `VB + 8i`).
pub const VB: usize = 29;
/// `v12..15` as bytes.
pub const VD: usize = 61;
/// The message's 16 words as halves.
pub const M: usize = 93;
/// The first G's columns.
pub const G0: usize = 125;

/// Offsets inside a G's columns.
pub const A1: usize = 0;
pub const D1X: usize = 8;
pub const C1: usize = 16;
pub const B1X: usize = 24;
pub const A2: usize = 32;
pub const D2X: usize = 40;
pub const C2: usize = 48;
pub const ZX: usize = 56;
pub const TOP: usize = 64;
pub const K: usize = 66;
/// A column-step G's `b2` as bytes.
pub const B2: usize = 70;
/// Columns of a column-step G and of a diagonal-step G.
pub const COLUMN_G: usize = 78;
pub const DIAGONAL_G: usize = 70;

pub const WIDTH: usize = G0 + 4 * COLUMN_G + 4 * DIAGONAL_G;
const _: () = assert!(WIDTH == 717);

/// The number of constraints [`Constraints`] emits.
pub const NUM_CONSTRAINTS: usize = 132;
/// The number of interactions [`bus_interactions`] returns.
pub const NUM_INTERACTIONS: usize = 266;

/// The first column of G number `g` (0..8).
pub const fn g_base(g: usize) -> usize {
    if g < 4 {
        G0 + COLUMN_G * g
    } else {
        G0 + 4 * COLUMN_G + DIAGONAL_G * (g - 4)
    }
}

/// Where a G's 64-bit operand lives.
#[derive(Clone, Copy, Debug)]
enum Word {
    /// Two half columns, low first.
    Halves(usize),
    /// Eight byte columns, least significant first.
    Bytes([usize; 8]),
}

/// Eight consecutive byte columns from `c`.
const fn bytes_at(c: usize) -> [usize; 8] {
    [c, c + 1, c + 2, c + 3, c + 4, c + 5, c + 6, c + 7]
}

/// The byte columns of `ROTR(8n)` of the eight bytes at `c`: byte `k` is
/// byte `(k + n) mod 8`.
const fn rotated(c: usize, n: usize) -> [usize; 8] {
    let mut out = [0; 8];
    let mut k = 0;
    while k < 8 {
        out[k] = c + (k + n) % 8;
        k += 1;
    }
    out
}

/// G number `g`'s inputs `(a, b, c, d)`. A column-step G reads the row's
/// input vector; diagonal G `4 + j` reads lanes `j`, `4 + (j+1) mod 4`,
/// `8 + (j+2) mod 4`, `12 + (j+3) mod 4`, which the column-step Gs `j`,
/// `j + 1`, `j + 2`, `j + 3` (mod 4) left as their `A2`, `B2`, `C2` and `d2`.
fn g_inputs(g: usize) -> [Word; 4] {
    if g < 4 {
        [
            Word::Halves(VA + 2 * g),
            Word::Bytes(bytes_at(VB + 8 * g)),
            Word::Halves(VC + 2 * g),
            Word::Bytes(bytes_at(VD + 8 * g)),
        ]
    } else {
        let j = g - 4;
        [
            Word::Bytes(bytes_at(g_base(j) + A2)),
            Word::Bytes(bytes_at(g_base((j + 1) % 4) + B2)),
            Word::Bytes(bytes_at(g_base((j + 2) % 4) + C2)),
            Word::Bytes(rotated(g_base((j + 3) % 4) + D2X, 2)),
        ]
    }
}

/// The lane each of a G's four outputs lands in: `LANES[g]`.
fn g_lanes(g: usize) -> [usize; 4] {
    LANES[g]
}

// ---- the fill ----

/// The columns of one round: `v` before it, round index `index`, message `m`,
/// timestamp `t`; the vector after the round is returned.
pub fn fill_row(r: &mut [u64], t: u64, index: u64, v: &[u64; 16], m: &[u64; 16]) -> [u64; 16] {
    let sigma = (index % 10) as usize;
    r[MU] = 1;
    r[T] = t;
    r[I] = index;
    r[E_ + sigma] = 1;
    for i in 0..4 {
        put_halves(r, VA + 2 * i, v[i]);
        put_halves(r, VC + 2 * i, v[8 + i]);
        put_bytes(r, VB + 8 * i, v[4 + i]);
        put_bytes(r, VD + 8 * i, v[12 + i]);
    }
    for (i, &word) in m.iter().enumerate() {
        put_halves(r, M + 2 * i, word);
    }
    let s = &SIGMA[sigma];
    let mut w = *v;
    for g in 0..8 {
        let [a, b, c, d] = LANES[g];
        let base = g_base(g);
        let (x, y) = (m[s[2 * g]], m[s[2 * g + 1]]);
        let (a1, k0, k1) = add3(w[a], w[b], x);
        let d1x = w[d] ^ a1;
        let d1 = d1x.rotate_right(32);
        let c1 = w[c].wrapping_add(d1);
        let b1x = w[b] ^ c1;
        let b1 = b1x.rotate_right(24);
        let (a2, k2, k3) = add3(a1, b1, y);
        let d2x = d1 ^ a2;
        let d2 = d2x.rotate_right(16);
        let c2 = c1.wrapping_add(d2);
        let zx = b1 ^ c2;
        let b2 = zx.rotate_right(63);
        for (off, word) in [
            (A1, a1),
            (D1X, d1x),
            (C1, c1),
            (B1X, b1x),
            (A2, a2),
            (D2X, d2x),
            (C2, c2),
            (ZX, zx),
        ] {
            put_bytes(r, base + off, word);
        }
        r[base + TOP] = (zx >> 31) & 1;
        r[base + TOP + 1] = zx >> 63;
        for (n, k) in [k0, k1, k2, k3].into_iter().enumerate() {
            r[base + K + n] = k;
        }
        if g < 4 {
            put_bytes(r, base + B2, b2);
        }
        w[a] = a2;
        w[b] = b2;
        w[c] = c2;
        w[d] = d2;
    }
    w
}

/// `a + b + x mod 2^64` and the carries out of its low and high halves.
fn add3(a: u64, b: u64, x: u64) -> (u64, u64, u64) {
    let lo = (a & 0xffff_ffff) + (b & 0xffff_ffff) + (x & 0xffff_ffff);
    let k0 = lo >> 32;
    let hi = (a >> 32) + (b >> 32) + (x >> 32) + k0;
    (a.wrapping_add(b).wrapping_add(x), k0, hi >> 32)
}

fn put_halves(r: &mut [u64], c: usize, x: u64) {
    r[c] = x & 0xffff_ffff;
    r[c + 1] = x >> 32;
}

fn put_bytes(r: &mut [u64], c: usize, x: u64) {
    for k in 0..8 {
        r[c + k] = (x >> (8 * k)) & 0xff;
    }
}

/// One span of a call's rounds: `count` rounds from round `first` of the
/// call at timestamp `t`, whose vector before round `first` is `v`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Span {
    pub t: u64,
    pub first: u64,
    pub count: u64,
    pub v: [u64; 16],
    pub m: [u64; 16],
}

/// The BLAKE2B_ROUND trace of `spans`, in order, then zero rows to a power
/// of two of at least four.
pub fn generate(spans: &[Span]) -> TraceTable<F, E> {
    let rows: u64 = spans.iter().map(|s| s.count).sum();
    let mut out = TraceRows::new(rows as usize, WIDTH);
    for span in spans {
        let mut v = span.v;
        for k in 0..span.count {
            out.push(|r| v = fill_row(r, span.t, span.first + k, &v, &span.m));
        }
    }
    out.finish()
}

/// [`generate`] held packed ([`TraceTable::pack_main_narrow`]'s form) when
/// `pack`: the packed table is written row by row with no 64-bit copy.
pub fn generate_as(spans: &[Span], pack: bool) -> TraceTable<F, E> {
    if !pack {
        return generate(spans);
    }
    match TraceTable::try_from_narrow_main(generate_packed(spans), 1) {
        Ok(table) => table,
        // Goldilocks with columns always packs; kept total all the same.
        Err(_) => {
            let mut table = generate(spans);
            table.pack_main_narrow();
            table
        }
    }
}

/// The packed columns of [`generate`]'s trace, bit for bit those
/// [`multilinear::narrow::NarrowColumns::pack_row_major`] makes of it, filled
/// without the 64-bit table (2^18 rows × 717 words = 1.5 GB a full table,
/// against about 227 MB packed): each row is filled into one scratch row and
/// its words written into their columns, a column starting one byte a cell and
/// widening (its rows so far rewritten) the first time a word needs more.
/// The timestamp and the round index, the two cells a span sets at 64 bits,
/// are written reduced as [`generate`]'s field cells are, so the two agree on
/// every span, not only on a block's (whose timestamps and indices are far
/// below the modulus); every other cell is under 2^32 by its fill.
pub fn generate_packed(spans: &[Span]) -> multilinear::narrow::NarrowColumns {
    let rows: u64 = spans.iter().map(|s| s.count).sum();
    let n = (rows as usize).next_power_of_two().max(4);
    let mut columns: Vec<PackedColumn> = (0..WIDTH).map(|_| PackedColumn::new(n)).collect();
    let mut scratch = vec![0u64; WIDTH];
    let mut row = 0usize;
    for span in spans {
        let mut v = span.v;
        for k in 0..span.count {
            scratch.fill(0);
            v = fill_row(&mut scratch, span.t, span.first + k, &v, &span.m);
            scratch[T] = canonical(scratch[T]);
            scratch[I] = canonical(scratch[I]);
            for (column, &x) in columns.iter_mut().zip(&scratch) {
                column.put(row, x);
            }
            row += 1;
        }
    }
    let widths: Vec<u8> = columns.iter().map(|c| c.width).collect();
    let total: usize = columns.iter().map(|c| c.data.len()).sum();
    // The bytes a group's upload reads: page-locked when that is on (as
    // `pack_row_major`).
    let mut data = multilinear::pinned::with_pinned(total, || Vec::with_capacity(total));
    for column in &columns {
        data.extend_from_slice(&column.data);
    }
    multilinear::narrow::NarrowColumns::from_parts(n, widths, data)
        .expect("widths are 1, 2, 4 or 8 and the bytes rows x widths")
}

/// `x` as the field holds it: reduced once (as `FE::from`).
#[inline]
fn canonical(x: u64) -> u64 {
    use math::field::goldilocks::GOLDILOCKS_PRIME;
    if x >= GOLDILOCKS_PRIME {
        x - GOLDILOCKS_PRIME
    } else {
        x
    }
}

/// One column of [`generate_packed`]: `rows` cells at `width` bytes each,
/// little-endian, zero until written.
struct PackedColumn {
    width: u8,
    data: Vec<u8>,
}

impl PackedColumn {
    fn new(rows: usize) -> Self {
        Self {
            width: 1,
            data: vec![0; rows],
        }
    }

    /// The bytes a word needs: 1, 2, 4 or 8 (as `narrow::width_of`).
    fn width_of(x: u64) -> u8 {
        match x {
            0..=0xff => 1,
            0x100..=0xffff => 2,
            0x1_0000..=0xffff_ffff => 4,
            _ => 8,
        }
    }

    #[inline]
    fn put(&mut self, row: usize, x: u64) {
        if x == 0 {
            return;
        }
        let need = Self::width_of(x);
        if need > self.width {
            self.widen(need);
        }
        let w = self.width as usize;
        self.data[row * w..row * w + w].copy_from_slice(&x.to_le_bytes()[..w]);
    }

    /// Every cell rewritten at `width` bytes.
    fn widen(&mut self, width: u8) {
        let (old, new) = (self.width as usize, width as usize);
        let rows = self.data.len() / old;
        let mut data = vec![0u8; rows * new];
        for (to, from) in data.chunks_exact_mut(new).zip(self.data.chunks_exact(old)) {
            to[..old].copy_from_slice(from);
        }
        self.data = data;
        self.width = width;
    }
}

/// Every BITWISE lookup of one round (`v` before it, round `index`, message
/// `m`), as `(is_xor, x, y)`: XOR's `(x, y)` or ARE_BYTES's pair. 264 a round:
/// four XORs of eight bytes and one byte pair a G.
pub fn round_lookups(
    v: &[u64; 16],
    index: u64,
    m: &[u64; 16],
    mut f: impl FnMut(bool, u8, u8),
) -> [u64; 16] {
    let s = &SIGMA[(index % 10) as usize];
    let mut w = *v;
    let xor = |f: &mut dyn FnMut(bool, u8, u8), x: u64, y: u64| {
        for k in 0..8 {
            f(true, (x >> (8 * k)) as u8, (y >> (8 * k)) as u8);
        }
    };
    for (g, &[a, b, c, d]) in LANES.iter().enumerate() {
        let (x, y) = (m[s[2 * g]], m[s[2 * g + 1]]);
        let a1 = w[a].wrapping_add(w[b]).wrapping_add(x);
        xor(&mut f, w[d], a1);
        let d1 = (w[d] ^ a1).rotate_right(32);
        let c1 = w[c].wrapping_add(d1);
        xor(&mut f, w[b], c1);
        let b1 = (w[b] ^ c1).rotate_right(24);
        let a2 = a1.wrapping_add(b1).wrapping_add(y);
        xor(&mut f, d1, a2);
        let d2 = (d1 ^ a2).rotate_right(16);
        let c2 = c1.wrapping_add(d2);
        xor(&mut f, b1, c2);
        let zx = b1 ^ c2;
        let z3 = (zx >> 24) as u8;
        let z7 = (zx >> 56) as u8;
        f(false, z3 << 1, z7 << 1);
        w[a] = a2;
        w[b] = zx.rotate_right(63);
        w[c] = c2;
        w[d] = d2;
    }
    w
}

// ---- the interactions ----

/// The half of the four byte columns `bytes`, as a bus value.
fn half_of(bytes: &[usize]) -> BusValue {
    lin(
        bytes
            .iter()
            .enumerate()
            .map(|(k, &c)| (c, 1i64 << (8 * k)))
            .collect(),
        0,
    )
}

/// A word's two halves as bus values.
fn halves_of(word: Word) -> [BusValue; 2] {
    match word {
        Word::Halves(c) => [col(c), col(c + 1)],
        Word::Bytes(b) => [half_of(&b[..4]), half_of(&b[4..])],
    }
}

/// `b2`'s halves from G `g`'s `ZX` and `TOP`: `2 ZX_lo − 2^32 TOP0 + TOP1`
/// and `2 ZX_hi − 2^32 TOP1 + TOP0`.
fn b2_halves(g: usize) -> [BusValue; 2] {
    let base = g_base(g);
    let side = |bytes: usize, top: usize, low: usize| {
        let mut terms: Vec<(usize, i64)> = (0..4)
            .map(|k| (base + ZX + bytes + k, 2i64 << (8 * k)))
            .collect();
        terms.push((base + TOP + top, -(1i64 << 32)));
        terms.push((base + TOP + low, 1));
        lin(terms, 0)
    };
    [side(0, 0, 1), side(4, 1, 0)]
}

/// The chain tuple's prefix `(T, I + shift, J or J')`.
fn chain_head(shift: i64, next: bool) -> Vec<BusValue> {
    let j = lin(
        (0..10)
            .map(|j| {
                (
                    E_ + j,
                    if next {
                        ((j + 1) % 10) as i64
                    } else {
                        j as i64
                    },
                )
            })
            .collect(),
        0,
    );
    vec![col(T), lin(vec![(I, 1)], shift), j]
}

/// The message's halves.
fn message() -> Vec<BusValue> {
    (0..32).map(|c| col(M + c)).collect()
}

/// BLAKE2B_ROUND's 266 interactions (module docs), all at multiplicity `MU`.
pub fn bus_interactions() -> Vec<BusInteraction> {
    let mut v = Vec::with_capacity(NUM_INTERACTIONS);
    for g in 0..8 {
        let base = g_base(g);
        let [_, b, _, d] = g_inputs(g);
        let byte = |w: Word, k: usize| match w {
            Word::Bytes(cols) => col(cols[k]),
            Word::Halves(_) => unreachable!("b and d are bytes"),
        };
        let xor = |x: BusValue, y: BusValue, z: usize| {
            send(
                BusId::ByteAlu,
                MU,
                vec![BusValue::constant(alu_op::XOR as u64), x, y, col(z)],
            )
        };
        for k in 0..8 {
            v.push(xor(byte(d, k), col(base + A1 + k), base + D1X + k));
        }
        for k in 0..8 {
            v.push(xor(byte(b, k), col(base + C1 + k), base + B1X + k));
        }
        for k in 0..8 {
            v.push(xor(
                col(base + D1X + (k + 4) % 8),
                col(base + A2 + k),
                base + D2X + k,
            ));
        }
        for k in 0..8 {
            v.push(xor(
                col(base + B1X + (k + 3) % 8),
                col(base + C2 + k),
                base + ZX + k,
            ));
        }
        v.push(send(
            BusId::AreBytes,
            MU,
            vec![
                lin(vec![(base + ZX + 3, 2), (base + TOP, -256)], 0),
                lin(vec![(base + ZX + 7, 2), (base + TOP + 1, -256)], 0),
            ],
        ));
    }
    // The chain: the vector before the round in, the vector after it out.
    let mut input = chain_head(0, false);
    for lane in 0..16 {
        let word = match lane {
            0..4 => Word::Halves(VA + 2 * lane),
            4..8 => Word::Bytes(bytes_at(VB + 8 * (lane - 4))),
            8..12 => Word::Halves(VC + 2 * (lane - 8)),
            _ => Word::Bytes(bytes_at(VD + 8 * (lane - 12))),
        };
        input.extend(halves_of(word));
    }
    input.extend(message());
    v.push(recv(BusId::Blake2bChain, MU, input));
    let mut output = chain_head(1, true);
    let mut lanes: [Option<[BusValue; 2]>; 16] = Default::default();
    for g in 4..8 {
        let base = g_base(g);
        let [a, b, c, d] = g_lanes(g);
        lanes[a] = Some(halves_of(Word::Bytes(bytes_at(base + A2))));
        lanes[b] = Some(b2_halves(g));
        lanes[c] = Some(halves_of(Word::Bytes(bytes_at(base + C2))));
        lanes[d] = Some(halves_of(Word::Bytes(rotated(base + D2X, 2))));
    }
    for lane in lanes {
        output.extend(lane.expect("every lane is a diagonal G's output"));
    }
    output.extend(message());
    v.push(send(BusId::Blake2bChain, MU, output));
    debug_assert_eq!(v.len(), NUM_INTERACTIONS);
    v
}

// ---- the constraints ----

#[derive(Clone, Copy)]
pub struct Constraints;

impl ConstraintSet<F, E> for Constraints {
    /// `K (K − 1)(K − 2)`: the build's existing maximum.
    fn max_degree(&self) -> usize {
        3
    }

    fn eval<B: ConstraintBuilder<F, E>>(&self, b: &mut B) {
        let out = constraint_exprs(&*b);
        debug_assert_eq!(out.len(), NUM_CONSTRAINTS);
        for (id, e) in out.into_iter().enumerate() {
            b.emit_base(id, e);
        }
    }
}

/// The 132 constraints in emission order (module docs).
fn constraint_exprs<B: ConstraintBuilder<F, E>>(b: &B) -> Vec<B::Expr> {
    let mut out = Vec::with_capacity(NUM_CONSTRAINTS);
    let c = |k: u64| b.const_base(k);
    let m = |col: usize| b.main(0, col);
    // The half of the four byte columns at `bytes`.
    let half = |bytes: &[usize]| (0..4).fold(c(0), |acc, k| acc + c(1u64 << (8 * k)) * m(bytes[k]));
    let halves = |w: Word| match w {
        Word::Halves(col) => [m(col), m(col + 1)],
        Word::Bytes(bytes) => [half(&bytes[..4]), half(&bytes[4..])],
    };
    // The message word `SIGMA[j][slot]` selected by `E`, half `h`.
    let select = |slot: usize, h: usize| {
        (0..10).fold(c(0), |acc, j| {
            acc + m(E_ + j) * m(M + 2 * SIGMA[j][slot] + h)
        })
    };
    let two32 = 1u64 << 32;
    let bit = |x: B::Expr| x.clone() * (x - c(1));

    // MU and E bits; one E set exactly when MU.
    out.push(bit(m(MU)));
    let mut sum = c(0);
    for j in 0..10 {
        out.push(bit(m(E_ + j)));
        sum = sum + m(E_ + j);
    }
    out.push(sum - m(MU));

    for g in 0..8 {
        let base = g_base(g);
        let [a, bw, cw, _] = g_inputs(g);
        let x = [select(2 * g, 0), select(2 * g, 1)];
        let y = [select(2 * g + 1, 0), select(2 * g + 1, 1)];
        let a1 = halves(Word::Bytes(bytes_at(base + A1)));
        let a2 = halves(Word::Bytes(bytes_at(base + A2)));
        let c1 = halves(Word::Bytes(bytes_at(base + C1)));
        let c2 = halves(Word::Bytes(bytes_at(base + C2)));
        let d1 = halves(Word::Bytes(rotated(base + D1X, 4)));
        let b1 = halves(Word::Bytes(rotated(base + B1X, 3)));
        let d2 = halves(Word::Bytes(rotated(base + D2X, 2)));
        let k = |n: usize| m(base + K + n);

        // A three-addend sum `s = p + q + r`, carries `k0`, `k1` in {0, 1, 2}.
        let sum3 = |out: &mut Vec<B::Expr>,
                    [p_lo, p_hi]: [B::Expr; 2],
                    [q_lo, q_hi]: [B::Expr; 2],
                    [r_lo, r_hi]: [B::Expr; 2],
                    [s_lo, s_hi]: [B::Expr; 2],
                    k0: B::Expr,
                    k1: B::Expr| {
            out.push(p_lo + q_lo + r_lo - s_lo - c(two32) * k0.clone());
            out.push(p_hi + q_hi + r_hi + k0.clone() - s_hi - c(two32) * k1.clone());
            for kk in [k0, k1] {
                out.push(kk.clone() * (kk.clone() - c(1)) * (kk - c(2)));
            }
        };
        sum3(&mut out, halves(a), halves(bw), x, a1.clone(), k(0), k(1));
        sum3(&mut out, a1, b1, y, a2, k(2), k(3));

        // A two-addend sum `s = p + q` with `B = 2^32`, carries as
        // expressions: `u = p_lo + q_lo − s_lo` with `u (u − B) = 0`, so
        // `u = B·k0`, `k0 ∈ {0, 1}` (as integers `u` lies in `[−(B − 1),
        // 2B − 2]`, far inside the field, so a root is the integer); then
        // `w = p_hi + q_hi + u / B − s_hi` (`u / B = k0` exactly, `1 / B` the
        // field constant INV_2_32) with `w (w − B) = 0`, `w` in `[−(B − 1),
        // 2B − 1]` as an integer. Multiplying the second equation through by
        // `B` would be equivalent in the field, but the integer bound would
        // then have to be argued on representatives that pass `p`.
        let sum2 = |out: &mut Vec<B::Expr>,
                    [p_lo, p_hi]: [B::Expr; 2],
                    [q_lo, q_hi]: [B::Expr; 2],
                    [s_lo, s_hi]: [B::Expr; 2]| {
            let u = p_lo + q_lo - s_lo;
            out.push(u.clone() * (u.clone() - c(two32)));
            let w = p_hi + q_hi + c(INV_2_32) * u - s_hi;
            out.push(w.clone() * (w - c(two32)));
        };
        sum2(&mut out, halves(cw), d1, c1.clone());
        sum2(&mut out, c1, d2, c2);

        // The rotation by 63: TOP bits; a column-step G's B2 tied to b2.
        let (t0, t1) = (m(base + TOP), m(base + TOP + 1));
        out.push(bit(t0.clone()));
        out.push(bit(t1.clone()));
        if g < 4 {
            let [zx_lo, zx_hi] = halves(Word::Bytes(bytes_at(base + ZX)));
            let [b2_lo, b2_hi] = halves(Word::Bytes(bytes_at(base + B2)));
            out.push(c(2) * zx_lo - c(two32) * t0.clone() + t1.clone() - b2_lo);
            out.push(c(2) * zx_hi - c(two32) * t1 + t0 - b2_hi);
        }
    }
    out
}

/// The BLAKE2B_ROUND AIR.
pub fn air(
    options: &stark::proof::options::ProofOptions,
) -> crate::table_airs::ConcreteVmAir<Constraints> {
    stark::lookup::AirWithBuses::new(
        WIDTH,
        stark::lookup::AuxiliaryTraceBuildData {
            interactions: bus_interactions(),
        },
        options,
        1,
        Constraints,
    )
    .with_name(NAME)
}
