//! The sparse-byte form of the Keccak round ([`KeccakRndForm::Sparse`]).
//!
//! A byte `b` is held as `s(b) = Σ bitᵢ(b)·8ⁱ`: every base-8 digit is one bit ("clean"). Sums of up
//! to seven clean values keep every digit below 8, so no digit carries into the next, and a fixed
//! table that reads a sum digit by digit computes a bitwise function of its addends. Every value a
//! row sends on the sparse state bus is a fixed table's output (or the adapter's conversion of a
//! byte), so every state a row reads is clean; nothing else keeps a non-clean value out.
//!
//! One round a row, 956 columns, one equation (μ is a bit), 491 interactions, all weighted by μ:
//! the state in and out on [`BusId::SparseState`], the sparse round constant on
//! [`BusId::KeccakRcSparse`], and 488 local lookups into the group's LOCAL_SPARSE table:
//!
//! * θ parity, 80: for each column `x` and byte `z`, `S = Σ_y s(A[x][y][z])` has digits 0…5. A
//!   witness `H` and `L = S − 8⁴·H` are both looked up in the 12-bit parity dictionary, so both are
//!   below 8⁴ and the split is the integer one. The lookups return the digit parities `P_lo`,
//!   `P_hi` (so `s(C[x][z]) = P_lo + 8⁴·P_hi`) and the top bit `T` of `C[x][z]`.
//! * θ, ρ, 200: the key `s(A) + s(C[x−1]) + s(rot₁ C[x+1])` has digits 0…3; the θ dictionary
//!   returns its parity `U = s(A'[x][y][z])` and, for the lane's shift `k = ρ mod 8`, the top `k`
//!   digits `h` of `U`. Each shift has its own tag. The rotated byte is `8ᵏ(U − 8^(8−k)·h) +
//!   h_prev`, linear in the row, with the whole-byte part of ρ and π applied by column indices.
//! * χ, 200: for clean `a`, `b`, `c` the key `3·s(255) − 2a + b − c` has digits 0…4, and the fixed
//!   map `[0, 1, 1, 0, 0]` on a digit is `a ⊕ (¬b ∧ c)`.
//! * ι, 8: `s(χ[0][0][z]) + s(RC[z])` normalized by the θ dictionary's shift-0 tag.
//!
//! The adapter (KECCAK_ADAPT, one row a permutation) bridges the byte-form messages KECCAK_W
//! sends and receives on [`BusId::Keccak`] to the sparse chain, with 400 local conversions
//! `(b, s(b))`.
//!
//! Every tuple shape on one bus has the same length and, where a bus holds several shapes, its
//! own constant tag as the first element: the bus fingerprint does not bind a tuple's length.

use executor::vm::instruction::execution::{KECCAK_RC, KECCAK_RHO, keccak_f1600};
use stark::constraints::builder::{ConstraintBuilder, ConstraintSet};
use stark::lookup::{BusInteraction, BusValue, LinearTerm, Multiplicity, Packing};
use stark::trace::TraceTable;

use super::gpack::{TraceForm, WidthHint, generate_main};
use super::keccak_rnd::KeccakRoundOperation;
use super::types::{BusId, FE, GoldilocksExtension, GoldilocksField, VmTable};

// =========================================================================
// The sparse encoding
// =========================================================================

/// `s(b)`: bit `i` of `b` at bit `3i`.
pub const fn sparse(b: u8) -> u64 {
    let mut s = 0u64;
    let mut i = 0;
    while i < 8 {
        s |= (((b >> i) & 1) as u64) << (3 * i);
        i += 1;
    }
    s
}

/// The byte a clean sparse value encodes (`None` if a digit is not 0 or 1, or the value has more
/// than eight digits).
pub const fn dense(s: u64) -> Option<u8> {
    if s & !0o11111111 != 0 {
        return None;
    }
    let mut b = 0u8;
    let mut i = 0;
    while i < 8 {
        b |= (((s >> (3 * i)) & 1) as u8) << i;
        i += 1;
    }
    Some(b)
}

/// `s(255)`: every digit one.
pub const SPARSE_FF: u64 = sparse(255);

/// `8⁴`: the parity split's radix.
const R4: u64 = 1 << 12;
/// `8⁸`: one place past a byte.
const R8: u64 = 1 << 24;

/// The χ digit map on `3 − 2a + b − c`.
const CHI_MAP: [u64; 5] = [0, 1, 1, 0, 0];

/// ρ's offset for lane `(x, y)`: whole bytes and the bit shift `k` within a byte.
#[inline]
pub fn rho_parts(x: usize, y: usize) -> (usize, usize) {
    let r = KECCAK_RHO[x][y] as usize;
    (r / 8, r % 8)
}

// =========================================================================
// Tags of the tuple shapes sharing a bus
// =========================================================================

/// [`BusId::LocalSparseParity`]'s two shapes: `(0, L, P, 0)` and `(1, H, P, T)`.
pub const PARITY_TAG_LO: u64 = 0;
pub const PARITY_TAG_HI: u64 = 1;
// [`BusId::LocalSparseTheta`]'s eight shapes: `(k, key, U, h_k)`, `h_0 = 0`, tag = the shift `k`.

// =========================================================================
// KECCAK_RND, sparse form: columns
// =========================================================================

pub mod cols {
    use super::rho_parts;

    pub const TIMESTAMP_0: usize = 0;
    pub const TIMESTAMP_1: usize = 1;
    pub const ROUND: usize = 2;
    pub const MU: usize = 3;
    /// `s(A[x][y][z])`, 200.
    pub const START: usize = 4;
    /// The parity sums' high halves `H[x][z]`, 40.
    pub const PAR_H: usize = START + 200;
    /// `P_lo[x][z]`, 40.
    pub const PAR_LO: usize = PAR_H + 40;
    /// `P_hi[x][z]`, 40.
    pub const PAR_HI: usize = PAR_LO + 40;
    /// The top bit of `C[x][z]`, 40.
    pub const PAR_TOP: usize = PAR_HI + 40;
    /// `U = s(A'[x][y][z])`, θ's output, 200.
    pub const THETA: usize = PAR_TOP + 40;
    /// The top-`k` fragments `h[x][y][z]` of the 22 lanes whose ρ shift is not whole bytes, 176.
    pub const FRAG: usize = THETA + 200;
    /// `s(χ[x][y][z])`, before ι, 200.
    pub const CHI: usize = FRAG + 176;
    /// `s(RC[z])`, 8.
    pub const RC: usize = CHI + 200;
    /// `s(ι[z])`, lane `(0, 0)` after ι, 8.
    pub const IOTA: usize = RC + 8;
    pub const NUM_COLUMNS: usize = IOTA + 8; // 956

    #[inline]
    pub const fn lane(x: usize, y: usize) -> usize {
        x + 5 * y
    }
    #[inline]
    pub const fn start(x: usize, y: usize, z: usize) -> usize {
        START + lane(x, y) * 8 + z
    }
    #[inline]
    pub const fn par_h(x: usize, z: usize) -> usize {
        PAR_H + x * 8 + z
    }
    #[inline]
    pub const fn par_lo(x: usize, z: usize) -> usize {
        PAR_LO + x * 8 + z
    }
    #[inline]
    pub const fn par_hi(x: usize, z: usize) -> usize {
        PAR_HI + x * 8 + z
    }
    #[inline]
    pub const fn par_top(x: usize, z: usize) -> usize {
        PAR_TOP + x * 8 + z
    }
    #[inline]
    pub const fn theta(x: usize, y: usize, z: usize) -> usize {
        THETA + lane(x, y) * 8 + z
    }
    /// The fragment column of lane `(x, y)` byte `z`; `None` for a whole-byte shift.
    pub fn frag(x: usize, y: usize, z: usize) -> Option<usize> {
        if rho_parts(x, y).1 == 0 {
            return None;
        }
        let slot = (0..lane(x, y))
            .filter(|&l| rho_parts(l % 5, l / 5).1 != 0)
            .count();
        Some(FRAG + slot * 8 + z)
    }
    #[inline]
    pub const fn chi(x: usize, y: usize, z: usize) -> usize {
        CHI + lane(x, y) * 8 + z
    }
}

// =========================================================================
// KECCAK_RND, sparse form: fill
// =========================================================================

#[inline]
fn byte_of(v: u64, z: usize) -> u8 {
    (v >> (8 * z)) as u8
}

/// One round's values: the dense lanes at each step, from which every column and every lookup
/// key follows.
struct Round {
    start: [u64; 25],
    c: [u64; 5],
    theta: [u64; 25],
    pi: [u64; 25],
    chi: [u64; 25],
    out: [u64; 25],
}

impl Round {
    fn of(state: &[u64; 25], round: usize) -> Self {
        let start = *state;
        let mut c = [0u64; 5];
        for (x, cx) in c.iter_mut().enumerate() {
            *cx = (0..5).fold(0, |acc, y| acc ^ start[x + 5 * y]);
        }
        let mut theta = [0u64; 25];
        for x in 0..5 {
            let d = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
            for y in 0..5 {
                theta[x + 5 * y] = start[x + 5 * y] ^ d;
            }
        }
        let mut pi = [0u64; 25];
        for x in 0..5 {
            for y in 0..5 {
                pi[y + 5 * ((2 * x + 3 * y) % 5)] = theta[x + 5 * y].rotate_left(KECCAK_RHO[x][y]);
            }
        }
        let mut chi = [0u64; 25];
        for x in 0..5 {
            for y in 0..5 {
                chi[x + 5 * y] =
                    pi[x + 5 * y] ^ (!pi[(x + 1) % 5 + 5 * y] & pi[(x + 2) % 5 + 5 * y]);
            }
        }
        let mut out = chi;
        out[0] ^= KECCAK_RC[round];
        Self {
            start,
            c,
            theta,
            pi,
            chi,
            out,
        }
    }

    /// The parity sum `Σ_y s(A[x][y][z])`.
    fn parity_sum(&self, x: usize, z: usize) -> u64 {
        (0..5)
            .map(|y| sparse(byte_of(self.start[x + 5 * y], z)))
            .sum()
    }
}

/// One op's 24 rows, from row `first_row` on.
#[allow(clippy::needless_range_loop)]
fn fill_op<T: VmTable>(table: &mut T, op: &KeccakRoundOperation, first_row: usize) {
    let mut state = op.input;
    for round in 0..24 {
        let row = first_row + round;
        let r = Round::of(&state, round);
        table.set_dword_wl(row, cols::TIMESTAMP_0, op.timestamp);
        table.set_u64(row, cols::ROUND, round as u64);
        table.set_fe(row, cols::MU, FE::one());
        for x in 0..5 {
            for z in 0..8 {
                let sum = r.parity_sum(x, z);
                let cz = byte_of(r.c[x], z);
                table.set_u64(row, cols::par_h(x, z), sum >> 12);
                table.set_u64(row, cols::par_lo(x, z), sparse(cz) & (R4 - 1));
                table.set_u64(row, cols::par_hi(x, z), sparse(cz) >> 12);
                table.set_u64(row, cols::par_top(x, z), u64::from(cz >> 7));
            }
            for y in 0..5 {
                let (_, k) = rho_parts(x, y);
                for z in 0..8 {
                    let a = byte_of(r.start[x + 5 * y], z);
                    let t = byte_of(r.theta[x + 5 * y], z);
                    table.set_u64(row, cols::start(x, y, z), sparse(a));
                    table.set_u64(row, cols::theta(x, y, z), sparse(t));
                    if let Some(col) = cols::frag(x, y, z) {
                        table.set_u64(row, col, sparse(t >> (8 - k)));
                    }
                    table.set_u64(
                        row,
                        cols::chi(x, y, z),
                        sparse(byte_of(r.chi[x + 5 * y], z)),
                    );
                }
            }
        }
        for z in 0..8 {
            table.set_u64(row, cols::RC + z, sparse(byte_of(KECCAK_RC[round], z)));
            table.set_u64(row, cols::IOTA + z, sparse(byte_of(r.out[0], z)));
        }
        state = r.out;
    }
}

/// The sparse KECCAK_RND widths needed so far in this process (`tables::gpack`).
static WIDTHS: WidthHint = WidthHint::new();

/// Rows `skip..skip + rows` of the sparse round table `ops` make (24 rows an op, zero past the
/// last), in `form`.
pub fn generate_rows_as(
    ops: &[KeccakRoundOperation],
    skip: usize,
    rows: usize,
    form: TraceForm,
) -> TraceTable<GoldilocksField, GoldilocksExtension> {
    // A test's wrong round rows: the table's first rows, built wide, tampered, then packed as
    // asked.
    #[cfg(test)]
    if skip == 0
        && let Some(fault::SparseFault::Round(row, tamper)) = fault::get()
    {
        let mut table = generate_rows_honest(ops, skip, rows, TraceForm::Wide);
        fault::tamper_row(&mut table, row, tamper);
        if matches!(form, TraceForm::Narrow) {
            table.pack_main_narrow();
        }
        return table;
    }
    generate_rows_honest(ops, skip, rows, form)
}

/// A test's wrong witness for the sparse tables, for the verifier to refuse: set for the whole
/// process (the block tests that use it run one at a time).
#[cfg(test)]
pub(crate) mod fault {
    use super::*;

    #[derive(Clone, Copy, Debug)]
    pub(crate) enum SparseFault {
        /// The round table's row (of the table holding row 0) rewritten by the function.
        Round(usize, fn(&mut [u64])),
        /// The adapter's row rewritten by the function.
        Adapt(usize, fn(&mut [u64])),
        /// Every LOCAL_SPARSE table's counts rewritten by the function.
        Counts(fn(&mut SparseCounts)),
    }

    static FAULT: std::sync::Mutex<Option<SparseFault>> = std::sync::Mutex::new(None);

    pub(crate) fn set(fault: Option<SparseFault>) {
        *FAULT.lock().unwrap_or_else(|e| e.into_inner()) = fault;
    }

    pub(crate) fn get() -> Option<SparseFault> {
        *FAULT.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Row `row` of a wide table read as words, rewritten by `tamper`, written back.
    pub(crate) fn tamper_row(
        table: &mut TraceTable<GoldilocksField, GoldilocksExtension>,
        row: usize,
        tamper: fn(&mut [u64]),
    ) {
        let mut words: Vec<u64> = table
            .main_table
            .get_row(row)
            .iter()
            .map(|v| v.canonical_u64())
            .collect();
        tamper(&mut words);
        for (col, w) in words.into_iter().enumerate() {
            table.main_table.set_fe(row, col, FE::from(w));
        }
    }
}

fn generate_rows_honest(
    ops: &[KeccakRoundOperation],
    skip: usize,
    rows: usize,
    form: TraceForm,
) -> TraceTable<GoldilocksField, GoldilocksExtension> {
    generate_main!(form, &WIDTHS, rows, cols::NUM_COLUMNS, |table| {
        for (op_idx, op) in ops.iter().enumerate() {
            let first = op_idx * 24;
            if first + 24 <= skip || first >= skip + rows {
                continue;
            }
            if first >= skip && first + 24 <= skip + rows {
                fill_op(table, op, first - skip);
            } else {
                let mut scratch = TraceTable::<GoldilocksField, GoldilocksExtension>::new_main(
                    crate::tables::types::zeroed_fe_vec(24 * cols::NUM_COLUMNS),
                    cols::NUM_COLUMNS,
                    1,
                );
                fill_op(&mut scratch.main_table, op, 0);
                for round in 0..24 {
                    let row = first + round;
                    if row >= skip && row < skip + rows {
                        for col in 0..cols::NUM_COLUMNS {
                            table.set_fe(row - skip, col, *scratch.main_table.get(round, col));
                        }
                    }
                }
            }
        }
    })
}

// =========================================================================
// KECCAK_RND, sparse form: interactions
// =========================================================================

fn direct(column: usize) -> BusValue {
    BusValue::Packed {
        start_column: column,
        packing: Packing::Direct,
    }
}

fn term(coefficient: i64, column: usize) -> LinearTerm {
    LinearTerm::Column {
        coefficient,
        column,
    }
}

/// `s(C[x][z])` as terms.
fn c_terms(x: usize, z: usize) -> Vec<LinearTerm> {
    vec![
        term(1, cols::par_lo(x, z)),
        term(R4 as i64, cols::par_hi(x, z)),
    ]
}

/// `s(rot₁ C[x][z])`: `8·s(C[x][z]) − 8⁸·T[x][z] + T[x][z − 1]`.
fn rot1_c_terms(x: usize, z: usize) -> Vec<LinearTerm> {
    vec![
        term(8, cols::par_lo(x, z)),
        term(8 * R4 as i64, cols::par_hi(x, z)),
        term(-(R8 as i64), cols::par_top(x, z)),
        term(1, cols::par_top(x, (z + 7) % 8)),
    ]
}

/// The ρ-rotated byte at position `z` of lane `(x, y)`, before π, as terms.
fn rho_terms(x: usize, y: usize, z: usize) -> Vec<LinearTerm> {
    let (q, k) = rho_parts(x, y);
    let src = (z + 8 - q) % 8;
    if k == 0 {
        return vec![term(1, cols::theta(x, y, src))];
    }
    let prev = (src + 7) % 8;
    vec![
        term(1 << (3 * k), cols::theta(x, y, src)),
        term(-(R8 as i64), cols::frag(x, y, src).expect("a shift")),
        term(1, cols::frag(x, y, prev).expect("a shift")),
    ]
}

/// `s(π[x][y][z])`: π takes lane `((x + 3y) mod 5, x)` after ρ.
fn pi_terms(x: usize, y: usize, z: usize) -> Vec<LinearTerm> {
    rho_terms((x + 3 * y) % 5, x, z)
}

fn scaled(terms: Vec<LinearTerm>, by: i64) -> impl Iterator<Item = LinearTerm> {
    terms.into_iter().map(move |t| match t {
        LinearTerm::Column {
            coefficient,
            column,
        } => LinearTerm::Column {
            coefficient: coefficient * by,
            column,
        },
        LinearTerm::Constant(c) => LinearTerm::Constant(c * by),
        other => other,
    })
}

/// The state message of a row: `(T₀, T₁, round, 200 values)`, x major, then y, then byte.
fn state_message(round: BusValue, byte: impl Fn(usize, usize, usize) -> usize) -> Vec<BusValue> {
    let mut values = vec![direct(cols::TIMESTAMP_0), direct(cols::TIMESTAMP_1), round];
    for x in 0..5 {
        for y in 0..5 {
            for z in 0..8 {
                values.push(direct(byte(x, y, z)));
            }
        }
    }
    values
}

/// The sparse round's 491 interactions.
pub fn round_bus_interactions() -> Vec<BusInteraction> {
    let mu = || Multiplicity::Column(cols::MU);
    let mut out = Vec::with_capacity(491);
    // State in and out.
    out.push(BusInteraction::receiver(
        BusId::SparseState,
        mu(),
        state_message(direct(cols::ROUND), cols::start),
    ));
    out.push(BusInteraction::sender(
        BusId::SparseState,
        mu(),
        state_message(
            BusValue::linear(vec![term(1, cols::ROUND), LinearTerm::Constant(1)]),
            |x, y, z| {
                if x == 0 && y == 0 {
                    cols::IOTA + z
                } else {
                    cols::chi(x, y, z)
                }
            },
        ),
    ));
    // The round constant.
    let mut rc = vec![direct(cols::ROUND)];
    rc.extend((0..8).map(|z| direct(cols::RC + z)));
    out.push(BusInteraction::sender(BusId::KeccakRcSparse, mu(), rc));
    // θ parity: (0, S − 8⁴H, P_lo, 0) and (1, H, P_hi, T).
    for x in 0..5 {
        for z in 0..8 {
            let mut low: Vec<LinearTerm> = (0..5).map(|y| term(1, cols::start(x, y, z))).collect();
            low.push(term(-(R4 as i64), cols::par_h(x, z)));
            out.push(BusInteraction::sender(
                BusId::LocalSparseParity,
                mu(),
                vec![
                    BusValue::constant(PARITY_TAG_LO),
                    BusValue::linear(low),
                    direct(cols::par_lo(x, z)),
                    BusValue::constant(0),
                ],
            ));
            out.push(BusInteraction::sender(
                BusId::LocalSparseParity,
                mu(),
                vec![
                    BusValue::constant(PARITY_TAG_HI),
                    direct(cols::par_h(x, z)),
                    direct(cols::par_hi(x, z)),
                    direct(cols::par_top(x, z)),
                ],
            ));
        }
    }
    // θ and ρ: (k, s(A) + s(C[x−1]) + s(rot₁ C[x+1]), U, h).
    for x in 0..5 {
        for y in 0..5 {
            let (_, k) = rho_parts(x, y);
            for z in 0..8 {
                let mut key = vec![term(1, cols::start(x, y, z))];
                key.extend(c_terms((x + 4) % 5, z));
                key.extend(rot1_c_terms((x + 1) % 5, z));
                let h = match cols::frag(x, y, z) {
                    Some(col) => direct(col),
                    None => BusValue::constant(0),
                };
                out.push(BusInteraction::sender(
                    BusId::LocalSparseTheta,
                    mu(),
                    vec![
                        BusValue::constant(k as u64),
                        BusValue::linear(key),
                        direct(cols::theta(x, y, z)),
                        h,
                    ],
                ));
            }
        }
    }
    // χ: (3·s(255) − 2a + b − c, s(χ)).
    for x in 0..5 {
        for y in 0..5 {
            for z in 0..8 {
                let mut key = vec![LinearTerm::Constant(3 * SPARSE_FF as i64)];
                key.extend(scaled(pi_terms(x, y, z), -2));
                key.extend(pi_terms((x + 1) % 5, y, z));
                key.extend(scaled(pi_terms((x + 2) % 5, y, z), -1));
                out.push(BusInteraction::sender(
                    BusId::LocalSparseChi,
                    mu(),
                    vec![BusValue::linear(key), direct(cols::chi(x, y, z))],
                ));
            }
        }
    }
    // ι: (0, s(χ[0][0][z]) + s(RC[z]), s(ι[z]), 0).
    for z in 0..8 {
        out.push(BusInteraction::sender(
            BusId::LocalSparseTheta,
            mu(),
            vec![
                BusValue::constant(0),
                BusValue::linear(vec![term(1, cols::chi(0, 0, z)), term(1, cols::RC + z)]),
                direct(cols::IOTA + z),
                BusValue::constant(0),
            ],
        ));
    }
    out
}

/// μ is a bit: every interaction of a sparse table is weighted by μ, so μ = 2 would double a
/// row's sends and μ = −1 turn them into receives.
#[derive(Clone, Copy)]
pub struct MuIsBit(pub usize);

impl ConstraintSet<GoldilocksField, GoldilocksExtension> for MuIsBit {
    fn max_degree(&self) -> usize {
        2
    }

    fn eval<B: ConstraintBuilder<GoldilocksField, GoldilocksExtension>>(&self, b: &mut B) {
        let mu = b.main(0, self.0);
        let one = b.one();
        b.emit_base(0, mu.clone() * (one - mu));
    }
}

// =========================================================================
// KECCAK_ADAPT: the byte state to the sparse chain and back, one row a permutation
// =========================================================================

pub mod adapt_cols {
    pub const TIMESTAMP_0: usize = 0;
    pub const TIMESTAMP_1: usize = 1;
    pub const MU: usize = 2;
    pub const BYTE_IN: usize = 3;
    pub const SPARSE_IN: usize = BYTE_IN + 200;
    pub const SPARSE_OUT: usize = SPARSE_IN + 200;
    pub const BYTE_OUT: usize = SPARSE_OUT + 200;
    pub const NUM_COLUMNS: usize = BYTE_OUT + 200; // 803

    /// Byte `z` of lane `(x, y)` in a 200-column block from `base`.
    #[inline]
    pub const fn at(base: usize, x: usize, y: usize, z: usize) -> usize {
        base + (x + 5 * y) * 8 + z
    }
}

/// The table's name.
pub const ADAPT_NAME: &str = "KECCAK_ADAPT";

/// The adapter's 404 interactions: the byte state in at round 0 and out at round 24 on
/// [`BusId::Keccak`] (as the byte round table speaks to KECCAK_W), the sparse state out at round
/// 0 and in at round 24 on [`BusId::SparseState`], and the 400 conversions.
pub fn adapt_bus_interactions() -> Vec<BusInteraction> {
    use adapt_cols as c;
    let mu = || Multiplicity::Column(c::MU);
    let message = |round: u64, base: usize| {
        let mut values = vec![
            direct(c::TIMESTAMP_0),
            direct(c::TIMESTAMP_1),
            BusValue::constant(round),
        ];
        for x in 0..5 {
            for y in 0..5 {
                for z in 0..8 {
                    values.push(direct(c::at(base, x, y, z)));
                }
            }
        }
        values
    };
    let mut out = vec![
        BusInteraction::receiver(BusId::Keccak, mu(), message(0, c::BYTE_IN)),
        BusInteraction::sender(BusId::Keccak, mu(), message(24, c::BYTE_OUT)),
        BusInteraction::sender(BusId::SparseState, mu(), message(0, c::SPARSE_IN)),
        BusInteraction::receiver(BusId::SparseState, mu(), message(24, c::SPARSE_OUT)),
    ];
    for (byte, sparse) in [(c::BYTE_IN, c::SPARSE_IN), (c::BYTE_OUT, c::SPARSE_OUT)] {
        for i in 0..200 {
            out.push(BusInteraction::sender(
                BusId::LocalSparseConv,
                mu(),
                vec![direct(byte + i), direct(sparse + i)],
            ));
        }
    }
    out
}

/// The adapter's rows for `ops`, one an op, zero past the last, `rows` rows.
#[allow(clippy::needless_range_loop)]
pub fn generate_adapt_trace(
    ops: &[KeccakRoundOperation],
    rows: usize,
) -> TraceTable<GoldilocksField, GoldilocksExtension> {
    use adapt_cols as c;
    let mut trace = TraceTable::new_main(
        crate::tables::types::zeroed_fe_vec(rows * c::NUM_COLUMNS),
        c::NUM_COLUMNS,
        1,
    );
    let table = &mut trace.main_table;
    for (row, op) in ops.iter().enumerate().take(rows) {
        let mut output = op.input;
        keccak_f1600(&mut output);
        table.set_dword_wl(row, c::TIMESTAMP_0, op.timestamp);
        table.set_fe(row, c::MU, FE::one());
        for lane in 0..25 {
            for z in 0..8 {
                let i = lane * 8 + z;
                let (bi, bo) = (byte_of(op.input[lane], z), byte_of(output[lane], z));
                table.set_u64(row, c::BYTE_IN + i, u64::from(bi));
                table.set_u64(row, c::SPARSE_IN + i, sparse(bi));
                table.set_u64(row, c::SPARSE_OUT + i, sparse(bo));
                table.set_u64(row, c::BYTE_OUT + i, u64::from(bo));
            }
        }
    }
    #[cfg(test)]
    if let Some(fault::SparseFault::Adapt(row, tamper)) = fault::get() {
        fault::tamper_row(&mut trace, row, tamper);
    }
    trace
}

/// The adapter's rows for `ops`: `max(4, next_pow2(ops))`.
pub fn adapt_rows(ops: usize) -> usize {
    ops.next_power_of_two().max(4)
}

// =========================================================================
// KECCAK_RC under the sparse form: the round constants' bytes sparse, on their own bus
// =========================================================================

/// The sparse constant table's row `round`: rows 24 to 31 copy row 0, so every row is a true
/// `(round, constant)` pair.
pub fn rc_row(round: usize) -> [u64; 9] {
    let round = if round < 24 { round } else { 0 };
    let mut row = [round as u64; 9];
    for (z, v) in row[1..].iter_mut().enumerate() {
        *v = sparse(byte_of(KECCAK_RC[round], z));
    }
    row
}

/// The sparse constant table's fixed columns (`keccak_rc`'s nine, 32 rows).
pub fn rc_preprocessed_columns() -> Vec<Vec<FE>> {
    let n = super::keccak_rc::NUM_ROWS;
    (0..super::keccak_rc::NUM_PRECOMPUTED_COLS)
        .map(|c| (0..n).map(|r| FE::from(rc_row(r)[c])).collect())
        .collect()
}

/// The sparse constant table's receiver: `keccak_rc`'s on [`BusId::KeccakRcSparse`].
pub fn rc_bus_interactions() -> Vec<BusInteraction> {
    super::keccak_rc::bus_interactions()
        .into_iter()
        .map(|mut i| {
            i.bus_id = BusId::KeccakRcSparse as u64;
            i
        })
        .collect()
}

/// The sparse constant table's trace: its fixed rows and `ops` lookups of each real round.
pub fn generate_rc_trace(ops: usize) -> TraceTable<GoldilocksField, GoldilocksExtension> {
    use super::keccak_rc::{NUM_REAL_ROWS, NUM_ROWS, cols as c};
    let mut trace = TraceTable::new_main(
        crate::tables::types::zeroed_fe_vec(NUM_ROWS * c::NUM_COLUMNS),
        c::NUM_COLUMNS,
        1,
    );
    for r in 0..NUM_ROWS {
        for (col, v) in rc_row(r).iter().enumerate() {
            trace.main_table.set_u64(r, col, *v);
        }
        if r < NUM_REAL_ROWS {
            trace.main_table.set_u64(r, c::MU, ops as u64);
        }
    }
    trace
}

// =========================================================================
// LOCAL_SPARSE: the four dictionaries side by side, 2^20 rows
// =========================================================================

/// The table's height, in variables: the χ dictionary's.
pub const DICT_LOG_ROWS: usize = 20;
pub const DICT_ROWS: usize = 1 << DICT_LOG_ROWS;
/// The θ dictionary's rows: eight 2-bit digits. Its columns repeat with this period.
pub const THETA_ROWS: usize = 1 << 16;
/// The parity dictionary's rows: four 3-bit digits.
pub const PARITY_ROWS: usize = 1 << 12;
/// The converter's rows: every byte.
pub const CONV_ROWS: usize = 256;

/// The table's name prefix.
pub const DICT_NAME: &str = "LOCAL_SPARSE";

pub mod dict_cols {
    pub const CHI_KEY: usize = 0;
    pub const CHI_OUT: usize = 1;
    pub const TH_KEY: usize = 2;
    pub const TH_U: usize = 3;
    /// `TH_H + k − 1`: the top `k` digits of `U`, `k` in 1..8.
    pub const TH_H: usize = 4;
    pub const PAR_KEY: usize = TH_H + 7; // 11
    pub const PAR_P: usize = PAR_KEY + 1;
    pub const PAR_T: usize = PAR_P + 1;
    pub const CONV_BYTE: usize = PAR_T + 1; // 14
    pub const CONV_SPARSE: usize = CONV_BYTE + 1;
    pub const NUM_PRECOMPUTED: usize = CONV_SPARSE + 1; // 16
    pub const MU_CHI: usize = NUM_PRECOMPUTED;
    /// `MU_TH + k`: the θ dictionary's lookups with tag `k`.
    pub const MU_TH: usize = MU_CHI + 1;
    pub const MU_PAR_LO: usize = MU_TH + 8;
    pub const MU_PAR_HI: usize = MU_PAR_LO + 1;
    pub const MU_CONV: usize = MU_PAR_HI + 1;
    pub const NUM_COLUMNS: usize = MU_CONV + 1; // 28
}

/// The χ dictionary's eight digits at row `r`: four 5-bit fields, each two radix-5 digits; codes
/// 25 to 31 repeat the zero pair.
pub fn chi_digits(r: usize) -> [u64; 8] {
    let mut d = [0u64; 8];
    for f in 0..4 {
        let code = ((r >> (5 * f)) & 31) as u64;
        if code < 25 {
            d[2 * f] = code % 5;
            d[2 * f + 1] = code / 5;
        }
    }
    d
}

/// The χ dictionary's row of a key with digits 0…4 (`None` past that range).
pub fn chi_row_of(key: u64) -> Option<usize> {
    if key >> 24 != 0 {
        return None;
    }
    let mut r = 0usize;
    for f in 0..4 {
        let lo = (key >> (6 * f)) & 7;
        let hi = (key >> (6 * f + 3)) & 7;
        if lo > 4 || hi > 4 {
            return None;
        }
        r |= ((lo + 5 * hi) as usize) << (5 * f);
    }
    Some(r)
}

/// The θ dictionary's row of a key with digits 0…3 (`None` past that range).
pub fn theta_row_of(key: u64) -> Option<usize> {
    if key >> 24 != 0 {
        return None;
    }
    let mut r = 0usize;
    for i in 0..8 {
        let d = (key >> (3 * i)) & 7;
        if d > 3 {
            return None;
        }
        r |= (d as usize) << (2 * i);
    }
    Some(r)
}

fn digits_value(d: impl Iterator<Item = u64>) -> u64 {
    d.enumerate().map(|(i, v)| v << (3 * i)).sum()
}

/// Row `r`'s sixteen fixed values.
pub fn dict_row(r: usize) -> [u64; dict_cols::NUM_PRECOMPUTED] {
    use dict_cols as c;
    let mut v = [0u64; c::NUM_PRECOMPUTED];
    let chi = chi_digits(r);
    v[c::CHI_KEY] = digits_value(chi.iter().copied());
    v[c::CHI_OUT] = digits_value(chi.iter().map(|&d| CHI_MAP[d as usize]));
    let t = r % THETA_ROWS;
    let td = (0..8).map(|i| ((t >> (2 * i)) & 3) as u64);
    v[c::TH_KEY] = digits_value(td.clone());
    let u = digits_value(td.map(|d| d & 1));
    v[c::TH_U] = u;
    for k in 1..8 {
        v[c::TH_H + k - 1] = u >> (3 * (8 - k));
    }
    let p = (r % PARITY_ROWS) as u64;
    v[c::PAR_KEY] = p;
    v[c::PAR_P] = p & 0o1111;
    v[c::PAR_T] = (p >> 9) & 1;
    let b = (r % CONV_ROWS) as u8;
    v[c::CONV_BYTE] = u64::from(b);
    v[c::CONV_SPARSE] = sparse(b);
    v
}

/// The sixteen fixed columns, by row.
pub fn dict_preprocessed_columns() -> Vec<Vec<FE>> {
    use rayon::prelude::*;
    let rows: Vec<[u64; dict_cols::NUM_PRECOMPUTED]> =
        (0..DICT_ROWS).into_par_iter().map(dict_row).collect();
    (0..dict_cols::NUM_PRECOMPUTED)
        .into_par_iter()
        .map(|c| rows.iter().map(|row| FE::from(row[c])).collect())
        .collect()
}

/// The dictionary table's twelve receivers.
pub fn dict_bus_interactions() -> Vec<BusInteraction> {
    use dict_cols as c;
    let mut out = vec![BusInteraction::receiver(
        BusId::LocalSparseChi,
        Multiplicity::Column(c::MU_CHI),
        vec![direct(c::CHI_KEY), direct(c::CHI_OUT)],
    )];
    for k in 0..8 {
        out.push(BusInteraction::receiver(
            BusId::LocalSparseTheta,
            Multiplicity::Column(c::MU_TH + k),
            vec![
                BusValue::constant(k as u64),
                direct(c::TH_KEY),
                direct(c::TH_U),
                if k == 0 {
                    BusValue::constant(0)
                } else {
                    direct(c::TH_H + k - 1)
                },
            ],
        ));
    }
    out.push(BusInteraction::receiver(
        BusId::LocalSparseParity,
        Multiplicity::Column(c::MU_PAR_LO),
        vec![
            BusValue::constant(PARITY_TAG_LO),
            direct(c::PAR_KEY),
            direct(c::PAR_P),
            BusValue::constant(0),
        ],
    ));
    out.push(BusInteraction::receiver(
        BusId::LocalSparseParity,
        Multiplicity::Column(c::MU_PAR_HI),
        vec![
            BusValue::constant(PARITY_TAG_HI),
            direct(c::PAR_KEY),
            direct(c::PAR_P),
            direct(c::PAR_T),
        ],
    ));
    out.push(BusInteraction::receiver(
        BusId::LocalSparseConv,
        Multiplicity::Column(c::MU_CONV),
        vec![direct(c::CONV_BYTE), direct(c::CONV_SPARSE)],
    ));
    out
}

// =========================================================================
// Counts
// =========================================================================

/// A group's sparse local multiplicities, each at its dictionary's first period.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SparseCounts {
    pub chi: Vec<u32>,
    pub theta: [Vec<u32>; 8],
    pub parity_lo: Vec<u32>,
    pub parity_hi: Vec<u32>,
    pub conv: Vec<u32>,
}

impl Default for SparseCounts {
    fn default() -> Self {
        Self {
            chi: vec![0; DICT_ROWS],
            theta: std::array::from_fn(|_| vec![0; THETA_ROWS]),
            parity_lo: vec![0; PARITY_ROWS],
            parity_hi: vec![0; PARITY_ROWS],
            conv: vec![0; CONV_ROWS],
        }
    }
}

const OVERFLOW: &str = "a LOCAL_SPARSE multiplicity overflows u32";

fn bump(column: &mut [u32], row: usize, n: u32) -> Result<(), String> {
    column[row] = column[row].checked_add(n).ok_or(OVERFLOW)?;
    Ok(())
}

impl SparseCounts {
    fn columns(&self) -> Vec<&Vec<u32>> {
        let mut v = vec![&self.chi];
        v.extend(self.theta.iter());
        v.extend([&self.parity_lo, &self.parity_hi, &self.conv]);
        v
    }

    fn columns_mut(&mut self) -> Vec<&mut Vec<u32>> {
        let mut v = vec![&mut self.chi];
        v.extend(self.theta.iter_mut());
        v.push(&mut self.parity_lo);
        v.push(&mut self.parity_hi);
        v.push(&mut self.conv);
        v
    }

    /// The count columns in the receivers' order, each at its dictionary's first period.
    pub fn count_vecs(&self) -> Vec<&Vec<u32>> {
        self.columns()
    }

    /// Another sender's counts added in.
    pub fn add(&mut self, other: &Self) -> Result<(), String> {
        for (mine, theirs) in self.columns_mut().into_iter().zip(other.columns()) {
            for (m, t) in mine.iter_mut().zip(theirs) {
                *m = m.checked_add(*t).ok_or(OVERFLOW)?;
            }
        }
        Ok(())
    }

    /// Whether nothing was counted.
    pub fn is_empty(&self) -> bool {
        self.columns().iter().all(|c| c.iter().all(|&m| m == 0))
    }

    /// The counts in the receivers' order ([`dict_bus_interactions`]), each a column of
    /// [`DICT_ROWS`] (zero past its dictionary's first period).
    pub fn count_columns(&self) -> Vec<Vec<FE>> {
        self.columns()
            .into_iter()
            .map(|c| {
                let mut col: Vec<FE> = c.iter().map(|&m| FE::from(u64::from(m))).collect();
                col.resize(DICT_ROWS, FE::zero());
                col
            })
            .collect()
    }

    /// The LOCAL_SPARSE table over these counts: its fixed columns, then the twelve counts.
    pub fn trace(&self) -> TraceTable<GoldilocksField, GoldilocksExtension> {
        #[cfg(test)]
        if let Some(fault::SparseFault::Counts(tamper)) = fault::get() {
            let mut wrong = self.clone();
            tamper(&mut wrong);
            let mut columns = dict_preprocessed_columns();
            columns.extend(wrong.count_columns());
            return TraceTable::from_columns_main(columns, 1);
        }
        let mut columns = dict_preprocessed_columns();
        columns.extend(self.count_columns());
        TraceTable::from_columns_main(columns, 1)
    }

    /// One real round row's 488 lookups, replayed from the round's input state.
    pub fn add_round(&mut self, state: &[u64; 25], round: usize) -> Result<(), String> {
        let r = Round::of(state, round);
        let s = |v: u64, z: usize| sparse(byte_of(v, z));
        for x in 0..5 {
            for z in 0..8 {
                let sum = r.parity_sum(x, z);
                bump(&mut self.parity_lo, (sum & (R4 - 1)) as usize, 1)?;
                bump(&mut self.parity_hi, (sum >> 12) as usize, 1)?;
            }
        }
        for x in 0..5 {
            let cm = r.c[(x + 4) % 5];
            let cp = r.c[(x + 1) % 5].rotate_left(1);
            for y in 0..5 {
                let (_, k) = rho_parts(x, y);
                for z in 0..8 {
                    let key = s(r.start[x + 5 * y], z) + s(cm, z) + s(cp, z);
                    let row = theta_row_of(key).ok_or("a θ key out of range")?;
                    bump(&mut self.theta[k], row, 1)?;
                }
            }
        }
        for x in 0..5 {
            for y in 0..5 {
                for z in 0..8 {
                    let a = s(r.pi[x + 5 * y], z);
                    let b = s(r.pi[(x + 1) % 5 + 5 * y], z);
                    let c = s(r.pi[(x + 2) % 5 + 5 * y], z);
                    let key = 3 * SPARSE_FF + b - 2 * a - c;
                    let row = chi_row_of(key).ok_or("a χ key out of range")?;
                    bump(&mut self.chi, row, 1)?;
                }
            }
        }
        for z in 0..8 {
            let key = s(r.chi[0], z) + s(KECCAK_RC[round], z);
            let row = theta_row_of(key).ok_or("an ι key out of range")?;
            bump(&mut self.theta[0], row, 1)?;
        }
        Ok(())
    }

    /// Rows `skip..skip + rows` of the sparse round table the permutations `inputs` make (24 rows
    /// each; padding rows send nothing).
    pub fn add_round_rows<'i>(
        &mut self,
        inputs: impl IntoIterator<Item = &'i [u64; 25]>,
        skip: usize,
        rows: usize,
    ) -> Result<(), String> {
        let end = skip + rows;
        for (k, input) in inputs.into_iter().enumerate() {
            let first = k * 24;
            if first >= end {
                break;
            }
            if first + 24 <= skip {
                continue;
            }
            let mut state = *input;
            for round in 0..24 {
                let row = first + round;
                if row >= skip && row < end {
                    self.add_round(&state, round)?;
                }
                state = Round::of(&state, round).out;
            }
        }
        Ok(())
    }

    /// The adapter's 400 conversions of one permutation.
    pub fn add_adapt(&mut self, input: &[u64; 25]) -> Result<(), String> {
        let mut output = *input;
        keccak_f1600(&mut output);
        for lane in input.iter().chain(output.iter()) {
            for z in 0..8 {
                bump(&mut self.conv, byte_of(*lane, z) as usize, 1)?;
            }
        }
        Ok(())
    }
}

/// The sparse local buses: argued per group against the group's LOCAL_SPARSE table.
pub const SPARSE_LOCAL_BUSES: [u64; 4] = [
    BusId::LocalSparseParity as u64,
    BusId::LocalSparseTheta as u64,
    BusId::LocalSparseChi as u64,
    BusId::LocalSparseConv as u64,
];

/// THE REFERENCE COUNT: a table's sparse local sends counted through their definitions, row by
/// row, each tuple matched against the dictionary it names. A tuple no dictionary row holds (a
/// false lookup) is counted nowhere, so its group's local sum is refused.
pub fn count_from_columns(
    interactions: &[BusInteraction],
    rows: usize,
    get: impl Fn(usize, usize) -> u64 + Sync,
    counts: &mut SparseCounts,
) -> Result<(), String> {
    // Row blocks counted apart in parallel, then added.
    const BLOCK: usize = 1 << 12;
    if rows > BLOCK {
        use rayon::prelude::*;
        let parts: Vec<SparseCounts> = (0..rows.div_ceil(BLOCK))
            .into_par_iter()
            .map(|b| {
                let mut part = SparseCounts::default();
                let start = b * BLOCK;
                let n = BLOCK.min(rows - start);
                count_rows(interactions, start..start + n, &get, &mut part)?;
                Ok(part)
            })
            .collect::<Result<_, String>>()?;
        for part in &parts {
            counts.add(part)?;
        }
        return Ok(());
    }
    count_rows(interactions, 0..rows, &get, counts)
}

fn count_rows(
    interactions: &[BusInteraction],
    rows: std::ops::Range<usize>,
    get: &(impl Fn(usize, usize) -> u64 + Sync),
    counts: &mut SparseCounts,
) -> Result<(), String> {
    use dict_cols as c;
    let sends: Vec<&BusInteraction> = interactions
        .iter()
        .filter(|i| i.is_sender && SPARSE_LOCAL_BUSES.contains(&i.bus_id))
        .collect();
    for row in rows {
        let column = |col: usize| FE::from(get(row, col));
        for send in &sends {
            let m = send.multiplicity.evaluate_with(column).canonical_u64();
            if m == 0 {
                continue;
            }
            let m = u32::try_from(m).map_err(|_| format!("row {row}: multiplicity {m}"))?;
            let t: Vec<u64> = send
                .values
                .iter()
                .flat_map(|value| value.combine_from(column))
                .map(|v| v.canonical_u64())
                .collect();
            let hit: Option<(&mut Vec<u32>, usize)> = match (send.bus_id, t.as_slice()) {
                (id, &[key, out]) if id == BusId::LocalSparseChi as u64 => chi_row_of(key)
                    .filter(|&r| dict_row(r)[c::CHI_OUT] == out)
                    .map(|r| (&mut counts.chi, r)),
                (id, &[k, key, u, h]) if id == BusId::LocalSparseTheta as u64 && k < 8 => {
                    theta_row_of(key)
                        .filter(|&r| {
                            let v = dict_row(r);
                            v[c::TH_U] == u
                                && h == if k == 0 {
                                    0
                                } else {
                                    v[c::TH_H + k as usize - 1]
                                }
                        })
                        .map(|r| (&mut counts.theta[k as usize], r))
                }
                (id, &[tag, key, p, top]) if id == BusId::LocalSparseParity as u64 => {
                    let ok = key < PARITY_ROWS as u64 && {
                        let v = dict_row(key as usize);
                        v[c::PAR_P] == p
                            && top == if tag == PARITY_TAG_HI { v[c::PAR_T] } else { 0 }
                    };
                    match tag {
                        PARITY_TAG_LO if ok => Some((&mut counts.parity_lo, key as usize)),
                        PARITY_TAG_HI if ok => Some((&mut counts.parity_hi, key as usize)),
                        _ => None,
                    }
                }
                (id, &[b, s]) if id == BusId::LocalSparseConv as u64 => {
                    (b < 256 && sparse(b as u8) == s).then_some((&mut counts.conv, b as usize))
                }
                (id, t) => {
                    return Err(format!("a sparse local tuple of {} on bus {id}", t.len()));
                }
            };
            if let Some((col, r)) = hit {
                bump(col, r, m)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "keccak_sparse_tests.rs"]
mod tests;
