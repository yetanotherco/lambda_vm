//! BITWISE precomputed lookup table.
//!
//! This table provides byte/range lookup types used by other tables:
//!
//! ## Range Checks
//! - `ARE_BYTES[X, Y]` - X and Y are valid bytes [0, 256). Spec template
//!   `IS_BYTE<X>` is implemented by sending `ARE_BYTES[X, 0]`.
//! - `IS_HALF[X]` - X is a valid halfword [0, 2^16)
//! - `IS_B20[X]` - X is a valid 20-bit value [0, 2^20)
//!
//! ## Bitwise Operations
//! - `BYTE_ALU[opsel, X, Y] -> out` for byte AND/OR/XOR
//! - `MSB8[X]` -> most significant bit of byte
//! - `MSB16[X]` -> most significant bit of halfword
//! - `ZERO[X]` -> whether X is zero
//!
//! ## Shift Helpers
//! - `HWSL[X, Z]` -> [(X << Z) mod 2^16, X >> (16 - Z)]
//!
//! ## Table Structure
//!
//! The table has 2^20 rows (256 * 256 * 16) with precomputed values.
//! Each row is indexed by (X: Byte, Y: Byte, Z: B4).
//!
//! All lookups are provided as receivers with negative multiplicity,
//! meaning other tables send to this table.

use stark::lookup::{BusInteraction, BusValue, Multiplicity, Packing};
use stark::trace::TraceTable;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use math::field::element::FieldElement;
use math::field::traits::IsField;

use super::gpack::{TraceForm, WidthHint, generate_main};
use super::types::{BusId, FE, GoldilocksExtension, GoldilocksField, VmTable, alu_op};

// =========================================================================
// Column indices for BITWISE table
// =========================================================================

/// Input columns (precomputed)
pub mod cols {
    /// X: Byte input (0-255)
    pub const X: usize = 0;
    /// Y: Byte input (0-255)
    pub const Y: usize = 1;
    /// Z: 4-bit input (0-15) for shift amount
    pub const Z: usize = 2;

    /// AND result: X & Y
    pub const AND: usize = 3;
    /// OR result: X | Y
    pub const OR: usize = 4;
    /// XOR result: X ^ Y
    pub const XOR: usize = 5;
    /// MSB of byte X: (X >> 7) & 1
    pub const MSB8: usize = 6;
    /// MSB of halfword (X + 256*Y): ((X + 256*Y) >> 15) & 1
    pub const MSB16: usize = 7;
    /// Zero check: (X == 0 && Y == 0 && Z == 0) ? 1 : 0
    pub const ZERO: usize = 8;
    /// Shift left result: ((X + 256*Y) << Z) & 0xFFFF
    pub const SLL: usize = 9;
    /// Shift left carry: (X + 256*Y) >> (16 - Z)
    pub const SLLC: usize = 10;

    // Multiplicity columns for each lookup type
    /// Multiplicity for MSB8 lookups
    pub const MU_MSB8: usize = 11;
    /// Multiplicity for MSB16 lookups
    pub const MU_MSB16: usize = 12;
    /// Multiplicity for ZERO lookups
    pub const MU_ZERO: usize = 13;
    /// Multiplicity for ARE_BYTES lookups. Each lookup checks X and Y; pass Y=0
    /// for a single-byte range check (spec template `IS_BYTE<X>`).
    pub const MU_ARE_BYTES: usize = 14;
    /// Multiplicity for IS_HALF lookups
    pub const MU_IS_HALF: usize = 15;
    /// Multiplicity for IS_B20 lookups
    pub const MU_IS_B20: usize = 16;
    /// Multiplicity for HWSL lookups
    pub const MU_HWSL: usize = 17;
    /// Multiplicity for `BYTE_ALU[opsel=AND]` lookups
    pub const MU_BYTE_ALU_AND: usize = 18;
    /// Multiplicity for `BYTE_ALU[opsel=OR]` lookups
    pub const MU_BYTE_ALU_OR: usize = 19;
    /// Multiplicity for `BYTE_ALU[opsel=XOR]` lookups
    pub const MU_BYTE_ALU_XOR: usize = 20;
    /// Total number of columns
    pub const NUM_COLUMNS: usize = 21;
}

/// Number of rows in the BITWISE table: 256 * 256 * 16 = 2^20
pub const NUM_ROWS: usize = 256 * 256 * 16;

/// Number of precomputed (non-multiplicity) columns
pub const NUM_PRECOMPUTED_COLS: usize = 11;

// =========================================================================
// Compile-time row generation
// =========================================================================

/// Generate bitwise table row values at compile time.
///
/// This is a `const fn` that can be evaluated at compile time, allowing
/// the verifier to compute table values without runtime overhead.
///
/// Index encoding: `index = x + y * 256 + z * 65536`
/// where x, y ∈ [0, 255] and z ∈ [0, 15]
///
/// Returns the 11 precomputed columns: [X, Y, Z, AND, OR, XOR, MSB8, MSB16, ZERO, SLL, SLLC]
#[inline]
pub const fn generate_bitwise_row(index: usize) -> [u64; NUM_PRECOMPUTED_COLS] {
    let x = (index & 0xFF) as u32;
    let y = ((index >> 8) & 0xFF) as u32;
    let z = ((index >> 16) & 0xF) as u32;

    // Bitwise operations on bytes
    let and_val = x & y;
    let or_val = x | y;
    let xor_val = x ^ y;

    // MSB extractions
    let msb8 = (x >> 7) & 1;
    let halfword = x + y * 256;
    let msb16 = (halfword >> 15) & 1;

    // Zero check (X + 256*Y + 65536*Z must be zero)
    let is_zero = if x == 0 && y == 0 && z == 0 { 1 } else { 0 };

    // Shift operations on halfword
    let sll = if z == 0 {
        halfword
    } else {
        (halfword << z) & 0xFFFF
    };
    let sllc = if z == 0 { 0 } else { halfword >> (16 - z) };

    [
        x as u64,       // X
        y as u64,       // Y
        z as u64,       // Z
        and_val as u64, // AND
        or_val as u64,  // OR
        xor_val as u64, // XOR
        msb8 as u64,    // MSB8
        msb16 as u64,   // MSB16
        is_zero as u64, // ZERO
        sll as u64,     // SLL
        sllc as u64,    // SLLC
    ]
}

/// Whether this table is preprocessed (commitment is static).
///
/// Preprocessed tables have their commitment known at compile time,
/// so it's not included in proofs - both prover and verifier use the
/// static value in the Fiat-Shamir transcript.
pub const fn is_preprocessed() -> bool {
    true
}

// =========================================================================
// Preprocessed commitment
// =========================================================================

/// The precomputed columns themselves, one per column, `NUM_ROWS` tall.
///
/// The multilinear path checks a proof's claimed openings against these instead
/// of comparing a commitment, so it needs the values and not just their root.
pub fn preprocessed_columns() -> Vec<Vec<FE>> {
    // Each column is generated independently by iterating over all row indices.
    #[cfg(feature = "parallel")]
    return (0..NUM_PRECOMPUTED_COLS)
        .into_par_iter()
        .map(|col_idx| {
            (0..NUM_ROWS)
                .map(|idx| FE::from(generate_bitwise_row(idx)[col_idx]))
                .collect()
        })
        .collect();

    #[cfg(not(feature = "parallel"))]
    {
        let mut cols: Vec<Vec<FE>> = (0..NUM_PRECOMPUTED_COLS)
            .map(|_| Vec::with_capacity(NUM_ROWS))
            .collect();
        for idx in 0..NUM_ROWS {
            let row = generate_bitwise_row(idx);
            for (col_idx, &value) in row.iter().enumerate() {
                cols[col_idx].push(FE::from(value));
            }
        }
        cols
    }
}

/// [`preprocessed_columns`], made once for the process and copied out: a
/// pair's prover checks every BITWISE table it lays out against them
/// ([`crate::BlockAirInputs::with_kept_columns`]) and would otherwise make
/// them again for each one.
pub fn kept_preprocessed_columns() -> Vec<Vec<FE>> {
    static KEPT: std::sync::OnceLock<Vec<Vec<FE>>> = std::sync::OnceLock::new();
    let kept = kept_or_made(&KEPT, preprocessed_columns);
    #[cfg(feature = "parallel")]
    return kept.par_iter().cloned().collect();
    #[cfg(not(feature = "parallel"))]
    kept.clone()
}

/// `cell`'s value, made by `make` when the cell is empty, outside the cell:
/// nothing waits on the cell while `make` runs. `make` may run parallel work
/// on the pool, and a pool thread that waits for that work can take another
/// task asking for the same cell; under `OnceLock::get_or_init` that task
/// would wait on the initialization suspended on its own stack. Here two
/// first callers each make a copy, the first to finish keeps it and the
/// other's is dropped.
fn kept_or_made<T>(cell: &std::sync::OnceLock<T>, make: impl FnOnce() -> T) -> &T {
    if let Some(kept) = cell.get() {
        return kept;
    }
    let made = make();
    let _ = cell.set(made);
    cell.get().expect("the cell was set")
}

// =========================================================================
// The precomputed columns' multilinear extensions, in closed form
// =========================================================================

/// Variables in the precomputed table's hypercube: NUM_ROWS is 2^NUM_VARS.
pub const NUM_VARS: usize = 20;
const _: () = assert!(1usize << NUM_VARS == NUM_ROWS);

/// ★ Every precomputed column's multilinear extension, evaluated at one point
/// in O(NUM_VARS) field operations instead of a 2^20 fold.
///
/// # Why a closed form exists at all
///
/// [`generate_bitwise_row`] reads its row index as three disjoint bit fields,
/// index = X + 256*Y + 65536*Z, and every column it returns is a MULTILINEAR
/// polynomial in the twenty index bits:
///
/// - X, Y and Z are linear forms over disjoint bit ranges.
/// - AND, OR and XOR are per-bit functions of ONE bit of X and ONE bit of Y.
///   Two distinct variables, so each of x*y, x+y-x*y and x+y-2*x*y has degree
///   one in each of them.
/// - MSB8 is bit 7, and MSB16 is bit 15 (bit 15 of X + 256*Y is bit 7 of Y).
/// - ZERO is the product over all twenty bits of (1 - b), i.e. eq(0, .).
/// - SLL and SLLC are sums over the sixteen values of Z of an indicator in the
///   four Z bits times a linear form in the sixteen halfword bits. The two
///   variable sets are disjoint, so each product is again multilinear.
///
/// The multilinear extension of a function that is ALREADY multilinear in the
/// index bits is that same polynomial, so this is an identity rather than an
/// approximation. It is what lets a recursive verifier bind these columns
/// without the 2^20 pass that [`preprocessed_columns`] plus an MLE fold costs.
///
/// # The variable convention, which is the easy thing to get backwards
///
/// Mle::evaluate_in binds its first coordinate to the HIGH half of the table,
/// so coordinate i carries index bit NUM_VARS - 1 - i. The two run in opposite
/// directions, and this function is the only place that reversal is written.
///
/// Returns None if the point is not NUM_VARS long. Column order is
/// [`generate_bitwise_row`]'s.
pub fn preprocessed_mle_at<E>(
    point: &[FieldElement<E>],
) -> Option<[FieldElement<E>; NUM_PRECOMPUTED_COLS]>
where
    E: IsField,
{
    if point.len() != NUM_VARS {
        return None;
    }
    let zero = FieldElement::<E>::zero();
    let one = FieldElement::<E>::one();
    // vs[k] is the variable carried by index bit k.
    let vs: Vec<&FieldElement<E>> = (0..NUM_VARS).map(|k| &point[NUM_VARS - 1 - k]).collect();

    // Powers of two by doubling: a generic field has no From<u64>.
    let mut pow2 = Vec::with_capacity(16);
    let mut p = one.clone();
    for _ in 0..16 {
        pow2.push(p.clone());
        p = &p + &p;
    }

    // A linear form over a run of bits: sum over i of 2^i * bit(lo + i).
    let lin = |lo: usize, len: usize| -> FieldElement<E> {
        (0..len).fold(zero.clone(), |acc, i| &acc + &(&pow2[i] * vs[lo + i]))
    };
    let x = lin(0, 8);
    let y = lin(8, 8);
    let z = lin(16, 4);

    // AND, OR, XOR: one product of two DISTINCT variables per bit.
    let mut and = zero.clone();
    let mut or = zero.clone();
    let mut xor = zero.clone();
    for i in 0..8 {
        let (a, b) = (vs[i], vs[8 + i]);
        let ab = a * b;
        let sum = a + b;
        and = &and + &(&pow2[i] * &ab);
        or = &or + &(&pow2[i] * &(&sum - &ab));
        xor = &xor + &(&pow2[i] * &(&(&sum - &ab) - &ab));
    }

    let msb8 = vs[7].clone();
    // Bit 15 of X + 256*Y is bit 7 of Y, which is index bit 15.
    let msb16 = vs[15].clone();

    // ZERO is eq(0, .): the product over every bit of (1 - b).
    let is_zero = (0..NUM_VARS).fold(one.clone(), |acc, k| &acc * &(&one - vs[k]));

    // Halfword bit i is index bit i for i in 0..16, so one prefix sweep serves
    // both shifts. prefix[m] = sum over i <= m of 2^i * bit(i).
    let mut prefix = Vec::with_capacity(16);
    let mut running = zero.clone();
    for i in 0..16 {
        running = &running + &(&pow2[i] * vs[i]);
        prefix.push(running.clone());
    }

    let mut sll = zero.clone();
    let mut sllc = zero.clone();
    // suffix holds halfword >> (16 - j) on entry to iteration j, advanced by
    // suffix_{j+1} = 2*suffix_j + bit(15 - j). It is zero for j = 0.
    let mut suffix = zero.clone();
    for j in 0..16usize {
        // eq(j, the four Z bits).
        let indicator = (0..4).fold(one.clone(), |acc, b| {
            let bit = vs[16 + b];
            if (j >> b) & 1 == 1 {
                &acc * bit
            } else {
                &acc * &(&one - bit)
            }
        });
        // (halfword << j) mod 2^16 keeps bits 0 ..= 15 - j at weight 2^(i + j).
        // generate_bitwise_row's Z = 0 branch is this same value: a halfword is
        // already below 2^16, so masking it changes nothing.
        sll = &sll + &(&indicator * &(&prefix[15 - j] * &pow2[j]));
        if j > 0 {
            // SLLC is zero at Z = 0 and halfword >> (16 - Z) otherwise.
            sllc = &sllc + &(&indicator * &suffix);
        }
        let doubled = &suffix + &suffix;
        suffix = &doubled + vs[15 - j];
    }

    Some([x, y, z, and, or, xor, msb8, msb16, is_zero, sll, sllc])
}

// =========================================================================
// Trace generation
// =========================================================================

/// Generates the precomputed BITWISE trace table.
///
/// This creates a table with 2^20 rows, one for each combination of:
/// - X: 0..256 (byte)
/// - Y: 0..256 (byte)
/// - Z: 0..16 (4-bit shift amount)
///
/// All output columns are precomputed. Multiplicity columns are initialized
/// to zero and will be updated when other tables send lookups.
pub fn generate_bitwise_trace() -> TraceTable<GoldilocksField, GoldilocksExtension> {
    let mut trace = TraceTable::new_main(
        crate::tables::types::zeroed_fe_vec(NUM_ROWS * cols::NUM_COLUMNS),
        cols::NUM_COLUMNS,
        1,
    );
    let table = &mut trace.main_table;

    for x in 0u32..256 {
        for y in 0u32..256 {
            for z in 0u32..16 {
                let row_idx = (x as usize) + (y as usize) * 256 + (z as usize) * 256 * 256;

                // Input columns
                table.set_byte(row_idx, cols::X, x as u8);
                table.set_byte(row_idx, cols::Y, y as u8);
                table.set_byte(row_idx, cols::Z, z as u8);

                // Bitwise operation results
                table.set_byte(row_idx, cols::AND, (x & y) as u8);
                table.set_byte(row_idx, cols::OR, (x | y) as u8);
                table.set_byte(row_idx, cols::XOR, (x ^ y) as u8);

                // MSB extractions
                let msb8 = (x >> 7) & 1;
                let halfword = x + y * 256;
                let msb16 = (halfword >> 15) & 1;
                table.set_bool(row_idx, cols::MSB8, msb8 == 1);
                table.set_bool(row_idx, cols::MSB16, msb16 == 1);

                // Zero check (X + 256*Y + 65536*Z must be zero)
                table.set_bool(row_idx, cols::ZERO, x == 0 && y == 0 && z == 0);

                // Shift operations on halfword
                let sll = if z == 0 {
                    halfword
                } else {
                    (halfword << z) & 0xFFFF
                };
                let sllc = if z == 0 { 0 } else { halfword >> (16 - z) };
                table.set_half(row_idx, cols::SLL, sll as u16);
                table.set_half(row_idx, cols::SLLC, sllc as u16);

                // Multiplicity columns start at zero. They are filled by
                // `BitwiseHistogram::fill_multiplicities`.
            }
        }
    }

    trace
}

/// Computes the row index for a given (X, Y, Z) tuple.
#[inline]
pub fn row_index(x: u8, y: u8, z: u8) -> usize {
    debug_assert!(z < 16, "Z must be in range [0, 16)");
    (x as usize) + (y as usize) * 256 + (z as usize) * 256 * 256
}

/// Takes `count` lookups of `op` back off the multiplicity columns: lookups the
/// histogram counted for rows a later cut leaves out of the proof (KECCAK_RND's
/// padding rows in the tables a block's split drops). The trace may be held
/// packed. Refuses a count above the multiplicity it would take from.
pub(crate) fn take_back_multiplicity(
    trace: &mut TraceTable<GoldilocksField, GoldilocksExtension>,
    op: BitwiseOperation,
    count: u64,
) -> Result<(), crate::Error> {
    if count == 0 {
        return Ok(());
    }
    let row = row_index(op.x, op.y, op.z);
    let col = mu_column(op.lookup_type);
    let short = |have: u64| {
        crate::Error::Prover(format!(
            "BITWISE {:?}[{}, {}, {}] counts {have}, {count} cannot be taken back",
            op.lookup_type, op.x, op.y, op.z
        ))
    };
    if let Some(packed) = trace.narrow_main_mut() {
        let have = packed.get(row, col);
        if have < count || !packed.set(row, col, have - count) {
            return Err(short(have));
        }
        return Ok(());
    }
    let current = trace.main_table.get_row(row)[col];
    let have = current.canonical();
    if have < count {
        return Err(short(have));
    }
    trace.main_table.set_fe(row, col, current - FE::from(count));
    Ok(())
}

/// Number of distinct BITWISE lookup types (one multiplicity column each).
/// Derived from [`BitwiseOperationType::ALL`], which the compile-time guard
/// below keeps in lockstep with [`lookup_type_index`].
pub(crate) const NUM_LOOKUP_TYPES: usize = BitwiseOperationType::ALL.len();

/// Dense index in `[0, NUM_LOOKUP_TYPES)` for a lookup type. Ordering is an
/// internal detail of the histogram; [`BitwiseOperationType::ALL`] is its
/// inverse, enforced at compile time.
#[inline]
pub(crate) const fn lookup_type_index(t: BitwiseOperationType) -> usize {
    match t {
        BitwiseOperationType::Msb8 => 0,
        BitwiseOperationType::Msb16 => 1,
        BitwiseOperationType::Zero => 2,
        BitwiseOperationType::AreBytes => 3,
        BitwiseOperationType::IsHalf => 4,
        BitwiseOperationType::IsB20 => 5,
        BitwiseOperationType::Hwsl => 6,
        BitwiseOperationType::ByteAluAnd => 7,
        BitwiseOperationType::ByteAluOr => 8,
        BitwiseOperationType::ByteAluXor => 9,
    }
}

/// The MU_* multiplicity column for each lookup type, in [`lookup_type_index`]
/// order. This is the single source of truth for the type→column mapping: both
/// the per-op path ([`mu_column`]) and the histogram fill ([`type_mu_column`])
/// index into this one array. The compile-time block below checks the entries
/// are pairwise distinct, so a duplicate column is a build error rather than a
/// silent overwrite in [`BitwiseHistogram::fill_multiplicities`].
const MU_COLUMNS: [usize; NUM_LOOKUP_TYPES] = [
    cols::MU_MSB8,         // Msb8
    cols::MU_MSB16,        // Msb16
    cols::MU_ZERO,         // Zero
    cols::MU_ARE_BYTES,    // AreBytes
    cols::MU_IS_HALF,      // IsHalf
    cols::MU_IS_B20,       // IsB20
    cols::MU_HWSL,         // Hwsl
    cols::MU_BYTE_ALU_AND, // ByteAluAnd
    cols::MU_BYTE_ALU_OR,  // ByteAluOr
    cols::MU_BYTE_ALU_XOR, // ByteAluXor
];

/// Multiplicity column for a lookup type ([`take_back_multiplicity`]'s).
#[inline]
pub(crate) const fn mu_column(t: BitwiseOperationType) -> usize {
    MU_COLUMNS[lookup_type_index(t)]
}

/// Multiplicity column for the histogram lane at dense index `type_idx`
/// (inverse of [`lookup_type_index`]). Used by [`BitwiseHistogram::fill_multiplicities`].
///
/// Reads directly from [`MU_COLUMNS`], the single type→column source of truth.
#[inline]
const fn type_mu_column(type_idx: usize) -> usize {
    MU_COLUMNS[type_idx]
}

// Compile-time guards on the type↔column bookkeeping.
//
// 1. `ALL` must list every lookup type exactly once, in `lookup_type_index`
//    order (i.e. it is the exact inverse of that mapping). Adding a variant
//    forces the `lookup_type_index` match to be extended (exhaustiveness), and
//    this assert then forces `ALL` — and with it `NUM_LOOKUP_TYPES` — to follow.
// 2. The type→column map is now derived from the single `MU_COLUMNS` array, and
//    its entries are checked pairwise distinct (injective). A wrong or duplicated
//    MU column would silently unbalance the BITWISE bus, so both are compile
//    errors, not test failures.
const _: () = {
    let mut i = 0;
    while i < NUM_LOOKUP_TYPES {
        assert!(lookup_type_index(BitwiseOperationType::ALL[i]) == i);
        let mut j = i + 1;
        while j < NUM_LOOKUP_TYPES {
            assert!(
                MU_COLUMNS[i] != MU_COLUMNS[j],
                "MU_COLUMNS entries must map distinct lookup types to distinct columns"
            );
            j += 1;
        }
        i += 1;
    }
};

/// Number of `z` planes per lookup type (`z ∈ [0, 16)`).
const NUM_Z: usize = 16;
/// Total number of `(type_idx, z)` planes in a [`BitwiseHistogram`].
const NUM_PLANES: usize = NUM_LOOKUP_TYPES * NUM_Z;

/// Allocate a zeroed 512 KiB `(x, y)` plane directly on the heap (never on the stack).
#[cold]
#[inline(never)]
fn alloc_zeroed_plane() -> Box<[u64; PLANE_ROWS]> {
    vec![0u64; PLANE_ROWS]
        .into_boxed_slice()
        .try_into()
        .expect("plane length matches PLANE_ROWS")
}

/// "Histogram-on-the-fly" accumulator for BITWISE lookup multiplicities.
///
/// Replaces materializing the giant `Vec<BitwiseOperation>` (whose only consumer
/// is the multiplicity count) with lazy 512 KiB `(type_idx, z)` counter planes.
/// Each lookup increments `planes[type_idx * 16 + z][x + 256 * y]`, which maps
/// bijectively to the flat cell index `type_idx * NUM_ROWS + row_index(x, y, z)`.
///
/// Most lookup types only ever touch `z == 0`, so ~94% of the 160 planes remain
/// unallocated (`None`), avoiding 80 MiB allocations/zero-faults per worker and
/// reducing merges, digests, and trace materialization to active planes only.
///
/// The histogram is a commutative monoid: increments and [`merge`](Self::merge)
/// are order-independent, so per-thread histograms can be tree-reduced and the
/// resulting multiplicities are byte-identical to a serial per-op count (both
/// just sum the same lookups per cell).
pub(crate) struct BitwiseHistogram {
    planes: Box<[Option<Box<[u64; PLANE_ROWS]>>; NUM_PLANES]>,
}

/// Cell-by-cell equality, so a test can compare a collector against the
/// lookups it should have counted.
#[cfg(test)]
impl PartialEq for BitwiseHistogram {
    fn eq(&self, other: &Self) -> bool {
        self.planes
            .iter()
            .zip(other.planes.iter())
            .all(|(a, b)| match (a, b) {
                (None, None) => true,
                (Some(a), Some(b)) => a == b,
                (Some(a), None) | (None, Some(a)) => a.iter().all(|&c| c == 0),
            })
    }
}

impl BitwiseHistogram {
    pub(crate) const LEN: usize = NUM_ROWS * NUM_LOOKUP_TYPES;

    /// Exact multiplicities in lookup-family and row order, materialized as a
    /// dense vector (for cluster wire exchange).
    #[cfg(feature = "parallel")]
    pub(crate) fn to_counts_vec(&self) -> Vec<u64> {
        let mut out = vec![0u64; Self::LEN];
        for (plane_idx, plane) in self.planes.iter().enumerate() {
            if let Some(counts) = plane {
                let start = plane_idx * PLANE_ROWS;
                out[start..start + PLANE_ROWS].copy_from_slice(counts.as_slice());
            }
        }
        out
    }

    /// Stream every multiplicity in lookup-family and row order without
    /// materializing an 80 MiB vector.
    #[cfg(feature = "parallel")]
    pub(crate) fn counts_iter(&self) -> impl Iterator<Item = u64> + '_ {
        static ZEROS: [u64; PLANE_ROWS] = [0u64; PLANE_ROWS];
        self.planes.iter().flat_map(|plane| {
            let slice: &[u64] = match plane {
                Some(counts) => counts.as_slice(),
                None => &ZEROS,
            };
            slice.iter().copied()
        })
    }

    #[cfg(feature = "parallel")]
    pub(crate) fn add_range_counts(&mut self, counts: &[u64]) -> Result<(), crate::Error> {
        let invalid = || crate::Error::Prover("invalid range BITWISE counts".into());
        if counts.len() != Self::LEN {
            return Err(invalid());
        }
        for (plane_idx, chunk) in counts.chunks_exact(PLANE_ROWS).enumerate() {
            if chunk.iter().all(|&c| c == 0) {
                continue;
            }
            let dst = self.planes[plane_idx].get_or_insert_with(alloc_zeroed_plane);
            for (total, &count) in dst.iter_mut().zip(chunk) {
                *total = total
                    .checked_add(count)
                    .filter(|&value| value < math::field::goldilocks::GOLDILOCKS_PRIME)
                    .ok_or_else(invalid)?;
            }
        }
        Ok(())
    }

    /// Allocate an empty histogram (planes allocated lazily on first nonzero write).
    #[allow(clippy::new_without_default)]
    pub(crate) fn new() -> Self {
        Self {
            planes: Box::new(std::array::from_fn(|_| None)),
        }
    }

    /// Increment the counter for one lookup.
    #[inline]
    pub(crate) fn bump(&mut self, op: BitwiseOperation) {
        self.bump_n(op, 1);
    }

    /// Add `n` occurrences of one lookup in a single step (e.g. CPU padding rows,
    /// which all send identical all-zero lookups).
    #[inline]
    pub(crate) fn bump_n(&mut self, op: BitwiseOperation, n: u64) {
        if n == 0 {
            return;
        }
        debug_assert!(op.z < 16, "z must be in range [0, 16), got {}", op.z);
        let plane_idx = lookup_type_index(op.lookup_type) * NUM_Z + (op.z as usize);
        let cell = (op.x as usize) | ((op.y as usize) << 8);
        let plane = self.planes[plane_idx].get_or_insert_with(alloc_zeroed_plane);
        plane[cell] += n;
    }

    /// The bytes its allocated planes take on the heap.
    pub(crate) fn heap_bytes(&self) -> usize {
        let allocated_planes = self.planes.iter().filter(|p| p.is_some()).count();
        std::mem::size_of_val(&*self.planes)
            + allocated_planes * std::mem::size_of::<[u64; PLANE_ROWS]>()
    }

    /// Fold a slice of lookups into the histogram.
    #[inline]
    pub(crate) fn add_ops(&mut self, ops: &[BitwiseOperation]) {
        for &op in ops {
            self.bump(op);
        }
    }

    /// Merge another histogram into this one (commutative, order-independent).
    pub(crate) fn merge(&mut self, other: &BitwiseHistogram) {
        for (mine, theirs) in self.planes.iter_mut().zip(other.planes.iter()) {
            if let Some(b) = theirs {
                match mine {
                    Some(a) => {
                        for (x, &y) in a.iter_mut().zip(b.iter()) {
                            *x += y;
                        }
                    }
                    None => {
                        let mut dst = alloc_zeroed_plane();
                        dst.copy_from_slice(b.as_slice());
                        *mine = Some(dst);
                    }
                }
            }
        }
    }

    /// Merge another histogram into this one by value, moving planes in O(1)
    /// when the destination plane is empty.
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    pub(crate) fn merge_owned(&mut self, mut other: BitwiseHistogram) {
        for (mine, theirs) in self.planes.iter_mut().zip(other.planes.iter_mut()) {
            if let Some(b) = theirs.take() {
                match mine {
                    Some(a) => {
                        for (x, &y) in a.iter_mut().zip(b.iter()) {
                            *x += y;
                        }
                    }
                    None => *mine = Some(b),
                }
            }
        }
    }

    /// Add `plane`'s counts ([`BitwisePlane`]).
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    pub(crate) fn merge_plane(&mut self, plane: &BitwisePlane) {
        for type_idx in 0..NUM_LOOKUP_TYPES {
            let at = type_idx * PLANE_ROWS;
            let src = &plane.counters[at..at + PLANE_ROWS];
            if src.iter().all(|&c| c == 0) {
                continue;
            }
            let dst = self.planes[type_idx * NUM_Z].get_or_insert_with(alloc_zeroed_plane);
            for (d, &count) in dst.iter_mut().zip(src) {
                *d += count;
            }
        }
        for &(op, n) in &plane.off_plane {
            self.bump_n(op, n);
        }
    }

    /// A digest of every count with its cell: equal digests, equal
    /// multiplicities (a fold, for a log line that compares two builds).
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    pub(crate) fn digest(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for (plane_idx, plane) in self.planes.iter().enumerate() {
            let Some(counts) = plane else {
                continue;
            };
            let base = plane_idx * PLANE_ROWS;
            for (offset, &count) in counts.iter().enumerate() {
                if count != 0 {
                    let cell = base + offset;
                    h = (h ^ (cell as u64)).wrapping_mul(0x0100_0000_01b3);
                    h = (h ^ count).wrapping_mul(0x0100_0000_01b3).rotate_left(29);
                }
            }
        }
        h
    }

    /// Write the accumulated multiplicities into the BITWISE trace's MU columns.
    ///
    /// OVERWRITES each nonzero cell with its count (it does not add to what is
    /// there), so it assumes the MU columns are still zero — true for a fresh
    /// [`generate_bitwise_trace`] output, where it produces exactly the MU
    /// columns a per-op count of the same lookups would.
    pub(crate) fn fill_multiplicities(
        &self,
        trace: &mut TraceTable<GoldilocksField, GoldilocksExtension>,
    ) {
        for type_idx in 0..NUM_LOOKUP_TYPES {
            let mu_col = type_mu_column(type_idx);
            for z in 0..NUM_Z {
                let Some(counts) = self.planes[type_idx * NUM_Z + z].as_deref() else {
                    continue;
                };
                let z_base = z * PLANE_ROWS;
                for (offset, &count) in counts.iter().enumerate() {
                    if count != 0 {
                        trace
                            .main_table
                            .set_fe(z_base + offset, mu_col, FE::from(count));
                    }
                }
            }
        }
    }
}

/// The BITWISE kind's widths so far ([`BitwiseHistogram::trace_as`]).
static WIDTHS: WidthHint = WidthHint::new();

/// The widths the BITWISE trace's columns take before any has been built: one
/// byte for X, Y, Z, the byte results and the flags, two for the shifts and
/// four for each multiplicity. A column that needs fewer is narrowed, one that
/// needs more is written again ([`generate_main!`]): a hint moves no byte.
const SEED_WIDTHS: [u8; cols::NUM_COLUMNS] = [
    1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
];

impl BitwiseHistogram {
    /// [`generate_bitwise_trace`] with these multiplicities filled
    /// ([`Self::fill_multiplicities`]), in `form`, in one pass in row order:
    /// under [`TraceForm::Narrow`] straight into the packed columns, with no
    /// 64-bit table between. The packed bytes are those of packing the
    /// two-pass table.
    pub(crate) fn trace_as(
        &self,
        form: TraceForm,
    ) -> TraceTable<GoldilocksField, GoldilocksExtension> {
        if !WIDTHS.known(cols::NUM_COLUMNS) {
            WIDTHS.learn(&SEED_WIDTHS);
        }
        generate_main!(form, &WIDTHS, NUM_ROWS, cols::NUM_COLUMNS, |table| {
            self.fill_row_order(table)
        })
    }

    /// [`Self::trace_as`] with its rows written as the row ranges `bounds`
    /// at once ([`super::gpack::generate_main_rows`]): a row reads its own
    /// index and its own counts alone, so the trace is the same, word for word
    /// and packed byte for byte.
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    pub(crate) fn trace_as_rows(
        &self,
        form: TraceForm,
        bounds: &[usize],
    ) -> TraceTable<GoldilocksField, GoldilocksExtension> {
        if !WIDTHS.known(cols::NUM_COLUMNS) {
            WIDTHS.learn(&SEED_WIDTHS);
        }
        super::gpack::generate_main_rows!(
            form,
            &WIDTHS,
            NUM_ROWS,
            cols::NUM_COLUMNS,
            bounds,
            |table, rows| { self.fill_rows(table, rows) }
        )
    }

    /// [`Self::merge`] across active planes in parallel (on the pool the caller
    /// runs on): the same sums.
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    pub(crate) fn merge_in_chunks(&mut self, other: &BitwiseHistogram) {
        #[cfg(feature = "parallel")]
        {
            self.planes
                .par_iter_mut()
                .zip(other.planes.par_iter())
                .for_each(|(mine, theirs)| {
                    if let Some(b) = theirs {
                        match mine {
                            Some(a) => {
                                for (x, &y) in a.iter_mut().zip(b.iter()) {
                                    *x += y;
                                }
                            }
                            None => {
                                let mut dst = alloc_zeroed_plane();
                                dst.copy_from_slice(b.as_slice());
                                *mine = Some(dst);
                            }
                        }
                    }
                });
        }
        #[cfg(not(feature = "parallel"))]
        self.merge(other);
    }

    /// Every row's precomputed columns and multiplicities, rows in order.
    fn fill_row_order(&self, table: &mut impl VmTable) {
        self.fill_rows(table, 0..NUM_ROWS);
    }

    /// The rows `rows`' precomputed columns and multiplicities, in order.
    ///
    /// Processes rows in contiguous `z` slices so active multiplicity planes
    /// are gathered once per `<= 65,536` rows instead of probing 10 strided
    /// 8 MiB lanes per row (for `z > 0`, 8–9 of the 10 planes are empty).
    fn fill_rows(&self, table: &mut impl VmTable, rows: std::ops::Range<usize>) {
        let mut cur = rows.start;
        while cur < rows.end {
            let z = cur >> 16;
            let z_end = ((z + 1) << 16).min(rows.end);
            let mut active: [(usize, Option<&[u64; PLANE_ROWS]>); NUM_LOOKUP_TYPES] =
                [(0, None); NUM_LOOKUP_TYPES];
            let mut n_active = 0usize;
            for type_idx in 0..NUM_LOOKUP_TYPES {
                if let Some(plane) = self.planes[type_idx * NUM_Z + z].as_deref() {
                    active[n_active] = (type_mu_column(type_idx), Some(plane));
                    n_active += 1;
                }
            }
            let active = &active[..n_active];
            let z32 = z as u32;
            let z_zero = z32 == 0;
            for row_idx in cur..z_end {
                let x = (row_idx & 0xFF) as u32;
                let y = ((row_idx >> 8) & 0xFF) as u32;
                table.set_byte(row_idx, cols::X, x as u8);
                table.set_byte(row_idx, cols::Y, y as u8);
                table.set_byte(row_idx, cols::Z, z32 as u8);
                table.set_byte(row_idx, cols::AND, (x & y) as u8);
                table.set_byte(row_idx, cols::OR, (x | y) as u8);
                table.set_byte(row_idx, cols::XOR, (x ^ y) as u8);
                let msb8 = (x >> 7) & 1;
                let halfword = x + y * 256;
                let msb16 = (halfword >> 15) & 1;
                table.set_bool(row_idx, cols::MSB8, msb8 == 1);
                table.set_bool(row_idx, cols::MSB16, msb16 == 1);
                table.set_bool(row_idx, cols::ZERO, z_zero && x == 0 && y == 0);
                let sll = if z_zero {
                    halfword
                } else {
                    (halfword << z32) & 0xFFFF
                };
                let sllc = if z_zero { 0 } else { halfword >> (16 - z32) };
                table.set_half(row_idx, cols::SLL, sll as u16);
                table.set_half(row_idx, cols::SLLC, sllc as u16);
                let cell = row_idx & 0xFFFF;
                for &(mu_col, plane) in active {
                    if let Some(plane) = plane {
                        let count = plane[cell];
                        if count != 0 {
                            table.set_fe(row_idx, mu_col, FE::from(count));
                        }
                    }
                }
            }
            cur = z_end;
        }
    }
}

/// Cells of one lookup type with `z = 0`: every `(x, y)`.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
const PLANE_ROWS: usize = 256 * 256;

/// A table's share of the BITWISE multiplicities, counted as the table is
/// built and added to the histogram after ([`BitwiseHistogram::merge_plane`]):
/// the lookups with `z = 0` of every type in a dense array (5 MiB, against the
/// histogram's 80), any other kept aside, so none is lost.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) struct BitwisePlane {
    counters: Box<[u64]>,
    off_plane: Vec<(BitwiseOperation, u64)>,
}

#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
impl BitwisePlane {
    #[allow(clippy::new_without_default)]
    pub(crate) fn new() -> Self {
        Self {
            counters: vec![0u64; PLANE_ROWS * NUM_LOOKUP_TYPES].into_boxed_slice(),
            off_plane: Vec::new(),
        }
    }

    /// Adds `n` occurrences of one lookup.
    #[inline]
    pub(crate) fn bump_n(&mut self, op: BitwiseOperation, n: u64) {
        if op.z == 0 {
            let idx = lookup_type_index(op.lookup_type) * PLANE_ROWS + row_index(op.x, op.y, 0);
            self.counters[idx] += n;
        } else {
            self.off_plane.push((op, n));
        }
    }
}

/// Types of lookups the BITWISE table provides.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BitwiseOperationType {
    Msb8,
    Msb16,
    Zero,
    AreBytes,
    IsHalf,
    IsB20,
    Hwsl,
    ByteAluAnd,
    ByteAluOr,
    ByteAluXor,
}

impl BitwiseOperationType {
    /// Every lookup type exactly once, in [`lookup_type_index`] order (the
    /// compile-time guard next to [`type_mu_column`] enforces this). The array
    /// length is the single origin of [`NUM_LOOKUP_TYPES`].
    pub(crate) const ALL: [Self; 10] = [
        Self::Msb8,
        Self::Msb16,
        Self::Zero,
        Self::AreBytes,
        Self::IsHalf,
        Self::IsB20,
        Self::Hwsl,
        Self::ByteAluAnd,
        Self::ByteAluOr,
        Self::ByteAluXor,
    ];
}

/// A lookup request to the BITWISE precomputed table.
///
/// The BITWISE table has 2^20 rows indexed by `(x, y, z)`.
/// Each row contains precomputed results for various operations.
///
/// # Fields (matching spec column names)
/// - `lookup_type`: Which operation result to look up
/// - `x`: Byte input (0-255)
/// - `y`: Byte input (0-255)
/// - `z`: 4-bit value (0-15), shift amount for HWSL
///
/// # How inputs map to operations
/// - AND/OR/XOR: `x OP y`
/// - MSB8: MSB of `x`
/// - MSB16: MSB of halfword `x + y * 256`
/// - ARE_BYTES: Range check both `x` and `y`; use `y = 0` for a single byte
/// - IS_HALF: Range check on `x + y * 256`
/// - HWSL: Shift `x + y * 256` by `z` bits, returning [SLL, SLLC] as a pair
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BitwiseOperation {
    pub lookup_type: BitwiseOperationType,
    pub x: u8,
    pub y: u8,
    pub z: u8,
}

impl BitwiseOperation {
    /// Create a new bitwise operation.
    pub fn new(lookup_type: BitwiseOperationType, x: u8, y: u8, z: u8) -> Self {
        debug_assert!(z < 16, "z must be in range [0, 16)");
        Self {
            lookup_type,
            x,
            y,
            z,
        }
    }

    /// Create an operation for byte ops (AND, OR, XOR) where z is unused.
    pub fn byte_op(lookup_type: BitwiseOperationType, x: u8, y: u8) -> Self {
        Self::new(lookup_type, x, y, 0)
    }

    /// Create an operation for single-byte ops (MSB8, ARE_BYTES with y=0).
    pub fn single_byte(lookup_type: BitwiseOperationType, x: u8) -> Self {
        Self::new(lookup_type, x, 0, 0)
    }

    /// Create an operation for halfword ops (MSB16, IS_HALF).
    pub fn halfword(lookup_type: BitwiseOperationType, x: u8, y: u8) -> Self {
        Self::new(lookup_type, x, y, 0)
    }

    /// Create a ZERO lookup for a value up to 20 bits.
    /// Value is decomposed as: x + 256*y + 65536*z.
    pub fn zero(value: u32) -> Self {
        assert!(value < (1 << 20), "ZERO value must fit in 20 bits");
        let x = (value & 0xFF) as u8;
        let y = ((value >> 8) & 0xFF) as u8;
        let z = ((value >> 16) & 0xF) as u8;
        Self::new(BitwiseOperationType::Zero, x, y, z)
    }

    /// Create an operation for HWSL shift lookups.
    pub fn shift_op(lookup_type: BitwiseOperationType, x: u8, y: u8, z: u8) -> Self {
        Self::new(lookup_type, x, y, z)
    }

    /// Create an IS_B20 operation for 20-bit range checks.
    /// Value is packed as: x + 256*y + 65536*z (where z is 4 bits).
    pub fn b20(x: u8, y: u8, z: u8) -> Self {
        debug_assert!(z < 16, "z must be 4-bit value for IS_B20");
        Self::new(BitwiseOperationType::IsB20, x, y, z)
    }
}

// =========================================================================
// Bus interactions
// =========================================================================

/// Creates all bus interactions for the BITWISE table.
///
/// The BITWISE table is a **receiver** for all lookups (negative multiplicity
/// in the spec corresponds to receiving lookups from other tables).
pub fn bus_interactions() -> Vec<BusInteraction> {
    vec![
        // MSB8[X] -> MSB8
        BusInteraction::receiver(
            BusId::Msb8,
            Multiplicity::Column(cols::MU_MSB8),
            vec![
                BusValue::Packed {
                    start_column: cols::X,
                    packing: Packing::Direct,
                },
                BusValue::Packed {
                    start_column: cols::MSB8,
                    packing: Packing::Direct,
                },
            ],
        ),
        // MSB16[X + 256*Y] -> MSB16
        // Input is packed as Word2L (X + 2^8 * Y would need custom, but spec says X + 256*Y)
        // Since X and Y are bytes, we use a linear combination
        BusInteraction::receiver(
            BusId::Msb16,
            Multiplicity::Column(cols::MU_MSB16),
            vec![
                // X + 256*Y as linear combination
                BusValue::linear(vec![
                    stark::lookup::LinearTerm::Column {
                        coefficient: 1,
                        column: cols::X,
                    },
                    stark::lookup::LinearTerm::Column {
                        coefficient: 256,
                        column: cols::Y,
                    },
                ]),
                BusValue::Packed {
                    start_column: cols::MSB16,
                    packing: Packing::Direct,
                },
            ],
        ),
        // ZERO[X + 256*Y + 65536*Z] -> ZERO
        BusInteraction::receiver(
            BusId::Zero,
            Multiplicity::Column(cols::MU_ZERO),
            vec![
                BusValue::linear(vec![
                    stark::lookup::LinearTerm::Column {
                        coefficient: 1,
                        column: cols::X,
                    },
                    stark::lookup::LinearTerm::Column {
                        coefficient: 256,
                        column: cols::Y,
                    },
                    stark::lookup::LinearTerm::Column {
                        coefficient: 65536,
                        column: cols::Z,
                    },
                ]),
                BusValue::Packed {
                    start_column: cols::ZERO,
                    packing: Packing::Direct,
                },
            ],
        ),
        // ARE_BYTES[X, Y] - range check two byte values, no output.
        // Single-byte checks (spec template `IS_BYTE<X>`) send Y=0.
        BusInteraction::receiver(
            BusId::AreBytes,
            Multiplicity::Column(cols::MU_ARE_BYTES),
            vec![
                BusValue::Packed {
                    start_column: cols::X,
                    packing: Packing::Direct,
                },
                BusValue::Packed {
                    start_column: cols::Y,
                    packing: Packing::Direct,
                },
            ],
        ),
        // IS_HALF[X + 256*Y] - range check for halfword
        BusInteraction::receiver(
            BusId::IsHalfword,
            Multiplicity::Column(cols::MU_IS_HALF),
            vec![BusValue::linear(vec![
                stark::lookup::LinearTerm::Column {
                    coefficient: 1,
                    column: cols::X,
                },
                stark::lookup::LinearTerm::Column {
                    coefficient: 256,
                    column: cols::Y,
                },
            ])],
        ),
        // IS_B20[X + 256*Y + 65536*Z] - range check for 20-bit
        BusInteraction::receiver(
            BusId::IsB20,
            Multiplicity::Column(cols::MU_IS_B20),
            vec![BusValue::linear(vec![
                stark::lookup::LinearTerm::Column {
                    coefficient: 1,
                    column: cols::X,
                },
                stark::lookup::LinearTerm::Column {
                    coefficient: 256,
                    column: cols::Y,
                },
                stark::lookup::LinearTerm::Column {
                    coefficient: 65536,
                    column: cols::Z,
                },
            ])],
        ),
        // HWSL[X + 256*Y, Z] -> [SLL, SLLC]
        BusInteraction::receiver(
            BusId::Hwsl,
            Multiplicity::Column(cols::MU_HWSL),
            vec![
                BusValue::linear(vec![
                    stark::lookup::LinearTerm::Column {
                        coefficient: 1,
                        column: cols::X,
                    },
                    stark::lookup::LinearTerm::Column {
                        coefficient: 256,
                        column: cols::Y,
                    },
                ]),
                BusValue::Packed {
                    start_column: cols::Z,
                    packing: Packing::Direct,
                },
                BusValue::Packed {
                    start_column: cols::SLL,
                    packing: Packing::Direct,
                },
                BusValue::Packed {
                    start_column: cols::SLLC,
                    packing: Packing::Direct,
                },
            ],
        ),
        // BYTE_ALU[opsel, X, Y] -> out.
        // Unifies AND/OR/XOR into one bus keyed by the `alu_op` descriptor.
        // Implemented as one receiver per opsel, reusing the precomputed
        // AND/OR/XOR result columns (the "single 2^20 column" in bitwise.typ is
        // an optimization note, not a requirement).
        BusInteraction::receiver(
            BusId::ByteAlu,
            Multiplicity::Column(cols::MU_BYTE_ALU_AND),
            vec![
                BusValue::constant(alu_op::AND as u64),
                BusValue::Packed {
                    start_column: cols::X,
                    packing: Packing::Direct,
                },
                BusValue::Packed {
                    start_column: cols::Y,
                    packing: Packing::Direct,
                },
                BusValue::Packed {
                    start_column: cols::AND,
                    packing: Packing::Direct,
                },
            ],
        ),
        BusInteraction::receiver(
            BusId::ByteAlu,
            Multiplicity::Column(cols::MU_BYTE_ALU_OR),
            vec![
                BusValue::constant(alu_op::OR as u64),
                BusValue::Packed {
                    start_column: cols::X,
                    packing: Packing::Direct,
                },
                BusValue::Packed {
                    start_column: cols::Y,
                    packing: Packing::Direct,
                },
                BusValue::Packed {
                    start_column: cols::OR,
                    packing: Packing::Direct,
                },
            ],
        ),
        BusInteraction::receiver(
            BusId::ByteAlu,
            Multiplicity::Column(cols::MU_BYTE_ALU_XOR),
            vec![
                BusValue::constant(alu_op::XOR as u64),
                BusValue::Packed {
                    start_column: cols::X,
                    packing: Packing::Direct,
                },
                BusValue::Packed {
                    start_column: cols::Y,
                    packing: Packing::Direct,
                },
                BusValue::Packed {
                    start_column: cols::XOR,
                    packing: Packing::Direct,
                },
            ],
        ),
    ]
}

#[cfg(test)]
mod kept_tests {
    use super::*;
    use std::sync::OnceLock;

    /// A cell's maker that asks for the same cell on its own thread (as a pool
    /// thread waiting on the maker's parallel work can) gets an answer: the
    /// cell is not held while its value is made.
    ///
    /// Mutation: `get_or_init` in place of [`kept_or_made`] (the inner ask
    /// waits on, or panics at, the initialization on its own stack).
    #[test]
    fn a_maker_asking_for_its_own_cell_is_answered() {
        let cell = OnceLock::new();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let outer = *kept_or_made(&cell, || *kept_or_made(&cell, || 7u64) + 1);
            let _ = tx.send((outer, cell.get().copied()));
        });
        let (outer, kept) = rx
            .recv_timeout(std::time::Duration::from_secs(20))
            .expect("the maker is answered");
        assert_eq!((outer, kept), (7, Some(7)), "the first made value is kept");
    }

    /// Two threads asking for BITWISE's kept columns at once, both on a cold
    /// cell, both get [`preprocessed_columns`].
    #[test]
    fn two_cold_first_asks_for_the_kept_columns_agree() {
        let barrier = std::sync::Barrier::new(2);
        let (a, b) = std::thread::scope(|scope| {
            let ask = || {
                barrier.wait();
                kept_preprocessed_columns()
            };
            let a = scope.spawn(ask);
            let b = scope.spawn(ask);
            (a.join().unwrap(), b.join().unwrap())
        });
        let made = preprocessed_columns();
        assert!(a == made && b == made, "the kept columns are the made ones");
    }
}
