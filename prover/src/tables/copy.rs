//! COPY implements memcpy, memmove, memset and write. Each row moves one or eight bytes, with
//! timestamp and operands chained on [`BusId::CopyNext`]. The ECALL bus binds the mutually
//! exclusive mode flags to the syscall number.
//!
//! ## Timestamp order
//!
//! ```text
//! read_ts  = T + is_set
//! write_ts = T + 1 - is_set
//! ```
//!
//! Copies read the entire source at `T` before writing at `T+1`, preserving memmove's snapshot
//! semantics. Memset's stub seeds eight bytes and passes `dst = src + 8`. Writing at `T` lets the
//! next read at `T+1` observe those writes and propagate the seed. The gap is enforced by `set_gap`
//! so reads cannot self-match writes and leave the value free.
//!
//! ## ABI and chain
//!
//! The Memw register tuple reads `dst` from x10 for memory calls and x254 for write. Memory calls
//! return `dst`. Write advances x254 by the count and reads stdout (x10 = 1) before returning the
//! count there. x11 and x12 supply the source and count.
//!
//! A wide row with fewer than eight bytes left would borrow, which the end constraints allow only
//! on a zero-length first row. Other rows may be narrow. The chain ends on the last copying row or
//! the zero-length first row. The executor limits copy length to 256 bytes, while the trace
//! constrains only the chain's arithmetic.
//!
//! The final carry constraints reject source, destination and memset-gap wraparound that ordinary
//! ADD and the Memory bus would permit.
//!
//! ## Public output
//!
//! Each Commit pair uses the low word of the running output index. This is sufficient because
//! `register::halted_fini` pins x254 to the public output length below `2^32` and the index only
//! advances. Honest runs are bounded by `MAX_PUBLIC_OUTPUT_TOTAL_SIZE`.
use stark::constraints::builder::{ConstraintBuilder, ConstraintSet};
use stark::lookup::{BusInteraction, BusValue, LinearTerm, Multiplicity, Packing};
use stark::trace::TraceTable;

use crate::constraints::templates::{
    AddLinearTerm, AddOperand, add_pair_carry_hi, emit_add_pair, emit_is_bit,
};

use executor::vm::instruction::execution::{
    DMA_MEMCPY_SYSCALL_NUMBER, DMA_MEMSET_GAP, DMA_MEMSET_SYSCALL_NUMBER,
};

use super::gpack::{TraceForm, WidthHint, generate_main};
use super::types::{BusId, FE, GoldilocksExtension, GoldilocksField, VmTable};

/// `write(2)`, the one ECALL number this chip serves that is not an extension.
const WRITE_SYSCALL_NUMBER: u64 = 64;

const MEMCPY_LO32: i64 = (DMA_MEMCPY_SYSCALL_NUMBER & 0xFFFF_FFFF) as i64;
const MEMCPY_HI32: i64 = (DMA_MEMCPY_SYSCALL_NUMBER >> 32) as i64;
const MEMSET_LO32: i64 = (DMA_MEMSET_SYSCALL_NUMBER & 0xFFFF_FFFF) as i64;
const MEMSET_HI32: i64 = (DMA_MEMSET_SYSCALL_NUMBER >> 32) as i64;
const WRITE_LO32: i64 = (WRITE_SYSCALL_NUMBER & 0xFFFF_FFFF) as i64;
const WRITE_HI32: i64 = (WRITE_SYSCALL_NUMBER >> 32) as i64;

/// `x10 + 244·is_write`: the register `dst` is read from, and `dst_res` written to.
const DST_REGISTER_BASE: u8 = 10;
const DST_REGISTER_WRITE_OFFSET: i64 = 244;

pub mod cols {
    pub const TIMESTAMP_0: usize = 0;
    pub const TIMESTAMP_1: usize = 1;

    pub const VALUE_0: usize = 2;
    pub const VALUE: [usize; 8] = [
        VALUE_0,
        VALUE_0 + 1,
        VALUE_0 + 2,
        VALUE_0 + 3,
        VALUE_0 + 4,
        VALUE_0 + 5,
        VALUE_0 + 6,
        VALUE_0 + 7,
    ];

    pub const SRC_0: usize = 10;
    pub const SRC_1: usize = 11;
    /// `src + step`, four halfwords. The `ADD` leaves the carry out of the high limb
    /// free; constraints 37 and 38 pin it to zero on every row that moves a byte, so
    /// a chain cannot walk past the top of the address space. See the end of `eval`.
    pub const SRC_INCR_0: usize = 12;

    pub const DST_0: usize = 16;
    pub const DST_1: usize = 17;
    /// `dst + step`; see [`SRC_INCR_0`].
    pub const DST_INCR_0: usize = 18;

    pub const COUNT_0: usize = 22;
    pub const COUNT_1: usize = 23;
    /// `count - step`, four halfwords. The zero-length call relies on the wraparound
    /// to `-1`, and that borrow is `count_borrows[1]`, the proxy for `end`.
    pub const COUNT_DECR_0: usize = 24;

    /// `dst + count · is_write`, four halfwords: the value written back to
    /// `x10 + 244·is_write`.
    pub const DST_RES_0: usize = 28;

    pub const FIRST: usize = 32;
    pub const END: usize = 33;
    /// `1` when this row moves a single byte rather than eight.
    pub const SINGLE: usize = 34;

    /// Decoded functionality. `is_cpy = mu - is_set - is_write` is implied.
    pub const IS_SET: usize = 35;
    pub const IS_WRITE: usize = 36;
    /// `first · is_write` — the `x10` file-descriptor check.
    pub const FIRST_WRITE: usize = 37;

    pub const MU: usize = 38;

    /// `(mu - count_borrows[1]) · is_write` — the COMMIT-domain write.
    pub const MU_COM: usize = 39;
    /// `mu_com · (1 - single)` — lanes 1..7 of the COMMIT-domain write. Without it a
    /// one-byte `write` row would send seven spurious `(index, 0)` pairs and corrupt
    /// the public-output fingerprint.
    pub const MU_COM_WIDE: usize = 40;

    pub const NUM_COLUMNS: usize = 41;
}

/// Which functionality a row is running.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Functionality {
    /// `memcpy` / `memmove`: RAM → RAM, snapshot order.
    Copy,
    /// `memset`: RAM → RAM, inverted order, so the fill propagates.
    Set,
    /// `write`: RAM → COMMIT domain, snapshot order.
    Write,
}

/// One row: `1` or `8` bytes, or the degenerate zero-length row.
#[derive(Debug, Clone)]
pub struct CopyOperation {
    pub timestamp: u64,
    pub src: u64,
    /// For `Write` this is the COMMIT-domain address (the global byte index).
    pub dst: u64,
    /// Remaining byte count including this row's bytes; `0` only on a zero-length call.
    pub count: u64,
    pub width: u8,
    pub first: bool,
    pub end: bool,
    pub functionality: Functionality,
    /// The bytes moved, zero-padded past `width`.
    pub value: [u8; 8],
}

impl CopyOperation {
    /// `read_ts = T + is_set`, `write_ts = T + 1 - is_set`.
    pub fn read_timestamp(&self) -> u64 {
        self.timestamp + u64::from(self.functionality == Functionality::Set)
    }

    pub fn write_timestamp(&self) -> u64 {
        self.timestamp + 1 - u64::from(self.functionality == Functionality::Set)
    }

    /// `dst + count · is_write`, the value written back to `x10`/`x254`.
    pub fn dst_res(&self) -> u64 {
        match self.functionality {
            Functionality::Write => self.dst.wrapping_add(self.count),
            _ => self.dst,
        }
    }
}

/// Generates the COPY trace. One row per operation, padded to the next power of
/// two (min 4). Padding rows carry `count = 8` and `src_incr = dst_incr = 8`, which
/// is what keeps the unconditional address/count relations and both borrows at zero.
pub fn generate_copy_trace(
    ops: &[CopyOperation],
) -> TraceTable<GoldilocksField, GoldilocksExtension> {
    generate_copy_trace_as(ops, TraceForm::Wide)
}

/// The widths COPY traces needed so far in this process (`tables::gpack`).
pub(crate) static WIDTHS: WidthHint = WidthHint::new();

/// [`generate_copy_trace`] in `form` (`tables::gpack`).
pub fn generate_copy_trace_as(
    ops: &[CopyOperation],
    form: TraceForm,
) -> TraceTable<GoldilocksField, GoldilocksExtension> {
    generate_copy_rows_as(ops, ops.len().next_power_of_two().max(4), form)
}

/// Whether [`generate_copy_rows_as`] in `form` writes its rows packed, with no
/// 64-bit table on the way: in [`TraceForm::Narrow`] once an earlier COPY
/// trace of this process left its widths (`tables::gpack`).
pub(crate) fn rows_written_packed(form: TraceForm) -> bool {
    matches!(
        super::gpack::Plan::new(form, &WIDTHS, cols::NUM_COLUMNS),
        super::gpack::Plan::Write(_)
    )
}

/// Builds `num_rows` COPY rows from the ops, then pads. Each row depends only on its op, so table
/// cuts use CopyNext to carry the timestamp and running `(src, dst, count)` across the boundary.
pub fn generate_copy_rows_as(
    ops: &[CopyOperation],
    num_rows: usize,
    form: TraceForm,
) -> TraceTable<GoldilocksField, GoldilocksExtension> {
    debug_assert!(ops.len() <= num_rows);
    generate_main!(form, &WIDTHS, num_rows, cols::NUM_COLUMNS, |table| {
        for (row_idx, op) in ops.iter().enumerate() {
            let width = u64::from(op.width);
            table.set_dword_wl(row_idx, cols::TIMESTAMP_0, op.timestamp);

            for (column, &byte) in cols::VALUE.iter().zip(&op.value) {
                table.set_byte(row_idx, *column, byte);
            }

            table.set_dword_wl(row_idx, cols::SRC_0, op.src);
            table.set_dword_hl(row_idx, cols::SRC_INCR_0, op.src.wrapping_add(width));

            table.set_dword_wl(row_idx, cols::DST_0, op.dst);
            table.set_dword_hl(row_idx, cols::DST_INCR_0, op.dst.wrapping_add(width));

            table.set_dword_wl(row_idx, cols::COUNT_0, op.count);
            table.set_dword_hl(row_idx, cols::COUNT_DECR_0, op.count.wrapping_sub(width));

            table.set_dword_hl(row_idx, cols::DST_RES_0, op.dst_res());

            table.set_bool(row_idx, cols::FIRST, op.first);
            table.set_bool(row_idx, cols::END, op.end);
            table.set_bool(row_idx, cols::SINGLE, op.width == 1);
            table.set_fe(row_idx, cols::MU, FE::one());

            let is_set = op.functionality == Functionality::Set;
            let is_write = op.functionality == Functionality::Write;
            table.set_bool(row_idx, cols::IS_SET, is_set);
            table.set_bool(row_idx, cols::IS_WRITE, is_write);
            table.set_bool(row_idx, cols::FIRST_WRITE, op.first && is_write);

            // `mu - count_borrows[1]`: the row copies unless it is the degenerate
            // zero-length row, which is the only one that borrows out of `count - step`.
            let copies = op.count != 0;
            table.set_bool(row_idx, cols::MU_COM, copies && is_write);
            table.set_bool(
                row_idx,
                cols::MU_COM_WIDE,
                copies && is_write && op.width == 8,
            );
        }

        for row_idx in ops.len()..num_rows {
            // `single = 0` on padding, so `step = 8` and the three unconditional ADD
            // relations close with `count = src_incr = dst_incr = 8` and everything else
            // zero. Both borrows are then zero, so no padding row touches the memory bus.
            table.set_fe(row_idx, cols::COUNT_0, FE::from(8u64));
            table.set_fe(row_idx, cols::SRC_INCR_0, FE::from(8u64));
            table.set_fe(row_idx, cols::DST_INCR_0, FE::from(8u64));
        }
    })
}

/// The `count - step` borrows are expressions. Expand `mu - count_borrows[1]` over the input
/// columns because bus multiplicities must be linear.
mod borrow_consts {
    use crate::constraints::templates::INV_SHIFT_32;
    const P: u128 = 0xFFFF_FFFF_0000_0001;
    const fn neg(x: u64) -> u64 {
        (P - x as u128) as u64
    }
    const fn mul(a: u64, b: u64) -> u64 {
        ((a as u128 * b as u128) % P) as u64
    }
    /// `2^-32`
    pub const INV_2_32: u64 = INV_SHIFT_32;
    /// `2^-16` (as `2^16 · 2^-32`)
    pub const INV_2_16: u64 = mul(1 << 16, INV_2_32);
    /// `2^-64`
    pub const INV_2_64: u64 = mul(INV_2_32, INV_2_32);
    /// `2^-48`
    pub const INV_2_48: u64 = mul(INV_2_16, INV_2_32);
    pub const NEG_INV_2_32: u64 = neg(INV_2_32);
    pub const NEG_INV_2_64: u64 = neg(INV_2_64);
    pub const NEG_SEVEN_INV_2_64: u64 = neg(mul(7, INV_2_64));
    pub const EIGHT_INV_2_64: u64 = mul(8, INV_2_64);
    /// `8 / 2^64 = -2^35` in the field: `2^-64 = -2^32`, since `2^96 = -1`.
    pub const EIGHT_INV_2_64_SIGNED: i64 = -(1 << 35);
}

/// `count_borrows[1]`, the borrow out of `count - step`, as a linear form.
///
/// ```text
/// borrow_0 = (count_decr_lo + step - count_0) / 2^32
/// borrow_1 = (count_decr_hi + borrow_0 - count_1) / 2^32
/// ```
///
/// expanded over the four `count_decr` halfwords, the two `count` words and `single`.
/// `8 / 2^64` is `-2^35` in the field, which is how a term that looks like it could
/// not fit an `i64` constant fits one comfortably. On a padding row it cancels
/// against `-count_0 / 2^64 = 2^35` exactly, which is what the `count = 8` padding
/// is for.
fn count_borrow_1_terms() -> Vec<LinearTerm> {
    use borrow_consts::*;
    vec![
        LinearTerm::ColumnUnsigned {
            coefficient: INV_2_32,
            column: cols::COUNT_DECR_0 + 2,
        },
        LinearTerm::ColumnUnsigned {
            coefficient: INV_2_16,
            column: cols::COUNT_DECR_0 + 3,
        },
        LinearTerm::ColumnUnsigned {
            coefficient: NEG_INV_2_32,
            column: cols::COUNT_1,
        },
        LinearTerm::ColumnUnsigned {
            coefficient: INV_2_64,
            column: cols::COUNT_DECR_0,
        },
        LinearTerm::ColumnUnsigned {
            coefficient: INV_2_48,
            column: cols::COUNT_DECR_0 + 1,
        },
        LinearTerm::ColumnUnsigned {
            coefficient: NEG_INV_2_64,
            column: cols::COUNT_0,
        },
        LinearTerm::ColumnUnsigned {
            coefficient: NEG_SEVEN_INV_2_64,
            column: cols::SINGLE,
        },
        LinearTerm::Constant(EIGHT_INV_2_64_SIGNED),
    ]
}

/// `mu - count_borrows[1]`, the multiplicity of the two memory accesses.
fn mu_minus_borrow() -> Multiplicity {
    let mut terms = vec![LinearTerm::Column {
        coefficient: 1,
        column: cols::MU,
    }];
    terms.extend(negate(count_borrow_1_terms()));
    Multiplicity::Linear(terms)
}

fn negate(terms: Vec<LinearTerm>) -> Vec<LinearTerm> {
    const P: u128 = 0xFFFF_FFFF_0000_0001;
    terms
        .into_iter()
        .map(|term| match term {
            LinearTerm::Column {
                coefficient,
                column,
            } => LinearTerm::Column {
                coefficient: -coefficient,
                column,
            },
            LinearTerm::ColumnUnsigned {
                coefficient,
                column,
            } => LinearTerm::ColumnUnsigned {
                coefficient: (P - coefficient as u128) as u64,
                column,
            },
            LinearTerm::Constant(c) => LinearTerm::Constant(-c),
        })
        .collect()
}

/// A MEMW register access (`is_register = 1`, width 2) on the 24-element tuple:
/// `[old[8], is_register, address[2], value[8], timestamp[2], w2, w4, w8]`.
///
/// `address` is a `BusValue` rather than a constant because `copy:c:read_dst`
/// addresses `x10` or `x254` depending on `is_write`.
fn memw_register(address: BusValue, old: [BusValue; 2], value: [BusValue; 2]) -> Vec<BusValue> {
    let pad6 = || (0..6).map(|_| BusValue::constant(0));
    let mut tuple = Vec::with_capacity(24);
    tuple.extend(old);
    tuple.extend(pad6());
    tuple.push(BusValue::constant(1)); // is_register
    tuple.push(address);
    tuple.push(BusValue::constant(0)); // address high limb
    tuple.extend(value);
    tuple.extend(pad6());
    tuple.push(BusValue::Packed {
        start_column: cols::TIMESTAMP_0,
        packing: Packing::Direct,
    });
    tuple.push(BusValue::Packed {
        start_column: cols::TIMESTAMP_1,
        packing: Packing::Direct,
    });
    tuple.push(BusValue::constant(1)); // w2
    tuple.push(BusValue::constant(0)); // w4
    tuple.push(BusValue::constant(0)); // w8
    tuple
}

fn direct(column: usize) -> BusValue {
    BusValue::Packed {
        start_column: column,
        packing: Packing::Direct,
    }
}

/// The two 32-bit words of a `DWordHL` quadruple, as the `DWordWL` the bus wants.
fn word2l_pair(start_column: usize) -> [BusValue; 2] {
    [
        BusValue::Packed {
            start_column,
            packing: Packing::Word2L,
        },
        BusValue::Packed {
            start_column: start_column + 2,
            packing: Packing::Word2L,
        },
    ]
}

/// `T + offset + coefficient · is_set`, the timestamp-order customisation.
fn timestamp_with_order(offset: i64, is_set_coefficient: i64) -> BusValue {
    BusValue::linear(vec![
        LinearTerm::Column {
            coefficient: 1,
            column: cols::TIMESTAMP_0,
        },
        LinearTerm::Column {
            coefficient: is_set_coefficient,
            column: cols::IS_SET,
        },
        LinearTerm::Constant(offset),
    ])
}

fn value_columns() -> Vec<BusValue> {
    cols::VALUE.iter().map(|&column| direct(column)).collect()
}

fn halfword(column: usize, multiplicity: Multiplicity) -> BusInteraction {
    BusInteraction::sender(BusId::IsHalfword, multiplicity, vec![direct(column)])
}

/// The COPY bus interactions.
pub fn bus_interactions() -> Vec<BusInteraction> {
    let mu_minus_end = Multiplicity::Diff(cols::MU, cols::END);
    let mu_minus_first = Multiplicity::Diff(cols::MU, cols::FIRST);
    let w8 = || {
        BusValue::linear(vec![
            LinearTerm::Constant(1),
            LinearTerm::Column {
                coefficient: -1,
                column: cols::SINGLE,
            },
        ])
    };
    let reg = |index: u8| BusValue::constant(2 * index as u64);

    let mut interactions = vec![
        // The ECALL receive binds the mode selectors to the guest's syscall number: `64` for write,
        // `-30` for copy, `-31` for memset.
        BusInteraction::receiver(
            BusId::Ecall,
            Multiplicity::Column(cols::FIRST),
            vec![
                direct(cols::TIMESTAMP_0),
                direct(cols::TIMESTAMP_1),
                BusValue::linear(vec![
                    LinearTerm::Constant(MEMCPY_LO32),
                    LinearTerm::Column {
                        coefficient: MEMSET_LO32 - MEMCPY_LO32,
                        column: cols::IS_SET,
                    },
                    LinearTerm::Column {
                        coefficient: WRITE_LO32 - MEMCPY_LO32,
                        column: cols::IS_WRITE,
                    },
                ]),
                BusValue::linear(vec![
                    LinearTerm::Constant(MEMCPY_HI32),
                    LinearTerm::Column {
                        coefficient: MEMSET_HI32 - MEMCPY_HI32,
                        column: cols::IS_SET,
                    },
                    LinearTerm::Column {
                        coefficient: WRITE_HI32 - MEMCPY_HI32,
                        column: cols::IS_WRITE,
                    },
                ]),
            ],
        ),
        // 2. Read `src` from x11.
        BusInteraction::sender(
            BusId::Memw,
            Multiplicity::Column(cols::FIRST),
            memw_register(
                reg(11),
                [direct(cols::SRC_0), direct(cols::SRC_1)],
                [direct(cols::SRC_0), direct(cols::SRC_1)],
            ),
        ),
        // 3. Read `count` from x12.
        BusInteraction::sender(
            BusId::Memw,
            Multiplicity::Column(cols::FIRST),
            memw_register(
                reg(12),
                [direct(cols::COUNT_0), direct(cols::COUNT_1)],
                [direct(cols::COUNT_0), direct(cols::COUNT_1)],
            ),
        ),
        // 4. Read `dst` from x10 (the `mem*` destination) or x254 (the running commit
        //    index), and write `dst_res` back: the `void*` those calls return, and the
        //    advanced index a `write` needs. One interaction, selected by `is_write`.
        BusInteraction::sender(
            BusId::Memw,
            Multiplicity::Column(cols::FIRST),
            memw_register(
                BusValue::linear(vec![
                    LinearTerm::Constant(2 * DST_REGISTER_BASE as i64),
                    LinearTerm::Column {
                        coefficient: 2 * DST_REGISTER_WRITE_OFFSET,
                        column: cols::IS_WRITE,
                    },
                ]),
                [direct(cols::DST_0), direct(cols::DST_1)],
                word2l_pair(cols::DST_RES_0),
            ),
        ),
        // 5. On the first row of a `write`, x10 holds the file descriptor and must be
        //    1 (only stdout is supported); the same access returns `count`, the number
        //    of bytes written, because this chip always writes all of them.
        BusInteraction::sender(
            BusId::Memw,
            Multiplicity::Column(cols::FIRST_WRITE),
            memw_register(
                reg(10),
                [BusValue::constant(1), BusValue::constant(0)],
                [direct(cols::COUNT_0), direct(cols::COUNT_1)],
            ),
        ),
        // 6. Chain forward. The selectors ride inside the tuple, so a chain cannot
        //    change functionality half way through it.
        BusInteraction::sender(
            BusId::CopyNext,
            mu_minus_end.clone(),
            vec![
                direct(cols::TIMESTAMP_0),
                direct(cols::TIMESTAMP_1),
                BusValue::Packed {
                    start_column: cols::SRC_INCR_0,
                    packing: Packing::DWordHL,
                },
                BusValue::Packed {
                    start_column: cols::DST_INCR_0,
                    packing: Packing::DWordHL,
                },
                BusValue::Packed {
                    start_column: cols::COUNT_DECR_0,
                    packing: Packing::DWordHL,
                },
                direct(cols::IS_SET),
                direct(cols::IS_WRITE),
            ],
        ),
        // 7. Chain backward.
        BusInteraction::receiver(
            BusId::CopyNext,
            mu_minus_first,
            vec![
                direct(cols::TIMESTAMP_0),
                direct(cols::TIMESTAMP_1),
                BusValue::Packed {
                    start_column: cols::SRC_0,
                    packing: Packing::DWordWL,
                },
                BusValue::Packed {
                    start_column: cols::DST_0,
                    packing: Packing::DWordWL,
                },
                BusValue::Packed {
                    start_column: cols::COUNT_0,
                    packing: Packing::DWordWL,
                },
                direct(cols::IS_SET),
                direct(cols::IS_WRITE),
            ],
        ),
    ];

    // 8-19. `IS_WHH` on the three chained dwords, as four `IS_HALF` each.
    for start in [cols::SRC_INCR_0, cols::DST_INCR_0, cols::COUNT_DECR_0] {
        for k in 0..4 {
            interactions.push(halfword(start + k, Multiplicity::Column(cols::MU)));
        }
    }
    // 20-23. `IS_WHH[dst_res]`, which only the `ADD` of interaction 4 needs, so it is
    // gated on `is_write` exactly as the spec gates it. On a non-write row `dst_res`
    // is pinned equal to `dst` instead.
    for k in 0..4 {
        interactions.push(halfword(
            cols::DST_RES_0 + k,
            Multiplicity::Column(cols::IS_WRITE),
        ));
    }

    interactions.extend([
        // 24. Read the source at `T + is_set`.
        BusInteraction::sender(BusId::Memw, mu_minus_borrow(), {
            let mut values = value_columns();
            let mut tuple = Vec::with_capacity(24);
            tuple.extend(values.iter().cloned());
            tuple.push(BusValue::constant(0)); // is_register
            tuple.push(direct(cols::SRC_0));
            tuple.push(direct(cols::SRC_1));
            tuple.append(&mut values);
            tuple.push(timestamp_with_order(0, 1));
            tuple.push(direct(cols::TIMESTAMP_1));
            tuple.push(BusValue::constant(0)); // w2
            tuple.push(BusValue::constant(0)); // w4
            tuple.push(w8());
            tuple
        }),
        // Write RAM at `T + 1 - is_set`. Subtract `mu_com` because write rows send only on the
        // Commit bus.
        BusInteraction::sender(
            BusId::Memw,
            {
                let Multiplicity::Linear(mut terms) = mu_minus_borrow() else {
                    unreachable!("mu_minus_borrow is Linear")
                };
                terms.push(LinearTerm::Column {
                    coefficient: -1,
                    column: cols::MU_COM,
                });
                Multiplicity::Linear(terms)
            },
            {
                let mut tuple = Vec::with_capacity(16);
                tuple.push(BusValue::constant(0)); // is_register
                tuple.push(direct(cols::DST_0));
                tuple.push(direct(cols::DST_1));
                tuple.extend(value_columns());
                tuple.push(timestamp_with_order(1, -1));
                tuple.push(direct(cols::TIMESTAMP_1));
                tuple.push(BusValue::constant(0)); // w2
                tuple.push(BusValue::constant(0)); // w4
                tuple.push(w8());
                tuple
            },
        ),
    ]);

    // Send one `(index, byte)` per Commit byte. The verifier has only concatenated public output,
    // so row-sized tuples would depend on ECALL boundaries it cannot reconstruct.
    //
    // `mu_com` enables lane 0 and `mu_com_wide` enables lanes 1..7. Narrow rows would otherwise
    // send seven extra pairs.
    let commit_pair = |lane: usize| {
        vec![
            BusValue::linear(vec![
                LinearTerm::Column {
                    coefficient: 1,
                    column: cols::DST_0,
                },
                LinearTerm::Constant(lane as i64),
            ]),
            direct(cols::VALUE[lane]),
        ]
    };
    interactions.push(BusInteraction::sender(
        BusId::Commit,
        Multiplicity::Column(cols::MU_COM),
        commit_pair(0),
    ));
    for lane in 1..8 {
        interactions.push(BusInteraction::sender(
            BusId::Commit,
            Multiplicity::Column(cols::MU_COM_WIDE),
            commit_pair(lane),
        ));
    }

    interactions
}

/// The COPY constraints.
#[derive(Clone, Copy)]
pub struct CopyConstraints;

impl ConstraintSet<GoldilocksField, GoldilocksExtension> for CopyConstraints {
    fn eval<B: ConstraintBuilder<GoldilocksField, GoldilocksExtension>>(&self, b: &mut B) {
        // `bits`: copy:c:range_first / range_end / range_single / range_mu, and
        // `flags`: copy:c:range_is_set / range_is_write.
        emit_is_bit(b, 0, cols::FIRST, None);
        emit_is_bit(b, 1, cols::END, None);
        emit_is_bit(b, 2, cols::SINGLE, None);
        emit_is_bit(b, 3, cols::MU, None);
        emit_is_bit(b, 4, cols::IS_SET, None);
        emit_is_bit(b, 5, cols::IS_WRITE, None);

        let one = b.one();
        let first = b.main(0, cols::FIRST);
        let end = b.main(0, cols::END);
        let mu = b.main(0, cols::MU);
        let single = b.main(0, cols::SINGLE);
        let is_set = b.main(0, cols::IS_SET);
        let is_write = b.main(0, cols::IS_WRITE);

        // copy:c:first_or_end_implies_mu. An active row is implied by first or end,
        // which keeps the chain multiplicities `mu - first` and `mu - end` binary.
        b.emit_base(
            6,
            (first.clone() + end.clone()) * (one.clone() - mu.clone()),
        );
        // copy:c:one_hot, copy:c:functionality_implies_mu, copy:c:first_write. The
        // functionality is one-hot and only set on active rows.
        b.emit_base(7, is_set.clone() * is_write.clone());
        b.emit_base(
            8,
            (is_set.clone() + is_write.clone()) * (one.clone() - mu.clone()),
        );
        b.emit_base(
            9,
            b.main(0, cols::FIRST_WRITE) - first.clone() * is_write.clone(),
        );

        let step = AddOperand::linear(
            &[
                AddLinearTerm::Constant(8),
                AddLinearTerm::Column {
                    coefficient: -7,
                    column: cols::SINGLE,
                },
            ],
            &[],
        );

        // ADD checks each carry as a bit. The final constraints must forbid the high carries
        // because the independent count would let a wrapping chain terminate normally.
        emit_add_pair(
            b,
            10,
            &[],
            &AddOperand::dword(cols::SRC_0),
            &step,
            &AddOperand::from_dword_hl(cols::SRC_INCR_0),
        );
        emit_add_pair(
            b,
            12,
            &[],
            &AddOperand::dword(cols::DST_0),
            &step,
            &AddOperand::from_dword_hl(cols::DST_INCR_0),
        );
        // copy:c:count_borrows: `count_decr + step = count`, the `SUB` the spec inlines.
        // The two carries are `count_borrows`, the borrows
        // out of `count - step`; `count_borrows[1]` is what `restrict_end` reads.
        emit_add_pair(
            b,
            14,
            &[],
            &AddOperand::from_dword_hl(cols::COUNT_DECR_0),
            &step,
            &AddOperand::dword(cols::COUNT_0),
        );

        // copy:c:dst_res_is_write and copy:c:dst_res_non_write.
        emit_add_pair(
            b,
            16,
            &[cols::IS_WRITE],
            &AddOperand::dword(cols::DST_0),
            &AddOperand::dword(cols::COUNT_0),
            &AddOperand::from_dword_hl(cols::DST_RES_0),
        );
        let dst_res_lo =
            b.main(0, cols::DST_RES_0) + b.const_base(1 << 16) * b.main(0, cols::DST_RES_0 + 1);
        let dst_res_hi =
            b.main(0, cols::DST_RES_0 + 2) + b.const_base(1 << 16) * b.main(0, cols::DST_RES_0 + 3);
        b.emit_base(
            18,
            (one.clone() - is_write.clone()) * (dst_res_lo - b.main(0, cols::DST_0)),
        );
        b.emit_base(
            19,
            (one.clone() - is_write) * (dst_res_hi - b.main(0, cols::DST_1)),
        );

        // On `is_set` rows, `dst = src + 8` pins the copied value: reads observe this call's
        // earlier writes, back to the seed. At `dst == src`, Memory closes on `value == value`,
        // freeing all eight lanes for arbitrary writes. The exact gap fixes the forward direction.
        // ADD assumes canonical address limbs, supplied through Memory by PAGE's preprocessed
        // offsets or the GLOBAL_MEMORY genesis chain. Preserve that source of canonicality when
        // adding Memw producers or Memory endpoints, or the gap holds only in the field.
        emit_add_pair(
            b,
            20,
            &[cols::IS_SET],
            &AddOperand::dword(cols::SRC_0),
            &AddOperand::constant(DMA_MEMSET_GAP as i64),
            &AddOperand::dword(cols::DST_0),
        );

        // copy:c:single_lanes: unused lanes are zero on one-byte rows.
        for (i, &column) in cols::VALUE.iter().enumerate().skip(1) {
            b.emit_base(21 + i, single.clone() * b.main(0, column));
        }

        // `end` holds at `count == step` or on a zero-length first row. A borrow from `count -
        // step` forces `count == 0`, `first`, and `end`. Failing to end at `count == step` would
        // send a CopyNext successor with zero count and `first == 0`, which cannot borrow.
        let borrow_1 = {
            use borrow_consts::*;
            let decr = |k: usize| b.main(0, cols::COUNT_DECR_0 + k);
            b.const_base(INV_2_32) * decr(2)
                + b.const_base(INV_2_16) * decr(3)
                + b.const_base(NEG_INV_2_32) * b.main(0, cols::COUNT_1)
                + b.const_base(INV_2_64) * decr(0)
                + b.const_base(INV_2_48) * decr(1)
                + b.const_base(NEG_INV_2_64) * b.main(0, cols::COUNT_0)
                + b.const_base(NEG_SEVEN_INV_2_64) * single.clone()
                + b.const_base(EIGHT_INV_2_64)
        };
        let not_borrow = one.clone() - borrow_1.clone();
        b.emit_base(29, borrow_1.clone() * (one.clone() - first));
        b.emit_base(30, borrow_1.clone() * b.main(0, cols::COUNT_0));
        b.emit_base(31, borrow_1.clone() * b.main(0, cols::COUNT_1));
        b.emit_base(
            32,
            end.clone() * not_borrow.clone() * b.main(0, cols::COUNT_1),
        );
        let step_expr = b.const_base(8) - b.const_base(7) * single.clone();
        b.emit_base(
            33,
            end.clone() * not_borrow * (b.main(0, cols::COUNT_0) - step_expr),
        );
        b.emit_base(34, borrow_1.clone() * (one.clone() - end));

        // The two COMMIT-bus gates. `mu - count_borrows[1]` is the copy multiplicity;
        // `mu_com` restricts it to `write` rows and `mu_com_wide` to wide ones.
        b.emit_base(
            35,
            b.main(0, cols::MU_COM) - (mu.clone() - borrow_1.clone()) * b.main(0, cols::IS_WRITE),
        );
        let mu_com = b.main(0, cols::MU_COM);
        b.emit_base(36, b.main(0, cols::MU_COM_WIDE) - mu_com * (one - single));

        // Reject high carries on both address advances, including the last. ADD only makes the
        // carries bits and Memory can balance a wrapped copy the executor rejects. Gate on `mu -
        // count_borrows[1]`: a zero-length row moves no bytes or chain token and may have pointers
        // at the top of memory.
        let active = mu - borrow_1;
        let src_carry_hi = add_pair_carry_hi(
            b,
            &AddOperand::dword(cols::SRC_0),
            &step,
            &AddOperand::from_dword_hl(cols::SRC_INCR_0),
        );
        b.emit_base(37, active.clone() * src_carry_hi);
        let dst_carry_hi = add_pair_carry_hi(
            b,
            &AddOperand::dword(cols::DST_0),
            &step,
            &AddOperand::from_dword_hl(cols::DST_INCR_0),
        );
        b.emit_base(38, active * dst_carry_hi);
        // Reject carry out of the memset gap on `is_set` rows. The source and destination advances
        // cannot catch a gap that wraps while each individual walk stays in bounds.
        let gap_carry_hi = add_pair_carry_hi(
            b,
            &AddOperand::dword(cols::SRC_0),
            &AddOperand::constant(DMA_MEMSET_GAP as i64),
            &AddOperand::dword(cols::DST_0),
        );
        b.emit_base(39, is_set * gap_carry_hi);
    }

    /// `restrict_end` multiplies `end`, `1 - count_borrows[1]` and a `count` limb,
    /// and the two conditional `ADD`s multiply their gate by a carry bit. Both are
    /// degree 3; everything else in this chip is degree 2.
    fn max_degree(&self) -> usize {
        3
    }
}

#[cfg(test)]
mod shape_tests {
    /// COPY commits 41 columns. ECALL supplies a zero high timestamp limb, preserved by CopyNext.
    /// Four IS_HALF lookups bound each DWordHL result. `mu_com` and `mu_com_wide` gate indexed
    /// Commit sends.
    #[test]
    fn the_committed_shape_is_pinned() {
        assert_eq!(super::cols::NUM_COLUMNS, 41, "COPY columns (spec: 34 + 7)");

        let n = super::bus_interactions().len();
        println!(
            "COPY: {} columns, {} bus interactions, aux {} -> weight {}",
            super::cols::NUM_COLUMNS,
            n,
            n.div_ceil(2),
            super::cols::NUM_COLUMNS + 3 * n.div_ceil(2)
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn op(functionality: Functionality, dst: u64, count: u64, width: u8) -> CopyOperation {
        CopyOperation {
            timestamp: 100,
            src: 0x1000,
            dst,
            count,
            width,
            first: false,
            end: false,
            functionality,
            value: [1, 2, 3, 4, 5, 6, 7, 8],
        }
    }

    #[test]
    fn timestamp_order_is_inverted_only_for_memset() {
        let copy = op(Functionality::Copy, 0x2000, 64, 8);
        assert_eq!(copy.read_timestamp(), 100);
        assert_eq!(copy.write_timestamp(), 101);

        let write = op(Functionality::Write, 0, 64, 8);
        assert_eq!(write.read_timestamp(), 100);
        assert_eq!(write.write_timestamp(), 101);

        // memset writes first, so a row's read observes the previous row's write and
        // the seeded bytes propagate across the range.
        let set = op(Functionality::Set, 0x2008, 64, 8);
        assert_eq!(set.write_timestamp(), 100);
        assert_eq!(set.read_timestamp(), 101);
    }

    #[test]
    fn dst_res_advances_only_for_write() {
        assert_eq!(op(Functionality::Copy, 0x2000, 64, 8).dst_res(), 0x2000);
        assert_eq!(op(Functionality::Set, 0x2008, 64, 8).dst_res(), 0x2008);
        assert_eq!(op(Functionality::Write, 40, 64, 8).dst_res(), 104);
    }

    #[test]
    fn gate_columns_follow_the_functionality() {
        let rows = [
            op(Functionality::Copy, 0x2000, 64, 8),
            op(Functionality::Write, 0, 64, 8),
            op(Functionality::Set, 0x2008, 64, 8),
        ];
        let trace = generate_copy_trace(&rows);
        let table = &trace.main_table;
        let get = |row: usize, column: usize| *table.get(row, column);

        // The RAM write rides `mu - count_borrows[1] - mu_com` and has no column, so
        // `mu_com` is what says which domain a row writes to.
        assert_eq!(get(0, cols::MU_COM), FE::zero());
        assert_eq!(get(1, cols::MU_COM), FE::one());
        assert_eq!(get(1, cols::MU_COM_WIDE), FE::one());
        assert_eq!(get(2, cols::MU_COM), FE::zero());
        assert_eq!(get(2, cols::IS_SET), FE::one());
    }

    #[test]
    fn a_one_byte_write_row_closes_the_wide_lanes() {
        // Otherwise it would send seven spurious `(index, 0)` pairs on the COMMIT bus
        // and corrupt the public-output fingerprint.
        let rows = [op(Functionality::Write, 40, 3, 1)];
        let trace = generate_copy_trace(&rows);
        assert_eq!(*trace.main_table.get(0, cols::MU_COM), FE::one());
        assert_eq!(*trace.main_table.get(0, cols::MU_COM_WIDE), FE::zero());
    }

    #[test]
    fn the_schedule_is_wide_until_the_tail_whatever_the_alignment() {
        use super::super::trace_builder::copy_row_width_for_test as w;
        // Alignment no longer enters into it: matched residues, mismatched residues
        // and both-aligned all take eight bytes while eight remain.
        for (src, dst) in [(0x1005u64, 0x2005u64), (0x1002, 0x2005), (0x1000, 0x2000)] {
            assert_eq!(w(src, dst, 0, 24, false), 8, "src {src:#x} dst {dst:#x}");
            assert_eq!(w(src, dst, 8, 16, false), 8, "src {src:#x} dst {dst:#x}");
        }
        // A short remainder is one byte a row, which is the only case that narrows.
        assert_eq!(w(0x1000, 0x2000, 16, 5, false), 1);
        assert_eq!(w(0x1005, 0x2005, 0, 7, false), 1);
        // `write` is unchanged.
        assert_eq!(w(0x1002, 0x2005, 0, 24, true), 8);
    }
}
