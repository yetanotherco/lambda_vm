//! BSWAP64: the byte-swap call (`ECALL −24`, `executor`'s `BSWAP64_SYSCALL_NUMBER`),
//! call-table kind 20. One row a call; `x10` holds the value in and its bytes reversed
//! out. The call reads and writes no memory.
//!
//! # A row
//!
//! `A` marks a call's row, `T` is its timestamp and `b[0..8]` the input's bytes,
//! least significant first. With `P(w, x, y, z) = w + 2^8·x + 2^16·y + 2^24·z`:
//!
//! | `x10` | low word | high word |
//! |---|---|---|
//! | before | `P(b0, b1, b2, b3)` | `P(b4, b5, b6, b7)` |
//! | after | `P(b7, b6, b5, b4)` | `P(b3, b2, b1, b0)` |
//!
//! # Interactions (6), each at multiplicity `A`
//!
//! - the CPU's `Ecall` received at `T` with `−24`: no other table receives that
//!   number, so a row the CPU did not call has no sender, and a call with no row
//!   leaves the CPU's send unmatched;
//! - four `AreBytes` lookups, one a pair of adjacent bytes: each 32-bit word a sum
//!   of four checked bytes, so the input bytes are the value's and the output's
//!   words canonical;
//! - one register update of `x10` at `T` on `Memw`: the old value consumed and the
//!   swapped one left, one message (the residual register table checks the old
//!   token's timestamp is earlier). The CPU's ECALL row reads only `x17` at `T`.
//!
//! # Constraints (1, degree 2)
//!
//! `A·(1 − A) = 0`. A padding row (`A = 0`) sends and receives nothing.

use stark::constraints::builder::{ConstraintBuilder, ConstraintSet};
use stark::lookup::{BusInteraction, BusValue, Multiplicity};
use stark::trace::TraceTable;

use executor::vm::instruction::execution::BSWAP64_SYSCALL_NUMBER;

use super::bitwise::{BitwiseOperation, BitwiseOperationType};
use super::gpack::{TraceForm, WidthHint, generate_main};
use super::types::{BusId, GoldilocksExtension, GoldilocksField, VmTable};
use super::word_memory::{column, word_of_bytes};

/// The call table's name, before its index is appended.
pub const NAME: &str = "BSWAP64";

/// The register the call reads and writes.
pub const REGISTER: u64 = 10;

pub mod cols {
    /// A call's row.
    pub const A: usize = 0;
    /// The call's timestamp.
    pub const T: usize = 1;
    /// The input's eight bytes, least significant first.
    pub const B: usize = 2;
    pub const NUM_COLUMNS: usize = B + 8;
}

const _: () = assert!(cols::NUM_COLUMNS == 10);

/// The table's interactions: the `Ecall` receive, four byte-pair lookups, one
/// register update.
pub const NUM_INTERACTIONS: usize = 6;

/// One call: its timestamp and `x10` before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bswap64Operation {
    pub timestamp: u64,
    pub value: u64,
}

/// The widths the call tables' traces needed so far in this process
/// (`tables::gpack`).
pub(crate) static WIDTHS: WidthHint = WidthHint::new();

/// Lays `op` out at table row `at`.
pub fn write_row(table: &mut impl VmTable, at: usize, op: &Bswap64Operation) {
    table.set_u64(at, cols::A, 1);
    table.set_u64(at, cols::T, op.timestamp);
    for (i, byte) in op.value.to_le_bytes().into_iter().enumerate() {
        table.set_byte(at, cols::B + i, byte);
    }
}

/// A table of `ops`' rows, then all-zero padding to `num_rows`.
pub fn try_generate_bswap64_trace_as(
    ops: &[Bswap64Operation],
    num_rows: usize,
    form: TraceForm,
) -> Result<TraceTable<GoldilocksField, GoldilocksExtension>, String> {
    if num_rows < ops.len() {
        return Err(format!(
            "{NAME}: {} calls do not fit {num_rows} rows",
            ops.len()
        ));
    }
    Ok(generate_main!(
        form,
        &WIDTHS,
        num_rows,
        cols::NUM_COLUMNS,
        |table| {
            for (r, op) in ops.iter().enumerate() {
                write_row(table, r, op);
            }
        }
    ))
}

/// The BITWISE lookups a call's row sends, in [`bus_interactions`]' order: the
/// four adjacent byte pairs.
pub fn bitwise_ops(op: &Bswap64Operation) -> [BitwiseOperation; 4] {
    let b = op.value.to_le_bytes();
    std::array::from_fn(|k| {
        BitwiseOperation::byte_op(BitwiseOperationType::AreBytes, b[2 * k], b[2 * k + 1])
    })
}

/// The `Memw` register tuple of `x10`'s update at `T`: `[old(8), 1, 2·10, 0,
/// new(8), T, 0, 1, 0, 0]`, each value's two 32-bit words then six zeros.
fn register_update(old: [BusValue; 2], new: [BusValue; 2]) -> Vec<BusValue> {
    let zeros = || std::iter::repeat_n(BusValue::constant(0), 6);
    let mut v = Vec::with_capacity(24);
    v.extend(old);
    v.extend(zeros());
    v.extend([
        BusValue::constant(1),
        BusValue::constant(2 * REGISTER),
        BusValue::constant(0),
    ]);
    v.extend(new);
    v.extend(zeros());
    v.extend([
        column(cols::T),
        BusValue::constant(0),
        BusValue::constant(1),
        BusValue::constant(0),
        BusValue::constant(0),
    ]);
    v
}

/// BSWAP64's six interactions (module docs).
pub fn bus_interactions() -> Vec<BusInteraction> {
    use cols::*;
    let a = || Multiplicity::Column(A);
    let mut out = Vec::with_capacity(NUM_INTERACTIONS);
    out.push(BusInteraction::receiver(
        BusId::Ecall,
        a(),
        vec![
            column(T),
            BusValue::constant(0),
            BusValue::constant(BSWAP64_SYSCALL_NUMBER & 0xFFFF_FFFF),
            BusValue::constant(BSWAP64_SYSCALL_NUMBER >> 32),
        ],
    ));
    for k in 0..4 {
        out.push(BusInteraction::sender(
            BusId::AreBytes,
            a(),
            vec![column(B + 2 * k), column(B + 2 * k + 1)],
        ));
    }
    let bytes = |order: [usize; 4]| word_of_bytes(&order.map(|i| B + i));
    out.push(BusInteraction::sender(
        BusId::Memw,
        a(),
        register_update(
            [bytes([0, 1, 2, 3]), bytes([4, 5, 6, 7])],
            [bytes([7, 6, 5, 4]), bytes([3, 2, 1, 0])],
        ),
    ));
    debug_assert_eq!(out.len(), NUM_INTERACTIONS);
    out
}

type Gl = GoldilocksField;
type Ext = GoldilocksExtension;

/// BSWAP64's one constraint: `A` a bit.
#[derive(Clone, Copy)]
pub struct Bswap64Constraints;

impl ConstraintSet<Gl, Ext> for Bswap64Constraints {
    fn max_degree(&self) -> usize {
        2
    }

    fn eval<B: ConstraintBuilder<Gl, Ext>>(&self, b: &mut B) {
        let a = b.main(0, cols::A);
        let e = a.clone() * (b.one() - a);
        b.emit_base(0, e);
    }
}

#[cfg(test)]
#[path = "bswap64_tests.rs"]
pub(super) mod tests;
