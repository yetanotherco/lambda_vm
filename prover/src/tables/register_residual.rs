//! CPU rows handle their own register tokens on [`BusId::Reg`]. This table receives Memw requests
//! from CPU32, ECALL chips and HALT, and supplies register keep-alives when CPU's step range is too
//! small.
//!
//! Two IsHalfword limbs make each step positive and at most `2^32`. Keep-alives have no Memw
//! requester, so `MU_KEEP` forces OLD = VAL to prevent invented writes. The verifier's
//! [`MAX_ROWS_TOTAL`] bound keeps sequences of keep-alives from wrapping the clock in the field.

use stark::constraints::builder::{ConstraintBuilder, ConstraintSet};
use stark::lookup::{BusInteraction, BusValue, LinearTerm, Multiplicity, Packing};
use stark::trace::TraceTable;

use super::bitwise::{BitwiseHistogram, BitwiseOperation, BitwiseOperationType};
use super::gpack::{TraceForm, WidthHint, generate_main};
use super::types::{BusId, GoldilocksExtension, GoldilocksField, VmTable};
use crate::constraints::templates::emit_is_bit;

pub mod cols {
    /// Register index: x0–x31, x254 (the commit index), x255 (the PC).
    pub const REG: usize = 0;
    pub const TS_0: usize = 1;
    pub const TS_1: usize = 2;
    pub const VAL_0: usize = 3;
    pub const VAL_1: usize = 4;
    pub const OLD_0: usize = 5;
    pub const OLD_1: usize = 6;
    /// `ts − old_ts − 1`, low 16 bits.
    pub const D0: usize = 7;
    /// `ts − old_ts − 1`, high 16 bits.
    pub const D1: usize = 8;
    pub const MU_READ: usize = 9;
    pub const MU_WRITE: usize = 10;
    pub const MU_KEEP: usize = 11;
    pub const NUM_COLUMNS: usize = 12;
}

/// The most residual register rows a block may hold, over all its residual tables: a verifier
/// constant. Every residual register row advances one register's clock by at most `2^32`;
/// with at most `2^28` of them, and each CPU slot advancing by at most `2^16`
/// over at most `3·2^30` slots, a register's timestamps stay below
/// `2^61 ≪ p`, so the field's order is the integers' and no chain of tokens
/// can wrap around to a timestamp it already passed.
pub const MAX_ROWS_TOTAL: u64 = 1 << 28;

/// `2^32` as a linear-term coefficient.
const TWO_32: i64 = 1 << 32;

/// The row's timestamp as one field element, `TS_0 + 2^32·TS_1`.
fn ts_terms() -> Vec<LinearTerm> {
    vec![
        LinearTerm::Column {
            coefficient: 1,
            column: cols::TS_0,
        },
        LinearTerm::Column {
            coefficient: TWO_32,
            column: cols::TS_1,
        },
    ]
}

fn column(c: usize) -> BusValue {
    BusValue::Packed {
        start_column: c,
        packing: Packing::Direct,
    }
}

/// The table's interactions (module docs).
pub fn bus_interactions() -> Vec<BusInteraction> {
    let mu = Multiplicity::Sum3(cols::MU_READ, cols::MU_WRITE, cols::MU_KEEP);
    let mut old_ts = ts_terms();
    old_ts.extend([
        LinearTerm::Constant(-1),
        LinearTerm::Column {
            coefficient: -1,
            column: cols::D0,
        },
        LinearTerm::Column {
            coefficient: -(1 << 16),
            column: cols::D1,
        },
    ]);
    let address = || {
        BusValue::linear(vec![LinearTerm::Column {
            coefficient: 2,
            column: cols::REG,
        }])
    };
    let ts_words = || [column(cols::TS_0), column(cols::TS_1)];
    let mut read = vec![column(cols::OLD_0), column(cols::OLD_1)];
    read.extend((0..6).map(|_| BusValue::constant(0)));
    let mut write = vec![
        BusValue::constant(1),
        address(),
        BusValue::constant(0),
        column(cols::VAL_0),
        column(cols::VAL_1),
    ];
    write.extend((0..6).map(|_| BusValue::constant(0)));
    write.extend(ts_words());
    write.extend([
        BusValue::constant(1),
        BusValue::constant(0),
        BusValue::constant(0),
    ]);
    // The read message: `old[8]`, then the write message's 16 elements.
    read.extend(write.iter().cloned());
    vec![
        BusInteraction::sender(
            BusId::Reg,
            mu.clone(),
            vec![
                column(cols::REG),
                BusValue::linear(old_ts),
                column(cols::OLD_0),
                column(cols::OLD_1),
            ],
        ),
        BusInteraction::receiver(
            BusId::Reg,
            mu.clone(),
            vec![
                column(cols::REG),
                BusValue::linear(ts_terms()),
                column(cols::VAL_0),
                column(cols::VAL_1),
            ],
        ),
        BusInteraction::sender(BusId::IsHalfword, mu.clone(), vec![column(cols::D0)]),
        BusInteraction::sender(BusId::IsHalfword, mu, vec![column(cols::D1)]),
        BusInteraction::receiver(BusId::Memw, Multiplicity::Column(cols::MU_READ), read),
        BusInteraction::receiver(BusId::Memw, Multiplicity::Column(cols::MU_WRITE), write),
    ]
}

/// The table's constraints: `IS_BIT` on the three flags (idx 0–2) and on their sum
/// (idx 3), and a keep-alive preserves the value, `MU_KEEP·(OLD_i − VAL_i) = 0`
/// (idx 4, 5).
#[derive(Clone, Copy)]
pub struct ResidualConstraints;

impl ConstraintSet<GoldilocksField, GoldilocksExtension> for ResidualConstraints {
    fn eval<B: ConstraintBuilder<GoldilocksField, GoldilocksExtension>>(&self, b: &mut B) {
        emit_is_bit(b, 0, cols::MU_READ, None);
        emit_is_bit(b, 1, cols::MU_WRITE, None);
        emit_is_bit(b, 2, cols::MU_KEEP, None);
        let one = b.one();
        let mu = b.main(0, cols::MU_READ) + b.main(0, cols::MU_WRITE) + b.main(0, cols::MU_KEEP);
        b.emit_base(3, mu.clone() * (one - mu));
        for (idx, (old, val)) in [(cols::OLD_0, cols::VAL_0), (cols::OLD_1, cols::VAL_1)]
            .into_iter()
            .enumerate()
        {
            let keep = b.main(0, cols::MU_KEEP);
            let diff = b.main(0, old) - b.main(0, val);
            b.emit_base(4 + idx, keep * diff);
        }
    }
}

/// One residual register row: a register access (any step in `[1, 2^32]`, both timestamps below
/// `2^32`) or a keep-alive. 32 bytes: it is the largest persisted array of the walk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RegRow {
    timestamp: u64,
    val: [u32; 2],
    old: [u32; 2],
    /// The old timestamp's low word; its high word is `timestamp`'s.
    old_ts_lo: u32,
    /// Register index 0..=255 (`base_address / 2`).
    register: u16,
    is_read: bool,
    keep: bool,
}

const _: () = assert!(std::mem::size_of::<RegRow>() == 32);

impl RegRow {
    /// The row of an access to register `reg_addr / 2` (`reg_addr` is the even base address the
    /// CPU sends) at `timestamp`, its value `val`, the old one `old` written at `old_ts`.
    pub(crate) fn residual(
        reg_addr: u64,
        timestamp: u64,
        val: [u32; 2],
        old: [u32; 2],
        old_ts: u64,
        is_read: bool,
    ) -> Self {
        debug_assert_eq!(reg_addr % 2, 0, "register base_address must be even");
        debug_assert!(
            reg_addr / 2 <= u64::from(u16::MAX),
            "register index exceeds u16"
        );
        RegRow {
            timestamp,
            val,
            old,
            old_ts_lo: old_ts as u32,
            register: (reg_addr / 2) as u16,
            is_read,
            keep: false,
        }
    }

    /// A keep-alive of register `reg_addr / 2`'s value `val`: its token at `old_ts` consumed and
    /// produced again at `timestamp`.
    pub(crate) fn keep_alive(reg_addr: u64, timestamp: u64, val: [u32; 2], old_ts: u64) -> Self {
        RegRow {
            keep: true,
            ..Self::residual(reg_addr, timestamp, val, val, old_ts, true)
        }
    }

    /// Whether the row is a keep-alive ([`Self::keep_alive`]).
    pub(crate) fn is_keep(&self) -> bool {
        self.keep
    }

    /// The register index.
    pub(crate) fn register(&self) -> u16 {
        self.register
    }

    pub(crate) fn timestamp(&self) -> u64 {
        self.timestamp
    }

    pub(crate) fn is_read(&self) -> bool {
        self.is_read
    }

    /// The new and the old value's two words.
    pub(crate) fn words(&self) -> ([u32; 2], [u32; 2]) {
        (self.val, self.old)
    }

    /// `timestamp − old timestamp`, the old one's high word the row's own.
    pub(crate) fn step(&self) -> u64 {
        let old = (self.timestamp & !0xFFFF_FFFF) | u64::from(self.old_ts_lo);
        self.timestamp - old
    }
}

/// A row's step less one, `ts − old_ts − 1`, as `(D0, D1)`.
fn step_limbs(row: &RegRow) -> (u16, u16) {
    let d = row.step() - 1;
    debug_assert!(
        d < 1 << 32,
        "a residual register step fits 32 bits: {row:?}"
    );
    (d as u16, (d >> 16) as u16)
}

/// The widths residual register traces needed so far in this process (`tables::gpack`).
pub(crate) static WIDTHS: WidthHint = WidthHint::new();

/// The table's trace from its rows (in order, then zero rows to a power of two of
/// at least four), in `form`.
pub(crate) fn generate_residual_trace_segments_as(
    segments: &[&[RegRow]],
    form: TraceForm,
) -> TraceTable<GoldilocksField, GoldilocksExtension> {
    let len: usize = segments.iter().map(|s| s.len()).sum();
    let num_rows = len.next_power_of_two().max(4);
    generate_main!(form, &WIDTHS, num_rows, cols::NUM_COLUMNS, |table| {
        for (row, r) in segments.iter().flat_map(|s| s.iter()).enumerate() {
            let (d0, d1) = step_limbs(r);
            table.set_u64(row, cols::REG, u64::from(r.register()));
            table.set_dword_wl(row, cols::TS_0, r.timestamp());
            let (val, old) = r.words();
            table.set_u64(row, cols::VAL_0, u64::from(val[0]));
            table.set_u64(row, cols::VAL_1, u64::from(val[1]));
            table.set_u64(row, cols::OLD_0, u64::from(old[0]));
            table.set_u64(row, cols::OLD_1, u64::from(old[1]));
            table.set_u64(row, cols::D0, u64::from(d0));
            table.set_u64(row, cols::D1, u64::from(d1));
            let keep = r.is_keep();
            table.set_bool(row, cols::MU_READ, !keep && r.is_read());
            table.set_bool(row, cols::MU_WRITE, !keep && !r.is_read());
            table.set_bool(row, cols::MU_KEEP, keep);
        }
    })
}

/// The two IS_HALF lookups each residual register row sends (`D0`, `D1`), counted into
/// `hist`.
pub(crate) fn count_bitwise_from_residual(rows: &[RegRow], hist: &mut BitwiseHistogram) {
    for r in rows {
        let (d0, d1) = step_limbs(r);
        for d in [d0, d1] {
            hist.bump(BitwiseOperation::halfword(
                BitwiseOperationType::IsHalf,
                d as u8,
                (d >> 8) as u8,
            ));
        }
    }
}
