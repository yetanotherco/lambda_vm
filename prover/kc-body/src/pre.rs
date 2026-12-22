//! Preprocessed columns by their closed forms (the prover's `lfm::preprocessed`).

use alloc::vec::Vec;

use crate::{Code, KcBuild};

/// The identity ramp's multilinear extension at `point` (its first coordinate carries the top
/// bit): `Σ 2^k·x_k` by doubling.
pub fn emit_offset_ramp<B: KcBuild>(b: &mut B, point: &[B::Ext]) -> B::Ext {
    assert!(
        !point.is_empty(),
        "a ramp over 2^0 rows is the constant zero, and no page is that shape"
    );
    let two = b.ext_code(Code::Value(2));
    let mut acc = point[0];
    for coordinate in &point[1..] {
        acc = b.emul_add(two, acc, *coordinate);
    }
    acc
}

/// A CPU table's TIMESTAMP column `stride·(row + 1)` at `point`.
pub fn emit_timestamp_ramp<B: KcBuild>(b: &mut B, point: &[B::Ext], stride: u64) -> B::Ext {
    let ramp = emit_offset_ramp(b, point);
    let stride = b.ext_code(Code::Value(stride));
    b.emul_add(stride, ramp, stride)
}

/// LOCAL_BYTES' four columns (x, y, x AND y, x XOR y) over its `log_rows` index bits at `point`
/// (its first coordinate binds the top bit).
pub fn emit_local_bytes_preprocessed<B: KcBuild>(
    b: &mut B,
    point: &[B::Ext],
    log_rows: usize,
) -> [B::Ext; 4] {
    assert_eq!(
        point.len(),
        log_rows,
        "the point must have one coordinate per LOCAL_BYTES row-index bit"
    );
    let v: Vec<B::Ext> = (0..log_rows).map(|k| point[log_rows - 1 - k]).collect();
    let one = b.ext_code(Code::One);
    let mut pow2 = Vec::with_capacity(8);
    pow2.push(one);
    for i in 1..8 {
        let prev = pow2[i - 1];
        pow2.push(b.eadd(prev, prev));
    }
    let mut linear = [one; 2];
    for (slot, lo) in [0usize, 8].into_iter().enumerate() {
        let mut acc = v[lo];
        for i in 1..8 {
            acc = b.emul_add(pow2[i], v[lo + i], acc);
        }
        linear[slot] = acc;
    }
    let [x, y] = linear;
    let mut and = one;
    let mut xor = one;
    for i in 0..8 {
        let (a, c) = (v[i], v[8 + i]);
        let ab = b.emul(a, c);
        let sum = b.eadd(a, c);
        let or_bit = b.esub(sum, ab);
        let xor_bit = b.esub(or_bit, ab);
        if i == 0 {
            and = ab;
            xor = xor_bit;
        } else {
            and = b.emul_add(pow2[i], ab, and);
            xor = b.emul_add(pow2[i], xor_bit, xor);
        }
    }
    [x, y, and, xor]
}

/// One table's preprocessed leg as the body checks it: nothing, LOCAL_BYTES' four closed-form
/// columns, or a CPU table's TIMESTAMP ramp (`stride`), each against the column values at their
/// factor slots (`targets`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Leg {
    None,
    LocalBytes {
        log_rows: usize,
        targets: Vec<usize>,
    },
    Timestamp {
        stride: u64,
        target: usize,
    },
}

/// A table's preprocessed columns checked against the values its own argument settled on (the
/// prover's `emit_preprocessed_leg_at`), at its reduced `point`.
pub fn emit_leg<B: KcBuild>(b: &mut B, leg: &Leg, point: &[B::Ext], column_values: &[B::Ext]) {
    b.enter("emit_preprocessed_leg_at");
    match leg {
        Leg::None => {}
        Leg::LocalBytes { log_rows, targets } => {
            let values = emit_local_bytes_preprocessed(b, point, *log_rows);
            for (value, &target) in values.iter().zip(targets) {
                b.assert_eq_ext(*value, column_values[target]);
            }
        }
        Leg::Timestamp { stride, target } => {
            let timestamp = emit_timestamp_ramp(b, point, *stride);
            b.assert_eq_ext(timestamp, column_values[*target]);
        }
    }
    b.leave("emit_preprocessed_leg_at");
}
