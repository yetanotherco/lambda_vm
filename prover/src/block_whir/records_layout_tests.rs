use std::sync::Arc;

use multilinear::narrow::NarrowColumns;
use multilinear::records::{KeccakRndOp, Records, RecordsFill, TableRecords};
use stark::proof::options::ProofOptions;

use super::{E, F, TraceTable, table_of_records};

/// A table's shape, held as records that fill `prefix` leading columns
/// from the row index.
#[derive(Debug)]
struct Shaped {
    rows: usize,
    cols: usize,
    prefix: usize,
}

impl TableRecords for Shaped {
    fn rows(&self) -> usize {
        self.rows
    }

    fn cols(&self) -> usize {
        self.cols
    }

    fn fill(&self) -> RecordsFill<'_> {
        const NONE: &[KeccakRndOp] = &[];
        RecordsFill::KeccakRnd { ops: NONE, skip: 0 }
    }

    fn row_index_columns(&self) -> usize {
        self.prefix
    }

    fn host_fill(&self) -> Option<NarrowColumns> {
        None
    }
}

fn laid_out(
    air: &super::DynAir,
    (rows, cols): (usize, usize),
    prefix: usize,
) -> Result<(), crate::Error> {
    let records = Records(Arc::new(Shaped { rows, cols, prefix }));
    let mut trace = TraceTable::<F, E>::try_from_records_main(records, 1).expect("a records trace");
    table_of_records(air, &mut trace, (cols, rows.trailing_zeros() as usize)).map(|_| ())
}

/// ★ A table held as records is laid out only for an AIR whose
/// preprocessed columns are the ones its records fill from the row index:
/// CPU's TIMESTAMP, none for the residual MEMW_R, all nine of KECCAK_RC's for a records
/// table that declares them. Any other count is refused, either way.
#[test]
fn records_are_laid_out_only_for_their_row_index_columns() {
    use crate::tables::{cpu, keccak_rc, register_residual};
    use crate::test_utils::{create_cpu_air, create_keccak_rc_air, create_register_residual_air};
    let opts = ProofOptions::default_test_options();
    // A streamed CPU chunk's AIR, as the block builds it: its TIMESTAMP
    // column preprocessed.
    let height = 1usize << 4;
    let cpu = create_cpu_air(&opts, 0).with_lazy_preprocessed_columns(
        cpu::lazy_timestamp_commitment(&opts, height),
        cpu::NUM_PRECOMPUTED_COLS,
        Arc::new(move || vec![cpu::timestamp_column(height)]),
    );
    let memw_r = create_register_residual_air(&opts);
    let rc =
        create_keccak_rc_air(&opts).with_preprocessed([0; 32], keccak_rc::NUM_PRECOMPUTED_COLS);
    let shape = |cols| (height, cols);
    assert!(
        laid_out(
            &cpu,
            shape(cpu::inrow_cols::NUM_COLUMNS_INROW),
            cpu::NUM_PRECOMPUTED_COLS
        )
        .is_ok()
    );
    assert!(laid_out(&memw_r, shape(register_residual::cols::NUM_COLUMNS), 0).is_ok());
    for wrong in [0, 2] {
        let refused = laid_out(&cpu, shape(cpu::inrow_cols::NUM_COLUMNS_INROW), wrong);
        assert!(
            matches!(&refused, Err(crate::Error::Prover(m)) if m.contains("preprocessed")),
            "CPU, {wrong} declared: {refused:?}"
        );
    }
    let rc_shape = (keccak_rc::NUM_ROWS, keccak_rc::cols::NUM_COLUMNS);
    assert!(laid_out(&rc, rc_shape, keccak_rc::NUM_PRECOMPUTED_COLS).is_ok());
    for wrong in [0, keccak_rc::NUM_PRECOMPUTED_COLS - 1] {
        let refused = laid_out(&rc, rc_shape, wrong);
        assert!(
            matches!(&refused, Err(crate::Error::Prover(m)) if m.contains("preprocessed")),
            "KECCAK_RC, {wrong} declared: {refused:?}"
        );
    }
}
