//! Tests for the REGISTER table (a register a row, `tables::register::inrow`).

use crate::tables::register::inrow::{self, cols};
use crate::tables::register::*;
use crate::tables::types::*;

#[test]
fn test_register_base_address() {
    assert_eq!(register_base_address(0), 0);
    assert_eq!(register_base_address(1), 2);
    assert_eq!(register_base_address(2), 4);
    assert_eq!(register_base_address(31), 62);
    assert_eq!(register_base_address(254), 508);
    assert_eq!(register_base_address(255), 510);
}

/// The trace: the preprocessed columns, then each register's final timestamp
/// (1 for a register never accessed and on the padding rows).
#[test]
fn the_trace_holds_each_registers_final_timestamp() {
    let init = register_init_from_entry_point(0x1000);
    let fini = halted_fini(3);
    let trace = inrow::generate_trace(&init, &fini, &|reg| (reg == 5).then_some(100));
    assert_eq!(trace.num_rows(), inrow::NUM_ROWS);
    assert_eq!(trace.main_table.width, cols::NUM_COLUMNS);
    let row5 = (0..NUM_REGISTERS)
        .find(|&row| inrow::register_of_row(row) == 5)
        .expect("x5's row");
    for row in 0..inrow::NUM_ROWS {
        let want = if row == row5 { 100u64 } else { 1 };
        assert_eq!(
            *trace.main_table.get(row, cols::TS),
            FE::from(want),
            "row {row}"
        );
    }
    let pre = inrow::preprocessed_columns(&init, &fini);
    for (c, column) in pre.iter().enumerate() {
        for (row, value) in column.iter().enumerate() {
            assert_eq!(trace.main_table.get(row, c), value, "column {c}, row {row}");
        }
    }
}

/// The columns the multilinear verifier checks, and the declared count is
/// theirs.
///
/// ⚠ TWO SEPARATE THINGS COULD DRIFT and each has its own assertion here:
/// the count constant against the columns function, and each column's
/// position in the order. The count is the one a caller writes down —
/// `VmAirs::new` declares `inrow::NUM_PREPROCESSED_COLS` beside a closure that
/// must produce exactly that many, and a mismatch there is a verifier checking
/// a prefix of what it thinks it checks.
#[test]
fn the_preprocessed_columns_are_what_the_commitment_holds() {
    let init = register_init_from_entry_point(0x1000);
    let mut fini = vec![0u32; NUM_REGISTER_ADDRESSES];
    fini[10] = 0x42;
    fini[11] = 0x43;
    fini[X254_INDEX] = 9;

    let columns = inrow::preprocessed_columns(&init, &fini);
    assert_eq!(
        columns.len(),
        inrow::NUM_PREPROCESSED_COLS,
        "the declared preprocessed count and the columns built for it disagree"
    );
    for column in &columns {
        assert_eq!(
            column.len(),
            inrow::NUM_ROWS,
            "padded to the table's height"
        );
    }

    // A register a row: its index, then its two words of `init` and of
    // `fini` (register `r`'s words at `2r`, `2r + 1`), read at registers whose
    // words differ, so a column of zeros or a duplicated file fails.
    let word = |file: &[u32], k: usize| FE::from(u64::from(file[k]));
    let order = [
        cols::OFFSET,
        cols::INIT_0,
        cols::INIT_1,
        cols::FINI_0,
        cols::FINI_1,
    ];
    let rows = (0..NUM_REGISTERS).map(|row| (row, order.map(|c| columns[c][row])));
    for (row, got) in rows {
        let lo = 2 * row;
        let want = [
            FE::from(inrow::register_of_row(row)),
            word(&init, lo),
            word(&init, lo + 1),
            word(&fini, lo),
            word(&fini, lo + 1),
        ];
        assert_eq!(got, want, "row {row}: OFFSET, INIT_0/1, FINI_0/1");
    }
    assert_eq!(columns[cols::FINI_0][5], FE::from(0x42u64));
    assert_eq!(columns[cols::FINI_1][5], FE::from(0x43u64));
    assert_eq!(columns[cols::FINI_0][32], FE::from(9u64), "x254's row");
    assert_eq!(
        columns[cols::INIT_0][33],
        FE::from(0x1000u64),
        "x255's row holds the entry point"
    );
    // The padding rows are zero in every column.
    for column in &columns {
        assert!(column[NUM_REGISTERS..].iter().all(|v| *v == FE::zero()));
    }
}

/// The FINI columns move with the public file, INIT does not.
#[test]
fn test_preprocessed_fini_columns_change_with_the_public_file() {
    let init = register_init_from_entry_point(0x1000);
    let mut fini_a = vec![0u32; NUM_REGISTER_ADDRESSES];
    fini_a[10] = 0x42;
    let mut fini_b = fini_a.clone();
    fini_b[10] = 0x43;
    let a = inrow::preprocessed_columns(&init, &fini_a);
    let b = inrow::preprocessed_columns(&init, &fini_b);
    assert_ne!(a[cols::FINI_0][5], b[cols::FINI_0][5]);
    assert_eq!(a[cols::INIT_0], b[cols::INIT_0]);
    assert_eq!(a[cols::INIT_1], b[cols::INIT_1]);
}

/// IS_PC (preprocessed) marks exactly x255's row.
#[test]
fn test_is_pc_marks_only_the_pc_row() {
    let columns = inrow::preprocessed_columns(&register_init_from_entry_point(0x1000), &[]);
    for (row, flag) in columns[cols::IS_PC].iter().enumerate() {
        let is_pc = row < NUM_REGISTERS && inrow::register_of_row(row) == 255;
        assert_eq!(*flag, FE::from(u64::from(is_pc)), "row {row}");
    }
    assert_eq!(columns[cols::IS_PC].len(), inrow::NUM_ROWS);
}

/// x255 is finalized at the verifier's `final_pc_ts`, every other register at
/// its TS column (spec `halt.typ`).
#[test]
fn test_pc_final_token_uses_verifier_timestamp() {
    use stark::lookup::Multiplicity;
    let final_pc_ts = 4 * 1024 + 1;
    let interactions = inrow::bus_interactions(final_pc_ts);
    assert_eq!(interactions.len(), 3);
    let pc_fini = interactions
        .iter()
        .find(|i| matches!(i.multiplicity, Multiplicity::Column(c) if c == cols::IS_PC))
        .expect("x255 final token");
    assert!(pc_fini.is_sender);
    assert!(
        format!("{:?}", pc_fini.values[1]).contains(&format!("Constant({final_pc_ts})")),
        "x255 final timestamp is the constant final_pc_ts: {:?}",
        pc_fini.values[1]
    );
    assert!(!pc_fini.columns_read().contains(&cols::TS));
    let gp_fini = interactions
        .iter()
        .find(|i| matches!(i.multiplicity, Multiplicity::Negated(c) if c == cols::IS_PC))
        .expect("general register final token");
    assert!(gp_fini.is_sender);
    assert!(gp_fini.columns_read().contains(&cols::TS), "the TS column");
}

/// `fini_from_final_state`: accessed register words take their final value,
/// never-accessed ones keep their init.
#[test]
fn fini_from_final_state_keeps_init_where_nothing_was_written() {
    let entry_point = 0x8000_0123u64;
    let init = register_init_from_entry_point(entry_point);
    let addr_list = register_word_address_list();
    let mut final_state = FinalRegisterStateMap::new();
    for (k, &word_addr) in addr_list.iter().take(NUM_REGISTER_ADDRESSES).enumerate() {
        if k % 3 == 0 {
            final_state.insert(
                word_addr,
                FinalRegisterWordState {
                    timestamp: 1000 + k as u64,
                    value: 0xABC0_0000 | k as u32,
                },
            );
        }
    }
    let fini = fini_from_final_state(&final_state, &init);
    assert_eq!(fini.len(), NUM_REGISTER_ADDRESSES);
    for (k, &word) in fini.iter().enumerate() {
        let want = if k % 3 == 0 {
            0xABC0_0000 | k as u32
        } else {
            init[k]
        };
        assert_eq!(word, want, "word {k}");
    }
    assert_eq!(
        fini_from_final_state(&FinalRegisterStateMap::new(), &init),
        init,
        "an empty final state is the init file"
    );
}
