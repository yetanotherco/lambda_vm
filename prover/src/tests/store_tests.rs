//! Tests for the STORE table.

use crate::tables::store::{StoreOperation, cols, generate_store_trace};
use crate::tables::types::FE;

#[test]
fn test_trace_layout() {
    let op = StoreOperation::new(0xDEAD_BEEF_0000_1000, 0x40, 0x1122_3344_5566_7788, 8);
    let trace = generate_store_trace(&[op]);
    assert_eq!(trace.main_table.width, cols::NUM_COLUMNS);
    assert_eq!(trace.main_table.height, 4); // padded to min 4

    let row = trace.main_table.get_row(0);
    assert_eq!(row[cols::BASE_ADDRESS_0], FE::from(0x0000_1000u64));
    assert_eq!(row[cols::BASE_ADDRESS_1], FE::from(0xDEAD_BEEFu64));
    assert_eq!(row[cols::TIMESTAMP_0], FE::from(0x40u64));
    assert_eq!(row[cols::WRITE8], FE::from(1u64));
    assert_eq!(row[cols::WRITE2], FE::from(0u64));
    // value little-endian byte split
    assert_eq!(row[cols::VALUE[0]], FE::from(0x88u64));
    assert_eq!(row[cols::VALUE[7]], FE::from(0x11u64));
    assert_eq!(row[cols::MU], FE::from(1u64));
}
