//! Verify that the ethrex guest allocates runtime private-input pages.

#[test]
fn poc_real_ethrex_inputs_produce_private_input_pages() {
    use crate::tables::page::{DEFAULT_PAGE_SIZE, private_input_page_count};

    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("workspace root")
        .to_path_buf();

    let mut checked = 0usize;
    for name in [
        "ethrex_empty_block",
        "ethrex_5_transfers",
        "ethrex_10_transfers",
        "ethrex_bench_4",
    ] {
        let path = root.join(format!("executor/tests/{name}.bin"));
        let Ok(bytes) = std::fs::read(&path) else {
            continue; // fixture not present in this checkout
        };
        let pages = private_input_page_count(&bytes);
        println!(
            "{name}: {} bytes -> {pages} private-input page(s) = {} free-OFFSET rows",
            bytes.len(),
            pages * DEFAULT_PAGE_SIZE
        );
        assert!(
            pages > 0,
            "{name} must produce at least one private-input page"
        );
        checked += 1;
    }
    assert!(checked > 0, "no ethrex fixture found to check");

    // Sanity on the classifier: page 0 of that span is classified private.
    assert!(crate::tables::page::is_private_input_page(
        executor::vm::memory::PRIVATE_INPUT_START_INDEX,
        1
    ));
}
