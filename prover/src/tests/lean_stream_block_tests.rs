//! The lean execution stream (`LAMBDA_VM_EXEC_STREAM=lean`) is the default
//! wherever a windowed block runs, so every proving block test runs it; what
//! stays here is its refusal where it does not run.

use crate::block_whir::{BlockFormat, Deviations, prove_block_whir_with};
use crate::tables::MaxRowsConfig;
use crate::test_utils::asm_elf_bytes;
use stark::proof::options::ProofOptions;

/// The lean stream is refused, never ignored, where it does not run: the
/// whole-run build (no windows).
#[test]
fn the_lean_stream_is_refused_where_it_does_not_run() {
    let elf = asm_elf_bytes("fused_mem_cases");
    let opts = ProofOptions::default_test_options();
    let lean = Deviations {
        exec_stream_lean: Some(true),
        ..Deviations::default()
    };
    let words = BlockFormat::production().with_page_run(0);
    let mut whole = super::block_whir_tests::options(MaxRowsConfig::small(), 3);
    whole.window_log2 = None;
    let err = prove_block_whir_with(&elf, &[], &opts, &words, &whole, &lean).map(|_| ());
    assert!(
        matches!(&err, Err(crate::Error::Prover(m)) if m.contains("windowed build")),
        "{err:?}"
    );
}
