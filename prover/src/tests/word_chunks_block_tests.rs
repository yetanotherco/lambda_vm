//! The word chunks (`LAMBDA_VM_WORD_CHUNKS`): an explicit `part` is refused
//! where the word rows are not streamed and dropped, and the default proves
//! there.

use crate::block_whir::{BlockFormat, Deviations, WordChunks, prove_block_whir_with};
use crate::tables::MaxRowsConfig;
use crate::test_utils::asm_elf_bytes;
use stark::proof::options::ProofOptions;

/// Explicit `part` requires streamed and dropped word rows. The default
/// also handles the word stream off and kept ops.
mod word_chunks_with_no_stream {
    use super::*;

    #[test]
    fn word_stream_off() {
        assert_default_proves(words(), true, false);
    }

    #[test]
    fn streamed_ops_kept() {
        assert_default_proves(words(), false, true);
    }

    fn words() -> BlockFormat {
        BlockFormat::production().with_page_run(0)
    }

    fn assert_default_proves(format: BlockFormat, drop_streamed_ops: bool, word_stream: bool) {
        let elf = asm_elf_bytes("fused_mem_cases");
        let opts = ProofOptions::default_test_options();
        let mut options = super::super::block_whir_tests::streamed(MaxRowsConfig::small(), 3, 9);
        options.drop_streamed_ops = drop_streamed_ops;
        let prove = |word_chunks| {
            prove_block_whir_with(
                &elf,
                &[],
                &opts,
                &format,
                &options,
                &Deviations {
                    word_stream: Some(word_stream),
                    word_chunks,
                    ..Deviations::default()
                },
            )
            .map(|_| ())
        };
        let err = prove(Some(WordChunks::Parts));
        assert!(
            matches!(&err, Err(crate::Error::Prover(m)) if m.contains("LAMBDA_VM_WORD_CHUNKS=part needs")),
            "{err:?}"
        );
        prove(None).expect("the default proves");
    }
}
