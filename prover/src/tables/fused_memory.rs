//! How a block checks the CPU's loads and stores ([`MemoryFormat`]): LOAD and
//! STORE rows with MEMW messages to MEMW_A or MEMW ([`MemoryFormat::Split`]),
//! or aligned 8-byte words ([`MemoryFormat::Words`], the block format's).

/// How a block checks the CPU's loads and stores: a constant of the proof
/// format, which the prover and the verifier of one proof take alike and
/// nothing reads from a proof (`block_whir::BlockFormat::memory`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MemoryFormat {
    /// Every CPU load (store) is a LOAD (STORE) row and a MEMW message,
    /// received by MEMW_A or MEMW: the format before the word format, and the
    /// per-table STARK's.
    #[default]
    Split,
    /// Memory checked by aligned 8-byte word, one token a word
    /// ([`super::word_memory`]): PAGE_W mints a page's words, the CPU's loads
    /// and stores are its six word tables' ([`super::word_cpu`]), MEMW_W takes
    /// the chips' word messages, and LOAD, STORE, MEMW_A and MEMW are not part
    /// of the block. The prover takes it under the
    /// in-row register format, for a run whose chip calls are COPY, keccak256
    /// and ECREC (their word tables COPY_W, KECCAK_W and ECREC_W); the
    /// verifier refuses a table of IS_WH, BLAKE3, ECSM or HINT under it.
    Words,
}
