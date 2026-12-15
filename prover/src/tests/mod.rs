#[cfg(test)]
pub mod argue_fused_reference_tests;
#[cfg(test)]
pub mod bitwise_tests;
#[cfg(test)]
#[cfg(feature = "parallel")]
pub mod block_batched_tests;
#[cfg(test)]
#[cfg(feature = "parallel")]
pub mod block_cut_padding_tests;
#[cfg(test)]
#[cfg(feature = "parallel")]
pub mod block_keccak_lean_tests;
#[cfg(test)]
#[cfg(feature = "parallel")]
pub mod block_local_lookup_tests;
#[cfg(test)]
#[cfg(feature = "parallel")]
pub mod block_onechain_tests;
#[cfg(test)]
#[cfg(feature = "parallel")]
pub mod block_whir_b3_tests;

pub mod block_programs_tests;
#[cfg(test)]
#[cfg(feature = "parallel")]
pub mod block_whir_pack_tests;
pub mod block_whir_tests;
#[cfg(test)]
pub mod branch_bus_tests;
#[cfg(test)]
pub mod branch_carrier_poc;
#[cfg(test)]
pub mod branch_constraints_tests;
#[cfg(test)]
pub mod branch_multiplicity_poc;
#[cfg(test)]
pub mod bytewise_tests;
#[cfg(test)]
pub mod commit_ood_host_tests;
#[cfg(test)]
pub mod compute_commit_bus_offset_tests;
#[cfg(test)]
#[cfg(not(feature = "ext4"))] // cubic-only: constraint artifacts / explicit Degree3
pub mod constraint_artifact_tests;
#[cfg(test)]
pub mod constraint_emit_tests;
#[cfg(test)]
#[cfg(not(feature = "ext4"))] // cubic-only: constraint artifacts / explicit Degree3
pub mod constraint_program_device_tests;
#[cfg(test)]
pub mod constraint_program_tests;
#[cfg(test)]
pub mod constraint_set_tests_a;
#[cfg(test)]
pub mod constraint_set_tests_b;
#[cfg(test)]
pub mod constraints_tests;
#[cfg(test)]
pub mod cpu32_tests;
#[cfg(test)]
pub mod cpu_tests;
#[cfg(test)]
pub mod cpu_timestamp_tests;
#[cfg(test)]
pub mod decode_layout_tests;
#[cfg(test)]
pub mod decode_tests;
#[cfg(test)]
pub mod dvrm_tests;
#[cfg(test)]
pub mod ecdas_halves_tests;
#[cfg(test)]
pub mod ecdas_rows_kat_tests;
#[cfg(test)]
pub mod ecdas_tests;
pub mod ecrec_tests;
#[cfg(test)]
#[cfg(test)]
pub mod eq_tests;
#[cfg(test)]
pub mod finish_direct_tests;
#[cfg(test)]
pub mod gpack_tests;
#[cfg(test)]
pub mod halt_pc_forgery_poc;
#[cfg(test)]
#[cfg(test)]
#[cfg(feature = "parallel")]
#[cfg(test)]
#[cfg(test)]
pub mod keccak_rnd_tests;
pub mod lean_program_census;
#[cfg(test)]
#[cfg(feature = "parallel")]
pub mod lean_stream_block_tests;
#[cfg(test)]
pub mod lt_bus_tests;
#[cfg(test)]
pub mod lt_multiplicity_poc;
#[cfg(test)]
pub mod lt_tests;
#[cfg(test)]
pub mod ml_harness;
#[cfg(test)]
pub mod mul_mu_carrier_poc;
#[cfg(test)]
pub mod mul_tests;
#[cfg(test)]
#[cfg(not(feature = "blake2b-320"))] // PoC: 32-byte-node test
#[cfg(not(feature = "ext4"))] // cubic-only: constraint artifacts / explicit Degree3
pub mod multilinear_table_tests;
#[cfg(test)]
pub mod ood_window_ir_tests;

#[cfg(test)]
#[cfg(feature = "parallel")]
pub mod blake2b_block_tests;
#[cfg(test)]
#[cfg(feature = "parallel")]
pub mod blake2b_route2_tests;
#[cfg(test)]
#[cfg(feature = "parallel")]
pub mod bn254_block_tests;
#[cfg(test)]
#[cfg(feature = "parallel")]
pub mod bswap64_block_tests;
#[cfg(test)]
#[cfg(feature = "parallel")]
pub mod jumpdest_block_tests;
#[cfg(test)]
pub mod page_layout_tests;
#[cfg(test)]
pub mod page_offset_forgery_poc;
#[cfg(all(test, feature = "cuda"))]
pub mod pinned_producer_tests;
#[cfg(test)]
pub mod pool_exec_logs_tests;
#[cfg(test)]
pub mod register_tests;
#[cfg(test)]
#[cfg(feature = "parallel")]
pub mod regs_inrow_tests;
#[cfg(test)]
#[cfg(feature = "parallel")]
pub mod sha256_block_tests;
pub mod transcript_counts;
#[cfg(test)]
#[cfg(feature = "parallel")]
pub mod trap_word_tests;
#[cfg(test)]
#[cfg(feature = "parallel")]
pub mod two_card_openings_tests;
#[cfg(test)]
#[cfg(feature = "parallel")]
pub mod two_card_split_tests;
#[cfg(test)]
#[cfg(feature = "parallel")]
pub mod windowed_builder_tests;
#[cfg(test)]
#[cfg(feature = "parallel")]
pub mod word_chunks_block_tests;
#[cfg(test)]
#[cfg(feature = "parallel")]
#[cfg(not(feature = "blake2b-320"))] // PoC: 32-byte-node test
pub mod word_memory_block_tests;

pub mod shift_tests;

#[cfg(test)]
pub mod air_cache_format_tests;
#[cfg(test)]
pub mod lean_diff;
#[cfg(test)]
pub mod statement_alignment_tests;
#[cfg(test)]
pub mod statement_tests;
#[cfg(test)]
pub mod test_rng;
#[cfg(test)]
pub mod trace_builder_tests;
#[cfg(all(
    test,
    feature = "cuda",
    feature = "test-security",
    feature = "parallel"
))]
pub mod verifier_device_poison_tests;
#[cfg(test)]
pub mod verifier_pin_tests;
#[cfg(test)]
#[cfg(not(feature = "ext4"))] // cubic-only: constraint artifacts / explicit Degree3
pub mod whir_identity_tests;
#[cfg(test)]
pub mod zc_compiled_programs;
