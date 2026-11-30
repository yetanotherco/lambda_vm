//! LFM — the Lambda Field Machine.
//!
//! A fixed, straight-line, field-native recursion machine for verifying
//! Lambda VM STARK proofs: the SP1 v4 mechanism (the program is the machine's
//! preprocessed columns; write-once memory closed by pure LogUp balance; no
//! pc, no branches, no fetch/decode) with on-demand registration instead of
//! exhaustive shape enumeration — our framework has no keygen, so a program
//! is nothing but a vector of supplied preprocessed roots plus a registry
//! entry.
//!
//! Design authority: `others/lfm-design.md` (v0). This module is the
//! software layer (Milestone A): word model, instruction set, eDSL builder,
//! straight-line compiler, executor/witness generator, admission validator,
//! and the hash interface with a placeholder permutation. The chips and prover
//! integration follow (Milestone B); the fixed AIR set is 14 chips, the last
//! three being the production keccak family hosted unchanged (see `airs`).

pub mod airs;
pub mod algebraic_commit;
pub mod algebraic_transcript;
pub mod b3l;
pub mod b3l_tables;
pub mod blake3;
pub mod blake3_chip;
pub mod blake3_lean;
pub mod blake3_socket;
pub mod block_node;
pub mod builder;
/// The LFM chips' tables held as their records (the W-LFM prover's holding).
pub(crate) mod chip_records;
pub mod chips;
pub mod chunking;
/// Opt-in, range-owned block levels and their file verifier.
#[cfg(feature = "parallel")]
pub mod cluster_levels;
pub mod commit;
pub mod compiler;
/// The block's compression step: one W-LFM proof of the top's verification.
#[cfg(feature = "parallel")]
pub mod compress;
pub mod constraints;
pub mod deep;
pub mod device_permit;
pub mod domain_warm;
pub mod edsl;
pub mod epoch;
pub mod epoch_verify;
pub mod exec_schedule;
pub mod executor;
pub mod first_prove_warm;
pub mod fixture;
pub mod fri;
pub(crate) mod harvest;
pub mod hash;
pub mod instr;
pub mod keccak_adapter;
pub mod keccak_host;
/// The last level's own format (the proof the host verifies).
#[cfg(feature = "parallel")]
pub mod last_level;
pub mod layout;
pub mod lde;
/// The block's recursion as levels: each one W-LFM proof of one program.
#[cfg(feature = "parallel")]
pub mod levels;
/// The default block proof's file (`prove-block`, `verify-block`).
#[cfg(feature = "parallel")]
pub mod levels_file;
pub mod logup;
pub mod merge;
pub mod merkle_cap;
pub mod p1_commit;
pub mod p1w16_chip;
pub mod p1w16_emit;
pub mod p1w16_socket;
pub mod per_table_aggregator;
/// A level program checked and evaluated piece by piece.
#[cfg(feature = "parallel")]
pub(crate) mod pieces;
#[cfg(all(test, feature = "parallel"))]
mod pieces_tests;
/// Where level 1's streamed execution ran (a report).
#[cfg(feature = "parallel")]
pub mod placement;
pub(crate) mod prep_pinned;
pub mod preprocessed;
pub mod program_budget;
pub mod program_census;
pub mod programs;
pub mod proof;
pub mod proof_arena;
pub mod proof_fixture;
pub mod registry;
pub mod rpo;
pub mod rpx;
pub mod statement;
pub mod statement_replay;
pub mod sub_proof;
pub mod trace;
pub mod transcript_replay;
pub(crate) mod tree_run;
pub mod validator;
/// The levels verifier's seconds by step (`verify-block --time`).
#[cfg(feature = "parallel")]
pub mod verify_stamps;
pub mod whir_air;
/// The batched argue as a machine leg (D-BATCH B-4a).
pub mod whir_batch;
#[cfg(feature = "parallel")]
pub mod whir_block;
#[cfg(feature = "parallel")]
pub mod whir_block_tree;
pub mod whir_bus;
pub mod whir_chain;
pub mod whir_epoch;
pub mod whir_fold;
pub mod whir_gkr;
pub mod whir_open;
pub mod whir_poly;
pub mod whir_program;
pub mod whir_reduce;
pub mod whir_stacked;
pub mod whir_table;
pub mod whir_transcript;
pub mod whir_transcript_kats;
/// A compact wire encoding of a W-LFM proof (the compressed file's).
#[cfg(feature = "parallel")]
pub mod wire;
/// The block tree's LFM programs proved by the block's own WHIR prover.
#[cfg(feature = "parallel")]
pub mod wlfm;
/// The W-LFM prover's knobs read from the environment (outside the format).
#[cfg(feature = "parallel")]
pub mod wlfm_knobs;
/// The in-guest verifier of one W-LFM proof (the second compression step's leg).
#[cfg(feature = "parallel")]
pub mod wlfm_leg;
pub mod word;

pub use airs::{LfmAirs, NUM_LFM_CHIPS, num_lfm_airs};
pub use builder::{ArenaSchema, LfmBuilder, LfmProgramSource};
pub use chunking::{KECCAK_RND_MAX_CHUNK_ROWS, KeccakChunking};
pub use commit::{commit_columns, commit_group, commit_lde_columns, lde_columns};
pub use compiler::{ColumnGroup, LfmColumnGroups, LfmProgram, compile};
pub use executor::{LfmExecError, LfmExecution, LfmRecords, execute};
pub use hash::{HasherKind, LfmHasher, TestPermutation};
pub use instr::{Addr, ArenaId, BaseOp, ExtOp, HashMode, Instr};
pub use program_census::build_artifacts_counted;
pub use proof::{LfmProof, LfmProveError, lfm_prove, lfm_verify, verify_against_artifacts};
pub use registry::{
    LFM_REGISTRY, LfmArtifacts, LfmProgramKind, LfmRegistryEntry, LfmRegistryError,
    build_artifacts, build_artifacts_with_hasher, resolve,
};
pub use statement::{LFM_MACHINE_VERSION, lfm_program_id};
pub use transcript_replay::{Candidate, TranscriptReplay};
pub use validator::{LfmViolation, validate};
pub use word::{LfmWord, base_word, ext_word, pack_digest, unpack_digest};

// The algebraic `StarkHash` configurations this differential drives the host
// with are `#[cfg(not(feature = "cuda"))]` — inexpressible under cuda, by
// design — so the gate follows them rather than failing to compile there.
#[cfg(all(test, feature = "parallel"))]
mod b3l_wlfm_tests;
#[cfg(test)]
mod blake3_chip_tests;
#[cfg(test)]
mod blake3_lean_probe;
#[cfg(test)]
mod blake3_probe;
#[cfg(test)]
mod blake3_socket_kats;
#[cfg(test)]
mod blake3_socket_tests;
#[cfg(all(test, feature = "cuda", feature = "parallel"))]
mod chip_records_card_tests;
#[cfg(all(test, feature = "parallel"))]
mod chip_records_tests;
#[cfg(test)]
mod commit_ood_leg_tests;
#[cfg(test)]
mod constraint_tests;
#[cfg(all(test, feature = "parallel"))]
pub(crate) mod default_block_tests;
#[cfg(all(test, feature = "parallel"))]
mod digested_tests;
#[cfg(test)]
mod epoch_tests;
#[cfg(test)]
mod epoch_verify_tests;
#[cfg(test)]
mod exec_identity_tests;
#[cfg(test)]
mod framework_probe;
#[cfg(test)]
mod fri_group_tests;
#[cfg(test)]
mod fri_tests;
#[cfg(test)]
mod hint_on_tests;
#[cfg(test)]
mod join_tests;
#[cfg(test)]
mod keccak_probe;
#[cfg(all(test, feature = "parallel"))]
mod last_level_tests;
#[cfg(test)]
mod leaf_kats;
#[cfg(test)]
mod leaf_tests;
#[cfg(all(test, feature = "parallel"))]
mod lean_beside_tests;
#[cfg(all(test, feature = "parallel"))]
mod lean_cap_tests;
#[cfg(all(test, feature = "parallel"))]
mod lean_mux_tests;
#[cfg(all(test, feature = "cuda"))]
mod lean_upload_tests;
#[cfg(all(test, feature = "parallel"))]
mod level_chain_tests;
#[cfg(all(test, feature = "parallel"))]
mod levels_emit_timing;
#[cfg(all(test, feature = "parallel"))]
mod levels_probe;
#[cfg(all(test, feature = "parallel"))]
mod levels_tests;
#[cfg(test)]
mod logup_tests;
#[cfg(test)]
pub(crate) mod loop_census_tests;
#[cfg(test)]
mod machine_tests;
#[cfg(test)]
mod merge_tests;
#[cfg(test)]
mod node_emit_timing_tests;
#[cfg(test)]
mod one_row_guest_tests;
#[cfg(test)]
mod one_row_tests;
#[cfg(test)]
mod p1_family_tests;
#[cfg(test)]
mod p1_node_tests;
#[cfg(test)]
mod p1w16_chip_tests;
#[cfg(test)]
mod p1w16_emit_tests;
#[cfg(test)]
mod p1w16_machine_tests;
#[cfg(test)]
mod p1w16_proof_tests;
#[cfg(test)]
mod p1w16_socket_tests;
#[cfg(test)]
mod per_table_aggregator_tests;
#[cfg(test)]
mod preprocessed_tests;
#[cfg(all(test, feature = "parallel"))]
mod program_fast_tests;
#[cfg(test)]
mod program_shape_tests;
#[cfg(all(test, feature = "parallel"))]
mod public_tree_tests;
#[cfg(all(test, feature = "parallel"))]
mod round_form_level_tests;
#[cfg(test)]
mod rp1a_review_tests;
#[cfg(test)]
mod rp1wa_review_tests;
#[cfg(test)]
mod rp1wb_review_tests;
#[cfg(all(test, feature = "parallel"))]
mod sampler_range_tests;
#[cfg(test)]
mod statement_halves_tests;
#[cfg(test)]
mod tree_plan_property_tests;
#[cfg(all(test, feature = "parallel"))]
mod two_card_levels_tests;
#[cfg(test)]
pub(crate) mod whir_air_tests;
#[cfg(test)]
mod whir_b3_tests;
#[cfg(test)]
mod whir_b3_wleg_tests;
#[cfg(test)]
mod whir_batch_tests;
#[cfg(all(test, feature = "parallel"))]
mod whir_block_b3_tests;
#[cfg(all(test, feature = "parallel"))]
mod whir_block_local_tests;
#[cfg(all(test, feature = "parallel"))]
mod whir_block_tests;
#[cfg(test)]
mod whir_bus_tests;
#[cfg(test)]
mod whir_chain_tests;
#[cfg(test)]
mod whir_commit_ood_leg_tests;
#[cfg(test)]
mod whir_fold_tests;
#[cfg(test)]
mod whir_gkr_tests;
#[cfg(test)]
mod whir_lean_tests;
#[cfg(test)]
mod whir_onechain_tests;
#[cfg(test)]
mod whir_open_tests;
#[cfg(test)]
pub(crate) mod whir_p1_census_tests;
#[cfg(test)]
mod whir_p1_leaf_tests;
#[cfg(test)]
mod whir_poly_tests;
#[cfg(test)]
mod whir_program_tests;
#[cfg(test)]
mod whir_reduce_tests;
#[cfg(test)]
mod whir_stacked_tests;
#[cfg(test)]
mod whir_table_tests;
#[cfg(test)]
mod whir_transcript_kat_tests;
#[cfg(test)]
mod whir_transcript_replay_tests;
#[cfg(all(test, feature = "parallel"))]
mod wlfm_leg_tests;
#[cfg(all(test, feature = "parallel"))]
mod wlfm_pin_print;
#[cfg(all(test, feature = "parallel"))]
mod wlfm_place_tests;
#[cfg(all(test, feature = "parallel"))]
mod wlfm_tests;
// ★ Test-only: the dependency-structure measurement that prices a parallel
// executor before one is written (lane E). No production path reaches it.
#[cfg(test)]
mod reach_profile;
#[cfg(test)]
mod rpx_chip_tests;
#[cfg(test)]
mod step_size_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod trace_identity_tests;
#[cfg(all(test, not(feature = "cuda")))]
mod transcript_diff_tests;
#[cfg(test)]
mod transcript_kats;
#[cfg(test)]
mod transcript_tests;
#[cfg(test)]
mod wrap_tests;
