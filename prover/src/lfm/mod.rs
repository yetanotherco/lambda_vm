//! LFM — the Lambda Field Machine.
//!
//! A fixed, straight-line, field-native recursion machine for verifying
//! Lambda VM proofs: the SP1 v4 mechanism (the program is the machine's
//! preprocessed columns; write-once memory closed by pure LogUp balance; no
//! pc, no branches, no fetch/decode) with programs derived on demand instead
//! of exhaustive shape enumeration — our framework has no keygen, so a
//! program is nothing but the preprocessed columns its verifier derives.
//!
//! The module holds the word model, instruction set, eDSL builder,
//! straight-line compiler, executor/witness generator, admission validator
//! and hash interface; the chips and their fixed AIR set (`chips`, `airs`);
//! and the W-LFM prover and verifier (`wlfm`) that the block's recursion
//! levels (`levels`) run on.

pub mod airs;
pub mod b3l;
pub mod b3l_tables;
pub mod blake2b_lean;
#[cfg(test)]
mod blake2b_lean_tests;
pub mod blake3;
pub mod blake3_lean;
pub mod block_node;
#[cfg(feature = "parallel")]
pub mod block_settings;
pub mod builder;
/// The LFM chips' tables held as their records (the W-LFM prover's holding).
pub(crate) mod chip_records;
pub mod chips;
/// Opt-in, range-owned block levels and their file verifier.
#[cfg(feature = "parallel")]
pub mod cluster_levels;
pub mod compiler;
#[cfg(feature = "parallel")]
pub(crate) mod designb_host;
pub(crate) mod designb_tier;
pub mod device_permit;
pub mod edsl;
pub mod epoch;
pub mod exec_schedule;
pub mod executor;
pub mod hash;
pub mod instr;
pub mod keccak_host;
/// The release constants today's level-1 leaf interns first.
pub(crate) mod l1_release;
/// The last level's own format (the proof the host verifies).
#[cfg(feature = "parallel")]
pub mod last_level;
pub mod layout;
/// The block's recursion as levels: each one W-LFM proof of one program.
#[cfg(feature = "parallel")]
pub mod levels;
/// The default block proof's file (`prove`, `verify`).
#[cfg(feature = "parallel")]
pub mod levels_file;
/// The batched argue as a machine leg (D-BATCH B-4a).
pub mod mask;
pub mod merkle_cap;
pub mod per_table_aggregator;
/// A level program checked and evaluated piece by piece.
#[cfg(feature = "parallel")]
pub(crate) mod pieces;
#[cfg(all(test, feature = "parallel"))]
#[cfg(not(feature = "blake2b-320"))] // PoC: 32-byte-node test
mod pieces_oracle_tests;
#[cfg(not(feature = "blake2b-320"))] // PoC: 32-byte-node test
#[cfg(all(test, feature = "parallel"))]
mod pieces_tests;
/// G0 PoC: the pinned chain's per-block-key verifier (measure only).
#[cfg(feature = "parallel")]
pub mod pinned_poc;
/// Where level 1's streamed execution ran (a report).
#[cfg(feature = "parallel")]
pub mod placement;
pub mod preprocessed;
pub mod program_budget;
pub(crate) mod program_cache;
pub mod programs;
pub mod proof;
pub mod proof_arena;
#[cfg(all(test, feature = "parallel", not(feature = "blake2b-320")))]
mod r3d_walk;
/// The release files a design B prover loaded, by digest: what a cluster's two sides must share.
#[cfg(feature = "parallel")]
pub mod release_files;
pub(crate) mod route2_admit;
pub(crate) mod route2_bin;
pub(crate) mod route2_catalog;
pub mod route2_ceiling;
pub(crate) mod route2_counts;
pub(crate) mod route2_descriptor;
pub(crate) mod route2_digests;
#[cfg(test)]
pub(crate) mod route2_direct;
pub mod route2_fixed;
pub(crate) mod route2_front;
pub(crate) mod route2_key;
pub(crate) mod route2_key_build;
pub mod route2_key_catalog;
pub(crate) mod route2_open;
pub(crate) mod route2_phase_c;
pub(crate) mod route2_routing;
mod route2_shape_key;
pub(crate) mod route2_sponge;
#[cfg(test)]
mod s0_census;
// The canonical-tier census's own copy of the S0 census (zf/designB-canon3).
#[cfg(test)]
mod s0_census_canon;
// Route 2's variable-length tails under BLAKE2b, on the data-counter head.
/// The concrete lowering of the value-blind K / C body ([`kc_body::KcBuild`] for [`builder::LfmBuilder`]).
pub(crate) mod kc_adapter;
/// Design B's K / C release bundle (the digest -> bytes maps a K / C key names; shadow mode).
#[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
pub(crate) mod kc_bundle;
#[cfg(test)]
mod kc_gates_tests;
pub mod kc_release;
#[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
pub(crate) mod kc_shape;
#[allow(dead_code)]
pub(crate) mod route2_b2;
pub mod statement;
pub mod trace;
pub mod transcript_replay;
pub mod validator;
/// Trusted prepared roots for the published verifier.
#[cfg(feature = "parallel")]
pub mod verifier_key;
/// The levels verifier's seconds by step (`verify --time`).
#[cfg(feature = "parallel")]
pub mod verify_stamps;
pub mod whir_air;
pub mod whir_batch;
#[cfg(feature = "parallel")]
pub mod whir_block;
pub mod whir_bus;
pub mod whir_chain;
pub mod whir_epoch;
pub mod whir_fold;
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

pub use airs::{LfmAirs, NUM_LFM_CHIPS};
pub use builder::{ArenaSchema, LfmBuilder, LfmProgramSource};
pub use compiler::{ColumnGroup, LfmColumnGroups, LfmProgram, compile};
pub use executor::{LfmExecError, LfmExecution, LfmRecords, execute};
pub use hash::HasherKind;
pub use instr::{Addr, ArenaId, BaseOp, ExtOp, Instr};
pub use statement::LFM_MACHINE_VERSION;
pub use transcript_replay::{Candidate, TranscriptReplay};
pub use validator::{LfmViolation, validate};
pub use word::{LfmWord, base_word, ext_word};

// The algebraic `StarkHash` configurations this differential drives the host
// with are `#[cfg(not(feature = "cuda"))]` — inexpressible under cuda, by
// design — so the gate follows them rather than failing to compile there.
#[cfg(all(
    test,
    feature = "cuda",
    any(feature = "blake2b-256", feature = "blake2b-320")
))]
mod b2l_card_tests;
#[cfg(all(test, feature = "parallel"))]
mod b3l_wlfm_tests;
#[cfg(all(test, feature = "cuda", feature = "parallel"))]
mod chip_records_card_tests;
#[cfg(all(test, feature = "parallel"))]
mod chip_records_tests;
#[cfg(all(test, feature = "parallel"))]
mod close160_tests;
#[cfg(all(test, feature = "parallel"))]
mod closing_tests;
#[cfg(test)]
mod level_split_probe;
#[cfg(all(test, feature = "parallel"))]
pub(crate) mod level_split_tests;

#[cfg(all(test, feature = "parallel"))]
#[cfg(not(feature = "blake2b-320"))] // PoC: 32-byte-node test
pub(crate) mod default_block_tests;
#[cfg(test)]
mod exec_identity_tests;
#[cfg(all(test, feature = "parallel"))]
#[cfg(any(not(feature = "blake2b-320"), feature = "tier-key"))]
pub(crate) mod file_tamper_tests;
#[cfg(all(test, feature = "parallel"))]
mod last_level_tests;
#[cfg(all(test, feature = "parallel"))]
mod lean_beside_tests;
#[cfg(all(test, feature = "parallel"))]
mod lean_cap_tests;
#[cfg(all(test, feature = "parallel"))]
mod level_chain_tests;
#[cfg(all(test, feature = "parallel"))]
mod levels_probe;
#[cfg(all(test, feature = "parallel"))]
mod levels_tests;
#[cfg(all(test, feature = "parallel"))]
mod witness_mult_prove_tests;
#[cfg(test)]
mod witness_mult_tests;

#[cfg(test)]
mod preprocessed_tests;
#[cfg(all(test, feature = "parallel"))]
mod program_fast_tests;
#[cfg(all(test, feature = "parallel"))]
mod public_tree_tests;
#[cfg(test)]
#[path = "whir_b3_tests/round_form_cases.rs"]
pub(crate) mod round_form_cases;
#[cfg(all(test, feature = "parallel"))]
#[cfg(not(feature = "blake2b-320"))] // PoC: 32-byte-node test
mod round_form_level_tests;
#[cfg(test)]
mod route2_160_tests;
#[cfg(all(test, not(feature = "blake2b-320")))]
pub(crate) mod route2_kinds_tests;
#[cfg(all(test, not(feature = "blake2b-320")))]
mod route2_leverb_tests;
#[cfg(all(test, feature = "parallel"))]
mod sampler_range_tests;
#[cfg(all(test, feature = "parallel", feature = "cuda"))]
mod two_card_levels_tests;
#[cfg(test)]
pub(crate) mod whir_air_tests;
#[cfg(test)]
#[cfg(not(feature = "blake2b-320"))] // PoC: 32-byte-node test
mod whir_b3_tests;
#[cfg(test)]
mod whir_batch_tests;
#[cfg(all(test, feature = "parallel"))]
#[cfg(not(feature = "blake2b-320"))] // PoC: 32-byte-node test
mod whir_block_b3_tests;
#[cfg(all(test, feature = "parallel"))]
#[cfg(not(feature = "blake2b-320"))] // PoC: 32-byte-node test
mod whir_block_local_tests;
#[cfg(all(test, feature = "parallel"))]
mod whir_block_tests;
#[cfg(test)]
mod whir_bus_tests;
#[cfg(test)]
mod whir_chain_tests;
#[cfg(test)]
mod whir_fold_tests;
#[cfg(all(test, feature = "parallel"))]
mod whir_stacked_kc_tests;

#[cfg(test)]
#[cfg(not(feature = "blake2b-320"))] // PoC: 32-byte-node test
mod whir_open_tests;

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
#[cfg(all(test, feature = "parallel"))]
mod wlfm_place_tests;
// ★ Test-only: the dependency-structure measurement that prices a parallel
// executor before one is written (lane E). No production path reaches it.
#[cfg(test)]
mod reach_profile;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod trace_identity_tests;

#[cfg(all(
    test,
    feature = "test-security",
    feature = "tiled-p2",
    feature = "ext4"
))]
mod tiled_p2;
