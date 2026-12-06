//! [`PlatformBlake3`] — the BLAKE3 byte hash, under the name shape
//! [`PlatformKeccak256`](crate::hash::platform_keccak::PlatformKeccak256) has.
//!
//! INVARIANT: this must remain a **PURE PASSTHROUGH** — a re-export of
//! [`Blake3Chain`](crate::hash::blake3::Blake3Chain) and nothing else. A wrapper
//! type here would be a second place the framing is expressed, which would let
//! two paths drift apart.
//!
//! The round count is not selected here either. It is
//! [`BLAKE3_ROUNDS`](crate::hash::blake3::BLAKE3_ROUNDS), one crate-global knob,
//! so a build cannot commit under two hashes.

pub use crate::hash::blake3::chain::Blake3Chain as PlatformBlake3;
