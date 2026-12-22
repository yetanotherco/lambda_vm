//! The four sequence scripts live in `whir_transcript_kats` (so the `ext4`
//! integration test `tests/ext4_transcript_replay.rs` replays the same ones).
//! The BLAKE3 replay (`whir_b3_tests::the_blake3_arm_replays_the_blake3_std_transcript`)
//! runs them through the emitter and the host and compares the two.

use crypto::fiat_shamir::transcript_hash::Blake3StdTranscriptHash;

use super::whir_transcript_kats::{K3_CHAIN, run_with};

/// K3's own property, which no single pinned value can express: a squeeze
/// re-absorbs its output, so consecutive draws cannot repeat.
#[test]
fn consecutive_draws_never_repeat_because_a_squeeze_advances_the_chain() {
    let o = run_with::<Blake3StdTranscriptHash>(&K3_CHAIN);
    for i in 0..o.ext.len() {
        for j in (i + 1)..o.ext.len() {
            assert_ne!(
                o.ext[i], o.ext[j],
                "draws {i} and {j} are equal — the squeeze did not chain its \
                 output back in, and every draw after the first is a repeat"
            );
        }
    }
}
