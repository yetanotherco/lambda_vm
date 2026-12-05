//! The four sequence scripts, and what each one is for. The BLAKE3 replay
//! (`whir_b3_tests::the_blake3_arm_replays_the_blake3_std_transcript`) runs
//! them through the emitter and the host and compares the two.

use crypto::fiat_shamir::transcript_hash::Blake3StdTranscriptHash;

use super::whir_transcript_kats::{Script, Step, run_with};

/// K1 — ORDER. Distinct, asymmetric values, so swapping any two absorbs moves
/// the result. A script of equal values would pass a swap.
const K1_ORDER: Script = Script {
    name: "order",
    steps: &[
        Step::AbsorbBytes {
            seed: 0x11,
            len: 32,
        },
        Step::AbsorbExt { seed: 0x2222_2222 },
        Step::SampleExt,
        Step::AbsorbBytes { seed: 0x33, len: 8 },
        Step::SampleExt,
        Step::SampleU64 { bound: 1 << 20 },
    ],
};

/// K2 — WIDTH AND PADDING. Every length class mod 8 and mod 64, because the
/// leaf sponge's padding flag is `len mod 8` and its block is 64 bytes. A
/// trailing partial group zero-extended on the wrong side lands here.
const K2_WIDTH: Script = Script {
    name: "width",
    steps: &[
        Step::AbsorbBytes { seed: 0x41, len: 0 },
        Step::SampleExt,
        Step::AbsorbBytes { seed: 0x42, len: 1 },
        Step::SampleExt,
        Step::AbsorbBytes { seed: 0x43, len: 7 },
        Step::SampleExt,
        Step::AbsorbBytes { seed: 0x44, len: 8 },
        Step::SampleExt,
        Step::AbsorbBytes { seed: 0x45, len: 9 },
        Step::SampleExt,
        Step::AbsorbBytes {
            seed: 0x46,
            len: 63,
        },
        Step::SampleExt,
        Step::AbsorbBytes {
            seed: 0x47,
            len: 64,
        },
        Step::SampleExt,
        Step::AbsorbBytes {
            seed: 0x48,
            len: 65,
        },
        Step::SampleExt,
        Step::AbsorbBytes {
            seed: 0x49,
            len: 72,
        },
        Step::SampleExt,
    ],
};

/// K3 — CHAIN ADVANCE. Consecutive draws with no absorb between them. A
/// squeeze re-absorbs its own output; drop that and every draw after the first
/// repeats, which one squeeze cannot show.
const K3_CHAIN: Script = Script {
    name: "chain",
    steps: &[
        Step::AbsorbBytes {
            seed: 0x51,
            len: 32,
        },
        Step::SampleExt,
        Step::SampleExt,
        Step::SampleExt,
        Step::SampleExt,
        Step::SampleExt,
        Step::SampleExt,
    ],
};

/// K4 — SAMPLER OFFSET. An asymmetric interleaving of the two samplers and an
/// absorb. An extension element takes three of a squeeze's four candidates and
/// an absorb discards the rest, so a one-candidate slip still produces
/// plausible field elements and is invisible to anything but pinned values.
const K4_OFFSET: Script = Script {
    name: "offset",
    steps: &[
        Step::AbsorbBytes {
            seed: 0x61,
            len: 24,
        },
        Step::SampleU64 { bound: 1 << 23 },
        Step::SampleExt,
        Step::SampleU64 { bound: 1 << 19 },
        Step::SampleU64 { bound: 1 << 19 },
        Step::SampleExt,
        Step::AbsorbBytes {
            seed: 0x62,
            len: 32,
        },
        Step::SampleExt,
        Step::SampleU64 { bound: 4 },
    ],
};

const SCRIPTS: &[&Script] = &[&K1_ORDER, &K2_WIDTH, &K3_CHAIN, &K4_OFFSET];

/// The four scripts, for the machine replay's gates.
pub fn scripts() -> &'static [&'static Script] {
    SCRIPTS
}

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
