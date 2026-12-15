//! Sequence scripts for the WHIR transcript the LFM replay has to reproduce.
//!
//! A sponge's own tests say nothing about ORDER, because order is not a
//! property of the sponge; it is a property of the verifier that drives it. The
//! replay's failure mode is a sequence that differs from the host's by one
//! absorb or one draw.
//!
//! So these are scripts. A [`Script`] is a list of [`Step`]s, and running one
//! produces the values it sampled and the state it left. The emitter replays
//! the same scripts and is checked against the host on each — the host is Rust
//! driving a byte sponge and the emitter is a straight-line field machine, so
//! agreement between them is a comparison of two constructions rather than a
//! round trip through shared code.

use crypto::fiat_shamir::default_transcript::DefaultTranscript;
use crypto::fiat_shamir::is_transcript::IsTranscript;
use crypto::fiat_shamir::transcript_hash::TranscriptHash;

use crate::tables::types::{FE, FEE, GoldilocksExtension};

/// One step of a transcript script.
///
/// Field elements are named by a seed rather than written out, so a script
/// stays readable as data and a vector's inputs cannot silently disagree with
/// its outputs.
#[derive(Clone, Copy, Debug)]
pub enum Step {
    /// `append_bytes` of `n` bytes, filled deterministically from `seed`.
    AbsorbBytes { seed: u8, len: usize },
    /// `append_field_element` of the element `seed` names.
    AbsorbExt { seed: u64 },
    /// `sample_field_element`, recorded.
    SampleExt,
    /// `sample_u64(bound)`, recorded.
    SampleU64 { bound: u64 },
}

/// A named sequence of steps.
pub struct Script {
    pub name: &'static str,
    pub steps: &'static [Step],
}

/// What running a script produced.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Observed {
    /// Every sampled extension element, in order.
    pub ext: Vec<FEE>,
    /// Every sampled `u64`, in order.
    pub u64s: Vec<u64>,
    /// The transcript state the script left.
    pub state: [u8; 32],
}

pub fn bytes_from(seed: u8, len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| seed.wrapping_mul(31).wrapping_add(i as u8))
        .collect()
}

pub fn ext_from(seed: u64) -> FEE {
    // The cubic's three coordinates; a quartic (`ext4`) adds a fourth.
    let c = [
        seed,
        seed.wrapping_mul(0x9E37_79B9_7F4A_7C15),
        seed.wrapping_add(0x1234_5678_9ABC_DEF0),
        seed ^ 0x5555_AAAA_5555_AAAA,
    ];
    FEE::new(core::array::from_fn(|i| FE::from(c[i])))
}

/// Runs a script against `DefaultTranscript` over the hash `T` names.
pub fn run_with<T: TranscriptHash>(script: &Script) -> Observed {
    let mut t = DefaultTranscript::<GoldilocksExtension, T>::new(&[]);
    let mut ext = Vec::new();
    let mut u64s = Vec::new();
    for step in script.steps {
        match *step {
            Step::AbsorbBytes { seed, len } => t.append_bytes(&bytes_from(seed, len)),
            Step::AbsorbExt { seed } => t.append_field_element(&ext_from(seed)),
            Step::SampleExt => ext.push(t.sample_field_element()),
            Step::SampleU64 { bound } => u64s.push(t.sample_u64(bound)),
        }
    }
    Observed {
        ext,
        u64s,
        state: t.state(),
    }
}
