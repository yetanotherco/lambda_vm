//! Stable digest for comparing WHIR proofs across runs. Parallel grinding may return different
//! valid nonces on identical inputs. Zero all grinding nonces before serializing so these
//! differences cannot mask a comparison of commitments, evaluations and openings.
//!
//! Verification still checks the actual nonces. Metadata outside `MultiProof` needs its own
//! comparison. [`serialized_len`] checks the separate size invariant because hash configurations
//! can change the digest while keeping every commitment 32 bytes.

use multilinear::whir_chain::{ChainProof, RoundNonces};

use crate::test_utils::{E, F};

/// Use a fixed Keccak-256 so the same digest function compares proofs across hash configurations.
type Line = crypto::hash::platform_keccak::PlatformKeccak256;

/// A proof with every grinding nonce zeroed — the form the identity line is
/// taken over.
fn without_nonces(proof: &MultiProof) -> MultiProof {
    let mut out = proof.clone();
    for stacked in &mut out.columns {
        for chain in &mut stacked.polys {
            zero_nonces(chain);
        }
    }
    out
}

fn zero_nonces(chain: &mut ChainProof<F, E>) {
    for round in &mut chain.rounds {
        round.nonces = RoundNonces::default();
    }
}

/// The `MultiProof` this VM's multilinear path produces.
pub type MultiProof = stark::multilinear_table::MultiProof<F, E>;

/// Hash the rkyv proof bytes after zeroing grinding nonces. [`crate::tests::whir_identity_tests`]
/// checks stability across runs and sensitivity to the configured hash.
pub fn identity_line(proof: &MultiProof) -> Result<[u8; 32], String> {
    use digest::Digest;

    let normalised = without_nonces(proof);
    let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&normalised)
        .map_err(|e| format!("the proof did not serialize: {e}"))?;
    let digest = Line::digest(bytes.as_ref());
    Ok(digest.into())
}

/// The identity line as lowercase hex — what a box run prints and a coordinator
/// diffs.
pub fn identity_hex(proof: &MultiProof) -> Result<String, String> {
    Ok(identity_line(proof)?
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

/// Serialized byte length. All [`multilinear::whir_hash::WhirHash`] configurations use 32-byte
/// commitments, so changing the hash should preserve this length.
pub fn serialized_len(proof: &MultiProof) -> Result<usize, String> {
    Ok(rkyv::to_bytes::<rkyv::rancor::Error>(proof)
        .map_err(|e| format!("the proof did not serialize: {e}"))?
        .len())
}
