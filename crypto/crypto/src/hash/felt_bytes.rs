//! A Goldilocks felt digest as the 32 canonical big-endian bytes a commitment
//! carries, and byte strings as the felts an algebraic sponge absorbs: the
//! encoding the Poseidon1 transcript and Merkle backends share.

use alloc::vec::Vec;
use math::field::element::FieldElement;
use math::field::goldilocks::GoldilocksField;
use math::field::traits::{IsField, IsPrimeField};
use math::traits::AsBytes;

/// A Goldilocks field element.
pub type Fp = FieldElement<GoldilocksField>;

/// Felts in a digest, hence a 32-byte commitment.
pub const DIGEST_FELTS: usize = 4;
/// Bytes one Goldilocks felt serialises to.
pub const BYTES_PER_FELT: usize = 8;

/// A four-felt digest.
pub type Digest = [Fp; DIGEST_FELTS];

/// Four felts as 32 canonical BIG-endian bytes.
pub fn digest_to_commitment(d: &Digest) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, f) in d.iter().enumerate() {
        let v = GoldilocksField::canonical(f.value());
        out[i * BYTES_PER_FELT..(i + 1) * BYTES_PER_FELT].copy_from_slice(&v.to_be_bytes());
    }
    out
}

/// 32 bytes back to four felts.
pub fn commitment_to_digest(c: &[u8; 32]) -> Digest {
    core::array::from_fn(|i| {
        let mut b = [0u8; BYTES_PER_FELT];
        b.copy_from_slice(&c[i * BYTES_PER_FELT..(i + 1) * BYTES_PER_FELT]);
        Fp::from(u64::from_be_bytes(b))
    })
}

/// Every 8-byte big-endian group of `bytes` as a felt.
///
/// The inverse of the serialisation `ByteConversion::write_bytes_be` performs,
/// which is how leaves reach a Merkle backend. A trailing partial group is
/// zero-extended on the LOW side, matching how a short write would land.
pub fn felts_from_bytes(bytes: &[u8]) -> Vec<Fp> {
    bytes
        .chunks(BYTES_PER_FELT)
        .map(|c| {
            let mut b = [0u8; BYTES_PER_FELT];
            b[..c.len()].copy_from_slice(c);
            Fp::from(u64::from_be_bytes(b))
        })
        .collect()
}

/// Decompose a field element — base or extension — into its base felts, by the
/// same serialisation the STARK uses.
///
/// ★ Through `AsBytes::stream_bytes` rather than `ByteConversion::write_bytes_be`,
/// and the two are the SAME bytes. The reason for the weaker trait is not
/// style: a Merkle backend generic over `F` has `FieldElement<F>: AsBytes` and
/// nothing more, so a decomposition that required `ByteConversion` could not be
/// used there at all.
pub fn element_felts<F>(e: &FieldElement<F>, out: &mut Vec<Fp>)
where
    F: IsField,
    FieldElement<F>: AsBytes,
{
    let mut buf = [0u8; 64];
    let mut len = 0usize;
    e.stream_bytes(&mut |bytes| {
        debug_assert!(
            len + bytes.len() <= buf.len(),
            "a field element must fit the scratch"
        );
        buf[len..len + bytes.len()].copy_from_slice(bytes);
        len += bytes.len();
    });
    out.extend(felts_from_bytes(&buf[..len]));
}
