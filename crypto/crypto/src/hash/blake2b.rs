//! PoC (zf/blake2b-hash): BLAKE2b as the WHIR base proof's hash.
//!
//! Built only under the `blake2b-256` or `blake2b-320` feature; the default
//! build never sees this module, so its bytes are today's.
//!
//! * [`Blake2b256`]: BLAKE2b with a 32-byte digest (RFC 7693 parameter block,
//!   `digest_length = 32`; NOT BLAKE2b-512 truncated). 128-bit collision
//!   resistance, the same 32-byte node as BLAKE3.
//! * [`Blake2b320`]: BLAKE2b with a 40-byte digest. 160-bit collision
//!   resistance; the Merkle node is 40 bytes.
//! * [`Blake2b320Sponge`]: the 160-bit configuration's Fiat-Shamir digest. The
//!   transcript (`DefaultTranscript`) squeezes 32 bytes and re-absorbs them, so
//!   a plain 32-byte digest would cap the sponge's chaining value at 256 bits
//!   (a 2^128 birthday on transcript states). This wrapper computes BLAKE2b-320,
//!   hands out the first 32 bytes and carries the last 8 into the next
//!   absorption itself, so the chain the transcript keeps is the whole 40-byte
//!   digest while the squeeze stays the 32 bytes every sampler reads.

use digest::{
    FixedOutput, FixedOutputReset, HashMarker, Output, OutputSizeUser, Reset, Update,
    typenum::{U32, U40},
};

/// BLAKE2b, 32-byte digest.
pub type Blake2b256 = blake2::Blake2b<U32>;

/// BLAKE2b, 40-byte digest.
pub type Blake2b320 = blake2::Blake2b<U40>;

/// The bytes of a [`Blake2b320`] digest that the sponge carries over itself
/// (the transcript re-absorbs the other 32).
const CARRY: usize = 40 - 32;

/// BLAKE2b-320 as a 32-byte-output transcript digest whose chain keeps all
/// 40 bytes. See the module docs.
#[derive(Clone, Default)]
pub struct Blake2b320Sponge {
    inner: Blake2b320,
}

impl HashMarker for Blake2b320Sponge {}

impl OutputSizeUser for Blake2b320Sponge {
    type OutputSize = U32;
}

impl Update for Blake2b320Sponge {
    fn update(&mut self, data: &[u8]) {
        Update::update(&mut self.inner, data);
    }
}

impl FixedOutput for Blake2b320Sponge {
    fn finalize_into(self, out: &mut Output<Self>) {
        let full = FixedOutput::finalize_fixed(self.inner);
        out.copy_from_slice(&full[..32]);
    }
}

impl Reset for Blake2b320Sponge {
    fn reset(&mut self) {
        Reset::reset(&mut self.inner);
    }
}

impl FixedOutputReset for Blake2b320Sponge {
    fn finalize_into_reset(&mut self, out: &mut Output<Self>) {
        let full = FixedOutputReset::finalize_fixed_reset(&mut self.inner);
        out.copy_from_slice(&full[..32]);
        // The carried capacity: the squeeze's last 8 bytes open the next
        // absorption, so two transcripts share a later state only if their
        // whole 40-byte squeezes agreed.
        Update::update(&mut self.inner, &full[32..32 + CARRY]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use digest::Digest;

    /// RFC 7693 Appendix A: BLAKE2b-512("abc") begins `ba80a53f981c4d0d`. The
    /// parameterised digests differ from a truncation (the digest length is
    /// in the parameter block), so pin that they are not truncations.
    #[test]
    fn blake2b_digests_are_parameterised_not_truncated() {
        let full = blake2::Blake2b512::digest(b"abc");
        assert_eq!(
            &full[..8],
            &[0xba, 0x80, 0xa5, 0x3f, 0x98, 0x1c, 0x4d, 0x0d]
        );
        let d32 = Blake2b256::digest(b"abc");
        let d40 = Blake2b320::digest(b"abc");
        assert_ne!(&d32[..], &full[..32]);
        assert_ne!(&d40[..32], &d32[..]);
    }

    /// The sponge's squeeze is the BLAKE2b-320 digest's first 32 bytes, and the
    /// next absorption starts from the other 8.
    #[test]
    fn the_sponge_carries_its_last_eight_bytes() {
        let mut s = Blake2b320Sponge::default();
        Update::update(&mut s, b"abc");
        let out = Digest::finalize_reset(&mut s);
        let full = Blake2b320::digest(b"abc");
        assert_eq!(&out[..], &full[..32]);
        Update::update(&mut s, b"x");
        let next = Digest::finalize(s);
        let mut expect = Blake2b320::new();
        Digest::update(&mut expect, &full[32..]);
        Digest::update(&mut expect, b"x");
        assert_eq!(&next[..], &expect.finalize()[..32]);
    }
}
