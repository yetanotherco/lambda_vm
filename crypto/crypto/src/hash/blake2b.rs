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

impl Blake2b320Sponge {
    /// The whole 40-byte BLAKE2b-320 digest of what has been absorbed, without
    /// advancing the chain: the binding state a 160-bit statement publishes
    /// (the squeeze stays [`FixedOutput`]'s first 32 bytes).
    pub fn state40(&self) -> [u8; 40] {
        FixedOutput::finalize_fixed(self.inner.clone()).into()
    }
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
    use crate::merkle_tree::{
        backends::types::{BatchBlake2b256Backend, BatchBlake2b320Backend},
        traits::IsMerkleTreeBackend,
    };
    use alloc::format;
    use digest::Digest;
    use math::field::goldilocks::GoldilocksField;

    /// The parameterised digests differ from a truncation (the digest length
    /// is in the parameter block), so pin that they are not truncations.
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

    // RFC 7693 Appendix A, all 64 bytes.
    #[test]
    fn blake2b_512_matches_rfc_7693() {
        assert_eq!(
            format!("{:x}", blake2::Blake2b512::digest(b"abc")),
            concat!(
                "ba80a53f981c4d0d6a2797b69f12f6e94c212f14685ac4b74b12bb6fdbffa2d1",
                "7d87c5392aab792dc252d5de4533cc9518d38aa8dbf1925ab92386edd4009923",
            ),
        );
    }

    // Python hashlib.blake2b(message, digest_size=32 or 40).hexdigest().
    // Boundary inputs are bytes(range(n)). Each parent is two all-zero nodes.
    #[test]
    fn blake2b_digests_match_hashlib() {
        const PARENT_256: &str = "0eb923b0cbd24df54401d998531feead35a47a99f4deed205de4af81120f9761";
        const PARENT_320: &str =
            "3bdb5b9b4e92e8f3f32fc35e9edd060c2052617d820e43e7b885d3df296b7eeea87afe87b9964baf";
        let boundary: [u8; 129] = core::array::from_fn(|i| i as u8);
        let vectors: [(&str, &[u8], &str, &str); 7] = [
            (
                "empty",
                b"",
                "0e5751c026e543b2e8ab2eb06099daa1d1e5df47778f7787faab45cdf12fe3a8",
                "2e316d2c76c9760df1e604e4ffd1aa5ac6c6ac50aaa8071f7313ea931e205da084bbae9a2019f6aa",
            ),
            (
                "abc",
                b"abc",
                "bddd813c634239723171ef3fee98579b94964e3bb1cb3e427262c8c068d52319",
                "8ad6d6166cdc8c2ffd5f25c5e7f957513b4a0e6661e998c3744a101363ac6e352858b0d412d5c322",
            ),
            (
                "127 bytes",
                &boundary[..127],
                "f2fe67ff342e21b8f45e8f2e0bcd1d9243245d50ee6c78042e9c491388791c72",
                "0d9e0d97c4e5c1f400e36c7c8963072c908dd72d9e68bf570eda4f8dbddf89a06d6bc6f2c92e49ec",
            ),
            (
                "128 bytes",
                &boundary[..128],
                "c3582f71ebb2be66fa5dd750f80baae97554f3b015663c8be377cfcb2488c1d1",
                "47e2250c0b72f64d8cc793d04bbc0f9df3d5e202920144e152a24e0d59f6af30e0fe3ac6f58db0a3",
            ),
            (
                "129 bytes",
                &boundary,
                "f7f3c46ba2564ff4c4c162da1f5b605f9f1c4aa6a20652a9f9a337c1a2f5b9c9",
                "512770d521e6b5e299b481f1db41f93bd56a8efe9fed9c8a6ad9c4aa55a1c7b2a10d4a6931972476",
            ),
            (
                "64 zero bytes",
                &[0; 64],
                PARENT_256,
                "b957dade638d55091c74634246b953d73f2007bcf8959e0dda5af08e6c52a7a20441d55a82259c8b",
            ),
            (
                "80 zero bytes",
                &[0; 80],
                "143aa0da2b6a4ca39eee3ee50a6536d75eedff3b5ef0229a6d603afa7854d5b8",
                PARENT_320,
            ),
        ];
        for (name, input, expected256, expected320) in vectors {
            assert_eq!(
                format!("{:x}", Blake2b256::digest(input)),
                expected256,
                "256: {name}"
            );
            assert_eq!(
                format!("{:x}", Blake2b320::digest(input)),
                expected320,
                "320: {name}"
            );
        }
        let parent256: Output<Blake2b256> =
            BatchBlake2b256Backend::<GoldilocksField>::hash_new_parent(&[0; 32], &[0; 32]).into();
        let parent320: Output<Blake2b320> =
            BatchBlake2b320Backend::<GoldilocksField>::hash_new_parent(&[0; 40], &[0; 40]).into();
        assert_eq!(format!("{parent256:x}"), PARENT_256);
        assert_eq!(format!("{parent320:x}"), PARENT_320);
    }

    // hashlib.blake2b(bytes.fromhex("2858b0d412d5c322") + b"x", digest_size=40).
    // Those eight bytes are the suffix of the 40-byte "abc" known answer.
    #[test]
    fn the_sponge_carries_its_last_eight_bytes() {
        let mut s = Blake2b320Sponge::default();
        Update::update(&mut s, b"abc");
        let out = Digest::finalize_reset(&mut s);
        assert_eq!(
            format!("{out:x}"),
            "8ad6d6166cdc8c2ffd5f25c5e7f957513b4a0e6661e998c3744a101363ac6e35",
        );
        Update::update(&mut s, b"x");
        let next = Digest::finalize(s);
        assert_eq!(
            format!("{next:x}"),
            "86aaf7e45ec26f13eebfc8db1803a6196e3e8b38e1baa58b26f9dae375cc5257",
        );
    }
}
