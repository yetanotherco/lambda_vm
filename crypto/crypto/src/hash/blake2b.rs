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

// =========================================================================
// A resumable native BLAKE2b: the state between two absorbs as data
// =========================================================================
//
// The `blake2` crate keeps its state private, so a transcript's state after a
// prefix (the fixed verifier's FRONT: the sponge after the statement) cannot be
// read off it or resumed from. [`Blake2bChain`] is the same sequential RFC 7693
// hash written out, with its state as a [`B2Midstate`]: the chaining value, the
// bytes compressed so far, and the pending block. Like the crate it keeps a full
// last block pending until more data arrives (only then is it known not to be
// the final block), so every compressed block has the non-final flag and a
// counter that is a multiple of 128, and the final compression's counter is the
// total length. The tests pin it to the crate at every length and residue.

/// Bytes in a BLAKE2b block.
pub const B2_BLOCK: usize = 128;

/// RFC 7693 §2.6: BLAKE2b's IV.
const B2_IV: [u64; 8] = [
    0x6a09e667f3bcc908,
    0xbb67ae8584caa73b,
    0x3c6ef372fe94f82b,
    0xa54ff53a5f1d36f1,
    0x510e527fade682d1,
    0x9b05688c2b3e6c1f,
    0x1f83d9abfb41bd6b,
    0x5be0cd19137e2179,
];

/// RFC 7693 §2.7: the message schedule; round `r` takes row `r mod 10`.
const B2_SIGMA: [[usize; 16]; 10] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
    [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
    [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
    [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
    [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
    [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
    [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
    [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
    [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
];

/// The parameter block's chaining value for an unkeyed sequential hash with an
/// `outlen`-byte digest (RFC 7693 §2.5).
pub fn b2_param_iv(outlen: usize) -> [u64; 8] {
    let mut h = B2_IV;
    h[0] ^= 0x0101_0000 ^ outlen as u64;
    h
}

/// RFC 7693's compression F, twelve rounds: `block` at byte counter `t` (the
/// bytes hashed up to and including this block; the counter's upper word is
/// zero), `last` the final-block flag.
pub fn b2_compress(h: &mut [u64; 8], block: &[u8; B2_BLOCK], t: u64, last: bool) {
    let m: [u64; 16] = core::array::from_fn(|i| {
        let mut w = [0u8; 8];
        w.copy_from_slice(&block[8 * i..8 * i + 8]);
        u64::from_le_bytes(w)
    });
    let mut v = [0u64; 16];
    v[..8].copy_from_slice(h);
    v[8..].copy_from_slice(&B2_IV);
    v[12] ^= t;
    if last {
        v[14] = !v[14];
    }
    let g = |v: &mut [u64; 16], [a, b, c, d]: [usize; 4], x: u64, y: u64| {
        v[a] = v[a].wrapping_add(v[b]).wrapping_add(x);
        v[d] = (v[d] ^ v[a]).rotate_right(32);
        v[c] = v[c].wrapping_add(v[d]);
        v[b] = (v[b] ^ v[c]).rotate_right(24);
        v[a] = v[a].wrapping_add(v[b]).wrapping_add(y);
        v[d] = (v[d] ^ v[a]).rotate_right(16);
        v[c] = v[c].wrapping_add(v[d]);
        v[b] = (v[b] ^ v[c]).rotate_right(63);
    };
    const LANES: [[usize; 4]; 8] = [
        [0, 4, 8, 12],
        [1, 5, 9, 13],
        [2, 6, 10, 14],
        [3, 7, 11, 15],
        [0, 5, 10, 15],
        [1, 6, 11, 12],
        [2, 7, 8, 13],
        [3, 4, 9, 14],
    ];
    for r in 0..12 {
        let s = &B2_SIGMA[r % 10];
        for (k, lanes) in LANES.iter().enumerate() {
            g(&mut v, *lanes, m[s[2 * k]], m[s[2 * k + 1]]);
        }
    }
    for (i, hi) in h.iter_mut().enumerate() {
        *hi ^= v[i] ^ v[8 + i];
    }
}

/// A sequential BLAKE2b's state between two absorbs: what a hasher must keep
/// to continue, and what a resumed hasher starts from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct B2Midstate {
    /// The chaining value after the compressed blocks (the parameter-block IV
    /// before the first).
    pub h: [u64; 8],
    /// The bytes compressed so far, a multiple of [`B2_BLOCK`]: the counter
    /// the pending block's compression adds its own bytes to.
    pub counter: u64,
    /// The pending block, zero at and past `block_len`.
    pub block: [u8; B2_BLOCK],
    /// The pending block's live bytes, `0..=128`. A full block stays pending
    /// until more data arrives; once a block is compressed at least one byte
    /// is pending, so `0` means nothing was absorbed.
    pub block_len: usize,
}

impl B2Midstate {
    /// The bytes absorbed: the final compression's counter if nothing more is.
    pub fn total(&self) -> u64 {
        self.counter + self.block_len as u64
    }
}

/// An unkeyed sequential BLAKE2b with an `outlen`-byte digest whose state can
/// be read ([`Self::midstate`]) and resumed ([`Self::from_midstate`]). The
/// same function as `blake2::Blake2b<U32 / U40>` (tested at every length).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Blake2bChain {
    state: B2Midstate,
    outlen: usize,
}

impl Blake2bChain {
    /// A fresh hasher for an `outlen`-byte digest (`1..=64`).
    pub fn new(outlen: usize) -> Self {
        assert!(
            (1..=64).contains(&outlen),
            "a BLAKE2b digest is 1..=64 bytes"
        );
        Blake2bChain {
            state: B2Midstate {
                h: b2_param_iv(outlen),
                counter: 0,
                block: [0; B2_BLOCK],
                block_len: 0,
            },
            outlen,
        }
    }

    /// The state after everything absorbed so far.
    pub fn midstate(&self) -> B2Midstate {
        self.state
    }

    /// A hasher continuing from `m`. Refuses a state no hasher reaches: a
    /// counter that is not a multiple of 128, a pending length over 128, a
    /// nonzero byte at or past it, an empty pending block after a compression,
    /// or a fresh state whose chaining value is not the parameter-block IV.
    /// It cannot tell a reachable chaining value from another, so a resumed
    /// hasher is the hash of some prefix only if `m` came from one.
    pub fn from_midstate(m: &B2Midstate, outlen: usize) -> Option<Self> {
        let well_formed = (1..=64).contains(&outlen)
            && m.counter.is_multiple_of(B2_BLOCK as u64)
            && m.block_len <= B2_BLOCK
            && m.block[m.block_len..].iter().all(|&b| b == 0)
            && (m.counter == 0 || m.block_len > 0)
            && (m.counter != 0 || m.h == b2_param_iv(outlen))
            && m.counter.checked_add(2 * B2_BLOCK as u64).is_some();
        well_formed.then_some(Blake2bChain { state: *m, outlen })
    }

    /// Absorb `data`.
    pub fn absorb(&mut self, mut data: &[u8]) {
        let s = &mut self.state;
        while !data.is_empty() {
            if s.block_len == B2_BLOCK {
                s.counter += B2_BLOCK as u64;
                b2_compress(&mut s.h, &s.block, s.counter, false);
                s.block = [0; B2_BLOCK];
                s.block_len = 0;
            }
            let take = (B2_BLOCK - s.block_len).min(data.len());
            s.block[s.block_len..s.block_len + take].copy_from_slice(&data[..take]);
            s.block_len += take;
            data = &data[take..];
        }
    }

    /// The final compression's whole output `h'` (the digest is its first
    /// `outlen` bytes), the hasher unchanged.
    pub fn final_words(&self) -> [u64; 8] {
        let s = &self.state;
        let mut h = s.h;
        b2_compress(&mut h, &s.block, s.total(), true);
        h
    }

    /// The digest of everything absorbed, the hasher unchanged.
    pub fn digest(&self) -> alloc::vec::Vec<u8> {
        self.final_words()
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .take(self.outlen)
            .collect()
    }
}

/// [`Blake2b320Sponge`] on a [`Blake2bChain`]: the same transcript digest (a
/// 32-byte squeeze whose other 8 bytes open the next absorption), its state
/// readable and resumable between squeezes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Blake2b320ChainSponge {
    chain: Blake2bChain,
}

impl Default for Blake2b320ChainSponge {
    fn default() -> Self {
        Blake2b320ChainSponge {
            chain: Blake2bChain::new(40),
        }
    }
}

impl Blake2b320ChainSponge {
    /// The sponge's state: its 40-byte BLAKE2b's midstate.
    pub fn midstate(&self) -> B2Midstate {
        self.chain.midstate()
    }

    /// The sponge resumed from `m` ([`Blake2bChain::from_midstate`]).
    pub fn from_midstate(m: &B2Midstate) -> Option<Self> {
        Blake2bChain::from_midstate(m, 40).map(|chain| Blake2b320ChainSponge { chain })
    }

    pub fn absorb(&mut self, data: &[u8]) {
        self.chain.absorb(data);
    }

    /// The whole 40-byte digest, the hasher unchanged ([`Blake2b320Sponge::state40`]).
    pub fn state40(&self) -> [u8; 40] {
        let mut out = [0u8; 40];
        out.copy_from_slice(&self.chain.digest());
        out
    }

    /// Squeeze 32 bytes: the 40-byte digest's first 32; the hasher restarts
    /// and absorbs the other 8 ([`Blake2b320Sponge`]'s `finalize_reset`).
    pub fn squeeze(&mut self) -> [u8; 32] {
        let full = self.state40();
        self.chain = Blake2bChain::new(40);
        self.chain.absorb(&full[32..32 + CARRY]);
        let mut out = [0u8; 32];
        out.copy_from_slice(&full[..32]);
        out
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

    fn crate_digest(msg: &[u8], outlen: usize) -> alloc::vec::Vec<u8> {
        match outlen {
            32 => Blake2b256::digest(msg).to_vec(),
            40 => Blake2b320::digest(msg).to_vec(),
            _ => unreachable!(),
        }
    }

    fn message(n: usize) -> alloc::vec::Vec<u8> {
        (0..n as u32).map(|i| (i.wrapping_mul(131) ^ (i >> 3)) as u8).collect()
    }

    /// The written-out chain is the crate's hash at every length through four
    /// blocks, absorbed whole or split at an uneven point.
    #[test]
    fn the_chain_is_the_crate_at_every_length() {
        let msg = message(520);
        for outlen in [32usize, 40] {
            for n in 0..=msg.len() {
                let mut whole = Blake2bChain::new(outlen);
                whole.absorb(&msg[..n]);
                assert_eq!(whole.digest(), crate_digest(&msg[..n], outlen), "{n} bytes");
                let mut split = Blake2bChain::new(outlen);
                let cut = (n * 7) / 11;
                split.absorb(&msg[..cut]);
                split.absorb(&msg[cut..n]);
                assert_eq!(split, whole, "{n} bytes split at {cut}");
            }
        }
    }

    /// The FRONT resume: the state after a prefix of every eight-byte residue
    /// mod 128 (an exact block included) at several absolute lengths, resumed
    /// and continued by an absent, a short, a block-crossing and a multi-block
    /// append, is the hash of the whole. The counter is part of the state: the
    /// same chaining value and pending block one block further on hash
    /// differently. Malformed states are refused.
    #[test]
    fn a_resumed_chain_continues_the_hash() {
        let msg = message(1200);
        for outlen in [32usize, 40] {
            for k in [0usize, 1, 2, 5] {
                for j in 1..=16 {
                    let len = 128 * k + 8 * j;
                    let mut h = Blake2bChain::new(outlen);
                    h.absorb(&msg[..len]);
                    let m = h.midstate();
                    // The shape the circuit assumes: (len − 1) / 128 blocks compressed, the
                    // rest (1..=128 bytes, a full block kept) pending.
                    assert_eq!(m.counter, 128 * ((len as u64 - 1) / 128), "{len}");
                    assert_eq!(m.total(), len as u64);
                    assert_eq!(m.block_len, if j == 16 { 128 } else { 8 * j });
                    for append in [0usize, 8, 40, 136, 300] {
                        let mut r = Blake2bChain::from_midstate(&m, outlen).expect("reachable");
                        r.absorb(&msg[len..len + append]);
                        assert_eq!(
                            r.digest(),
                            crate_digest(&msg[..len + append], outlen),
                            "outlen {outlen}, prefix {len}, append {append}"
                        );
                    }
                    // Equal residue, distinct absolute length.
                    let moved = B2Midstate {
                        counter: m.counter + 128,
                        ..m
                    };
                    let r = Blake2bChain::from_midstate(&moved, outlen).expect("well formed");
                    assert_ne!(r.digest(), h.digest(), "the counter moves the digest");
                }
            }
            let mut h = Blake2bChain::new(outlen);
            h.absorb(&msg[..200]);
            let m = h.midstate();
            let bad = [
                B2Midstate {
                    counter: m.counter + 8,
                    ..m
                },
                B2Midstate {
                    block_len: 129,
                    ..m
                },
                B2Midstate {
                    block: {
                        let mut b = m.block;
                        b[127] = 1;
                        b
                    },
                    ..m
                },
                B2Midstate {
                    block: [0; B2_BLOCK],
                    block_len: 0,
                    ..m
                },
                B2Midstate {
                    counter: 0,
                    ..m
                },
            ];
            for (i, b) in bad.iter().enumerate() {
                assert!(Blake2bChain::from_midstate(b, outlen).is_none(), "case {i}");
            }
        }
    }

    /// The chain's sponge squeezes and continues as [`Blake2b320Sponge`] does,
    /// also when resumed from its midstate between squeezes.
    #[test]
    fn the_chain_sponge_is_the_sponge() {
        let msg = message(700);
        let mut a = Blake2b320Sponge::default();
        let mut b = Blake2b320ChainSponge::default();
        let mut at = 0usize;
        for (step, take) in [200usize, 0, 8, 120, 128, 1, 243].into_iter().enumerate() {
            Update::update(&mut a, &msg[at..at + take]);
            b.absorb(&msg[at..at + take]);
            at += take;
            assert_eq!(a.state40(), b.state40(), "step {step}: state40");
            let resumed = Blake2b320ChainSponge::from_midstate(&b.midstate()).expect("reachable");
            assert_eq!(resumed, b, "step {step}: resumed");
            let x = Digest::finalize_reset(&mut a);
            assert_eq!(&x[..], &b.squeeze()[..], "step {step}: squeeze");
        }
    }
}
