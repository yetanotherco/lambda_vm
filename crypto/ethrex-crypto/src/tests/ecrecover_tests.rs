//! Known-answer tests for the full `recover_key` path (r/s parse,
//! decompress + parity, z-reduction, u1/u2, final keccak(X‖Y) address), and the
//! provider's answers against ethrex's own recovery on every edge.
//!
//! On host the ECREC call is not made, so these exercise the software recovery
//! that decides every signature the call bails on in the guest.

use crate::*;
use k256::elliptic_curve::ops::{Invert, Reduce};
use k256::elliptic_curve::sec1::ToEncodedPoint;
use k256::{AffinePoint, FieldBytes, ProjectivePoint, Scalar, U256};

/// `p`'s affine coordinates, big-endian (`p` is not the identity).
fn affine_be(p: &AffinePoint) -> ([u8; 32], [u8; 32]) {
    let encoded = p.to_encoded_point(false);
    let mut x = [0u8; 32];
    let mut y = [0u8; 32];
    x.copy_from_slice(encoded.x().expect("not the identity"));
    y.copy_from_slice(encoded.y().expect("not the identity"));
    (x, y)
}

/// Build a valid ECDSA/secp256k1 signature from (d, kk, msg) using only the
/// k256 primitives already imported and return `(sig, recid, expected_addr)`.
///
/// `expected_addr` = keccak(X‖Y) of the uncompressed public key, exactly as
/// `recover_key` computes it.
fn make_ecdsa_fixture(d: Scalar, kk: Scalar, msg: [u8; 32]) -> ([u8; 64], u8, [u8; 32]) {
    assert!(!bool::from(d.is_zero()), "private key must be nonzero");
    assert!(!bool::from(kk.is_zero()), "nonce must be nonzero");

    // Public key Q = d·G.
    let q = (ProjectivePoint::GENERATOR * d).to_affine();
    let q_uncompressed = q.to_encoded_point(false);
    let expected = keccak_hash(&q_uncompressed.as_bytes()[1..65]);

    // R = kk·G; r = reduce(Rx); assert r ≠ 0.
    let r_point = (ProjectivePoint::GENERATOR * kk).to_affine();
    let (rx, ry) = affine_be(&r_point);
    let r = <Scalar as Reduce<U256>>::reduce_bytes(&rx.into());
    assert!(!bool::from(r.is_zero()), "r must be nonzero");
    // rx is in Fp; since n < p, rx >= n with probability ~2^{-128}. When that
    // happens r = rx-n and the signature requires the high-x recovery bit
    // (recid >= 2, meaning R.x = r+n) which recover_key does not handle.
    // Assert no reduction occurred so the low-x path is valid.
    assert_eq!(
        r.to_bytes()[..],
        rx[..],
        "rx >= n: this kk needs high-x recovery (recid >= 2) — pick a different nonce"
    );

    // recid parity: low bit of Ry (big-endian, byte 31).
    let recid = ry[31] & 1;

    // z = reduce(msg).
    let z = <Scalar as Reduce<U256>>::reduce_bytes(&FieldBytes::from(msg));

    // s = kk⁻¹ · (z + r·d).
    let s = kk.invert_vartime().expect("kk is nonzero") * (z + r * d);
    assert!(!bool::from(s.is_zero()), "s must be nonzero");

    // sig = r (BE, 32 bytes) ‖ s (BE, 32 bytes).
    let mut sig = [0u8; 64];
    sig[..32].copy_from_slice(&r.to_bytes());
    sig[32..].copy_from_slice(&s.to_bytes());

    (sig, recid, expected)
}

#[test]
fn ecrecover_known_answer_three_tuples() {
    // Three distinct (d, kk, msg) tuples — deterministic, no RNG.
    let tuples: &[(u64, u64, [u8; 32])] = &[
        (0x0000_0000_0000_0001u64, 0x0000_0000_dead_beefu64, {
            let mut m = [0u8; 32];
            m[31] = 0x42;
            m
        }),
        (0x00c0_ffee_dead_beef_u64, 0x0123_4567_89ab_cdef_u64, {
            let mut m = [0u8; 32];
            m[0] = 0xff;
            m[31] = 0x01;
            m
        }),
        (0x0bad_f00d_1337_cafe, 0xfeed_face_0000_0001, {
            let mut m = [0u8; 32];
            for (i, b) in m.iter_mut().enumerate() {
                *b = i as u8;
            }
            m
        }),
    ];

    for &(d_u64, kk_u64, msg) in tuples {
        let d = Scalar::from(d_u64);
        let kk = Scalar::from(kk_u64);
        let (sig, recid, expected) = make_ecdsa_fixture(d, kk, msg);
        let crypto = LambdaVmEcsmCrypto;
        match crypto.secp256k1_ecrecover(&sig, recid, &msg) {
            Ok(got) => assert_eq!(
                got, expected,
                "ecrecover returned wrong address for d={d_u64:#x} kk={kk_u64:#x}"
            ),
            Err(e) => panic!("ecrecover failed for d={d_u64:#x} kk={kk_u64:#x}: {e:?}"),
        }
    }
}

#[test]
fn ecrecover_rejects_zero_s() {
    // sig = valid r ‖ 0x00..00 (s = 0) must return InvalidSignature.
    let mut sig = [0u8; 64];
    // r = 1 (nonzero, but s = 0 in the second half).
    sig[31] = 0x01;
    let msg = [0u8; 32];
    let crypto = LambdaVmEcsmCrypto;
    assert!(
        matches!(
            crypto.secp256k1_ecrecover(&sig, 0, &msg),
            Err(CryptoError::InvalidSignature)
        ),
        "expected InvalidSignature for zero s"
    );
}

#[test]
fn ecrecover_rejects_zero_r() {
    // sig = 0x00..00 ‖ valid s must return InvalidSignature.
    let mut sig = [0u8; 64];
    sig[63] = 0x01; // s = 1, r = 0
    let msg = [0u8; 32];
    let crypto = LambdaVmEcsmCrypto;
    assert!(
        matches!(
            crypto.secp256k1_ecrecover(&sig, 0, &msg),
            Err(CryptoError::InvalidSignature)
        ),
        "expected InvalidSignature for zero r"
    );
}

/// ethrex's own recovery (the `Crypto` trait's default, pure Rust k256): the
/// reference every answer of the provider must match.
#[derive(Debug)]
struct TraitDefault;
impl Crypto for TraitDefault {}

/// The provider's answer and ethrex's, as comparable values.
fn both(sig: &[u8; 64], recid: u8, msg: &[u8; 32]) -> [Result<[u8; 32], String>; 2] {
    [
        LambdaVmEcsmCrypto.secp256k1_ecrecover(sig, recid, msg),
        TraitDefault.secp256k1_ecrecover(sig, recid, msg),
    ]
    .map(|answer| answer.map_err(|e| format!("{e:?}")))
}

/// Edge inputs, each against ethrex's trait-default recovery (the software path
/// the guest takes whenever its ECREC call bails): the high-s and low-s forms of
/// every signature (which recover the same key with the opposite parity), every
/// recovery id, a hash of zero and of N (`u1 = 0`), `x(u1·G) = x(u2·R)` with a key
/// and at infinity, an `r` that is no curve point's x, and `r` or `s` at zero or at
/// or above the curve order.
#[test]
fn the_provider_answers_as_ethrex_on_every_edge() {
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut next = move || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        state.wrapping_mul(0x2545_F491_4F6C_DD1D)
    };
    let n_bytes: [u8; 32] = [
        0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
        0xFE, 0xBA, 0xAE, 0xDC, 0xE6, 0xAF, 0x48, 0xA0, 0x3B, 0xBF, 0xD2, 0x5E, 0x8C, 0xD0, 0x36,
        0x41, 0x41,
    ];
    let mut cases = 0;
    while cases < 60 {
        let d = Scalar::from(next()) * Scalar::from(next()) + Scalar::ONE;
        let kk = Scalar::from(next()) * Scalar::from(next()) + Scalar::ONE;
        let mut msg = [0u8; 32];
        for chunk in msg.chunks_mut(8) {
            chunk.copy_from_slice(&next().to_le_bytes());
        }
        let rx = affine_be(&(ProjectivePoint::GENERATOR * kk).to_affine()).0;
        if <Scalar as Reduce<U256>>::reduce_bytes(&rx.into()).to_bytes()[..] != rx[..] {
            continue;
        }
        let (sig, recid, want_addr) = make_ecdsa_fixture(d, kk, msg);

        // The signature and its other-s form (s -> n - s, parity flipped).
        let s = <Scalar as Reduce<U256>>::reduce_bytes(<&FieldBytes>::from(&sig[32..]));
        let mut high = sig;
        high[32..].copy_from_slice(&(-s).to_bytes());
        for (form, recid) in [(sig, recid), (high, recid ^ 1)] {
            assert_eq!(
                both(&form, recid, &msg),
                [Ok(want_addr), Ok(want_addr)],
                "case {cases}"
            );
        }

        // Every recovery id, including the invalid ones; a hash of zero and of N.
        for recid in [0u8, 1, 2, 3, 4, 27, 28, 255] {
            let [ours, ethrex] = both(&sig, recid, &msg);
            assert_eq!(ours, ethrex, "case {cases} recid {recid}");
        }
        for z in [[0u8; 32], n_bytes] {
            let [ours, ethrex] = both(&sig, recid, &z);
            assert!(ours.is_ok(), "case {cases}: a hash of zero recovers a key");
            assert_eq!(ours, ethrex, "case {cases}: z {z:x?}");
        }
        cases += 1;
    }

    // x(u1·G) = x(u2·R) for R = kk·G: u1/u2 = −z/s, so z = −kk·s gives u1·G = u2·R
    // (the key 2·u1·G) and z = kk·s gives u1·G = −u2·R (the point at infinity).
    let kk = Scalar::from(0x0bad_f00d_1337_cafe_u64);
    let (rx, ry) = affine_be(&(ProjectivePoint::GENERATOR * kk).to_affine());
    let s = Scalar::from(0x1234_5678_9abc_def1_u64);
    let mut sig = [0u8; 64];
    sig[..32].copy_from_slice(&rx);
    sig[32..].copy_from_slice(&s.to_bytes());
    let recid = ry[31] & 1;
    let same: [u8; 32] = (-(kk * s)).to_bytes().into();
    let opposite: [u8; 32] = (kk * s).to_bytes().into();
    let [ours, ethrex] = both(&sig, recid, &same);
    assert!(ours.is_ok(), "u1·G = u2·R recovers 2·u1·G");
    assert_eq!(ours, ethrex);
    assert!(matches!(
        LambdaVmEcsmCrypto.secp256k1_ecrecover(&sig, recid, &opposite),
        Err(CryptoError::RecoveryFailed)
    ));
    let [ours, ethrex] = both(&sig, recid, &opposite);
    assert_eq!(ours, ethrex);

    // An r that is no curve point's x (x³ + 7 a non-residue): no R to decompress.
    let mut x = 1u64;
    let bad_x = loop {
        let fx = k256::FieldElement::from_u64(x);
        if bool::from(
            (fx.square() * fx + k256::FieldElement::from_u64(7))
                .sqrt()
                .is_none(),
        ) {
            break x;
        }
        x += 1;
    };
    assert_eq!(bad_x, 5, "5 is the smallest x of no curve point");
    let mut sig = [0u8; 64];
    sig[24..32].copy_from_slice(&bad_x.to_be_bytes());
    sig[63] = 1;
    let msg = [0x42u8; 32];
    for recid in [0u8, 1] {
        assert!(matches!(
            LambdaVmEcsmCrypto.secp256k1_ecrecover(&sig, recid, &msg),
            Err(CryptoError::RecoveryFailed)
        ));
        let [ours, ethrex] = both(&sig, recid, &msg);
        assert_eq!(ours, ethrex);
    }

    // r or s at zero, at or above the curve order n: rejected before any recovery.
    for (r_half, s_half) in [
        ([0u8; 32], [1u8; 32]),
        ([1u8; 32], [0u8; 32]),
        (n_bytes, [1u8; 32]),
        ([1u8; 32], n_bytes),
        ([0xFF; 32], [1u8; 32]),
        ([1u8; 32], [0xFF; 32]),
    ] {
        let mut sig = [0u8; 64];
        sig[..32].copy_from_slice(&r_half);
        sig[32..].copy_from_slice(&s_half);
        assert!(matches!(
            LambdaVmEcsmCrypto.secp256k1_ecrecover(&sig, 0, &msg),
            Err(CryptoError::InvalidSignature)
        ));
        let [ours, ethrex] = both(&sig, 0, &msg);
        assert_eq!(ours, ethrex);
    }
}

/// go-ethereum's ECRECOVER precompile vectors, copied verbatim (name, input,
/// expected output) from `core/vm/testdata/precompiles/ecRecover.json` in
/// github.com/ethereum/go-ethereum, as last changed by commit
/// a3cd8a040a4ffe04a7b455f11a6c049a9b29b1c5 (the file's sha256 is
/// 58c02c28fbe2739e13d77444fa6cd44b1109b3eed6a92926681bcbf032576e7d). Each input is
/// `hash ‖ v ‖ r ‖ s`, 32 bytes each (the first has 32 bytes more, which the
/// precompile ignores); the expected output is the address left-padded to 32 bytes,
/// or empty when the precompile recovers nothing.
const GETH_ECRECOVER_VECTORS: [(&str, &str, &str); 5] = [
    (
        "CallEcrecoverUnrecoverableKey",
        "a8b53bdf3306a35a7103ab5504a0c9b492295564b6202b1942a84ef300107281000000000000000000000000000000000000000000000000000000000000001b307835653165303366353363653138623737326363623030393366663731663366353366356337356237346463623331613835616138623838393262346538621122334455667788991011121314151617181920212223242526272829303132",
        "",
    ),
    (
        "ValidKey",
        "18c547e4f7b0f325ad1e56f57e26c745b09a3e503d86e00e5255ff7f715d3d1c000000000000000000000000000000000000000000000000000000000000001c73b1693892219d736caba55bdb67216e485557ea6b6af75f37096c9aa6a5a75feeb940b1d03b21e36b0e47e79769f095fe2ab855bd91e3a38756b7d75a9c4549",
        "000000000000000000000000a94f5374fce5edbc8e2a8697c15331677e6ebf0b",
    ),
    (
        "InvalidHighV-bits-1",
        "18c547e4f7b0f325ad1e56f57e26c745b09a3e503d86e00e5255ff7f715d3d1c100000000000000000000000000000000000000000000000000000000000001c73b1693892219d736caba55bdb67216e485557ea6b6af75f37096c9aa6a5a75feeb940b1d03b21e36b0e47e79769f095fe2ab855bd91e3a38756b7d75a9c4549",
        "",
    ),
    (
        "InvalidHighV-bits-2",
        "18c547e4f7b0f325ad1e56f57e26c745b09a3e503d86e00e5255ff7f715d3d1c000000000000000000000000000000000000001000000000000000000000001c73b1693892219d736caba55bdb67216e485557ea6b6af75f37096c9aa6a5a75feeb940b1d03b21e36b0e47e79769f095fe2ab855bd91e3a38756b7d75a9c4549",
        "",
    ),
    (
        "InvalidHighV-bits-3",
        "18c547e4f7b0f325ad1e56f57e26c745b09a3e503d86e00e5255ff7f715d3d1c000000000000000000000000000000000000001000000000000000000000011c73b1693892219d736caba55bdb67216e485557ea6b6af75f37096c9aa6a5a75feeb940b1d03b21e36b0e47e79769f095fe2ab855bd91e3a38756b7d75a9c4549",
        "",
    ),
];

/// Bytes from hex digits.
fn unhex(s: &str) -> Vec<u8> {
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).expect("hex"))
        .collect()
}

/// The ECRECOVER precompile over `crypto`, as ethrex's levm runs it
/// (`crates/vm/levm/src/precompiles.rs`, `ecrecover`): the input zero-padded to 128
/// bytes, `v` exactly 27 or 28 as a 256-bit word (else no output), then the
/// provider's recovery; the address left-padded to 32 bytes, or no output when the
/// recovery fails.
fn precompile(crypto: &dyn Crypto, input: &[u8]) -> Vec<u8> {
    let mut padded = input.to_vec();
    padded.resize(padded.len().max(128), 0);
    let (hash, v, sig) = (&padded[..32], &padded[32..64], &padded[64..128]);
    if v[..31] != [0u8; 31] || !matches!(v[31], 27 | 28) {
        return Vec::new();
    }
    let msg: [u8; 32] = hash.try_into().unwrap();
    let sig: [u8; 64] = sig.try_into().unwrap();
    match crypto.secp256k1_ecrecover(&sig, v[31] - 27, &msg) {
        Ok(address_hash) => {
            let mut out = vec![0u8; 12];
            out.extend_from_slice(&address_hash[12..]);
            out
        }
        Err(_) => Vec::new(),
    }
}

/// ★ go-ethereum's ECRECOVER vectors ([`GETH_ECRECOVER_VECTORS`]), an answer key
/// that is not this repository's: through the precompile the provider gives each
/// expected output, the valid key's address and an empty output for the key that
/// cannot be recovered (the three high-`v` inputs never reach the provider).
#[test]
fn the_provider_gives_geths_ecrecover_answers() {
    for (name, input, expected) in GETH_ECRECOVER_VECTORS {
        assert_eq!(
            precompile(&LambdaVmEcsmCrypto, &unhex(input)),
            unhex(expected),
            "{name}"
        );
    }
}

/// k256's own ECDSA recovery, `VerifyingKey::recover_from_prehash`, as ethrex's
/// zkVM providers call it (`crates/guest-program/src/crypto/shared.rs`,
/// `k256_ecrecover`): a high `s` normalized to `N − s` with the parity flipped
/// first, because that recovery takes only low-`s` signatures. A second
/// implementation (the recovery, then a verification of the signature against the
/// recovered key), not the formula under test. The address hash, or `None`.
fn k256_ecdsa_recovery(sig: &[u8; 64], recid: u8, msg: &[u8; 32]) -> Option<[u8; 32]> {
    use k256::ecdsa::{RecoveryId, Signature, VerifyingKey};
    let mut signature = Signature::from_slice(sig).ok()?;
    let mut recid = recid;
    if let Some(low) = signature.normalize_s() {
        signature = low;
        recid ^= 1;
    }
    let key =
        VerifyingKey::recover_from_prehash(msg, &signature, RecoveryId::from_byte(recid)?).ok()?;
    Some(keccak_hash(&key.to_encoded_point(false).as_bytes()[1..65]))
}

/// ★ The provider against k256's ECDSA recovery ([`k256_ecdsa_recovery`]) for
/// recovery ids 0 and 1: on valid signatures and their high-`s` forms, the same
/// signatures over a hash of zero and of N and with a wrong parity, random
/// `(r, s, hash)` triples (about half of all `r` are no curve point's x), and `r`
/// and `s` at 0, 1, N − 1, N and 2^256 − 1. Every answer is the same key, or no key
/// from both.
#[test]
fn the_provider_answers_as_k256_ecdsa_recovery() {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        state.wrapping_mul(0x2545_F491_4F6C_DD1D)
    };
    fn bytes32(next: &mut impl FnMut() -> u64) -> [u8; 32] {
        let mut out = [0u8; 32];
        for chunk in out.chunks_mut(8) {
            chunk.copy_from_slice(&next().to_le_bytes());
        }
        out
    }
    let n_bytes: [u8; 32] =
        unhex("fffffffffffffffffffffffffffffffebaaedce6af48a03bbfd25e8cd0364141")
            .try_into()
            .unwrap();
    let mut checked = 0usize;
    let mut recovered = 0usize;
    let mut compare = |sig: &[u8; 64], msg: &[u8; 32], what: &str| {
        for recid in [0u8, 1] {
            let ours = LambdaVmEcsmCrypto.secp256k1_ecrecover(sig, recid, msg).ok();
            let theirs = k256_ecdsa_recovery(sig, recid, msg);
            assert_eq!(
                ours, theirs,
                "{what}: recid {recid}, sig {sig:x?}, msg {msg:x?}"
            );
            checked += 1;
            recovered += usize::from(ours.is_some());
        }
    };

    for case in 0..24 {
        let d = Scalar::from(next()) * Scalar::from(next()) + Scalar::ONE;
        let kk = Scalar::from(next()) * Scalar::from(next()) + Scalar::ONE;
        let msg = bytes32(&mut next);
        let rx = affine_be(&(ProjectivePoint::GENERATOR * kk).to_affine()).0;
        if <Scalar as Reduce<U256>>::reduce_bytes(&rx.into()).to_bytes()[..] != rx[..] {
            continue;
        }
        let (sig, _, _) = make_ecdsa_fixture(d, kk, msg);
        let s = <Scalar as Reduce<U256>>::reduce_bytes(<&FieldBytes>::from(&sig[32..]));
        let mut high = sig;
        high[32..].copy_from_slice(&(-s).to_bytes());
        for form in [sig, high] {
            compare(&form, &msg, &format!("signature {case}"));
            compare(&form, &[0u8; 32], &format!("signature {case}, zero hash"));
            compare(&form, &n_bytes, &format!("signature {case}, hash N"));
        }
    }
    for case in 0..96 {
        let mut sig = [0u8; 64];
        sig[..32].copy_from_slice(&bytes32(&mut next));
        sig[32..].copy_from_slice(&bytes32(&mut next));
        compare(&sig, &bytes32(&mut next), &format!("random {case}"));
    }
    let n_minus_1: [u8; 32] = (-Scalar::ONE).to_bytes().into();
    let mut one = [0u8; 32];
    one[31] = 1;
    let edges = [[0u8; 32], one, n_minus_1, n_bytes, [0xFF; 32]];
    let valid = make_ecdsa_fixture(Scalar::from(7u64), Scalar::from(11u64), [0x42; 32]).0;
    for (i, edge) in edges.iter().enumerate() {
        let mut sig = valid;
        sig[..32].copy_from_slice(edge);
        compare(&sig, &[0x42; 32], &format!("r edge {i}"));
        let mut sig = valid;
        sig[32..].copy_from_slice(edge);
        compare(&sig, &[0x42; 32], &format!("s edge {i}"));
    }
    println!("K256 ECDSA DIFFERENTIAL: {checked} answers compared, {recovered} keys");
    assert!(
        recovered > checked / 4,
        "the comparison covers recovered keys"
    );
}
