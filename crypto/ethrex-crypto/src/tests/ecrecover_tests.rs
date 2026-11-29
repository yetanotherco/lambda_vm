//! Known-answer tests for the full `recover_key` path (r/s parse,
//! decompress + parity, z-reduction, u1/u2, final keccak(X‖Y) address), and the
//! provider's answers against ethrex's own recovery on every edge.
//!
//! On host the ECREC call is not made, so these exercise the software recovery
//! that decides every signature the call bails on in the guest.

use crate::*;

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
