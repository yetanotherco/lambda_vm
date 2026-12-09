//! Tests for the ECDSA-recovery call's reference (`ecrecover`) and witness
//! (`compute_ecrec_witness`): k256-signed signatures recover their key on both
//! parities, a hash of zero or N and equal chain points recover theirs too, every
//! input class the call bails on bails, and the witness agrees with the reference
//! and satisfies its relations (the witness builder asserts every limb identity it
//! writes).

use k256::elliptic_curve::PrimeField;
use k256::elliptic_curve::ops::{LinearCombination, Reduce};
use k256::elliptic_curve::point::DecompressPoint;
use k256::elliptic_curve::sec1::ToEncodedPoint;
use k256::{AffinePoint, ProjectivePoint, Scalar, U256};
use num_bigint::BigUint;

use crate::ecrec::{
    ECREC_STATUS_BAIL, ECREC_STATUS_KEY, ECREC_STATUS_NO_KEY, EcrecAnswer, compute_ecrec_witness,
    ecrec_answer, ecrecover,
};
use crate::{n, p, to_le_32};

/// A deterministic xorshift stream.
fn rng(seed: u64) -> impl FnMut() -> u64 {
    let mut state = seed;
    move || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        state.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
}

fn scalar(next: &mut impl FnMut() -> u64) -> Scalar {
    Scalar::from(next()) * Scalar::from(next()) * Scalar::from(next()) + Scalar::from(next())
}

/// `(x, y)` of a point, big-endian.
fn xy(q: &ProjectivePoint) -> ([u8; 32], [u8; 32]) {
    let e = q.to_affine().to_encoded_point(false);
    let (mut x, mut y) = ([0u8; 32], [0u8; 32]);
    x.copy_from_slice(e.x().unwrap());
    y.copy_from_slice(e.y().unwrap());
    (x, y)
}

/// A signature by key `d` with nonce `k` on hash `msg`: `(r ‖ s, parity of R's y)`,
/// or `None` for the ~2^-128 nonces whose R.x exceeds N.
fn sign(d: Scalar, k: Scalar, msg: &[u8; 32]) -> Option<([u8; 64], u8)> {
    let (rx, ry) = xy(&(ProjectivePoint::GENERATOR * k));
    let r = Option::<Scalar>::from(Scalar::from_repr(rx.into()))?;
    let z = <Scalar as Reduce<U256>>::reduce_bytes(&(*msg).into());
    let s = Option::<Scalar>::from(k.invert())? * (z + r * d);
    let mut sig = [0u8; 64];
    sig[..32].copy_from_slice(&r.to_bytes());
    sig[32..].copy_from_slice(&s.to_bytes());
    Some((sig, ry[31] & 1))
}

/// Valid signatures recover their signer, and the witness says the same key.
#[test]
fn signatures_recover_their_key() {
    let mut next = rng(0x9E37_79B9_7F4A_7C15);
    let mut checked = 0;
    while checked < 60 {
        let (d, k) = (scalar(&mut next), scalar(&mut next));
        let mut msg = [0u8; 32];
        for c in msg.chunks_mut(8) {
            c.copy_from_slice(&next().to_le_bytes());
        }
        let Some((sig, parity)) = sign(d, k, &msg) else {
            continue;
        };
        let want = xy(&(ProjectivePoint::GENERATOR * d));
        assert_eq!(ecrecover(&sig, &msg, parity), Some(want), "round {checked}");
        let w = compute_ecrec_witness(&sig, &msg, parity);
        assert!(w.ok);
        assert_eq!(w.status(), ECREC_STATUS_KEY);
        let (mut qx, mut qy) = (w.x_q, w.y_q);
        qx.reverse();
        qy.reverse();
        assert_eq!((qx, qy), want, "round {checked}: the witness's key");
        // The other parity is the other R: a valid recovery of a different key.
        let other = ecrecover(&sig, &msg, parity ^ 1);
        assert!(other.is_some() && other != Some(want));
        checked += 1;
    }
}

/// Every input class the call refuses to compute bails, in the reference and the
/// witness alike: `r` or `s` outside `[1, N)`.
#[test]
fn invalid_inputs_bail() {
    let mut next = rng(7);
    let (d, k) = (scalar(&mut next), scalar(&mut next));
    let msg = [0x5Au8; 32];
    let (sig, _) = sign(d, k, &msg).expect("a valid signature");
    let n_be = {
        let mut b = to_le_32(&n());
        b.reverse();
        b
    };
    let with = |r: Option<[u8; 32]>, s: Option<[u8; 32]>| {
        let mut out = sig;
        if let Some(r) = r {
            out[..32].copy_from_slice(&r);
        }
        if let Some(s) = s {
            out[32..].copy_from_slice(&s);
        }
        out
    };
    let cases: Vec<(&str, [u8; 64], [u8; 32])> = vec![
        ("r = 0", with(Some([0; 32]), None), msg),
        ("r = N", with(Some(n_be), None), msg),
        ("r = 2^256 - 1", with(Some([0xFF; 32]), None), msg),
        ("s = 0", with(None, Some([0; 32])), msg),
        ("s = N", with(None, Some(n_be)), msg),
        ("s = 2^256 - 1", with(None, Some([0xFF; 32])), msg),
    ];
    // An r with no curve point: scan small values for a non-residue r^3 + 7.
    let pp = p();
    let nonres = (2u64..200)
        .find(|&x| {
            let rhs = (BigUint::from(x).pow(3) + 7u8) % &pp;
            rhs.modpow(&((&pp - 1u8) / 2u8), &pp) != BigUint::from(1u8)
        })
        .expect("a non-residue below 200");
    assert!(
        nonres > 0,
        "a non-residue r exists (it answers no key: below)"
    );
    for (name, sig, msg) in cases {
        for parity in [0, 1] {
            assert_eq!(
                ecrec_answer(&sig, &msg, parity),
                EcrecAnswer::Bail,
                "{name}, parity {parity}"
            );
            assert_eq!(
                ecrecover(&sig, &msg, parity),
                None,
                "{name}, parity {parity}"
            );
            let w = compute_ecrec_witness(&sig, &msg, parity);
            assert!(!w.ok, "{name}");
            assert_eq!(w.status(), ECREC_STATUS_BAIL);
            assert!(w.chain1.is_empty() && w.chain2.is_empty() && w.add.is_none());
            assert_eq!((w.x_q, w.y_q), ([0; 32], [0; 32]));
        }
    }
}

/// The key by ethrex's own formula (its software recovery): `u1·G + u2·R` with
/// `u1 = −z/r`, `u2 = s/r` and `R` the curve point with x = r and the parity, as
/// big-endian `(x, y)`; `None` for an `r` or `s` outside `[1, N)`, an `r` that is
/// no curve x, or a key at infinity.
fn formula_key(sig: &[u8; 64], msg: &[u8; 32], parity: u8) -> Option<([u8; 32], [u8; 32])> {
    let mut r_be = [0u8; 32];
    r_be.copy_from_slice(&sig[..32]);
    let mut s_be = [0u8; 32];
    s_be.copy_from_slice(&sig[32..]);
    let r = Option::<Scalar>::from(Scalar::from_repr(r_be.into()))?;
    let s = Option::<Scalar>::from(Scalar::from_repr(s_be.into()))?;
    if bool::from(r.is_zero()) || bool::from(s.is_zero()) {
        return None;
    }
    let big_r =
        Option::<AffinePoint>::from(AffinePoint::decompress(&r_be.into(), (parity & 1).into()))?;
    let z = <Scalar as Reduce<U256>>::reduce_bytes(&(*msg).into());
    let w = Option::<Scalar>::from(r.invert())?;
    let q = ProjectivePoint::lincomb(
        &ProjectivePoint::GENERATOR,
        &-(z * w),
        &ProjectivePoint::from(big_r),
        &(s * w),
    );
    (q != ProjectivePoint::IDENTITY).then(|| xy(&q))
}

/// `u1·G = ±u2·R`. With `R = t·G`, `A = B` exactly when `z = −s·t` and `A = −B`
/// when `z = s·t` (mod N). `A = B` is a key, `2·A`, which the witness finishes
/// with a doubling row (`op = 0`, the tangent at `A`); `A = −B` is the point at
/// infinity: no key (status 2), both chains and no finishing row.
#[test]
fn equal_chain_points_double_and_opposite_ones_have_no_key() {
    let mut next = rng(11);
    let mut done = 0;
    while done < 4 {
        let (t, s) = (scalar(&mut next), scalar(&mut next));
        let (rx, ry) = xy(&(ProjectivePoint::GENERATOR * t));
        if Option::<Scalar>::from(Scalar::from_repr(rx.into())).is_none() {
            continue;
        }
        let mut sig = [0u8; 64];
        sig[..32].copy_from_slice(&rx);
        sig[32..].copy_from_slice(&s.to_bytes());
        let parity = ry[31] & 1;

        let same: [u8; 32] = (-(s * t)).to_bytes().into();
        let want = formula_key(&sig, &same, parity).expect("A = B is a key");
        assert_eq!(ecrecover(&sig, &same, parity), Some(want));
        let w = compute_ecrec_witness(&sig, &same, parity);
        assert!(w.ok && w.dbl && !w.z0 && !w.chord());
        assert_eq!((w.x_a, w.y_a), (w.x_b, w.y_b), "A = B");
        let add = w.add.as_ref().expect("the finishing row");
        assert_eq!((add.op, add.next_op, add.round), (0, 0, 0), "a doubling");
        assert_eq!(
            (add.x_a, add.y_a, add.x_g, add.y_g),
            (w.x_a, w.y_a, w.x_b, w.y_b)
        );
        assert_eq!((add.x_r, add.y_r), (w.x_q, w.y_q));
        let (mut qx, mut qy) = (w.x_q, w.y_q);
        qx.reverse();
        qy.reverse();
        assert_eq!((qx, qy), want, "the witness's key");

        let opposite: [u8; 32] = (s * t).to_bytes().into();
        assert_eq!(formula_key(&sig, &opposite, parity), None, "A = −B: no key");
        assert_eq!(ecrecover(&sig, &opposite, parity), None);
        assert_eq!(ecrec_answer(&sig, &opposite, parity), EcrecAnswer::NoKey);
        let w = compute_ecrec_witness(&sig, &opposite, parity);
        assert!(w.ok && w.inf && !w.z0 && !w.dbl && !w.nqr && !w.chord());
        assert_eq!(w.status(), ECREC_STATUS_NO_KEY);
        assert!(!w.chain1.is_empty() && !w.chain2.is_empty() && w.add.is_none());
        assert_eq!(w.x_a, w.x_b, "xA = xB");
        assert_eq!(
            BigUint::from_bytes_le(&w.y_a) + BigUint::from_bytes_le(&w.y_b),
            p(),
            "yA + yB = p"
        );
        assert_eq!((w.x_q, w.y_q), ([0; 32], [0; 32]), "a zero key");
        done += 1;
    }
}

/// An `r` that is no curve point's x: no key (status 2), whatever `s`, `z` and
/// the parity. The witness holds `t` with `t² ≡ −(r³ + 7)` and `x2 ≡ −r²`
/// (mod p), each relation exact over the integers, and nothing of a chain.
#[test]
fn an_r_that_is_no_curve_x_has_no_key() {
    let pp = p();
    let mut found = 0;
    for x in 2u64..400 {
        let rhs = (BigUint::from(x).pow(3) + 7u8) % &pp;
        if rhs.modpow(&((&pp - 1u8) / 2u8), &pp) == BigUint::from(1u8) {
            continue;
        }
        let mut sig = [0u8; 64];
        sig[24..32].copy_from_slice(&x.to_be_bytes());
        sig[63] = (x % 200) as u8 + 1;
        for (msg, parity) in [([0x42u8; 32], 0u8), ([0u8; 32], 1)] {
            assert_eq!(
                ecrec_answer(&sig, &msg, parity),
                EcrecAnswer::NoKey,
                "r = {x}"
            );
            assert_eq!(formula_key(&sig, &msg, parity), None);
            let w = compute_ecrec_witness(&sig, &msg, parity);
            assert!(w.nqr && !w.ok && !w.inf, "r = {x}");
            assert_eq!(w.status(), ECREC_STATUS_NO_KEY);
            assert!(w.chain1.is_empty() && w.chain2.is_empty() && w.add.is_none());
            assert_eq!(
                (w.x_q, w.y_q, w.u1, w.u2),
                ([0; 32], [0; 32], [0; 32], [0; 32])
            );
            let (r, t, x2) = (
                BigUint::from(x),
                BigUint::from_bytes_le(&w.y_r),
                BigUint::from_bytes_le(&w.x2),
            );
            let (q0, q1) = (BigUint::from_bytes_le(&w.q0), BigUint::from_bytes_le(&w.q1));
            assert_eq!(&r * &r + &x2, &q0 * &pp, "r² + x2 = q0·p");
            assert_eq!(
                &t * &t + &pp * &pp + 7u8,
                &r * &x2 + &q1 * &pp,
                "t² + p² + 7 = r·x2 + q1·p"
            );
            assert_eq!((&t * &t + &r.pow(3) + 7u8) % &pp, BigUint::from(0u8));
        }
        found += 1;
    }
    assert!(found > 100, "about half of all x: {found}");
}

/// Every witness keeps the parity's low bit only, as the row's `PAR` column
/// (a bit) reads it (the call itself bails on a wider parity,
/// [`a_parity_above_one_bails`]): a key, no key because
/// `r` is no curve x (`r = 5`), and a bail (`r = 0`), each asked with
/// parity 2 and 3, hold the witness of parity 0 and 1.
#[test]
fn every_witness_keeps_the_paritys_low_bit() {
    let mut next = rng(11);
    let (d, k) = (scalar(&mut next), scalar(&mut next));
    let msg = [0x5Au8; 32];
    let (key_sig, _) = sign(d, k, &msg).expect("a valid signature");
    let mut five = [0u8; 64];
    five[31] = 5;
    five[63] = 1;
    let mut zero_r = key_sig;
    zero_r[..32].fill(0);
    for (sig, what) in [(key_sig, "key"), (five, "no curve x"), (zero_r, "bail")] {
        for parity in [2u8, 3] {
            let wide = compute_ecrec_witness(&sig, &msg, parity);
            let low = compute_ecrec_witness(&sig, &msg, parity & 1);
            assert_eq!(wide.parity, parity & 1, "{what}, parity {parity}");
            assert_eq!(
                (wide.status(), wide.y_r, wide.x_q, wide.y_q),
                (low.status(), low.y_r, low.x_q, low.y_q),
                "{what}, parity {parity}"
            );
        }
    }
    assert!(
        compute_ecrec_witness(&five, &msg, 2).nqr,
        "r = 5 is no curve x"
    );
    assert_eq!(
        compute_ecrec_witness(&zero_r, &msg, 3).status(),
        ECREC_STATUS_BAIL
    );
}

/// The call's answer for a parity other than 0 or 1 is a bail, never the
/// answer for its low bit: a key, no key and a bail input alike.
#[test]
fn a_parity_above_one_bails() {
    let mut next = rng(13);
    let (d, k) = (scalar(&mut next), scalar(&mut next));
    let msg = [0x5Au8; 32];
    let (key_sig, parity) = sign(d, k, &msg).expect("a valid signature");
    assert!(ecrecover(&key_sig, &msg, parity).is_some());
    let mut five = [0u8; 64];
    five[31] = 5;
    five[63] = 1;
    for sig in [key_sig, five] {
        for wide in [2u8, 3, 4, 27, 255] {
            assert_eq!(
                crate::ecrec::ecrec_answer_and_chains(&sig, &msg, wide),
                (EcrecAnswer::Bail, false),
                "parity {wide}"
            );
            assert_eq!(ecrecover(&sig, &msg, wide), None, "parity {wide}");
        }
    }
}

/// A hash of zero or N (`u1 = 0`): the key is `u2·R`, the second chain's point.
/// The witness has no first chain and no finishing row, `u1` and `A` zero.
#[test]
fn a_hash_of_zero_or_n_takes_the_second_chain() {
    let mut next = rng(19);
    let n_be: [u8; 32] = {
        let mut b = to_le_32(&n());
        b.reverse();
        b
    };
    let mut done = 0;
    while done < 6 {
        let (d, k) = (scalar(&mut next), scalar(&mut next));
        let msg = [0x5Au8; 32];
        let Some((sig, parity)) = sign(d, k, &msg) else {
            continue;
        };
        for z in [[0u8; 32], n_be] {
            for par in [parity, parity ^ 1] {
                let want = formula_key(&sig, &z, par).expect("a key");
                assert_eq!(ecrecover(&sig, &z, par), Some(want));
                let w = compute_ecrec_witness(&sig, &z, par);
                assert!(w.ok && w.z0 && !w.dbl && !w.chord());
                assert_eq!(w.status(), ECREC_STATUS_KEY);
                assert_eq!(w.u1, [0; 32]);
                assert_eq!((w.len1, w.x_a, w.y_a), (0, [0; 32], [0; 32]));
                assert!(w.chain1.is_empty() && w.add.is_none());
                assert!(!w.chain2.is_empty());
                assert_eq!((w.x_q, w.y_q), (w.x_b, w.y_b), "the key is B");
                let (mut qx, mut qy) = (w.x_q, w.y_q);
                qx.reverse();
                qy.reverse();
                assert_eq!((qx, qy), want, "the witness's key");
                assert_eq!(BigUint::from_bytes_le(&w.z), BigUint::from_bytes_be(&z));
            }
        }
        done += 1;
    }
}

/// ★ The call's answer against ethrex's formula ([`formula_key`]) on 500 random
/// signatures (both parities, high and low `s`), each also over a hash of zero
/// and of N, and on the constructed cases: equal and opposite chain points, a
/// transfer-style signature by `d = −2·z/r`, `s = z/k` (a key at infinity), and
/// `r = 5` (no curve x). The same key, or no key from both (the call's "no
/// key" exactly when `r` and `s` are in `[1, N)`, a bail otherwise); and the
/// witness says the same.
#[test]
fn the_call_answers_as_the_formula() {
    let mut next = rng(0xD1FF);
    let n_be: [u8; 32] = {
        let mut b = to_le_32(&n());
        b.reverse();
        b
    };
    let mut checked = 0usize;
    let mut keys = 0usize;
    let in_range = |be: &[u8]| {
        let v = BigUint::from_bytes_be(be);
        v != BigUint::from(0u8) && v < n()
    };
    let mut check = |sig: &[u8; 64], msg: &[u8; 32], what: &str| {
        for parity in [0u8, 1] {
            let want = formula_key(sig, msg, parity);
            assert_eq!(ecrecover(sig, msg, parity), want, "{what}, parity {parity}");
            let answer = match want {
                Some((x, y)) => EcrecAnswer::Key(x, y),
                None if in_range(&sig[..32]) && in_range(&sig[32..]) => EcrecAnswer::NoKey,
                None => EcrecAnswer::Bail,
            };
            assert_eq!(
                ecrec_answer(sig, msg, parity),
                answer,
                "{what}, parity {parity}"
            );
            checked += 1;
            keys += usize::from(want.is_some());
        }
    };
    let mut signed = 0;
    while signed < 500 {
        let (d, k) = (scalar(&mut next), scalar(&mut next));
        let mut msg = [0u8; 32];
        for c in msg.chunks_mut(8) {
            c.copy_from_slice(&next().to_le_bytes());
        }
        let Some((sig, _)) = sign(d, k, &msg) else {
            continue;
        };
        let mut s_be = [0u8; 32];
        s_be.copy_from_slice(&sig[32..]);
        let s = <Scalar as Reduce<U256>>::reduce_bytes(&s_be.into());
        let mut high = sig;
        high[32..].copy_from_slice(&(-s).to_bytes());
        for form in [sig, high] {
            check(&form, &msg, &format!("signature {signed}"));
            check(&form, &[0u8; 32], &format!("signature {signed}, zero hash"));
            check(&form, &n_be, &format!("signature {signed}, hash N"));
        }
        signed += 1;
    }

    // Constructed: R = k·G, so z = −s·k gives u1·G = u2·R and z = s·k gives
    // u1·G = −u2·R; a key d = −2·z/r chosen for a fixed hash; r = 5.
    let k = Scalar::from(0x0bad_f00d_1337_cafe_u64);
    let (rx, _) = xy(&(ProjectivePoint::GENERATOR * k));
    let s = Scalar::from(0x1234_5678_9abc_def1_u64);
    let mut sig = [0u8; 64];
    sig[..32].copy_from_slice(&rx);
    sig[32..].copy_from_slice(&s.to_bytes());
    check(&sig, &(-(s * k)).to_bytes().into(), "u1·G = u2·R");
    check(&sig, &(s * k).to_bytes().into(), "u1·G = −u2·R");
    let msg = [0xA7u8; 32];
    let z = <Scalar as Reduce<U256>>::reduce_bytes(&msg.into());
    let r = Option::<Scalar>::from(Scalar::from_repr(rx.into())).expect("R.x below N");
    let d = -(z + z) * r.invert().unwrap();
    let (dsig, dpar) = sign(d, k, &msg).expect("a signature by d");
    assert_eq!(
        ecrecover(&dsig, &msg, dpar),
        Some(xy(&(ProjectivePoint::GENERATOR * d))),
        "the doubling key recovers d"
    );
    assert!(compute_ecrec_witness(&dsig, &msg, dpar).dbl);
    check(&dsig, &msg, "d = −2z/r");
    let mut five = [0u8; 64];
    five[31] = 5;
    five[63] = 1;
    check(&five, &[0x42u8; 32], "r = 5");
    for (i, (sig, msg)) in [
        (sig, (-(s * k)).to_bytes().into()),
        (dsig, msg),
        (sig, [0u8; 32]),
    ]
    .iter()
    .enumerate()
    {
        for parity in [0u8, 1] {
            let w = compute_ecrec_witness(sig, msg, parity);
            // `ok` is also a computed row that proves no key (`inf`): the key is
            // status 0's.
            let key = (w.status() == ECREC_STATUS_KEY).then(|| {
                let (mut x, mut y) = (w.x_q, w.y_q);
                x.reverse();
                y.reverse();
                (x, y)
            });
            assert_eq!(
                key,
                formula_key(sig, msg, parity),
                "constructed {i}, parity {parity}"
            );
        }
    }
    println!("ECREC FORMULA DIFFERENTIAL: {checked} answers, {keys} keys");
    assert!(keys > checked / 2, "most answers are keys");
}

/// `ecrec_answer_and_chains` says a call runs the two chains exactly when its
/// witness does (a key, a zero hash's key included, or no key because
/// `A = −B`), and none for an `r` that is no curve x and for a bail; its
/// answer is `ecrec_answer`'s.
#[test]
fn the_chains_flag_is_the_witnesses() {
    let k = Scalar::from(0x0bad_f00d_1337_cafe_u64);
    let (rx, ry) = xy(&(ProjectivePoint::GENERATOR * k));
    let s = Scalar::from(0x1234_5678_9abc_def1_u64);
    let mut sig = [0u8; 64];
    sig[..32].copy_from_slice(&rx);
    sig[32..].copy_from_slice(&s.to_bytes());
    let parity = ry[31] & 1;
    let mut five = [0u8; 64];
    five[31] = 5;
    five[63] = 1;
    let mut zero_r = sig;
    zero_r[..32].fill(0);
    for (sig, msg, parity, chains, what) in [
        (sig, [0x42u8; 32], parity, true, "a key"),
        (sig, [0u8; 32], parity, true, "a zero hash"),
        (
            sig,
            (-(s * k)).to_bytes().into(),
            parity,
            true,
            "u1·G = u2·R",
        ),
        (sig, (s * k).to_bytes().into(), parity, true, "u1·G = −u2·R"),
        (five, [0x42u8; 32], 0, false, "r = 5"),
        (zero_r, [0x42u8; 32], 0, false, "r = 0"),
    ] {
        let (answer, runs) = crate::ecrec::ecrec_answer_and_chains(&sig, &msg, parity);
        assert_eq!(answer, ecrec_answer(&sig, &msg, parity), "{what}");
        assert_eq!(runs, chains, "{what}");
        let w = compute_ecrec_witness(&sig, &msg, parity);
        assert_eq!(runs, !w.chain2.is_empty(), "{what}: the witness");
    }
}

/// A message hash at or above N is reduced as the recovery reduces it: `z` and
/// `z − N` recover the same key (the witness's `u1` relation takes `z` unreduced).
#[test]
fn a_hash_above_n_is_reduced() {
    let mut next = rng(13);
    let mut z_small = [0u8; 32];
    z_small[31] = 5; // z = 5; z + N < 2^256
    let z_big = {
        let mut b = to_le_32(&(n() + 5u8));
        b.reverse();
        b
    };
    let (d, k) = (scalar(&mut next), scalar(&mut next));
    let (sig, parity) = sign(d, k, &z_small).expect("valid");
    let want = xy(&(ProjectivePoint::GENERATOR * d));
    assert_eq!(ecrecover(&sig, &z_small, parity), Some(want));
    assert_eq!(ecrecover(&sig, &z_big, parity), Some(want));
    let w = compute_ecrec_witness(&sig, &z_big, parity);
    assert!(w.ok);
    assert_eq!(
        w.z,
        to_le_32(&(n() + 5u8)),
        "z is the hash as read, unreduced"
    );
}

/// The witness's chains are the double-and-add of u1 and u2: one ECDAS row per
/// double and per add below the top bit.
#[test]
fn the_chains_have_one_row_per_step() {
    let mut next = rng(17);
    let (d, k) = (scalar(&mut next), scalar(&mut next));
    let msg = [0x33u8; 32];
    let (sig, parity) = sign(d, k, &msg).expect("valid");
    let w = compute_ecrec_witness(&sig, &msg, parity);
    for (u, len, chain) in [(&w.u1, w.len1, &w.chain1), (&w.u2, w.len2, &w.chain2)] {
        let ones: u32 = u.iter().map(|b| b.count_ones()).sum();
        assert_eq!(chain.len(), len as usize + ones as usize - 1);
        assert_eq!(BigUint::from_bytes_le(u).bits() - 1, u64::from(len));
    }
    let add = w.add.as_ref().expect("the final addition");
    assert_eq!((add.op, add.next_op, add.round), (1, 0, 0));
    assert_eq!(
        (add.x_a, add.y_a, add.x_g, add.y_g),
        (w.x_a, w.y_a, w.x_b, w.y_b)
    );
    assert_eq!((add.x_r, add.y_r), (w.x_q, w.y_q));
    assert_eq!(w.y_r[0] & 1, parity);
    assert_eq!(w.y_r[0], 2 * w.h + parity);
}
