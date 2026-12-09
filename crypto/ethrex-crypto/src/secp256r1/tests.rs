//! The guest's P256VERIFY against the `p256` crate (ethrex's trait default, the
//! answer every other client gives), on the EIP-7951, go-ethereum and Wycheproof
//! vectors, random signatures and the exceptional inputs of the joint ladder, with
//! a call model that refuses (by panicking) every call the executor would refuse.

use std::io::Read;

use ethrex_common::types::Fork;
use ethrex_common::{Address, Bytes};
use ethrex_crypto::Crypto;
use ethrex_levm::errors::VMError;
use ethrex_levm::precompiles::execute_precompile;
use num_bigint::BigUint;
use p256::ecdsa::signature::hazmat::PrehashSigner;
use p256::ecdsa::{Signature, SigningKey};
use p256::elliptic_curve::point::AffineCoordinates;
use p256::elliptic_curve::sec1::{FromEncodedPoint, ToEncodedPoint};
use p256::elliptic_curve::PrimeField;
use p256::{AffinePoint, EncodedPoint, ProjectivePoint, Scalar};
use sha2::{Digest, Sha256};

use super::{verify, B, G_MULTIPLES, N, P};
use crate::arith::{Call, Software, OP_ADD, OP_MUL, OP_SUB, U256};

fn big(v: &U256) -> BigUint {
    BigUint::from_slice(
        &v.iter()
            .flat_map(|&l| [l as u32, (l >> 32) as u32])
            .collect::<Vec<_>>(),
    )
}

fn limbs(v: &BigUint) -> U256 {
    let mut out = [0u64; 4];
    for (i, d) in v.to_u64_digits().into_iter().enumerate() {
        out[i] = d;
    }
    out
}

fn be(v: &BigUint) -> [u8; 32] {
    let b = v.to_bytes_be();
    let mut out = [0u8; 32];
    out[32 - b.len()..].copy_from_slice(&b);
    out
}

/// The ARITH256 call, exactly: it panics on every call the executor refuses
/// (a zero modulus, a multiply with both operands at or above the modulus, a
/// subtraction with `y > x + m`, an operation the table does not have) and
/// counts the calls.
#[derive(Default)]
pub(crate) struct Exact {
    pub(crate) calls: usize,
}

impl Call for Exact {
    fn op(&mut self, x: &mut U256, y: &U256, m: &U256, op: u64) -> bool {
        self.calls += 1;
        let (bx, by, bm) = (big(x), big(y), big(m));
        assert!(bm != BigUint::from(0u8), "a call with a zero modulus");
        let d = match op {
            OP_MUL => {
                assert!(
                    bx < bm || by < bm,
                    "a multiply with both operands unreduced"
                );
                bx * by % &bm
            }
            OP_ADD => (bx + by) % &bm,
            OP_SUB => {
                assert!(by <= &bx + &bm, "a subtraction the table refuses");
                (bx + &bm - by) % &bm
            }
            _ => panic!("an operation the call does not have"),
        };
        *x = limbs(&d);
        true
    }

    fn square(&mut self, x: &mut U256, m: &U256) -> bool {
        let y = *x;
        self.op(x, &y, m, OP_MUL)
    }

    fn muladd(&mut self, _: &mut U256, _: &mut U256, _: &U256, _: &U256) -> bool {
        panic!("P256VERIFY makes no wide call")
    }

    fn div(&mut self, _: &mut U256, _: &mut U256, _: &U256) -> bool {
        panic!("P256VERIFY makes no divide call")
    }
}

/// The guest's answer through the exact call model (so never a refused call),
/// checked against the `p256` crate's; returns the guest's answer and calls.
fn guest_and_reference(msg: &[u8; 32], sig: &[u8; 64], pk: &[u8; 64]) -> (bool, usize) {
    let mut call = Exact::default();
    let got = verify(msg, sig, pk, &mut call).expect("the model takes every address");
    let want = Software.secp256r1_verify(msg, sig, pk);
    assert_eq!(got, want, "msg {msg:x?} sig {sig:x?} pk {pk:x?}");
    (got, call.calls)
}

fn input(msg: &[u8; 32], sig: &[u8; 64], pk: &[u8; 64]) -> Vec<u8> {
    [&msg[..], &sig[..], &pk[..]].concat()
}

/// The provider's P256VERIFY on the model: the guest's algorithm, as the
/// provider calls it on riscv64.
#[derive(Debug)]
struct Guest;

impl Crypto for Guest {
    fn secp256r1_verify(&self, msg: &[u8; 32], sig: &[u8; 64], pk: &[u8; 64]) -> bool {
        verify(msg, sig, pk, &mut Exact::default()).expect("the model takes every address")
    }
}

/// ethrex's trait default (the `p256` crate).
#[derive(Debug)]
struct Reference;

impl Crypto for Reference {}

/// The precompile at `0x100` under Osaka: the output and gas, or `None` for a
/// failed call.
fn precompile(input: &[u8], crypto: &dyn Crypto) -> Option<(Vec<u8>, u64)> {
    let start = 1u64 << 40;
    let mut gas = start;
    let mut address = [0u8; 20];
    address[18] = 1;
    match execute_precompile(
        Address::from(address),
        &Bytes::copy_from_slice(input),
        &mut gas,
        Fork::Osaka,
        None,
        crypto,
        None,
    ) {
        Ok(out) => Some((out.to_vec(), start - gas)),
        Err(VMError::ExceptionalHalt(_)) => None,
        Err(e) => panic!("internal error {e:?}"),
    }
}

/// The input through the precompile with the guest's provider and with the
/// reference: equal output and gas.
fn same_bytes_and_gas(input: &[u8]) -> Option<(Vec<u8>, u64)> {
    let got = precompile(input, &Guest);
    assert_eq!(got, precompile(input, &Reference), "input {}", hex(input));
    got
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

fn pk_of(point: &AffinePoint) -> [u8; 64] {
    let e = point.to_encoded_point(false);
    e.as_bytes()[1..].try_into().unwrap()
}

fn key(seed: u64) -> SigningKey {
    let mut s = seed;
    loop {
        let bytes: Vec<u8> = (0..32)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (s >> 33) as u8
            })
            .collect();
        if let Ok(k) = SigningKey::from_slice(&bytes) {
            return k;
        }
    }
}

fn sign(k: &SigningKey, msg: &[u8; 32]) -> [u8; 64] {
    let sig: Signature = k.sign_prehash(msg).unwrap();
    let mut out = [0u8; 64];
    out.copy_from_slice(&sig.to_bytes());
    out
}

fn scalar_be(v: &BigUint) -> Scalar {
    Scalar::from_repr(be(v).into()).unwrap()
}

fn n() -> BigUint {
    big(&N)
}

/// ★ The ELF's constants are the curve's: `p`, `n`, `b` (FIPS 186-4), and `G`,
/// `2G`, `3G` as the `p256` crate computes them from its generator.
#[test]
fn the_constants_are_the_curves() {
    let hexnum = |s: &str| BigUint::parse_bytes(s.as_bytes(), 16).unwrap();
    assert_eq!(
        big(&P),
        hexnum("ffffffff00000001000000000000000000000000ffffffffffffffffffffffff")
    );
    assert_eq!(
        big(&N),
        hexnum("ffffffff00000000ffffffffffffffffbce6faada7179e84f3b9cac2fc632551")
    );
    assert_eq!(
        big(&B),
        hexnum("5ac635d8aa3a93e7b3ebbd55769886bc651d06b0cc53b0f63bce3c3e27d2604b")
    );
    for (k, g) in G_MULTIPLES.iter().enumerate() {
        let want = (ProjectivePoint::GENERATOR * Scalar::from(k as u64 + 1)).to_affine();
        let mut pk = [0u8; 64];
        pk[..32].copy_from_slice(&be(&big(&g[0])));
        pk[32..].copy_from_slice(&be(&big(&g[1])));
        assert_eq!(pk, pk_of(&want), "{}G", k + 1);
    }
}

/// ★ Random keys and hashes: every valid signature verifies, its high-s twin
/// (`n − s`) too, and every one-bit change of hash, `r`, `s` or key gives the
/// `p256` crate's answer; the calls stay under the bound the cost estimate
/// uses.
#[test]
fn verify_is_the_p256_crates() {
    let mut max_calls = 0;
    for seed in 0..24u64 {
        let k = key(seed);
        let pk = pk_of(k.verifying_key().as_affine());
        let msg: [u8; 32] = Sha256::digest(seed.to_le_bytes()).into();
        let sig = sign(&k, &msg);
        let (ok, calls) = guest_and_reference(&msg, &sig, &pk);
        assert!(ok);
        max_calls = max_calls.max(calls);
        let s = BigUint::from_bytes_be(&sig[32..]);
        let mut high = sig;
        high[32..].copy_from_slice(&be(&(n() - s)));
        assert!(guest_and_reference(&msg, &high, &pk).0, "high s");
        let bit = (seed as usize * 37) % 256;
        let mut m2 = msg;
        m2[bit / 8] ^= 1 << (bit % 8);
        guest_and_reference(&m2, &sig, &pk);
        let mut s2 = sig;
        s2[bit / 4] ^= 1 << (bit % 8);
        guest_and_reference(&msg, &s2, &pk);
        let mut p2 = pk;
        p2[bit / 4] ^= 1 << (bit % 8);
        guest_and_reference(&msg, &sig, &p2);
        same_bytes_and_gas(&input(&msg, &sig, &pk));
        same_bytes_and_gas(&input(&m2, &sig, &pk));
    }
    assert!(max_calls < 8_500, "{max_calls} calls");
}

/// A valid signature whose `x(R)` is at or above `n` (so `r = x(R) − n`): the
/// key is solved for from a chosen point `R` with such an `x`.
fn signature_with_x_above_n() -> ([u8; 32], [u8; 64], [u8; 64]) {
    let p = big(&P);
    let b = big(&B);
    let mut x = n();
    let (x, y) = loop {
        let rhs = (&x * &x * &x + &p * 3u8 - &x * 3u8 + &b) % &p;
        let y = rhs.modpow(&((&p + 1u8) / 4u8), &p);
        if &y * &y % &p == rhs {
            break (x, y);
        }
        x += 1u8;
    };
    assert!(x < p && x >= n());
    let mut enc = [0u8; 65];
    enc[0] = 4;
    enc[1..33].copy_from_slice(&be(&x));
    enc[33..].copy_from_slice(&be(&y));
    let r_point = AffinePoint::from_encoded_point(&EncodedPoint::from_bytes(enc).unwrap()).unwrap();
    let r = &x - n();
    let s = BigUint::from(0x5eed_u32);
    let z = BigUint::from(0xC0FFEE_u32);
    // R = (z/s)G + (r/s)Q  ⇒  Q = (sR − zG)/r.
    let (rs, ss, zs) = (scalar_be(&r), scalar_be(&s), scalar_be(&z));
    let q = ((ProjectivePoint::from(r_point) * ss - ProjectivePoint::GENERATOR * zs)
        * rs.invert().unwrap())
    .to_affine();
    let mut sig = [0u8; 64];
    sig[..32].copy_from_slice(&be(&r));
    sig[32..].copy_from_slice(&be(&s));
    (be(&z), sig, pk_of(&q))
}

/// ★ A constructed valid signature with `x(R) ≥ n` verifies (`x = r + n`), and
/// fails with `r` replaced by `x(R)` itself (out of range).
#[test]
fn verify_x_at_or_above_n() {
    let (msg, sig, pk) = signature_with_x_above_n();
    assert!(guest_and_reference(&msg, &sig, &pk).0);
    let mut high = sig;
    let x = BigUint::from_bytes_be(&sig[..32]) + n();
    high[..32].copy_from_slice(&be(&x));
    assert!(!guest_and_reference(&msg, &high, &pk).0);
    same_bytes_and_gas(&input(&msg, &sig, &pk));
}

/// ★ The VM never stops on an EVM input: the joint ladder's exceptional cases
/// (keys ±G, ±2G, ±3G, keys with 2Q = ±G or 3Q = ±G, so table entries are
/// infinity or doublings; u = 0; a final result at infinity; hashes equal to
/// r) and malformed inputs (off-curve keys, coordinates at and above p, the
/// (0, 0) encoding, r or s at 0, n, n ± 1, 2^256 − 1) make no call the
/// executor refuses, and give the `p256` crate's answer, bytes and gas.
#[test]
fn p256_guest_reaches_no_refusal() {
    let nn = n();
    let half = (&nn + 1u8) / 2u8; // 2·half = 1
    let third = BigUint::from(3u8).modpow(&(&nn - 2u8), &nn); // 3·third = 1
    let mut scalars: Vec<BigUint> = vec![
        1u8.into(),
        2u8.into(),
        3u8.into(),
        &nn - 1u8,
        &nn - 2u8,
        &nn - 3u8,
        half.clone(),
        &nn - &half,
        third.clone(),
        &nn - &third,
    ];
    scalars.push(BigUint::from(0xdead_beef_u64));
    let mut checked = 0;
    for d in &scalars {
        let k = SigningKey::from_bytes(&be(d).into()).unwrap();
        let pk = pk_of(k.verifying_key().as_affine());
        for (i, msg) in [[0u8; 32], be(&nn), be(&(&nn + 1u8)), [0xff; 32], [7u8; 32]]
            .into_iter()
            .enumerate()
        {
            // Signatures over these hashes (the signer reduces them mod n).
            let sig = sign(&k, &msg);
            assert!(guest_and_reference(&msg, &sig, &pk).0, "key {d:x} msg {i}");
            // r as the hash: u = v, the digit pairs run down the table's diagonal.
            let mut rmsg = [0u8; 32];
            rmsg.copy_from_slice(&sig[..32]);
            guest_and_reference(&rmsg, &sig, &pk);
            // Small s and r: few nonzero digits, collisions with the table early.
            for (r, s) in [(1u64, 1u64), (1, 2), (2, 1), (3, 3)] {
                let mut sig = [0u8; 64];
                sig[24..32].copy_from_slice(&r.to_be_bytes());
                sig[56..].copy_from_slice(&s.to_be_bytes());
                guest_and_reference(&msg, &sig, &pk);
                checked += 1;
            }
            same_bytes_and_gas(&input(&msg, &sig, &pk));
        }
    }
    // A final result at infinity: Q = −(z/r)G makes (z/s)G + (r/s)Q = ∞.
    for (z, r, s) in [(5u64, 7u64, 11u64), (1, 1, 1), (0x1234, 0x99, 0x77)] {
        let (zb, rb) = (BigUint::from(z), BigUint::from(r));
        let e = (&nn - (&zb * rb.modpow(&(&nn - 2u8), &nn)) % &nn) % &nn;
        let q = (ProjectivePoint::GENERATOR * scalar_be(&e)).to_affine();
        let mut sig = [0u8; 64];
        sig[24..32].copy_from_slice(&r.to_be_bytes());
        sig[56..].copy_from_slice(&s.to_be_bytes());
        let msg = be(&zb);
        assert!(!guest_and_reference(&msg, &sig, &pk_of(&q)).0);
        same_bytes_and_gas(&input(&msg, &sig, &pk_of(&q)));
    }
    // Malformed: coordinates and scalars at the edges.
    let k = key(99);
    let msg = [3u8; 32];
    let sig = sign(&k, &msg);
    let pk = pk_of(k.verifying_key().as_affine());
    let p = big(&P);
    let edges = [
        BigUint::from(0u8),
        BigUint::from(1u8),
        &p - 1u8,
        p.clone(),
        &p + 1u8,
        nn.clone(),
        &nn - 1u8,
        &nn + 1u8,
        (BigUint::from(1u8) << 256) - 1u8,
    ];
    for e in &edges {
        for slot in 0..4 {
            let (mut s2, mut p2) = (sig, pk);
            match slot {
                0 => s2[..32].copy_from_slice(&be(e)),
                1 => s2[32..].copy_from_slice(&be(e)),
                2 => p2[..32].copy_from_slice(&be(e)),
                _ => p2[32..].copy_from_slice(&be(e)),
            }
            guest_and_reference(&msg, &s2, &p2);
            same_bytes_and_gas(&input(&msg, &s2, &p2));
            checked += 1;
        }
    }
    // The (0, 0) encoding, and the point with x = 0 if the curve has one.
    guest_and_reference(&msg, &sig, &[0u8; 64]);
    // Off-curve keys.
    for seed in 0..8u64 {
        let mut p2 = pk;
        p2[63] ^= (seed + 1) as u8;
        guest_and_reference(&msg, &sig, &p2);
    }
    // Wrong lengths fail before the provider, the same way.
    for len in [0usize, 159, 161, 192] {
        let mut inp = input(&msg, &sig, &pk);
        inp.resize(len, 0);
        same_bytes_and_gas(&inp);
    }
    assert!(checked > 200, "{checked}");
}

fn gunzip(gz: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    flate2::read::GzDecoder::new(gz)
        .read_to_end(&mut out)
        .unwrap();
    out
}

/// A vector file of the precompile's own format (`Input`, `Expected`, `Name`)
/// and the sha256 of the upstream file it was gzipped from.
fn precompile_vectors(gz: &[u8], upstream_sha256: &str) -> Vec<(String, Vec<u8>, Vec<u8>)> {
    let raw = gunzip(gz);
    assert_eq!(hex(&Sha256::digest(&raw)), upstream_sha256);
    let cases: Vec<serde_json::Value> = serde_json::from_slice(&raw).unwrap();
    cases
        .iter()
        .map(|c| {
            (
                c["Name"].as_str().unwrap().to_string(),
                unhex(c["Input"].as_str().unwrap()),
                unhex(c["Expected"].as_str().unwrap()),
            )
        })
        .collect()
}

/// Runs one precompile-format vector: the guest's provider gives the expected
/// output (empty for an invalid signature) and the reference's bytes and gas.
fn run_precompile_vector(name: &str, inp: &[u8], expected: &[u8]) {
    let (out, gas) = same_bytes_and_gas(inp).unwrap_or_else(|| panic!("{name}: the call failed"));
    assert_eq!(out, expected, "{name}");
    assert_eq!(gas, 6900, "{name}");
    if inp.len() == 160 {
        let (msg, sig, pk) = (
            inp[..32].try_into().unwrap(),
            inp[32..96].try_into().unwrap(),
            inp[96..].try_into().unwrap(),
        );
        assert_eq!(
            guest_and_reference(msg, sig, pk).0,
            !expected.is_empty(),
            "{name}"
        );
    }
}

/// ★ go-ethereum's `p256Verify.json` (b3131f00, core/vm/testdata/precompiles/):
/// all 782 cases, output and gas.
#[test]
fn geth_p256_verify_vectors() {
    let cases = precompile_vectors(
        include_bytes!("../../testdata/p256/p256Verify.json.gz"),
        "72be71957c3e4292d874b3e2a6a2fc2142524433b01cb9a9552b9bb2528c214d",
    );
    assert_eq!(cases.len(), 782);
    for (name, inp, expected) in &cases {
        run_precompile_vector(name, inp, expected);
    }
}

/// ★ EIP-7951's own vectors (github.com/ethereum/EIPs d386b29b,
/// assets/eip-7951/test-vectors.json): all 781 cases' outputs (the file's gas,
/// 3450, is the earlier RIP-7212 price; Osaka charges 6900).
#[test]
fn eip_7951_vectors() {
    let cases = precompile_vectors(
        include_bytes!("../../testdata/p256/eip-7951-test-vectors.json.gz"),
        "6ed75dffbc0dd70defc7aceb7299df75dfb2a18184fbac229482c0a4b6601d6d",
    );
    assert_eq!(cases.len(), 781);
    for (name, inp, expected) in &cases {
        run_precompile_vector(name, inp, expected);
    }
}

/// ★ Wycheproof's ECDSA P-256 / SHA-256 IEEE P1363 vectors (github.com/C2SP/
/// wycheproof 878e5366, testvectors_v1/): every 64-byte signature, hashed with
/// SHA-256 as the file says, verifies exactly when the file says `valid`
/// (EIP-7951 accepts high s, as does the file); the other signature lengths
/// cannot be a P256VERIFY input and are counted.
#[test]
fn wycheproof_p1363_vectors() {
    let raw = gunzip(include_bytes!(
        "../../testdata/p256/ecdsa_secp256r1_sha256_p1363_test.json.gz"
    ));
    assert_eq!(
        hex(&Sha256::digest(&raw)),
        "c60de693930e386c3a5472d08081623ef8504decc54b38ac01ec6b2a2575c986"
    );
    let file: serde_json::Value = serde_json::from_slice(&raw).unwrap();
    let (mut run, mut skipped) = (0, 0);
    for group in file["testGroups"].as_array().unwrap() {
        let key = unhex(group["publicKey"]["uncompressed"].as_str().unwrap());
        assert_eq!((key.len(), key[0]), (65, 4));
        let pk: [u8; 64] = key[1..].try_into().unwrap();
        for t in group["tests"].as_array().unwrap() {
            let sig = unhex(t["sig"].as_str().unwrap());
            let Ok(sig) = <[u8; 64]>::try_from(sig.as_slice()) else {
                skipped += 1;
                continue;
            };
            let msg: [u8; 32] = Sha256::digest(unhex(t["msg"].as_str().unwrap())).into();
            let valid = t["result"].as_str().unwrap() == "valid";
            assert_eq!(
                guest_and_reference(&msg, &sig, &pk).0,
                valid,
                "tcId {}",
                t["tcId"]
            );
            run += 1;
        }
    }
    assert_eq!(run + skipped, 262);
    assert!(run > 200, "{run} run, {skipped} skipped");
}

/// The P-256 point type's x as limbs, for the ladder's cross-check below.
fn x_of(p: &AffinePoint) -> U256 {
    limbs(&BigUint::from_bytes_be(&p.x()))
}

/// ★ A refused call (its addresses) at any point gives `None`, so the
/// provider answers in software instead; never a wrong `bool`.
#[test]
fn a_refused_call_falls_back() {
    struct Refusing {
        inner: Exact,
        at: usize,
    }
    impl Call for Refusing {
        fn op(&mut self, x: &mut U256, y: &U256, m: &U256, op: u64) -> bool {
            if self.inner.calls + 1 == self.at {
                self.inner.calls += 1;
                return false;
            }
            self.inner.op(x, y, m, op)
        }
        fn square(&mut self, x: &mut U256, m: &U256) -> bool {
            let y = *x;
            self.op(x, &y, m, OP_MUL)
        }
        fn muladd(&mut self, _: &mut U256, _: &mut U256, _: &U256, _: &U256) -> bool {
            unreachable!()
        }
        fn div(&mut self, _: &mut U256, _: &mut U256, _: &U256) -> bool {
            unreachable!()
        }
    }
    let k = key(7);
    let msg = [9u8; 32];
    let sig = sign(&k, &msg);
    let pk = pk_of(k.verifying_key().as_affine());
    let (_, calls) = guest_and_reference(&msg, &sig, &pk);
    for at in [1, 2, 5, 6, 100, calls / 2, calls - 1, calls] {
        let mut c = Refusing {
            inner: Exact::default(),
            at,
        };
        assert_eq!(verify(&msg, &sig, &pk, &mut c), None, "refused at {at}");
    }
    // The cross-check helper agrees with the crate on G's x.
    assert_eq!(x_of(&AffinePoint::GENERATOR), G_MULTIPLES[0][0]);
}
