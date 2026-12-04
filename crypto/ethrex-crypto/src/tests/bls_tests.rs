//! The BLS12-381 precompiles (`0x0b`-`0x11`, EIP-2537): every EIP-2537 and
//! go-ethereum vector through the precompiles, and a differential test against
//! ethrex's native backend (blst, `NativeCrypto`) on random and edge inputs of every
//! kind the precompiles take: valid points, points off the curve or outside the
//! subgroup, non-canonical field elements, the point at infinity, edge scalars, MSM
//! sizes up to 200 pairs, pairings that hold and that do not, and field elements
//! whose SWU point is in the 11-isogeny's kernel.

use super::vectors::{self, call, call_with_gas, sha256_hex, Outcome, SplitMix};
use crate::bls::{encode_g1, encode_g2, kernel_to_identity};
use crate::LambdaVmEcsmCrypto;
use ark_bls12_381::{g1, Fq, Fq2, Fr, G1Affine, G2Affine};
use ark_ec::hashing::curve_maps::wb::WBMap;
use ark_ec::hashing::map_to_curve_hasher::MapToCurve;
use ark_ec::{AffineRepr, CurveGroup};
use ark_ff::{BigInteger, PrimeField, Zero};
use ethrex_crypto::NativeCrypto;

const G1ADD: u8 = 0x0b;
const G1MSM: u8 = 0x0c;
const G2ADD: u8 = 0x0d;
const G2MSM: u8 = 0x0e;
const PAIRING: u8 = 0x0f;
const MAP_G1: u8 = 0x10;
const MAP_G2: u8 = 0x11;

/// ★ Every EIP-2537 and go-ethereum BLS12-381 vector through the precompile: the
/// output and the gas exactly on success, an exceptional halt on every failure
/// vector; the same under blst (`NativeCrypto`), which checks the harness.
#[test]
fn bls_vectors_through_the_precompile() {
    const _: () = assert!(ethrex_crypto::NATIVE_BLS_BACKEND, "the reference is blst");
    let mut total = 0;
    for file in vectors::FILES.iter().filter(|f| f.address != 0x0a) {
        for vector in file.vectors() {
            let want = vector.outcome();
            let got = match want {
                Outcome::Success { gas, .. } => {
                    assert_eq!(
                        call_with_gas(file.address, &vector.input, &LambdaVmEcsmCrypto, gas - 1),
                        Outcome::Halt,
                        "{}: {} with one less gas",
                        file.path,
                        vector.name
                    );
                    call_with_gas(file.address, &vector.input, &LambdaVmEcsmCrypto, gas)
                }
                _ => call(file.address, &vector.input, &LambdaVmEcsmCrypto),
            };
            assert_eq!(got, want, "{}: {}", file.path, vector.name);
            let native = call(file.address, &vector.input, &NativeCrypto);
            assert_eq!(native, want, "{}: {} (blst)", file.path, vector.name);
            total += 1;
        }
    }
    println!("BLS VECTORS: {total} through the precompiles");
    assert_eq!(total, 1_213);
}

/// ★ go-ethereum's full MultiExp files (the repo keeps subsets; testdata/README.md),
/// when `GETH_MULTIEXP_DIR` holds them: their sha256 checked, then every vector.
#[test]
fn geth_full_multiexp_files() {
    let Ok(dir) = std::env::var("GETH_MULTIEXP_DIR") else {
        println!("GETH MULTIEXP: skipped (GETH_MULTIEXP_DIR unset)");
        return;
    };
    for (name, address, sha) in [
        (
            "blsG1MultiExp.json",
            G1MSM,
            "b2603f681b9695e6ceb3cc7562c3c922b6db709882c26e84050774c0db7ce33a",
        ),
        (
            "blsG2MultiExp.json",
            G2MSM,
            "f9b3fabe719b89883be935d7482805ac1fe734419e5ec77707dc262b0fdad926",
        ),
    ] {
        let json = std::fs::read(format!("{dir}/{name}")).unwrap();
        assert_eq!(sha256_hex(&json), sha, "{name}");
        let cases = vectors::parse_vectors(name, &json);
        for vector in &cases {
            assert_eq!(
                call(address, &vector.input, &LambdaVmEcsmCrypto),
                vector.outcome(),
                "{name}: {}",
                vector.name
            );
        }
        println!("GETH MULTIEXP: {name}: all {} vectors", cases.len());
    }
}

// ── the differential test ────────────────────────────────────────────────────

/// A field element padded to 64 bytes, as the precompiles take it.
fn pad(fe: &[u8]) -> Vec<u8> {
    assert_eq!(fe.len(), 48);
    [&[0u8; 16][..], fe].concat()
}

/// An unpadded point encoding (96 or 192 bytes) padded field by field.
fn pad_point(unpadded: &[u8]) -> Vec<u8> {
    unpadded.chunks(48).flat_map(pad).collect()
}

fn fq_bytes(x: Fq) -> [u8; 48] {
    x.into_bigint().to_bytes_be().try_into().unwrap()
}

/// 48 random bytes below 2^381 (so either side of `p`).
fn random_fe_bytes(rng: &mut SplitMix) -> [u8; 48] {
    let mut bytes = [0u8; 48];
    rng.fill(&mut bytes);
    bytes[0] &= 0x1f;
    bytes
}

fn random_fq(rng: &mut SplitMix) -> Fq {
    let mut bytes = [0u8; 64];
    rng.fill(&mut bytes);
    Fq::from_be_bytes_mod_order(&bytes)
}

fn random_fr(rng: &mut SplitMix) -> Fr {
    let mut bytes = [0u8; 64];
    rng.fill(&mut bytes);
    Fr::from_be_bytes_mod_order(&bytes)
}

/// A G1 input point (padded, 128 bytes) of a kind: 0..=3 in the subgroup (random,
/// the generator, a small multiple, the point at infinity), 4 on the curve outside
/// the subgroup, 5 off the curve, 6 a coordinate at or above `p`, 7 `(0, 2)` (on
/// the curve, order 3).
fn g1_point(rng: &mut SplitMix, kind: u64) -> Vec<u8> {
    let unpadded = match kind {
        0 => encode_g1(&(G1Affine::generator() * random_fr(rng)).into_affine()).to_vec(),
        1 => encode_g1(&G1Affine::generator()).to_vec(),
        2 => {
            encode_g1(&(G1Affine::generator() * Fr::from(rng.below(5) + 2)).into_affine()).to_vec()
        }
        3 => vec![0u8; 96],
        4 => loop {
            let x = random_fq(rng);
            if let Some(p) = G1Affine::get_point_from_x_unchecked(x, rng.below(2) == 1) {
                break encode_g1(&p).to_vec();
            }
        },
        5 => [fq_bytes(random_fq(rng)), fq_bytes(random_fq(rng))].concat(),
        6 => {
            // p itself, or any value whose top byte is above p's (0x1a).
            let x: [u8; 48] = if rng.below(2) == 0 {
                Fq::MODULUS.to_bytes_be().try_into().unwrap()
            } else {
                let mut x = random_fe_bytes(rng);
                x[0] = x[0].max(0x1b);
                x
            };
            [x, fq_bytes(random_fq(rng))].concat()
        }
        _ => {
            let mut y = [0u8; 48];
            y[47] = 2;
            [[0u8; 48], y].concat()
        }
    };
    pad_point(&unpadded)
}

/// A G2 input point (padded, 256 bytes) of a kind, as [`g1_point`].
fn g2_point(rng: &mut SplitMix, kind: u64) -> Vec<u8> {
    let random_fq2 = |rng: &mut SplitMix| Fq2::new(random_fq(rng), random_fq(rng));
    let unpadded = match kind {
        0 => encode_g2(&(G2Affine::generator() * random_fr(rng)).into_affine()).to_vec(),
        1 => encode_g2(&G2Affine::generator()).to_vec(),
        2 => {
            encode_g2(&(G2Affine::generator() * Fr::from(rng.below(5) + 2)).into_affine()).to_vec()
        }
        3 => vec![0u8; 192],
        4 => loop {
            let x = random_fq2(rng);
            if let Some(p) = G2Affine::get_point_from_x_unchecked(x, rng.below(2) == 1) {
                break encode_g2(&p).to_vec();
            }
        },
        5 => (0..4).flat_map(|_| fq_bytes(random_fq(rng))).collect(),
        6 => {
            let mut coords: Vec<[u8; 48]> = encode_g2(&G2Affine::generator())
                .chunks(48)
                .map(|c| c.try_into().unwrap())
                .collect();
            let i = rng.below(4) as usize;
            coords[i] = Fq::MODULUS.to_bytes_be().try_into().unwrap();
            coords.concat()
        }
        _ => {
            // x = 0: y² = 4 + 4u has a root in Fp2 only if 4 + 4u is a square.
            let rhs = Fq2::new(Fq::from(4u64), Fq::from(4u64));
            match ark_ff::Field::sqrt(&rhs) {
                Some(y) => [[0u8; 48], [0u8; 48], fq_bytes(y.c0), fq_bytes(y.c1)].concat(),
                None => vec![0u8; 192],
            }
        }
    };
    pad_point(&unpadded)
}

/// A scalar for an MSM term: random, or an edge (0, 1, r − 1, r, r + 1, 2^256 − 1).
fn scalar(rng: &mut SplitMix) -> [u8; 32] {
    let r: [u8; 32] = Fr::MODULUS.to_bytes_be().try_into().unwrap();
    let mut out = [0u8; 32];
    match rng.below(10) {
        0 => {}
        1 => out[31] = 1,
        2 => {
            out = r;
            out[31] -= 1;
        }
        3 => out = r,
        4 => {
            out = r;
            out[31] += 1;
        }
        5 => out = [0xff; 32],
        _ => rng.fill(&mut out),
    }
    out
}

/// A point kind, mostly valid ones.
fn kind(rng: &mut SplitMix) -> u64 {
    match rng.below(16) {
        0 => 4,
        1 => 5,
        2 => 6,
        3 => 7,
        4 => 3,
        5 => 1,
        6 => 2,
        _ => 0,
    }
}

/// The provider and blst on one precompile call: the same outcome (output and gas,
/// or both a halt), and never an internal error. Returns the outcome.
fn agree(address: u8, input: &[u8], what: &str) -> Outcome {
    let ours = call(address, input, &LambdaVmEcsmCrypto);
    let native = call(address, input, &NativeCrypto);
    assert_eq!(ours, native, "0x{address:02x} {what}: provider vs blst");
    assert!(
        !matches!(ours, Outcome::Internal(_)),
        "0x{address:02x} {what}: {ours:?}"
    );
    ours
}

/// Counts of successes and halts, to show both sides were reached.
#[derive(Default)]
struct Tally {
    success: usize,
    halt: usize,
}

impl Tally {
    fn add(&mut self, outcome: &Outcome) {
        match outcome {
            Outcome::Success { .. } => self.success += 1,
            _ => self.halt += 1,
        }
    }
}

/// ★ G1ADD and G2ADD against blst: random pairs of every point kind, doubling, a
/// point plus its negation, a point plus infinity.
#[test]
fn additions_match_blst() {
    let mut rng = SplitMix(0x0b0d_0add);
    let mut tally = Tally::default();
    for i in 0..600 {
        let (ka, kb) = (kind(&mut rng), kind(&mut rng));
        let a = g1_point(&mut rng, ka);
        let b = if i % 7 == 0 {
            a.clone()
        } else {
            g1_point(&mut rng, kb)
        };
        tally.add(&agree(
            G1ADD,
            &[a.clone(), b].concat(),
            &format!("{ka}+{kb}"),
        ));
        let a2 = g2_point(&mut rng, ka);
        let b2 = if i % 7 == 0 {
            a2.clone()
        } else {
            g2_point(&mut rng, kb)
        };
        tally.add(&agree(G2ADD, &[a2, b2].concat(), &format!("{ka}+{kb}")));
    }
    for _ in 0..50 {
        let p = (G1Affine::generator() * random_fr(&mut rng)).into_affine();
        let input = [pad_point(&encode_g1(&p)), pad_point(&encode_g1(&-p))].concat();
        let out = agree(G1ADD, &input, "P + (-P)");
        assert!(matches!(&out, Outcome::Success { output, .. } if output.iter().all(|&b| b == 0)));
        let q = (G2Affine::generator() * random_fr(&mut rng)).into_affine();
        let input = [pad_point(&encode_g2(&q)), pad_point(&encode_g2(&-q))].concat();
        agree(G2ADD, &input, "Q + (-Q)");
    }
    println!(
        "ADD DIFFERENTIAL: {} succeeded, {} halted",
        tally.success, tally.halt
    );
    assert!(tally.success > 300 && tally.halt > 100);
}

/// ★ G1MSM and G2MSM against blst: sizes 1 to 8 often, then 16, 32, 64, 128, 129 and
/// 200 pairs; random and edge scalars; mostly valid points with every invalid kind
/// mixed in.
#[test]
fn msms_match_blst() {
    let mut rng = SplitMix(0x0c0e_5a5a);
    let mut tally = Tally::default();
    let mut sizes: Vec<usize> = (0..120).map(|i| 1 + i % 8).collect();
    sizes.extend([16, 32, 64, 128, 129, 200]);
    for (i, &k) in sizes.iter().enumerate() {
        // Every fourth MSM all valid, so that large valid MSMs are reached.
        let valid_only = i % 4 == 0;
        let pick = |rng: &mut SplitMix| if valid_only { rng.below(4) } else { kind(rng) };
        let mut g1_input = Vec::new();
        let mut g2_input = Vec::new();
        for _ in 0..k {
            let k1 = pick(&mut rng);
            g1_input.extend(g1_point(&mut rng, k1));
            g1_input.extend(scalar(&mut rng));
            let k2 = pick(&mut rng);
            g2_input.extend(g2_point(&mut rng, k2));
            g2_input.extend(scalar(&mut rng));
        }
        tally.add(&agree(G1MSM, &g1_input, &format!("{k} pairs")));
        tally.add(&agree(G2MSM, &g2_input, &format!("{k} pairs")));
    }
    println!(
        "MSM DIFFERENTIAL: {} succeeded, {} halted",
        tally.success, tally.halt
    );
    assert!(tally.success > 60 && tally.halt > 30);
}

/// ★ PAIRING_CHECK against blst: products that hold (`e(aP, bQ)·e(−abP, Q)`, with
/// infinities mixed in), random products that do not, and invalid points.
#[test]
fn pairings_match_blst() {
    let mut rng = SplitMix(0x0f0f_0f0f);
    let (mut holds, mut fails, mut halts) = (0, 0, 0);
    for i in 0..80 {
        let mut input = Vec::new();
        let pairs = 1 + i % 5;
        if i % 2 == 0 {
            // Σ aᵢ·bᵢ = 0 over the pairs: e(aᵢP, bᵢQ) multiply to one.
            let mut sum = Fr::from(0u64);
            for j in 0..pairs {
                let (a, b) = (random_fr(&mut rng), random_fr(&mut rng));
                let (a, b) = if j + 1 == pairs {
                    (-sum, Fr::from(1u64))
                } else {
                    (a, b)
                };
                sum += a * b;
                input.extend(pad_point(&encode_g1(
                    &(G1Affine::generator() * a).into_affine(),
                )));
                input.extend(pad_point(&encode_g2(
                    &(G2Affine::generator() * b).into_affine(),
                )));
            }
            if i % 6 == 0 {
                input.extend(g1_point(&mut rng, 3));
                input.extend(g2_point(&mut rng, 0));
            }
        } else {
            for _ in 0..pairs {
                let (k1, k2) = (kind(&mut rng), kind(&mut rng));
                input.extend(g1_point(&mut rng, k1));
                input.extend(g2_point(&mut rng, k2));
            }
        }
        match agree(PAIRING, &input, &format!("{pairs} pairs")) {
            Outcome::Success { output, .. } if output[31] == 1 => holds += 1,
            Outcome::Success { .. } => fails += 1,
            _ => halts += 1,
        }
    }
    // (0,2) has order three. It must fail its own G1 subgroup check even
    // after the preceding term has validated the same G2 encoding.
    let p = pad_point(&encode_g1(&G1Affine::generator()));
    let q = pad_point(&encode_g2(&G2Affine::generator()));
    let mut torsion = vec![0; 128];
    torsion[127] = 2;
    let repeated = [&p[..], &q, &torsion, &q].concat();
    assert!(matches!(
        agree(PAIRING, &repeated, "repeated G2"),
        Outcome::Halt
    ));
    println!("PAIRING DIFFERENTIAL: {holds} hold, {fails} fail, {halts} halted");
    assert!(holds >= 40 && fails > 0 && halts > 0);
}

/// Shared host and guest precompile regressions.
fn edge_cases() -> Vec<(u8, vectors::Vector)> {
    let path = "bls_edge_cases.json";
    let cases: serde_json::Value =
        serde_json::from_str(include_str!("../../testdata/bls_edge_cases.json")).unwrap();
    cases
        .as_array()
        .unwrap()
        .iter()
        .map(|case| {
            let address = case["Address"].as_u64().unwrap().try_into().unwrap();
            (address, vectors::parse_vector(path, case))
        })
        .collect()
}

#[test]
fn off_curve_point_is_refused() {
    let mut refusals = 0;
    for (address, vector) in edge_cases()
        .into_iter()
        .filter(|(_, vector)| vector.name.ends_with("_off_curve"))
    {
        assert_eq!(agree(address, &vector.input, &vector.name), Outcome::Halt);
        refusals += 1;
    }
    assert_eq!(refusals, 3);
}

#[test]
fn msm_checks_subgroup_with_zero_scalar_mod_r() {
    let mut refusals = 0;
    for (address, vector) in edge_cases()
        .into_iter()
        .filter(|(_, vector)| vector.name.contains("_non_subgroup_scalar_"))
    {
        assert_eq!(agree(address, &vector.input, &vector.name), Outcome::Halt);
        refusals += 1;
    }
    assert_eq!(refusals, 4);
}

#[test]
fn map_to_g1_swu_exceptional_inputs() {
    let mut cases = 0;
    for (address, vector) in edge_cases()
        .into_iter()
        .filter(|(_, vector)| vector.name.starts_with("map_g1_swu_exceptional_"))
    {
        assert_eq!(
            agree(address, &vector.input, &vector.name),
            vector.outcome(),
            "{}",
            vector.name
        );
        cases += 1;
    }
    assert_eq!(cases, 3);
}

/// Arkworks represents the image of a kernel point as the affine coordinates
/// (0, 0). The precompile returns the point at infinity, as blst does.
#[test]
fn map_to_g1_isogeny_kernel_is_infinity() {
    let mut cases = 0;
    for (_, vector) in edge_cases()
        .into_iter()
        .filter(|(_, vector)| vector.name.starts_with("map_g1_kernel_"))
    {
        let u = Fq::from_be_bytes_mod_order(&vector.input[16..]);
        let raw = WBMap::<g1::Config>::map_to_curve(u).unwrap();
        assert!(!raw.is_on_curve(), "{}", vector.name);
        assert!(
            raw.xy().is_some_and(|(x, y)| x.is_zero() && y.is_zero()),
            "{}",
            vector.name
        );
        assert!(kernel_to_identity(raw).unwrap().is_zero());
        assert_eq!(
            encode_g1(&raw.clear_cofactor()),
            [0u8; 96],
            "{}",
            vector.name
        );
        assert_eq!(
            agree(MAP_G1, &vector.input, &vector.name),
            vector.outcome(),
            "{}",
            vector.name
        );
        cases += 1;
    }
    assert_eq!(cases, 16);
}

/// ★ MAP_FP_TO_G1 and MAP_FP2_TO_G2 against blst: random elements, 0, 1, −1,
/// elements at and above `p`, and Fp2 elements with one coordinate zero.
#[test]
fn maps_match_blst() {
    let mut rng = SplitMix(0x1011_1011);
    let p: [u8; 48] = Fq::MODULUS.to_bytes_be().try_into().unwrap();
    let mut edges: Vec<[u8; 48]> = vec![
        [0u8; 48],
        fq_bytes(Fq::from(1u64)),
        fq_bytes(-Fq::from(1u64)),
        p,
    ];
    let mut above = p;
    above[47] += 1;
    edges.push(above);
    edges.push(random_fe_bytes(&mut rng));
    for e in &edges {
        agree(MAP_G1, &pad(e), "an edge element");
        for f in &edges {
            agree(MAP_G2, &[pad(e), pad(f)].concat(), "an edge pair");
        }
    }
    let mut tally = Tally::default();
    for _ in 0..300 {
        let u = if rng.below(8) == 0 {
            random_fe_bytes(&mut rng)
        } else {
            fq_bytes(random_fq(&mut rng))
        };
        tally.add(&agree(MAP_G1, &pad(&u), "a random element"));
        let (c0, c1) = (fq_bytes(random_fq(&mut rng)), fq_bytes(random_fq(&mut rng)));
        let c0 = if rng.below(10) == 0 { [0u8; 48] } else { c0 };
        tally.add(&agree(
            MAP_G2,
            &[pad(&c0), pad(&c1)].concat(),
            "a random pair",
        ));
    }
    println!(
        "MAP DIFFERENTIAL: {} succeeded, {} halted",
        tally.success, tally.halt
    );
    assert!(tally.success > 500);
}
