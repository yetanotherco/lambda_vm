//! Deterministic pairing inputs shared by the native provider and RV64 tests.
//! A valid point is represented by its signed generator multiple, so the test
//! can cancel a whole product independently of either pairing implementation.
use ark_ec::short_weierstrass::{Affine, SWCurveConfig};
use ark_ec::{AffineRepr, CurveGroup};
use ark_ff::{BigInteger, Field, PrimeField};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Curve {
    Bn254,
    Bls,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Point {
    Multiple(i64),
    OffCurve,
    Modulus,
    OutsideSubgroup,
}
use Point::*;

impl Curve {
    pub fn address(self) -> u8 {
        match self {
            Self::Bn254 => 0x08,
            Self::Bls => 0x0f,
        }
    }

    pub fn gas(self, bytes: usize) -> u64 {
        match self {
            Self::Bn254 => 45_000 + 34_000 * (bytes / 192) as u64,
            Self::Bls => 37_700 + 32_600 * (bytes / 384) as u64,
        }
    }

    fn encode(self, point: Point, twist: bool) -> Vec<u8> {
        self.encode_with_basis(point, twist, &[1])
    }

    fn encode_with_basis(self, point: Point, twist: bool, basis: &[u8]) -> Vec<u8> {
        match (self, twist) {
            (Self::Bn254, false) => encode::<ark_bn254::g1::Config>(point, 32, 1, true, basis),
            (Self::Bn254, true) => encode::<ark_bn254::g2::Config>(point, 32, 2, true, basis),
            (Self::Bls, false) => encode::<ark_bls12_381::g1::Config>(point, 64, 1, false, basis),
            (Self::Bls, true) => encode::<ark_bls12_381::g2::Config>(point, 64, 2, false, basis),
        }
    }
}

fn encode<C: SWCurveConfig>(
    point: Point,
    width: usize,
    degree: usize,
    imag_first: bool,
    basis: &[u8],
) -> Vec<u8> {
    let mut out = vec![0; 2 * degree * width];
    let p = match point {
        Multiple(0) => return out,
        Multiple(n) => {
            let multiplier =
                C::ScalarField::from_be_bytes_mod_order(basis) * C::ScalarField::from(n);
            (Affine::<C>::generator() * multiplier).into_affine()
        }
        OffCurve => {
            // (0,1) is off both base curves and twists.
            out[(degree + usize::from(imag_first && degree == 2) + 1) * width - 1] = 1;
            return out;
        }
        Modulus => {
            let modulus = <C::BaseField as Field>::BasePrimeField::MODULUS.to_bytes_be();
            out[width - modulus.len()..width].copy_from_slice(&modulus);
            return out;
        }
        OutsideSubgroup => (0u64..1024)
            .filter_map(|x| Affine::<C>::get_point_from_x_unchecked(C::BaseField::from(x), false))
            .find(|p| !p.is_in_correct_subgroup_assuming_on_curve())
            .unwrap(),
    };
    for (coord, slots) in [p.x, p.y].iter().zip(out.chunks_exact_mut(degree * width)) {
        for (i, elem) in coord.to_base_prime_field_elements().enumerate() {
            let end = (if imag_first { degree - i } else { i + 1 }) * width;
            let bytes = elem.into_bigint().to_bytes_be();
            slots[end - bytes.len()..end].copy_from_slice(&bytes);
        }
    }
    out
}

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 as usize % n
    }

    fn scalar(&mut self) -> i64 {
        2 + self.below(65_534) as i64
    }
}

type Terms = Vec<(Point, Point)>;

fn valid_terms(rng: &mut Rng, family: usize, balance: bool) -> Terms {
    let (a, b) = (rng.scalar(), rng.scalar());
    // These shapes guarantee every transition even in the shorter guest sample.
    let mut pairs: Vec<(i64, i64)> = match family {
        0 => vec![(0, b), (a, b), (a, b), (-2 * a, b)],
        1 => vec![(a, b), (0, b), (1, b)],
        2 => vec![(a, b), (-a, b), (1, b)],
        3 => vec![(a, b), (a, -b)], // Equal x, opposite y: the product is one.
        4 => vec![(a, b), (1, 1), (a, b)],
        5 => vec![(a, b), (1, b)],
        _ => {
            let mut pairs = Vec::new();
            let mut qs: Vec<i64> = Vec::new();
            for _ in 0..1 + rng.below(if balance { 3 } else { 4 }) {
                let mut q = match rng.below(4) {
                    0 => 0,
                    1 => 1,
                    _ => rng.scalar(),
                };
                if !qs.is_empty() && rng.below(4) == 0 {
                    q = if qs.len() > 1 && rng.below(2) == 0 {
                        qs[rng.below(qs.len() - 1)]
                    } else {
                        -qs[qs.len() - 1]
                    };
                }
                if qs.last() == Some(&q) {
                    q = rng.scalar();
                }
                qs.push(q);
                let (mut last, mut sum) = (0, 0);
                for _ in 0..1 + rng.below(4) {
                    let p = match rng.below(7) {
                        0 => 0,
                        1 => last,
                        2 => -last,
                        3 => -sum,
                        _ => rng.scalar(),
                    };
                    pairs.push((p, q));
                    last = p;
                    sum += p;
                }
            }
            pairs
        }
    };
    if balance {
        // A distinct final run keeps every run at most four terms long.
        let q = if pairs.last().unwrap().1 == 1 { -1 } else { 1 };
        let sum: i64 = pairs.iter().map(|(p, q)| p * q).sum();
        pairs.push((-sum * q, q));
    }
    pairs
        .into_iter()
        .map(|(p, q)| (Multiple(p), Multiple(q)))
        .collect()
}

fn invalid_terms(curve: Curve, index: usize, rng: &mut Rng) -> Terms {
    let finite = Multiple(rng.scalar());
    let p = Multiple(rng.scalar());
    let slot = index % 16;
    if slot < 12 {
        // First, middle and last, each with finite and infinite G2.
        let q = if slot % 6 < 3 { finite } else { Multiple(0) };
        let mut terms = vec![(p, q); 3];
        let kinds = if curve == Curve::Bls {
            &[OffCurve, Modulus, OutsideSubgroup][..]
        } else {
            &[OffCurve, Modulus][..]
        };
        terms[slot % 3].0 = kinds[(index / 6) % kinds.len()];
        return terms;
    }
    let invalid_q = [OffCurve, Modulus, OutsideSubgroup][index % 3];
    if slot == 15 {
        vec![(p, finite), (OffCurve, finite), (p, invalid_q)]
    } else {
        vec![(p, invalid_q), (OffCurve, invalid_q)]
    }
}

// Count transitions through the first bad point. The sum tracks the actual
// operand of the next addition, including an infinity produced by cancellation.
fn census(curve: Curve, terms: &[(Point, Point)], counts: &mut BTreeMap<&'static str, usize>) {
    let mut hit = |branch| *counts.entry(branch).or_default() += 1;
    // BN's LEVM entry checks every coordinate before invoking the provider.
    if curve == Curve::Bn254 && terms.iter().any(|&(p, q)| p == Modulus || q == Modulus) {
        return;
    }
    let mut seen = Vec::new();
    for run in terms.chunk_by(|a, b| a.1 == b.1) {
        let q = run[0].1;
        let mut sum = 0;
        for (i, &(p, _)) in run.iter().enumerate() {
            let Multiple(p) = p else {
                if i > 0 {
                    hit(if q == Multiple(0) {
                        "bad inside infinite G2"
                    } else {
                        "bad inside finite G2"
                    });
                }
                return;
            };
            let Multiple(scalar) = q else {
                hit("bad G2 head");
                return;
            };
            if i == 0 {
                if seen.contains(&q) {
                    hit("nonadjacent");
                }
                seen.push(q);
                if p == 0 && scalar != 0 {
                    hit("infinity head");
                }
            } else if scalar != 0 {
                hit(match (sum, p) {
                    (_, 0) => "infinity inside",
                    (0, _) => "finite after infinity",
                    (s, p) if s == p => "doubling",
                    (s, p) if s == -p => "cancelling",
                    _ => "generic",
                });
                if i == 1 && run.len() == 2 {
                    hit("two terms");
                }
                if i == 2 {
                    hit("three or more");
                }
            }
            sum += p;
        }
    }
}

pub fn cases(curve: Curve, count: usize) -> Vec<Vec<u8>> {
    let mut rng = Rng(0x4a91_be21_6b0c_321f);
    let mut counts = BTreeMap::new();
    let mut inputs = Vec::new();
    for i in 0..count {
        let terms = if i % 32 < 16 {
            let family = if i < 32 { (i % 16) / 2 } else { 6 };
            valid_terms(&mut rng, family, i % 2 == 0)
        } else {
            invalid_terms(curve, (i / 32) * 16 + i % 16, &mut rng)
        };
        let runs = || terms.chunk_by(|a, b| a.1 == b.1);
        assert!((1..=4).contains(&runs().count()) && runs().all(|r| (1..=4).contains(&r.len())));
        census(curve, &terms, &mut counts);
        // Choose independent full-width G1 and G2 bases per input. Half the
        // calls keep the standard G2 generator so both kinds occur. Scaling a
        // common basis preserves all symbolic sums and products above.
        let basis = |group: u8| Sha256::digest([&[group][..], &(i as u64).to_le_bytes()].concat());
        let p_basis = basis(1);
        let q_basis = basis(2);
        let mut encodings = HashMap::new();
        let mut input = Vec::new();
        for (p, q) in terms {
            for (point, twist) in [(p, false), (q, true)] {
                input.extend_from_slice(encodings.entry((point, twist)).or_insert_with(|| {
                    let basis: &[u8] = match (twist, (i / 2) % 2) {
                        (false, _) => &p_basis,
                        (true, 0) => &[1],
                        (true, _) => &q_basis,
                    };
                    curve.encode_with_basis(point, twist, basis)
                }));
            }
        }
        inputs.push(input);
    }
    for branch in [
        "generic",
        "doubling",
        "cancelling",
        "finite after infinity",
        "infinity inside",
        "infinity head",
        "two terms",
        "three or more",
        "bad inside finite G2",
        "bad inside infinite G2",
        "bad G2 head",
        "nonadjacent",
    ] {
        assert!(
            counts.contains_key(branch),
            "{curve:?}: missing {branch}: {counts:?}"
        );
    }
    eprintln!("{curve:?} {count} forced-repeat inputs: {counts:?}");
    inputs
}

/// Reordering these valid terms preserves the result and the gas. The separated
/// Q terms must each pay for a Miller term in the guest.
pub fn adjacency(curve: Curve) -> [Vec<u8>; 2] {
    let p = curve.encode(Multiple(1), false);
    let q = curve.encode(Multiple(1), true);
    let r = curve.encode(Multiple(2), true);
    [[&q, &q, &r], [&q, &r, &q]].map(|qs| {
        qs.iter()
            .flat_map(|q| [p.as_slice(), q.as_slice()].concat())
            .collect()
    })
}

/// A later competing failure must not displace the first one. Both faults use
/// canonical coordinates, so LEVM passes them on to the provider.
pub fn error_order(curve: Curve) -> [(Vec<u8>, Vec<u8>); 2] {
    let p = curve.encode(Multiple(1), false);
    let q = curve.encode(Multiple(1), true);
    let bad_p = curve.encode(OffCurve, false);
    let bad_q = curve.encode(OffCurve, true);
    let valid = [p.as_slice(), &q].concat();
    let bad_g1 = [bad_p.as_slice(), &q].concat();
    let bad_g2 = [p.as_slice(), &bad_q].concat();
    [(bad_g1.clone(), bad_g2.clone()), (bad_g2, bad_g1)].map(|(first, later)| {
        let prefix = [valid.as_slice(), &first].concat();
        let both = [prefix.as_slice(), &later].concat();
        (prefix, both)
    })
}
