//! Shared deterministic random corpus. Arkworks generates subgroup points and
//! NativeCrypto supplies the expected answer for both the host and RV64 suites.
use ark_bn254::{Fq, Fr, G1Affine, G2Affine};
use ark_ec::{AffineRepr, CurveGroup};
use ark_ff::{BigInteger, PrimeField};
use ethrex_crypto::{Crypto, NativeCrypto};

pub fn gas(address: u8, len: usize) -> u64 {
    match address {
        6 => 150,
        7 => 6000,
        8 => 45000 + 34000 * (len / 192) as u64,
        _ => unreachable!(),
    }
}

fn g1(p: G1Affine) -> Vec<u8> {
    [p.x, p.y]
        .iter()
        .flat_map(|c| c.into_bigint().to_bytes_be())
        .collect()
}
fn g2(p: G2Affine) -> Vec<u8> {
    [p.x.c1, p.x.c0, p.y.c1, p.y.c0]
        .iter()
        .flat_map(|c| c.into_bigint().to_bytes_be())
        .collect()
}

// One `if` nested in another: the file is also built by an edition-2021
// crate (the provider's tests), which has no `if let` chains.
#[allow(clippy::collapsible_if)]
pub fn random_cases() -> Vec<(u8, Vec<u8>, Option<Vec<u8>>)> {
    let mut state = 0x0b8b_f00d_0196_0197u64;
    let mut word = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut scalar = || -> Vec<u8> { (0..4).flat_map(|_| word().to_be_bytes()).collect() };
    let mut cases = Vec::new();
    for _ in 0..16 {
        let a = Fr::from_be_bytes_mod_order(&scalar());
        let b = Fr::from_be_bytes_mod_order(&scalar());
        let p = g1((G1Affine::generator() * a).into_affine());
        let q = g1((G1Affine::generator() * b).into_affine());
        let s = scalar();
        cases.push((
            6,
            [&p[..], &q].concat(),
            Some(NativeCrypto.bn254_g1_add(&p, &q).unwrap().to_vec()),
        ));
        cases.push((
            7,
            [&p[..], &s].concat(),
            Some(NativeCrypto.bn254_g1_mul(&p, &s).unwrap().to_vec()),
        ));
        let twist = g2((G2Affine::generator() * b).into_affine());
        let neg_product = g1((G1Affine::generator() * (-a * b)).into_affine());
        let generator = g2(G2Affine::generator());
        // e(aG,bH) alone is false. e(aG,bH)e(-abG,H) is true, with distinct G2 inputs.
        for pairs in [
            vec![(&p[..], &twist[..])],
            vec![(&p, &twist), (&neg_product, &generator)],
        ] {
            let result = NativeCrypto.bn254_pairing_check(&pairs).unwrap();
            let mut out = vec![0; 32];
            out[31] = u8::from(result);
            let input = pairs
                .iter()
                .flat_map(|(a, b)| a.iter().chain(*b).copied())
                .collect();
            cases.push((8, input, Some(out)));
        }
        // Random on-curve twist points outside G2, paired with infinity to
        // exercise validation before dropping identity terms.
        loop {
            let x = ark_bn254::Fq2::new(
                Fq::from_be_bytes_mod_order(&scalar()),
                Fq::from_be_bytes_mod_order(&scalar()),
            );
            if let Some(point) = G2Affine::get_point_from_x_unchecked(x, false) {
                if !point.is_in_correct_subgroup_assuming_on_curve() {
                    let q = g2(point);
                    assert!(NativeCrypto.bn254_pairing_check(&[(&[0; 64], &q)]).is_err());
                    cases.push((8, [&[0u8; 64][..], &q].concat(), None));
                    break;
                }
            }
        }
    }
    // A nonzero 254-bit input can reduce to zero in the GLV decomposition.
    let generator = g1(G1Affine::generator());
    let q = g2(G2Affine::generator());
    let minus_g = g1(-G1Affine::generator());
    let twice_q = g2((G2Affine::generator() * Fr::from(2u64)).into_affine());
    // Combine the adjacent Q terms before the distinct 2Q term.
    let mut one = vec![0; 32];
    one[31] = 1;
    cases.push((
        8,
        [&generator[..], &q, &generator, &q, &minus_g, &twice_q].concat(),
        Some(one),
    ));
    let mut off_curve = generator.clone();
    off_curve[63] = 3;
    cases.push((8, [&generator[..], &q, &off_curve, &q].concat(), None));
    cases.push((
        7,
        [generator, Fr::MODULUS.to_bytes_be()].concat(),
        Some(vec![0; 64]),
    ));
    cases
}
