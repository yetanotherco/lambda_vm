//! RFC 9380 simplified SWU, isogeny and effective cofactor. The source of
//! all four isogeny polynomials and the SWU parameters is the pinned curve config.
use super::*;
use ark_bls12_381::{g1, g2};
use ark_ec::hashing::curve_maps::{swu::SWUConfig, wb::WBConfig};
use ark_ec::short_weierstrass::SWCurveConfig;

fn map<C: WBConfig, F: MapField<Ark = C::BaseField>>(u: F) -> Result<Affine<F>, CryptoError> {
    let a = F::from_ark(C::IsogenousCurve::COEFF_A);
    let b = F::from_ark(C::IsogenousCurve::COEFF_B);
    let z = F::from_ark(C::IsogenousCurve::ZETA);
    let zu2 = z.mul(&u.square());
    let t = zu2.square().add(&zu2);
    let den = a.mul(&if t == F::ZERO { z } else { t.neg() });
    let mut x = b.mul(&t.add(&F::ONE)).mul(&den.inverse());
    let gx = x.square().add(&a).mul(&x).add(&b);
    let mut y = if let Some(root) = gx.sqrt() {
        root
    } else {
        x = x.mul(&zu2);
        let root = z
            .mul(&gx)
            .sqrt()
            .ok_or(CryptoError::InvalidInput("SWU square root"))?;
        root.mul(&zu2).mul(&u)
    };
    if y.sign() != u.sign() {
        y = y.neg();
    }
    let eval = |coeffs: &[F::Ark]| {
        let (leading, rest) = coeffs.split_last().expect("nonempty isogeny polynomial");
        rest.iter().rev().fold(F::from_ark(*leading), |v, &coef| {
            v.mul(&x).add(&F::from_ark(coef))
        })
    };
    let iso = &C::ISOGENY_MAP;
    let dx = eval(iso.x_map_denominator);
    let dy = eval(iso.y_map_denominator);
    // RFC 9380 §6.6.3, exceptional rational-map input. Both denominators
    // have the same roots for these isogenies.
    if dx == F::ZERO || dy == F::ZERO {
        return Ok(Affine {
            x: F::ZERO,
            y: F::ZERO,
        });
    }
    let inv = dx.mul(&dy).inverse();
    point(
        eval(iso.x_map_numerator).mul(&dy).mul(&inv),
        eval(iso.y_map_numerator).mul(&y).mul(&dx).mul(&inv),
        &F::from_ark(C::COEFF_B),
        "isogeny image is off curve",
    )
}

pub(crate) fn map_fp_to_g1(bytes: &[u8; 48]) -> Result<[u8; 96], CryptoError> {
    let p = map::<g1::Config, _>(Fp::read(bytes)?)?;
    Ok(encode1(affine(&Jacobian::mul(
        &p,
        &(X_ABS + 1).to_be_bytes(),
    ))))
}
pub(crate) fn map_fp2_to_g2((r, i): ([u8; 48], [u8; 48])) -> Result<[u8; 192], CryptoError> {
    let p = map::<g2::Config, _>(Fp2::new(Fp::read(&r)?, Fp::read(&i)?))?;
    // RFC 9380 G.3: (x²−x−1)P + (x−1)ψ(P) + 2ψ²(P), x negative.
    let mut xp = Jacobian::mul(&p, &X_ABS.to_be_bytes());
    xp.y = xp.y.neg();
    let ps = psi(&p);
    let tmp = affine(&xp.add_mixed(&ps));
    let mut xt = Jacobian::mul(&tmp, &X_ABS.to_be_bytes());
    xt.y = xt.y.neg();
    xp.y = xp.y.neg();
    let ps2 = psi(&ps);
    let mut result = Jacobian::from_affine(&ps2).double().add(&xt).add(&xp);
    for q in [ps, p] {
        result = result.add_mixed(&Affine {
            x: q.x,
            y: q.y.neg(),
        });
    }
    Ok(encode2(affine(&result)))
}
