//! secp256k1 public-key recovery returning the key: `recover_key` of
//! `crypto/ethrex-crypto/src/ecrecover.rs` (crate-private there; its
//! `Crypto::secp256k1_ecrecover` returns the address), restated for the
//! riscv64 guest with the same checks, the same ECREC call (ECALL −12) and the
//! same k256 fallback. Keep the two in step.

use ethrex_crypto::CryptoError;
use k256::elliptic_curve::PrimeField;
use k256::elliptic_curve::group::prime::PrimeCurveAffine;
use k256::elliptic_curve::ops::{Invert, LinearCombination, Reduce};
use k256::elliptic_curve::point::DecompressPoint;
use k256::elliptic_curve::sec1::ToEncodedPoint;
use k256::{AffinePoint, FieldBytes, ProjectivePoint, Scalar, U256};

/// Recover the uncompressed public key bytes (X‖Y, 64 bytes) from a 64-byte
/// signature, recovery id, and 32-byte message hash. Used by the ECRECOVER
/// precompile (0x01) and by every transaction's sender recovery.
///
/// Returns the raw 64-byte key; the caller is responsible for hashing it.
/// Keeping keccak out of this function lets `secp256k1_ecrecover` route the
/// hash through `self.keccak256`, which uses the keccak256 call on riscv64
/// instead of always falling back to software.
///
/// On riscv64, `r` and `s` outside `[1, N)` are `InvalidSignature` before any
/// call, as [`software_ecrecover`] decides them; then one ECREC call recovers
/// the key, or proves that none exists (`RecoveryFailed`, what the software
/// path answers there: `r` no curve point's x, or the key at infinity). When it
/// bails (any call the prover chooses to bail on: a bail is not proven),
/// [`software_ecrecover`] decides. A bail is never returned as an error.
///
/// The software path makes no VM call: no HINT and no ECSM call, which the word
/// memory format does not prove, so a signature the ECREC call bails on never
/// makes a block unprovable under it. The honest ECREC call answers every
/// signature with `r` and `s` in range: a key, or proven "no key".
pub(crate) fn recover_key(
    sig: &[u8; 64],
    recid: u8,
    msg: &[u8; 32],
) -> Result<[u8; 64], CryptoError> {
    // Only the parity of R's y is recovered: an id of 2 or 3 (R.x = r + N)
    // is refused, never read as its low bit.
    if recid > 1 {
        return Err(CryptoError::InvalidRecoveryId);
    }
    #[cfg(target_arch = "riscv64")]
    {
        if !scalar_in_range(&sig[..32]) || !scalar_in_range(&sig[32..]) {
            return Err(CryptoError::InvalidSignature);
        }
        match ecrec_call(sig, recid, msg) {
            EcrecCall::Key(pk) => return Ok(pk),
            EcrecCall::NoKey => return Err(CryptoError::RecoveryFailed),
            EcrecCall::Bailed => {}
        }
    }
    software_ecrecover(sig, recid, msg)
}

/// secp256k1's group order N, big-endian.
pub(crate) const ORDER_BE: [u8; 32] = [
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFE,
    0xBA, 0xAE, 0xDC, 0xE6, 0xAF, 0x48, 0xA0, 0x3B, 0xBF, 0xD2, 0x5E, 0x8C, 0xD0, 0x36, 0x41, 0x41,
];

/// A 32-byte big-endian value in `[1, N)`: what `Scalar::from_repr` accepts and
/// is not zero, the software path's test for `r` and `s`.
pub(crate) fn scalar_in_range(be: &[u8]) -> bool {
    be.iter().any(|&b| b != 0) && be < &ORDER_BE[..]
}

/// What the ECREC call answered.
#[cfg(target_arch = "riscv64")]
enum EcrecCall {
    /// Status 0: the key, proven.
    Key([u8; 64]),
    /// Status 2: no key exists, proven.
    NoKey,
    /// Any other status (1, a bail): nothing proven, recompute in software.
    Bailed,
}

/// Interpret ECREC status. The chip proves status 0 by constraining
/// `Q = u1·G + u2·R` for the signature, hash and requested parity. It proves
/// status 2 when `r` has no curve point or the two terms cancel at infinity.
/// A bail is unconstrained, so the caller must recover in software. A valid
/// signature can receive a bail. Initialize a nonzero status so missing output
/// also takes the software path.
///
/// Pass the signature and hash as big-endian bytes. The key has the byte
/// order used by the address hash. Copy to aligned stack buffers when
/// operands cross a `2^32` boundary, lack 8-byte alignment or alias the other
/// input. Fall back if the copies still fail the address check.
#[cfg(target_arch = "riscv64")]
fn ecrec_call(sig: &[u8; 64], recid: u8, msg: &[u8; 32]) -> EcrecCall {
    use lambda_vm_syscalls::syscalls;
    #[repr(C, align(8))]
    struct Out([u8; 72]);
    /// The signature and the hash, 8-aligned and apart.
    #[repr(C, align(8))]
    struct Operands {
        sig: [u8; 64],
        msg: [u8; 32],
    }
    let mut out = Out([0u8; 72]);
    out.0[64] = 1;
    let parity = u64::from(recid);
    if syscalls::ecrecover_fits(&out.0, sig, msg) {
        syscalls::ecrecover(&mut out.0, sig, msg, parity);
    } else {
        let copy = Operands {
            sig: *sig,
            msg: *msg,
        };
        if !syscalls::ecrecover_fits(&out.0, &copy.sig, &copy.msg) {
            return EcrecCall::Bailed;
        }
        syscalls::ecrecover(&mut out.0, &copy.sig, &copy.msg, parity);
    }
    match out.0[64..] {
        [0, 0, 0, 0, 0, 0, 0, 0] => {
            let mut pk = [0u8; 64];
            pk.copy_from_slice(&out.0[..64]);
            EcrecCall::Key(pk)
        }
        [2, 0, 0, 0, 0, 0, 0, 0] => EcrecCall::NoKey,
        _ => EcrecCall::Bailed,
    }
}

/// The key `pk = r⁻¹·(s·R − z·G)` in software (k256), step for step ethrex's own
/// recovery (its `Crypto` trait default without libsecp256k1): `r` and `s` must be
/// in `[1, N)` (else `InvalidSignature`), `R` is the curve point with x = r and the
/// recovery id's parity (none: `RecoveryFailed`), and a key at infinity is
/// `RecoveryFailed`. This path decides every signature the ECREC call does not
/// recover, and it makes no VM call.
///
/// `recid` is 0 or 1 ([`recover_key`] refuses the rest): a recovery id of 2 or 3
/// would mean `R.x = r + N` (probability ~2^-128; never for the precompile), which
/// this recovery does not compute.
fn software_ecrecover(sig: &[u8; 64], recid: u8, msg: &[u8; 32]) -> Result<[u8; 64], CryptoError> {
    let r_bytes = <&FieldBytes>::from(&sig[..32]);
    let s_bytes = <&FieldBytes>::from(&sig[32..]);

    // Parse r and s as scalars, rejecting values >= the curve order.
    let r: Option<Scalar> = Scalar::from_repr(*r_bytes).into();
    let s: Option<Scalar> = Scalar::from_repr(*s_bytes).into();
    let (Some(r), Some(s)) = (r, s) else {
        return Err(CryptoError::InvalidSignature);
    };
    if r.is_zero().into() || s.is_zero().into() {
        return Err(CryptoError::InvalidSignature);
    }

    // Decompress R from r and the recovery-id parity bit.
    let y_is_odd = recid == 1;
    let r_point: Option<AffinePoint> =
        AffinePoint::decompress(r_bytes, u8::from(y_is_odd).into()).into();
    let Some(r_point) = r_point else {
        return Err(CryptoError::RecoveryFailed);
    };

    let z = <Scalar as Reduce<U256>>::reduce_bytes(&FieldBytes::from(*msg));
    let r_inv: Option<Scalar> = r.invert_vartime().into();
    let Some(r_inv) = r_inv else {
        return Err(CryptoError::RecoveryFailed);
    };
    let u1 = -(r_inv * z);
    let u2 = r_inv * s;
    let pk_affine = ProjectivePoint::lincomb(
        &ProjectivePoint::GENERATOR,
        &u1,
        &ProjectivePoint::from(r_point),
        &u2,
    )
    .to_affine();
    if bool::from(pk_affine.is_identity()) {
        return Err(CryptoError::RecoveryFailed);
    }

    // SEC1 uncompressed: 0x04 || X(32) || Y(32). Return X‖Y for the caller to hash.
    let uncompressed = pk_affine.to_encoded_point(false);
    let mut pk_bytes = [0u8; 64];
    pk_bytes.copy_from_slice(&uncompressed.as_bytes()[1..65]);
    Ok(pk_bytes)
}
