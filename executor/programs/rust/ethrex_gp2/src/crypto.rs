//! GP2's `Crypto` trait on LambdaVM: every primitive is the ethrex guest's
//! provider (`lambda-vm-ethrex-crypto`), called through ethrex's older trait, with
//! the byte layouts converted at this boundary. Keccak and SHA-256 are the VM's
//! whole-message calls, ECRECOVER the ECREC call, BN254 and BLS12-381 the field
//! calls, MODEXP and P256VERIFY the arithmetic calls; RIPEMD-160 and BLAKE2F are
//! software (the trait's defaults), as in the ethrex guest.
//!
//! The provider rejects what the execution spec rejects (canonical field
//! elements, on-curve points, the subgroup for the MSMs and the pairings, the
//! ECRECOVER ranges); an error from it is GP2's `None` / `false`.

use ethrex_crypto::Crypto as Provider;
use gp2_crypto::bls_encoding::{pack, unpack};
use gp2_crypto::{Address, B256, Crypto, MODEXP_MAX_LEN};
use lambda_vm_ethrex_crypto::pairing_advice::{Advice, Operation};
use lambda_vm_ethrex_crypto::{
    LambdaVmEcsmCrypto, bls12_381_pairing_check_with_witness, bn254_pairing_check_with_witness,
    verify_kzg_proof_with_witness,
};

pub struct LambdaCrypto<'a> {
    advice: Advice<'a>,
}

impl<'a> LambdaCrypto<'a> {
    pub fn new(records: &'a [u8]) -> Self {
        Self {
            advice: Advice::new(records),
        }
    }
}

const P: LambdaVmEcsmCrypto = LambdaVmEcsmCrypto;

fn concat(parts: &[&[u8]]) -> Vec<u8> {
    let mut joined = Vec::with_capacity(parts.iter().map(|part| part.len()).sum());
    for part in parts {
        joined.extend_from_slice(part);
    }
    joined
}

fn split48<const N: usize>(bytes: &[u8]) -> [[u8; 48]; N] {
    core::array::from_fn(|i| bytes[48 * i..48 * (i + 1)].try_into().unwrap())
}

/// A 128-byte EIP-2537 G1 point as the provider's `(x, y)`, or `None` on nonzero padding.
fn g1(padded: &[u8; 128]) -> Option<([u8; 48], [u8; 48])> {
    let [x, y] = split48::<2>(&pack::<128, 96>(padded)?);
    Some((x, y))
}

/// A 256-byte EIP-2537 G2 point as the provider's `(x.c0, x.c1, y.c0, y.c1)`.
#[allow(clippy::type_complexity)]
fn g2(padded: &[u8; 256]) -> Option<([u8; 48], [u8; 48], [u8; 48], [u8; 48])> {
    let [a, b, c, d] = split48::<4>(&pack::<256, 192>(padded)?);
    Some((a, b, c, d))
}

impl Crypto for LambdaCrypto<'_> {
    fn keccak256(&self, data: &[u8]) -> B256 {
        B256(P.keccak256(data))
    }

    fn keccak256_parts(&self, parts: &[&[u8]]) -> B256 {
        match parts {
            [one] => self.keccak256(one),
            _ => self.keccak256(&concat(parts)),
        }
    }

    /// A witness entry's hash, by the VM's call straight into the entry's key (GP2's index
    /// passes the key's place): no digest returned by value and copied there, and no short-input
    /// cache, which an entry hashed once never hits.
    fn keccak256_entry<'o>(
        &self,
        data: &[u8],
        out: &'o mut core::mem::MaybeUninit<B256>,
    ) -> &'o mut B256 {
        use lambda_vm_syscalls::syscalls;
        let out = out.write(B256([0; 32]));
        if !data.is_empty() && syscalls::keccak256_fits(data, &out.0) {
            syscalls::keccak256(data, &mut out.0);
        } else {
            *out = self.keccak256(data);
        }
        out
    }

    /// A witness code's Keccak hash from the pinned table of known codes, by the code's
    /// SHA-256 digest (`code_table`), with no Keccak call; hashed as any entry when the table
    /// does not have it.
    #[cfg(feature = "code-table")]
    fn keccak256_code_entry<'o>(
        &self,
        code: &[u8],
        out: &'o mut core::mem::MaybeUninit<B256>,
    ) -> &'o mut B256 {
        if code.len() >= crate::code_table::MIN_CODE_LEN {
            let digest = crate::code_table::sha256(code);
            if let Some(hash) = crate::code_table::keccak_of(&digest) {
                return out.write(B256(*hash));
            }
        }
        self.keccak256_entry(code, out)
    }

    /// A code of the pinned dictionary in the program image (`code_dict`), by its Keccak hash.
    #[cfg(feature = "code-dict")]
    fn known_code(hash: &B256) -> Option<&'static [u8]> {
        crate::code_dict::code_of(&hash.0)
    }

    fn sha256(&self, data: &[u8]) -> B256 {
        B256(P.sha256(data))
    }

    fn sha256_parts(&self, parts: &[&[u8]]) -> B256 {
        match parts {
            [one] => self.sha256(one),
            _ => self.sha256(&concat(parts)),
        }
    }

    fn ripemd160(&self, data: &[u8]) -> [u8; 20] {
        P.ripemd160(data)[12..].try_into().unwrap()
    }

    fn secp256k1_recover(&self, msg: &B256, sig: &[u8; 64], recovery_id: u8) -> Option<Address> {
        let hash = P.secp256k1_ecrecover(sig, recovery_id, &msg.0).ok()?;
        Some(Address(hash[12..].try_into().unwrap()))
    }

    fn secp256r1_verify(&self, msg: &B256, sig: &[u8; 64], public_key: &[u8; 64]) -> bool {
        P.secp256r1_verify(&msg.0, sig, public_key)
    }

    fn modexp(&self, base: &[u8], exponent: &[u8], modulus: &[u8], out: &mut [u8]) -> bool {
        if base.len() > MODEXP_MAX_LEN
            || exponent.len() > MODEXP_MAX_LEN
            || modulus.len() > MODEXP_MAX_LEN
            || out.len() != modulus.len()
        {
            return false;
        }
        out.fill(0);
        if modulus.iter().all(|byte| *byte == 0) {
            return true;
        }
        // The provider's result is below the modulus; it is placed right-aligned in the
        // modulus's width, its leading zero bytes (if any beyond that width) dropped.
        let result = P.modexp(base, exponent, modulus).unwrap();
        let significant = &result[result.iter().take_while(|byte| **byte == 0).count()..];
        assert!(
            significant.len() <= out.len(),
            "MODEXP result wider than its modulus"
        );
        let start = out.len() - significant.len();
        out[start..].copy_from_slice(significant);
        true
    }

    fn bn254_g1_add(&self, p1: &[u8; 64], p2: &[u8; 64]) -> Option<[u8; 64]> {
        P.bn254_g1_add(p1, p2).ok()
    }

    fn bn254_g1_mul(&self, point: &[u8; 64], scalar: &[u8; 32]) -> Option<[u8; 64]> {
        P.bn254_g1_mul(point, scalar).ok()
    }

    fn bn254_pairing_check(&self, pairs: &[u8]) -> Option<bool> {
        let witness = self.advice.next(Operation::Bn254);
        if !pairs.len().is_multiple_of(gp2_crypto::BN254_PAIR_LEN) {
            return None;
        }
        let pairs: Vec<(&[u8], &[u8])> = pairs
            .chunks_exact(gp2_crypto::BN254_PAIR_LEN)
            .map(|pair| pair.split_at(64))
            .collect();
        bn254_pairing_check_with_witness(&pairs, witness.as_ref()).ok()
    }

    fn blake2f(&self, rounds: u32, h: &mut [u64; 8], m: &[u64; 16], t: &[u64; 2], last: bool) {
        P.blake2_compress(rounds, h, *m, *t, last);
    }

    fn kzg_point_evaluation(
        &self,
        commitment: &[u8; 48],
        z: &[u8; 32],
        y: &[u8; 32],
        proof: &[u8; 48],
    ) -> bool {
        let witness = self.advice.next(Operation::Kzg);
        verify_kzg_proof_with_witness(commitment, z, y, proof, witness.as_ref()).is_ok()
    }

    fn bls12_g1_add(&self, p1: &[u8; 128], p2: &[u8; 128]) -> Option<[u8; 128]> {
        let sum = P.bls12_381_g1_add(g1(p1)?, g1(p2)?).ok()?;
        Some(unpack::<96, 128>(&sum))
    }

    fn bls12_g1_msm(&self, pairs: &[u8]) -> Option<[u8; 128]> {
        if pairs.is_empty()
            || !pairs
                .len()
                .is_multiple_of(gp2_crypto::BLS12_G1_MSM_PAIR_LEN)
        {
            return None;
        }
        let pairs = pairs
            .chunks_exact(gp2_crypto::BLS12_G1_MSM_PAIR_LEN)
            .map(|pair| {
                Some((
                    g1(pair[..128].try_into().unwrap())?,
                    pair[128..].try_into().unwrap(),
                ))
            })
            .collect::<Option<Vec<_>>>()?;
        Some(unpack::<96, 128>(&P.bls12_381_g1_msm(&pairs).ok()?))
    }

    fn bls12_g2_add(&self, p1: &[u8; 256], p2: &[u8; 256]) -> Option<[u8; 256]> {
        let sum = P.bls12_381_g2_add(g2(p1)?, g2(p2)?).ok()?;
        Some(unpack::<192, 256>(&sum))
    }

    fn bls12_g2_msm(&self, pairs: &[u8]) -> Option<[u8; 256]> {
        if pairs.is_empty()
            || !pairs
                .len()
                .is_multiple_of(gp2_crypto::BLS12_G2_MSM_PAIR_LEN)
        {
            return None;
        }
        let pairs = pairs
            .chunks_exact(gp2_crypto::BLS12_G2_MSM_PAIR_LEN)
            .map(|pair| {
                Some((
                    g2(pair[..256].try_into().unwrap())?,
                    pair[256..].try_into().unwrap(),
                ))
            })
            .collect::<Option<Vec<_>>>()?;
        Some(unpack::<192, 256>(&P.bls12_381_g2_msm(&pairs).ok()?))
    }

    fn bls12_pairing_check(&self, pairs: &[u8]) -> Option<bool> {
        let witness = self.advice.next(Operation::Bls);
        if pairs.is_empty() || !pairs.len().is_multiple_of(gp2_crypto::BLS12_PAIR_LEN) {
            return None;
        }
        let pairs = pairs
            .chunks_exact(gp2_crypto::BLS12_PAIR_LEN)
            .map(|pair| {
                Some((
                    g1(pair[..128].try_into().unwrap())?,
                    g2(pair[128..].try_into().unwrap())?,
                ))
            })
            .collect::<Option<Vec<_>>>()?;
        bls12_381_pairing_check_with_witness(&pairs, witness.as_ref()).ok()
    }

    fn bls12_map_fp_to_g1(&self, fp: &[u8; 64]) -> Option<[u8; 128]> {
        let fp = pack::<64, 48>(fp)?;
        Some(unpack::<96, 128>(&P.bls12_381_fp_to_g1(&fp).ok()?))
    }

    fn bls12_map_fp2_to_g2(&self, fp2: &[u8; 128]) -> Option<[u8; 256]> {
        let [c0, c1] = split48::<2>(&pack::<128, 96>(fp2)?);
        Some(unpack::<192, 256>(&P.bls12_381_fp2_to_g2((c0, c1)).ok()?))
    }
}

// The opcode hooks of GP2's portable arithmetic arm (evm feature `extern-arith`):
// ADDMOD, MULMOD, DIV, MOD, SDIV and SMOD on the arithmetic calls, through the
// provider's opcode hooks, which take and return little-endian limbs with the
// opcodes' semantics and leave an operation to the limbs (`None`) where software
// is cheaper or a call would be refused.

#[unsafe(no_mangle)]
pub fn evm_arith_add_mod(a: &[u64; 4], b: &[u64; 4], modulus: &[u64; 4]) -> Option<[u64; 4]> {
    P.addmod256_le(a, b, modulus)
}

#[unsafe(no_mangle)]
pub fn evm_arith_mul_mod(a: &[u64; 4], b: &[u64; 4], modulus: &[u64; 4]) -> Option<[u64; 4]> {
    P.mulmod256_le(a, b, modulus)
}

#[unsafe(no_mangle)]
pub fn evm_arith_div(a: &[u64; 4], b: &[u64; 4]) -> Option<[u64; 4]> {
    P.div256_le(a, b)
}

#[unsafe(no_mangle)]
pub fn evm_arith_rem(a: &[u64; 4], b: &[u64; 4]) -> Option<[u64; 4]> {
    P.rem256_le(a, b)
}

#[unsafe(no_mangle)]
pub fn evm_arith_signed_div(a: &[u64; 4], b: &[u64; 4]) -> Option<[u64; 4]> {
    P.sdiv256_le(a, b)
}

#[unsafe(no_mangle)]
pub fn evm_arith_signed_rem(a: &[u64; 4], b: &[u64; 4]) -> Option<[u64; 4]> {
    P.smod256_le(a, b)
}

// The JUMPDEST bitmap of GP2's code preparation (evm feature `lambda-jumpdest`):
// one JUMPDEST-analysis call (ECALL -23), or `false` for the software walk when
// the call does not take the buffers (`syscalls::jumpdest::jump_dests_uninit`).

/// # Safety
/// `bitmap` points to `size.div_ceil(64)` writable words and `bytecode` to
/// `size` rounded up to eight initialized readable bytes. The pointers must
/// be non-null and aligned, and their ranges must be disjoint. The bitmap
/// words may be uninitialized.
#[cfg(feature = "jumpdest")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn guest_lambda_jump_dest(
    bitmap: *mut u64,
    bytecode: *const u8,
    size: usize,
) -> bool {
    // SAFETY: the caller guarantees valid, disjoint buffers. MaybeUninit<u64>
    // has the same size and alignment as u64 and permits uninitialized words.
    let (code, words) = unsafe {
        (
            core::slice::from_raw_parts(bytecode, size.next_multiple_of(8)),
            core::slice::from_raw_parts_mut(
                bitmap.cast::<core::mem::MaybeUninit<u64>>(),
                size.div_ceil(64),
            ),
        )
    };
    lambda_vm_syscalls::jumpdest::jump_dests_uninit(code, size, words)
}
