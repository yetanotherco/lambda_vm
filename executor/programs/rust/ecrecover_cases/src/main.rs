//! Recovers secp256k1 signers through the ethrex guest's crypto provider
//! (`LambdaVmEcsmCrypto::secp256k1_ecrecover`, the method the ECRECOVER precompile
//! and every transaction's sender recovery call).
//!
//! The private input is a list of cases of [`CASE`] bytes each:
//! `shift ‖ recid ‖ r ‖ s ‖ z`, with `r`, `s` and the message hash `z` 32 bytes
//! big-endian each. The signature and the hash are placed `shift & 7` bytes past
//! an 8-aligned address before the call, so a case can hand the provider operands
//! at any alignment.
//!
//! The public output is 33 bytes a case: a tag, then the address hash on success
//! and zeros otherwise. The tag is 0 for a recovered key, 1 for
//! `InvalidSignature`, 2 for `RecoveryFailed` and 3 for any other error.

use ethrex_crypto::{Crypto, CryptoError};
use lambda_vm_ethrex_crypto::LambdaVmEcsmCrypto;
use lambda_vm_syscalls::syscalls;

/// One case's input bytes.
const CASE: usize = 98;

/// The signature and the hash at a chosen offset from an 8-aligned address: the
/// signature at `shift`, the hash 72 bytes after it.
#[repr(C, align(8))]
struct Operands([u8; 112]);

pub fn main() {
    let input = syscalls::get_private_input_slice();
    let mut output = Vec::with_capacity(input.len() / CASE * 33);
    for case in input.chunks_exact(CASE) {
        let shift = usize::from(case[0] & 7);
        let recid = case[1];
        let mut operands = Operands([0u8; 112]);
        operands.0[shift..shift + 64].copy_from_slice(&case[2..66]);
        operands.0[shift + 72..shift + 104].copy_from_slice(&case[66..98]);
        let sig: &[u8; 64] = operands.0[shift..shift + 64].try_into().unwrap();
        let msg: &[u8; 32] = operands.0[shift + 72..shift + 104].try_into().unwrap();
        match LambdaVmEcsmCrypto.secp256k1_ecrecover(sig, recid, msg) {
            Ok(hash) => {
                output.push(0);
                output.extend_from_slice(&hash);
            }
            Err(error) => {
                output.push(match error {
                    CryptoError::InvalidSignature => 1,
                    CryptoError::RecoveryFailed => 2,
                    _ => 3,
                });
                output.extend_from_slice(&[0u8; 32]);
            }
        }
    }
    syscalls::commit(&output);
}
