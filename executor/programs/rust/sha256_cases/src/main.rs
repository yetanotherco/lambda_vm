//! Hashes messages through the ethrex guest's crypto provider
//! (`LambdaVmEcsmCrypto::sha256`, the method the 0x02 precompile and the KZG
//! versioned hash call), so every 64-byte block is one SHA-256 compression
//! call.
//!
//! The private input is a list of cases, each `len ‖ shift ‖ message`: `len`
//! four bytes little-endian, `shift` one byte, then `len` message bytes. The
//! message is placed `shift & 7` bytes past an 8-aligned address before the
//! hash, so a case can hand the provider a buffer at any alignment.
//!
//! The public output is the 32-byte digests, one a case, in order.

use ethrex_crypto::Crypto;
use lambda_vm_ethrex_crypto::LambdaVmEcsmCrypto;
use lambda_vm_syscalls::syscalls;

pub fn main() {
    let input = syscalls::get_private_input_slice();
    let mut output = Vec::new();
    let mut words: Vec<u64> = Vec::new();
    let mut at = 0;
    while at + 5 <= input.len() {
        let len = u32::from_le_bytes(input[at..at + 4].try_into().unwrap()) as usize;
        let shift = usize::from(input[at + 4] & 7);
        at += 5;
        let message = &input[at..at + len];
        at += len;
        words.clear();
        words.resize((shift + len).div_ceil(8) + 1, 0);
        // SAFETY: the bytes of a live `Vec<u64>`, whose start is 8-aligned.
        let bytes = unsafe {
            core::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), words.len() * 8)
        };
        bytes[shift..shift + len].copy_from_slice(message);
        output.extend_from_slice(&LambdaVmEcsmCrypto.sha256(&bytes[shift..shift + len]));
    }
    syscalls::commit(&output);
}
