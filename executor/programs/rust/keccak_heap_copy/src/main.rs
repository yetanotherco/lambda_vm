//! Keccak-256, through the ethrex guest's crypto provider (`LambdaVmEcsmCrypto`),
//! of a buffer the `keccak256` call refuses: the last 100 bytes of the private
//! input, which the driver sizes to end within 136 bytes below 2^32 (the input
//! starts at 0xFF00_0004), so the last block window crosses the boundary and
//! the provider hashes heap copies. 100 bytes is no length the provider caches.
//!
//! Commits `ok u8 ‖ digest[32]`, `ok` being the call's address rule on the
//! slice itself (0: refused, so the copies were hashed). The driver is
//! `executor/tests/rust.rs`, which compares the digest with a host Keccak-256.

use ethrex_crypto::Crypto;
use lambda_vm_ethrex_crypto::LambdaVmEcsmCrypto;
use lambda_vm_syscalls::syscalls;

pub fn main() {
    let input = syscalls::get_private_input_slice();
    let tail = &input[input.len().saturating_sub(100)..];
    let ok = syscalls::keccak256_addresses_ok(tail.as_ptr() as u64, tail.len() as u64, 0x1000);
    let digest = LambdaVmEcsmCrypto.keccak256(tail);
    let mut out = [0u8; 33];
    out[0] = u8::from(ok);
    out[1..].copy_from_slice(&digest);
    syscalls::commit(&out);
}
