//! BLAKE2F compressions through the ethrex guest's crypto provider
//! (`LambdaVmEcsmCrypto::blake2_compress`, the method the 0x09 precompile
//! calls), so every compression is one BLAKE2B call whatever its rounds.
//!
//! The private input is a list of cases, each `reps ‖ rounds ‖ f ‖ h ‖ m ‖ t`:
//! `reps` one byte, `rounds` four bytes little-endian, `f` one byte (0 or 1),
//! then `h` (8 words), `m` (16 words) and `t` (2 words), each word eight bytes
//! little-endian. A case compresses `reps` times in a row, each compression
//! on the `h` the last one left.
//!
//! The public output is each case's last `h`, 64 bytes little-endian, in
//! order.

use ethrex_crypto::Crypto;
use lambda_vm_ethrex_crypto::LambdaVmEcsmCrypto;
use lambda_vm_syscalls::syscalls;

fn words<const N: usize>(bytes: &[u8]) -> [u64; N] {
    core::array::from_fn(|i| u64::from_le_bytes(bytes[8 * i..8 * i + 8].try_into().unwrap()))
}

pub fn main() {
    const CASE: usize = 1 + 4 + 1 + 8 * (8 + 16 + 2);
    let input = syscalls::get_private_input_slice();
    let mut output = Vec::new();
    for case in input.chunks_exact(CASE) {
        let reps = case[0];
        let rounds = u32::from_le_bytes(case[1..5].try_into().unwrap());
        let f = case[5] != 0;
        let mut h: [u64; 8] = words(&case[6..70]);
        let m: [u64; 16] = words(&case[70..198]);
        let t: [u64; 2] = words(&case[198..214]);
        for _ in 0..reps {
            LambdaVmEcsmCrypto.blake2_compress(rounds, &mut h, m, t, f);
        }
        for word in h {
            output.extend_from_slice(&word.to_le_bytes());
        }
    }
    syscalls::commit(&output);
}
