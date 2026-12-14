//! BLAKE2F calls through GP2's precompile entry, as a block's 0x09 call runs:
//! `gp2_evm::precompiles::run(Precompile::Blake2f, ..)` (EIP-152's parser: exactly
//! 213 bytes, the rounds big-endian, the flag 0 or 1) on the block guest's `Crypto`
//! adapter, whose `blake2f` is one BLAKE2B call.
//!
//! The private input is a list of raw precompile inputs, each `len ‖ bytes` with
//! `len` two bytes little-endian. The public output is, for each, `0 ‖ the 64-byte
//! output` when the precompile succeeds and `1` when it halts.

/// The block guest's code dictionary is not part of this test: no code is known.
mod code_dict {
    pub fn code_of(_hash: &[u8; 32]) -> Option<&'static [u8]> {
        None
    }
}

#[path = "../../ethrex_gp2/src/crypto.rs"]
#[allow(dead_code)]
mod crypto;

use gp2_evm::precompiles::{OUTPUT_MAX, Output, Precompile, run};
use lambda_vm_syscalls::syscalls;

pub fn main() {
    let crypto = crypto::LambdaCrypto::new(&[]);
    let mut rest = syscalls::get_private_input_slice();
    let mut output = Vec::new();
    while let Some((len, tail)) = rest.split_first_chunk::<2>() {
        let (raw, tail) = tail.split_at(usize::from(u16::from_le_bytes(*len)));
        rest = tail;
        let mut gas = u64::MAX;
        let mut out = [0u8; OUTPUT_MAX];
        match run(Precompile::Blake2f, raw, &mut gas, &crypto, &mut out) {
            Ok(Output::Buffer(n)) => {
                output.push(0);
                output.extend_from_slice(&out[..n]);
            }
            Ok(Output::Input) => panic!("BLAKE2F never answers with its input"),
            Err(_) => output.push(1),
        }
    }
    syscalls::commit(&output);
}
