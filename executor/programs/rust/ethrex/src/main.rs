#[cfg(target_arch = "riscv64")]
use std::sync::Arc;

#[cfg(target_arch = "riscv64")]
use ethrex::chain_config::chain_config_hash;
#[cfg(target_arch = "riscv64")]
use ethrex_guest_program::l1::execution_program;
#[cfg(target_arch = "riscv64")]
use lambda_vm_ethrex_crypto::LambdaVmEcsmCrypto;
#[cfg_attr(not(target_arch = "riscv64"), allow(dead_code))]
mod input;
#[cfg_attr(not(target_arch = "riscv64"), allow(dead_code))]
mod shared_table;

#[cfg(target_arch = "riscv64")]
pub fn main() {
    // Zero-copy private input: borrow the memory-mapped input region in place
    // (the host pre-loads it before execution) so rkyv deserializes straight
    // out of it. `get_private_input()` is this same slice plus a `to_vec()` —
    // a full extra copy and one large allocation (~50k cycles on a 20-tx
    // block).
    let input = lambda_vm_syscalls::syscalls::get_private_input_slice();
    let input = input::decode_input(input).unwrap();
    // LambdaVM crypto provider, defined in the lambda_vm repo and injected here
    // (so crypto changes don't require an ethrex PR — see `crypto/ethrex-crypto`).
    // It accelerates trait-routed `keccak256` (via the keccak256 precompile) and
    // `secp256k1_ecrecover` (via the ECREC precompile); everything else uses
    // ethrex's pure-Rust trait defaults. ethrex's trie/RLP keccak that goes
    // through the free `keccak_hash` fn is still software. KZG point evaluation
    // (0x0a) and the EIP-2537 precompiles (0x0b-0x11) use the VM's BLS12-381
    // field calls; the bn254 precompiles (0x06-0x08) its BN254 field calls.
    let crypto = Arc::new(LambdaVmEcsmCrypto);
    let config_hash = chain_config_hash(&input.execution_witness.chain_config, crypto.as_ref());
    let output = execution_program(input, crypto).unwrap();
    let mut public_output = output.encode();
    public_output.extend_from_slice(&config_hash);
    lambda_vm_syscalls::syscalls::commit(&public_output);
}

// On the host this crate builds only for the unit tests of its input decoding.
#[cfg(not(target_arch = "riscv64"))]
pub fn main() {}
