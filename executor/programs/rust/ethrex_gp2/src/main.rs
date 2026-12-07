//! The ethrex guest-program-v2 stateless validator on LambdaVM, committing the
//! same 192-byte statement as the ethrex guest beside it
//! (executor/src/ethrex_output.rs): parent state root, final state root, block
//! hash, chain ID and transaction count (each 32 bytes, integers big-endian) and
//! the chain configuration hash.
//!
//! Scope: one mainnet block per run, under the BPO2 rules (schema 0x1401). The
//! rules are fixed by this ELF, never by the input: the chain ID must be 1, the
//! block's timestamp must fall in mainnet's BPO2 era, and the configuration hash
//! committed is mainnet's (the hash the ethrex guest computes from mainnet's
//! genesis). GP2's BPO2 type carries mainnet's bpo2 blob schedule (target 14,
//! max 21, update fraction 11,684,671) and mainnet's deposit contract.
//!
//! Any input that does not validate stops the guest before the commit: a panic,
//! never a public output.

#[cfg(target_arch = "riscv64")]
mod crypto;

/// `lambda-vm/ethrex/chain-config/v1` hash of mainnet's configuration
/// (`KNOWN_CHAINS` in executor/src/ethrex_output.rs).
#[cfg(target_arch = "riscv64")]
const MAINNET_CONFIG_HASH: [u8; 32] = [
    0xde, 0x80, 0x54, 0xa5, 0xfc, 0xe1, 0xe2, 0x45, 0x0d, 0xb9, 0x59, 0x1c, 0xf7, 0xe5, 0x4c, 0x07,
    0xa7, 0x72, 0x00, 0x84, 0x9e, 0x01, 0x4b, 0xc2, 0x11, 0xd6, 0x7d, 0xef, 0x16, 0xf2, 0x65, 0x86,
];
/// Mainnet's `bpo2Time`; the pinned genesis schedules no later fork.
#[cfg(target_arch = "riscv64")]
const MAINNET_BPO2_TIME: u64 = 1_767_747_671;
#[cfg(target_arch = "riscv64")]
const MAINNET_CHAIN_ID: u64 = 1;

#[cfg(target_arch = "riscv64")]
pub fn main() {
    let input = lambda_vm_syscalls::syscalls::get_private_input_slice();
    let crypto = crypto::LambdaCrypto;

    let (result, stage) = gp2_stateless::run_with_stage(input, &crypto);
    // `StatelessValidationResult`: request root (32), validity (1), chain ID (LE u64),
    // schema ID (LE u16).
    assert!(result[32] == 1, "block failed validation at {stage:?}");

    let (schema_id, body) = input.split_first_chunk::<2>().unwrap();
    assert_eq!(
        u16::from_be_bytes(*schema_id),
        gp2_stateless::BPO2_SCHEMA_ID
    );
    let input =
        gp2_ssz::decode_stateless_input_as(body, gp2_ssz::PayloadFork::ElectraFulu).unwrap();
    assert_eq!(input.chain_id, MAINNET_CHAIN_ID);
    let payload = &input.new_payload_request.execution_payload;
    assert!(payload.timestamp >= MAINNET_BPO2_TIME);
    // The validated header chain ends at the parent, whose hash the payload names.
    let headers = &input.witness.headers;
    let parent = headers.get(headers.len() - 1).unwrap();
    let parent = gp2_stateless::header::decode_header(parent).unwrap();

    let mut output = [0u8; 192];
    output[..32].copy_from_slice(&parent.state_root.0);
    output[32..64].copy_from_slice(&payload.state_root.0);
    output[64..96].copy_from_slice(&payload.block_hash.0);
    output[120..128].copy_from_slice(&MAINNET_CHAIN_ID.to_be_bytes());
    output[152..160].copy_from_slice(&(payload.transactions.len() as u64).to_be_bytes());
    output[160..].copy_from_slice(&MAINNET_CONFIG_HASH);
    lambda_vm_syscalls::syscalls::commit(&output);
}

#[cfg(not(target_arch = "riscv64"))]
pub fn main() {}
