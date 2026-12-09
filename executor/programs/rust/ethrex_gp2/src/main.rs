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
#[cfg(all(target_arch = "riscv64", feature = "code-table"))]
mod code_table;
#[cfg(all(target_arch = "riscv64", feature = "code-dict"))]
mod code_dict;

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
    use gp2_evm::fork::Bpo2;
    use gp2_stateless::{Schema, Stage, block, header, header_validation};
    use gp2_trie::{StateError, WitnessIndex, WitnessState};

    let input = lambda_vm_syscalls::syscalls::get_private_input_slice();
    let (input, records) =
        lambda_vm_ethrex_crypto::pairing_advice::split_input(input).expect("invalid LPR1 envelope");
    let crypto = crypto::LambdaCrypto::new(records);

    // `stateless::run_with_stage` for the BPO2 schema, in one pass over one decoded
    // view, its statement fields read on the way. Each check is GP2's
    // `stateless::validate`, in its order; a failed one panics with its stage.
    let (schema_id, body) = input.split_first_chunk::<2>().unwrap();
    assert_eq!(u16::from_be_bytes(*schema_id), <Bpo2 as Schema>::ID);
    let input = gp2_ssz::decode_stateless_input_as(body, <Bpo2 as Schema>::PAYLOAD)
        .unwrap_or_else(|_| panic!("{:?}", Stage::Decode));
    assert_eq!(input.chain_id, MAINNET_CHAIN_ID);
    let request = &input.new_payload_request;
    let payload = &request.execution_payload;
    assert!(payload.timestamp >= MAINNET_BPO2_TIME);
    // GP2's entry also merkleizes the request (its SSZ hash-tree root, the 43-byte
    // result's first field); the 192-byte statement does not carry it, so it is not
    // computed. Every validation step below is unaffected by it.

    let check = |ok: bool, stage: Stage| assert!(ok, "block failed validation at {stage:?}");
    let chain = header::validate_headers(&input.witness.headers, &crypto);
    let chain = chain.unwrap_or_else(|| panic!("{:?}", Stage::Headers));
    check(
        !block::has_empty_transaction(&payload.transactions),
        Stage::EmptyTransaction,
    );
    let requests_hash = block::requests_hash(&request.execution_requests, &crypto);
    let header_rlp = block::rebuild_header_with(request, &requests_hash, &crypto)
        .unwrap_or_else(|| panic!("{:?}", Stage::BlockHash));
    check(
        gp2_crypto::Crypto::keccak256(&crypto, &header_rlp) == payload.block_hash,
        Stage::BlockHash,
    );
    check(
        block::transactions_match_versioned_hashes(
            &payload.transactions,
            &request.versioned_hashes,
        ),
        Stage::VersionedHashes,
    );
    check(
        block::block_fits(header_rlp.len(), payload),
        Stage::BlockSize,
    );
    let parent = header_validation::Parent::of(&chain.parent)
        .unwrap_or_else(|| panic!("{:?}", Stage::HeaderValidation));
    check(
        header_validation::validate_header::<Bpo2>(&parent, payload),
        Stage::HeaderValidation,
    );
    check(
        chain.parent_hash() == Some(&payload.parent_hash),
        Stage::ParentHash,
    );
    let parent_state_root = chain.parent.state_root;

    let presize = <Bpo2 as Schema>::presize(payload);
    let index = WitnessIndex::build_within(
        input.witness.state.iter(),
        input.witness.codes.iter(),
        presize.witness,
        &crypto,
    );
    let mut pre_state =
        WitnessState::with_capacity(index, parent_state_root, presize.accounts, presize.slots);
    if let Err(error) = pre_state.decode_state_trie() {
        let stage = match error {
            StateError::MissingStateRoot => Stage::StateRootLookup,
            _ => Stage::TrieDecode,
        };
        panic!("block failed validation at {stage:?}");
    }
    // Execution, the post-state root and the comparisons that end the block
    // (receipts, bloom, gas, state root against the payload's).
    if let Err(stage) = <Bpo2 as Schema>::execute(
        &input,
        &chain.block_hashes,
        pre_state,
        presize,
        &requests_hash,
        &crypto,
        |_| {},
    ) {
        panic!("block failed validation at {stage:?}");
    }

    let mut output = [0u8; 192];
    output[..32].copy_from_slice(&parent_state_root.0);
    output[32..64].copy_from_slice(&payload.state_root.0);
    output[64..96].copy_from_slice(&payload.block_hash.0);
    output[120..128].copy_from_slice(&MAINNET_CHAIN_ID.to_be_bytes());
    output[152..160].copy_from_slice(&(payload.transactions.len() as u64).to_be_bytes());
    output[160..].copy_from_slice(&MAINNET_CONFIG_HASH);
    lambda_vm_syscalls::syscalls::commit(&output);
}

#[cfg(not(target_arch = "riscv64"))]
pub fn main() {}
