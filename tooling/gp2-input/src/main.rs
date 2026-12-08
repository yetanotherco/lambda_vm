//! Write the input of the guest-program-v2 guest (executor/programs/rust/ethrex_gp2)
//! for one block, from the same `ethrex-replay` cache JSON the ethrex guest's
//! fixture is converted from (tooling/ethrex-block-converter): the BPO2 schema ID
//! 0x1401 big-endian, then GP2's canonical SSZ `StatelessInput` body.
//!
//! The payload is the block's header fields and its EIP-2718 transactions; the
//! witness is the cache's raw trie nodes and codes and its ancestor headers,
//! oldest first, which must be contiguous and end at the parent. The execution
//! request lists are not in the cache, only their hash: for a block whose requests
//! hash is not that of empty lists, the block is executed natively with ethrex
//! (the converter's revision, under mainnet's rules) and the requests it produces
//! are taken, after their hash is checked against the header's.
//!
//! The input is then validated natively with GP2's host crypto, and the tool
//! prints the 43-byte `StatelessValidationResult` and the stage it stopped at.
//!
//! The successful pairing calls in the native replay supply optional LPR1
//! advice. An existing legacy input can be enriched without the cache.
//!
//! Usage: gp2-input <cache.json> <output_path>
//!        gp2-input --enrich <legacy_input> <output_path>

mod pairing;

use std::sync::Arc;

use ethrex_common::types::Block;
use ethrex_common::types::block_execution_witness::{
    GuestProgramState, RpcExecutionWitness, decode_witness_headers,
};
use ethrex_common::types::requests::{EncodedRequests, compute_requests_hash};
use ethrex_config::networks::{Network, PublicNetwork};
use ethrex_crypto::NativeCrypto;
use ethrex_vm::{Evm, GuestProgramStateWrapper};
use gp2_ssz::PayloadFork;
use gp2_ssz::encode::Input;
use serde::Deserialize;

#[derive(Deserialize)]
struct Cache {
    blocks: Vec<Block>,
    witness: RpcExecutionWitness,
    network: Network,
}

/// sha256 of nothing: EIP-7685's requests hash when every request list is empty.
const EMPTY_REQUESTS_HASH: [u8; 32] = [
    0xe3, 0xb0, 0xc4, 0x42, 0x98, 0xfc, 0x1c, 0x14, 0x9a, 0xfb, 0xf4, 0xc8, 0x99, 0x6f, 0xb9, 0x24,
    0x27, 0xae, 0x41, 0xe4, 0x64, 0x9b, 0x93, 0x4c, 0xa4, 0x95, 0x99, 0x1b, 0x78, 0x52, 0xb8, 0x55,
];

/// The block's execution requests, by executing it natively over the witness, checked
/// against the header's requests hash: (deposits, withdrawals, consolidations), each the
/// concatenation of its SSZ items, which EIP-7685's request data is.
fn native_requests(
    block: &Block,
    witness: RpcExecutionWitness,
) -> Result<[Vec<u8>; 3], Box<dyn std::error::Error>> {
    let chain_config = Network::PublicNetwork(PublicNetwork::Mainnet)
        .get_genesis()?
        .config;
    let headers = decode_witness_headers(&witness.headers)?;
    let witness = witness.into_execution_witness(
        chain_config,
        block.header.number,
        &headers,
        &NativeCrypto,
    )?;
    let crypto: Arc<dyn ethrex_crypto::Crypto + Send + Sync> = Arc::new(NativeCrypto);
    let state = GuestProgramState::from_witness(witness, crypto.as_ref())?;
    let db = GuestProgramStateWrapper::new(state, crypto.clone());
    let mut vm = Evm::new_for_l1(db, crypto);
    let (result, _) = vm.execute_block(block)?;
    let encoded: Vec<EncodedRequests> = result.requests.iter().map(|r| r.encode()).collect();
    if Some(compute_requests_hash(&encoded)) != block.header.requests_hash {
        return Err("native execution's requests do not hash to the header's".into());
    }
    let mut lists: [Vec<u8>; 3] = Default::default();
    for request in &encoded {
        let Some((&kind, data)) = request.0.split_first() else {
            continue;
        };
        let list = lists
            .get_mut(usize::from(kind))
            .ok_or_else(|| format!("request type {kind} has no 0x1401 list"))?;
        list.extend_from_slice(data);
    }
    Ok(lists)
}

/// `bytes` cut into `N`-byte items, or an error when it does not divide.
fn items<const N: usize>(bytes: &[u8]) -> Result<Vec<[u8; N]>, Box<dyn std::error::Error>> {
    let (items, rest) = bytes.as_chunks::<N>();
    if !rest.is_empty() {
        return Err(format!("{} request bytes are no whole {N}-byte items", bytes.len()).into());
    }
    Ok(items.to_vec())
}

fn build(cache: Cache) -> Result<Input, Box<dyn std::error::Error>> {
    let [block] = <[Block; 1]>::try_from(cache.blocks).map_err(|_| "one block per input")?;
    let header = &block.header;
    let requests = if header.requests_hash.map(|hash| hash.0) == Some(EMPTY_REQUESTS_HASH) {
        Default::default()
    } else {
        native_requests(&block, cache.witness.clone())?
    };

    let mut ancestors = decode_witness_headers(&cache.witness.headers)?
        .into_iter()
        .zip(cache.witness.headers.iter().map(|rlp| rlp.to_vec()))
        .collect::<Vec<_>>();
    ancestors.sort_by_key(|(decoded, _)| decoded.number);
    ancestors.dedup_by_key(|(decoded, _)| decoded.number);
    for (index, (decoded, _)) in ancestors.iter().enumerate() {
        let expected = header.number - (ancestors.len() - index) as u64;
        if decoded.number != expected {
            return Err(format!(
                "witness headers are not contiguous up to the parent: {} where {expected} belongs",
                decoded.number
            )
            .into());
        }
    }

    let mut base_fee_per_gas = [0u8; 32];
    base_fee_per_gas[..8]
        .copy_from_slice(&header.base_fee_per_gas.ok_or("no base fee")?.to_le_bytes());
    let transactions = &block.body.transactions;
    let mut input = Input::empty(PayloadFork::ElectraFulu);
    input.payload.parent_hash = header.parent_hash.0;
    input.payload.fee_recipient = header.coinbase.0;
    input.payload.state_root = header.state_root.0;
    input.payload.receipts_root = header.receipts_root.0;
    input.payload.logs_bloom = header.logs_bloom.0;
    input.payload.prev_randao = header.prev_randao.0;
    input.payload.block_number = header.number;
    input.payload.gas_limit = header.gas_limit;
    input.payload.gas_used = header.gas_used;
    input.payload.timestamp = header.timestamp;
    input.payload.extra_data = header.extra_data.to_vec();
    input.payload.base_fee_per_gas = base_fee_per_gas;
    input.payload.block_hash = header.hash().0;
    input.payload.transactions = transactions
        .iter()
        .map(|tx| tx.encode_canonical_to_vec())
        .collect();
    input.payload.withdrawals = block
        .body
        .withdrawals
        .iter()
        .flatten()
        .map(|withdrawal| {
            let mut bytes = [0u8; 44];
            bytes[..8].copy_from_slice(&withdrawal.index.to_le_bytes());
            bytes[8..16].copy_from_slice(&withdrawal.validator_index.to_le_bytes());
            bytes[16..36].copy_from_slice(&withdrawal.address.0);
            bytes[36..].copy_from_slice(&withdrawal.amount.to_le_bytes());
            bytes
        })
        .collect();
    input.payload.blob_gas_used = header.blob_gas_used.ok_or("no blob gas used")?;
    input.payload.excess_blob_gas = header.excess_blob_gas.ok_or("no excess blob gas")?;
    input.versioned_hashes = transactions
        .iter()
        .flat_map(|tx| tx.blob_versioned_hashes())
        .map(|hash| hash.0)
        .collect();
    input.parent_beacon_block_root = header.parent_beacon_block_root.ok_or("no beacon root")?.0;
    input.requests.deposits = items(&requests[0])?;
    input.requests.withdrawals = items(&requests[1])?;
    input.requests.consolidations = items(&requests[2])?;
    input.state = cache
        .witness
        .state
        .iter()
        .map(|node| node.to_vec())
        .collect();
    input.codes = cache
        .witness
        .codes
        .iter()
        .map(|code| code.to_vec())
        .collect();
    input.headers = ancestors.into_iter().map(|(_, rlp)| rlp).collect();
    input.chain_id = 1;
    Ok(input)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if let [_, flag, in_path, out_path] = args.as_slice() {
        if flag == "--enrich" {
            return replay_and_write(std::fs::read(in_path)?, out_path, "");
        }
    }
    let [_, cache_path, out_path] = args.as_slice() else {
        eprintln!(
            "usage: gp2-input <cache.json> <output_path> | --enrich <legacy_input> <output_path>"
        );
        std::process::exit(2);
    };
    let cache: Cache =
        serde_json::from_reader(std::io::BufReader::new(std::fs::File::open(cache_path)?))?;
    if cache.network != Network::PublicNetwork(PublicNetwork::Mainnet) {
        return Err(format!(
            "only mainnet blocks: the cache's network is {}",
            cache.network
        )
        .into());
    }
    let network = cache.network.to_string();
    let input = build(cache)?;
    let mut bytes = gp2_stateless::BPO2_SCHEMA_ID.to_be_bytes().to_vec();
    bytes.extend_from_slice(&input.body());
    let hex = |bytes: &[u8]| bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
    println!(
        "block {} with {} transactions, {} state nodes, {} codes, {} headers, requests {}/{}/{}",
        input.payload.block_number,
        input.payload.transactions.len(),
        input.state.len(),
        input.codes.len(),
        input.headers.len(),
        input.requests.deposits.len(),
        input.requests.withdrawals.len(),
        input.requests.consolidations.len(),
    );
    println!(
        "block hash {} state root {}",
        hex(&input.payload.block_hash),
        hex(&input.payload.state_root)
    );
    let summary = format!(
        ": 1 block(s) from {network} starting at #{}, {} transaction(s), {} gas,",
        input.payload.block_number,
        input.payload.transactions.len(),
        input.payload.gas_used,
    );
    replay_and_write(bytes, out_path, &summary)
}

fn replay_and_write(
    bytes: Vec<u8>,
    out_path: &str,
    summary: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    if !bytes.starts_with(&gp2_stateless::BPO2_SCHEMA_ID.to_be_bytes()) {
        return Err("expected legacy 0x1401 input".into());
    }
    let replay = pairing::Replay::default();
    let (result, stage) = gp2_stateless::run_with_stage(&bytes, &replay);
    let hex = |bytes: &[u8]| bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
    println!(
        "native result {} valid={} stage={stage:?}",
        hex(&result),
        result[32]
    );
    if result[32] != 1 {
        return Err("the input does not validate natively".into());
    }
    let (records, invocations) = replay.finish();
    let bytes = lambda_vm_ethrex_crypto::pairing_advice::enrich_input(bytes, &records);
    let emitted = if bytes.starts_with(b"LPR1") {
        records.len()
    } else {
        0
    };
    std::fs::write(out_path, &bytes)?;
    println!(
        "wrote {out_path} ({} bytes){summary} with {emitted} pairing records from {invocations} calls",
        bytes.len()
    );
    Ok(())
}
