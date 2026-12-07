//! Write the input of the guest-program-v2 guest (executor/programs/rust/ethrex_gp2)
//! for one block, from the same `ethrex-replay` cache JSON the ethrex guest's
//! fixture is converted from (tooling/ethrex-block-converter): the BPO2 schema ID
//! 0x1401 big-endian, then GP2's canonical SSZ `StatelessInput` body.
//!
//! The payload is the block's header fields and its EIP-2718 transactions; the
//! witness is the cache's raw trie nodes and codes and its ancestor headers,
//! oldest first, which must be contiguous and end at the parent. The execution
//! request lists are not in the cache, only their hash: a block whose requests
//! hash is not that of three empty lists is refused here.
//!
//! The input is then validated natively with GP2's host crypto, and the tool
//! prints the 43-byte `StatelessValidationResult` and the stage it stopped at.
//!
//! Usage: gp2-input <cache.json> <output_path>

use ethrex_common::types::Block;
use ethrex_common::types::block_execution_witness::{RpcExecutionWitness, decode_witness_headers};
use gp2_ssz::PayloadFork;
use gp2_ssz::encode::Input;
use serde::Deserialize;

#[derive(Deserialize)]
struct Cache {
    blocks: Vec<Block>,
    witness: RpcExecutionWitness,
    network: serde_json::Value,
}

/// sha256 of nothing: EIP-7685's requests hash when every request list is empty.
const EMPTY_REQUESTS_HASH: [u8; 32] = [
    0xe3, 0xb0, 0xc4, 0x42, 0x98, 0xfc, 0x1c, 0x14, 0x9a, 0xfb, 0xf4, 0xc8, 0x99, 0x6f, 0xb9, 0x24,
    0x27, 0xae, 0x41, 0xe4, 0x64, 0x9b, 0x93, 0x4c, 0xa4, 0x95, 0x99, 0x1b, 0x78, 0x52, 0xb8, 0x55,
];

fn build(cache: Cache) -> Result<Input, Box<dyn std::error::Error>> {
    let [block] = <[Block; 1]>::try_from(cache.blocks).map_err(|_| "one block per input")?;
    let header = &block.header;
    if header.requests_hash.map(|hash| hash.0) != Some(EMPTY_REQUESTS_HASH) {
        return Err(format!(
            "block {} has execution requests ({:?}); the cache holds only their hash",
            header.number, header.requests_hash
        )
        .into());
    }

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
    let [_, cache_path, out_path] = args.as_slice() else {
        eprintln!("usage: gp2-input <cache.json> <output_path>");
        std::process::exit(2);
    };
    let cache: Cache =
        serde_json::from_reader(std::io::BufReader::new(std::fs::File::open(cache_path)?))?;
    if cache.network != serde_json::json!("mainnet")
        && cache.network != serde_json::json!({"PublicNetwork": "Mainnet"})
    {
        return Err(format!(
            "only mainnet blocks: the cache's network is {}",
            cache.network
        )
        .into());
    }
    let input = build(cache)?;
    let mut bytes = gp2_stateless::BPO2_SCHEMA_ID.to_be_bytes().to_vec();
    bytes.extend_from_slice(&input.body());
    std::fs::write(out_path, &bytes)?;

    let (result, stage) = gp2_stateless::run_with_stage(&bytes, &gp2_crypto::HostCrypto);
    let hex = |bytes: &[u8]| bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
    println!(
        "wrote {out_path} ({} bytes): block {} with {} transactions, {} state nodes, {} codes, {} headers",
        bytes.len(),
        input.payload.block_number,
        input.payload.transactions.len(),
        input.state.len(),
        input.codes.len(),
        input.headers.len(),
    );
    println!(
        "native result {} valid={} stage={stage:?}",
        hex(&result),
        result[32]
    );
    println!(
        "block hash {} state root {}",
        hex(&input.payload.block_hash),
        hex(&input.payload.state_root)
    );
    if result[32] != 1 {
        return Err("the input does not validate natively".into());
    }
    Ok(())
}
