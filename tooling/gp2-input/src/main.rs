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
//! Built with the `code-dict` feature, the input written leaves out every witness
//! code whose Keccak-256 the guest's dictionary names (its named list,
//! executor/programs/rust/ethrex_gp2/code_dict.list): that guest finds them in its
//! program image. The native check still runs on the whole witness. `--enrich`
//! writes the codes it reads.
//!
//! Usage: gp2-input <cache.json> <output_path>
//!        gp2-input --enrich <legacy_input> <output_path>

#[cfg(feature = "code-dict")]
#[path = "../../../executor/programs/rust/ethrex_gp2/code_dict_build.rs"]
mod code_dict_build;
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

fn keccak256(data: &[u8]) -> [u8; 32] {
    use tiny_keccak::{Hasher, Keccak};
    let mut hasher = Keccak::v256();
    hasher.update(data);
    let mut out = [0u8; 32];
    hasher.finalize(&mut out);
    out
}

/// The codes the guest's dictionary holds, by their Keccak-256: its named list.
#[cfg(feature = "code-dict")]
fn known_codes() -> Result<std::collections::HashSet<[u8; 32]>, Box<dyn std::error::Error>> {
    let list = include_str!("../../../executor/programs/rust/ethrex_gp2/code_dict.list");
    Ok(code_dict_build::parse_list(list)?
        .into_iter()
        .map(|entry| entry.hash)
        .collect())
}

/// The input's codes without those in `known`: (codes left out, their bytes).
#[cfg_attr(not(feature = "code-dict"), allow(dead_code))]
fn leave_out(input: &mut Input, known: &std::collections::HashSet<[u8; 32]>) -> (usize, usize) {
    let before = (
        input.codes.len(),
        input.codes.iter().map(Vec::len).sum::<usize>(),
    );
    input.codes.retain(|code| !known.contains(&keccak256(code)));
    let after = input.codes.iter().map(Vec::len).sum::<usize>();
    (before.0 - input.codes.len(), before.1 - after)
}

fn encode(input: &Input) -> Vec<u8> {
    let mut bytes = gp2_stateless::BPO2_SCHEMA_ID.to_be_bytes().to_vec();
    bytes.extend_from_slice(&input.body());
    bytes
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if let [_, flag, in_path, out_path] = args.as_slice() {
        if flag == "--enrich" {
            return replay_and_write(std::fs::read(in_path)?, None, out_path, "");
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
    #[allow(unused_mut)]
    let mut input = build(cache)?;
    let bytes = encode(&input);
    #[allow(unused_mut)]
    let mut written = None;
    #[cfg(feature = "code-dict")]
    {
        let (codes, code_bytes) = leave_out(&mut input, &known_codes()?);
        println!("left out {codes} codes ({code_bytes} bytes) the guest's dictionary holds");
        written = Some(encode(&input));
    }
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
    replay_and_write(bytes, written, out_path, &summary)
}

/// Checks `bytes` natively and writes `written` (`bytes` when `None`) with the pairing
/// advice of that check.
fn replay_and_write(
    bytes: Vec<u8>,
    written: Option<Vec<u8>>,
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
    let bytes = written.unwrap_or(bytes);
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

#[cfg(all(test, feature = "code-dict"))]
mod tests {
    use super::code_dict_build::{Entry, LIST_HEADER, PAD, build, parse_codes, parse_list};
    use super::keccak256;

    fn codes() -> Vec<Vec<u8>> {
        vec![vec![0x60; 200], vec![0x5b, 0x00, 0x01], (0..=255).collect()]
    }

    fn list_text(codes: &[Vec<u8>]) -> String {
        let mut text = format!("{LIST_HEADER}\n# a comment\n");
        for (i, code) in codes.iter().enumerate() {
            let hash: String = keccak256(code).iter().map(|b| format!("{b:02x}")).collect();
            text += &format!("0x{hash} 0x{:040x}\n", i + 1);
        }
        text
    }

    fn bin(codes: &[Vec<u8>]) -> Vec<u8> {
        let mut out = Vec::new();
        for code in codes {
            out.extend_from_slice(&(code.len() as u32).to_le_bytes());
            out.extend_from_slice(code);
        }
        out
    }

    fn check(text: &str, bin: &[u8]) -> Result<(Vec<u8>, Vec<u8>), String> {
        let list: Vec<Entry> = parse_list(text)?;
        let codes = parse_codes(bin)?;
        build(&list, &codes, &keccak256)
    }

    #[test]
    fn every_code_is_indexed_under_its_keccak() {
        let codes = codes();
        let (index, image) = check(&list_text(&codes), &bin(&codes)).unwrap();
        assert_eq!(index.len(), 40 * codes.len());
        let mut previous = None;
        for entry in index.chunks(40) {
            let prefix = u64::from_le_bytes(entry[..8].try_into().unwrap());
            assert!(previous.is_none_or(|p| p <= prefix), "index not sorted");
            previous = Some(prefix);
            let offset = u32::from_le_bytes(entry[32..36].try_into().unwrap()) as usize;
            let length = u32::from_le_bytes(entry[36..40].try_into().unwrap()) as usize;
            assert_eq!(offset % 8, 0);
            let code = &image[offset..offset + length];
            assert_eq!(keccak256(code), entry[..32]);
            assert!(
                image[offset + length..offset + length + PAD]
                    .iter()
                    .all(|&b| b == 0)
            );
        }
    }

    #[test]
    fn a_changed_code_byte_is_refused() {
        let codes = codes();
        let text = list_text(&codes);
        let mut tampered = codes.clone();
        tampered[0][17] ^= 1;
        let err = check(&text, &bin(&tampered)).unwrap_err();
        assert!(err.contains("keccak-256"), "{err}");
    }

    #[test]
    fn a_changed_list_hash_is_refused() {
        let codes = codes();
        let text = list_text(&codes);
        let at = text.find("\n0x").unwrap() + 3;
        let mut bytes = text.into_bytes();
        bytes[at] = if bytes[at] == b'0' { b'1' } else { b'0' };
        let err = check(&String::from_utf8(bytes).unwrap(), &bin(&codes)).unwrap_err();
        assert!(err.contains("keccak-256"), "{err}");
    }

    #[test]
    fn a_missing_or_extra_code_is_refused() {
        let codes = codes();
        let text = list_text(&codes);
        assert!(check(&text, &bin(&codes[..2])).is_err());
        let mut more = codes.clone();
        more.push(vec![1, 2, 3]);
        assert!(check(&text, &bin(&more)).is_err());
        let mut short = bin(&codes);
        short.pop();
        assert!(check(&text, &short).is_err());
    }

    #[test]
    fn a_malformed_list_is_refused() {
        let codes = codes();
        let text = list_text(&codes);
        let body = text.split_once('\n').unwrap().1;
        assert!(parse_list(body).is_err(), "no header");
        let first = text.lines().nth(2).unwrap();
        assert!(
            parse_list(&format!("{text}{first}\n")).is_err(),
            "repeated hash"
        );
        assert!(
            parse_list(&format!("{text}0x12 0x34\n")).is_err(),
            "short fields"
        );
        assert!(parse_list(&format!("{LIST_HEADER}\n")).is_err(), "no entry");
    }

    #[test]
    fn the_committed_list_parses() {
        let known = super::known_codes().unwrap();
        assert!(known.len() > 100, "{}", known.len());
    }

    #[test]
    fn only_listed_codes_are_left_out() {
        let codes = codes();
        let mut input = gp2_ssz::encode::Input::empty(gp2_ssz::PayloadFork::ElectraFulu);
        input.codes = codes.clone();
        let known = [keccak256(&codes[1])].into_iter().collect();
        assert_eq!(super::leave_out(&mut input, &known), (1, 3));
        assert_eq!(input.codes, vec![codes[0].clone(), codes[2].clone()]);
    }
}
