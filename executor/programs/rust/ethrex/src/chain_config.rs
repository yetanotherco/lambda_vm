//! The chain configuration commitment of the LambdaVM ethrex guest.
//!
//! The guest executes a block under the `ChainConfig` of its private input
//! (every fork's activation, the blob schedules, the deposit contract, the
//! terminal difficulty). It commits Keccak-256 of the encoding below after
//! ethrex's own output, so a proof says which rules the block was judged by.
//!
//! Encoding, version 1 (all integers big-endian, fixed width):
//! 1. the 32 ASCII bytes `lambda-vm/ethrex/chain-config/v1` and a NUL byte;
//! 2. `chain_id`, u64;
//! 3. 28 activations, each `0x00` (never) or `0x01` then the u64 block number
//!    or timestamp, in this order: homestead, dao_fork, eip150, eip155,
//!    eip158, byzantium, constantinople, petersburg, istanbul, muir_glacier,
//!    berlin, london, arrow_glacier, gray_glacier, merge_netsplit (block
//!    numbers); shanghai, cancun, prague, verkle, osaka, bpo1, bpo2, bpo3,
//!    bpo4, bpo5, amsterdam, hegota, lstar (timestamps);
//! 4. `dao_fork_support`, one byte 0 or 1;
//! 5. `terminal_total_difficulty`, `0x00` or `0x01` then the u128;
//! 6. `terminal_total_difficulty_passed`, one byte 0 or 1;
//! 7. the blob schedules of cancun, prague, osaka, bpo1 and bpo2, each the
//!    u64 base fee update fraction, the u32 maximum and the u32 target;
//! 8. the blob schedules of bpo3, bpo4, bpo5 and amsterdam, each `0x00` or
//!    `0x01` then the schedule as in 7;
//! 9. `deposit_contract_address`, its 20 bytes;
//! 10. `enable_verkle_at_genesis`, one byte 0 or 1.
//!
//! Why it is canonical: it reads the typed values the guest executes with,
//! after deserialization, never a serializer's bytes, so neither a JSON or
//! rkyv layout, a map's order nor a defaulted field can change it; each value
//! has one fixed-width form and every optional value a presence byte, so the
//! byte string has exactly one parse. It covers every field of `ChainConfig`,
//! so every field that can change a block's verdict: the structs are
//! destructured without `..`, and a field ethrex adds is a compile error here
//! until it is encoded (in a new version: change the domain's `v1`).

use ethrex_common::types::{BlobSchedule, ChainConfig, ForkBlobSchedule};
use ethrex_guest_program::crypto::Crypto;

pub fn chain_config_hash(config: &ChainConfig, crypto: &impl Crypto) -> [u8; 32] {
    let ChainConfig {
        chain_id,
        homestead_block,
        dao_fork_block,
        eip150_block,
        eip155_block,
        eip158_block,
        byzantium_block,
        constantinople_block,
        petersburg_block,
        istanbul_block,
        muir_glacier_block,
        berlin_block,
        london_block,
        arrow_glacier_block,
        gray_glacier_block,
        merge_netsplit_block,
        shanghai_time,
        cancun_time,
        prague_time,
        verkle_time,
        osaka_time,
        bpo1_time,
        bpo2_time,
        bpo3_time,
        bpo4_time,
        bpo5_time,
        amsterdam_time,
        hegota_time,
        lstar_time,
        dao_fork_support,
        terminal_total_difficulty,
        terminal_total_difficulty_passed,
        blob_schedule,
        deposit_contract_address,
        enable_verkle_at_genesis,
    } = *config;
    let BlobSchedule {
        cancun,
        prague,
        osaka,
        bpo1,
        bpo2,
        bpo3,
        bpo4,
        bpo5,
        amsterdam,
    } = blob_schedule;

    // Reserve the maximum encoded size once, including every optional value.
    const DOMAIN: &[u8] = b"lambda-vm/ethrex/chain-config/v1\0";
    let mut bytes = Vec::with_capacity(DOMAIN.len() + 8 + 28 * 9 + 17 + 3 + 5 * 16 + 4 * 17 + 20);
    bytes.extend_from_slice(DOMAIN);
    bytes.extend_from_slice(&chain_id.to_be_bytes());
    for activation in [
        homestead_block,
        dao_fork_block,
        eip150_block,
        eip155_block,
        eip158_block,
        byzantium_block,
        constantinople_block,
        petersburg_block,
        istanbul_block,
        muir_glacier_block,
        berlin_block,
        london_block,
        arrow_glacier_block,
        gray_glacier_block,
        merge_netsplit_block,
        shanghai_time,
        cancun_time,
        prague_time,
        verkle_time,
        osaka_time,
        bpo1_time,
        bpo2_time,
        bpo3_time,
        bpo4_time,
        bpo5_time,
        amsterdam_time,
        hegota_time,
        lstar_time,
    ] {
        bytes.push(u8::from(activation.is_some()));
        if let Some(activation) = activation {
            bytes.extend_from_slice(&activation.to_be_bytes());
        }
    }
    bytes.push(u8::from(dao_fork_support));
    bytes.push(u8::from(terminal_total_difficulty.is_some()));
    if let Some(difficulty) = terminal_total_difficulty {
        bytes.extend_from_slice(&difficulty.to_be_bytes());
    }
    bytes.push(u8::from(terminal_total_difficulty_passed));
    for schedule in [cancun, prague, osaka, bpo1, bpo2] {
        encode_schedule(&mut bytes, schedule);
    }
    for schedule in [bpo3, bpo4, bpo5, amsterdam] {
        bytes.push(u8::from(schedule.is_some()));
        if let Some(schedule) = schedule {
            encode_schedule(&mut bytes, schedule);
        }
    }
    bytes.extend_from_slice(deposit_contract_address.as_bytes());
    bytes.push(u8::from(enable_verkle_at_genesis));

    crypto.keccak256(&bytes)
}

fn encode_schedule(bytes: &mut Vec<u8>, schedule: ForkBlobSchedule) {
    let ForkBlobSchedule {
        base_fee_update_fraction,
        max,
        target,
    } = schedule;
    bytes.extend_from_slice(&base_fee_update_fraction.to_be_bytes());
    bytes.extend_from_slice(&max.to_be_bytes());
    bytes.extend_from_slice(&target.to_be_bytes());
}
