//! Generate synthetic ethrex block fixtures (serialized `ProgramInput`) for the
//! lambda-vm prover/benchmarks — in-memory, offline, deterministic.
//!
//! Usage:
//!   cargo run -- <n_transfers> <output_path> [mode]
//!
//! mode (optional, default `same`):
//!   same        all txs: the rich sender -> one fixed recipient (0xdeadbeef)
//!   recipients  the rich sender -> N distinct recipients (1 -> N fan-out)
//!   distinct    N distinct, genesis-funded senders -> N distinct recipients
//!               (N independent, unrelated 1-1 account pairs)
//!   bn-add / bn-mul  fill a 60 M gas block with four 15 M gas transactions
//!   p256        Osaka; N transactions of 1 M gas, each calling P256VERIFY
//!               (0x100) on one valid signature until its gas runs out
//!   modexp-failure  one transaction that checks a failed MODEXP call
//! e.g.
//!   cargo run -- 1  ../../executor/tests/ethrex_simple_tx.bin
//!   cargo run -- 10 ../../executor/tests/ethrex_10_transfers.bin
//!   cargo run -- 20 /tmp/ethrex_20_distinct.bin distinct
//!
//! TODO(ethrex-integration, PR #666): TEMPORARY. Delete this whole crate once
//! the LambdaVM-backend ethrex PR lands on ethrex `main` and fixtures are
//! generated via `ethrex-replay custom block` instead.
//!
//! Pinned to the same ethrex rev as the guest, so the rkyv `ProgramInput`
//! layout matches what the guest deserializes.

use bytes::Bytes;
use ethrex_blockchain::payload::{BuildPayloadArgs, create_payload};
use ethrex_blockchain::{Blockchain, BlockchainOptions};
use ethrex_common::types::{
    EIP1559Transaction, ELASTICITY_MULTIPLIER, Genesis, GenesisAccount, Transaction, TxKind,
};
use ethrex_common::{Address, H256, U256};
use ethrex_guest_program::l1::ProgramInput;
use ethrex_l2_rpc::signer::{LocalSigner, Signable, Signer};
use ethrex_storage::{EngineType, Store};
use secp256k1::SecretKey;

/// Well-known load-test rich account (funded in genesis.json). Key is public
/// dev material — not a secret.
const RICH_PK: &str = "bcdf20249abf0ed6d944c0288fad489e33f66b3960d9e6229c1cd214ed3bbe31";
const GENESIS_JSON: &str = include_str!("../genesis.json");

/// How the block's transactions distribute across accounts.
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    /// All txs: the rich sender -> one fixed recipient (original behavior).
    Same,
    /// The rich sender -> N distinct recipients (1 -> N fan-out).
    Recipients,
    /// N distinct, genesis-funded senders -> N distinct recipients.
    Distinct,
    BnAdd,
    BnMul,
    P256,
    ModexpFailure,
}

fn parse_mode(s: &str) -> Option<Mode> {
    match s {
        "bn-add" => Some(Mode::BnAdd),
        "bn-mul" => Some(Mode::BnMul),
        "p256" => Some(Mode::P256),
        "modexp-failure" => Some(Mode::ModexpFailure),
        "same" => Some(Mode::Same),
        "recipients" | "fanout" => Some(Mode::Recipients),
        "distinct" | "diverse" => Some(Mode::Distinct),
        _ => None,
    }
}

fn usage_and_exit(program: &str) -> ! {
    eprintln!(
        "usage: {program} <n_transfers> <output_path> [same|recipients|distinct|bn-add|bn-mul|p256|modexp-failure]"
    );
    std::process::exit(2);
}

/// Deterministic, distinct, valid secp256k1 signer for sender index `i`.
/// Key = 0x01 ‖ 0…0 ‖ big-endian(i): always nonzero and far below the curve order.
fn deterministic_signer(i: u64) -> Signer {
    let mut sk = [0u8; 32];
    sk[0] = 1;
    sk[24..32].copy_from_slice(&i.to_be_bytes());
    LocalSigner::new(SecretKey::from_slice(&sk).expect("valid secret key")).into()
}

fn rich_signer() -> Result<Signer, Box<dyn std::error::Error>> {
    Ok(LocalSigner::new(SecretKey::from_slice(&hex::decode(RICH_PK)?)?).into())
}

/// Distinct recipient address for tx index `i` (fresh account, no funding needed).
fn recipient_for(i: u64) -> Address {
    Address::from_low_u64_be(0xdead_0000_0000u64 + i)
}

/// Runtime of the genesis contract. Compute (1,2)+(1,2) or [2^256-1](1,2).
/// Keep the input in memory and request the exact precompile gas. A failed
/// STATICCALL reverts the transaction, so a successful receipt counts every call.
fn bn_contract(add: bool) -> Bytes {
    let mut code = vec![0x60, 1, 0x5f, 0x52, 0x60, 2, 0x60, 32, 0x52];
    let (address, len, price): (u8, u8, u16) = if add {
        code.extend([0x60, 1, 0x60, 64, 0x52, 0x60, 2, 0x60, 96, 0x52]);
        (6, 128, 150)
    } else {
        code.extend([0x5f, 0x19, 0x60, 64, 0x52]); // NOT(0) at offset 64
        (7, 96, 6000)
    };
    let head = code.len() as u8;
    code.push(0x5b); // JUMPDEST
    // Allow the warm call overhead, loop and EIP-150 gas forwarding.
    let reserve = price + 256 + price / 63;
    code.push(0x61);
    code.extend(reserve.to_be_bytes());
    code.extend([0x5a, 0x10, 0x60, 0, 0x57]); // GAS < reserve => stop
    let stop = code.len() - 2;
    code.extend([0x5f, 0x5f, 0x60, len, 0x5f, 0x60, address, 0x61]);
    code.extend(price.to_be_bytes());
    code.extend([0xfa, 0x60, head, 0x57]); // success => next call
    code.extend([0x5f, 0x5f, 0xfd]); // failed call => REVERT
    code[stop] = code.len() as u8;
    code.extend([0x5b, 0x00]); // STOP
    code.into()
}

/// The transaction gas of the `p256` mode.
const P256_TX_GAS: u64 = 1_000_000;

/// Runtime of the `p256` mode's contract: a valid P256VERIFY input (go-ethereum's
/// `CallP256Verify` vector: hash, r, s, key x, key y) in memory, then calls to
/// `0x100` with the exact price until the gas left cannot pay one more. A call
/// that fails or answers anything but 32 bytes reverts the transaction, so a
/// successful receipt counts every verification.
fn p256_contract() -> Bytes {
    const INPUT: [&str; 5] = [
        "bb5a52f42f9c9261ed4361f59422a1e30036e7c32b270c8807a419feca605023",
        "2ba3a8be6b94d5ec80a6d9d1190a436effe50d85a1eee859b8cc6af9bd5c2e18",
        "4cd60b855d442f5b3c7b11eb6c4e0ae7525fe710fab9aa7c77a67f79e6fadd76",
        "2927b10512bae3eddcfe467828128bad2903269919f7086069c8c4df6c732838",
        "c7787964eaac00e5921fb1498a60f4606766b3d9685001558d1a974e7341513e",
    ];
    let price: u16 = 6900;
    let mut code = Vec::new();
    for (i, word) in INPUT.iter().enumerate() {
        code.push(0x7f); // PUSH32
        code.extend(hex::decode(word).expect("hex"));
        code.extend([0x60, 32 * i as u8, 0x52]); // PUSH1 offset, MSTORE
    }
    let head = code.len() as u8;
    code.push(0x5b); // JUMPDEST
    let reserve = price + 256 + price / 63;
    code.push(0x61);
    code.extend(reserve.to_be_bytes());
    code.extend([0x5a, 0x10, 0x60, 0, 0x57]); // GAS < reserve => stop
    let stop = code.len() - 2;
    // STATICCALL(price, 0x100, 0, 160, 160, 32)
    code.extend([0x60, 32, 0x60, 160, 0x60, 160, 0x5f, 0x61, 0x01, 0x00, 0x61]);
    code.extend(price.to_be_bytes());
    code.push(0xfa);
    // success · RETURNDATASIZE == 32 => next call
    code.extend([0x3d, 0x02, 0x60, 32, 0x14, 0x60, head, 0x57]);
    code.extend([0x5f, 0x5f, 0xfd]); // otherwise REVERT
    code[stop] = code.len() as u8;
    code.extend([0x5b, 0x00]); // STOP
    code.into()
}

/// The review's MODEXP case. Revert the transaction if STATICCALL succeeds,
/// so the receipt root will check the call result when the guest runs.
fn modexp_failure_contract() -> Bytes {
    let mut code = vec![0x7f]; // PUSH32: write the declared base length
    code.extend((U256::one() << 48).to_big_endian());
    code.extend([0x5f, 0x52]); // PUSH0, MSTORE
    code.extend([0x60, 1, 0x60, 96, 0x53]); // one byte of the base
    // STATICCALL to address 5, forwarding 2,000 gas with 97 input bytes.
    code.extend([0x5f, 0x5f, 0x60, 97, 0x5f, 0x60, 5, 0x61, 0x07, 0xd0, 0xfa]);
    let revert = (code.len() + 4) as u8;
    code.extend([0x60, revert, 0x57, 0x00, 0x5b, 0x5f, 0x5f, 0xfd]);
    code.into()
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args();
    let program = args.next().unwrap_or_else(|| "ethrex-fixtures".into());
    let Some(n_transfers) = args.next() else {
        usage_and_exit(&program);
    };
    let Some(out_path) = args.next() else {
        usage_and_exit(&program);
    };
    let mode = match args.next() {
        None => Mode::Same,
        Some(s) => match parse_mode(&s) {
            Some(m) => m,
            None => usage_and_exit(&program),
        },
    };
    if args.next().is_some() {
        usage_and_exit(&program);
    }
    let Ok(n_transfers) = n_transfers.parse::<u64>() else {
        usage_and_exit(&program);
    };

    // --- 1. genesis -> in-memory store -------------------------------------
    let mut genesis: Genesis = serde_json::from_str(GENESIS_JSON)?;

    let stuffed = matches!(mode, Mode::BnAdd | Mode::BnMul);
    if stuffed {
        if n_transfers != 4 {
            return Err("bn-add and bn-mul require four transactions".into());
        }
        genesis.gas_limit = 60_000_000;
        genesis.alloc.insert(
            recipient_for(0),
            GenesisAccount {
                code: bn_contract(mode == Mode::BnAdd),
                nonce: 1,
                balance: U256::zero(),
                storage: Default::default(),
            },
        );
    }

    if mode == Mode::P256 {
        if n_transfers == 0 || n_transfers * P256_TX_GAS > 60_000_000 {
            return Err("p256 takes 1 to 60 transactions of 1 M gas".into());
        }
        genesis.gas_limit = 60_000_000;
        genesis.config.osaka_time = Some(genesis.timestamp);
        genesis.alloc.insert(
            recipient_for(0),
            GenesisAccount {
                code: p256_contract(),
                nonce: 1,
                balance: U256::zero(),
                storage: Default::default(),
            },
        );
    }

    let modexp_failure = mode == Mode::ModexpFailure;
    if modexp_failure {
        if n_transfers != 1 {
            return Err("modexp-failure requires one transaction".into());
        }
        // Reference execution uses Osaka's operand cap to fail the call
        // safely while deriving a successful receipt and the state roots.
        // The guest regression executes the resulting block under Prague.
        genesis.config.osaka_time = Some(genesis.timestamp + 1);
        genesis.alloc.insert(
            recipient_for(0),
            GenesisAccount {
                code: modexp_failure_contract(),
                nonce: 1,
                balance: U256::zero(),
                storage: Default::default(),
            },
        );
    }

    // For `distinct`, fund each synthetic sender in genesis so its tx is valid.
    if mode == Mode::Distinct {
        for i in 0..n_transfers {
            genesis.alloc.insert(
                deterministic_signer(i).address(),
                GenesisAccount {
                    code: Bytes::new(),
                    storage: Default::default(),
                    balance: U256::from(100_000_000_000_000_000_000u128), // 100 ETH
                    nonce: 0,
                },
            );
        }
    }

    let chain_id = genesis.config.chain_id;
    let mut store = Store::new(".ethrex-fixtures-tmp", EngineType::InMemory)?;
    store.add_initial_state(genesis).await?;

    let head_number = store.get_latest_block_number().await?;
    let head = store
        .get_block_header(head_number)?
        .ok_or("missing genesis header")?;
    let parent_hash = head.hash();
    let parent_ts = head.timestamp;

    let blockchain = Blockchain::new(store.clone(), BlockchainOptions::default());

    // --- 2. build + sign N transfers, push to the mempool ------------------
    // `same`:       rich sender, nonce 0..N, fixed recipient.
    // `recipients`: rich sender, nonce 0..N, distinct recipient per tx.
    // `distinct`:   distinct sender per tx (nonce 0), distinct recipient per tx.
    for i in 0..n_transfers {
        // `distinct` senders all use nonce 0 with otherwise-identical fees, so the
        // payload builder would tie-break block order by the mempool's wall-clock
        // insertion time (and hash-map iteration order) — nondeterministic. A unique
        // per-index tip makes the order a strict function of `i` (tip descending),
        // so the output bytes are reproducible regardless of timing/platform. `same`
        // and `recipients` keep the constant tip (single sender, nonce-ordered), so
        // the committed same-mode fixtures' checksums are unaffected.
        let (signer, nonce, recipient, priority_fee) = match mode {
            Mode::Same => (
                rich_signer()?,
                i,
                Address::from_low_u64_be(0xdead_beef),
                1_000_000_000u64,
            ),
            Mode::BnAdd | Mode::BnMul | Mode::P256 | Mode::ModexpFailure => {
                (rich_signer()?, i, recipient_for(0), 1_000_000_000u64)
            }
            Mode::Recipients => (rich_signer()?, i, recipient_for(i), 1_000_000_000u64),
            Mode::Distinct => (
                deterministic_signer(i),
                0,
                recipient_for(i),
                1_000_000_000u64 + i,
            ),
        };
        let mut tx = Transaction::EIP1559Transaction(EIP1559Transaction {
            chain_id,
            nonce,
            max_priority_fee_per_gas: priority_fee,
            max_fee_per_gas: 100_000_000_000,
            gas_limit: match mode {
                Mode::BnAdd | Mode::BnMul => 15_000_000,
                Mode::P256 => P256_TX_GAS,
                Mode::ModexpFailure => 100_000,
                _ => 21_000,
            },
            to: TxKind::Call(recipient),
            value: U256::from(u64::from(!modexp_failure && mode != Mode::P256)),
            data: Bytes::new(),
            access_list: vec![],
            ..Default::default()
        });
        tx.sign_inplace(&signer).await?;
        blockchain.add_transaction_to_pool(tx).await?;
    }

    // --- 3. produce the block (fills + executes mempool txs) ---------------
    let payload_args = BuildPayloadArgs {
        parent: parent_hash,
        timestamp: parent_ts + 12,
        fee_recipient: Address::zero(),
        random: H256::zero(),
        withdrawals: Some(vec![]),
        beacon_root: Some(H256::zero()),
        slot_number: None,
        version: 3,
        elasticity_multiplier: ELASTICITY_MULTIPLIER,
        gas_ceil: 60_000_000,
    };
    let skeleton = create_payload(&payload_args, &store, Bytes::new())?;
    let result = blockchain.build_payload(skeleton)?;
    let block = result.payload;
    if stuffed {
        println!(
            "block gas used {} of {}",
            block.header.gas_used, block.header.gas_limit
        );
        assert_eq!(block.header.gas_limit, 60_000_000);
        assert!(block.header.gas_used > 59_970_000);
        assert!(result.receipts.iter().all(|r| r.succeeded));
    }
    if mode == Mode::P256 {
        let calls = (block.header.gas_used - 21_000 * n_transfers) / 6_900;
        println!(
            "block gas used {} of {}; about {calls} P256VERIFY calls",
            block.header.gas_used, block.header.gas_limit
        );
        assert!(block.header.gas_used > n_transfers * (P256_TX_GAS - 8_000));
        assert!(result.receipts.iter().all(|r| r.succeeded));
    }
    if modexp_failure {
        assert_eq!(result.receipts.len(), 1);
        assert!(result.receipts[0].succeeded, "the MODEXP call must fail");
        println!(
            "MODEXP reference: failed call, successful receipt, gas {}",
            block.header.gas_used
        );
    }
    let included = block.body.transactions.len();
    assert_eq!(
        included as u64, n_transfers,
        "only {included}/{n_transfers} transactions made it into the block \
         (check gas limit / account balance / nonces)"
    );

    // --- 4. stateless witness -> ProgramInput -> rkyv ----------------------
    let witness = blockchain
        .generate_witness_for_blocks(std::slice::from_ref(&block))
        .await?;
    let mut program_input = ProgramInput::new(vec![block], witness);
    if modexp_failure {
        program_input.execution_witness.chain_config.osaka_time = None;
    }
    let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&program_input)?;
    std::fs::write(&out_path, &bytes)?;

    let mode_label = match mode {
        Mode::BnAdd => "BN254 add",
        Mode::BnMul => "BN254 mul",
        Mode::P256 => "P256VERIFY",
        Mode::ModexpFailure => "failed MODEXP call",
        Mode::Same => "1 sender -> 1 recipient",
        Mode::Recipients => "1 sender -> N recipients",
        Mode::Distinct => "N senders -> N recipients",
    };
    println!(
        "wrote {out_path} ({} bytes): block #{} with {included}/{n_transfers} transfer(s) [{mode_label}]",
        bytes.len(),
        head_number + 1,
    );
    Ok(())
}
