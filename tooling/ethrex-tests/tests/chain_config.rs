use std::{fs, sync::Arc};

use ethrex::chain_config::chain_config_hash;
use ethrex_common::types::ChainConfig;
use ethrex_config::networks::Network;
use ethrex_guest_program::{
    crypto::NativeCrypto,
    l1::{ProgramInput, execution_program},
};
use executor::{
    elf::Elf,
    ethrex_output::{ChainConfigHash, EthrexOutput, KNOWN_CHAINS},
    vm::{execution::Executor, instruction::execution::ExecutionError},
};
use rkyv::rancor::Error;

const ELF: &str = "../../executor/program_artifacts/rust/ethrex.elf";
const FIXTURES: &str = "../../executor/tests";

#[test]
fn known_chain_config_hashes_match_ethrex_genesis() {
    for (id, name, expected) in KNOWN_CHAINS {
        let config = Network::from(name).get_genesis().unwrap().config;
        assert_eq!(config.chain_id, id, "{name}");
        let actual = ChainConfigHash(chain_config_hash(&config, &NativeCrypto));
        assert_eq!(actual, expected, "{name}: {actual}");
    }
}

/// Every field of the configuration enters the hash: one change to any one
/// of them (each activation set, cleared or moved, each flag, the terminal
/// difficulty, each blob schedule's three values, the deposit contract, the
/// chain ID) gives another hash, and no two changes give the same one.
#[test]
fn every_chain_config_field_moves_the_hash() {
    use ethrex_common::types::ForkBlobSchedule;
    let base = Network::from("mainnet").get_genesis().unwrap().config;
    let hash = |c: &ChainConfig| chain_config_hash(c, &NativeCrypto);
    let mut seen = std::collections::HashMap::new();
    seen.insert(hash(&base), "mainnet".to_string());
    let mut check = |name: String, mutate: &dyn Fn(&mut ChainConfig)| {
        let mut c = base;
        mutate(&mut c);
        assert_ne!(c, base, "{name} changes nothing");
        if let Some(earlier) = seen.insert(hash(&c), name.clone()) {
            panic!("{name} gives the hash of {earlier}");
        }
    };
    type Activation = fn(&mut ChainConfig) -> &mut Option<u64>;
    let activations: [(&str, Activation); 28] = [
        ("homestead", |c| &mut c.homestead_block),
        ("dao_fork", |c| &mut c.dao_fork_block),
        ("eip150", |c| &mut c.eip150_block),
        ("eip155", |c| &mut c.eip155_block),
        ("eip158", |c| &mut c.eip158_block),
        ("byzantium", |c| &mut c.byzantium_block),
        ("constantinople", |c| &mut c.constantinople_block),
        ("petersburg", |c| &mut c.petersburg_block),
        ("istanbul", |c| &mut c.istanbul_block),
        ("muir_glacier", |c| &mut c.muir_glacier_block),
        ("berlin", |c| &mut c.berlin_block),
        ("london", |c| &mut c.london_block),
        ("arrow_glacier", |c| &mut c.arrow_glacier_block),
        ("gray_glacier", |c| &mut c.gray_glacier_block),
        ("merge_netsplit", |c| &mut c.merge_netsplit_block),
        ("shanghai", |c| &mut c.shanghai_time),
        ("cancun", |c| &mut c.cancun_time),
        ("prague", |c| &mut c.prague_time),
        ("verkle", |c| &mut c.verkle_time),
        ("osaka", |c| &mut c.osaka_time),
        ("bpo1", |c| &mut c.bpo1_time),
        ("bpo2", |c| &mut c.bpo2_time),
        ("bpo3", |c| &mut c.bpo3_time),
        ("bpo4", |c| &mut c.bpo4_time),
        ("bpo5", |c| &mut c.bpo5_time),
        ("amsterdam", |c| &mut c.amsterdam_time),
        ("hegota", |c| &mut c.hegota_time),
        ("lstar", |c| &mut c.lstar_time),
    ];
    for (name, field) in activations {
        let mut probe = base;
        match *field(&mut probe) {
            Some(at) => {
                check(format!("{name} never"), &|c| *field(c) = None);
                check(format!("{name} one later"), &|c| *field(c) = Some(at + 1));
            }
            None => {
                check(format!("{name} at 0"), &|c| *field(c) = Some(0));
                check(format!("{name} at 1"), &|c| *field(c) = Some(1));
            }
        }
    }
    check("dao_fork_support".into(), &|c| c.dao_fork_support ^= true);
    check("terminal difficulty none".into(), &|c| {
        c.terminal_total_difficulty = None
    });
    check("terminal difficulty + 1".into(), &|c| {
        c.terminal_total_difficulty = c.terminal_total_difficulty.map(|t| t + 1)
    });
    check("terminal_total_difficulty_passed".into(), &|c| {
        c.terminal_total_difficulty_passed ^= true
    });
    check("deposit contract".into(), &|c| {
        c.deposit_contract_address.0[19] ^= 1;
    });
    check("enable_verkle_at_genesis".into(), &|c| {
        c.enable_verkle_at_genesis ^= true
    });
    check("chain ID".into(), &|c| c.chain_id += 1);
    type Schedule = fn(&mut ChainConfig) -> &mut ForkBlobSchedule;
    let schedules: [(&str, Schedule); 5] = [
        ("cancun", |c| &mut c.blob_schedule.cancun),
        ("prague", |c| &mut c.blob_schedule.prague),
        ("osaka", |c| &mut c.blob_schedule.osaka),
        ("bpo1", |c| &mut c.blob_schedule.bpo1),
        ("bpo2", |c| &mut c.blob_schedule.bpo2),
    ];
    for (name, field) in schedules {
        check(format!("{name} schedule fraction"), &|c| {
            field(c).base_fee_update_fraction += 1
        });
        check(format!("{name} schedule max"), &|c| field(c).max += 1);
        check(format!("{name} schedule target"), &|c| field(c).target += 1);
    }
    type Optional = fn(&mut ChainConfig) -> &mut Option<ForkBlobSchedule>;
    let optional: [(&str, Optional); 4] = [
        ("bpo3", |c| &mut c.blob_schedule.bpo3),
        ("bpo4", |c| &mut c.blob_schedule.bpo4),
        ("bpo5", |c| &mut c.blob_schedule.bpo5),
        ("amsterdam", |c| &mut c.blob_schedule.amsterdam),
    ];
    for (name, field) in optional {
        let mut probe = base;
        assert!(field(&mut probe).is_none(), "{name}: mainnet ships none");
        let schedule = base.blob_schedule.bpo2;
        check(format!("{name} schedule set"), &|c| {
            *field(c) = Some(schedule)
        });
        check(format!("{name} schedule set, other max"), &|c| {
            *field(c) = Some(ForkBlobSchedule {
                max: schedule.max + 1,
                ..schedule
            })
        });
    }
    // 28 activations twice, three flags, two difficulties, the deposit
    // contract, the chain ID, 15 schedule values, four optional schedules
    // twice, and mainnet's own.
    assert_eq!(seen.len(), 56 + 3 + 2 + 1 + 1 + 15 + 8 + 1);
}

fn native(input: ProgramInput) -> Result<Vec<u8>, String> {
    let hash = chain_config_hash(&input.execution_witness.chain_config, &NativeCrypto);
    let mut output = execution_program(input, Arc::new(NativeCrypto))
        .map_err(|error| format!("{error:?}"))?
        .encode();
    output.extend_from_slice(&hash);
    Ok(output)
}

fn guest(elf: &Elf, input: Vec<u8>) -> Result<Vec<u8>, String> {
    use executor::vm::execution::ExecutorError;
    let mut executor = Executor::new(elf, input).unwrap();
    loop {
        match executor.resume() {
            Ok(Some(_)) => {}
            Ok(None) => return Ok(executor.finish().unwrap().memory_values),
            Err(ExecutorError::ExecutionError(ExecutionError::Panic(message))) => {
                assert!(
                    message.contains("called `Result::unwrap()` on an `Err` value"),
                    "{message}"
                );
                return Err(message);
            }
            Err(error) => panic!("unexpected guest execution error: {error:?}"),
        }
    }
}

fn check_mutations(fixture: &str) {
    let elf = Elf::load(&fs::read(ELF).unwrap()).unwrap();
    let input = fs::read(format!("{FIXTURES}/{fixture}")).unwrap();
    let original = rkyv::from_bytes::<ProgramInput, Error>(&input).unwrap();
    let config = original.execution_witness.chain_config;
    let honest = native(original.clone()).unwrap();
    assert_eq!(guest(&elf, input).unwrap(), honest, "{fixture}");
    let expected_hash = ChainConfigHash(chain_config_hash(&config, &NativeCrypto));
    // A real network's block is converted under ethrex's own configuration
    // for it, so its honest proof passes the verifier's network table.
    if let Some((_, name, known)) = KNOWN_CHAINS.iter().find(|c| c.0 == config.chain_id) {
        assert_eq!(expected_hash, *known, "{fixture}: {name}'s configuration");
    }
    assert_eq!(
        EthrexOutput::decode(&honest).unwrap().chain_config_hash,
        expected_hash
    );

    type Mutation = (&'static str, fn(&mut ChainConfig));
    let mutations: &[Mutation] = &[
        ("Osaka never", |c| c.osaka_time = None),
        ("Osaka and Prague never", |c| {
            c.osaka_time = None;
            c.prague_time = None;
        }),
        ("Osaka, Prague and Cancun never", |c| {
            c.osaka_time = None;
            c.prague_time = None;
            c.cancun_time = None;
        }),
        ("Amsterdam at genesis", |c| c.amsterdam_time = Some(0)),
        ("BPO1 through BPO5 at genesis", |c| {
            c.bpo1_time = Some(0);
            c.bpo2_time = Some(0);
            c.bpo3_time = Some(0);
            c.bpo4_time = Some(0);
            c.bpo5_time = Some(0);
        }),
        ("changed blob schedule", |c| {
            c.blob_schedule.prague.target ^= 1
        }),
        ("changed deposit contract", |c| {
            c.deposit_contract_address = [0x77; 20].into()
        }),
        ("changed terminal difficulty", |c| {
            c.terminal_total_difficulty = Some(12_345)
        }),
        ("changed chain ID", |c| c.chain_id ^= 1),
    ];
    for (name, mutate) in mutations {
        let mut changed = original.clone();
        let changed_config = &mut changed.execution_witness.chain_config;
        mutate(changed_config);
        if *changed_config == config {
            continue;
        }
        let bytes = rkyv::to_bytes::<Error>(&changed).unwrap().to_vec();
        let context = format!("{fixture}, {name}");
        match (native(changed), guest(&elf, bytes)) {
            (Ok(host), Ok(vm)) => {
                assert_eq!(host, vm, "{context}");
                assert_ne!(host, honest, "{context}");
                assert_ne!(host[160..], honest[160..], "{context}");
            }
            (Err(_), Err(_)) => {}
            (host, vm) => panic!("{context}: native {host:?}, guest {vm:?}"),
        }
        println!("{context}: rejected or distinct commitment");
    }
}

#[test]
fn committed_fixtures_bind_chain_config_native_and_guest() {
    for fixture in [
        "ethrex_empty_block.bin",
        "ethrex_simple_tx.bin",
        "ethrex_10_transfers.bin",
        "ethrex_bench_4.bin",
    ] {
        check_mutations(fixture);
    }
}

/// Named under `test_ethrex_real_block` so the offline gate's
/// `--skip test_ethrex_real_block` (no fixture there) and `make test-ethrex`'s
/// `--skip test_ethrex_real_block_vm` (no guest runs of the real block) both
/// leave it out; run it by name after `make ethrex-real-block-fixture`.
#[test]
#[ignore = "requires the downloaded mainnet fixture and executes it under each changed configuration"]
fn test_ethrex_real_block_vm_binds_chain_config() {
    check_mutations("ethrex_mainnet_25368371.bin");
}
