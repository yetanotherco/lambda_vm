//! Mainnet block execution with the block prover's fast word-history interpreter.

use ethrex_guest_program::crypto::NativeCrypto;
use ethrex_guest_program::l1::{ProgramInput, execution_program};
use executor::elf::{Elf, SymbolTable};
use executor::vm::engine::{Engine, EngineKind};
use rkyv::rancor::Error;
use sha2::{Digest, Sha256};
use std::path::Path;
use std::sync::Arc;

const ELF_PATH: &str = "../../executor/program_artifacts/rust/ethrex.elf";

#[test]
#[ignore = "requires KZG_BLOCK_FIXTURES to point to the mainnet witnesses"]
fn test_ethrex_real_block_vm_kzg() {
    let fixtures = std::env::var_os("KZG_BLOCK_FIXTURES").expect("KZG_BLOCK_FIXTURES");
    let elf = std::fs::read(ELF_PATH).unwrap();
    let program = Elf::load(&elf).unwrap();
    let symbols = SymbolTable::parse(&elf);

    for (number, fixture, fixture_sha, hash, calls) in [
        (
            25370300,
            "ethrex_mainnet_25370300_9ca2f33b.bin",
            "9ca2f33baf7b1bbee7ade96976aee8a1425c020c90b9e43d532836fe742b62dc",
            "fce53c30a2dcd51ffef4a760afbbc71f6b2f0848e23a8978d9851730535206d4",
            1,
        ),
        (
            25435100,
            "ethrex_mainnet_25435100_d426c58f.bin",
            "d426c58f3a7cc8b8d431f7f3dc1783e30c43e4778a034f60b48e527eb3faf4ab",
            "26ffd7e9e1eeb740dd061f1b4493df271c6b0d0a5322475fdbdf6a64d615880b",
            4,
        ),
    ] {
        let input = std::fs::read(Path::new(&fixtures).join(fixture)).unwrap();
        assert_eq!(format!("{:x}", Sha256::digest(&input)), fixture_sha);
        let native = execution_program(
            rkyv::from_bytes::<ProgramInput, Error>(&input).unwrap(),
            Arc::new(NativeCrypto),
        )
        .unwrap();
        assert_eq!(format!("{:x}", native.last_block_hash), hash);

        let mut executor = Engine::new(EngineKind::Fast, &program, input).unwrap();
        executor.enable_word_history().unwrap();
        let mut cycles = 0;
        let mut entry = None;
        let mut frame = None;
        let mut costs = Vec::new();
        while let Some((logs, _)) = executor.resume_word_history(1 << 20).unwrap() {
            for (i, log) in logs.iter().enumerate() {
                let cycle = cycles + i;
                if let Some((return_pc, start)) = frame {
                    if log.next_pc == return_pc {
                        costs.push(cycle - start);
                        frame = None;
                    }
                } else if log.next_pc != log.current_pc + 4 && log.dst_val == log.current_pc + 4 {
                    // Count from the instruction after the call to the return,
                    // including callees and excluding the EVM wrapper.
                    let is_entry = match entry {
                        Some(pc) => log.next_pc == pc,
                        None => symbols.lookup(log.next_pc).is_some_and(|f| {
                            f.address == log.next_pc
                                && f.name.contains("lambda_vm_ethrex_crypto")
                                && f.name.contains("verify_kzg_proof")
                        }),
                    };
                    if is_entry {
                        entry = Some(log.next_pc);
                        frame = Some((log.dst_val, cycle));
                    }
                }
            }
            cycles += logs.len();
        }
        let output = executor.finish().unwrap().memory_values;
        assert_eq!(output, native.encode(), "block {number} public output");
        assert!(frame.is_none(), "block {number} unfinished KZG call");
        assert_eq!(costs.len(), calls, "block {number} KZG call count");
        println!("KZG BLOCK {number}: {hash}, {cycles} cycles, KZG provider cycles {costs:?}");
    }
}
