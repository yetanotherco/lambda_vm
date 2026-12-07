//! MODEXP before Osaka charges its gas before it sizes an operand: a call
//! that declares a 2^48-byte base fails, and the block goes on, in the guest.
//!
//! The fixture (`ethrex-fixtures 1 <path> modexp-failure`) is one transaction
//! to a contract that STATICCALLs address 5 with 2,000 gas and 97 bytes of
//! input declaring a 2^48-byte base, and reverts if that call succeeds. The
//! reference block was built under Osaka rules (whose 1,024-byte operand cap
//! fails the call before any sizing) and the input's configuration then
//! leaves Osaka out, so the guest judges it under Prague, where no cap
//! applies. The guest checks the header's receipts and state roots, so an
//! accepted block means the call failed, used its 2,000 gas, and the
//! transaction succeeded. Before the fix, the precompile zero-padded the base
//! to 2^48 bytes first and the guest died on the allocation.
//!
//! The native reference is not run: it is ethrex's pinned release, which
//! still has the allocation.

use std::fs;

use ethrex::chain_config::chain_config_hash;
use ethrex_common::types::Fork;
use ethrex_guest_program::{crypto::NativeCrypto, l1::ProgramInput};
use executor::{
    elf::Elf,
    ethrex_output::{ChainConfigHash, EthrexOutput},
    vm::execution::Executor,
};
use rkyv::rancor::Error;

const ELF: &str = "../../executor/program_artifacts/rust/ethrex.elf";
const FIXTURE: &str = "../../executor/tests/ethrex_pre_osaka_modexp.bin";

#[test]
fn pre_osaka_modexp_with_a_huge_base_fails_the_call_not_the_guest() {
    let elf = Elf::load(&fs::read(ELF).unwrap()).unwrap();
    let bytes = fs::read(FIXTURE).unwrap();
    let input = rkyv::from_bytes::<ProgramInput, Error>(&bytes).unwrap();
    let config = &input.execution_witness.chain_config;
    let block = &input.blocks[0];
    assert_eq!(input.blocks.len(), 1);
    assert_eq!(config.get_fork(block.header.timestamp), Fork::Prague);
    assert_eq!(config.osaka_time, None);
    assert_eq!(block.body.transactions.len(), 1);
    let expected_config = ChainConfigHash(chain_config_hash(config, &NativeCrypto));

    let mut executor = Executor::new(&elf, bytes.clone()).unwrap();
    while executor.resume().unwrap().is_some() {}
    let output = EthrexOutput::decode(&executor.finish().unwrap().memory_values).unwrap();
    assert_eq!(output.final_state_hash, block.header.state_root.0);
    assert_eq!(output.last_block_hash, block.header.hash().0);
    assert_eq!(output.transaction_count[31], 1);
    assert_eq!(output.chain_config_hash, expected_config);
}
