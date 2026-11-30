//! Runs EVM precompile calls the way the ethrex block guest runs them: ethrex's
//! precompile entry (`ethrex_levm::precompiles::execute_precompile`, under Osaka)
//! with the block guest's crypto provider (`LambdaVmEcsmCrypto`). For the KZG point
//! evaluation (`0x0a`) and BLS12-381 (`0x0b`-`0x11`) precompiles, which the provider
//! computes in software (`tooling/ethrex-tests/tests/kzg_bls.rs` feeds the vectors).
//!
//! The private input is a list of calls, each `address u8 ‖ len u32 ‖ input`
//! (little-endian length). The public output is a record a call: `status u8 ‖
//! gas u64 ‖ len u32 ‖ output`, with status 0 for success (the gas charged and the
//! output), 1 for an exceptional halt and 2 for any other error (gas and length 0).

use ethrex_common::types::Fork;
use ethrex_common::{Address, Bytes};
use ethrex_levm::errors::VMError;
use ethrex_levm::precompiles::execute_precompile;
use lambda_vm_ethrex_crypto::LambdaVmEcsmCrypto;
use lambda_vm_syscalls::syscalls;

/// The gas each call starts with: far above any vector's charge.
const START_GAS: u64 = 1 << 40;

pub fn main() {
    let mut input = syscalls::get_private_input_slice();
    let mut output = Vec::new();
    while let Some((&address, rest)) = input.split_first() {
        let (len, rest) = rest.split_at(4);
        let len = u32::from_le_bytes(len.try_into().unwrap()) as usize;
        let (calldata, rest) = rest.split_at(len);
        input = rest;

        let mut bytes = [0u8; 20];
        bytes[19] = address;
        let mut gas = START_GAS;
        let result = execute_precompile(
            Address::from(bytes),
            &Bytes::copy_from_slice(calldata),
            &mut gas,
            Fork::Osaka,
            None,
            &LambdaVmEcsmCrypto,
            None,
        );
        match result {
            Ok(out) => {
                output.push(0);
                output.extend_from_slice(&(START_GAS - gas).to_le_bytes());
                output.extend_from_slice(&(out.len() as u32).to_le_bytes());
                output.extend_from_slice(&out);
            }
            Err(error) => {
                output.push(match error {
                    VMError::ExceptionalHalt(_) => 1,
                    _ => 2,
                });
                output.extend_from_slice(&[0u8; 12]);
            }
        }
    }
    syscalls::commit(&output);
}
