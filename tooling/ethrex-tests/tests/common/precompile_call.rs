//! Run a precompile with the same fork and gas semantics as the RV64 test guest.
use ethrex_common::types::Fork;
use ethrex_common::{Address, Bytes};
use ethrex_crypto::Crypto;
use ethrex_levm::errors::VMError;
use ethrex_levm::precompiles::execute_precompile;

/// The fork the vectors run under. Mainnet runs Osaka; the KZG and BLS12-381
/// precompiles and their gas are the same from Prague (Cancun for KZG) on.
pub const FORK: Fork = Fork::Osaka;

/// What a precompile call did, the way consensus sees it: the output and the gas
/// it charged, or an exceptional halt (the call fails and its gas is gone; which
/// error it was does not matter), or an internal error (the block aborts).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    Success { output: Vec<u8>, gas: u64 },
    Halt,
    Internal(String),
}

/// The precompile at `0x00…00<address>` on `input`, under [`FORK`].
pub fn call(address: u8, input: &[u8], crypto: &dyn Crypto) -> Outcome {
    call_with_gas(address, input, crypto, 1 << 40)
}

pub fn call_with_gas(address: u8, input: &[u8], crypto: &dyn Crypto, start_gas: u64) -> Outcome {
    let mut gas = start_gas;
    let mut bytes = [0u8; 20];
    bytes[19] = address;
    let result = execute_precompile(
        Address::from(bytes),
        &Bytes::copy_from_slice(input),
        &mut gas,
        FORK,
        None,
        crypto,
        None,
    );
    match result {
        Ok(output) => Outcome::Success {
            output: output.to_vec(),
            gas: start_gas - gas,
        },
        Err(VMError::ExceptionalHalt(_)) => Outcome::Halt,
        Err(error) => Outcome::Internal(format!("{error:?}")),
    }
}
