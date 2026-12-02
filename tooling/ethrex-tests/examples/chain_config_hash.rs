//! Prints the chain configuration hash the ethrex guest commits for a chain:
//! the value to pass as `verify-block --chain-config-hash` (or to the library
//! entries' `chain_config_hash`) for a chain outside the verifier's table of
//! public networks.
//!
//! ```text
//! cd tooling/ethrex-tests
//! cargo run --release --example chain_config_hash -- <genesis.json | mainnet | sepolia | hoodi>
//! ```
//!
//! The argument is read the way an ethrex node reads `--network`
//! (`ethrex_config::networks::Network`): a public network's name, or the path
//! of a genesis file, parsed with ethrex's own deserializer, so every field a
//! file leaves out takes the default the guest executes with. The hash is the
//! guest's own encoder (`ethrex::chain_config::chain_config_hash`) over the
//! parsed configuration.
//!
//! Compute it from a genesis file you trust, never from a proof: a proof
//! carries the hash of whatever configuration its prover chose.

use ethrex::chain_config::chain_config_hash;
use ethrex_config::networks::Network;
use ethrex_guest_program::crypto::NativeCrypto;
use executor::ethrex_output::{ChainConfigHash, KNOWN_CHAINS};

fn main() -> std::process::ExitCode {
    let mut args = std::env::args().skip(1);
    let (Some(network), None) = (args.next(), args.next()) else {
        eprintln!("usage: chain_config_hash <genesis.json | mainnet | sepolia | hoodi>");
        return std::process::ExitCode::from(2);
    };
    let config = match Network::from(network.as_str()).get_genesis() {
        Ok(genesis) => genesis.config,
        Err(error) => {
            eprintln!("cannot read the genesis of {network}: {error}");
            return std::process::ExitCode::FAILURE;
        }
    };
    let hash = ChainConfigHash(chain_config_hash(&config, &NativeCrypto));
    println!("chain ID: {}", config.chain_id);
    println!("chain configuration hash: {hash}");
    if let Some(&(_, name, canonical)) = KNOWN_CHAINS.iter().find(|c| c.0 == config.chain_id) {
        if hash == canonical {
            println!("this is {name}'s configuration, which the verifier already knows");
        } else {
            println!(
                "chain ID {} is {name}'s, whose configuration the verifier fixes to {canonical}: \
                 a block judged under this configuration is refused",
                config.chain_id
            );
        }
    }
    std::process::ExitCode::SUCCESS
}
