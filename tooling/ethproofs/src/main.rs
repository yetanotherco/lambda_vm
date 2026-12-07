//! `ethproofs-client`: prove one Ethereum block and print (default) or post
//! its EthProofs submissions.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{ArgGroup, Parser, Subcommand};
use ethproofs_client::client::{DryRun, Http, Sink};
use ethproofs_client::payload::{CreateCluster, DeploymentType};
use ethproofs_client::pipeline::{BlockJob, Tools, Witness, run_block};

/// The API key's environment variable. Never a flag (shell history) and
/// never a file in the tree.
const API_KEY_ENV: &str = "ETHPROOFS_API_KEY";

#[derive(Parser)]
#[command(about = "Prove an Ethereum block with lambda-vm and build its EthProofs submissions")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Prove one block: queued, witness, input, proving, proof, cycles,
    /// local verify, proved. Prints the bodies unless `--submit` is given.
    #[command(group(ArgGroup::new("witness").required(true).args(["cache", "rpc_url"])))]
    ProveBlock {
        /// The block number
        #[arg(long)]
        block: u64,
        /// The EthProofs cluster id (the index `POST /clusters` returned)
        #[arg(long)]
        cluster_id: u64,
        /// The trusted ethrex guest ELF
        #[arg(long)]
        elf: PathBuf,
        /// The lambda-vm `cli` binary
        #[arg(long)]
        cli: PathBuf,
        /// The `ethrex-block-converter` binary
        #[arg(long)]
        converter: PathBuf,
        /// An ethrex-replay cache JSON for this block (no network access)
        #[arg(long)]
        cache: Option<PathBuf>,
        /// Fetch the witness with ethrex-replay from this RPC URL
        #[arg(long, env = "ETHPROOFS_RPC_URL", hide_env_values = true)]
        rpc_url: Option<String>,
        /// The ethrex-replay binary (with `--rpc-url`)
        #[arg(long, requires = "rpc_url")]
        replay: Option<PathBuf>,
        /// The network the RPC serves (names the cache file)
        #[arg(long, default_value = "mainnet")]
        network: String,
        /// Working directory for the input, proof, logs and bodies
        #[arg(long)]
        work_dir: PathBuf,
        /// `cli prove --compression`. The default, 4, keeps files under
        /// 300 KiB (about 266 KB median, 294 KB large block)
        #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u8).range(1..=4))]
        compression: u8,
        /// Refuse a block whose number is not a multiple of this (EthProofs'
        /// single-GPU clusters prove one block in 100)
        #[arg(long, default_value_t = 100, value_parser = clap::value_parser!(u64).range(1..))]
        block_modulus: u64,
        /// Skip `cli verify` before posting (not recommended)
        #[arg(long)]
        no_verify: bool,
        /// Post the bodies to `--base-url` with the key from ETHPROOFS_API_KEY
        #[arg(long, requires = "base_url")]
        submit: bool,
        /// The API base URL, e.g. https://<host>/api/v0
        #[arg(long)]
        base_url: Option<String>,
    },
    /// Print the `POST /clusters` body for registering a cluster
    ClusterPayload {
        #[arg(long)]
        name: String,
        #[arg(long)]
        zkvm_version_id: u64,
        #[arg(long, default_value_t = 1)]
        num_gpus: u64,
        #[arg(long)]
        hardware: Option<String>,
        #[arg(long, value_enum, default_value = "on-prem")]
        deployment_type: DeploymentType,
    },
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("ethproofs-client: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> Result<(), String> {
    match cli.command {
        Command::ClusterPayload {
            name,
            zkvm_version_id,
            num_gpus,
            hardware,
            deployment_type,
        } => {
            let body = CreateCluster {
                name,
                zkvm_version_id,
                num_gpus,
                hardware_description: hardware,
                deployment_type,
            };
            body.validate()?;
            println!(
                "DRY RUN POST /clusters {}",
                serde_json::to_string(&body).map_err(|e| e.to_string())?
            );
            Ok(())
        }
        Command::ProveBlock {
            block,
            cluster_id,
            elf,
            cli,
            converter,
            cache,
            rpc_url,
            replay,
            network,
            work_dir,
            compression,
            block_modulus,
            no_verify,
            submit,
            base_url,
        } => {
            if block % block_modulus != 0 {
                return Err(format!(
                    "block {block} is not a multiple of {block_modulus} (pass --block-modulus 1 to prove it anyway)"
                ));
            }
            let witness = match (cache, rpc_url) {
                (Some(path), _) => Witness::Cache(path),
                (None, Some(url)) => Witness::Rpc { url, network },
                (None, None) => return Err("give --cache or --rpc-url".into()),
            };
            let job = BlockJob {
                block_number: block,
                cluster_id,
                elf,
                witness,
                work_dir,
                compression,
                verify: !no_verify,
            };
            let tools = Tools {
                cli,
                converter,
                replay,
            };
            let mut sink: Box<dyn Sink> = if submit {
                let key = std::env::var(API_KEY_ENV)
                    .map_err(|_| format!("--submit needs the API key in {API_KEY_ENV}"))?;
                let url = base_url.ok_or("--submit needs --base-url")?;
                Box::new(Http::new(&url, key)?)
            } else {
                Box::new(DryRun::new(std::io::stdout()))
            };
            let mut log = std::io::stderr();
            let report = run_block(&job, &tools, sink.as_mut(), &mut log)?;
            println!(
                "ETHPROOFS RESULT: block {} · proving_time {} ms · cycles {} · proof {} B · {} · {}",
                report.block_number,
                report.proving_time_ms,
                report.cycles.map_or("n/a".into(), |c| c.to_string()),
                report.proof_bytes,
                report.verifier_id,
                if submit { "submitted" } else { "dry run" },
            );
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The owner's submission defaults: compression profile 4 and one block in 100.
    #[test]
    fn submission_defaults_are_profile_4_and_one_block_in_100() {
        let cli = Cli::try_parse_from([
            "ethproofs-client",
            "prove-block",
            "--block",
            "100",
            "--cluster-id",
            "1",
            "--elf",
            "e",
            "--cli",
            "c",
            "--converter",
            "v",
            "--cache",
            "x.json",
            "--work-dir",
            "w",
        ])
        .unwrap();
        let Command::ProveBlock {
            compression,
            block_modulus,
            submit,
            ..
        } = cli.command
        else {
            panic!("not prove-block");
        };
        assert_eq!(compression, 4);
        assert_eq!(block_modulus, 100);
        assert!(!submit, "the default is a dry run");
    }
}
