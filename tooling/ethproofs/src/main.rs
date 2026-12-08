mod follow;

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Mutex;
use std::time::Duration;

use clap::{Parser, Subcommand};
use ethproofs_client::client::{DryRun, Http, Sink};
use ethproofs_client::payload::{CreateCluster, DeploymentType};
use ethproofs_client::pipeline::{BlockJob, Tools, Witness, run_block, run_block_resident};
use ethproofs_client::resident::ResidentProver;
use url::Url;

#[derive(Parser)]
#[command(about = "Follow Ethereum heads and prove blocks with Lambda VM on one GPU")]
#[command(subcommand_negates_reqs = true)]
struct Cli {
    /// Prove this block once, regardless of the follow modulus
    #[arg(long)]
    block: Option<u64>,
    /// HTTP RPC for Ethereum mainnet, with debug_executionWitness
    #[arg(
        long = "rpc.http-url",
        env = "ETHPROOFS_RPC_URL",
        hide_env_values = true,
        default_value = "http://localhost:8545"
    )]
    http_url: String,
    /// WebSocket RPC for newHeads, otherwise poll HTTP
    #[arg(long = "rpc.ws-url", conflicts_with = "block")]
    ws_url: Option<String>,
    /// Follow blocks whose number is a multiple of this value
    #[arg(long = "input.block-modulus", default_value_t = 100, value_parser = clap::value_parser!(u64).range(1..))]
    block_modulus: u64,
    /// Trusted ethrex GP2 guest ELF
    #[arg(long, required = true)]
    guest: Option<PathBuf>,
    /// Lambda VM CUDA cli binary
    #[arg(long, required = true)]
    cli: Option<PathBuf>,
    /// Mainnet cache-to-GP2 input converter
    #[arg(long, default_value = "gp2-input")]
    converter: PathBuf,
    /// ethrex-replay binary used to fetch the witness
    #[arg(long, default_value = "ethrex-replay")]
    replay: PathBuf,
    /// Cached ethrex-replay JSON for a single block
    #[arg(long, requires = "block")]
    cache: Option<PathBuf>,
    /// Directory for per-run inputs, proofs, logs and payloads
    #[arg(long, default_value = "ethproofs-work")]
    work_dir: PathBuf,
    /// Proof compression profile
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u8).range(1..=4))]
    compression: u8,
    /// Start a fresh prover subprocess for each block
    #[arg(long)]
    one_shot: bool,
    /// Time limit for proving one block in seconds
    #[arg(short = 't', long, default_value_t = 600, value_parser = clap::value_parser!(u64).range(1..))]
    prove_timeout: u64,
    /// Post the bodies to EthProofs
    #[arg(long = "ethproofs.submit", requires_all = ["api_url", "api_token", "cluster_id"])]
    submit: bool,
    /// API base URL, including /api/v0
    #[arg(long = "ethproofs.api-url")]
    api_url: Option<String>,
    /// API bearer token
    #[arg(
        long = "ethproofs.api-token",
        env = "ETHPROOFS_API_KEY",
        hide_env_values = true
    )]
    api_token: Option<String>,
    /// EthProofs cluster ID (uses 1 for dry runs when omitted)
    #[arg(long = "ethproofs.cluster-id", value_parser = clap::value_parser!(u64).range(1..))]
    cluster_id: Option<u64>,

    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Print the POST /clusters body for registering a cluster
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
            eprintln!("lambda-ethproofs: {e}");
            ExitCode::FAILURE
        }
    }
}

fn check_rpc(value: &str, schemes: [&str; 2], flag: &str) -> Result<(), String> {
    if Url::parse(value).is_ok_and(|url| schemes.contains(&url.scheme()) && url.has_host()) {
        Ok(())
    } else {
        Err(format!("invalid URL for {flag}"))
    }
}

fn run(args: Cli) -> Result<(), String> {
    if let Some(Command::ClusterPayload {
        name,
        zkvm_version_id,
        num_gpus,
        hardware,
        deployment_type,
    }) = args.command
    {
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
        return Ok(());
    }

    let witness = match args.cache {
        Some(path) => Witness::Cache(path),
        None => {
            check_rpc(&args.http_url, ["http", "https"], "--rpc.http-url")?;
            Witness::Rpc {
                url: args.http_url.clone(),
                network: "mainnet".into(),
            }
        }
    };
    if let Some(url) = &args.ws_url {
        check_rpc(url, ["ws", "wss"], "--rpc.ws-url")?;
    }

    let elf = args.guest.ok_or("give --guest")?;
    if !elf.is_file() {
        return Err(format!("guest ELF does not exist at {}", elf.display()));
    }
    let tools = Tools {
        cli: args.cli.ok_or("give --cli")?,
        converter: args.converter,
        replay: Some(args.replay),
    };
    let sink: Box<dyn Sink + Send> = if args.submit {
        Box::new(Http::new(
            &args.api_url.ok_or("give --ethproofs.api-url")?,
            args.api_token
                .ok_or("give --ethproofs.api-token or set ETHPROOFS_API_KEY")?,
        )?)
    } else {
        Box::new(DryRun::new(std::io::stdout()))
    };
    std::fs::create_dir_all(&args.work_dir)
        .map_err(|e| format!("cannot create {}: {e}", args.work_dir.display()))?;
    let run_dir = tempfile::Builder::new()
        .prefix("run-")
        .tempdir_in(&args.work_dir)
        .map_err(|e| format!("cannot create run directory: {e}"))?
        .keep();
    eprintln!("Writing artifacts to {}", run_dir.display());
    let resident = if args.one_shot {
        None
    } else {
        Some(ResidentProver::start(
            &tools.cli,
            &elf,
            &run_dir,
            args.compression,
        )?)
    };
    let pipeline = Mutex::new((sink, resident));
    let prove = move |block| {
        let job = BlockJob {
            block_number: block,
            cluster_id: args.cluster_id.unwrap_or(1),
            elf: elf.clone(),
            witness: witness.clone(),
            work_dir: run_dir.join(format!("block-{block}")),
            compression: args.compression,
            prove_timeout: Duration::from_secs(args.prove_timeout),
        };
        let mut guard = pipeline
            .lock()
            .map_err(|_| "previous block worker panicked")?;
        let (sink, resident) = &mut *guard;
        let log = &mut std::io::stderr();
        match resident {
            Some(prover) => run_block_resident(&job, &tools, sink.as_mut(), log, prover),
            None => run_block(&job, &tools, sink.as_mut(), log),
        }
        .map(|_| ())
    };

    match args.block {
        Some(number) => prove(number),
        None => follow::follow(
            &args.http_url,
            args.ws_url.as_deref(),
            args.block_modulus,
            prove,
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_to_following_one_in_100_with_profile_4_and_dry_run() {
        let cli = Cli::try_parse_from(["lambda-ethproofs", "--guest", "e", "--cli", "c"]).unwrap();
        assert_eq!(cli.block, None);
        assert_eq!(cli.compression, 4);
        assert_eq!(cli.block_modulus, 100);
        assert!(!cli.submit);
    }
}
