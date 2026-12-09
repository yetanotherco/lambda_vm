mod follow;

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use clap::{Parser, Subcommand};
use ethproofs_client::affinity;
use ethproofs_client::client::{DryRun, Http, Sink};
use ethproofs_client::payload::{CreateCluster, DeploymentType};
use ethproofs_client::pipeline::{
    BlockJob, Timeline, Tools, Verifier, Witness, run_block_with, start_follower,
};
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
    /// Two machines: the resident prover coordinates this TCP topology's
    /// resident workers (`cli worker TOPOLOGY ID --guest ELF`)
    #[arg(long = "prover.topology", conflicts_with = "one_shot")]
    topology: Option<PathBuf>,
    /// Time limit for proving one block in seconds
    #[arg(short = 't', long, default_value_t = 600, value_parser = clap::value_parser!(u64).range(1..))]
    prove_timeout: u64,
    /// Post the bodies to EthProofs and verify each proof locally after posting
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
    let make_sink = || -> Result<Box<dyn Sink + Send>, String> {
        if args.submit {
            Ok(Box::new(Http::new(
                args.api_url.as_deref().ok_or("give --ethproofs.api-url")?,
                args.api_token
                    .clone()
                    .ok_or("give --ethproofs.api-token or set ETHPROOFS_API_KEY")?,
            )?))
        } else {
            Ok(Box::new(DryRun::new(std::io::stdout())))
        }
    };
    let mut sink = make_sink()?;
    std::fs::create_dir_all(&args.work_dir)
        .map_err(|e| format!("cannot create {}: {e}", args.work_dir.display()))?;
    let run_dir = tempfile::Builder::new()
        .prefix("run-")
        .tempdir_in(&args.work_dir)
        .map_err(|e| format!("cannot create run directory: {e}"))?
        .keep();
    eprintln!("Writing artifacts to {}", run_dir.display());
    affinity::initialize();
    let verifier = Verifier::build(&tools, &elf, &run_dir, args.compression)?;
    let verifier = match args.topology {
        Some(_) => verifier.for_cluster(),
        None => verifier,
    };
    let mut resident = if args.one_shot {
        None
    } else {
        Some(ResidentProver::start(
            &tools.cli,
            &elf,
            &run_dir,
            args.compression,
            args.topology.as_deref(),
        )?)
    };
    let job = |block, head_hash| BlockJob {
        head_hash,
        block_number: block,
        cluster_id: args.cluster_id.unwrap_or(1),
        elf: elf.clone(),
        witness: witness.clone(),
        work_dir: run_dir.join(format!("block-{block}")),
        compression: args.compression,
        prove_timeout: Duration::from_secs(args.prove_timeout),
    };

    match args.block {
        Some(number) => {
            let job = job(number, None);
            let log = &mut std::io::stderr();
            run_block_with(
                &job,
                &tools,
                sink.as_mut(),
                log,
                resident.as_mut(),
                Some(&verifier),
            )
            .map(|_| ())
        }
        None => {
            let follower =
                start_follower(tools, resident, verifier, make_sink()?, make_sink()?, sink);
            let mut sequence = 0u64;
            let result = follow::follow(
                &args.http_url,
                args.ws_url.as_deref(),
                args.block_modulus,
                |head| {
                    eprintln!("Starting block {}", head.number);
                    let timeline = Timeline::new(head.number, Some(head.timestamp), head.seen);
                    sequence += 1;
                    let mut job = job(head.number, Some(head.hash));
                    job.work_dir = run_dir.join(format!("block-{}-{sequence}", head.number));
                    follower.enqueue(job, timeline)
                },
            );
            result.and(follower.shutdown())
        }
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
