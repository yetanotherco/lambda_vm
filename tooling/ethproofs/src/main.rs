mod follow;

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use clap::parser::ValueSource;
use clap::{ArgMatches, CommandFactory, FromArgMatches, Parser, Subcommand};
use ethproofs_client::affinity;
use ethproofs_client::client::{DryRun, Http, Sink};
use ethproofs_client::payload::{CreateCluster, DeploymentType};
use ethproofs_client::pipeline::{
    self, BlockJob, Timeline, Tools, Verifier, Witness, snapshot, start_follower,
};
use ethproofs_client::resident::ResidentProver;
use ethproofs_client::rpc;
use url::Url;

#[derive(Parser)]
#[command(about = "Follow Ethereum heads and prove blocks with Lambda VM on one GPU")]
#[command(subcommand_negates_reqs = true)]
struct Cli {
    /// Prove this block once, regardless of the follow modulus
    #[arg(long)]
    block: Option<u64>,
    /// HTTP RPC for Ethereum mainnet, with debug_executionWitness. A URL
    /// with a key goes in the environment variable only
    #[arg(
        long = "rpc.http-url",
        env = "ETHPROOFS_RPC_URL",
        hide_env_values = true,
        default_value = "http://localhost:8545"
    )]
    http_url: String,
    /// WebSocket RPC for newHeads, otherwise poll HTTP. A URL with a key goes
    /// in the environment variable only
    #[arg(
        long = "rpc.ws-url",
        env = "ETHPROOFS_RPC_WS_URL",
        hide_env_values = true
    )]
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
    /// Cached ethrex-replay JSON for a single block, for dry runs only: a
    /// submitted proof needs the chain's canonical hash, which a cache lacks
    #[arg(long, requires = "block", conflicts_with = "submit")]
    cache: Option<PathBuf>,
    /// Directory for per-run inputs, proofs, logs and payloads
    #[arg(long, default_value = "ethproofs-work")]
    work_dir: PathBuf,
    /// Proof compression profile
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u8).range(1..=5))]
    compression: u8,
    /// Start a fresh prover subprocess for each block
    #[arg(long)]
    one_shot: bool,
    /// Two machines: the resident prover coordinates this TCP topology's
    /// resident workers (`cli worker TOPOLOGY ID --guest ELF`)
    #[arg(long = "prover.topology", conflicts_with = "one_shot")]
    topology: Option<PathBuf>,
    /// The directory of fixed-key entries (route 2's fixed chain; one
    /// machine's, or the pair's with `--prover.topology`),
    /// `<tuple>-<profile>.r2fk` each. Only entries whose sha256 the
    /// key manifest lists and the verifier loads are READY. An eligible block
    /// proves on the fixed chain; a file of a ready entry is verified before
    /// it is posted, any other is posted at once, its entry derived on
    /// `--prover.derive-host`, then verified. A block the fixed chain does not
    /// admit proves ordinary
    #[arg(
        long = "prover.fixed-entries",
        requires_all = ["fixed_manifest", "verifier_cli", "derive_host"]
    )]
    fixed_entries: Option<PathBuf>,
    /// The key manifest (`sha256sum` output: a set of entry digests) the
    /// fixed entries are checked against, here and in every fixed verify
    #[arg(long = "prover.fixed-manifest", requires = "fixed_entries")]
    fixed_manifest: Option<PathBuf>,
    /// The cuda-less cli that verifies fixed files (the verifier is CPU-only;
    /// the entries must be built by the same build). Required with fixed
    /// entries
    #[arg(long = "verifier.cli", requires = "fixed_entries")]
    verifier_cli: Option<PathBuf>,
    /// Where an entry missing from the catalog is derived: an ssh destination
    /// (`[user@]host` or `ssh://[user@]host:port`), never a proving host
    #[arg(long = "prover.derive-host", requires_all = ["fixed_entries", "derive_cli"])]
    derive_host: Option<String>,
    /// The cuda-less cli on the derive host, of the verifier's build
    #[arg(long = "prover.derive-cli", requires = "derive_host")]
    derive_cli: Option<String>,
    /// Time limit for proving one block in seconds
    #[arg(short = 't', long, default_value_t = 600, value_parser = clap::value_parser!(u64).range(1..))]
    prove_timeout: u64,
    /// Post the bodies to EthProofs and verify each proof locally after
    /// posting. The API key comes from ETHPROOFS_API_KEY only
    #[arg(long = "ethproofs.submit", requires_all = ["api_url", "cluster_id"])]
    submit: bool,
    /// API base URL, including /api/v0
    #[arg(long = "ethproofs.api-url")]
    api_url: Option<String>,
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

/// Secrets never reach argv: an RPC URL given on the command line may not
/// carry a credential. Providers put keys in the path, the query or the
/// user info, so only a bare scheme, host and port pass.
fn check_argv(matches: &ArgMatches) -> Result<(), String> {
    for (id, flag, variable) in [
        ("http_url", "--rpc.http-url", "ETHPROOFS_RPC_URL"),
        ("ws_url", "--rpc.ws-url", "ETHPROOFS_RPC_WS_URL"),
    ] {
        if matches.value_source(id) == Some(ValueSource::CommandLine)
            && matches
                .get_one::<String>(id)
                .is_some_and(|url| may_carry_credential(url))
        {
            return Err(format!(
                "{flag} may carry a credential: set {variable} instead"
            ));
        }
    }
    Ok(())
}

fn may_carry_credential(url: &str) -> bool {
    Url::parse(url).map_or(true, |url| {
        !url.username().is_empty()
            || url.password().is_some()
            || url.query().is_some()
            || url.fragment().is_some()
            || !matches!(url.path(), "" | "/")
    })
}

fn main() -> ExitCode {
    let matches = Cli::command().get_matches();
    let cli = check_argv(&matches)
        .and_then(|()| Cli::from_arg_matches(&matches).map_err(|e| e.to_string()));
    match cli.and_then(run) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("lambda-ethproofs: {e}");
            ExitCode::FAILURE
        }
    }
}

/// The fallback HTTP RPC, from `ETHPROOFS_RPC_URL_FALLBACK` only: a call
/// the primary fails goes there. Unset or empty means no fallback.
fn rpc_fallback(value: Result<String, std::env::VarError>) -> Result<Option<String>, String> {
    const NAME: &str = "ETHPROOFS_RPC_URL_FALLBACK";
    match value {
        Ok(url) if url.is_empty() => Ok(None),
        Ok(url) => check_rpc(&url, ["http", "https"], NAME).map(|()| Some(url)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(std::env::VarError::NotUnicode(_)) => Err(format!("invalid URL for {NAME}")),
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
                fallback: rpc_fallback(std::env::var("ETHPROOFS_RPC_URL_FALLBACK"))?,
                network: "mainnet".into(),
            }
        }
    };
    if let Some(url) = &args.ws_url {
        check_rpc(url, ["ws", "wss"], "--rpc.ws-url")?;
    }
    if let Witness::Rpc {
        url,
        fallback: Some(fallback),
        ..
    } = &witness
    {
        rpc::check_fallback_chain(url, fallback)?;
    }

    let elf = args.guest.ok_or("give --guest")?;
    if !elf.is_file() {
        return Err(format!("guest ELF does not exist at {}", elf.display()));
    }
    let cli = args.cli.ok_or("give --cli")?;
    let make_sink = || -> Result<Box<dyn Sink + Send>, String> {
        if args.submit {
            Ok(Box::new(Http::new(
                args.api_url.as_deref().ok_or("give --ethproofs.api-url")?,
                std::env::var("ETHPROOFS_API_KEY")
                    .map_err(|_| "set ETHPROOFS_API_KEY to submit")?,
            )?))
        } else {
            Ok(Box::new(DryRun::new(std::io::stdout())))
        }
    };
    let sink = make_sink()?;
    std::fs::create_dir_all(&args.work_dir)
        .map_err(|e| format!("cannot create {}: {e}", args.work_dir.display()))?;
    // Removed if pinning the guest or the prover fails, so a restart loop
    // cannot fill the disk; kept from the verifier key on, whose failures
    // name logs inside it.
    let run = tempfile::Builder::new()
        .prefix("run-")
        .tempdir_in(&args.work_dir)
        .map_err(|e| format!("cannot create run directory: {e}"))?;
    let run_dir = run.path().to_owned();
    eprintln!("Writing artifacts to {}", run_dir.display());
    // One copy of the guest and the prover for the whole run: the verifier
    // identity, the key and every prover process use the same bytes, however
    // the originals change.
    let pinned = run_dir.join("pinned");
    let elf = snapshot(&elf, &pinned)?;
    let fixed = match (&args.fixed_entries, &args.fixed_manifest) {
        (Some(dir), Some(manifest)) => {
            let dir = std::path::absolute(dir)
                .map_err(|e| format!("cannot resolve {}: {e}", dir.display()))?;
            Some(ethproofs_client::fixed::Catalog::enroll(
                &dir,
                manifest,
                &std::path::absolute(&run_dir)
                    .map_err(|e| format!("cannot resolve the run directory: {e}"))?,
            )?)
        }
        _ => None,
    };
    let verifier_cli = args
        .verifier_cli
        .as_ref()
        .map(|cli| {
            snapshot(
                &pipeline::find_program(cli, std::env::var_os("PATH").as_deref())?,
                &pinned,
            )
        })
        .transpose()?;
    let tools = Tools {
        cli: snapshot(
            &pipeline::find_program(&cli, std::env::var_os("PATH").as_deref())?,
            &pinned,
        )?,
        converter: args.converter,
        replay: Some(args.replay),
        fixed,
        verifier_cli,
        derive: args
            .derive_host
            .zip(args.derive_cli)
            .map(|(host, cli)| ethproofs_client::fixed::DeriveHost::new(host, cli)),
    };
    let _ = run.keep();
    affinity::initialize();
    let verifier = Verifier::build(&tools, &elf, &run_dir, args.compression)?;
    let verifier = match args.topology {
        Some(_) => verifier.for_cluster(),
        None => verifier,
    };
    let verifier = verifier.with_fixed(&tools, &elf, &run_dir)?;
    let resident = if args.one_shot {
        None
    } else {
        Some(ResidentProver::start(
            &tools.cli,
            &elf,
            &run_dir,
            args.compression,
            args.topology.as_deref(),
            tools.fixed.is_some(),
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

    // One block goes through the follower's stages too: status posts never
    // hold it up, and a failed one does not lose it.
    let head = match (args.block, &witness) {
        (Some(number), Witness::Rpc { url, fallback, .. }) => Some(
            rpc::canonical_hash(
                url,
                fallback.as_deref(),
                number,
                std::time::Instant::now() + rpc::LOOKUP_BUDGET,
            )
            .ok_or_else(|| format!("cannot read canonical hash for block {number}"))?,
        ),
        _ => None,
    };
    let follower = start_follower(tools, resident, verifier, make_sink()?, make_sink()?, sink);
    match args.block {
        Some(number) => {
            let timeline = Timeline::new(number, None, std::time::SystemTime::now());
            follower.enqueue(job(number, head), timeline);
            follower.shutdown()
        }
        None => {
            let mut sequence = 0u64;
            let fallback = match &witness {
                Witness::Rpc { fallback, .. } => fallback.as_deref(),
                Witness::Cache(_) => None,
            };
            let result = follow::follow(
                &args.http_url,
                fallback,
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

    /// Invariant 4: a cached witness carries no independent canonical hash,
    /// so it can be proved in a dry run but never submitted.
    #[test]
    fn a_cached_witness_is_never_submitted() {
        let args = |submit: bool| {
            let mut args = vec![
                "lambda-ethproofs",
                "--guest",
                "e",
                "--cli",
                "c",
                "--block",
                "7",
                "--cache",
                "cache.json",
            ];
            if submit {
                args.extend([
                    "--ethproofs.submit",
                    "--ethproofs.api-url",
                    "https://api.example/api/v0",
                    "--ethproofs.cluster-id",
                    "3",
                ]);
            }
            Cli::try_parse_from(args)
        };
        assert!(args(false).is_ok());
        let error = args(true).err().unwrap();
        assert_eq!(error.kind(), clap::error::ErrorKind::ArgumentConflict);
    }

    /// Fable round 6 L3: a start that fails pinning its tools after making
    /// its run directory removes it, so a restart loop cannot fill the disk.
    #[test]
    fn a_failed_start_leaves_no_run_directory() {
        let dir = tempfile::tempdir().unwrap();
        let (elf, work) = (dir.path().join("guest.elf"), dir.path().join("work"));
        std::fs::write(&elf, b"\x7fELF").unwrap();
        let missing = dir.path().join("no-such-cli");
        let args = Cli::try_parse_from([
            "lambda-ethproofs".as_ref(),
            "--guest".as_ref(),
            elf.as_os_str(),
            "--cli".as_ref(),
            missing.as_os_str(),
            "--work-dir".as_ref(),
            work.as_os_str(),
            "--block".as_ref(),
            "7".as_ref(),
            "--cache".as_ref(),
            "cache.json".as_ref(),
        ] as [&std::ffi::OsStr; 11])
        .unwrap();
        let error = run(args).unwrap_err();
        assert!(error.contains("no-such-cli"), "{error}");
        assert_eq!(std::fs::read_dir(&work).unwrap().count(), 0);

        // Fable round 7 L1: a failed key build keeps the run and the log its
        // error names.
        use std::os::unix::fs::PermissionsExt;
        let cli = dir.path().join("cli");
        std::fs::write(&cli, "#!/bin/sh\nexit 1\n").unwrap();
        std::fs::set_permissions(&cli, std::fs::Permissions::from_mode(0o755)).unwrap();
        let args = Cli::try_parse_from([
            "lambda-ethproofs".as_ref(),
            "--guest".as_ref(),
            elf.as_os_str(),
            "--cli".as_ref(),
            cli.as_os_str(),
            "--work-dir".as_ref(),
            work.as_os_str(),
            "--block".as_ref(),
            "7".as_ref(),
            "--cache".as_ref(),
            "cache.json".as_ref(),
        ] as [&std::ffi::OsStr; 11])
        .unwrap();
        let error = run(args).unwrap_err();
        assert!(error.contains("verifier-key.log"), "{error}");
        let runs: Vec<_> = std::fs::read_dir(&work).unwrap().collect();
        assert_eq!(runs.len(), 1);
        assert!(
            runs[0]
                .as_ref()
                .unwrap()
                .path()
                .join("verifier-key.log")
                .is_file()
        );
    }

    /// Invariant 6: the fallback RPC comes from the environment only. It
    /// has no flag, and a refused value is not echoed.
    #[test]
    fn the_fallback_rpc_comes_from_the_environment_only() {
        use std::env::VarError;
        let parse = |extra: &[&str]| {
            let args = ["lambda-ethproofs", "--guest", "e", "--cli", "c"];
            Cli::command().try_get_matches_from(args.iter().chain(extra))
        };
        for flag in ["--rpc.http-url-fallback", "--rpc.fallback", "--fallback"] {
            assert!(parse(&[flag, "http://localhost:8545"]).is_err(), "{flag}");
        }
        assert_eq!(rpc_fallback(Err(VarError::NotPresent)), Ok(None));
        assert_eq!(rpc_fallback(Ok(String::new())), Ok(None));
        let url = "https://node.example/0123456789abcdef";
        assert_eq!(rpc_fallback(Ok(url.into())), Ok(Some(url.into())));
        for refused in [
            "wss://node.example/0123456789abcdef",
            "node.example/0123456789abcdef",
        ] {
            let error = rpc_fallback(Ok(refused.into())).unwrap_err();
            assert_eq!(error, "invalid URL for ETHPROOFS_RPC_URL_FALLBACK");
        }
    }

    /// Fixed entries need the cuda-less verifier cli (the verifier is
    /// CPU-only; the prover's cuda cli is never the default) and a derive
    /// host with its cli.
    #[test]
    fn fixed_entries_need_the_verifier_cli_and_a_derive_host() {
        let parse = |extra: &[&str]| {
            let args = ["lambda-ethproofs", "--guest", "e", "--cli", "c"];
            Cli::command().try_get_matches_from(args.iter().chain(extra))
        };
        let fixed = [
            "--prover.fixed-entries",
            "d",
            "--prover.fixed-manifest",
            "m",
        ];
        let verifier = ["--verifier.cli", "v"];
        let derive = ["--prover.derive-host", "h", "--prover.derive-cli", "x"];
        assert!(parse(&fixed).is_err());
        assert!(parse(&[&fixed[..], &verifier[..]].concat()).is_err());
        assert!(parse(&[&fixed[..], &derive[..]].concat()).is_err());
        assert!(parse(&[&fixed[..], &verifier[..], &derive[..]].concat()).is_ok());
        assert!(parse(&[&fixed[..], &verifier[..], &derive[..1]].concat()).is_err());
    }

    /// Invariant 6: no credential on argv. The API key has no flag, and an
    /// RPC URL that may carry a key is refused on the command line.
    #[test]
    fn secrets_are_refused_on_the_command_line() {
        let parse = |extra: &[&str]| {
            let args = ["lambda-ethproofs", "--guest", "e", "--cli", "c"];
            Cli::command().try_get_matches_from(args.iter().chain(extra))
        };
        assert!(parse(&["--ethproofs.api-token", "secret"]).is_err());
        for url in [
            "https://node.example/0123456789abcdef/",
            "https://node.example/v2?key=abc",
            "https://user:pass@node.example",
            "wss://node.example/ws/0123456789abcdef",
        ] {
            let flag = if url.starts_with("wss") {
                "--rpc.ws-url"
            } else {
                "--rpc.http-url"
            };
            let error = check_argv(&parse(&[flag, url]).unwrap()).unwrap_err();
            assert!(error.contains("may carry a credential"), "{error}");
            assert!(!error.contains("example"), "{error}");
        }
        for url in ["http://localhost:8545", "ws://127.0.0.1:8546/"] {
            let flag = if url.starts_with("ws") {
                "--rpc.ws-url"
            } else {
                "--rpc.http-url"
            };
            check_argv(&parse(&[flag, url]).unwrap()).unwrap();
        }
    }
}
