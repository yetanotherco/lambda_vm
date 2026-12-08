//! One block, start to end: queued, proving, witness, input, proof, cycles,
//! local verification, proved. The prover runs as the `cli` binary, so the
//! proof and its time are those of the binary we benchmark.

use std::io::{Read, Seek, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use std::time::{Duration, Instant};

use wait_timeout::ChildExt;

use serde_json::Value;

use crate::client::{PostOutcome, Sink, printable};
use crate::parse;
use crate::payload::{BlockRef, Proved, Stage, verifier_id};
use crate::resident::{Proof, ResidentProver};

const WITNESS_TOOL_TIMEOUT: Duration = Duration::from_secs(180);
const VERIFY_TIMEOUT: Duration = Duration::from_secs(120);
// Mainnet's canonical hash from KNOWN_CHAINS in executor/src/ethrex_output.rs.
const MAINNET_CONFIG_HASH: &str =
    "0xde8054a5fce1e2450db9591cf7e54c07a77200849e014bc211d67def16f26586";

/// The executables this client drives.
#[derive(Clone, Debug)]
pub struct Tools {
    /// The lambda-vm `cli` binary (`prove`, `verify`).
    pub cli: PathBuf,
    /// `gp2-input`: cache JSON to guest input.
    pub converter: PathBuf,
    /// `ethrex-replay` (only for [`Witness::Rpc`]).
    pub replay: Option<PathBuf>,
}

/// Where the block's witness comes from.
#[derive(Clone, Debug)]
pub enum Witness {
    /// An `ethrex-replay` cache JSON already on disk.
    Cache(PathBuf),
    /// Fetched by `ethrex-replay block <n> --no-zkvm --rpc-url <url>`; the node must
    /// serve `debug_executionWitness` (reth, ethrex) or `eth_getProof`.
    Rpc { url: String, network: String },
}

/// One block to prove.
#[derive(Clone, Debug)]
pub struct BlockJob {
    pub block_number: u64,
    pub cluster_id: u64,
    /// The trusted guest ELF (ethrex).
    pub elf: PathBuf,
    pub witness: Witness,
    /// Receives the input, proof, logs and the full proved body.
    pub work_dir: PathBuf,
    /// `cli prove --compression` (1 to 4).
    pub compression: u8,
    /// Wall-clock deadline for the proving subprocess.
    pub prove_timeout: Duration,
}

/// What happened, for the log and the caller.
#[derive(Clone, Debug, PartialEq)]
pub struct BlockReport {
    pub block_number: u64,
    pub fetch_ms: u64,
    pub convert_ms: u64,
    /// The CLI's own proving time (execution, base and recursion levels).
    pub proving_time_ms: u64,
    /// Wall time of the proving request (reads and writes included).
    pub prove_wall_ms: u64,
    pub pool_lock_ms: Option<u64>,
    pub cycles: Option<u64>,
    pub verify_ms: u64,
    pub proof_bytes: usize,
    pub verifier_id: String,
    pub proof_path: PathBuf,
    pub proved_body_path: PathBuf,
    pub outcomes: Vec<(Stage, PostOutcome)>,
}

struct Ran {
    stdout: String,
    ms: u64,
}

/// Runs `program args`, writes its stdout and stderr to `log`, and refuses a
/// non-zero exit.
fn run(
    program: &Path,
    args: &[&std::ffi::OsStr],
    log: &Path,
    timeout: Duration,
) -> Result<Ran, String> {
    run_command(Command::new(program).args(args), log, timeout, None)
}

pub(crate) fn without_secrets(command: &mut Command) -> &mut Command {
    command
        .env_remove("ETHPROOFS_API_KEY")
        .env_remove("ETHPROOFS_RPC_URL")
        .env_remove("SLACK_WEBHOOK_URL")
}

fn run_command(
    command: &mut Command,
    log: &Path,
    timeout: Duration,
    redact: Option<&str>,
) -> Result<Ran, String> {
    let program = Path::new(command.get_program()).display().to_string();
    // Files let the child emit output even while the parent waits on its deadline.
    let output_file = || tempfile::tempfile().map_err(|e| format!("cannot open tool log: {e}"));
    let (mut stdout, mut stderr) = (output_file()?, output_file()?);
    let redirect = |file: &std::fs::File| {
        file.try_clone()
            .map(Stdio::from)
            .map_err(|e| format!("cannot redirect tool output: {e}"))
    };
    let start = Instant::now();
    let mut child = without_secrets(command)
        .stdout(redirect(&stdout)?)
        .stderr(redirect(&stderr)?)
        .spawn()
        .map_err(|e| format!("cannot run {program}: {e}"))?;
    let status = child.wait_timeout(timeout);
    if !matches!(status, Ok(Some(_))) {
        // Reap before the follower can admit another GPU job.
        let _ = child.kill();
        child
            .wait()
            .map_err(|e| format!("cannot reap {program}: {e}"))?;
    }
    let ms = start.elapsed().as_millis() as u64;
    let read = |file: &mut std::fs::File| -> Result<String, String> {
        let mut bytes = Vec::new();
        file.rewind()
            .and_then(|()| file.read_to_end(&mut bytes))
            .map_err(|e| format!("cannot read {program} output: {e}"))?;
        let text = String::from_utf8_lossy(&bytes);
        Ok(match redact {
            Some(url) => text.replace(url, "[redacted RPC URL]"),
            None => text.into_owned(),
        })
    };
    let stdout = read(&mut stdout)?;
    let stderr = read(&mut stderr)?;
    std::fs::write(log, format!("== stdout\n{stdout}\n== stderr\n{stderr}"))
        .map_err(|e| format!("cannot write {}: {e}", log.display()))?;
    match status {
        Ok(Some(status)) if status.success() => Ok(Ran { stdout, ms }),
        Ok(Some(status)) => Err(format!(
            "{program} failed ({status}); see {}",
            log.display()
        )),
        Ok(None) => Err(format!(
            "{program} exceeded its {timeout:?} timeout; see {}",
            log.display()
        )),
        Err(e) => Err(format!("cannot wait for {program}: {e}")),
    }
}

fn post(
    sink: &mut dyn Sink,
    stage: Stage,
    body: &Value,
    log: &mut dyn Write,
    outcomes: &mut Vec<(Stage, PostOutcome)>,
) -> Result<bool, String> {
    let outcome = sink.post(stage.path(), body)?;
    let _ = writeln!(log, "ETHPROOFS {:?}: {:?}", stage, outcome);
    let already_proved = outcome == PostOutcome::AlreadyProved;
    outcomes.push((stage, outcome));
    Ok(already_proved)
}

/// Proves `job`'s block and posts its three stages to `sink`. Nothing is
/// posted as proved unless the proof was produced, measured and accepted by
/// `cli verify`. Returns `None` if queued or proving reports an existing proof.
pub fn run_block(
    job: &BlockJob,
    tools: &Tools,
    sink: &mut dyn Sink,
    log: &mut dyn Write,
) -> Result<Option<BlockReport>, String> {
    run_block_with(job, tools, sink, log, None, None)
}

pub fn run_block_with(
    job: &BlockJob,
    tools: &Tools,
    sink: &mut dyn Sink,
    log: &mut dyn Write,
    resident: Option<&mut ResidentProver>,
    verifier: Option<&Verifier>,
) -> Result<Option<BlockReport>, String> {
    let Some(outcomes) = announce(job, sink, log)? else {
        let _ = writeln!(log, "Block {} skipped: already proved", job.block_number);
        return Ok(None);
    };
    let prepared = prepare(job, tools)?;
    let built;
    let verifier = match verifier {
        Some(verifier) => verifier,
        None => {
            built = Verifier::build(tools, &job.elf, &job.work_dir, job.compression)?;
            &built
        }
    };
    let proof = match resident {
        Some(prover) => prover.prove(&prepared.input, job.prove_timeout)?,
        None => prove_once(job, tools, &prepared.input)?,
    };
    let proven = Proven { prepared, proof, outcomes };
    finish(job, tools, verifier, proven, sink, log).map(Some)
}

type StageOutcomes = Vec<(Stage, PostOutcome)>;

impl BlockJob {
    fn block_ref(&self) -> BlockRef {
        BlockRef {
            block_number: self.block_number,
            cluster_id: self.cluster_id,
        }
    }
}

fn announce(
    job: &BlockJob,
    sink: &mut dyn Sink,
    log: &mut dyn Write,
) -> Result<Option<StageOutcomes>, String> {
    let block_body = serde_json::to_value(job.block_ref()).map_err(|e| e.to_string())?;
    let mut outcomes = Vec::new();
    for stage in [Stage::Queued, Stage::Proving] {
        if post(sink, stage, &block_body, log, &mut outcomes)? {
            return Ok(None);
        }
    }
    Ok(Some(outcomes))
}

struct Prepared {
    input: PathBuf,
    fetch_ms: u64,
    convert_ms: u64,
}

fn prepare(job: &BlockJob, tools: &Tools) -> Result<Prepared, String> {
    if !(1..=4).contains(&job.compression) {
        return Err(format!(
            "compression {} is not a profile (1 to 4)",
            job.compression
        ));
    }

    let n = job.block_number;
    std::fs::create_dir_all(&job.work_dir)
        .map_err(|e| format!("cannot create {}: {e}", job.work_dir.display()))?;
    let at = |name: String| job.work_dir.join(name);
    // The witness (data fetching: outside the proving time).
    let (cache, fetch_ms) = match &job.witness {
        Witness::Cache(path) => (path.clone(), 0),
        Witness::Rpc { url, network } => {
            let replay = tools
                .replay
                .as_ref()
                .ok_or("an RPC witness needs the ethrex-replay binary")?;
            let dir = at("cache".into());
            std::fs::create_dir_all(&dir)
                .map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
            let number = n.to_string();
            let ran = run_command(
                Command::new(replay).args([
                    "block".as_ref(),
                    number.as_ref(),
                    "--no-zkvm".as_ref(),
                    "--rpc-url".as_ref(),
                    url.as_ref(),
                    "--cache-dir".as_ref(),
                    dir.as_os_str(),
                ] as [&std::ffi::OsStr; 7]),
                &at(format!("fetch_{n}.log")),
                WITNESS_TOOL_TIMEOUT,
                Some(url),
            )?;
            let cache = dir.join(format!("cache_{network}_{n}.json"));
            if !cache.is_file() {
                return Err(format!(
                    "ethrex-replay wrote no {}; see fetch_{n}.log",
                    cache.display()
                ));
            }
            (cache, ran.ms)
        }
    };

    // The guest input, checked to be this block.
    let input = at(format!("input_{n}.bin"));
    let ran = run(
        &tools.converter,
        &[cache.as_os_str(), input.as_os_str()],
        &at(format!("convert_{n}.log")),
        WITNESS_TOOL_TIMEOUT,
    )?;
    let converted = parse::converted(&ran.stdout)
        .ok_or("the converter's output names no block; see the convert log")?;
    if converted.blocks != 1 || converted.first_block != n {
        return Err(format!(
            "the witness holds {} block(s) from #{}, not block {n}",
            converted.blocks, converted.first_block
        ));
    }
    if !converted.network.eq_ignore_ascii_case("mainnet") {
        return Err(format!(
            "expected a mainnet witness, got {}",
            converted.network
        ));
    }
    Ok(Prepared {
        input,
        fetch_ms,
        convert_ms: ran.ms,
    })
}

/// A trusted key built from the guest ELF before any block is proved.
pub struct Verifier {
    path: PathBuf,
    id: String,
}

impl Verifier {
    pub fn build(tools: &Tools, elf: &Path, work_dir: &Path, compression: u8) -> Result<Self, String> {
        let path = work_dir.join("verifier-key.bin");
        run(
            &tools.cli,
            &["verifier-key".as_ref(), elf.as_os_str(), "-o".as_ref(), path.as_os_str()],
            &work_dir.join("verifier-key.log"),
            VERIFY_TIMEOUT,
        )?;
        let elf = std::fs::read(elf)
            .map_err(|e| format!("cannot read the ELF {}: {e}", elf.display()))?;
        Ok(Self { path, id: verifier_id(&elf, compression) })
    }
}

struct Proven {
    prepared: Prepared,
    proof: Proof,
    outcomes: StageOutcomes,
}

fn finish(
    job: &BlockJob,
    tools: &Tools,
    verifier: &Verifier,
    proven: Proven,
    sink: &mut dyn Sink,
    log: &mut dyn Write,
) -> Result<BlockReport, String> {
    let Proven { prepared, proof, mut outcomes } = proven;
    let n = job.block_number;
    let at = |name: String| job.work_dir.join(name);
    let Prepared { fetch_ms, convert_ms, .. } = prepared;
    let Proof {
        path: proof_path,
        proving_time_ms,
        cycles,
        wall_ms: prove_wall_ms,
        pool_lock_ms,
    } = proof;
    let compression = job.compression.to_string();
    let proof = std::fs::read(&proof_path)
        .map_err(|e| format!("cannot read the proof {}: {e}", proof_path.display()))?;

    let cycles = Some(cycles);

    // Never post a proof our own verifier refuses.
    let verify_ms = run(
        &tools.cli,
        &[
            "verify".as_ref(),
            proof_path.as_os_str(),
            job.elf.as_os_str(),
            "--compression".as_ref(),
            compression.as_ref(),
            "--chain-config-hash".as_ref(),
            MAINNET_CONFIG_HASH.as_ref(),
            "--verifier-key".as_ref(),
            verifier.path.as_os_str(),
        ],
        &at(format!("verify_{n}.log")),
        VERIFY_TIMEOUT,
    )?
    .ms;

    let verifier_id = verifier.id.clone();
    let proved = Proved::new(job.block_ref(), proving_time_ms, cycles, &proof, verifier_id.clone())?;
    let proved_body = serde_json::to_value(&proved).map_err(|e| e.to_string())?;
    let proved_body_path = at(format!("proved_{n}.json"));
    std::fs::write(&proved_body_path, proved_body.to_string())
        .map_err(|e| format!("cannot write {}: {e}", proved_body_path.display()))?;
    let pool_lock = pool_lock_ms.map_or_else(String::new, |ms| format!(" · pool lock {ms} ms"));
    let _ = writeln!(
        log,
        "ETHPROOFS BLOCK {n}: proving_time {proving_time_ms} ms (cli wall {prove_wall_ms} ms) · \
         cycles {} · proof {} B · fetch {fetch_ms} ms · convert {convert_ms} ms · verify {verify_ms} ms{pool_lock} · {}",
        cycles.map_or("n/a".into(), |c| c.to_string()),
        proof.len(),
        printable(&proved_body),
    );

    post(sink, Stage::Proved, &proved_body, log, &mut outcomes)?;

    Ok(BlockReport {
        block_number: n,
        fetch_ms,
        convert_ms,
        proving_time_ms,
        prove_wall_ms,
        pool_lock_ms,
        cycles,
        verify_ms,
        proof_bytes: proof.len(),
        verifier_id,
        proof_path,
        proved_body_path,
        outcomes,
    })
}

fn prove_once(job: &BlockJob, tools: &Tools, input: &Path) -> Result<Proof, String> {
    let n = job.block_number;
    let proof_path = job.work_dir.join(format!("proof_{n}.bin"));
    let compression = job.compression.to_string();
    let ran = run_command(
        Command::new(&tools.cli).env("LAMBDA_VM_CARDS", "0").args([
            "prove".as_ref(),
            job.elf.as_os_str(),
            "--input".as_ref(),
            input.as_os_str(),
            "--output".as_ref(),
            proof_path.as_os_str(),
            "--compression".as_ref(),
            compression.as_ref(),
            "--time".as_ref(),
        ]
            as [&std::ffi::OsStr; 9]),
        &job.work_dir.join(format!("prove_{n}.log")),
        job.prove_timeout,
        None,
    )?;
    let proving_time_ms = parse::proving_time_ms(&ran.stdout)
        .ok_or("`cli prove --time` printed no proving time; see the prove log")?;
    Ok(Proof {
        path: proof_path,
        proving_time_ms,
        cycles: parse::cycles(&ran.stdout)
            .ok_or("`cli prove --time` printed no cycle count; see the prove log")?,
        wall_ms: ran.ms,
        pool_lock_ms: None,
    })
}


type Admission = Receiver<Result<Option<StageOutcomes>, String>>;

/// Start the follower stages. Dropping the returned sender lets them drain.
pub fn start_follower(
    tools: Tools,
    mut prover: Option<ResidentProver>,
    verifier: Verifier,
    mut stage_sink: Box<dyn Sink + Send>,
    mut proved_sink: Box<dyn Sink + Send>,
) -> Sender<BlockJob> {
    let (heads, jobs) = mpsc::channel::<BlockJob>();
    let (announcements, requests) = mpsc::channel::<(
        BlockJob,
        Sender<Result<Option<StageOutcomes>, String>>,
    )>();
    let (ready, inputs) = mpsc::channel::<(BlockJob, Prepared, Admission)>();
    let (finished, proofs) = mpsc::channel::<(BlockJob, Proven)>();
    let fetch_tools = tools.clone();
    let prove_tools = tools.clone();

    thread::spawn(move || {
        for (job, decision) in requests {
            let _ = decision.send(announce(&job, stage_sink.as_mut(), &mut std::io::stderr()));
        }
    });
    thread::spawn(move || {
        for job in jobs {
            let (decision, admission) = mpsc::channel();
            if announcements.send((job.clone(), decision)).is_err() {
                break;
            }
            match prepare(&job, &fetch_tools) {
                Ok(prepared) => {
                    if ready.send((job, prepared, admission)).is_err() {
                        break;
                    }
                }
                Err(error) => eprintln!("Block {} failed: {error}", job.block_number),
            }
        }
    });
    thread::spawn(move || {
        while let Ok(first) = inputs.recv() {
            let mut waiting = vec![first];
            waiting.extend(inputs.try_iter());
            while let Some((job, prepared, admission)) = waiting.pop() {
                let n = job.block_number;
                let outcomes = match admission.recv() {
                    Ok(Ok(Some(outcomes))) => outcomes,
                    Ok(Ok(None)) => {
                        eprintln!("Block {n} skipped: already proved");
                        continue;
                    }
                    Ok(Err(error)) => {
                        eprintln!("Block {n} failed: {error}");
                        continue;
                    }
                    Err(_) => {
                        eprintln!("Block {n} failed: stage posting stopped");
                        continue;
                    }
                };
                for (skipped, _, _) in waiting.drain(..) {
                    eprintln!("Block {} skipped: newer input {n} is ready", skipped.block_number);
                }
                let proof = match &mut prover {
                    Some(prover) => prover.prove(&prepared.input, job.prove_timeout),
                    None => prove_once(&job, &prove_tools, &prepared.input),
                };
                match proof {
                    Ok(proof) => {
                        let proven = Proven { prepared, proof, outcomes };
                        if finished.send((job, proven)).is_err() {
                            return;
                        }
                    }
                    Err(error) => eprintln!("Block {n} failed: {error}"),
                }
            }
        }
    });
    thread::spawn(move || {
        for (job, proven) in proofs {
            if let Err(error) = finish(
                &job,
                &tools,
                &verifier,
                proven,
                proved_sink.as_mut(),
                &mut std::io::stderr(),
            ) {
                eprintln!("Block {} failed: {error}", job.block_number);
            }
        }
    });

    heads
}
