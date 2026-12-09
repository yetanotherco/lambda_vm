//! One block, start to end: queued, witness, input, proving, proof, cycles,
//! proved, local verification. The prover runs as the `cli` binary, so the
//! proof and its time are those of the binary we benchmark.

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::{self, BufReader, Read, Seek, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc::{self, Receiver, Sender, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use wait_timeout::ChildExt;

use serde_json::Value;

use crate::affinity;
use crate::client::{PostOutcome, Sink, printable};
use crate::parse::{self, BlockHash};
use crate::payload::{BlockRef, Proved, Stage, verifier_id};
use crate::resident::{Proof, ResidentProver};
use crate::rpc;

const WITNESS_TOOL_TIMEOUT: Duration = Duration::from_secs(180);
const VERIFY_TIMEOUT: Duration = Duration::from_secs(120);
const RETAINED_BLOCKS: usize = 50;
const STAGE_CAPACITY: usize = 1;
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
    /// Selected header hash for a live head.
    pub head_hash: Option<BlockHash>,
    pub cluster_id: u64,
    /// The trusted guest ELF (ethrex).
    pub elf: PathBuf,
    pub witness: Witness,
    /// Dedicated directory for this block's input, proof, logs and proved body.
    pub work_dir: PathBuf,
    /// `cli prove --compression` (1 to 4).
    pub compression: u8,
    /// Wall-clock deadline for the proving subprocess.
    pub prove_timeout: Duration,
}

#[derive(Clone, Copy)]
enum Event {
    HeadSeen,
    FetchStart,
    FetchEnd,
    InputReady,
    ProveStart,
    ProveEnd,
    ProvedPosted,
    VerifyEnd,
}

impl Event {
    const ALL: [(Self, &'static str); 8] = [
        (Self::HeadSeen, "head_seen"),
        (Self::FetchStart, "fetch_start"),
        (Self::FetchEnd, "fetch_end"),
        (Self::InputReady, "input_ready"),
        (Self::ProveStart, "prove_start"),
        (Self::ProveEnd, "prove_end"),
        (Self::ProvedPosted, "proved_posted"),
        (Self::VerifyEnd, "verify_end"),
    ];
}

/// Owned by one block across all stages, including skipped and failed blocks.
pub struct Timeline {
    number: u64,
    timestamp: Option<u64>,
    events: [Option<SystemTime>; Event::ALL.len()],
    artifacts: Option<BlockArtifacts>,
}

impl Timeline {
    pub fn new(number: u64, timestamp: Option<u64>, seen: SystemTime) -> Self {
        let mut timeline = Self {
            number,
            timestamp,
            events: [None; Event::ALL.len()],
            artifacts: None,
        };
        timeline.events[Event::HeadSeen as usize] = Some(seen);
        timeline
    }

    fn mark(&mut self, event: Event) {
        self.events[event as usize] = Some(SystemTime::now());
    }
}

impl Drop for Timeline {
    fn drop(&mut self) {
        let timestamp = self
            .timestamp
            .map_or_else(|| "n/a".into(), |ts| ts.to_string());
        let origin = self
            .timestamp
            .and_then(|ts| UNIX_EPOCH.checked_add(Duration::from_secs(ts)));
        let events = Event::ALL.map(|(event, name)| {
            let offset = match (origin, self.events[event as usize]) {
                (Some(origin), Some(time)) => match time.duration_since(origin) {
                    Ok(after) => format!("+{:.3}s", after.as_secs_f64()),
                    Err(before) => format!("-{:.3}s", before.duration().as_secs_f64()),
                },
                (None, Some(time)) => time.duration_since(UNIX_EPOCH).map_or_else(
                    |_| "n/a".into(),
                    |utc| format!("{:.3}utc", utc.as_secs_f64()),
                ),
                (_, None) => "-".into(),
            };
            format!("{name}={offset}")
        });
        let summary = format!(
            "ETHPROOFS TIMELINE {} block_timestamp_utc={timestamp} {}",
            self.number,
            events.join(" ")
        );
        eprintln!("{summary}");
        if let Some(artifacts) = self.artifacts.take() {
            artifacts.complete(summary);
        }
    }
}

#[derive(Default)]
struct Retention {
    complete: BTreeMap<u64, (PathBuf, String)>,
}

struct BlockArtifacts {
    sequence: u64,
    dir: PathBuf,
    retention: Arc<Mutex<Retention>>,
}

impl BlockArtifacts {
    fn complete(self, summary: String) {
        let mut retention = self.retention.lock().unwrap();
        retention
            .complete
            .insert(self.sequence, (self.dir, summary));
        while retention.complete.len() > RETAINED_BLOCKS {
            let (_, (dir, summary)) = retention.complete.pop_first().unwrap();
            if let Err(error) = prune_block(&dir, &summary) {
                eprintln!("Cannot prune block directory {}: {error}", dir.display());
            }
        }
    }
}

fn prune_block(dir: &Path, summary: &str) -> io::Result<()> {
    if !dir.try_exists()? {
        return Ok(());
    }
    let log = dir.with_file_name("blocks.log");
    let mut log = OpenOptions::new().create(true).append(true).open(log)?;
    writeln!(log, "{summary}")?;
    fs::remove_dir_all(dir)
}

fn cache_timestamp(cache: &Path) -> Option<u64> {
    #[derive(serde::Deserialize)]
    struct Cache {
        blocks: Vec<Block>,
    }
    #[derive(serde::Deserialize)]
    struct Block {
        header: Header,
    }
    #[derive(serde::Deserialize)]
    struct Header {
        timestamp: String,
    }
    let file = BufReader::new(std::fs::File::open(cache).ok()?);
    let cache: Cache = serde_json::from_reader(file).ok()?;
    u64::from_str_radix(
        cache.blocks.first()?.header.timestamp.strip_prefix("0x")?,
        16,
    )
    .ok()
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

struct CommandFailure {
    message: String,
    exit_code: Option<i32>,
}

impl From<String> for CommandFailure {
    fn from(message: String) -> Self {
        Self {
            message,
            exit_code: None,
        }
    }
}

impl From<CommandFailure> for String {
    fn from(error: CommandFailure) -> Self {
        error.message
    }
}

/// Runs `program args`, writes its stdout and stderr to `log`, and refuses a
/// non-zero exit.
fn run_side(
    program: &Path,
    args: &[&std::ffi::OsStr],
    log: &Path,
    timeout: Duration,
) -> Result<Ran, String> {
    run_command(
        affinity::side(Command::new(program).args(args)),
        log,
        timeout,
        None,
    )
    .map_err(String::from)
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
) -> Result<Ran, CommandFailure> {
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
        Ok(Some(status)) => Err(CommandFailure {
            message: format!("{program} failed ({status}); see {}", log.display()),
            exit_code: status.code(),
        }),
        Ok(None) => Err(format!(
            "{program} exceeded its {timeout:?} timeout; see {}",
            log.display()
        )
        .into()),
        Err(e) => Err(format!("cannot wait for {program}: {e}").into()),
    }
}

fn post(
    sink: &mut dyn Sink,
    stage: Stage,
    body: &Value,
    log: &mut dyn Write,
) -> Result<PostOutcome, String> {
    let outcome = sink.post(stage.path(), body)?;
    let _ = writeln!(log, "ETHPROOFS {:?}: {:?}", stage, outcome);
    Ok(outcome)
}

/// Proves `job`'s block and posts its three stages to `sink`. After the proved
/// post, it runs `cli verify` and logs any verification failure.
/// Returns `None` if queued or proving reports an existing proof.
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
    let mut job = job.clone();
    if let Witness::Rpc { url, .. } = &job.witness
        && job.head_hash.is_none()
    {
        job.head_hash =
            Some(rpc::canonical_hash(url, job.block_number).ok_or_else(|| {
                format!("cannot read canonical hash for block {}", job.block_number)
            })?);
    }
    let job = &job;
    let mut timeline = Timeline::new(job.block_number, None, SystemTime::now());
    let mut outcomes = Vec::new();
    if announce(job, Stage::Queued, sink, log, &mut outcomes)? {
        return Ok(None);
    }
    let prepared = prepare(job, tools, &mut timeline).inspect_err(|error| {
        let _ = writeln!(log, "Block {} failed: {error}", job.block_number);
    })?;
    let built;
    let verifier = match verifier {
        Some(verifier) => verifier,
        None => {
            built = Verifier::build(tools, &job.elf, &job.work_dir, job.compression)?;
            &built
        }
    };
    if announce(job, Stage::Proving, sink, log, &mut outcomes)? {
        return Ok(None);
    }
    let proof = prove_input(job, tools, &prepared.input, resident, &mut timeline)?;
    let proven = Proven {
        prepared,
        proof,
        outcomes,
        timeline,
    };
    finish(job, tools, verifier, proven, sink, log)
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
    stage: Stage,
    sink: &mut dyn Sink,
    log: &mut dyn Write,
    outcomes: &mut StageOutcomes,
) -> Result<bool, String> {
    let outcome = post_status(sink, stage, job.block_ref(), log)?;
    let already_proved = outcome == PostOutcome::AlreadyProved;
    outcomes.push((stage, outcome));
    if already_proved {
        let _ = writeln!(log, "Block {} skipped: already proved", job.block_number);
    }
    Ok(already_proved)
}

fn post_status(
    sink: &mut dyn Sink,
    stage: Stage,
    block: BlockRef,
    log: &mut dyn Write,
) -> Result<PostOutcome, String> {
    let body = serde_json::to_value(block).map_err(|e| e.to_string())?;
    post(sink, stage, &body, log)
}

struct Prepared {
    block_hash: BlockHash,
    input: PathBuf,
    fetch_ms: u64,
    convert_ms: u64,
}

fn fetch_witness(
    command: &mut Command,
    log: &Path,
    rpc_url: &str,
    block: u64,
) -> Result<u64, String> {
    const RETRY_DELAY: Duration = Duration::from_millis(250);
    const RETRY_WINDOW: Duration = Duration::from_secs(4);
    let start = Instant::now();
    let needle = format!("debug_executionWitness: block not found: {block}");
    let mut deadline = None;
    let mut timeout = WITNESS_TOOL_TIMEOUT;
    let mut attempt = 1;
    loop {
        match run_command(command, log, timeout, Some(rpc_url)) {
            Ok(_) => return Ok(start.elapsed().as_millis() as u64),
            Err(error) => {
                if error.exit_code != Some(1)
                    || !std::fs::read_to_string(log).is_ok_and(|text| {
                        text.match_indices(&needle).any(|(offset, matched)| {
                            !text
                                .as_bytes()
                                .get(offset + matched.len())
                                .is_some_and(u8::is_ascii_digit)
                        })
                    })
                {
                    return Err(error.into());
                }
                let limit = *deadline.get_or_insert_with(|| Instant::now() + RETRY_WINDOW);
                if limit.saturating_duration_since(Instant::now()) <= RETRY_DELAY {
                    return Err(error.into());
                }
                thread::sleep(RETRY_DELAY);
                timeout = limit.saturating_duration_since(Instant::now());
                if timeout.is_zero() {
                    return Err(error.into());
                }
                attempt += 1;
                eprintln!(
                    "ETHPROOFS WITNESS RETRY block {block} attempt {attempt}: block not found"
                );
            }
        }
    }
}

fn prepare(job: &BlockJob, tools: &Tools, timeline: &mut Timeline) -> Result<Prepared, String> {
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
    timeline.mark(Event::FetchStart);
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
            let fetch_ms = rpc::with_relay(url, |relay_url| {
                fetch_witness(
                    affinity::side(Command::new(replay).env("NO_PROXY", "127.0.0.1").args([
                        "block".as_ref(),
                        number.as_ref(),
                        "--no-zkvm".as_ref(),
                        "--rpc-url".as_ref(),
                        relay_url.as_ref(),
                        "--cache-dir".as_ref(),
                        dir.as_os_str(),
                    ]
                        as [&std::ffi::OsStr; 7])),
                    &at(format!("fetch_{n}.log")),
                    url,
                    n,
                )
            })?;
            let cache = dir.join(format!("cache_{network}_{n}.json"));
            if !cache.is_file() {
                return Err(format!(
                    "ethrex-replay wrote no {}; see fetch_{n}.log",
                    cache.display()
                ));
            }
            (cache, fetch_ms)
        }
    };

    timeline.mark(Event::FetchEnd);
    if timeline.timestamp.is_none() {
        timeline.timestamp = cache_timestamp(&cache);
    }

    // The guest input, checked to be this block.
    let input = at(format!("input_{n}.bin"));
    let ran = run_side(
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
    let block_hash = parse::converted_hash(&ran.stdout)
        .ok_or("the converter printed no block hash; see the convert log")?;
    timeline.mark(Event::InputReady);
    Ok(Prepared {
        block_hash,
        input,
        fetch_ms,
        convert_ms: ran.ms,
    })
}

/// A trusted key built from the guest ELF before any block is proved.
pub struct Verifier {
    path: PathBuf,
    id: String,
    /// The cluster CLI path verifies the embedded statement with `--statement -`.
    cluster: bool,
}

impl Verifier {
    pub fn build(
        tools: &Tools,
        elf: &Path,
        work_dir: &Path,
        compression: u8,
    ) -> Result<Self, String> {
        let path = work_dir.join("verifier-key.bin");
        run_side(
            &tools.cli,
            &[
                "verifier-key".as_ref(),
                elf.as_os_str(),
                "-o".as_ref(),
                path.as_os_str(),
            ],
            &work_dir.join("verifier-key.log"),
            VERIFY_TIMEOUT,
        )?;
        let elf = std::fs::read(elf)
            .map_err(|e| format!("cannot read the ELF {}: {e}", elf.display()))?;
        Ok(Self {
            path,
            id: verifier_id(&elf, compression),
            cluster: false,
        })
    }

    /// Use the cluster CLI verifier for both range and one-card files.
    pub fn for_cluster(self) -> Self {
        Self {
            cluster: true,
            ..self
        }
    }
}

struct Proven {
    prepared: Prepared,
    proof: Proof,
    outcomes: StageOutcomes,
    timeline: Timeline,
}

fn finish(
    job: &BlockJob,
    tools: &Tools,
    verifier: &Verifier,
    proven: Proven,
    sink: &mut dyn Sink,
    log: &mut dyn Write,
) -> Result<Option<BlockReport>, String> {
    let Proven {
        prepared,
        proof,
        mut outcomes,
        mut timeline,
    } = proven;
    let n = job.block_number;
    let at = |name: String| job.work_dir.join(name);
    let Prepared {
        block_hash,
        fetch_ms,
        convert_ms,
        ..
    } = prepared;
    let Proof {
        path: proof_path,
        proving_time_ms,
        cycles,
        wall_ms: prove_wall_ms,
        pool_lock_ms,
    } = proof;
    let proof = std::fs::read(&proof_path)
        .map_err(|e| format!("cannot read the proof {}: {e}", proof_path.display()))?;

    let expected_hash = job.head_hash.unwrap_or(block_hash);
    let proved_hash = parse::proved_hash(&proof).ok_or("proof contains no GP2 block hash")?;
    if block_hash != expected_hash || proved_hash != expected_hash {
        let _ = writeln!(log, "ETHPROOFS SKIP REORG block {n}");
        return Ok(None);
    }

    let cycles = Some(cycles);

    // The range archive is identified by the LVBLOCK3 magic and version 0x83.
    let verifier_id = if proof.starts_with(b"LVBLOCK3\x83") {
        format!("{}:range", verifier.id)
    } else {
        verifier.id.clone()
    };
    let proved = Proved::new(
        job.block_ref(),
        proving_time_ms,
        cycles,
        &proof,
        verifier_id.clone(),
    )?;
    let proved_body = serde_json::to_value(&proved).map_err(|e| e.to_string())?;
    let proved_body_path = at(format!("proved_{n}.json"));
    std::fs::write(&proved_body_path, proved_body.to_string())
        .map_err(|e| format!("cannot write {}: {e}", proved_body_path.display()))?;
    if let Witness::Rpc { url, .. } = &job.witness {
        let canonical = rpc::canonical_hash(url, n)
            .ok_or_else(|| format!("cannot re-check canonical hash for block {n}"))?;
        if canonical != expected_hash {
            let _ = writeln!(log, "ETHPROOFS SKIP REORG block {n}");
            return Ok(None);
        }
    }
    let outcome = post(sink, Stage::Proved, &proved_body, log)?;
    if outcome != PostOutcome::AlreadyProved {
        timeline.mark(Event::ProvedPosted);
    }
    outcomes.push((Stage::Proved, outcome));

    let compression = job.compression.to_string();
    let verify_start = Instant::now();
    let verification = if verifier.cluster {
        // A range file: the public verifier checks the proof, then the
        // statement's chain configuration must be mainnet's.
        run_side(
            &tools.cli,
            &[
                "verify".as_ref(),
                proof_path.as_os_str(),
                job.elf.as_os_str(),
                "--statement".as_ref(),
                "-".as_ref(),
                "--verifier-key".as_ref(),
                verifier.path.as_os_str(),
            ],
            &at(format!("verify_{n}.log")),
            VERIFY_TIMEOUT,
        )
        .and_then(|ran| {
            let mainnet = format!("chain_config={MAINNET_CONFIG_HASH} (mainnet, chain ID 1;");
            if ran
                .stdout
                .contains("CLUSTER VERIFY ACCEPTED chain_config_status=canonical")
                && ran.stdout.contains(&mainnet)
            {
                Ok(ran)
            } else {
                Err("the range file's statement is not mainnet's chain configuration".into())
            }
        })
    } else {
        run_side(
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
        )
    };
    timeline.mark(Event::VerifyEnd);
    let verify_ms = match verification {
        Ok(ran) => ran.ms,
        Err(reason) => {
            let proof_id = match outcomes.last() {
                Some((Stage::Proved, PostOutcome::Accepted { proof_id: Some(id) })) => {
                    id.to_string()
                }
                _ => "n/a".into(),
            };
            let reason = reason.replace(['\r', '\n'], " ");
            let _ = writeln!(
                log,
                "ETHPROOFS VERIFY FAILED AFTER POST block {n} proof_id {proof_id}: {reason}"
            );
            verify_start.elapsed().as_millis() as u64
        }
    };
    let pool_lock = pool_lock_ms.map_or_else(String::new, |ms| format!(" · pool lock {ms} ms"));
    let _ = writeln!(
        log,
        "ETHPROOFS BLOCK {n}: proving_time {proving_time_ms} ms (cli wall {prove_wall_ms} ms) · \
         cycles {} · proof {} B · fetch {fetch_ms} ms · convert {convert_ms} ms · verify {verify_ms} ms{pool_lock} · {}",
        cycles.map_or("n/a".into(), |c| c.to_string()),
        proof.len(),
        printable(&proved_body),
    );

    Ok(Some(BlockReport {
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
    }))
}

fn prove_input(
    job: &BlockJob,
    tools: &Tools,
    input: &Path,
    resident: Option<&mut ResidentProver>,
    timeline: &mut Timeline,
) -> Result<Proof, String> {
    timeline.mark(Event::ProveStart);
    let proof = match resident {
        Some(prover) if timeline.artifacts.is_some() => prover
            .prove(input, job.prove_timeout)
            .and_then(|mut proof| {
                let path = job.work_dir.join(format!("proof_{}.bin", job.block_number));
                fs::rename(&proof.path, &path).map_err(|e| {
                    format!(
                        "cannot move resident proof {} to {}: {e}",
                        proof.path.display(),
                        path.display()
                    )
                })?;
                proof.path = path;
                Ok(proof)
            }),
        Some(prover) => prover.prove(input, job.prove_timeout),
        None => prove_once(job, tools, input),
    };
    timeline.mark(Event::ProveEnd);
    proof
}

fn prove_once(job: &BlockJob, tools: &Tools, input: &Path) -> Result<Proof, String> {
    let n = job.block_number;
    let proof_path = job.work_dir.join(format!("proof_{n}.bin"));
    let compression = job.compression.to_string();
    let ran = run_command(
        affinity::prover(Command::new(&tools.cli).env("LAMBDA_VM_CARDS", "0").args([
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
            as [&std::ffi::OsStr; 9])),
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

type Announcement = (BlockRef, Sender<Option<PostOutcome>>);
type PendingAnnouncement = Receiver<Option<PostOutcome>>;

fn start_announcer(
    stage: Stage,
    mut sink: Box<dyn Sink + Send>,
) -> (SyncSender<Announcement>, JoinHandle<()>) {
    let (send, receive) = mpsc::sync_channel::<Announcement>(STAGE_CAPACITY);
    let worker = thread::spawn(move || {
        for (block, reply) in receive {
            let n = block.block_number;
            let outcome = match post_status(sink.as_mut(), stage, block, &mut std::io::stderr()) {
                Ok(PostOutcome::AlreadyProved) => {
                    if stage == Stage::Queued {
                        eprintln!("Block {n} skipped: already proved");
                    } else {
                        eprintln!("Block {n} not published: already proved");
                    }
                    None
                }
                Ok(outcome) => Some(outcome),
                Err(error) => {
                    eprintln!("Block {n} failed: {error}");
                    None
                }
            };
            let _ = reply.send(outcome);
        }
    });
    (send, worker)
}

pub struct Follower {
    heads: SyncSender<(BlockJob, Timeline)>,
    workers: [JoinHandle<()>; 5],
}

impl Follower {
    pub fn enqueue(&self, job: BlockJob, timeline: Timeline) -> bool {
        self.heads.send((job, timeline)).is_ok()
    }

    /// Close admission and wait for the stages to drain and release the prover.
    pub fn shutdown(self) -> Result<(), String> {
        drop(self.heads);
        let mut result = Ok(());
        for worker in self.workers {
            if worker.join().is_err() {
                result = Err("a follower worker panicked".into());
            }
        }
        result
    }
}

/// Start the follower stages.
pub fn start_follower(
    tools: Tools,
    mut prover: Option<ResidentProver>,
    verifier: Verifier,
    queued_sink: Box<dyn Sink + Send>,
    proving_sink: Box<dyn Sink + Send>,
    mut proved_sink: Box<dyn Sink + Send>,
) -> Follower {
    let (heads, jobs) = mpsc::sync_channel::<(BlockJob, Timeline)>(STAGE_CAPACITY);
    let (ready, inputs) =
        mpsc::sync_channel::<(BlockJob, Prepared, PendingAnnouncement, Timeline)>(STAGE_CAPACITY);
    let (finished, proofs) =
        mpsc::sync_channel::<(BlockJob, Proven, PendingAnnouncement)>(STAGE_CAPACITY);
    let fetch_tools = tools.clone();
    let prove_tools = tools.clone();

    let (queued, queued_announcer) = start_announcer(Stage::Queued, queued_sink);
    let (proving, proving_announcer) = start_announcer(Stage::Proving, proving_sink);
    let fetcher = thread::spawn(move || {
        let retention = Arc::new(Mutex::new(Retention::default()));
        let mut sequence = 0;
        while let Ok(mut newest) = jobs.recv() {
            for next in jobs.try_iter().take(STAGE_CAPACITY) {
                eprintln!(
                    "Block {} skipped: newer head {} is queued",
                    newest.0.block_number, next.0.block_number
                );
                newest = next;
            }
            let (job, mut timeline) = newest;
            let (reply, receipt) = mpsc::channel();
            if queued.send((job.block_ref(), reply)).is_err() {
                break;
            }
            sequence += 1;
            timeline.artifacts = Some(BlockArtifacts {
                sequence,
                dir: job.work_dir.clone(),
                retention: Arc::clone(&retention),
            });
            match prepare(&job, &fetch_tools, &mut timeline) {
                Ok(prepared) => {
                    if ready.send((job, prepared, receipt, timeline)).is_err() {
                        break;
                    }
                }
                Err(error) => eprintln!("Block {} failed: {error}", job.block_number),
            }
        }
    });
    let prover = thread::spawn(move || {
        while let Ok(first) = inputs.recv() {
            let mut waiting = vec![first];
            waiting.extend(inputs.try_iter().take(STAGE_CAPACITY));
            while let Some((job, prepared, queued, mut timeline)) = waiting.pop() {
                let n = job.block_number;
                // Preparation can overlap queued, but a queued 409 must stop proving.
                let Ok(Some(queued)) = queued.recv() else {
                    continue;
                };
                for (skipped, _, _, _timeline) in waiting.drain(..) {
                    eprintln!(
                        "Block {} skipped: newer input {n} is ready",
                        skipped.block_number
                    );
                }
                let (reply, announced) = mpsc::channel();
                if proving.send((job.block_ref(), reply)).is_err() {
                    return;
                }
                let proof = prove_input(
                    &job,
                    &prove_tools,
                    &prepared.input,
                    prover.as_mut(),
                    &mut timeline,
                );
                match proof {
                    Ok(proof) => {
                        let proven = Proven {
                            prepared,
                            proof,
                            outcomes: vec![(Stage::Queued, queued)],
                            timeline,
                        };
                        if finished.send((job, proven, announced)).is_err() {
                            return;
                        }
                    }
                    Err(error) => eprintln!("Block {n} failed: {error}"),
                }
            }
        }
    });
    let publisher = thread::spawn(move || {
        for (job, mut proven, announced) in proofs {
            // Keep proved behind the proving POST without holding up the prover.
            let Ok(Some(proving)) = announced.recv() else {
                continue;
            };
            proven.outcomes.push((Stage::Proving, proving));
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

    Follower {
        heads,
        workers: [
            queued_announcer,
            fetcher,
            prover,
            proving_announcer,
            publisher,
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pruning_keeps_the_latest_fifty_completed_blocks() {
        let run = tempfile::tempdir().unwrap();
        let retention = Arc::new(Mutex::new(Retention::default()));
        let block = |sequence| {
            let dir = run.path().join(format!("block-{sequence}"));
            fs::create_dir(&dir).unwrap();
            fs::write(dir.join("proof.bin"), "proof").unwrap();
            BlockArtifacts {
                sequence,
                dir,
                retention: Arc::clone(&retention),
            }
        };

        let first = block(0);
        for sequence in 1..=RETAINED_BLOCKS as u64 {
            block(sequence).complete(format!("summary {sequence}"));
        }
        assert!(first.dir.join("proof.bin").exists());
        first.complete("summary 0".into());
        assert!(!run.path().join("block-0").exists());
        assert!(run.path().join("block-1/proof.bin").exists());
        assert_eq!(
            fs::read_to_string(run.path().join("blocks.log")).unwrap(),
            "summary 0\n"
        );
    }
}
