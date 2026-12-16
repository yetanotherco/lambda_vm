//! One block, start to end: queued, witness, input, proving, proof, cycles,
//! proved, local verification. The prover runs as the `cli` binary, so the
//! proof and its time are those of the binary we benchmark.

use std::collections::{BTreeMap, VecDeque};
use std::fs::{self, OpenOptions};
use std::io::{self, BufReader, Read, Seek, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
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
// Mainnet's canonical hash from KNOWN_CHAINS in executor/src/ethrex_output.rs.
pub const MAINNET_CONFIG_HASH: &str =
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
    /// The run's fixed-key entries. With it the cli proves with `--fixed`:
    /// an eligible block proves on route 2's fixed chain. A fixed file of a
    /// READY entry (loaded by the verifier) is verified before it is posted;
    /// any other is posted at once, its entry derived on [`Self::derive`],
    /// then verified ([`Deriver`]).
    pub fixed: Option<crate::fixed::Catalog>,
    /// The cuda-less `cli` the fixed verifier runs (the verifier is CPU-only;
    /// the entries are built by it: the chain-code stamp names its features).
    /// Required with fixed entries.
    pub verifier_cli: Option<PathBuf>,
    /// Where a missing entry is derived (`cli fixed-key`), off the proving
    /// hosts. Required with fixed entries.
    pub derive: Option<crate::fixed::DeriveHost>,
}

/// A compression code as the prover names it: 1 to 5, and 6, c5w3 (the
/// fixed chain's wide final; only a fixed file carries it).
fn compression_word(code: u8) -> String {
    match code {
        6 => "c5w3".into(),
        code => format!("c{code}"),
    }
}

/// Where the block's witness comes from.
#[derive(Clone, Debug)]
pub enum Witness {
    /// An `ethrex-replay` cache JSON already on disk.
    Cache(PathBuf),
    /// Fetched by `ethrex-replay block <n> --no-zkvm --rpc-url <url>`; the node must
    /// serve `debug_executionWitness` (reth, ethrex) or `eth_getProof`. A call
    /// the node at `url` fails goes to `fallback`, when there is one.
    Rpc {
        url: String,
        fallback: Option<String>,
        network: String,
    },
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
    /// `cli prove --compression` (1 to 5).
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
    /// The first proved request starts: every check before it has passed.
    ProvedSendStart,
    ProvedPosted,
    VerifyEnd,
}

impl Event {
    const ALL: [(Self, &'static str); 9] = [
        (Self::HeadSeen, "head_seen"),
        (Self::FetchStart, "fetch_start"),
        (Self::FetchEnd, "fetch_end"),
        (Self::InputReady, "input_ready"),
        (Self::ProveStart, "prove_start"),
        (Self::ProveEnd, "prove_end"),
        (Self::ProvedSendStart, "proved_send_start"),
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
    /// Directories whose removal failed, retried after each later block.
    failed: VecDeque<(PathBuf, String)>,
}

struct BlockArtifacts {
    sequence: u64,
    dir: PathBuf,
    retention: Arc<Mutex<Retention>>,
}

impl BlockArtifacts {
    /// Runs from `Timeline::drop`: it must not panic, also after a panic
    /// elsewhere poisoned the lock.
    fn complete(self, summary: String) {
        let mut retention = self
            .retention
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        retention
            .complete
            .insert(self.sequence, (self.dir, summary));
        let mut due: Vec<_> = retention.failed.drain(..).collect();
        while retention.complete.len() > RETAINED_BLOCKS {
            let Some((_, entry)) = retention.complete.pop_first() else {
                break;
            };
            due.push(entry);
        }
        for (dir, summary) in due {
            if let Err(error) = prune_block(&dir, &summary) {
                eprintln!(
                    "Cannot prune block directory {}: {error}; retrying after the next block",
                    dir.display()
                );
                retention.failed.push_back((dir, summary));
            }
        }
        while retention.failed.len() > RETAINED_BLOCKS {
            if let Some((dir, _)) = retention.failed.pop_front() {
                eprintln!("ETHPROOFS PRUNE GAVE UP on {}", dir.display());
            }
        }
    }
}

/// The size past which a run's log moves to `<name>.1`.
pub(crate) const LOG_CAP: u64 = 64 << 20;

/// An append-only log that moves itself to `<name>.1`, replacing the
/// previous one, when a write would take it past its cap: at most two caps
/// on disk.
pub(crate) struct CappedLog {
    path: PathBuf,
    file: fs::File,
    size: u64,
    cap: u64,
}

impl CappedLog {
    pub(crate) fn open(path: PathBuf, cap: u64) -> io::Result<Self> {
        let file = OpenOptions::new().create(true).append(true).open(&path)?;
        let size = file.metadata()?.len();
        Ok(Self {
            path,
            file,
            size,
            cap,
        })
    }

    pub(crate) fn write(&mut self, bytes: &[u8]) -> io::Result<()> {
        if self.size > 0 && self.size.saturating_add(bytes.len() as u64) > self.cap {
            let mut previous = self.path.clone().into_os_string();
            previous.push(".1");
            match fs::rename(&self.path, previous) {
                // Gone already: removed, or moved by a rotation whose reopen
                // failed. Nothing to keep; reopen.
                Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(error),
                _ => {}
            }
            // Until a reopen succeeds, every write retries it: none lands in
            // the file just moved, and the path does not stay missing.
            self.size = self.cap.max(1);
            self.file = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&self.path)?;
            self.size = 0;
        }
        self.file.write_all(bytes)?;
        self.size += bytes.len() as u64;
        Ok(())
    }
}

fn prune_block(dir: &Path, summary: &str) -> io::Result<()> {
    if !dir.try_exists()? {
        return Ok(());
    }
    // Removed first: a failed removal is retried, and logs its summary once.
    fs::remove_dir_all(dir)?;
    let log = dir.with_file_name("blocks.log");
    if let Err(error) = CappedLog::open(log, LOG_CAP)
        .and_then(|mut log| log.write(format!("{summary}\n").as_bytes()))
    {
        eprintln!("Cannot log the pruned block {}: {error}", dir.display());
    }
    Ok(())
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
        &[],
    )
    .map_err(String::from)
}

pub fn without_secrets(command: &mut Command) -> &mut Command {
    command
        .env_remove("ETHPROOFS_API_KEY")
        .env_remove("ETHPROOFS_RPC_URL")
        .env_remove("ETHPROOFS_RPC_URL_FALLBACK")
        .env_remove("ETHPROOFS_RPC_WS_URL")
        .env_remove("SLACK_WEBHOOK_URL")
}

fn run_command(
    command: &mut Command,
    log: &Path,
    timeout: Duration,
    redact: &[&str],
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
        // Longest first: a URL that starts another would otherwise leave
        // the longer one's tail, where a key lives.
        let mut urls: Vec<_> = redact.iter().filter(|url| !url.is_empty()).collect();
        urls.sort_by_key(|url| std::cmp::Reverse(url.len()));
        Ok(urls.into_iter().fold(text.into_owned(), |text, url| {
            text.replace(url, "[redacted RPC URL]")
        }))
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

/// Posts the proved body after `check`, noting in `timeline` when the first
/// request is dispatched: after every check, the sink's budget included, so
/// a post stopped before it sends anything leaves the mark unset. A retry
/// does not move it.
fn post_proved(
    sink: &mut dyn Sink,
    body: &Value,
    log: &mut dyn Write,
    timeline: &mut Timeline,
    check: &mut dyn FnMut() -> Result<(), String>,
) -> Result<PostOutcome, String> {
    let mark = &mut timeline.events[Event::ProvedSendStart as usize];
    post_checked(sink, Stage::Proved, body, log, check, &mut || {
        mark.get_or_insert_with(SystemTime::now);
    })
}

fn post(
    sink: &mut dyn Sink,
    stage: Stage,
    body: &Value,
    log: &mut dyn Write,
) -> Result<PostOutcome, String> {
    post_checked(sink, stage, body, log, &mut || Ok(()), &mut || {})
}

fn post_checked(
    sink: &mut dyn Sink,
    stage: Stage,
    body: &Value,
    log: &mut dyn Write,
    before_send: &mut dyn FnMut() -> Result<(), String>,
    sending: &mut dyn FnMut(),
) -> Result<PostOutcome, String> {
    let outcome = sink.post_checked(stage.path(), body, before_send, sending)?;
    let _ = writeln!(log, "ETHPROOFS {:?}: {:?}", stage, outcome);
    Ok(outcome)
}

/// Proves `job`'s block with a one-shot prover and posts its three stages to
/// `sink`, one after the other: the library's simple form (the client runs
/// every block through [`start_follower`]). After the proved post, it runs
/// `cli verify` and logs any verification failure. Returns `None` if a post
/// reports an existing proof or the block was replaced.
pub fn run_block(
    job: &BlockJob,
    tools: &Tools,
    sink: &mut dyn Sink,
    log: &mut dyn Write,
) -> Result<Option<BlockReport>, String> {
    check_submittable(job, sink)?;
    let mut job = job.clone();
    if let Witness::Rpc { url, fallback, .. } = &job.witness
        && job.head_hash.is_none()
    {
        job.head_hash = Some(
            rpc::canonical_hash(
                url,
                fallback.as_deref(),
                job.block_number,
                Instant::now() + rpc::LOOKUP_BUDGET,
            )
            .ok_or_else(|| format!("cannot read canonical hash for block {}", job.block_number))?,
        );
    }
    let job = &job;
    let mut timeline = Timeline::new(job.block_number, None, SystemTime::now());
    let mut statuses = Statuses::default();
    if announce(job, Stage::Queued, sink, log, &mut statuses.outcomes)? {
        return Ok(None);
    }
    let prepared = prepare(job, tools, &mut timeline)
        .and_then(|prepared| check_head(job, &prepared).map(|()| prepared))
        .inspect_err(|error| {
            let _ = writeln!(log, "Block {} failed: {error}", job.block_number);
        })?;
    let verifier = Verifier::build(tools, &job.elf, &job.work_dir, job.compression)?.with_fixed(
        tools,
        &job.elf,
        &job.work_dir,
    )?;
    if announce(job, Stage::Proving, sink, log, &mut statuses.outcomes)? {
        return Ok(None);
    }
    let proof = prove_input(job, tools, &prepared.input, None, &mut timeline)?;
    let proven = Proven {
        prepared,
        proof,
        statuses,
        timeline,
    };
    Ok(match finish(job, tools, &verifier, proven, sink, log)? {
        Finished::Report(report) => Some(report),
        Finished::Replaced | Finished::AlreadyProved => None,
    })
}

type StageOutcomes = Vec<(Stage, PostOutcome)>;

/// One block's status replies: those that have arrived, and the receipts of
/// posts still in flight. Polled, never waited on.
#[derive(Default)]
struct Statuses {
    outcomes: StageOutcomes,
    pending: Vec<(Stage, Receipt)>,
}

impl Statuses {
    /// Reads every reply that has arrived; true once one of them is a 409.
    fn already_proved(&mut self) -> bool {
        let outcomes = &mut self.outcomes;
        self.pending
            .retain(|(stage, receipt)| match receipt.try_recv() {
                Ok(Some(outcome)) => {
                    outcomes.push((*stage, outcome));
                    false
                }
                Ok(None) | Err(TryRecvError::Disconnected) => false,
                Err(TryRecvError::Empty) => true,
            });
        self.outcomes
            .iter()
            .any(|(_, outcome)| *outcome == PostOutcome::AlreadyProved)
    }
}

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

/// Replay talks only to the loopback relay: no proxy, in either spelling of
/// the variables.
fn replay_command(replay: &Path, number: &str, relay_url: &str, cache_dir: &Path) -> Command {
    let mut command = Command::new(replay);
    for proxy in ["HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"] {
        command
            .env_remove(proxy)
            .env_remove(proxy.to_ascii_lowercase());
    }
    command
        .env("NO_PROXY", "127.0.0.1")
        .env("no_proxy", "127.0.0.1")
        .args([
            "block",
            number,
            "--no-zkvm",
            "--rpc-url",
            relay_url,
            "--cache-dir",
        ])
        .arg(cache_dir);
    command
}

/// Runs `ethrex-replay` until the stage `deadline`. While the RPC node lags
/// the head ("block not found"), another attempt starts every 250 ms for up
/// to 4 s after the first such reply. That window bounds only when an attempt
/// may start: each attempt may run until the stage deadline.
fn fetch_witness(
    command: &mut Command,
    log: &Path,
    rpc_urls: &[&str],
    block: u64,
    deadline: Instant,
) -> Result<u64, String> {
    const RETRY_DELAY: Duration = Duration::from_millis(250);
    const RETRY_WINDOW: Duration = Duration::from_secs(4);
    let start = Instant::now();
    let needle = format!("debug_executionWitness: block not found: {block}");
    let lagging = |error: &CommandFailure| {
        error.exit_code == Some(1)
            && std::fs::read_to_string(log).is_ok_and(|text| {
                text.match_indices(&needle).any(|(offset, matched)| {
                    !text
                        .as_bytes()
                        .get(offset + matched.len())
                        .is_some_and(u8::is_ascii_digit)
                })
            })
    };
    let mut retry_until = None;
    let mut attempt = 1;
    loop {
        let timeout = deadline.saturating_duration_since(Instant::now());
        let error = match run_command(command, log, timeout, rpc_urls) {
            Ok(_) => return Ok(start.elapsed().as_millis() as u64),
            Err(error) => error,
        };
        if !lagging(&error) {
            return Err(error.into());
        }
        let until = *retry_until.get_or_insert_with(|| Instant::now() + RETRY_WINDOW);
        let next = Instant::now() + RETRY_DELAY;
        if next >= until || next >= deadline {
            return Err(error.into());
        }
        thread::sleep(RETRY_DELAY);
        attempt += 1;
        eprintln!("ETHPROOFS WITNESS RETRY block {block} attempt {attempt}: block not found");
    }
}

fn prepare(job: &BlockJob, tools: &Tools, timeline: &mut Timeline) -> Result<Prepared, String> {
    if !(1..=5).contains(&job.compression) {
        return Err(format!(
            "compression {} is not a profile (1 to 5)",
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
        Witness::Rpc {
            url,
            fallback,
            network,
        } => {
            let replay = tools
                .replay
                .as_ref()
                .ok_or("an RPC witness needs the ethrex-replay binary")?;
            let dir = at("cache".into());
            std::fs::create_dir_all(&dir)
                .map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
            let number = n.to_string();
            let deadline = Instant::now() + WITNESS_TOOL_TIMEOUT;
            let fallback = fallback.as_deref();
            let fetch_ms = rpc::with_relay(url, fallback, deadline, |relay_url| {
                fetch_witness(
                    affinity::side(&mut replay_command(replay, &number, relay_url, &dir)),
                    &at(format!("fetch_{n}.log")),
                    &[Some(url.as_str()), fallback]
                        .into_iter()
                        .flatten()
                        .collect::<Vec<_>>(),
                    n,
                    deadline,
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

/// A head replaced at its height since it was selected is refused before the
/// proving post and before proving. `finish` checks again before posting.
fn check_head(job: &BlockJob, prepared: &Prepared) -> Result<(), String> {
    match job.head_hash {
        Some(head) if head != prepared.block_hash => Err(format!(
            "ETHPROOFS SKIP REORG block {}: the witness is block {}, not the selected head {}",
            job.block_number,
            parse::hex(&prepared.block_hash),
            parse::hex(&head)
        )),
        _ => Ok(()),
    }
}

/// A cached witness carries no independent canonical hash: its proof may be
/// printed in a dry run, never submitted.
fn check_submittable(job: &BlockJob, sink: &dyn Sink) -> Result<(), String> {
    match job.witness {
        Witness::Cache(_) if !sink.dry_run() => Err(format!(
            "block {}: a cached witness is never submitted, only the RPC confirms the block is canonical",
            job.block_number
        )),
        _ => Ok(()),
    }
}

/// The primary's canonical hash at the job's height, when the job reads the
/// chain: adopting a replacement block as the head never asks the fallback.
fn canonical_of(job: &BlockJob) -> Option<BlockHash> {
    match &job.witness {
        Witness::Rpc { url, .. } => rpc::canonical_hash(
            url,
            None,
            job.block_number,
            Instant::now() + rpc::LOOKUP_BUDGET,
        ),
        Witness::Cache(_) => None,
    }
}

/// Finds `program` the way `Command::new` does: a name without a `/` in the
/// directories of `search` (the `PATH` value), in order, the first
/// executable file; any other path as given.
pub fn find_program(program: &Path, search: Option<&std::ffi::OsStr>) -> Result<PathBuf, String> {
    if program.as_os_str().as_encoded_bytes().contains(&b'/') {
        return Ok(program.to_owned());
    }
    search
        .into_iter()
        .flat_map(std::env::split_paths)
        .map(|dir| dir.join(program))
        .find(|candidate| is_executable(candidate))
        .ok_or_else(|| format!("{} is not an executable on PATH", program.display()))
}

/// A file this process may execute, by its effective user and groups, as
/// the shell's search decides.
#[cfg(unix)]
fn is_executable(path: &Path) -> bool {
    use std::os::unix::ffi::OsStrExt;
    let Ok(name) = std::ffi::CString::new(path.as_os_str().as_bytes()) else {
        return false;
    };
    // SAFETY: `name` is a NUL-terminated path that lives across the call.
    path.is_file()
        && unsafe { libc::faccessat(libc::AT_FDCWD, name.as_ptr(), libc::X_OK, libc::AT_EACCESS) }
            == 0
}

#[cfg(not(unix))]
fn is_executable(path: &Path) -> bool {
    path.is_file()
}

/// Copies `path` into `dir` under a name led by its BLAKE3 digest, read-only,
/// and returns the copy. A run uses the copy for every process, so replacing
/// the original (a rebuild in the same checkout) changes nothing in the run.
pub fn snapshot(path: &Path, dir: &Path) -> Result<PathBuf, String> {
    let name = path
        .file_name()
        .ok_or_else(|| format!("{} names no file", path.display()))?;
    fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let copying = dir.join(".copying");
    fs::copy(path, &copying).map_err(|e| format!("cannot copy {}: {e}", path.display()))?;
    let mut hasher = blake3::Hasher::new();
    fs::File::open(&copying)
        .and_then(|mut file| io::copy(&mut file, &mut hasher))
        .map_err(|e| format!("cannot read {}: {e}", copying.display()))?;
    let digest = hasher.finalize().to_hex();
    let mut pinned = std::ffi::OsString::from(format!("{}-", &digest[..16]));
    pinned.push(name);
    let pinned = dir.join(pinned);
    let mut permissions = fs::metadata(&copying)
        .map_err(|e| format!("cannot read {}: {e}", copying.display()))?
        .permissions();
    permissions.set_readonly(true);
    fs::set_permissions(&copying, permissions)
        .and_then(|()| fs::rename(&copying, &pinned))
        .map_err(|e| format!("cannot pin {}: {e}", pinned.display()))?;
    Ok(pinned)
}

/// A trusted key built from the guest ELF before any block is proved.
pub struct Verifier {
    path: PathBuf,
    id: String,
    /// The guest's part of the id, before the compression.
    elf_id: String,
    /// The resident fixed verifier, with fixed entries.
    fixed: Option<Arc<Mutex<crate::fixed::ResidentVerifier>>>,
    /// Derives and verifies the posted fixed files of missing entries.
    deriver: Option<Deriver>,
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
        let id = verifier_id(&elf, compression);
        Ok(Self {
            path,
            elf_id: id
                .rsplit_once(':')
                .map_or_else(String::new, |(elf, _)| elf.to_owned()),
            id,
            fixed: None,
            deriver: None,
            cluster: false,
        })
    }

    /// With fixed entries: the resident fixed verifier (the cuda-less
    /// `verifier_cli`) over the run's pinned entries, and the deriver of
    /// missing entries on the derive host. Unchanged without fixed entries.
    pub fn with_fixed(self, tools: &Tools, elf: &Path, run_dir: &Path) -> Result<Self, String> {
        let Some(catalog) = &tools.fixed else {
            return Ok(self);
        };
        let cli = tools
            .verifier_cli
            .as_ref()
            .ok_or("fixed entries need the cuda-less verifier cli")?;
        let derive = tools
            .derive
            .clone()
            .ok_or("fixed entries need a derive host")?;
        // The derive host must run the verifier's build: its entries are
        // loaded keyed only under this build's chain code.
        let want = format!(
            "{:x}",
            <sha2::Sha256 as sha2::Digest>::digest(
                fs::read(cli).map_err(|e| format!("cannot read {}: {e}", cli.display()))?
            )
        );
        let dir = run_dir.join("fixed-derive");
        fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
        let cli_checked = match derive.cli_digest(&dir.join("cli-digest.log")) {
            Ok(digest) if digest == want => true,
            Ok(digest) => {
                return Err(format!(
                    "the derive host's cli {} (sha256 {digest}) is not the verifier's build \
                     (sha256 {want})",
                    derive.cli
                ));
            }
            Err(crate::fixed::DeriveError::Failed(why)) => return Err(why),
            Err(why) => {
                eprintln!(
                    "ETHPROOFS ALERT FIXED DERIVE HOST DOWN at start: {why}; its cli is checked \
                     before the first derivation"
                );
                false
            }
        };
        let resident = Arc::new(Mutex::new(crate::fixed::ResidentVerifier::start(
            cli,
            elf,
            catalog.clone(),
            &run_dir.join("fixed-verifier.log"),
        )?));
        let elf_blake3 = blake3::hash(
            &fs::read(elf).map_err(|e| format!("cannot read {}: {e}", elf.display()))?,
        )
        .to_hex()
        .to_string();
        let deriver = Deriver::start(DeriverParts {
            resident: Arc::clone(&resident),
            catalog: catalog.clone(),
            host: derive,
            want,
            cli_checked,
            elf: elf.to_owned(),
            elf_blake3,
            dir,
            pending: run_dir.parent().unwrap_or(run_dir).join("fixed-pending"),
        })?;
        Ok(Self {
            fixed: Some(resident),
            deriver: Some(deriver),
            ..self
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

/// What became of a finished proof.
enum Finished {
    Report(BlockReport),
    /// Not published: the block was replaced.
    Replaced,
    /// Not published: a status post answered 409.
    AlreadyProved,
}

struct Proven {
    prepared: Prepared,
    proof: Proof,
    statuses: Statuses,
    timeline: Timeline,
}

fn finish(
    job: &BlockJob,
    tools: &Tools,
    verifier: &Verifier,
    proven: Proven,
    sink: &mut dyn Sink,
    log: &mut dyn Write,
) -> Result<Finished, String> {
    let Proven {
        prepared,
        proof,
        mut statuses,
        mut timeline,
    } = proven;
    check_submittable(job, sink)?;
    let n = job.block_number;
    let skip_proved = |log: &mut dyn Write| {
        let _ = writeln!(log, "Block {n} not published: already proved");
        Ok(Finished::AlreadyProved)
    };
    if statuses.already_proved() {
        return skip_proved(log);
    }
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
        fixed_entry,
    } = proof;
    let proof = std::fs::read(&proof_path)
        .map_err(|e| format!("cannot read the proof {}: {e}", proof_path.display()))?;
    let kind = parse::file_kind(&proof)
        .ok_or("the proof's LVBLOCK3 header names no version this client publishes")?;

    // The proof's own header must name the configured profile and the
    // selected block, or nothing is posted.
    let profile = parse::proof_profile(&proof).ok_or("the proof has no LVBLOCK3 header")?;
    // A fixed chain asked for 5 may take c5w3 (6) for its tuple.
    let c5w3 = kind == parse::FileKind::Fixed && profile == 6 && job.compression == 5;
    if profile != job.compression && !c5w3 {
        return Err(format!(
            "the proof's compression profile {profile} is not the configured {}",
            job.compression
        ));
    }
    let expected_hash = job.head_hash.unwrap_or(block_hash);
    if block_hash != expected_hash {
        let _ = writeln!(log, "ETHPROOFS SKIP REORG block {n}");
        return Ok(Finished::Replaced);
    }
    let proved_hash = parse::proved_hash(&proof).ok_or("proof contains no GP2 block hash")?;
    if proved_hash != expected_hash {
        return Err(format!(
            "ETHPROOFS PROOF HASH MISMATCH block {n}: the proof names block {}, not {}",
            parse::hex(&proved_hash),
            parse::hex(&expected_hash)
        ));
    }

    let cycles = Some(cycles);

    // A fixed-chain file of a READY entry (loaded by the verifier) is
    // verified BEFORE the post: its verified output must name this block on
    // mainnet. Any other fixed file is posted at once; its entry is derived
    // and the file verified after the post ([`Deriver`]).
    let proof_blake3 = blake3::hash(&proof).to_hex().to_string();
    let mut miss = None;
    let fixed = match kind {
        parse::FileKind::Fixed => {
            let (resident, catalog) = match (&verifier.fixed, &tools.fixed) {
                (Some(resident), Some(catalog)) => (resident, catalog),
                _ => {
                    return Err(format!(
                        "ETHPROOFS FIXED VERIFY FAILED block {n}: a fixed-chain file, and this \
                         client has no fixed entries"
                    ));
                }
            };
            let name = fixed_entry.clone().ok_or_else(|| {
                format!(
                    "ETHPROOFS FIXED VERIFY FAILED block {n}: the prover named no fixed entry \
                     for its fixed-chain file"
                )
            })?;
            if catalog.digest(&name).is_none() {
                miss = Some(name);
                None
            } else {
                let verify_start = Instant::now();
                let fixed = verify_fixed(
                    resident,
                    &name,
                    &proof_path,
                    &proof_blake3,
                    profile,
                    expected_hash,
                )
                .map_err(|e| format!("ETHPROOFS FIXED VERIFY FAILED block {n}: {e}"))?;
                timeline.mark(Event::VerifyEnd);
                let _ = writeln!(
                    log,
                    "ETHPROOFS FIXED VERIFIED block {n}: entry {} ({}) in {} ms",
                    fixed.name,
                    fixed.entry_blake3,
                    verify_start.elapsed().as_millis()
                );
                Some((fixed, verify_start.elapsed().as_millis() as u64))
            }
        }
        parse::FileKind::Block | parse::FileKind::Range => None,
    };

    // The range archive by its kind (0x83 or 0x84); the fixed file by its
    // entry: its catalog name and the BLAKE3 of the entry's bytes.
    let verifier_id = match (kind, &fixed) {
        // The file's own compression (5, or c5w3 for a tuple that takes it).
        (_, Some((fixed, _))) => format!(
            "{}:{}:fixed:{}:entry-blake3:{}",
            verifier.elf_id,
            compression_word(profile),
            fixed.name,
            fixed.entry_blake3
        ),
        // Posted before its entry is ready: the name only.
        (parse::FileKind::Fixed, None) => format!(
            "{}:{}:fixed:{}",
            verifier.elf_id,
            compression_word(profile),
            miss.as_deref().unwrap_or("unnamed")
        ),
        (parse::FileKind::Range, None) => format!("{}:range", verifier.id),
        _ => verifier.id.clone(),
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
    // Before every send, retries included: the block must still be
    // canonical, and no status post may have answered 409 meanwhile.
    let mut replaced = None;
    let mut already_proved = false;
    // A lookup never outlives the post's own budget.
    let publish_by = Instant::now() + crate::client::POST_BUDGET;
    let outcome = post_proved(sink, &proved_body, log, &mut timeline, &mut || {
        if let Witness::Rpc { url, fallback, .. } = &job.witness {
            match rpc::canonical_hash(url, fallback.as_deref(), n, publish_by) {
                Some(canonical) if canonical == expected_hash => {}
                Some(canonical) => {
                    replaced = Some(canonical);
                    return Err(format!("block {n} is now {}", parse::hex(&canonical)));
                }
                None => return Err(format!("cannot re-check canonical hash for block {n}")),
            }
        }
        already_proved = statuses.already_proved();
        if already_proved {
            return Err(format!("block {n} is already proved"));
        }
        Ok(())
    });
    if let Some(canonical) = replaced {
        // The canonical block is not proved: the next selected head is.
        let _ = writeln!(
            log,
            "ETHPROOFS SKIP REORG block {n}: the proved block was replaced by {}, which is not proved",
            parse::hex(&canonical)
        );
        return Ok(Finished::Replaced);
    }
    if already_proved {
        return skip_proved(log);
    }
    let outcome = outcome?;
    let mut outcomes = statuses.outcomes;
    if outcome != PostOutcome::AlreadyProved {
        timeline.mark(Event::ProvedPosted);
    }
    outcomes.push((Stage::Proved, outcome));

    let compression = job.compression.to_string();
    let verify_start = Instant::now();
    // A queued check has not happened: no verify end on the timeline.
    let mut queued_check = false;
    let verification = if let Some((_, ms)) = fixed {
        // Verified before the post.
        Ok(ms)
    } else if let Some(name) = miss {
        // Posted: the entry is derived and the posted bytes verified in the
        // background, one derivation at a time.
        let proof_id = match outcomes.last() {
            Some((Stage::Proved, PostOutcome::Accepted { proof_id: Some(id) })) => id.to_string(),
            _ => "n/a".into(),
        };
        let _ = writeln!(
            log,
            "ETHPROOFS FIXED POSTED BEFORE CHECK block {n}: entry {name} not ready; derive and \
             verify queued"
        );
        // Never an error of the block: it is posted. Persisted first, so a
        // restart resumes it.
        let queued = verifier
            .deriver
            .as_ref()
            .ok_or_else(|| "no deriver".to_string())
            .and_then(|deriver| {
                deriver.queue(
                    DeriveTask {
                        block: n,
                        name: name.clone(),
                        proof_blake3: proof_blake3.clone(),
                        compression: profile,
                        expected_hash: parse::hex(&expected_hash),
                        proof_id: proof_id.clone(),
                        elf_blake3: String::new(),
                    },
                    &proof,
                )
            });
        if let Err(why) = queued {
            let _ = writeln!(
                log,
                "ETHPROOFS FIXED CHECK NOT DONE block {n} proof_id {proof_id}: {why}"
            );
        }
        queued_check = true;
        Ok(0)
    } else if verifier.cluster {
        // A cluster run's file, a range archive or a one-card file: the
        // verifier reads the kind from its header and checks the proof, then
        // the statement's chain configuration must be mainnet's.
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
                Err("the proof's statement is not mainnet's chain configuration".into())
            }
        })
        .map(|ran| ran.ms)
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
        .map(|ran| ran.ms)
    };
    if fixed.is_none() && !queued_check {
        timeline.mark(Event::VerifyEnd);
    }
    let verify_ms = match verification {
        Ok(ms) => ms,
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

    Ok(Finished::Report(BlockReport {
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

/// A fixed-chain file verified under its ready entry.
struct FixedVerified {
    /// The entry's catalog name (`cli prove --fixed`'s `Fixed entry:`).
    name: String,
    /// The BLAKE3 of the entry's bytes, in hex: the published id names it.
    entry_blake3: String,
}

/// The fixed verify of the ready entry `name` by the resident verifier: the
/// reply echoes the BLAKE3 of the posted bytes (`proof_blake3`), the entry's
/// and the file's `compression`; the verified output must name the selected
/// block and mainnet's chain configuration.
fn verify_fixed(
    resident: &Mutex<crate::fixed::ResidentVerifier>,
    name: &str,
    proof_path: &Path,
    proof_blake3: &str,
    compression: u8,
    expected_hash: BlockHash,
) -> Result<FixedVerified, String> {
    let mut resident = resident.lock().unwrap_or_else(PoisonError::into_inner);
    let accepted = resident.verify(name, proof_path, proof_blake3, compression, VERIFY_TIMEOUT)?;
    check_accepted(&accepted, expected_hash)?;
    let entry_blake3 = resident
        .catalog()
        .digest(name)
        .ok_or_else(|| format!("no ready entry {name}"))?;
    Ok(FixedVerified {
        name: name.to_owned(),
        entry_blake3,
    })
}

/// An accepted verdict must name mainnet's chain configuration and the
/// selected block.
fn check_accepted(
    accepted: &crate::fixed::Accepted,
    expected_hash: BlockHash,
) -> Result<(), String> {
    if accepted.chain_config_hash != MAINNET_CONFIG_HASH {
        return Err("the verified statement is not mainnet's chain configuration".into());
    }
    if accepted.block_hash != expected_hash {
        return Err(format!(
            "the verified output names block {}, not {}",
            parse::hex(&accepted.block_hash),
            parse::hex(&expected_hash)
        ));
    }
    Ok(())
}

/// A posted fixed file whose entry was not ready: the record persisted
/// beside its bytes (`<pending>/<key>.json` and `.bin`) until its outcome.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub(crate) struct DeriveTask {
    block: u64,
    name: String,
    proof_blake3: String,
    compression: u8,
    /// The selected block's hash, in hex.
    expected_hash: String,
    proof_id: String,
    /// The guest it was proved for (a resumed task needs the same).
    elf_blake3: String,
}

impl DeriveTask {
    fn key(&self) -> String {
        format!(
            "{}-{}",
            self.block,
            &self.proof_blake3[..16.min(self.proof_blake3.len())]
        )
    }
}

/// How long a stopping client waits for the queued checks; what is left
/// stays persisted and resumes at the next start.
const DRAIN_BOUND: Duration = Duration::from_secs(600);

struct DeriverParts {
    resident: Arc<Mutex<crate::fixed::ResidentVerifier>>,
    catalog: crate::fixed::Catalog,
    host: crate::fixed::DeriveHost,
    /// The verifier cli's SHA-256: the derive host's cli must have it.
    want: String,
    cli_checked: bool,
    elf: PathBuf,
    elf_blake3: String,
    /// The run's derive logs and quarantine.
    dir: PathBuf,
    /// The queue, persisted beside the run directories (a restart's run
    /// resumes it).
    pending: PathBuf,
}

/// One thread that derives missing entries on the derive host, one at a time
/// in posting order, and checks each posted file. A task whose entry is
/// ready by its turn (an earlier task of the tuple derived it) is only
/// verified, so a tuple is derived once. A derived entry is READY only after
/// its own file's check passes (else quarantined). Each outcome is one line
/// on stderr and in `<run>/fixed-derive/derive.log`:
/// - `ETHPROOFS FIXED VERIFIED AFTER POST`: checked;
/// - `ETHPROOFS VERIFY FAILED AFTER POST`: the file was refused (invalid);
/// - `ETHPROOFS FIXED DERIVE HOST DOWN` (after one retry), `... DERIVE TIMED
///   OUT`, `... DERIVE FAILED`, `... CHECK NOT DONE`: no verdict.
///
/// Each task is persisted until its outcome; a client that stops waits at
/// most [`DRAIN_BOUND`] for the queue, never on a stalled host.
pub(crate) struct Deriver {
    tx: Option<Sender<String>>,
    done: Receiver<()>,
    pending: PathBuf,
    elf_blake3: String,
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, bytes)
        .and_then(|()| fs::rename(&tmp, path))
        .map_err(|e| format!("cannot write {}: {e}", path.display()))
}

impl Deriver {
    fn start(parts: DeriverParts) -> Result<Self, String> {
        fs::create_dir_all(&parts.pending)
            .map_err(|e| format!("cannot create {}: {e}", parts.pending.display()))?;
        let (tx, rx) = mpsc::channel::<String>();
        let (done_tx, done) = mpsc::channel();
        // Tasks left by an earlier run go first.
        let mut left: Vec<PathBuf> = fs::read_dir(&parts.pending)
            .map_err(|e| format!("cannot read {}: {e}", parts.pending.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "json"))
            .collect();
        left.sort();
        for path in left {
            if let Some(key) = path.file_stem().and_then(|s| s.to_str()) {
                eprintln!("ETHPROOFS FIXED CHECK RESUMED {key}");
                let _ = tx.send(key.to_owned());
            }
        }
        let pending = parts.pending.clone();
        let elf_blake3 = parts.elf_blake3.clone();
        thread::Builder::new()
            .name("fixed-deriver".into())
            .spawn(move || {
                let mut parts = parts;
                for key in rx {
                    let line = run_task(&mut parts, &key);
                    eprintln!("{line}");
                    if let Ok(mut f) = OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(parts.dir.join("derive.log"))
                    {
                        let _ = writeln!(f, "{line}");
                    }
                    let _ = fs::remove_file(parts.pending.join(format!("{key}.json")));
                    let _ = fs::remove_file(parts.pending.join(format!("{key}.bin")));
                }
                let _ = done_tx.send(());
            })
            .map_err(|e| format!("cannot start the deriver: {e}"))?;
        Ok(Self {
            tx: Some(tx),
            done,
            pending,
            elf_blake3,
        })
    }

    /// Persist the task and its posted bytes, then queue it.
    fn queue(&self, mut task: DeriveTask, proof: &[u8]) -> Result<(), String> {
        task.elf_blake3 = self.elf_blake3.clone();
        let key = task.key();
        write_atomic(&self.pending.join(format!("{key}.bin")), proof)?;
        let record = serde_json::to_vec(&task).map_err(|e| e.to_string())?;
        write_atomic(&self.pending.join(format!("{key}.json")), &record)?;
        self.tx
            .as_ref()
            .and_then(|tx| tx.send(key).ok())
            .ok_or_else(|| "the deriver has stopped; the check resumes at the next start".into())
    }
}

impl Drop for Deriver {
    fn drop(&mut self) {
        drop(self.tx.take());
        if self.done.recv_timeout(DRAIN_BOUND).is_err() {
            eprintln!(
                "ETHPROOFS FIXED CHECK NOT DONE at shutdown: the queue did not drain in {} s; \
                 it resumes at the next start",
                DRAIN_BOUND.as_secs()
            );
        }
    }
}

/// One persisted task: its outcome line.
fn run_task(parts: &mut DeriverParts, key: &str) -> String {
    let record = fs::read(parts.pending.join(format!("{key}.json")))
        .map_err(|e| e.to_string())
        .and_then(|b| serde_json::from_slice::<DeriveTask>(&b).map_err(|e| e.to_string()));
    let proof = fs::read(parts.pending.join(format!("{key}.bin")));
    let (task, proof) = match (record, proof) {
        (Ok(task), Ok(proof)) => (task, proof),
        (record, proof) => {
            return format!(
                "ETHPROOFS FIXED CHECK NOT DONE {key}: the queued task is unreadable ({:?}, {:?})",
                record.err(),
                proof.err().map(|e| e.to_string())
            );
        }
    };
    let n = task.block;
    let id = &task.proof_id;
    let start = Instant::now();
    match derive_and_verify(parts, &task, &proof) {
        Outcome::Verified {
            name,
            digest,
            derived,
        } => format!(
            "ETHPROOFS FIXED VERIFIED AFTER POST block {n} proof_id {id}: entry {name} ({digest}) \
             in {} ms{derived}",
            start.elapsed().as_millis()
        ),
        Outcome::Refused(why) => {
            format!("ETHPROOFS VERIFY FAILED AFTER POST block {n} proof_id {id}: {why}")
        }
        Outcome::NoVerdict(tag, why) => {
            format!("ETHPROOFS FIXED {tag} block {n} proof_id {id}: {why}")
        }
    }
}

enum Outcome {
    Verified {
        name: String,
        digest: String,
        derived: String,
    },
    /// The file was refused: invalid.
    Refused(String),
    /// No verdict: `DERIVE HOST DOWN`, `DERIVE TIMED OUT`, `DERIVE FAILED`
    /// or `CHECK NOT DONE`, and why.
    NoVerdict(&'static str, String),
}

fn no_verdict(e: crate::fixed::DeriveError) -> Outcome {
    use crate::fixed::DeriveError;
    match e {
        DeriveError::Down(why) => Outcome::NoVerdict("DERIVE HOST DOWN", why),
        DeriveError::TimedOut(why) => Outcome::NoVerdict("DERIVE TIMED OUT", why),
        DeriveError::Failed(why) => Outcome::NoVerdict("DERIVE FAILED", why),
    }
}

/// [`crate::fixed::DeriveHost`]'s step, once more when the host was down.
fn retried<T>(
    mut step: impl FnMut() -> Result<T, crate::fixed::DeriveError>,
) -> Result<T, crate::fixed::DeriveError> {
    match step() {
        Err(crate::fixed::DeriveError::Down(why)) => {
            eprintln!("FIXED DERIVE HOST DOWN, one retry: {why}");
            thread::sleep(Duration::from_secs(2));
            step()
        }
        other => other,
    }
}

/// One task: the entry derived and audited on the derive host (unless ready
/// by now), checked on this file under the resident lock, READY only when
/// the check passes; or the file verified under its ready entry.
fn derive_and_verify(parts: &mut DeriverParts, task: &DeriveTask, proof: &[u8]) -> Outcome {
    let n = task.block;
    let name = &task.name;
    if task.elf_blake3 != parts.elf_blake3 {
        return Outcome::NoVerdict(
            "CHECK NOT DONE",
            "the task was proved for another guest than this run's".into(),
        );
    }
    let Some(expected_hash) = parse::block_hash(&task.expected_hash) else {
        return Outcome::NoVerdict("CHECK NOT DONE", "the task names no block hash".into());
    };
    let proof_path = parts.dir.join(format!("proof_{}.bin", task.key()));
    if let Err(e) = fs::write(&proof_path, proof) {
        return Outcome::NoVerdict("CHECK NOT DONE", format!("cannot write the file: {e}"));
    }
    let outcome = (|| {
        if parts.catalog.digest(name).is_some() {
            return match verify_fixed(
                &parts.resident,
                name,
                &proof_path,
                &task.proof_blake3,
                task.compression,
                expected_hash,
            ) {
                Ok(fixed) => Outcome::Verified {
                    name: fixed.name,
                    digest: fixed.entry_blake3,
                    derived: String::new(),
                },
                Err(why) if why.starts_with("refused: ") || why.starts_with("the verified ") => {
                    Outcome::Refused(why)
                }
                Err(why) => Outcome::NoVerdict("CHECK NOT DONE", why),
            };
        }
        let log = parts.dir.join(format!("derive_{n}.log"));
        if !parts.cli_checked {
            match retried(|| parts.host.cli_digest(&log)) {
                Ok(digest) if digest == parts.want => parts.cli_checked = true,
                Ok(digest) => {
                    return Outcome::NoVerdict(
                        "DERIVE FAILED",
                        format!(
                            "the derive host's cli (sha256 {digest}) is not the verifier's build \
                             (sha256 {})",
                            parts.want
                        ),
                    );
                }
                Err(e) => return no_verdict(e),
            }
        }
        let t = Instant::now();
        let bytes = match retried(|| parts.host.derive(&parts.elf, &proof_path, n, name, &log)) {
            Ok(bytes) => bytes,
            Err(e) => return no_verdict(e),
        };
        let derive_s = t.elapsed().as_secs_f64();
        let quarantine = parts.dir.join(format!("quarantine/{name}-{n}.r2fk"));
        let checked = parts
            .resident
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .check_derived(
                name,
                &bytes,
                &proof_path,
                &task.proof_blake3,
                task.compression,
                &quarantine,
                VERIFY_TIMEOUT,
                |accepted| check_accepted(accepted, expected_hash),
            );
        match checked {
            Ok(Ok(_)) => Outcome::Verified {
                name: name.clone(),
                digest: blake3::hash(&bytes).to_hex().to_string(),
                derived: format!("; entry derived and audited in {derive_s:.1} s, now ready"),
            },
            Ok(Err(why)) => Outcome::Refused(format!("{why}; the derived entry is quarantined")),
            Err(why) => Outcome::NoVerdict(
                "CHECK NOT DONE",
                format!("{why}; the derived entry is quarantined"),
            ),
        }
    })();
    let _ = fs::remove_file(&proof_path);
    outcome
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
        // Moved out at once: a prover restart clears its output directory.
        Some(prover) => prover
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
        None => prove_once(job, tools, input),
    };
    timeline.mark(Event::ProveEnd);
    proof
}

fn prove_once(job: &BlockJob, tools: &Tools, input: &Path) -> Result<Proof, String> {
    let n = job.block_number;
    let proof_path = job.work_dir.join(format!("proof_{n}.bin"));
    let compression = job.compression.to_string();
    let mut command = Command::new(&tools.cli);
    // Route 2's fixed chain proves on one card in the default card mode: a
    // card list (indexed cards) is not taken by the fixed decision, so an
    // inherited one is removed with fixed entries.
    if tools.fixed.is_none() {
        command.env("LAMBDA_VM_CARDS", "0");
    } else {
        command.env_remove("LAMBDA_VM_CARDS");
    }
    command.args([
        "prove".as_ref(),
        job.elf.as_os_str(),
        "--input".as_ref(),
        input.as_os_str(),
        "--output".as_ref(),
        proof_path.as_os_str(),
        "--compression".as_ref(),
        compression.as_ref(),
        "--time".as_ref(),
    ] as [&std::ffi::OsStr; 9]);
    if tools.fixed.is_some() {
        command.arg("--fixed");
    }
    let ran = run_command(
        affinity::prover(&mut command),
        &job.work_dir.join(format!("prove_{n}.log")),
        job.prove_timeout,
        &[],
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
        fixed_entry: parse::fixed_entry(&ran.stdout),
    })
}

/// A bounded hand-off whose producer never waits. A full mailbox drops its
/// oldest item and `put` returns it for the caller to log, so the newest item
/// wins. The consumer waits in `take`; after `close`, it drains what is left.
struct Mailbox<T> {
    capacity: usize,
    state: Mutex<Slots<T>>,
    filled: Condvar,
}

struct Slots<T> {
    items: VecDeque<T>,
    closed: bool,
}

impl<T> Mailbox<T> {
    fn new(capacity: usize) -> Arc<Self> {
        Arc::new(Self {
            capacity,
            state: Mutex::new(Slots {
                items: VecDeque::with_capacity(capacity + 1),
                closed: false,
            }),
            filled: Condvar::new(),
        })
    }

    // A panic elsewhere must not stop the hand-off or panic its cleanup.
    fn slots(&self) -> MutexGuard<'_, Slots<T>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// `Err(item)` once closed; `Ok(Some(oldest))` when the item displaced it.
    fn put(&self, item: T) -> Result<Option<T>, T> {
        let mut slots = self.slots();
        if slots.closed {
            return Err(item);
        }
        slots.items.push_back(item);
        let dropped = if slots.items.len() > self.capacity {
            slots.items.pop_front()
        } else {
            None
        };
        drop(slots);
        self.filled.notify_one();
        Ok(dropped)
    }

    /// The oldest item, waiting for one; `None` once closed and empty.
    fn take(&self) -> Option<T> {
        let mut slots = self.slots();
        loop {
            if let Some(item) = slots.items.pop_front() {
                return Some(item);
            }
            if slots.closed {
                return None;
            }
            slots = self
                .filled
                .wait(slots)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    fn close(&self) {
        self.slots().closed = true;
        self.filled.notify_all();
    }
}

/// Closes a mailbox when its thread ends, also by a panic, so the threads on
/// either side stop instead of waiting for it.
struct CloseOnExit<'a, T>(&'a Mailbox<T>);

impl<T> Drop for CloseOnExit<'_, T> {
    fn drop(&mut self) {
        self.0.close();
    }
}

/// Heads waiting for the fetcher: the newest wins.
const HEAD_SLOTS: usize = 1;
/// Prepared inputs waiting for the prover: the newest wins.
const INPUT_SLOTS: usize = 1;
/// Status posts waiting behind the one in flight.
const STATUS_SLOTS: usize = 1;
/// Proofs waiting for the publisher.
const PUBLISH_SLOTS: usize = 4;

/// A status post and where its reply goes: `Some(outcome)`, or `None` when
/// the post failed. A post dropped from a full mailbox disconnects its receipt.
type Announcement = (BlockRef, Sender<Option<PostOutcome>>);
type Receipt = Receiver<Option<PostOutcome>>;

struct Ready {
    job: BlockJob,
    prepared: Prepared,
    statuses: Statuses,
    timeline: Timeline,
}

struct Published {
    job: BlockJob,
    proven: Proven,
}

/// Posts each announcement to `sink`. The reply reaches its receipt before
/// anything is written to `log`, so a 409 is never held up by a slow log.
fn start_announcer(
    stage: Stage,
    mut sink: Box<dyn Sink + Send>,
    mut log: impl Write + Send + 'static,
) -> (Arc<Mailbox<Announcement>>, JoinHandle<()>) {
    let mailbox = Mailbox::<Announcement>::new(STATUS_SLOTS);
    let inbox = Arc::clone(&mailbox);
    let worker = thread::spawn(move || {
        let _close = CloseOnExit(&inbox);
        while let Some((block, reply)) = inbox.take() {
            let n = block.block_number;
            let mut line = Vec::new();
            let outcome = post_status(sink.as_mut(), stage, block, &mut line);
            let _ = reply.send(outcome.as_ref().ok().cloned());
            let _ = log.write_all(&line);
            if let Err(error) = outcome {
                let _ = writeln!(log, "Block {n}: POST {} failed: {error}", stage.path());
            }
        }
    });
    (mailbox, worker)
}

/// Queues a status post without waiting. `None` once the announcer stopped.
fn announce_later(
    announcer: &Mailbox<Announcement>,
    stage: Stage,
    block: BlockRef,
) -> Option<Receipt> {
    let (reply, receipt) = mpsc::channel();
    let n = block.block_number;
    match announcer.put((block, reply)) {
        Err(_) => return None,
        Ok(Some((dropped, _))) => eprintln!(
            "Block {}: POST {} dropped, block {n} is newer",
            dropped.block_number,
            stage.path()
        ),
        Ok(None) => {}
    }
    Some(receipt)
}

/// Every this many failed blocks in a row, one `ETHPROOFS ALERT` line.
const ALERT_EVERY: u32 = 5;

/// Failed blocks since the last published one. A failure that repeats (an
/// expired RPC key, a gone worker) gets a loud line; the client keeps going.
#[derive(Default)]
struct Health {
    failed_in_a_row: u32,
    last: Option<String>,
}

impl Health {
    /// Counts a failed block; returns the alert line when one is due.
    fn failed(&mut self, n: u64, error: &str) -> Option<String> {
        self.failed_in_a_row += 1;
        let last = format!("block {n}: {error}");
        let alert = self.failed_in_a_row.is_multiple_of(ALERT_EVERY).then(|| {
            format!(
                "ETHPROOFS ALERT {} blocks failed in a row; last {last}",
                self.failed_in_a_row
            )
        });
        self.last = Some(last);
        alert
    }

    fn published(&mut self) {
        *self = Self::default();
    }
}

/// Logs a failed block, and the alert when one is due.
fn failed(health: &Mutex<Health>, n: u64, error: &str) {
    eprintln!("Block {n} failed: {error}");
    let alert = health
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .failed(n, error);
    if let Some(alert) = alert {
        eprintln!("{alert}");
    }
}

pub struct Follower {
    heads: Arc<Mailbox<(BlockJob, Timeline)>>,
    health: Arc<Mutex<Health>>,
    workers: Vec<JoinHandle<()>>,
}

impl Follower {
    /// Never waits: a head the fetcher has not taken yet gives way to this
    /// newer one. False once the follower has stopped.
    pub fn enqueue(&self, job: BlockJob, timeline: Timeline) -> bool {
        let n = job.block_number;
        match self.heads.put((job, timeline)) {
            Err(_) => false,
            Ok(Some((skipped, _timeline))) => {
                eprintln!(
                    "Block {} skipped: newer head {n} is queued",
                    skipped.block_number
                );
                true
            }
            Ok(None) => true,
        }
    }

    /// Close admission and wait for the stages to drain and release the
    /// prover. An error when a stage panicked, or when the last block that
    /// ended failed.
    pub fn shutdown(mut self) -> Result<(), String> {
        self.heads.close();
        let mut result = Ok(());
        for worker in std::mem::take(&mut self.workers) {
            if worker.join().is_err() {
                result = Err("a follower worker panicked".into());
            }
        }
        let health = self.health.lock().unwrap_or_else(PoisonError::into_inner);
        match &health.last {
            Some(last) => result.and(Err(format!("failed {last}"))),
            None => result,
        }
    }
}

impl Drop for Follower {
    fn drop(&mut self) {
        // Without a shutdown, the stages drain and stop on their own.
        self.heads.close();
    }
}

/// Start the follower stages. No stage waits for another stage's work or for
/// EthProofs: every hand-off is a [`Mailbox`], and status posts run on their
/// own threads.
pub fn start_follower(
    tools: Tools,
    mut prover: Option<ResidentProver>,
    verifier: Verifier,
    queued_sink: Box<dyn Sink + Send>,
    proving_sink: Box<dyn Sink + Send>,
    mut proved_sink: Box<dyn Sink + Send>,
) -> Follower {
    let heads = Mailbox::<(BlockJob, Timeline)>::new(HEAD_SLOTS);
    let health = Arc::new(Mutex::new(Health::default()));
    let ready = Mailbox::<Ready>::new(INPUT_SLOTS);
    let finished = Mailbox::<Published>::new(PUBLISH_SLOTS);
    let fetch_tools = tools.clone();
    let prove_tools = tools.clone();

    let (queued, queued_announcer) = start_announcer(Stage::Queued, queued_sink, std::io::stderr());
    let (proving, proving_announcer) =
        start_announcer(Stage::Proving, proving_sink, std::io::stderr());
    let fetcher = {
        let (jobs, inputs, health) = (Arc::clone(&heads), Arc::clone(&ready), Arc::clone(&health));
        thread::spawn(move || {
            let _close = (
                CloseOnExit(&jobs),
                CloseOnExit(&queued),
                CloseOnExit(&inputs),
            );
            let retention = Arc::new(Mutex::new(Retention::default()));
            let mut sequence = 0;
            while let Some((mut job, mut timeline)) = jobs.take() {
                // Preparation overlaps the queued post.
                let Some(receipt) = announce_later(&queued, Stage::Queued, job.block_ref()) else {
                    break;
                };
                sequence += 1;
                timeline.artifacts = Some(BlockArtifacts {
                    sequence,
                    dir: job.work_dir.clone(),
                    retention: Arc::clone(&retention),
                });
                let n = job.block_number;
                let prepared = prepare(&job, &fetch_tools, &mut timeline).and_then(|prepared| {
                    if let Err(error) = check_head(&job, &prepared) {
                        // The witness may hold the block that replaced the
                        // head at its height: prove it if it is canonical now.
                        if canonical_of(&job) != Some(prepared.block_hash) {
                            return Err(error);
                        }
                        eprintln!(
                            "ETHPROOFS REORG block {n}: proving the canonical block {} that replaced the selected head",
                            parse::hex(&prepared.block_hash)
                        );
                        job.head_hash = Some(prepared.block_hash);
                    }
                    Ok(prepared)
                });
                match prepared {
                    Ok(prepared) => match inputs.put(Ready {
                        job,
                        prepared,
                        statuses: Statuses {
                            outcomes: Vec::new(),
                            pending: vec![(Stage::Queued, receipt)],
                        },
                        timeline,
                    }) {
                        Err(_) => break,
                        Ok(Some(skipped)) => eprintln!(
                            "Block {} skipped: newer input {n} is ready",
                            skipped.job.block_number
                        ),
                        Ok(None) => {}
                    },
                    Err(error) => failed(&health, n, &error),
                }
            }
        })
    };
    let prover = {
        let (inputs, proofs, health) = (
            Arc::clone(&ready),
            Arc::clone(&finished),
            Arc::clone(&health),
        );
        thread::spawn(move || {
            let _close = (
                CloseOnExit(&inputs),
                CloseOnExit(&proving),
                CloseOnExit(&proofs),
            );
            while let Some(Ready {
                job,
                prepared,
                mut statuses,
                mut timeline,
            }) = inputs.take()
            {
                let n = job.block_number;
                // A queued 409 that has arrived stops proving. A queued post
                // still in flight never holds proving up: its receipt travels
                // with the proof, and a 409 found before any proved send stops
                // publication.
                if statuses.already_proved() {
                    eprintln!("Block {n} skipped: already proved");
                    continue;
                }
                let Some(announced) = announce_later(&proving, Stage::Proving, job.block_ref())
                else {
                    break;
                };
                statuses.pending.push((Stage::Proving, announced));
                let proof = prove_input(
                    &job,
                    &prove_tools,
                    &prepared.input,
                    prover.as_mut(),
                    &mut timeline,
                );
                let proof = match proof {
                    Ok(proof) => proof,
                    Err(error) => {
                        failed(&health, n, &error);
                        continue;
                    }
                };
                let published = Published {
                    job,
                    proven: Proven {
                        prepared,
                        proof,
                        statuses,
                        timeline,
                    },
                };
                match proofs.put(published) {
                    Err(_) => break,
                    Ok(Some(dropped)) => eprintln!(
                        "Block {} not published: {PUBLISH_SLOTS} newer proofs wait for the publisher",
                        dropped.job.block_number
                    ),
                    Ok(None) => {}
                }
            }
        })
    };
    let publisher = {
        let health = Arc::clone(&health);
        thread::spawn(move || {
            let _close = CloseOnExit(&finished);
            while let Some(Published { job, proven }) = finished.take() {
                let n = job.block_number;
                // `finish` reads the status replies that have arrived before
                // every send; it never waits for one.
                match finish(
                    &job,
                    &tools,
                    &verifier,
                    proven,
                    proved_sink.as_mut(),
                    &mut std::io::stderr(),
                ) {
                    Ok(Finished::Report(_)) => health
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .published(),
                    Ok(_) => {}
                    Err(error) => failed(&health, n, &error),
                }
            }
        })
    };

    Follower {
        heads,
        health,
        workers: vec![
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

    #[cfg(unix)]
    fn script(dir: &Path, name: &str, body: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let path = dir.join(name);
        fs::write(&path, format!("#!/bin/sh\nset -eu\n{body}\n")).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
        path
    }

    /// Invariant 3: the lag-retry window bounds when an attempt may start,
    /// never how long an admitted attempt may run.
    #[cfg(unix)]
    #[test]
    fn a_witness_retry_keeps_the_stage_timeout() {
        let dir = tempfile::tempdir().unwrap();
        let replay = script(
            dir.path(),
            "replay",
            r#"n=$(cat "$1" 2>/dev/null || echo 0); n=$((n + 1)); echo "$n" > "$1"
if [ "$n" -le 2 ]; then
    echo "debug_executionWitness: block not found: 7" >&2
    exit 1
fi
sleep 5"#,
        );
        let count = dir.path().join("count");
        let start = Instant::now();
        fetch_witness(
            Command::new(&replay).arg(&count),
            &dir.path().join("fetch.log"),
            &["http://127.0.0.1:1"],
            7,
            Instant::now() + Duration::from_secs(60),
        )
        .unwrap();
        assert!(start.elapsed() >= Duration::from_secs(5));
        assert_eq!(fs::read_to_string(count).unwrap().trim(), "3");
    }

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

    /// Invariant 7: dropping a block's timeline does not panic when another
    /// thread's panic poisoned the retention lock.
    #[test]
    fn drop_with_a_poisoned_retention_lock_does_not_panic() {
        let run = tempfile::tempdir().unwrap();
        let retention = Arc::new(Mutex::new(Retention::default()));
        let holder = Arc::clone(&retention);
        let poisoner = thread::spawn(move || {
            let _guard = holder.lock().unwrap();
            panic!("poison the retention lock");
        });
        assert!(poisoner.join().is_err());
        assert!(retention.is_poisoned());
        let mut timeline = Timeline::new(7, None, SystemTime::now());
        timeline.artifacts = Some(BlockArtifacts {
            sequence: 1,
            dir: run.path().join("block-7"),
            retention: Arc::clone(&retention),
        });
        drop(timeline);
        let retention = retention.lock().unwrap_or_else(PoisonError::into_inner);
        assert_eq!(retention.complete.len(), 1);
    }

    /// neon L2: replay reaches the loopback relay without a proxy, whichever
    /// spelling of the proxy variables its HTTP client reads.
    #[test]
    fn replay_bypasses_every_proxy() {
        let command = replay_command(
            Path::new("ethrex-replay"),
            "7",
            "http://127.0.0.1:9",
            Path::new("cache"),
        );
        let envs: BTreeMap<_, _> = command.get_envs().collect();
        for name in ["NO_PROXY", "no_proxy"] {
            assert_eq!(envs[std::ffi::OsStr::new(name)], Some("127.0.0.1".as_ref()));
        }
        for name in [
            "HTTP_PROXY",
            "http_proxy",
            "HTTPS_PROXY",
            "https_proxy",
            "ALL_PROXY",
            "all_proxy",
        ] {
            assert_eq!(envs[std::ffi::OsStr::new(name)], None, "{name}");
        }
        let args: Vec<_> = command.get_args().collect();
        assert_eq!(
            args,
            [
                "block",
                "7",
                "--no-zkvm",
                "--rpc-url",
                "http://127.0.0.1:9",
                "--cache-dir",
                "cache"
            ]
        );
    }

    /// Astra 5: the run's guest is a pinned copy, so the posted verifier id
    /// and every prover process keep naming the same bytes after the
    /// original file is replaced.
    #[test]
    fn a_pinned_guest_outlives_its_original() {
        let dir = tempfile::tempdir().unwrap();
        let original = dir.path().join("ethrex_gp2.elf");
        fs::write(&original, b"guest one").unwrap();
        let pinned = snapshot(&original, &dir.path().join("pinned")).unwrap();
        fs::write(&original, b"guest two").unwrap();
        assert_eq!(fs::read(&pinned).unwrap(), b"guest one");
        let name = pinned.file_name().unwrap().to_str().unwrap();
        assert_eq!(
            name,
            format!(
                "{}-ethrex_gp2.elf",
                &blake3::hash(b"guest one").to_hex()[..16]
            )
        );
        assert!(fs::metadata(&pinned).unwrap().permissions().readonly());
        assert_eq!(
            verifier_id(&fs::read(&pinned).unwrap(), 4),
            verifier_id(b"guest one", 4)
        );
    }

    /// Astra R3-8: a bare `--cli` name is found on `PATH` as the launch
    /// would find it, never in the working directory; a path stays as given.
    #[cfg(unix)]
    #[test]
    fn a_bare_program_name_is_found_on_path() {
        let dir = tempfile::tempdir().unwrap();
        let (first, second) = (dir.path().join("first"), dir.path().join("second"));
        fs::create_dir_all(&first).unwrap();
        fs::create_dir_all(&second).unwrap();
        // Not executable: skipped, as the shell would.
        fs::write(first.join("cli"), "data").unwrap();
        let program = script(&second, "cli", "exit 0");
        let search = std::env::join_paths([&first, &second]).unwrap();
        assert_eq!(
            find_program(Path::new("cli"), Some(&search)).unwrap(),
            program
        );
        let error = find_program(Path::new("absent"), Some(&search)).unwrap_err();
        assert!(error.contains("not an executable on PATH"), "{error}");
        assert!(find_program(Path::new("cli"), None).is_err());
        for path in ["./cli", "bin/cli", "/opt/cli"] {
            assert_eq!(
                find_program(Path::new(path), Some(&search)).unwrap(),
                Path::new(path)
            );
        }
    }

    /// Invariant 5: a log keeps at most two caps on disk.
    #[test]
    fn a_capped_log_keeps_two_caps_at_most() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("resident.log");
        let previous = dir.path().join("resident.log.1");
        let mut log = CappedLog::open(path.clone(), 10).unwrap();
        log.write(b"12345678").unwrap();
        log.write(b"ab").unwrap();
        assert!(!previous.exists());
        log.write(b"cd").unwrap();
        assert_eq!(fs::read(&previous).unwrap(), b"12345678ab");
        assert_eq!(fs::read(&path).unwrap(), b"cd");
        // Reopened, it counts the two bytes already there: 2 + 9 > 10.
        let mut log = CappedLog::open(path.clone(), 10).unwrap();
        log.write(b"efghijklm").unwrap();
        assert_eq!(fs::read(&previous).unwrap(), b"cd");
        assert_eq!(fs::read(&path).unwrap(), b"efghijklm");
    }

    /// neon final review 3d: a log whose file vanished before its rotation
    /// starts a new file, and a failed reopen is retried by the next write,
    /// however small.
    #[test]
    fn a_capped_log_recovers_when_its_file_vanished() {
        let dir = tempfile::tempdir().unwrap();
        let logs = dir.path().join("logs");
        fs::create_dir(&logs).unwrap();
        let path = logs.join("resident.log");
        let previous = logs.join("resident.log.1");
        let mut log = CappedLog::open(path.clone(), 10).unwrap();
        log.write(b"12345678").unwrap();
        fs::remove_file(&path).unwrap();
        log.write(b"abcde").unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"abcde");
        assert!(!previous.exists());
        // With its directory gone the reopen fails; once it is back, a write
        // well under the cap recreates the file.
        fs::remove_dir_all(&logs).unwrap();
        assert!(log.write(b"fghijk").is_err());
        fs::create_dir(&logs).unwrap();
        log.write(b"x").unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"x");
    }

    /// Invariant 5: a directory whose removal failed stays known and is
    /// removed once that succeeds.
    #[test]
    fn a_failed_prune_is_retried() {
        let run = tempfile::tempdir().unwrap();
        let retention = Arc::new(Mutex::new(Retention::default()));
        let block = |sequence| {
            let dir = run.path().join(format!("block-{sequence}"));
            fs::create_dir_all(&dir).unwrap();
            BlockArtifacts {
                sequence,
                dir,
                retention: Arc::clone(&retention),
            }
        };
        // A file where the directory should be: removing it as a directory
        // fails, as root too.
        let stuck = run.path().join("block-0");
        fs::write(&stuck, "not a directory").unwrap();
        BlockArtifacts {
            sequence: 0,
            dir: stuck.clone(),
            retention: Arc::clone(&retention),
        }
        .complete("summary 0".into());
        for sequence in 1..=RETAINED_BLOCKS as u64 {
            block(sequence).complete(format!("summary {sequence}"));
        }
        assert!(stuck.exists());
        assert_eq!(retention.lock().unwrap().failed.len(), 1);

        fs::remove_file(&stuck).unwrap();
        fs::create_dir(&stuck).unwrap();
        block(RETAINED_BLOCKS as u64 + 1).complete("summary next".into());
        assert!(!stuck.exists());
        assert!(!run.path().join("block-1").exists());
        assert!(retention.lock().unwrap().failed.is_empty());
        let log = fs::read_to_string(run.path().join("blocks.log")).unwrap();
        assert_eq!(log, "summary 0\nsummary 1\n");
    }

    /// Fable R2 M2: one alert line every five failed blocks in a row, with
    /// the last error; a published block starts the count again.
    #[test]
    fn repeated_failures_raise_one_alert_every_five() {
        let mut health = Health::default();
        let alerts: Vec<_> = (1..=10).map(|n| health.failed(n, "no witness")).collect();
        assert!(alerts[..4].iter().all(Option::is_none));
        assert_eq!(
            alerts[4].as_deref(),
            Some("ETHPROOFS ALERT 5 blocks failed in a row; last block 5: no witness")
        );
        assert!(alerts[5..9].iter().all(Option::is_none));
        assert!(
            alerts[9]
                .as_deref()
                .unwrap()
                .starts_with("ETHPROOFS ALERT 10 ")
        );
        health.published();
        assert!(health.last.is_none());
        assert!((11..=14).all(|n| health.failed(n, "again").is_none()));
        assert!(health.failed(15, "again").is_some());
    }

    /// Astra R4-M3: a 409 reaches its receipt while the log is blocked.
    #[test]
    fn a_status_reply_is_delivered_before_it_is_logged() {
        struct Conflict;
        impl Sink for Conflict {
            fn post(&mut self, _: &str, _: &Value) -> Result<PostOutcome, String> {
                Ok(PostOutcome::AlreadyProved)
            }
        }
        /// A log whose writes wait until the test ends.
        struct Stuck(Receiver<()>);
        impl Write for Stuck {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                let _ = self.0.recv();
                Ok(buf.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let (release, stuck) = mpsc::channel();
        let (mailbox, worker) = start_announcer(Stage::Queued, Box::new(Conflict), Stuck(stuck));
        let block = BlockRef {
            block_number: 7,
            cluster_id: 1,
        };
        let receipt = announce_later(&mailbox, Stage::Queued, block).unwrap();
        assert_eq!(
            receipt.recv_timeout(Duration::from_secs(5)),
            Ok(Some(PostOutcome::AlreadyProved))
        );
        mailbox.close();
        drop(release);
        worker.join().unwrap();
    }

    /// The block's timeline gets the proved send's start once a request is
    /// dispatched: before its response, at the first attempt only, and not
    /// at all when a check refuses the send or the sink sends nothing.
    #[test]
    fn the_send_start_is_marked_at_dispatch_and_only_when_sent() {
        struct Slow {
            sent: Vec<SystemTime>,
            /// Passes its checks, then finds its budget spent.
            spent: bool,
        }
        impl Sink for Slow {
            fn post(&mut self, _: &str, _: &Value) -> Result<PostOutcome, String> {
                self.sent.push(SystemTime::now());
                thread::sleep(Duration::from_millis(200));
                Ok(PostOutcome::Accepted { proof_id: None })
            }
            fn post_checked(
                &mut self,
                path: &str,
                body: &Value,
                before_send: &mut dyn FnMut() -> Result<(), String>,
                sending: &mut dyn FnMut(),
            ) -> Result<PostOutcome, String> {
                // Two attempts, as a retried send makes.
                for _ in 0..2 {
                    before_send()?;
                    if self.spent {
                        return Err("retry deadline reached".into());
                    }
                    sending();
                    let _ = self.post(path, body);
                }
                Ok(PostOutcome::Accepted { proof_id: None })
            }
        }
        let mark = |timeline: &Timeline| timeline.events[Event::ProvedSendStart as usize];
        let mut sink = Slow {
            sent: Vec::new(),
            spent: false,
        };
        let mut timeline = Timeline::new(7, None, SystemTime::now());
        post_proved(
            &mut sink,
            &Value::Null,
            &mut Vec::new(),
            &mut timeline,
            &mut || Ok(()),
        )
        .unwrap();
        let responded = SystemTime::now();
        let started = mark(&timeline).expect("a request was sent");
        assert!(started <= sink.sent[0], "marked after the request started");
        assert!(
            responded.duration_since(started).unwrap() >= Duration::from_millis(400),
            "marked at a later attempt or after the response"
        );

        let mut refused = Timeline::new(7, None, SystemTime::now());
        let error = post_proved(
            &mut sink,
            &Value::Null,
            &mut Vec::new(),
            &mut refused,
            &mut || Err("block 7 is now 0xbb".into()),
        );
        assert!(error.is_err());
        assert_eq!(mark(&refused), None);

        sink.spent = true;
        let mut unsent = Timeline::new(7, None, SystemTime::now());
        let error = post_proved(
            &mut sink,
            &Value::Null,
            &mut Vec::new(),
            &mut unsent,
            &mut || Ok(()),
        );
        assert!(error.is_err());
        assert_eq!(mark(&unsent), None);
        assert_eq!(sink.sent.len(), 2);
    }

    /// Invariant 6: a tool's output names neither RPC URL, also when one
    /// URL starts the other, whichever order they are given in.
    #[test]
    fn overlapping_urls_are_redacted_longest_first() {
        let dir = tempfile::tempdir().unwrap();
        let tool = script(
            dir.path(),
            "echo",
            "echo 'up https://node.example/KEY0123 and https://node.example.' >&2",
        );
        let log = dir.path().join("tool.log");
        for urls in [
            ["https://node.example", "https://node.example/KEY0123"],
            ["https://node.example/KEY0123", "https://node.example"],
        ] {
            run_command(
                &mut Command::new(&tool),
                &log,
                Duration::from_secs(10),
                &urls,
            )
            .map_err(|e| e.message)
            .unwrap();
            let text = fs::read_to_string(&log).unwrap();
            assert!(!text.contains("KEY0123"), "{text}");
            assert!(!text.contains("node.example"), "{text}");
            assert_eq!(text.matches("[redacted RPC URL]").count(), 2, "{text}");
        }
    }

    /// Invariant 6: a child process inherits none of the client's secrets.
    /// Every tool runs through `run_command` and the resident prover through
    /// `Session::start`, both of which apply this.
    #[test]
    fn children_inherit_no_secret() {
        let mut command = Command::new("tool");
        without_secrets(&mut command);
        let envs: BTreeMap<_, _> = command.get_envs().collect();
        for name in [
            "ETHPROOFS_API_KEY",
            "ETHPROOFS_RPC_URL",
            "ETHPROOFS_RPC_URL_FALLBACK",
            "ETHPROOFS_RPC_WS_URL",
            "SLACK_WEBHOOK_URL",
        ] {
            assert_eq!(envs.get(std::ffi::OsStr::new(name)), Some(&None), "{name}");
        }
    }
}
