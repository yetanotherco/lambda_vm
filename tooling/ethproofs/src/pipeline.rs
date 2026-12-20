//! One block, start to end: queued, witness, input, proving, proof, cycles,
//! proved, local verification. The prover runs as the `cli` binary, so the
//! proof and its time are those of the binary we benchmark.

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs::{self, OpenOptions};
use std::io::{self, BufReader, Read, Seek, Write};
use std::panic::{self, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use wait_timeout::ChildExt;

use serde_json::Value;

use crate::affinity;
use crate::client::{Attempt, PostOutcome, QUICK_ATTEMPTS, Sink, printable};
use crate::parse::{self, BlockHash};
use crate::payload::{BlockRef, Proved, Stage, verifier_id};
use crate::resident::{Proof, ResidentProver};
use crate::rpc;

const WITNESS_TOOL_TIMEOUT: Duration = Duration::from_secs(180);
const VERIFY_TIMEOUT: Duration = Duration::from_secs(120);
const RETAINED_BLOCKS: usize = 50;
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

pub(crate) fn without_secrets(command: &mut Command) -> &mut Command {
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

/// Posts block `n`'s proved body after `check`, noting in `timeline` when the
/// first request is dispatched: after every check, the sink's budget
/// included, so a post stopped before it sends anything leaves the mark
/// unset. A retry does not move it. A failing post is retried past its
/// [`QUICK_ATTEMPTS`] only while no other proof waits for a publisher.
///
/// Every request gets one `ETHPROOFS SEND` line when it ends, with its times
/// in Unix seconds. `open` counts the other proved requests in flight, at its
/// start and at its end; `waiting` the finished proofs no publisher has
/// taken, likewise; `others` the other proofs being published at its end,
/// those between two attempts included.
fn post_proved(
    sink: &mut dyn Sink,
    n: u64,
    body: &Value,
    log: &mut dyn Write,
    timeline: &mut Timeline,
    outbox: &Outbox,
    check: &mut dyn FnMut() -> Result<(), String>,
) -> Result<PostOutcome, String> {
    let mark = &mut timeline.events[Event::ProvedSendStart as usize];
    let attempts = Cell::new(0u32);
    let gives_way = || attempts.get() >= QUICK_ATTEMPTS && outbox.waiting() > 0;
    let give_way = || {
        if gives_way() {
            return Err(format!(
                "POST {}: given up after {} attempts, another proof waits",
                Stage::Proved.path(),
                attempts.get()
            ));
        }
        Ok(())
    };
    // Around the check, which can take seconds.
    let mut check = || {
        give_way()?;
        check()?;
        give_way()
    };
    let mut sending = None;
    let outcome = sink.post_checked(Stage::Proved.path(), body, &mut check, &mut |event| match event {
        Attempt::Start => {
            let start = SystemTime::now();
            mark.get_or_insert(start);
            attempts.set(attempts.get() + 1);
            sending = Some((start, outbox.waiting(), OpenSend::new(&outbox.open)));
            true
        }
        Attempt::End(outcome) => {
            let Some((start, waiting, open)) = sending.take() else {
                return true;
            };
            let open_at_start = open.others;
            drop(open);
            // Counted first: no lock is held while the line is written.
            let others = outbox.heights().len().saturating_sub(1);
            let _ = writeln!(
                log,
                "ETHPROOFS SEND block={n} attempt={} start={:.3} end={:.3} outcome={outcome} open={open_at_start}->{} waiting={waiting}->{} others={others}",
                attempts.get(),
                unix(start),
                unix(SystemTime::now()),
                outbox.open.load(Ordering::SeqCst),
                outbox.waiting(),
            );
            // Asked before the wait for the next attempt, not after it.
            !gives_way()
        }
    })?;
    let _ = writeln!(log, "ETHPROOFS {:?}: {:?}", Stage::Proved, outcome);
    Ok(outcome)
}

/// Seconds since the Unix epoch, for the log.
fn unix(time: SystemTime) -> f64 {
    time.duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}

/// A request in flight, counted until this is dropped, also by a panic.
struct OpenSend<'a> {
    count: &'a AtomicUsize,
    /// Those already in flight when it started.
    others: usize,
}

impl<'a> OpenSend<'a> {
    fn new(count: &'a AtomicUsize) -> Self {
        Self {
            count,
            others: count.fetch_add(1, Ordering::SeqCst),
        }
    }
}

impl Drop for OpenSend<'_> {
    fn drop(&mut self) {
        self.count.fetch_sub(1, Ordering::SeqCst);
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
    let verifier = Verifier::build(tools, &job.elf, &job.work_dir, job.compression)?;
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
    // Alone: no other proof waits or is sent.
    let outbox = Outbox::new(Mailbox::new(PUBLISH_SLOTS), 1);
    Ok(
        match finish(job, tools, &verifier, proven, &outbox, sink, log)? {
            Finished::Report(report) => Some(report),
            Finished::Replaced | Finished::AlreadyProved => None,
        },
    )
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
    /// The cluster CLI path verifies the embedded statement with `--statement -`.
    cluster: bool,
    /// Held while a proof is verified: one at a time, however many are
    /// published at once, so the host's load beside the prover stays the same.
    turn: Mutex<()>,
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
            turn: Mutex::new(()),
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
    outbox: &Outbox,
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
    } = proof;
    let proof = std::fs::read(&proof_path)
        .map_err(|e| format!("cannot read the proof {}: {e}", proof_path.display()))?;

    // The proof's own header must name the configured profile and the
    // selected block, or nothing is posted.
    let profile = parse::proof_profile(&proof).ok_or("the proof has no LVBLOCK3 header")?;
    if profile != job.compression {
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
    // Before every send, retries included: the block must still be
    // canonical, and no status post may have answered 409 meanwhile.
    let mut replaced = None;
    let mut already_proved = false;
    // A lookup never outlives the post's own budget.
    let publish_by = Instant::now() + crate::client::POST_BUDGET;
    let outcome = post_proved(
        sink,
        n,
        &proved_body,
        log,
        &mut timeline,
        outbox,
        &mut || {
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
        },
    );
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
    let turn = verifier.turn.lock().unwrap_or_else(PoisonError::into_inner);
    let verify_start = Instant::now();
    let verification = if verifier.cluster {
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
    drop(turn);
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
        self.take_if(|_| true)
    }

    /// The oldest item that `claim` accepts, waiting for one; `None` once
    /// closed and empty. An item refused now is offered again after the next
    /// `put` or [`Mailbox::recheck`].
    fn take_if(&self, mut claim: impl FnMut(&T) -> bool) -> Option<T> {
        let mut slots = self.slots();
        loop {
            if let Some(at) = slots.items.iter().position(&mut claim) {
                return slots.items.remove(at);
            }
            if slots.closed && slots.items.is_empty() {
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

    /// Offers the waiting items to every consumer again. Taking the lock
    /// first means no consumer is between its `claim` and its wait.
    fn recheck(&self) {
        drop(self.slots());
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
/// Proofs waiting for a publisher. They wait as files, not in memory.
const PUBLISH_SLOTS: usize = 4;
/// Proofs published at once, so that one slow or unanswered send does not
/// hold up the next block's. A send takes about 6 s, 20 s without an answer,
/// and a block comes every 12 s. In the replay two drop as few blocks as
/// three, none, and fewer if EthProofs handles one send at a time. Each holds
/// its proof in memory (about 400 KB as base64, a few copies of it).
pub const PUBLISHERS: usize = 2;

/// A status post and where its reply goes: `Some(outcome)`, or `None` when
/// the post failed. A post dropped from a full mailbox disconnects its receipt.
type Announcement = (BlockRef, Sender<Option<PostOutcome>>);
type Receipt = Receiver<Option<PostOutcome>>;

struct Ready {
    job: BlockJob,
    prepared: Prepared,
    statuses: Statuses,
    timeline: Timeline,
    /// The queued post went out. It is held back while a warm-up block is
    /// expected, and a held block that turns out to be a normal one never
    /// sends it: EthProofs accepts proving and proved without a queued row.
    queued_sent: bool,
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
    newest_failed: u64,
    last: Option<String>,
}

impl Health {
    /// Counts a failed block; returns the alert line when one is due.
    fn failed(&mut self, n: u64, error: &str) -> Option<String> {
        self.failed_in_a_row += 1;
        self.newest_failed = self.newest_failed.max(n);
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

    /// Block `n` was published: the failures up to it are over. Those of
    /// newer blocks are not, when a slow send ends late.
    fn published(&mut self, n: u64) {
        // No send ends 100 blocks late: a height that far ahead was wrong.
        if n >= self.newest_failed || self.newest_failed - n > 100 {
            *self = Self::default();
        }
    }
}

/// Logs a failed block with the time, and the alert when one is due.
fn failed(health: &Mutex<Health>, n: u64, error: &str) {
    eprintln!(
        "Block {n} failed: {error} at={:.3}",
        unix(SystemTime::now())
    );
    let alert = health
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .failed(n, error);
    if let Some(alert) = alert {
        eprintln!("{alert}");
    }
}

/// What the publishers share: the finished proofs and what each is doing.
struct Outbox {
    finished: Arc<Mailbox<Published>>,
    /// The heights being published.
    heights: Mutex<BTreeSet<u64>>,
    /// Proved requests in flight.
    open: AtomicUsize,
    /// Publishers still running.
    publishers: AtomicUsize,
}

impl Outbox {
    fn new(finished: Arc<Mailbox<Published>>, publishers: usize) -> Self {
        Self {
            finished,
            heights: Mutex::default(),
            open: AtomicUsize::new(0),
            publishers: AtomicUsize::new(publishers),
        }
    }

    fn heights(&self) -> MutexGuard<'_, BTreeSet<u64>> {
        self.heights.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Finished proofs no publisher has taken.
    fn waiting(&self) -> usize {
        self.finished.slots().items.len()
    }

    /// The next finished proof whose height no publisher has in hand: a
    /// reorg can produce two proofs of one height, never sent at once.
    fn take(&self) -> Option<(Published, Height<'_>)> {
        let published = self
            .finished
            .take_if(|next| self.heights().insert(next.job.block_number))?;
        let height = Height(self, published.job.block_number);
        Some((published, height))
    }
}

/// A height being published, free again when this is dropped, also by a
/// panic.
struct Height<'a>(&'a Outbox, u64);

impl Drop for Height<'_> {
    fn drop(&mut self) {
        self.0.heights().remove(&self.1);
        self.0.finished.recheck();
    }
}

/// A running publisher. The mailbox closes with the last one, so that one
/// lost to a panic leaves the others, and the prover, at work.
struct Publisher<'a>(&'a Outbox);

impl Drop for Publisher<'_> {
    fn drop(&mut self) {
        if self.0.publishers.fetch_sub(1, Ordering::SeqCst) == 1 {
            self.0.finished.close();
        }
    }
}

/// One publisher a sink, all taking finished proofs from the same mailbox:
/// each publishes a proof, then verifies it. Blocks may reach EthProofs out
/// of order.
fn start_publishers(
    finished: Arc<Mailbox<Published>>,
    tools: Tools,
    verifier: Verifier,
    sinks: Vec<Box<dyn Sink + Send>>,
    health: Arc<Mutex<Health>>,
) -> Vec<JoinHandle<()>> {
    let shared = Arc::new((tools, verifier, Outbox::new(finished, sinks.len())));
    sinks
        .into_iter()
        .map(|mut sink| {
            let (shared, health) = (Arc::clone(&shared), Arc::clone(&health));
            thread::spawn(move || {
                let (tools, verifier, outbox) = &*shared;
                let _publisher = Publisher(outbox);
                while let Some((Published { job, proven }, _height)) = outbox.take() {
                    let n = job.block_number;
                    // `finish` reads the status replies that have arrived
                    // before every send; it never waits for one.
                    let finished = panic::catch_unwind(AssertUnwindSafe(|| {
                        finish(
                            &job,
                            tools,
                            verifier,
                            proven,
                            outbox,
                            sink.as_mut(),
                            &mut std::io::stderr(),
                        )
                    }));
                    match finished {
                        Ok(Ok(Finished::Report(_))) => health
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .published(n),
                        Ok(Ok(_)) => {}
                        Ok(Err(error)) => failed(&health, n, &error),
                        Err(panic) => {
                            failed(&health, n, "its publisher panicked");
                            eprintln!(
                                "ETHPROOFS ALERT a publisher panicked on block {n}: {} left",
                                outbox.publishers.load(Ordering::SeqCst) - 1
                            );
                            panic::resume_unwind(panic);
                        }
                    }
                }
            })
        })
        .collect()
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
/// own threads. `proved_sinks` holds one sink for each proof published at
/// once ([`PUBLISHERS`] in the client); it panics on an empty one, which
/// would prove blocks and publish none.
pub fn start_follower(
    tools: Tools,
    mut prover: Option<ResidentProver>,
    verifier: Verifier,
    queued_sink: Box<dyn Sink + Send>,
    proving_sink: Box<dyn Sink + Send>,
    proved_sinks: Vec<Box<dyn Sink + Send>>,
) -> Follower {
    assert!(!proved_sinks.is_empty(), "no sink for the proofs");
    let heads = Mailbox::<(BlockJob, Timeline)>::new(HEAD_SLOTS);
    let health = Arc::new(Mutex::new(Health::default()));
    let ready = Mailbox::<Ready>::new(INPUT_SLOTS);
    let finished = Mailbox::<Published>::new(PUBLISH_SLOTS);
    let fetch_tools = tools.clone();
    let prove_tools = tools.clone();

    let (queued, queued_announcer) = start_announcer(Stage::Queued, queued_sink, std::io::stderr());
    let (proving, proving_announcer) =
        start_announcer(Stage::Proving, proving_sink, std::io::stderr());
    // Set while the prover's next block will be a fresh session's first: a
    // warm-up block, never reported, so its queued post is held back.
    let warmup_next = prover.as_ref().map(ResidentProver::warmup_next);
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
                let receipt = if warmup_next
                    .as_ref()
                    .is_some_and(|next| next.load(Ordering::SeqCst))
                {
                    None
                } else {
                    let Some(receipt) = announce_later(&queued, Stage::Queued, job.block_ref())
                    else {
                        break;
                    };
                    Some(receipt)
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
                        queued_sent: receipt.is_some(),
                        statuses: Statuses {
                            outcomes: Vec::new(),
                            pending: receipt
                                .map(|receipt| (Stage::Queued, receipt))
                                .into_iter()
                                .collect(),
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
                queued_sent,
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
                let warmup = match prover.as_mut().map(ResidentProver::next_block) {
                    Some(Ok(warmup)) => warmup,
                    Some(Err(error)) => {
                        failed(&health, n, &error);
                        continue;
                    }
                    None => false,
                };
                if warmup {
                    // A fresh prover's first block pays its one-time setup:
                    // proved, kept on disk, never reported. A failed one
                    // leaves the next block as the warm-up block.
                    match prove_input(
                        &job,
                        &prove_tools,
                        &prepared.input,
                        prover.as_mut(),
                        &mut timeline,
                    ) {
                        Ok(_) if queued_sent => eprintln!(
                            "warm-up block {n} not reported (its queued post had already gone out)"
                        ),
                        Ok(_) => eprintln!("warm-up block {n} not reported"),
                        Err(error) => failed(&health, n, &format!("warm-up block: {error}")),
                    }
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
                        "Block {} not published: {PUBLISH_SLOTS} newer proofs wait for the publisher at={:.3}",
                        dropped.job.block_number,
                        unix(SystemTime::now())
                    ),
                    Ok(None) => {}
                }
            }
        })
    };
    let publishers = start_publishers(finished, tools, verifier, proved_sinks, Arc::clone(&health));

    Follower {
        heads,
        health,
        workers: [queued_announcer, fetcher, prover, proving_announcer]
            .into_iter()
            .chain(publishers)
            .collect(),
    }
}

#[cfg(all(test, unix))]
mod publish_replay;

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    pub(super) fn script(dir: &Path, name: &str, body: &str) -> PathBuf {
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
        // A late success of an older block ends nothing.
        health.published(9);
        assert!(health.last.is_some());
        health.published(10);
        assert!(health.last.is_none());
        // A far too high number does not hold the count for ever.
        health.failed(u64::MAX, "a wrong head");
        health.published(11);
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
                watch: &mut dyn FnMut(Attempt<'_>) -> bool,
            ) -> Result<PostOutcome, String> {
                // Two attempts, as a retried send makes.
                for _ in 0..2 {
                    before_send()?;
                    if self.spent {
                        return Err("retry deadline reached".into());
                    }
                    watch(Attempt::Start);
                    let _ = self.post(path, body);
                    watch(Attempt::End("none"));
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
        let outbox = Outbox::new(Mailbox::new(PUBLISH_SLOTS), 1);
        let mut log = Vec::new();
        post_proved(
            &mut sink,
            7,
            &Value::Null,
            &mut log,
            &mut timeline,
            &outbox,
            &mut || Ok(()),
        )
        .unwrap();
        let log = String::from_utf8(log).unwrap();
        let sends: Vec<_> = log
            .lines()
            .filter_map(|line| line.strip_prefix("ETHPROOFS SEND block=7 attempt="))
            .collect();
        assert_eq!(sends.len(), 2, "{log}");
        for (send, attempt) in sends.iter().zip(["1 ", "2 "]) {
            assert!(send.starts_with(attempt), "{log}");
            assert!(
                send.ends_with(" outcome=none open=0->0 waiting=0->0 others=0"),
                "{log}"
            );
        }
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
            7,
            &Value::Null,
            &mut Vec::new(),
            &mut refused,
            &outbox,
            &mut || Err("block 7 is now 0xbb".into()),
        );
        assert!(error.is_err());
        assert_eq!(mark(&refused), None);

        sink.spent = true;
        let mut unsent = Timeline::new(7, None, SystemTime::now());
        let error = post_proved(
            &mut sink,
            7,
            &Value::Null,
            &mut Vec::new(),
            &mut unsent,
            &outbox,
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
