//! TCP range attempts over one-shot connections or resident worker sessions.
//! Deploy the same executable and proof settings to every host on a private
//! network. Topology tokens authenticate peers and frames. The link carries
//! proof frames and any streamed inputs in plaintext.

use super::stages::Clock;
use super::wire::{self, Attempt, Connection, Digest32, Kind, Reader};
use super::{super::*, Owned, Plan, range};
use crate::lfm::{
    block_node::BlockLayout,
    cluster_levels::{self, BuiltJoin, LeafArena, LeafInput, LeafMap, LeafPrebuild},
    last_level::{LastLevel, ProofCompression},
    levels::level_rounds,
    merkle_cap::CapMux,
    release_files::ReleaseFiles,
    whir_block::{WhirBlockPlan, group_arena_words, leaf_arena_under},
    wlfm::{LeafArtifacts, WlfmProof},
    wlfm_leg::WlfmChild,
};
use crypto::hash::blake3::chain::Blake3Std;
use digest::Digest;
use rkyv::util::AlignedVec;
use stark::multilinear_block::replica::{self, Committed, GroupParts, GroupShape, SealedPlan};
use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::{self, Read},
    net::{SocketAddr, TcpListener, TcpStream},
    num::NonZeroUsize,
    path::Path,
    sync::{
        Arc, Condvar, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc,
    },
    time::Duration,
};

#[cfg(unix)]
use std::{fs::OpenOptions, os::unix::fs::OpenOptionsExt};

type WireResult<T> = io::Result<T>;
type Receipt = Committed<E>;
type Parts = GroupParts<F, E>;
/// A committed group, the worker's card for its opening, and its sent receipt.
type SentGroup<'a> = (super::Committed<'a>, usize, CommitReply);

pub(crate) const ELF_LIMIT: usize = 64 << 20;
pub(crate) const INPUT_LIMIT: usize = 128 << 20;
#[cfg(feature = "parallel")]
const LEAF_LANE_THREADS: usize = 4;
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(1);
const SESSION_HANDSHAKE_TIMEOUT: Duration = Duration::from_millis(250);
const ACCEPT_POLL: Duration = Duration::from_millis(10);
const HANDSHAKE_LOG_INTERVAL: Duration = Duration::from_secs(5);
const FINISH_TIMEOUT: Duration = Duration::from_secs(1);
// A session startup and the final acknowledgement can cross a relay.
const SESSION_CONTROL_TIMEOUT: Duration = Duration::from_secs(5);
const WATCHDOG_GRACE: Duration = Duration::from_secs(1);
/// How long a repeated worker waits for the coordinator's next attempt unless
/// the topology says otherwise (`next-attempt-ms`). Between two attempts the
/// `cli prove --topology` runner proves the join, publishes the file and checks it;
/// after a refusal it also proves the block locally and checks that proof
/// before it starts the next run. The check alone took 47 s on a median block
/// and 90 s on a large one, so the worker's startup limit (5 s by default) is
/// far too short, and a refusal's local proof and second check on a large
/// block may need more than this default.
const NEXT_ATTEMPT_WAIT: Duration = Duration::from_secs(600);

#[derive(Clone)]
struct Endpoint {
    address: SocketAddr,
    ordinals: Vec<u32>,
    token: Option<Digest32>,
}

/// Text configuration. Each worker line is in placement order. Use a unique
/// 32-byte hex token per endpoint, and CUDA ordinals as visible to that process.
///
/// ```text
/// coordinator 127.0.0.1:48000
/// worker 127.0.0.1:48001 0 <64 hex digits>
/// worker 127.0.0.1:48002 0,1 <64 hex digits>
/// windows 16,32
/// deadlines-ms 5000 30000 30000
/// next-attempt-ms 600000
/// fallback local
/// ```
///
/// The coordinator dials the workers. Its address identifies it in the
/// handshake. Worker copies may replace every other token with `-`.
/// The optional `deadlines-ms` line sets startup, commit and opening limits
/// (defaults: 5 s, 30 s and 30 s). Set larger limits for larger workloads.
/// A design B worker reads its release files (hundreds of megabytes) before it
/// opens its port, and its handshake needs their digests: a one-shot
/// coordinator dials again until startup ends, so that limit must cover a
/// worker's read from a cold disk when the two start together.
/// A worker serving several attempts (`cli worker --runs N`) waits startup
/// for the first and the optional `next-attempt-ms` limit (default 600 s)
/// for each later one, from the end of the attempt before: long enough for
/// the coordinator to prove the join and check its file in between (after a
/// refusal, also a local proof and its check; raise the limit for large
/// blocks). Each connection uses the startup limit through Start, then
/// the commit duration as a separate budget for input negotiation and transfer.
/// The coordinator starts the commit phase after every worker verifies its inputs.
/// Workers allow at most one second per handshake within startup. The final
/// acknowledgement is best effort, with at most one second to collect it.
/// The optional `fallback local` line retries failures during cluster
/// proving. It defaults to off.
/// `windows` gives one exclusive end window per worker (or `auto` /
/// `staged`). The coordinator owns the open-ended final range and the halting
/// window. The line is required.
/// A worker with `--input-dir` looks up the ELF and input by BLAKE3 digest in
/// that directory. The coordinator streams any files the worker needs.
/// Use a private network or tunnel to keep the traffic confidential.
///
/// The `cli prove --topology` runner publishes each file before checking it, so a
/// published file may not have been checked yet. Consumers must compare the
/// file's statement with the one they expect and verify the file themselves
/// (`BlockLevelsFile::verify_range_compression_ethrex`, or
/// `verify_compression_ethrex` for a block that ended as one range). After a
/// refusal, the
/// runner adds `run k: <reason>` to `OUTPUT.refused` before anything else,
/// then makes a fresh local proof regardless of the `fallback` setting; a
/// checked local proof replaces the run's file once, and any failure on the
/// way ends the process with the refused file still at OUTPUT. The marker
/// carries no trust either way:
/// - no entry does not mean the file passed: a kill or crash during the
///   check leaves an unchecked file and no entry;
/// - an entry stays after the local replacement and after later runs
///   overwrite OUTPUT, so it can describe a file no longer there;
/// - entries are keyed by run number, which restarts at 1 with each
///   invocation: a later invocation's accepted run k clears an earlier
///   invocation's entry for run k, and entries above its own `--runs` stay.
#[derive(Clone)]
pub struct Topology {
    coordinator: SocketAddr,
    endpoints: Vec<Endpoint>,
    cuts: Vec<usize>,
    /// The rule `windows auto` / `windows staged` places the cut by.
    cut_rule: super::cut::CutRule,
    startup: Duration,
    commit: Duration,
    open: Duration,
    next_attempt: Duration,
    fallback: bool,
}

impl Topology {
    pub fn read(path: &Path) -> WireResult<Self> {
        let mut bytes = String::new();
        File::open(path)?
            .take((16 << 10) + 1)
            .read_to_string(&mut bytes)?;
        Self::parse(&bytes)
    }

    pub fn parse(text: &str) -> WireResult<Self> {
        if text.len() > 16 << 10 {
            return Err(wire::invalid("topology exceeds 16 KiB"));
        }
        let mut coordinator = None;
        let mut endpoints: Vec<Endpoint> = Vec::new();
        let mut deadlines = None;
        let mut next_attempt = None;
        let mut cuts = None;
        let mut staged = false;
        let mut cut_weights: Option<String> = None;
        let mut fallback = false;
        for (i, line) in text.lines().enumerate() {
            let fields: Vec<_> = line
                .split('#')
                .next()
                .unwrap_or_default()
                .split_whitespace()
                .collect();
            let bad = || wire::invalid(format!("invalid topology at line {}", i + 1));
            match fields.as_slice() {
                [] => {}
                ["coordinator", addr] if coordinator.is_none() => {
                    coordinator = Some(addr.parse::<SocketAddr>().map_err(|_| bad())?);
                }
                ["worker", addr, cards, key] if endpoints.len() < wire::MAX_WORKERS => {
                    let address = addr.parse::<SocketAddr>().map_err(|_| bad())?;
                    let ordinals: Vec<u32> = cards
                        .split(',')
                        .map(str::parse)
                        .collect::<Result<_, _>>()
                        .map_err(|_| bad())?;
                    if ordinals.len() > wire::MAX_WORKERS || address.port() == 0 {
                        return Err(bad());
                    }
                    let token = if *key == "-" {
                        None
                    } else {
                        if key.len() != 64 || !key.is_ascii() {
                            return Err(bad());
                        }
                        let mut token = [0; 32];
                        for (i, byte) in token.iter_mut().enumerate() {
                            *byte = u8::from_str_radix(&key[2 * i..2 * i + 2], 16)
                                .map_err(|_| bad())?;
                        }
                        Some(token)
                    };
                    if endpoints
                        .iter()
                        .any(|e| e.address == address || (token.is_some() && e.token == token))
                    {
                        return Err(bad());
                    }
                    endpoints.push(Endpoint {
                        address,
                        ordinals,
                        token,
                    });
                }
                ["deadlines-ms", startup, commit, open] if deadlines.is_none() => {
                    let millis = |s: &str| {
                        s.parse::<u64>()
                            .ok()
                            .filter(|ms| (1..=3_600_000).contains(ms))
                            .map(Duration::from_millis)
                            .ok_or_else(bad)
                    };
                    deadlines = Some((millis(startup)?, millis(commit)?, millis(open)?));
                }
                ["next-attempt-ms", wait] if next_attempt.is_none() => {
                    next_attempt = Some(
                        wait.parse::<u64>()
                            .ok()
                            .filter(|ms| (1..=3_600_000).contains(ms))
                            .map(Duration::from_millis)
                            .ok_or_else(bad)?,
                    );
                }
                // The cut placed by every machine's count pass ([`super::cut`]),
                // marked by an empty cut list.
                ["windows", "auto"] if cuts.is_none() => cuts = Some(Vec::new()),
                // The same, placed by the two-stage model ([`super::cut::Staged`]).
                ["windows", "staged"] if cuts.is_none() => {
                    cuts = Some(Vec::new());
                    staged = true;
                }
                // The staged model's weights from a file (the fit's weights
                // output, `cut::Staged::from_text`); otherwise the compiled
                // ones.
                ["cut-weights", path] if cut_weights.is_none() => {
                    cut_weights = Some((*path).to_string());
                }
                ["windows", word] if cuts.is_none() => {
                    cuts = Some(range::parse_cuts(word).map_err(|_| bad())?);
                }
                ["fallback", "local"] if !fallback => fallback = true,
                _ => return Err(bad()),
            }
        }
        let coordinator = coordinator.ok_or_else(|| wire::invalid("missing coordinator"))?;
        if endpoints.is_empty() || endpoints.iter().any(|e| e.address == coordinator) {
            return Err(wire::invalid(
                "topology needs distinct coordinator and worker addresses",
            ));
        }
        // The replicated witness protocol (a topology with no `windows` line)
        // is retired: every topology proves range levels.
        let cuts = cuts.ok_or_else(|| {
            wire::invalid(
                "a topology needs a `windows` line (a cut list, auto or staged); the \
                 replicated witness protocol is retired",
            )
        })?;
        if !cuts.is_empty() && cuts.len() != endpoints.len() {
            return Err(wire::invalid(
                "a range topology needs one window boundary per worker",
            ));
        }
        if cut_weights.is_some() && !staged {
            return Err(wire::invalid("cut-weights needs windows staged"));
        }
        let cut_rule = if staged {
            let weights = match cut_weights {
                Some(path) => {
                    let text = std::fs::read_to_string(&path)
                        .map_err(|e| wire::invalid(format!("cut weights {path}: {e}")))?;
                    super::cut::Staged::from_text(&text).map_err(wire::invalid)?
                }
                None => super::cut::Staged::fitted(),
            };
            super::cut::CutRule::Staged(Arc::new(weights))
        } else {
            super::cut::CutRule::Sum
        };
        let (startup, commit, open) = deadlines.unwrap_or((
            Duration::from_secs(5),
            Duration::from_secs(30),
            Duration::from_secs(30),
        ));
        Ok(Self {
            coordinator,
            endpoints,
            cuts,
            cut_rule,
            startup,
            commit,
            open,
            next_attempt: next_attempt.unwrap_or(NEXT_ATTEMPT_WAIT),
            fallback,
        })
    }

    pub fn range_cuts(&self) -> &[usize] {
        &self.cuts
    }

    /// The rule an automatic cut is placed by.
    pub(crate) fn cut_rule(&self) -> &super::cut::CutRule {
        &self.cut_rule
    }

    /// The range cuts this block is proved at: the topology's list, or under
    /// `windows auto` the count pass's ([`super::cut`]).
    pub(crate) fn resolved_cuts(
        &self,
        program: BlockProgram<'_>,
        input: &[u8],
        options: &BlockOptions,
    ) -> Result<Vec<usize>, String> {
        let cuts = self.range_cuts();
        if !cuts.is_empty() {
            return Ok(cuts.to_vec());
        }
        let window = validate_options(options).map_err(|e| e.to_string())?;
        let parsed = program.parse().map_err(|e| e.to_string())?;
        super::cut::rule_cuts(
            parsed.as_ref(),
            input,
            window,
            self.workers(),
            &self.cut_rule,
            &super::cut::Stop::UNBOUNDED,
        )
        .map_err(|e| e.to_string())
    }

    pub(crate) fn local_fallback(&self) -> bool {
        self.fallback
    }

    pub fn workers(&self) -> usize {
        self.endpoints.len()
    }

    /// Pass this as LAMBDA_VM_CARDS when starting the worker, before any CUDA
    /// or Rayon initialization.
    pub fn worker_cards(&self, id: usize) -> WireResult<String> {
        let endpoint = self
            .endpoints
            .get(id)
            .ok_or_else(|| wire::invalid("unknown worker index"))?;
        Ok(endpoint
            .ordinals
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(","))
    }

    fn context(&self, id: usize, profile: &Digest32) -> WireResult<Digest32> {
        let mut digest = Blake3Std::new();
        digest.update(build_id()?);
        digest.update(profile);
        digest.update(self.coordinator.to_string());
        digest.update((id as u64).to_le_bytes());
        digest.update(self.endpoints[id].address.to_string());
        digest.update(self.worker_cards(id)?);
        Ok(digest.finalize().into())
    }

    fn session_context(
        &self,
        id: usize,
        profile: &Digest32,
        guest: &Digest32,
    ) -> WireResult<Digest32> {
        let mut digest = Blake3Std::new();
        digest.update(b"lambda-vm cluster TCP session");
        digest.update(self.context(id, profile)?);
        digest.update(guest);
        Ok(digest.finalize().into())
    }
}

/// The fixed program and idle connections owned by a resident coordinator.
pub(crate) struct Session {
    guest: SessionGuest,
    peers: Mutex<Vec<Connection>>,
    /// What this session knows of each worker, by its id.
    seen: Mutex<Vec<Seen>>,
    /// The workers the last attempt could not use though they answered a dial.
    away: Mutex<BTreeMap<usize, Away>>,
    /// Whether this coordinator's own release files were held to a verifier key at its start.
    keyed: bool,
}

/// A worker as a resident coordinator last saw it. A worker's first start may take the whole
/// startup limit. After that, or once it answered, a worker nobody answers for is gone: with a
/// local proof to turn to, waiting that limit out again only delays the block.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Seen {
    /// No connection yet in this process.
    #[default]
    Never,
    /// It answered, and somebody was at its address since ([`nobody_there`]).
    Up,
    /// Nobody was there for [`REFUSED_PATIENCE`], or for the startup limit if it never answered,
    /// the first time at `since` (Unix milliseconds).
    /// Each attempt dials it once, so a restarted worker is taken at the next one.
    Gone { since: u64 },
}

/// How long a refusing port is dialled again once its worker has answered in this session.
const REFUSED_PATIENCE: Duration = Duration::from_secs(2);

impl Seen {
    /// Until when a refused connection is tried again, of an attempt that connects by `deadline`.
    fn refused_until(self, deadline: Instant, local_proof: bool) -> Instant {
        match self {
            Self::Up if local_proof => deadline.min(Instant::now() + REFUSED_PATIENCE),
            Self::Gone { .. } if local_proof => Instant::now(),
            _ => deadline,
        }
    }

    /// The worker after a dial begun at `at`: `refused` is an address where nobody was to the end
    /// ([`nobody_there`]).
    fn after(self, refused: bool, at: u64) -> Self {
        match (self, refused) {
            (_, false) => Self::Up,
            (Self::Gone { since }, true) => Self::Gone { since },
            // One that never answered too: its first start had the whole startup limit, and a
            // wrong address in the topology must not cost every block without a word.
            (_, true) => Self::Gone { since: at },
        }
    }
}

/// The log line of a block proved locally because worker `id` is gone. Its words are fixed: a
/// watchdog matches `CLUSTER WORKER GONE`.
fn worker_gone_line(id: usize, since: u64, now: u64) -> String {
    format!(
        "CLUSTER WORKER GONE W{id} since_unix_ms={since} for_s={} PROVING LOCALLY",
        now.saturating_sub(since) / 1000
    )
}

/// Whether the dial's error says that nobody is at the address: its port refuses, or no route
/// leads to the host.
fn nobody_there(error: &io::Error) -> bool {
    use io::ErrorKind::{ConnectionRefused, HostUnreachable, NetworkDown, NetworkUnreachable};
    matches!(
        error.kind(),
        ConnectionRefused | HostUnreachable | NetworkDown | NetworkUnreachable
    )
}

/// Why a worker that can be dialled is not used.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Away {
    /// Its last handshake failed, with [`worker_refused_line`]'s word.
    Refused(String),
    /// It did not answer within a limit: in the handshake (`startup`) or after it (`job`). Until
    /// an attempt succeeds with it, it gets [`REFUSED_PATIENCE`] for each first answer, not the
    /// whole limit again.
    Stalled(&'static str),
    /// It reported that its part of the last attempt failed, with its reason. Its connection is
    /// closed on both sides; the next attempt connects again, so a worker that can still serve
    /// is used, and one that cannot costs that attempt the time to its next report.
    Failed(String),
}

/// The log line of a block proved locally because worker `id` reported that its part failed. Its
/// words up to the colon are fixed: a watchdog matches `CLUSTER WORKER FAILED`. The worker's
/// reason follows the colon, in its own words. `CLUSTER WORKER BACK W<id>` follows the first
/// block it proves again.
fn worker_failed_line(id: usize, reason: &str) -> String {
    format!("CLUSTER WORKER FAILED W{id} PROVING LOCALLY: {reason}")
}

/// The log line of a block proved locally because worker `id` did not answer within a limit. Its
/// words are fixed: a watchdog matches `CLUSTER WORKER STALLED`. `why` is `startup` (it did not
/// take the connection or never ended the handshake) or `job` (it was authenticated and stopped
/// answering after that). `CLUSTER WORKER BACK W<id>` follows the first block it proves again.
fn worker_stalled_line(id: usize, why: &str) -> String {
    format!("CLUSTER WORKER STALLED W{id} why={why} PROVING LOCALLY")
}

/// The log line of a block proved locally because worker `id` answered and was turned away. Its
/// words are fixed: a watchdog matches `CLUSTER WORKER REFUSED`. `why` is one word: the release
/// files that differ, by their environment words and joined by commas; `build-or-settings`
/// (another executable, other proof options, guest, topology or token); or `closed-in-handshake`
/// (it hung up before it was authenticated, as a build of another frame version does).
/// `CLUSTER WORKER BACK W<id>` follows once it is accepted.
fn worker_refused_line(id: usize, why: &str) -> String {
    format!("CLUSTER WORKER REFUSED W{id} why={why} PROVING LOCALLY")
}

/// [`worker_refused_line`]'s word for the failed handshake `error`; `None`: a limit passed.
fn refusal_word(error: &io::Error) -> Option<String> {
    use io::ErrorKind::{BrokenPipe, ConnectionAborted, ConnectionReset, UnexpectedEof};
    if let Some(refused) = error
        .get_ref()
        .and_then(|e| e.downcast_ref::<wire::Refused>())
    {
        return Some(refused.why.clone());
    }
    matches!(
        error.kind(),
        BrokenPipe | ConnectionAborted | ConnectionReset | UnexpectedEof
    )
    .then(|| "closed-in-handshake".into())
}

fn unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |t| t.as_millis() as u64)
}

impl Session {
    /// `keyed`: the caller held this process's release files to a verifier key.
    pub(crate) fn new(elf: Vec<u8>, keyed: bool) -> Result<Self, Error> {
        let guest = SessionGuest::new(elf)?;
        // Read here, before the first block: every connection compares them.
        ReleaseFiles::loaded_to_prove().map_err(fail)?;
        lock_block_pool();
        Ok(Self {
            guest,
            peers: Mutex::new(Vec::new()),
            seen: Mutex::new(Vec::new()),
            away: Mutex::new(BTreeMap::new()),
            keyed,
        })
    }

    /// Connects to worker `id` by `deadline`, a refusing port dialled again for as long as what
    /// this session saw of the worker allows ([`Seen::refused_until`]).
    fn dial(
        &self,
        id: usize,
        address: SocketAddr,
        deadline: Instant,
        local_proof: bool,
    ) -> WireResult<TcpStream> {
        let at = unix_ms();
        let seen = self.seen.lock().unwrap().get(id).copied();
        let seen = seen.unwrap_or_default();
        let made = connect(address, deadline, seen.refused_until(deadline, local_proof));
        let refused = made.as_ref().is_err_and(nobody_there);
        match &made {
            Err(error) if passed_limit(error) => {
                let stalled = Away::Stalled("startup");
                self.away.lock().unwrap().insert(id, stalled);
            }
            Err(_) => {
                self.away.lock().unwrap().remove(&id);
            }
            Ok(_) => {}
        }
        if made.is_ok() || refused {
            if made.is_ok() && matches!(seen, Seen::Gone { .. }) {
                eprintln!("CLUSTER WORKER BACK W{id}");
            }
            let mut all = self.seen.lock().unwrap();
            if all.len() <= id {
                all.resize(id + 1, Seen::default());
            }
            all[id] = seen.after(refused, at);
        }
        made
    }

    /// Keeps what the handshake with worker `id` ended in. One that stalled before is not back
    /// yet: its listener answers for a driver that may still hang.
    fn shook_hands(&self, id: usize, failed: Option<&io::Error>) {
        let mut all = self.away.lock().unwrap();
        match (failed.map(refusal_word), all.get(&id)) {
            (Some(Some(why)), _) => {
                all.insert(id, Away::Refused(why));
            }
            (Some(None), _) => {
                all.insert(id, Away::Stalled("startup"));
            }
            (None, Some(Away::Refused(_))) => {
                all.remove(&id);
                eprintln!("CLUSTER WORKER BACK W{id}");
            }
            (None, Some(Away::Stalled(_))) => {
                all.insert(id, Away::Stalled("job"));
            }
            (None, Some(Away::Failed(_)) | None) => {}
        }
    }

    /// Whether worker `id` stalled and has not proved since.
    fn stalled(&self, id: usize) -> bool {
        matches!(self.away.lock().unwrap().get(&id), Some(Away::Stalled(_)))
    }

    /// An attempt ended because worker `id` passed a limit (`None`: one of the `workers`). The
    /// dial and the handshake keep theirs, so one not named yet stopped after them.
    pub(crate) fn passed_a_limit(&self, id: Option<usize>, workers: usize) {
        let mut all = self.away.lock().unwrap();
        for id in id.map_or(0..workers, |id| id..id + 1) {
            if !matches!(all.get(&id), Some(Away::Stalled(_))) {
                all.insert(id, Away::Stalled("job"));
            }
        }
    }

    /// An attempt ended because worker `id` (`None`: one of the `workers`) reported `reason`.
    pub(crate) fn reported(&self, id: Option<usize>, workers: usize, reason: &str) {
        let mut all = self.away.lock().unwrap();
        for id in id.map_or(0..workers, |id| id..id + 1) {
            all.insert(id, Away::Failed(reason.to_string()));
        }
    }

    /// An attempt succeeded: every worker is back.
    pub(crate) fn all_back(&self) {
        for id in std::mem::take(&mut *self.away.lock().unwrap()).into_keys() {
            eprintln!("CLUSTER WORKER BACK W{id}");
        }
    }

    /// Whether the release files of this coordinator are known to be the release's.
    pub(crate) fn keyed(&self) -> bool {
        self.keyed
    }

    /// Says in the log, one line a worker, which workers the block is proved without: those turned
    /// away ([`worker_refused_line`]), those that stopped answering ([`worker_stalled_line`]),
    /// those that reported a failure ([`worker_failed_line`]) and those gone ([`worker_gone_line`]).
    pub(crate) fn log_missing_workers(&self) {
        for (&id, away) in self.away.lock().unwrap().iter() {
            let line = match away {
                Away::Refused(why) => worker_refused_line(id, why),
                Away::Stalled(why) => worker_stalled_line(id, why),
                Away::Failed(reason) => worker_failed_line(id, reason),
            };
            eprintln!("{line}");
        }
        for (id, seen) in self.seen.lock().unwrap().iter().enumerate() {
            if let Seen::Gone { since } = seen {
                eprintln!("{}", worker_gone_line(id, *since, unix_ms()));
            }
        }
    }

    pub(crate) fn close_peers(&self) {
        self.peers.lock().unwrap().clear();
    }

    /// The fixed guest's ELF bytes.
    pub(crate) fn elf(&self) -> &[u8] {
        &self.guest.elf
    }
}

struct SessionGuest {
    elf: Vec<u8>,
    program: Elf,
    digest: Digest32,
}

impl SessionGuest {
    fn new(elf: Vec<u8>) -> Result<Self, Error> {
        if elf.is_empty() || elf.len() > ELF_LIMIT {
            return Err(fail("ELF exceeds cluster limits"));
        }
        let program = Elf::load(&elf).map_err(|e| Error::ElfLoad(e.to_string()))?;
        let digest = hash(&elf);
        Ok(Self {
            elf,
            program,
            digest,
        })
    }
}

/// The guest bytes and any parsed program come from the same source.
#[derive(Clone, Copy)]
pub(crate) enum ClusterGuest<'a> {
    OneShot(&'a [u8]),
    Session(&'a Session),
}

impl<'a> ClusterGuest<'a> {
    pub(crate) fn program(self) -> BlockProgram<'a> {
        match self {
            Self::OneShot(elf) => elf.into(),
            Self::Session(session) => {
                BlockProgram::loaded(&session.guest.elf, &session.guest.program)
            }
        }
    }

    pub(crate) fn session(self) -> Option<&'a Session> {
        match self {
            Self::OneShot(_) => None,
            Self::Session(session) => Some(session),
        }
    }
}

fn build_id() -> WireResult<Digest32> {
    static BUILD: OnceLock<Digest32> = OnceLock::new();
    if let Some(id) = BUILD.get() {
        return Ok(*id);
    }
    let mut file = File::open(std::env::current_exe()?)?;
    let mut digest = Blake3Std::new();
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let size = file.read(&mut buffer)?;
        if size == 0 {
            break;
        }
        digest.update(&buffer[..size]);
    }
    Ok(*BUILD.get_or_init(|| digest.finalize().into()))
}

fn profile(opts: &ProofOptions, format: &BlockFormat) -> Digest32 {
    let mut digest = Blake3Std::new();
    digest.update(format!("{opts:?}\n{format:?}"));
    digest.update([u8::from(crypto::grinding::deterministic())]);
    digest.finalize().into()
}

// These settings configure every machine's range build alike. Card placement
// and its memory budget are local to each host.
pub(crate) const BUILD_SETTINGS: &[&str] = &[
    LOCAL_LANE_ENV,
    multilinear_block::CS_PROBE_ENV,
    multilinear_block::MERGE_PROBE_ENV,
    "LAMBDA_VM_INROW_SIDES_PINNED",
    "LAMBDA_VM_WORD_STREAM",
    "LAMBDA_VM_WORD_CHUNKS",
    FINISH_LATE_FIRST_ENV,
    "LAMBDA_VM_HOST_HOIST",
    "LAMBDA_VM_WALK_CUTS",
    "LAMBDA_VM_FINISH_EARLY",
    "LAMBDA_VM_LIGHT_WALK",
    "LAMBDA_VM_BLOCK_REGEN",
    "LAMBDA_VM_BLOCK_WALKERS",
    PAGES_FIRST_ENV,
    REST_AIRS_BESIDE_ENV,
    CLOSE_BEFORE_BITWISE_ENV,
    "LAMBDA_VM_BLOCK_CARD_FILL",
    STREAM_KECCAK_RND_ENV,
    KECCAK_RND_OWN_GROUPS_ENV,
    EXEC_STREAM_ENV,
    executor::vm::engine::ENGINE_KNOB,
    "LAMBDA_VM_EXEC_HISTORY",
    "LAMBDA_VM_EXEC_HISTORY_CHECK",
    "LAMBDA_VM_EXEC_SHADOW",
    "LAMBDA_VM_FINISH_BITWISE_DIRECT",
    "LAMBDA_VM_FINISH_KECCAK_W_SPLIT",
];

thread_local! {
    static SETTINGS: RefCell<Option<Arc<[Option<String>]>>> = const { RefCell::new(None) };
}

pub(crate) fn setting(name: &str) -> Option<String> {
    SETTINGS.with(|slot| {
        if let Some(settings) = slot.borrow().as_ref()
            && let Some(index) = BUILD_SETTINGS.iter().position(|&key| key == name)
        {
            return settings.get(index).cloned().flatten();
        }
        std::env::var(name).ok()
    })
}

pub(crate) fn witness_settings() -> Option<Arc<[Option<String>]>> {
    SETTINGS.with(|slot| slot.borrow().clone())
}

/// Installs forwarded settings on this thread until dropped.
struct SettingsGuard(Option<Arc<[Option<String>]>>);

impl SettingsGuard {
    fn install(settings: Option<Arc<[Option<String>]>>) -> Option<Self> {
        settings.map(|settings| Self(SETTINGS.with(|slot| slot.replace(Some(settings)))))
    }
}

impl Drop for SettingsGuard {
    fn drop(&mut self) {
        SETTINGS.with(|slot| slot.replace(self.0.take()));
    }
}

/// A resident committed Pair job faults a short-lived heap beside the cached
/// level-one programs on both hosts. On Linux, the allocator's huge-page
/// advice can make those faults enter direct compaction. The CUDA pool is
/// already faulted and locked when the resident endpoints accept a job.
#[cfg(all(target_os = "linux", feature = "cuda"))]
struct FixedJobPages;

#[cfg(all(target_os = "linux", feature = "cuda"))]
static FIXED_JOB_PAGES: Mutex<usize> = Mutex::new(0);

#[cfg(all(target_os = "linux", feature = "cuda"))]
impl FixedJobPages {
    fn enter(resident: bool, fixed: u8) -> Option<Self> {
        if !resident || fixed != FIXED_REQUIRE_COMMITTED {
            return None;
        }
        // Deferred and disabled defragmentation let the heap take a huge
        // page when one is already available, without compacting on fault.
        let defrag = std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/defrag");
        if defrag.is_ok_and(|policy| {
            policy
                .split_whitespace()
                .any(|mode| matches!(mode, "[defer]" | "[never]"))
        }) {
            return None;
        }
        let mut jobs = FIXED_JOB_PAGES.lock().unwrap_or_else(|e| e.into_inner());
        if *jobs == 0 {
            // SAFETY: both operations take integer arguments only. Preserve an
            // existing process policy, including one set by the caller.
            unsafe {
                match libc::prctl(libc::PR_GET_THP_DISABLE, 0usize, 0usize, 0usize, 0usize) {
                    0 => {}
                    -1 => {
                        eprintln!(
                            "CLUSTER TCP: cannot read THP policy: {}",
                            io::Error::last_os_error()
                        );
                        return None;
                    }
                    _ => return None,
                }
                if libc::prctl(libc::PR_SET_THP_DISABLE, 1usize, 0usize, 0usize, 0usize) != 0 {
                    eprintln!(
                        "CLUSTER TCP: cannot disable heap THP for fixed job: {}",
                        io::Error::last_os_error()
                    );
                    return None;
                }
            }
        }
        *jobs += 1;
        Some(Self)
    }
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
impl Drop for FixedJobPages {
    fn drop(&mut self) {
        let mut jobs = FIXED_JOB_PAGES.lock().unwrap_or_else(|e| e.into_inner());
        *jobs -= 1;
        if *jobs == 0 {
            // SAFETY: integer arguments only. The last fixed job restores
            // the policy observed by the first.
            let restored =
                unsafe { libc::prctl(libc::PR_SET_THP_DISABLE, 0usize, 0usize, 0usize, 0usize) };
            if restored != 0 {
                eprintln!(
                    "CLUSTER TCP: cannot restore THP policy: {}",
                    io::Error::last_os_error()
                );
            }
        }
    }
}

pub(crate) fn with_settings<T>(
    settings: Option<Arc<[Option<String>]>>,
    run: impl FnOnce() -> T,
) -> T {
    let _guard = SettingsGuard::install(settings);
    run()
}

static LOCAL_FALLBACKS: AtomicU64 = AtomicU64::new(0);

/// How many times this process has retried a cluster proving failure locally.
pub fn local_fallbacks() -> u64 {
    LOCAL_FALLBACKS.load(Ordering::Relaxed)
}

/// Counts one more fallback to a local proof; returns the new count.
pub(crate) fn count_local_fallback() -> u64 {
    LOCAL_FALLBACKS.fetch_add(1, Ordering::Relaxed) + 1
}

/// Test only: the coordinator seals a plan whose derived prepared roots
/// disagree with its groups' (one bit of the first), every digest and
/// challenge taken over that plan: what a worker's own consistency check of
/// a sealed plan refuses.
#[cfg(test)]
pub(crate) static WRONG_DERIVED_ROOT: AtomicBool = AtomicBool::new(false);

#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct Start {
    cuts: Vec<usize>,
    trace_seed: [u8; 16],
    options: BlockOptions,
    settings: Vec<Option<String>>,
    elf_len: usize,
    input_len: usize,
    elf_hash: Digest32,
    input_hash: Digest32,
    /// Route 2 pair, piece 5: the coordinator's fixed request ([`FIXED_OFF`], [`FIXED_PREFER`],
    /// [`FIXED_REQUIRE`], [`FIXED_REQUIRE_COMMITTED`]). On, the pair packs by slot class, cuts on
    /// the 12-window grid, and the
    /// worker ships its groups' level-1 words under the fixed plan instead of a range leaf.
    fixed: u8,
}

/// [`Start::fixed`]: today's range leaves and join.
pub(crate) const FIXED_OFF: u8 = 0;
/// [`Start::fixed`]: the fixed chain (stage 1 has no fallback: as [`FIXED_REQUIRE`]).
pub(crate) const FIXED_PREFER: u8 = 1;
/// [`Start::fixed`]: the fixed chain, or the attempt fails.
pub(crate) const FIXED_REQUIRE: u8 = 2;
/// [`Start::fixed`]: the fixed chain with a joint committed final.
const FIXED_REQUIRE_COMMITTED: u8 = 3;

/// [`Start::fixed`]'s byte of a fixed request.
pub(crate) fn fixed_byte(fixed: crate::lfm::levels::FixedRequest) -> Result<u8, Error> {
    use crate::lfm::levels::FixedRequest;
    match fixed {
        FixedRequest::Off => Ok(FIXED_OFF),
        FixedRequest::Prefer => Ok(FIXED_PREFER),
        FixedRequest::Require => Ok(FIXED_REQUIRE),
        FixedRequest::RequireCommitted if crate::lfm::route2_fixed::INTEGRATED_FIXED_SUITE => {
            Ok(FIXED_REQUIRE_COMMITTED)
        }
        FixedRequest::RequireCommitted => Err(fail(
            "the committed final requires a supported fixed-key suite",
        )),
    }
}

#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct JobStart {
    cuts: Vec<usize>,
    trace_seed: [u8; 16],
    options: BlockOptions,
    settings: Vec<Option<String>>,
    input_len: usize,
    input_hash: Digest32,
    fixed: u8,
}

impl JobStart {
    fn into_start(self, guest: &SessionGuest) -> Start {
        Start {
            cuts: self.cuts,
            trace_seed: self.trace_seed,
            options: self.options,
            settings: self.settings,
            elf_len: guest.elf.len(),
            input_len: self.input_len,
            elf_hash: guest.digest,
            input_hash: self.input_hash,
            fixed: self.fixed,
        }
    }
}

// These are local ceilings for the streamed production posture. In
// particular, peer-supplied sizes never authorize a larger worker allocation.
pub(in crate::block_whir) fn validate_options(options: &BlockOptions) -> WireResult<usize> {
    let window = options
        .window_log2
        .filter(|&log| log <= BLOCK_WINDOW_LOG2)
        .ok_or_else(|| wire::invalid("Start window_log2 exceeds worker limits"))?;
    let rows = &options.max_rows;
    if [
        rows.cpu,
        rows.dvrm,
        rows.mul,
        rows.lt,
        rows.shift,
        rows.branch,
        rows.memw_register,
        rows.eq,
        rows.bytewise,
        rows.cpu32,
        rows.mem_load,
        rows.mem_store,
    ]
    .into_iter()
    .any(|rows| !(1..=BLOCK_MAX_ROWS).contains(&rows))
    {
        return Err(wire::invalid("Start max_rows exceeds worker limits"));
    }
    if [
        (options.keccak_rnd_rows_log2, BLOCK_KECCAK_RND_ROWS_LOG2),
        (options.ecdas_rows_log2, BLOCK_ECDAS_ROWS_LOG2),
        (options.keccak_rows_log2, BLOCK_KECCAK_ROWS_LOG2),
        (options.copy_rows_log2, BLOCK_COPY_ROWS_LOG2),
    ]
    .into_iter()
    .any(|(log, max)| log > max)
    {
        return Err(wire::invalid("Start table cut exceeds worker limits"));
    }
    if options.layout_workers > BLOCK_LAYOUT_WORKERS
        || options
            .layout_ahead
            .is_some_and(|ahead| ahead > BLOCK_LAYOUT_AHEAD)
        || options.layout_workers > 0
            && (options.layout_ahead.is_none() || options.rest_layout_bytes.is_none())
        || options
            .rest_layout_bytes
            .is_some_and(|bytes| !(1..=BLOCK_REST_LAYOUT_BYTES).contains(&bytes))
        || options
            .rest_build_bytes
            .is_some_and(|bytes| !(1..=BLOCK_REST_BUILD_BYTES).contains(&bytes))
        || options.drop_levels.device > 32
        || options.drop_levels.host > 32
    {
        return Err(wire::invalid(
            "Start layout or tree options exceed worker limits",
        ));
    }
    Ok(1 << window)
}

#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct CommitReply {
    group: usize,
    descriptor: Digest32,
    receipt: Receipt,
}

#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct RangeAssignment {
    plan: Plan,
    leaf_statement: OwnedBlockStatement,
}

/// `leaf-plan-done`, with the plan's derivation split by part when it was
/// derived on this thread (`whir_block::take_plan_split`): its frame, its
/// local lookups' plan, its prepared tables (their stacks committed here
/// unless their roots were given), its groups' costs, its local receivers'
/// check and its measuring probes, in seconds.
fn mark_plan_done(clock: Clock) {
    match crate::lfm::whir_block::take_plan_split() {
        Some([frame, local, prepared, costs, receivers, probes]) => clock.mark_with(
            "leaf-plan-done",
            format_args!(
                " frame={frame:.6} local={local:.6} prepared={prepared:.6} costs={costs:.6} receivers={receivers:.6} probes={probes:.6}"
            ),
        ),
        None => clock.mark("leaf-plan-done"),
    }
}

#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct Bind {
    leaf_statement: OwnedBlockStatement,
    plan: SealedPlan<E>,
    digest: PlanSeal,
    challenges: replica::Challenges<E>,
}

/// A sealed plan's identity ([`SealedPlan::digest`]): one node, 40 bytes
/// under `blake2b-320` and 32 (today's bytes) otherwise.
type PlanSeal = multilinear::whir_commit::Commitment;

#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct LeafArtifactsReply {
    plan: PlanSeal,
    artifacts: LeafArtifacts,
}

#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct LeafProofReply {
    plan: PlanSeal,
    proof: WlfmProof,
}

/// A piece of the join's leg arena over a worker's leaf ([`LEAF_PIECES`]):
/// its index (the front 0, group `g` at `g + 1`) and its words, each lane
/// canonical.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct LeafPieceReply {
    plan: PlanSeal,
    index: u32,
    words: Vec<[u64; 4]>,
}

impl LeafPieceReply {
    fn new(plan: PlanSeal, index: usize, words: &[crate::lfm::LfmWord]) -> Self {
        Self {
            plan,
            index: index as u32,
            words: words
                .iter()
                .map(|word| word.map(|lane| lane.canonical()))
                .collect(),
        }
    }

    /// The words, refused unless every lane is canonical.
    fn words(&self) -> WireResult<Vec<crate::lfm::LfmWord>> {
        self.words
            .iter()
            .map(|lanes| {
                let word = lanes.map(crate::tables::types::FE::from);
                if word
                    .iter()
                    .zip(lanes)
                    .all(|(lane, &raw)| lane.canonical() == raw)
                {
                    Ok(word)
                } else {
                    Err(wire::invalid("a leaf piece word is not canonical"))
                }
            })
            .collect()
    }
}

fn fail(error: impl std::fmt::Display) -> Error {
    Error::Prover(format!("cluster TCP: {error}"))
}

fn peer_io(error: io::Error) -> Error {
    use io::ErrorKind::{
        BrokenPipe, ConnectionAborted, ConnectionReset, NotConnected, UnexpectedEof,
    };
    let context = error
        .get_ref()
        .and_then(|inner| inner.downcast_ref::<IoContext>());
    let worker = context.and_then(|context| context.worker);
    let socket_error = context.map_or(&error, |context| &context.error);
    let refused = socket_error
        .get_ref()
        .is_some_and(|e| e.is::<wire::Refused>());
    if refused {
        return Error::ClusterRefused(format!("cluster TCP: {error}"));
    }
    let reported = socket_error
        .get_ref()
        .is_some_and(|e| e.is::<wire::Reported>());
    if reported {
        return Error::ClusterFailed(worker, format!("cluster TCP: {error}"));
    }
    if socket_error.raw_os_error() == Some(libc::ETIMEDOUT)
        || nobody_there(socket_error)
        || matches!(
            socket_error.kind(),
            BrokenPipe | ConnectionAborted | ConnectionReset | NotConnected | UnexpectedEof
        )
    {
        Error::ClusterTransport(format!("cluster TCP: {error}"))
    } else if passed_limit(socket_error) {
        Error::ClusterStalled(worker, format!("cluster TCP: {error}"))
    } else {
        fail(error)
    }
}

#[derive(Debug)]
struct IoContext {
    /// The worker the failed call was with.
    worker: Option<usize>,
    context: String,
    error: io::Error,
}

impl std::fmt::Display for IoContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.context, self.error)
    }
}

impl std::error::Error for IoContext {}

#[cfg(test)]
fn io_context(error: io::Error, context: impl std::fmt::Display) -> io::Error {
    with_context(error, None, context)
}

/// `error` of a call with worker `id` in phase `phase`.
fn worker_context(error: io::Error, id: usize, phase: &str) -> io::Error {
    with_context(error, Some(id), format_args!("worker {id} {phase}"))
}

fn with_context(
    error: io::Error,
    worker: Option<usize>,
    context: impl std::fmt::Display,
) -> io::Error {
    io::Error::new(
        error.kind(),
        IoContext {
            worker,
            context: context.to_string(),
            error,
        },
    )
}

/// Whether `error` is a limit of ours that passed: a phase's, or the socket's, which is set to
/// what is left of it. The kernel's own timeout is a lost connection.
fn passed_limit(error: &io::Error) -> bool {
    use io::ErrorKind::{TimedOut, WouldBlock};
    matches!(error.kind(), TimedOut | WouldBlock) && error.raw_os_error() != Some(libc::ETIMEDOUT)
}

/// [`peer_io`] of a call with worker `id`, which a passed limit or its own report then names.
fn peer_io_of(id: usize) -> impl Fn(io::Error) -> Error {
    move |error| match peer_io(error) {
        Error::ClusterStalled(_, message) => Error::ClusterStalled(Some(id), message),
        Error::ClusterFailed(_, message) => Error::ClusterFailed(Some(id), message),
        other => other,
    }
}

fn hash(bytes: &[u8]) -> Digest32 {
    Blake3Std::digest(bytes).into()
}

fn descriptor(plan: &Plan, index: usize) -> WireResult<Digest32> {
    let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&plan.groups[index])
        .map_err(|e| wire::invalid(e.to_string()))?;
    Ok(hash(&bytes))
}

struct CloseOnDrop<'a>(&'a [Connection]);

impl CloseOnDrop<'_> {
    fn scope<'env, T, E>(
        peers: &'env [Connection],
        run: impl for<'scope> FnOnce(&'scope std::thread::Scope<'scope, 'env>) -> Result<T, E>,
    ) -> Result<T, E> {
        std::thread::scope(|scope| {
            // Close sockets before the scope joins readers waiting on peers.
            let mut close = CloseOnDrop(peers);
            let result = run(scope);
            if result.is_ok() {
                close.0 = &[];
            }
            result
        })
    }
}

impl Drop for CloseOnDrop<'_> {
    fn drop(&mut self) {
        for peer in self.0 {
            peer.close();
        }
    }
}

/// Connects by `deadline`; a refused connection is tried again until `refused_until`.
fn connect(
    address: SocketAddr,
    deadline: Instant,
    refused_until: Instant,
) -> WireResult<TcpStream> {
    let mut left = wire::remaining(deadline)?;
    loop {
        match TcpStream::connect_timeout(&address, left) {
            Ok(stream) => return Ok(stream),
            Err(e) if e.kind() == io::ErrorKind::ConnectionRefused => {
                let Ok(wait) = wire::remaining(deadline.min(refused_until)) else {
                    return Err(e);
                };
                std::thread::sleep(wait.min(Duration::from_millis(20)));
                let Ok(remaining) = wire::remaining(deadline) else {
                    return Err(e);
                };
                left = remaining;
            }
            Err(e) => return Err(e),
        }
    }
}

/// Connects every worker, sends Start, and supplies any requested files.
#[allow(clippy::too_many_arguments)]
fn start_peers(
    topology: &Topology,
    attempt: Attempt,
    guest: ClusterGuest<'_>,
    input: &[u8],
    profile: Digest32,
    start: &Start,
    clock: Clock,
    on_checked: &mut dyn FnMut(Clock),
    send_inputs: bool,
) -> WireResult<Vec<Connection>> {
    let elf = guest.program().elf;
    let session = guest.session();
    if elf.is_empty() || elf.len() > ELF_LIMIT || input.len() > INPUT_LIMIT {
        return Err(wire::invalid("ELF or private input exceeds cluster limits"));
    }
    if topology
        .endpoints
        .iter()
        .any(|endpoint| endpoint.token.is_none())
    {
        return Err(wire::invalid(
            "coordinator topology needs every worker token",
        ));
    }
    build_id()?;
    let release = &ReleaseFiles::loaded_to_prove().map_err(wire::invalid)?;
    clock.mark("input-checked");
    on_checked(clock);
    let deadline = Instant::now() + topology.startup;
    let idle = session.map_or_else(Vec::new, |session| {
        std::mem::take(&mut *session.peers.lock().unwrap())
    });
    let idle = idle
        .into_iter()
        .map(Some)
        .chain(std::iter::repeat_with(|| None));
    let job = session.map(|_| JobStart {
        cuts: start.cuts.clone(),
        trace_seed: start.trace_seed,
        options: start.options.clone(),
        settings: start.settings.clone(),
        input_len: start.input_len,
        input_hash: start.input_hash,
        fixed: start.fixed,
    });
    let job = job.as_ref();
    std::thread::scope(|scope| {
        let workers: Vec<_> = topology
            .endpoints
            .iter()
            .enumerate()
            .zip(idle)
            .map(|((id, endpoint), idle)| {
                scope.spawn(move || {
                    let run = || {
                        let socket = match idle {
                            Some(socket) => socket,
                            None => {
                                clock.mark(format_args!("wait-worker-connect-W{id}"));
                                let context = match session {
                                    Some(session) => topology.session_context(
                                        id,
                                        &profile,
                                        &session.guest.digest,
                                    )?,
                                    None => topology.context(id, &profile)?,
                                };
                                // One that stalled on an earlier block costs this one little.
                                let brief = session.is_some_and(|s| s.stalled(id))
                                    && topology.local_fallback();
                                let by = if brief {
                                    deadline.min(Instant::now() + REFUSED_PATIENCE)
                                } else {
                                    deadline
                                };
                                let stream = match session {
                                    Some(session) => session.dial(
                                        id,
                                        endpoint.address,
                                        by,
                                        topology.local_fallback(),
                                    )?,
                                    None => connect(endpoint.address, by, by)?,
                                };
                                let shaken = wire::authenticate(
                                    stream,
                                    by,
                                    endpoint.token.as_ref().unwrap(),
                                    &context,
                                    release,
                                    true,
                                );
                                if let Some(session) = session {
                                    session.shook_hands(id, shaken.as_ref().err());
                                }
                                let socket = shaken?;
                                if session.is_some() {
                                    socket.session_keepalive()?;
                                }
                                clock.mark(format_args!("worker-connected-W{id}"));
                                socket
                            }
                        };
                        match job {
                            Some(job) => socket.send(deadline, attempt, Kind::Job, job)?,
                            None => socket.send(deadline, attempt, Kind::Start, start)?,
                        }
                        clock.mark(format_args!("start-sent-W{id}"));
                        if !send_inputs {
                            return Ok(socket);
                        }
                        let by = Instant::now() + topology.commit;
                        let request = send_requested_inputs(
                            &socket,
                            (by, by),
                            attempt,
                            session.is_none().then_some(elf),
                            input,
                        )?;
                        if request.elf || request.input {
                            clock.mark_with(
                                format_args!("input-sent-W{id}"),
                                format_args!(" elf={} input={}", request.elf, request.input),
                            );
                        }
                        Ok(socket)
                    };
                    run().map_err(|error| worker_context(error, id, "startup"))
                })
            })
            .collect();
        workers
            .into_iter()
            .map(|worker| worker.join().expect("startup thread"))
            .collect()
    })
}

pub(in crate::block_whir) struct Coordinator<'a> {
    topology: &'a Topology,
    attempt: Attempt,
    start: Start,
    peers: Vec<Connection>,
    commit_deadline: Instant,
    clock: Clock,
    compression: ProofCompression,
    finished: AtomicBool,
    resident: bool,
    /// By worker: whether it stalled on an earlier block ([`Away::Stalled`]).
    brief: Vec<bool>,
}

impl<'a> Coordinator<'a> {
    #[allow(clippy::too_many_arguments)]
    fn start(
        topology: &'a Topology,
        guest: ClusterGuest<'_>,
        input: &[u8],
        opts: &ProofOptions,
        format: &BlockFormat,
        options: &BlockOptions,
        compression: ProofCompression,
        on_checked: &mut dyn FnMut(Clock),
        defer_inputs: bool,
        fixed: u8,
    ) -> Result<Self, Error> {
        if fixed != FIXED_OFF && topology.workers() != 1 {
            return Err(fail(
                "route 2 pair: the fixed chain takes one worker and the coordinator",
            ));
        }
        let elf = guest.program().elf;
        let session = guest.session();
        let attempt = wire::random().map_err(fail)?;
        let clock = Clock::new(Instant::now(), attempt, None);
        clock.mark("attempt-start");
        let trace_seed = if math::env_word::switch_or("LAMBDA_VM_FIXED_TRACE_HASH", false) {
            [0; 16]
        } else {
            let mut seed = wire::random().map_err(fail)?;
            while seed == [0; 16] {
                seed = wire::random().map_err(fail)?;
            }
            seed
        };
        let mut settings = BUILD_SETTINGS
            .iter()
            .map(|name| std::env::var(name).ok())
            .collect::<Vec<_>>();
        let walkers = BUILD_SETTINGS
            .iter()
            .position(|&name| name == "LAMBDA_VM_BLOCK_WALKERS")
            .unwrap();
        settings[walkers] = Some(block_walkers()?.to_string());
        let cuts = topology.cuts.clone();
        range::validate_cuts(
            &cuts,
            validate_options(options).map_err(fail)?,
            options.max_rows.cpu,
        )?;
        let start = Start {
            cuts,
            trace_seed,
            options: options.clone(),
            settings,
            elf_len: elf.len(),
            input_len: input.len(),
            elf_hash: session.map_or_else(|| hash(elf), |session| session.guest.digest),
            input_hash: hash(input),
            fixed,
        };
        let brief = (0..topology.workers())
            .map(|id| topology.fallback && session.is_some_and(|s| s.stalled(id)))
            .collect();
        let peers = start_peers(
            topology,
            attempt,
            guest,
            input,
            profile(opts, format),
            &start,
            clock,
            on_checked,
            !defer_inputs,
        )
        .map_err(peer_io)?;
        // Deferred inputs: each range reader sends its worker's inputs and
        // BeginCommit while the coordinator's own range runs.
        let commit_deadline = if defer_inputs {
            Instant::now() + topology.commit
        } else {
            begin_commit(&peers, attempt, topology.commit).map_err(peer_io)?
        };
        Ok(Self {
            topology,
            attempt,
            start,
            peers,
            commit_deadline,
            clock,
            compression,
            finished: AtomicBool::new(false),
            resident: session.is_some(),
            brief,
        })
    }

    pub(in crate::block_whir) fn workers(&self) -> usize {
        self.peers.len()
    }

    pub(in crate::block_whir) fn trace_seed(&self) -> [u8; 16] {
        self.start.trace_seed
    }

    pub(in crate::block_whir) fn settings(&self) -> Arc<[Option<String>]> {
        self.start.settings.clone().into()
    }
}

fn begin_commit(peers: &[Connection], attempt: Attempt, budget: Duration) -> WireResult<Instant> {
    let deadline = Instant::now() + budget;
    for peer in peers {
        peer.write_frame(deadline, Kind::BeginCommit, attempt, &[])
            .inspect_err(|_| drop(CloseOnDrop(peers)))?;
    }
    Ok(deadline)
}

struct Phase<'a> {
    name: &'static str,
    reply: Kind,
    end: Kind,
    duration: Duration,
    peers: &'a [Connection],
    attempt: Attempt,
}

impl Phase<'_> {
    /// A rendezvous queue leaves at most one validated-length frame with each
    /// reader and one with the consumer. A slow peer cannot hide a disconnect
    /// on a different connection or reset the phase's absolute deadline.
    fn run(
        &self,
        request: impl Fn(usize, &Connection, Instant) -> WireResult<()> + Sync,
        mut admit: impl FnMut(usize, Kind, &AlignedVec) -> WireResult<()>,
    ) -> WireResult<()> {
        self.run_until(
            Instant::now() + self.duration,
            Clock::default(),
            request,
            |id, _, kind, bytes| admit(id, kind, bytes),
        )
    }

    fn run_until(
        &self,
        deadline: Instant,
        clock: Clock,
        request: impl Fn(usize, &Connection, Instant) -> WireResult<()> + Sync,
        mut admit: impl FnMut(usize, usize, Kind, &AlignedVec) -> WireResult<()>,
    ) -> WireResult<()> {
        enum Event {
            Frame(usize, Kind, AlignedVec),
            Done,
            Failed(io::Error),
        }
        std::thread::scope(|scope| {
            let (tx, rx) = mpsc::sync_channel(0);
            let mut close = CloseOnDrop(self.peers);
            let request = &request;
            for (id, peer) in self.peers.iter().enumerate() {
                let tx = tx.clone();
                scope.spawn(move || {
                    let run = || {
                        request(id, peer, deadline)?;
                        let mut read = peer.reader();
                        let mut frame = 0;
                        loop {
                            let kinds = [self.reply, self.end];
                            let kinds: &[_] = match self.reply {
                                Kind::Committed => &[self.reply, self.end],
                                Kind::Leaf => {
                                    &[self.reply, self.end, Kind::LeafArtifacts, Kind::LeafPiece]
                                }
                                _ => &kinds,
                            };
                            let (_, kind, bytes) = if self.reply == Kind::Leaf {
                                let mut socket = Duration::ZERO;
                                let start = Instant::now();
                                let received = read.receive_with_timing(
                                    deadline, Some(self.attempt), kinds, Some(&mut socket),
                                )?;
                                let frame_check = start.elapsed().saturating_sub(socket);
                                let bytes = received.2.len();
                                let wire_bytes = bytes + wire::FRAME_OVERHEAD;
                                clock.mark_with(
                                    format_args!("leaf-frame-read-W{id}-{frame}"),
                                    format_args!(
                                        " kind={:?} bytes={bytes} wire_bytes={wire_bytes} read_s={:.6} frame_check_s={:.6}",
                                        received.1, socket.as_secs_f64(), frame_check.as_secs_f64()
                                    ),
                                );
                                received
                            } else {
                                read.receive(deadline, Some(self.attempt), kinds)?
                            };
                            if kind == self.end {
                                return Ok(());
                            }
                            if tx.send((id, Event::Frame(frame, kind, bytes))).is_err() {
                                return Ok(());
                            }
                            frame += 1;
                        }
                    };
                    let event = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)) {
                        Ok(Ok(())) => Event::Done,
                        Ok(Err(error)) => Event::Failed(error),
                        Err(_) => Event::Failed(wire::invalid("peer I/O thread panicked")),
                    };
                    let _ = tx.send((id, event));
                });
            }
            drop(tx);
            let result = (|| {
                let mut open: BTreeSet<usize> = (0..self.peers.len()).collect();
                while let Some(&waited) = open.first() {
                    let limit = deadline.saturating_duration_since(Instant::now());
                    let (id, event) = rx.recv_timeout(limit).map_err(|e| {
                        let kind = match e {
                            mpsc::RecvTimeoutError::Timeout => io::ErrorKind::TimedOut,
                            mpsc::RecvTimeoutError::Disconnected => io::ErrorKind::InvalidData,
                        };
                        let what = format!("{} deadline or disconnected readers: {e}", self.name);
                        worker_context(io::Error::new(kind, what), waited, self.name)
                    })?;
                    match event {
                        Event::Frame(frame, kind, bytes) => admit(id, frame, kind, &bytes)
                            .map_err(|e| {
                                wire::invalid(format!("worker {id} {}: {e}", self.name))
                            })?,
                        Event::Done => {
                            open.remove(&id);
                        }
                        Event::Failed(e) => {
                            return Err(worker_context(e, id, self.name));
                        }
                    }
                }
                Ok(())
            })();
            if result.is_ok() {
                close.0 = &[];
            }
            drop(rx);
            result
        })
    }
}

enum Slot {
    Assigned,
    Committed(Receipt),
}

/// The statement, its leaf map, the join's (or one leaf's) proof and each
/// leaf's points (none for one leaf), with a retained join level when opted in.
type RangeLevels = (
    OwnedBlockStatement,
    Option<LeafMap>,
    WlfmProof,
    cluster_levels::JoinPoints,
    Option<cluster_levels::JoinLevel>,
    Option<Box<crate::lfm::whir_block::WhirBlockPlan>>,
);

/// What a range attempt proved: today's range levels, or (route 2 pair, piece 5) the
/// coordinator's fixed file (outer version 8).
pub(crate) enum RangeOutcome {
    Levels(Box<RangeLevels>),
    Fixed(Vec<u8>),
}

type OpenedLevels = (
    WlfmProof,
    cluster_levels::JoinPoints,
    Option<Box<crate::lfm::whir_block::WhirBlockPlan>>,
);

/// The block's frame and its prepared groups' stacks (the ELF's DECODE
/// columns and dense data pages, grouped as the plan groups them).
fn prepared_stacks(
    laid: &Laid,
    statement: BlockStatement<'_>,
    program: BlockProgram<'_>,
    opts: &ProofOptions,
    format: &BlockFormat,
    clock: Clock,
) -> Result<(BlockFrame, Vec<GroupStack>), Error> {
    let mut laps = Vec::new();
    let frame = block_frame_laps(statement, program, opts, format, Some(&mut laps))?;
    clock.mark_with(
        "prepared-frame-done",
        laps.iter()
            .map(|(name, secs)| format!(" {name}={secs:.4}"))
            .collect::<String>(),
    );
    let stacks = group_stacks(
        prepared_tables(&frame.airs, &frame.page_configs, format)?,
        &laid.groups,
    )?;
    clock.mark("prepared-stacks-done");
    Ok((frame, stacks))
}

/// Commit the prepared groups on the coordinator's card.
fn commit_prepared(
    stacks: Vec<GroupStack>,
    config: &ChainConfig,
    clock: Clock,
) -> Result<(Vec<GroupPrepared>, Vec<PreparedRoots>), Error> {
    let groups = commit_groups(stacks, config)?;
    let roots = prepared_roots(&groups);
    clock.mark("prepared-roots-done");
    Ok((groups, roots))
}

type OpenedGroup<'a> = dyn Fn(usize, Parts) + Sync + 'a;

#[allow(clippy::too_many_arguments)]
fn open_owner(
    owned: Owned<'_>,
    config: &ChainConfig,
    post: &multilinear::whir_hash::WhirSponge,
    challenges: multilinear_block::replica::Challenges<E>,
    prepared: &[multilinear_block::BlockPrepared<'_, F>],
    clock: Clock,
    card: Option<usize>,
    deliver: Option<&OpenedGroup<'_>>,
    overlap: multilinear_block::PhaseBOverlap,
) -> Result<Vec<(usize, Parts)>, Error> {
    let refusals_before = multilinear::gpu::room_turn_refusals();
    let opened = Mutex::new(std::collections::BTreeMap::new());
    let mut tail = multilinear_block::OpeningTail::default();
    let groups = BlockCommitted::open_replica_groups(
        owned,
        config,
        post,
        challenges,
        prepared,
        card,
        &|group| {
            if let Some(stamp) = clock.sample() {
                opened.lock().unwrap().insert(group.group, stamp);
            }
            if let Some(deliver) = deliver {
                deliver(
                    group.group,
                    Parts {
                        tables: group.tables.to_vec(),
                        argue: group.argue.cloned(),
                        local: group.local.filter(|argue| !argue.is_empty()).cloned(),
                        opening: group.opening.clone(),
                        prepared: group.prepared.cloned(),
                    },
                );
            }
        },
        clock.sample().is_some().then_some(&mut tail),
        overlap,
    )
    .map_err(|e| fail(format_args!("owner openings: {e:?}")))?;
    let returned = tail.since(None);
    let opened = opened.into_inner().unwrap();
    for (group, _, stamps) in &groups {
        if let Some(&end) = opened.get(group) {
            clock.opened_at(*group, end, stamps.end_b - stamps.start_b);
        }
    }
    let lane_done = groups
        .iter()
        .filter(|(_, _, s)| s.zc_lane.state == multilinear_block::LaneState::Ran)
        .count();
    // The local bins left to phase B, run at each group's turn: their count
    // and seconds (the readout of the bins Bind's wait did not take).
    let (local_b_bins, local_b_secs) = groups.iter().fold((0usize, 0.0f64), |(n, t), (_, _, s)| {
        (n + s.local_b.len(), t + s.local_b.iter().sum::<f64>())
    });
    clock.mark_with(
        "owner-local-b",
        format_args!(" bins={local_b_bins} seconds={local_b_secs:.6}"),
    );
    let overlaps = groups.iter().filter(|(_, _, s)| s.overlapped).count();
    let peak = groups
        .iter()
        .map(|(_, _, s)| s.commit_reserved.max(s.open_reserved).max(s.argue_reserved))
        .max()
        .unwrap_or(0);
    let budget = multilinear::gpu::reserve_budget();
    let refusals = multilinear::gpu::room_turn_refusals().saturating_sub(refusals_before);
    let joins = tail
        .driver_joins
        .iter()
        .map(|seconds| format!("{seconds:.6}"))
        .collect::<Vec<_>>()
        .join(",");
    let joins = if joins.is_empty() { "none" } else { &joins };
    let (callback, prepared_drop, group_release) = tail.last_group_times();
    // Each admission test: the group, the need and the ledger's free (MiB),
    // its terms (the pending group's openings / the next group's trees / the
    // following upload / the next group's columns, MiB),
    // and when its openings ran alone why: `s` short of room, `h` a held
    // prepared stack, `l` a layout the price does not describe, `e` a refusal
    // since phase B began.
    let admits = groups
        .iter()
        .filter(|(_, _, s)| s.overlap_plan_need > 0)
        .map(|(g, _, s)| {
            let [columns, opening, bins, upload] = s.owner_terms.map(|t| t >> 20);
            format!(
                "{g}:{}/{}({opening}/{bins}/{upload}/{columns}){}",
                s.overlap_plan_need >> 20,
                s.overlap_plan_free >> 20,
                match s.owner_why {
                    0 => String::new(),
                    why => char::from(why).to_string(),
                }
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    let short = groups.iter().filter(|(_, _, s)| s.owner_room_short).count();
    // Of those, alone for a held prepared stack; and the groups that went
    // serial after a counted refusal latched the rest of phase B (they skip
    // the admission, so they are in neither count above).
    let held = groups.iter().filter(|(_, _, s)| s.owner_held_alone).count();
    let serial = groups
        .iter()
        .filter(|(_, _, s)| s.serial_after_refusal)
        .count();
    clock.mark_with("owner-groups", format_args!(
        " groups={} lane-done={lane_done} overlaps={overlaps} short={short} held={held} serial={serial} admit-mib=[{admits}] refusals={refusals} ledger-peak={peak} budget={budget} tail={returned:.6} callback={callback:.6} tail-prepared-drop={prepared_drop:.6} tail-group-release={group_release:.6} tail-driver={:.6} tail-driver-joins={joins} tail-worker-join={:.6} tail-collector-join={:.6} tail-scope={:.6} tail-return={:.6} tail-memory-log={:.6} tail-assemble={:.6} tail-spill-drop={:.6} tail-table-drop={:.6}",
        groups.len(),
        tail.driver, tail.worker_join, tail.collector_join,
        tail.scope, tail.records, tail.memory_log, tail.assemble, tail.spill_drop, tail.table_drop,

    ));
    Ok(groups
        .into_iter()
        .map(|(group, parts, _)| (group, parts))
        .collect())
}

fn worker_group_parts(#[cfg_attr(not(test), allow(unused_mut))] mut parts: Parts) -> Parts {
    #[cfg(test)]
    if fault_is("group-verification") {
        parts.opening.polys[0].rounds.clear();
    }
    parts
}

#[allow(clippy::too_many_arguments)]
/// Route 2 pair, piece 5: what [`prove_as`] needs for a pair's fixed chain: the levels driver's
/// hooks ([`crate::lfm::levels::BaseHooks`]) and each range's groups' places in the plan
/// ([`range::pair_places`]).
struct PairOpen<'p, 'h> {
    hooks: &'p crate::lfm::levels::BaseHooks<'h>,
    places: Vec<Vec<usize>>,
    /// Route 2 pair, stage 2: level 1 is split with the worker; Bind's digest is published here
    /// and the worker's Finish waits for level 1.
    split: Option<&'p OnceLock<multilinear::whir_commit::Commitment>>,
}

/// The seal and the openings. Under a pair's fixed chain (`pair`) the merged statement is stated
/// to the levels driver as soon as its prepared roots exist, the coordinator's openings and the
/// worker's words land in level 1 ([`open_pair_fixed`]), and nothing is returned: the driver
/// proves the levels.
#[allow(clippy::too_many_arguments)]
fn prove_as<'a>(
    coordinator: &Coordinator<'_>,
    plan: Plan,
    laid: Laid,
    program: BlockProgram<'_>,
    opts: &ProofOptions,
    format: &BlockFormat,
    stamps: &mut BlockStamps,
    own_commits: impl FnOnce() -> Result<Owned<'a>, Error>,
    pair: Option<PairOpen<'_, '_>>,
) -> Result<Option<RangeLevels>, Error> {
    let begin = Instant::now();
    let clock = coordinator.clock;
    let Coordinator {
        topology,
        attempt,
        peers,
        commit_deadline,
        ..
    } = coordinator;
    let attempt = *attempt;
    let table_num_vars: Vec<_> = laid.shapes.iter().map(|&(_, n)| n as u8).collect();
    let statement = laid.statement(&table_num_vars);
    let (frame, stacks) = prepared_stacks(&laid, statement, program, opts, format, clock)?;
    let airs = frame.airs.air_refs();
    // Each table's layout and fixed columns, one table a task, the local
    // digests and each group's descriptor: from the frame and the plan.
    let prelude = || {
        use rayon::prelude::*;
        let layouts = frame
            .order
            .par_iter()
            .map(|&i| {
                let (width, vars) = frame.shapes[i];
                layout_of(airs[i], width, vars).map_err(|e| fail(format_args!("{e:?}")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let fixed = frame
            .order
            .par_iter()
            .map(|&i| preprocessed_mles(airs[i]))
            .collect::<Result<Vec<_>, _>>()?;
        clock.mark("receipt-layouts-done");
        let digests = if format.local_lookups() {
            local_digests::<multilinear::whir_hash::WhirSponge>(&laid.groups, &frame.shapes, |i| {
                airs.get(i).copied()
            })?
        } else {
            Vec::new()
        };
        clock.mark("local-digests-done");
        let descriptors = (0..plan.owners.len())
            .map(|g| descriptor(&plan, g))
            .collect::<WireResult<Vec<_>>>()
            .map_err(fail)?;
        clock.mark("descriptors-done");
        Ok::<_, Error>((layouts, fixed, digests, descriptors))
    };
    let ((prepared, prepared_roots), (layouts, fixed, digests, descriptors)) =
        std::thread::scope(|scope| {
            let config = &frame.config;
            let committed = scope.spawn(multilinear::gpu::inherit_card(move || {
                commit_prepared(stacks, config, clock)
            }));
            let prelude = prelude();
            let committed = committed
                .join()
                .map_err(|_| fail("prepared commit thread panicked"))?;
            Ok::<_, Error>((committed?, prelude?))
        })?;
    // Route 2 pair: the merged statement and its prepared roots, final here: the driver derives
    // level 1's fixed plan and emits its program beside the receipts, the seal and the openings.
    if let Some(pair) = &pair {
        (pair.hooks.observe)(statement, &prepared_roots);
        clock.mark("pair-statement-stated");
    }
    let mut settled = Vec::with_capacity(prepared.len());
    for p in &prepared {
        settled.push(multilinear_block::BlockPreparedCheck {
            joint_prefix: false,
            group: p.group,
            tables: p.tables.clone(),
            roots: &p.roots,
            layout: p.commitment.layout(),
            domain: p.commitment.domain(),
        });
    }
    let mut statements: Vec<_> = layouts
        .iter()
        .zip(&fixed)
        .map(|(layout, cols)| layout.statement_with_preprocessed(cols))
        .collect();
    for p in &settled {
        for &(table, count) in &p.tables {
            if statements[table].preprocessed.is_empty() {
                statements[table].num_preprocessed = count;
            }
        }
    }
    let buses = format
        .local_lookups()
        .then_some(&local_bytes::LOCAL_BUSES[..]);
    let mut at = 0;
    let mut shapes = Vec::with_capacity(plan.owners.len());
    for (group, &size) in frame.sizes.iter().enumerate() {
        let tables = at..at + size;
        let poly = frame.stack_layouts[group].num_polys();
        let pre = settled.iter().find(|p| p.group == group);
        let chains =
            |poly| multilinear::stacked_eval::index_chains(poly, frame.config.format.group).len();
        shapes.push((
            tables.clone(),
            multilinear::stacked_eval::round0_trees(poly, &frame.config).len(),
            poly,
            pre,
            GroupShape {
                tables: size,
                chains: chains(poly),
                prepared_chains: pre.map_or(0, |p| chains(p.layout.num_polys())),
                local: buses.is_some_and(|buses| {
                    multilinear_block::group_is_local(&statements[tables], buses)
                }),
                argue: frame.config.format.argue,
            },
        ));
        at += size;
    }
    let mut slots: Vec<_> = plan.owners.iter().map(|_| Slot::Assigned).collect();
    let mut receipts_from = vec![false; peers.len()];
    let check_owner = |id, group, digest| {
        if plan.owners.get(group) != Some(&id) || descriptors.get(group) != Some(&digest) {
            return Err(wire::invalid(
                "group disagrees with authenticated assignment",
            ));
        }
        Ok(())
    };
    // A worker sends each receipt before Assign, under its group's index in
    // its range: the plan places it. The seal reads the slots in the plan's
    // order, whatever order the receipts arrive in.
    let mut places: Vec<Vec<usize>> = vec![Vec::new(); peers.len()];
    for (group, &owner) in plan.owners.iter().enumerate() {
        if let Some(owned) = places.get_mut(owner) {
            owned.push(group);
        }
    }
    // Route 2 pair: the plan is in label order; each range's groups placed by label.
    let places = match &pair {
        Some(pair) => pair.places.clone(),
        None => places,
    };
    let place = |id: usize, group: usize| -> WireResult<usize> {
        places
            .get(id)
            .and_then(|owned| owned.get(group))
            .copied()
            .ok_or_else(|| wire::invalid("group disagrees with authenticated assignment"))
    };
    let local_owned = own_commits()?;
    clock.mark("own-commits-joined");
    for (group, committed) in &local_owned {
        let (_, roots, answers, prepared, _) = &shapes[*group];
        let receipt =
            committed.replica_receipt(prepared.map_or_else(Vec::new, |p| p.roots.to_vec()));
        if receipt.roots.len() != *roots || receipt.answers.len() != *answers {
            return Err(fail("coordinator range commitment has the wrong shape"));
        }
        slots[*group] = Slot::Committed(receipt);
    }
    let commit = Phase {
        name: "commit",
        reply: Kind::Committed,
        end: Kind::CommittedAll,
        duration: wire::remaining(*commit_deadline).map_err(fail)?,
        peers,
        attempt,
    };
    clock.mark("wait-receipts");
    // A test's admission order: every frame held until the phase ends, then
    // admitted by peer, forward or reversed.
    #[cfg(test)]
    let held_order = ADMIT_ORDER.with(std::cell::Cell::get);
    #[cfg(test)]
    let mut held: Vec<(usize, Kind, AlignedVec)> = Vec::new();
    let mut admit = |id: usize, _: Kind, bytes: &AlignedVec| -> WireResult<()> {
        let CommitReply {
            group,
            descriptor,
            receipt,
        } = wire::decode(bytes)?;
        let group = place(id, group)?;
        check_owner(id, group, descriptor)?;
        if !std::mem::replace(&mut receipts_from[id], true) {
            clock.mark(format_args!("first-receipt-W{id}"));
            #[cfg(test)]
            RECEIPT_ORDER.with(|order| order.borrow_mut().push(id));
        }
        if !matches!(slots[group], Slot::Assigned) {
            return Err(wire::invalid("duplicate commit reply"));
        }
        let (range, roots, answers, prepared, _) = &shapes[group];
        if receipt.roots.len() != *roots
            || receipt.answers.len() != *answers
            || receipt.prepared_roots != prepared.map_or(&[][..], |p| p.roots)
            || receipt.local_digests != buses.map_or(&[][..], |_| &digests[range.clone()])
        {
            return Err(wire::invalid(
                "commit receipt disagrees with derived roots, digests or counts",
            ));
        }
        slots[group] = Slot::Committed(receipt);
        Ok(())
    };
    commit
        .run(
            |_, _, _| Ok(()),
            |id, kind, bytes| {
                #[cfg(test)]
                if held_order.is_some() {
                    held.push((id, kind, bytes.clone()));
                    return Ok(());
                }
                admit(id, kind, bytes)
            },
        )
        .map_err(peer_io)?;
    #[cfg(test)]
    if let Some(bytes) = HELD_ASSIGN.with(|held| held.borrow_mut().take()) {
        for (id, peer) in peers.iter().enumerate() {
            peer.write_frame(*commit_deadline, Kind::Assign, attempt, &bytes)
                .map_err(fail)?;
            clock.mark(format_args!("assign-sent-W{id}"));
        }
        HELD_ASSIGN_SENT.with(|sent| sent.set(peers.len()));
    }
    #[cfg(test)]
    if let Some(reversed) = held_order {
        held.sort_by_key(|&(id, _, _)| if reversed { usize::MAX - id } else { id });
        for (id, kind, bytes) in &held {
            admit(*id, *kind, bytes).map_err(fail)?;
        }
    }
    clock.mark("receipts-received");
    clock.mark("seal-start");
    let mut receipts = Vec::with_capacity(slots.len());
    for slot in &slots {
        match slot {
            Slot::Committed(receipt) => receipts.push(receipt.clone()),
            _ => return Err(fail("missing commitment")),
        }
    }
    clock.mark("receipts-gathered");
    let (bind, post) = {
        let sealed = SealedPlan {
            statement: plan.statement,
            groups: receipts,
            derived: prepared_roots
                .iter()
                .flat_map(|(_, roots)| roots.iter().copied())
                .collect(),
        };
        #[cfg(test)]
        let sealed = {
            let mut sealed = sealed;
            if WRONG_DERIVED_ROOT.load(Ordering::Relaxed)
                && let Some(root) = sealed.derived.first_mut()
            {
                root[0] ^= 1;
            }
            sealed
        };
        let mut post = multilinear::whir_hash::whir_sponge();
        let challenges = sealed.replay(&mut post);
        let digest = sealed.digest();
        #[cfg(test)]
        SEAL_DIGEST.with(|sealed| sealed.set(Some(digest)));
        (
            Bind {
                leaf_statement: statement.to_owned(),
                plan: sealed,
                digest,
                challenges,
            },
            post,
        )
    };
    clock.mark("seal-done");
    stamps.phase_a += begin.elapsed().as_secs_f64();
    stamps.prepared = (settled.len(), 0.0);
    let sealed = rkyv::to_bytes::<rkyv::rancor::Error>(&bind).map_err(fail)?;
    clock.mark("bind-encode-done");
    let open_local = |tx: LeafGroups| {
        clock.mark("base-openings-start");
        let owned = local_owned;
        let borrowed: Vec<_> = prepared
            .iter()
            .map(|p| multilinear::stacking::borrow(&p.columns))
            .collect();
        let mut at = 0;
        let mut openings = Vec::new();
        for (slot, (group, _)) in owned.iter().enumerate() {
            if let Some((p, columns)) = prepared
                .iter()
                .zip(&borrowed)
                .find(|(p, _)| p.group == *group)
            {
                let start = shapes[*group].0.start;
                openings.push(multilinear_block::BlockPrepared {
                    joint_prefix: false,
                    card: 0,
                    group: slot,
                    tables: p
                        .tables
                        .iter()
                        .map(|&(index, len)| (at + index - start, len))
                        .collect(),
                    commitment: (&p.commitment).into(),
                    columns,
                    packed: None,
                });
            }
            at += frame.sizes[*group];
        }
        let deliver = |group, parts| tx.send((group, parts));
        // The owner's phase B under the one-card base's overlap: it retires
        // no prepared stack, the case the planned overlap is for.
        let groups = open_owner(
            owned,
            &frame.config,
            &post,
            bind.challenges,
            &openings,
            clock,
            None,
            Some(&deliver),
            coordinator.start.options.phase_b_overlap,
        )?;
        clock.mark("base-openings-end");
        let start = Instant::now();
        drop(groups);
        clock.mark_with(
            "opened-parts-dropped",
            format_args!(" seconds={:.6}", start.elapsed().as_secs_f64()),
        );
        Ok(())
    };
    let deadline = Instant::now() + topology.open;
    std::thread::scope(|scope| {
        let sealed = &sealed;
        let writers: Vec<_> = peers
            .iter()
            .enumerate()
            .map(|(id, peer)| {
                scope.spawn(move || {
                    peer.write_frame(deadline, Kind::Bind, attempt, sealed)
                        .map_err(peer_io)?;
                    clock.mark(format_args!("bind-sent-W{id}"));
                    Ok::<_, Error>(())
                })
            })
            .collect();
        for writer in writers {
            writer.join().map_err(|_| fail("Bind writer panicked"))??;
        }
        Ok::<_, Error>(())
    })?;
    if let Some(pair) = &pair {
        open_pair_fixed(
            coordinator,
            &plan.owners,
            &bind,
            deadline,
            open_local,
            pair.hooks,
            pair.split,
        )?;
        return Ok(None);
    }
    let (map, owners) = LeafMap::from_owners(&plan.owners, peers.len() + 1).map_err(fail)?;
    let derive_plan = || {
        let plan = cluster_levels::cluster_plan_from(
            program,
            opts,
            format,
            statement,
            Some(prepared_roots.as_slice()).into(),
            map.as_ref(),
        )
        .map_err(fail)?;
        mark_plan_done(clock);
        Ok(plan)
    };
    let mut join_level = None;
    let (proof, points, wrap_plan) = open_levels(
        coordinator,
        derive_plan,
        &owners,
        &bind,
        deadline,
        open_local,
        &mut join_level,
    )?;
    Ok(Some((
        statement.to_owned(),
        map,
        proof,
        points,
        join_level,
        wrap_plan,
    )))
}

/// Route 2 pair, piece 5: the coordinator's openings and the worker's words, into the levels
/// driver's level 1 ([`crate::lfm::levels::BaseHooks`]): each own group as it opens
/// (`on_group`, its parts viewed with every group's roots and answers from the seal), each worker
/// group's words as its LeafPiece lands (`land_words`; one frame a group of that worker, index
/// the group + 1, under this Bind), until every worker's OpenedAll; then every group must be in.
fn open_pair_fixed(
    coordinator: &Coordinator<'_>,
    owners: &[usize],
    bind: &Bind,
    deadline: Instant,
    open_local: impl FnOnce(LeafGroups) -> Result<(), Error> + Send,
    hooks: &crate::lfm::levels::BaseHooks<'_>,
    split: Option<&OnceLock<multilinear::whir_commit::Commitment>>,
) -> Result<(), Error> {
    let clock = coordinator.clock;
    if let Some(named) = split {
        let _ = named.set(bind.digest);
    }
    let (roots, answers) = bind.plan.front();
    let mut seen = vec![false; owners.len()];
    let local_id = coordinator.peers.len();
    let phase = Phase {
        name: "pair pieces",
        reply: Kind::LeafPiece,
        end: Kind::OpenedAll,
        duration: coordinator.topology.open,
        peers: &coordinator.peers,
        attempt: coordinator.attempt,
    };
    // Level 1's front at once: the worker's words land as they come.
    hooks.feed.front(roots.clone(), answers.clone());
    let (roots, answers) = (&roots, &answers);
    std::thread::scope(|scope| {
        let (tx, rx) = mpsc::channel::<(usize, Parts)>();
        let forward = scope.spawn(move || {
            for (group, parts) in rx {
                (hooks.on_group)(parts.view(group, roots, answers));
            }
        });
        let local = scope.spawn(move || open_local(LeafGroups { tx, clock }));
        let relayed = phase
            .run_until(
                deadline,
                clock,
                |_, _, _| Ok(()),
                |id, _, _, bytes| {
                    // The words' plan id is checked by level 1's feed (its own plan's id).
                    let reply: LeafPieceReply = wire::decode(bytes)?;
                    let group = (reply.index as usize)
                        .checked_sub(1)
                        .filter(|&g| owners.get(g) == Some(&id))
                        .ok_or_else(|| {
                            wire::invalid("a pair piece of a group not this worker's")
                        })?;
                    if std::mem::replace(&mut seen[group], true) {
                        return Err(wire::invalid("a pair piece landed twice"));
                    }
                    clock.mark(format_args!("pair-piece-received-W{id}-{group}"));
                    hooks.feed.words(reply.plan, group, reply.words()?);
                    Ok(())
                },
            )
            .map_err(peer_io);
        let local = local
            .join()
            .map_err(|_| fail("coordinator openings panicked"))
            .and_then(|local| local);
        let forwarded = forward
            .join()
            .map_err(|_| fail("coordinator group forwarder panicked"));
        relayed.and(local).and(forwarded)
    })?;
    if owners
        .iter()
        .zip(&seen)
        .any(|(&owner, &seen)| owner != local_id && !seen)
    {
        return Err(fail("route 2 pair: a worker group's words never landed"));
    }
    clock.mark("pair-pieces-done");
    // Stage 2: the worker proves its level-1 groups before its Finish.
    if split.is_none() {
        finish_peers(coordinator);
    }
    Ok(())
}

fn finish_peers(coordinator: &Coordinator<'_>) {
    let limit = if coordinator.resident {
        SESSION_CONTROL_TIMEOUT
    } else {
        FINISH_TIMEOUT
    };
    let finish_deadline = Instant::now() + coordinator.topology.startup.min(limit);
    let attempt = coordinator.attempt;
    let clock = coordinator.clock;
    coordinator.finished.store(true, Ordering::Relaxed);
    std::thread::scope(|scope| {
        for (id, peer) in coordinator.peers.iter().enumerate() {
            scope.spawn(move || {
                let result = peer.write_frame(finish_deadline, Kind::Finish, attempt, &[])
                    .and_then(|()| {
                        clock.mark(format_args!("finish-sent-W{id}"));
                        clock.mark(format_args!("wait-finish-W{id}"));
                        peer.reader().receive(finish_deadline, Some(attempt), &[Kind::Finish])
                    });
                match result {
                    Ok(_) => clock.mark(format_args!("finish-received-W{id}")),
                    Err(error) => {
                        coordinator.finished.store(false, Ordering::Relaxed);
                        clock.mark(format_args!("finish-failed-W{id}"));
                        eprintln!("CLUSTER TCP: worker {id} missing Finish acknowledgement, continuing to proof verification: {error}");
                    }
                }
            });
        }
    });
    clock.mark("finish-done");
}

struct LeafGroups {
    tx: mpsc::Sender<(usize, Parts)>,
    clock: Clock,
}

impl LeafGroups {
    fn send(&self, group: (usize, Parts)) {
        let _ = self.tx.send(group);
    }
}

impl Drop for LeafGroups {
    fn drop(&mut self) {
        self.clock.mark("leaf-group-sender-closing");
    }
}

/// A range's leaf (the coordinator's own or a worker's), from Bind: its plan
/// derived with the sealed plan's prepared roots (`derive`), then its program,
/// prebuild and fill on the host lane, beside the base openings (`open`),
/// whose pieces the fill takes as they land.
fn range_leaf_inputs(
    derive: impl FnOnce() -> Result<(WhirBlockPlan, usize), Error> + Send,
    open: impl FnOnce(LeafGroups) -> Result<(), Error>,
    bind: &Bind,
    clock: Clock,
) -> Result<(WhirBlockPlan, usize, LeafPrebuild, LeafArena), Error> {
    let (tx, rx) = mpsc::channel();
    let tx = LeafGroups { tx, clock };
    let build = move || {
        let (plan, leaf) = derive()?;
        // Route 2's front at data shape lays the answers out at each class's t_cap slots; the
        // cluster path is not converted (its fixtures, D10's range term and the commit label from
        // the range map are open): a named refusal, never a silent mislayout.
        if plan.r2_front() {
            return Err(Error::Prover(
                "route 2: the -chain leaf (front at data shape) is not supported on the cluster \
                 path yet"
                    .to_string(),
            ));
        }
        let (roots, answers) = bind.plan.front();
        let front = leaf_arena_under(
            &roots,
            &answers,
            plan.r2_descriptor_words(),
            Vec::new(),
            plan.wrap_hash(),
        )
        .pop()
        .expect("one leaf arena");
        let expected = plan.partition().leaf(leaf);
        let mut groups = rx.into_iter();
        let mut index = 0;
        let ordered = std::iter::from_fn(|| {
            let Some((group, parts)) = groups.next() else {
                clock.mark("leaf-group-channel-closed");
                return (index < expected.len()).then(|| {
                    index = expected.len();
                    Err("missing base group opening".into())
                });
            };
            let at = index;
            index += 1;
            clock.mark_with(
                format_args!("leaf-piece-taken-{index}"),
                format_args!(" group={group}"),
            );
            if expected.get(at) != Some(&group) {
                return Some(Err(
                    "base group openings disagree with the leaf assignment".into()
                ));
            }
            if index == expected.len() {
                clock.mark("leaf-last-group");
            }
            Some(
                group_arena_words(
                    &plan,
                    group,
                    parts.argue.as_ref(),
                    parts.local.as_ref(),
                    &parts.opening,
                    parts.prepared.as_ref(),
                )
                .map(|words| {
                    clock.mark(format_args!("leaf-piece-made-{index}"));
                    (index, words)
                }),
            )
        });
        let pieces = std::iter::once(Ok((0, front))).chain(ordered);
        #[cfg(test)]
        if fault_is("weakened-leaf") {
            let pre = cluster_levels::prebuild_weakened_leaf(&plan, leaf, clock).map_err(fail)?;
            let mut arena = Vec::new();
            for piece in pieces {
                arena.extend(piece.map_err(fail)?.1);
            }
            return Ok((plan, leaf, pre, LeafArena::Whole(vec![arena])));
        }
        let (pre, arena) =
            cluster_levels::prepare_range_leaf(&plan, leaf, clock, LeafInput::Pieces(pieces))
                .map_err(fail)?;
        clock.mark("leaf-arena-done");
        Ok((plan, leaf, pre, arena))
    };
    let settings = witness_settings();
    std::thread::scope(|scope| {
        let host = scope.spawn(|| build_beside_openings(settings, build));
        let opened = open(tx);
        let result = host.join().map_err(|_| fail("leaf preparation panicked"));
        opened?;
        result?
    })
}

/// A range leaf's build on the host lane, beside the base openings: its
/// plan, emit, compile, prebuild, validation and streamed fill.
fn build_beside_openings<T: Send>(
    settings: Option<Arc<[Option<String>]>>,
    build: impl FnOnce() -> Result<T, Error> + Send,
) -> Result<T, Error> {
    let build = || with_settings(settings, build);
    // The leaf uses a dedicated four-thread pool. The base openings continue
    // to use the prover's pool. The lane is one pool for the whole process: a
    // pool built per call with `use_current_thread` leaks its registry
    // (rayon-core 1.13), once per leaf per attempt. Two callers at once take
    // turns on the lane.
    #[cfg(feature = "parallel")]
    {
        static HOST_LANE: OnceLock<Result<rayon::ThreadPool, String>> = OnceLock::new();
        HOST_LANE
            .get_or_init(|| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(LEAF_LANE_THREADS)
                    .thread_name(|_| "cluster-host-lane".into())
                    .start_handler(|_| {
                        HOST_LANE_THREADS.fetch_add(1, Ordering::Relaxed);
                    })
                    .build()
                    .map_err(|e| e.to_string())
            })
            .as_ref()
            .map_err(|e| fail(format!("host lane pool: {e}")))?
            .install(build)
    }
    #[cfg(not(feature = "parallel"))]
    build()
}

/// Threads the host lane's pool has started in this process.
#[cfg(feature = "parallel")]
static HOST_LANE_THREADS: AtomicU64 = AtomicU64::new(0);

enum JoinArtifact {
    Local(
        Box<WlfmChild>,
        BlockLayout,
        Option<u8>,
        Vec<usize>,
        cluster_levels::ClusterBounds,
    ),
    Worker(usize, LeafArtifacts),
}

/// The tables an honest leaf states, bounded as a fixed part plus a part a
/// base group: `HONEST_LEAF_TABLES_FIXED + HONEST_LEAF_TABLES_PER_GROUP *
/// groups`. Measured on one RTX 5090 (2026-11-27), two machines, mainnet
/// blocks 25475471 (worker 44 tables over 5 groups, coordinator 50 over 5)
/// and 25481021 (worker 59 over 10, coordinator 51 over 8), and the test
/// fixture's one-group leaf (29 tables). Tables do not scale with groups
/// alone (8.8, 10.0, 5.9, 6.4 and 29 a group): a leaf carries about 30
/// tables whatever its groups, plus a few a group. The bound meets the median
/// coordinator's 50 over 5 exactly and covers every other leaf.
const HONEST_LEAF_TABLES_FIXED: usize = 30;
const HONEST_LEAF_TABLES_PER_GROUP: usize = 4;

/// The most tables any worker leaf may state, whatever its group count: the
/// cap for 10 groups, so every measured leaf keeps its margin (the large
/// block's worker, 59 tables, at 2.4 times). The group count is not the
/// coordinator's own: see [`max_worker_leaf_tables`].
const MAX_WORKER_LEAF_TABLES: usize = 140;

/// The most tables a worker's leaf of `groups` base groups may state: twice
/// the honest bound above, and never more than [`MAX_WORKER_LEAF_TABLES`].
/// `groups` is read from the coordinator's plan, but the plan's group count
/// for a worker's leaf is that worker's own range receipt (the groups it
/// says its range holds), so a worker can raise it; the ceiling bounds the
/// cap whatever the count. The join program the coordinator builds from a
/// worker's stated shapes grows with them, so shapes above the cap are
/// refused before any join is built. At the cap the worst case measured is
/// 140 tables at the format's cuts with the added tables on the bitdec chip:
/// 40.8 s and +36.5 GiB to build the join (test fixture, host build on the
/// CPU box). That bound is per worker leaf; the sum over a cluster's worker
/// leaves is not yet bounded.
fn max_worker_leaf_tables(groups: usize) -> usize {
    let bound = HONEST_LEAF_TABLES_FIXED
        .saturating_add(HONEST_LEAF_TABLES_PER_GROUP.saturating_mul(groups));
    bound.saturating_mul(2).min(MAX_WORKER_LEAF_TABLES)
}

/// A worker's leaf artifacts as the join's child, refused above the shape
/// cap: a stated table taller than the format cuts its kind
/// ([`LeafArtifacts::within_format_heights`]), or more tables than
/// [`max_worker_leaf_tables`] for the leaf's group count in the plan. Every
/// worker leaf reaches the join through here, early or with its proof.
/// `bound`: the leaf's statement as the coordinator derives it from its own
/// plan ([`cluster_levels::cluster_bounds`]), never the worker's.
fn worker_child(
    artifacts: LeafArtifacts,
    groups: usize,
    layout: &BlockLayout,
    rounds: Option<u8>,
    bound: multilinear::whir_commit::Commitment,
) -> Result<WlfmChild, Error> {
    if !artifacts.within_format_heights() {
        return Err(fail(
            "worker leaf shapes above the cap: a table taller than the format cuts its kind",
        ));
    }
    let artifacts = artifacts
        .into_artifacts(rounds, Some(bound))
        .map_err(fail)?;
    let tables = artifacts.table_num_vars.len();
    if !within_worker_leaf_cap(tables, groups) {
        return Err(fail(format!(
            "worker leaf shapes above the cap: {tables} tables \
             (at most {} for {groups} groups)",
            max_worker_leaf_tables(groups)
        )));
    }
    Ok(WlfmChild {
        artifacts,
        num_public_words: layout.total(),
        cap_mux: Some(CapMux::Packed),
    })
}

fn within_worker_leaf_cap(tables: usize, groups: usize) -> bool {
    tables <= max_worker_leaf_tables(groups)
}

/// Base groups in each leaf of `plan`, in leaf order.
fn leaf_group_counts(plan: &crate::lfm::whir_block::WhirBlockPlan, leaves: usize) -> Vec<usize> {
    (0..leaves)
        .map(|leaf| plan.partition().leaf(leaf).len())
        .collect()
}

/// Joins this process built from worker leaves' stated shapes.
#[cfg(test)]
pub(crate) static WORKER_JOIN_BUILDS: AtomicU64 = AtomicU64::new(0);

/// Builds the join from each leaf's early artifacts. A worker's artifacts are
/// authenticated only by the frame MAC and the plan digest they are bound to,
/// not by their content: nothing here checks them against the leaf program;
/// the join executing the leaf verifier over the later proof, then the file
/// check, do.
#[allow(clippy::too_many_arguments)]
fn build_join_from_artifacts(
    artifacts: mpsc::Receiver<JoinArtifact>,
    owners: &[usize],
    local_leaf: usize,
    workers: usize,
    format: cluster_levels::JoinFormat,
    clock: Clock,
    proofs: mpsc::Receiver<cluster_levels::JoinInput>,
    local_free: mpsc::Receiver<()>,
) -> Result<BuiltJoin, Error> {
    let mut local = None;
    let mut remote: Vec<_> = (0..workers).map(|_| None).collect();
    for artifact in artifacts.iter().take(owners.len()) {
        match artifact {
            JoinArtifact::Local(child, layout, rounds, groups, bounds) => {
                local = Some((*child, layout, rounds, groups, bounds));
                clock.mark("join-artifacts-taken-local");
            }
            JoinArtifact::Worker(id, artifacts) => {
                remote[id] = Some(artifacts);
                clock.mark(format_args!("join-artifacts-taken-W{id}"));
            }
        }
    }
    let (local, layout, rounds, groups, bounds) =
        local.ok_or_else(|| fail("missing local leaf artifacts"))?;
    let children = leaves_in_order(owners, local_leaf, local, &mut remote, |leaf, artifacts| {
        worker_child(
            artifacts,
            groups[leaf],
            &layout,
            rounds,
            bounds.leaves[leaf],
        )
    })?;
    clock.mark("leaf-artifacts-ready");
    #[cfg(test)]
    match JOIN_BUILD_FAULT.load(Ordering::SeqCst) {
        JOIN_BUILD_PANICS => panic!("test fault: the early join build panics"),
        JOIN_BUILD_FAILS => return Err(fail("test fault: the early join build fails")),
        _ => {}
    }
    // The pinned level-2 program evaluates its instruction columns. This
    // build does not commit a prepared stack while the leaves use the card.
    #[cfg(test)]
    WORKER_JOIN_BUILDS.fetch_add(1, Ordering::SeqCst);
    let mut level = cluster_levels::build_early_join(
        &children,
        &layout,
        rounds,
        format,
        Some(bounds.join),
        clock,
        proofs,
    )
    .map_err(fail)?;
    local_free
        .recv()
        .map_err(|_| fail("the coordinator's leaf ended before its prove returned"))?;
    clock.mark("join-local-card-free");
    level.prove_filled(clock).map_err(fail)?;
    Ok(level)
}

/// What the coordinator's join thread returns: today's early join, or design W's proved join
/// ([`cluster_levels::w_prove`]).
enum JoinOut {
    Built(Box<BuiltJoin>),
    W(Box<WJoined>),
}

/// Design W's join: its proof, the leaves' points, the level kept for the wrap loop.
type WJoined = (
    WlfmProof,
    cluster_levels::JoinPoints,
    cluster_levels::JoinLevel,
);

/// PoC, design W ([`cluster_levels::w_poc`]): the leaves' children as the early join takes them,
/// then each leaf's wrap, the join over the wraps and the level above it
/// ([`cluster_levels::w_prove`]).
#[allow(clippy::too_many_arguments)]
fn build_w_join(
    artifacts: mpsc::Receiver<JoinArtifact>,
    owners: &[usize],
    local_leaf: usize,
    workers: usize,
    compression: ProofCompression,
    clock: Clock,
    proofs: mpsc::Receiver<cluster_levels::JoinInput>,
    local_free: mpsc::Receiver<()>,
    bits: mpsc::Receiver<cluster_levels::WPlanBits>,
) -> Result<JoinOut, Error> {
    let mut local = None;
    let mut remote: Vec<_> = (0..workers).map(|_| None).collect();
    for artifact in artifacts.iter().take(owners.len()) {
        match artifact {
            JoinArtifact::Local(child, layout, rounds, groups, bounds) => {
                local = Some((*child, layout, rounds, groups, bounds));
            }
            JoinArtifact::Worker(id, artifacts) => remote[id] = Some(artifacts),
        }
    }
    let (local, layout, rounds, groups, bounds) =
        local.ok_or_else(|| fail("missing local leaf artifacts"))?;
    let children = leaves_in_order(owners, local_leaf, local, &mut remote, |leaf, artifacts| {
        worker_child(
            artifacts,
            groups[leaf],
            &layout,
            rounds,
            bounds.leaves[leaf],
        )
    })?;
    clock.mark("leaf-artifacts-ready");
    let bits = bits.recv().map_err(|_| fail("missing the W plan bits"))?;
    let (proof, points, level) = cluster_levels::w_prove(
        children,
        local_leaf,
        bits,
        compression,
        clock,
        proofs,
        local_free,
    )
    .map_err(fail)?;
    Ok(JoinOut::W(Box::new((proof, points, level))))
}

/// Test hook: the early join build panics or returns an error once every leaf's
/// artifacts are in, so the tests can show either one ends in the fallback.
#[cfg(test)]
pub(crate) static JOIN_BUILD_FAULT: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0);
#[cfg(test)]
pub(crate) const JOIN_BUILD_PANICS: u8 = 1;
#[cfg(test)]
pub(crate) const JOIN_BUILD_FAILS: u8 = 2;

#[allow(clippy::too_many_arguments)]
fn open_levels(
    coordinator: &Coordinator<'_>,
    derive_plan: impl FnOnce() -> Result<crate::lfm::whir_block::WhirBlockPlan, Error> + Send,
    owners: &[usize],
    bind: &Bind,
    deadline: Instant,
    open_local: impl FnOnce(LeafGroups) -> Result<(), Error> + Send,
    retained: &mut Option<cluster_levels::JoinLevel>,
) -> Result<OpenedLevels, Error> {
    let clock = coordinator.clock;
    let local = coordinator.peers.len();
    let local_leaf = owners
        .iter()
        .position(|&id| id == local)
        .ok_or_else(|| fail("the terminal machine has no leaf"))?;
    let mut received_artifacts = vec![None; coordinator.peers.len()];
    let last = LastLevel::pinned();
    let join_format = cluster_levels::JoinFormat::compression(coordinator.compression);
    let phase = Phase {
        name: "leaf",
        reply: Kind::Leaf,
        end: Kind::OpenedAll,
        duration: coordinator.topology.open,
        peers: &coordinator.peers,
        attempt: coordinator.attempt,
    };
    let closed = owners.len() == 1;
    let (free_tx, free_rx) = mpsc::channel();
    let mut piece_bytes = vec![0usize; coordinator.peers.len()];
    let mut streamed_proofs = vec![None; coordinator.peers.len()];
    let (plan, closed_proof, built_join) = std::thread::scope(|scope| {
        let (artifacts_tx, artifacts_rx) = mpsc::channel();
        let artifacts_tx = (!closed).then_some(artifacts_tx);
        let local_artifacts = artifacts_tx.clone();
        let (proof_tx, proof_rx) = mpsc::channel();
        let proof_tx = (!closed).then_some(proof_tx);
        let local_proofs = proof_tx.clone();
        // A panic in the join build is an error of this attempt: the fallback
        // runs, the process does not unwind.
        let w = cluster_levels::w_on();
        let (bits_tx, bits_rx) = mpsc::channel();
        let join = (!closed).then(|| {
            scope.spawn(move || {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    if w {
                        return build_w_join(
                            artifacts_rx,
                            owners,
                            local_leaf,
                            local,
                            coordinator.compression,
                            clock,
                            proof_rx,
                            free_rx,
                            bits_rx,
                        );
                    }
                    build_join_from_artifacts(
                        artifacts_rx,
                        owners,
                        local_leaf,
                        local,
                        join_format,
                        clock,
                        proof_rx,
                        free_rx,
                    )
                    .map(|built| JoinOut::Built(Box::new(built)))
                }))
                .unwrap_or_else(|_| Err(fail("join build thread panicked")))
            })
        });
        let local_proof = scope.spawn(move || {
            let (plan, _, pre, arena) = with_settings(Some(coordinator.settings()), || {
                range_leaf_inputs(|| Ok((derive_plan()?, local_leaf)), open_local, bind, clock)
            })?;
            let proof = if closed {
                cluster_levels::prove_closed_leaf(&plan, pre, last, clock, |level| {
                    arena.prove(level, clock)
                })
                .map(Some)
                .map_err(fail)
            } else {
                let tx = local_proofs.expect("the join's proof sender");
                let own_sink = |index, words: Vec<_>| {
                    let bytes = std::mem::size_of_val(words.as_slice());
                    clock.mark_with(
                        format_args!("leaf-piece-handoff-local-{index}"),
                        format_args!(" leaf={local_leaf} bytes={bytes}"),
                    );
                    let _ = tx.send(cluster_levels::JoinInput::Piece(local_leaf, index, words));
                };
                let proved = cluster_levels::prove_leaf_with_artifacts(
                    &plan,
                    local_leaf,
                    pre,
                    arena,
                    clock,
                    |child| {
                        if w {
                            let _ = bits_tx.send(cluster_levels::WPlanBits::of(&plan));
                        }
                        if let Some(tx) = local_artifacts.as_ref() {
                            clock.mark("leaf-artifacts-local");
                            let artifact = JoinArtifact::Local(
                                Box::new(child.clone()),
                                plan.child_layout(),
                                level_rounds(&plan),
                                leaf_group_counts(&plan, owners.len()),
                                cluster_levels::cluster_bounds(&plan)?,
                            );
                            clock.mark_with(
                                "leaf-artifacts-handoff-local",
                                format_args!(" leaf={local_leaf}"),
                            );
                            tx.send(artifact)
                                .map_err(|_| "join artifact receiver stopped")?;
                        }
                        Ok(())
                    },
                    &own_sink,
                );
                let _ = free_tx.send(());
                let (_, proof) = proved.map_err(fail)?;
                clock.mark("leaf-received-local");
                clock.mark_with(
                    "leaf-proof-handoff-local",
                    format_args!(" leaf={local_leaf}"),
                );
                let _ = tx.send(cluster_levels::JoinInput::Proof(local_leaf, proof));
                Ok(None)
            }?;
            clock.mark("wait-leaf-relay");
            Ok::<_, Error>((plan, proof))
        });
        let relayed = phase
            .run_until(
                deadline,
                clock,
                |_, _, _| Ok(()),
                |id, frame, kind, bytes| {
                    let start = Instant::now();
                    let handoff = |details: std::fmt::Arguments<'_>| {
                        clock.mark_with(
                            format_args!("leaf-frame-handoff-W{id}-{frame}"),
                            format_args!(
                                " kind={kind:?} bytes={} decode_check_s={:.6}{details}",
                                bytes.len(),
                                start.elapsed().as_secs_f64(),
                            ),
                        );
                    };
                    if kind == Kind::LeafPiece {
                        let tx = proof_tx
                            .as_ref()
                            .ok_or_else(|| wire::invalid("unexpected leaf piece"))?;
                        let Some(artifact_bytes) = received_artifacts[id] else {
                            return Err(wire::invalid("leaf piece arrived before its artifacts"));
                        };
                        piece_bytes[id] += bytes.len();
                        if artifact_bytes + piece_bytes[id] > Kind::Leaf.limit() {
                            return Err(wire::invalid("leaf pieces exceed their byte limit"));
                        }
                        let reply: LeafPieceReply = wire::decode(bytes)?;
                        if reply.plan != bind.digest || streamed_proofs[id].is_some() {
                            return Err(wire::invalid(
                                "leaf piece for another plan or after its proof",
                            ));
                        }
                        let leaf = owners
                            .iter()
                            .position(|&owner| owner == id)
                            .ok_or_else(|| wire::invalid("unexpected worker leaf"))?;
                        if reply.index == 0 {
                            clock.mark(format_args!("leaf-front-received-W{id}"));
                        }
                        let words = reply.words()?;
                        handoff(format_args!(
                            " target=lander leaf={leaf} piece={}",
                            reply.index
                        ));
                        let _ = tx.send(cluster_levels::JoinInput::Piece(
                            leaf,
                            reply.index as usize,
                            words,
                        ));
                        return Ok(());
                    }
                    if kind == Kind::LeafArtifacts {
                        let tx = artifacts_tx
                            .as_ref()
                            .ok_or_else(|| wire::invalid("unexpected early leaf artifacts"))?;
                        let reply: LeafArtifactsReply = wire::decode(bytes)?;
                        take_leaf_reply(
                            &mut received_artifacts,
                            owners,
                            &bind.digest,
                            id,
                            reply.plan,
                            bytes.len(),
                        )?;
                        clock.mark(format_args!("leaf-artifacts-received-W{id}"));
                        handoff(format_args!(" target=artifacts"));
                        tx.send(JoinArtifact::Worker(id, reply.artifacts))
                            .map_err(|_| wire::invalid("join artifact receiver stopped"))?;
                        return Ok(());
                    }
                    let tx = proof_tx
                        .as_ref()
                        .ok_or_else(|| wire::invalid("unexpected worker leaf"))?;
                    let Some(artifact_bytes) = received_artifacts[id] else {
                        return Err(wire::invalid("leaf proof arrived before its artifacts"));
                    };
                    // Design W: a worker's second leaf frame is its wrap's proof.
                    if w && streamed_proofs[id].is_some() {
                        let reply: LeafProofReply = wire::decode(bytes)?;
                        if reply.plan != bind.digest {
                            return Err(wire::invalid("a W wrap proof for another plan"));
                        }
                        let leaf = owners
                            .iter()
                            .position(|&owner| owner == id)
                            .ok_or_else(|| wire::invalid("unexpected worker leaf"))?;
                        clock.mark(format_args!("w-wrap-received-W{id}"));
                        handoff(format_args!(" target=w-join leaf={leaf}"));
                        let _ = tx.send(cluster_levels::JoinInput::Proof(
                            cluster_levels::W_WRAP_TAG + leaf,
                            reply.proof,
                        ));
                        return Ok(());
                    }
                    if artifact_bytes + bytes.len() > Kind::Leaf.limit() {
                        return Err(wire::invalid("leaf exceeds its combined byte limit"));
                    }
                    let reply: LeafProofReply = wire::decode(bytes)?;
                    let proof = reply.proof;
                    take_leaf_reply(
                        &mut streamed_proofs,
                        owners,
                        &bind.digest,
                        id,
                        reply.plan,
                        (),
                    )?;
                    let leaf = owners
                        .iter()
                        .position(|&owner| owner == id)
                        .ok_or_else(|| wire::invalid("unexpected worker leaf"))?;
                    clock.mark(format_args!("leaf-received-W{id}"));
                    handoff(format_args!(" target=lander leaf={leaf}"));
                    let _ = tx.send(cluster_levels::JoinInput::Proof(leaf, proof));
                    Ok(())
                },
            )
            .map_err(peer_io);
        drop(artifacts_tx);
        drop(proof_tx);
        let relayed = relayed.and_then(|()| {
            if !closed {
                leaves_in_order(owners, local_leaf, (), &mut streamed_proofs, |_, ()| Ok(()))?;
            }
            Ok(())
        });
        // Join both threads by hand on every path: the scope panics on exit if
        // a thread it joins for us panicked. Both end on their own: the join
        // build's last artifact sender is the leaf thread's, dropped with it.
        let local = local_proof
            .join()
            .map_err(|_| fail("coordinator leaf thread panicked"))
            .and_then(|local| local);
        let (plan, local) = match relayed.and(local) {
            Ok(local) => local,
            Err(error) => {
                if let Some(join) = join {
                    let _ = join.join();
                }
                return Err(error);
            }
        };
        clock.mark("leaf-relay-done");
        // Acknowledge the completed leaves while the join build can still be
        // running, and before proving the join or checking the file.
        finish_peers(coordinator);
        let join = join
            .map(|join| {
                join.join()
                    .map_err(|_| fail("join build thread panicked"))?
            })
            .transpose()?;
        Ok::<_, Error>((plan, local, join))
    })?;
    if let Some(proof) = closed_proof {
        return Ok((proof, cluster_levels::JoinPoints::ready(Vec::new()), None));
    }
    match built_join.ok_or_else(|| fail("missing early join"))? {
        JoinOut::Built(built) => built
            .prove_streamed(clock, retained)
            .map(|(proof, points)| (proof, points, Some(Box::new(plan))))
            .map_err(fail),
        JoinOut::W(w) => {
            let (proof, points, level) = *w;
            *retained = Some(level);
            Ok((proof, points, Some(Box::new(plan))))
        }
    }
}

// An empty range uses the regular frame. Nonempty counts use the compact
// frame when their values fit its encoding.
const COUNT_KINDS: &[Kind] = &[Kind::RangeCounts, Kind::CompactRangeCounts];

/// A worker's range counts from a frame of `kind` (one [`COUNT_KINDS`]
/// admitted), for a range that ends at `end`: an empty range sends no counts,
/// any other range sends BITWISE counts.
fn range_counts(kind: Kind, bytes: &AlignedVec, end: usize) -> Result<range::Counts, Error> {
    let counts: range::Counts = if kind == Kind::CompactRangeCounts {
        wire::decode::<range::CompactCounts>(bytes)
            .map_err(fail)?
            .expand()?
    } else {
        wire::decode(bytes).map_err(fail)?
    };
    if end == 0
        && (!counts.bitwise.is_empty()
            || !counts.decode.is_empty()
            || counts.keccak != 0
            || counts.sha256 != 0)
        || end != 0 && counts.bitwise.is_empty()
    {
        return Err(fail("invalid range counts for assigned cycles"));
    }
    Ok(counts)
}

/// Uses the compact frame whenever the counts fit its encoding.
fn counts_frame(counts: &range::Counts) -> Result<(Kind, AlignedVec), Error> {
    let (kind, bytes) = if let Some(compact) = counts.compact() {
        (
            Kind::CompactRangeCounts,
            rkyv::to_bytes::<rkyv::rancor::Error>(&compact),
        )
    } else {
        (
            Kind::RangeCounts,
            rkyv::to_bytes::<rkyv::rancor::Error>(counts),
        )
    };
    Ok((kind, bytes.map_err(fail)?))
}

/// A digest of a range's counts: what a worker that sent its counts at its
/// finish compares its final counts with. Over the BITWISE histogram's
/// length, then the number of its non-zero entries and each of them with its
/// index (the histogram is mostly zero), then the DECODE list behind its
/// length, then the KECCAK_RC and SHA-256 counts: every list behind its own
/// length and every field of one width, so two different counts never share
/// an encoding. It stays inside the worker (taken when the counts go out at
/// the finish, compared at the range's end): no frame or file carries it.
pub(super) fn counts_digest(counts: &range::Counts) -> Result<Digest32, Error> {
    let mut digest = Blake3Std::new();
    let mut buffer = Vec::with_capacity(1 << 16);
    let mut flush = |buffer: &mut Vec<u8>, force: bool| {
        if force || buffer.len() >= 1 << 16 {
            digest.update(&buffer[..]);
            buffer.clear();
        }
    };
    buffer.extend_from_slice(&(counts.bitwise.len() as u64).to_le_bytes());
    let pairs = counts.bitwise.iter().filter(|&&count| count != 0).count();
    buffer.extend_from_slice(&(pairs as u64).to_le_bytes());
    for (index, &count) in counts.bitwise.iter().enumerate() {
        if count != 0 {
            buffer.extend_from_slice(&(index as u64).to_le_bytes());
            buffer.extend_from_slice(&count.to_le_bytes());
            flush(&mut buffer, false);
        }
    }
    buffer.extend_from_slice(&(counts.decode.len() as u64).to_le_bytes());
    for &(row, count) in &counts.decode {
        buffer.extend_from_slice(&(row as u64).to_le_bytes());
        buffer.extend_from_slice(&count.to_le_bytes());
        flush(&mut buffer, false);
    }
    buffer.extend_from_slice(&(counts.keccak as u64).to_le_bytes());
    buffer.extend_from_slice(&(counts.sha256 as u64).to_le_bytes());
    flush(&mut buffer, true);
    Ok(digest.finalize().into())
}

/// Takes a worker's leaf once, from a machine that owns a leaf, for the plan
/// this attempt bound. Anything else is refused before it is kept.
fn take_leaf_reply<R>(
    replies: &mut [Option<R>],
    owners: &[usize],
    bound: &PlanSeal,
    id: usize,
    plan: PlanSeal,
    reply: R,
) -> WireResult<()> {
    if plan != *bound || !owners.contains(&id) || replies.get(id).is_none_or(Option::is_some) {
        return Err(wire::invalid("unexpected, duplicate or stale worker leaf"));
    }
    replies[id] = Some(reply);
    Ok(())
}

/// The leaves in leaf order: the coordinator's own at `local_leaf`, every
/// other one a worker's reply, converted with its leaf index. A leaf with no
/// reply is refused.
fn leaves_in_order<L, R>(
    owners: &[usize],
    local_leaf: usize,
    local: L,
    replies: &mut [Option<R>],
    mut convert: impl FnMut(usize, R) -> Result<L, Error>,
) -> Result<Vec<L>, Error> {
    let mut local = Some(local);
    owners
        .iter()
        .enumerate()
        .map(|(leaf, &id)| {
            if leaf == local_leaf {
                return local.take().ok_or_else(|| fail("duplicate local leaf"));
            }
            let reply = replies
                .get_mut(id)
                .and_then(Option::take)
                .ok_or_else(|| fail(format!("missing worker {id} leaf")))?;
            convert(leaf, reply)
        })
        .collect()
}

/// A worker's committed groups, each with its card, while the early local
/// bins hold them ([`EarlyBins`]).
type EarlyGroups<'a> = Vec<(super::Committed<'a>, usize)>;

/// Work on a thread of its own that owns `G` until [`Self::join`]: a pair
/// worker's early local bins ([`Worker::advance_local_early`]) while the
/// attempt's own thread waits for Assign and Bind exactly as it would
/// without them. The work asks `stop` before it starts each unit (a bin):
/// after [`Self::join`] asks, the work in flight finishes and no new unit
/// starts, then `G` comes back. The wait is not bounded by one bin: the stop
/// can land during a whole-group upload, a prover's construction or a bin
/// that falls back to the host, and the join waits for that work and its
/// cleanup (a few tens of ms on the card is a measurement, not a bound).
/// Dropped unjoined (any error
/// path), it asks the same and waits for the thread, dropping `G` with it:
/// no thread outlives the attempt's path that started it.
struct EarlyBins<'scope, G> {
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::ScopedJoinHandle<'scope, G>>,
}

impl<'scope, G: Send + 'scope> EarlyBins<'scope, G> {
    fn start<'env>(
        scope: &'scope std::thread::Scope<'scope, 'env>,
        mut groups: G,
        work: impl FnOnce(&mut G, &(dyn Fn() -> bool + Sync)) + Send + 'scope,
    ) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let asked = Arc::clone(&stop);
        let thread = scope.spawn(move || {
            work(&mut groups, &|| asked.load(Ordering::Acquire));
            groups
        });
        Self {
            stop,
            thread: Some(thread),
        }
    }

    /// Stops the work at its next unit boundary and takes `G` back, with the
    /// time this waited for that boundary.
    fn join(mut self) -> Result<(G, Duration), Error> {
        // Sampled before the stop is published, so the time covers all of
        // the work the stop waits for.
        let start = Instant::now();
        self.stop.store(true, Ordering::Release);
        let thread = self.thread.take().expect("joined once");
        let groups = thread
            .join()
            .map_err(|_| fail("the early local bins panicked"))?;
        Ok((groups, start.elapsed()))
    }
}

impl<G> Drop for EarlyBins<'_, G> {
    fn drop(&mut self) {
        if let Some(thread) = self.thread.take() {
            self.stop.store(true, Ordering::Release);
            let _ = thread.join();
        }
    }
}

pub(in crate::block_whir) struct Worker<'a> {
    socket: &'a Connection,
    attempt: Attempt,
    id: usize,
    machines: usize,
    cards: Vec<usize>,
    commit_deadline: Instant,
    open: Duration,
    startup: Duration,
    bind: Mutex<mpsc::Receiver<WireResult<AlignedVec>>>,
    finished: Mutex<mpsc::Receiver<WireResult<()>>>,
    cancelled: &'a AtomicBool,
    watchdog: mpsc::Sender<(&'static str, Instant)>,
    clock: Clock,
    /// Route 2 pair, piece 5: this attempt proves the fixed chain ([`Start::fixed`]).
    fixed: bool,
    pinned_level_1_records: bool,
    /// Route 2 pair, stage 2: the coordinator's level-1 pieces and receipts as the attempt's
    /// reader hands them over ([`Kind::L1Piece`], [`Kind::L1Receipts`]).
    l1_pieces: Mutex<mpsc::Receiver<AlignedVec>>,
    l1_receipts: Mutex<mpsc::Receiver<AlignedVec>>,
    l1_go: Mutex<mpsc::Receiver<AlignedVec>>,
}

impl Worker<'_> {
    /// Route 2 pair, stage 2: the coordinator's level-1 pieces ([`Kind::L1Piece`], one a
    /// coordinator group, index the group + 1, under this Bind) as level 1's words, until every
    /// coordinator group's is in.
    fn level1_pieces_in(
        &self,
        owners: &[usize],
        digest: multilinear::whir_commit::Commitment,
        words: &mpsc::Sender<Result<(usize, Vec<crate::lfm::LfmWord>), String>>,
    ) {
        let theirs = owners.iter().filter(|&&owner| owner != self.id).count();
        let pieces = self.l1_pieces.lock().unwrap_or_else(|e| e.into_inner());
        for _ in 0..theirs {
            let piece = pieces
                .recv_timeout(self.open)
                .map_err(|_| "a coordinator level-1 piece never came".to_string())
                .and_then(|bytes| {
                    let msg: super::l1split::L1PieceMsg =
                        wire::decode(&bytes).map_err(|e| e.to_string())?;
                    if msg.plan != digest {
                        return Err("a level-1 piece for another plan".into());
                    }
                    let group = (msg.index as usize)
                        .checked_sub(1)
                        .filter(|&g| owners.get(g).is_some_and(|&owner| owner != self.id))
                        .ok_or("a level-1 piece of a group not the coordinator's")?;
                    Ok((group, msg.words().map_err(|e| e.to_string())?))
                });
            let failed = piece.is_err();
            if words.send(piece).is_err() || failed {
                return;
            }
        }
    }

    /// Route 2 pair, stage 2: this worker's share of the fixed chain's level 1. Once the fixed
    /// plan is derived: level 1's program and prepared build, then its streamed execution as
    /// its words come in beside this worker's openings, its fill; once the openings are done,
    /// the build committed on this worker's card and its readiness sent ([`Kind::L1Ready`],
    /// once an attempt). It starts committing its groups after Ready, then waits for
    /// the coordinator's go ([`Kind::L1Go`]) before sending their receipts
    /// ([`super::l1split::WorkerL1Split`]). A decision that comes
    /// before the readiness is a no (the coordinator reached its level 1 first): the share
    /// stops and says it is not ready. `Ok(true)`: the share was proved.
    #[allow(clippy::too_many_arguments)]
    fn level1_share(
        &self,
        plan: &OnceLock<crate::lfm::whir_block::WhirBlockPlan>,
        plan_ready: mpsc::Receiver<()>,
        words: mpsc::Receiver<Result<(usize, Vec<crate::lfm::LfmWord>), String>>,
        openings_done: mpsc::Receiver<()>,
        roots: &[multilinear::whir_commit::Commitment],
        answers: &[crate::tables::types::FEE],
        digest: multilinear::whir_commit::Commitment,
        key_context: &str,
    ) -> Result<bool, String> {
        let wait = self.open;
        let ready_sent = AtomicBool::new(false);
        let send_ready = |yes: bool| -> Result<(), String> {
            if ready_sent.swap(true, Ordering::Relaxed) {
                return Ok(());
            }
            self.socket
                .send(
                    Instant::now() + wait,
                    self.attempt,
                    Kind::L1Ready,
                    &super::l1split::L1FlagMsg { plan: digest, yes },
                )
                .map_err(|e| e.to_string())
        };
        let decided = || -> Option<bool> {
            let bytes = self
                .l1_go
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .try_recv()
                .ok()?;
            Some(
                wire::decode::<super::l1split::L1FlagMsg>(&bytes)
                    .map(|msg| msg.plan == digest && msg.yes)
                    .unwrap_or(false),
            )
        };
        let outcome = (|| -> Result<bool, String> {
            plan_ready
                .recv()
                .map_err(|_| "the fixed plan was never derived")?;
            let plan = plan.get().ok_or("the fixed plan")?;
            let t = Instant::now();
            // Stage 2a on the worker: reuse the program for the same tuple and prepared stack.
            use crate::lfm::program_cache;
            let key = plan
                .r2_fixed_program_key("route2-fixed-level1-pair-worker", &[key_context.as_bytes()]);
            let cached = key.as_ref().and_then(program_cache::check_out);
            let hit = cached.is_some();
            let mut pair_prebuild = None;
            let crate::lfm::levels::Level1Program {
                program,
                marks,
                setup,
            } = match cached {
                Some(cached) => {
                    pair_prebuild = cached.pair_prebuild;
                    crate::lfm::levels::Level1Program {
                        program: cached.program,
                        marks: cached.marks,
                        setup: cached.setup,
                    }
                }
                None => crate::lfm::levels::level1_share_program(plan)?,
            };
            // The executor's setup, kept for the check-in (the execution takes a copy).
            let kept_setup = setup.clone();
            let programmed = t.elapsed().as_secs_f64();
            eprintln!(
                "LEVEL1 SHARE program {} {} in {programmed:.3} s",
                if hit { "hit" } else { "miss" },
                key.as_ref().map_or_else(|| "-".to_string(), |k| k.short())
            );
            let hasher = program.hasher(crate::hash_pin::LEVELS_HASH_SOCKET);
            let abort = || decided().is_some();
            let card = self.cards.first().copied().unwrap_or(0);
            // Commit the prepared stack when this card finishes the base. Its
            // commit can overlap the last incoming L1 waves and trace fill.
            let cancelled = AtomicBool::new(false);
            let (built, filled, filled_at) = std::thread::scope(|scope| {
                let program = &program;
                let pair_prebuild = &mut pair_prebuild;
                let cancelled = &cancelled;
                let commit = scope.spawn(move || {
                    let pre = crate::lfm::levels::level1_share_prebuild(
                        plan,
                        program,
                        pair_prebuild,
                        key.is_some() && !cfg!(test),
                    )?;
                    let prepared = t.elapsed().as_secs_f64();
                    if pre.artifacts().hasher != hasher {
                        return Err("level 1's build and fill disagree on the hasher".into());
                    }
                    openings_done
                        .recv()
                        .map_err(|_| "this worker's openings did not end")?;
                    if cancelled.load(Ordering::Acquire) {
                        return Ok(None);
                    }
                    let build = multilinear::gpu::on_indexed_card(card, false, || {
                        crate::lfm::levels::level1_share_commit(pre)
                    })?;
                    Ok::<_, String>(Some((build, prepared, t.elapsed().as_secs_f64())))
                });
                let filled = crate::lfm::levels::level1_share_fill(
                    plan,
                    program,
                    &marks,
                    setup,
                    hasher,
                    roots,
                    answers,
                    words.iter(),
                    &abort,
                    self.pinned_level_1_records,
                );
                let filled_at = t.elapsed().as_secs_f64();
                if !matches!(filled, Ok(Some(_))) {
                    cancelled.store(true, Ordering::Release);
                }
                (commit.join(), filled, filled_at)
            });
            // Return the whole program to the cache for the next matching block.
            match key {
                Some(key) => program_cache::check_in(
                    key,
                    program_cache::CachedProgram {
                        program,
                        marks,
                        setup: kept_setup,
                        pair_prebuild,
                    },
                ),
                None => drop(program),
            }
            let Some((filled, at)) = filled? else {
                eprintln!("LEVEL1 SHARE: the coordinator went on alone while level 1 landed");
                return Ok(false);
            };
            let ((build, worker), prepared, committed) = built
                .map_err(|_| "level 1's build panicked")??
                .ok_or("level 1's build was cancelled")?;
            let mut end = super::l1split::WorkerL1Split {
                socket: self.socket,
                attempt: self.attempt,
                plan: digest,
                worker: Vec::new(),
                wait,
                receipts_sent: false,
                parts_sent: false,
                inbox: Some(&self.l1_receipts),
                go: Some(&self.l1_go),
                decision: None,
            };
            multilinear::gpu::on_indexed_card(card, false, || -> Result<bool, String> {
                if worker.is_empty() {
                    send_ready(false)?;
                    return Ok(false);
                }
                // A no that came already: the coordinator is on its level 1 alone.
                if decided().is_some() {
                    send_ready(false)?;
                    return Ok(false);
                }
                send_ready(true)?;
                let ready_at = t.elapsed().as_secs_f64();
                let proved =
                    crate::lfm::levels::level1_share_prove(&build, &worker, filled, &mut end);
                if proved.is_err() {
                    end.abstain();
                }
                let decided_at = match end.decision {
                    Some((at, true)) => at.duration_since(t).as_secs_f64(),
                    Some((at, false)) => {
                        eprintln!(
                            "LEVEL1 SHARE: ready at {ready_at:.3}, the coordinator said no at {:.3}",
                            at.duration_since(t).as_secs_f64()
                        );
                        return Ok(false);
                    }
                    None => f64::NAN,
                };
                proved?;
                eprintln!(
                    "LEVEL1 SHARE worker {worker:?} of {} groups: program {programmed:.3} prepared {prepared:.3} | first words {:.3} landed {:.3} executed {:.3} filled {filled_at:.3} (fill {:.3}) | committed {committed:.3} ready {ready_at:.3} go {decided_at:.3} proved {:.3}",
                    build.artifacts.sizes.len(),
                    programmed + at[0],
                    programmed + at[1],
                    programmed + at[2],
                    at[3] - at[2],
                    t.elapsed().as_secs_f64()
                );
                Ok(true)
            })
        })();
        if outcome.is_err() || !ready_sent.load(Ordering::Relaxed) {
            // Once an attempt, whatever happened: the coordinator reads it.
            let _ = send_ready(false);
        }
        outcome
    }

    /// Sends this range's counts (`when` names the point, for the log).
    pub(super) fn send_counts(&self, counts: &range::Counts, when: &str) -> Result<(), Error> {
        let (kind, bytes) = counts_frame(counts)?;
        self.socket
            .write_frame(self.commit_deadline, kind, self.attempt, &bytes)
            .map_err(fail)?;
        let nonzero = counts.bitwise.iter().filter(|&&count| count != 0).count();
        eprintln!(
            "CLUSTER TCP: worker {} sent {kind:?} ({} bytes){when} · BITWISE {nonzero} non-zero of {} · DECODE {} rows",
            self.id,
            bytes.len(),
            counts.bitwise.len(),
            counts.decode.len()
        );
        Ok(())
    }

    pub fn stream_closed(&self, count: usize) -> Result<(), Error> {
        #[cfg(test)]
        let count = if fault_is("stream-count-cap") {
            BLOCK_MAX_GROUPS
        } else if fault_is("no-streamed") {
            0
        } else {
            count
        };
        self.socket
            .write_frame(
                self.commit_deadline,
                Kind::StreamClosed,
                self.attempt,
                &(count as u64).to_le_bytes(),
            )
            .map_err(fail)
    }

    pub fn owner_card(&self) -> Option<usize> {
        (self.cards.len() == 1).then(|| self.cards[0])
    }

    pub fn range_card(&self, local_group: usize) -> usize {
        self.cards[local_group % self.cards.len()]
    }

    pub fn check_cancelled(&self) -> Result<(), Error> {
        if self.cancelled.load(Ordering::Relaxed) {
            return Err(fail("coordinator disconnected"));
        }
        wire::remaining(self.commit_deadline).map_err(fail)?;
        Ok(())
    }

    fn leaf_plan(
        &self,
        (program, opts, format): (BlockProgram<'_>, &ProofOptions, &BlockFormat),
        owners: &[usize],
        statement: BlockStatement<'_>,
        roots: crate::lfm::whir_block::PreparedRootsFrom<'_>,
    ) -> Result<(WhirBlockPlan, usize), Error> {
        let (map, owners) = LeafMap::from_owners(owners, self.machines).map_err(fail)?;
        let leaf = owners
            .iter()
            .position(|&id| id == self.id)
            .ok_or_else(|| fail("worker has no leaf"))?;
        let map = map
            .as_ref()
            .ok_or_else(|| fail("single active leaf must be terminal"))?;
        let plan =
            cluster_levels::cluster_plan_from(program, opts, format, statement, roots, Some(map))
                .map_err(fail)?;
        mark_plan_done(self.clock);
        Ok((plan, leaf))
    }

    /// A test's faults before a worker's first receipt, on `card`.
    #[cfg_attr(not(test), allow(unused_variables))]
    fn commit_faults(&self, card: usize) {
        #[cfg(test)]
        {
            fault_pause("commit");
            if fault_is("panic") {
                eprintln!(
                    "CLUSTER TEST PANIC {:?}",
                    std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .unwrap()
                        .as_nanos()
                );
                panic!("injected worker panic");
            }
            if fault_is("card-hang") {
                // This runs on the card path and never returns to a cancellation check.
                multilinear::gpu::on_indexed_card(card, false, || fault_pause("card-hang"));
            }
            if fault_is("timeout") {
                while !self.cancelled.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(10));
                }
            }
        }
    }

    /// Sends one receipt, as a test's fault alters or repeats it; returns
    /// what was sent.
    fn send_receipt(&self, reply: CommitReply) -> Result<(CommitReply, usize), Error> {
        #[cfg_attr(not(test), allow(unused_mut))]
        let mut reply = reply;
        #[cfg(test)]
        if fault_is("group-index") {
            reply.group = usize::MAX;
        }
        #[cfg(test)]
        if fault_is("receipt-shape") {
            reply.receipt.answers.clear();
        }
        #[cfg(test)]
        if fault_is("stale") {
            self.socket
                .send(self.commit_deadline, [255; 16], Kind::Committed, &reply)
                .map_err(fail)?;
        }
        let size = self
            .socket
            .send_sized(self.commit_deadline, self.attempt, Kind::Committed, &reply)
            .map_err(fail)?;
        #[cfg(test)]
        if fault_is("duplicate") {
            self.socket
                .send(self.commit_deadline, self.attempt, Kind::Committed, &reply)
                .map_err(fail)?;
        }
        Ok((reply, size))
    }

    /// The end of a worker's receipts.
    fn receipts_sent(&self) -> Result<(), Error> {
        self.socket
            .write_frame(self.commit_deadline, Kind::CommittedAll, self.attempt, &[])
            .map_err(fail)?;
        self.clock.mark("receipts-sent");
        Ok(())
    }

    /// Every receipt sent, the card idle until Bind: on [`EarlyBins`]'
    /// thread, runs the local bins phase A left, group by group in the
    /// range's order, each on its group's own local transcript (drawn at its
    /// commit; nothing here reads Bind or its challenges). `stop`, or a
    /// cancellation, asked before every bin, ends them at a bin boundary.
    /// Phase B runs the bins left at the group's turn, so the proof's bytes
    /// are the same; a failed bin leaves its group whole to phase B.
    fn advance_local_early(
        &self,
        groups: &mut EarlyGroups<'_>,
        config: &multilinear::whir_chain::ChainConfig,
        stop: &(dyn Fn() -> bool + Sync),
    ) {
        let stop = || self.cancelled.load(Ordering::Relaxed) || stop();
        self.clock.mark("early-local-start");
        let (mut touched, mut bins, mut seconds) = (0usize, 0usize, 0.0f64);
        for (committed, card) in groups.iter_mut() {
            if stop() {
                break;
            }
            let (ran, secs) = multilinear::gpu::on_indexed_card(*card, false, || {
                committed.advance_local::<multilinear::whir_hash::WhirSponge>(config, &stop)
            });
            touched += usize::from(ran > 0);
            bins += ran;
            seconds += secs;
        }
        let stopped = stop();
        self.clock.mark_with(
            "early-local-end",
            format_args!(" groups={touched} bins={bins} seconds={seconds:.6} stopped={stopped}"),
        );
    }

    /// Stops the early local bins at their next bin boundary
    /// ([`EarlyBins::join`]) and puts each group back beside its receipt.
    fn join_early<'a>(
        &self,
        early: EarlyBins<'_, EarlyGroups<'a>>,
        replies: Vec<CommitReply>,
    ) -> Result<Vec<SentGroup<'a>>, Error> {
        let (groups, waited) = early.join()?;
        self.clock.mark_with(
            "early-local-join",
            format_args!(" seconds={:.6}", waited.as_secs_f64()),
        );
        if groups.len() != replies.len() {
            return Err(fail("the early local bins lost a group"));
        }
        Ok(groups
            .into_iter()
            .zip(replies)
            .map(|((committed, card), reply)| (committed, card, reply))
            .collect())
    }

    /// Every receipt sent (`replies`, each under its group's place in
    /// `plan`, its group held by the early local bins): waits for Bind, takes
    /// the groups back, checks the seal holds each receipt at its place, and
    /// opens.
    fn open_sent(
        &self,
        plan: &Plan,
        leaf_statement: &OwnedBlockStatement,
        (early, replies): (EarlyBins<'_, EarlyGroups<'_>>, Vec<CommitReply>),
        config: &multilinear::whir_chain::ChainConfig,
        (program, opts, format, options): (
            BlockProgram<'_>,
            &ProofOptions,
            &BlockFormat,
            &BlockOptions,
        ),
    ) -> Result<(), Error> {
        let bind_deadline = self.commit_deadline + self.startup;
        let _ = self.watchdog.send(("bind", bind_deadline));
        self.clock.mark("wait-bind");
        let bind_bytes = self
            .bind
            .lock()
            .unwrap()
            .recv_timeout(wire::remaining(bind_deadline).map_err(fail)?)
            .map_err(fail)?
            .map_err(fail)?;
        self.clock.mark("bind-received");
        let deadline = Instant::now() + self.open;
        let _ = self.watchdog.send(("open", deadline));
        // Bind is in and the opening's deadline runs: the early local bins
        // stop at their next bin boundary, and the groups (and the card) are
        // this thread's again before anything below reads them.
        let private = self.join_early(early, replies)?;
        let bind: Bind = wire::decode(&bind_bytes).map_err(fail)?;
        let mut post = multilinear::whir_hash::whir_sponge();
        if bind.plan.statement != plan.statement
            || bind.plan.groups.len() != plan.owners.len()
            || bind.plan.digest() != bind.digest
            || !bind
                .plan
                .groups
                .iter()
                .flat_map(|r| r.prepared_roots.iter())
                .eq(&bind.plan.derived)
            || bind.plan.replay(&mut post) != bind.challenges
            || private
                .iter()
                .any(|(_, _, reply)| !bind.plan.groups[reply.group].matches(&reply.receipt))
        {
            return Err(fail("invalid sealed plan"));
        }
        // The leaf is derived from the statement Assign carried and was
        // checked against: Bind's must be the same one.
        let same = |a: &OwnedBlockStatement, b: &OwnedBlockStatement| {
            let bytes = |s| rkyv::to_bytes::<rkyv::rancor::Error>(s).map_err(fail);
            Ok::<_, Error>(bytes(a)?.as_slice() == bytes(b)?.as_slice())
        };
        if !same(leaf_statement, &bind.leaf_statement)? {
            return Err(fail("Bind's leaf statement disagrees with Assign's"));
        }
        self.clock.mark("seal-checked");
        #[cfg(test)]
        fault_pause("bind");
        let has_leaf = !private.is_empty();
        let open_groups = |leaf_groups: LeafGroups| {
            self.clock.mark("base-openings-start");
            if let Some(card) = self.owner_card() {
                let owned = private
                    .into_iter()
                    .map(|(group, _, reply)| (reply.group, group))
                    .collect();
                let post = post.clone();
                let challenges = bind.challenges;
                let deliver = |group, parts| leaf_groups.send((group, worker_group_parts(parts)));
                let groups = multilinear::gpu::on_indexed_card(card, false, move || {
                    // As the coordinator's: the one-card base's overlap.
                    open_owner(
                        owned,
                        config,
                        &post,
                        challenges,
                        &[],
                        self.clock,
                        Some(card),
                        Some(&deliver),
                        options.phase_b_overlap,
                    )
                })?;
                let start = Instant::now();
                drop(groups);
                self.clock.mark_with(
                    "opened-parts-dropped",
                    format_args!(" seconds={:.6}", start.elapsed().as_secs_f64()),
                );
                self.clock.mark("base-openings-end");
                return Ok(());
            }
            let mut delivered = None;
            let mut delivered_groups = 0;
            for (committed, card, reply) in private {
                let group = reply.group;
                let opened = Instant::now();
                if self.cancelled.load(Ordering::Relaxed) {
                    return Err(fail("coordinator disconnected"));
                }
                wire::remaining(deadline).map_err(fail)?;
                let post = post.clone();
                let challenges = bind.challenges;
                let (parts, _) = multilinear::gpu::on_indexed_card(card, false, move || {
                    committed.open_replica_group(group, config, &post, challenges, &[])
                })
                .map_err(|e| fail(format_args!("group {group}: {e:?}")))?;
                self.clock.opened(group, opened);
                leaf_groups.send((group, worker_group_parts(parts)));
                if let Some(stamp) = self.clock.sample() {
                    delivered = Some(stamp);
                    delivered_groups += 1;
                }
            }
            if let Some(last) = delivered {
                self.clock.mark_with(
                    "owner-groups",
                    format_args!(
                        " groups={delivered_groups} tail={:.6} mode=individual",
                        last.elapsed()
                    ),
                );
            }
            self.clock.mark("base-openings-end");
            Ok::<_, Error>(())
        };
        // The leaf's plan from Bind, with the sealed plan's prepared roots
        // rather than this worker's own commit of the prepared tables (0.8 s
        // on one host thread). They were checked above against the plan's
        // derived list, which the challenges replay absorbs. Wrong roots
        // cannot make a wrong proof pass: no verifier takes them from a proof;
        // it commits the prepared tables itself or reads its trusted key
        // (`PreparedRootsFrom::Verifier`), so a leaf over other roots fails
        // its check.
        let derive_plan = || {
            let statement = leaf_statement.view();
            let roots: Vec<_> = bind
                .plan
                .groups
                .iter()
                .enumerate()
                .filter(|(_, group)| !group.prepared_roots.is_empty())
                .map(|(index, group)| (index, group.prepared_roots.clone()))
                .collect();
            self.leaf_plan(
                (program, opts, format),
                &plan.owners,
                statement,
                crate::lfm::whir_block::PreparedRootsFrom::Given(&roots),
            )
        };
        let mut opened_all_sent = false;
        if self.fixed && has_leaf {
            // Route 2 pair, piece 5: no range leaf. The FIXED level-1 plan of Bind's statement
            // (the sealed prepared roots, as the coordinator derives it), then each opened
            // group's words under it, one LeafPiece a group (index: the statement's group + 1).
            let roots: Vec<_> = bind
                .plan
                .groups
                .iter()
                .enumerate()
                .filter(|(_, group)| !group.prepared_roots.is_empty())
                .map(|(index, group)| (index, group.prepared_roots.clone()))
                .collect();
            let (socket, attempt, clock) = (self.socket, self.attempt, self.clock);
            let plan_digest = bind.digest;
            let settings = witness_settings();
            let (tx, rx) = mpsc::channel::<(usize, Parts)>();
            let plan_cell = std::sync::OnceLock::new();
            let plan_ref = &plan_cell;
            let (ready_tx, ready_rx) = mpsc::channel::<()>();
            // Stage 2: level 1's words as they come (this worker's as it opens its groups, the
            // coordinator's as its L1Pieces arrive), and the end of this worker's openings.
            let (words_tx, words_rx) =
                mpsc::channel::<Result<(usize, Vec<crate::lfm::LfmWord>), String>>();
            let (done_tx, done_rx) = mpsc::channel::<()>();
            let own_tx = words_tx.clone();
            let share_settings = witness_settings();
            // The worker adds the format and options to its tuple and prepared-stack key.
            // Its level 1 is independent of final compression.
            let key_context = format!("{format:?}|{opts:?}");
            let (front_roots, front_answers) = bind.plan.front();
            let owners = &plan.owners;
            let (pieces, piece_bytes) = std::thread::scope(|scope| {
                // The coordinator's L1Pieces into level 1's words.
                let forward =
                    scope.spawn(move || self.level1_pieces_in(owners, plan_digest, &words_tx));
                // Stage 2: this worker's share of level 1, beside its openings.
                let share = scope.spawn(move || {
                    let t = Instant::now();
                    let shared = with_settings(share_settings, || {
                        self.level1_share(
                            plan_ref,
                            ready_rx,
                            words_rx,
                            done_rx,
                            &front_roots,
                            &front_answers,
                            plan_digest,
                            &key_context,
                        )
                    });
                    match shared {
                        Ok(split) => clock.mark_with(
                            "level1-share-done",
                            format_args!(" split={split} seconds={:.3}", t.elapsed().as_secs_f64()),
                        ),
                        Err(error) => {
                            eprintln!(
                                "CLUSTER TCP: worker {} level-1 share failed: {error}",
                                self.id
                            )
                        }
                    }
                });
                let sender = scope.spawn(move || -> Result<(usize, usize), Error> {
                    let plan = with_settings(settings, || {
                        crate::lfm::levels::pair_fixed_plan(
                            program,
                            opts,
                            format,
                            leaf_statement.view(),
                            &roots,
                        )
                    })
                    .map_err(fail)?;
                    clock.mark("fixed-plan-done");
                    let plan = {
                        let _ = plan_ref.set(plan);
                        let _ = ready_tx.send(());
                        plan_ref.get().ok_or_else(|| fail("the fixed plan"))?
                    };
                    let (mut pieces, mut bytes) = (0usize, 0usize);
                    for (group, parts) in rx {
                        let words = crate::lfm::whir_block::group_arena_words(
                            plan,
                            group,
                            parts.argue.as_ref(),
                            parts.local.as_ref(),
                            &parts.opening,
                            parts.prepared.as_ref(),
                        )
                        .map_err(fail)?;
                        // Under the fixed level-1 plan's id: the coordinator's feed refuses
                        // words made under another plan.
                        let reply = LeafPieceReply::new(*plan.id(), group + 1, &words);
                        let _ = own_tx.send(Ok((group, words)));
                        bytes += socket
                            .send_sized_marked(
                                deadline,
                                attempt,
                                Kind::LeafPiece,
                                &reply,
                                Some((clock, &format_args!("pair-piece-{group}"))),
                            )
                            .map_err(fail)?;
                        pieces += 1;
                    }
                    Ok((pieces, bytes))
                });
                let opened = open_groups(LeafGroups { tx, clock });
                let sent = sender
                    .join()
                    .map_err(|_| fail("pair piece sender panicked"))?;
                opened?;
                let sent = sent?;
                // The OpenedAll goes now: the coordinator's base ends with this worker's
                // openings; level 1's share goes on beside the coordinator's level 1.
                self.socket
                    .write_frame_marked(
                        deadline,
                        Kind::OpenedAll,
                        self.attempt,
                        &[],
                        Some((self.clock, &"leaf-opened-all")),
                    )
                    .map_err(fail)?;
                self.clock.mark("opened-all-sent");
                let _ = done_tx.send(());
                drop(done_tx);
                let _ = share.join();
                let _ = forward.join();
                Ok::<_, Error>(sent)
            })?;
            opened_all_sent = true;
            eprintln!(
                "CLUSTER TCP: worker {} pair pieces: {pieces} groups {piece_bytes} bytes",
                self.id
            );
        } else if has_leaf {
            let (plan, leaf, pre, arena) =
                range_leaf_inputs(derive_plan, open_groups, &bind, self.clock)?;
            // Test faults exercise the order and validation of artifact and proof frames.
            let send_artifacts = |plan: PlanSeal, artifacts: LeafArtifacts, stage: &str| {
                self.socket
                    .send_sized_marked(
                        deadline,
                        self.attempt,
                        Kind::LeafArtifacts,
                        &LeafArtifactsReply { plan, artifacts },
                        Some((self.clock, &stage)),
                    )
                    .map(|_| ())
            };
            #[cfg(test)]
            let skip_proof = fault_is("early-artifacts-only");
            #[cfg(not(test))]
            let skip_proof = false;
            // Pieces stream as groups open. Join their writer before sending
            // the complete proof, after the leaf level and its card are released.
            let (socket, attempt, clock, id) = (self.socket, self.attempt, self.clock, self.id);
            let plan_digest = bind.digest;
            // Design W ([`cluster_levels::w_on`]: the range tier file states the W rule): this
            // card proves its leaf's wrap too; no leaf pieces stream (the join takes the wrap's
            // proof whole).
            let w = cluster_levels::w_on();
            let w_bits = cluster_levels::WPlanBits::of(&plan);
            let (_child, proof, (pieces, piece_bytes), w_wrap) = std::thread::scope(|scope| {
                let (wrap_tx, wrap_rx) = mpsc::channel::<crate::lfm::wlfm_leg::WlfmChild>();
                // The W wrap streamed over this leaf's arena pieces beside the leaf's prove, its
                // prebuild committed on this card as soon as it exists.
                let (wpiece_tx, wpiece_rx) = mpsc::channel::<(usize, Vec<crate::lfm::LfmWord>)>();
                let wrap_pre = w.then(|| {
                    scope.spawn(move || {
                        let child = wrap_rx
                            .recv()
                            .map_err(|_| "the W wrap's leaf never built".to_string())?;
                        let (early_tx, early_rx) = mpsc::sync_channel(1);
                        std::thread::scope(|inner| {
                            let committer = inner.spawn(move || {
                                early_rx
                                    .recv()
                                    .ok()
                                    .map(|pre: crate::lfm::wlfm::WlfmPrebuild| {
                                        pre.commit(crate::lfm::wlfm::StackPlace::Card)
                                    })
                                    .transpose()
                            });
                            let streamed = cluster_levels::w_stream_wrap(
                                child.clone(),
                                &w_bits,
                                cluster_levels::W_WRAP_PROFILE,
                                wpiece_rx,
                                early_tx,
                            );
                            let build = committer
                                .join()
                                .unwrap_or_else(|_| Err("the W wrap commit panicked".into()));
                            clock.mark("w-wrap-stream-done");
                            Ok::<_, String>((child, streamed?, build?))
                        })
                    })
                });
                let (out_tx, out_rx) = mpsc::channel::<(usize, Vec<crate::lfm::LfmWord>)>();
                let sender = scope.spawn(move || -> Result<_, Error> {
                    let (mut pieces, mut piece_bytes) = (0usize, 0usize);
                    for (index, words) in out_rx {
                        #[allow(unused_mut)]
                        let mut reply = LeafPieceReply::new(plan_digest, index, &words);
                        #[cfg(test)]
                        if fault_is("leaf-piece-altered") && index == 1 {
                            reply.words[0][0] ^= 1;
                        }
                        piece_bytes += socket
                            .send_sized_marked(
                                deadline,
                                attempt,
                                Kind::LeafPiece,
                                &reply,
                                Some((clock, &format_args!("leaf-piece-{index}"))),
                            )
                            .map_err(fail)?;
                        pieces += 1;
                        if index == 0 {
                            clock.mark("leaf-front-sent");
                        }
                    }
                    Ok((pieces, piece_bytes))
                });
                let sink = |index, words: Vec<_>| {
                    #[cfg(test)]
                    if fault_is("early-proof-first") {
                        return;
                    }
                    if w {
                        let _ = wpiece_tx.send((index, words));
                        return;
                    }
                    let _ = out_tx.send((index, words));
                };
                let proved = cluster_levels::prove_leaf_with_artifacts(
                    &plan,
                    leaf,
                    pre,
                    arena,
                    self.clock,
                    |child| {
                        if w {
                            let _ = wrap_tx.send(child.clone());
                        }
                        #[cfg(test)]
                        if fault_is("early-proof-first") {
                            return Ok(());
                        }
                        #[allow(unused_mut)]
                        let mut bound = bind.digest;
                        #[cfg(test)]
                        if fault_is("early-other-plan") {
                            bound[0] ^= 1;
                        }
                        let artifacts = faulted_shapes(
                            LeafArtifacts::from_build(&child.artifacts),
                            level_rounds(&plan),
                            child.artifacts.bound,
                        )?;
                        #[cfg(all(test, feature = "test-security"))]
                        let artifacts = if fault_is("early-other-program") {
                            // A leaf bound by evaluation has no prepared root:
                            // another program is another shape (its first
                            // chip table halved or doubled), self-consistent.
                            artifacts.self_consistent(
                                level_rounds(&plan),
                                child.artifacts.bound,
                                |_, _, chunks, _| {
                                    let rows = &mut chunks[0][0];
                                    *rows = if *rows > 1 { *rows / 2 } else { *rows * 2 };
                                },
                            )?
                        } else {
                            artifacts
                        };
                        send_artifacts(bound, artifacts, "leaf-artifacts")
                            .map_err(|e| e.to_string())?;
                        self.clock.mark("leaf-artifacts-sent");
                        #[cfg(test)]
                        if fault_is("early-duplicate") {
                            send_artifacts(
                                bound,
                                LeafArtifacts::from_build(&child.artifacts),
                                "leaf-artifacts-duplicate",
                            )
                            .map_err(|e| e.to_string())?;
                        }
                        #[cfg(test)]
                        if fault_is("early-artifacts-exit") {
                            eprintln!("CLUSTER TEST: worker exits after its early artifacts");
                            std::process::exit(0);
                        }
                        Ok(())
                    },
                    &sink,
                )
                .map_err(fail);
                drop(out_tx);
                drop(wpiece_tx);
                drop(wrap_tx);
                let stats = sender
                    .join()
                    .map_err(|_| fail("leaf piece sender panicked"))??;
                let (child, proof) = proved?;
                let w_wrap = match wrap_pre {
                    Some(handle) => Some(
                        handle
                            .join()
                            .map_err(|_| fail("the W wrap prebuild panicked"))?
                            .map_err(fail)?,
                    ),
                    None => None,
                };
                Ok::<_, Error>((child, proof, stats, w_wrap))
            })?;
            if !skip_proof {
                #[cfg(any(test, feature = "test-faults"))]
                let proof = {
                    let mut proof = proof;
                    if fault_is("leaf-proof-altered") {
                        proof.commit_ood[0] += crate::tables::types::FEE::one();
                    }
                    proof
                };
                clock.mark("leaf-send-start");
                // The wrap's leaf (for the unstreamed fallback): this leaf's proof, kept.
                let w_wrap = w_wrap
                    .map(|(wchild, streamed, build)| (wchild, streamed, build, proof.clone()));
                let send_leaf = move || {
                    socket
                        .send_sized_marked(
                            deadline,
                            attempt,
                            Kind::Leaf,
                            &LeafProofReply {
                                plan: plan_digest,
                                proof,
                            },
                            Some((clock, &"leaf-proof")),
                        )
                        .map_err(fail)
                };
                let proof_bytes = if let Some((wchild, streamed, build, leaf_proof)) = w_wrap {
                    let (sent, wrap) = std::thread::scope(|scope| {
                        let sent = scope.spawn(send_leaf);
                        let wrap = cluster_levels::w_prove_streamed_wrap(
                            streamed,
                            build,
                            (&wchild, &leaf_proof),
                            clock,
                            None,
                        )
                        .map(|(proof, _)| proof)
                        .map_err(fail);
                        (
                            sent.join()
                                .unwrap_or_else(|_| Err(fail("the leaf sender panicked"))),
                            wrap,
                        )
                    });
                    let sent = sent?;
                    let wrap = wrap?;
                    clock.mark("leaf-sent");
                    let wrap_bytes = socket
                        .send_sized_marked(
                            deadline,
                            attempt,
                            Kind::Leaf,
                            &LeafProofReply {
                                plan: plan_digest,
                                proof: wrap,
                            },
                            Some((clock, &"w-wrap-proof")),
                        )
                        .map_err(fail)?;
                    clock.mark_with("w-wrap-sent", format_args!(" bytes={wrap_bytes}"));
                    sent
                } else {
                    let sent = send_leaf()?;
                    clock.mark("leaf-sent");
                    sent
                };
                eprintln!(
                    "CLUSTER TCP: worker {id} leaf: {pieces} pieces {piece_bytes} bytes, then the whole proof {proof_bytes} bytes"
                );
            }
            #[cfg(test)]
            if fault_is("early-proof-first") {
                send_artifacts(
                    bind.digest,
                    LeafArtifacts::from_build(&_child.artifacts),
                    "leaf-artifacts",
                )
                .map_err(fail)?;
            }
        }
        if !opened_all_sent {
            self.socket
                .write_frame_marked(
                    deadline,
                    Kind::OpenedAll,
                    self.attempt,
                    &[],
                    Some((self.clock, &"leaf-opened-all")),
                )
                .map_err(fail)?;
            self.clock.mark("opened-all-sent");
        }
        let finish_deadline = deadline + self.startup;
        let _ = self.watchdog.send(("finish", finish_deadline));
        self.clock.mark("wait-finish");
        self.finished
            .lock()
            .unwrap()
            .recv_timeout(wire::remaining(finish_deadline).map_err(fail)?)
            .map_err(fail)?
            .map_err(fail)?;
        self.clock.mark("finish-received");
        Ok(())
    }
}

/// Test faults on the shapes worker 0 states for its leaf, early or with its
/// proof: one table a variable above the cap, or more tables than the cap.
/// Both are self-consistent, so only the cap refuses them before the join.
#[cfg(all(test, feature = "test-security"))]
fn faulted_shapes(
    artifacts: LeafArtifacts,
    rounds: Option<u8>,
    bound: Option<multilinear::whir_commit::Commitment>,
) -> Result<LeafArtifacts, String> {
    if fault_is("oversized-leaf") {
        // One chip table a variable above the format's chip cut.
        return artifacts.self_consistent(rounds, bound, |_, _, chunks, _| {
            chunks[0][0] = 1 << (crate::lfm::wlfm::WLFM_CHUNK_LOG + 1);
        });
    }
    if fault_is("too-many-tables-leaf") {
        // Above the ceiling, whatever the leaf's group count.
        return artifacts.self_consistent(rounds, bound, |_, _, chunks, _| {
            chunks[0].extend(std::iter::repeat_n(2, MAX_WORKER_LEAF_TABLES + 1));
        });
    }
    Ok(artifacts)
}

#[cfg(not(all(test, feature = "test-security")))]
fn faulted_shapes(
    artifacts: LeafArtifacts,
    _: Option<u8>,
    _: Option<multilinear::whir_commit::Commitment>,
) -> Result<LeafArtifacts, String> {
    Ok(artifacts)
}

#[cfg(test)]
thread_local! {
    /// Test only: on the coordinator's thread, the workers in the order their
    /// first receipt was admitted.
    pub(crate) static RECEIPT_ORDER: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
    /// Test only: on the coordinator's thread, admit the receipts after the
    /// commit phase, by peer (`Some(true)`: from the last peer to the first),
    /// instead of as they arrive.
    pub(crate) static ADMIT_ORDER: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    /// Test only: on the coordinator's thread, the sealed plan's digest of
    /// its last attempt.
    pub(crate) static SEAL_DIGEST: std::cell::Cell<Option<PlanSeal>> =
        const { std::cell::Cell::new(None) };
    /// Test only: on the coordinator's thread, its id and its groups' labels
    /// by owner, as it committed them.
    pub(crate) static OWNER_LABELS: RefCell<Vec<(usize, Vec<usize>)>> =
        const { RefCell::new(Vec::new()) };
    /// Test only: on the coordinator's thread, hold Assign back until the
    /// commit phase has read every worker's last receipt and its end of
    /// receipts: a worker that needed Assign before them would stall the
    /// phase until its deadline.
    pub(crate) static HOLD_ASSIGN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Test only: the held Assign, sent after the commit phase.
    static HELD_ASSIGN: RefCell<Option<AlignedVec>> = const { RefCell::new(None) };
    /// Test only: the workers the held Assign went to, after the commit phase.
    pub(crate) static HELD_ASSIGN_SENT: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

#[cfg(any(test, feature = "test-faults"))]
pub(crate) fn fault_is(name: &str) -> bool {
    std::env::var("LAMBDA_VM_CLUSTER_TEST_FAULT").as_deref() == Ok(name)
}

/// Apply count-frame faults to both the early counts and the final description.
#[cfg(test)]
pub(super) fn fault_counts(counts: &mut range::Counts) {
    match std::env::var("LAMBDA_VM_CLUSTER_TEST_FAULT").as_deref() {
        Ok("bitwise-increment") => counts.bitwise[0] += 1,
        Ok("bitwise-multiple-rows") => {
            let middle = counts.bitwise.len() / 2;
            counts.bitwise[middle] += 3;
            *counts.bitwise.last_mut().unwrap() += 2;
        }
        Ok("bitwise-short") => {
            counts.bitwise.pop();
        }
        Ok("bitwise-field-limit") => {
            counts.bitwise[0] = math::field::goldilocks::GOLDILOCKS_PRIME;
        }
        Ok("decode-increment") => counts.decode[0].1 += 1,
        Ok("decode-unordered") => counts.decode.swap(0, 1),
        Ok("decode-out-of-range") => counts.decode = vec![(usize::MAX, 1)],
        Ok("keccak-increment") => counts.keccak += 1,
        // A SHA-256 count without its call tables, and the reverse.
        Ok("sha256-count-unstated") => counts.sha256 += 1,
        Ok("sha256-count-dropped") => counts.sha256 = 0,
        _ => {}
    }
}

#[cfg(test)]
pub(in crate::block_whir) fn fault_pause(name: &str) {
    if fault_is(name) {
        eprintln!("CLUSTER TEST READY {name}");
        loop {
            std::thread::park();
        }
    }
}

fn watch_deadline(
    socket: &Connection,
    cancelled: &AtomicBool,
    deadlines: mpsc::Receiver<(&'static str, Instant)>,
    mut phase: &'static str,
    mut deadline: Instant,
) {
    loop {
        match deadlines.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
            Ok(next) => (phase, deadline) = next,
            Err(mpsc::RecvTimeoutError::Disconnected) => return,
            Err(mpsc::RecvTimeoutError::Timeout) => break,
        }
    }
    cancelled.store(true, Ordering::Relaxed);
    socket.close();
    eprintln!("CLUSTER TCP: worker {phase} deadline expired");
    // Ordinary cancellation unwinds the attempt and drops its card allocations.
    // If the task is stuck in a driver call, exit so the OS and driver can reclaim them.
    let grace = Instant::now() + WATCHDOG_GRACE;
    loop {
        match deadlines.recv_timeout(grace.saturating_duration_since(Instant::now())) {
            Ok(_) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => return,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                eprintln!("CLUSTER TCP: worker still blocked after {phase} deadline, exiting");
                std::process::exit(1);
            }
        }
    }
}

/// Serve a single authenticated proof attempt.
pub fn serve(
    topology: &Topology,
    id: usize,
    opts: &ProofOptions,
    format: &BlockFormat,
) -> Result<(), Error> {
    serve_attempts(topology, id, opts, format, NonZeroUsize::MIN)
}

/// Serve successive authenticated attempts, stopping at the first failure.
/// Launch with the configured LAMBDA_VM_CARDS before CUDA initializes. A
/// stuck worker exits after the phase deadline and a one-second grace period.
pub fn serve_attempts(
    topology: &Topology,
    id: usize,
    opts: &ProofOptions,
    format: &BlockFormat,
    attempts: NonZeroUsize,
) -> Result<(), Error> {
    serve_attempts_with_inputs(topology, id, opts, format, attempts, None)
}

pub(crate) fn serve_attempts_with_inputs(
    topology: &Topology,
    id: usize,
    opts: &ProofOptions,
    format: &BlockFormat,
    attempts: NonZeroUsize,
    input_dir: Option<&Path>,
) -> Result<(), Error> {
    let mut worker = WorkerListener::bind(topology, id, opts, format, None)?;
    for attempt in 0..attempts.get() {
        let (socket, deadline) = if attempt == 0 {
            // The first attempt connects and starts within startup.
            let deadline = Instant::now() + topology.startup;
            (worker.accept(deadline)?, deadline)
        } else {
            // A later one comes after the coordinator's join proof and file
            // check: it gets that wait to connect, then startup to start.
            let wait = Instant::now() + topology.next_attempt;
            let socket = worker.accept(wait)?;
            (socket, Instant::now() + topology.startup)
        };
        serve_attempt(
            topology,
            id,
            opts,
            format,
            &socket,
            Incoming::OneShot(deadline),
            input_dir,
        )?;
    }
    Ok(())
}

pub(crate) fn serve_resident(
    topology: &Topology,
    id: usize,
    opts: &ProofOptions,
    format: &BlockFormat,
    elf: Vec<u8>,
    input_dir: Option<&Path>,
) -> Result<(), Error> {
    let guest = SessionGuest::new(elf)?;
    let mut worker = WorkerListener::bind(topology, id, opts, format, Some(&guest))?;
    let sessions = ResidentSessions::default();
    std::thread::scope(|scope| {
        let (_stop, stop) = mpsc::channel();
        let sessions = &sessions;
        scope.spawn(move || {
            if let Err(error) = worker.listen(topology.startup, sessions, &stop, accept_stream) {
                sessions.fail(error);
            }
        });
        let mut current = None;
        loop {
            let socket = sessions.idle(current.take())?;
            let job = socket.reader().wait_for_job(topology.startup);
            // A replacement may have closed the socket while this read was
            // completing. It can only do that before the job is claimed.
            if !sessions.claim() {
                continue;
            }
            let job = match job {
                Ok(job) => job,
                Err(error) => {
                    eprintln!("CLUSTER TCP: worker {id} closed session: {error}");
                    socket.close();
                    continue;
                }
            };
            let result = serve_attempt(
                topology,
                id,
                opts,
                format,
                &socket,
                Incoming::Session(&guest, job),
                input_dir,
            );
            if result.is_err() {
                socket.close();
            }
            crate::alloc_purge::purge_resident_job(
                result.as_ref().is_ok_and(|&committed| committed),
            );
            match result {
                Ok(_) => current = Some(socket),
                Err(error) => eprintln!("CLUSTER TCP: worker {id} closed session: {error}"),
            }
        }
    })
}

#[derive(Default)]
struct ResidentSessions {
    state: Mutex<SessionState>,
    ready: Condvar,
}

#[derive(Default)]
struct SessionState {
    idle: Option<Arc<Connection>>,
    pending: Option<Arc<Connection>>,
    failure: Option<Error>,
}

impl ResidentSessions {
    fn offer(&self, socket: Connection) {
        let mut state = self.state.lock().unwrap();
        // The newest authenticated coordinator may replace a socket awaiting
        // a job. An active proof owns its socket until it finishes.
        if let Some(idle) = state.idle.take() {
            idle.close();
        }
        state.pending = Some(Arc::new(socket));
        self.ready.notify_one();
    }

    fn idle(&self, mut current: Option<Arc<Connection>>) -> Result<Arc<Connection>, Error> {
        let mut state = self.state.lock().unwrap();
        loop {
            if let Some(error) = state.failure.take() {
                return Err(error);
            }
            if let Some(socket) = state.pending.take().or_else(|| current.take()) {
                state.idle = Some(socket.clone());
                return Ok(socket);
            }
            state = self.ready.wait(state).unwrap();
        }
    }

    fn claim(&self) -> bool {
        self.state.lock().unwrap().idle.take().is_some()
    }

    fn fail(&self, error: Error) {
        let mut state = self.state.lock().unwrap();
        if let Some(idle) = state.idle.take() {
            idle.close();
        }
        state.failure = Some(error);
        self.ready.notify_one();
    }
}

struct WorkerListener<'a> {
    listener: TcpListener,
    token: &'a Digest32,
    context: Digest32,
    release: ReleaseFiles,
    id: usize,
    last_rejection: Option<Instant>,
}

fn accept_stream(listener: &TcpListener) -> WireResult<TcpStream> {
    listener.accept().map(|(stream, _)| stream)
}

fn transient_accept(error: &io::Error) -> bool {
    use io::ErrorKind::{ConnectionAborted, ConnectionReset, Interrupted, WouldBlock};
    if matches!(
        error.kind(),
        Interrupted | WouldBlock | ConnectionAborted | ConnectionReset
    ) {
        return true;
    }
    // Resource pressure and errors on a pending peer can be returned by
    // accept itself. Leave the listening socket up in those cases.
    matches!(
        error.raw_os_error(),
        Some(
            libc::EMFILE
                | libc::ENFILE
                | libc::ENOBUFS
                | libc::ENOMEM
                | libc::EPROTO
                | libc::ENETDOWN
                | libc::ENETUNREACH
                | libc::ENOPROTOOPT
                | libc::EHOSTUNREACH
                | libc::EOPNOTSUPP
        )
    )
}

impl<'a> WorkerListener<'a> {
    fn bind(
        topology: &'a Topology,
        id: usize,
        opts: &ProofOptions,
        format: &BlockFormat,
        guest: Option<&SessionGuest>,
    ) -> Result<Self, Error> {
        let endpoint = topology
            .endpoints
            .get(id)
            .ok_or_else(|| fail("unknown worker index"))?;
        let token = endpoint
            .token
            .as_ref()
            .ok_or_else(|| fail("missing worker token"))?;
        let cards = topology.worker_cards(id).map_err(fail)?;
        if cfg!(feature = "cuda")
            && std::env::var("LAMBDA_VM_CARDS").as_deref() != Ok(cards.as_str())
        {
            return Err(fail(format!(
                "worker {id} requires LAMBDA_VM_CARDS={cards}"
            )));
        }
        check_memory_format(format)?;
        let release = ReleaseFiles::loaded_to_prove().map_err(fail)?;
        lock_block_pool();
        let profile = profile(opts, format);
        let context = match guest {
            Some(guest) => topology.session_context(id, &profile, &guest.digest),
            None => topology.context(id, &profile),
        }
        .map_err(fail)?;
        let listener = TcpListener::bind(endpoint.address).map_err(fail)?;
        listener.set_nonblocking(true).map_err(fail)?;
        Ok(Self {
            listener,
            token,
            context,
            release,
            id,
            last_rejection: None,
        })
    }

    fn authenticate(
        &mut self,
        stream: TcpStream,
        deadline: Instant,
        resident: bool,
    ) -> Option<Connection> {
        let result = (|| {
            stream.set_nonblocking(false)?;
            let socket = wire::authenticate(
                stream,
                deadline,
                self.token,
                &self.context,
                &self.release,
                false,
            )?;
            if resident {
                socket.session_keepalive()?;
            }
            Ok::<_, io::Error>(socket)
        })();
        match result {
            Ok(socket) => Some(socket),
            Err(error) => {
                let now = Instant::now();
                if self
                    .last_rejection
                    .is_none_or(|last| now - last >= HANDSHAKE_LOG_INTERVAL)
                {
                    self.last_rejection = Some(now);
                    eprintln!(
                        "CLUSTER TCP: worker {} rejected handshake: {error}",
                        self.id
                    );
                }
                None
            }
        }
    }

    fn accept(&mut self, deadline: Instant) -> Result<Connection, Error> {
        loop {
            let left = wire::remaining(deadline).map_err(fail)?;
            match accept_stream(&self.listener) {
                Ok(stream) => {
                    let bound = deadline.min(Instant::now() + HANDSHAKE_TIMEOUT);
                    if let Some(socket) = self.authenticate(stream, bound, false) {
                        return Ok(socket);
                    }
                }
                Err(error) if transient_accept(&error) => std::thread::sleep(left.min(ACCEPT_POLL)),
                Err(error) => return Err(fail(error)),
            }
        }
    }

    /// Only this thread accepts and authenticates. An unauthenticated peer
    /// cannot keep a job off the driver's idle connection or hold admission
    /// beyond one short, absolute handshake deadline.
    fn listen(
        &mut self,
        startup: Duration,
        sessions: &ResidentSessions,
        stop: &mpsc::Receiver<()>,
        mut accept: impl FnMut(&TcpListener) -> WireResult<TcpStream>,
    ) -> Result<(), Error> {
        while matches!(stop.try_recv(), Err(mpsc::TryRecvError::Empty)) {
            match accept(&self.listener) {
                Ok(stream) => {
                    let deadline = Instant::now() + startup.min(SESSION_HANDSHAKE_TIMEOUT);
                    if let Some(socket) = self.authenticate(stream, deadline, true) {
                        eprintln!("CLUSTER TCP: worker {} authenticated session", self.id);
                        sessions.offer(socket);
                    }
                }
                Err(error) if transient_accept(&error) => {
                    if !matches!(
                        stop.recv_timeout(ACCEPT_POLL),
                        Err(mpsc::RecvTimeoutError::Timeout)
                    ) {
                        break;
                    }
                }
                Err(error) => return Err(fail(error)),
            }
        }
        Ok(())
    }
}

enum Incoming<'a> {
    OneShot(Instant),
    Session(&'a SessionGuest, (Attempt, AlignedVec)),
}

fn serve_attempt(
    topology: &Topology,
    id: usize,
    opts: &ProofOptions,
    format: &BlockFormat,
    socket: &Connection,
    incoming: Incoming<'_>,
    input_dir: Option<&Path>,
) -> Result<bool, Error> {
    let mut reader = socket.reader();
    let (attempt, bytes, guest) = match incoming {
        Incoming::OneShot(deadline) => {
            let (attempt, _, bytes) = reader
                .receive(deadline, None, &[Kind::Start])
                .map_err(fail)?;
            (attempt, bytes, None)
        }
        Incoming::Session(guest, (attempt, bytes)) => (attempt, bytes, Some(guest)),
    };
    let clock = Clock::new(Instant::now(), attempt, Some(id));
    clock.mark("attempt-start");
    let input_deadline = Instant::now() + topology.commit;
    let report_refusal = |error: &Error| report_error(socket, attempt, error);
    let start: Start = match guest {
        Some(guest) => wire::decode::<JobStart>(&bytes).map(|job| job.into_start(guest)),
        None => wire::decode(&bytes),
    }
    .map_err(fail)
    .inspect_err(report_refusal)?;
    let window = validate_start(&start, topology, format).inspect_err(report_refusal)?;
    #[cfg(all(target_os = "linux", feature = "cuda"))]
    let _pages = FixedJobPages::enter(guest.is_some(), start.fixed);
    let (elf, inputs) = receive_inputs(
        socket,
        &mut reader,
        input_deadline,
        attempt,
        (&start, guest.is_some()),
        input_dir,
        clock,
    )
    .inspect_err(report_refusal)?;
    // A later peer can use its full startup and input budgets before the
    // coordinator releases this worker into the commit phase.
    let commit_deadline = wait_to_commit(
        &mut reader,
        input_deadline + 2 * topology.startup,
        attempt,
        topology.commit,
    )
    .inspect_err(report_refusal)?;
    let settings: Arc<[_]> = start.settings.into();
    let options = &start.options;
    let legacy;
    let (elf, program) = match guest {
        Some(guest) => (guest.elf.as_slice(), &guest.program),
        None => {
            let elf = elf.as_deref().ok_or_else(|| fail("missing worker ELF"))?;
            legacy = Elf::load(elf)
                .map_err(|e| Error::ElfLoad(e.to_string()))
                .inspect_err(report_refusal)?;
            clock.mark("elf-loaded");
            (elf, &legacy)
        }
    };
    clock.mark("input-checked");
    let cancelled = AtomicBool::new(false);
    // Automatic cuts start once the job's private input has been checked.
    let auto = start.cuts.is_empty();
    // A pair-fixed attempt's cut lies on the 12-window grid (a parameter of its placement).
    let early_late = range::LateCut::new(commit_deadline).with_grid(start.fixed != FIXED_OFF);
    let result = std::thread::scope(|scope| {
        let early = auto.then(|| {
            let (inputs, early_late, cancelled) = (&inputs, &early_late, &cancelled);
            EarlyPass::spawn(scope, early_late, clock, move |late| {
                let (workers, rule) = (topology.workers(), topology.cut_rule());
                let stopped = || late.cancelled() || cancelled.load(Ordering::Relaxed);
                let stop = super::cut::Stop::new(late.deadline(), &stopped);
                if id == 0 {
                    super::cut::place_late(
                        program,
                        inputs,
                        window,
                        workers,
                        super::cut::LateSide::End,
                        late,
                        rule,
                        &stop,
                        |_| {},
                    )
                } else {
                    super::cut::rule_cuts(program, inputs, window, workers, rule, &stop)
                }
            })
        });
        let mut close = CloseOnDrop(std::slice::from_ref(socket));
        let (watchdog, deadlines) = mpsc::channel();
        scope.spawn(|| watch_deadline(socket, &cancelled, deadlines, "commit", commit_deadline));
        let (atx, assign) = mpsc::sync_channel(1);
        let (btx, bind) = mpsc::sync_channel(1);
        let (ftx, finished) = mpsc::sync_channel(1);
        let (ptx, l1_pieces) = mpsc::channel::<AlignedVec>();
        let (rtx, l1_receipts) = mpsc::channel::<AlignedVec>();
        let (gtx, l1_go) = mpsc::channel::<AlignedVec>();
        let cancelled = &cancelled;
        scope.spawn(move || {
            let message = reader
                .receive(commit_deadline, Some(attempt), &[Kind::Assign])
                .map(|(_, _, bytes)| bytes);
            if message.is_err() {
                cancelled.store(true, Ordering::Relaxed);
            }
            if atx.send(message).is_err() || cancelled.load(Ordering::Relaxed) {
                return;
            }
            let message = reader
                .receive(
                    commit_deadline + topology.startup,
                    Some(attempt),
                    &[Kind::Bind],
                )
                .map(|(_, _, bytes)| bytes);
            if message.is_err() {
                cancelled.store(true, Ordering::Relaxed);
                let _ = btx.send(message);
                return;
            }
            if btx.send(message).is_err() {
                return;
            }
            // Route 2 pair, stage 2: the coordinator's level-1 pieces and receipts come before
            // its Finish; each goes to the worker's share.
            let finish_by = Instant::now() + topology.open + topology.startup;
            let finish = loop {
                match reader.receive(
                    finish_by,
                    Some(attempt),
                    &[Kind::Finish, Kind::L1Piece, Kind::L1Receipts, Kind::L1Go],
                ) {
                    Ok((_, Kind::L1Piece, bytes)) => {
                        let _ = ptx.send(bytes);
                    }
                    Ok((_, Kind::L1Go, bytes)) => {
                        let _ = gtx.send(bytes);
                    }
                    Ok((_, Kind::L1Receipts, bytes)) => {
                        let _ = rtx.send(bytes);
                    }
                    Ok(_) => break Ok(()),
                    Err(error) => break Err(error),
                }
            };
            drop((ptx, rtx, gtx));
            if finish.is_err() {
                cancelled.store(true, Ordering::Relaxed);
            }
            let _ = ftx.send(finish);
        });
        let run = || {
            let cards = multilinear::gpu::indexed_cards()
                .map_err(fail)?
                .unwrap_or_else(|| vec![0]);
            let worker = Worker {
                socket,
                attempt,
                id,
                machines: topology.workers() + 1,
                cards,
                commit_deadline,
                open: topology.open,
                startup: topology.startup,
                bind: Mutex::new(bind),
                finished: Mutex::new(finished),
                cancelled,
                watchdog,
                clock,
                fixed: start.fixed != FIXED_OFF,
                pinned_level_1_records: guest.is_some() && start.fixed == FIXED_REQUIRE_COMMITTED,
                l1_pieces: Mutex::new(l1_pieces),
                l1_receipts: Mutex::new(l1_receipts),
                l1_go: Mutex::new(l1_go),
            };
            let trace_seed = start.trace_seed;
            #[cfg(test)]
            let trace_seed = if fault_is("ignore-seed") {
                [0; 16]
            } else {
                trace_seed
            };
            serve_range(
                &worker,
                &start.cuts,
                assign,
                topology,
                program,
                elf,
                &inputs,
                window,
                trace_seed,
                opts,
                format,
                options,
                early,
            )
        };
        let result = with_settings(Some(settings), run);
        if let Err(error) = &result {
            report_error(socket, attempt, error);
        } else if !cancelled.load(Ordering::Relaxed) {
            close.0 = &[];
        }
        result
    });
    result?;
    if cancelled.load(Ordering::Relaxed) {
        return Err(fail("worker attempt cancelled"));
    }
    #[cfg(test)]
    if fault_is("no-finish") {
        return Ok(start.fixed == FIXED_REQUIRE_COMMITTED);
    }
    // Acknowledge only after the range, its scoped threads and allocations are gone.
    let limit = if guest.is_some() {
        SESSION_CONTROL_TIMEOUT
    } else {
        FINISH_TIMEOUT
    };
    let deadline = Instant::now() + topology.startup.min(limit);
    socket
        .write_frame(deadline, Kind::Finish, attempt, &[])
        .map_err(fail)?;
    clock.mark("finish-sent");
    Ok(start.fixed == FIXED_REQUIRE_COMMITTED)
}

/// The count pass of `windows auto` / `windows staged` started ahead of its
/// range, as soon as the input is checked (the coordinator's `input-checked`,
/// a worker's `input-checked`) rather than beside the range's
/// build: its lower bounds and its cut land in `late`, which the range's own
/// [`range::LateCut`] follows ([`Self::follow`]); the cuts it returns are the
/// attempt's. Prover-side scheduling only: the same pass places the same
/// cuts.
///
/// A pass whose cuts no one reads (dropped unjoined, its attempt ended or
/// unwound first) is cancelled ([`range::LateCut::cancel`]) and stops at its
/// next window: the scope joining it is not held to the pass's end.
pub(in crate::block_whir) struct EarlyPass<'scope> {
    late: &'scope range::LateCut,
    cuts: Option<std::thread::ScopedJoinHandle<'scope, Result<Vec<usize>, Error>>>,
}

impl Drop for EarlyPass<'_> {
    fn drop(&mut self) {
        if self.cuts.is_some() {
            self.late.cancel();
        }
    }
}

impl<'scope> EarlyPass<'scope> {
    /// Runs `pass` on its own thread of `scope` against `late`, marking
    /// `count-pass-start` and, once it places the cuts, `cut-placed`. The
    /// pass stops at `late`'s cancellation.
    fn spawn(
        scope: &'scope std::thread::Scope<'scope, '_>,
        late: &'scope range::LateCut,
        clock: Clock,
        pass: impl FnOnce(&range::LateCut) -> Result<Vec<usize>, Error> + Send + 'scope,
    ) -> Self {
        let cuts = scope.spawn(move || {
            clock.mark("count-pass-start");
            let _unset = range::SetOnDrop(late);
            let placed = pass(late);
            match &placed {
                Ok(_) => clock.mark("cut-placed"),
                Err(error) => late.set(Err(error.to_string())),
            }
            placed
        });
        Self {
            late,
            cuts: Some(cuts),
        }
    }

    /// The cut this pass places, which [`range::LateCut::cancel`] stops.
    fn source(&self) -> &'scope range::LateCut {
        self.late
    }

    /// The range's `late` takes this pass's bounds and cut as they come,
    /// `before` seeing the cut first; then the pass's cuts. A follow that
    /// ends without the cut (the range's deadline, or its cancellation)
    /// stops the pass before joining it.
    fn follow(
        self,
        late: &range::LateCut,
        before: impl FnOnce(usize),
    ) -> Result<Vec<usize>, Error> {
        late.follow(self.late, before);
        // A pass that set its cut has ended: this stops only one still counting.
        self.late.cancel();
        self.cuts()
    }

    /// The pass's cuts, once it ends.
    fn cuts(mut self) -> Result<Vec<usize>, Error> {
        let cuts = self.cuts.take().expect("a pass joined once");
        cuts.join().map_err(|_| fail("the count pass panicked"))?
    }
}

/// Proves the coordinator's range alongside its workers' ranges.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_range_levels(
    topology: &Topology,
    guest: ClusterGuest<'_>,
    input: &[u8],
    opts: &ProofOptions,
    format: &BlockFormat,
    options: &BlockOptions,
    compression: ProofCompression,
    fixed: crate::lfm::levels::FixedRequest,
) -> Result<(RangeOutcome, Clock, u64), Error> {
    let elf = guest.program().elf;
    let session = guest.session();
    let cuts: &[usize] = topology.range_cuts();
    if topology.workers() >= cluster_levels::MAX_CLUSTER_LEAVES {
        return Err(fail("range topology exceeds the leaf cap"));
    }
    let window = validate_options(options).map_err(fail)?;
    check_memory_format(format)?;
    let legacy;
    let program = match session {
        Some(session) => &session.guest.program,
        None => {
            legacy = Elf::load(elf).map_err(|e| Error::ElfLoad(e.to_string()))?;
            lock_block_pool();
            &legacy
        }
    };
    // `windows auto` / `windows staged`: the count pass starts at
    // `input-checked`, while the workers connect ([`EarlyPass`]).
    // A pair-fixed attempt's cut lies on the 12-window grid (a parameter of its placement).
    let fixed_wire = fixed_byte(fixed)?;
    #[cfg(all(target_os = "linux", feature = "cuda"))]
    let _pages = FixedJobPages::enter(session.is_some(), fixed_wire);
    let early_late = range::LateCut::new(Instant::now() + topology.startup + topology.commit)
        .with_grid(fixed != crate::lfm::levels::FixedRequest::Off);
    std::thread::scope(|outer| {
        let early_late = &early_late;
        let mut early = None;
        let coordinator = Coordinator::start(
            topology,
            guest,
            input,
            opts,
            format,
            options,
            compression,
            &mut |clock| {
                if cuts.is_empty() {
                    early = Some(EarlyPass::spawn(outer, early_late, clock, move |late| {
                        let stopped = || late.cancelled();
                        super::cut::place_late(
                            program,
                            input,
                            window,
                            topology.workers(),
                            super::cut::LateSide::Start,
                            late,
                            topology.cut_rule(),
                            &super::cut::Stop::new(late.deadline(), &stopped),
                            |_| {},
                        )
                    }));
                }
            },
            true,
            fixed_wire,
        )?;
        let mut close = CloseOnDrop(&coordinator.peers);
        let (result, cycles) = prove_ranges_as(
            &coordinator,
            cuts,
            program,
            elf,
            input,
            window,
            opts,
            format,
            options,
            &mut BlockStamps::default(),
            early,
        )?;
        let clock = coordinator.clock;
        if let Some(session) = session
            && coordinator.finished.load(Ordering::Relaxed)
        {
            close.0 = &[];
            drop(close);
            *session.peers.lock().unwrap() = coordinator.peers;
        }
        Ok((result, clock, cycles))
    })
}

#[allow(clippy::too_many_arguments)]
fn prove_ranges_as(
    coordinator: &Coordinator<'_>,
    cuts: &[usize],
    program: &Elf,
    elf: &[u8],
    input: &[u8],
    window: usize,
    opts: &ProofOptions,
    format: &BlockFormat,
    options: &BlockOptions,
    stamps: &mut BlockStamps,
    early: Option<EarlyPass<'_>>,
) -> Result<(RangeOutcome, u64), Error> {
    crate::block_whir::checked_base(&format.zf.base)?;
    prove_ranges_with(
        coordinator,
        cuts,
        program,
        elf,
        input,
        window,
        opts,
        format,
        options,
        stamps,
        early,
    )
}

/// The coordinator's own groups after its range build, for its commit
/// chain: its streamed commitments, its finish groups with their labels and
/// its global groups' labels (the global groups wait for every range's
/// counts).
struct OwnChain<'a> {
    streamed: Owned<'a>,
    finish: Vec<(usize, CommitAssignment<'a>)>,
    global_labels: Vec<usize>,
}

/// Splits the coordinator's built range by `labels` (one a group, the first
/// `streamed` already committed in its build): its commit chain and its
/// global groups.
fn own_chain<'a>(
    terminal: &mut range::Built<'a>,
    labels: &[usize],
    streamed: usize,
) -> Result<(OwnChain<'a>, Vec<CommitAssignment<'a>>), Error> {
    let local_streamed = std::mem::take(&mut terminal.committed);
    if !local_streamed
        .iter()
        .map(|&(index, _)| index)
        .eq(labels.iter().copied().take(streamed))
    {
        return Err(fail("coordinator index base disagrees with range order"));
    }
    let first_global = terminal.first_global_group();
    if first_global < streamed || terminal.groups.len() != labels.len() {
        return Err(fail("coordinator groups disagree with range metadata"));
    }
    let globals = terminal.groups.split_off(first_global);
    let finish = std::mem::take(&mut terminal.groups)
        .into_iter()
        .skip(streamed)
        .zip(&labels[streamed..first_global])
        .map(|(group, &label)| (label, group))
        .collect();
    Ok((
        OwnChain {
            streamed: local_streamed,
            finish,
            global_labels: labels[first_global..].to_vec(),
        },
        globals,
    ))
}

/// The coordinator's commit chain: its finish groups, then its global
/// groups once they arrive on `globals` (every range's counts added).
#[allow(clippy::too_many_arguments)]
fn commit_own_chain<'a>(
    chain: OwnChain<'a>,
    globals: mpsc::Receiver<Vec<CommitAssignment<'a>>>,
    config: &ChainConfig,
    options: &BlockOptions,
    format: &BlockFormat,
    clock: Clock,
) -> Result<Owned<'a>, Error> {
    clock.mark("final-commits-start");
    // `wait-global-groups` where the chain first asks for its global groups,
    // once it has taken its finish groups: `global-groups-received` at the
    // same time means the global groups were ready before the chain got to
    // them.
    let mut globals = Some(globals);
    let global_jobs = std::iter::once_with(|| clock.mark("wait-global-groups"))
        .flat_map(move |()| globals.take().into_iter().flatten())
        .inspect(|_| clock.mark("global-groups-received"))
        .flatten()
        .zip(chain.global_labels)
        .map(|(group, label)| (label, group));
    let jobs = chain.finish.into_iter().chain(global_jobs).map(Ok);
    let mut local = chain.streamed;
    local.extend(range::commit_many(jobs, config, options, format)?);
    clock.mark("final-commits-done");
    Ok(local)
}

/// Every worker's range counts (`(end, counts)` a worker, in range order)
/// added into the coordinator's global groups, which then go to its commit
/// chain with their tables made: here, on the pool's threads, beside the
/// chain's finish commits rather than one after another on the chain. An
/// empty range has no counts.
fn add_counts_and_hand<'a>(
    mut globals: Vec<CommitAssignment<'a>>,
    counts: Vec<(usize, range::Counts)>,
    chain: mpsc::SyncSender<Vec<CommitAssignment<'a>>>,
    sha256_k: (AirRef<'a>, usize),
    sha256_calls: &[bool],
    clock: Clock,
) -> Result<(), Error> {
    for (id, (end, counts)) in counts.into_iter().enumerate() {
        let states = sha256_calls
            .get(id)
            .copied()
            .ok_or_else(|| fail("range counts of a range with no description"))?;
        range::sha256_count_agrees(id, states, &counts)?;
        if end != 0 {
            range::add_global_counts(&mut globals, &counts, Some(sha256_k))?;
        }
    }
    clock.mark("range-counts-added");
    let make = |group: &mut CommitAssignment<'a>| {
        let made = range::materialize_all(std::mem::take(&mut group.witness))?;
        group.tables.extend(made);
        Ok::<_, Error>(())
    };
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        globals.par_iter_mut().try_for_each(make)?;
    }
    #[cfg(not(feature = "parallel"))]
    globals.iter_mut().try_for_each(make)?;
    clock.mark("global-tables-made");
    chain.send(globals).map_err(fail)
}

/// Each worker's range description, in range order, as the readers hand
/// them over; `None` when a reader stopped first or the deadline passed.
fn range_metas(
    metas: &mpsc::Receiver<(usize, range::Metadata)>,
    workers: usize,
    deadline: Instant,
) -> Option<Vec<range::Metadata>> {
    let mut got: Vec<Option<range::Metadata>> = (0..workers).map(|_| None).collect();
    let mut left = workers;
    while left > 0 {
        let wait = deadline.saturating_duration_since(Instant::now());
        let Ok((id, meta)) = metas.recv_timeout(wait) else {
            break;
        };
        if let Some(slot) = got.get_mut(id)
            && slot.replace(meta).is_none()
        {
            left -= 1;
        }
    }
    got.into_iter().collect()
}

type RangeReader<'scope> =
    std::thread::ScopedJoinHandle<'scope, Result<(usize, range::Counts), Error>>;

/// Every range reader: each worker's range `(end, counts)` in range order;
/// the attempt's first failure if any.
fn join_readers(
    readers: Vec<RangeReader<'_>>,
    failure: &OnceLock<Error>,
    clock: Clock,
) -> Result<Vec<(usize, range::Counts)>, Error> {
    let remote = readers
        .into_iter()
        .map(|reader| reader.join().map_err(|_| fail("range reader panicked"))?)
        .collect::<Result<Vec<_>, Error>>();
    if let Some(cause) = failure.get() {
        return Err(cause.clone());
    }
    clock.mark("range-readers-done");
    remote
}

/// The coordinator's commitments under their labels, each moved to its
/// group's place in the plan.
fn to_places<'a>(local: Owned<'a>, labels: &[usize], places: &[usize]) -> Result<Owned<'a>, Error> {
    if !local
        .iter()
        .map(|&(label, _)| label)
        .eq(labels.iter().copied())
    {
        return Err(fail("coordinator commitments disagree with its labels"));
    }
    Ok(local
        .into_iter()
        .zip(places)
        .map(|((_, committed), &place)| (place, committed))
        .collect())
}

/// [`prove_ranges_as`]: the coordinator's range
/// build beside its readers of the workers' ranges, then its commit chain,
/// the plan and Assign, every range's counts into its global groups, and
/// the seal and openings ([`prove_as`]).
#[allow(clippy::too_many_arguments)]
fn prove_ranges_with(
    coordinator: &Coordinator<'_>,
    cuts: &[usize],
    program: &Elf,
    elf: &[u8],
    input: &[u8],
    window: usize,
    opts: &ProofOptions,
    format: &BlockFormat,
    options: &BlockOptions,
    stamps: &mut BlockStamps,
    early: Option<EarlyPass<'_>>,
) -> Result<(RangeOutcome, u64), Error> {
    let start = Instant::now();
    // Route 2 pair, piece 5: the fixed chain over the merged statement.
    let pair_fixed = coordinator.start.fixed != FIXED_OFF;
    let clock = coordinator.clock;
    let guest = BlockProgram::loaded(elf, program);
    set_up_card();
    let id = coordinator.workers();
    // `windows auto`: the coordinator's range starts at the cut, which the
    // count pass places while its prefix runs ([`range::LateCut`]).
    let auto = cuts.is_empty();
    let deadline = coordinator.commit_deadline;
    // The first failure of a reader or the coordinator's own build cancels
    // the others: the peers are closed and the build stops at
    // its next window or streamed group.
    let failure = OnceLock::new();
    // The count pass started at `input-checked`, stopped by a failure too.
    let source = early.as_ref().map(EarlyPass::source);
    let cancel = |error: &Error| {
        if failure.set(error.clone()).is_ok() {
            if let Some(source) = source {
                source.cancel();
            }
            drop(CloseOnDrop(&coordinator.peers));
        }
    };
    // An error while the readers may still run: cancel them; the first
    // failure is the attempt's.
    let stop = |error: Error| {
        cancel(&error);
        failure.get().cloned().unwrap_or(error)
    };
    // Range levels label each group by owner: the coordinator commits its
    // streamed groups as they close, with no base to wait for.
    let job = if auto {
        range::Job::last_late(id, range::LateCut::new(deadline).with_grid(pair_fixed))
    } else {
        range::Job::new(cuts, id, None)
    }
    .with_clock(clock)
    .with_owner_labels(cuts, window)
    .with_own_commits(&failure);
    // Route 2 pair: the range packs by slot class (owner 1, the terminal range).
    let job = if pair_fixed {
        job.with_route2_pair()
    } else {
        job
    };
    let airs = range::airs(
        &job,
        window,
        coordinator.trace_seed(),
        opts,
        format,
        options,
    );
    let attempt = coordinator.attempt;
    // The commit-time config is shape-independent, just as it is for the
    // streamed groups. Global witnesses wait for every range's counts.
    let config = format.chain_config(&[]);
    CloseOnDrop::scope(&coordinator.peers, |scope| {
        let pass = auto.then(|| {
            let (job, airs, failure) = (&job, &airs, &failure);
            scope.spawn(move || {
                let late = job.late().expect("a late start");
                let set_start = |cut| airs.stream.set_cpu_start(cut * window);
                // Started at `input-checked` ([`prove_range_levels`]), or
                // here, beside the range.
                if let Some(early) = early {
                    return early.follow(late, set_start);
                }
                let stopped = || late.cancelled() || failure.get().is_some();
                let placed = super::cut::place_late(
                    program,
                    input,
                    window,
                    id,
                    super::cut::LateSide::Start,
                    late,
                    coordinator.topology.cut_rule(),
                    &super::cut::Stop::new(late.deadline(), &stopped),
                    set_start,
                );
                if placed.is_ok() {
                    clock.mark("cut-placed");
                }
                placed
            })
        });
        // Each reader hands its range's description over as it arrives
        // (`RangeReady`), then reads the range's counts.
        let (meta_tx, meta_rx) = mpsc::channel();
        let readers: Vec<RangeReader<'_>> = coordinator
            .peers
            .iter()
            .enumerate()
            .map(|(id, peer)| {
                let meta_tx = meta_tx.clone();
                scope.spawn(move || {
                    let read = || {
                        // The worker's inputs and BeginCommit, beside the
                        // coordinator's own range.
                        let now = Instant::now();
                        let by = now + coordinator.topology.commit;
                        let answer_by = match coordinator.brief.get(id) {
                            Some(true) => by.min(now + REFUSED_PATIENCE),
                            _ => by,
                        };
                        let request = send_requested_inputs(
                            peer,
                            (answer_by, by),
                            attempt,
                            (!coordinator.resident).then_some(elf),
                            input,
                        )
                        .map_err(peer_io_of(id))?;
                        clock.mark_with(
                            format_args!("input-sent-W{id}"),
                            format_args!(" elf={} input={}", request.elf, request.input),
                        );
                        peer.write_frame(deadline, Kind::BeginCommit, attempt, &[])
                            .map_err(peer_io_of(id))?;
                        let mut reader = peer.reader();
                        // The counts frame may come
                        // before the stream's close or the range's
                        // description; it is kept until the description
                        // gives the range's end.
                        let mut early = None;
                        let mut next = |reader: &mut Reader<'_>, want: Kind| loop {
                            let mut kinds = vec![want];
                            if early.is_none() {
                                kinds.extend_from_slice(COUNT_KINDS);
                            }
                            let (_, kind, bytes) = reader
                                .receive(deadline, Some(attempt), &kinds)
                                .map_err(peer_io_of(id))?;
                            if kind == want {
                                return Ok::<_, Error>(bytes);
                            }
                            clock.mark(format_args!("range-counts-received-W{id}"));
                            early = Some((kind, bytes));
                        };
                        let bytes = next(&mut reader, Kind::StreamClosed)?;
                        let streamed = group_count(&bytes, format.max_groups).map_err(fail)?;
                        clock.mark(format_args!("stream-closed-received-W{id}"));
                        let bytes = next(&mut reader, Kind::RangeReady)?;
                        clock.mark(format_args!("range-ready-received-W{id}"));
                        let metadata: range::Metadata = wire::decode(&bytes).map_err(fail)?;
                        // Route 2 pair: the stream closes before the slot packer's last streamed
                        // groups do, so its early count is not the range's (the receipts check
                        // the committed groups against the range's own labels).
                        if metadata.streamed != streamed && !pair_fixed {
                            return Err(fail("streamed group count disagrees with range receipt"));
                        }
                        let end = metadata.end;
                        let _ = meta_tx.send((id, metadata));
                        drop(meta_tx);
                        let (kind, bytes) = match early {
                            Some(early) => early,
                            None => {
                                let (_, kind, bytes) = reader
                                    .receive(deadline, Some(attempt), COUNT_KINDS)
                                    .map_err(peer_io_of(id))?;
                                clock.mark(format_args!("range-counts-received-W{id}"));
                                (kind, bytes)
                            }
                        };
                        let counts = range_counts(kind, &bytes, end)?;
                        Ok((end, counts))
                    };
                    read().inspect_err(cancel)
                })
            })
            .collect();
        drop(meta_tx);
        let terminal = range::cancel_on_failure(job.late(), || {
            with_settings(Some(coordinator.settings()), || {
                range::build(
                    &job, &airs, program, elf, input, window, opts, format, options,
                )
            })
        });
        let mut terminal = terminal.map_err(stop)?;
        let placed = pass
            .map(|pass| pass.join().map_err(|_| fail("the count pass panicked"))?)
            .transpose()
            .map_err(stop)?;
        let cuts = placed.as_deref().unwrap_or(cuts);
        let own_meta = terminal.describe(&job).map_err(stop)?.0;
        let streamed = own_meta.streamed;
        // The block's one SHA256_K table when only earlier ranges make
        // SHA-256 calls: its AIR, and its index among this range's tables
        // ([`range::with_block_sha256_k`]).
        let sha256_k = (
            airs.sha256_k_air(opts).map_err(stop)?,
            own_meta.tables.len(),
        );
        let (global_tx, global_rx) = mpsc::sync_channel(1);
        // The coordinator's labelled finish groups can start committing
        // before the other ranges' descriptions and counts have arrived.
        let labels = match &terminal.pair_labels {
            // Route 2 pair: the packer's class labels (class, owner 1, rank).
            Some(pair) => (0..terminal.groups.len())
                .map(|k| {
                    pair.get(k).copied().flatten().ok_or_else(|| {
                        fail("route 2 pair: a terminal group without its class label")
                    })
                })
                .collect::<Result<Vec<_>, _>>()
                .map_err(stop)?,
            None => (0..terminal.groups.len())
                .map(|k| job.owner_label(k))
                .collect::<Result<Vec<_>, _>>()
                .map_err(stop)?,
        };
        let (chain, globals) = own_chain(&mut terminal, &labels, streamed).map_err(stop)?;
        clock.mark("own-commits-spawned");
        let config = &config;
        let commits = scope.spawn(multilinear::gpu::inherit_card(move || {
            commit_own_chain(chain, global_rx, config, options, format, clock)
        }));
        clock.mark("wait-range-metas");
        let metas = range_metas(&meta_rx, id, deadline);
        if let Some(cause) = failure.get() {
            return Err(cause.clone());
        }
        let mut metas = metas
            .ok_or_else(|| match Instant::now() >= deadline {
                true => Error::ClusterStalled(None, "cluster TCP: no range receipt in time".into()),
                false => fail("missing range receipt"),
            })
            .map_err(stop)?;
        clock.mark("range-metas-done");
        // Which earlier ranges state SHA-256 call tables: each one's
        // SHA-256 count must agree ([`range::sha256_count_agrees`]).
        let sha256_calls: Vec<bool> = metas.iter().map(range::states_sha256_calls).collect();
        let cycles = own_meta.end as u64;
        metas.push(own_meta);
        if let Some((own, earlier)) = metas.split_last_mut() {
            range::with_block_sha256_k(own, earlier);
        }
        check_group_count(
            metas.iter().map(|m| m.groups.len()).sum(),
            format.max_groups,
        )
        .map_err(stop)?;
        if metas.iter().any(|m| m.streamed > m.groups.len()) {
            return Err(stop(fail(
                "streamed group count exceeds the range's groups",
            )));
        }
        let indices: Vec<_> = range::order(&metas, true)
            .into_iter()
            .enumerate()
            .filter_map(|(index, (owner, _))| (owner == id).then_some(index))
            .collect();
        if labels.len() != indices.len() {
            return Err(stop(fail(
                "coordinator groups disagree with range metadata",
            )));
        }
        #[cfg(test)]
        OWNER_LABELS.with(|owned| owned.borrow_mut().push((id, labels.clone())));
        let own_leaf = job.owner_leaf().map_err(stop)?;
        // Hand global groups to the commit chain as counts arrive, beside Assign.
        let failure = &failure;
        let counts_thread = scope.spawn(move || {
            let counts = join_readers(readers, failure, clock).inspect_err(cancel)?;
            add_counts_and_hand(globals, counts, global_tx, sha256_k, &sha256_calls, clock)
                .inspect_err(cancel)
        });
        let assembled = (|| {
            let pair = job.route2_pair_owner().is_some();
            let (laid, plan) = range::assemble(
                &metas,
                cuts,
                window,
                &terminal.laid,
                elf,
                program,
                opts,
                format,
                !pair,
                pair,
            )?;
            if pair {
                // Route 2 pair, piece 5: the plan is in label order; each range's groups placed
                // by label, the coordinator's as its own labels place them.
                let places = range::pair_places(&metas, format)?;
                let owned: Vec<usize> = plan
                    .owners
                    .iter()
                    .enumerate()
                    .filter_map(|(group, &owner)| (owner == id).then_some(group))
                    .collect();
                if places.get(id) != Some(&places_by_label(&labels, &owned)?) {
                    return Err(fail(
                        "route 2 pair: the coordinator's labels disagree with the plan",
                    ));
                }
                let heights: Vec<_> = laid.shapes.iter().map(|&(_, n)| n as u8).collect();
                let leaf_statement = laid.statement(&heights).to_owned();
                return Ok::<_, Error>((laid, plan, leaf_statement, Some(places)));
            }
            if !plan
                .owners
                .iter()
                .enumerate()
                .filter_map(|(group, &owner)| (owner == id).then_some(group))
                .eq(indices.iter().copied())
            {
                return Err(fail("coordinator range order disagrees with assignment"));
            }
            // The plan's map numbers the coordinator as its labels did.
            let (_, leaves) = LeafMap::from_owners(&plan.owners, id + 1).map_err(fail)?;
            if leaves.iter().position(|&owner| owner == id) != Some(own_leaf) {
                return Err(fail(
                    "the plan's leaf disagrees with the coordinator's labels",
                ));
            }
            let heights: Vec<_> = laid.shapes.iter().map(|&(_, n)| n as u8).collect();
            let leaf_statement = laid.statement(&heights).to_owned();
            Ok::<_, Error>((laid, plan, leaf_statement, None))
        })();
        let (laid, plan, leaf_statement, pair_places) = assembled.map_err(stop)?;
        let indices = match &pair_places {
            Some(places) => places[id].clone(),
            None => indices,
        };
        let merged = leaf_statement.clone();
        clock.mark("plan-assembled");
        #[cfg(test)]
        let hold = HOLD_ASSIGN.with(std::cell::Cell::get);
        #[cfg(not(test))]
        let hold = false;
        // Assign: the plan and the statement, nothing else. Returns the plan,
        // the frame's digest and (a test's hold) the frame kept back.
        let send_assign = move |plan: Plan| {
            let assignment = RangeAssignment {
                plan,
                leaf_statement,
            };
            let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&assignment).map_err(fail)?;
            // Assign's bytes, whenever it leaves: the plan and the statement.
            let digest = hash(&bytes);
            clock.mark_with(
                "assign-encode-done",
                format_args!(
                    " digest={} bytes={}",
                    digest[..8]
                        .iter()
                        .map(|byte| format!("{byte:02x}"))
                        .collect::<String>(),
                    bytes.len()
                ),
            );
            if hold {
                return Ok::<_, Error>((assignment.plan, digest, Some(bytes)));
            }
            for (id, peer) in coordinator.peers.iter().enumerate() {
                peer.write_frame(deadline, Kind::Assign, attempt, &bytes)
                    .map_err(peer_io)?;
                clock.mark(format_args!("assign-sent-W{id}"));
            }
            Ok::<_, Error>((assignment.plan, digest, None))
        };
        let (plan, _, held) = send_assign(plan).map_err(stop)?;
        #[cfg(test)]
        if let Some(bytes) = held {
            HELD_ASSIGN.with(|kept| *kept.borrow_mut() = Some(bytes));
        }
        #[cfg(not(test))]
        let _ = held;
        // Prepare roots and receipts while the coordinator's commits run.
        let join_commits = move || {
            counts_thread
                .join()
                .map_err(|_| fail("range counts thread panicked"))??;
            let local = commits
                .join()
                .map_err(|_| fail("coordinator commits panicked"))??;
            to_places(local, &labels, &indices)
        };
        stamps.phase_a = start.elapsed().as_secs_f64();
        if let Some(places) = pair_places {
            // Route 2 pair, piece 5: one machine's fixed driver over the merged statement, its
            // base the rest of this attempt.
            let stream_wrap = crate::lfm::last_level::wrap_stream_setting().map_err(fail)?;
            let compression = coordinator.compression;
            // Stage 2: level 1 split with the one worker. This machine's level-1 words go to
            // the worker from a thread of their own as the driver makes them (never blocking
            // the driver), each under Bind's digest; the worker's Finish waits for level 1.
            let named: OnceLock<multilinear::whir_commit::Commitment> = OnceLock::new();
            let peer = &coordinator.peers[0];
            let attempt = coordinator.attempt;
            let (words_tx, words_rx) = mpsc::channel::<(usize, Vec<crate::lfm::LfmWord>)>();
            let words_tx = Mutex::new(words_tx);
            let on_words = |g: usize, words: &[crate::lfm::LfmWord]| {
                let _ = words_tx
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .send((g, words.to_vec()));
            };
            let mut exchange = super::l1split::CoordinatorL1Split::new(
                peer,
                attempt,
                &named,
                Vec::new(),
                coordinator.topology.open,
            );
            let run = std::thread::scope(|scope| {
                let named = &named;
                let sender = scope.spawn(move || {
                    let (mut pieces, mut bytes) = (0usize, 0usize);
                    for (g, words) in words_rx {
                        let Some(&digest) = named.get() else {
                            continue;
                        };
                        let msg = super::l1split::L1PieceMsg::new(digest, g + 1, &words);
                        match peer.send_sized(
                            Instant::now() + coordinator.topology.open,
                            attempt,
                            Kind::L1Piece,
                            &msg,
                        ) {
                            Ok(sent) => {
                                pieces += 1;
                                bytes += sent;
                            }
                            Err(error) => {
                                eprintln!("CLUSTER TCP: a level-1 piece was not sent: {error}");
                                break;
                            }
                        }
                    }
                    eprintln!(
                        "CLUSTER TCP: coordinator level-1 pieces: {pieces} groups {bytes} bytes"
                    );
                });
                let run = crate::lfm::levels::prove_pair_fixed_levels(
                    guest,
                    opts,
                    format,
                    options,
                    compression,
                    stream_wrap,
                    coordinator.start.fixed == FIXED_REQUIRE_COMMITTED,
                    Some(crate::lfm::levels::Level1Split {
                        on_words: &on_words,
                        exchange: &mut exchange,
                        resident: coordinator.resident,
                    }),
                    |hooks| {
                        prove_as(
                            coordinator,
                            plan,
                            laid,
                            guest,
                            opts,
                            format,
                            stamps,
                            join_commits,
                            Some(PairOpen {
                                hooks: &hooks,
                                places,
                                split: Some(named),
                            }),
                        )
                        .map(|_| (merged, BlockStamps::default()))
                        .map_err(|e| e.to_string())
                    },
                );
                clock.mark("pair-levels-returned");
                drop(
                    words_tx
                        .lock()
                        .map(|mut tx| std::mem::replace(&mut *tx, mpsc::channel().0)),
                );
                let _ = sender.join();
                clock.mark("pair-words-sender-joined");
                run
            });
            exchange.drain();
            clock.mark("pair-exchange-drained");
            finish_peers(coordinator);
            let run = run.map_err(|e| stop(fail(e)))?;
            for (k, level) in run.levels.iter().enumerate() {
                let a = &level.build.artifacts;
                let clock = run.times.levels.get(k);
                eprintln!(
                    "R2 PAIR LEVEL {}: prep {:?} tables {} prove {:.3} end {:.3}",
                    k + 1,
                    a.prep,
                    a.table_num_vars.len(),
                    clock.map_or(0.0, |c| c.prove),
                    clock.map_or(0.0, |c| c.end),
                );
            }
            let t = &run.times;
            eprintln!(
                "R2 PAIR TIMES (driver clock, from assembly): planned {:.3} emitted {:.3} (walk {:.3} compile {:.3}) base end {:.3} level 1 built {:.3} plan split {:?}",
                t.planned, t.emitted, t.emit_split.0, t.emit_split.1, t.base, t.built, t.plan_split,
            );
            for (k, c) in t.levels.iter().enumerate() {
                eprintln!(
                    "R2 PAIR TIMES level {}: execute {:.3}-{:.3} fill {:.3} prove {:.3} end {:.3}",
                    k + 1,
                    c.execute_from,
                    c.executed,
                    c.fill,
                    c.prove,
                    c.end
                );
            }
            let bytes = crate::lfm::pinned_poc::pair_fixed_file(&run, compression).map_err(fail)?;
            clock.mark_with(
                "pair-fixed-file",
                format_args!(
                    " levels={} proving={:.3} bytes={}",
                    run.levels.len(),
                    run.proving_seconds(),
                    bytes.len()
                ),
            );
            return Ok((RangeOutcome::Fixed(bytes), cycles));
        }
        prove_as(
            coordinator,
            plan,
            laid,
            guest,
            opts,
            format,
            stamps,
            join_commits,
            None,
        )
        .and_then(|proof| proof.ok_or_else(|| fail("range levels: no proof")))
        .map(|proof| (RangeOutcome::Levels(Box::new(proof)), cycles))
        .map_err(stop)
    })
}

/// Route 2 pair: each of an owner's groups' place in the plan, which is sorted by label: the
/// owner's `owned` plan positions (ascending) taken in its labels' rank order.
fn places_by_label(labels: &[usize], owned: &[usize]) -> Result<Vec<usize>, Error> {
    if labels.len() != owned.len() {
        return Err(fail(
            "route 2 pair: the plan's groups of a range disagree with its labels",
        ));
    }
    let mut sorted = labels.to_vec();
    sorted.sort_unstable();
    if sorted.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(fail("route 2 pair: two groups of a range share a label"));
    }
    Ok(labels
        .iter()
        .map(|label| owned[sorted.binary_search(label).expect("a label of the list")])
        .collect())
}

fn group_count(bytes: &[u8], max: usize) -> WireResult<usize> {
    let raw: [u8; 8] = bytes
        .try_into()
        .map_err(|_| wire::invalid("invalid group count frame"))?;
    usize::try_from(u64::from_le_bytes(raw))
        .ok()
        .filter(|&n| n <= max)
        .ok_or_else(|| wire::invalid("group count exceeds block limit"))
}

fn check_assignment(plan: &Plan, topology: &Topology, format: &BlockFormat) -> Result<(), Error> {
    // Every worker and the coordinator own a range.
    let owners = topology.workers() + 1;
    if plan.groups.is_empty()
        || plan.groups.len() > format.max_groups
        || plan.groups.len() != plan.owners.len()
        || plan.owners.iter().any(|&id| id >= owners)
    {
        return Err(fail("invalid assignment"));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn serve_range(
    worker: &Worker<'_>,
    cuts: &[usize],
    assign: mpsc::Receiver<WireResult<AlignedVec>>,
    topology: &Topology,
    program: &Elf,
    elf: &[u8],
    input: &[u8],
    window: usize,
    trace_seed: [u8; 16],
    opts: &ProofOptions,
    format: &BlockFormat,
    options: &BlockOptions,
    mut early: Option<EarlyPass<'_>>,
) -> Result<(), Error> {
    let clock = worker.clock;
    // `windows auto`: the first range starts at once and takes its end from
    // the count pass running beside it; a later range needs its start first.
    // Range levels label each group by owner.
    let placed;
    let (job, late) = match (cuts.is_empty(), worker.id) {
        (false, _) => (
            range::Job::new(cuts, worker.id, Some(worker)).with_owner_labels(cuts, window),
            false,
        ),
        (true, 0) => {
            // Every first cut is at least one window in (`validate_cuts`
            // refuses 0, and every placement starts at 1): window 0 is this
            // range's before the pass has a bound.
            let end = range::LateCut::new(worker.commit_deadline).with_grid(worker.fixed);
            end.set_lower(1);
            (
                range::Job::first_late(Some(worker), end).with_owner_labels(&[], window),
                true,
            )
        }
        (true, id) => {
            placed = match early.take() {
                Some(early) => early.cuts()?,
                None => {
                    let stopped = || worker.cancelled.load(Ordering::Relaxed);
                    let placed = super::cut::rule_cuts(
                        program,
                        input,
                        window,
                        topology.workers(),
                        topology.cut_rule(),
                        &super::cut::Stop::new(worker.commit_deadline, &stopped),
                    )?;
                    clock.mark("cut-placed");
                    placed
                }
            };
            (
                range::Job::new(&placed, id, Some(worker)).with_owner_labels(&placed, window),
                false,
            )
        }
    };
    let job = job.with_clock(clock).with_counts_at_finish();
    // Route 2 pair: the range packs by slot class (owner 0, the prefix range).
    let job = if worker.fixed {
        job.with_route2_pair()
    } else {
        job
    };
    let airs = range::airs(&job, window, trace_seed, opts, format, options);
    let build = || {
        range::build(
            &job, &airs, program, elf, input, window, opts, format, options,
        )
    };
    let mut built = if late {
        std::thread::scope(|scope| {
            let early = early.take();
            let job = &job;
            let pass = scope.spawn(move || {
                let late = job.late().expect("a late end");
                // Started at `input-checked` ([`serve_attempt`]),
                // or here, beside the range.
                if let Some(early) = early {
                    return early.follow(late, |_| {});
                }
                let stopped = || late.cancelled() || worker.cancelled.load(Ordering::Relaxed);
                let placed = super::cut::place_late(
                    program,
                    input,
                    window,
                    topology.workers(),
                    super::cut::LateSide::End,
                    late,
                    topology.cut_rule(),
                    &super::cut::Stop::new(late.deadline(), &stopped),
                    |_| {},
                );
                if placed.is_ok() {
                    clock.mark("cut-placed");
                }
                placed
            });
            let built = range::cancel_on_failure(job.late(), build);
            let placed = pass.join().map_err(|_| fail("the count pass panicked"))?;
            built.and_then(|built| placed.map(|_| built))
        })?
    } else {
        build()?
    };
    #[cfg_attr(not(test), allow(unused_mut))]
    let (mut meta, mut counts) = built.describe(&job)?;
    #[cfg(test)]
    if fault_is("missing-range") {
        return Err(fail("injected missing range"));
    }
    #[cfg(test)]
    match std::env::var("LAMBDA_VM_CLUSTER_TEST_FAULT").as_deref() {
        Ok("stream-count-mismatch") => meta.streamed += 1,
        Ok("no-streamed") => meta.streamed = 0,
        Ok("stream-count-cap") => meta.streamed = BLOCK_MAX_GROUPS,
        // A count that moves after the counts went out at the finish.
        Ok("late-count") => counts.bitwise[0] += 1,
        _ => {}
    }
    #[cfg(test)]
    fault_counts(&mut counts);
    // Counts sent from the build are checked
    // beside the final commits, the check joined before the receipts go out.
    let sent_at_finish = job.counts_sent_at_finish();
    worker
        .socket
        .send(
            worker.commit_deadline,
            worker.attempt,
            Kind::RangeReady,
            &meta,
        )
        .map_err(fail)?;
    clock.mark("range-ready-sent");
    if sent_at_finish.is_none() {
        worker.send_counts(&counts, "")?;
        clock.mark("range-counts-sent");
    }
    std::thread::scope(|scope| {
        let mut counts = Some(counts);
        let check = sent_at_finish.map(|sent| {
            let counts = counts.take().expect("the range's counts");
            scope.spawn(move || {
                range::counts_unchanged(&counts, sent)
                    .inspect_err(|_| clock.mark("range-counts-changed"))
            })
        });
        drop(counts);
        crate::block_whir::checked_base(&format.zf.base)?;
        serve_assigned(
            worker,
            &job,
            built,
            meta,
            assign,
            topology,
            (BlockProgram::loaded(elf, program), opts, format, options),
            check,
        )
    })
}

/// Checks the counts sent at the finish
/// beside the final commits; joined before any receipt goes out.
type CountsCheck<'scope> = std::thread::ScopedJoinHandle<'scope, Result<(), Error>>;

fn join_counts_check(check: Option<CountsCheck<'_>>, clock: Clock) -> Result<(), Error> {
    if let Some(check) = check {
        check
            .join()
            .map_err(|_| fail("the counts check panicked"))??;
        clock.mark("range-counts-checked");
    }
    Ok(())
}

/// Range levels label each group by owner: a worker's groups committed
/// under its labels (`range::Job::owner_label`; the streamed ones in its
/// build, the rest now, on the commit-time config, which reads no shape) and
/// each receipt sent under the group's index in the range, all before Assign.
/// The coordinator places a receipt by the plan, and the seal absorbs them in
/// the plan's order whatever their arrival.
fn owner_receipts<'a>(
    worker: &Worker<'_>,
    job: &range::Job<'_>,
    built: &mut range::Built<'a>,
    meta: &range::Metadata,
    format: &BlockFormat,
    options: &BlockOptions,
    counts_check: Option<CountsCheck<'_>>,
) -> Result<Vec<SentGroup<'a>>, Error> {
    // Final commits that take a while, so Assign lands before they end.
    #[cfg(test)]
    if fault_is("slow-final-commits") {
        std::thread::sleep(Duration::from_millis(500));
    }
    // Route 2 pair: the packer's class labels, as the build committed the streamed groups.
    let pair_labels = built.pair_labels.clone();
    let label = |k: usize| match &pair_labels {
        Some(labels) => labels
            .get(k)
            .copied()
            .flatten()
            .ok_or_else(|| fail("route 2 pair: a range group without its class label")),
        None => job.owner_label(k),
    };
    let mut owned = std::mem::take(&mut built.committed);
    if owned.len() != meta.streamed
        || owned
            .iter()
            .enumerate()
            .any(|(k, &(committed, _))| label(k).ok() != Some(committed))
    {
        return Err(fail("streamed groups disagree with the range's own labels"));
    }
    let config = format.chain_config(&[]);
    let finish = std::mem::take(&mut built.groups)
        .into_iter()
        .enumerate()
        .skip(meta.streamed)
        .map(|(k, group)| {
            worker.check_cancelled()?;
            if group.index != k {
                return Err(fail("range groups out of order"));
            }
            Ok((label(k)?, group))
        });
    if let Some(card) = worker.owner_card() {
        owned.extend(multilinear::gpu::on_indexed_card(card, false, || {
            range::commit_many(finish, &config, options, format)
        })?);
    } else {
        for job in finish {
            let (committed, group) = job?;
            let card = worker.range_card(group.index);
            owned.push((
                committed,
                multilinear::gpu::on_indexed_card(card, false, || {
                    range::commit(group, committed, &config, options, format)
                })?,
            ));
        }
    }
    worker.clock.mark("final-commits-done");
    // A test reads each group's label as committed, against the file's map.
    #[cfg(test)]
    eprintln!(
        "CLUSTER TEST LABELS W{} streamed={} {:?}",
        worker.id,
        meta.streamed,
        owned.iter().map(|&(label, _)| label).collect::<Vec<_>>()
    );
    worker.commit_faults(worker.range_card(0));
    join_counts_check(counts_check, worker.clock)?;
    let mut sent = Vec::with_capacity(owned.len());
    // The receipts' bytes, the streamed groups' apart (one log line).
    let (mut bytes, mut streamed_bytes) = (0usize, 0usize);
    for (k, (committed_under, committed)) in owned.into_iter().enumerate() {
        worker.check_cancelled()?;
        if committed_under != label(k)? {
            return Err(fail("a range group committed under another label"));
        }
        let tables = range::descriptors(meta, k);
        let descriptor = rkyv::to_bytes::<rkyv::rancor::Error>(&tables)
            .map(|bytes| hash(&bytes))
            .map_err(fail)?;
        let receipt = committed.replica_receipt(Vec::new());
        let (reply, size) = worker.send_receipt(CommitReply {
            group: k,
            descriptor,
            receipt,
        })?;
        bytes += size;
        if k < meta.streamed {
            streamed_bytes += size;
        }
        sent.push((committed, worker.range_card(k), reply));
    }
    worker.receipts_sent()?;
    eprintln!(
        "CLUSTER TCP: worker {} receipts: {} frames {bytes} bytes, of which the {} streamed groups' {streamed_bytes} bytes",
        worker.id,
        sent.len(),
        meta.streamed
    );
    Ok(sent)
}

/// A range worker's part from its counts on: under range levels every
/// receipt first ([`owner_receipts`]); then Assign, and at Bind the openings
/// with the leaf beside them.
#[allow(clippy::too_many_arguments)]
fn serve_assigned(
    worker: &Worker<'_>,
    job: &range::Job<'_>,
    mut built: range::Built<'_>,
    meta: range::Metadata,
    assign: mpsc::Receiver<WireResult<AlignedVec>>,
    topology: &Topology,
    (program, opts, format, options): (
        BlockProgram<'_>,
        &ProofOptions,
        &BlockFormat,
        &BlockOptions,
    ),
    counts_check: Option<CountsCheck<'_>>,
) -> Result<(), Error> {
    let clock = worker.clock;
    // Read here, where the forwarded settings are installed.
    let settings = witness_settings();
    // Set when this thread fails while Assign is still awaited beside it.
    let abandon = AtomicBool::new(false);
    let owner_leaf = job.owner_leaf().map_err(|e| e.to_string());
    // Route 2 pair: the plan is in label order, each group placed by its label.
    let pair_labels = built.pair_labels.clone();
    // Assign read and checked against this range; what the rest needs.
    let take_assign = |assign: &mpsc::Receiver<WireResult<AlignedVec>>| {
        clock.mark("wait-assign");
        let bytes = loop {
            let left = wire::remaining(worker.commit_deadline).map_err(fail)?;
            match assign.recv_timeout(left.min(Duration::from_millis(20))) {
                Ok(bytes) => break bytes.map_err(fail)?,
                Err(mpsc::RecvTimeoutError::Timeout) if !abandon.load(Ordering::Relaxed) => {}
                Err(error) => return Err(fail(error)),
            }
        };
        clock.mark("assign-received");
        let RangeAssignment {
            plan,
            leaf_statement,
        } = wire::decode(&bytes).map_err(fail)?;
        check_assignment(&plan, topology, format)?;
        let indices: Vec<_> = plan
            .owners
            .iter()
            .enumerate()
            .filter_map(|(group, &owner)| (owner == worker.id).then_some(group))
            .collect();
        let indices = match &pair_labels {
            // The range's groups only: a worker's global groups went to its counts.
            Some(labels) => {
                let labels = labels
                    .iter()
                    .take(meta.groups.len())
                    .map(|label| {
                        label.ok_or_else(|| fail("route 2 pair: a group without its label"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                places_by_label(&labels, &indices)?
            }
            None => indices,
        };
        if indices.len() != meta.groups.len()
            || !indices.iter().zip(&meta.groups).all(|(&index, group)| {
                let assigned = &plan.groups[index];
                assigned.len() == group.len()
                    && assigned.iter().zip(group).all(|(table, &local)| {
                        let (name, shape) = &meta.tables[local as usize];
                        &table.name == name
                            && table.shape == *shape
                            && table.key == Key::Air(local as usize)
                    })
            })
        {
            return Err(fail("index base assignment disagrees with range receipt"));
        }
        // Every receipt sent by its owner: the plan's map numbers this worker
        // as its labels did (a pair's plan has no map).
        if !indices.is_empty() && pair_labels.is_none() {
            let (_, leaves) = LeafMap::from_owners(&plan.owners, worker.machines).map_err(fail)?;
            if leaves.iter().position(|&id| id == worker.id)
                != Some(owner_leaf.clone().map_err(fail)?)
            {
                return Err(fail("the plan's leaf disagrees with the range's labels"));
            }
        }
        let shapes = plan
            .groups
            .iter()
            .flatten()
            .map(|table| table.shape)
            .collect::<Vec<_>>();
        let config = format.chain_config(&shapes);
        if block_statement_calls(
            leaf_statement.view(),
            &block_format_tag(format),
            program.elf,
            &config,
        )
        .map_err(fail)?
            != plan.statement
        {
            return Err(fail("leaf statement disagrees with Assign"));
        }
        Ok::<_, Error>((plan, leaf_statement, indices, config))
    };
    std::thread::scope(|scope| {
        // Read Assign beside the final commits and receipts. The leaf starts
        // at Bind ([`Worker::open_sent`]).
        let take_assign = &take_assign;
        let bin_settings = settings.clone();
        let early = scope.spawn(move || with_settings(settings, || take_assign(&assign)));
        let sent = owner_receipts(
            worker,
            job,
            &mut built,
            &meta,
            format,
            options,
            counts_check,
        )
        .inspect_err(|_| abandon.store(true, Ordering::Relaxed))?;
        // The card is idle until Bind: the local bins phase A left run on a
        // thread of their own, which owns the groups until `open_sent` takes
        // them back at Bind (or, on any error path, until its drop stops and
        // joins it). This thread waits for Assign and Bind as it would
        // without them.
        let (groups, replies): (EarlyGroups<'_>, Vec<_>) = sent
            .into_iter()
            .map(|(committed, card, reply)| ((committed, card), reply))
            .unzip();
        let bin_config = format.chain_config(&[]);
        let bins = EarlyBins::start(scope, groups, move |groups, stop| {
            with_settings(bin_settings, || {
                worker.advance_local_early(groups, &bin_config, stop)
            })
        });
        let (plan, leaf_statement, indices, config) = early
            .join()
            .map_err(|_| fail("the Assign reader panicked"))??;
        // Each receipt was sent under its group's index in the range: its
        // place in the block is the plan's.
        let replies = replies
            .into_iter()
            .map(|mut reply| {
                reply.group = *indices
                    .get(reply.group)
                    .ok_or_else(|| fail("a receipt past the range's groups"))?;
                Ok(reply)
            })
            .collect::<Result<Vec<_>, Error>>()?;
        worker.open_sent(
            &plan,
            &leaf_statement,
            (bins, replies),
            &config,
            (program, opts, format, options),
        )
    })
}

/// Each worker asks once for the files it could not verify locally. The
/// coordinator sends the requested files in ELF-then-input order.
#[derive(Debug, PartialEq, Eq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct InputRequest {
    elf: bool,
    input: bool,
}

/// `answer_by`: when the worker's first answer to the job is due; `deadline`: when its inputs are.
fn send_requested_inputs(
    socket: &Connection,
    (answer_by, deadline): (Instant, Instant),
    attempt: Attempt,
    elf: Option<&[u8]>,
    input: &[u8],
) -> WireResult<InputRequest> {
    let mut reader = socket.reader();
    let (_, _, bytes) = reader.receive(answer_by, Some(attempt), &[Kind::InputRequest])?;
    let request: InputRequest = wire::decode(&bytes)?;
    if request.elf && elf.is_none() {
        return Err(wire::invalid("worker requested the fixed session ELF"));
    }
    for (requested, bytes) in [
        (request.elf, elf.unwrap_or_default()),
        (request.input, input),
    ] {
        if requested {
            for chunk in bytes.chunks(wire::INPUT_CHUNK) {
                socket.write_frame(deadline, Kind::InputChunk, attempt, chunk)?;
            }
        }
    }
    reader.receive(deadline, Some(attempt), &[Kind::InputsReady])?;
    Ok(request)
}

fn validate_start(
    start: &Start,
    topology: &Topology,
    format: &BlockFormat,
) -> Result<usize, Error> {
    if format.zf.base != BaseFormat::B3_WHIR {
        return Err(fail("range-owned levels require a BLAKE3 range topology"));
    }
    if start.cuts != topology.cuts {
        return Err(fail("Start range list disagrees with topology"));
    }
    if start.settings.len() != BUILD_SETTINGS.len() {
        return Err(fail("invalid build settings"));
    }
    let options = &start.options;
    let window = validate_options(options).map_err(fail)?;
    range::validate_cuts(&start.cuts, window, options.max_rows.cpu)?;
    if start.elf_len == 0 || start.elf_len > ELF_LIMIT || start.input_len > INPUT_LIMIT {
        return Err(fail("ELF or private input exceeds cluster limits"));
    }
    if start.fixed > FIXED_REQUIRE_COMMITTED
        || start.fixed == FIXED_REQUIRE_COMMITTED
            && !crate::lfm::route2_fixed::INTEGRATED_FIXED_SUITE
    {
        return Err(fail("unsupported fixed proof request"));
    }
    if start.fixed != FIXED_OFF && topology.workers() != 1 {
        return Err(fail(
            "route 2 pair: the fixed chain takes one worker and the coordinator",
        ));
    }
    Ok(window)
}

fn receive_inputs(
    socket: &Connection,
    reader: &mut Reader<'_>,
    deadline: Instant,
    attempt: Attempt,
    (start, fixed_elf): (&Start, bool),
    input_dir: Option<&Path>,
    clock: Clock,
) -> Result<(Option<Vec<u8>>, Vec<u8>), Error> {
    clock.mark("wait-input");
    let elf = if fixed_elf {
        None
    } else {
        read_local_input(input_dir, start.elf_len, start.elf_hash)
    };
    let input = read_local_input(input_dir, start.input_len, start.input_hash);
    let request = InputRequest {
        elf: !fixed_elf && elf.is_none(),
        input: start.input_len != 0 && input.is_none(),
    };
    socket
        .send(deadline, attempt, Kind::InputRequest, &request)
        .map_err(fail)?;

    let mut receive = |local, len, digest| match local {
        Some(bytes) => Ok(bytes),
        None => receive_input(reader, deadline, attempt, len, digest),
    };
    let elf = if fixed_elf {
        None
    } else {
        Some(receive(elf, start.elf_len, start.elf_hash)?)
    };
    let input = receive(input, start.input_len, start.input_hash)?;
    clock.mark("input-received");
    socket
        .write_frame(deadline, Kind::InputsReady, attempt, &[])
        .map_err(fail)?;
    Ok((elf, input))
}

fn wait_to_commit(
    reader: &mut Reader<'_>,
    deadline: Instant,
    attempt: Attempt,
    budget: Duration,
) -> Result<Instant, Error> {
    reader
        .receive(deadline, Some(attempt), &[Kind::BeginCommit])
        .map_err(fail)?;
    Ok(Instant::now() + budget)
}

#[cfg(unix)]
fn digest_filename(digest: Digest32) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(unix)]
fn read_local_input(dir: Option<&Path>, len: usize, digest: Digest32) -> Option<Vec<u8>> {
    if len == 0 {
        return None;
    }
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(dir?.join(digest_filename(digest)))
        .ok()?;
    let metadata = file.metadata().ok()?;
    if !metadata.is_file() || metadata.len() != len as u64 {
        return None;
    }
    let mut bytes = Vec::with_capacity(len);
    file.take(len as u64 + 1).read_to_end(&mut bytes).ok()?;
    (bytes.len() == len && hash(&bytes) == digest).then_some(bytes)
}

#[cfg(not(unix))]
fn read_local_input(_: Option<&Path>, _: usize, _: Digest32) -> Option<Vec<u8>> {
    None
}

fn receive_input(
    reader: &mut Reader<'_>,
    deadline: Instant,
    attempt: Attempt,
    len: usize,
    digest: Digest32,
) -> Result<Vec<u8>, Error> {
    let mut bytes = Vec::with_capacity(len);
    while bytes.len() < len {
        let (_, _, chunk) = reader
            .receive(deadline, Some(attempt), &[Kind::InputChunk])
            .map_err(fail)?;
        if chunk.len() != (len - bytes.len()).min(wire::INPUT_CHUNK) {
            return Err(fail("invalid input chunk length"));
        }
        bytes.extend_from_slice(&chunk);
    }
    if hash(&bytes) != digest {
        return Err(fail("input digests disagree"));
    }
    Ok(bytes)
}

fn report_error(socket: &Connection, attempt: Attempt, error: &Error) {
    let reason: String = error.to_string().chars().take(960).collect();
    let _ = socket.send(
        Instant::now() + Duration::from_millis(100),
        attempt,
        Kind::Error,
        &reason,
    );
}

#[cfg(all(test, unix))]
mod input_tests {
    use super::*;
    use std::{fs, os::unix::fs::symlink, path::PathBuf, process::Command};

    struct InputDir(PathBuf);

    impl InputDir {
        fn new() -> Self {
            let suffix = digest_filename(wire::random().unwrap());
            let path = std::env::temp_dir().join(format!("cluster-inputs-{suffix}"));
            fs::create_dir(&path).unwrap();
            Self(path)
        }

        fn put(&self, bytes: &[u8]) {
            fs::write(self.0.join(digest_filename(hash(bytes))), bytes).unwrap();
        }
    }

    impl Drop for InputDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn start_for(elf: &[u8], input: &[u8]) -> Start {
        Start {
            cuts: vec![2],
            trace_seed: [0; 16],
            options: BlockOptions::production(),
            settings: vec![None; BUILD_SETTINGS.len()],
            elf_len: elf.len(),
            input_len: input.len(),
            elf_hash: hash(elf),
            input_hash: hash(input),
            fixed: FIXED_OFF,
        }
    }

    /// A worker takes only its own topology's cuts: a fixed list must match
    /// it, and an automatic topology (no list: each machine's count pass
    /// places the cut) refuses any list the coordinator sends.
    ///
    /// Mutation: the check skipped for an automatic topology.
    #[test]
    fn a_worker_refuses_a_start_whose_cuts_are_not_its_topologys() {
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let topology = |windows: &str| {
            Topology::parse(&format!(
                "coordinator 127.0.0.1:1\nworker 127.0.0.1:2 0 {:064x}\nwindows {windows}",
                1
            ))
            .unwrap()
        };
        let (fixed, auto) = (topology("2"), topology("auto"));
        let mut start = start_for(b"ELF", b"private input");
        assert!(validate_start(&start, &fixed, &format).is_ok());
        let refused = validate_start(&start, &auto, &format).unwrap_err();
        assert!(
            refused.to_string().contains("disagrees with topology"),
            "{refused}"
        );
        start.cuts.clear();
        assert!(validate_start(&start, &auto, &format).is_ok());
        assert!(validate_start(&start, &fixed, &format).is_err());
    }

    #[test]
    #[ignore = "cluster tier: authenticated input negotiation"]
    fn cluster_workers_request_only_files_without_a_local_digest_hit() {
        let dir = InputDir::new();
        let elf: &[u8] = b"ELF";
        let input: &[u8] = b"private input";
        dir.put(elf);
        dir.put(input);
        let uncached_elf: &[u8] = b"another ELF";
        fs::write(dir.0.join("program.elf"), uncached_elf).unwrap();
        let large_input = vec![3; wire::INPUT_CHUNK + 5];
        for (input_dir, elf, input, want_elf, want_input) in [
            (Some(dir.0.as_path()), elf, input, false, false),
            (Some(dir.0.as_path()), uncached_elf, input, true, false),
            (Some(dir.0.as_path()), elf, &large_input, false, true),
            (None, elf, input, true, true),
        ] {
            let (coordinator, worker) = wire::tests::authenticated_pair();
            let deadline = Instant::now() + Duration::from_secs(5);
            let attempt = [17; 16];
            std::thread::scope(|scope| {
                let loaded = scope.spawn(|| {
                    let mut reader = worker.reader();
                    let (_, _, bytes) = reader
                        .receive(deadline, Some(attempt), &[Kind::Start])
                        .unwrap();
                    let start = wire::decode(&bytes).unwrap();
                    receive_inputs(
                        &worker,
                        &mut reader,
                        deadline,
                        attempt,
                        (&start, false),
                        input_dir,
                        Clock::default(),
                    )
                    .unwrap()
                });
                coordinator
                    .send(deadline, attempt, Kind::Start, &start_for(elf, input))
                    .unwrap();
                let request = send_requested_inputs(
                    &coordinator,
                    (deadline, deadline),
                    attempt,
                    Some(elf),
                    input,
                )
                .unwrap();
                assert_eq!(
                    request,
                    InputRequest {
                        elf: want_elf,
                        input: want_input,
                    }
                );
                let (read_elf, read_input) = loaded.join().unwrap();
                assert_eq!(read_elf.as_deref(), Some(elf));
                assert_eq!(read_input, input);
            });
        }
    }

    #[test]
    #[ignore = "cluster tier: local input file admission"]
    fn cluster_input_lookup_checks_the_opened_file() {
        let dir = InputDir::new();
        let bytes = b"ELF";
        let digest = hash(bytes);
        let path = dir.0.join(digest_filename(digest));
        let lookup = |len| read_local_input(Some(&dir.0), len, digest);
        assert_eq!(lookup(bytes.len()), None);
        dir.put(bytes);
        assert_eq!(lookup(bytes.len()).as_deref(), Some(bytes.as_slice()));
        assert_eq!(lookup(bytes.len() + 1), None);
        fs::write(&path, b"elf").unwrap();
        assert_eq!(lookup(bytes.len()), None);
        fs::remove_file(&path).unwrap();

        let other = InputDir::new();
        let target = other.0.join("program.elf");
        fs::write(&target, bytes).unwrap();
        symlink(target, &path).unwrap();
        assert_eq!(lookup(bytes.len()), None);
        fs::remove_file(&path).unwrap();

        fs::create_dir(&path).unwrap();
        assert_eq!(lookup(bytes.len()), None);
        fs::remove_dir(&path).unwrap();
        assert!(
            Command::new("mkfifo")
                .arg(&path)
                .status()
                .unwrap()
                .success()
        );
        assert_eq!(lookup(bytes.len()), None);
    }

    #[test]
    #[ignore = "cluster tier: Start is refused before any input request"]
    fn cluster_worker_reports_start_refusals_before_input() {
        let topology = Topology::parse(
            "coordinator 127.0.0.1:1
worker 127.0.0.1:2 0 -
windows 2",
        )
        .unwrap();
        let dir = InputDir::new();
        let elf = b"ELF";
        dir.put(elf);
        let mut non_blake3 = BlockFormat::DEFAULT;
        non_blake3.zf.base.hash = stark::config::CommitmentHash::Keccak256;
        for (format, cuts, reason) in [
            (&non_blake3, vec![2], "require a BLAKE3 range topology"),
            (&BlockFormat::DEFAULT, vec![3], "Start range list disagrees"),
        ] {
            let (coordinator, worker) = wire::tests::authenticated_pair();
            let deadline = Instant::now() + Duration::from_secs(5);
            let attempt = [19; 16];
            let mut start = start_for(elf, &[]);
            start.cuts = cuts;
            let opts = crate::lfm::proof::block_base_options_under(&BlockFormat::DEFAULT.zf);
            std::thread::scope(|scope| {
                let served = scope.spawn(|| {
                    serve_attempt(
                        &topology,
                        0,
                        &opts,
                        format,
                        &worker,
                        Incoming::OneShot(deadline),
                        Some(&dir.0),
                    )
                });
                coordinator
                    .send(deadline, attempt, Kind::Start, &start)
                    .unwrap();
                // The first reply must be Error. An InputRequest would be accepted here.
                let error = coordinator
                    .reader()
                    .receive(deadline, Some(attempt), &[Kind::InputRequest])
                    .unwrap_err();
                assert!(
                    error.to_string().contains("peer refused attempt:"),
                    "{error}"
                );
                assert!(error.to_string().contains(reason), "{error}");
                let error = served.join().unwrap().unwrap_err();
                assert!(error.to_string().contains(reason), "{error}");
            });
        }
    }

    #[test]
    #[ignore = "cluster tier: commit starts after all workers verify their inputs"]
    fn a_local_hit_waits_for_the_other_workers_before_starting_commit() {
        let listeners = [0, 1].map(|_| TcpListener::bind("127.0.0.1:0").unwrap());
        let [first, second] = listeners.each_ref().map(|l| l.local_addr().unwrap());
        let topology = Topology::parse(&format!(
            "coordinator 127.0.0.1:1\nworker {first} 0 {:064x}\nworker {second} 0 {:064x}\n\
             windows 2,3\ndeadlines-ms 6000 1000 1000",
            1, 2,
        ))
        .unwrap();
        let format = BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let dir = InputDir::new();
        let elf = b"ELF";
        dir.put(elf);
        let (first_ready, ready) = mpsc::channel();
        let (released, started) = mpsc::channel();
        let (allow_second, wait) = mpsc::channel();
        let load = |id: usize, input_dir: Option<&Path>, on_ready: &dyn Fn()| {
            let deadline = Instant::now() + topology.startup;
            let listener = &listeners[id];
            listener.set_nonblocking(true).unwrap();
            let token = topology.endpoints[id].token.as_ref().unwrap();
            let context = topology.context(id, &profile(&opts, &format)).unwrap();
            let mut listener = WorkerListener {
                listener: listener.try_clone().unwrap(),
                token,
                context,
                release: ReleaseFiles::default(),
                id,
                last_rejection: None,
            };
            let worker = listener.accept(deadline).unwrap();
            let mut reader = worker.reader();
            let (attempt, _, bytes) = reader.receive(deadline, None, &[Kind::Start]).unwrap();
            let start = wire::decode(&bytes).unwrap();
            let (received, _) = receive_inputs(
                &worker,
                &mut reader,
                Instant::now() + topology.commit,
                attempt,
                (&start, false),
                input_dir,
                Clock::default(),
            )
            .unwrap();
            assert_eq!(received.as_deref(), Some(elf.as_slice()));
            on_ready();
            wait_to_commit(&mut reader, deadline, attempt, topology.commit).unwrap()
        };
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let deadline = load(0, Some(&dir.0), &|| first_ready.send(()).unwrap());
                released.send(deadline).unwrap();
            });
            scope.spawn(move || {
                wait.recv_timeout(Duration::from_secs(6)).unwrap();
                load(1, None, &|| {});
            });
            let coordinator = scope.spawn(|| {
                Coordinator::start(
                    &topology,
                    ClusterGuest::OneShot(elf),
                    &[],
                    &opts,
                    &format,
                    &BlockOptions::production(),
                    ProofCompression::DEFAULT,
                    &mut |_| {},
                    false,
                    FIXED_OFF,
                )
                .map(|coordinator| coordinator.commit_deadline)
            });
            ready.recv_timeout(Duration::from_secs(6)).unwrap();
            assert_eq!(
                started.recv_timeout(topology.commit),
                Err(mpsc::RecvTimeoutError::Timeout)
            );
            allow_second.send(()).unwrap();
            let worker_deadline = started.recv_timeout(topology.startup).unwrap();
            assert!(worker_deadline >= coordinator.join().unwrap().unwrap());
        });
    }
    #[test]
    #[ignore = "cluster tier: range readers close before the commit deadline"]
    fn coordinator_error_closes_peers_before_joining_range_readers() {
        let (coordinator, worker) = wire::tests::authenticated_pair();
        let peers = [coordinator];
        let deadline = Instant::now() + Duration::from_secs(5);
        let attempt = [21; 16];
        let (reported, outcome) = mpsc::channel();
        let result: WireResult<()> = CloseOnDrop::scope(&peers, |scope| {
            scope.spawn(|| {
                let error = peers[0]
                    .reader()
                    .receive(deadline, Some(attempt), &[Kind::RangeCounts])
                    .unwrap_err();
                reported.send(error.kind()).unwrap();
            });
            Err(wire::invalid("coordinator preparation failed"))
        });
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("preparation failed")
        );
        assert_eq!(outcome.recv().unwrap(), io::ErrorKind::UnexpectedEof);
        assert_eq!(
            worker
                .reader()
                .receive(deadline, Some(attempt), &[Kind::Bind])
                .unwrap_err()
                .kind(),
            io::ErrorKind::UnexpectedEof
        );
    }
}

#[cfg(test)]
mod resident_transport_tests {
    use super::*;

    const TOKEN: Digest32 = [23; 32];
    const CONTEXT: Digest32 = [37; 32];
    const STARTUP: Duration = Duration::from_secs(5);

    fn listener() -> (SocketAddr, WorkerListener<'static>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();
        (
            address,
            WorkerListener {
                listener,
                token: &TOKEN,
                context: CONTEXT,
                release: ReleaseFiles::default(),
                id: 0,
                last_rejection: None,
            },
        )
    }

    fn coordinator(address: SocketAddr) -> Connection {
        let deadline = Instant::now() + Duration::from_secs(2);
        wire::authenticate(
            connect(address, deadline, deadline).unwrap(),
            deadline,
            &TOKEN,
            &CONTEXT,
            &ReleaseFiles::default(),
            true,
        )
        .unwrap()
    }

    fn offered(sessions: &ResidentSessions) -> Arc<Connection> {
        let state = sessions.state.lock().unwrap();
        let (state, _) = sessions
            .ready
            .wait_timeout_while(state, Duration::from_secs(2), |state| {
                state.pending.is_none() && state.failure.is_none()
            })
            .unwrap();
        assert!(
            state.pending.is_some(),
            "authenticated session was not offered"
        );
        drop(state);
        sessions.idle(None).unwrap()
    }

    /// A worker never met gets the whole startup limit, as does any worker when no local proof can
    /// take its place. One that answered is dialled for [`REFUSED_PATIENCE`] after its port
    /// refuses, then once an attempt; the first refusal's time stays until it answers again.
    #[test]
    fn a_refusing_port_is_waited_for_only_before_its_worker_first_answers() {
        let port = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = port.local_addr().unwrap();
        drop(port);
        let dial = |seen: Seen, limit: Duration, local_proof: bool| {
            let (t, deadline) = (Instant::now(), Instant::now() + limit);
            let made = connect(address, deadline, seen.refused_until(deadline, local_proof));
            let refused = made.unwrap_err().kind() == io::ErrorKind::ConnectionRefused;
            assert!(refused, "{seen:?}");
            t.elapsed()
        };
        let (short, long) = (Duration::from_millis(400), Duration::from_secs(60));
        let gone = Seen::Gone { since: 5 };
        assert!(dial(Seen::Never, short, true) >= short - Duration::from_millis(50));
        for seen in [Seen::Up, gone] {
            assert!(dial(seen, short, false) >= short - Duration::from_millis(50));
        }
        let up = dial(Seen::Up, long, true);
        assert!(up >= REFUSED_PATIENCE - Duration::from_millis(50) && up < 2 * REFUSED_PATIENCE);
        assert!(dial(gone, long, true) < REFUSED_PATIENCE / 2);

        // A worker never met that nobody answers for after a whole limit is gone as well.
        assert_eq!(Seen::Never.after(true, 9), Seen::Gone { since: 9 });
        for (code, nobody) in [
            (libc::ECONNREFUSED, true),
            (libc::EHOSTUNREACH, true),
            (libc::ENETUNREACH, true),
            (libc::ECONNRESET, false),
            (libc::ETIMEDOUT, false),
        ] {
            let error = io::Error::from_raw_os_error(code);
            assert_eq!(nobody_there(&error), nobody, "{error}");
        }
        assert_eq!(Seen::Up.after(true, 9), Seen::Gone { since: 9 });
        assert_eq!(gone.after(true, 9), gone);
        assert_eq!(gone.after(false, 9), Seen::Up);
        assert_eq!(
            worker_gone_line(0, 1_000, 63_500),
            "CLUSTER WORKER GONE W0 since_unix_ms=1000 for_s=62 PROVING LOCALLY"
        );
        assert_eq!(
            worker_refused_line(0, "LAMBDA_DESIGNB_KC_BUNDLE"),
            "CLUSTER WORKER REFUSED W0 why=LAMBDA_DESIGNB_KC_BUNDLE PROVING LOCALLY"
        );
        assert_eq!(
            worker_stalled_line(0, "job"),
            "CLUSTER WORKER STALLED W0 why=job PROVING LOCALLY"
        );
        assert_eq!(
            worker_failed_line(0, "out of memory"),
            "CLUSTER WORKER FAILED W0 PROVING LOCALLY: out of memory"
        );
    }

    /// A worker of another build is turned away as [`Error::ClusterRefused`], kept for the log
    /// line, and forgotten once a right one is accepted; a worker that hangs up in the handshake
    /// stays a lost connection, which is retried, with its own word.
    #[test]
    fn a_refused_worker_is_named_until_a_right_one_is_accepted() {
        let session = Session {
            guest: SessionGuest {
                elf: Vec::new(),
                program: Elf {
                    entry_point: 0,
                    data: Vec::new(),
                },
                digest: [0; 32],
            },
            peers: Default::default(),
            seen: Default::default(),
            away: Default::default(),
            keyed: false,
        };
        let (address, mut worker) = listener();
        let shake = |context: &Digest32| {
            let deadline = Instant::now() + Duration::from_secs(2);
            let stream = connect(address, deadline, deadline).unwrap();
            let none = ReleaseFiles::default();
            let made = wire::authenticate(stream, deadline, &TOKEN, context, &none, true);
            session.shook_hands(0, made.as_ref().err());
            made.err()
        };
        let word = || session.away.lock().unwrap().get(&0).cloned();
        std::thread::scope(|scope| {
            let served = scope.spawn(|| worker.accept(Instant::now() + STARTUP).map(|_| ()));
            let error = shake(&[38; 32]).expect("another build");
            assert!(matches!(
                peer_io(io_context(error, "worker 0 startup")),
                Error::ClusterRefused(message) if message.starts_with("cluster TCP: worker 0 ")
            ));
            assert_eq!(word(), Some(Away::Refused(wire::BUILD_OR_SETTINGS.into())));
            assert!(shake(&CONTEXT).is_none());
            assert_eq!(word(), None);
            // A stalled one's listener may answer for it: only a proved block clears it.
            session.passed_a_limit(Some(0), 1);
            session.shook_hands(0, None);
            assert!(session.stalled(0));
            session.all_back();
            assert!(!session.stalled(0));
            // So does one that reported a failure, but it keeps the whole limits.
            session.reported(Some(0), 1, "out of memory");
            session.shook_hands(0, None);
            assert_eq!(word(), Some(Away::Failed("out of memory".into())));
            assert!(!session.stalled(0));
            // Failed on one block and silent on the next: the second line says stalled, and the
            // one after that block gets the short limits. The other way round it says failed.
            session.passed_a_limit(Some(0), 1);
            assert_eq!(word(), Some(Away::Stalled("job")));
            assert!(session.stalled(0));
            session.reported(Some(0), 1, "out of memory");
            assert_eq!(word(), Some(Away::Failed("out of memory".into())));
            session.all_back();
            assert_eq!(word(), None);
            served.join().unwrap().unwrap();
        });
        let hung_up = TcpListener::bind("127.0.0.1:0").unwrap();
        std::thread::scope(|scope| {
            scope.spawn(|| drop(hung_up.accept().unwrap()));
            let deadline = Instant::now() + Duration::from_secs(2);
            let stream = connect(hung_up.local_addr().unwrap(), deadline, deadline).unwrap();
            let none = ReleaseFiles::default();
            let error = wire::authenticate(stream, deadline, &TOKEN, &CONTEXT, &none, true)
                .err()
                .unwrap();
            assert_eq!(refusal_word(&error).as_deref(), Some("closed-in-handshake"));
            assert!(matches!(peer_io(error), Error::ClusterTransport(_)));
        });
    }

    #[test]
    fn a_silent_connection_cannot_stall_resident_authentication_past_its_bound() {
        let (address, mut listener) = listener();
        let silent = TcpStream::connect(address).unwrap();
        let sessions = ResidentSessions::default();
        std::thread::scope(|scope| {
            let (_stop, stop) = mpsc::channel();
            let sessions = &sessions;
            scope.spawn(move || {
                listener
                    .listen(STARTUP, sessions, &stop, accept_stream)
                    .unwrap()
            });

            let started = Instant::now();
            let client = coordinator(address);
            let worker = offered(sessions);
            let deadline = Instant::now() + Duration::from_secs(1);
            client
                .write_frame(deadline, Kind::Job, [1; 16], &[1])
                .unwrap();
            assert_eq!(worker.reader().wait_for_job(STARTUP).unwrap().0, [1; 16]);
            assert!(started.elapsed() < SESSION_HANDSHAKE_TIMEOUT + Duration::from_millis(750));
            drop(silent);
        });
    }

    #[test]
    fn econnaborted_does_not_stop_the_resident_listener() {
        let (address, mut listener) = listener();
        let sessions = ResidentSessions::default();
        std::thread::scope(|scope| {
            let (_stop, stop) = mpsc::channel();
            let sessions = &sessions;
            scope.spawn(move || {
                let mut aborted = false;
                listener
                    .listen(STARTUP, sessions, &stop, |listener| {
                        if aborted {
                            accept_stream(listener)
                        } else {
                            aborted = true;
                            Err(io::Error::from_raw_os_error(libc::ECONNABORTED))
                        }
                    })
                    .unwrap();
            });
            let _client = coordinator(address);
            let _worker = offered(sessions);
            assert!(sessions.claim());
        });
    }

    #[test]
    fn an_authenticated_replacement_wakes_a_stalled_idle_session() {
        let (address, mut listener) = listener();
        let sessions = ResidentSessions::default();
        std::thread::scope(|scope| {
            let (_stop, stop) = mpsc::channel();
            let sessions = &sessions;
            scope.spawn(move || {
                listener
                    .listen(STARTUP, sessions, &stop, accept_stream)
                    .unwrap()
            });

            let _stalled_client = coordinator(address);
            let idle = offered(sessions);
            let (closed, observed) = mpsc::channel();
            scope.spawn(move || {
                let read = idle.reader().wait_for_job(STARTUP);
                let _ = closed.send(read.is_err());
            });

            let replacement = coordinator(address);
            assert!(observed.recv_timeout(Duration::from_secs(1)).unwrap());
            assert!(
                !sessions.claim(),
                "the superseded socket cannot claim a job"
            );
            let worker = offered(sessions);
            let deadline = Instant::now() + Duration::from_secs(1);
            replacement
                .write_frame(deadline, Kind::Job, [2; 16], &[2])
                .unwrap();
            let (attempt, _) = worker.reader().wait_for_job(STARTUP).unwrap();
            assert_eq!(attempt, [2; 16]);
            assert!(sessions.claim());
        });
    }

    /// A count pass whose range ends first stops at its next window, however
    /// long its guest would run: dropped unjoined (the range failed before it
    /// read the cuts), dropped while its range unwinds from a panic, and
    /// followed by a range whose build failed ([`range::cancel_on_failure`]).
    /// The scope joining the pass ends at once, so a resident worker is free
    /// for its next job, and a panic leaves the process.
    ///
    /// Mutation: `EarlyPass`'s drop or the build's guard no longer cancels
    /// (the pass runs on to the block's clock limit, and ends there instead).
    #[test]
    fn a_count_pass_stops_when_its_range_fails_panics_or_leaves_it() {
        use super::super::cut::{CutRule, Stop, endless, rule_cuts};
        let program = endless();
        let far = Instant::now() + Duration::from_secs(600);
        let ended = Mutex::new(Vec::new());
        let pass = |late: &range::LateCut| {
            let stopped = || late.cancelled();
            let stop = Stop::new(late.deadline(), &stopped);
            let placed = rule_cuts(&program, &[], 1 << 12, 1, &CutRule::Sum, &stop);
            if let Err(error) = &placed {
                ended.lock().unwrap().push(error.to_string());
            }
            placed
        };
        let start = Instant::now();
        for panics in [false, true] {
            let late = range::LateCut::new(far);
            let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                std::thread::scope(|scope| {
                    let early = EarlyPass::spawn(scope, &late, Clock::default(), pass);
                    assert!(!panics, "the range panicked");
                    drop(early);
                })
            }));
            assert_eq!(unwound.is_err(), panics);
        }
        let (source, own) = (range::LateCut::new(far), range::LateCut::new(far));
        std::thread::scope(|scope| {
            let early = EarlyPass::spawn(scope, &source, Clock::default(), pass);
            let follower = scope.spawn(|| early.follow(&own, |_| {}));
            let built = range::cancel_on_failure(Some(&own), || {
                std::thread::sleep(Duration::from_millis(100));
                Err::<(), _>(fail("the range failed"))
            });
            assert!(built.is_err());
            assert!(follower.join().unwrap().is_err());
        });
        assert!(start.elapsed() < Duration::from_secs(5));
        let ended = ended.into_inner().unwrap();
        assert_eq!(ended.len(), 3, "{ended:?}");
        assert!(
            ended.iter().all(|e| e.contains("was cancelled")),
            "{ended:?}"
        );
    }
}

#[cfg(all(test, feature = "cuda", feature = "test-security"))]
mod repeat_tests {
    use super::*;

    fn topology(windows: &str) -> Topology {
        let reserve = || TcpListener::bind("127.0.0.1:0").unwrap();
        let coordinator = reserve();
        let worker = reserve();
        Topology::parse(&format!(
            "coordinator {}\nworker {} 0 {:064x}\ndeadlines-ms 15000 60000 90000\n{windows}",
            coordinator.local_addr().unwrap(),
            worker.local_addr().unwrap(),
            1,
        ))
        .unwrap()
    }

    fn authenticate_worker(
        stream: TcpStream,
        deadline: Instant,
        topology: &Topology,
        opts: &ProofOptions,
        format: &BlockFormat,
    ) -> io::Result<Connection> {
        wire::authenticate(
            stream,
            deadline,
            topology.endpoints[0].token.as_ref().unwrap(),
            &topology.context(0, &profile(opts, format)).unwrap(),
            &ReleaseFiles::loaded().unwrap(),
            true,
        )
    }

    #[test]
    #[ignore = "GPU tier: a refused attempt stops the repeated worker"]
    fn refused_first_attempt_stops_worker() {
        let topology = topology("windows 2");
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        std::thread::scope(|scope| {
            let worker =
                scope.spawn(|| serve_attempts(&topology, 0, &opts, &format, 2.try_into().unwrap()));
            let deadline = Instant::now() + topology.startup;
            let address = topology.endpoints[0].address;
            let socket = authenticate_worker(
                connect(address, deadline, deadline).unwrap(),
                deadline,
                &topology,
                &opts,
                &format,
            )
            .unwrap();
            let queued = connect(address, deadline, deadline).unwrap();
            let attempt = [1; 16];
            let start = Start {
                cuts: vec![2],
                trace_seed: [0; 16],
                options: BlockOptions::production(),
                settings: vec![None; BUILD_SETTINGS.len()],
                elf_len: 0,
                input_len: 0,
                elf_hash: hash(&[]),
                input_hash: hash(&[]),
                fixed: FIXED_OFF,
            };
            socket.send(deadline, attempt, Kind::Start, &start).unwrap();
            let error = socket
                .reader()
                .receive(deadline, Some(attempt), &[Kind::Finish])
                .unwrap_err();
            assert!(
                error.to_string().contains("peer refused attempt: ")
                    && error.to_string().contains("exceeds cluster limits"),
                "{error}"
            );
            assert!(
                authenticate_worker(queued, deadline, &topology, &opts, &format).is_err(),
                "worker authenticated a second connection after refusing Start"
            );
            let error = worker.join().unwrap().unwrap_err();
            assert!(
                error.to_string().contains("exceeds cluster limits"),
                "{error}"
            );
        });
    }

    #[test]
    #[ignore = "GPU tier: an earlier attempt frame on a repeated worker"]
    fn repeated_worker_discards_an_earlier_attempt_frame() {
        let topology = topology("windows 2");
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let mut options = BlockOptions::production();
        options.window_log2 = Some(2);
        options.max_rows.cpu = 8;
        let elf = crate::test_utils::asm_elf_bytes("test_commit_split");
        let program = Elf::load(&elf).unwrap();
        let inputs = [1];
        let prove = |coordinator: &Coordinator<'_>| {
            let (proof, _) = prove_ranges_as(
                coordinator,
                &[2],
                &program,
                &elf,
                &inputs,
                4,
                &opts,
                &format,
                &options,
                &mut BlockStamps::default(),
                None,
            )
            .unwrap();
            let RangeOutcome::Levels(proof) = proof else {
                panic!("range levels");
            };
            assert!(proof.1.is_some(), "two leaves");
        };
        std::thread::scope(|scope| {
            let worker =
                scope.spawn(|| serve_attempts(&topology, 0, &opts, &format, 2.try_into().unwrap()));
            let first = Coordinator::start(
                &topology,
                ClusterGuest::OneShot(&elf),
                &inputs,
                &opts,
                &format,
                &options,
                ProofCompression::DEFAULT,
                &mut |_| {},
                true,
                FIXED_OFF,
            )
            .unwrap();
            prove(&first);
            let Coordinator {
                attempt: earlier,
                start,
                peers,
                ..
            } = first;
            drop(peers);

            let attempt = wire::random().unwrap();
            assert_ne!(attempt, earlier);
            let deadline = Instant::now() + topology.startup;
            let stream = connect(topology.endpoints[0].address, deadline, deadline).unwrap();
            let socket = authenticate_worker(stream, deadline, &topology, &opts, &format).unwrap();
            socket.send(deadline, attempt, Kind::Start, &start).unwrap();
            // The worker discards the earlier Assign while it waits for its
            // inputs, which the range reader sends with BeginCommit (the
            // deferred start every coordinator uses).
            socket.send(deadline, earlier, Kind::Assign, &0u8).unwrap();
            prove(&Coordinator {
                topology: &topology,
                attempt,
                start,
                peers: vec![socket],
                commit_deadline: Instant::now() + topology.commit,
                clock: Clock::default(),
                compression: ProofCompression::DEFAULT,
                finished: AtomicBool::new(false),
                resident: false,
                brief: Vec::new(),
            });
            worker.join().unwrap().unwrap();
        });
    }
}

#[cfg(all(test, not(feature = "cuda")))]
mod tests {
    use super::*;

    /// A group for [`EarlyBins`]' tests: its bins, and what each bin sent,
    /// in order. `_alive` counts the groups not yet dropped.
    struct FakeGroup {
        bins: usize,
        sent: Vec<usize>,
        _alive: Arc<()>,
    }

    impl FakeGroup {
        fn new(bins: usize, alive: &Arc<()>) -> Self {
            Self {
                bins,
                sent: Vec::new(),
                _alive: Arc::clone(alive),
            }
        }

        fn left(&self) -> bool {
            self.sent.len() < self.bins
        }

        fn step(&mut self) {
            self.sent.push(self.sent.len());
        }
    }

    /// ★ Bind comes while an early bin is on the card. The attempt thread
    /// takes Bind in its own wait, on its own deadline (main's, unchanged),
    /// then joins the bins: the join waits for that bin's boundary, and no
    /// later bin starts. Phase B runs the bins left on the attempt thread,
    /// and what each group sent is what one run without the early bins
    /// sends.
    #[test]
    fn a_bind_during_an_early_bin_waits_for_that_bins_boundary_only() {
        let rest = Duration::from_millis(40);
        let alive = Arc::new(());
        let groups = || {
            (0..3)
                .map(|_| FakeGroup::new(4, &alive))
                .collect::<Vec<_>>()
        };
        let mut reference = groups();
        for group in &mut reference {
            while group.left() {
                group.step();
            }
        }
        let (on_card_tx, on_card) = mpsc::channel();
        let (btx, bind) = mpsc::sync_channel::<WireResult<AlignedVec>>(1);
        let (mut early, waited) = std::thread::scope(|scope| {
            let bins = EarlyBins::start(scope, groups(), move |groups, stop| {
                let mut started = 0;
                for group in groups.iter_mut() {
                    while group.left() && !stop() {
                        started += 1;
                        if started == 6 {
                            // On the card when Bind comes: the bin runs until
                            // the stop is asked, then `rest` more.
                            on_card_tx.send(()).unwrap();
                            let since = Instant::now();
                            while !stop() && since.elapsed() < Duration::from_secs(30) {
                                std::thread::yield_now();
                            }
                            std::thread::sleep(rest);
                        }
                        group.step();
                    }
                }
            });
            // The coordinator seals once the sixth bin is on the card.
            scope.spawn(move || {
                on_card.recv().unwrap();
                btx.send(Ok(AlignedVec::new())).unwrap();
            });
            let deadline = Instant::now() + Duration::from_secs(30);
            bind.recv_timeout(wire::remaining(deadline).unwrap())
                .expect("Bind by its deadline")
                .expect("a Bind frame");
            bins.join().expect("the groups come back")
        });
        assert!(
            waited >= rest,
            "the join did not wait for the bin on the card: {waited:?}"
        );
        let ran: Vec<usize> = early.iter().map(|group| group.sent.len()).collect();
        assert_eq!(ran, [4, 2, 0], "a bin started after the stop");
        for group in &mut early {
            while group.left() {
                group.step();
            }
        }
        let sent = |groups: &[FakeGroup]| {
            groups
                .iter()
                .map(|group| group.sent.clone())
                .collect::<Vec<_>>()
        };
        assert_eq!(sent(&early), sent(&reference), "phase B moved a bin");
        drop((early, reference));
        assert_eq!(Arc::strong_count(&alive), 1, "a group outlived the test");
    }

    /// ★ The attempt fails while the early bins run (here Bind's wait times
    /// out; an Assign refusal or a cancellation leaves by the same `?`): the
    /// error path's drop stops the bins at their next boundary and joins the
    /// thread before the error leaves, and the groups go with it. A bins
    /// thread that panics fails the join, and nothing hangs.
    #[test]
    fn an_attempt_that_fails_during_the_early_bins_joins_them() {
        let alive = Arc::new(());
        let done = AtomicBool::new(false);
        let start = Instant::now();
        std::thread::scope(|scope| {
            let attempt = || -> Result<(), Error> {
                let groups = vec![FakeGroup::new(usize::MAX, &alive)];
                let bins = EarlyBins::start(scope, groups, |groups, stop| {
                    for group in groups.iter_mut() {
                        while group.left() && !stop() {
                            std::thread::sleep(Duration::from_millis(5));
                            group.step();
                        }
                    }
                    done.store(true, Ordering::SeqCst);
                });
                let (_btx, bind) = mpsc::sync_channel::<WireResult<AlignedVec>>(1);
                let deadline = Instant::now() + Duration::from_millis(50);
                bind.recv_timeout(wire::remaining(deadline).map_err(fail)?)
                    .map_err(fail)?
                    .map_err(fail)?;
                bins.join().map(drop)
            };
            assert!(attempt().is_err(), "no Bind by its deadline, no attempt");
            assert!(
                done.load(Ordering::SeqCst),
                "the bins thread outlived the failed attempt"
            );
            assert_eq!(
                Arc::strong_count(&alive),
                1,
                "the groups outlived the failed attempt"
            );
        });
        let joined = std::thread::scope(|scope| {
            EarlyBins::start(scope, vec![FakeGroup::new(1, &alive)], |_, _| {
                panic!("a test's panicking bin")
            })
            .join()
            .map(drop)
        });
        assert!(joined.is_err(), "a panicked bins thread joined as done");
        assert_eq!(Arc::strong_count(&alive), 1);
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "the failed attempt hung"
        );
    }

    #[test]
    fn peer_io_retries_only_kernel_timeouts() {
        // A worker's own report names it and is not a lost connection; a host that cannot be
        // reached is one.
        let (coordinator, worker) = wire::tests::authenticated_pair();
        report_error(&worker, [7; 16], &fail("out of\nmemory"));
        let error = coordinator
            .reader()
            .receive(
                Instant::now() + Duration::from_secs(2),
                Some([7; 16]),
                &[Kind::Leaf],
            )
            .unwrap_err();
        assert!(matches!(
            peer_io(worker_context(error, 0, "leaf")),
            Error::ClusterFailed(Some(0), message) if message.ends_with("out ofmemory")
        ));
        assert!(matches!(
            peer_io(io::Error::from_raw_os_error(libc::EHOSTUNREACH)),
            Error::ClusterTransport(_)
        ));
        let kernel_timeout = || io::Error::from_raw_os_error(libc::ETIMEDOUT);
        assert!(matches!(
            peer_io(kernel_timeout()),
            Error::ClusterTransport(_)
        ));
        assert!(matches!(
            peer_io(io_context(kernel_timeout(), "worker 0 startup")),
            Error::ClusterTransport(message) if message.starts_with("cluster TCP: worker 0 startup: ")
        ));

        let deadline = wire::remaining(Instant::now()).unwrap_err();
        assert!(matches!(
            peer_io(worker_context(deadline, 0, "startup")),
            Error::ClusterStalled(Some(0), _)
        ));
        let would_block = io::Error::from_raw_os_error(libc::EAGAIN);
        assert!(matches!(
            peer_io(io_context(would_block, "worker 0 startup")),
            Error::ClusterStalled(None, _)
        ));
    }

    /// The coordinator decodes a compact frame to the
    /// dense counts it encodes; an empty range must send empty dense counts,
    /// which no compact frame decodes to; any other range must send BITWISE
    /// counts.
    #[test]
    fn cluster_compact_counts_on_the_coordinator() {
        use crate::tables::bitwise::BitwiseHistogram;
        assert_eq!(COUNT_KINDS, [Kind::RangeCounts, Kind::CompactRangeCounts]);
        let refused = |kind, bytes: &AlignedVec, end| {
            let error = range_counts(kind, bytes, end).err().expect("refused");
            assert!(
                error.to_string().contains("invalid range counts"),
                "{error}"
            );
        };

        let mut dense = range::Counts {
            bitwise: vec![0; BitwiseHistogram::LEN],
            decode: vec![(1, 2)],
            keccak: 1,
            sha256: 2,
        };
        dense.bitwise[5] = 9;
        dense.bitwise[BitwiseHistogram::LEN - 1] = u64::MAX;
        let bytes = |value: &range::Counts| rkyv::to_bytes::<rkyv::rancor::Error>(value).unwrap();
        let compact = rkyv::to_bytes::<rkyv::rancor::Error>(&dense.compact().unwrap()).unwrap();
        let got = range_counts(Kind::CompactRangeCounts, &compact, 8).unwrap();
        assert_eq!(got.bitwise, dense.bitwise);
        assert_eq!(got.decode, dense.decode);
        assert_eq!(got.keccak, dense.keccak);
        assert_eq!(got.sha256, dense.sha256);
        let got = range_counts(Kind::RangeCounts, &bytes(&dense), 8).unwrap();
        assert_eq!(got.bitwise, dense.bitwise);

        let empty = bytes(&range::Counts::default());
        range_counts(Kind::RangeCounts, &empty, 0).unwrap();
        refused(Kind::RangeCounts, &empty, 8);
        let zeros = range::Counts {
            bitwise: vec![0; BitwiseHistogram::LEN],
            ..Default::default()
        }
        .compact()
        .unwrap();
        let zeros = rkyv::to_bytes::<rkyv::rancor::Error>(&zeros).unwrap();
        refused(Kind::CompactRangeCounts, &zeros, 0);
        assert!(range_counts(Kind::CompactRangeCounts, &zeros, 8).is_ok());
        // A frame decoded as the other kind is refused.
        assert!(range_counts(Kind::RangeCounts, &compact, 8).is_err());
        assert!(range_counts(Kind::CompactRangeCounts, &empty, 0).is_err());
    }

    #[test]
    fn the_worker_leaf_shape_cap_holds_at_its_bounds() {
        // Twice the honest bound, 2 * (30 + 4 * groups) tables, up to 140.
        for (groups, cap) in [(1, 68), (5, 100), (8, 124), (10, 140), (11, 140), (30, 140)] {
            assert_eq!(max_worker_leaf_tables(groups), cap, "{groups} groups");
            assert!(within_worker_leaf_cap(cap, groups), "{groups} groups");
            assert!(!within_worker_leaf_cap(cap + 1, groups), "{groups} groups");
        }
        // The ceiling holds whatever group count a worker's receipt states.
        for groups in [30, 1024, usize::MAX] {
            assert!(within_worker_leaf_cap(140, groups), "{groups} groups");
            assert!(!within_worker_leaf_cap(141, groups), "{groups} groups");
        }
        // Every measured honest leaf is within the cap, with twice its tables.
        for (tables, groups) in [(44, 5), (50, 5), (59, 10), (51, 8), (29, 1)] {
            assert!(
                within_worker_leaf_cap(2 * tables, groups),
                "{tables}/{groups}"
            );
        }
    }

    /// The leaf build reuses one four-thread host pool across callers
    /// and after a build panics.
    ///
    /// Mutation: a pool built per call (as before, without
    /// `use_current_thread`) starts a thread per call and the count grows.
    #[cfg(feature = "parallel")]
    #[test]
    fn the_early_leaf_host_lane_is_one_pool_for_the_process() {
        let lane = || {
            build_beside_openings(None, || Ok(rayon::current_num_threads()))
                .expect("the lane runs the build")
        };
        let widths = build_beside_openings(None, || {
            Ok(rayon::broadcast(|_| rayon::current_num_threads()))
        })
        .expect("each lane thread runs");
        assert_eq!(widths, [LEAF_LANE_THREADS; LEAF_LANE_THREADS]);
        let started = HOST_LANE_THREADS.load(Ordering::Relaxed);
        assert_eq!(started, LEAF_LANE_THREADS as u64);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for _ in 0..64 {
                        assert_eq!(lane(), LEAF_LANE_THREADS);
                    }
                });
            }
        });
        let panicked = std::panic::catch_unwind(|| {
            build_beside_openings(None, || -> Result<(), Error> { panic!("a build panics") })
        });
        assert!(panicked.is_err());
        assert_eq!(lane(), LEAF_LANE_THREADS);
        assert_eq!(HOST_LANE_THREADS.load(Ordering::Relaxed), started);
    }

    /// The plan seal Bind and every leaf reply carry is one node of the
    /// build's hash (40 bytes under `blake2b-320`, its tail hash output) and
    /// survives the wire whole: a seal that differs in its last byte, or a plan
    /// whose root or answer differs in its last byte or coordinate, is another
    /// plan, and a leaf reply under it is refused.
    #[test]
    fn a_plan_seal_is_one_node_and_its_last_byte_is_checked() {
        const NODE: usize = multilinear::whir_hash::WHIR_DIGEST_BYTES;
        let answer = FieldElement::<E>::from(7u64);
        let plan = || SealedPlan::<E> {
            statement: vec![vec![1, 2, 3]],
            groups: vec![Committed {
                roots: vec![[5; NODE]],
                answers: vec![answer, answer],
                prepared_roots: Vec::new(),
                local_digests: vec![[6; NODE]],
            }],
            derived: Vec::new(),
        };
        let seal: PlanSeal = plan().digest();
        assert_eq!(seal.len(), NODE);
        #[cfg(feature = "blake2b-320")]
        assert_ne!(seal[32..], [0u8; 8], "the seal's tail is hash output");
        let reply = LeafPieceReply::new(seal, 0, &[]);
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&reply).unwrap();
        let back: LeafPieceReply = wire::decode(&bytes).unwrap();
        assert_eq!(back.plan, seal, "the whole seal crosses the wire");
        let mut moved = plan();
        moved.groups[0].roots[0][NODE - 1] ^= 1;
        assert_ne!(moved.digest(), seal, "a root's last byte");
        let mut moved = plan();
        let mut coords = *moved.groups[0].answers[1].value();
        let last = coords.len() - 1;
        coords[last] += FieldElement::<math::field::goldilocks::GoldilocksField>::one();
        moved.groups[0].answers[1] = FieldElement::<E>::new(coords);
        assert_ne!(moved.digest(), seal, "an answer's last coordinate");
        let mut other = seal;
        other[NODE - 1] ^= 1;
        let mut replies = vec![None; 1];
        assert!(take_leaf_reply(&mut replies, &[0], &seal, 0, other, ()).is_err());
        assert!(take_leaf_reply(&mut replies, &[0], &seal, 0, seal, ()).is_ok());
    }

    #[test]
    fn a_worker_leaf_is_refused_unless_once_from_an_owner_for_the_bound_plan() {
        // Three workers and the coordinator (machine 3); worker 1 owns no leaf.
        let owners = [3, 0, 2];
        let bound = [7; multilinear::whir_hash::WHIR_DIGEST_BYTES];
        let refused = |replies: &mut [Option<u32>], id, plan, reply| {
            let before = replies.to_vec();
            let error = take_leaf_reply(replies, &owners, &bound, id, plan, reply).unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("unexpected, duplicate or stale worker leaf"),
                "{error}"
            );
            assert_eq!(replies, &before[..], "a refused leaf was kept");
        };
        let mut replies = vec![None; 3];
        take_leaf_reply(&mut replies, &owners, &bound, 0, bound, 10).unwrap();
        // Stale: another attempt's plan.
        refused(
            &mut replies,
            2,
            [8; multilinear::whir_hash::WHIR_DIGEST_BYTES],
            12,
        );
        // Duplicate: a second leaf from worker 0.
        refused(&mut replies, 0, bound, 11);
        // Unexpected: worker 1 owns no leaf.
        refused(&mut replies, 1, bound, 13);
        // Unexpected: a reply in the coordinator's own name, and past the peers.
        refused(&mut replies, 3, bound, 14);
        refused(&mut replies, 9, bound, 15);
        take_leaf_reply(&mut replies, &owners, &bound, 2, bound, 12).unwrap();
        assert_eq!(replies, [Some(10), None, Some(12)]);
    }

    #[test]
    fn a_missing_worker_leaf_is_refused_and_leaves_keep_leaf_order() {
        let owners = [3, 0, 2];
        let mut replies = vec![Some(10), None, None];
        let error = leaves_in_order(&owners, 0, 30, &mut replies, |_, r| Ok(r)).unwrap_err();
        assert!(
            error.to_string().contains("missing worker 2 leaf"),
            "{error}"
        );
        let mut replies = vec![Some(10), None, Some(12)];
        let leaves = leaves_in_order(&owners, 0, 30, &mut replies, |_, r| Ok(r)).unwrap();
        assert_eq!(leaves, [30, 10, 12]);
        assert_eq!(replies, [None, None, None], "every reply is taken once");
        let mut replies = vec![Some(10), None, Some(12)];
        let error = leaves_in_order(&[3, 0, 9], 0, 30, &mut replies, |_, r| Ok(r)).unwrap_err();
        assert!(
            error.to_string().contains("missing worker 9 leaf"),
            "{error}"
        );
    }

    #[test]
    fn cluster_host_rejects_invalid_start_before_execution() {
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let elf_path = crate::test_utils::asm_elf_path("test_commit_split");
        let elf_len = elf_path.metadata().unwrap().len() as usize;
        for (window, elf_len, want) in [
            (63, 1, "window_log2 exceeds worker limits"),
            (BLOCK_WINDOW_LOG2, ELF_LIMIT + 1, "exceeds cluster limits"),
            (BLOCK_WINDOW_LOG2, elf_len, "input digests disagree"),
        ] {
            let reserve = || TcpListener::bind("127.0.0.1:0").unwrap();
            let coordinator = reserve();
            let worker = reserve();
            let topology = Topology::parse(&format!(
                "coordinator {}\nworker {} 0 {}\ndeadlines-ms 2000 2000 2000\nwindows 2",
                coordinator.local_addr().unwrap(),
                worker.local_addr().unwrap(),
                "ab".repeat(32),
            ))
            .unwrap();
            drop(worker);
            std::thread::scope(|scope| {
                let worker = scope.spawn(|| serve(&topology, 0, &opts, &format));
                let deadline = Instant::now() + topology.startup;
                let endpoint = &topology.endpoints[0];
                let socket = wire::authenticate(
                    connect(endpoint.address, deadline, deadline).unwrap(),
                    deadline,
                    endpoint.token.as_ref().unwrap(),
                    &topology.context(0, &profile(&opts, &format)).unwrap(),
                    &ReleaseFiles::loaded().unwrap(),
                    true,
                )
                .unwrap();
                let attempt = [7; 16];
                let start = Start {
                    cuts: vec![2],
                    trace_seed: [0; 16],
                    options: BlockOptions {
                        window_log2: Some(window),
                        ..BlockOptions::production()
                    },
                    settings: vec![None; BUILD_SETTINGS.len()],
                    elf_len,
                    input_len: 0,
                    elf_hash: [0; 32],
                    input_hash: hash(&[]),
                    fixed: FIXED_OFF,
                };
                socket.send(deadline, attempt, Kind::Start, &start).unwrap();
                let error = if want == "input digests disagree" {
                    let elf = crate::test_utils::asm_elf_bytes("test_commit_split");
                    send_requested_inputs(&socket, (deadline, deadline), attempt, Some(&elf), &[])
                        .unwrap_err()
                } else {
                    socket
                        .reader()
                        .receive(deadline, Some(attempt), &[Kind::InputRequest])
                        .unwrap_err()
                };
                assert!(
                    error.to_string().contains("peer refused attempt:"),
                    "{error}"
                );
                assert!(error.to_string().contains(want), "{error}");
                let error = worker.join().unwrap().unwrap_err();
                assert!(error.to_string().contains(want), "{error}");
            });
        }
    }

    /// The wait for a repeated worker's later attempts: the topology's
    /// `next-attempt-ms`, else [`NEXT_ATTEMPT_WAIT`]; a zero, an out-of-range
    /// or a second value is refused.
    #[test]
    fn the_next_attempt_wait_is_the_topologys_or_the_default() {
        let text = |extra: &str| {
            format!(
                "coordinator 127.0.0.1:1\nworker 127.0.0.1:2 0 {}\nwindows 2\n{extra}",
                "ab".repeat(32)
            )
        };
        let topology = Topology::parse(&text("")).unwrap();
        assert_eq!(topology.next_attempt, NEXT_ATTEMPT_WAIT);
        assert_eq!(topology.startup, Duration::from_secs(5));
        assert!(NEXT_ATTEMPT_WAIT >= Duration::from_secs(300));
        let topology = Topology::parse(&text("next-attempt-ms 120000\n")).unwrap();
        assert_eq!(topology.next_attempt, Duration::from_secs(120));
        for bad in [
            "next-attempt-ms 0\n",
            "next-attempt-ms 3600001\n",
            "next-attempt-ms x\n",
            "next-attempt-ms 1000\nnext-attempt-ms 1000\n",
        ] {
            assert!(Topology::parse(&text(bad)).is_err(), "{bad:?}");
        }
    }

    /// ★ A worker serving two attempts serves the second when the
    /// coordinator starts it well after the worker's startup limit, as it
    /// does after proving the join and checking its file: both range files
    /// check and the worker ends cleanly.
    ///
    /// Mutation: the worker waits only startup for the second attempt, gives
    /// up before it is dialed, and the second proof fails.
    #[test]
    #[cfg_attr(
        feature = "canon-tiers",
        ignore = "proves two range files: these builds prove one only with their release files"
    )]
    fn a_repeated_worker_serves_an_attempt_started_after_its_startup_limit() {
        let reserve = || TcpListener::bind("127.0.0.1:0").unwrap();
        let sockets = [reserve(), reserve()];
        let [coordinator, worker] = sockets
            .each_ref()
            .map(|socket| socket.local_addr().unwrap());
        let topology = Topology::parse(&format!(
            // Startup is what this test is about (3 s, waited past below); the
            // commit and opening limits only need to outlast a slow runner.
            "coordinator {coordinator}\nworker {worker} 0 {}\ndeadlines-ms 3000 300000 300000\n\
             windows 2",
            "ab".repeat(32),
        ))
        .unwrap();
        drop(sockets);
        let elf = crate::test_utils::asm_elf_bytes("test_commit_split");
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let mut options = BlockOptions::production();
        options.max_rows = crate::MaxRowsConfig::small();
        options.window_log2 = Some(2);
        options.max_rows.cpu = 8;
        options.drop_streamed_ops = true;
        // Longer than startup: the coordinator's work between two runs.
        let between = 2 * topology.startup + Duration::from_secs(1);
        std::thread::scope(|scope| {
            let worker =
                scope.spawn(|| serve_attempts(&topology, 0, &opts, &format, 2.try_into().unwrap()));
            let prove = || {
                cluster_levels::prove_cluster_block_compression_unchecked(
                    &elf,
                    &[],
                    &options,
                    &topology,
                    ProofCompression::DEFAULT,
                    false,
                )
                .and_then(|shipment| cluster_levels::check_shipment(shipment, None))
            };
            prove().expect("the first attempt proves");
            std::thread::sleep(between);
            let second = prove();
            let served = worker.join().unwrap();
            second.expect("the second attempt, after the wait, proves");
            served.expect("the worker served both attempts");
        });
    }
}
