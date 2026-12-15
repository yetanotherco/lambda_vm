//! TCP range attempts over one-shot connections or resident worker sessions.
//! Deploy the same executable and proof settings to every host on a private
//! network. Topology tokens authenticate peers and frames. The link carries
//! proof frames and any streamed inputs in plaintext.

use super::stages::Clock;
use super::wire::{self, Attempt, Connection, Digest32, Kind, Reader};
use super::{super::*, Owned, Plan, range};
use crate::lfm::{
    block_node::BlockLayout,
    cluster_levels::{self, BuiltJoin, LeafArena, LeafMap, LeafPrebuild},
    last_level::{LastLevel, ProofCompression},
    levels::level_rounds,
    merkle_cap::CapMux,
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
}

impl Session {
    pub(crate) fn new(elf: Vec<u8>) -> Result<Self, Error> {
        let guest = SessionGuest::new(elf)?;
        lock_block_pool();
        Ok(Self {
            guest,
            peers: Mutex::new(Vec::new()),
        })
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
}

#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct JobStart {
    cuts: Vec<usize>,
    trace_seed: [u8; 16],
    options: BlockOptions,
    settings: Vec<Option<String>>,
    input_len: usize,
    input_hash: Digest32,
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

/// How long the coordinator waits for the worker's split-join receipts
/// (from the end of the leaf relay) or opened groups before it proves the
/// worker's groups itself: on the 160-bit pair the worker's groups arrive by
/// +1.64 s of a 1.78 s join (B, 12-15), so a stalled but connected worker
/// costs at most this, not a block.
const JOIN_PEER_WAIT: Duration = Duration::from_secs(3);

/// How long the worker waits for the coordinator's side of a split join (its
/// OpenedAll going out, the coordinator's receipts) before it abstains. The
/// coordinator always sends its receipts in a split attempt (empty when it
/// does not exchange), so this bounds only a coordinator that stalled.
const JOIN_WORKER_WAIT: Duration = Duration::from_secs(10);

/// The worker abstains from a split join (the coordinator proves the join
/// alone) when the host has less memory available than this, in KiB: its
/// share fills the whole join beside its leaf (+3.6 GB of peak resident set
/// on the 160-bit B join, 31.6 GB against 28.0), and a worker killed for
/// memory is gone for the blocks after it.
const JOIN_SHARE_MIN_AVAILABLE_KIB: u64 = 8 << 20;

/// This process's peak resident set since its last reset and the host's
/// available memory, in KiB (Linux; `None` elsewhere).
fn memory_kib() -> (Option<u64>, Option<u64>) {
    let field = |path: &str, key: &str| -> Option<u64> {
        std::fs::read_to_string(path)
            .ok()?
            .lines()
            .find_map(|line| line.strip_prefix(key))?
            .split_whitespace()
            .next()?
            .parse()
            .ok()
    };
    (
        field("/proc/self/status", "VmHWM:"),
        field("/proc/meminfo", "MemAvailable:"),
    )
}

/// The groups the pair's worker proves in a split join of `groups` groups
/// ([`crate::lfm::wlfm::split_worker_groups`]); under the test fault
/// `join-one-group` (both hosts, the first split attempt of each process),
/// none: the coordinator proves the join alone, as for a one-group join.
fn worker_groups(groups: usize) -> Vec<usize> {
    #[cfg(any(test, feature = "test-faults"))]
    {
        static FIRED: AtomicBool = AtomicBool::new(false);
        if fault_is("join-one-group") && !FIRED.swap(true, Ordering::SeqCst) {
            eprintln!("CLUSTER TEST: this split join is one group's");
            return Vec::new();
        }
    }
    crate::lfm::wlfm::split_worker_groups(groups)
}

/// The coordinator's start of a split join (design D-160-JOIN-SPLIT: the
/// pair's compression-1 final join is proved by both hosts, the worker's
/// groups by [`crate::lfm::wlfm::split_worker_groups`]): the final
/// compression and the coordinator leaf's artifacts (the worker builds the
/// whole join from both leaves and proves its groups).
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct JoinStartMsg {
    plan: PlanSeal,
    compression: u8,
    artifacts: LeafArtifacts,
}

/// One side's receipts of a split join, by canonical group. A worker that
/// cannot prove its share sends none.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct JoinReceiptsMsg {
    plan: PlanSeal,
    receipts: Vec<(u32, Committed<E>)>,
}

/// The worker's opened groups of a split join, under the front's seal. A
/// worker that cannot open its share sends none.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct JoinPartsMsg {
    plan: PlanSeal,
    seal: PlanSeal,
    parts: Vec<(u32, Parts)>,
}

/// What the coordinator's leaf hands the worker for a split join, in the
/// order produced.
enum JoinOut {
    Start(Box<JoinStartMsg>),
    Piece(usize, Vec<crate::lfm::LfmWord>),
}

/// The coordinator's end of a split join: it reads the worker's frames only
/// once the leaf relay and Finish are done (`go`), and assembles.
///
/// Every split attempt sends the worker exactly one JoinReceipts: ours, or an
/// empty one when the coordinator did not exchange (a one-group join, a join
/// that failed first), sent when this end is dropped, so the worker's reader
/// always ends. A read that fails (a timeout can leave a frame half read)
/// marks the session not finished: it is dialled again, never reused.
struct CoordinatorSplit<'a> {
    peer: &'a Connection,
    attempt: Attempt,
    plan: PlanSeal,
    go: mpsc::Receiver<()>,
    clock: Clock,
    /// The coordinator's [`Coordinator::finished`].
    finished: &'a AtomicBool,
    /// The coordinator's [`Coordinator::split_drain`]: the worker's Finish is
    /// still to be read (cleared when a reply read here was that Finish).
    drain: &'a AtomicBool,
    receipts_sent: bool,
}

impl CoordinatorSplit<'_> {
    /// One frame of `kinds` (or the worker's Finish) from the worker; any
    /// error leaves the session unusable for the next job.
    fn read(&self, kinds: &[Kind]) -> Result<(Kind, AlignedVec), String> {
        let mut admitted = kinds.to_vec();
        admitted.push(Kind::Finish);
        let read = self.peer.reader().receive(
            Instant::now() + JOIN_PEER_WAIT,
            Some(self.attempt),
            &admitted,
        );
        match read {
            Ok((_, kind, bytes)) => {
                if kind == Kind::Finish {
                    self.drain.store(false, Ordering::Relaxed);
                }
                Ok((kind, bytes))
            }
            Err(error) => {
                self.finished.store(false, Ordering::Relaxed);
                Err(error.to_string())
            }
        }
    }

    fn send_receipts(&mut self, receipts: Vec<(u32, Committed<E>)>) -> Result<(), String> {
        self.receipts_sent = true;
        let msg = JoinReceiptsMsg {
            plan: self.plan,
            receipts,
        };
        self.peer
            .send_sized_marked(
                Instant::now() + JOIN_PEER_WAIT,
                self.attempt,
                Kind::JoinReceipts,
                &msg,
                Some((self.clock, &"join-receipts")),
            )
            .map(|_| ())
            .map_err(|e| {
                self.finished.store(false, Ordering::Relaxed);
                e.to_string()
            })
    }
}

impl Drop for CoordinatorSplit<'_> {
    fn drop(&mut self) {
        // After Finish (the worker's reader takes receipts only then); a
        // relay that ended without Finish ended the attempt.
        if !self.receipts_sent && self.go.recv().is_ok() {
            let sent = self.send_receipts(Vec::new());
            self.clock.mark_with(
                "join-receipts-empty-sent",
                format_args!(" ok={}", sent.is_ok()),
            );
        }
    }
}

impl crate::lfm::wlfm::GroupExchange for CoordinatorSplit<'_> {
    fn own(&self, groups: usize) -> Vec<usize> {
        let worker = worker_groups(groups);
        (0..groups).filter(|g| !worker.contains(g)).collect()
    }

    fn assembles(&self) -> bool {
        true
    }

    fn receipts(
        &mut self,
        own: &[(usize, Committed<E>)],
    ) -> Result<Vec<(usize, Committed<E>)>, String> {
        self.go
            .recv()
            .map_err(|_| "the leaf relay ended without Finish")?;
        self.send_receipts(own.iter().map(|(g, r)| (*g as u32, r.clone())).collect())?;
        // A worker that does not share the join sends its Finish instead:
        // read whole, so the session's stream stays in step.
        let (kind, bytes) = self.read(&[Kind::JoinReceipts])?;
        if kind == Kind::Finish {
            return Err("the worker finished without its share of the join".into());
        }
        self.clock.mark("join-receipts-received-W0");
        let reply: JoinReceiptsMsg = wire::decode(&bytes).map_err(|e| e.to_string())?;
        if reply.plan != self.plan {
            return Err("the worker's receipts are for another plan".into());
        }
        Ok(reply
            .receipts
            .into_iter()
            .map(|(g, r)| (g as usize, r))
            .collect())
    }

    fn send_parts(
        &mut self,
        _seal: &multilinear::whir_commit::Commitment,
        _own: crate::lfm::wlfm::OpenedGroups,
    ) -> Result<(), String> {
        Err("the coordinator sends no parts".into())
    }

    fn peer_parts(
        &mut self,
        seal: &multilinear::whir_commit::Commitment,
    ) -> Result<crate::lfm::wlfm::OpenedGroups, String> {
        let (kind, bytes) = self.read(&[Kind::JoinParts])?;
        if kind == Kind::Finish {
            return Err("the worker finished without its opened groups".into());
        }
        self.clock.mark_with(
            "join-parts-received-W0",
            format_args!(" bytes={}", bytes.len()),
        );
        let reply: JoinPartsMsg = wire::decode(&bytes).map_err(|e| e.to_string())?;
        if reply.plan != self.plan || reply.seal != *seal {
            return Err("the worker's parts are under another plan or front".into());
        }
        Ok(reply
            .parts
            .into_iter()
            .map(|(g, p)| (g as usize, p))
            .collect())
    }
}

/// The worker's end of a split join: its receipts go once its OpenedAll has
/// (`opened_all`), the coordinator's arrive through the attempt's reader.
struct WorkerSplit<'a> {
    socket: &'a Connection,
    attempt: Attempt,
    plan: PlanSeal,
    opened_all: mpsc::Receiver<()>,
    peer: mpsc::Receiver<JoinReceiptsMsg>,
    clock: Clock,
    receipts_sent: bool,
    parts_sent: bool,
}

impl WorkerSplit<'_> {
    /// A share that failed sends what the coordinator waits for next, empty:
    /// the coordinator then proves the worker's groups at once.
    fn abstain(&mut self) {
        let deadline = Instant::now() + JOIN_WORKER_WAIT;
        let sent = if !self.receipts_sent {
            if self.opened_all.recv_timeout(JOIN_WORKER_WAIT).is_err() {
                return;
            }
            self.socket.send(
                deadline,
                self.attempt,
                Kind::JoinReceipts,
                &JoinReceiptsMsg {
                    plan: self.plan,
                    receipts: Vec::new(),
                },
            )
        } else if !self.parts_sent {
            self.socket.send(
                deadline,
                self.attempt,
                Kind::JoinParts,
                &JoinPartsMsg {
                    plan: self.plan,
                    seal: self.plan,
                    parts: Vec::new(),
                },
            )
        } else {
            return;
        };
        if let Err(error) = sent {
            eprintln!("CLUSTER TCP: the split join's abstention was not sent: {error}");
        }
    }
}

impl crate::lfm::wlfm::GroupExchange for WorkerSplit<'_> {
    fn own(&self, groups: usize) -> Vec<usize> {
        worker_groups(groups)
    }

    fn assembles(&self) -> bool {
        false
    }

    fn receipts(
        &mut self,
        own: &[(usize, Committed<E>)],
    ) -> Result<Vec<(usize, Committed<E>)>, String> {
        self.opened_all
            .recv_timeout(JOIN_WORKER_WAIT)
            .map_err(|_| "the leaf's OpenedAll was not sent")?;
        let deadline = Instant::now() + JOIN_WORKER_WAIT;
        let msg = JoinReceiptsMsg {
            plan: self.plan,
            receipts: own.iter().map(|(g, r)| (*g as u32, r.clone())).collect(),
        };
        self.socket
            .send_sized_marked(
                deadline,
                self.attempt,
                Kind::JoinReceipts,
                &msg,
                Some((self.clock, &"join-receipts")),
            )
            .map_err(|e| e.to_string())?;
        self.receipts_sent = true;
        let reply = self
            .peer
            .recv_timeout(JOIN_WORKER_WAIT)
            .map_err(|_| "no receipts from the coordinator")?;
        self.clock.mark("join-receipts-received-C");
        if reply.plan != self.plan {
            return Err("the coordinator's receipts are for another plan".into());
        }
        Ok(reply
            .receipts
            .into_iter()
            .map(|(g, r)| (g as usize, r))
            .collect())
    }

    fn send_parts(
        &mut self,
        seal: &multilinear::whir_commit::Commitment,
        own: crate::lfm::wlfm::OpenedGroups,
    ) -> Result<(), String> {
        let msg = JoinPartsMsg {
            plan: self.plan,
            seal: *seal,
            parts: own.into_iter().map(|(g, p)| (g as u32, p)).collect(),
        };
        self.socket
            .send_sized_marked(
                Instant::now() + JOIN_WORKER_WAIT,
                self.attempt,
                Kind::JoinParts,
                &msg,
                Some((self.clock, &"join-parts")),
            )
            .map_err(|e| e.to_string())?;
        self.parts_sent = true;
        Ok(())
    }

    fn peer_parts(
        &mut self,
        _seal: &multilinear::whir_commit::Commitment,
    ) -> Result<crate::lfm::wlfm::OpenedGroups, String> {
        Err("the worker assembles nothing".into())
    }
}

fn fail(error: impl std::fmt::Display) -> Error {
    Error::Prover(format!("cluster TCP: {error}"))
}

fn peer_io(error: io::Error) -> Error {
    use io::ErrorKind::{
        BrokenPipe, ConnectionAborted, ConnectionRefused, ConnectionReset, NotConnected,
        UnexpectedEof,
    };
    let socket_error = error
        .get_ref()
        .and_then(|inner| inner.downcast_ref::<IoContext>())
        .map_or(&error, |context| &context.error);
    if socket_error.raw_os_error() == Some(libc::ETIMEDOUT)
        || matches!(
            socket_error.kind(),
            BrokenPipe
                | ConnectionAborted
                | ConnectionRefused
                | ConnectionReset
                | NotConnected
                | UnexpectedEof
        )
    {
        Error::ClusterTransport(format!("cluster TCP: {error}"))
    } else {
        fail(error)
    }
}

#[derive(Debug)]
struct IoContext {
    context: String,
    error: io::Error,
}

impl std::fmt::Display for IoContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.context, self.error)
    }
}

impl std::error::Error for IoContext {}

fn io_context(error: io::Error, context: impl std::fmt::Display) -> io::Error {
    io::Error::new(
        error.kind(),
        IoContext {
            context: context.to_string(),
            error,
        },
    )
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

fn connect(address: SocketAddr, deadline: Instant) -> WireResult<TcpStream> {
    let mut left = wire::remaining(deadline)?;
    loop {
        match TcpStream::connect_timeout(&address, left) {
            Ok(stream) => return Ok(stream),
            Err(e) if e.kind() == io::ErrorKind::ConnectionRefused => {
                let Ok(wait) = wire::remaining(deadline) else {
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
                                let socket = wire::authenticate(
                                    connect(endpoint.address, deadline)?,
                                    deadline,
                                    endpoint.token.as_ref().unwrap(),
                                    &context,
                                    true,
                                )?;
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
                        let request = send_requested_inputs(
                            &socket,
                            Instant::now() + topology.commit,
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
                    run().map_err(|error| io_context(error, format_args!("worker {id} startup")))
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
    /// The attempt split its join with the worker, whose Finish then comes
    /// after its share and is read once the attempt's levels are proved
    /// ([`drain_split_finish`]).
    split_drain: AtomicBool,
    resident: bool,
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
    ) -> Result<Self, Error> {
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
        };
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
            split_drain: AtomicBool::new(false),
            resident: session.is_some(),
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
                let mut remaining = self.peers.len();
                while remaining > 0 {
                    let (id, event) = rx.recv_timeout(wire::remaining(deadline)?).map_err(|e| {
                        wire::invalid(format!(
                            "{} deadline or disconnected readers: {e}",
                            self.name
                        ))
                    })?;
                    match event {
                        Event::Frame(frame, kind, bytes) => admit(id, frame, kind, &bytes)
                            .map_err(|e| {
                                wire::invalid(format!("worker {id} {}: {e}", self.name))
                            })?,
                        Event::Done => remaining -= 1,
                        Event::Failed(e) => {
                            return Err(io_context(e, format_args!("worker {id} {}", self.name)));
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
fn prove_as<'a>(
    coordinator: &Coordinator<'_>,
    plan: Plan,
    laid: Laid,
    program: BlockProgram<'_>,
    opts: &ProofOptions,
    format: &BlockFormat,
    stamps: &mut BlockStamps,
    own_commits: impl FnOnce() -> Result<Owned<'a>, Error>,
) -> Result<RangeLevels, Error> {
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
    let mut settled = Vec::with_capacity(prepared.len());
    for p in &prepared {
        settled.push(multilinear_block::BlockPreparedCheck {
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
    let (map, owners) = LeafMap::from_owners(&plan.owners, peers.len() + 1).map_err(fail)?;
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
    Ok((
        statement.to_owned(),
        map,
        proof,
        points,
        join_level,
        wrap_plan,
    ))
}

/// A split attempt's last read of a resident worker ([`Coordinator::split_drain`]):
/// what the worker sent that the join did not read (an abstention, replies
/// after the coordinator stopped waiting), up to its Finish. A worker whose
/// Finish does not come leaves the session unusable: it is dialled again for
/// the next job. Its Finish follows its share, so it is in by now on a
/// healthy pair.
fn drain_split_finish(coordinator: &Coordinator<'_>) {
    if !coordinator.split_drain.swap(false, Ordering::Relaxed)
        || !coordinator.finished.load(Ordering::Relaxed)
    {
        return;
    }
    let deadline = Instant::now() + SESSION_CONTROL_TIMEOUT;
    let clock = coordinator.clock;
    let mut reader = coordinator.peers[0].reader();
    let mut skipped = 0usize;
    loop {
        match reader.receive(
            deadline,
            Some(coordinator.attempt),
            &[Kind::JoinReceipts, Kind::JoinParts, Kind::Finish],
        ) {
            Ok((_, Kind::Finish, _)) => {
                clock.mark_with("finish-received-W0", format_args!(" skipped={skipped}"));
                return;
            }
            Ok(_) => skipped += 1,
            Err(error) => {
                coordinator.finished.store(false, Ordering::Relaxed);
                clock.mark("finish-failed-W0");
                eprintln!(
                    "CLUSTER TCP: worker 0 missing its Finish after the split join; the session is dialled again: {error}"
                );
                return;
            }
        }
    }
}

/// `split`: the pair's join is split with its worker, whose Finish then comes
/// after its share of the join; it is read after the attempt's levels
/// ([`drain_split_finish`]), not here.
fn finish_peers(coordinator: &Coordinator<'_>, split: bool) {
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
                        if split {
                            return Ok(());
                        }
                        clock.mark(format_args!("wait-finish-W{id}"));
                        peer.reader()
                            .receive(finish_deadline, Some(attempt), &[Kind::Finish])
                            .map(|_| ())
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
        let (roots, answers) = bind.plan.front();
        let front = leaf_arena_under(&roots, &answers, Vec::new(), plan.wrap_hash())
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
            cluster_levels::prepare_range_leaf(&plan, leaf, clock, pieces).map_err(fail)?;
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
    mut split: Option<CoordinatorSplit<'_>>,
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
        split.is_some(),
    )
    .map_err(fail)?;
    local_free
        .recv()
        .map_err(|_| fail("the coordinator's leaf ended before its prove returned"))?;
    clock.mark("join-local-card-free");
    #[cfg(any(test, feature = "test-faults"))]
    {
        static FIRED: AtomicBool = AtomicBool::new(false);
        if split.is_some()
            && fault_is("join-fails-before-receipts")
            && !FIRED.swap(true, Ordering::SeqCst)
        {
            return Err(fail(
                "test fault: the coordinator's split join fails before its receipts",
            ));
        }
    }
    level
        .prove_filled_split(
            clock,
            split
                .as_mut()
                .map(|split| split as &mut dyn crate::lfm::wlfm::GroupExchange),
        )
        .map_err(fail)?;
    Ok(level)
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
    // The pair's compression-1 final join is split between its hosts.
    let split_join = !closed
        && owners.len() == 2
        && coordinator.peers.len() == 1
        && coordinator.compression == ProofCompression::One;
    let (go_tx, go_rx) = mpsc::channel::<()>();
    coordinator.split_drain.store(split_join, Ordering::Relaxed);
    let split = split_join.then(|| CoordinatorSplit {
        peer: &coordinator.peers[0],
        attempt: coordinator.attempt,
        plan: bind.digest,
        go: go_rx,
        clock,
        finished: &coordinator.finished,
        drain: &coordinator.split_drain,
        receipts_sent: false,
    });
    let (free_tx, free_rx) = mpsc::channel();
    let mut piece_bytes = vec![0usize; coordinator.peers.len()];
    let mut streamed_proofs = vec![None; coordinator.peers.len()];
    let (plan, closed_proof, built_join) = std::thread::scope(|scope| {
        // Dropped before the join thread is joined on an error path: the
        // split join's exchange waits for it.
        let go_tx = go_tx;
        let (artifacts_tx, artifacts_rx) = mpsc::channel();
        let artifacts_tx = (!closed).then_some(artifacts_tx);
        let local_artifacts = artifacts_tx.clone();
        let (proof_tx, proof_rx) = mpsc::channel();
        let proof_tx = (!closed).then_some(proof_tx);
        let local_proofs = proof_tx.clone();
        // The split join's coordinator leaf, to the worker as it is made.
        let (join_out, join_out_rx) = mpsc::channel::<JoinOut>();
        let join_out = split_join.then_some(join_out);
        let join_sender = split_join.then(|| {
            let (peer, attempt, plan) = (&coordinator.peers[0], coordinator.attempt, bind.digest);
            scope.spawn(move || -> Result<usize, Error> {
                let mut bytes = 0;
                for out in join_out_rx {
                    bytes += match out {
                        JoinOut::Start(msg) => peer.send_sized_marked(
                            deadline,
                            attempt,
                            Kind::JoinStart,
                            &*msg,
                            Some((clock, &"join-start")),
                        ),
                        JoinOut::Piece(index, words) => peer.send_sized_marked(
                            deadline,
                            attempt,
                            Kind::JoinPiece,
                            &LeafPieceReply::new(plan, index, &words),
                            Some((clock, &format_args!("join-piece-{index}"))),
                        ),
                    }
                    .map_err(fail)?;
                }
                Ok(bytes)
            })
        });
        // A panic in the join build is an error of this attempt: the fallback
        // runs, the process does not unwind.
        let join = (!closed).then(|| {
            scope.spawn(move || {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    build_join_from_artifacts(
                        artifacts_rx,
                        owners,
                        local_leaf,
                        local,
                        join_format,
                        clock,
                        proof_rx,
                        free_rx,
                        split,
                    )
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
                    if let Some(out) = join_out.as_ref() {
                        let _ = out.send(JoinOut::Piece(index, words.clone()));
                    }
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
                        if let Some(out) = join_out.as_ref() {
                            let _ = out.send(JoinOut::Start(Box::new(JoinStartMsg {
                                plan: bind.digest,
                                compression: coordinator.compression as u8,
                                artifacts: LeafArtifacts::from_build(&child.artifacts),
                            })));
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
                drop(go_tx);
                if let Some(join) = join {
                    let _ = join.join();
                }
                return Err(error);
            }
        };
        clock.mark("leaf-relay-done");
        // The split join's coordinator leaf is all with the worker before
        // Finish: the worker reads its frames in order.
        if let Some(sender) = join_sender {
            match sender.join() {
                Ok(Ok(bytes)) => clock.mark_with("join-out-sent", format_args!(" bytes={bytes}")),
                Ok(Err(error)) => {
                    eprintln!("CLUSTER TCP: the split join's leaf to the worker failed: {error}")
                }
                Err(_) => eprintln!("CLUSTER TCP: the split join's leaf sender panicked"),
            }
        }
        // Acknowledge the completed leaves while the join build can still be
        // running, and before proving the join or checking the file.
        finish_peers(coordinator, split_join);
        let _ = go_tx.send(());
        drop(go_tx);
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
    built_join
        .ok_or_else(|| fail("missing early join"))?
        .prove_streamed(clock, retained)
        .map(|(proof, points)| (proof, points, Some(Box::new(plan))))
        .map_err(fail)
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
    /// A split join's frames from the coordinator, in arrival order.
    join: Mutex<mpsc::Receiver<(Kind, AlignedVec)>>,
    cancelled: &'a AtomicBool,
    watchdog: mpsc::Sender<(&'static str, Instant)>,
    clock: Clock,
}

impl Worker<'_> {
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
        // The worker's share of a split join (design D-160-JOIN-SPLIT): a
        // pair's worker builds the whole join from both leaves' pieces once
        // the coordinator's JoinStart arrives, and proves its groups after its
        // leaf has the card back and its OpenedAll is sent.
        let pair = has_leaf && self.machines == 2;
        let (opened_tx, opened_rx) = mpsc::channel::<()>();
        let (card_tx, card_rx) = mpsc::channel::<()>();
        let (child_tx, child_rx) = mpsc::channel::<WlfmChild>();
        let (inputs_tx, inputs_rx) = mpsc::channel::<cluster_levels::JoinInput>();
        let share_inputs = pair.then_some(inputs_tx);
        let mut share_ends = Some((opened_rx, card_rx, child_rx, inputs_rx));
        std::thread::scope(|outer| -> Result<(), Error> {
            // Dropped on every return: the share's waits end with them.
            let (opened_tx, card_tx, child_tx) = (opened_tx, card_tx, child_tx);
            let mut share_inputs = share_inputs;
            let mut share = None;
            if has_leaf {
                let (plan, leaf, pre, arena) =
                    range_leaf_inputs(derive_plan, open_groups, &bind, self.clock)?;
                // Two leaves, this worker's and the coordinator's.
                let coordinator_leaf =
                    (plan.partition().num_leaves() == 2 && leaf < 2).then(|| 1 - leaf);
                if let (true, Some(coordinator_leaf), Some(ends)) =
                    (pair, coordinator_leaf, share_ends.take())
                {
                    let shape = (
                        plan.child_layout(),
                        level_rounds(&plan),
                        leaf_group_counts(&plan, 2),
                        cluster_levels::cluster_bounds(&plan).map_err(fail)?,
                    );
                    let forward = share_inputs.clone();
                    let plan_digest = bind.digest;
                    share = Some(outer.spawn(move || {
                        self.join_share(plan_digest, (leaf, coordinator_leaf), shape, ends, forward)
                    }));
                }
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
                let (_child, proof, (pieces, piece_bytes)) = std::thread::scope(|scope| {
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
                        if let Some(tx) = share_inputs.as_ref() {
                            let _ = tx.send(cluster_levels::JoinInput::Piece(
                                leaf,
                                index,
                                Vec::clone(&words),
                            ));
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
                            if pair {
                                let _ = child_tx.send(child.clone());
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
                    let stats = sender
                        .join()
                        .map_err(|_| fail("leaf piece sender panicked"))??;
                    let (child, proof) = proved?;
                    Ok::<_, Error>((child, proof, stats))
                })?;
                // The leaf is proved: the card and the worker's own pieces
                // are the split join's.
                let _ = card_tx.send(());
                drop(share_inputs.take());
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
                    let proof_bytes = socket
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
                        .map_err(fail)?;
                    clock.mark("leaf-sent");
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
            let _ = opened_tx.send(());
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
            if let Some(share) = share {
                match share.join() {
                    Ok(Ok(())) => {}
                    Ok(Err(error)) => {
                        eprintln!("CLUSTER TCP: worker {} split-join share: {error}", self.id)
                    }
                    Err(_) => {
                        eprintln!("CLUSTER TCP: worker {} split-join share panicked", self.id)
                    }
                }
            }
            Ok(())
        })
    }
}

impl Worker<'_> {
    /// The worker's share of a split join (design D-160-JOIN-SPLIT): the
    /// coordinator's JoinStart and leaf pieces (from the attempt's reader),
    /// this worker's own child and pieces, the join built over both leaves in
    /// leaf order, then this worker's groups committed and opened once its
    /// leaf has the card back ([`BuiltJoin::prove_share`]). A share that fails
    /// tells the coordinator (an empty reply), which then proves the worker's
    /// groups itself. Without a JoinStart (the coordinator did not split this
    /// join) there is nothing to do.
    #[allow(clippy::type_complexity)]
    fn join_share(
        &self,
        plan: PlanSeal,
        (own_leaf, coordinator_leaf): (usize, usize),
        (layout, rounds, groups, bounds): (
            BlockLayout,
            Option<u8>,
            Vec<usize>,
            cluster_levels::ClusterBounds,
        ),
        (opened_all, card_free, child, inputs): (
            mpsc::Receiver<()>,
            mpsc::Receiver<()>,
            mpsc::Receiver<WlfmChild>,
            mpsc::Receiver<cluster_levels::JoinInput>,
        ),
        forward: Option<mpsc::Sender<cluster_levels::JoinInput>>,
    ) -> Result<(), Error> {
        let (start_tx, start_rx) = mpsc::channel::<JoinStartMsg>();
        let (receipts_tx, receipts_rx) = mpsc::channel::<JoinReceiptsMsg>();
        std::thread::scope(|scope| {
            // The coordinator's frames, as the reader hands them over.
            scope.spawn(move || {
                let frames = self.join.lock().unwrap();
                let forward = forward;
                for (kind, bytes) in frames.iter() {
                    let handled = match kind {
                        Kind::JoinStart => wire::decode::<JoinStartMsg>(&bytes).map(|start| {
                            let _ = start_tx.send(start);
                        }),
                        Kind::JoinPiece => {
                            wire::decode::<LeafPieceReply>(&bytes).and_then(|piece| {
                                if piece.plan != plan {
                                    return Err(wire::invalid("a join piece for another plan"));
                                }
                                let words = piece.words()?;
                                if let Some(tx) = forward.as_ref() {
                                    let _ = tx.send(cluster_levels::JoinInput::Piece(
                                        coordinator_leaf,
                                        piece.index as usize,
                                        words,
                                    ));
                                }
                                Ok(())
                            })
                        }
                        Kind::JoinReceipts => {
                            wire::decode::<JoinReceiptsMsg>(&bytes).map(|receipts| {
                                let _ = receipts_tx.send(receipts);
                            })
                        }
                        _ => Err(wire::invalid("an unexpected split-join frame")),
                    };
                    if let Err(error) = handled {
                        eprintln!("CLUSTER TCP: split-join frame {kind:?} refused: {error}");
                        break;
                    }
                }
            });
            let Ok(start) = start_rx.recv() else {
                return Ok(());
            };
            self.clock.mark("join-start-received");
            let enough_memory = || -> Result<(), Error> {
                match memory_kib().1 {
                    Some(kib) if kib < JOIN_SHARE_MIN_AVAILABLE_KIB => Err(fail(format!(
                        "{} MiB available, under the share's floor: the coordinator proves the join",
                        kib >> 10
                    ))),
                    _ => Ok(()),
                }
            };
            let mut exchange = WorkerSplit {
                socket: self.socket,
                attempt: self.attempt,
                plan,
                opened_all,
                peer: receipts_rx,
                clock: self.clock,
                receipts_sent: false,
                parts_sent: false,
            };
            let proved = (|| -> Result<(), Error> {
                if start.plan != plan {
                    return Err(fail("a JoinStart for another plan"));
                }
                enough_memory()?;
                let compression =
                    ProofCompression::from_compression_code(start.compression).map_err(fail)?;
                let own_child = child
                    .recv()
                    .map_err(|_| fail("the worker's leaf artifacts never came"))?;
                let coordinator_child = worker_child(
                    start.artifacts,
                    groups[coordinator_leaf],
                    &layout,
                    rounds,
                    bounds.leaves[coordinator_leaf],
                )?;
                let mut children = [None, None];
                children[own_leaf] = Some(own_child);
                children[coordinator_leaf] = Some(coordinator_child);
                let children = children
                    .into_iter()
                    .map(|child| child.ok_or_else(|| fail("the join's leaves are not a pair")))
                    .collect::<Result<Vec<_>, _>>()?;
                let built = cluster_levels::build_early_join(
                    &children,
                    &layout,
                    rounds,
                    cluster_levels::JoinFormat::compression(compression),
                    Some(bounds.join),
                    self.clock,
                    inputs,
                    false,
                )
                .map_err(fail)?;
                card_free
                    .recv()
                    .map_err(|_| fail("the worker's leaf ended unproved"))?;
                enough_memory()?;
                self.clock.mark("join-share-card-free");
                built.prove_share(self.clock, &mut exchange).map_err(fail)?;
                let (peak, available) = memory_kib();
                self.clock.mark_with(
                    "join-share-sent",
                    format_args!(" peak_rss_kib={peak:?} available_kib={available:?}"),
                );
                Ok(())
            })();
            if let Err(error) = &proved {
                eprintln!(
                    "CLUSTER TCP: worker {} abstains from the split join: {error}",
                    self.id
                );
            }
            if proved.is_err() {
                exchange.abstain();
            }
            proved
        })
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
            crate::alloc_purge::purge_resident_job();
            match result {
                Ok(()) => current = Some(socket),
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
            let socket = wire::authenticate(stream, deadline, self.token, &self.context, false)?;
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
) -> Result<(), Error> {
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
    // Each attempt's peak resident set from its own start (Linux): the
    // resident worker's peak a block, stamped when the attempt finishes.
    let _ = std::fs::write("/proc/self/clear_refs", "5");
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
    let early_late = range::LateCut::new(commit_deadline);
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
        let (jtx, join) = mpsc::channel();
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
            // A split join's frames (the coordinator's leaf before Finish, its
            // receipts after) go to the worker's share of the join; without
            // a JoinStart, Finish ends the reads as before.
            let open_deadline = Instant::now() + topology.open + topology.startup;
            let mut split = false;
            loop {
                let kinds: &[Kind] = &[Kind::Finish, Kind::JoinStart, Kind::JoinPiece];
                match reader.receive(open_deadline, Some(attempt), kinds) {
                    Ok((_, Kind::Finish, _)) => {
                        let _ = ftx.send(Ok(()));
                        break;
                    }
                    Ok((_, kind, bytes)) => {
                        split |= kind == Kind::JoinStart;
                        let _ = jtx.send((kind, bytes));
                    }
                    Err(error) => {
                        cancelled.store(true, Ordering::Relaxed);
                        let _ = ftx.send(Err(error));
                        return;
                    }
                }
            }
            if split {
                // The coordinator sends one in every split attempt (empty
                // when it did not exchange): wait for it as long as for Finish.
                let receipts = reader.receive(open_deadline, Some(attempt), &[Kind::JoinReceipts]);
                match receipts {
                    Ok((_, kind, bytes)) => {
                        let _ = jtx.send((kind, bytes));
                    }
                    Err(error) => {
                        eprintln!(
                            "CLUSTER TCP: no split-join receipts from the coordinator: {error}"
                        );
                    }
                }
            }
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
                join: Mutex::new(join),
                cancelled,
                watchdog,
                clock,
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
        return Ok(());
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
    let (peak, available) = memory_kib();
    clock.mark_with(
        "finish-sent",
        format_args!(" peak_rss_kib={peak:?} available_kib={available:?}"),
    );
    Ok(())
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
) -> Result<(RangeLevels, Clock, u64), Error> {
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
    let early_late = range::LateCut::new(Instant::now() + topology.startup + topology.commit);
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
        if session.is_some() {
            drain_split_finish(&coordinator);
        }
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
) -> Result<(RangeLevels, u64), Error> {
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
) -> Result<(RangeLevels, u64), Error> {
    let start = Instant::now();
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
        range::Job::last_late(id, range::LateCut::new(deadline))
    } else {
        range::Job::new(cuts, id, None)
    }
    .with_clock(clock)
    .with_owner_labels(cuts, window)
    .with_own_commits(&failure);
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
                        let request = send_requested_inputs(
                            peer,
                            Instant::now() + coordinator.topology.commit,
                            attempt,
                            (!coordinator.resident).then_some(elf),
                            input,
                        )
                        .map_err(peer_io)?;
                        clock.mark_with(
                            format_args!("input-sent-W{id}"),
                            format_args!(" elf={} input={}", request.elf, request.input),
                        );
                        peer.write_frame(deadline, Kind::BeginCommit, attempt, &[])
                            .map_err(peer_io)?;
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
                                .map_err(peer_io)?;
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
                        if metadata.streamed != streamed {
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
                                    .map_err(peer_io)?;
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
        let labels = (0..terminal.groups.len())
            .map(|k| job.owner_label(k))
            .collect::<Result<Vec<_>, _>>()
            .map_err(stop)?;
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
            .ok_or_else(|| fail("missing range receipt"))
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
            let (laid, plan) = range::assemble(
                &metas,
                cuts,
                window,
                &terminal.laid,
                elf,
                program,
                opts,
                format,
                true,
            )?;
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
            Ok::<_, Error>((laid, plan, leaf_statement))
        })();
        let (laid, plan, leaf_statement) = assembled.map_err(stop)?;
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
        prove_as(
            coordinator,
            plan,
            laid,
            guest,
            opts,
            format,
            stamps,
            join_commits,
        )
        .map(|proof| (proof, cycles))
        .map_err(stop)
    })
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
            let end = range::LateCut::new(worker.commit_deadline);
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
    let label = |k: usize| job.owner_label(k);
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
        // as its labels did.
        if !indices.is_empty() {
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

fn send_requested_inputs(
    socket: &Connection,
    deadline: Instant,
    attempt: Attempt,
    elf: Option<&[u8]>,
    input: &[u8],
) -> WireResult<InputRequest> {
    let mut reader = socket.reader();
    let (_, _, bytes) = reader.receive(deadline, Some(attempt), &[Kind::InputRequest])?;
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
                let request =
                    send_requested_inputs(&coordinator, deadline, attempt, Some(elf), input)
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
                id: 0,
                last_rejection: None,
            },
        )
    }

    fn coordinator(address: SocketAddr) -> Connection {
        let deadline = Instant::now() + Duration::from_secs(2);
        wire::authenticate(
            connect(address, deadline).unwrap(),
            deadline,
            &TOKEN,
            &CONTEXT,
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
                connect(address, deadline).unwrap(),
                deadline,
                &topology,
                &opts,
                &format,
            )
            .unwrap();
            let queued = connect(address, deadline).unwrap();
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
            let stream = connect(topology.endpoints[0].address, deadline).unwrap();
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
                split_drain: AtomicBool::new(false),
                resident: false,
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
            peer_io(io_context(deadline, "worker 0 startup")),
            Error::Prover(_)
        ));
        let would_block = io::Error::from_raw_os_error(libc::EAGAIN);
        assert!(matches!(
            peer_io(io_context(would_block, "worker 0 startup")),
            Error::Prover(_)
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
                    connect(endpoint.address, deadline).unwrap(),
                    deadline,
                    endpoint.token.as_ref().unwrap(),
                    &topology.context(0, &profile(&opts, &format)).unwrap(),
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
                };
                socket.send(deadline, attempt, Kind::Start, &start).unwrap();
                let error = if want == "input digests disagree" {
                    let elf = crate::test_utils::asm_elf_bytes("test_commit_split");
                    send_requested_inputs(&socket, deadline, attempt, Some(&elf), &[]).unwrap_err()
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
                )
                .and_then(cluster_levels::check_shipment)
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
