//! One TCP connection per worker per attempt.
//! Deploy the same executable and proof settings to every host on a private
//! network. Topology tokens authenticate peers and frames. The link carries
//! private input in plaintext.

use super::stages::Clock;
use super::wire::{self, Attempt, Connection, Digest32, Kind, Reader};
use super::{super::*, HostAirs, Owned, Pass, Plan, range};
use crate::lfm::{
    block_node::BlockLayout,
    cluster_levels::{self, BuiltJoin, CompiledLeaf, LeafArena, LeafMap, LeafPrebuild, MarkedLeaf},
    last_level::LastLevel,
    levels::level_rounds,
    merkle_cap::CapMux,
    whir_block::{WhirBlockPlan, group_arena_words, leaf_arena_under},
    wlfm::{LeafArtifacts, WlfmFamily, WlfmProof},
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
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc,
    },
    time::Duration,
};

type WireResult<T> = io::Result<T>;
type Receipt = Committed<E>;
type Parts = GroupParts<F, E>;
/// A group a worker sent its receipt for: its commitment, its prepared
/// stack's, the card it opens on and the receipt as sent.
type SentGroup<'a, H> = (
    super::Committed<'a>,
    Option<GroupPrepared<H>>,
    usize,
    CommitReply,
);

const ELF_LIMIT: usize = 64 << 20;
const INPUT_LIMIT: usize = 128 << 20;
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(1);
const FINISH_TIMEOUT: Duration = Duration::from_secs(1);
const WATCHDOG_GRACE: Duration = Duration::from_secs(1);
const STREAM_LEAF: &str = "LAMBDA_VM_CLUSTER_STREAM_LEAF";
const STREAM_JOIN: &str = "LAMBDA_VM_CLUSTER_STREAM_JOIN";
const VALIDATE_BESIDE: &str = "LAMBDA_VM_CLUSTER_VALIDATE_BESIDE";
const LEAF_AT_ASSIGN: &str = "LAMBDA_VM_CLUSTER_LEAF_AT_ASSIGN";
const LEAF_AT_BIND: &str = "LAMBDA_VM_CLUSTER_LEAF_AT_BIND";
pub const EARLY_JOIN_ENV: &str = "LAMBDA_VM_CLUSTER_EARLY_JOIN";
const COMPACT_COUNTS: &str = "LAMBDA_VM_CLUSTER_COMPACT_COUNTS";
/// Opt-in (`=1`, coordinator): the ELF and the private input go out on a
/// thread of their own beside the coordinator's execution, instead of before
/// it. No other frame is written to a worker until its input is out.
const INPUT_BESIDE: &str = "LAMBDA_VM_CLUSTER_INPUT_BESIDE";
/// Opt-in (`=1`, coordinator): the workers already hold the ELF and the input
/// (a measurement mode: input distribution off the clock). Nothing is sent but
/// their lengths and digests ([`Start`]); each worker reads the two files
/// named by [`WORKER_ELF`] and [`WORKER_INPUT`] and refuses any other bytes.
const INPUT_ON_WORKER: &str = "LAMBDA_VM_CLUSTER_INPUT_ON_WORKER";
const WORKER_ELF: &str = "LAMBDA_VM_CLUSTER_WORKER_ELF";
const WORKER_INPUT: &str = "LAMBDA_VM_CLUSTER_WORKER_INPUT";
/// Opt-in (`=1`): a worker sends its leaf proof in the deduplicated encoding
/// ([`LeafProofBytes::Dedup`]) instead of archived.
const LEAF_DEDUP: &str = "LAMBDA_VM_CLUSTER_LEAF_DEDUP";
/// Opt-in (`=1`, forwarded to workers): the leaves' and the join's chip
/// prefixes packed in their prebuild ([`cluster_levels`]).
pub(crate) const PREFIXES_PREBUILT: &str = "LAMBDA_VM_CLUSTER_PREFIXES_PREBUILT";
/// Opt-in (`=1`, forwarded to workers): a leaf chain started at Assign hands
/// its compiled program and arena marks to the streamed fill as soon as they
/// exist, and the fill runs on a lane of its own while the prebuild finishes;
/// otherwise the fill waits for the prebuild. The same program and prebuild,
/// so the same proof bytes.
const LEAF_FILL_EARLY: &str = "LAMBDA_VM_CLUSTER_LEAF_FILL_EARLY";
/// Opt-in (`=1`, forwarded to workers; needs the early, streamed join): a
/// worker sends the join's leg arena over its leaf in pieces as its leaf's
/// prove opens each group, then its proof before letting the level go. The
/// coordinator executes the join's leg over each piece as it arrives, proves
/// the join once every piece is in, and checks each piece against the leaf's
/// proof before it reads the leaf's points. The same join, the same file.
const LEAF_PIECES: &str = "LAMBDA_VM_CLUSTER_LEAF_PIECES";
/// Opt-in (`=1`, coordinator; with [`LEAF_PIECES`]): the coordinator's own
/// leaf reaches the join in pieces as it is proved, as a worker's does; the
/// join proves only once that leaf's prove has returned and let the card go.
/// The same join, the same file.
const OWN_LEAF_PIECES: &str = "LAMBDA_VM_CLUSTER_OWN_LEAF_PIECES";
/// Opt-in (`=1`, coordinator; with [`LEAF_PIECES`]): the leaf proofs the
/// join reads after its execution is filled (each checked against the pieces
/// it landed, and its claims replayed) are read on a thread of their own
/// beside the join's prove, instead of after it. Every check still ends
/// before a leaf's points are read. The same join, the same file.
const LEAF_CHECKS_BESIDE_JOIN: &str = "LAMBDA_VM_CLUSTER_LEAF_CHECKS_BESIDE_JOIN";
/// Opt-in (`=1`): deliver the worker proof to the socket and the local
/// proof to the streamed join before releasing their leaf levels.
const LEAF_PROOF_FIRST: &str = "LAMBDA_VM_CLUSTER_LEAF_PROOF_FIRST";
/// Opt-in (`=1`): keep the join level through publication.
pub(crate) const PUBLISH_FIRST: &str = "LAMBDA_VM_CLUSTER_PUBLISH_FIRST";
/// Opt-in (`=1`, with leaf pieces): read the proof after the fill when all
/// of the leaf's pieces landed on their own.
const JOIN_PROOFS_AFTER_FILL: &str = "LAMBDA_VM_CLUSTER_JOIN_PROOFS_AFTER_FILL";
/// Opt-in (`=1`, coordinator): the coordinator's own leaf chain (plan,
/// program, prebuild) starts once Assign is out and its prepared roots exist,
/// as a worker's does at Assign, instead of at Bind. Needs
/// `LAMBDA_VM_CLUSTER_PREPARED_ROOTS_BESIDE=1`.
const OWN_LEAF_AT_ASSIGN: &str = "LAMBDA_VM_CLUSTER_OWN_LEAF_AT_ASSIGN";
/// Opt-in (`=1`, coordinator; range levels): the coordinator's commit chain
/// starts once its own range is built. Its groups are labelled by owner, so
/// its finish groups need no other range's data: they commit while the
/// readers still wait for the workers' ranges and counts; the global groups
/// follow once every range's counts are in. Otherwise the chain starts once
/// every reader is done.
const FINISH_COMMITS_AT_BUILD: &str = "LAMBDA_VM_CLUSTER_FINISH_COMMITS_AT_BUILD";
/// Opt-in (`=1`, coordinator; range levels): the plan is assembled and
/// Assign sent once every range is described (`RangeReady`), before the
/// workers' counts arrive; the counts enter the global groups afterwards.
/// Neither the plan nor the statement reads a count. Otherwise Assign waits
/// for every range's counts.
const ASSIGN_AT_RANGE_READY: &str = "LAMBDA_VM_CLUSTER_ASSIGN_AT_RANGE_READY";
/// Opt-in (`=1`, coordinator; range levels): the prepared roots and the
/// receipts' preparation (each table's layout and fixed columns, the local
/// digests, each group's descriptor) start once Assign is out, from the
/// plan, while the coordinator's commits run on their thread; the commits
/// are joined only when the preparation is done. Otherwise the preparation
/// starts once the commits are done.
const RECEIPT_PREP_BESIDE: &str = "LAMBDA_VM_CLUSTER_RECEIPT_PREP_BESIDE";
/// Opt-in (`=1`, coordinator; range levels, with [`ASSIGN_AT_RANGE_READY`]):
/// the workers' counts are added and the global groups handed to the commit
/// chain on a thread of their own as the last counts arrive, beside the
/// plan's assembly and Assign, instead of after them.
const GLOBAL_COMMITS_AT_COUNTS: &str = "LAMBDA_VM_CLUSTER_GLOBAL_COMMITS_AT_COUNTS";
/// Opt-in (`=1`, the coordinator's, forwarded; range levels): a worker sends
/// its range counts from its build as soon as its finish has laid out its
/// global tables ([`range::EarlyCounts`]), while its streamed commits still
/// drain, instead of after its range is built; the coordinator takes the
/// counts frame before or after the stream's close and the range's
/// description. At the build's end the worker checks that its counts are
/// still the ones it sent, and fails the attempt if not. The same counts,
/// the same file.
pub(super) const COUNTS_AT_FINISH: &str = "LAMBDA_VM_CLUSTER_COUNTS_AT_FINISH";
/// Opt-in (`=1`, the coordinator's, forwarded; range levels): a worker reads
/// Assign, checks it against its range and starts its leaf's chain on a
/// thread of its own as soon as Assign arrives, beside its final commits and
/// receipts, instead of after them. The same checks and the same leaf.
pub(super) const CHAIN_AT_ASSIGN: &str = "LAMBDA_VM_CLUSTER_CHAIN_AT_ASSIGN";
/// Opt-in (`=1`, the coordinator's, forwarded; range levels): a worker's leaf
/// plan derived from Assign takes the prepared roots from Bind, once its
/// frame, local lookups' plan and prepared stacks' layout are made, instead of
/// committing the prepared stacks itself on its host. The worker then no
/// longer recomputes the roots it compared with Bind's. What still checks
/// them, and what each check is:
/// 1. The worker's Bind check that the sealed groups' prepared roots are the
///    sealed plan's derived roots (`invalid sealed plan`): both lists come from
///    the same Bind frame, so it is the seal's internal consistency only, not
///    a check of any root against the ELF
///    (`a_sealed_plan_whose_derived_roots_disagree_with_its_groups_is_refused`).
/// 2. The coordinator's own leaf proves its prepared groups' openings against
///    the roots it sealed (every prepared group is the coordinator's): a wrong
///    sealed root fails that leaf, and the attempt, before publication, unless
///    the coordinator's prepared tree is itself wrong.
/// 3. The file check derives the roots itself on the host
///    (`cluster_levels::derive_join`, roots `None`): the one check that binds
///    them, and the one acceptance rests on.
///
/// A change for the whole-cluster review.
pub(super) const ROOTS_FROM_BIND: &str = "LAMBDA_VM_CLUSTER_ROOTS_FROM_BIND";
/// Opt-in (`=1`, the coordinator's; range levels under `windows auto` or
/// `windows staged`): a block of at most [`super::cut::ALONE_BELOW`] windows
/// ([`ALONE_BELOW`] overrides the count) is proved by the coordinator alone,
/// as one range, from the moment its count pass decides; each worker gets a
/// `StandDown` frame in place of `Start` and ends its attempt. A larger
/// block, a refused pass, or a fixed cut list splits as without the word. The
/// one-range file is the one a single process proves.
pub const ALONE: &str = "LAMBDA_VM_CLUSTER_ALONE";
/// [`ALONE`]'s threshold in windows, in place of the compiled one, for
/// experiments.
pub const ALONE_BELOW: &str = "LAMBDA_VM_CLUSTER_ALONE_BELOW";
/// Opt-in (`=1`, coordinator; range levels): Assign is encoded and sent on
/// a thread of its own once the plan is assembled, while the coordinator
/// goes on to the prepared roots and the receipts' preparation, which need
/// the plan only; the thread is joined before the coordinator's commits are.
/// The same Assign bytes.
const ASSIGN_SENT_BESIDE: &str = "LAMBDA_VM_CLUSTER_ASSIGN_SENT_BESIDE";
/// Opt-in (`=1`, coordinator; range levels): the coordinator commits its
/// prepared groups (the ELF's DECODE columns and dense data pages) on its own
/// card, the one its range's commits use (the thread's inherited card), as
/// the one-card prover does, instead of on the host (the verifier's way). The
/// same commitments and roots.
pub(super) const PREPARED_ON_OWN_CARD: &str = "LAMBDA_VM_CLUSTER_PREPARED_ON_OWN_CARD";

/// The coordinator's scheduling words for the steps between its range build
/// and the seal. Each is a schedule only: the same commitments, plan,
/// statement and proof bytes in any combination.
#[derive(Clone, Copy, Default)]
struct TailWords {
    finish_commits_at_build: bool,
    assign_at_range_ready: bool,
    receipt_prep_beside: bool,
    global_commits_at_counts: bool,
    assign_sent_beside: bool,
}

impl TailWords {
    /// The words as set, under range levels with the early commits (`on`);
    /// otherwise every one off.
    fn read(on: bool) -> Self {
        #[cfg(test)]
        if let Some(all) = TAIL_ALL.with(std::cell::Cell::get) {
            let all = on && all;
            return Self {
                finish_commits_at_build: all,
                assign_at_range_ready: all,
                receipt_prep_beside: all,
                global_commits_at_counts: all,
                assign_sent_beside: all,
            };
        }
        let word = |name| on && setting(name).as_deref() == Some("1");
        let assign_at_range_ready = word(ASSIGN_AT_RANGE_READY);
        Self {
            finish_commits_at_build: word(FINISH_COMMITS_AT_BUILD),
            assign_at_range_ready,
            receipt_prep_beside: word(RECEIPT_PREP_BESIDE),
            global_commits_at_counts: assign_at_range_ready && word(GLOBAL_COMMITS_AT_COUNTS),
            assign_sent_beside: word(ASSIGN_SENT_BESIDE),
        }
    }
}
/// How long a repeated worker waits for the coordinator's next attempt unless
/// the topology says otherwise (`next-attempt-ms`). Between two attempts the
/// `cluster prove` runner proves the join, publishes the file and checks it;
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
/// A worker serving several attempts (`worker --attempts N`) waits startup
/// for the first and the optional `next-attempt-ms` limit (default 600 s)
/// for each later one, from the end of the attempt before: long enough for
/// the coordinator to prove the join and check its file in between (after a
/// refusal, also a local proof and its check; raise the limit for large
/// blocks). Once a later attempt connects, its Start and inputs get the
/// startup limit again.
/// Workers allow at most one second per handshake within startup. The final
/// acknowledgement is best effort, with at most one second to collect it.
/// The optional `fallback local` line retries failures during cluster
/// proving. It defaults to off.
/// `windows` gives one exclusive end window per worker. The coordinator
/// owns the open-ended final range and the halting window. With the line
/// omitted the topology uses the replicated witness protocol.
/// Range builds hold their own witnesses through the commitment.
/// Use a private network or a tunnel if the input needs confidentiality.
///
/// The `cluster prove` runner publishes each file before checking it, so a
/// published file may not have been checked yet. Consumers must compare the
/// file's statement with the one they expect and verify the file themselves
/// (`verify_cluster_block_levels_file` for a range file,
/// `verify_block_levels_file` for a replica file). After a refusal, the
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
    cuts: Option<Vec<usize>>,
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
        if cuts
            .as_ref()
            .is_some_and(|cuts| !cuts.is_empty() && cuts.len() != endpoints.len())
        {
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

    pub fn range_cuts(&self) -> Option<&[usize]> {
        self.cuts.as_deref()
    }

    /// The rule an automatic cut is placed by.
    pub(crate) fn cut_rule(&self) -> &super::cut::CutRule {
        &self.cut_rule
    }

    /// The range cuts this block is proved at: the topology's list, or under
    /// `windows auto` the count pass's ([`super::cut`]).
    pub(crate) fn resolved_cuts(
        &self,
        elf: &[u8],
        input: &[u8],
        options: &BlockOptions,
    ) -> Result<Vec<usize>, String> {
        let cuts = self
            .range_cuts()
            .ok_or("range levels require a windows list")?;
        if !cuts.is_empty() {
            return Ok(cuts.to_vec());
        }
        let window = validate_options(options).map_err(|e| e.to_string())?;
        let program = Elf::load(elf).map_err(|e| e.to_string())?;
        super::cut::rule_cuts(
            &program,
            input,
            window,
            self.workers(),
            &self.cut_rule,
            super::cut::Stack::current(),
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

// These settings configure the replicated witness build. Card placement and
// its memory budget are local to each host.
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
    "LAMBDA_VM_FINISH_PAGE_DIRECT",
    "LAMBDA_VM_FINISH_BITWISE_DIRECT",
    "LAMBDA_VM_FINISH_KECCAK_W_SPLIT",
    LEAF_AT_BIND,
    EARLY_JOIN_ENV,
    COMPACT_COUNTS,
    LEAF_DEDUP,
    PREFIXES_PREBUILT,
    LEAF_FILL_EARLY,
    LEAF_PIECES,
    // The coordinator's words the staged cut's weights were fitted on
    // (`cut::Stack`): read by every machine to refuse weights of another
    // stack; neither changes a worker's own build.
    executor::vm::engine::AOT_KNOB,
    PREPARED_ON_OWN_CARD,
    COUNTS_AT_FINISH,
    CHAIN_AT_ASSIGN,
    ROOTS_FROM_BIND,
    // Optional suffix. Disabled words leave the original Start payload intact.
    LEAF_PROOF_FIRST,
    PUBLISH_FIRST,
    JOIN_PROOFS_AFTER_FILL,
];
const REQUIRED_BUILD_SETTINGS: usize = BUILD_SETTINGS.len() - 3;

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
    let Some(settings) = settings else {
        return run();
    };
    struct Reset(Option<Arc<[Option<String>]>>);
    impl Drop for Reset {
        fn drop(&mut self) {
            SETTINGS.with(|slot| slot.replace(self.0.take()));
        }
    }
    let _reset = Reset(SETTINGS.with(|slot| slot.replace(Some(settings))));
    run()
}

#[derive(Clone)]
enum Placement {
    Local,
    Tcp {
        topology: Arc<Topology>,
        failed: bool,
    },
}

thread_local! {
    static DISPATCH: RefCell<Option<Placement>> = const { RefCell::new(None) };
}

type Dispatch = (
    Option<Arc<Topology>>,
    Option<multilinear_block::InprocWorkers>,
);

pub(in crate::block_whir) fn dispatch() -> Result<Dispatch, Error> {
    let topology = match DISPATCH.with(|slot| slot.borrow().clone()) {
        Some(Placement::Local) => return Ok((None, None)),
        Some(Placement::Tcp { topology, .. }) => Some(topology),
        None => None,
    };
    let inproc = multilinear_block::InprocWorkers::from_env().map_err(Error::Prover)?;
    if topology.is_some() && inproc.is_some() {
        return Err(Error::Prover(
            "select either TCP topology or LAMBDA_VM_CLUSTER=inproc:N".into(),
        ));
    }
    Ok((topology, inproc))
}

/// The one-leaf driver only handles replica topologies. Tests also retain
/// the stage-A range archive path.
#[cfg(not(test))]
pub(crate) fn range_coordinator_selected() -> bool {
    DISPATCH.with(|slot| {
        matches!(&*slot.borrow(), Some(Placement::Tcp { topology, .. }) if topology.cuts.is_some())
    })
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

/// Test only: the coordinator seals a prepared root one bit off its stack's.
#[cfg(test)]
pub(crate) static WRONG_PREPARED_ROOT: AtomicBool = AtomicBool::new(false);

/// Test only: the coordinator seals a plan whose derived prepared roots
/// disagree with its groups' (one bit of the first), every digest and
/// challenge taken over that plan: what a worker's own consistency check of
/// a sealed plan refuses.
#[cfg(test)]
pub(crate) static WRONG_DERIVED_ROOT: AtomicBool = AtomicBool::new(false);

static ALONE_RUNS: AtomicU64 = AtomicU64::new(0);

/// How many blocks this process has proved alone under [`ALONE`].
pub fn alone_runs() -> u64 {
    ALONE_RUNS.load(Ordering::Relaxed)
}

#[cfg(test)]
thread_local! {
    /// Test only: [`ALONE`] on at this threshold for the proves on this
    /// thread, in place of the words.
    pub(crate) static ALONE_TEST: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
    /// Test only: each decision of [`ALONE`] on this thread.
    pub(crate) static ALONE_DECIDED: RefCell<Vec<super::cut::Decided>> =
        const { RefCell::new(Vec::new()) };
}

/// [`ALONE`]'s rule for a prove with the cut list `cuts` (empty under
/// `windows auto` / `staged`), or `None`.
fn alone_rule(cuts: &[usize]) -> Result<Option<super::cut::AloneRule>, String> {
    #[cfg(test)]
    if let Some(below) = ALONE_TEST.with(std::cell::Cell::get) {
        return Ok(cuts.is_empty().then(|| super::cut::AloneRule::new(below)));
    }
    if !cuts.is_empty() || setting(ALONE).as_deref() != Some("1") {
        return Ok(None);
    }
    let below = match setting(ALONE_BELOW) {
        None => super::cut::ALONE_BELOW,
        Some(value) => value
            .trim()
            .parse()
            .map_err(|_| format!("{ALONE_BELOW}={value:?}: expected a window count"))?,
    };
    Ok(Some(super::cut::AloneRule::new(below)))
}

fn with_placement<T>(placement: Placement, run: impl FnOnce() -> T) -> T {
    struct Reset(Option<Placement>);
    impl Drop for Reset {
        fn drop(&mut self) {
            DISPATCH.with(|slot| slot.replace(self.0.take()));
        }
    }
    let _reset = Reset(DISPATCH.with(|slot| slot.replace(Some(placement))));
    run()
}

pub(crate) fn locally<T>(prove: impl FnOnce() -> T) -> T {
    with_placement(Placement::Local, prove)
}

/// Run a complete proving entry point on this thread. On a configured
/// fallback the first invocation has returned and its observers and sockets
/// have been dropped before a fresh invocation starts with local placement.
pub fn coordinate<T, E: std::fmt::Display>(
    topology: &Topology,
    prove: impl Fn() -> Result<T, E>,
) -> Result<T, E> {
    with_placement(
        Placement::Tcp {
            topology: Arc::new(topology.clone()),
            failed: false,
        },
        || {
            let result = prove();
            let cluster_failed = DISPATCH.with(|slot| {
                matches!(
                    slot.borrow().as_ref(),
                    Some(Placement::Tcp { failed: true, .. })
                )
            });
            if let Err(error) = &result
                && topology.fallback
                && cluster_failed
            {
                eprintln!("CLUSTER TCP: {error}");
                let count = count_local_fallback();
                eprintln!("CLUSTER TCP: starting a fresh local attempt (fallback {count})");
                return locally(prove);
            }
            result
        },
    )
}

#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct Start {
    range_levels: bool,
    cuts: Option<Vec<usize>>,
    trace_seed: [u8; 16],
    options: BlockOptions,
    settings: Vec<Option<String>>,
    elf_len: usize,
    input_len: usize,
    elf_hash: Digest32,
    input_hash: Digest32,
    /// Whether the ELF and the input follow as [`Kind::Input`] frames; if
    /// not, the worker reads them from its own files ([`INPUT_ON_WORKER`]).
    input_shipped: bool,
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
        rows.memw,
        rows.memw_aligned,
        rows.dvrm,
        rows.mul,
        rows.lt,
        rows.shift,
        rows.load,
        rows.branch,
        rows.memw_register,
        rows.eq,
        rows.bytewise,
        rows.store,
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
        (options.ecsm_rows_log2, BLOCK_ECSM_ROWS_LOG2),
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
    leaf_statement: Option<OwnedBlockStatement>,
}

struct AssignedLeaf {
    statement: OwnedBlockStatement,
    plan: WhirBlockPlan,
    leaf: usize,
    prebuild: MarkedLeaf,
}

/// What a leaf chain started at Assign ends with: the whole prebuilt leaf, or
/// (with [`LEAF_FILL_EARLY`]) only the prebuild, its program already handed
/// to the fill as an [`EarlyLeaf`].
enum LeafChain {
    Marked(Box<AssignedLeaf>),
    Compiled(Box<cluster_levels::LeafPrebuilt>),
}

/// A leaf chain's compiled program, handed to the fill before the prebuild.
struct EarlyLeaf {
    statement: OwnedBlockStatement,
    plan: WhirBlockPlan,
    leaf: usize,
    compiled: CompiledLeaf,
}

/// A leaf chain started at Assign: its thread, and the program it hands over
/// early when [`LEAF_FILL_EARLY`] is on.
struct Assigned<'scope> {
    chain: std::thread::ScopedJoinHandle<'scope, Result<LeafChain, Error>>,
    early: Option<mpsc::Receiver<EarlyLeaf>>,
}

/// The fill's source in [`range_leaf_inputs`].
enum Fill<'scope> {
    Derive,
    Marked(Box<MarkedLeaf>),
    Compiled(
        CompiledLeaf,
        std::thread::ScopedJoinHandle<'scope, Result<LeafChain, Error>>,
    ),
}

/// A leaf chain from Assign: the leaf's plan, then its program and prebuild.
/// With `early`, the compiled program goes out on it before the prebuild.
fn assigned_leaf_chain(
    statement: OwnedBlockStatement,
    early: Option<mpsc::Sender<EarlyLeaf>>,
    clock: Clock,
    plan_leaf: impl FnOnce() -> Result<(WhirBlockPlan, usize), Error>,
) -> Result<LeafChain, Error> {
    clock.mark("leaf-assign-start");
    let (plan, leaf) = plan_leaf()?;
    let validate = setting(VALIDATE_BESIDE).as_deref() != Some("0");
    let Some(early) = early else {
        let prebuild =
            cluster_levels::prebuild_range_leaf(&plan, leaf, validate, clock).map_err(fail)?;
        return Ok(LeafChain::Marked(Box::new(AssignedLeaf {
            statement,
            plan,
            leaf,
            prebuild,
        })));
    };
    let compiled =
        cluster_levels::compile_range_leaf(&plan, leaf, validate, clock).map_err(fail)?;
    early
        .send(EarlyLeaf {
            statement,
            plan,
            leaf,
            compiled: compiled.clone(),
        })
        .map_err(|_| fail("the leaf fill stopped before its program arrived"))?;
    compiled
        .prebuild(validate, clock)
        .map(|pre| LeafChain::Compiled(Box::new(pre)))
        .map_err(fail)
}

/// Spawns a leaf chain from Assign on the host lane, panics caught.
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

fn spawn_leaf_chain<'scope>(
    scope: &'scope std::thread::Scope<'scope, '_>,
    settings: Option<Arc<[Option<String>]>>,
    statement: OwnedBlockStatement,
    clock: Clock,
    plan_leaf: impl FnOnce() -> Result<(WhirBlockPlan, usize), Error> + Send + 'scope,
) -> Assigned<'scope> {
    let fill_early = with_settings(settings.clone(), || {
        setting(LEAF_FILL_EARLY).as_deref() == Some("1")
    });
    let (early_tx, early) = if fill_early {
        let (tx, rx) = mpsc::channel();
        (Some(tx), Some(rx))
    } else {
        (None, None)
    };
    let chain = scope.spawn(move || {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            build_beside_openings(settings, || {
                assigned_leaf_chain(statement, early_tx, clock, plan_leaf)
            })
        }))
        .unwrap_or_else(|_| Err(fail("leaf prebuild panicked")))
    });
    Assigned { chain, early }
}

#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct Bind {
    leaf_statement: Option<OwnedBlockStatement>,
    plan: SealedPlan<E>,
    digest: Digest32,
    challenges: replica::Challenges<E>,
}

#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct GroupReply {
    group: usize,
    descriptor: Digest32,
    plan: Digest32,
    parts: Parts,
}

#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct LeafReply {
    plan: Digest32,
    artifacts: LeafArtifacts,
    proof: LeafProofBytes,
}

/// A leaf proof on the wire: archived as is, or in the last-level file's
/// deduplicated encoding ([`LEAF_DEDUP`]: repeated Merkle siblings sent
/// once), decoded and refused on receipt like any other frame.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
enum LeafProofBytes {
    Archived(WlfmProof),
    Dedup(Vec<u8>),
}

impl LeafProofBytes {
    fn of(proof: WlfmProof) -> Self {
        if setting(LEAF_DEDUP).as_deref() == Some("1") {
            Self::Dedup(crate::lfm::wire::encode_dedup(&proof))
        } else {
            Self::Archived(proof)
        }
    }

    fn into_proof(self) -> WireResult<WlfmProof> {
        match self {
            Self::Archived(proof) => Ok(proof),
            Self::Dedup(bytes) => crate::lfm::wire::decode_dedup(&bytes).map_err(wire::invalid),
        }
    }
}

#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct LeafArtifactsReply {
    plan: Digest32,
    artifacts: LeafArtifacts,
}

#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct LeafProofReply {
    plan: Digest32,
    proof: LeafProofBytes,
}

/// A piece of the join's leg arena over a worker's leaf ([`LEAF_PIECES`]):
/// its index (the front 0, group `g` at `g + 1`) and its words, each lane
/// canonical.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct LeafPieceReply {
    plan: Digest32,
    index: u32,
    words: Vec<[u64; 4]>,
}

impl LeafPieceReply {
    fn new(plan: Digest32, index: usize, words: &[crate::lfm::LfmWord]) -> Self {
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

pub(in crate::block_whir) fn mark_failed() {
    DISPATCH.with(|slot| {
        if let Some(Placement::Tcp { failed, .. }) = slot.borrow_mut().as_mut() {
            *failed = true;
        }
    });
}

fn fail(error: impl std::fmt::Display) -> Error {
    mark_failed();
    Error::Prover(format!("cluster TCP: {error}"))
}

fn hash(bytes: &[u8]) -> Digest32 {
    Blake3Std::digest(bytes).into()
}

fn descriptor(plan: &Plan, index: usize) -> WireResult<Digest32> {
    let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&plan.groups[index])
        .map_err(|e| wire::invalid(e.to_string()))?;
    Ok(hash(&bytes))
}

fn read_input(
    reader: &mut Reader<'_>,
    deadline: Instant,
    attempt: Attempt,
    len: usize,
) -> WireResult<Vec<u8>> {
    let mut input = Vec::with_capacity(len);
    while input.len() < len {
        let (_, _, bytes) = reader.receive(deadline, Some(attempt), &[Kind::Input])?;
        let chunk: Vec<u8> = wire::decode(&bytes)?;
        if chunk.len() != (len - input.len()).min(wire::INPUT_CHUNK) {
            return Err(wire::invalid("invalid input chunk length"));
        }
        input.extend(chunk);
    }
    Ok(input)
}

/// The ELF's and the input's [`Kind::Input`] frames to every worker, each
/// worker's on a thread of its own holding that connection's outgoing state
/// for all of them ([`Connection::write_frames_held`]). Returns once every
/// thread holds its connection, so any later frame to a worker follows its
/// input. The threads are joined by the caller's scope.
fn ship_inputs_beside<'scope, 'env>(
    scope: &'scope std::thread::Scope<'scope, 'env>,
    coordinator: &'env Coordinator<'env>,
    elf: &'env [u8],
    input: &'env [u8],
) -> Vec<std::thread::ScopedJoinHandle<'scope, Result<(), Error>>> {
    let deadline = Instant::now() + coordinator.topology.startup;
    let (attempt, clock) = (coordinator.attempt, coordinator.clock);
    let handles: Vec<_> = coordinator
        .peers
        .iter()
        .enumerate()
        .map(|(id, socket)| {
            let (held_tx, held_rx) = mpsc::sync_channel::<()>(1);
            let handle = scope.spawn(move || {
                let frames = elf
                    .chunks(wire::INPUT_CHUNK)
                    .chain(input.chunks(wire::INPUT_CHUNK))
                    .map(|chunk| {
                        rkyv::to_bytes::<rkyv::rancor::Error>(&chunk.to_vec())
                            .map_err(|e| io::Error::other(e.to_string()))
                    });
                socket
                    .write_frames_held(deadline, Kind::Input, attempt, frames, || {
                        let _ = held_tx.send(());
                    })
                    .map_err(|why| fail(format!("worker {id} input: {why}")))?;
                clock.mark(format_args!("input-sent-W{id}"));
                Ok(())
            });
            // The thread holds the connection (or failed) before this returns.
            let _ = held_rx.recv();
            handle
        })
        .collect();
    handles
}

fn send_input(
    socket: &Connection,
    deadline: Instant,
    attempt: Attempt,
    input: &[u8],
) -> WireResult<()> {
    for chunk in input.chunks(wire::INPUT_CHUNK) {
        socket.send(deadline, attempt, Kind::Input, &chunk.to_vec())?;
    }
    Ok(())
}

struct CloseOnDrop<'a>(&'a [Connection]);

impl Drop for CloseOnDrop<'_> {
    fn drop(&mut self) {
        for peer in self.0 {
            peer.close();
        }
    }
}

fn connect(address: SocketAddr, deadline: Instant) -> WireResult<TcpStream> {
    loop {
        match TcpStream::connect_timeout(&address, wire::remaining(deadline)?) {
            Ok(stream) => return Ok(stream),
            Err(e) if e.kind() == io::ErrorKind::ConnectionRefused => {
                std::thread::sleep(wire::remaining(deadline)?.min(Duration::from_millis(20)));
            }
            Err(e) => return Err(e),
        }
    }
}

/// Connects every worker and sends [`Start`]; then the ELF and the input,
/// unless `inline` is false (they go out beside the execution,
/// [`ship_inputs_beside`], or not at all, [`INPUT_ON_WORKER`]).
#[allow(clippy::too_many_arguments)]
fn start_peers(
    topology: &Topology,
    attempt: Attempt,
    elf: &[u8],
    input: &[u8],
    profile: Digest32,
    start: &Start,
    inline: bool,
    clock: Clock,
    on_checked: &mut dyn FnMut(Clock),
    alone: Option<&super::cut::AloneRule>,
) -> WireResult<Vec<Connection>> {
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
    std::thread::scope(|scope| {
        let workers: Vec<_> = topology
            .endpoints
            .iter()
            .enumerate()
            .map(|(id, endpoint)| {
                scope.spawn(move || {
                    let run = || {
                        clock.mark(format_args!("wait-worker-connect-W{id}"));
                        let socket = wire::authenticate(
                            connect(endpoint.address, deadline)?,
                            deadline,
                            endpoint.token.as_ref().unwrap(),
                            &topology.context(id, &profile)?,
                            true,
                        )?;
                        clock.mark(format_args!("worker-connected-W{id}"));
                        // [`ALONE`]: Start waits for the decision; a block
                        // proved alone sends the worker StandDown instead.
                        match alone.map(|rule| rule.wait(deadline)) {
                            Some(super::cut::Decided::Alone { .. }) => {
                                socket.write_frame(deadline, Kind::StandDown, attempt, &[])?;
                                clock.mark(format_args!("stand-down-sent-W{id}"));
                                return Ok(socket);
                            }
                            Some(super::cut::Decided::Failed) => {
                                return Err(wire::invalid("no decision to split or not"));
                            }
                            Some(super::cut::Decided::Split { .. }) | None => {}
                        }
                        socket.send(deadline, attempt, Kind::Start, start)?;
                        clock.mark(format_args!("start-sent-W{id}"));
                        if inline {
                            send_input(&socket, deadline, attempt, elf)?;
                            send_input(&socket, deadline, attempt, input)?;
                            clock.mark(format_args!("input-sent-W{id}"));
                        }
                        Ok(socket)
                    };
                    run().map_err(|why: io::Error| {
                        wire::invalid(format!("worker {id} startup: {why}"))
                    })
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
}

impl<'a> Coordinator<'a> {
    pub(in crate::block_whir) fn start(
        topology: &'a Topology,
        elf: &[u8],
        input: &[u8],
        opts: &ProofOptions,
        format: &BlockFormat,
        options: &BlockOptions,
    ) -> Result<Self, Error> {
        Self::start_as(
            topology,
            elf,
            input,
            opts,
            format,
            options,
            false,
            &mut |_| {},
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn start_as(
        topology: &'a Topology,
        elf: &[u8],
        input: &[u8],
        opts: &ProofOptions,
        format: &BlockFormat,
        options: &BlockOptions,
        range_levels: bool,
        on_checked: &mut dyn FnMut(Clock),
        alone: Option<&super::cut::AloneRule>,
    ) -> Result<Self, Error> {
        let attempt = wire::random().map_err(fail)?;
        let clock = if topology.cuts.is_some() {
            let clock = Clock::new(Instant::now(), attempt, None);
            clock.mark("attempt-start");
            clock
        } else {
            Clock::default()
        };
        let trace_seed =
            if std::env::var("LAMBDA_VM_FIXED_TRACE_HASH").is_ok_and(|value| value.trim() == "1") {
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
        for value in &mut settings[REQUIRED_BUILD_SETTINGS..] {
            if value.as_deref() != Some("1") {
                *value = None;
            }
        }
        while settings.len() > REQUIRED_BUILD_SETTINGS && settings.last() == Some(&None) {
            settings.pop();
        }
        if let Some(cuts) = &topology.cuts {
            range::validate_cuts(
                cuts,
                validate_options(options).map_err(fail)?,
                options.max_rows.cpu,
            )?;
        }
        let start = Start {
            range_levels,
            cuts: topology.cuts.clone(),
            trace_seed,
            options: options.clone(),
            settings,
            elf_len: elf.len(),
            input_len: input.len(),
            elf_hash: hash(elf),
            input_hash: hash(input),
            input_shipped: setting(INPUT_ON_WORKER).as_deref() != Some("1"),
        };
        // Beside the execution only on the range path, which joins the
        // shipping threads ([`prove_range_levels`]).
        let inline = start.input_shipped && !(range_levels && input_beside());
        let peers = start_peers(
            topology,
            attempt,
            elf,
            input,
            profile(opts, format),
            &start,
            inline,
            clock,
            on_checked,
            alone,
        )
        .map_err(fail)?;
        Ok(Self {
            topology,
            attempt,
            start,
            peers,
            commit_deadline: Instant::now() + topology.commit,
            clock,
        })
    }

    pub(in crate::block_whir) fn workers(&self) -> usize {
        self.peers.len()
    }

    pub(in crate::block_whir) fn trace_seed(&self) -> [u8; 16] {
        self.start.trace_seed
    }

    pub(in crate::block_whir) fn cuts(&self) -> Option<&[usize]> {
        self.start.cuts.as_deref()
    }

    pub(in crate::block_whir) fn settings(&self) -> Arc<[Option<String>]> {
        self.start.settings.clone().into()
    }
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
                                Kind::Committed => &[self.reply, self.end, Kind::Witness],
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
                            return Err(wire::invalid(format!("worker {id} {}: {e}", self.name)));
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
    Opened(Parts),
}

/// The statement, its leaf map, the join's (or one leaf's) proof and each
/// leaf's points (none for one leaf), with a retained join level when opted in.
type RangeLevels = (
    OwnedBlockStatement,
    Option<LeafMap>,
    WlfmProof,
    cluster_levels::LeafPoints,
    Option<cluster_levels::JoinLevel>,
);

enum Proved {
    Base(BlockWhirProof<LocalArgues>),
    Levels(RangeLevels),
}

impl Proved {
    fn base(self) -> Result<BlockWhirProof<LocalArgues>, Error> {
        match self {
            Self::Base(proof) => Ok(proof),
            Self::Levels(_) => Err(fail("expected a base proof")),
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(in crate::block_whir) fn prove<H: multilinear::whir_hash::WhirHash>(
    coordinator: &Coordinator<'_>,
    plan: Plan,
    laid: Laid,
    elf: &[u8],
    opts: &ProofOptions,
    format: &BlockFormat,
    on_statement: StatementObserver<'_>,
    on_group: GroupObserver<'_>,
    stamps: &mut BlockStamps,
    local_owned: Option<Owned<'_>>,
) -> Result<BlockWhirProof<LocalArgues>, Error> {
    prove_as::<H>(
        coordinator,
        plan,
        laid,
        elf,
        opts,
        format,
        on_statement,
        on_group,
        stamps,
        local_owned.map_or(OwnCommits::None, OwnCommits::Ready),
        None,
        None,
        ReceiptPrep::default(),
    )
    .and_then(Proved::base)
    .inspect_err(|_| mark_failed())
}

/// The coordinator's own commitments, for [`prove_as`]: none (a replica
/// coordinator's), in hand, or still committing on their thread, joined
/// once the receipts' preparation is done, just before its own slots are
/// filled ([`RECEIPT_PREP_BESIDE`]).
enum OwnCommits<'a, 'f> {
    None,
    Ready(Owned<'a>),
    Pending(Box<dyn FnOnce() -> Result<Owned<'a>, Error> + 'f>),
}

struct PreparedFrame<H: multilinear::whir_hash::WhirHash> {
    frame: BlockFrame,
    groups: Vec<GroupPrepared<H>>,
    roots: Vec<PreparedRoots>,
}

impl<H: multilinear::whir_hash::WhirHash> PreparedFrame<H> {
    fn derive(
        laid: &Laid,
        statement: BlockStatement<'_>,
        elf: &[u8],
        opts: &ProofOptions,
        format: &BlockFormat,
        clock: Clock,
        on_card: bool,
    ) -> Result<Self, Error> {
        let (frame, stacks) = Self::stacks(laid, statement, elf, opts, format, clock)?;
        let (groups, roots) = Self::commit(stacks, &frame.config, clock, on_card)?;
        Ok(Self {
            frame,
            groups,
            roots,
        })
    }

    /// The block's frame and its prepared groups' stacks (the ELF's DECODE
    /// columns and dense data pages, grouped as the plan groups them).
    fn stacks(
        laid: &Laid,
        statement: BlockStatement<'_>,
        elf: &[u8],
        opts: &ProofOptions,
        format: &BlockFormat,
        clock: Clock,
    ) -> Result<(BlockFrame, Vec<GroupStack>), Error> {
        let mut laps = Vec::new();
        let frame = block_frame_laps(statement, elf, opts, format, Some(&mut laps))?;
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

    /// The prepared groups committed, on the host (the verifier's way) or,
    /// `on_card` ([`PREPARED_ON_OWN_CARD`]), on this thread's card: the same
    /// roots.
    fn commit(
        stacks: Vec<GroupStack>,
        config: &ChainConfig,
        clock: Clock,
        on_card: bool,
    ) -> Result<(Vec<GroupPrepared<H>>, Vec<PreparedRoots>), Error> {
        let groups = if on_card {
            commit_groups::<H>(stacks, config)?
        } else {
            commit_groups_on_host::<H>(stacks, config)?
        };
        // A coordinator that seals a prepared root one bit off its stack's
        // tree, the same in the plan it seals and in its own receipts.
        #[cfg(test)]
        let groups = {
            let mut groups = groups;
            if WRONG_PREPARED_ROOT.load(Ordering::Relaxed)
                && let Some(root) = groups.first_mut().and_then(|g| g.roots.first_mut())
            {
                root[0] ^= 1;
            }
            groups
        };
        let roots = prepared_roots(&groups);
        clock.mark("prepared-roots-done");
        Ok((groups, roots))
    }
}

/// How [`prove_as`] prepares the receipts when it derives the prepared
/// commitments itself: whether they are committed on the card (else the
/// host), and whether the receipts' preparation runs beside that commit.
#[derive(Clone, Copy, Default)]
struct ReceiptPrep {
    on_card: bool,
    beside: bool,
}

type OpenedGroup<'a> = dyn Fn(usize, Parts) + Sync + 'a;

#[allow(clippy::too_many_arguments)]
fn open_owner<H: multilinear::whir_hash::WhirHash>(
    owned: Owned<'_>,
    config: &ChainConfig,
    post: &H::Sponge,
    challenges: multilinear_block::replica::Challenges<E>,
    prepared: &[multilinear_block::BlockPrepared<'_, F, H>],
    clock: Clock,
    card: Option<usize>,
    deliver: Option<&OpenedGroup<'_>>,
) -> Result<Vec<(usize, Parts)>, Error> {
    let refusals_before = multilinear::gpu::room_turn_refusals();
    let opened = Mutex::new(std::collections::BTreeMap::new());
    let mut tail = multilinear_block::OpeningTail::default();
    let groups = BlockCommitted::open_replica_groups::<H, _>(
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
    clock.mark_with("owner-groups", format_args!(
        " groups={} lane-done={lane_done} overlaps={overlaps} refusals={refusals} ledger-peak={peak} budget={budget} tail={returned:.6} callback={callback:.6} tail-prepared-drop={prepared_drop:.6} tail-group-release={group_release:.6} tail-driver={:.6} tail-driver-joins={joins} tail-worker-join={:.6} tail-collector-join={:.6} tail-scope={:.6} tail-return={:.6} tail-memory-log={:.6} tail-assemble={:.6} tail-spill-drop={:.6} tail-table-drop={:.6}",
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
    } else if fault_is("group-shape") {
        parts.tables.pop().expect("per-table fixture");
    }
    parts
}

#[allow(clippy::too_many_arguments)]
fn prove_as<H: multilinear::whir_hash::WhirHash>(
    coordinator: &Coordinator<'_>,
    plan: Plan,
    laid: Laid,
    elf: &[u8],
    opts: &ProofOptions,
    format: &BlockFormat,
    on_statement: StatementObserver<'_>,
    on_group: GroupObserver<'_>,
    stamps: &mut BlockStamps,
    own_commits: OwnCommits<'_, '_>,
    prepared_frame: Option<PreparedFrame<H>>,
    own_leaf: Option<Assigned<'_>>,
    receipt_prep: ReceiptPrep,
) -> Result<Proved, Error> {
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
    // The frame, and the prepared commitments: given, or derived here (their
    // commit beside the receipts' preparation under `receipt_prep.beside`).
    let (frame, given, stacks) = match prepared_frame {
        Some(PreparedFrame {
            frame,
            groups,
            roots,
        }) => (frame, Some((groups, roots)), None),
        None => {
            let (frame, stacks) =
                PreparedFrame::<H>::stacks(&laid, statement, elf, opts, format, clock)?;
            (frame, None, Some(stacks))
        }
    };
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
            local_digests::<H::Sponge>(&laid.groups, &frame.shapes, |i| airs.get(i).copied())?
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
    let commit_prepared =
        |stacks| PreparedFrame::<H>::commit(stacks, &frame.config, clock, receipt_prep.on_card);
    let ready = match (given, stacks) {
        (Some(given), _) => (given, prelude()?),
        (None, Some(stacks)) if receipt_prep.beside => std::thread::scope(|scope| {
            // On the card this thread uses (the coordinator's).
            let committed = scope.spawn(multilinear::gpu::inherit_card(move || {
                commit_prepared(stacks)
            }));
            let prelude = prelude();
            let committed = committed
                .join()
                .map_err(|_| fail("prepared commit thread panicked"))?;
            Ok::<_, Error>((committed?, prelude?))
        })?,
        (None, Some(stacks)) => {
            let committed = commit_prepared(stacks)?;
            (committed, prelude()?)
        }
        (None, None) => unreachable!("a frame comes with its prepared commitments or stacks"),
    };
    let ((prepared, prepared_roots), (layouts, fixed, digests, descriptors)) = ready;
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
    let mut witnesses = vec![false; peers.len()];
    let mut receipts_from = vec![false; peers.len()];
    let expected_witness = matches!(own_commits, OwnCommits::None)
        .then(|| plan.witness_digest())
        .transpose()?;
    let check_owner = |id, group, digest| {
        if plan.owners.get(group) != Some(&id) || descriptors.get(group) != Some(&digest) {
            return Err(wire::invalid(
                "group disagrees with authenticated assignment",
            ));
        }
        Ok(())
    };
    // Under range levels a worker sends each receipt before Assign, under its
    // group's index in its range: the plan places it. The seal reads the
    // slots in the plan's order, whatever order the receipts arrive in.
    let by_owner = coordinator.start.range_levels;
    let mut places: Vec<Vec<usize>> = vec![Vec::new(); peers.len()];
    if by_owner {
        for (group, &owner) in plan.owners.iter().enumerate() {
            if let Some(owned) = places.get_mut(owner) {
                owned.push(group);
            }
        }
    }
    let place = |id: usize, group: usize| -> WireResult<usize> {
        if !by_owner {
            return Ok(group);
        }
        places
            .get(id)
            .and_then(|owned| owned.get(group))
            .copied()
            .ok_or_else(|| wire::invalid("group disagrees with authenticated assignment"))
    };
    let assignment = rkyv::to_bytes::<rkyv::rancor::Error>(&plan).map_err(fail)?;
    let local_owned = match own_commits {
        OwnCommits::None => None,
        OwnCommits::Ready(owned) => Some(owned),
        OwnCommits::Pending(join) => {
            let owned = join()?;
            clock.mark("own-commits-joined");
            Some(owned)
        }
    };
    for (group, committed) in local_owned.iter().flatten() {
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
    let mut admit = |id: usize, kind: Kind, bytes: &AlignedVec| -> WireResult<()> {
        if kind == Kind::Witness {
            if witnesses[id] || expected_witness.is_none_or(|expected| bytes[..] != expected) {
                return Err(wire::invalid(
                    "replica witness digest disagrees with coordinator",
                ));
            }
            witnesses[id] = true;
            return Ok(());
        }
        if expected_witness.is_some() && !witnesses[id] {
            return Err(wire::invalid("missing replica witness digest"));
        }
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
            |_, socket, deadline| {
                if expected_witness.is_some() {
                    socket.write_frame(deadline, Kind::Assign, attempt, &assignment)?;
                }
                Ok(())
            },
            |id, kind, bytes| {
                #[cfg(test)]
                if held_order.is_some() {
                    held.push((id, kind, bytes.clone()));
                    return Ok(());
                }
                admit(id, kind, bytes)
            },
        )
        .map_err(fail)?;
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
    if expected_witness.is_some() && !witnesses.iter().all(|&received| received) {
        return Err(fail("missing replica witness digest"));
    }
    clock.mark("seal-start");
    let mut receipts = Vec::with_capacity(slots.len());
    for slot in &slots {
        match slot {
            Slot::Committed(receipt) => receipts.push(receipt.clone()),
            _ => return Err(fail("missing commitment")),
        }
    }
    clock.mark("receipts-gathered");
    let (roots, answers, bind, post) = {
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
        let (roots, answers) = sealed.front();
        let mut post = H::sponge();
        let challenges = sealed.replay(&mut post);
        let digest = sealed.digest();
        #[cfg(test)]
        SEAL_DIGEST.with(|sealed| sealed.set(Some(digest)));
        (
            roots,
            answers,
            Bind {
                leaf_statement: coordinator.start.range_levels.then(|| statement.to_owned()),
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
    let mut statement_sent = false;
    let begin = Instant::now();
    let sealed = rkyv::to_bytes::<rkyv::rancor::Error>(&bind).map_err(fail)?;
    clock.mark("bind-encode-done");
    let local_post = post.clone();
    let open_local = |local_post, leaf_groups: Option<&LeafGroups>| {
        clock.mark("base-openings-start");
        let reply = |group, parts| GroupReply {
            group,
            descriptor: descriptors[group],
            plan: bind.digest,
            parts,
        };
        let mut replies = Vec::new();
        if range::owner_groups() && coordinator.start.cuts.is_some() {
            let owned = local_owned.unwrap_or_default();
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
            let deliver = |group, parts| {
                if let Some(tx) = leaf_groups {
                    tx.send((group, parts));
                }
            };
            let groups = open_owner::<H>(
                owned,
                &frame.config,
                &local_post,
                bind.challenges,
                &openings,
                clock,
                None,
                leaf_groups.map(|_| &deliver as &OpenedGroup<'_>),
            )?;
            if leaf_groups.is_none() {
                replies.extend(groups.into_iter().map(|(group, parts)| reply(group, parts)));
                clock.mark("base-openings-end");
            } else {
                clock.mark("base-openings-end");
                // The results were already delivered by the callbacks.
                // The unused return values still have their own allocations.
                let start = Instant::now();
                drop(groups);
                clock.mark_with(
                    "opened-parts-dropped",
                    format_args!(" seconds={:.6}", start.elapsed().as_secs_f64()),
                );
            }
            return Ok(replies);
        }
        for (group, committed) in local_owned.into_iter().flatten() {
            let opened = Instant::now();
            let start = shapes[group].0.start;
            let prepared = prepared.iter().find(|p| p.group == group);
            let borrowed =
                prepared.map_or_else(Vec::new, |p| multilinear::stacking::borrow(&p.columns));
            let opening: Vec<_> = prepared
                .iter()
                .map(|p| multilinear_block::BlockPrepared {
                    card: 0,
                    group: 0,
                    tables: settled
                        .iter()
                        .find(|check| check.group == group)
                        .unwrap()
                        .tables
                        .iter()
                        .map(|&(index, len)| (index - start, len))
                        .collect(),
                    commitment: (&p.commitment).into(),
                    columns: &borrowed,
                    packed: None,
                })
                .collect();
            let (parts, _) = committed
                .open_replica_group::<H, _>(
                    group,
                    &frame.config,
                    &local_post,
                    bind.challenges,
                    &opening,
                )
                .map_err(|e| fail(format_args!("coordinator group {group}: {e:?}")))?;
            clock.opened(group, opened);
            if let Some(tx) = leaf_groups {
                tx.send((group, parts));
            } else {
                replies.push(reply(group, parts));
            }
        }
        clock.mark("base-openings-end");
        Ok::<_, Error>(replies)
    };
    if coordinator.start.range_levels {
        let (map, owners) = LeafMap::from_owners(&plan.owners, peers.len() + 1).map_err(fail)?;
        let early_deadline = if setting("LAMBDA_VM_CLUSTER_EARLY_BIND").as_deref() != Some("0") {
            let deadline = Instant::now() + topology.open;
            std::thread::scope(|scope| {
                let sealed = &sealed;
                let writers: Vec<_> = peers
                    .iter()
                    .enumerate()
                    .map(|(id, peer)| {
                        scope.spawn(move || {
                            peer.write_frame(deadline, Kind::Bind, attempt, sealed)
                                .map_err(fail)?;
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
            Some(deadline)
        } else {
            None
        };
        let derive_plan = || {
            let plan = cluster_levels::cluster_plan(
                elf,
                opts,
                format,
                statement,
                Some(&prepared_roots),
                map.as_ref(),
            )
            .map_err(fail)?;
            mark_plan_done(clock);
            Ok(plan)
        };
        let mut join_level = None;
        let (proof, points) = open_levels(
            coordinator,
            derive_plan,
            &owners,
            &bind,
            &sealed,
            early_deadline,
            |tx| open_local(local_post, Some(&tx)).map(drop),
            own_leaf,
            &mut join_level,
        )?;
        return Ok(Proved::Levels((
            statement.to_owned(),
            map,
            proof,
            points,
            join_level,
        )));
    }
    let open = Phase {
        name: "open",
        reply: Kind::Result,
        end: Kind::OpenedAll,
        duration: topology.open,
        peers,
        attempt,
    };
    let mut completed = vec![0; peers.len()];
    let mut result_bytes = 0;
    let mut admit = |id, reply: GroupReply| -> WireResult<()> {
        let GroupReply {
            group,
            descriptor,
            plan,
            parts,
        } = reply;
        check_owner(id, group, descriptor)?;
        let Slot::Committed(receipt) = &slots[group] else {
            return Err(wire::invalid("duplicate or uncommitted group result"));
        };
        let (range, _, _, prepared, shape) = &shapes[group];
        if plan != bind.digest || !shape.check(&parts) {
            return Err(wire::invalid(
                "result disagrees with sealed plan or proof shape",
            ));
        }
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            replica::verify_group::<F, E, _, H>(
                group,
                receipt,
                &parts,
                &statements[range.clone()],
                range.start,
                *prepared,
                &frame.stack_layouts[group],
                &frame.domains[group],
                &frame.config,
                &post,
                &bind.challenges,
                buses,
            )
        }))
        .map_err(|_| {
            wire::invalid(format!(
                "group {group} verification failed on malformed data"
            ))
        })?
        .map_err(|e| wire::invalid(format!("group {group} verification: {e:?}")))?;
        if !statement_sent {
            // Avoid starting speculative recursion if the opening phase
            // fails before delivering a group.
            on_statement(statement, &prepared_roots);
            statement_sent = true;
        }
        on_group(parts.view(group, &roots, &answers));
        slots[group] = Slot::Opened(parts);
        if let Some(count) = completed.get_mut(id) {
            *count += 1;
        }
        Ok(())
    };
    let local = std::thread::scope(|scope| {
        let local = scope.spawn(move || open_local(local_post, None));
        let remote = open
            .run(
                |id, socket, deadline| {
                    socket.write_frame(deadline, Kind::Bind, attempt, &sealed)?;
                    clock.mark(format_args!("bind-sent-W{id}"));
                    Ok(())
                },
                |id, _, bytes| {
                    result_bytes += bytes.len();
                    if result_bytes > 512 << 20 {
                        return Err(wire::invalid("attempt exceeds result byte budget"));
                    }
                    admit(id, wire::decode(bytes)?)
                },
            )
            .map_err(fail);
        remote?;
        local
            .join()
            .map_err(|_| fail("coordinator opening thread panicked"))?
    })?;
    for reply in local {
        admit(peers.len(), reply).map_err(fail)?;
    }
    let mut tables = Vec::new();
    let mut columns = Vec::new();
    let mut argues = Vec::new();
    let mut openings = Vec::new();
    let mut local = Vec::new();
    for slot in slots {
        let Slot::Opened(parts) = slot else {
            return Err(fail("missing opening"));
        };
        tables.extend(parts.tables);
        columns.push(parts.opening);
        argues.extend(parts.argue);
        openings.extend(parts.prepared);
        if format.local_lookups() {
            local.push(parts.local.unwrap_or_default());
        }
    }
    finish_peers(coordinator);
    eprintln!("BLOCK CLUSTER TCP: completed groups by worker {completed:?}");
    stamps.phase_b = begin.elapsed().as_secs_f64();
    stamps.tables = laid.shapes.len();
    stamps.cells = laid.shapes.iter().map(|&(width, n)| width << n).sum();
    Ok(Proved::Base(BlockWhirProof {
        proof: MultiProof {
            roots,
            tables,
            columns,
            preprocessed: None,
        },
        table_num_vars,
        runtime_page_ranges: laid.runtime_page_ranges,
        table_counts: laid.table_counts,
        public_output: laid.public_output,
        num_private_input_pages: laid.num_private_input_pages,
        groups: laid.groups,
        prepared: openings,
        argues,
        commit_ood: answers,
        fused_memory: laid.fused_memory,
        word_memory: laid.word_memory,
        call_tables: laid.call_tables,
        local,
    }))
}

fn finish_peers(coordinator: &Coordinator<'_>) {
    let finish_deadline = Instant::now() + coordinator.topology.startup.min(FINISH_TIMEOUT);
    let attempt = coordinator.attempt;
    let clock = coordinator.clock;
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

fn range_leaf_inputs(
    derive: impl FnOnce() -> Result<(WhirBlockPlan, usize), Error> + Send,
    open: impl FnOnce(LeafGroups) -> Result<(), Error>,
    bind: &Bind,
    at_bind: bool,
    assigned: Option<Assigned<'_>>,
    clock: Clock,
) -> Result<(WhirBlockPlan, usize, LeafPrebuild, LeafArena), Error> {
    let stream = setting(STREAM_LEAF).as_deref() != Some("0");
    let validate_beside = setting(VALIDATE_BESIDE).as_deref() != Some("0");
    let (tx, rx) = mpsc::channel();
    let tx = LeafGroups { tx, clock };
    let build = move |assigned: Option<(WhirBlockPlan, usize, Fill<'_>)>| {
        let (plan, leaf, fill) = match assigned {
            Some(early) => early,
            None => {
                let (plan, leaf) = derive()?;
                (plan, leaf, Fill::Derive)
            }
        };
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
                    &parts.tables,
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
        let (pre, arena) = match fill {
            Fill::Marked(prebuild) => prebuild.fill(stream, clock, pieces).map_err(fail)?,
            Fill::Derive => cluster_levels::prepare_range_leaf(
                &plan,
                leaf,
                stream,
                validate_beside,
                clock,
                pieces,
            )
            .map_err(fail)?,
            Fill::Compiled(compiled, chain) => {
                let arena = compiled.fill(stream, clock, pieces).map_err(fail)?;
                let LeafChain::Compiled(pre) =
                    chain.join().map_err(|_| fail("leaf prebuild panicked"))??
                else {
                    return Err(fail("the leaf chain ended without its prebuild"));
                };
                clock.mark("leaf-prebuild-joined");
                (compiled.join(*pre).map_err(fail)?, arena)
            }
        };
        clock.mark("leaf-arena-done");
        Ok((plan, leaf, pre, arena))
    };
    // The chain's plan is checked against Bind before its fill starts: after
    // the prebuild, or (early) as soon as the program is handed over.
    let take_assigned = move || -> Result<Option<(WhirBlockPlan, usize, Fill<'_>)>, Error> {
        let Some(Assigned { chain, early }) = assigned else {
            return Ok(None);
        };
        let (statement, plan, leaf, fill) = match early {
            Some(early) => match early.recv() {
                Ok(EarlyLeaf {
                    statement,
                    plan,
                    leaf,
                    compiled,
                }) => (statement, plan, leaf, Fill::Compiled(compiled, chain)),
                Err(_) => {
                    chain.join().map_err(|_| fail("leaf prebuild panicked"))??;
                    return Err(fail("the leaf chain ended without its program"));
                }
            },
            None => match chain
                .join()
                .map_err(|_| fail("worker leaf prebuild panicked"))??
            {
                LeafChain::Marked(early) => {
                    let AssignedLeaf {
                        statement,
                        plan,
                        leaf,
                        prebuild,
                    } = *early;
                    (statement, plan, leaf, Fill::Marked(Box::new(prebuild)))
                }
                LeafChain::Compiled(_) => {
                    return Err(fail("the leaf chain handed over no program"));
                }
            },
        };
        let sealed = bind
            .leaf_statement
            .as_ref()
            .ok_or_else(|| fail("missing leaf statement"))?;
        let early_bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&statement).map_err(fail)?;
        let sealed_bytes = rkyv::to_bytes::<rkyv::rancor::Error>(sealed).map_err(fail)?;
        if early_bytes.as_slice() != sealed_bytes.as_slice()
            || !plan
                .prepared()
                .iter()
                .map(|p| (p.group, p.roots.as_slice()))
                .eq(bind
                    .plan
                    .groups
                    .iter()
                    .enumerate()
                    .filter(|(_, g)| !g.prepared_roots.is_empty())
                    .map(|(g, reply)| (g, reply.prepared_roots.as_slice())))
        {
            return Err(fail("Assign leaf front disagrees with Bind"));
        }
        clock.mark("leaf-assign-checked");
        Ok(Some((plan, leaf, fill)))
    };
    if stream || at_bind {
        let settings = witness_settings();
        std::thread::scope(|scope| {
            let host = scope.spawn(|| {
                // Assign builds on the host lane. Without an early program the
                // chain is joined before the fill takes the lane; with one,
                // the fill runs on its own lane beside the prebuild.
                let assigned = take_assigned()?;
                let lane = match &assigned {
                    Some((_, _, Fill::Compiled(..))) => Lane::Stream,
                    _ => Lane::Host,
                };
                on_lane(lane, settings, || build(assigned))
            });
            let opened = open(tx);
            let result = host.join().map_err(|_| fail("leaf preparation panicked"));
            opened?;
            result?
        })
    } else {
        open(tx)?;
        build(take_assigned()?)
    }
}

fn build_beside_openings<T: Send>(
    settings: Option<Arc<[Option<String>]>>,
    build: impl FnOnce() -> Result<T, Error> + Send,
) -> Result<T, Error> {
    on_lane(Lane::Host, settings, build)
}

/// The host lanes a leaf runs on beside the base openings.
#[derive(Clone, Copy)]
enum Lane {
    /// The leaf chain: plan, emit, compile, prebuild, validation, and the
    /// streamed fill unless [`Lane::Stream`] takes it.
    Host,
    /// The streamed fill of a program handed over early ([`LEAF_FILL_EARLY`]).
    Stream,
}

fn on_lane<T: Send>(
    lane: Lane,
    settings: Option<Arc<[Option<String>]>>,
    build: impl FnOnce() -> Result<T, Error> + Send,
) -> Result<T, Error> {
    let build = || with_settings(settings, || crate::base_only::with_blake3_levels(build));
    // Reserve a single host lane for the early chain, including its Rayon work.
    // The base openings continue to use the prover's pool. The lane is one
    // pool for the whole process: a pool built per call with
    // `use_current_thread` leaks its registry (rayon-core 1.13), once per leaf
    // per attempt. Two callers at once take turns on the lane.
    #[cfg(feature = "parallel")]
    {
        type Pool = OnceLock<Result<rayon::ThreadPool, String>>;
        static HOST_LANE: Pool = OnceLock::new();
        static STREAM_LANE: Pool = OnceLock::new();
        let (pool, name) = match lane {
            Lane::Host => (&HOST_LANE, "cluster-host-lane"),
            Lane::Stream => (&STREAM_LANE, "cluster-stream-lane"),
        };
        pool.get_or_init(|| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(leaf_lane_threads())
                .thread_name(move |_| name.into())
                .start_handler(move |_| {
                    if matches!(lane, Lane::Host) {
                        HOST_LANE_THREADS.fetch_add(1, Ordering::Relaxed);
                    }
                })
                .build()
                .map_err(|e| e.to_string())
        })
        .as_ref()
        .map_err(|e| fail(format!("host lane pool: {e}")))?
        .install(build)
    }
    #[cfg(not(feature = "parallel"))]
    {
        let _ = lane;
        build()
    }
}

/// `LAMBDA_VM_CLUSTER_LEAF_LANE_THREADS=n` (1 to 16, read once a process):
/// the host lane the leaf chain runs on (its plan, emit, compile, prebuild,
/// validation and streamed execution) is `n` threads wide instead of one, so
/// the chain's own Rayon work spreads beside the base openings.
#[cfg(feature = "parallel")]
fn leaf_lane_threads() -> usize {
    std::env::var("LAMBDA_VM_CLUSTER_LEAF_LANE_THREADS")
        .ok()
        .and_then(|word| word.trim().parse::<usize>().ok())
        .filter(|n| (1..=16).contains(n))
        .unwrap_or(1)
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
    bound: stark::config::Commitment,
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
    last: LastLevel,
    clock: Clock,
    proofs: Option<mpsc::Receiver<cluster_levels::JoinInput>>,
    pieces: bool,
    local_free: Option<mpsc::Receiver<()>>,
    checks_beside: bool,
    defer_proofs: bool,
) -> Result<(Vec<WlfmChild>, BuiltJoin), Error> {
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
    let streamed = proofs.is_some();
    let mut level = cluster_levels::build_early_join(
        &children,
        &layout,
        rounds,
        last,
        Some(bounds.join),
        clock,
        setting(VALIDATE_BESIDE).as_deref() != Some("0"),
        proofs.map(|proofs| (proofs, pieces, defer_proofs)),
    )
    .map_err(fail)?;
    // In pieces, the join is proved here once its execution is filled: the
    // last leaf's proof is read afterwards, for its points and its check.
    if pieces && streamed {
        // The coordinator's own leaf in pieces: its prove holds the card
        // until it returns.
        if let Some(free) = local_free {
            free.recv()
                .map_err(|_| fail("the coordinator's leaf ended before its prove returned"))?;
            clock.mark("join-local-card-free");
        }
        level.prove_filled(clock, checks_beside).map_err(fail)?;
    }
    Ok((children, level))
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
    sealed: &[u8],
    early_deadline: Option<Instant>,
    open_local: impl FnOnce(LeafGroups) -> Result<(), Error> + Send,
    own_leaf: Option<Assigned<'_>>,
    retained: &mut Option<cluster_levels::JoinLevel>,
) -> Result<(WlfmProof, cluster_levels::LeafPoints), Error> {
    let clock = coordinator.clock;
    let local = coordinator.peers.len();
    let local_leaf = owners
        .iter()
        .position(|&id| id == local)
        .ok_or_else(|| fail("the terminal machine has no leaf"))?;
    let mut proofs: Vec<Option<WlfmProof>> = coordinator.peers.iter().map(|_| None).collect();
    let mut legacy_artifacts: Vec<Option<LeafArtifacts>> =
        coordinator.peers.iter().map(|_| None).collect();
    let mut received_artifacts = vec![None; coordinator.peers.len()];
    let last = LastLevel::pinned(WlfmFamily::B3);
    enum Local {
        Closed(WlfmProof),
        Leaf(Box<(WlfmChild, WlfmProof)>),
        Streamed,
    }
    let phase = Phase {
        name: "leaf",
        reply: Kind::Leaf,
        end: Kind::OpenedAll,
        duration: coordinator.topology.open,
        peers: &coordinator.peers,
        attempt: coordinator.attempt,
    };
    let at_bind = early_deadline.is_some() && setting(LEAF_AT_BIND).as_deref() == Some("1");
    let closed = owners.len() == 1;
    let early_join = !closed && setting(EARLY_JOIN_ENV).as_deref() == Some("1");
    let stream_join = early_join && setting(STREAM_JOIN).as_deref() != Some("0");
    let leaf_pieces = stream_join && setting(LEAF_PIECES).as_deref() == Some("1");
    let own_pieces = leaf_pieces && setting(OWN_LEAF_PIECES).as_deref() == Some("1");
    let proof_first = setting(LEAF_PROOF_FIRST).as_deref() == Some("1");
    let defer_proofs = setting(JOIN_PROOFS_AFTER_FILL).as_deref() == Some("1");
    let checks_beside = leaf_pieces && setting(LEAF_CHECKS_BESIDE_JOIN).as_deref() == Some("1");
    let (free_tx, free_rx) = mpsc::channel::<()>();
    let (free_tx, free_rx) = if leaf_pieces && (own_pieces || proof_first) {
        (Some(free_tx), Some(free_rx))
    } else {
        (None, None)
    };
    let mut piece_bytes = vec![0usize; coordinator.peers.len()];
    let mut streamed_proofs = vec![None; coordinator.peers.len()];
    let (plan, local, built_join) = std::thread::scope(|scope| {
        let (artifacts_tx, artifacts_rx) = mpsc::channel();
        let artifacts_tx = early_join.then_some(artifacts_tx);
        let local_artifacts = artifacts_tx.clone();
        let (proof_tx, proof_rx) = mpsc::channel();
        let proof_tx = stream_join.then_some(proof_tx);
        let local_proofs = proof_tx.clone();
        // A panic in the join build is an error of this attempt: the fallback
        // runs, the process does not unwind.
        let join = early_join.then(|| {
            scope.spawn(move || {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    build_join_from_artifacts(
                        artifacts_rx,
                        owners,
                        local_leaf,
                        local,
                        last,
                        clock,
                        stream_join.then_some(proof_rx),
                        leaf_pieces,
                        free_rx,
                        checks_beside,
                        defer_proofs,
                    )
                }))
                .unwrap_or_else(|_| Err(fail("join build thread panicked")))
            })
        });
        let local_proof = scope.spawn(move || {
            let (plan, _, pre, arena) = with_settings(Some(coordinator.settings()), || {
                range_leaf_inputs(
                    || Ok((derive_plan()?, local_leaf)),
                    open_local,
                    bind,
                    at_bind,
                    own_leaf,
                    clock,
                )
            })?;
            let proof = if closed {
                cluster_levels::prove_closed_leaf(&plan, pre, last, clock, |level| {
                    arena.prove(level, clock)
                })
                .map(Local::Closed)
                .map_err(fail)
            } else {
                // The coordinator's own leaf lands whole, from its proof, or
                // ([`OWN_LEAF_PIECES`]) in pieces as it is proved; either way
                // the join proves only once this leaf's prove has let the card
                // go.
                let own_sink = local_proofs.clone().filter(|_| own_pieces).map(|tx| {
                    move |out: cluster_levels::LeafOut| {
                        if let cluster_levels::LeafOut::Piece(index, words) = out {
                            let bytes = std::mem::size_of_val(words.as_slice());
                            clock.mark_with(
                                format_args!("leaf-piece-handoff-local-{index}"),
                                format_args!(" leaf={local_leaf} bytes={bytes}"),
                            );
                            let _ =
                                tx.send(cluster_levels::JoinInput::Piece(local_leaf, index, words));
                        }
                    }
                });
                let mut deliver = |_: &WlfmChild, proof| {
                    if let Some(tx) = &local_proofs {
                        clock.mark("leaf-received-local");
                        clock.mark_with(
                            "leaf-proof-handoff-local",
                            format_args!(" leaf={local_leaf}"),
                        );
                        let _ = tx.send(cluster_levels::JoinInput::Proof(local_leaf, proof));
                    }
                    Ok(())
                };
                let proved = cluster_levels::prove_leaf_with_artifacts(
                    &plan,
                    local_leaf,
                    pre,
                    arena,
                    clock,
                    |child| {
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
                    own_sink
                        .as_ref()
                        .map(|sink| sink as cluster_levels::LeafSink<'_>),
                    (proof_first && local_proofs.is_some())
                        .then_some(&mut deliver as cluster_levels::LeafProofSink<'_>),
                );
                if let Some(free) = free_tx {
                    let _ = free.send(());
                }
                let (child, proof) = proved.map_err(fail)?;
                if local_proofs.is_some() {
                    if let Some(proof) = proof {
                        deliver(&child, proof).map_err(fail)?;
                    }
                    Ok::<_, Error>(Local::Streamed)
                } else {
                    Ok(Local::Leaf(Box::new((
                        child,
                        proof.expect("local leaf proof"),
                    ))))
                }
            }?;
            clock.mark("wait-leaf-relay");
            Ok::<_, Error>((plan, proof))
        });
        let relayed = phase
            .run_until(
                early_deadline.unwrap_or_else(|| Instant::now() + phase.duration),
                clock,
                |id, socket, deadline| {
                    if early_deadline.is_none() {
                        socket.write_frame(deadline, Kind::Bind, coordinator.attempt, sealed)?;
                        clock.mark(format_args!("bind-sent-W{id}"));
                    }
                    Ok(())
                },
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
                            .filter(|_| leaf_pieces)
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
                    if early_join {
                        let Some(artifact_bytes) = received_artifacts[id] else {
                            return Err(wire::invalid("leaf proof arrived before its artifacts"));
                        };
                        if artifact_bytes + bytes.len() > Kind::Leaf.limit() {
                            return Err(wire::invalid("leaf exceeds its combined byte limit"));
                        }
                        let reply: LeafProofReply = wire::decode(bytes)?;
                        let (plan, proof) = (reply.plan, reply.proof.into_proof()?);
                        if let Some(tx) = &proof_tx {
                            take_leaf_reply(
                                &mut streamed_proofs,
                                owners,
                                &bind.digest,
                                id,
                                plan,
                                (),
                            )?;
                            let leaf = owners
                                .iter()
                                .position(|&owner| owner == id)
                                .ok_or_else(|| wire::invalid("unexpected worker leaf"))?;
                            clock.mark(format_args!("leaf-received-W{id}"));
                            handoff(format_args!(" target=lander leaf={leaf}"));
                            let _ = tx.send(cluster_levels::JoinInput::Proof(leaf, proof));
                            return Ok(());
                        }
                        take_leaf_reply(&mut proofs, owners, &bind.digest, id, plan, proof)?;
                    } else {
                        let reply: LeafReply = wire::decode(bytes)?;
                        let proof = reply.proof.into_proof()?;
                        take_leaf_reply(&mut proofs, owners, &bind.digest, id, reply.plan, proof)?;
                        legacy_artifacts[id] = Some(reply.artifacts);
                    }
                    clock.mark(format_args!("leaf-received-W{id}"));
                    handoff(format_args!(" target=relay"));
                    Ok(())
                },
            )
            .map_err(fail);
        drop(artifacts_tx);
        drop(proof_tx);
        let relayed = relayed.and_then(|()| {
            if stream_join {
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
    let local = match local {
        Local::Closed(proof) => return Ok((proof, Vec::new())),
        Local::Streamed => {
            let (_, join) = built_join.ok_or_else(|| fail("missing early join"))?;
            return join.prove_streamed(clock, retained).map_err(fail);
        }
        Local::Leaf(local) => local,
    };
    let (local_child, local_proof) = *local;
    let proofs = leaves_in_order(owners, local_leaf, local_proof, &mut proofs, |_, proof| {
        Ok(proof)
    })?;
    if let Some((children, level)) = built_join {
        return level
            .prove_whole(&children, proofs, clock, retained)
            .map_err(fail);
    }
    let rounds = level_rounds(&plan);
    let layout = plan.child_layout();
    let groups = leaf_group_counts(&plan, owners.len());
    let bounds = cluster_levels::cluster_bounds(&plan).map_err(fail)?;
    let children = leaves_in_order(
        owners,
        local_leaf,
        local_child,
        &mut legacy_artifacts,
        |leaf, artifacts| {
            worker_child(
                artifacts,
                groups[leaf],
                &layout,
                rounds,
                bounds.leaves[leaf],
            )
        },
    )?;
    clock.mark("leaf-artifacts-ready");
    #[cfg(test)]
    WORKER_JOIN_BUILDS.fetch_add(1, Ordering::SeqCst);
    let leaves = children.into_iter().zip(proofs).collect();
    cluster_levels::prove_join_staged(
        &layout,
        rounds,
        leaves,
        last,
        Some(bounds.join),
        clock,
        retained,
    )
    .map_err(fail)
}

/// The frame kinds a worker's range counts may arrive in: the compact kind
/// only when this coordinator's own knob is on.
fn count_kinds(compact: bool) -> &'static [Kind] {
    if compact {
        &[Kind::RangeCounts, Kind::CompactRangeCounts]
    } else {
        &[Kind::RangeCounts]
    }
}

/// A worker's range counts from a frame of `kind` (one [`count_kinds`]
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

/// A worker's range counts as a frame: the compact kind when `compact` and
/// the counts admit it ([`range::Counts::compact`]), else the dense one.
pub(super) fn counts_frame(
    counts: &range::Counts,
    compact: bool,
) -> Result<(Kind, AlignedVec), Error> {
    let compact = compact.then(|| counts.compact()).flatten();
    let (kind, bytes) = if let Some(compact) = compact {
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
    bound: &Digest32,
    id: usize,
    plan: Digest32,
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

pub(in crate::block_whir) struct Worker<'a> {
    socket: &'a Connection,
    attempt: Attempt,
    id: usize,
    machines: usize,
    range_levels: bool,
    cards: Vec<usize>,
    commit_deadline: Instant,
    open: Duration,
    startup: Duration,
    stream_base: Mutex<mpsc::Receiver<WireResult<usize>>>,
    bind: Mutex<mpsc::Receiver<WireResult<AlignedVec>>>,
    finished: Mutex<mpsc::Receiver<WireResult<()>>>,
    cancelled: &'a AtomicBool,
    watchdog: mpsc::Sender<(&'static str, Instant)>,
    clock: Clock,
    /// Bind's prepared roots, for a leaf plan that waits for them
    /// ([`ROOTS_FROM_BIND`]).
    bind_roots: BindRoots,
}

/// The prepared roots Bind carries, set once Bind is checked, or the reason
/// none will come; read by a leaf plan that waits for them
/// ([`ROOTS_FROM_BIND`]).
#[derive(Default)]
struct BindRoots {
    state: Mutex<Option<Result<Vec<PreparedRoots>, String>>>,
    changed: std::sync::Condvar,
}

impl BindRoots {
    fn set(&self, roots: Result<Vec<PreparedRoots>, String>) {
        self.state.lock().unwrap().get_or_insert(roots);
        self.changed.notify_all();
    }

    /// The roots once set; gives up at `deadline`, or as soon as the
    /// worker is `cancelled` (its attempt failed or its coordinator left).
    fn wait(
        &self,
        deadline: Instant,
        cancelled: &AtomicBool,
    ) -> Result<Vec<PreparedRoots>, String> {
        let mut state = self.state.lock().unwrap();
        loop {
            if let Some(roots) = state.as_ref() {
                return roots.clone();
            }
            if cancelled.load(Ordering::Relaxed) {
                return Err("the attempt was cancelled before Bind's prepared roots came".into());
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err("Bind's prepared roots did not come in time".into());
            }
            state = self
                .changed
                .wait_timeout(state, left.min(Duration::from_millis(50)))
                .unwrap()
                .0;
        }
    }
}

/// Fails a wait on Bind's roots ([`BindRoots`]) when the worker's assigned
/// work ends without a checked Bind (an error before or in the openings: a
/// leaf chain spawned at Assign waits on these roots).
struct BindRootsOnDrop<'a>(&'a BindRoots);

impl Drop for BindRootsOnDrop<'_> {
    fn drop(&mut self) {
        self.0
            .set(Err("the openings ended before a checked Bind".into()));
    }
}

impl Worker<'_> {
    pub fn card(&self, plan: &Plan, group: usize) -> usize {
        let placed = plan.owners[..group]
            .iter()
            .filter(|&&id| id == self.id)
            .count();
        self.cards[placed % self.cards.len()]
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }

    /// Sends this range's counts (`when` names the point, for the log).
    pub(super) fn send_counts(
        &self,
        counts: &range::Counts,
        compact: bool,
        when: &str,
    ) -> Result<(), Error> {
        let (kind, bytes) = counts_frame(counts, compact)?;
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

    pub fn stream_base(&self) -> Result<usize, Error> {
        self.stream_base
            .lock()
            .unwrap()
            .recv_timeout(wire::remaining(self.commit_deadline).map_err(fail)?)
            .map_err(fail)?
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

    pub fn open<H: multilinear::whir_hash::WhirHash>(
        &self,
        plan: &Plan,
        owned: Owned<'_>,
        witness: Option<Digest32>,
        prepared: Vec<PreparedColumns>,
        groups: &[Vec<u32>],
        config: &multilinear::whir_chain::ChainConfig,
    ) -> Result<(), Error> {
        self.open_as::<H>(plan, owned, witness, prepared, groups, config, None, None)
    }

    fn leaf_plan(
        &self,
        (elf, opts, format): (&[u8], &ProofOptions, &BlockFormat),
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
            cluster_levels::cluster_plan_from(elf, opts, format, statement, roots, Some(map))
                .map_err(fail)?;
        mark_plan_done(self.clock);
        Ok((plan, leaf))
    }

    #[allow(clippy::too_many_arguments)]
    fn open_as<H: multilinear::whir_hash::WhirHash>(
        &self,
        plan: &Plan,
        owned: Owned<'_>,
        witness: Option<Digest32>,
        prepared: Vec<PreparedColumns>,
        groups: &[Vec<u32>],
        config: &multilinear::whir_chain::ChainConfig,
        level_inputs: Option<(&[u8], &ProofOptions, &BlockFormat)>,
        assigned_leaf: Option<Assigned<'_>>,
    ) -> Result<(), Error> {
        let private = self.send_receipts::<H>(plan, owned, witness, prepared, groups, config)?;
        self.open_sent::<H>(plan, private, groups, config, level_inputs, assigned_leaf)
    }

    /// Each owned group's receipt to the coordinator under its place in
    /// `plan`, its prepared stack committed first when it has one; then
    /// [`Kind::CommittedAll`].
    fn send_receipts<'b, H: multilinear::whir_hash::WhirHash>(
        &self,
        plan: &Plan,
        owned: Owned<'b>,
        witness: Option<Digest32>,
        prepared: Vec<PreparedColumns>,
        groups: &[Vec<u32>],
        config: &multilinear::whir_chain::ChainConfig,
    ) -> Result<Vec<SentGroup<'b, H>>, Error> {
        let mut stacks = group_stacks(prepared, groups)?.into_iter().peekable();
        let mut private = Vec::with_capacity(owned.len());
        self.commit_faults(self.card(plan, 0));
        if let Some(witness) = witness {
            #[cfg(test)]
            let witness = if bypass_witness() {
                plan.witness_digest()?
            } else if fault_is("witness-reply") {
                let mut digest = witness;
                digest[0] ^= 1;
                digest
            } else {
                witness
            };
            self.socket
                .write_frame(self.commit_deadline, Kind::Witness, self.attempt, &witness)
                .map_err(fail)?;
        }
        for (group, committed) in owned {
            self.check_cancelled()?;
            while stacks.peek().is_some_and(|stack| stack.group < group) {
                stacks.next();
            }
            let card = self.card(plan, group);
            let prepared = if stacks.peek().is_some_and(|stack| stack.group == group) {
                let stack = stacks.next().unwrap();
                Some(
                    multilinear::gpu::on_indexed_card(card, false, || {
                        commit_group::<H>(stack, config)
                    })
                    .map_err(Error::from)?,
                )
            } else {
                None
            };
            let receipt = committed
                .replica_receipt(prepared.as_ref().map_or_else(Vec::new, |p| p.roots.clone()));
            let descriptor = descriptor(plan, group).map_err(fail)?;
            let (reply, _) = self.send_receipt(CommitReply {
                group,
                descriptor,
                receipt,
            })?;
            private.push((committed, prepared, card, reply));
        }
        drop(stacks);
        self.receipts_sent()?;
        Ok(private)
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

    /// Every receipt sent (`private`, each under its group's place in
    /// `plan`): waits for Bind, checks the seal holds each of them at its
    /// place, and opens.
    fn open_sent<H: multilinear::whir_hash::WhirHash>(
        &self,
        plan: &Plan,
        private: Vec<SentGroup<'_, H>>,
        groups: &[Vec<u32>],
        config: &multilinear::whir_chain::ChainConfig,
        level_inputs: Option<(&[u8], &ProofOptions, &BlockFormat)>,
        assigned_leaf: Option<Assigned<'_>>,
    ) -> Result<(), Error> {
        let mut at = 0;
        let starts: Vec<_> = groups
            .iter()
            .map(|tables| {
                let start = at;
                at += tables.len();
                start
            })
            .collect();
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
        let bind: Bind = wire::decode(&bind_bytes).map_err(fail)?;
        let mut post = H::sponge();
        if bind.leaf_statement.is_some() != level_inputs.is_some()
            || bind.plan.statement != plan.statement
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
                .any(|(_, _, _, reply)| !bind.plan.groups[reply.group].matches(&reply.receipt))
        {
            return Err(fail("invalid sealed plan"));
        }
        self.clock.mark("seal-checked");
        self.bind_roots.set(Ok(bind
            .plan
            .groups
            .iter()
            .enumerate()
            .filter(|(_, group)| !group.prepared_roots.is_empty())
            .map(|(index, group)| (index, group.prepared_roots.clone()))
            .collect()));
        #[cfg(test)]
        fault_pause("bind");
        let has_leaf = level_inputs.is_some() && !private.is_empty();
        let open_groups = |leaf_groups: Option<LeafGroups>| {
            self.clock.mark("base-openings-start");
            if has_leaf
                && range::owner_groups()
                && let Some(card) = self.owner_card()
            {
                let owned = private
                    .into_iter()
                    .map(|(group, prepared, _, reply)| {
                        debug_assert!(prepared.is_none());
                        (reply.group, group)
                    })
                    .collect();
                let post = post.clone();
                let challenges = bind.challenges;
                let deliver = |group, parts| {
                    if let Some(tx) = &leaf_groups {
                        tx.send((group, worker_group_parts(parts)));
                    }
                };
                let groups = multilinear::gpu::on_indexed_card(card, false, move || {
                    open_owner::<H>(
                        owned,
                        config,
                        &post,
                        challenges,
                        &[],
                        self.clock,
                        Some(card),
                        Some(&deliver),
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
            for (
                committed,
                prepared,
                card,
                CommitReply {
                    group, descriptor, ..
                },
            ) in private
            {
                let opened = Instant::now();
                if self.cancelled.load(Ordering::Relaxed) {
                    return Err(fail("coordinator disconnected"));
                }
                wire::remaining(deadline).map_err(fail)?;
                let post = post.clone();
                let challenges = bind.challenges;
                let start = starts[group];
                let (parts, _) = multilinear::gpu::on_indexed_card(card, false, move || {
                    let borrowed = prepared
                        .as_ref()
                        .map_or_else(Vec::new, |p| multilinear::stacking::borrow(&p.columns));
                    let prepared_opening: Vec<_> = prepared
                        .iter()
                        .map(|p| multilinear_block::BlockPrepared {
                            card,
                            group: 0,
                            tables: p
                                .tables
                                .iter()
                                .map(|&(index, len)| (index - start, len))
                                .collect(),
                            commitment: (&p.commitment).into(),
                            columns: &borrowed,
                            packed: None,
                        })
                        .collect();
                    committed.open_replica_group::<H, _>(
                        group,
                        config,
                        &post,
                        challenges,
                        &prepared_opening,
                    )
                    // Everything in this closure, including its prepared stack,
                    // drops before the writer can block on the result.
                })
                .map_err(|e| fail(format_args!("group {group}: {e:?}")))?;
                self.clock.opened(group, opened);
                let parts = worker_group_parts(parts);
                if level_inputs.is_some() {
                    if let Some(tx) = &leaf_groups {
                        tx.send((group, parts));
                        if let Some(stamp) = self.clock.sample() {
                            delivered = Some(stamp);
                            delivered_groups += 1;
                        }
                    }
                    continue;
                }
                self.socket
                    .send(
                        deadline,
                        self.attempt,
                        Kind::Result,
                        &GroupReply {
                            group,
                            descriptor,
                            plan: bind.digest,
                            parts,
                        },
                    )
                    .map_err(fail)?;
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
        let derive_plan = || {
            let (elf, opts, format) = level_inputs.ok_or_else(|| fail("missing leaf inputs"))?;
            let statement = bind
                .leaf_statement
                .as_ref()
                .ok_or_else(|| fail("missing leaf statement"))?
                .view();
            let roots: Vec<_> = bind
                .plan
                .groups
                .iter()
                .enumerate()
                .filter(|(_, group)| !group.prepared_roots.is_empty())
                .map(|(index, group)| (index, group.prepared_roots.clone()))
                .collect();
            self.leaf_plan(
                (elf, opts, format),
                &plan.owners,
                statement,
                crate::lfm::whir_block::PreparedRootsFrom::Given(&roots),
            )
        };
        if has_leaf {
            let (plan, leaf, pre, arena) = range_leaf_inputs(
                derive_plan,
                |tx| open_groups(Some(tx)),
                &bind,
                setting(LEAF_AT_BIND).as_deref() == Some("1"),
                assigned_leaf,
                self.clock,
            )?;
            let early_join = setting(EARLY_JOIN_ENV).as_deref() == Some("1");
            // Test faults on the early frame (worker 0 only): it is sent unasked,
            // twice, after the proof, for another plan or program, alone, or just
            // before the worker exits. Each must end in a refusal.
            #[cfg(test)]
            let send_early = early_join || fault_is("early-unasked");
            #[cfg(not(test))]
            let send_early = early_join;
            let send_artifacts = |plan: Digest32, artifacts: LeafArtifacts, stage: &str| {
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
            // In pieces ([`LEAF_PIECES`]): the leg's pieces go out on a thread of
            // their own as the prove opens its groups, followed by the proof.
            // With proof-first, wait for the proof write before releasing the level.
            let pieces = early_join && setting(LEAF_PIECES).as_deref() == Some("1");
            let (socket, attempt, clock, id) = (self.socket, self.attempt, self.clock, self.id);
            let send_proof = |child: &WlfmChild, proof| -> Result<(), Error> {
                self.clock.mark("leaf-send-start");
                if early_join {
                    self.socket.send_sized_marked(
                        deadline,
                        self.attempt,
                        Kind::Leaf,
                        &LeafProofReply {
                            plan: bind.digest,
                            proof: LeafProofBytes::of(proof),
                        },
                        Some((self.clock, &"leaf-proof")),
                    )
                } else {
                    self.socket.send_sized_marked(
                        deadline,
                        self.attempt,
                        Kind::Leaf,
                        &LeafReply {
                            plan: bind.digest,
                            artifacts: faulted_shapes(
                                LeafArtifacts::from_build(&child.artifacts),
                                level_rounds(&plan),
                                child.artifacts.bound,
                            )
                            .map_err(fail)?,
                            proof: LeafProofBytes::of(proof),
                        },
                        Some((self.clock, &"leaf-proof")),
                    )
                }
                .map_err(fail)?;
                self.clock.mark("leaf-sent");
                Ok(())
            };
            let proof_first = setting(LEAF_PROOF_FIRST).as_deref() == Some("1");
            let (child, proof, proof_sent) = std::thread::scope(|scope| {
                let (out_tx, out_rx) = mpsc::channel::<cluster_levels::LeafOut>();
                let (sent_tx, sent_rx) = mpsc::channel();
                let sender = pieces.then(|| {
                    let plan = bind.digest;
                    // The forwarded settings (the leaf's encoding) live on this
                    // thread; the sender runs under them.
                    let settings = witness_settings();
                    scope.spawn(move || -> Result<bool, Error> {
                        let _settings = SettingsGuard::install(settings);
                        let mut sent = false;
                        // The bytes the pieces carry, against the whole proof
                        // sent after them (one log line).
                        let (mut pieces, mut piece_bytes) = (0usize, 0usize);
                        for out in out_rx {
                            match out {
                                cluster_levels::LeafOut::Piece(index, words) => {
                                    #[allow(unused_mut)]
                                    let mut reply = LeafPieceReply::new(plan, index, &words);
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
                                cluster_levels::LeafOut::Proof(proof) => {
                                    // A proof that is not the one its pieces
                                    // came from: one answer moved.
                                    #[cfg(test)]
                                    let proof = if fault_is("leaf-proof-altered") {
                                        let mut proof = *proof;
                                        proof.commit_ood[0] += crate::tables::types::FEE::one();
                                        Box::new(proof)
                                    } else {
                                        proof
                                    };
                                    clock.mark("leaf-send-start");
                                    let proof_bytes = socket
                                        .send_sized_marked(
                                            deadline,
                                            attempt,
                                            Kind::Leaf,
                                            &LeafProofReply {
                                                plan,
                                                proof: LeafProofBytes::of(*proof),
                                            },
                                            Some((clock, &"leaf-proof")),
                                        )
                                        .map_err(fail)?;
                                    clock.mark("leaf-sent");
                                    sent = true;
                                    let _ = sent_tx.send(());
                                    eprintln!(
                                        "CLUSTER TCP: worker {id} leaf: {pieces} pieces {piece_bytes} bytes, then the whole proof {proof_bytes} bytes"
                                    );
                                }
                            }
                        }
                        Ok(sent)
                    })
                });
                let sink = |out: cluster_levels::LeafOut| {
                    let _ = out_tx.send(out);
                };
                let mut whole_proof_sent = false;
                let mut deliver = |child: &WlfmChild, proof| {
                    if skip_proof {
                        return Ok(());
                    }
                    if pieces {
                        out_tx
                            .send(cluster_levels::LeafOut::Proof(Box::new(proof)))
                            .map_err(|_| "leaf piece sender stopped")?;
                        if proof_first {
                            sent_rx.recv().map_err(|_| "the leaf proof was not sent")?;
                        }
                        Ok(())
                    } else {
                        send_proof(child, proof).map_err(|e| e.to_string())?;
                        whole_proof_sent = true;
                        Ok(())
                    }
                };
                let proved = cluster_levels::prove_leaf_with_artifacts(
                    &plan,
                    leaf,
                    pre,
                    arena,
                    self.clock,
                    |child| {
                        #[cfg(test)]
                        if fault_is("early-proof-first") {
                            return Ok(());
                        }
                        if send_early {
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
                        }
                        Ok(())
                    },
                    pieces.then_some(&sink as cluster_levels::LeafSink<'_>),
                    (pieces || proof_first)
                        .then_some(&mut deliver as cluster_levels::LeafProofSink<'_>),
                )
                .map_err(fail);
                drop(out_tx);
                let sent = match sender {
                    Some(sender) => sender
                        .join()
                        .map_err(|_| fail("leaf piece sender panicked"))??,
                    None => false,
                };
                let (child, proof) = proved?;
                Ok::<_, Error>((child, proof, whole_proof_sent || sent))
            })?;
            if !skip_proof
                && !proof_sent
                && let Some(proof) = proof
            {
                send_proof(&child, proof)?;
            }
            #[cfg(test)]
            if fault_is("early-proof-first") {
                send_artifacts(
                    bind.digest,
                    LeafArtifacts::from_build(&child.artifacts),
                    "leaf-artifacts",
                )
                .map_err(fail)?;
            }
        } else {
            open_groups(None)?;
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
        #[cfg(test)]
        if fault_is("no-finish") {
            return Ok(());
        }
        self.socket
            .write_frame(finish_deadline, Kind::Finish, self.attempt, &[])
            .map_err(fail)?;
        self.clock.mark("finish-sent");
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
    bound: Option<stark::config::Commitment>,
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
    _: Option<stark::config::Commitment>,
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
    pub(crate) static SEAL_DIGEST: std::cell::Cell<Option<Digest32>> =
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
    /// Test only: on the coordinator's thread, every tail word on (`true`)
    /// or off (`false`) whatever the environment says ([`TailWords`]).
    pub(crate) static TAIL_ALL: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Test only: on the coordinator's thread, each encoded Assign's digest
    /// and whether it left before the workers' counts were joined.
    pub(crate) static ASSIGN_DIGESTS: RefCell<Vec<(Digest32, bool)>> = const { RefCell::new(Vec::new()) };
    /// Test only: the workers the held Assign went to, after the commit phase.
    pub(crate) static HELD_ASSIGN_SENT: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn fault_is(name: &str) -> bool {
    std::env::var("LAMBDA_VM_CLUSTER_TEST_FAULT").as_deref() == Ok(name)
}

#[cfg(test)]
pub(in crate::block_whir) fn bypass_witness() -> bool {
    fault_is("global-balance") || fault_is("group-verification")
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
    let endpoint = topology
        .endpoints
        .get(id)
        .ok_or_else(|| fail("unknown worker index"))?;
    let token = endpoint
        .token
        .as_ref()
        .ok_or_else(|| fail("missing worker token"))?;
    let cards = topology.worker_cards(id).map_err(fail)?;
    if cfg!(feature = "cuda") && std::env::var("LAMBDA_VM_CARDS").as_deref() != Ok(cards.as_str()) {
        return Err(fail(format!(
            "worker {id} requires LAMBDA_VM_CARDS={cards}"
        )));
    }
    check_memory_format(format)?;
    refuse_unprovable(format)?;
    if topology.range_cuts().is_some() {
        lock_block_pool();
    }
    let listener = TcpListener::bind(endpoint.address).map_err(fail)?;
    let context = topology.context(id, &profile(opts, format)).map_err(fail)?;
    listener.set_nonblocking(true).map_err(fail)?;
    for attempt in 0..attempts.get() {
        let (socket, deadline) = if attempt == 0 {
            // The first attempt connects and starts within startup.
            let deadline = Instant::now() + topology.startup;
            (accept(&listener, token, &context, id, deadline)?, deadline)
        } else {
            // A later one comes after the coordinator's join proof and file
            // check: it gets that wait to connect, then startup to start.
            let wait = Instant::now() + topology.next_attempt;
            let socket = accept(&listener, token, &context, id, wait)?;
            (socket, Instant::now() + topology.startup)
        };
        serve_attempt(topology, id, opts, format, &socket, deadline)?;
    }
    Ok(())
}

fn accept(
    listener: &TcpListener,
    token: &Digest32,
    context: &Digest32,
    id: usize,
    deadline: Instant,
) -> Result<Connection, Error> {
    loop {
        let left = wire::remaining(deadline).map_err(fail)?;
        match listener.accept() {
            Ok((stream, _)) => {
                let handshake = stream.set_nonblocking(false).and_then(|()| {
                    wire::authenticate(
                        stream,
                        deadline.min(Instant::now() + HANDSHAKE_TIMEOUT),
                        token,
                        context,
                        false,
                    )
                });
                match handshake {
                    Ok(socket) => return Ok(socket),
                    Err(error) => eprintln!("CLUSTER TCP: worker {id} rejected handshake: {error}"),
                }
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                std::thread::sleep(left.min(Duration::from_millis(10)));
            }
            Err(e) => return Err(fail(e)),
        }
    }
}

fn serve_attempt(
    topology: &Topology,
    id: usize,
    opts: &ProofOptions,
    format: &BlockFormat,
    socket: &Connection,
    deadline: Instant,
) -> Result<(), Error> {
    let mut reader = socket.reader();
    let (attempt, kind, bytes) = reader
        .receive(deadline, None, &[Kind::Start, Kind::StandDown])
        .map_err(fail)?;
    let clock = if topology.cuts.is_some() {
        let clock = Clock::new(Instant::now(), attempt, Some(id));
        clock.mark("attempt-start");
        clock
    } else {
        Clock::default()
    };
    // [`ALONE`]: the coordinator proves this block alone; the attempt ends.
    if kind == Kind::StandDown {
        clock.mark("stood-down");
        eprintln!("CLUSTER TCP: worker {id} stood down: the coordinator proves the block alone");
        return Ok(());
    }
    let (start, window, elf, inputs) = receive_start(&mut reader, deadline, attempt, &bytes, clock)
        .inspect_err(|error| report_error(socket, attempt, error))?;
    let settings: Arc<[_]> = start.settings.into();
    let options = &start.options;
    if start.range_levels && (start.cuts.is_none() || format.zf.base != BaseFormat::B3_WHIR) {
        return Err(fail("range-owned levels require a BLAKE3 range topology"));
    }
    if start.cuts != topology.cuts {
        return Err(fail("Start range list disagrees with topology"));
    }
    clock.mark("input-checked");
    let assignment_deadline = Instant::now() + topology.commit;
    let plan = if start.cuts.is_none() {
        let (_, _, assignment) = reader
            .receive(assignment_deadline, Some(attempt), &[Kind::Assign])
            .map_err(fail)?;
        Some(decode_assignment(&assignment, topology, format)?)
    } else {
        None
    };
    // Replica workers have a separate assignment wait. Range workers
    // execute from Start, so their build uses the original deadline.
    let commit_deadline = if start.cuts.is_some() {
        assignment_deadline
    } else {
        Instant::now() + topology.commit
    };
    let cancelled = AtomicBool::new(false);
    // `windows auto` / `windows staged`: the count pass starts now, with the
    // input just received and checked ([`EarlyPass`]), under the
    // coordinator's forwarded stack words.
    let auto = start.cuts.as_ref().is_some_and(|cuts| cuts.is_empty());
    let early_late = range::LateCut::new(commit_deadline);
    let early_stack = with_settings(Some(settings.clone()), super::cut::Stack::current);
    // Loaded once, for the count pass and the range.
    let program = Elf::load(&elf)
        .map_err(|e| Error::ElfLoad(format!("{e}")))
        .inspect_err(|error| report_error(socket, attempt, error))?;
    clock.mark("elf-loaded");
    let result = std::thread::scope(|scope| {
        let early = auto.then(|| {
            let (program, inputs, early_late) = (&program, &inputs, &early_late);
            EarlyPass::spawn(scope, early_late, clock, move |late| {
                let (workers, rule) = (topology.workers(), topology.cut_rule());
                if id == 0 {
                    super::cut::place_late(
                        program,
                        inputs,
                        window,
                        workers,
                        super::cut::LateSide::End,
                        late,
                        rule,
                        early_stack,
                        None,
                        |_| {},
                    )
                } else {
                    super::cut::rule_cuts(program, inputs, window, workers, rule, early_stack)
                }
            })
        });
        let _close = CloseOnDrop(std::slice::from_ref(socket));
        let (watchdog, deadlines) = mpsc::channel();
        scope.spawn(|| watch_deadline(socket, &cancelled, deadlines, "commit", commit_deadline));
        let (atx, assign) = mpsc::sync_channel(1);
        let (base_tx, stream_base) = mpsc::sync_channel(1);
        let is_range = start.cuts.is_some();
        // Range levels label each group by owner: no base is relayed.
        let relayed_base = is_range && !start.range_levels;
        let (btx, bind) = mpsc::sync_channel(1);
        let (ftx, finished) = mpsc::sync_channel(1);
        let cancelled = &cancelled;
        scope.spawn(move || {
            if relayed_base {
                let base = reader
                    .receive(commit_deadline, Some(attempt), &[Kind::IndexBase])
                    .and_then(|(_, _, bytes)| group_count(&bytes, format.max_groups));
                if base.is_err() {
                    cancelled.store(true, Ordering::Relaxed);
                }
                if base_tx.send(base).is_err() || cancelled.load(Ordering::Relaxed) {
                    return;
                }
            }
            drop(base_tx);
            if is_range {
                let message = reader
                    .receive(commit_deadline, Some(attempt), &[Kind::Assign])
                    .map(|(_, _, bytes)| bytes);
                if message.is_err() {
                    cancelled.store(true, Ordering::Relaxed);
                }
                if atx.send(message).is_err() || cancelled.load(Ordering::Relaxed) {
                    return;
                }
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
            let finish = reader
                .receive(
                    Instant::now() + topology.open + topology.startup,
                    Some(attempt),
                    &[Kind::Finish],
                )
                .map(|_| ());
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
                range_levels: start.range_levels,
                cards,
                commit_deadline,
                open: topology.open,
                startup: topology.startup,
                stream_base: Mutex::new(stream_base),
                bind: Mutex::new(bind),
                finished: Mutex::new(finished),
                cancelled,
                watchdog,
                clock,
                bind_roots: BindRoots::default(),
            };
            let trace_seed = start.trace_seed;
            #[cfg(test)]
            let trace_seed = if fault_is("ignore-seed") {
                [0; 16]
            } else {
                trace_seed
            };
            if let Some(cuts) = &start.cuts {
                let run = || {
                    serve_range(
                        &worker, cuts, assign, topology, &program, &elf, &inputs, window,
                        trace_seed, opts, format, options, early,
                    )
                };
                return if format.zf.base == stark::proof::options::BaseFormat::B3_WHIR {
                    crate::base_only::with_blake3_levels(run)
                } else {
                    run()
                };
            }
            let mut airs = HostAirs::new(opts, format, options);
            airs.stream.trace_seed = Some(trace_seed);
            let run = || {
                prove_streamed_on_host(
                    &program,
                    &elf,
                    &inputs,
                    window,
                    opts,
                    format,
                    options,
                    &Deviations::default(),
                    Pass::Worker {
                        id,
                        plan: plan.as_ref().expect("replica assignment"),
                        tcp: Some(&worker),
                    },
                    &airs,
                    &|_, _| {},
                    None,
                    &|_| {},
                    None,
                    &mut BlockStamps::default(),
                )
                .map(|_| ())
            };
            match format.zf.base {
                stark::proof::options::BaseFormat::B3_WHIR => {
                    crate::base_only::with_blake3_levels(run)
                }
                _ => run(),
            }
        };
        let result = with_settings(Some(settings), run);
        if let Err(error) = &result {
            report_error(socket, attempt, error);
        }
        result
    });
    result?;
    if cancelled.load(Ordering::Relaxed) {
        return Err(fail("worker attempt cancelled"));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(in crate::block_whir) fn prove_ranges(
    coordinator: &Coordinator<'_>,
    cuts: &[usize],
    program: &Elf,
    elf: &[u8],
    input: &[u8],
    window: usize,
    opts: &ProofOptions,
    format: &BlockFormat,
    options: &BlockOptions,
    on_statement: StatementObserver<'_>,
    on_group: GroupObserver<'_>,
    stamps: &mut BlockStamps,
) -> Result<BlockWhirProof<LocalArgues>, Error> {
    prove_ranges_as(
        coordinator,
        cuts,
        program,
        elf,
        input,
        window,
        opts,
        format,
        options,
        on_statement,
        on_group,
        stamps,
        None,
    )
    .and_then(Proved::base)
    // Build-phase frames are read on spawned threads, so their own marks are
    // lost; any error leaving the attempt marks it on the proving thread.
    .inspect_err(|_| mark_failed())
}

/// The count pass of `windows auto` / `windows staged` started ahead of its
/// range, as soon as the input is checked (the coordinator's `input-checked`,
/// a worker's right after `input-received`) rather than beside the range's
/// build: its lower bounds and its cut land in `late`, which the range's own
/// [`range::LateCut`] follows ([`Self::follow`]); the cuts it returns are the
/// attempt's. Prover-side scheduling only: the same pass places the same
/// cuts.
pub(in crate::block_whir) struct EarlyPass<'scope> {
    late: &'scope range::LateCut,
    cuts: std::thread::ScopedJoinHandle<'scope, Result<Vec<usize>, Error>>,
}

impl<'scope> EarlyPass<'scope> {
    /// Runs `pass` on its own thread of `scope` against `late`, marking
    /// `count-pass-start` and, once it places the cuts, `cut-placed`.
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
        Self { late, cuts }
    }

    /// The range's `late` takes this pass's bounds and cut as they come,
    /// `before` seeing the cut first; then the pass's cuts.
    fn follow(
        self,
        late: &range::LateCut,
        before: impl FnOnce(usize),
    ) -> Result<Vec<usize>, Error> {
        late.follow(self.late, before);
        self.cuts()
    }

    /// The pass's cuts, once it ends.
    fn cuts(self) -> Result<Vec<usize>, Error> {
        self.cuts
            .join()
            .map_err(|_| fail("the count pass panicked"))?
    }
}

/// What [`prove_range_levels`] proved: the cluster's levels, or under
/// [`ALONE`] the block proved by the coordinator alone (`alone`'s result).
/// Returned once a prove, so its size does not matter.
#[allow(clippy::large_enum_variant)]
pub(crate) enum RangeRun<A> {
    Levels(RangeLevels, Clock),
    Alone(A),
}

/// The coordinator's range-levels attempt. Under [`ALONE`] a block its count
/// pass finds small is proved by `alone` instead, on this thread, from the
/// decision on (given the attempt's clock), while the workers' connections
/// go on beside it and end in `StandDown`.
pub(crate) fn prove_range_levels<A>(
    topology: &Topology,
    elf: &[u8],
    input: &[u8],
    opts: &ProofOptions,
    format: &BlockFormat,
    options: &BlockOptions,
    alone: impl FnOnce(Clock) -> Result<A, String>,
) -> Result<RangeRun<A>, String> {
    let cuts = topology
        .range_cuts()
        .ok_or("range levels require a windows list")?;
    if topology.workers() >= cluster_levels::MAX_CLUSTER_LEAVES {
        return Err("range topology exceeds the leaf cap".into());
    }
    let window = validate_options(options).map_err(|e| e.to_string())?;
    check_memory_format(format).map_err(|e| e.to_string())?;
    refuse_unprovable(format).map_err(|e| e.to_string())?;
    let program = Elf::load(elf).map_err(|e| e.to_string())?;
    let rule = alone_rule(cuts)?;
    lock_block_pool();
    // `windows auto` / `windows staged`: the count pass starts at
    // `input-checked`, while the workers connect ([`EarlyPass`]).
    let early_late = range::LateCut::new(Instant::now() + topology.startup + topology.commit);
    let cut_stack = super::cut::Stack::current();
    let workers = topology.workers();
    std::thread::scope(|outer| {
        let (program, early_late, rule) = (&program, &early_late, rule.as_ref());
        let spawn_pass = move |clock: Clock| {
            EarlyPass::spawn(outer, early_late, clock, move |late| {
                // A pass that ends without deciding (a panic) splits.
                let _split = rule.map(super::cut::RefuseOnDrop);
                super::cut::place_late(
                    program,
                    input,
                    window,
                    workers,
                    super::cut::LateSide::Start,
                    late,
                    topology.cut_rule(),
                    cut_stack,
                    rule,
                    |_| {},
                )
            })
        };
        let start = move |on_checked: &mut dyn FnMut(Clock)| {
            Coordinator::start_as(
                topology, elf, input, opts, format, options, true, on_checked, rule,
            )
        };
        let (coordinator, early) = match rule {
            None => {
                let mut early = None;
                let coordinator = start(&mut |clock| {
                    if cuts.is_empty() {
                        early = Some(spawn_pass(clock));
                    }
                })
                .map_err(|e| e.to_string())?;
                (coordinator, early)
            }
            // [`ALONE`]: the start-up on its own thread, the decision here.
            Some(rule) => {
                let (pass_tx, pass_rx) = mpsc::channel();
                let starting = outer.spawn(move || {
                    let started = start(&mut |clock| {
                        let _ = pass_tx.send((spawn_pass(clock), clock));
                    });
                    if started.is_err() {
                        rule.failed();
                    }
                    started
                });
                let decided = rule.wait(Instant::now() + topology.startup);
                #[cfg(test)]
                ALONE_DECIDED.with(|all| all.borrow_mut().push(decided));
                let fields =
                    |windows: usize| format!(" windows={windows} threshold={}", rule.below());
                match decided {
                    super::cut::Decided::Alone { windows } => {
                        let (_, clock) = pass_rx
                            .recv()
                            .map_err(|_| "the count pass never started".to_string())?;
                        clock.mark_with("alone-decided", fields(windows));
                        ALONE_RUNS.fetch_add(1, Ordering::Relaxed);
                        return alone(clock).map(RangeRun::Alone);
                    }
                    super::cut::Decided::Failed => {
                        return Err(match starting.join() {
                            Ok(Err(error)) => error.to_string(),
                            Ok(Ok(_)) => "no decision to split or not".into(),
                            Err(_) => "the coordinator's start-up panicked".into(),
                        });
                    }
                    super::cut::Decided::Split { windows } => {
                        let (pass, clock) = pass_rx
                            .recv()
                            .map_err(|_| "the count pass never started".to_string())?;
                        clock.mark_with("split-decided", fields(windows));
                        let coordinator = starting
                            .join()
                            .map_err(|_| "the coordinator's start-up panicked".to_string())?
                            .map_err(|e| e.to_string())?;
                        (coordinator, Some(pass))
                    }
                }
            }
        };
        let _close = CloseOnDrop(&coordinator.peers);
        let beside = coordinator.start.input_shipped && input_beside();
        let result = std::thread::scope(|scope| {
            let shipping = if beside {
                ship_inputs_beside(scope, &coordinator, elf, input)
            } else {
                Vec::new()
            };
            let result = crate::base_only::with_blake3_levels(|| {
                prove_ranges_as(
                    &coordinator,
                    cuts,
                    program,
                    elf,
                    input,
                    window,
                    opts,
                    format,
                    options,
                    &|_, _| {},
                    &|_| {},
                    &mut BlockStamps::default(),
                    early,
                )
            });
            for thread in shipping {
                thread
                    .join()
                    .map_err(|_| fail("input shipping panicked"))??;
            }
            result
        })
        .map_err(|e| e.to_string())?;
        match result {
            Proved::Levels(proof) => Ok(RangeRun::Levels(proof, coordinator.clock)),
            Proved::Base(_) => Err("range levels produced a base proof".into()),
        }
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
    on_statement: StatementObserver<'_>,
    on_group: GroupObserver<'_>,
    stamps: &mut BlockStamps,
    early: Option<EarlyPass<'_>>,
) -> Result<Proved, Error> {
    crate::with_base_hash!(format.zf.base, |H| {
        prove_ranges_with::<H>(
            coordinator,
            cuts,
            program,
            elf,
            input,
            window,
            opts,
            format,
            options,
            on_statement,
            on_group,
            stamps,
            early,
        )
    })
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
fn commit_own_chain<'a, H: multilinear::whir_hash::WhirHash>(
    chain: OwnChain<'a>,
    globals: mpsc::Receiver<Vec<CommitAssignment<'a>>>,
    config: &ChainConfig,
    options: &BlockOptions,
    format: &BlockFormat,
    early_commits: bool,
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
    if range::owner_groups() || early_commits {
        local.extend(range::commit_many::<H>(jobs, config, options, format)?);
    } else {
        for job in jobs {
            let (index, group) = job?;
            local.push((
                index,
                range::commit::<H>(group, index, config, options, format)?,
            ));
        }
    }
    clock.mark("final-commits-done");
    Ok(local)
}

/// Every worker's range counts (`(end, counts)` a worker, in range order)
/// added into the coordinator's global groups, which then go to its commit
/// chain. An empty range has no counts.
fn add_counts_and_hand<'a>(
    mut globals: Vec<CommitAssignment<'a>>,
    counts: Vec<(usize, range::Counts)>,
    chain: mpsc::SyncSender<Vec<CommitAssignment<'a>>>,
    sha256_k: (AirRef<'a>, usize),
    sha256_calls: &[bool],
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
type IndexRelay<'scope> = std::thread::ScopedJoinHandle<'scope, Result<(), Error>>;

/// Every range reader, then the index relay: each worker's range `(end,
/// counts)` in range order; the attempt's first failure if any.
fn join_readers(
    readers: Vec<RangeReader<'_>>,
    relay: Option<IndexRelay<'_>>,
    failure: &OnceLock<String>,
    clock: Clock,
) -> Result<Vec<(usize, range::Counts)>, Error> {
    let remote = readers
        .into_iter()
        .map(|reader| reader.join().map_err(|_| fail("range reader panicked"))?)
        .collect::<Result<Vec<_>, Error>>();
    let relayed = relay
        .map(|relay| relay.join())
        .transpose()
        .map_err(|_| fail("range index relay panicked"))?
        .unwrap_or(Ok(()));
    if let Some(cause) = failure.get() {
        return Err(Error::Prover(cause.clone()));
    }
    clock.mark("range-readers-done");
    relayed?;
    remote
}

/// The coordinator's commit chain: running on its thread, or waiting to run
/// on the coordinator's own after Assign (the early commits off).
enum Chain<'scope, 'a> {
    Running(std::thread::ScopedJoinHandle<'scope, Result<Owned<'a>, Error>>),
    Waiting(OwnChain<'a>, mpsc::Receiver<Vec<CommitAssignment<'a>>>),
}

/// The coordinator's commitments under their labels, each moved to its
/// group's place in the plan when labelled by owner.
fn to_places<'a>(
    local: Owned<'a>,
    labels: &[usize],
    places: &[usize],
    by_owner: bool,
) -> Result<Owned<'a>, Error> {
    if !by_owner {
        return Ok(local);
    }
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

/// [`prove_ranges_as`] under the base's hash `H`: the coordinator's range
/// build beside its readers of the workers' ranges, then its commit chain,
/// the plan and Assign, every range's counts into its global groups, and
/// the seal and openings ([`prove_as`]). [`TailWords`] set when each step
/// after the build starts; every order commits, plans and seals the same.
#[allow(clippy::too_many_arguments)]
fn prove_ranges_with<H: multilinear::whir_hash::WhirHash>(
    coordinator: &Coordinator<'_>,
    cuts: &[usize],
    program: &Elf,
    elf: &[u8],
    input: &[u8],
    window: usize,
    opts: &ProofOptions,
    format: &BlockFormat,
    options: &BlockOptions,
    on_statement: StatementObserver<'_>,
    on_group: GroupObserver<'_>,
    stamps: &mut BlockStamps,
    early: Option<EarlyPass<'_>>,
) -> Result<Proved, Error> {
    let start = Instant::now();
    let clock = coordinator.clock;
    set_up_card();
    let id = coordinator.workers();
    // `windows auto`: the coordinator's range starts at the cut, which the
    // count pass places while its prefix runs ([`range::LateCut`]).
    let auto = cuts.is_empty();
    let deadline = coordinator.commit_deadline;
    let (local_base, base_rx) = mpsc::sync_channel(1);
    // The first failure of a reader, the index relay or the coordinator's own
    // build cancels the others: the peers are closed and the build stops at
    // its next window or streamed group.
    let failure = OnceLock::new();
    let cancel = |error: &Error| {
        let cause = match error {
            Error::Prover(cause) => cause.clone(),
            other => other.to_string(),
        };
        if failure.set(cause).is_ok() {
            drop(CloseOnDrop(&coordinator.peers));
        }
    };
    // An error while the readers may still run: cancel them; the first
    // failure is the attempt's.
    let stop = |error: Error| {
        cancel(&error);
        failure
            .get()
            .map_or(error, |cause| Error::Prover(cause.clone()))
    };
    // Range levels label each group by owner: the coordinator commits its
    // streamed groups as they close, with no base to wait for. The base alone
    // keeps the default format's labels, each group's place in the block.
    let by_owner = coordinator.start.range_levels;
    let job = if auto {
        range::Job::last_late(id, range::LateCut::new(deadline))
    } else {
        range::Job::new(cuts, id, None)
    }
    .with_clock(clock);
    let job = if by_owner {
        job.with_owner_labels(cuts, window)
            .with_own_commits(&failure)
    } else {
        job.with_stream_base(base_rx, deadline, &failure)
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
    let count_kinds = count_kinds(setting(COMPACT_COUNTS).as_deref() == Some("1"));
    let counts_at_finish = setting(COUNTS_AT_FINISH).as_deref() == Some("1");
    let early_commits = setting("LAMBDA_VM_CLUSTER_EARLY_COMMITS").as_deref() != Some("0");
    let tail = TailWords::read(by_owner && early_commits);
    // The stack words the cut's weights must match, read on this thread.
    let cut_stack = super::cut::Stack::current();
    // The commit-time config is shape-independent, just as it is for the
    // streamed groups. Global witnesses wait for every range's counts.
    let config = format.chain_config(&[]);
    let prepared_beside =
        by_owner && setting("LAMBDA_VM_CLUSTER_PREPARED_ROOTS_BESIDE").as_deref() == Some("1");
    let receipt_prep = ReceiptPrep {
        on_card: by_owner && setting(PREPARED_ON_OWN_CARD).as_deref() == Some("1"),
        beside: tail.receipt_prep_beside,
    };
    let derive = |laid: &Laid| {
        let heights: Vec<_> = laid.shapes.iter().map(|&(_, n)| n as u8).collect();
        crate::base_only::with_blake3_levels(|| {
            PreparedFrame::<H>::derive(
                laid,
                laid.statement(&heights),
                elf,
                opts,
                format,
                clock,
                receipt_prep.on_card,
            )
        })
    };
    let own_at_assign = prepared_beside && setting(OWN_LEAF_AT_ASSIGN).as_deref() == Some("1");
    let commit_chain = |chain, globals| {
        commit_own_chain::<H>(
            chain,
            globals,
            &config,
            options,
            format,
            early_commits,
            clock,
        )
    };
    std::thread::scope(|scope| {
        let pass = auto.then(|| {
            let (job, airs) = (&job, &airs);
            scope.spawn(move || {
                let late = job.late().expect("a late start");
                let set_start = |cut| airs.stream.set_cpu_start(cut * window);
                // Started at `input-checked` ([`prove_range_levels`]), or
                // here, beside the range.
                if let Some(early) = early {
                    return early.follow(late, set_start);
                }
                let placed = super::cut::place_late(
                    program,
                    input,
                    window,
                    id,
                    super::cut::LateSide::Start,
                    late,
                    coordinator.topology.cut_rule(),
                    cut_stack,
                    None,
                    set_start,
                );
                if placed.is_ok() {
                    clock.mark("cut-placed");
                }
                placed
            })
        });
        let (stream_tx, stream_rx) = mpsc::channel();
        // Each reader hands its range's description over as it arrives
        // (`RangeReady`), then reads the range's counts.
        let (meta_tx, meta_rx) = mpsc::channel();
        let readers: Vec<RangeReader<'_>> = coordinator
            .peers
            .iter()
            .enumerate()
            .map(|(id, peer)| {
                let stream_tx = stream_tx.clone();
                let meta_tx = meta_tx.clone();
                scope.spawn(move || {
                    let read = || {
                        let mut reader = peer.reader();
                        // [`COUNTS_AT_FINISH`]: the counts frame may come
                        // before the stream's close or the range's
                        // description; it is kept until the description
                        // gives the range's end.
                        let mut early = None;
                        let mut next = |reader: &mut Reader<'_>, want: Kind| loop {
                            let mut kinds = vec![want];
                            if counts_at_finish && early.is_none() {
                                kinds.extend_from_slice(count_kinds);
                            }
                            let (_, kind, bytes) = reader
                                .receive(deadline, Some(attempt), &kinds)
                                .map_err(fail)?;
                            if kind == want {
                                return Ok::<_, Error>(bytes);
                            }
                            clock.mark(format_args!("range-counts-received-W{id}"));
                            early = Some((kind, bytes));
                        };
                        let bytes = next(&mut reader, Kind::StreamClosed)?;
                        let streamed = group_count(&bytes, format.max_groups).map_err(fail)?;
                        clock.mark(format_args!("stream-closed-received-W{id}"));
                        let _ = stream_tx.send((id, streamed));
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
                                    .receive(deadline, Some(attempt), count_kinds)
                                    .map_err(fail)?;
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
        drop(stream_tx);
        drop(meta_tx);
        let relay = (!by_owner).then(|| {
            scope.spawn(move || {
                let relay = || {
                    let mut seen = vec![None; id];
                    let mut base = 0;
                    for (next, route) in coordinator.peers.iter().enumerate() {
                        route
                            .write_frame(
                                deadline,
                                Kind::IndexBase,
                                attempt,
                                &(base as u64).to_le_bytes(),
                            )
                            .map_err(fail)?;
                        while seen[next].is_none() {
                            let (owner, count) = stream_rx
                                .recv_timeout(wire::remaining(deadline).map_err(fail)?)
                                .map_err(fail)?;
                            seen[owner] = Some(count);
                        }
                        base += seen[next].take().unwrap();
                        check_group_count(base, format.max_groups)?;
                    }
                    let _ = local_base.send(base);
                    Ok::<_, Error>(())
                };
                relay().inspect_err(cancel)
            })
        });
        let terminal = with_settings(Some(coordinator.settings()), || {
            range::build(
                &job, &airs, program, elf, input, window, opts, format, options,
            )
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
        let mut global_rx = Some(global_rx);
        // [`FINISH_COMMITS_AT_BUILD`]: labelled by owner, the coordinator's
        // groups need no other range to start their commit chain.
        let early = tail
            .finish_commits_at_build
            .then(|| {
                let labels = (0..terminal.groups.len())
                    .map(|k| job.owner_label(k))
                    .collect::<Result<Vec<_>, _>>()?;
                let (chain, globals) = own_chain(&mut terminal, &labels, streamed)?;
                let globals_rx = global_rx.take().expect("one commit chain");
                clock.mark("own-commits-spawned");
                let commits = scope.spawn(multilinear::gpu::inherit_card(move || {
                    commit_chain(chain, globals_rx)
                }));
                Ok::<_, Error>((labels, Chain::Running(commits), globals))
            })
            .transpose()
            .map_err(stop)?;
        // [`ASSIGN_AT_RANGE_READY`]: the plan once every range is described,
        // the counts after; otherwise both once every reader is done.
        let mut readers = Some((readers, relay));
        let (mut metas, mut counts) = if tail.assign_at_range_ready {
            clock.mark("wait-range-metas");
            let metas = range_metas(&meta_rx, id, deadline);
            if let Some(cause) = failure.get() {
                return Err(Error::Prover(cause.clone()));
            }
            let metas = metas
                .ok_or_else(|| fail("missing range receipt"))
                .map_err(stop)?;
            clock.mark("range-metas-done");
            (metas, None)
        } else {
            clock.mark("wait-range-readers");
            let (readers, relay) = readers.take().expect("the readers");
            let counts = join_readers(readers, relay, &failure, clock)?;
            let metas =
                range_metas(&meta_rx, id, deadline).ok_or_else(|| fail("missing range receipt"))?;
            (metas, Some(counts))
        };
        // Until Assign is out the readers may still run: an error stops them.
        let early_error = |error: Error| {
            if tail.assign_at_range_ready {
                stop(error)
            } else {
                error
            }
        };
        // Which earlier ranges state SHA-256 call tables: each one's
        // SHA-256 count must agree ([`range::sha256_count_agrees`]).
        let sha256_calls: Vec<bool> = metas.iter().map(range::states_sha256_calls).collect();
        metas.push(own_meta);
        if let Some((own, earlier)) = metas.split_last_mut() {
            range::with_block_sha256_k(own, earlier);
        }
        check_group_count(
            metas.iter().map(|m| m.groups.len()).sum(),
            format.max_groups,
        )
        .map_err(early_error)?;
        if metas.iter().any(|m| m.streamed > m.groups.len()) {
            return Err(early_error(fail(
                "streamed group count exceeds the range's groups",
            )));
        }
        let indices: Vec<_> = range::order(&metas, by_owner)
            .into_iter()
            .enumerate()
            .filter_map(|(index, (owner, _))| (owner == id).then_some(index))
            .collect();
        // Each of the coordinator's groups is committed under its label: by
        // owner, its leaf and its index in the range; otherwise its place.
        let (labels, chain, globals) = match early {
            Some((labels, chain, globals)) => {
                if labels.len() != indices.len() {
                    return Err(early_error(fail(
                        "coordinator groups disagree with range metadata",
                    )));
                }
                (labels, chain, globals)
            }
            None => {
                let labels = if by_owner {
                    (0..indices.len())
                        .map(|k| job.owner_label(k))
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(early_error)?
                } else {
                    indices.clone()
                };
                let (chain, globals) =
                    own_chain(&mut terminal, &labels, streamed).map_err(early_error)?;
                let globals_rx = global_rx.take().expect("one commit chain");
                let chain = if early_commits {
                    clock.mark("own-commits-spawned");
                    Chain::Running(scope.spawn(multilinear::gpu::inherit_card(move || {
                        commit_chain(chain, globals_rx)
                    })))
                } else {
                    Chain::Waiting(chain, globals_rx)
                };
                (labels, chain, globals)
            }
        };
        #[cfg(test)]
        if by_owner {
            OWNER_LABELS.with(|owned| owned.borrow_mut().push((id, labels.clone())));
        }
        let own_leaf = by_owner
            .then(|| job.owner_leaf())
            .transpose()
            .map_err(early_error)?;
        let places = indices.clone();
        let mut globals = Some((globals, global_tx));
        if let Some(counts) = counts.take() {
            let (globals, global_tx) = globals.take().expect("the global groups");
            add_counts_and_hand(globals, counts, global_tx, sha256_k, &sha256_calls)?;
        }
        // [`GLOBAL_COMMITS_AT_COUNTS`]: the counts on a thread of their own,
        // beside the plan.
        let failure = &failure;
        let counts_thread = (tail.global_commits_at_counts && readers.is_some()).then(|| {
            let (readers, relay) = readers.take().expect("the readers");
            let (globals, global_tx) = globals.take().expect("the global groups");
            let sha256_calls = sha256_calls.clone();
            scope.spawn(move || {
                let counts = join_readers(readers, relay, failure, clock).inspect_err(cancel)?;
                add_counts_and_hand(globals, counts, global_tx, sha256_k, &sha256_calls)
                    .inspect_err(cancel)?;
                clock.mark("range-counts-added");
                Ok::<_, Error>(())
            })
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
                by_owner,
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
            if let Some(own_leaf) = own_leaf {
                // The plan's map numbers the coordinator as its labels did.
                let (_, leaves) = LeafMap::from_owners(&plan.owners, id + 1).map_err(fail)?;
                if leaves.iter().position(|&owner| owner == id) != Some(own_leaf) {
                    return Err(fail(
                        "the plan's leaf disagrees with the coordinator's labels",
                    ));
                }
            }
            let leaf_statement = (coordinator.start.range_levels
                && setting(LEAF_AT_ASSIGN).as_deref() != Some("0"))
            .then(|| {
                let heights: Vec<_> = laid.shapes.iter().map(|&(_, n)| n as u8).collect();
                laid.statement(&heights).to_owned()
            });
            Ok::<_, Error>((laid, plan, leaf_statement))
        })();
        let (laid, plan, leaf_statement) = assembled.map_err(early_error)?;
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
                    .map_err(fail)?;
                clock.mark(format_args!("assign-sent-W{id}"));
            }
            Ok::<_, Error>((assignment.plan, digest, None))
        };
        // What the coordinator keeps of an Assign once it is out: its digest
        // and (a test's hold) its frame, on this thread.
        let assign_left = move |digest: Digest32, held: Option<AlignedVec>| {
            #[cfg(test)]
            {
                ASSIGN_DIGESTS.with(|digests| {
                    digests
                        .borrow_mut()
                        .push((digest, tail.assign_at_range_ready))
                });
                if let Some(bytes) = held {
                    HELD_ASSIGN.with(|kept| *kept.borrow_mut() = Some(bytes));
                }
            }
            #[cfg(not(test))]
            let _ = (digest, held);
        };
        // [`ASSIGN_SENT_BESIDE`]: Assign on its own thread, a copy of the
        // plan; otherwise here, before anything else.
        let (plan, assign_thread) = if tail.assign_sent_beside {
            let copy = plan.clone();
            (plan, Some(scope.spawn(move || send_assign(copy))))
        } else {
            let (plan, digest, held) = send_assign(plan).map_err(early_error)?;
            assign_left(digest, held);
            (plan, None)
        };
        // [`ASSIGN_AT_RANGE_READY`] alone: the counts once Assign is out.
        if let Some((readers, relay)) = readers.take() {
            let counts = join_readers(readers, relay, failure, clock)?;
            let (globals, global_tx) = globals.take().expect("the global groups");
            add_counts_and_hand(globals, counts, global_tx, sha256_k, &sha256_calls)?;
            clock.mark("range-counts-added");
        }
        drop(globals);
        let own_leaf_chain = |laid: &Laid, plan: &Plan, prepared: Option<&PreparedFrame<H>>| {
            let prepared = prepared.filter(|_| own_at_assign)?;
            coordinator_leaf_chain(
                scope,
                coordinator,
                laid,
                &plan.owners,
                &prepared.roots,
                (elf, opts, format),
            )
        };
        let commits = match chain {
            Chain::Running(commits) => commits,
            Chain::Waiting(chain, globals_rx) => {
                // The early commits off: the chain on this thread, after
                // Assign, the prepared roots beside it.
                let (local, prepared, own) = std::thread::scope(|inner| {
                    let prepared = prepared_beside.then(|| inner.spawn(|| derive(&laid)));
                    let local = commit_chain(chain, globals_rx);
                    let prepared = prepared
                        .map(|thread| {
                            thread
                                .join()
                                .map_err(|_| fail("prepared roots thread panicked"))?
                        })
                        .transpose()?;
                    let own = own_leaf_chain(&laid, &plan, prepared.as_ref());
                    Ok::<_, Error>((local?, prepared, own))
                })?;
                let local = to_places(local, &labels, &places, by_owner)?;
                stamps.phase_a = start.elapsed().as_secs_f64();
                return prove_as::<H>(
                    coordinator,
                    plan,
                    laid,
                    elf,
                    opts,
                    format,
                    on_statement,
                    on_group,
                    stamps,
                    OwnCommits::Ready(local),
                    prepared,
                    own,
                    receipt_prep,
                );
            }
        };
        // The coordinator's commitments at their places: the counts first
        // (their thread hands the chain its global groups), then the chain.
        let join_commits = move || {
            if let Some(thread) = assign_thread {
                let (_, digest, held) = thread
                    .join()
                    .map_err(|_| fail("Assign thread panicked"))??;
                assign_left(digest, held);
            }
            if let Some(thread) = counts_thread {
                thread
                    .join()
                    .map_err(|_| fail("range counts thread panicked"))??;
            }
            let local = commits
                .join()
                .map_err(|_| fail("coordinator commits panicked"))??;
            to_places(local, &labels, &places, by_owner)
        };
        // [`RECEIPT_PREP_BESIDE`]: the prepared roots and the receipts'
        // preparation now, in `prove_as`, the commits joined after them;
        // otherwise the commits first.
        let (own_commits, prepared, own) = if tail.receipt_prep_beside {
            let prepared = own_at_assign.then(|| derive(&laid)).transpose()?;
            let own = own_leaf_chain(&laid, &plan, prepared.as_ref());
            (OwnCommits::Pending(Box::new(join_commits)), prepared, own)
        } else {
            let prepared = prepared_beside.then(|| derive(&laid)).transpose()?;
            let own = own_leaf_chain(&laid, &plan, prepared.as_ref());
            let local = join_commits()?;
            clock.mark("own-commits-joined");
            (OwnCommits::Ready(local), prepared, own)
        };
        stamps.phase_a = start.elapsed().as_secs_f64();
        prove_as::<H>(
            coordinator,
            plan,
            laid,
            elf,
            opts,
            format,
            on_statement,
            on_group,
            stamps,
            own_commits,
            prepared,
            own,
            receipt_prep,
        )
    })
}

/// The coordinator's own leaf chain from Assign ([`OWN_LEAF_AT_ASSIGN`]):
/// its plan from the statement and the prepared roots it has derived, then
/// its program and prebuild, as a worker's from Assign. `None` (the chain
/// then starts at Bind) for one leaf or a map it cannot place itself in.
fn coordinator_leaf_chain<'scope>(
    scope: &'scope std::thread::Scope<'scope, '_>,
    coordinator: &Coordinator<'_>,
    laid: &Laid,
    owners: &[usize],
    roots: &[PreparedRoots],
    (elf, opts, format): (&'scope [u8], &'scope ProofOptions, &'scope BlockFormat),
) -> Option<Assigned<'scope>> {
    let local = coordinator.peers.len();
    let (map, leaves) = LeafMap::from_owners(owners, local + 1).ok()?;
    if leaves.len() < 2 {
        return None;
    }
    let leaf = leaves.iter().position(|&id| id == local)?;
    let heights: Vec<_> = laid.shapes.iter().map(|&(_, n)| n as u8).collect();
    let statement = laid.statement(&heights).to_owned();
    let view = statement.clone();
    let roots = roots.to_vec();
    let clock = coordinator.clock;
    Some(spawn_leaf_chain(
        scope,
        Some(coordinator.settings()),
        statement,
        clock,
        move || {
            let plan = cluster_levels::cluster_plan(
                elf,
                opts,
                format,
                view.view(),
                Some(&roots),
                map.as_ref(),
            )
            .map_err(fail)?;
            mark_plan_done(clock);
            Ok((plan, leaf))
        },
    ))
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

fn decode_assignment(
    bytes: &AlignedVec,
    topology: &Topology,
    format: &BlockFormat,
) -> Result<Plan, Error> {
    let plan: Plan = wire::decode(bytes).map_err(fail)?;
    check_assignment(&plan, topology, format)?;
    Ok(plan)
}

fn check_assignment(plan: &Plan, topology: &Topology, format: &BlockFormat) -> Result<(), Error> {
    let owners = topology.workers() + usize::from(topology.cuts.is_some());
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
    // Range levels label each group by owner; the base alone by its place.
    let owner = worker.range_levels;
    // The coordinator's stack words, forwarded, read on this thread (the
    // settings are installed here, not on the pass's thread).
    let cut_stack = super::cut::Stack::current();
    let placed;
    let (job, late) = match (cuts.is_empty(), worker.id) {
        (false, _) => (
            range::Job::new(cuts, worker.id, Some(worker)).labelled_by_owner(owner, cuts, window),
            false,
        ),
        (true, 0) => {
            // Every first cut is at least one window in (`validate_cuts`
            // refuses 0, and every placement starts at 1): window 0 is this
            // range's before the pass has a bound.
            let end = range::LateCut::new(worker.commit_deadline);
            end.set_lower(1);
            (
                range::Job::first_late(Some(worker), end).labelled_by_owner(owner, &[], window),
                true,
            )
        }
        (true, id) => {
            placed = match early.take() {
                Some(early) => early.cuts()?,
                None => {
                    let placed = super::cut::rule_cuts(
                        program,
                        input,
                        window,
                        topology.workers(),
                        topology.cut_rule(),
                        cut_stack,
                    )?;
                    clock.mark("cut-placed");
                    placed
                }
            };
            (
                range::Job::new(&placed, id, Some(worker))
                    .labelled_by_owner(owner, &placed, window),
                false,
            )
        }
    };
    // Read on this thread, where the forwarded settings are installed.
    let job = job.with_clock(clock).with_counts_at_finish(
        setting(COUNTS_AT_FINISH).as_deref() == Some("1"),
        setting(COMPACT_COUNTS).as_deref() == Some("1"),
    );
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
                // Started right after `input-received` ([`serve_attempt`]),
                // or here, beside the range.
                if let Some(early) = early {
                    return early.follow(late, |_| {});
                }
                let placed = super::cut::place_late(
                    program,
                    input,
                    window,
                    topology.workers(),
                    super::cut::LateSide::End,
                    late,
                    topology.cut_rule(),
                    cut_stack,
                    None,
                    |_| {},
                );
                if placed.is_ok() {
                    clock.mark("cut-placed");
                }
                placed
            });
            let built = build();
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
        // A count that moves after the counts went out at the finish.
        Ok("late-count") | Ok("late-count-slow-final-commits") => counts.bitwise[0] += 1,
        _ => {}
    }
    // [`COUNTS_AT_FINISH`]: sent from the build, not sent again; checked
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
        let compact = setting(COMPACT_COUNTS).as_deref() == Some("1");
        worker.send_counts(&counts, compact, "")?;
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
        crate::with_base_hash!(format.zf.base, |H| {
            serve_assigned::<H>(
                worker,
                &job,
                built,
                meta,
                assign,
                topology,
                (elf, opts, format, options),
                check,
            )
        })
    })
}

/// The check of the counts sent at the finish ([`COUNTS_AT_FINISH`]), run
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
fn owner_receipts<'a, H: multilinear::whir_hash::WhirHash>(
    worker: &Worker<'_>,
    job: &range::Job<'_>,
    built: &mut range::Built<'a>,
    meta: &range::Metadata,
    format: &BlockFormat,
    options: &BlockOptions,
    counts_check: Option<CountsCheck<'_>>,
) -> Result<Vec<SentGroup<'a, H>>, Error> {
    // Final commits that take a while, so Assign lands before they end.
    #[cfg(test)]
    if fault_is("slow-final-commits") || fault_is("late-count-slow-final-commits") {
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
    if range::owner_groups()
        && let Some(card) = worker.owner_card()
    {
        owned.extend(multilinear::gpu::on_indexed_card(card, false, || {
            range::commit_many::<H>(finish, &config, options, format)
        })?);
    } else {
        for job in finish {
            let (committed, group) = job?;
            let card = worker.range_card(group.index);
            owned.push((
                committed,
                multilinear::gpu::on_indexed_card(card, false, || {
                    range::commit::<H>(group, committed, &config, options, format)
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
        sent.push((committed, None, worker.range_card(k), reply));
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
/// receipt first ([`owner_receipts`]); then Assign, the leaf chain beside the
/// openings, and the openings.
#[allow(clippy::too_many_arguments)]
fn serve_assigned<H: multilinear::whir_hash::WhirHash>(
    worker: &Worker<'_>,
    job: &range::Job<'_>,
    mut built: range::Built<'_>,
    meta: range::Metadata,
    assign: mpsc::Receiver<WireResult<AlignedVec>>,
    topology: &Topology,
    (elf, opts, format, options): (&[u8], &ProofOptions, &BlockFormat, &BlockOptions),
    counts_check: Option<CountsCheck<'_>>,
) -> Result<(), Error> {
    let clock = worker.clock;
    let mut counts_check = counts_check;
    // Read here, where the forwarded settings are installed.
    let settings = witness_settings();
    let chain_at_assign = worker.range_levels && setting(CHAIN_AT_ASSIGN).as_deref() == Some("1");
    let roots_from_bind = worker.range_levels && setting(ROOTS_FROM_BIND).as_deref() == Some("1");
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
        if leaf_statement.is_some() && !worker.range_levels {
            return Err(fail("unexpected Assign leaf statement"));
        }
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
        // Under range levels (every receipt sent by its owner): the plan's
        // map numbers this worker as its labels did.
        if worker.range_levels && !indices.is_empty() {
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
        if let Some(statement) = &leaf_statement
            && block_statement_calls(
                statement.view(),
                &block_format_tag(format),
                elf,
                &config,
                format.memory,
            )
            .map_err(fail)?
                != plan.statement
        {
            return Err(fail("leaf statement disagrees with Assign"));
        }
        let groups = plan
            .groups
            .iter()
            .map(|group| vec![0; group.len()])
            .collect::<Vec<_>>();
        Ok::<_, Error>((plan, leaf_statement, indices, config, groups))
    };
    std::thread::scope(|scope| {
        // Whatever ends this scope's work before a checked Bind (any error
        // after Assign, before or in the openings) fails a leaf chain's wait
        // on Bind's roots, so the scope's threads end and the error goes
        // out. A leaf chain only runs in this scope: this one guard covers
        // every wait on the roots.
        let _bind_roots = BindRootsOnDrop(&worker.bind_roots);
        // The leaf's chain, from Assign's leaf statement, for a worker that
        // owns a group.
        let start_chain =
            |leaf_statement: Option<OwnedBlockStatement>, owners: Vec<usize>, owns: bool| {
                #[cfg(test)]
                let leaf_statement = leaf_statement.filter(|_| !fault_is("weakened-leaf"));
                leaf_statement.filter(|_| owns).map(|statement| {
                    let view = statement.clone();
                    spawn_leaf_chain(scope, settings.clone(), statement, clock, move || {
                        use crate::lfm::whir_block::PreparedRootsFrom;
                        // [`ROOTS_FROM_BIND`]: the plan waits for Bind's
                        // roots where it needs them.
                        let from_bind = || {
                            let roots = worker
                                .bind_roots
                                .wait(worker.commit_deadline + worker.open, worker.cancelled);
                            clock.mark("leaf-plan-roots-from-bind");
                            roots
                        };
                        let roots = if roots_from_bind {
                            PreparedRootsFrom::Later(&from_bind)
                        } else {
                            PreparedRootsFrom::Commit
                        };
                        worker.leaf_plan((elf, opts, format), &owners, view.view(), roots)
                    })
                })
            };
        let (sent, (plan, indices, config, groups, assigned_leaf)) = if chain_at_assign {
            // [`CHAIN_AT_ASSIGN`]: Assign read and the leaf's chain started
            // as Assign arrives, beside the final commits and receipts.
            let early_settings = settings.clone();
            let take_assign = &take_assign;
            let early = scope.spawn(move || {
                with_settings(early_settings, || {
                    let (plan, leaf_statement, indices, config, groups) = take_assign(&assign)?;
                    let leaf =
                        start_chain(leaf_statement, plan.owners.clone(), !indices.is_empty());
                    Ok::<_, Error>((plan, indices, config, groups, leaf))
                })
            });
            let sent = owner_receipts::<H>(
                worker,
                job,
                &mut built,
                &meta,
                format,
                options,
                counts_check.take(),
            )
            .inspect_err(|_| abandon.store(true, Ordering::Relaxed))?;
            let taken = early
                .join()
                .map_err(|_| fail("the Assign reader panicked"))??;
            (Some(sent), taken)
        } else {
            let sent = worker
                .range_levels
                .then(|| {
                    owner_receipts::<H>(
                        worker,
                        job,
                        &mut built,
                        &meta,
                        format,
                        options,
                        counts_check.take(),
                    )
                })
                .transpose()?;
            join_counts_check(counts_check.take(), clock)?;
            let (plan, leaf_statement, indices, config, groups) = take_assign(&assign)?;
            let leaf = start_chain(leaf_statement, plan.owners.clone(), !indices.is_empty());
            (sent, (plan, indices, config, groups, leaf))
        };
        let level_inputs = worker.range_levels.then_some((elf, opts, format));
        if let Some(sent) = sent {
            // Each receipt was sent under its group's index in the range:
            // its place in the block is the plan's.
            let private = sent
                .into_iter()
                .map(|(committed, prepared, card, mut reply)| {
                    reply.group = *indices
                        .get(reply.group)
                        .ok_or_else(|| fail("a receipt past the range's groups"))?;
                    Ok((committed, prepared, card, reply))
                })
                .collect::<Result<Vec<_>, Error>>()?;
            return worker.open_sent::<H>(
                &plan,
                private,
                &groups,
                &config,
                level_inputs,
                assigned_leaf,
            );
        }
        let owned = if range::owner_groups()
            && let Some(card) = worker.owner_card()
        {
            let mut owned = built.committed;
            if !owned
                .iter()
                .map(|&(index, _)| index)
                .eq(indices.iter().copied().take(meta.streamed))
            {
                return Err(fail("streamed index base disagrees with assignment"));
            }
            let jobs = indices
                .into_iter()
                .zip(built.groups)
                .skip(meta.streamed)
                .map(|(index, group)| {
                    worker.check_cancelled()?;
                    #[cfg(test)]
                    let index = index + usize::from(fault_is("wrong-index-base"));
                    Ok((index, group))
                });
            let mut final_groups = multilinear::gpu::on_indexed_card(card, false, || {
                range::commit_many::<H>(jobs, &config, options, format)
            })?;
            #[cfg(test)]
            if fault_is("wrong-index-base") {
                for (index, _) in &mut final_groups {
                    *index -= 1;
                }
            }
            owned.append(&mut final_groups);
            owned
        } else {
            let mut early = built.committed.into_iter();
            indices
                .into_iter()
                .zip(built.groups)
                .map(|(index, group)| {
                    if group.index < meta.streamed {
                        let (assigned, committed) = early
                            .next()
                            .ok_or_else(|| fail("missing streamed commitment"))?;
                        if assigned != index {
                            return Err(fail("streamed index base disagrees with assignment"));
                        }
                        return Ok((index, committed));
                    }
                    let card = worker.card(&plan, index);
                    #[cfg(test)]
                    let base = if fault_is("wrong-index-base") {
                        index + 1
                    } else {
                        index
                    };
                    #[cfg(not(test))]
                    let base = index;
                    worker.check_cancelled()?;
                    multilinear::gpu::on_indexed_card(card, false, || {
                        range::commit::<H>(group, base, &config, options, format)
                    })
                    .map(|committed| (index, committed))
                })
                .collect::<Result<Owned<'_>, Error>>()?
        };
        clock.mark("final-commits-done");
        worker.open_as::<H>(
            &plan,
            owned,
            None,
            Vec::new(),
            &groups,
            &config,
            level_inputs,
            assigned_leaf,
        )
    })
}

fn receive_start(
    reader: &mut Reader<'_>,
    deadline: Instant,
    attempt: Attempt,
    bytes: &AlignedVec,
    clock: Clock,
) -> Result<(Start, usize, Vec<u8>, Vec<u8>), Error> {
    let start: Start = wire::decode(bytes).map_err(fail)?;
    if !(REQUIRED_BUILD_SETTINGS..=BUILD_SETTINGS.len()).contains(&start.settings.len()) {
        return Err(fail("invalid build settings"));
    }
    let options = &start.options;
    let window = validate_options(options).map_err(fail)?;
    if let Some(cuts) = &start.cuts {
        range::validate_cuts(cuts, window, options.max_rows.cpu)?;
    }
    if start.elf_len == 0 || start.elf_len > ELF_LIMIT || start.input_len > INPUT_LIMIT {
        return Err(fail("ELF or private input exceeds cluster limits"));
    }
    clock.mark("wait-input");
    let (elf, inputs) = if start.input_shipped {
        let elf = read_input(reader, deadline, attempt, start.elf_len).map_err(fail)?;
        let inputs = read_input(reader, deadline, attempt, start.input_len).map_err(fail)?;
        (elf, inputs)
    } else {
        // Input on the worker: its own files, held to the coordinator's
        // lengths and digests below.
        let read = |word: &str, limit: usize| -> Result<Vec<u8>, Error> {
            let path = std::env::var_os(word)
                .ok_or_else(|| fail(format!("the coordinator sends no input: set {word}")))?;
            let bytes = std::fs::read(&path).map_err(|e| fail(format!("{word}: {e}")))?;
            if bytes.len() != limit {
                return Err(fail(format!(
                    "{word}: {} bytes, the coordinator's are {limit}",
                    bytes.len()
                )));
            }
            Ok(bytes)
        };
        (
            read(WORKER_ELF, start.elf_len)?,
            read(WORKER_INPUT, start.input_len)?,
        )
    };
    clock.mark("input-received");
    if hash(&elf) != start.elf_hash || hash(&inputs) != start.input_hash {
        return Err(fail("input digests disagree"));
    }
    Ok((start, window, elf, inputs))
}

fn input_beside() -> bool {
    setting(INPUT_BESIDE).as_deref() == Some("1")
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
        let topology = topology("");
        let opts = ProofOptions::default_test_options();
        let format = BlockFormat::pinned();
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
                range_levels: false,
                cuts: None,
                trace_seed: [0; 16],
                options: BlockOptions::production(),
                settings: vec![None; BUILD_SETTINGS.len()],
                elf_len: 0,
                input_len: 0,
                elf_hash: hash(&[]),
                input_hash: hash(&[]),
                input_shipped: true,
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
    #[ignore = "GPU tier: replay an earlier input on a repeated worker"]
    fn repeated_worker_discards_an_earlier_attempt_frame() {
        let topology = topology("windows 2");
        let format = cluster_levels::range_block_format(WlfmFamily::B3).unwrap();
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let mut options = BlockOptions::production();
        options.window_log2 = Some(2);
        options.max_rows.cpu = 8;
        let elf = crate::test_utils::asm_elf_bytes("test_commit_split");
        let program = Elf::load(&elf).unwrap();
        let inputs = [1];
        let prove = |coordinator: &Coordinator<'_>| {
            let proof = crate::base_only::with_blake3_levels(|| {
                prove_ranges_as(
                    coordinator,
                    &[2],
                    &program,
                    &elf,
                    &inputs,
                    4,
                    &opts,
                    &format,
                    &options,
                    &|_, _| {},
                    &|_| {},
                    &mut BlockStamps::default(),
                    None,
                )
            })
            .unwrap();
            assert!(matches!(proof, Proved::Levels(_)));
        };
        std::thread::scope(|scope| {
            let worker =
                scope.spawn(|| serve_attempts(&topology, 0, &opts, &format, 2.try_into().unwrap()));
            let first = Coordinator::start_as(
                &topology,
                &elf,
                &inputs,
                &opts,
                &format,
                &options,
                true,
                &mut |_| {},
                None,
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
            // Authenticate the old Input on the new connection to exercise the
            // attempt ID check even when the frame MAC and sequence are valid.
            send_input(&socket, deadline, earlier, &inputs).unwrap();
            send_input(&socket, deadline, attempt, &elf).unwrap();
            send_input(&socket, deadline, attempt, &inputs).unwrap();
            prove(&Coordinator {
                topology: &topology,
                attempt,
                start,
                peers: vec![socket],
                commit_deadline: Instant::now() + topology.commit,
                clock: Clock::default(),
            });
            worker.join().unwrap().unwrap();
        });
    }
}

#[cfg(all(test, not(feature = "cuda")))]
mod tests {
    use super::*;

    /// The coordinator's side of the compact counts: the compact kind is
    /// admitted only with its own knob on; a compact frame decodes to the
    /// dense counts it encodes; an empty range must send empty dense counts,
    /// which no compact frame decodes to; any other range must send BITWISE
    /// counts.
    #[test]
    fn cluster_compact_counts_on_the_coordinator() {
        use crate::tables::bitwise::BitwiseHistogram;
        assert_eq!(count_kinds(false), [Kind::RangeCounts]);
        assert_eq!(
            count_kinds(true),
            [Kind::RangeCounts, Kind::CompactRangeCounts]
        );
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

    /// The early leaf build's host lane is one pool for the process: one
    /// thread started over many leaves, from callers on several threads,
    /// also after a build panicked; each build sees one Rayon thread.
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
        assert_eq!(lane(), 1);
        let started = HOST_LANE_THREADS.load(Ordering::Relaxed);
        assert_eq!(started, 1);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for _ in 0..64 {
                        assert_eq!(lane(), 1);
                    }
                });
            }
        });
        let panicked = std::panic::catch_unwind(|| {
            build_beside_openings(None, || -> Result<(), Error> { panic!("a build panics") })
        });
        assert!(panicked.is_err());
        assert_eq!(lane(), 1);
        assert_eq!(HOST_LANE_THREADS.load(Ordering::Relaxed), started);
    }

    #[test]
    fn a_worker_leaf_is_refused_unless_once_from_an_owner_for_the_bound_plan() {
        // Three workers and the coordinator (machine 3); worker 1 owns no leaf.
        let owners = [3, 0, 2];
        let bound = [7; 32];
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
        refused(&mut replies, 2, [8; 32], 12);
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
        let opts = ProofOptions::default_test_options();
        let format = BlockFormat::pinned();
        for (window, elf_len, want) in [
            (63, 1, "window_log2 exceeds worker limits"),
            (BLOCK_WINDOW_LOG2, ELF_LIMIT + 1, "exceeds cluster limits"),
            (BLOCK_WINDOW_LOG2, 1, "input digests disagree"),
        ] {
            let reserve = || TcpListener::bind("127.0.0.1:0").unwrap();
            let coordinator = reserve();
            let worker = reserve();
            let topology = Topology::parse(&format!(
                "coordinator {}\nworker {} 0 {}\ndeadlines-ms 2000 2000 2000",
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
                    range_levels: false,
                    cuts: None,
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
                    input_shipped: true,
                };
                socket.send(deadline, attempt, Kind::Start, &start).unwrap();
                if want == "input digests disagree" {
                    send_input(&socket, deadline, attempt, &[1]).unwrap();
                }
                let error = socket
                    .reader()
                    .receive(deadline, Some(attempt), &[Kind::Finish])
                    .unwrap_err();
                assert!(error.to_string().contains(want), "{error}");
                let error = worker.join().unwrap().unwrap_err();
                assert!(error.to_string().contains(want), "{error}");
            });
        }
    }

    #[test]
    fn cluster_host_proves_over_tcp() {
        let reserve = || TcpListener::bind("127.0.0.1:0").unwrap();
        let sockets = [reserve(), reserve(), reserve()];
        let [coordinator, first, second] = sockets
            .each_ref()
            .map(|socket| socket.local_addr().unwrap());
        let topology = Topology::parse(&format!(
            "coordinator {coordinator}\nworker {first} 0 {}\nworker {second} 0 {}\ndeadlines-ms 5000 10000 25000",
            "ab".repeat(32),
            "cd".repeat(32),
        )).unwrap();
        drop(sockets);
        let elf = crate::test_utils::asm_elf_bytes("test_commit_4");
        let opts = ProofOptions::default_test_options();
        let format = crate::tests::block_whir_p1_tests::many_groups(BaseFormat::B3_WHIR);
        let mut options = crate::tests::block_whir_p1_tests::options(3);
        options.window_log2 = Some(4);
        options.max_rows.cpu = 16;
        std::thread::scope(|scope| {
            let workers = [0, 1].map(|id| {
                let (topology, opts, format) = (&topology, &opts, &format);
                scope.spawn(move || serve(topology, id, opts, format))
            });
            let (proof, _) = crate::base_only::with_blake3_levels(|| {
                coordinate(&topology, || {
                    prove_block_whir_with(
                        &elf,
                        &[],
                        &opts,
                        &format,
                        &options,
                        &Deviations::default(),
                    )
                })
            })
            .expect("host cluster proves");
            for worker in workers {
                worker.join().unwrap().expect("worker completed");
            }
            assert!(
                crate::base_only::with_blake3_levels(|| {
                    verify_block_whir(&proof, &elf, &opts, &format)
                })
                .unwrap()
            );
        });
    }

    /// The wait for a repeated worker's later attempts: the topology's
    /// `next-attempt-ms`, else [`NEXT_ATTEMPT_WAIT`]; a zero, an out-of-range
    /// or a second value is refused.
    #[test]
    fn the_next_attempt_wait_is_the_topologys_or_the_default() {
        let text = |extra: &str| {
            format!(
                "coordinator 127.0.0.1:1\nworker 127.0.0.1:2 0 {}\n{extra}",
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
    /// does after proving the join and checking its file: both proofs verify
    /// and the worker ends cleanly.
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
            "coordinator {coordinator}\nworker {worker} 0 {}\ndeadlines-ms 3000 10000 25000",
            "ab".repeat(32),
        ))
        .unwrap();
        drop(sockets);
        let elf = crate::test_utils::asm_elf_bytes("test_commit_4");
        let opts = ProofOptions::default_test_options();
        let format = crate::tests::block_whir_p1_tests::many_groups(BaseFormat::B3_WHIR);
        let mut options = crate::tests::block_whir_p1_tests::options(3);
        options.window_log2 = Some(4);
        options.max_rows.cpu = 16;
        // Longer than startup: the coordinator's work between two runs.
        let between = 2 * topology.startup + Duration::from_secs(1);
        std::thread::scope(|scope| {
            let worker =
                scope.spawn(|| serve_attempts(&topology, 0, &opts, &format, 2.try_into().unwrap()));
            let prove = || {
                crate::base_only::with_blake3_levels(|| {
                    coordinate(&topology, || {
                        prove_block_whir_with(
                            &elf,
                            &[],
                            &opts,
                            &format,
                            &options,
                            &Deviations::default(),
                        )
                    })
                })
            };
            let (first, _) = prove().expect("the first attempt proves");
            std::thread::sleep(between);
            let second = prove();
            let served = worker.join().unwrap();
            let (second, _) = second.expect("the second attempt, after the wait, proves");
            served.expect("the worker served both attempts");
            for proof in [first, second] {
                assert!(
                    crate::base_only::with_blake3_levels(|| {
                        verify_block_whir(&proof, &elf, &opts, &format)
                    })
                    .unwrap()
                );
            }
        });
    }
}
