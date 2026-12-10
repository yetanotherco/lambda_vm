//! PoC closed ranges, piece 6 (branch `zf/poc-closedr-sound`): the resident
//! two-machine pair. The coordinator proves range 0 and joins; a resident
//! worker proves range 1 and streams its leaf to the coordinator's join.
//!
//! The link is today's cluster link (`wire`): one authenticated connection
//! (token handshake, every frame MAC'd and sequenced) that the worker keeps
//! across jobs. A job is a `Job` frame (range 1, the cut, the input's length
//! and digest) and the input in `InputChunk` frames. The worker answers with
//! its leaf's early artifacts (`LeafArtifacts`: its plan id, its level
//! rounds, its layout, its statement and the leaf's artifacts without
//! columns, before the leaf proves), the join's leg arena over its leaf in
//! `LeafPiece` frames as the leaf's prove opens its groups, the leaf's proof
//! (`Leaf`) as soon as the prove returns, then its clock (`Result`).
//!
//! Each range is a standalone closed range proved by the levels driver on
//! its own machine (`closedr_join::prove_range_leaf_levels_hooked`), not a
//! group of today's shared-transcript proof: the remote-group path (and its
//! identity fork map, `stark::multilinear_block`'s "worker forks require
//! original group indices") is not used.
//!
//! Nothing the worker sends is trusted for soundness: the pair file's
//! verifier (`closedr_join::verify_pair_file`) derives both leaves, the join
//! and every bound itself. A wrong artifact only makes an invalid file.

// PoC: driven by the box tests (`closedr_pair_worker` / `_coordinator`)
// until the hardening wires it into the cli.
#![cfg_attr(not(test), allow(dead_code))]

use super::stages::Clock;
use super::wire::{self, Attempt, Connection, Digest32, Kind};
use crate::lfm::LfmWord;
use crate::lfm::cluster_levels::closedr_join as cj;
use crate::lfm::cluster_levels::{JoinFormat, JoinInput};
use crate::lfm::last_level::ProofCompression;
use crate::lfm::levels::{LeafHooks, level_rounds};
use crate::lfm::whir_block::EdgeWord;
use crate::lfm::wlfm::{LeafArtifacts, WlfmProof};
use crate::lfm::wlfm_leg::WlfmChild;
use crypto::hash::blake3::chain::Blake3Std;
use digest::Digest;
use std::io;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::mpsc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const CONTEXT_TAG: &[u8] = b"lambda-vm closed-ranges resident pair PoC v1";
/// The handshake's limit and each job frame's (a job is seconds).
const HANDSHAKE: Duration = Duration::from_secs(30);
const JOB: Duration = Duration::from_secs(300);

fn hash(bytes: &[u8]) -> Digest32 {
    Blake3Std::digest(bytes).into()
}

/// The link's context: the tag and the guest, so both ends prove one ELF.
fn context(elf: &[u8]) -> Digest32 {
    let mut bytes = CONTEXT_TAG.to_vec();
    bytes.extend_from_slice(&hash(elf));
    hash(&bytes)
}

fn unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

fn io_err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct RangeJob {
    range: u8,
    cut: u64,
    input_len: u64,
    input_digest: Digest32,
}

/// A range leaf's layout on the wire: the top's shape and the EDGE word
/// kinds (0 root, 1 point, 2 answer).
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct WireLayout {
    state_words: u64,
    out_halves: u64,
    has_sum: bool,
    edge: Vec<u8>,
}

impl WireLayout {
    fn of(layout: &cj::RangeLayout) -> Self {
        Self {
            state_words: layout.top.state_words as u64,
            out_halves: layout.top.out_halves as u64,
            has_sum: layout.top.has_sum,
            edge: layout
                .edge
                .iter()
                .map(|kind| match kind {
                    EdgeWord::Root => 0,
                    EdgeWord::Point => 1,
                    EdgeWord::Answer => 2,
                })
                .collect(),
        }
    }

    fn layout(&self) -> Result<cj::RangeLayout, String> {
        let edge = self
            .edge
            .iter()
            .map(|&k| match k {
                0 => Ok(EdgeWord::Root),
                1 => Ok(EdgeWord::Point),
                2 => Ok(EdgeWord::Answer),
                _ => Err("an unknown EDGE word kind".to_string()),
            })
            .collect::<Result<_, _>>()?;
        let words = |w: u64| usize::try_from(w).ok().filter(|&w| w <= 64);
        Ok(cj::RangeLayout {
            top: crate::lfm::block_node::BlockLayout {
                state_words: words(self.state_words).ok_or("a layout's state words")?,
                out_halves: usize::try_from(self.out_halves)
                    .ok()
                    .filter(|&h| h <= 1 << 20)
                    .ok_or("a layout's output halves")?,
                has_sum: self.has_sum,
            },
            edge,
        })
    }
}

#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct RemoteLeafEarly {
    plan_id: [u8; 32],
    rounds: Option<u8>,
    layout: WireLayout,
    statement: crate::block_whir::OwnedBlockStatement,
    artifacts: LeafArtifacts,
}

/// A leaf piece on the wire: each word's lanes with its trailing zero lanes
/// dropped (`lens[i]` lanes kept for word `i`, a base word keeps one): the
/// link from the worker is the pair's tail, and most words are base words.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct RemotePiece {
    index: u32,
    lens: Vec<u8>,
    lanes: Vec<u64>,
}

impl RemotePiece {
    fn new(index: usize, words: &[LfmWord]) -> Self {
        let mut lens = Vec::with_capacity(words.len());
        let mut lanes = Vec::with_capacity(words.len() * 2);
        for word in words {
            let raw = word.map(|lane| lane.canonical());
            let n = raw.iter().rposition(|&l| l != 0).map_or(0, |i| i + 1);
            lens.push(n as u8);
            lanes.extend_from_slice(&raw[..n]);
        }
        Self {
            index: index as u32,
            lens,
            lanes,
        }
    }

    /// The words, refused unless every lane is canonical and the lanes are
    /// exactly the lengths' sum.
    fn words(&self) -> Result<Vec<LfmWord>, String> {
        let mut at = 0usize;
        let mut words = Vec::with_capacity(self.lens.len());
        for &n in &self.lens {
            let n = usize::from(n);
            if n > 4 || at + n > self.lanes.len() {
                return Err("a leaf piece's lanes disagree with its lengths".into());
            }
            let mut raw = [0u64; 4];
            raw[..n].copy_from_slice(&self.lanes[at..at + n]);
            at += n;
            let word = raw.map(crate::tables::types::FE::from);
            if !word
                .iter()
                .zip(&raw)
                .all(|(lane, &r)| lane.canonical() == r)
            {
                return Err("a leaf piece word is not canonical".into());
            }
            words.push(word);
        }
        if at != self.lanes.len() {
            return Err("a leaf piece has lanes past its lengths".into());
        }
        Ok(words)
    }
}

#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct RemoteLeafProof {
    proof: WlfmProof,
}

/// The worker's clock for one job, seconds from the job frame's arrival,
/// and that arrival's wall time (unix ms).
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Clone, Debug, Default)]
pub(crate) struct WorkerClock {
    pub(crate) job_unix_ms: u64,
    pub(crate) input_in: f64,
    pub(crate) base_end: f64,
    pub(crate) leaf_exec_from: f64,
    pub(crate) leaf_executed: f64,
    pub(crate) leaf_prove: f64,
    pub(crate) leaf_end: f64,
    pub(crate) artifacts_sent: f64,
    pub(crate) proof_sent: f64,
    pub(crate) proof_sent_unix_ms: u64,
    pub(crate) pieces: u64,
    pub(crate) piece_bytes: u64,
    pub(crate) proof_bytes: u64,
}

/// What the worker's sender thread writes, in order.
enum Out {
    Early(Box<RemoteLeafEarly>),
    Piece(usize, Vec<LfmWord>),
    Proof(Box<WlfmProof>),
}

// ------------------------------- the worker -------------------------------

/// The resident worker: accepts one coordinator on `listen` and proves `runs`
/// jobs on its connection (range 1 of each block, the prover range set per
/// job), streaming each leaf back. Ends after `runs` jobs or when the
/// coordinator closes the link.
pub(crate) fn serve(
    listen: SocketAddr,
    token: &Digest32,
    elf: &[u8],
    runs: usize,
) -> Result<(), String> {
    let listener = TcpListener::bind(listen).map_err(io_err)?;
    eprintln!("CLOSEDR PAIR worker: listening on {listen}");
    let (stream, peer) = listener.accept().map_err(io_err)?;
    let conn = wire::authenticate(
        stream,
        Instant::now() + HANDSHAKE,
        token,
        &context(elf),
        false,
    )
    .map_err(io_err)?;
    conn.session_keepalive().map_err(io_err)?;
    eprintln!("CLOSEDR PAIR worker: coordinator {peer} authenticated");
    for run in 0..runs {
        let (attempt, bytes) = match conn.reader().wait_for_job(JOB) {
            Ok(job) => job,
            Err(e) if run > 0 && e.kind() == io::ErrorKind::UnexpectedEof => {
                eprintln!("CLOSEDR PAIR worker: the coordinator closed after {run} jobs");
                return Ok(());
            }
            Err(e) => return Err(io_err(e)),
        };
        let t0 = Instant::now();
        let job_unix_ms = unix_ms();
        let job: RangeJob = wire::decode(&bytes).map_err(io_err)?;
        let verdict = serve_job(&conn, attempt, &job, elf, t0, job_unix_ms);
        if let Err(e) = &verdict {
            eprintln!("CLOSEDR PAIR worker job {run}: {e}");
            let mut msg = e.clone().into_bytes();
            msg.truncate(Kind::Error.limit());
            if msg.is_empty() {
                msg.push(b'?');
            }
            let _ = conn.write_frame(Instant::now() + JOB, Kind::Error, attempt, &msg);
        }
    }
    Ok(())
}

fn serve_job(
    conn: &Connection,
    attempt: Attempt,
    job: &RangeJob,
    elf: &[u8],
    t0: Instant,
    job_unix_ms: u64,
) -> Result<(), String> {
    let now = || t0.elapsed().as_secs_f64();
    let len = usize::try_from(job.input_len)
        .ok()
        .filter(|&l| l <= super::tcp::INPUT_LIMIT)
        .ok_or("the job's input is too large")?;
    let mut input = Vec::with_capacity(len);
    let deadline = Instant::now() + JOB;
    let mut reader = conn.reader();
    while input.len() < len {
        let (_, _, chunk) = reader
            .receive(deadline, Some(attempt), &[Kind::InputChunk])
            .map_err(io_err)?;
        if input.len() + chunk.len() > len {
            return Err("the input's chunks overrun its length".into());
        }
        input.extend_from_slice(&chunk);
    }
    if hash(&input) != job.input_digest {
        return Err("the input's digest differs from the job's".into());
    }
    if job.range != 1 {
        return Err("a worker proves range 1".into());
    }
    let cut = usize::try_from(job.cut).map_err(|_| "the cut")?;
    let mut clock = WorkerClock {
        job_unix_ms,
        input_in: now(),
        ..WorkerClock::default()
    };
    let (tx, rx) = mpsc::channel::<Out>();
    let (stats_tx, stats_rx) = mpsc::channel::<(f64, f64, u64, u64, u64, u64)>();
    let proved = std::thread::scope(|scope| {
        // The sender: frames written in order, off the prover's threads.
        scope.spawn(move || {
            let deadline = Instant::now() + JOB;
            let (mut early_at, mut proof_at, mut proof_ms) = (0.0, 0.0, 0u64);
            let (mut pieces, mut piece_bytes, mut proof_bytes) = (0u64, 0u64, 0u64);
            for out in rx {
                let sent = match out {
                    Out::Early(early) => {
                        let r = conn.send(deadline, attempt, Kind::LeafArtifacts, &*early);
                        early_at = now();
                        r.map(|_| ())
                    }
                    Out::Piece(index, words) => {
                        let piece = RemotePiece::new(index, &words);
                        pieces += 1;
                        conn.send_sized(deadline, attempt, Kind::LeafPiece, &piece)
                            .map(|n| piece_bytes += n as u64)
                    }
                    Out::Proof(proof) => {
                        let r = conn.send_sized(
                            deadline,
                            attempt,
                            Kind::Leaf,
                            &RemoteLeafProof { proof: *proof },
                        );
                        proof_at = now();
                        proof_ms = unix_ms();
                        r.map(|n| proof_bytes = n as u64)
                    }
                };
                if let Err(e) = sent {
                    eprintln!("CLOSEDR PAIR worker: a frame failed: {e}");
                    break;
                }
            }
            let _ = stats_tx.send((
                early_at,
                proof_at,
                proof_ms,
                pieces,
                piece_bytes,
                proof_bytes,
            ));
        });
        let tx_built = tx.clone();
        let built = move |plan: &crate::lfm::whir_block::WhirBlockPlan,
                          base: &crate::block_whir::BlockWhirProof,
                          build: &crate::lfm::wlfm::WlfmBuild|
              -> Result<WlfmChild, String> {
            let layout = cj::RangeLayout::of(plan);
            let early = RemoteLeafEarly {
                plan_id: *plan.id(),
                rounds: level_rounds(plan),
                layout: WireLayout::of(&layout),
                statement: base.statement().to_owned(),
                artifacts: LeafArtifacts::from_build(&build.artifacts),
            };
            let _ = tx_built.send(Out::Early(Box::new(early)));
            Ok(cj::range_child(&layout, build))
        };
        let tx_piece = std::sync::Mutex::new(tx.clone());
        let sink = move |index: usize, words: Vec<LfmWord>| {
            let _ = tx_piece
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .send(Out::Piece(index, words));
        };
        let tx_proof = std::sync::Mutex::new(tx);
        let proved = move |proof: &WlfmProof| {
            let _ = tx_proof
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .send(Out::Proof(Box::new(proof.clone())));
        };
        let hooks = LeafHooks {
            built: &built,
            sink: &sink,
            proved: &proved,
        };
        crate::closedr::set(None);
        crate::closedr::set_prover_range(Some(crate::closedr::ProverRange { id: 1, cut }));
        let run = cj::prove_range_leaf_levels_hooked(elf, &input, Some(&hooks));
        crate::closedr::set_prover_range(None);
        crate::closedr::set(None);
        drop(hooks);
        run
    });
    let (run, _, _) = proved?;
    let (early_at, proof_at, proof_ms, pieces, piece_bytes, proof_bytes) =
        stats_rx.recv().unwrap_or_default();
    let l = &run.times.levels[0];
    clock.base_end = clock.input_in + run.times.base;
    clock.leaf_exec_from = clock.input_in + l.execute_from;
    clock.leaf_executed = clock.input_in + l.executed;
    clock.leaf_prove = l.prove;
    clock.leaf_end = clock.input_in + l.end;
    clock.artifacts_sent = early_at;
    clock.proof_sent = proof_at;
    clock.proof_sent_unix_ms = proof_ms;
    clock.pieces = pieces;
    clock.piece_bytes = piece_bytes;
    clock.proof_bytes = proof_bytes;
    eprintln!("CLOSEDR PAIR worker job: {clock:?}");
    conn.send(Instant::now() + JOB, attempt, Kind::Result, &clock)
        .map_err(io_err)
}

// ----------------------------- the coordinator -----------------------------

/// The coordinator's end of a resident pair: one authenticated link to the
/// worker, kept across blocks.
pub(crate) struct PairCoordinator {
    conn: Connection,
    elf: Vec<u8>,
}

/// One block proved by the pair: the file, both statements' cut file, and
/// the clocks (coordinator seconds from the block's start).
pub(crate) struct PairRun {
    pub(crate) file: Vec<u8>,
    pub(crate) wall: f64,
    pub(crate) marks: Vec<(&'static str, f64)>,
    pub(crate) worker: WorkerClock,
    /// The worker's proof frame's arrival, unix ms (link tail = this minus
    /// the worker's `proof_sent_unix_ms`, both machines' clocks).
    pub(crate) proof_in_unix_ms: u64,
}

impl PairCoordinator {
    pub(crate) fn connect(
        worker: SocketAddr,
        token: &Digest32,
        elf: &[u8],
    ) -> Result<Self, String> {
        let deadline = Instant::now() + HANDSHAKE;
        let stream = loop {
            match TcpStream::connect_timeout(&worker, Duration::from_secs(5)) {
                Ok(s) => break s,
                Err(e) if Instant::now() < deadline => {
                    eprintln!("CLOSEDR PAIR coordinator: connect {worker}: {e}, retrying");
                    std::thread::sleep(Duration::from_millis(500));
                }
                Err(e) => return Err(io_err(e)),
            }
        };
        let conn =
            wire::authenticate(stream, deadline, token, &context(elf), true).map_err(io_err)?;
        conn.session_keepalive().map_err(io_err)?;
        Ok(Self {
            conn,
            elf: elf.to_vec(),
        })
    }

    /// One block: range 0 here, range 1 on the worker, the join streamed
    /// from both leaves, the wrap and the pair file.
    pub(crate) fn prove(&self, input: &[u8], cut: usize) -> Result<PairRun, String> {
        let t0 = Instant::now();
        let now = || t0.elapsed().as_secs_f64();
        let marks = std::sync::Mutex::new(Vec::<(&'static str, f64)>::new());
        let mark = |name: &'static str| {
            marks
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((name, now()));
        };
        let attempt: Attempt = wire::random().map_err(io_err)?;
        let clock = Clock::default();
        let format = JoinFormat::compression(ProofCompression::Four);
        // A leaf's child, layout, id, output and statement, by range; range
        // 0's level rounds.
        type Side = (
            usize,
            WlfmChild,
            cj::RangeLayout,
            cj::RangeIdent,
            crate::block_whir::OwnedBlockStatement,
            Option<u8>,
        );
        let (side_tx, side_rx) = mpsc::channel::<Side>();
        let (input_tx, input_rx) = mpsc::channel::<JoinInput>();
        let (free_tx, free_rx) = mpsc::channel::<()>();
        let (cut_tx, cut_rx) = mpsc::channel::<Vec<u32>>();
        let conn = &self.conn;
        let elf = &self.elf[..];
        let result = std::thread::scope(
            |scope| -> Result<(Vec<u8>, f64, WorkerClock, u64), String> {
                // The job and the input to the worker.
                let sender = scope.spawn(|| -> Result<(), String> {
                    let deadline = Instant::now() + JOB;
                    let job = RangeJob {
                        range: 1,
                        cut: cut as u64,
                        input_len: input.len() as u64,
                        input_digest: hash(input),
                    };
                    conn.send(deadline, attempt, Kind::Job, &job)
                        .map_err(io_err)?;
                    for chunk in input.chunks(wire::INPUT_CHUNK) {
                        conn.write_frame(deadline, Kind::InputChunk, attempt, chunk)
                            .map_err(io_err)?;
                    }
                    mark("input-sent");
                    Ok(())
                });
                // The worker's frames: its leaf's early artifacts, its pieces,
                // its proof, then its clock.
                let side_remote = side_tx.clone();
                let input_remote = input_tx.clone();
                let receiver = scope.spawn(move || -> Result<(WorkerClock, u64), String> {
                    let deadline = Instant::now() + JOB;
                    let mut reader = conn.reader();
                    let mut proof_in = 0u64;
                    let mut early = false;
                    loop {
                        let (_, kind, bytes) = reader
                            .receive(
                                deadline,
                                Some(attempt),
                                &[
                                    Kind::LeafArtifacts,
                                    Kind::LeafPiece,
                                    Kind::Leaf,
                                    Kind::Result,
                                ],
                            )
                            .map_err(io_err)?;
                        match kind {
                            Kind::LeafArtifacts => {
                                mark("w-artifacts-in");
                                let e: RemoteLeafEarly = wire::decode(&bytes).map_err(io_err)?;
                                let layout = e.layout.layout()?;
                                let bound = crate::closedr::leaf_bound(&e.plan_id, 1);
                                if !e.artifacts.within_format_heights() {
                                    return Err("the worker's leaf shapes are above the cap".into());
                                }
                                let artifacts =
                                    e.artifacts.into_artifacts(e.rounds, Some(bound))?;
                                let child = WlfmChild {
                                    artifacts,
                                    num_public_words: layout.total(),
                                    cap_mux: Some(crate::lfm::merkle_cap::CapMux::Packed),
                                };
                                let ident = cj::RangeIdent {
                                    id: e.plan_id,
                                    output: e.statement.public_output.clone(),
                                };
                                early = true;
                                let _ = side_remote.send((
                                    1,
                                    child,
                                    layout,
                                    ident,
                                    e.statement,
                                    e.rounds,
                                ));
                            }
                            Kind::LeafPiece => {
                                if !early {
                                    return Err("a leaf piece before its artifacts".into());
                                }
                                let p: RemotePiece = wire::decode(&bytes).map_err(io_err)?;
                                if p.index == 0 {
                                    mark("w-front-in");
                                }
                                let _ = input_remote.send(JoinInput::Piece(
                                    1,
                                    p.index as usize,
                                    p.words()?,
                                ));
                            }
                            Kind::Leaf => {
                                if !early {
                                    return Err("a leaf proof before its artifacts".into());
                                }
                                proof_in = unix_ms();
                                mark("w-proof-in");
                                let p: RemoteLeafProof = wire::decode(&bytes).map_err(io_err)?;
                                let _ = input_remote.send(JoinInput::Proof(1, p.proof));
                            }
                            Kind::Result => {
                                let c: WorkerClock = wire::decode(&bytes).map_err(io_err)?;
                                return Ok((c, proof_in));
                            }
                            _ => return Err("an unexpected frame".into()),
                        }
                    }
                });
                // Range 0 here, its leaf handed to the join as it proves.
                let side_local = side_tx;
                let input_local = input_tx;
                let local = scope.spawn(move || -> Result<(), String> {
                let built = |plan: &crate::lfm::whir_block::WhirBlockPlan,
                             base: &crate::block_whir::BlockWhirProof,
                             build: &crate::lfm::wlfm::WlfmBuild|
                 -> Result<WlfmChild, String> {
                    mark("c-leaf-built");
                    let layout = cj::RangeLayout::of(plan);
                    let child = cj::range_child(&layout, build);
                    let _ = side_local.send((
                        0,
                        child.clone(),
                        layout,
                        cj::RangeIdent::of(plan),
                        base.statement().to_owned(),
                        level_rounds(plan),
                    ));
                    Ok(child)
                };
                let pieces = std::sync::Mutex::new(input_local.clone());
                let sink = |index: usize, words: Vec<LfmWord>| {
                    let _ = pieces
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .send(JoinInput::Piece(0, index, words));
                };
                let proofs = std::sync::Mutex::new(input_local);
                let free = std::sync::Mutex::new(free_tx);
                let proved = |proof: &WlfmProof| {
                    mark("c-leaf-proved");
                    let _ = proofs
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .send(JoinInput::Proof(0, proof.clone()));
                    let _ = free.lock().unwrap_or_else(|e| e.into_inner()).send(());
                };
                let hooks = LeafHooks {
                    built: &built,
                    sink: &sink,
                    proved: &proved,
                };
                crate::closedr::set(None);
                crate::closedr::set_prover_range(Some(crate::closedr::ProverRange { id: 0, cut }));
                let run = cj::prove_range_leaf_levels_hooked(elf, input, Some(&hooks));
                let header = crate::closedr::get();
                crate::closedr::set_prover_range(None);
                crate::closedr::set(None);
                let (run, _, _) = run?;
                mark("c-run-returned");
                eprintln!(
                    "CLOSEDR PAIR coordinator range 0: base end {:.2}s · L1 exec {:.2}->{:.2} prove {:.2} end {:.2}",
                    run.times.base,
                    run.times.levels[0].execute_from,
                    run.times.levels[0].executed,
                    run.times.levels[0].prove,
                    run.times.levels[0].end
                );
                let header = header.ok_or("range 0 left no header")?;
                let _ = cut_tx.send(header.exit);
                Ok(())
            });
                // The join: built once both children are in, proved once range
                // 0's leaf has let the card go, then the wrap and the file.
                let joined = (|| -> Result<Vec<u8>, String> {
                    let mut sides: [Option<Side>; 2] = [None, None];
                    for _ in 0..2 {
                        let side = side_rx.recv().map_err(|_| "a leaf never came")?;
                        let r = side.0;
                        sides[r] = Some(side);
                    }
                    mark("join-children-in");
                    let [Some(s0), Some(s1)] = sides else {
                        return Err("both leaves".into());
                    };
                    let children = [s0.1, s1.1];
                    let layouts = [s0.2, s1.2];
                    let idents = [s0.3, s1.3];
                    let statements = [s0.4, s1.4];
                    let mut built = cj::build_streamed_range_join_of(
                        (s0.5, [&idents[0].id, &idents[1].id]),
                        &children,
                        &layouts,
                        format,
                        clock,
                        input_rx,
                    )?;
                    mark("join-built");
                    free_rx
                        .recv()
                        .map_err(|_| "range 0's leaf never let the card go")?;
                    built.prove_filled(clock)?;
                    mark("join-proved");
                    let mut retained = None;
                    let (proof, points) = built.prove_streamed(clock, &mut retained)?;
                    let (level, streamed) = cj::take_retained(&mut retained)?;
                    let cut_file = cut_rx.recv().map_err(|_| "range 0's cut file")?;
                    let file = cj::prove_pair_wrap_of(
                        [&idents[0], &idents[1]],
                        &layouts,
                        [&statements[0], &statements[1]],
                        &cut_file,
                        ProofCompression::Four,
                        (level, proof, points, streamed),
                        clock,
                    )?;
                    mark("file");
                    Ok(file)
                })();
                let wall = now();
                let local = local.join().map_err(|_| "range 0's thread panicked")?;
                let sent = sender.join().map_err(|_| "the sender panicked")?;
                let received = receiver.join().map_err(|_| "the receiver panicked")?;
                let file = joined.map_err(|e| {
                    format!(
                        "the pair: {e} (range 0: {local:?}, sender: {sent:?}, worker: {:?})",
                        received.as_ref().err()
                    )
                })?;
                local?;
                sent?;
                let (worker, proof_in) = received?;
                Ok((file, wall, worker, proof_in))
            },
        )?;
        let (file, wall, worker, proof_in_unix_ms) = result;
        Ok(PairRun {
            file,
            wall,
            marks: marks.into_inner().unwrap_or_else(|e| e.into_inner()),
            worker,
            proof_in_unix_ms,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closedr_pair_wire_layout_round_trips() {
        let layout = cj::RangeLayout {
            top: crate::lfm::block_node::BlockLayout::top(2, 48),
            edge: vec![EdgeWord::Root, EdgeWord::Point, EdgeWord::Answer],
        };
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&WireLayout::of(&layout)).unwrap();
        let back: WireLayout = wire::decode(&bytes).unwrap();
        assert_eq!(back.layout().unwrap(), layout);
        let mut bad = WireLayout::of(&layout);
        bad.edge.push(3);
        assert!(bad.layout().is_err(), "an unknown EDGE kind is refused");
    }

    #[test]
    fn closedr_pair_piece_round_trips_and_refuses_bad_lanes() {
        use crate::tables::types::FE;
        let words: Vec<LfmWord> = vec![
            [FE::from(5u64), FE::zero(), FE::zero(), FE::zero()],
            [
                FE::from(1u64),
                FE::from(2u64),
                FE::from(3u64),
                FE::from(4u64),
            ],
            [FE::zero(); 4],
            [FE::from(9u64), FE::zero(), FE::from(7u64), FE::zero()],
        ];
        let piece = RemotePiece::new(3, &words);
        assert_eq!(piece.lens, vec![1, 4, 0, 3]);
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&piece).unwrap();
        let back: RemotePiece = wire::decode(&bytes).unwrap();
        assert_eq!(back.words().unwrap(), words);
        let modulus = 0xffff_ffff_0000_0001u64;
        let mut bad = RemotePiece::new(3, &words);
        bad.lanes[0] = modulus + 5;
        assert!(bad.words().is_err(), "a non-canonical lane");
        let mut short = RemotePiece::new(3, &words);
        short.lanes.pop();
        assert!(short.words().is_err(), "fewer lanes than the lengths");
        let mut long = RemotePiece::new(3, &words);
        long.lanes.push(1);
        assert!(long.words().is_err(), "lanes past the lengths");
        let mut wide = RemotePiece::new(3, &words);
        wide.lens[0] = 5;
        assert!(wide.words().is_err(), "a word of five lanes");
    }
}
