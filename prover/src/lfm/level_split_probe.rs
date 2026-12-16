//! Route 2's pair, stage 2 (design D-ROUTE2-PAIR piece 9), in one process:
//! an in-process [`GroupExchange`] (two channels) for the tests, and a box
//! probe of a real block's fixed-chain level 1 proved split between two
//! owners on ONE card, the two owners' card phases in turn (coordinator
//! commit, worker commit, coordinator opening, worker opening), right
//! before the driver's whole level-1 prove. It prints each side's seconds and
//! the coordinator's closing and check, and whether the split proof is the
//! whole prove's byte for byte. The ignored probe reads its block from
//! `ZF_L1S_ELF` / `ZF_L1S_INPUT` and the worker's groups from `ZF_L1S_SPLIT`
//! (default: the two-card price assignment's card 1); harness inputs, not
//! prover settings.

use super::whir_block::WhirBlockPlan;
use super::wlfm::{
    ColumnClaims, Committed, GroupExchange, OpenedGroups, WlfmBuild, WlfmProof, execute_and_fill,
    prove_wlfm_traces_split,
};
use super::word::LfmWord;
use crate::tables::types::GoldilocksExtension;
use digest::Digest;
use multilinear::whir_commit::Commitment;
use std::sync::{Mutex, mpsc};
use std::time::Instant;

pub(super) type Receipt = (usize, Committed<GoldilocksExtension>);
pub(super) type Receipts = Vec<Receipt>;

pub(super) type Claims = Vec<(usize, ColumnClaims)>;

enum PairMessage {
    Receipts(Receipts),
    Claims(Commitment, Claims),
    Parts(Commitment, OpenedGroups),
}

/// One side of a split level in one process: the peer is the other end of
/// two channels.
pub(super) struct PairExchange {
    own: Vec<usize>,
    assembles: bool,
    tx: mpsc::Sender<PairMessage>,
    rx: mpsc::Receiver<PairMessage>,
    /// Parts that arrived where early claims were awaited.
    stash: Option<PairMessage>,
}

impl PairExchange {
    /// The coordinator's end (every group not in `worker`) and the worker's.
    pub(super) fn pair(groups: usize, worker: &[usize]) -> (Self, Self) {
        let (to_worker, from_coordinator) = mpsc::channel();
        let (to_coordinator, from_worker) = mpsc::channel();
        let coordinator = Self {
            own: (0..groups).filter(|g| !worker.contains(g)).collect(),
            assembles: true,
            tx: to_worker,
            rx: from_worker,
            stash: None,
        };
        let worker = Self {
            own: worker.to_vec(),
            assembles: false,
            tx: to_coordinator,
            rx: from_coordinator,
            stash: None,
        };
        (coordinator, worker)
    }

    /// This end's sender dropped: the peer's next wait ends in an error.
    pub(super) fn hang_up(&mut self) {
        let (tx, _) = mpsc::channel();
        drop(std::mem::replace(&mut self.tx, tx));
    }
}

impl GroupExchange for PairExchange {
    fn own(&self, _groups: usize) -> Vec<usize> {
        self.own.clone()
    }

    fn assembles(&self) -> bool {
        self.assembles
    }

    fn receipts(&mut self, own: &[Receipt]) -> Result<Receipts, String> {
        self.tx
            .send(PairMessage::Receipts(own.to_vec()))
            .map_err(|_| "the peer left")?;
        match self.rx.recv().map_err(|_| "the peer left")? {
            PairMessage::Receipts(peer) => Ok(peer),
            _ => Err("parts or claims before receipts".into()),
        }
    }

    fn send_parts(&mut self, seal: &Commitment, own: OpenedGroups) -> Result<(), String> {
        self.tx
            .send(PairMessage::Parts(*seal, own))
            .map_err(|_| "the peer left".into())
    }

    fn peer_parts(&mut self, seal: &Commitment) -> Result<OpenedGroups, String> {
        let next = match self.stash.take() {
            Some(message) => message,
            None => self.rx.recv().map_err(|_| "the peer left")?,
        };
        match next {
            PairMessage::Parts(peer_seal, parts) if peer_seal == *seal => Ok(parts),
            PairMessage::Parts(..) => Err("the peer's parts are under another front".into()),
            _ => Err("receipts or claims where the parts were awaited".into()),
        }
    }

    fn send_claims(&mut self, seal: &Commitment, claims: Claims) -> Result<(), String> {
        self.tx
            .send(PairMessage::Claims(*seal, claims))
            .map_err(|_| "the peer left".into())
    }

    fn peer_claims(&mut self, seal: &Commitment) -> Result<Claims, String> {
        match self.rx.recv().map_err(|_| "the peer left")? {
            PairMessage::Claims(peer_seal, claims) if peer_seal == *seal => Ok(claims),
            PairMessage::Claims(..) => Err("the peer's claims are under another front".into()),
            parts @ PairMessage::Parts(..) => {
                self.stash = Some(parts);
                Err("the peer's parts came before its claims".into())
            }
            PairMessage::Receipts(_) => Err("receipts after the front".into()),
        }
    }
}

/// The probe's coordinator end on ONE card: the two owners' device phases in
/// turn (coordinator commit, worker commit, coordinator opening, worker
/// opening), as two hosts' cards would not need. The worker starts its
/// commit at `go`, and the coordinator's receipts reach it only once the
/// coordinator's own groups are opened. The bytes are the same in any order.
struct OneCard {
    end: PairExchange,
    go: Option<mpsc::Sender<()>>,
    held: Option<Receipts>,
    /// When the coordinator's receipts were held and when the worker's came.
    stamps: Vec<(&'static str, Instant)>,
}

impl GroupExchange for OneCard {
    fn own(&self, groups: usize) -> Vec<usize> {
        self.end.own(groups)
    }

    fn assembles(&self) -> bool {
        true
    }

    fn receipts(&mut self, own: &[Receipt]) -> Result<Receipts, String> {
        self.stamps.push(("c-committed", Instant::now()));
        self.held = Some(own.to_vec());
        drop(self.go.take());
        let peer = match self.end.rx.recv().map_err(|_| "the peer left")? {
            PairMessage::Receipts(peer) => Ok(peer),
            _ => Err("parts or claims before receipts".into()),
        };
        self.stamps.push(("w-committed", Instant::now()));
        peer
    }

    fn send_parts(&mut self, _seal: &Commitment, _own: OpenedGroups) -> Result<(), String> {
        Err("the coordinator sends no parts".into())
    }

    fn peer_parts(&mut self, seal: &Commitment) -> Result<OpenedGroups, String> {
        if self.held.is_none() {
            // The early closing ended (peer_claims released the receipts).
            self.stamps.push(("c-closed", Instant::now()));
        }
        if let Some(held) = self.held.take() {
            self.stamps.push(("c-opened", Instant::now()));
            self.end
                .tx
                .send(PairMessage::Receipts(held))
                .map_err(|_| "the peer left")?;
        }
        let parts = self.end.peer_parts(seal);
        if self.end.stash.is_none() && !self.stamps.iter().any(|(n, _)| *n == "w-opened") {
            self.stamps.push(("w-opened", Instant::now()));
        }
        parts
    }

    /// On one card the coordinator's receipts reach the worker here (its own
    /// groups are opened); the worker's claims are taken as they come, then
    /// its parts are awaited too (stashed), so the early closing does not
    /// share the card with the worker's openings. Two cards would overlap
    /// them; the stamps let the probe say by how much.
    fn peer_claims(
        &mut self,
        seal: &Commitment,
    ) -> Result<super::level_split_probe::Claims, String> {
        self.stamps.push(("c-opened", Instant::now()));
        let held = self.held.take().ok_or("no receipts held")?;
        self.end
            .tx
            .send(PairMessage::Receipts(held))
            .map_err(|_| "the peer left")?;
        let claims = self.end.peer_claims(seal);
        self.stamps.push(("w-claims", Instant::now()));
        if claims.is_ok() {
            let parts = self.end.rx.recv().map_err(|_| "the peer left")?;
            self.stamps.push(("w-opened", Instant::now()));
            self.end.stash = Some(parts);
        }
        claims
    }
}

/// The armed probe: the worker's groups (empty: the price assignment's),
/// level 1's arena once the driver kept it, and the split proof's digest.
struct Armed {
    worker: Vec<usize>,
    arena: Option<Vec<LfmWord>>,
    split: Option<String>,
}

static PROBE: Mutex<Option<Armed>> = Mutex::new(None);

fn armed() -> std::sync::MutexGuard<'static, Option<Armed>> {
    PROBE.lock().unwrap_or_else(|e| e.into_inner())
}

/// The driver's hook: level 1's whole arena kept when the probe is armed.
pub(super) fn keep_arena(arena: impl FnOnce() -> Vec<LfmWord>) {
    if let Some(probe) = armed().as_mut() {
        probe.arena = Some(arena());
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn digest(proof: &WlfmProof) -> String {
    let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(proof).expect("the proof serializes");
    hex(&sha2::Sha256::digest(&bytes))
}

/// The driver's hook before the whole level-1 prove: when armed, level 1
/// proved split between two owners on this card from the kept arena.
pub(super) fn before_level1(plan: &WhirBlockPlan, build: &WlfmBuild) {
    let (worker, arena) = {
        let mut guard = armed();
        let Some(probe) = guard.as_mut() else {
            return;
        };
        (probe.worker.clone(), probe.arena.take())
    };
    match split_level1(plan, build, worker, arena) {
        Ok(d) => {
            if let Some(probe) = armed().as_mut() {
                probe.split = Some(d);
            }
        }
        Err(e) => eprintln!("L1S PROBE ERROR {e}"),
    }
}

fn split_level1(
    plan: &WhirBlockPlan,
    build: &WlfmBuild,
    worker: Vec<usize>,
    arena: Option<Vec<LfmWord>>,
) -> Result<String, String> {
    let arena = arena.ok_or("level 1's arena was not kept")?;
    let a = &build.artifacts;
    let groups = a.sizes.len();
    let prices = super::wlfm::level_group_prices(a);
    let worker = if worker.is_empty() {
        super::wlfm::split_worker_groups(a)
    } else {
        worker
    };
    if worker.is_empty() || worker.len() == groups {
        return Err(format!(
            "worker groups {worker:?} of {groups}: nothing to split"
        ));
    }
    let t = Instant::now();
    let (program, _, _) = plan.closed_block_program_marked_timed(true)?;
    let program_secs = t.elapsed().as_secs_f64();
    let arenas = [arena];
    let hasher = a.hasher;
    let fill = || -> Result<(super::proof::LfmFilled, f64), String> {
        let t = Instant::now();
        let filled = execute_and_fill(&program, &arenas, hasher)?;
        Ok((filled, t.elapsed().as_secs_f64()))
    };
    let (c_filled, c_fill) = fill()?;
    eprintln!(
        "L1S SETUP groups {groups} sizes {:?} prices {prices:?} worker {worker:?} program {program_secs:.3} c_fill {c_fill:.3} arena_words {}",
        a.sizes,
        arenas[0].len()
    );
    let (coordinator, mut worker_end) = PairExchange::pair(groups, &worker);
    let (go, wait) = mpsc::channel::<()>();
    let mut coordinator = OneCard {
        end: coordinator,
        go: Some(go),
        held: None,
        stamps: Vec::new(),
    };
    let (proof, w_stamps, c_secs, t0) = std::thread::scope(|scope| {
        let share = scope.spawn(|| -> Result<(f64, f64, f64, Instant), String> {
            let wait = wait;
            let (filled, w_fill) = fill()?;
            let _ = wait.recv();
            let start = Instant::now();
            let _ = prove_wlfm_traces_split(build, filled, &mut worker_end, &|_| {})?;
            let stamps = super::wlfm::take_wlfm_stamps().ok_or("no worker stamps")?;
            Ok((w_fill, stamps.phase_a, stamps.phase_b, start))
        });
        let t0 = Instant::now();
        let proof = prove_wlfm_traces_split(build, c_filled, &mut coordinator, &|_| {});
        let c_secs = t0.elapsed().as_secs_f64();
        let w = share
            .join()
            .map_err(|_| "the worker thread panicked".to_string());
        (proof, w, c_secs, t0)
    });
    let proved = proof?.ok_or("the coordinator assembled no proof")?;
    let (proof, restream) = (proved.proof, proved.restream);
    let (w_fill, w_a, w_b, _) = w_stamps??;
    let c = super::wlfm::take_wlfm_stamps().ok_or("no coordinator stamps")?;
    let at = |name: &str| {
        coordinator
            .stamps
            .iter()
            .find(|(n, _)| *n == name)
            .map_or(f64::NAN, |(_, i)| i.duration_since(t0).as_secs_f64())
    };
    let (c_committed, w_committed, c_opened, w_claims, w_opened, c_closed) = (
        at("c-committed"),
        at("w-committed"),
        at("c-opened"),
        at("w-claims"),
        at("w-opened"),
        at("c-closed"),
    );
    // On one card the phases run in turn; two cards overlap them: phase A
    // takes the longer commit (each side's phase-A stamp: the worker's span
    // between the coordinator's commit and its own includes its fill); then
    // the worker's openings beside the coordinator's openings and its early
    // closing (started once both its openings and the worker's claims are
    // in); then the coordinator's tail (assembly, observer, check).
    let c_open = c_opened - w_committed;
    let w_open = w_opened - c_opened;
    let w_claims_at = w_claims - c_opened;
    let early_close = c_closed - w_opened;
    let tail = c_secs - c_closed;
    let two_cards = c.phase_a.max(w_a) + (c_open.max(w_claims_at) + early_close).max(w_open) + tail;
    let d = digest(&proof);
    eprintln!(
        "L1S SPLIT c_commit {c_committed:.3} w_commit {:.3} c_open {c_open:.3} w_open {w_open:.3} w_claims_at {w_claims_at:.3} early_close {early_close:.3} tail(assemble+emit+check) {tail:.3} c_total {c_secs:.3} restream {restream} | stamps c_a {:.3} c_b {:.3} w_a {w_a:.3} w_b {w_b:.3} w_fill {w_fill:.3} | two-card estimate {two_cards:.3} | digest {d}",
        w_committed - c_committed,
        c.phase_a,
        c.phase_b,
    );
    Ok(d)
}

/// The driver's hook after the whole level-1 prove: the split proof's digest
/// against the whole one's.
#[allow(dead_code)] // its call in the levels driver did not survive the driver's refactor
pub(super) fn after_level1(proof: &WlfmProof, secs: f64) {
    let Some(probe) = armed().take() else {
        return;
    };
    let whole = digest(proof);
    let split = probe.split.unwrap_or_default();
    eprintln!(
        "L1S IDENTITY proof_equal={} whole_secs {secs:.3} whole {whole} split {split}",
        whole == split
    );
}

#[test]
#[ignore = "box probe: a real block's fixed level 1, whole and split on one card"]
fn level1_split_probe() {
    use super::last_level::ProofCompression;
    use super::levels::FixedRequest;
    let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k} unset"));
    let elf = std::fs::read(var("ZF_L1S_ELF")).unwrap();
    let input = std::fs::read(var("ZF_L1S_INPUT")).unwrap();
    let worker: Vec<usize> = std::env::var("ZF_L1S_SPLIT")
        .ok()
        .filter(|s| !s.is_empty())
        .map(|s| s.split(',').map(|g| g.trim().parse().unwrap()).collect())
        .unwrap_or_default();
    let compression = ProofCompression::Four;
    *armed() = Some(Armed {
        worker,
        arena: None,
        split: None,
    });
    let format = crate::block_whir::BlockFormat::DEFAULT;
    crate::zf_format::ZfFormat::install(format.zf).unwrap();
    let t = Instant::now();
    let run = super::levels::prove_block_levels_routed(
        elf.as_slice().into(),
        &input,
        &super::proof::block_base_options_under(&format.zf),
        &format,
        &crate::block_whir::BlockOptions::production(),
        compression.stop(),
        true,
        true,
        false,
        compression.last(),
        true,
        FixedRequest::Require,
    )
    .unwrap();
    eprintln!(
        "L1S RUN fixed {} secs {:.3}",
        run.is_fixed(),
        t.elapsed().as_secs_f64()
    );
    assert!(run.is_fixed(), "the block took the fixed chain");
    assert!(
        armed().is_none(),
        "the driver never reached level 1's prove"
    );
}
