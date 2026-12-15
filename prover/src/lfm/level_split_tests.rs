//! Route 2's pair, stage 2 (design D-ROUTE2-PAIR piece 9): a CLOSING level's
//! groups proved split between two processes (two threads over channels
//! here). Each side fills the whole level, commits and opens its own groups;
//! the coordinator assembles them in group order and opens the one closing
//! stack from every group's claims. The proof is the one-process prove's
//! byte for byte, and the observer sees the same pieces in the same order
//! (each group, then the closing opening). The same bytes when the worker's
//! parts are lost, when its argue arrives well formed and wrong, when its
//! claims arrive wrong (the closing opening built from them is refused by the
//! coordinator's check), and when the worker sends nothing.

use super::wlfm::{
    Committed, GroupExchange, OpenedGroups, WlfmLevers, WlfmPrep, WlfmProof, WlfmProving,
    WlfmRate, build_wlfm_under, execute_and_fill, prove_wlfm, prove_wlfm_traces_observed,
    prove_wlfm_traces_split, test_format, verify_wlfm,
};
use crate::tables::types::{FEE, GoldilocksExtension};
use multilinear::whir_commit::Commitment;
use std::sync::mpsc;

type Receipt = (usize, Committed<GoldilocksExtension>);
type Receipts = Vec<Receipt>;

enum PairMessage {
    Receipts(Receipts),
    Parts(Commitment, OpenedGroups),
}

/// One side of a split level in one process: the peer is the other end of
/// two channels.
pub(super) struct PairExchange {
    own: Vec<usize>,
    assembles: bool,
    tx: mpsc::Sender<PairMessage>,
    rx: mpsc::Receiver<PairMessage>,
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
        };
        let worker = Self {
            own: worker.to_vec(),
            assembles: false,
            tx: to_coordinator,
            rx: from_coordinator,
        };
        (coordinator, worker)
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
            PairMessage::Parts(..) => Err("parts before receipts".into()),
        }
    }

    fn send_parts(&mut self, seal: &Commitment, own: OpenedGroups) -> Result<(), String> {
        self.tx
            .send(PairMessage::Parts(*seal, own))
            .map_err(|_| "the peer left".into())
    }

    fn peer_parts(&mut self, seal: &Commitment) -> Result<OpenedGroups, String> {
        match self.rx.recv().map_err(|_| "the peer left")? {
            PairMessage::Parts(peer_seal, parts) if peer_seal == *seal => Ok(parts),
            PairMessage::Parts(..) => Err("the peer's parts are under another front".into()),
            PairMessage::Receipts(_) => Err("receipts after the front".into()),
        }
    }
}

/// How the worker's side misbehaves in a case.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Worker {
    Honest,
    /// Its opened groups never reach the coordinator.
    Lost,
    /// One factor value of its first group's argue moved by one.
    TamperedArgue,
    /// One claim value of its first group moved by one (the parts honest):
    /// the closing opening the coordinator builds from it is wrong.
    TamperedClaims,
    /// No worker at all: no receipts, no parts.
    Absent,
}

/// The worker's end under a [`Worker`] case.
struct Contributor {
    end: PairExchange,
    case: Worker,
}

impl GroupExchange for Contributor {
    fn own(&self, groups: usize) -> Vec<usize> {
        self.end.own(groups)
    }

    fn assembles(&self) -> bool {
        false
    }

    fn receipts(&mut self, own: &[Receipt]) -> Result<Receipts, String> {
        self.end.receipts(own)
    }

    fn send_parts(&mut self, seal: &Commitment, mut own: OpenedGroups) -> Result<(), String> {
        match self.case {
            Worker::Honest | Worker::Absent => {}
            Worker::Lost => {
                let (tx, _) = mpsc::channel();
                drop(std::mem::replace(&mut self.end.tx, tx));
                return Ok(());
            }
            Worker::TamperedArgue => {
                let argue = own[0].1.argue.as_mut().ok_or("no argue")?;
                let value = argue
                    .factor_values
                    .iter_mut()
                    .flatten()
                    .next()
                    .ok_or("no factor value")?;
                *value += FEE::one();
            }
            Worker::TamperedClaims => {
                let value = own[0].2.1.first_mut().ok_or("no claim value")?;
                *value += FEE::one();
            }
        }
        self.end.send_parts(seal, own)
    }

    fn peer_parts(&mut self, _seal: &Commitment) -> Result<OpenedGroups, String> {
        Err("a contributor waits for no parts".into())
    }
}

fn bytes(proof: &WlfmProof) -> Vec<u8> {
    rkyv::to_bytes::<rkyv::rancor::Error>(proof)
        .unwrap()
        .to_vec()
}

/// The lean fixture under the fixed chain's level-1 levers (a closing level),
/// one stacked polynomial a group so that it has several groups.
fn closing_fixture() -> (super::compiler::LfmProgram, super::wlfm::WlfmBuild) {
    use super::levels::{ChainKind, DEFAULT_BLOCK_LAST, levers_bound};
    let program = super::b3l_wlfm_tests::honest();
    let levers: WlfmLevers = levers_bound(DEFAULT_BLOCK_LAST, ChainKind::FixedClosing, 1, false);
    assert_eq!(levers.prep, WlfmPrep::Closing);
    let build = build_wlfm_under(&program, HASHER, WlfmRate::Two, levers, true)
        .expect("the lean fixture builds under the fixed chain's level-1 levers");
    (program, build)
}

const HASHER: super::hash::HasherKind = super::hash::HasherKind::Poseidon1W16;

/// The tests' thread settings: few queries, no grind, one stacked polynomial
/// a group. Thread-local, so each side's thread takes them.
fn settings() -> (test_format::Override, test_format::GroupPolysOverride) {
    (
        test_format::set(Some(2)),
        test_format::set_group_polys(1),
    )
}

/// The level proved split under `case`, the worker on `worker_groups`; the
/// coordinator's proof.
fn split_prove(
    program: &super::compiler::LfmProgram,
    build: &super::wlfm::WlfmBuild,
    worker_groups: &[usize],
    case: Worker,
    observe: super::wlfm::WlfmObserver<'_>,
) -> WlfmProof {
    let groups = build.artifacts.sizes.len();
    let fill = || execute_and_fill(program, &[], HASHER).expect("executes");
    let (mut coordinator, worker) = PairExchange::pair(groups, worker_groups);
    std::thread::scope(|scope| {
        let share = scope.spawn(|| {
            let _settings = settings();
            if case == Worker::Absent {
                drop(worker);
                return Ok(None);
            }
            let mut worker = Contributor { end: worker, case };
            prove_wlfm_traces_split(build, fill(), &mut worker, &|_| {})
        });
        let proof = prove_wlfm_traces_split(build, fill(), &mut coordinator, observe);
        let share = share.join().unwrap();
        assert!(
            matches!(share, Ok(None)),
            "{case:?}: the worker's side returns no proof: {:?}",
            share.map(|p| p.is_some())
        );
        proof
            .unwrap_or_else(|e| panic!("{case:?}: the split prove: {e}"))
            .expect("the coordinator assembles")
    })
}

/// The closing level proved whole (streamed), then split with the worker on
/// every other group, under each worker case: same bytes and same observed
/// pieces in every case.
#[test]
fn a_closing_level_split_between_two_owners_is_the_whole_level_byte_for_byte() {
    let _settings = settings();
    let (program, build) = closing_fixture();
    let a = &build.artifacts;
    let groups = a.sizes.len();
    assert!(groups >= 2, "the level needs two groups to split: {groups}");
    let fill = || execute_and_fill(&program, &[], HASHER).expect("executes");
    let seen = std::sync::Mutex::new(Vec::new());
    let observe = |opened: stark::multilinear_block::GroupOpened<'_, _, _>| {
        seen.lock().unwrap().push((
            opened.group,
            opened.roots.len(),
            opened.commit_ood.len(),
            opened.claim_points.len(),
            opened.claim_values.len(),
            opened.prepared.is_some(),
        ));
    };
    let whole = prove_wlfm_traces_observed(&build, fill(), true, WlfmProving::Streamed, &observe)
        .expect("the whole level proves");
    verify_wlfm(a, &whole, &whole.public_words).expect("the whole level verifies");
    let whole_seen = std::mem::take(&mut *seen.lock().unwrap());
    assert_eq!(whole_seen.len(), groups + 1, "each group, then the closing opening");
    let held = prove_wlfm(&program, &build, &[]).expect("the held prove");
    println!(
        "LEVEL SPLIT TEST: groups {groups} sizes {:?} whole {} B held == streamed {}",
        a.sizes,
        bytes(&whole).len(),
        bytes(&held) == bytes(&whole)
    );
    let worker_groups: Vec<usize> = (0..groups).filter(|g| g % 2 == 1).collect();
    for case in [
        Worker::Honest,
        Worker::Lost,
        Worker::TamperedArgue,
        Worker::TamperedClaims,
        Worker::Absent,
    ] {
        let split = split_prove(&program, &build, &worker_groups, case, &observe);
        assert!(
            bytes(&whole) == bytes(&split),
            "{case:?}: the split level's proof differs from the whole level's"
        );
        assert_eq!(
            std::mem::take(&mut *seen.lock().unwrap()),
            whole_seen,
            "{case:?}: the observed pieces"
        );
        println!("LEVEL SPLIT TEST: {case:?} identical");
    }
}

/// The coordinator's check is load-bearing: with it skipped (a mutant), a
/// worker's moved argue value or moved claim is assembled into a proof that
/// differs from the whole level's and that the level's verifier refuses (the
/// moved claim through the closing opening).
#[test]
fn without_the_coordinators_check_a_moved_part_or_claim_reaches_the_proof() {
    let _settings = settings();
    let (program, build) = closing_fixture();
    let a = &build.artifacts;
    let groups = a.sizes.len();
    let worker_groups: Vec<usize> = (0..groups).filter(|g| g % 2 == 1).collect();
    let whole = split_prove(&program, &build, &worker_groups, Worker::Honest, &|_| {});
    for case in [Worker::TamperedArgue, Worker::TamperedClaims] {
        super::wlfm::SPLIT_CHECK_SKIPPED_FOR_TEST.with(|c| c.set(true));
        let moved = split_prove(&program, &build, &worker_groups, case, &|_| {});
        super::wlfm::SPLIT_CHECK_SKIPPED_FOR_TEST.with(|c| c.set(false));
        assert!(
            bytes(&moved) != bytes(&whole),
            "{case:?}: the moved value reached no byte"
        );
        let e = verify_wlfm(a, &moved, &moved.public_words)
            .expect_err("a moved part or claim must be refused");
        println!("LEVEL SPLIT MUTANT {case:?}: {e}");
        if case == Worker::TamperedClaims {
            assert!(e.starts_with("the closing opening"), "{e}");
        }
    }
}
