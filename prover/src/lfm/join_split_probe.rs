//! The pair's split final join (design D-160-JOIN-SPLIT) in one process: an
//! in-process [`GroupExchange`] (two channels) for the tests, and a box probe
//! on a real block's two-range reference at compression 1: the join proved
//! whole, then split between a coordinator and a worker thread (`ZF_JS_SPLIT`
//! = the worker's groups, default `1`), each filling the whole join and
//! committing and opening its own groups; the coordinator assembles. The
//! proof and the file must equal the whole join's byte for byte. The ignored
//! probe reads its block from `ZF_JS_ELF` / `ZF_JS_INPUT` and writes under
//! `ZF_JS_OUT` (harness inputs, not prover settings).

use super::*;
use crate::tables::types::{GoldilocksExtension, GoldilocksField};
use digest::Digest;
use multilinear::whir_commit::Commitment;

type Receipt = (usize, super::super::wlfm::Committed<GoldilocksExtension>);
type Receipts = Vec<Receipt>;
pub(super) type SplitParts = Vec<(
    usize,
    super::super::wlfm::GroupParts<GoldilocksField, GoldilocksExtension>,
)>;

enum PairMessage {
    Receipts(Receipts),
    Parts(Commitment, SplitParts),
}

/// One side of the pair's split final join in one process: the peer is the
/// other end of two channels.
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

    fn send_parts(&mut self, seal: &Commitment, own: SplitParts) -> Result<(), String> {
        self.tx
            .send(PairMessage::Parts(*seal, own))
            .map_err(|_| "the peer left".into())
    }

    fn peer_parts(&mut self, seal: &Commitment) -> Result<SplitParts, String> {
        match self.rx.recv().map_err(|_| "the peer left")? {
            PairMessage::Parts(peer_seal, parts) if peer_seal == *seal => Ok(parts),
            PairMessage::Parts(..) => Err("the peer's parts are under another front".into()),
            PairMessage::Receipts(_) => Err("receipts after the front".into()),
        }
    }
}

/// A worker whose opened groups never reach the coordinator: its end of the
/// channels drops with them, so the coordinator's wait ends in an error.
#[cfg_attr(not(feature = "test-security"), allow(dead_code))]
pub(super) struct SilentParts(pub(super) PairExchange);

impl GroupExchange for SilentParts {
    fn own(&self, groups: usize) -> Vec<usize> {
        self.0.own(groups)
    }

    fn assembles(&self) -> bool {
        false
    }

    fn receipts(&mut self, own: &[Receipt]) -> Result<Receipts, String> {
        self.0.receipts(own)
    }

    fn send_parts(&mut self, _seal: &Commitment, _own: SplitParts) -> Result<(), String> {
        let (tx, _) = mpsc::channel();
        drop(std::mem::replace(&mut self.0.tx, tx));
        Ok(())
    }

    fn peer_parts(&mut self, _seal: &Commitment) -> Result<SplitParts, String> {
        Err("a contributor waits for no parts".into())
    }
}

/// The probe's coordinator end on ONE card: the two owners' device phases
/// in turn (coordinator commit, worker commit, coordinator opening, worker
/// opening), as two hosts' cards would not need. The worker starts its
/// commit at `go`, and the coordinator's receipts reach it only once the
/// coordinator's own groups are opened. The bytes are the same in any order.
struct OneCard {
    end: PairExchange,
    go: Option<mpsc::Sender<()>>,
    held: Option<Receipts>,
}

impl GroupExchange for OneCard {
    fn own(&self, groups: usize) -> Vec<usize> {
        self.end.own(groups)
    }

    fn assembles(&self) -> bool {
        true
    }

    fn receipts(&mut self, own: &[Receipt]) -> Result<Receipts, String> {
        self.held = Some(own.to_vec());
        drop(self.go.take());
        match self.end.rx.recv().map_err(|_| "the peer left")? {
            PairMessage::Receipts(peer) => Ok(peer),
            PairMessage::Parts(..) => Err("parts before receipts".into()),
        }
    }

    fn send_parts(&mut self, _seal: &Commitment, _own: SplitParts) -> Result<(), String> {
        Err("the coordinator sends no parts".into())
    }

    fn peer_parts(&mut self, seal: &Commitment) -> Result<SplitParts, String> {
        let held = self.held.take().ok_or("no receipts held")?;
        self.end
            .tx
            .send(PairMessage::Receipts(held))
            .map_err(|_| "the peer left")?;
        self.end.peer_parts(seal)
    }
}

/// A worker whose receipt is not its commit: one byte of its first root
/// flipped. The coordinator's front is then another prove's.
#[cfg_attr(not(feature = "test-security"), allow(dead_code))]
pub(super) struct TamperedReceipts(pub(super) PairExchange);

impl GroupExchange for TamperedReceipts {
    fn own(&self, groups: usize) -> Vec<usize> {
        self.0.own(groups)
    }

    fn assembles(&self) -> bool {
        false
    }

    fn receipts(&mut self, own: &[Receipt]) -> Result<Receipts, String> {
        let mut sent = own.to_vec();
        sent[0].1.roots[0][0] ^= 1;
        self.0.receipts(&sent)
    }

    fn send_parts(&mut self, seal: &Commitment, own: SplitParts) -> Result<(), String> {
        self.0.send_parts(seal, own)
    }

    fn peer_parts(&mut self, _seal: &Commitment) -> Result<SplitParts, String> {
        Err("a contributor waits for no parts".into())
    }
}

/// A worker whose opened groups arrive well formed and wrong: one factor
/// value of its first group's argue moved by one.
#[cfg_attr(not(feature = "test-security"), allow(dead_code))]
pub(super) struct TamperedParts(pub(super) PairExchange);

impl GroupExchange for TamperedParts {
    fn own(&self, groups: usize) -> Vec<usize> {
        self.0.own(groups)
    }

    fn assembles(&self) -> bool {
        false
    }

    fn receipts(&mut self, own: &[Receipt]) -> Result<Receipts, String> {
        self.0.receipts(own)
    }

    fn send_parts(&mut self, seal: &Commitment, mut own: SplitParts) -> Result<(), String> {
        let argue = own[0].1.argue.as_mut().ok_or("no argue")?;
        let value = argue
            .factor_values
            .iter_mut()
            .flatten()
            .next()
            .ok_or("no factor value")?;
        *value += crate::tables::types::FEE::one();
        self.0.send_parts(seal, own)
    }

    fn peer_parts(&mut self, _seal: &Commitment) -> Result<SplitParts, String> {
        Err("a contributor waits for no parts".into())
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
#[ignore = "box probe: a real block's final join, whole and split"]
fn join_split_probe() {
    let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k} unset"));
    let elf = std::fs::read(var("ZF_JS_ELF")).unwrap();
    let input = std::fs::read(var("ZF_JS_INPUT")).unwrap();
    let out = std::path::PathBuf::from(var("ZF_JS_OUT"));
    let windows = std::env::var("ZF_JS_WINDOWS").unwrap_or_else(|_| "auto".into());
    let worker: Vec<usize> = std::env::var("ZF_JS_SPLIT")
        .unwrap_or_else(|_| "1".into())
        .split(',')
        .map(|g| g.trim().parse().unwrap())
        .collect();
    let compression = ProofCompression::One;
    let options = BlockOptions::production();
    let program: BlockProgram<'_> = elf.as_slice().into();

    let text = format!(
        "coordinator 127.0.0.1:1\nworker 127.0.0.1:2 0 {:064x}\nwindows {windows}\n",
        1
    );
    let topology = Topology::parse(&text).unwrap();
    let cuts = topology.resolved_cuts(program, &input, &options).unwrap();
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let opts = crate::lfm::proof::block_base_options_under(&format.zf);
    let clock = Clock::reference();
    let t = Instant::now();
    let (base, prepared, (map, owners), cycles) = crate::block_whir::prove_range_reference_program(
        program, &input, &opts, &format, &options, &cuts, clock,
    )
    .unwrap();
    eprintln!(
        "JS BASE secs={:.3} cycles={cycles} cuts={cuts:?}",
        t.elapsed().as_secs_f64()
    );
    let statement = base.statement();
    let map = map.expect("two ranges give a leaf map");
    let plan = cluster_plan_from(
        program,
        &opts,
        &format,
        statement,
        Some(prepared.as_slice()).into(),
        Some(&map),
    )
    .unwrap();
    let bounds = cluster_bounds(&plan).unwrap();
    let mut leaves = Vec::new();
    for (leaf, _owner) in owners.into_iter().enumerate() {
        let arena = block_leaf_arena(&plan, &base, leaf).unwrap();
        leaves.push(prove_leaf_staged(&plan, leaf, &arena, clock).unwrap());
    }
    let format_j = JoinFormat::compression(compression);
    let (children, proofs): (Vec<_>, Vec<_>) = leaves.into_iter().unzip();
    let mut digests = Vec::new();
    for split in [false, true] {
        let tag = if split { "split" } else { "full" };
        let level = build_join(
            &children,
            &plan.child_layout(),
            level_rounds(&plan),
            format_j,
            Some(bounds.join),
            clock,
        )
        .unwrap();
        let groups = level.build.artifacts.sizes.len();
        let t = Instant::now();
        let (proof, points, streamed) = if split {
            let (coordinator, mut worker) = PairExchange::pair(groups, &worker);
            let (go, wait) = mpsc::channel::<()>();
            let mut coordinator = OneCard {
                end: coordinator,
                go: Some(go),
                held: None,
            };
            let arenas = join_arenas(&children, &proofs, clock).unwrap();
            std::thread::scope(|scope| {
                let share = scope.spawn(|| {
                    let wait = wait;
                    let t = Instant::now();
                    let filled = super::super::wlfm::execute_and_fill(
                        &level.program,
                        &arenas,
                        level.build.artifacts.hasher,
                    )?;
                    let fill = t.elapsed().as_secs_f64();
                    let _ = wait.recv();
                    prove_join_share(&level, filled, Clock::default(), &mut worker)?;
                    eprintln!(
                        "JS WORKER fill={fill:.3} share={:.3}",
                        t.elapsed().as_secs_f64()
                    );
                    Ok::<_, String>(())
                });
                let proved = prove_built_join_split(
                    &level,
                    &children,
                    proofs.clone(),
                    clock,
                    format_j,
                    Some(&mut coordinator),
                );
                share.join().unwrap().unwrap();
                proved.unwrap()
            })
        } else {
            prove_built_join(&level, &children, proofs.clone(), clock, format_j).unwrap()
        };
        eprintln!(
            "JS JOIN PROVE mode={tag} secs={:.3} groups={groups} sizes={:?} worker={worker:?}",
            t.elapsed().as_secs_f64(),
            level.build.artifacts.sizes
        );
        let proof_bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&proof).unwrap();
        let proof_digest = hex(&sha2::Sha256::digest(&proof_bytes));
        eprintln!(
            "JS JOIN PROOF mode={tag} archived_bytes={} sha256={proof_digest}",
            proof_bytes.len()
        );
        let t = Instant::now();
        verify_wlfm(&level.build.artifacts, &proof, &proof.public_words).unwrap();
        eprintln!(
            "JS JOIN VERIFY mode={tag} secs={:.6}",
            t.elapsed().as_secs_f64()
        );
        let mut retained = None;
        finish_join_level(level, clock, &mut retained, streamed);
        let shipment = compressed_join_shipment(
            program,
            statement.to_owned(),
            &plan,
            map.clone(),
            compression,
            proof,
            JoinPoints::ready(points),
            retained,
            clock,
            cycles,
        )
        .unwrap();
        let checked = check_shipment(shipment).unwrap();
        let digest = hex(&sha2::Sha256::digest(&checked.file));
        std::fs::create_dir_all(&out).unwrap();
        std::fs::write(out.join(format!("join-c1-{tag}.file")), &checked.file).unwrap();
        eprintln!(
            "JS FILE mode={tag} bytes={} sha256={digest}",
            checked.file.len()
        );
        digests.push((proof_digest, digest));
    }
    let [full, split] = digests.as_slice() else {
        unreachable!()
    };
    eprintln!(
        "JS SPLIT IDENTITY proof_equal={} file_equal={}",
        full.0 == split.0,
        full.1 == split.1
    );
    assert_eq!(full, split, "the split join's proof or file differs");
}
