//! Route 2's pair, stage 2 (design D-ROUTE2-PAIR piece 9): the fixed chain's
//! level 1 proved on both hosts. The worker fills the whole level 1 from the
//! same arena the coordinator lands (its own base groups' words, the
//! coordinator's through [`Kind::L1Piece`], the front from Bind), commits and
//! opens its level-1 groups ([`crate::lfm::wlfm::split_worker_groups`], derived
//! on both sides from the level they both built, never sent), and sends them;
//! the coordinator assembles, opens the closing stack and checks the whole
//! proof ([`crate::lfm::wlfm::prove_wlfm_traces_split`]).
//!
//! Wire: [`Kind::L1Receipts`] both ways once each side has committed its
//! groups, then [`Kind::L1Parts`] (the worker's opened groups and their
//! claims) under the front's seal. Each message names the fixed level-1
//! plan. A worker that cannot prove its share sends what the coordinator
//! waits for next, empty, and the coordinator proves the worker's groups
//! itself; so does a coordinator whose wait ends or whose peer finished.

use super::wire::{self, Attempt, Connection, Kind};
/// A plan's digest at the suite's node width (Bind's seal digest, the fixed level-1 plan's id).
type Digest32 = multilinear::whir_commit::Commitment;
use crate::lfm::LfmWord;
use crate::lfm::wlfm::{ColumnClaims, Committed, GroupExchange, GroupParts, OpenedGroups};
use crate::tables::types::{GoldilocksExtension as E, GoldilocksField as F};
use math::field::element::FieldElement;
use multilinear::whir_commit::Commitment;
use std::io;
use std::time::{Duration, Instant};

/// How long either side waits for the other's level-1 receipts or parts
/// before the coordinator proves the worker's groups itself.
pub(super) const L1_PEER_WAIT: Duration = Duration::from_secs(10);

/// A piece of the coordinator's level-1 arena: its index (the front 0, base
/// group `g` at `g + 1`) and its words, each lane canonical.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub(super) struct L1PieceMsg {
    pub plan: Digest32,
    pub index: u32,
    pub words: Vec<[u64; 4]>,
}

impl L1PieceMsg {
    pub(super) fn new(plan: Digest32, index: usize, words: &[LfmWord]) -> Self {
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
    pub(super) fn words(&self) -> io::Result<Vec<LfmWord>> {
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
                    Err(wire::invalid("a level-1 piece word is not canonical"))
                }
            })
            .collect()
    }
}

/// One side's level-1 receipts, by canonical group. A worker that cannot
/// prove its share sends none.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub(super) struct L1ReceiptsMsg {
    pub plan: Digest32,
    pub receipts: Vec<(u32, Committed<E>)>,
}

/// One opened level-1 group on the wire: its parts and its per-column
/// claims (points, values).
type WireGroup = (
    u32,
    GroupParts<F, E>,
    Vec<Vec<FieldElement<E>>>,
    Vec<FieldElement<E>>,
);

/// The worker's opened level-1 groups under the front's seal. A worker that
/// cannot open its share sends none.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub(super) struct L1PartsMsg {
    pub plan: Digest32,
    pub seal: Commitment,
    pub parts: Vec<WireGroup>,
}

/// The worker's level-1 claims, sent as its last group is argued, under the
/// front's seal: by canonical group, each group's points and values.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub(super) struct L1ClaimsMsg {
    pub plan: Digest32,
    pub seal: Commitment,
    pub claims: Vec<(u32, Vec<Vec<FieldElement<E>>>, Vec<FieldElement<E>>)>,
}

/// The worker's readiness ([`Kind::L1Ready`]) and the coordinator's decision
/// ([`Kind::L1Go`]), each sent once an attempt.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub(super) struct L1FlagMsg {
    pub plan: Digest32,
    pub yes: bool,
}

/// How long the coordinator waits for the worker's readiness at its level-1
/// prove before it commits its own groups: a worker not ready by then is
/// awaited again after that commit, for a wait scaled by it
/// ([`L1_WAIT_SCALE`]), before the coordinator proves the level alone.
pub(super) const L1_READY_POLL: Duration = Duration::from_millis(100);

fn receipts_msg(plan: Digest32, own: &[(usize, Committed<E>)]) -> L1ReceiptsMsg {
    L1ReceiptsMsg {
        plan,
        receipts: own.iter().map(|(g, r)| (*g as u32, r.clone())).collect(),
    }
}

/// The receipts of `msg` for exactly the groups `want`, else an error (the
/// coordinator then proves those groups itself).
fn receipts_for(
    plan: Digest32,
    msg: L1ReceiptsMsg,
    want: &[usize],
    whose: &str,
) -> Result<Vec<(usize, Committed<E>)>, String> {
    if msg.plan != plan {
        return Err(format!(
            "the {whose}'s level-1 receipts are for another plan"
        ));
    }
    let receipts: Vec<(usize, Committed<E>)> = msg
        .receipts
        .into_iter()
        .map(|(g, r)| (g as usize, r))
        .collect();
    let groups: Vec<usize> = receipts.iter().map(|(g, _)| *g).collect();
    if groups != want {
        return Err(format!(
            "the {whose}'s level-1 receipts are for groups {groups:?}, not {want:?}"
        ));
    }
    Ok(receipts)
}

/// The coordinator's end: it reads the worker's frames itself.
pub(super) struct CoordinatorL1Split<'a> {
    pub peer: &'a Connection,
    pub attempt: Attempt,
    /// The Bind digest the pair's level-1 messages name, set once Bind is
    /// out (the exchange is made before it).
    pub plan: &'a std::sync::OnceLock<Digest32>,
    /// The worker's groups ([`crate::lfm::wlfm::split_worker_groups`]).
    pub worker: Vec<usize>,
    pub wait: Duration,
    /// The worker's parts, when they came where its early claims were
    /// awaited.
    pub stash: Option<rkyv::util::AlignedVec>,
    /// How long the coordinator waits for the worker's receipts once its own
    /// are sent: a later worker (its level 1 not ready in time) is not waited
    /// for, the coordinator proves its groups itself ([`L1_LATE`]).
    pub late: Duration,
    /// The coordinator stopped waiting for a worker that may still send its
    /// level-1 frames: [`Self::drain`] reads them before the worker's Finish.
    pub gave_up: bool,
    /// The worker's readiness was not read at the decision: [`Self::drain`]
    /// reads it (the worker sends it once an attempt).
    pub ready_pending: bool,
    /// When [`GroupExchange::go`] returned: the time to [`GroupExchange::receipts`]
    /// is this coordinator's own group commit, which scales the waits below.
    pub go_at: Option<Instant>,
    /// The worker was not ready at the go: the decision waits past this
    /// coordinator's own commit ([`GroupExchange::receipts`]), no L1Go sent yet.
    pub deferred: bool,
}

/// How long the coordinator waits for a worker's level-1 receipts once its
/// own are sent. On time, the two commits end together (both fill the same
/// level from the same pieces); a worker whose level 1 was not ready costs
/// the coordinator no more than this before it proves the level alone.
pub(super) const L1_LATE: Duration = Duration::from_millis(250);

/// The worker's lag is its own commits, which scale with the level as the
/// coordinator's own do (at the 160-bit posture the worker's group commit ran
/// 1.2-2x the coordinator's, its level commit 0.4-0.46 s): each wait past the
/// coordinator's own commit is this many times that commit, at least the
/// fixed floor, at most [`L1_WAIT_CAP`].
const L1_WAIT_SCALE: u32 = 3;

/// The longest the coordinator waits for the worker at either point.
const L1_WAIT_CAP: Duration = Duration::from_secs(2);

/// `floor`, or [`L1_WAIT_SCALE`] times the coordinator's own commit (`own`)
/// when longer, capped.
fn scaled_wait(floor: Duration, own: Option<Duration>) -> Duration {
    own.map_or(floor, |own| {
        (own * L1_WAIT_SCALE).clamp(floor, L1_WAIT_CAP.max(floor))
    })
}

impl<'a> CoordinatorL1Split<'a> {
    pub(super) fn new(
        peer: &'a Connection,
        attempt: Attempt,
        plan: &'a std::sync::OnceLock<Digest32>,
        worker: Vec<usize>,
        wait: Duration,
    ) -> Self {
        Self {
            peer,
            attempt,
            plan,
            worker,
            wait,
            stash: None,
            late: L1_LATE,
            gave_up: false,
            ready_pending: false,
            go_at: None,
            deferred: false,
        }
    }

    /// After a coordinator that stopped waiting ([`Self::gave_up`]): the
    /// worker's level-1 frames read and dropped (its receipts, claims and
    /// parts, or a Finish), so that the session's stream is in step for the
    /// Finish exchange. Bounded by the exchange's wait.
    pub(super) fn drain(&mut self) {
        // A decision the go deferred and no receipts call made (the prove
        // failed first): the worker told no, its readiness read below.
        if std::mem::take(&mut self.deferred) {
            if let Ok(plan) = self.plan() {
                let _ = self.peer.send(
                    Instant::now() + self.wait,
                    self.attempt,
                    Kind::L1Go,
                    &L1FlagMsg { plan, yes: false },
                );
            }
            self.ready_pending = true;
        }
        if self.ready_pending {
            self.ready_pending = false;
            let t = Instant::now();
            let read = self.read(&[Kind::L1Ready]);
            eprintln!(
                "L1 SPLIT: the worker's readiness drained in {:.3} s ({})",
                t.elapsed().as_secs_f64(),
                if read.is_ok() { "read" } else { "not read" }
            );
        }
        if !self.gave_up {
            return;
        }
        let deadline = Instant::now() + self.wait;
        let t = Instant::now();
        let mut frames = 0usize;
        loop {
            match self.peer.reader().receive(
                deadline,
                Some(self.attempt),
                &[Kind::L1Receipts, Kind::L1Claims, Kind::L1Parts],
            ) {
                Ok((_, Kind::L1Parts, _)) => {
                    frames += 1;
                    break;
                }
                Ok((_, Kind::L1Receipts, bytes)) => {
                    frames += 1;
                    // An abstaining worker's empty receipts: nothing follows them.
                    let empty = wire::decode::<L1ReceiptsMsg>(&bytes)
                        .map(|msg| msg.receipts.is_empty())
                        .unwrap_or(true);
                    if empty {
                        break;
                    }
                }
                Ok(_) => frames += 1,
                Err(error) => {
                    eprintln!("L1 SPLIT: the late worker's frames were not drained: {error}");
                    break;
                }
            }
        }
        self.gave_up = false;
        eprintln!(
            "L1 SPLIT: a late worker's {frames} level-1 frames drained in {:.3} s",
            t.elapsed().as_secs_f64()
        );
    }

    fn plan(&self) -> Result<Digest32, String> {
        self.plan
            .get()
            .copied()
            .ok_or_else(|| "the level-1 split before Bind".to_string())
    }

    fn read(&self, kinds: &[Kind]) -> Result<(Kind, rkyv::util::AlignedVec), String> {
        self.read_within(kinds, self.wait)
    }

    fn read_within(
        &self,
        kinds: &[Kind],
        wait: Duration,
    ) -> Result<(Kind, rkyv::util::AlignedVec), String> {
        let deadline = Instant::now() + wait;
        let mut expected = kinds.to_vec();
        expected.push(Kind::Finish);
        // A worker that does not share level 1 sends its Finish instead: read
        // whole, so the session's stream stays in step.
        let (_, got, bytes) = self
            .peer
            .reader()
            .receive(deadline, Some(self.attempt), &expected)
            .map_err(|e| e.to_string())?;
        if got == Kind::Finish {
            return Err(format!("the worker finished without its level-1 {kinds:?}"));
        }
        Ok((got, bytes))
    }
}

impl GroupExchange for CoordinatorL1Split<'_> {
    fn own(&self, groups: usize) -> Vec<usize> {
        (0..groups).filter(|g| !self.worker.contains(g)).collect()
    }

    fn assign(&mut self, worker: &[usize]) {
        self.worker = worker.to_vec();
    }

    fn go(&mut self, worker: &[usize]) -> bool {
        let Ok(plan) = self.plan() else {
            return false;
        };
        // The worker's readiness, if in: its level 1 filled and its build committed.
        let t = Instant::now();
        let answer = match self.read_within(&[Kind::L1Ready], L1_READY_POLL) {
            Ok((_, bytes)) => Some(
                wire::decode::<L1FlagMsg>(&bytes)
                    .map(|msg| msg.plan == plan && msg.yes)
                    .unwrap_or(false),
            ),
            Err(error) => {
                if error.contains("finished without") {
                    // A worker that finished shares nothing more this attempt.
                    Some(false)
                } else {
                    None
                }
            }
        };
        // Not answered yet, with groups to share: the decision waits past this
        // coordinator's own commit (which it makes either way), so the
        // worker's lag overlaps it ([`GroupExchange::receipts`]).
        if answer.is_none() && !worker.is_empty() {
            self.deferred = true;
            self.go_at = Some(Instant::now());
            eprintln!(
                "L1 SPLIT: worker ready not yet (looked {:.3} s), worker groups {worker:?}: \
                 decided after the own commit",
                t.elapsed().as_secs_f64()
            );
            return true;
        }
        let ready = answer == Some(true);
        if answer.is_none() {
            self.ready_pending = true;
        }
        let go = ready && !worker.is_empty();
        let sent = self.peer.send(
            Instant::now() + self.wait,
            self.attempt,
            Kind::L1Go,
            &L1FlagMsg { plan, yes: go },
        );
        eprintln!(
            "L1 SPLIT: worker ready {ready} (looked {:.3} s), worker groups {worker:?}: {}",
            t.elapsed().as_secs_f64(),
            if go { "split" } else { "proved here alone" }
        );
        self.go_at = Some(Instant::now());
        go && sent.is_ok()
    }

    fn assembles(&self) -> bool {
        true
    }

    fn receipts(
        &mut self,
        own: &[(usize, Committed<E>)],
    ) -> Result<Vec<(usize, Committed<E>)>, String> {
        let own_commit = self.go_at.map(|at| at.elapsed());
        if std::mem::take(&mut self.deferred) {
            // The decision the go deferred: the worker's readiness within a
            // wait scaled by this coordinator's own commit, then the go.
            let plan = self.plan()?;
            let wait = scaled_wait(L1_LATE, own_commit);
            let t = Instant::now();
            let ready = match self.read_within(&[Kind::L1Ready], wait) {
                Ok((_, bytes)) => wire::decode::<L1FlagMsg>(&bytes)
                    .map(|msg| msg.plan == plan && msg.yes)
                    .unwrap_or(false),
                Err(error) => {
                    // Not in: read before its Finish ([`Self::drain`]).
                    self.ready_pending = !error.contains("finished without");
                    false
                }
            };
            let sent = self.peer.send(
                Instant::now() + self.wait,
                self.attempt,
                Kind::L1Go,
                &L1FlagMsg { plan, yes: ready },
            );
            eprintln!(
                "L1 SPLIT: worker ready {ready} after the own commit ({:.3} s) and {:.3} s more \
                 (waited up to {:.3} s): {}",
                own_commit.unwrap_or_default().as_secs_f64(),
                t.elapsed().as_secs_f64(),
                wait.as_secs_f64(),
                if ready { "split" } else { "proved here alone" }
            );
            if !ready {
                return Err("the worker's level 1 was not ready after the own commit".into());
            }
            sent.map_err(|e| e.to_string())?;
        }
        self.late = scaled_wait(L1_LATE, own_commit);
        self.peer
            .send(
                Instant::now() + self.wait,
                self.attempt,
                Kind::L1Receipts,
                &receipts_msg(self.plan()?, own),
            )
            .map_err(|e| e.to_string())?;
        let (_, bytes) = match self.read_within(&[Kind::L1Receipts], self.late) {
            Ok(read) => read,
            Err(error) => {
                // Late: the worker's frames may still come; drained before its Finish.
                self.gave_up = !error.contains("finished without");
                return Err(format!(
                    "the worker's level-1 receipts are late ({:.3} s): {error}",
                    self.late.as_secs_f64()
                ));
            }
        };
        let msg: L1ReceiptsMsg = wire::decode(&bytes).map_err(|e| e.to_string())?;
        receipts_for(self.plan()?, msg, &self.worker, "worker")
    }

    fn send_parts(&mut self, _seal: &Commitment, _own: OpenedGroups) -> Result<(), String> {
        Err("the coordinator sends no parts".into())
    }

    fn peer_parts(&mut self, seal: &Commitment) -> Result<OpenedGroups, String> {
        let bytes = match self.stash.take() {
            Some(bytes) => bytes,
            None => self.read(&[Kind::L1Parts])?.1,
        };
        eprintln!("L1 SPLIT: the worker's parts, {} bytes", bytes.len());
        let msg: L1PartsMsg = wire::decode(&bytes).map_err(|e| e.to_string())?;
        if msg.plan != self.plan()? || msg.seal != *seal {
            return Err("the worker's level-1 parts are under another plan or front".into());
        }
        Ok(msg
            .parts
            .into_iter()
            .map(|(g, parts, points, values)| (g as usize, parts, (points, values)))
            .collect())
    }

    fn peer_claims(&mut self, seal: &Commitment) -> Result<Vec<(usize, ColumnClaims)>, String> {
        let (kind, bytes) = self.read(&[Kind::L1Claims, Kind::L1Parts])?;
        if kind == Kind::L1Parts {
            self.stash = Some(bytes);
            return Err("the worker's parts came before its claims".into());
        }
        let msg: L1ClaimsMsg = wire::decode(&bytes).map_err(|e| e.to_string())?;
        if msg.plan != self.plan()? || msg.seal != *seal {
            return Err("the worker's level-1 claims are under another plan or front".into());
        }
        Ok(msg
            .claims
            .into_iter()
            .map(|(g, points, values)| (g as usize, (points, values)))
            .collect())
    }
}

/// The worker's end: it reads the coordinator's receipts itself.
pub(super) struct WorkerL1Split<'a> {
    pub socket: &'a Connection,
    pub attempt: Attempt,
    pub plan: Digest32,
    /// This worker's groups ([`crate::lfm::wlfm::split_worker_groups`]).
    pub worker: Vec<usize>,
    pub wait: Duration,
    pub receipts_sent: bool,
    pub parts_sent: bool,
    /// The coordinator's receipts as the attempt's reader hands them over;
    /// `None`: read from the socket here.
    pub inbox: Option<&'a std::sync::Mutex<std::sync::mpsc::Receiver<rkyv::util::AlignedVec>>>,
    /// The coordinator's go ([`Kind::L1Go`]) as the attempt's reader hands it over, awaited
    /// before this worker's receipts leave: its groups are committed ahead of the go, after its
    /// readiness went out. `None`: the caller awaited the go before the prove.
    pub go: Option<&'a std::sync::Mutex<std::sync::mpsc::Receiver<rkyv::util::AlignedVec>>>,
    /// The coordinator said no (or no go came): nothing more is sent.
    pub told_no: bool,
    /// When the go (or the no) was read.
    pub go_at: Option<Instant>,
}

impl WorkerL1Split<'_> {
    /// A share that failed sends what the coordinator waits for next, empty:
    /// the coordinator then proves the worker's groups at once. Nothing after
    /// a no: the coordinator waits for none of this worker's frames.
    pub(super) fn abstain(&mut self) {
        // A share that failed before its receipts: the go first, as they would have waited for
        // it (after a no, the coordinator reads none of this worker's level-1 frames).
        if let Some(go) = self.go.take() {
            let yes = go
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .recv_timeout(self.wait)
                .ok()
                .and_then(|bytes| wire::decode::<L1FlagMsg>(&bytes).ok())
                .is_some_and(|msg| msg.plan == self.plan && msg.yes);
            self.go_at = Some(Instant::now());
            self.told_no = !yes;
        }
        if self.told_no {
            return;
        }
        let deadline = Instant::now() + self.wait;
        let sent = if !self.receipts_sent {
            self.receipts_sent = true;
            self.socket.send(
                deadline,
                self.attempt,
                Kind::L1Receipts,
                &receipts_msg(self.plan, &[]),
            )
        } else if !self.parts_sent {
            self.parts_sent = true;
            self.socket.send(
                deadline,
                self.attempt,
                Kind::L1Parts,
                &L1PartsMsg {
                    plan: self.plan,
                    seal: [0; multilinear::whir_hash::WHIR_DIGEST_BYTES],
                    parts: Vec::new(),
                },
            )
        } else {
            return;
        };
        if let Err(error) = sent {
            eprintln!("L1 SPLIT: the worker's abstention was not sent: {error}");
        }
    }
}

impl GroupExchange for WorkerL1Split<'_> {
    fn own(&self, _groups: usize) -> Vec<usize> {
        self.worker.clone()
    }

    fn assign(&mut self, worker: &[usize]) {
        self.worker = worker.to_vec();
    }

    fn assembles(&self) -> bool {
        false
    }

    fn receipts(
        &mut self,
        own: &[(usize, Committed<E>)],
    ) -> Result<Vec<(usize, Committed<E>)>, String> {
        if let Some(go) = self.go.take() {
            let yes = go
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .recv_timeout(self.wait)
                .ok()
                .and_then(|bytes| wire::decode::<L1FlagMsg>(&bytes).ok())
                .is_some_and(|msg| msg.plan == self.plan && msg.yes);
            self.go_at = Some(Instant::now());
            if !yes {
                self.told_no = true;
                return Err("the coordinator proves level 1 alone".into());
            }
        }
        self.socket
            .send(
                Instant::now() + self.wait,
                self.attempt,
                Kind::L1Receipts,
                &receipts_msg(self.plan, own),
            )
            .map_err(|e| e.to_string())?;
        self.receipts_sent = true;
        let bytes = match self.inbox {
            Some(inbox) => inbox
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .recv_timeout(self.wait)
                .map_err(|_| "no level-1 receipts from the coordinator")?,
            None => {
                self.socket
                    .reader()
                    .receive(
                        Instant::now() + self.wait,
                        Some(self.attempt),
                        &[Kind::L1Receipts],
                    )
                    .map_err(|e| e.to_string())?
                    .2
            }
        };
        let msg: L1ReceiptsMsg = wire::decode(&bytes).map_err(|e| e.to_string())?;
        let mut theirs: Vec<usize> = msg.receipts.iter().map(|(g, _)| *g as usize).collect();
        theirs.sort_unstable();
        receipts_for(self.plan, msg, &theirs, "coordinator")
    }

    fn send_parts(&mut self, seal: &Commitment, own: OpenedGroups) -> Result<(), String> {
        let msg = L1PartsMsg {
            plan: self.plan,
            seal: *seal,
            parts: own
                .into_iter()
                .map(|(g, parts, (points, values))| (g as u32, parts, points, values))
                .collect(),
        };
        let bytes = self
            .socket
            .send_sized(
                Instant::now() + self.wait,
                self.attempt,
                Kind::L1Parts,
                &msg,
            )
            .map_err(|e| e.to_string())?;
        self.parts_sent = true;
        eprintln!("L1 SPLIT: the worker's parts sent, {bytes} bytes");
        Ok(())
    }

    fn peer_parts(&mut self, _seal: &Commitment) -> Result<OpenedGroups, String> {
        Err("the worker assembles nothing".into())
    }

    fn send_claims(
        &mut self,
        seal: &Commitment,
        claims: Vec<(usize, ColumnClaims)>,
    ) -> Result<(), String> {
        let msg = L1ClaimsMsg {
            plan: self.plan,
            seal: *seal,
            claims: claims
                .into_iter()
                .map(|(g, (points, values))| (g as u32, points, values))
                .collect(),
        };
        self.socket
            .send(
                Instant::now() + self.wait,
                self.attempt,
                Kind::L1Claims,
                &msg,
            )
            .map_err(|e| e.to_string())
    }
}

#[cfg(all(test, feature = "parallel"))]
mod tests {
    use super::*;
    use crate::lfm::level_split_tests::{HASHER, closing_fixture, settings};
    use crate::lfm::wlfm::{
        WlfmProof, WlfmProving, execute_and_fill, prove_wlfm_traces_observed,
        prove_wlfm_traces_split, split_worker_groups,
    };

    fn bytes(proof: &WlfmProof) -> Vec<u8> {
        rkyv::to_bytes::<rkyv::rancor::Error>(proof)
            .unwrap()
            .to_vec()
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Worker {
        Honest,
        /// Commits, then abstains before its parts (as a failed opening does).
        FailsAfterReceipts,
        /// Abstains at once (as a failed fill does).
        FailsAtOnce,
        /// Sends its Finish instead of any level-1 frame.
        Finishes,
        /// Honest but late (its level 1 not ready): the coordinator proves
        /// alone, then drains the worker's frames.
        Late,
    }

    /// The lean fixture's closing level proved whole, then split over an
    /// authenticated loopback connection pair under each worker case: the
    /// same bytes every time.
    #[test]
    fn a_closing_level_split_over_tcp_is_the_whole_level_byte_for_byte() {
        let _settings = settings();
        let (program, build) = closing_fixture();
        let groups = build.artifacts.sizes.len();
        let worker = split_worker_groups(&build.artifacts);
        assert!(
            !worker.is_empty() && worker.len() < groups,
            "the fixture splits: {worker:?} of {groups}"
        );
        let fill = || execute_and_fill(&program, &[], HASHER).expect("executes");
        let whole =
            prove_wlfm_traces_observed(&build, fill(), true, WlfmProving::Streamed, &|_| {})
                .expect("the whole level proves");
        let plan = [7u8; multilinear::whir_hash::WHIR_DIGEST_BYTES];
        let named = std::sync::OnceLock::new();
        named.set(plan).unwrap();
        let attempt = [9u8; 16];
        for case in [
            Worker::Honest,
            Worker::FailsAfterReceipts,
            Worker::FailsAtOnce,
            Worker::Finishes,
            Worker::Late,
        ] {
            let (c_conn, w_conn) = wire::tests::authenticated_pair();
            let split = std::thread::scope(|scope| {
                let share = scope.spawn(|| {
                    let _settings = settings();
                    let mut end = WorkerL1Split {
                        socket: &w_conn,
                        attempt,
                        plan,
                        worker: worker.clone(),
                        wait: Duration::from_secs(5),
                        receipts_sent: false,
                        parts_sent: false,
                        inbox: None,
                        go: None,
                        told_no: false,
                        go_at: None,
                    };
                    match case {
                        Worker::Honest => {
                            prove_wlfm_traces_split(&build, fill(), &mut end, &|_| {}).map(|_| ())
                        }
                        Worker::Late => {
                            std::thread::sleep(Duration::from_millis(1000));
                            prove_wlfm_traces_split(&build, fill(), &mut end, &|_| {}).map(|_| ())
                        }
                        Worker::FailsAfterReceipts => {
                            // Its receipts go; its opening "fails".
                            struct Failing<'e, 'a>(&'e mut WorkerL1Split<'a>);
                            impl GroupExchange for Failing<'_, '_> {
                                fn own(&self, groups: usize) -> Vec<usize> {
                                    self.0.own(groups)
                                }
                                fn assembles(&self) -> bool {
                                    false
                                }
                                fn receipts(
                                    &mut self,
                                    own: &[(usize, Committed<E>)],
                                ) -> Result<Vec<(usize, Committed<E>)>, String>
                                {
                                    self.0.receipts(own)
                                }
                                fn send_parts(
                                    &mut self,
                                    _seal: &Commitment,
                                    _own: OpenedGroups,
                                ) -> Result<(), String> {
                                    Err("the worker's opening failed".into())
                                }
                                fn peer_parts(
                                    &mut self,
                                    seal: &Commitment,
                                ) -> Result<OpenedGroups, String> {
                                    self.0.peer_parts(seal)
                                }
                            }
                            let r = prove_wlfm_traces_split(
                                &build,
                                fill(),
                                &mut Failing(&mut end),
                                &|_| {},
                            );
                            assert!(r.is_err(), "the failing share returned Ok");
                            end.abstain();
                            Ok(())
                        }
                        Worker::FailsAtOnce => {
                            end.abstain();
                            Ok(())
                        }
                        Worker::Finishes => w_conn
                            .write_frame(Instant::now() + L1_PEER_WAIT, Kind::Finish, attempt, &[])
                            .map_err(|e| e.to_string()),
                    }
                });
                let mut end = CoordinatorL1Split::new(
                    &c_conn,
                    attempt,
                    &named,
                    worker.clone(),
                    Duration::from_secs(5),
                );
                let proof = prove_wlfm_traces_split(&build, fill(), &mut end, &|_| {});
                assert_eq!(end.gave_up, case == Worker::Late, "{case:?}: gave up");
                end.drain();
                share.join().unwrap().unwrap();
                let proved = proof
                    .unwrap_or_else(|e| panic!("{case:?}: {e}"))
                    .expect("the coordinator assembles");
                assert!(
                    !proved.restream,
                    "{case:?}: no wrong part reached the observer"
                );
                proved.proof
            });
            assert!(
                bytes(&whole) == bytes(&split),
                "{case:?}: the split level's proof differs from the whole level's"
            );
            println!("L1 SPLIT TCP TEST: {case:?} identical");
        }
    }

    /// The coordinator's go as the levels driver makes it, with the worker's
    /// readiness at three times: before the go (a split at once), after the
    /// go's poll but within the wait past the coordinator's own commit (a
    /// split, decided late), and after that wait (proved alone, the worker
    /// told no). The worker either awaits the go before its prove, or (`ahead`)
    /// commits its groups at once and holds its receipts for the go, as the
    /// pair's worker does, its frames routed by a reader of its own. The same
    /// bytes every time; no frame is left in the stream.
    #[test]
    fn a_worker_ready_after_the_go_poll_still_splits() {
        let _settings = settings();
        let (program, build) = closing_fixture();
        let worker = split_worker_groups(&build.artifacts);
        assert!(!worker.is_empty(), "the fixture splits");
        let fill = || execute_and_fill(&program, &[], HASHER).expect("executes");
        let whole =
            prove_wlfm_traces_observed(&build, fill(), true, WlfmProving::Streamed, &|_| {})
                .expect("the whole level proves");
        let plan = [7u8; multilinear::whir_hash::WHIR_DIGEST_BYTES];
        let named = std::sync::OnceLock::new();
        named.set(plan).unwrap();
        let attempt = [9u8; 16];
        // (the worker's delay before its readiness, whether the level splits)
        let cases = [(0u64, true), (200, true), (3000, false)];
        for (ahead, (delay, splits)) in [false, true]
            .into_iter()
            .flat_map(|ahead| cases.map(|case| (ahead, case)))
        {
            let (c_conn, w_conn) = wire::tests::authenticated_pair();
            let (split, told) = std::thread::scope(|scope| {
                let share = scope.spawn(|| {
                    let _settings = settings();
                    std::thread::sleep(Duration::from_millis(delay));
                    w_conn
                        .send(
                            Instant::now() + L1_PEER_WAIT,
                            attempt,
                            Kind::L1Ready,
                            &L1FlagMsg { plan, yes: true },
                        )
                        .map_err(|e| e.to_string())?;
                    if ahead {
                        // The go and the coordinator's receipts, routed as the worker's reader does.
                        let (gtx, grx) = std::sync::mpsc::channel();
                        let (rtx, rrx) = std::sync::mpsc::channel();
                        let (grx, rrx) = (std::sync::Mutex::new(grx), std::sync::Mutex::new(rrx));
                        let told = std::thread::scope(|inner| {
                            inner.spawn(|| {
                                while let Ok((_, kind, bytes)) = w_conn.reader().receive(
                                    Instant::now() + L1_PEER_WAIT,
                                    Some(attempt),
                                    &[Kind::L1Go, Kind::L1Receipts],
                                ) {
                                    if kind == Kind::L1Go {
                                        let yes = wire::decode::<L1FlagMsg>(&bytes)
                                            .is_ok_and(|msg| msg.yes);
                                        let _ = gtx.send(bytes);
                                        if !yes {
                                            break;
                                        }
                                    } else {
                                        let _ = rtx.send(bytes);
                                        break;
                                    }
                                }
                            });
                            let mut end = WorkerL1Split {
                                socket: &w_conn,
                                attempt,
                                plan,
                                worker: worker.clone(),
                                wait: Duration::from_secs(5),
                                receipts_sent: false,
                                parts_sent: false,
                                inbox: Some(&rrx),
                                go: Some(&grx),
                                told_no: false,
                                go_at: None,
                            };
                            let proved = prove_wlfm_traces_split(&build, fill(), &mut end, &|_| {});
                            assert!(end.go_at.is_some(), "the go was read");
                            if end.told_no {
                                assert!(!end.receipts_sent, "no receipts after a no");
                                return Ok(false);
                            }
                            proved.map(|_| true)
                        });
                        return told;
                    }
                    let (_, _, bytes) = w_conn
                        .reader()
                        .receive(Instant::now() + L1_PEER_WAIT, Some(attempt), &[Kind::L1Go])
                        .map_err(|e| e.to_string())?;
                    let go = wire::decode::<L1FlagMsg>(&bytes)
                        .map(|msg| msg.plan == plan && msg.yes)
                        .unwrap_or(false);
                    if go {
                        let mut end = WorkerL1Split {
                            socket: &w_conn,
                            attempt,
                            plan,
                            worker: worker.clone(),
                            wait: Duration::from_secs(5),
                            receipts_sent: false,
                            parts_sent: false,
                            inbox: None,
                            go: None,
                            told_no: false,
                            go_at: None,
                        };
                        prove_wlfm_traces_split(&build, fill(), &mut end, &|_| {})?;
                    }
                    Ok::<bool, String>(go)
                });
                let mut end = CoordinatorL1Split::new(
                    &c_conn,
                    attempt,
                    &named,
                    worker.clone(),
                    Duration::from_secs(5),
                );
                assert!(end.go(&worker), "{delay} ms: the go splits or defers");
                end.assign(&worker);
                let proof = prove_wlfm_traces_split(&build, fill(), &mut end, &|_| {});
                assert!(!end.gave_up, "{delay} ms: no receipts were given up on");
                end.drain();
                let told = share.join().unwrap().unwrap();
                let proved = proof
                    .unwrap_or_else(|e| panic!("{delay} ms: {e}"))
                    .expect("the coordinator assembles");
                assert!(
                    !proved.restream,
                    "{delay} ms: no wrong part reached the observer"
                );
                (proved.proof, told)
            });
            assert_eq!(told, splits, "{delay} ms (ahead {ahead}): the worker's go");
            assert!(
                bytes(&whole) == bytes(&split),
                "{delay} ms (ahead {ahead}): the level's proof differs from the whole level's"
            );
            println!(
                "L1 SPLIT GO TEST: ready after {delay} ms, ahead {ahead}, split {told}, identical"
            );
        }
    }
}
