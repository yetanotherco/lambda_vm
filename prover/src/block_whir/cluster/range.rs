//! Cycle-range ownership for the block's phase A.

use super::stages::Clock;
use super::*;
use stark::multilinear_block::Narrowing;
use std::collections::{BTreeMap, VecDeque};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

pub(in crate::block_whir) struct Job<'a> {
    pub id: usize,
    pub first: usize,
    pub end: usize,
    pub worker: Option<&'a tcp::Worker<'a>>,
    pub clock: Clock,
    coordinator_failure: Option<&'a std::sync::OnceLock<Error>>,
    /// The coordinator commits its own streamed groups.
    coordinator_commits: bool,
    /// Labels by owner ([`Self::with_owner_labels`]), or `None`: a streamed
    /// group's label is its place in the block, the relayed base plus its
    /// index.
    owner_labels: Option<OwnerLabels>,
    start_cycle: AtomicUsize,
    end_cycle: AtomicUsize,
    output: Mutex<Vec<u8>>,
    /// The cut when the count pass places it ([`super::cut`]): known late,
    /// while the range already runs. The first range's end, or the last
    /// range's start.
    late: Option<(super::cut::LateSide, LateCut)>,
    /// A worker's counts sent at its finish ([`EarlyCounts`]), or `None`.
    counts_at_finish: Option<EarlyCounts>,
    /// Route 2 on the two-machine pair (`prove --fixed` with a topology): the range packs its
    /// tables by slot class and labels its groups by class, owner and rank
    /// ([`crate::block_whir::slot_plan::OwnedLabeler`]); owner 0 the prefix range, 1 the terminal.
    route2_pair: bool,
}

/// A cut the count pass sets while the range runs. Every cut is at least
/// `lower` windows in, so a window below it is on the same side whatever the
/// cut; at or past it the range waits for the cut.
pub(in crate::block_whir) struct LateCut {
    state: Mutex<(usize, Option<Result<usize, String>>)>,
    /// Every cut the pass placed, one a worker, set before the cut itself
    /// ([`Self::set_placed`]): the last range's owner labels count the earlier
    /// ranges that own a window from it ([`Job::owner_leaf`]).
    placed: std::sync::OnceLock<Vec<usize>>,
    changed: std::sync::Condvar,
    deadline: Instant,
    /// Set by [`Self::cancel`].
    cancelled: AtomicBool,
    /// Route 2 pair: the attempt's cut lies on the 12-window grid ([`Self::with_grid`]), a
    /// parameter of this attempt's placement.
    grid: bool,
}

/// How often [`LateCut::follow`] looks for its own cancellation.
const FOLLOW_POLL: std::time::Duration = std::time::Duration::from_millis(50);

impl LateCut {
    pub fn new(deadline: Instant) -> Self {
        Self {
            state: Mutex::new((0, None)),
            placed: std::sync::OnceLock::new(),
            changed: std::sync::Condvar::new(),
            deadline,
            cancelled: AtomicBool::new(false),
            grid: false,
        }
    }

    /// Route 2 pair: this attempt's cut on the 12-window grid (`on`: a pair-fixed attempt).
    pub fn with_grid(mut self, on: bool) -> Self {
        self.grid = on;
        self
    }

    /// Whether this attempt's cut lies on the 12-window grid.
    pub fn grid(&self) -> bool {
        self.grid
    }

    /// The attempt's deadline for this cut.
    pub fn deadline(&self) -> Instant {
        self.deadline
    }

    /// No one waits for this cut any more (its range failed or unwound): the
    /// count pass placing it stops at its next window ([`Self::cancelled`],
    /// read by its [`super::cut::Stop`]), and so does a [`Self::follow`] of
    /// another cut.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }

    pub fn cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }

    /// The cut, `cut`, and every cut the pass placed, `cuts`, which are
    /// readable ([`Self::placed`]) by the time the cut is.
    pub fn set_placed(&self, cuts: &[usize], cut: usize) {
        let _ = self.placed.set(cuts.to_vec());
        self.set(Ok(cut));
    }

    /// Every cut the pass placed, once the cut is set by [`Self::set_placed`].
    pub fn placed(&self) -> Option<&[usize]> {
        self.placed.get().map(Vec::as_slice)
    }

    /// Every cut is at least `lower` windows in.
    pub fn set_lower(&self, lower: usize) {
        let mut state = self.state.lock().unwrap();
        state.0 = state.0.max(lower);
        self.changed.notify_all();
    }

    /// The cut, or why the pass found none.
    pub fn set(&self, end: Result<usize, String>) {
        let mut state = self.state.lock().unwrap();
        state.1.get_or_insert(end);
        self.changed.notify_all();
    }

    /// The cut to compare window `window` with: the cut once known; before,
    /// `usize::MAX` below the lower bound (the window is before the cut),
    /// else the wait for the cut. A wait is marked on `clock` where it starts
    /// (`late-cut-wait`) and where the cut ends it (`late-cut-go`).
    fn at(&self, window: usize, clock: Clock) -> Result<usize, Error> {
        let mut state = self.state.lock().unwrap();
        let mut waited = false;
        loop {
            match &state.1 {
                Some(Ok(end)) => {
                    if waited {
                        clock.mark("late-cut-go");
                    }
                    return Ok(*end);
                }
                Some(Err(cause)) => return Err(invalid(&format!("the count pass: {cause}"))),
                None if window < state.0 => return Ok(usize::MAX),
                None => {}
            }
            let left = self.deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(invalid("the count pass placed no cut in time"));
            }
            if !waited {
                waited = true;
                clock.mark_with("late-cut-wait", format_args!(" window={window}"));
            }
            state = self.changed.wait_timeout(state, left).unwrap().0;
        }
    }

    /// Forwards `source`'s lower bounds and its cut (or its failure) into
    /// this cut as they come, `before` seeing the cut before this cut is
    /// set: a count pass started ahead of its range writes `source`, the
    /// range reads this one. Returns once the cut is set, or at this cut's
    /// deadline or its cancellation with a failure.
    pub fn follow(&self, source: &LateCut, before: impl FnOnce(usize)) {
        // Lock order: `source` then `self`; nothing takes them the other way.
        let mut state = source.state.lock().unwrap();
        loop {
            self.set_lower(state.0);
            if let Some(result) = state.1.clone() {
                drop(state);
                if let Ok(cut) = result {
                    before(cut);
                }
                if let Some(cuts) = source.placed() {
                    let _ = self.placed.set(cuts.to_vec());
                }
                self.set(result);
                return;
            }
            let left = self.deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                drop(state);
                self.set(Err("the count pass placed no cut in time".into()));
                return;
            }
            if self.cancelled() {
                drop(state);
                self.set(Err("the range's count pass was cancelled".into()));
                return;
            }
            state = source
                .changed
                .wait_timeout(state, left.min(FOLLOW_POLL))
                .unwrap()
                .0;
        }
    }
}

/// Runs a range's `build` and, if it fails or unwinds, cancels `late`
/// ([`LateCut::cancel`]): the count pass placing that cut stops at its next
/// window, so the scope that joins the pass is not held to the pass's end or
/// its deadline.
pub(in crate::block_whir) fn cancel_on_failure<T>(
    late: Option<&LateCut>,
    build: impl FnOnce() -> Result<T, Error>,
) -> Result<T, Error> {
    struct Guard<'a>(Option<&'a LateCut>);
    impl Drop for Guard<'_> {
        fn drop(&mut self) {
            if let Some(late) = self.0 {
                late.cancel();
            }
        }
    }
    let mut guard = Guard(late);
    let built = build();
    if built.is_ok() {
        guard.0 = None;
    }
    built
}

/// Sets a [`LateCut`] that is still unset when dropped: a count pass that
/// panics or returns without a cut fails its range at once rather than at
/// the range's deadline.
pub(in crate::block_whir) struct SetOnDrop<'a>(pub &'a LateCut);

impl Drop for SetOnDrop<'_> {
    fn drop(&mut self) {
        self.0.set(Err("the count pass ended without a cut".into()));
    }
}

/// What a range needs to label its groups by owner: the first window of
/// every range before it and the window's cycles.
struct OwnerLabels {
    window: usize,
    /// The first window of each earlier range; `None` under `windows auto`
    /// for the last range, whose start (and every earlier cut) the count
    /// pass places while its prefix runs: read from the placed cuts
    /// ([`LateCut::placed`]) once its start is known.
    earlier: Option<Vec<usize>>,
}

/// Range `id`'s first window under `cuts`.
fn first_window(cuts: &[usize], id: usize) -> usize {
    id.checked_sub(1).map_or(0, |previous| cuts[previous])
}

impl<'a> Job<'a> {
    pub fn new(cuts: &[usize], id: usize, worker: Option<&'a tcp::Worker<'a>>) -> Self {
        Self {
            id,
            first: first_window(cuts, id),
            end: cuts.get(id).copied().unwrap_or(usize::MAX),
            worker,
            clock: Clock::default(),
            coordinator_failure: None,
            coordinator_commits: false,
            owner_labels: None,
            start_cycle: AtomicUsize::new(usize::MAX),
            end_cycle: AtomicUsize::new(0),
            output: Mutex::new(Vec::new()),
            late: None,
            counts_at_finish: None,
            route2_pair: false,
        }
    }

    /// Route 2's pair packing for this range ([`Self::route2_pair`]).
    pub(in crate::block_whir) fn with_route2_pair(mut self) -> Self {
        self.route2_pair = true;
        self
    }

    /// Route 2's pair owner of this range: `Some(0)` the prefix range, `Some(1)` the terminal;
    /// `None` off the pair's route-2 packing.
    pub(in crate::block_whir) fn route2_pair_owner(&self) -> Option<usize> {
        self.route2_pair.then(|| usize::from(self.terminal()))
    }

    /// The first range, its end set later by the count pass ([`LateCut`]).
    pub fn first_late(worker: Option<&'a tcp::Worker<'a>>, end: LateCut) -> Self {
        Self {
            late: Some((super::cut::LateSide::End, end)),
            ..Self::new(&[], 0, worker)
        }
    }

    /// The last range (`id`, the coordinator's), its start set later by the
    /// count pass ([`LateCut`]); its prefix runs meanwhile.
    pub fn last_late(id: usize, start: LateCut) -> Self {
        Self {
            id,
            first: usize::MAX,
            late: Some((super::cut::LateSide::Start, start)),
            ..Self::new(&[], 0, None)
        }
    }

    pub fn late(&self) -> Option<&LateCut> {
        self.late.as_ref().map(|(_, late)| late)
    }

    /// The end to compare window `window` with.
    pub fn end_at(&self, window: usize) -> Result<usize, Error> {
        match &self.late {
            Some((super::cut::LateSide::End, late)) => late.at(window, self.clock),
            _ => Ok(self.end),
        }
    }

    /// The start to compare window `window` with.
    pub fn first_at(&self, window: usize) -> Result<usize, Error> {
        match &self.late {
            Some((super::cut::LateSide::Start, late)) => late.at(window, self.clock),
            _ => Ok(self.first),
        }
    }

    /// Use the owner leaf and owner-local group index for each commitment label
    /// (`multilinear_block::group_label`). The verifier derives the same labels from the range map,
    /// and a range can commit without waiting for earlier group counts.
    pub(super) fn with_owner_labels(mut self, cuts: &[usize], window: usize) -> Self {
        let late_start = matches!(self.late, Some((super::cut::LateSide::Start, _)));
        self.owner_labels = Some(OwnerLabels {
            window,
            earlier: (!late_start).then(|| (0..self.id).map(|id| first_window(cuts, id)).collect()),
        });
        self
    }

    /// The coordinator commits its streamed groups under owner labels: no
    /// base to wait for; `failure` cancels its build.
    pub(super) fn with_own_commits(mut self, failure: &'a std::sync::OnceLock<Error>) -> Self {
        self.coordinator_commits = true;
        self.coordinator_failure = Some(failure);
        self
    }

    pub(super) fn with_clock(mut self, clock: Clock) -> Self {
        self.clock = clock;
        self
    }

    /// A worker's range sends its counts from its build, at its finish
    /// ([`EarlyCounts`]).
    pub(super) fn with_counts_at_finish(mut self) -> Self {
        self.counts_at_finish = self.worker.is_some().then(EarlyCounts::new);
        self
    }

    /// [`EarlyCounts`] while they may still be sent: a worker's range that
    /// does not own the halting window.
    pub(in crate::block_whir) fn counts_at_finish(&self) -> Option<&EarlyCounts> {
        self.counts_at_finish.as_ref().filter(|_| !self.terminal())
    }

    /// A table the finish laid out ([`EarlyCounts::note`]); the counts go
    /// out as soon as BITWISE, DECODE and KECCAK_RC are all in.
    pub(in crate::block_whir) fn note_finish_table(
        &self,
        table: &WitnessTable<'_>,
    ) -> Result<(), Error> {
        if let Some(early) = self.counts_at_finish()
            && early.note(table)
        {
            self.clock.mark("range-counts-final");
            self.send_counts_at_finish()?;
        }
        Ok(())
    }

    /// Sends the counts gathered at the finish ([`EarlyCounts`]) once,
    /// written before their digest is taken: at the last of the three global
    /// tables, or else once the rest is laid out, for a range that ran a
    /// cycle and whose BITWISE histogram is in. Otherwise they go after the
    /// build.
    pub(in crate::block_whir) fn send_counts_at_finish(&self) -> Result<(), Error> {
        let (Some(early), Some(worker)) = (self.counts_at_finish(), self.worker) else {
            return Ok(());
        };
        if self.actual_end() == 0 {
            return Ok(());
        }
        // Held while sending: the two callers send once between them.
        let mut state = early.state.lock().unwrap();
        if state.sent.is_some() || state.seen & BITWISE_SEEN == 0 {
            return Ok(());
        }
        #[cfg(test)]
        tcp::fault_counts(&mut state.counts);
        worker.send_counts(&state.counts, " at its finish")?;
        self.clock.mark("range-counts-early-sent");
        state.sent = Some(tcp::counts_digest(&state.counts)?);
        Ok(())
    }

    /// The digest of the counts sent at the finish, if they were: the
    /// range's own counts at its end must have it ([`counts_unchanged`]).
    pub(super) fn counts_sent_at_finish(&self) -> Option<super::wire::Digest32> {
        self.counts_at_finish
            .as_ref()
            .and_then(|early| early.state.lock().unwrap().sent)
    }

    /// Whether this range labels its groups by owner.
    fn labels_by_owner(&self) -> bool {
        self.owner_labels.is_some()
    }

    /// The range map numbers only owners with groups, in range order. A worker uses its index. The
    /// terminal range counts earlier ranges starting before its first owned window, skipping ranges
    /// past halt. Counting empty ranges would change its commitment labels from the verifier's.
    pub fn owner_leaf(&self) -> Result<usize, Error> {
        let labels = self
            .owner_labels
            .as_ref()
            .ok_or_else(|| invalid("a range labelled by index has no leaf"))?;
        let start = self.start_cycle.load(Ordering::Relaxed);
        if start == usize::MAX {
            return Err(invalid("a range labels no group before its first window"));
        }
        // What the leaf count below assumes, checked before any group is
        // committed under it: a worker's first owned window is its first
        // window (it never owns the halting window, and every range before
        // it then owns its own first window, the cuts increasing); only the
        // last range, which owns the halting window, may start before its
        // cut, and then every range from its start on owns nothing.
        let first = self.first_at(usize::MAX)?.saturating_mul(labels.window);
        if self.terminal() && start > first || !self.terminal() && start != first {
            return Err(invalid(
                "a range's first owned window disagrees with its cut: no label by owner",
            ));
        }
        let placed;
        let earlier = match &labels.earlier {
            Some(earlier) => earlier,
            None => {
                // `windows auto`'s last range: the earlier ranges' first
                // windows from every cut the count pass placed, set with this
                // range's own (read above). On a block of fewer windows than
                // machines the placed cuts run past its end, and this range
                // starts at the halting window, before its own cut, as a
                // fixed list longer than the block does.
                let cuts = self
                    .late()
                    .and_then(LateCut::placed)
                    .filter(|cuts| cuts.len() == self.id)
                    .ok_or_else(|| {
                        invalid("the last range has no placed cut a worker: no label by owner")
                    })?;
                placed = (0..self.id).map(|id| first_window(cuts, id)).collect();
                &placed
            }
        };
        if earlier.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(invalid("range cuts out of order: no label by owner"));
        }
        Ok(earlier
            .iter()
            .filter(|&&first| first.saturating_mul(labels.window) < start)
            .count())
    }

    /// The label of this range's `local`-th group under owner labels.
    pub fn owner_label(&self, local: usize) -> Result<usize, Error> {
        let label = multilinear_block::group_label(self.owner_leaf()?, local)
            .ok_or_else(|| invalid("a range group's label overflows"))?;
        // A test's fault: a worker commits each group under the next one's
        // label.
        #[cfg(test)]
        let label = label + usize::from(self.worker.is_some() && tcp::fault_is("wrong-label"));
        Ok(label)
    }

    /// A streamed group's label: every range that commits as it streams (a
    /// TCP worker's, the TCP coordinator's) labels its groups by owner.
    pub fn streamed_label(&self, local: usize) -> Result<usize, Error> {
        if !self.labels_by_owner() {
            return Err(invalid("a streamed group needs labels by owner"));
        }
        self.owner_label(local)
    }

    pub fn check_cancelled(&self) -> Result<(), Error> {
        if self
            .coordinator_failure
            .is_some_and(|failure| failure.get().is_some())
        {
            return Err(invalid("coordinator range build cancelled"));
        }
        Ok(())
    }

    pub fn commits_streamed(&self) -> bool {
        // A test's fault: a worker whose groups all wait for the finish, as a
        // range with no streamed group's would.
        #[cfg(test)]
        if self.worker.is_some() && tcp::fault_is("no-streamed") {
            return false;
        }
        self.worker.is_some() || self.coordinator_commits
    }

    pub fn terminal(&self) -> bool {
        self.end == usize::MAX && !matches!(self.late, Some((super::cut::LateSide::End, _)))
    }

    pub fn note_window(&self, first: usize, end: usize) {
        if self.end_cycle.load(Ordering::Relaxed) == 0 {
            self.start_cycle.store(first, Ordering::Relaxed);
        }
        self.end_cycle.store(end, Ordering::Relaxed);
    }

    pub fn note_output(&self, bytes: &[u8]) {
        self.output.lock().unwrap().extend_from_slice(bytes);
    }

    pub fn output(&self) -> Vec<u8> {
        self.output.lock().unwrap().clone()
    }

    pub fn actual_start(&self) -> usize {
        let cycle = self.start_cycle.load(Ordering::Relaxed);
        if cycle == usize::MAX { 0 } else { cycle }
    }

    pub fn actual_end(&self) -> usize {
        self.end_cycle.load(Ordering::Relaxed)
    }
}

pub(super) fn parse_cuts(value: &str) -> Result<Vec<usize>, Error> {
    if value.is_empty() {
        return Err(invalid("empty window list"));
    }
    value
        .split(',')
        .map(|cut| cut.parse().map_err(|_| invalid("invalid window index")))
        .collect()
}

// A cut list names at most `MAX_WORKERS` ranges, each of which builds one
// ECREC table or none: the block statement takes that many.
const _: () = assert!(wire::MAX_WORKERS <= BLOCK_MAX_ECREC);

pub(super) fn validate_cuts(cuts: &[usize], window: usize, cpu_rows: usize) -> Result<(), Error> {
    if cuts.len() >= wire::MAX_WORKERS
        || window < 4
        || !(4..=window.saturating_mul(2)).contains(&cpu_rows)
        || !cpu_rows.is_power_of_two()
        || cuts.first() == Some(&0)
        || cuts.windows(2).any(|pair| pair[0] >= pair[1])
        || cuts
            .last()
            .is_some_and(|&end| end > crate::tables::cpu::MAX_CPU_ROWS as usize / window)
    {
        return Err(invalid("invalid window ranges or CPU chunk size"));
    }
    Ok(())
}

#[cfg(test)]
pub(in crate::block_whir) fn tamper_boundary(
    logs: &mut Vec<executor::vm::logs::Log>,
    history: &mut Option<executor::vm::history::WindowHistory>,
) {
    // Cycles 4..8 of test_commit_4 start with sb t0, 1(sp) and end with
    // addi t0, zero, 0xDD. This worker owns only that window.
    let fault = std::env::var("LAMBDA_VM_CLUSTER_TEST_FAULT");
    let fault = match fault.as_deref() {
        Ok(fault @ ("boundary-register" | "boundary-memory" | "boundary-drop-cycle")) => fault,
        _ => return,
    };
    let history = history.as_mut().expect("boundary history");
    assert_eq!(history.first, 4);
    match fault {
        "boundary-register" => {
            history.registers.as_mut().unwrap().regs[5].0 ^= 1;
            if !history.lean {
                logs[0].src2_val ^= 1;
            }
        }
        "boundary-memory" => history.word_accesses[0].word ^= 1,
        _ if history.lean => history.cycles -= 1,
        _ => {
            logs.pop().unwrap();
            history.extras.pop().unwrap();
        }
    }
}

/// Test only: what the one-process range reference does wrong to the ECREC
/// tables of a run cut into two ranges that each hold a call, for the
/// verifier to refuse.
#[cfg(all(test, feature = "test-security"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EcrecTamper {
    /// The second range's first call row made a padding row (all zero): a
    /// call the CPU made with no ECREC row.
    DropRow,
    /// The first range's first call row copied into the second range's
    /// first padding row: one call with a row in both tables.
    RowInBoth,
    /// The second range's first call row keyed one CPU step later.
    WrongKey,
    /// The second range's first call row stating another recovered key
    /// (the lowest bit of its first `x` byte flipped).
    WrongRecoveredKey,
}

#[cfg(all(test, feature = "test-security"))]
thread_local! {
    /// Test only: on this thread, the range reference tampers its ECREC
    /// tables so ([`EcrecTamper`]) between the build and the commit.
    pub(crate) static ECREC_TAMPER: std::cell::Cell<Option<EcrecTamper>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(all(test, feature = "test-security"))]
thread_local! {
    /// Test only: on this thread, the range reference adds one to the first
    /// range's SHA-256 count once its description is made. When that range
    /// states SHA-256 call tables the count stays non-zero, so the
    /// coordinator's agreement check ([`sha256_count_agrees`]) passes it,
    /// and the block's SHA256_K takes one compression more than the rounds
    /// look up, on every row: a count only the verifiers can refuse.
    pub(crate) static SHA256_COUNT_OVER: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// [`SHA256_COUNT_OVER`] on range `id`'s counts.
#[cfg(all(test, feature = "test-security"))]
fn sha256_count_over(id: usize, mut counts: Counts) -> Counts {
    if id == 0 && SHA256_COUNT_OVER.with(std::cell::Cell::get) {
        counts.sha256 += 1;
    }
    counts
}

/// Test only: what the one-process range reference does wrong to its
/// groups' labels, between the plan and the commits, for each verifier to
/// refuse. The base proves and its seal holds; only the labels its points
/// were drawn under are not the map's.
#[cfg(all(test, feature = "test-security"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LabelFault {
    /// The second owner's first group committed under the first owner's next
    /// local slot (leaf 0, its group count): a group moved to another leaf's
    /// slot, every label still distinct.
    MovedSlot,
    /// The first two owners' groups committed under each other's leaf index,
    /// each at its own local index: two ranges' leaves swapped.
    SwappedLeaves,
    /// The first owner's first group and the second owner's first group
    /// committed under each other's label.
    Swapped,
    /// Every group under the default block verifier's labels (route-2
    /// admission's class and rank under the slot groups, else its place in
    /// the block): a base that verifier reads, for the tests of the base
    /// alone. The range reference derives them from the base's frame.
    ByPlace,
}

#[cfg(all(test, feature = "test-security"))]
impl LabelFault {
    /// `labels` (each group's, in block order) as this fault commits them;
    /// `owners` names each group's owner.
    pub(crate) fn apply(self, labels: &[usize], owners: &[usize]) -> Vec<usize> {
        let mut faulted = labels.to_vec();
        let second = owners
            .iter()
            .position(|&owner| owner != owners[0])
            .expect("a label fault needs two owners");
        let leaf = |label: usize| label >> multilinear_block::GROUP_LABEL_LOCAL_BITS;
        let local = |label: usize| label & ((1 << multilinear_block::GROUP_LABEL_LOCAL_BITS) - 1);
        match self {
            Self::MovedSlot => {
                faulted[second] = multilinear_block::group_label(0, second).unwrap();
            }
            Self::SwappedLeaves => {
                for label in &mut faulted {
                    let to = match leaf(*label) {
                        0 => 1,
                        1 => 0,
                        other => other,
                    };
                    *label = multilinear_block::group_label(to, local(*label)).unwrap();
                }
            }
            Self::Swapped => faulted.swap(0, second),
            Self::ByPlace => unreachable!("the range reference takes the block verifier's labels"),
        }
        faulted
    }
}

#[cfg(all(test, feature = "test-security"))]
thread_local! {
    /// Test only: on this thread, the range reference commits its groups
    /// under faulted labels ([`LabelFault`]).
    pub(crate) static LABEL_FAULT: std::cell::Cell<Option<LabelFault>> =
        const { std::cell::Cell::new(None) };
}

/// The tables are ECREC_W's, whose columns are ECREC's and then `BAIL`, so
/// each tamper edits the same columns.
#[cfg(all(test, feature = "test-security"))]
fn tamper_ecrec(built: &mut [Built<'_>], tamper: EcrecTamper) {
    use crate::tables::ecrec::cols;
    let form = crate::tables::ecrec_w::NAME;
    let mut tables: Vec<_> = built
        .iter_mut()
        .filter_map(|range| {
            range
                .groups
                .iter_mut()
                .flat_map(|group| group.witness.iter_mut())
                .find(|table| family(table.name()).starts_with("ECREC"))
        })
        .collect();
    assert_eq!(tables.len(), 2, "an ECREC table in each of two ranges");
    assert!(
        tables.iter().all(|table| family(table.name()) == form),
        "the ECREC tables: {form}"
    );
    let (first, width) = tables[0].rows_for_test();
    let (mut second, _) = tables[1].rows_for_test();
    let calls = |rows: &[u64]| {
        rows.chunks(width)
            .take_while(|row| row[cols::MU] != 0)
            .count()
    };
    let n = calls(&second);
    assert!(calls(&first) >= 1, "a call in the first range");
    assert!(
        n >= 1 && (n + 1) * width <= second.len(),
        "a call and a padding row in the second range"
    );
    match tamper {
        EcrecTamper::DropRow => second[..width].fill(0),
        EcrecTamper::RowInBoth => {
            second[n * width..(n + 1) * width].copy_from_slice(&first[..width]);
        }
        EcrecTamper::WrongKey => {
            second[cols::TIMESTAMP_0] += crate::tables::cpu::TIMESTAMP_STRIDE;
        }
        EcrecTamper::WrongRecoveredKey => second[cols::XQ] ^= 1,
    }
    tables[1].put_rows_for_test(second);
}

fn invalid(reason: &str) -> Error {
    Error::Prover(format!("cluster ranges: {reason}"))
}

pub(super) fn global(name: &str) -> bool {
    matches!(
        name,
        "BITWISE" | "DECODE" | "KECCAK_RC" | "REGISTER" | "HALT"
    ) || name.starts_with("PAGE")
        || family(name) == crate::tables::sha256_k::NAME
}

fn family(name: &str) -> &str {
    name.split_once('[').map_or(name, |(family, _)| family)
}

pub(in crate::block_whir) struct Built<'a> {
    pub laid: Laid,
    pub groups: Vec<CommitAssignment<'a>>,
    pub committed: Owned<'a>,
    /// Route 2 pair: each of this range's groups' class label (by local index), as its packer set
    /// them ([`Job::route2_pair_owner`]); `None` off the pair's route-2 packing.
    pub pair_labels: Option<Vec<Option<usize>>>,
}

#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
#[cfg_attr(test, derive(Clone))]
pub(super) struct Metadata {
    pub start: usize,
    pub end: usize,
    pub tables: Vec<(String, (usize, usize))>,
    pub groups: Vec<Vec<u32>>,
    pub streamed: usize,
    pub finish: usize,
    /// The range's own call tables as its finish counted them: `[id,
    /// tables]` a kind, in increasing order of id
    /// ([`BlockWhirProof::call_tables`]). The block states each kind's sum
    /// over its ranges ([`block_call_tables`]).
    pub call_counts: Vec<[u64; 2]>,
}

#[derive(Default, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
#[cfg_attr(test, derive(Clone))]
pub(super) struct Counts {
    pub bitwise: Vec<u64>,
    pub decode: Vec<(usize, u64)>,
    pub keccak: usize,
    /// SHA256_K's multiplicity, every row's: the range's SHA-256
    /// compressions (0 when it made none, and then it built no SHA256_K).
    pub sha256: usize,
}

const BITWISE_LEN: usize = crate::tables::bitwise::BitwiseHistogram::LEN;
const BITWISE_BITMAP: usize = BITWISE_LEN.div_ceil(8);
const BITWISE_BYTES: usize = BITWISE_LEN * size_of::<u64>();

/// A fixed bitmap in dense BITWISE order, then one unsigned LEB128 count for
/// each set bit in ascending order. Empty ranges use the original frame.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub(super) struct CompactCounts {
    bitwise: Vec<u8>,
    decode: Vec<(usize, u64)>,
    keccak: usize,
    sha256: usize,
}

impl Counts {
    pub(super) fn compact(&self) -> Option<CompactCounts> {
        if self.bitwise.len() != BITWISE_LEN {
            return None;
        }
        let mut bitwise = vec![0; BITWISE_BITMAP];
        for (byte, chunk) in self.bitwise.chunks(8).enumerate() {
            let mut mask = 0;
            for (bit, &count) in chunk.iter().enumerate() {
                if count == 0 {
                    continue;
                }
                mask |= 1 << bit;
                let mut value = count;
                while value >= 128 {
                    bitwise.push(value as u8 | 128);
                    value >>= 7;
                }
                bitwise.push(value as u8);
                if bitwise.len() >= BITWISE_BYTES {
                    return None;
                }
            }
            bitwise[byte] = mask;
        }
        Some(CompactCounts {
            bitwise,
            decode: self.decode.clone(),
            keccak: self.keccak,
            sha256: self.sha256,
        })
    }
}

impl CompactCounts {
    pub(super) fn expand(self) -> Result<Counts, Error> {
        let bad = || invalid("invalid compact range BITWISE counts");
        if !(BITWISE_BITMAP..BITWISE_BYTES).contains(&self.bitwise.len()) {
            return Err(bad());
        }
        let (bitmap, values) = self.bitwise.split_at(BITWISE_BITMAP);
        let mut values = values.iter().copied();
        let mut bitwise = vec![0; BITWISE_LEN];
        for (byte, &mask) in bitmap.iter().enumerate() {
            let mut mask = mask;
            while mask != 0 {
                let index = byte * 8 + mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let count = bitwise.get_mut(index).ok_or_else(bad)?;
                for shift in (0..=63).step_by(7) {
                    let value = values.next().ok_or_else(bad)?;
                    if shift == 63 && value > 1 {
                        return Err(bad());
                    }
                    *count |= u64::from(value & 127) << shift;
                    if value < 128 {
                        if value == 0 {
                            return Err(bad());
                        }
                        break;
                    }
                }
            }
        }
        if values.next().is_some() {
            return Err(bad());
        }
        Ok(Counts {
            bitwise,
            decode: self.decode,
            keccak: self.keccak,
            sha256: self.sha256,
        })
    }
}

/// A global table's part of its range's counts ([`Counts`]): BITWISE's
/// histogram, DECODE's multiplicities, KECCAK_RC's and SHA256_K's counts;
/// HALT and REGISTER add none. Any other table is refused.
fn add_global(counts: &mut Counts, table: &WitnessTable<'_>) -> Result<(), Error> {
    match (table.air.name(), &table.data) {
        (name, WitnessData::Trace(trace, _)) if family(name) == crate::tables::sha256_k::NAME => {
            counts.sha256 = multiplicity(trace, 0, crate::tables::sha256_k::MU) as usize;
        }
        ("BITWISE", WitnessData::Bitwise(witness)) => counts.bitwise = witness.counts().to_vec(),
        ("DECODE", WitnessData::Trace(trace, _)) => {
            counts.decode = (0..trace.num_rows())
                .filter_map(|row| {
                    let count = multiplicity(trace, row, crate::tables::decode::cols::MU);
                    (count != 0).then_some((row, count))
                })
                .collect();
        }
        ("KECCAK_RC", WitnessData::Trace(trace, _)) => {
            counts.keccak = multiplicity(trace, 0, crate::tables::keccak_rc::cols::MU) as usize;
        }
        ("HALT" | "REGISTER", _) => {}
        _ => return Err(invalid("unexpected global table from a prefix")),
    }
    Ok(())
}

/// The range's own counts at its end against the digest of those sent at
/// its finish ([`Job::counts_sent_at_finish`]): the attempt fails if they
/// differ.
pub(super) fn counts_unchanged(counts: &Counts, sent: super::wire::Digest32) -> Result<(), Error> {
    if tcp::counts_digest(counts)? != sent {
        return Err(invalid(
            "range counts changed after they were sent at the finish",
        ));
    }
    Ok(())
}

const BITWISE_SEEN: u8 = 1;
const DECODE_SEEN: u8 = 2;
const KECCAK_RC_SEEN: u8 = 4;
const SHA256_K_SEEN: u8 = 8;
const ALL_SEEN: u8 = BITWISE_SEEN | DECODE_SEEN | KECCAK_RC_SEEN;

/// Send the range counts once BITWISE, DECODE, KECCAK_RC and any
/// expected SHA256_K counts are ready, while streamed commits drain. Keep their digest so
/// [`counts_unchanged`] can reject a final description that disagrees with the counts used for the
/// global tables.
pub(in crate::block_whir) struct EarlyCounts {
    state: Mutex<EarlyState>,
}

#[derive(Default)]
struct EarlyState {
    counts: Counts,
    /// Which of the counted global tables are in ([`BITWISE_SEEN`]...).
    seen: u8,
    /// The tables to wait for: [`ALL_SEEN`], and SHA256_K when the range
    /// builds one ([`EarlyCounts::expect_calls`]).
    want: u8,
    /// The digest of the counts sent.
    sent: Option<super::wire::Digest32>,
}

impl EarlyCounts {
    pub fn new() -> Self {
        Self {
            state: Mutex::new(EarlyState {
                want: ALL_SEEN,
                ..EarlyState::default()
            }),
        }
    }

    /// The call tables the range's finish counted (its plan's header), read
    /// before it lays out any table: a range with SHA-256 calls builds
    /// SHA256_K, and its counts wait for it too.
    pub fn expect_calls(&self, calls: &[[u64; 2]]) {
        let sha256_k = calls
            .iter()
            .any(|&[id, _]| id == crate::call_tables::CallTable::Sha256K.id());
        let mut state = self.state.lock().unwrap();
        state.want = if sha256_k {
            ALL_SEEN | SHA256_K_SEEN
        } else {
            ALL_SEEN
        };
    }

    /// A table the finish laid out: a global one adds its part. A table this
    /// cannot read is left to the range's own description, which refuses it.
    /// True once, for the table that completes BITWISE, DECODE, KECCAK_RC
    /// and the SHA256_K the range builds, if any.
    pub fn note(&self, table: &WitnessTable<'_>) -> bool {
        if !table.is_global() {
            return false;
        }
        let mut state = self.state.lock().unwrap();
        if add_global(&mut state.counts, table).is_err() {
            return false;
        }
        let seen = state.seen;
        state.seen |= match table.air.name() {
            "BITWISE" => BITWISE_SEEN,
            "DECODE" => DECODE_SEEN,
            "KECCAK_RC" => KECCAK_RC_SEEN,
            name if family(name) == crate::tables::sha256_k::NAME => SHA256_K_SEEN,
            _ => 0,
        };
        let want = state.want;
        seen & want != want && state.seen & want == want
    }
}

fn multiplicity(trace: &TraceTable<F, E>, row: usize, col: usize) -> u64 {
    trace.narrow_main().map_or_else(
        || trace.get_main(row, col).to_raw(),
        |cols| cols.get(row, col),
    )
}

impl<'a> Built<'a> {
    pub(super) fn first_global_group(&self) -> usize {
        self.groups
            .iter()
            .position(|group| group.witness.iter().any(WitnessTable::is_global))
            .unwrap_or(self.groups.len())
    }

    pub(super) fn describe(&mut self, job: &Job<'_>) -> Result<(Metadata, Counts), Error> {
        let start = job.actual_start();
        let end = job.actual_end();
        if end == 0 {
            self.groups.clear();
            return Ok((
                Metadata {
                    start,
                    end,
                    tables: Vec::new(),
                    groups: Vec::new(),
                    streamed: 0,
                    finish: 0,
                    call_counts: Vec::new(),
                },
                Counts::default(),
            ));
        }
        let mut counts = Counts::default();
        let mut stream_tables = vec![false; self.laid.shapes.len()];
        for &(_, _, table) in &self.laid.streamed_air {
            stream_tables[table] = true;
        }
        let streamed = self
            .laid
            .groups
            .iter()
            .take_while(|group| group.iter().any(|&table| stream_tables[table as usize]))
            .count();
        let finish = self.first_global_group();
        if !job.terminal() {
            for group in self.groups.drain(finish..) {
                for table in group.witness {
                    add_global(&mut counts, &table)?;
                }
            }
        }
        let mut indices = vec![None; self.laid.shapes.len()];
        let tables = self
            .laid
            .table_names
            .iter()
            .zip(&self.laid.shapes)
            .enumerate()
            .filter_map(|(i, (name, shape))| {
                if job.terminal() || !global(name) {
                    Some((i, (name.clone(), *shape)))
                } else {
                    None
                }
            })
            .enumerate()
            .map(|(i, (old, table))| {
                indices[old] = Some(i as u32);
                table
            })
            .collect();
        let groups = self.laid.groups[..self.groups.len()]
            .iter()
            .map(|group| {
                group
                    .iter()
                    .map(|&table| {
                        indices[table as usize]
                            .ok_or_else(|| invalid("mixed range and global group"))
                    })
                    .collect()
            })
            .collect::<Result<_, _>>()?;
        Ok((
            Metadata {
                start,
                end,
                tables,
                groups,
                streamed,
                finish,
                // SHA256_K is global: a range that does not end the block
                // sends its count ([`Counts::sha256`]), not the table.
                call_counts: self
                    .laid
                    .call_tables
                    .iter()
                    .filter(|&&[id, _]| {
                        job.terminal() || id != crate::call_tables::CallTable::Sha256K.id()
                    })
                    .copied()
                    .collect(),
            },
            counts,
        ))
    }

    /// Another range's `counts` added into this terminal range's global
    /// groups; `sha256_k` the AIR a SHA256_K table takes when this range
    /// built none and another made SHA-256 calls ([`add_global_counts`]).
    pub(super) fn add_counts(
        &mut self,
        counts: &Counts,
        sha256_k: Option<AirRef<'a>>,
    ) -> Result<(), Error> {
        let first = self.first_global_group();
        let next = self.laid.shapes.len();
        add_global_counts(
            &mut self.groups[first..],
            counts,
            sha256_k.map(|air| (air, next)),
        )
    }
}

/// SHA256_K's shape: its width and its 64 rows' variables.
pub(super) const SHA256_K_SHAPE: (usize, usize) = (
    crate::tables::sha256_k::WIDTH,
    crate::tables::sha256_k::NUM_ROWS.trailing_zeros() as usize,
);

/// Whether a range's description states SHA-256 call tables.
pub(super) fn states_sha256_calls(meta: &Metadata) -> bool {
    meta.call_counts
        .iter()
        .any(|&[id, n]| id == crate::call_tables::CallTable::Sha256.id() && n > 0)
}

/// An earlier range's SHA-256 count (`counts`, [`Counts::sha256`]) against
/// its description: a range states SHA-256 call tables exactly when it sends
/// a count of its compressions. Either one without the other is refused by
/// name: the block's SHA256_K would hold counts no table states, or miss
/// the lookups of tables that are stated.
pub(super) fn sha256_count_agrees(
    range: usize,
    states_calls: bool,
    counts: &Counts,
) -> Result<(), Error> {
    match (states_calls, counts.sha256) {
        (true, 0) => Err(invalid(&format!(
            "range {range} states SHA-256 call tables and sends no SHA-256 count"
        ))),
        (false, n) if n > 0 => Err(invalid(&format!(
            "range {range} sends a SHA-256 count of {n} and states no SHA-256 call table"
        ))),
        _ => Ok(()),
    }
}

/// Whether a range's description lists SHA256_K.
fn lists_sha256_k(meta: &Metadata) -> bool {
    meta.tables
        .iter()
        .any(|(name, _)| family(name) == crate::tables::sha256_k::NAME)
}

/// The terminal range's description (`terminal`, the last of a block's)
/// with the block's one SHA256_K table when an earlier range (`earlier`)
/// made SHA-256 calls and the terminal range built none: the table joins
/// its last group (a global one), as [`add_global_counts`] places it, and
/// its call counts state it. True when it was added.
pub(super) fn with_block_sha256_k(terminal: &mut Metadata, earlier: &[Metadata]) -> bool {
    use crate::call_tables::CallTable;
    if lists_sha256_k(terminal)
        || !earlier.iter().any(states_sha256_calls)
        || terminal.groups.is_empty()
    {
        return false;
    }
    let index = terminal.tables.len() as u32;
    terminal.tables.push((
        format!("{}[0]", crate::tables::sha256_k::NAME),
        SHA256_K_SHAPE,
    ));
    terminal
        .groups
        .last_mut()
        .expect("a terminal range with groups")
        .push(index);
    let id = CallTable::Sha256K.id();
    let at = terminal
        .call_counts
        .iter()
        .position(|&[other, _]| other > id)
        .unwrap_or(terminal.call_counts.len());
    terminal.call_counts.insert(at, [id, 1]);
    true
}

/// A range's `counts` added into the global groups' witnesses (`groups`,
/// the terminal range's groups from its first global one): BITWISE, DECODE,
/// KECCAK_RC and SHA256_K multiplicities. The tables' shapes do not move.
/// A range with SHA-256 calls when the terminal range built no SHA256_K: the
/// block's one SHA256_K table, of AIR `sha256_k.0` and range table index
/// `sha256_k.1`, joins the last global group ([`with_block_sha256_k`]
/// describes it the same way).
pub(super) fn add_global_counts<'a>(
    groups: &mut [CommitAssignment<'a>],
    counts: &Counts,
    sha256_k: Option<(AirRef<'a>, usize)>,
) -> Result<(), Error> {
    use crate::tables::{decode, keccak_rc, sha256_k as k};
    let compressions = |own: usize| {
        own.checked_add(counts.sha256)
            .filter(|&n| n <= crate::tables::cpu::MAX_CPU_ROWS as usize)
            .ok_or_else(|| invalid("invalid SHA256_K count"))
    };
    let mut found = [false; 3];
    let mut sha256_k_found = false;
    let mut narrow = false;
    for table in groups.iter_mut().flat_map(|group| &mut group.witness) {
        match (table.air.name(), &mut table.data) {
            (name, WitnessData::Trace(trace, _)) if family(name) == k::NAME => {
                let count = compressions(multiplicity(trace, 0, k::MU) as usize)?;
                let mut out = k::generate(count);
                if trace.narrow_main().is_some() {
                    out.pack_main_narrow();
                }
                *trace = out;
                sha256_k_found = true;
            }
            ("BITWISE", WitnessData::Bitwise(witness)) => {
                witness.add_range_counts(&counts.bitwise)?;
                found[0] = true;
            }
            ("DECODE", WitnessData::Trace(trace, _)) => {
                let rows = trace.num_rows();
                let own: Vec<_> = (0..rows)
                    .map(|row| multiplicity(trace, row, decode::cols::MU))
                    .collect();
                let mut sums = own;
                let mut previous = None;
                for &(row, count) in &counts.decode {
                    if previous.is_some_and(|previous| row <= previous) {
                        return Err(invalid("unordered DECODE count rows"));
                    }
                    previous = Some(row);
                    let slot = sums
                        .get_mut(row)
                        .ok_or_else(|| invalid("invalid DECODE row"))?;
                    *slot = slot
                        .checked_add(count)
                        .filter(|&n| n <= crate::tables::cpu::MAX_CPU_ROWS)
                        .ok_or_else(|| invalid("invalid DECODE count"))?;
                }
                // The fixed columns are the same ones the existing finish
                // built. The rows are written on the pool's threads: the
                // coordinator adds these counts on its way to Bind.
                let cols = decode::cols::NUM_COLUMNS;
                let mut data = crate::tables::types::zeroed_fe_vec(rows * cols);
                let old: &TraceTable<F, E> = trace;
                let fill = |(row, (cells, &count)): (usize, (&mut [_], &u64))| {
                    for (col, cell) in cells.iter_mut().enumerate() {
                        let value = if col == decode::cols::MU {
                            count
                        } else {
                            multiplicity(old, row, col)
                        };
                        *cell = crate::tables::types::FE::from(value);
                    }
                };
                #[cfg(feature = "parallel")]
                {
                    use rayon::prelude::*;
                    data.par_chunks_mut(cols)
                        .zip(sums.par_iter())
                        .enumerate()
                        .for_each(fill);
                }
                #[cfg(not(feature = "parallel"))]
                data.chunks_mut(cols).zip(&sums).enumerate().for_each(fill);
                let mut out = TraceTable::new_main(data, cols, 1);
                if trace.narrow_main().is_some() {
                    out.pack_main_narrow();
                }
                *trace = out;
                found[1] = true;
            }
            ("KECCAK_RC", WitnessData::Trace(trace, _)) => {
                let count = (multiplicity(trace, 0, keccak_rc::cols::MU) as usize)
                    .checked_add(counts.keccak)
                    .filter(|&n| n <= crate::tables::cpu::MAX_CPU_ROWS as usize)
                    .ok_or_else(|| invalid("invalid KECCAK_RC count"))?;
                let mut out = keccak_rc::generate_keccak_rc_trace();
                keccak_rc::update_multiplicities(&mut out, count);
                narrow = trace.narrow_main().is_some();
                if narrow {
                    out.pack_main_narrow();
                }
                *trace = out;
                found[2] = true;
            }
            ("HALT" | "REGISTER", _) => {}
            (name, _) if name.starts_with("PAGE") => {}
            (name, _) => return Err(invalid(&format!("unexpected range count table {name}"))),
        }
    }
    if found != [true; 3] {
        return Err(invalid("missing BITWISE, DECODE or KECCAK_RC count table"));
    }
    if !sha256_k_found && counts.sha256 > 0 {
        let (air, index) =
            sha256_k.ok_or_else(|| invalid("no SHA256_K table for a range's SHA-256 calls"))?;
        let group = groups
            .last_mut()
            .ok_or_else(|| invalid("no global group for SHA256_K"))?;
        let mut trace = k::generate(compressions(0)?);
        if narrow {
            trace.pack_main_narrow();
        }
        let table = WitnessTable::trace(Key::Air(index), air, SHA256_K_SHAPE, trace, true);
        let HandoutTable::Witness(table) = table else {
            unreachable!("a trace hands out a witness table");
        };
        group.witness.push(*table);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build<'a>(
    job: &Job<'_>,
    airs: &'a HostAirs,
    program: &Elf,
    elf: &[u8],
    input: &[u8],
    window: usize,
    opts: &ProofOptions,
    format: &BlockFormat,
    options: &BlockOptions,
) -> Result<Built<'a>, Error> {
    let Run::Range(built) = prove_streamed_on_host(
        program,
        elf,
        input,
        window,
        opts,
        format,
        options,
        &Deviations::default(),
        crate::block_whir::SlotPacking::Plan,
        Pass::Range(job),
        airs,
        &|_, _| {},
        None,
        &|_| {},
        &mut BlockStamps::default(),
    )?
    else {
        unreachable!("range builds return only their witness groups");
    };
    job.clock.mark("range-build-done");
    Ok(built)
}

pub(super) fn airs(
    job: &Job<'_>,
    window: usize,
    seed: [u8; 16],
    opts: &ProofOptions,
    format: &BlockFormat,
    options: &BlockOptions,
) -> HostAirs {
    let mut airs = HostAirs::new(opts, format, options);
    // A late start (`windows auto`) sets it when the cut is known, before the
    // range's first window: the CPU AIRs read it only when a chunk is laid out.
    if job.late().is_none() || job.first != usize::MAX {
        airs.stream.set_cpu_start(job.first * window);
    }
    airs.stream.trace_seed = Some(seed);
    airs.stream.hash_witness = false;
    airs
}

pub(super) fn seed() -> Result<[u8; 16], Error> {
    if math::env_word::switch_or("LAMBDA_VM_FIXED_TRACE_HASH", false) {
        Ok([0; 16])
    } else {
        wire::random().map_err(|e| Error::Prover(format!("cluster trace seed: {e}")))
    }
}

/// Return (range, local group index) in block order. Owner labels keep each range's groups
/// contiguous so the verifier's map reproduces the local indices. Index labels put all streamed
/// groups before all finish groups.
pub(super) fn order(metas: &[Metadata], by_owner: bool) -> Vec<(usize, usize)> {
    if by_owner {
        return metas
            .iter()
            .enumerate()
            .flat_map(|(id, m)| (0..m.groups.len()).map(move |k| (id, k)))
            .collect();
    }
    let windows = metas
        .iter()
        .enumerate()
        .flat_map(|(id, m)| (0..m.streamed).map(move |k| (id, k)));
    let finish = metas
        .iter()
        .enumerate()
        .flat_map(|(id, m)| (m.streamed..m.groups.len()).map(move |k| (id, k)));
    windows.chain(finish).collect()
}

/// [`pair_order`]'s answer: the stated groups' (owner, group) order and the pair's split.
type PairOrder = (
    Vec<(usize, usize)>,
    Option<crate::block_whir::slot_plan::Split>,
);

/// Route 2 pair: (range, local group index) in the statement's canonical order, and the split
/// record. Each range's groups are labelled as its packer labelled them (class from the group's
/// tables, owner 0 the prefix range and 1 the terminal, rank in close order:
/// [`crate::block_whir::slot_plan::OwnedLabeler`]); the groups are stated sorted by label, and the
/// split counts the terminal's groups of each class. The verifier's
/// [`crate::block_whir::slot_plan::split_labels`] over the stated groups gives back the same labels
/// (checked here).
fn pair_order(metas: &[Metadata], format: &BlockFormat) -> Result<PairOrder, Error> {
    use crate::block_whir::slot_plan;
    let cap = format.chain_config(&[]).format.stack;
    let mut labelled = Vec::new();
    for (owner, meta) in metas.iter().enumerate() {
        let mut labeler = slot_plan::OwnedLabeler::new(owner);
        for (k, group) in meta.groups.iter().enumerate() {
            let tables: Vec<(String, usize, usize)> = group
                .iter()
                .map(|&t| {
                    let (name, shape) = &meta.tables[t as usize];
                    (slot_plan::kind_of(name), shape.0, shape.1)
                })
                .collect();
            let shapes: Vec<(usize, usize)> = tables.iter().map(|t| (t.1, t.2)).collect();
            let polys = stark::multilinear_table::global_layout(&shapes, cap)
                .map_err(|e| invalid(&format!("route 2 pair: {e:?}")))?
                .num_polys();
            let kinds: Vec<(String, usize)> = tables.iter().map(|t| (t.0.clone(), t.2)).collect();
            let class = slot_plan::class_of(&kinds, polys);
            let label = labeler.label(class).map_err(|e| invalid(&e))?;
            labelled.push((label, (owner, k), class));
        }
    }
    labelled.sort_by_key(|&(label, ..)| label);
    let labels: Vec<usize> = labelled.iter().map(|&(label, ..)| label).collect();
    let split = slot_plan::split_of_labels(&labels).map_err(|e| invalid(&e))?;
    let classes: Vec<Option<char>> = labelled.iter().map(|&(.., class)| class).collect();
    if slot_plan::split_labels(&classes, split.as_ref()).map_err(|e| invalid(&e))? != labels {
        return Err(invalid(
            "route 2 pair: the stated groups' labels are not the packers'",
        ));
    }
    Ok((labelled.into_iter().map(|(_, at, _)| at).collect(), split))
}

/// Route 2 pair: each range's groups' places in the pair's plan, by range and then by the group's
/// index in its range ([`pair_order`]'s order).
pub(super) fn pair_places(
    metas: &[Metadata],
    format: &BlockFormat,
) -> Result<Vec<Vec<usize>>, Error> {
    let (order, _) = pair_order(metas, format)?;
    let mut places: Vec<Vec<usize>> = metas
        .iter()
        .map(|m| vec![usize::MAX; m.groups.len()])
        .collect();
    for (position, &(id, k)) in order.iter().enumerate() {
        *places
            .get_mut(id)
            .and_then(|range| range.get_mut(k))
            .ok_or_else(|| invalid("route 2 pair: a group past its range"))? = position;
    }
    if places.iter().flatten().any(|&p| p == usize::MAX) {
        return Err(invalid("route 2 pair: a range group with no place"));
    }
    Ok(places)
}

/// Sort LOCAL_BYTES tables by their groups' final block order ([`order`]). `check_local_groups`
/// pairs the j-th group with local sends to the j-th LOCAL_BYTES table. Range order would put
/// finish tables before some streamed groups under index labels.
fn local_bytes_in_block_order(
    metas: &[Metadata],
    order: &[(usize, usize)],
    locals: &mut VecDeque<(usize, usize, (usize, usize))>,
) -> Result<(), Error> {
    let mut place = BTreeMap::new();
    for (position, &(id, k)) in order.iter().enumerate() {
        for &table in &metas[id].groups[k] {
            place.insert((id, table as usize), position);
        }
    }
    let mut placed = locals
        .drain(..)
        .map(|local| {
            place
                .get(&(local.0, local.1))
                .map(|&position| (position, local))
                .ok_or_else(|| invalid("missing range table"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    placed.sort_by_key(|&(position, _)| position);
    locals.extend(placed.into_iter().map(|(_, local)| local));
    Ok(())
}

/// Range group `k`'s table descriptors as the plan states them: what the
/// coordinator checks an owner's receipt for that group against.
pub(super) fn descriptors(meta: &Metadata, k: usize) -> Vec<TableDescriptor> {
    meta.groups[k]
        .iter()
        .map(|&i| {
            let (name, shape) = &meta.tables[i as usize];
            TableDescriptor {
                key: Key::Air(i as usize),
                name: name.clone(),
                shape: *shape,
                records: [0; 32],
            }
        })
        .collect()
}

/// Aggregate call tables in increasing kind order. Each range lists only known nonempty kinds, with
/// counts matching that range's tables. The caller applies the verifier's caps to the combined list
/// through [`crate::call_tables::call_tables_of`].
pub(super) fn block_call_tables(metas: &[Metadata]) -> Result<Vec<[u64; 2]>, Error> {
    use crate::call_tables::CallTable;
    let mut sums = BTreeMap::<u64, u64>::new();
    for list in metas {
        let mut last = None;
        let mut stated = 0usize;
        for &[id, count] in &list.call_counts {
            let kind = CallTable::from_id(id)
                .ok_or_else(|| invalid(&format!("range call table kind {id} is unknown")))?;
            if last.is_some_and(|last| kind <= last) || count == 0 {
                return Err(invalid("range call tables out of order or empty"));
            }
            last = Some(kind);
            let listed = list
                .tables
                .iter()
                .filter(|(name, _)| family(name) == kind.name())
                .count();
            if listed as u64 != count {
                return Err(invalid(&format!(
                    "a range states {count} {} tables and lists {listed}",
                    kind.name()
                )));
            }
            stated += listed;
            let sum = sums.entry(id).or_default();
            *sum = sum
                .checked_add(count)
                .ok_or_else(|| invalid("range call table counts overflow"))?;
        }
        let listed = list
            .tables
            .iter()
            .filter(|(name, _)| {
                CallTable::ALL
                    .iter()
                    .any(|kind| family(name) == kind.name())
            })
            .count();
        if listed != stated {
            return Err(invalid(
                "a range lists call tables its call counts do not state",
            ));
        }
    }
    Ok(sums.into_iter().map(|(id, n)| [id, n]).collect())
}

/// The block's stated call-table list and the kinds with their counts
/// ([`block_calls`]).
pub(super) type BlockCalls = (Vec<[u64; 2]>, Vec<(crate::call_tables::CallTable, usize)>);

/// Apply the verifier's per-block table caps to the sum from [`block_call_tables`], before building
/// AIRs. Each range may be below the cap while the combined block exceeds it. Independently padded
/// range tables can exceed the single-process count, so such blocks can fall back to single-process
/// proving. A named limit: each range pads its own last table of a kind, so a run within `R − 1`
/// tables of a kind's cap (`R` ranges) is refused here, by name ("BN254 count is 65 — a block takes
/// at most 64"), while one machine proves it (and `fallback local` does). The executor's bn254 caps
/// are the one-machine ones. No EVM block comes near: 200 M gas of ecMul is about 33,000 calls (one
/// call table) and 129 step tables.
pub(super) fn block_calls(metas: &[Metadata]) -> Result<BlockCalls, Error> {
    let stated = block_call_tables(metas)?;
    let calls = crate::call_tables::call_tables_of(&stated)?;
    Ok((stated, calls))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn assemble(
    metas: &[Metadata],
    cuts: &[usize],
    window: usize,
    terminal: &Laid,
    elf: &[u8],
    program: &Elf,
    opts: &ProofOptions,
    format: &BlockFormat,
    by_owner: bool,
    pair: bool,
) -> Result<(Laid, Plan), Error> {
    if metas.len() != cuts.len() + 1 {
        return Err(invalid("missing range receipt"));
    }
    if pair && (metas.len() != 2 || by_owner) {
        return Err(invalid(
            "route 2 pair: two ranges, one statement with no map",
        ));
    }
    check_table_count(metas.iter().map(|list| list.tables.len()).sum())?;
    let last = metas.len() - 1;
    let actual_end = metas[last].end;
    if actual_end == 0 {
        return Err(invalid("missing terminal window"));
    }
    let terminal_window = (actual_end - 1) / window * window;
    let mut tables = BTreeMap::<&str, VecDeque<(usize, usize, (usize, usize))>>::new();
    let mut index = Vec::with_capacity(metas.len());
    for (id, list) in metas.iter().enumerate() {
        let cut = |window_id: usize| (window_id * window).min(terminal_window);
        let start = id.checked_sub(1).map_or(0, |previous| cut(cuts[previous]));
        let end = cuts.get(id).map_or(actual_end, |&bound| cut(bound));
        let empty = start == end;
        if (empty
            && (list.start != 0
                || list.end != 0
                || !list.tables.is_empty()
                || !list.groups.is_empty()))
            || (!empty && (list.start != start || list.end != end))
            || list.streamed > list.finish
            || list.finish > list.groups.len()
            || list.groups.len() > format.max_groups
            || (id != last && list.finish != list.groups.len())
        {
            return Err(invalid("range receipt does not cover its assigned cycles"));
        }
        let mut seen = vec![false; list.tables.len()];
        for group in &list.groups {
            if group.is_empty() {
                return Err(invalid("empty range group"));
            }
            for &table in group {
                let flag = seen
                    .get_mut(table as usize)
                    .ok_or_else(|| invalid("range table index out of bounds"))?;
                if std::mem::replace(flag, true) {
                    return Err(invalid("duplicate range table"));
                }
            }
        }
        if seen.iter().any(|flag| !flag) {
            return Err(invalid("missing range table"));
        }
        index.push(vec![0; list.tables.len()]);
        let mut cpu_rows = 0;
        for (i, (name, shape)) in list.tables.iter().enumerate() {
            if (id != last && global(name)) || shape.1 > BLOCK_MAX_TABLE_VARS || shape.0 == 0 {
                return Err(invalid("invalid range table descriptor"));
            }
            if family(name) == "CPU" {
                cpu_rows += 1usize << shape.1;
            }
            tables
                .entry(family(name))
                .or_default()
                .push_back((id, i, *shape));
        }
        if id != last && cpu_rows != end - start || id == last && cpu_rows < end - start {
            return Err(invalid("CPU table heights disagree with range boundaries"));
        }
    }
    // The block's call tables, each kind's summed over the ranges, read as
    // the verifier reads a statement's list before anything else is built
    // for the block ([`block_calls`]).
    let (call_tables, calls) = block_calls(metas)?;
    let n = |family: &str| tables.get(family).map_or(0, VecDeque::len);
    let table_counts = TableCounts {
        cpu: n("CPU"),
        lt: n("LT"),
        memw: n("MEMW"),
        memw_aligned: n("MEMW_A"),
        load: n("LOAD"),
        mul: n("MUL"),
        dvrm: n("DVRM"),
        shift: n("SHIFT"),
        branch: n("BRANCH"),
        memw_register: n("MEMW_R"),
        eq: n("EQ"),
        bytewise: n("BYTEWISE"),
        store: n("STORE"),
        cpu32: n("CPU32"),
        keccak: n("KECCAK_W"),
        keccak_rnd: n("KECCAK_RND"),
        ecsm: n("ECSM"),
        ecdas: n("ECDAS"),
        hint: n("HINT"),
        copy: n("COPY_W"),
        blake3: n("BLAKE3"),
        is_wh: n("IS_WH"),
        ecrec: n("ECREC") + n("ECREC_W"),
    };
    validate_block_counts(&table_counts)?;
    // A table named for a retired family is refused here, as the verifier
    // refuses its count.
    let fused = ["MEM_LOAD", "MEM_STORE"].map(n);
    fused_tables(fused.map(|n| n as u64))?;
    retired_tables(&table_counts)?;
    let words = crate::tables::word_cpu::WORD_TABLES.map(n);
    let page_configs = Traces::page_configs_from_elf_and_runtime(
        program,
        &terminal.runtime_page_ranges,
        terminal.num_private_input_pages,
        max_block_pages(metas[last].tables.len(), format),
    )?;
    let heights = tables["CPU"]
        .iter()
        .map(|&(_, _, (_, height))| 1 << height)
        .collect();
    let inputs = BlockAirInputs::new(opts, program, heights, &terminal.public_output)?;
    let mut airs = block_airs(
        program,
        opts,
        &table_counts,
        &inputs,
        format.keccak_rnd,
        format.ecdas,
    );
    airs.with_word_memory_at(opts, words, &page_configs, format.page_run_log2)?;
    // The call tables after the word tables, before LOCAL_BYTES, as the
    // verifier builds them.
    airs.with_call_tables(opts, &calls)?;
    let local_count = n("LOCAL_BYTES");
    airs.with_local_bytes(opts, local_count);
    let (order, split) = if pair {
        let (order, split) = pair_order(metas, format)?;
        (order, split)
    } else {
        (order(metas, by_owner), None)
    };
    if let Some(locals) = tables.get_mut("LOCAL_BYTES") {
        local_bytes_in_block_order(metas, &order, locals)?;
    }
    let refs = airs.air_refs();
    let mut shapes = Vec::with_capacity(refs.len());
    for (canonical, air) in refs.iter().enumerate() {
        let name = family(air.name());
        let Some((id, i, shape)) = tables.get_mut(name).and_then(VecDeque::pop_front) else {
            return Err(invalid("missing canonical range table"));
        };
        if air.trace_layout().0 != shape.0 {
            return Err(invalid("range table width disagrees with AIR"));
        }
        index[id][i] = canonical as u32;
        shapes.push(shape);
    }
    if tables.values().any(|family| !family.is_empty()) {
        return Err(invalid("unassigned range table"));
    }
    check_group_count(order.len(), format.max_groups)?;
    let mut plan = Plan {
        groups: Vec::with_capacity(order.len()),
        owners: Vec::with_capacity(order.len()),
        statement: Vec::new(),
        spanning_groups: 0,
        terminal_groups: 0,
    };
    let groups = order
        .into_iter()
        .map(|(id, k)| {
            plan.owners.push(id);
            plan.groups.push(descriptors(&metas[id], k));
            metas[id].groups[k]
                .iter()
                .map(|&i| index[id][i as usize])
                .collect()
        })
        .collect();
    let laid = Laid {
        table_names: Vec::new(),
        table_counts,
        fused_memory: fused.map(|n| n as u64),
        word_memory: words.map(|n| n as u64),
        runtime_page_ranges: terminal.runtime_page_ranges.clone(),
        num_private_input_pages: terminal.num_private_input_pages,
        public_output: terminal.public_output.clone(),
        call_tables,
        shapes,
        groups,
        prepared: Vec::new(),
        busy: 0.0,
        layout: LayoutStamps::default(),
        streamed_air: Vec::new(),
        split,
    };
    let heights = laid
        .shapes
        .iter()
        .map(|&(_, n)| n as u8)
        .collect::<Vec<_>>();
    plan.statement = block_statement_calls(
        laid.statement(&heights),
        &block_format_tag(format),
        elf,
        &format.chain_config(&laid.shapes),
    )
    .map_err(Error::Prover)?;
    Ok((laid, plan))
}

/// A group's witness tables made into committed tables on the pool's threads,
/// in the group's order.
pub(in crate::block_whir) fn materialize_all<'a>(
    witness: Vec<WitnessTable<'a>>,
) -> Result<Vec<CommittedTable<'a, F, E>>, Error> {
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        witness
            .into_par_iter()
            .map(WitnessTable::materialize)
            .collect()
    }
    #[cfg(not(feature = "parallel"))]
    witness.into_iter().map(WitnessTable::materialize).collect()
}

pub(in crate::block_whir) fn commit_many<'a>(
    groups: impl Iterator<Item = Result<(usize, CommitAssignment<'a>), Error>>,
    config: &ChainConfig,
    options: &BlockOptions,
    format: &BlockFormat,
) -> Result<Owned<'a>, Error> {
    let local = format.local_lookups().then(|| {
        multilinear_block::LocalPhaseA::new(local_bytes::LOCAL_BUSES.to_vec(), true, true)
    });
    let mut error = None;
    let groups = groups
        .map_while(|group| {
            let group = group.and_then(|(index, group)| {
                // A group comes with its tables made (the coordinator's global
                // groups, [`materialize_all`] beside its finish commits) or as
                // witness tables, made here.
                let mut tables = group.tables;
                tables.extend(materialize_all(group.witness)?);
                Ok((index, tables))
            });
            match group {
                Ok(group) => Some(group),
                Err(cause) => {
                    error = Some(cause);
                    None
                }
            }
        })
        .fuse();
    let committed = BlockCommitted::commit_replica_groups::<multilinear::whir_hash::WhirSponge>(
        groups,
        config,
        options.drop_levels,
        options.narrow,
        local,
    );
    if let Some(error) = error {
        return Err(error);
    }
    let committed = committed.map_err(|e| invalid(&format!("owner commits: {e:?}")))?;
    // Phase A of an owner's groups, summed, for the readout: whether its
    // commit chain waited for tables (the host) or committed back to back (the
    // card). `done@` is seconds since this owner's commit chain began.
    let stamps: Vec<_> = committed
        .iter()
        .flat_map(|(_, group)| group.stamps().iter())
        .collect();
    let sum =
        |f: fn(&multilinear_block::GroupStamps) -> f64| stamps.iter().map(|s| f(s)).sum::<f64>();
    let done = |pick: fn(f64, f64) -> f64| {
        stamps
            .iter()
            .map(|s| s.committed_at)
            .fold(None, |a: Option<f64>, t| Some(a.map_or(t, |a| pick(a, t))))
            .unwrap_or(0.0)
    };
    eprintln!(
        "BLOCK OWNER COMMITS: groups {} · wait for tables {:.3} · upload paid {:.3} · commit {:.3} · retire {:.3} (summed) · first done@{:.3} · last done@{:.3}",
        stamps.len(),
        sum(|s| s.wait_a),
        sum(|s| s.upload_paid),
        sum(|s| s.commit),
        sum(|s| s.retire),
        done(f64::min),
        done(f64::max),
    );
    Ok(committed)
}

pub(in crate::block_whir) fn commit<'a>(
    group: CommitAssignment<'a>,
    global_index: usize,
    config: &multilinear::whir_chain::ChainConfig,
    options: &BlockOptions,
    format: &BlockFormat,
) -> Result<Committed<'a>, Error> {
    // As [`commit_many`]: the tables already made, then the witness tables.
    let mut tables = group.tables;
    tables.extend(
        group
            .witness
            .into_iter()
            .map(WitnessTable::materialize)
            .collect::<Result<Vec<_>, _>>()?,
    );
    let local = format.local_lookups().then(|| {
        multilinear_block::LocalPhaseA::new(local_bytes::LOCAL_BUSES.to_vec(), false, false)
    });
    // A host build keeps every range's committed columns until the global
    // draw. Pack them here when there is no card to do that work.
    let narrow = match options.narrow {
        Narrowing::Card { .. } if !cfg!(feature = "cuda") => Narrowing::Host,
        narrow => narrow,
    };
    BlockCommitted::commit_replica_group::<multilinear::whir_hash::WhirSponge>(
        global_index,
        tables,
        config,
        options.drop_levels,
        narrow,
        local,
    )
    .map_err(|e| Error::Prover(format!("cluster range group {global_index}: {e:?}")))
}

/// An explicit cut list runs the same range builder in one process. With
/// in-process workers, the same list is built concurrently.
#[cfg(test)]
pub(in crate::block_whir) fn configured() -> Result<Option<Vec<usize>>, Error> {
    match std::env::var("LAMBDA_VM_CLUSTER_WINDOWS") {
        Ok(word) if word == "-" => Ok(Some(Vec::new())),
        Ok(word) => parse_cuts(&word).map(Some),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(e) => Err(invalid(&format!("LAMBDA_VM_CLUSTER_WINDOWS: {e}"))),
    }
}

/// ★ Design B change U on two cards, the corpus census: the range statement and leaf owners a
/// range attempt over `cuts` assembles ([`prove_local`]'s ranges built and described, then
/// [`assemble`] by owner), with nothing committed or proved. The statement is a function of the
/// ranges' table shapes and groups alone (no root), so it is the one the coordinator's attempt
/// over the same cuts publishes.
#[allow(clippy::too_many_arguments)]
pub(in crate::block_whir) fn statement_local(
    cuts: &[usize],
    program: &Elf,
    elf: &[u8],
    input: &[u8],
    window: usize,
    opts: &ProofOptions,
    format: &BlockFormat,
    options: &BlockOptions,
) -> Result<
    (
        OwnedBlockStatement,
        crate::lfm::cluster_levels::LeafOwners,
        u64,
    ),
    Error,
> {
    validate_cuts(cuts, window, options.max_rows.cpu)?;
    let seed = seed()?;
    let jobs: Vec<_> = (0..=cuts.len())
        .map(|id| Job::new(cuts, id, None))
        .collect();
    let airs: Vec<_> = jobs
        .iter()
        .map(|job| airs(job, window, seed, opts, format, options))
        .collect();
    checked_base_only(&format.zf.base)?;
    let mut built: Vec<_> = jobs
        .iter()
        .zip(&airs)
        .map(|(job, airs)| {
            build(
                job, airs, program, elf, input, window, opts, format, options,
            )
        })
        .collect::<Result<_, _>>()?;
    let mut metas = Vec::with_capacity(built.len());
    let mut counts = Vec::new();
    for (id, (range, job)) in built.iter_mut().zip(&jobs).enumerate() {
        let (meta, owned_counts) = range.describe(job)?;
        if !job.terminal() {
            sha256_count_agrees(id, states_sha256_calls(&meta), &owned_counts)?;
        }
        metas.push(meta);
        if !owned_counts.bitwise.is_empty() {
            counts.push(owned_counts);
        }
    }
    if let Some((terminal, earlier)) = metas.split_last_mut() {
        with_block_sha256_k(terminal, earlier);
    }
    let sha256_k = airs
        .last()
        .ok_or_else(|| invalid("missing terminal range"))?
        .sha256_k_air(opts)?;
    let terminal = built
        .last_mut()
        .ok_or_else(|| invalid("missing terminal range"))?;
    for counts in &counts {
        terminal.add_counts(counts, Some(sha256_k))?;
    }
    let (laid, plan) = assemble(
        &metas,
        cuts,
        window,
        &terminal.laid,
        elf,
        program,
        opts,
        format,
        true,
        false,
    )?;
    let cycles = metas[cuts.len()].end as u64;
    let owners = crate::lfm::cluster_levels::LeafMap::from_owners(&plan.owners, cuts.len() + 1)
        .map_err(|e| invalid(&e))?;
    let heights = laid
        .shapes
        .iter()
        .map(|&(_, n)| n as u8)
        .collect::<Vec<_>>();
    let statement = laid.statement(&heights).to_owned();
    Ok((statement, owners, cycles))
}

#[allow(clippy::too_many_arguments)]
pub(in crate::block_whir) fn prove_local(
    cuts: &[usize],
    workers: Option<multilinear_block::InprocWorkers>,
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
    cluster_map: Option<&mut crate::lfm::cluster_levels::LeafOwners>,
    clock: Clock,
) -> Result<BlockWhirProof, Error> {
    validate_cuts(cuts, window, options.max_rows.cpu)?;
    if cluster_map.is_some() && workers.is_some() {
        // In-process workers check each group under its index.
        return Err(invalid("range levels take no in-process workers"));
    }
    let start = Instant::now();
    set_up_card();
    let seed = seed()?;
    let jobs: Vec<_> = (0..=cuts.len())
        .map(|id| {
            let lane = if id == cuts.len() {
                clock
            } else {
                clock.for_worker(id)
            };
            Job::new(cuts, id, None).with_clock(lane)
        })
        .collect();
    let airs: Vec<_> = jobs
        .iter()
        .map(|job| airs(job, window, seed, opts, format, options))
        .collect();
    checked_base_only(&format.zf.base)?;
    let build_one = |job: &Job<'_>, airs| {
        job.clock.mark("reference-range-start");
        build(
            job, airs, program, elf, input, window, opts, format, options,
        )
    };
    let mut built: Vec<_> = if workers.is_some() {
        std::thread::scope(|scope| {
            jobs.iter()
                .zip(&airs)
                .map(|(job, airs)| {
                    let build_one = &build_one;
                    scope.spawn(move || build_one(job, airs))
                })
                .collect::<Vec<_>>()
                .into_iter()
                .map(|handle| {
                    handle
                        .join()
                        .map_err(|_| invalid("range builder panicked"))?
                })
                .collect::<Result<_, _>>()
        })?
    } else {
        jobs.iter()
            .zip(&airs)
            .map(|(job, airs)| build_one(job, airs))
            .collect::<Result<_, _>>()?
    };
    #[cfg(all(test, feature = "test-security"))]
    if let Some(tamper) = ECREC_TAMPER.with(std::cell::Cell::get) {
        tamper_ecrec(&mut built, tamper);
    }
    let mut metas = Vec::with_capacity(built.len());
    let mut counts = Vec::new();
    for (id, (range, job)) in built.iter_mut().zip(&jobs).enumerate() {
        let (meta, owned_counts) = range.describe(job)?;
        #[cfg(all(test, feature = "test-security"))]
        let owned_counts = sha256_count_over(id, owned_counts);
        if !job.terminal() {
            sha256_count_agrees(id, states_sha256_calls(&meta), &owned_counts)?;
        }
        metas.push(meta);
        if !owned_counts.bitwise.is_empty() {
            counts.push(owned_counts);
        }
    }
    // The block's one SHA256_K table: the terminal range's own, or one it
    // takes for an earlier range's SHA-256 calls.
    if let Some((terminal, earlier)) = metas.split_last_mut() {
        with_block_sha256_k(terminal, earlier);
    }
    let sha256_k = airs
        .last()
        .ok_or_else(|| invalid("missing terminal range"))?
        .sha256_k_air(opts)?;
    let terminal = built
        .last_mut()
        .ok_or_else(|| invalid("missing terminal range"))?;
    for counts in &counts {
        terminal.add_counts(counts, Some(sha256_k))?;
    }
    // Range levels (a map asked for) label each group by owner, as the TCP
    // owners do; the base alone takes its host verifier's labels.
    let by_owner = cluster_map.is_some();
    let (laid, plan) = assemble(
        &metas,
        cuts,
        window,
        &terminal.laid,
        elf,
        program,
        opts,
        format,
        by_owner,
        false,
    )?;
    stamps.executor.cycles = metas[cuts.len()].end as u64;
    let verify_base = !by_owner;
    let labels = match cluster_map {
        Some(map) => {
            *map = crate::lfm::cluster_levels::LeafMap::from_owners(&plan.owners, cuts.len() + 1)
                .map_err(|e| invalid(&e))?;
            // Rebuild commitment labels from the range map in verifier order.
            Some(
                crate::lfm::whir_block::range_labels(map.0.as_ref(), plan.owners.len())
                    .map_err(|e| invalid(&e))?,
            )
        }
        // Without a map the sole leaf is the host verifier's block: its labels are that
        // verifier's, from the admitted frame below (route-2 admission, class and rank).
        None => None,
    };
    let mut pending: Vec<_> = built
        .into_iter()
        .map(|b| b.groups.into_iter().map(Some).collect::<Vec<_>>())
        .collect();
    let heights = laid
        .shapes
        .iter()
        .map(|&(_, n)| n as u8)
        .collect::<Vec<_>>();
    let statement = laid.statement(&heights);
    let frame = block_frame_laps(
        statement,
        BlockProgram::loaded(elf, program),
        opts,
        format,
        None,
    )?;
    crate::block_whir::checked_base(&format.zf.base)?;
    // The host block verifier's labels: route-2 admission's (class and rank) under the slot groups,
    // else each group's place.
    let block_labels = || -> Result<Vec<usize>, _> {
        if crate::block_whir::ROUTE2_SLOT_GROUPS {
            crate::block_whir::slot_plan::route2_admit(&frame, format).map_err(|e| invalid(&e))
        } else {
            Ok((0..plan.owners.len()).collect())
        }
    };
    let labels = match labels {
        Some(labels) => labels,
        None => block_labels()?,
    };
    #[cfg(all(test, feature = "test-security"))]
    let labels = match LABEL_FAULT.with(std::cell::Cell::get) {
        // A base the default block verifier reads: that verifier's labels, whatever the map.
        Some(LabelFault::ByPlace) => block_labels()?,
        Some(fault) => fault.apply(&labels, &plan.owners),
        None => labels,
    };
    {
        let mut parts = Vec::with_capacity(laid.groups.len());
        for (index, (id, k)) in order(&metas, by_owner).into_iter().enumerate() {
            let group = pending[id][k]
                .take()
                .ok_or_else(|| invalid("duplicate group index"))?;
            parts.push(Some(commit(
                group,
                labels[index],
                &frame.config,
                options,
                format,
            )?));
        }
        clock.mark("final-commits-done");
        let mut block = BlockCommitted::assemble_replica_groups(parts)
            .map_err(|e| invalid(&format!("{e:?}")))?;
        let prepared = commit_groups_on_host(
            group_stacks(
                prepared_tables(&frame.airs, &frame.page_configs, format)?,
                &laid.groups,
            )?,
            &frame.config,
        )?;
        let roots = prepared_roots(&prepared);
        clock.mark("prepared-roots-done");
        let borrowed: Vec<Vec<&Mle<F>>> = prepared
            .iter()
            .map(|p| multilinear::stacking::borrow(&p.columns))
            .collect();
        let openings: Vec<_> = prepared
            .iter()
            .zip(&borrowed)
            .map(|(p, columns)| multilinear_block::BlockPrepared {
                joint_prefix: false,
                card: 0,
                group: p.group,
                tables: p.tables.clone(),
                commitment: (&p.commitment).into(),
                columns,
                packed: None,
            })
            .collect();
        stamps.phase_a = start.elapsed().as_secs_f64();
        stamps.tables = laid.shapes.len();
        let started = Instant::now();
        let mut transcript = multilinear::whir_hash::whir_sponge();
        if let Some(workers) = workers {
            let refs = frame.airs.air_refs();
            let fixed = cluster_preprocessed(&laid.groups, |i| refs.get(i).copied())?;
            block.set_inproc_owners(workers, plan.statement, fixed, Some(plan.owners));
        } else {
            for bytes in plan.statement {
                transcript.append_bytes(&bytes);
            }
        }
        on_statement(statement, &roots);
        clock.mark("base-openings-start");
        let opening_marks = (!verify_base).then(|| {
            laid.groups
                .iter()
                .map(|_| OnceLock::new())
                .collect::<Vec<_>>()
        });
        let order: Vec<_> = (0..laid.groups.len()).collect();
        let (proof, argues, prepared, groups, commit_ood, local) =
            multilinear_block::block_prove_in_order::<_, _, _>(
                block,
                &frame.config,
                &mut transcript,
                &openings,
                &[],
                &|g| g,
                &Default::default(),
                &|group| {
                    if let Some(marks) = &opening_marks
                        && let Some(stamp) = clock.sample()
                    {
                        let _ = marks[group.group].set(stamp);
                    }
                    on_group(group);
                },
                &order,
                None,
            )
            .map_err(|e| invalid(&format!("{e:?}")))?;
        // The reference can pipeline base groups. Use the prover's own
        // per-group spans and the wall stamp from the opening callback.
        if let Some(marks) = opening_marks {
            for (group, (stamp, timing)) in marks.into_iter().zip(&groups).enumerate() {
                if let Some(stamp) = stamp.into_inner() {
                    clock.opened_at(group, stamp, timing.end_b - timing.start_b);
                }
            }
        }
        clock.mark("base-openings-end");
        stamps.phase_b = started.elapsed().as_secs_f64();
        stamps.groups = groups;
        let proof = BlockWhirProof {
            proof,
            table_num_vars: heights,
            runtime_page_ranges: laid.runtime_page_ranges,
            table_counts: laid.table_counts,
            public_output: laid.public_output,
            num_private_input_pages: laid.num_private_input_pages,
            groups: laid.groups,
            prepared,
            argues,
            commit_ood,
            fused_memory: laid.fused_memory,
            word_memory: laid.word_memory,
            call_tables: laid.call_tables,
            local,
            split: None,
        };
        if !verify_base {
            return Ok(proof);
        }
        verify_cluster_base(&proof, elf, opts, format)?;
        Ok(proof)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use stark::proof::options::BaseFormat;

    // test_commit_4 runs 18 cycles: windows of four cycles, the fifth holds
    // the halt.
    const WINDOW: usize = 4;

    /// A refusal's expected reason and the alteration that should cause it.
    type Case<'a, T> = (&'static str, &'a dyn Fn(&mut T));

    struct Fixture {
        elf: Vec<u8>,
        program: Elf,
        opts: ProofOptions,
        format: BlockFormat,
        options: BlockOptions,
    }

    fn fixture() -> Fixture {
        fixture_of("test_commit_4")
    }

    fn fixture_of(program: &str) -> Fixture {
        let elf = crate::test_utils::asm_elf_bytes(program);
        let program = Elf::load(&elf).unwrap();
        let mut options = crate::tests::block_whir_b3_tests::options(3);
        options.keccak_rnd_rows_log2 = 3;
        options.window_log2 = Some(WINDOW.ilog2() as usize);
        options.max_rows.cpu = 2 * WINDOW;
        options.drop_streamed_ops = true;
        Fixture {
            elf,
            program,
            opts: ProofOptions::default_test_options(),
            format: crate::tests::block_whir_b3_tests::many_groups(BaseFormat::B3_WHIR),
            options,
        }
    }

    impl Fixture {
        fn airs(&self, jobs: &[Job<'_>]) -> Vec<HostAirs> {
            jobs.iter()
                .map(|job| {
                    airs(
                        job,
                        1 << self.options.window_log2.unwrap(),
                        [0; 16],
                        &self.opts,
                        &self.format,
                        &self.options,
                    )
                })
                .collect()
        }

        fn build<'a>(&self, job: &Job<'_>, airs: &'a HostAirs) -> Built<'a> {
            build(
                job,
                airs,
                &self.program,
                &self.elf,
                &[],
                1 << self.options.window_log2.unwrap(),
                &self.opts,
                &self.format,
                &self.options,
            )
            .expect("an honest range builds")
        }

        /// Every range's receipt and counts, and the terminal range's layout.
        fn receipts(&self, cuts: &[usize]) -> (Vec<Metadata>, Vec<Counts>, Laid) {
            let jobs: Vec<_> = (0..=cuts.len())
                .map(|id| Job::new(cuts, id, None))
                .collect();
            let airs = self.airs(&jobs);
            let mut metas = Vec::new();
            let mut counts = Vec::new();
            let mut terminal = None;
            for (job, airs) in jobs.iter().zip(&airs) {
                let mut built = self.build(job, airs);
                let (meta, own) = built.describe(job).unwrap();
                metas.push(meta);
                if job.terminal() {
                    terminal = Some(built.laid);
                } else if !own.bitwise.is_empty() {
                    counts.push(own);
                }
            }
            (metas, counts, terminal.unwrap())
        }

        fn assemble(
            &self,
            metas: &[Metadata],
            cuts: &[usize],
            terminal: &Laid,
            format: &BlockFormat,
        ) -> Result<(), String> {
            // Every refusal below holds under either label form: the
            // receipts' checks come before the group order.
            let by_index = assemble(
                metas,
                cuts,
                1 << self.options.window_log2.unwrap(),
                terminal,
                &self.elf,
                &self.program,
                &self.opts,
                format,
                false,
                false,
            )
            .map(drop)
            .map_err(|e| e.to_string());
            let by_owner = assemble(
                metas,
                cuts,
                1 << self.options.window_log2.unwrap(),
                terminal,
                &self.elf,
                &self.program,
                &self.opts,
                format,
                true,
                false,
            )
            .map(drop)
            .map_err(|e| e.to_string());
            assert_eq!(
                by_index, by_owner,
                "the same verdict under either label form"
            );
            by_index
        }

        /// A fresh terminal range of `cuts`, refusing or accepting `counts`.
        fn add_counts(
            &self,
            cuts: &[usize],
            counts: &[Counts],
            alter: impl FnOnce(&mut Built<'_>),
        ) -> Result<(), String> {
            let job = Job::new(cuts, cuts.len(), None);
            let airs = self.airs(std::slice::from_ref(&job));
            let mut built = self.build(&job, &airs[0]);
            alter(&mut built);
            counts
                .iter()
                .try_for_each(|counts| built.add_counts(counts, None))
                .map_err(|e| e.to_string())
        }
    }

    fn refused(result: Result<(), String>, reason: &str) {
        let error = result.expect_err(reason);
        assert!(error.contains(reason), "expected {reason:?}, got {error:?}");
    }

    /// Two ranges whose LOCAL_BYTES tables close a streamed and a finish
    /// group each: labelled by index the block takes both streamed groups
    /// first, so range 0's finish table comes after range 1's streamed one,
    /// and the canonical LOCAL_BYTES order follows the groups, not the
    /// ranges. Labelled by owner each range's groups are one run, in range
    /// order. A table in no group is refused.
    ///
    /// Mutation: the sort dropped and the ranges' order is kept.
    #[test]
    fn local_bytes_tables_take_the_blocks_group_order() {
        let meta = |groups: Vec<Vec<u32>>| Metadata {
            start: 0,
            end: 0,
            tables: Vec::new(),
            groups,
            streamed: 1,
            finish: 2,
            call_counts: Vec::new(),
        };
        // Range 0: CPU 0 + LOCAL 1 streamed, ECDAS 2 + LOCAL 3 at the
        // finish; range 1 the same.
        let metas = [
            meta(vec![vec![0, 1], vec![2, 3]]),
            meta(vec![vec![0, 1], vec![2, 3]]),
        ];
        let shape = (3, 16);
        let all = || -> VecDeque<_> {
            [(0, 1, shape), (1, 3, shape), (0, 3, shape), (1, 1, shape)]
                .into_iter()
                .collect()
        };
        let groups = order(&metas, false);
        assert_eq!(groups, [(0, 0), (1, 0), (0, 1), (1, 1)]);
        let mut locals = all();
        local_bytes_in_block_order(&metas, &groups, &mut locals).unwrap();
        assert_eq!(
            locals.iter().map(|&(id, i, _)| (id, i)).collect::<Vec<_>>(),
            [(0, 1), (1, 1), (0, 3), (1, 3)]
        );
        let groups = order(&metas, true);
        assert_eq!(groups, [(0, 0), (0, 1), (1, 0), (1, 1)]);
        let mut locals = all();
        local_bytes_in_block_order(&metas, &groups, &mut locals).unwrap();
        assert_eq!(
            locals.iter().map(|&(id, i, _)| (id, i)).collect::<Vec<_>>(),
            [(0, 1), (0, 3), (1, 1), (1, 3)]
        );
        // One range: its own order, unchanged, under either form.
        let one = [meta(vec![vec![0, 1], vec![2, 3]])];
        for by_owner in [false, true] {
            assert_eq!(order(&one, by_owner), [(0, 0), (0, 1)]);
            let mut locals: VecDeque<_> = [(0, 3, shape), (0, 1, shape)].into_iter().collect();
            local_bytes_in_block_order(&one, &order(&one, by_owner), &mut locals).unwrap();
            assert_eq!(
                locals.iter().map(|&(id, i, _)| (id, i)).collect::<Vec<_>>(),
                [(0, 1), (0, 3)]
            );
        }
        let mut stray: VecDeque<_> = [(0, 5, shape)].into_iter().collect();
        refused(
            local_bytes_in_block_order(&one, &order(&one, false), &mut stray)
                .map_err(|e| e.to_string()),
            "missing range table",
        );
    }

    /// ★ keccak256_calls_in_two_ranges (three keccak256 calls, one
    /// permutation each, at cycles 5, 20 and 25) cut at cycle 16 with windows
    /// of 8 cycles, under the cluster's BLAKE3 format, whose KECCAK_RND tables
    /// send their byte lookups to their group's own LOCAL_BYTES table, with
    /// the word memory format, and with KECCAK_RND's 32-row tables handed out
    /// during the windows: range 0's one call (24 rows) fills no table, so its
    /// KECCAK_RND table and LOCAL_BYTES close a finish group; range 1's two
    /// calls fill one, which closes a streamed group. The block takes range
    /// 1's streamed groups before range 0's finish groups, so the assembled
    /// statement numbers the LOCAL_BYTES tables in that order, and the
    /// verifier's own frame (its group rule among its checks) accepts it.
    /// (The word format's keccak256 makes no IS_WH table.)
    ///
    /// Mutation: the LOCAL_BYTES tables left in range order in `assemble`
    /// (the sort's call removed) and the frame refuses the statement ("group
    /// N ends with LOCAL_BYTES table M, not M − 1").
    #[test]
    fn local_bytes_tables_of_two_ranges_meet_the_verifiers_group_rule() {
        let mut f = fixture_of("keccak256_calls_in_two_ranges");
        f.format = crate::block_whir::BlockFormat::DEFAULT;
        assert!(
            f.format.local_lookups(),
            "the cluster format's local lookups"
        );
        f.opts = crate::lfm::proof::block_base_options_under(&f.format.zf);
        let window = 8;
        f.options.window_log2 = Some(3);
        f.options.max_rows.cpu = 2 * window;
        f.options.layout_workers = 2;
        f.options.keccak_rnd_rows_log2 = 5;
        f.options.finish_keccak_rnd_chunks = true;
        let cuts = [16 / window];
        // KECCAK_RND's tables handed out during the windows, every other
        // build setting unset.
        let mut settings = vec![None; super::super::tcp::BUILD_SETTINGS.len()];
        let stream = super::super::tcp::BUILD_SETTINGS
            .iter()
            .position(|&name| name == "LAMBDA_VM_STREAM_KECCAK_RND")
            .expect("a build setting");
        settings[stream] = Some("1".to_string());
        let (metas, _, terminal) =
            super::super::tcp::with_settings(Some(settings.into()), || f.receipts(&cuts));
        // Where each range's LOCAL_BYTES tables sit: (range, group, streamed).
        let locals: Vec<(usize, usize, bool)> = metas
            .iter()
            .enumerate()
            .flat_map(|(id, meta)| {
                meta.groups
                    .iter()
                    .enumerate()
                    .filter_map(move |(k, group)| {
                        group
                            .iter()
                            .any(|&i| family(&meta.tables[i as usize].0) == "LOCAL_BYTES")
                            .then_some((id, k, k < meta.streamed))
                    })
            })
            .collect();
        assert!(
            locals.iter().any(|&(id, _, streamed)| id == 0 && !streamed),
            "range 0 closes a finish group with LOCAL_BYTES: {locals:?}"
        );
        assert!(
            locals.iter().any(|&(id, _, streamed)| id == 1 && streamed),
            "range 1 closes a streamed group with LOCAL_BYTES: {locals:?}"
        );
        for by_owner in [false, true] {
            let (laid, _) = assemble(
                &metas, &cuts, window, &terminal, &f.elf, &f.program, &f.opts, &f.format, by_owner,
                false,
            )
            .expect("honest receipts assemble");
            let heights: Vec<u8> = laid.shapes.iter().map(|&(_, n)| n as u8).collect();
            crate::block_whir::block_frame(laid.statement(&heights), &f.elf, &f.opts, &f.format)
                .expect("the verifier's frame accepts the assembled statement");
        }
    }

    /// A range with finish groups and no streamed group keeps its range's
    /// place in the map under the owner order, which numbers the owners with
    /// groups in range order. Under the index order (every range's streamed
    /// groups first, a base-only order no map is made of) the range after it,
    /// which streams, comes first and the owners interleave: no map.
    #[test]
    fn owner_order_numbers_a_range_without_streamed_groups_by_its_range() {
        let meta = |streamed| Metadata {
            start: 0,
            end: 0,
            tables: Vec::new(),
            groups: vec![vec![0], vec![1]],
            streamed,
            finish: 2,
            call_counts: Vec::new(),
        };
        let metas = [meta(0), meta(1)];
        let owners = |by_owner| -> Vec<_> {
            order(&metas, by_owner)
                .into_iter()
                .map(|(id, _)| id)
                .collect()
        };
        let map = |owners: &[usize]| crate::lfm::cluster_levels::LeafMap::from_owners(owners, 2);
        assert_eq!(map(&owners(true)).unwrap().1, [0, 1]);
        assert_eq!(owners(false), [1, 0, 0, 1], "by index, range 1 comes first");
        assert!(map(&owners(false)).is_err());
    }

    /// The block's call tables are each kind's sum over its ranges, in
    /// increasing order of id; a range whose counts disagree with the call
    /// tables it lists is refused.
    ///
    /// Mutation: the sum replaced by the last range's count, or the listed
    /// tables left unchecked.
    #[test]
    fn the_block_states_each_call_kind_summed_over_its_ranges() {
        use crate::call_tables::CallTable;
        let meta = |tables: &[&str], call_counts: Vec<[u64; 2]>| Metadata {
            start: 0,
            end: 0,
            tables: tables
                .iter()
                .map(|name| (name.to_string(), (1, 4)))
                .collect(),
            groups: Vec::new(),
            streamed: 0,
            finish: 0,
            call_counts,
        };
        let sha = CallTable::Sha256.id();
        let arith = CallTable::Arith256.id();
        let fp = CallTable::Fp254.id();
        let metas = [
            meta(
                &["CPU[0]", "SHA256[0]", "SHA256[1]", "ARITH256[0]"],
                vec![[sha, 2], [arith, 1]],
            ),
            meta(&["CPU[0]"], Vec::new()),
            meta(
                &["CPU[0]", "SHA256[0]", "FP254[0]"],
                vec![[sha, 1], [fp, 1]],
            ),
        ];
        assert_eq!(
            block_call_tables(&metas).unwrap(),
            vec![[sha, 3], [arith, 1], [fp, 1]]
        );
        assert_eq!(
            block_call_tables(&[meta(&["CPU[0]"], Vec::new())]).unwrap(),
            Vec::<[u64; 2]>::new()
        );
        let refused = |metas: &[Metadata], why: &str| {
            let error = block_call_tables(metas).unwrap_err().to_string();
            assert!(error.contains(why), "{error}");
        };
        // A count that is not the tables listed, either way.
        refused(
            &[meta(&["SHA256[0]"], vec![[sha, 2]])],
            "states 2 SHA256 tables and lists 1",
        );
        refused(
            &[meta(&["SHA256[0]", "SHA256[1]"], vec![[sha, 1]])],
            "states 1 SHA256 tables and lists 2",
        );
        // A listed call table no count states.
        refused(
            &[meta(&["SHA256[0]", "ARITH256[0]"], vec![[sha, 1]])],
            "do not state",
        );
        // Out of order, a kind stated with no table, an unknown kind.
        refused(
            &[meta(
                &["SHA256[0]", "ARITH256[0]"],
                vec![[arith, 1], [sha, 1]],
            )],
            "out of order",
        );
        refused(&[meta(&[], vec![[sha, 0]])], "out of order or empty");
        refused(&[meta(&[], vec![[99, 1]])], "kind 99 is unknown");
    }

    /// ★ A worker's description listing SHA256_K (the terminal range holds
    /// the block's one) never passes the block's budget check, the
    /// verifier's reading of the summed list: beside the one the terminal
    /// takes for the worker's SHA-256 calls, or beside the terminal's own,
    /// the block states two, over the cap of one; with no SHA-256 call in the
    /// block, SHA256_K breaks its relation to SHA256. Control: the terminal's
    /// one SHA256_K for the worker's calls passes.
    #[test]
    fn a_worker_held_sha256_k_is_refused_by_the_blocks_budget() {
        use crate::call_tables::CallTable;
        let meta = |tables: &[&str], call_counts: Vec<[u64; 2]>| Metadata {
            start: 0,
            end: 0,
            tables: tables
                .iter()
                .map(|name| (name.to_string(), (1, 4)))
                .collect(),
            groups: vec![(0..tables.len() as u32).collect()],
            streamed: 0,
            finish: 0,
            call_counts,
        };
        let sha = CallTable::Sha256.id();
        let k = CallTable::Sha256K.id();
        let k_table = format!("{}[0]", crate::tables::sha256_k::NAME);
        let checked = |mut metas: Vec<Metadata>| {
            if let Some((terminal, earlier)) = metas.split_last_mut() {
                with_block_sha256_k(terminal, earlier);
            }
            block_calls(&metas)
                .map(|(stated, _)| stated)
                .map_err(|e| e.to_string())
        };
        assert_eq!(
            checked(vec![
                meta(&["CPU[0]", "SHA256[0]"], vec![[sha, 1]]),
                meta(&["CPU[0]"], Vec::new()),
            ]),
            Ok(vec![[sha, 1], [k, 1]]),
            "the terminal's one SHA256_K"
        );
        let refused = |metas: Vec<Metadata>, why: &str| {
            let error = checked(metas).unwrap_err();
            assert!(error.contains(why), "{error}");
        };
        // The worker states its SHA-256 calls: the terminal takes one too.
        refused(
            vec![
                meta(&["CPU[0]", "SHA256[0]", &k_table], vec![[sha, 1], [k, 1]]),
                meta(&["CPU[0]"], Vec::new()),
            ],
            "SHA256_K count is 2",
        );
        // Beside the terminal's own.
        refused(
            vec![
                meta(&["CPU[0]", &k_table], vec![[k, 1]]),
                meta(&["CPU[0]", "SHA256[0]", &k_table], vec![[sha, 1], [k, 1]]),
            ],
            "SHA256_K count is 2",
        );
        // No SHA-256 call in the block.
        refused(
            vec![
                meta(&["CPU[0]", &k_table], vec![[k, 1]]),
                meta(&["CPU[0]"], Vec::new()),
            ],
            "SHA256_K holds 0 tables when SHA256 holds none, not 1",
        );
    }

    /// ★ A range's leaf, known from its own run before it forms a group: a
    /// worker's is its index; the last range's counts the ranges whose first
    /// window starts before its own first owned window, so when the block
    /// ends before a cut the ranges past the end (no window, no group) take
    /// no leaf. These are the ranges `assemble` keeps (start before end, its
    /// own rule restated here), which the map numbers in range order. A range
    /// has no label before its first window, and none by owner when it is
    /// labelled by index.
    #[test]
    fn an_owner_leaf_counts_the_earlier_ranges_that_own_a_window() {
        let cuts = [2, 4, 6];
        let window = 4;
        let job = |id: usize| Job::new(&cuts, id, None).with_owner_labels(&cuts, window);
        for id in 0..3 {
            let job = job(id);
            assert!(job.owner_leaf().is_err(), "no window yet");
            let first = first_window(&cuts, id) * window;
            job.note_window(first, first + window);
            assert_eq!(job.owner_leaf().unwrap(), id);
            assert_eq!(
                job.owner_label(5).unwrap(),
                multilinear_block::group_label(id, 5).unwrap()
            );
        }
        // `windows auto`'s last range, its start and every earlier cut placed
        // by its count pass: the earlier ranges come from the placed cuts, set
        // with its own, the same leaf as a fixed list's, also when the block
        // ends before its cut (the cuts past the block's end).
        let auto = || {
            let late = LateCut::new(Instant::now());
            late.set_placed(&cuts, cuts[2]);
            Job::last_late(3, late).with_owner_labels(&[], window)
        };
        for halt in 0..9 {
            let terminal = halt * window;
            let cut = |w: usize| (w * window).min(terminal);
            let kept = (0..3usize)
                .filter(|&i| i.checked_sub(1).map_or(0, |p| cut(cuts[p])) < cut(cuts[i]))
                .count();
            for (name, last) in [("fixed", job(3)), ("auto", auto())] {
                let start = halt.min(cuts[2]) * window;
                last.note_window(start, start + 1);
                assert_eq!(
                    last.owner_leaf().unwrap(),
                    kept,
                    "{name}: halted in window {halt}"
                );
            }
        }
        // An automatic last range whose cut came without the cuts placed
        // before it has no label.
        let late = LateCut::new(Instant::now());
        late.set(Ok(cuts[2]));
        let bare = Job::last_late(3, late).with_owner_labels(&[], window);
        bare.note_window(cuts[2] * window, cuts[2] * window + 1);
        assert!(bare.owner_leaf().is_err(), "no placed cuts");
        assert!(
            Job::new(&cuts, 1, None).owner_leaf().is_err(),
            "labelled by index"
        );
        // What the count assumes, refused before any label: a worker whose
        // first owned window is not its cut's, a last range past its cut.
        let off = job(1);
        let start = (first_window(&cuts, 1) + 1) * window;
        off.note_window(start, start + window);
        assert!(off.owner_leaf().is_err(), "a worker off its cut");
        let past = job(3);
        let start = (cuts[2] + 1) * window;
        past.note_window(start, start + window);
        assert!(past.owner_leaf().is_err(), "the last range past its cut");
    }

    #[test]
    fn range_lists_refuse_each_bad_word_and_cut() {
        assert_eq!(parse_cuts("1,2").unwrap(), [1, 2]);
        for (word, reason) in [
            ("", "empty window list"),
            ("1,no", "invalid window index"),
            (",1", "invalid window index"),
            ("-1", "invalid window index"),
        ] {
            refused(
                parse_cuts(word).map(drop).map_err(|e| e.to_string()),
                reason,
            );
        }
        let last = crate::tables::cpu::MAX_CPU_ROWS as usize / WINDOW;
        for (cuts, window, rows) in [
            (vec![], WINDOW, 8),
            (vec![1, 2], WINDOW, 8),
            (vec![1, last], WINDOW, 4),
            ((1..wire::MAX_WORKERS).collect(), WINDOW, 8),
        ] {
            validate_cuts(&cuts, window, rows).expect("a valid list");
        }
        for (cuts, window, rows) in [
            ((1..=wire::MAX_WORKERS).collect(), WINDOW, 8),
            (vec![1], 2, 4),
            (vec![1], WINDOW, 2),
            (vec![1], WINDOW, 16),
            (vec![1], 8, 12),
            (vec![0, 1], WINDOW, 8),
            (vec![2, 2], WINDOW, 8),
            (vec![3, 2], WINDOW, 8),
            (vec![1, last + 1], WINDOW, 8),
            (vec![1], usize::MAX, 8),
        ] {
            refused(
                validate_cuts(&cuts, window, rows).map_err(|e| e.to_string()),
                "invalid window ranges or CPU chunk size",
            );
        }
    }

    #[test]
    fn assemble_refuses_each_bad_range_receipt() {
        let f = fixture();
        let cuts = [1, 2];
        let (metas, _, terminal) = f.receipts(&cuts);
        let last = metas.len() - 1;
        f.assemble(&metas, &cuts, &terminal, &f.format)
            .expect("honest receipts assemble");
        let family_index = |id: usize, family: &str| {
            metas[id]
                .tables
                .iter()
                .position(|(name, _)| super::family(name) == family)
                .unwrap_or_else(|| panic!("range {id} states a {family} table"))
        };
        let other = metas[0]
            .tables
            .iter()
            .position(|(name, _)| super::family(name) != "CPU")
            .expect("range 0 states a table besides CPU");
        let cpu = family_index(0, "CPU");
        let decode = family_index(last, "DECODE");
        let altered = |alter: &dyn Fn(&mut Vec<Metadata>)| {
            let mut metas = metas.clone();
            alter(&mut metas);
            f.assemble(&metas, &cuts, &terminal, &f.format)
        };
        let cover = "range receipt does not cover its assigned cycles";
        let descriptor = "invalid range table descriptor";
        let cases: [Case<'_, Vec<Metadata>>; 23] = [
            ("missing range receipt", &|m| {
                m.pop();
            }),
            ("missing terminal window", &|m| m[last].end = 0),
            (cover, &|m| m[1].start += 1),
            (cover, &|m| m[0].end -= 1),
            (cover, &|m| m[last].streamed = m[last].finish + 1),
            (cover, &|m| m[last].finish = m[last].groups.len() + 1),
            (cover, &|m| {
                m[last].groups = vec![m[last].groups[0].clone(); BLOCK_MAX_GROUPS + 1];
                m[last].finish = m[last].groups.len();
            }),
            (cover, &|m| m[0].finish = m[0].groups.len() - 1),
            ("empty range group", &|m| m[last].groups.push(Vec::new())),
            ("range table index out of bounds", &|m| {
                let index = m[0].tables.len() as u32;
                m[0].groups[0].push(index);
            }),
            ("duplicate range table", &|m| {
                let index = m[0].groups[0][0];
                m[0].groups[0].push(index);
            }),
            ("missing range table", &|m| {
                let extra = m[0].tables[other].clone();
                m[0].tables.push(extra);
            }),
            (descriptor, &|m| m[0].tables[other].0 = "BITWISE".into()),
            (descriptor, &|m| {
                m[0].tables[other].1.1 = BLOCK_MAX_TABLE_VARS + 1
            }),
            (descriptor, &|m| m[0].tables[other].1.0 = 0),
            ("CPU table heights disagree with range boundaries", &|m| {
                m[0].tables[cpu].1.1 += 1
            }),
            ("CPU table heights disagree with range boundaries", &|m| {
                for (name, shape) in &mut m[last].tables {
                    if super::family(name) == "CPU" {
                        shape.1 = 0;
                    }
                }
            }),
            ("missing canonical range table", &|m| {
                m[last].tables[decode].0 = "UNKNOWN".into()
            }),
            ("unassigned range table", &|m| {
                m[0].tables.push(("UNKNOWN".into(), (1, 2)));
                let index = m[0].tables.len() as u32 - 1;
                m[0].groups[0].push(index);
            }),
            // A worker table named for a retired fused family is refused by
            // the verifier's own rule (`fused_tables`), before the table could
            // fall through as unassigned: the exact text.
            (
                "the word memory format states no fused table, not [1, 0]",
                &|m| {
                    m[0].tables.push(("MEM_LOAD[0]".into(), (1, 2)));
                    let index = m[0].tables.len() as u32 - 1;
                    m[0].groups[0].push(index);
                },
            ),
            // And one named for a retired split family by `retired_tables`.
            // Mutation: the call deleted from `assemble`, the table falls
            // through as an unassigned range table.
            ("the word memory format states no LOAD table, not 1", &|m| {
                m[0].tables.push(("LOAD[0]".into(), (1, 2)));
                let index = m[0].tables.len() as u32 - 1;
                m[0].groups[0].push(index);
            }),
            ("range table width disagrees with AIR", &|m| {
                m[0].tables[other].1.0 += 1
            }),
            // Each range stays under the block's table cap; their sum does not.
            ("a block states at most", &|m| {
                for meta in &mut m[..2] {
                    let extra = BLOCK_MAX_TABLES / 2 - meta.tables.len() + 1;
                    let table = meta.tables[0].clone();
                    meta.tables.extend(std::iter::repeat_n(table, extra));
                    assert!(meta.tables.len() <= BLOCK_MAX_TABLES);
                }
            }),
        ];
        for (reason, alter) in cases {
            refused(altered(alter), reason);
        }
        // Each range stays under the group cap; the block's sum does not.
        let total = metas.iter().map(|m| m.groups.len()).sum::<usize>();
        assert!(metas.iter().all(|m| m.groups.len() < total - 1));
        let mut capped = f.format;
        capped.max_groups = total - 1;
        refused(
            f.assemble(&metas, &cuts, &terminal, &capped),
            "a block takes at most",
        );
    }

    #[test]
    fn assemble_takes_empty_ranges_and_refuses_an_empty_range_with_cycles() {
        let f = fixture();
        let cuts = [1, 10, 20];
        let (metas, _, terminal) = f.receipts(&cuts);
        assert_eq!((metas[2].start, metas[2].end), (0, 0));
        f.assemble(&metas, &cuts, &terminal, &f.format)
            .expect("an overestimated list assembles");
        for alter in [
            (|m: &mut Metadata| m.end = 1) as fn(&mut Metadata),
            |m| m.start = 1,
            |m| m.groups.push(vec![0]),
            |m| m.tables.push(("LT[0]".into(), (1, 2))),
        ] {
            let mut metas = metas.clone();
            alter(&mut metas[2]);
            refused(
                f.assemble(&metas, &cuts, &terminal, &f.format),
                "range receipt does not cover its assigned cycles",
            );
        }
    }

    #[test]
    fn in_row_cpu_finishes_empty_ranges() {
        let mut f = fixture();
        f.options.layout_workers = 2;
        f.options.keccak_rnd_rows_log2 = 5;
        let production_window = 1 << BLOCK_WINDOW_LOG2;
        let cases = [
            (
                production_window,
                [1].as_slice(),
                [(0, 0), (0, 18)].as_slice(),
            ),
            (production_window, &[2], &[(0, 0), (0, 18)]),
            (WINDOW, &[4], &[(0, 16), (16, 18)]),
            (WINDOW, &[4, 5], &[(0, 16), (0, 0), (16, 18)]),
        ];
        for finish_stream in [true, false] {
            f.options.finish_stream = finish_stream;
            for (window, cuts, expected) in cases {
                f.options.window_log2 = Some(window.ilog2() as usize);
                f.options.max_rows.cpu = 2 * window;
                let (metas, _, terminal) = f.receipts(cuts);
                let cycles: Vec<_> = metas.iter().map(|m| (m.start, m.end)).collect();
                assert_eq!(cycles, expected, "window {window}, cuts {cuts:?}");
                f.assemble(&metas, cuts, &terminal, &f.format)
                    .expect("honest in-row receipts assemble");
            }
        }
    }

    /// The block's field-call budget is the sum over its ranges: two ranges
    /// each under the cap whose tables pass it together are refused with one
    /// process's message, and a block at the cap is not.
    ///
    /// Mutation: the cap read off each range's list instead of the sum.
    #[test]
    fn the_blocks_field_calls_are_capped_over_the_sum_of_its_ranges() {
        use crate::call_tables::{CallTable, FIELD_CALL_MAX_TABLES};
        let fp = CallTable::Fp254;
        let meta = |tables: usize| Metadata {
            start: 0,
            end: 0,
            tables: (0..tables)
                .map(|i| (format!("{}[{i}]", fp.name()), (1, 18)))
                .collect(),
            groups: Vec::new(),
            streamed: 0,
            finish: 0,
            call_counts: vec![[fp.id(), tables as u64]],
        };
        let half = FIELD_CALL_MAX_TABLES / 2;
        let (stated, calls) = block_calls(&[meta(half), meta(half)]).unwrap();
        assert_eq!(stated, vec![[fp.id(), FIELD_CALL_MAX_TABLES as u64]]);
        assert_eq!(calls, vec![(fp, FIELD_CALL_MAX_TABLES)]);
        let error = block_calls(&[meta(half), meta(half + 1)]).unwrap_err();
        assert!(
            matches!(&error, Error::InvalidTableCounts(why)
                if why == &format!("FP254 count is {} — a block takes at most {FIELD_CALL_MAX_TABLES}",
                    FIELD_CALL_MAX_TABLES + 1)),
            "{error:?}"
        );
    }

    /// The bn254 kinds are capped over the sum of the ranges too: two ranges
    /// that each pad their last call table state 65 call tables for a run
    /// one machine states in 64, and two that pad their last step table 257;
    /// both are refused by name (the cluster's named limit within `R − 1`
    /// tables of a cap).
    #[test]
    fn the_blocks_bn254_tables_are_capped_over_the_sum_of_its_ranges() {
        use crate::call_tables::{BN254_CALL_MAX_TABLES, BN254_STEPS_MAX_TABLES, CallTable};
        let meta = |calls: usize, steps: usize| Metadata {
            start: 0,
            end: 0,
            tables: (0..steps)
                .map(|i| (format!("{}[{i}]", CallTable::Bn254Steps.name()), (1, 17)))
                .chain((0..calls).map(|i| (format!("{}[{i}]", CallTable::Bn254.name()), (1, 16))))
                .collect(),
            groups: Vec::new(),
            streamed: 0,
            finish: 0,
            call_counts: vec![
                [CallTable::Bn254Steps.id(), steps as u64],
                [CallTable::Bn254.id(), calls as u64],
            ],
        };
        let (calls, steps) = (BN254_CALL_MAX_TABLES / 2, BN254_STEPS_MAX_TABLES / 2);
        let (_, kinds) = block_calls(&[meta(calls, steps), meta(calls, steps)]).unwrap();
        assert_eq!(
            kinds,
            vec![
                (CallTable::Bn254Steps, BN254_STEPS_MAX_TABLES),
                (CallTable::Bn254, BN254_CALL_MAX_TABLES)
            ]
        );
        for (over, name, cap) in [
            (
                [meta(calls, steps), meta(calls + 1, steps)],
                "BN254",
                BN254_CALL_MAX_TABLES,
            ),
            (
                [meta(calls, steps), meta(calls, steps + 1)],
                "ECDAS_BN254",
                BN254_STEPS_MAX_TABLES,
            ),
        ] {
            let error = block_calls(&over).unwrap_err();
            assert!(
                matches!(&error, Error::InvalidTableCounts(why)
                    if why == &format!("{name} count is {} — a block takes at most {cap}", cap + 1)),
                "{error:?}"
            );
        }
    }

    /// SHA256_K is one global table a block: a terminal range that built
    /// none takes it for an earlier range's SHA-256 calls (described in its
    /// last group, stated in its call counts) and every range's count adds
    /// into it; a terminal range with its own, or a block without SHA-256
    /// calls, takes none.
    ///
    /// Mutation: the table placed in the first global group while the
    /// description names the last; the counts not added into a placed table.
    #[test]
    fn the_terminal_range_takes_the_blocks_sha256_k_for_earlier_calls() {
        use crate::call_tables::CallTable;
        use crate::tables::sha256_k;
        let f = fixture();
        let cuts = [1, 2];
        let (mut metas, _, _) = f.receipts(&cuts);
        let (terminal, earlier) = metas.split_last_mut().unwrap();
        let before = terminal.clone();
        assert!(!with_block_sha256_k(terminal, earlier), "no SHA-256 call");
        assert_eq!(terminal.tables, before.tables);
        earlier[0].call_counts = vec![
            [CallTable::Sha256.id(), 1],
            [CallTable::Sha256Round.id(), 1],
        ];
        terminal.call_counts = vec![[CallTable::Arith256.id(), 1]];
        assert!(with_block_sha256_k(terminal, earlier));
        let index = before.tables.len();
        assert_eq!(
            terminal.tables[index],
            (format!("{}[0]", sha256_k::NAME), SHA256_K_SHAPE)
        );
        assert_eq!(terminal.tables.len(), index + 1);
        assert_eq!(
            terminal.groups.last().unwrap().last(),
            Some(&(index as u32))
        );
        assert_eq!(terminal.groups.len(), before.groups.len());
        assert_eq!(
            terminal.call_counts,
            vec![[CallTable::Sha256K.id(), 1], [CallTable::Arith256.id(), 1]]
        );
        assert!(
            !with_block_sha256_k(terminal, earlier),
            "the terminal range lists one already"
        );

        // The witness: the table joins the last global group under that
        // index, and each range's count adds into it.
        let job = Job::new(&cuts, cuts.len(), None);
        let airs = f.airs(std::slice::from_ref(&job));
        let mut built = f.build(&job, &airs[0]);
        let air = airs[0].sha256_k_air(&f.opts).unwrap();
        let next = built.laid.shapes.len();
        let groups = built.groups.len();
        let counts = |sha256| Counts {
            bitwise: vec![0; BITWISE_LEN],
            sha256,
            ..Counts::default()
        };
        built.add_counts(&counts(0), Some(air)).unwrap();
        let sha256_k_tables = |built: &Built<'_>| {
            built
                .groups
                .iter()
                .enumerate()
                .flat_map(|(g, group)| group.witness.iter().map(move |table| (g, table)))
                .filter(|(_, table)| family(table.air.name()) == sha256_k::NAME)
                .map(|(g, table)| {
                    let WitnessData::Trace(trace, _) = &table.data else {
                        panic!("SHA256_K is a trace");
                    };
                    let counts: Vec<_> = (0..sha256_k::NUM_ROWS)
                        .map(|row| multiplicity(trace, row, sha256_k::MU))
                        .collect();
                    (g, table.key, table.shape, counts)
                })
                .collect::<Vec<_>>()
        };
        assert!(sha256_k_tables(&built).is_empty(), "no call, no table");
        built.add_counts(&counts(5), Some(air)).unwrap();
        built.add_counts(&counts(3), Some(air)).unwrap();
        assert_eq!(
            sha256_k_tables(&built),
            vec![(
                groups - 1,
                Key::Air(next),
                SHA256_K_SHAPE,
                vec![8; sha256_k::NUM_ROWS]
            )]
        );
        assert_eq!(built.groups.len(), groups);
    }

    /// An earlier range's SHA-256 count must agree with its description,
    /// each way, by name.
    #[test]
    fn a_ranges_sha256_count_agrees_with_its_call_tables() {
        let counts = |sha256| Counts {
            sha256,
            ..Counts::default()
        };
        sha256_count_agrees(0, true, &counts(3)).unwrap();
        sha256_count_agrees(0, false, &counts(0)).unwrap();
        let error = sha256_count_agrees(1, true, &counts(0)).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("range 1 states SHA-256 call tables and sends no SHA-256 count"),
            "{error}"
        );
        let error = sha256_count_agrees(2, false, &counts(5)).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("range 2 sends a SHA-256 count of 5 and states no SHA-256 call table"),
            "{error}"
        );
    }

    /// A worker's counts at its finish wait for SHA256_K when its finish
    /// builds one, and only then.
    ///
    /// Mutation: the expectation ignored (the counts go at KECCAK_RC).
    #[test]
    fn counts_at_the_finish_wait_for_sha256_k_when_the_range_builds_one() {
        use crate::call_tables::CallTable;
        use crate::tables::sha256_k;
        let f = fixture();
        let cuts = [1, 2];
        let job = Job::new(&cuts, cuts.len(), None);
        let airs = f.airs(std::slice::from_ref(&job));
        let mut built = f.build(&job, &airs[0]);
        let air = airs[0].sha256_k_air(&f.opts).unwrap();
        let counts = Counts {
            bitwise: vec![0; BITWISE_LEN],
            sha256: 2,
            ..Counts::default()
        };
        built.add_counts(&counts, Some(air)).unwrap();
        let global = |name: &str| {
            built
                .groups
                .iter()
                .flat_map(|group| &group.witness)
                .find(|table| family(table.air.name()) == name)
                .unwrap()
        };
        let order = ["BITWISE", "DECODE", "KECCAK_RC", sha256_k::NAME];
        let fired = |expect: Option<&[[u64; 2]]>| -> Vec<bool> {
            let early = EarlyCounts::new();
            if let Some(calls) = expect {
                early.expect_calls(calls);
            }
            order.iter().map(|name| early.note(global(name))).collect()
        };
        assert_eq!(fired(None), [false, false, true, false]);
        assert_eq!(
            fired(Some(&[[CallTable::Arith256.id(), 1]])),
            [false, false, true, false]
        );
        let sha = [[CallTable::Sha256.id(), 1], [CallTable::Sha256K.id(), 1]];
        assert_eq!(fired(Some(&sha)), [false, false, false, true]);
        let early = EarlyCounts::new();
        early.expect_calls(&sha);
        for name in order {
            early.note(global(name));
        }
        assert_eq!(early.state.lock().unwrap().counts.sha256, 2);
    }

    /// DECODE after the other ranges' counts are added: its multiplicity
    /// column is the range's own count plus every added one, and every other
    /// column as the range's finish built it, row by row (the rows are
    /// written on the pool's threads).
    ///
    /// Mutation: the rows' counts taken one row off.
    #[cfg(feature = "test-security")]
    #[test]
    fn added_decode_counts_keep_every_row_in_place() {
        use crate::tables::decode::cols::{MU, NUM_COLUMNS};
        let f = fixture();
        let cuts = [1, 2];
        let (_, counts, _) = f.receipts(&cuts);
        assert!(counts.iter().any(|c| !c.decode.is_empty()), "counts to add");
        let job = Job::new(&cuts, cuts.len(), None);
        let airs = f.airs(std::slice::from_ref(&job));
        let mut built = f.build(&job, &airs[0]);
        let rows = |built: &mut Built<'_>| {
            built
                .groups
                .iter_mut()
                .flat_map(|group| group.witness.iter_mut())
                .find(|table| table.name() == "DECODE")
                .expect("the terminal range builds DECODE")
                .rows_for_test()
        };
        let (before, width) = rows(&mut built);
        assert_eq!(width, NUM_COLUMNS);
        let mut expected = before;
        for &(row, count) in counts.iter().flat_map(|c| &c.decode) {
            expected[row * width + MU] += count;
        }
        for counts in &counts {
            built.add_counts(counts, None).unwrap();
        }
        assert_eq!(rows(&mut built).0, expected);
    }

    #[test]
    fn add_counts_refuses_each_bad_count_and_table_kind() {
        let f = fixture();
        let cuts = [1, 2];
        let (_, counts, _) = f.receipts(&cuts);
        assert_eq!(counts.len(), 2);
        assert!(counts[0].decode.len() >= 2, "two DECODE rows to reorder");
        f.add_counts(&cuts, &counts, |_| {})
            .expect("honest counts add");
        const OVER: u64 = crate::tables::cpu::MAX_CPU_ROWS + 1;
        let cases: [Case<'_, Counts>; 10] = [
            ("invalid range BITWISE counts", &|c| {
                c.bitwise.pop();
            }),
            ("invalid range BITWISE counts", &|c| c.bitwise.push(0)),
            ("invalid range BITWISE counts", &|c| {
                c.bitwise[0] = math::field::goldilocks::GOLDILOCKS_PRIME
            }),
            ("unordered DECODE count rows", &|c| c.decode.swap(0, 1)),
            ("unordered DECODE count rows", &|c| {
                c.decode[1].0 = c.decode[0].0
            }),
            ("invalid DECODE row", &|c| c.decode.push((usize::MAX, 1))),
            ("invalid DECODE count", &|c| c.decode[0].1 = OVER),
            ("invalid DECODE count", &|c| c.decode[0].1 = u64::MAX),
            ("invalid KECCAK_RC count", &|c| c.keccak = OVER as usize),
            // No SHA256_K in this block: a range's SHA-256 count has no
            // table to go to without its AIR.
            ("no SHA256_K table", &|c| c.sha256 = 1),
        ];
        for (reason, alter) in cases {
            let mut counts = counts.clone();
            alter(&mut counts[0]);
            refused(f.add_counts(&cuts, &counts, |_| {}), reason);
        }
        // A table other than the global ones among the global groups.
        refused(
            f.add_counts(&cuts, &counts, |built| {
                let group = built
                    .groups
                    .iter()
                    .position(|group| group.witness.iter().any(|table| !table.is_global()))
                    .expect("the terminal range builds its own tables");
                let at = built.groups[group]
                    .witness
                    .iter()
                    .position(|table| !table.is_global())
                    .unwrap();
                let table = built.groups[group].witness.remove(at);
                built.groups.last_mut().unwrap().witness.push(table);
            }),
            "unexpected range count table",
        );
        for name in ["BITWISE", "DECODE", "KECCAK_RC"] {
            refused(
                f.add_counts(&cuts, &counts, |built| {
                    for group in &mut built.groups {
                        group.witness.retain(|table| table.air.name() != name);
                    }
                }),
                "missing BITWISE, DECODE or KECCAK_RC count table",
            );
        }
    }

    /// Length-prefix each count list before hashing. Otherwise bytes ending a BITWISE list could
    /// be parsed as a DECODE length and row, letting different count sets share a digest.
    #[test]
    fn the_counts_digest_counts_the_bitwise_pairs() {
        let counts = |bitwise: Vec<u64>, decode: Vec<(usize, u64)>| Counts {
            bitwise,
            decode,
            keccak: 3,
            sha256: 4,
        };
        let digest = |counts: &Counts| tcp::counts_digest(counts).unwrap();
        let pair = counts(vec![0, 5], Vec::new());
        let row = counts(vec![0, 0], vec![(5, 0)]);
        assert_ne!(digest(&pair), digest(&row));
        assert_eq!(digest(&pair), digest(&counts(vec![0, 5], Vec::new())));
        assert_eq!(digest(&row), digest(&counts(vec![0, 0], vec![(5, 0)])));
    }

    #[test]
    fn cluster_compact_counts_preserve_dense_merge() {
        use crate::tables::bitwise::BitwiseHistogram;

        let mut dense_merge = BitwiseHistogram::new();
        let mut compact_merge = BitwiseHistogram::new();
        for n in [127, 16_384] {
            let mut dense = Counts {
                bitwise: vec![0; BITWISE_LEN],
                decode: vec![(2, 11), (9, 20)],
                keccak: 3,
                sha256: 7,
            };
            for (index, count) in [(0, 1), (7, n), (8, n), (BITWISE_LEN - 1, 1 << 40)] {
                dense.bitwise[index] = count;
            }
            dense_merge.add_range_counts(&dense.bitwise).unwrap();
            let compact = dense.compact().unwrap();
            let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&compact).unwrap();
            let expanded = super::super::wire::decode::<CompactCounts>(&bytes)
                .unwrap()
                .expand()
                .unwrap();
            assert_eq!(expanded.bitwise, dense.bitwise);
            assert_eq!(expanded.decode, dense.decode);
            assert_eq!(expanded.keccak, dense.keccak);
            assert_eq!(expanded.sha256, dense.sha256);
            compact_merge.add_range_counts(&expanded.bitwise).unwrap();
        }
        assert!(compact_merge == dense_merge);
    }

    /// The encoder with no size limit: the bitmap, then one LEB128 count
    /// per set bit.
    fn unbounded_compact(dense: &[u64]) -> Vec<u8> {
        let mut bitwise = vec![0; BITWISE_BITMAP];
        for (index, &count) in dense.iter().enumerate() {
            if count == 0 {
                continue;
            }
            bitwise[index / 8] |= 1 << (index % 8);
            let mut value = count;
            while value >= 128 {
                bitwise.push(value as u8 | 128);
                value >>= 7;
            }
            bitwise.push(value as u8);
        }
        bitwise
    }

    fn compact_of(bitwise: Vec<u8>) -> CompactCounts {
        CompactCounts {
            bitwise,
            decode: Vec::new(),
            keccak: 0,
            sha256: 0,
        }
    }

    /// Every accepted frame is the encoder's frame of what it decodes to.
    fn round_trip(dense: &Counts) {
        let compact = dense.compact().expect("compact frame");
        assert_eq!(compact.bitwise, unbounded_compact(&dense.bitwise));
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&compact).unwrap();
        let expanded = super::super::wire::decode::<CompactCounts>(&bytes)
            .unwrap()
            .expand()
            .unwrap();
        assert!(expanded.bitwise == dense.bitwise);
        assert_eq!(expanded.decode, dense.decode);
        assert_eq!(expanded.keccak, dense.keccak);
        assert_eq!(expanded.sha256, dense.sha256);
        assert_eq!(expanded.compact().unwrap().bitwise, compact.bitwise);
    }

    #[test]
    fn cluster_compact_counts_refuse_bad_lengths() {
        for len in [0, 1, BITWISE_BITMAP - 1, BITWISE_BYTES, BITWISE_BYTES + 1] {
            assert!(compact_of(vec![0; len]).expand().is_err(), "{len} bytes");
        }
        // The shortest accepted frame: an empty bitmap, every count zero.
        let zeros = compact_of(vec![0; BITWISE_BITMAP]).expand().unwrap();
        assert!(zeros.bitwise.len() == BITWISE_LEN && zeros.bitwise.iter().all(|&c| c == 0));
        // A bitmap with no counts behind it, or a count with no bit.
        let mut bitwise = vec![0; BITWISE_BITMAP];
        bitwise[BITWISE_BITMAP - 1] = 0x80;
        assert!(compact_of(bitwise.clone()).expand().is_err());
        bitwise[BITWISE_BITMAP - 1] = 0;
        bitwise.push(1);
        assert!(compact_of(bitwise).expand().is_err());
    }

    /// The longest frame below the dense size decodes and round trips; one
    /// byte more and the encoder sends the dense frame, and a hand-built
    /// compact frame of that length is refused.
    #[test]
    fn cluster_compact_counts_at_the_dense_size() {
        // 8 a + 7 b bytes of counts, a + b = LEN, fill the frame to one byte
        // below the dense size.
        let values = BITWISE_BYTES - 1 - BITWISE_BITMAP;
        let eight = values - 7 * BITWISE_LEN;
        let mut dense = Counts {
            bitwise: vec![1 << 42; BITWISE_LEN],
            decode: vec![(3, 4)],
            keccak: 5,
            sha256: 2,
        };
        dense.bitwise[..eight].fill((1 << 56) - 1);
        assert_eq!(unbounded_compact(&dense.bitwise).len(), BITWISE_BYTES - 1);
        round_trip(&dense);
        dense.bitwise[eight] = 1 << 49;
        let longest = unbounded_compact(&dense.bitwise);
        assert_eq!(longest.len(), BITWISE_BYTES);
        assert!(dense.compact().is_none());
        assert!(compact_of(longest).expand().is_err());
    }

    #[test]
    fn cluster_compact_counts_round_trip_the_largest_counts() {
        for (count, len) in [
            (1, 1),
            (127, 1),
            (128, 2),
            ((1 << 56) - 1, 8),
            (1 << 56, 9),
            ((1 << 63) - 1, 9),
            (1 << 63, 10),
            (u64::MAX, 10),
        ] {
            let mut dense = Counts {
                bitwise: vec![0; BITWISE_LEN],
                ..Default::default()
            };
            dense.bitwise[BITWISE_LEN - 1] = count;
            assert_eq!(
                unbounded_compact(&dense.bitwise).len(),
                BITWISE_BITMAP + len,
                "{count}"
            );
            round_trip(&dense);
        }
    }

    /// Dense arrays of every count length, sparse and full, decode to
    /// themselves.
    #[test]
    fn cluster_compact_counts_decode_equals_the_dense_encoding() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for density in [1, 64, 1024] {
            let mut dense = Counts {
                bitwise: vec![0; BITWISE_LEN],
                decode: vec![(1, 2), (7, 9)],
                keccak: 11,
                sha256: 4,
            };
            for count in &mut dense.bitwise {
                let roll = next();
                if roll % 1024 < density {
                    // A count of 1 to 64 significant bits.
                    *count = (next() >> ((roll >> 10) % 64)).max(1);
                }
            }
            round_trip(&dense);
        }
    }

    #[test]
    fn cluster_compact_counts_refuse_noncanonical_values() {
        let nine = |last| [&[0xff; 9][..], &[last]].concat();
        let nine_zero = |last| [&[0x80; 9][..], &[last]].concat();
        for values in [nine(2), nine(0), nine(0x81), nine_zero(0), nine_zero(2)] {
            let mut bitwise = vec![0; BITWISE_BITMAP];
            bitwise[0] = 1;
            bitwise.extend_from_slice(&values);
            assert!(compact_of(bitwise).expand().is_err(), "{values:?}");
        }
        // Nine continuation bytes and a final 1 is 2^63 and up, accepted.
        for values in [nine(1), nine_zero(1)] {
            let mut bitwise = vec![0; BITWISE_BITMAP];
            bitwise[0] = 1;
            bitwise.extend_from_slice(&values);
            assert!(compact_of(bitwise).expand().is_ok(), "{values:?}");
        }
        for values in [&[][..], &[0], &[0x80, 0], &[1, 1], &[0xff; 10]] {
            let mut bitwise = vec![0; BITWISE_BITMAP];
            bitwise[0] = 1;
            bitwise.extend_from_slice(values);
            let compact = CompactCounts {
                bitwise,
                decode: Vec::new(),
                keccak: 0,
                sha256: 0,
            };
            assert!(compact.expand().is_err(), "{values:?}");
        }
    }
}

#[cfg(test)]
mod pair_order_tests {
    use super::*;
    use crate::block_whir::slot_plan;

    fn meta(tables: &[(&str, usize, usize)], groups: Vec<Vec<u32>>) -> Metadata {
        Metadata {
            start: 0,
            end: 0,
            tables: tables
                .iter()
                .map(|&(n, w, v)| (n.to_string(), (w, v)))
                .collect(),
            streamed: 0,
            finish: groups.len(),
            groups,
            call_counts: Vec::new(),
        }
    }

    /// ★ Route 2 pair, piece 4: the two ranges' groups are stated in label order (class, owner,
    /// close order), the split counts the terminal's groups of each class, and the verifier's
    /// split-aware labels over the stated classes give back the packers' labels; P stays owner 0.
    #[test]
    fn the_pair_states_its_groups_in_label_order_with_their_split() {
        let format = BlockFormat::DEFAULT;
        let cpu = ("CPU", 42, 21);
        let mut prefix_tables = vec![cpu; 6];
        prefix_tables.extend([
            ("BRANCH", 20, 18),
            ("KECCAK_RND", 1480, 16),
            ("LOCAL_BYTES", 7, 16),
        ]);
        // Prefix: C, then F (BRANCH + a short KECCAK_RND + its closer).
        let prefix = meta(&prefix_tables, vec![(0..6).collect(), vec![6, 7, 8]]);
        let mut terminal_tables = vec![cpu; 12];
        terminal_tables.extend([("EQ", 20, 18), ("LOCAL_BYTES", 7, 16), ("DECODE", 10, 16)]);
        // Terminal: C, C, F (EQ + closer), P (DECODE).
        let terminal = meta(
            &terminal_tables,
            vec![(0..6).collect(), (6..12).collect(), vec![12, 13], vec![14]],
        );
        let (order, split) = pair_order(&[prefix, terminal], &format).expect("ordered");
        assert_eq!(order, vec![(0, 0), (1, 0), (1, 1), (0, 1), (1, 2), (1, 3)]);
        // K, C, W, E, F: two terminal C groups, one terminal F group.
        assert_eq!(split, Some([0, 2, 0, 0, 1]));
        let classes = [
            Some('C'),
            Some('C'),
            Some('C'),
            Some('F'),
            Some('F'),
            Some('P'),
        ];
        let labels = slot_plan::split_labels(&classes, split.as_ref()).expect("labels");
        assert_eq!(labels[5], slot_plan::class_label('P', 0).unwrap());
        assert_eq!(labels[1] >> slot_plan::OWNER_BIT & 1, 1);
        assert_eq!(labels[0] >> slot_plan::OWNER_BIT & 1, 0);
    }
}
