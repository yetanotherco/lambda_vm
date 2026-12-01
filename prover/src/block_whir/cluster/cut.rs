//! The range cut placed by a count pass (`windows auto` in the topology).
//!
//! Every machine runs the same state-only pass over the whole block: the
//! translated executor with no trace, counting each window's cycles and the
//! accelerator calls whose tables cost more than their cycles (keccak,
//! signature recovery, scalar multiplication, the copy accelerator). The cut
//! is a deterministic integer function of those counts ([`place`]), so every
//! machine computes the same one; the coordinator refuses a range whose end
//! is not its own cut (`range::assemble`). The verifier takes any cut: no
//! file content and no check moves.
//!
//! The objective, in words: give each machine the windows that bring its
//! leaf proof, as the join receives it, to the same moment. A machine's time
//! is its windows' cost (the groups they make, opened and proved again in
//! its leaf) plus its fixed terms: a worker's leaf still has to cross the
//! link to the coordinator; the coordinator holds the block's global tables
//! and prepares the join. Of all cuts, [`place`] takes the one with the
//! smallest largest time, the first such cut on a tie.

use super::*;
use executor::vm::fast::{EcallCounts, FastExecutor};

/// The syscall numbers the cost model weighs (`syscalls/src/syscalls.rs`).
const KECCAK: u64 = u64::MAX - 1;
const KECCAK256: u64 = u64::MAX - 4;
const ECSM: u64 = u64::MAX - 10;
const ECREC: u64 = u64::MAX - 11;
const DMA_MEMCPY: u64 = u64::MAX - 29;

/// The cost model, in microseconds of a machine's time after Bind (its
/// openings and its leaf), one row a term. Re-fit them from a read-out's
/// cut sweep: [`Weights::FITTED`] names the jobs they come from.
#[derive(Clone, Copy, Debug)]
pub(super) struct Weights {
    /// A full window of cycles (`2^20` on a block).
    pub window: u64,
    /// One keccak-f permutation call.
    pub keccak: u64,
    /// One keccak-256 call.
    pub keccak256: u64,
    /// One signature recovery.
    pub ecrec: u64,
    /// One scalar multiplication.
    pub ecsm: u64,
    /// One copy-accelerator call.
    pub memcpy: u64,
    /// A worker's fixed term: its leaf's transfer to the coordinator.
    pub worker: u64,
    /// The coordinator's fixed term: the global tables' groups and the
    /// join's preparation.
    pub coordinator: u64,
    /// The coordinator's prefix (the windows before its range it runs
    /// without a trace), a window.
    pub prefix: u64,
}

impl Weights {
    /// Fitted on N11 two-machine cut sweeps of blocks 25475471 / 25481021
    /// on the stack with the early leaf fill (cl22: cuts 48 / 96 down to
    /// 40 / 72) and the leaf in pieces (cl23, at 46 / 90), against this
    /// pass's counts of those blocks (`.cluster-head-check/cut1.txt`, fitted
    /// by `fit-cut2.py 48 90 0.04 0.001` there).
    ///
    /// The balance the rule looks for: the moment each leaf's leg is ready in
    /// the join. On cl22 the two arrive together near 48 / 88-90; with the
    /// pieces the worker's leg is ready 0.36 s after its leaf ends against
    /// the coordinator's 0.22 s (cl23), which keeps the balance at 48 / 90.
    /// So: (a) at windows 48 / 90 the two sides' costs balance; (b) a window
    /// near the cut moves each side's leaf end by 0.04 s (cl22's
    /// leaf-prove-end against the cut); (c) a signature recovery is held at
    /// 1 ms (it is not separable from the keccak calls on two blocks: both
    /// sit early). The fixed terms are each side's time from its leaf's end
    /// to its leg being ready in the join (cl23 with the pieces: worker 0.36 /
    /// 0.70 s, coordinator 0.22 / 0.34 s on the two blocks): the worker's at
    /// 0.45 s, the coordinator's what the balance then leaves.
    pub const FITTED: Self = Self {
        window: 35_140,
        keccak: 0,
        keccak256: 179,
        ecrec: 1_000,
        ecsm: 0,
        memcpy: 0,
        worker: 450_000,
        coordinator: 419_000,
        prefix: 0,
    };
}

/// A block's counts, a window each.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Counts {
    pub cycles: Vec<u64>,
    pub calls: Vec<EcallCounts>,
}

impl Counts {
    pub fn windows(&self) -> usize {
        self.cycles.len()
    }

    /// Window `i`'s cost under `w`: at least 1, so every window moves a cut
    /// (the late bounds of [`Lower`] count on it).
    pub fn cost(&self, i: usize, window: usize, w: &Weights) -> u64 {
        let calls = &self.calls[i];
        1 + w.window * self.cycles[i] / window as u64
            + w.keccak * calls.of(KECCAK)
            + w.keccak256 * calls.of(KECCAK256)
            + w.ecrec * calls.of(ECREC)
            + w.ecsm * calls.of(ECSM)
            + w.memcpy * calls.of(DMA_MEMCPY)
    }

    fn total(&self, f: impl Fn(&EcallCounts) -> u64) -> u64 {
        self.calls.iter().map(f).sum()
    }
}

/// What a worker that starts before its cut is known may run ahead by: once
/// the pass has seen more than twice this many cycles, every cut [`place`]
/// can take is at least this many cycles in.
pub(super) const FLOOR_CYCLES: usize = 1 << 24;

/// [`FLOOR_CYCLES`] in windows (at least one).
pub(super) fn floor_windows(window: usize) -> usize {
    (FLOOR_CYCLES / window).max(1)
}

/// The count pass: the block's state-only run, a window at a time.
/// `on_window(seen)` is called after each window with the windows counted
/// so far.
pub(super) fn count(
    program: &Elf,
    input: &[u8],
    window: usize,
    mut on_window: impl FnMut(&Counts),
) -> Result<Counts, Error> {
    let failed = |e: executor::vm::execution::ExecutorError| {
        Error::Prover(format!("the cut's count pass: {e}"))
    };
    let mut vm = new_pass(program, input).map_err(failed)?;
    vm.enable_ecall_counts();
    let mut counts = Counts::default();
    let mut before = EcallCounts::default();
    loop {
        let cycles = advance(&mut vm, window).map_err(failed)?;
        if cycles == 0 {
            break;
        }
        let now = vm.ecall_counts().cloned().unwrap_or_default();
        let mut window_calls = EcallCounts {
            other: now.other - before.other,
            ..EcallCounts::default()
        };
        for (k, count) in window_calls.top.iter_mut().enumerate() {
            *count = now.top[k] - before.top[k];
        }
        before = now;
        counts.cycles.push(cycles as u64);
        counts.calls.push(window_calls);
        on_window(&counts);
        if vm.pc() == 0 {
            break;
        }
    }
    Ok(counts)
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn new_pass(
    program: &Elf,
    input: &[u8],
) -> Result<FastExecutor, executor::vm::execution::ExecutorError> {
    // A test's refusal of the pass, in every process of a test run alike.
    #[cfg(test)]
    if std::env::var("LV_CUT_PASS_REFUSES").as_deref() == Ok("1") {
        return Err(executor::vm::execution::ExecutorError::History(
            "the count pass refused by the test".into(),
        ));
    }
    FastExecutor::new_translated_plain(program, input.to_vec())
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn advance(
    vm: &mut FastExecutor,
    window: usize,
) -> Result<usize, executor::vm::execution::ExecutorError> {
    vm.advance_state(window)
}

/// Off Linux x86-64 the pass has no translated run: it refuses, and an
/// automatic cut is not taken there.
#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn new_pass(
    _program: &Elf,
    _input: &[u8],
) -> Result<FastExecutor, executor::vm::execution::ExecutorError> {
    Err(executor::vm::execution::ExecutorError::History(
        "the automatic cut's count pass needs Linux x86-64".into(),
    ))
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn advance(
    _vm: &mut FastExecutor,
    _window: usize,
) -> Result<usize, executor::vm::execution::ExecutorError> {
    unreachable!("no pass is built off Linux x86-64")
}

/// A placement: the cuts (one a worker, as a topology's `windows` names
/// them) and each machine's modelled time, workers first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Placed {
    pub cuts: Vec<usize>,
    pub times: Vec<u64>,
}

/// The cut for `workers` workers and the coordinator over `counts`: of all
/// cuts that leave every machine at least one window and the first range at
/// least [`floor_windows`] (when the block is long enough for it), the one
/// whose largest modelled time is smallest; the first on a tie. Integer
/// arithmetic only: the same counts give the same cut on every machine.
pub(super) fn place(counts: &Counts, workers: usize, window: usize, w: &Weights) -> Placed {
    let n = counts.windows();
    let machines = workers + 1;
    let cost: Vec<u64> = (0..n).map(|i| counts.cost(i, window, w)).collect();
    let mut prefix = vec![0u64; n + 1];
    for i in 0..n {
        prefix[i + 1] = prefix[i] + cost[i];
    }
    let floor = floor_windows(window);
    let lowest = if n > 2 * floor { floor } else { 1 };
    // Machine k's time over windows a..b.
    let time = |k: usize, a: usize, b: usize| {
        let work = prefix[b] - prefix[a];
        if k + 1 == machines {
            work + w.coordinator + w.prefix * a as u64
        } else {
            work + w.worker
        }
    };
    if n < machines {
        // Too short to give every machine a window: a window a worker, the
        // rest to the coordinator.
        let cuts: Vec<usize> = (1..machines).map(|k| k.min(n.max(1))).collect();
        let mut bounds = vec![0];
        bounds.extend(cuts.iter().copied());
        bounds.push(n);
        let times = (0..machines)
            .map(|k| {
                time(
                    k,
                    bounds[k].min(n),
                    bounds[k + 1].min(n).max(bounds[k].min(n)),
                )
            })
            .collect();
        return Placed { cuts, times };
    }
    // The smallest bound every machine can keep under, then the cuts that
    // keep it: each worker as many windows as fit, the coordinator the rest.
    let greedy = |bound: u64| -> Option<Vec<usize>> {
        let mut cuts = Vec::with_capacity(workers);
        let mut a = 0;
        for k in 0..workers {
            let least = if k == 0 { lowest.max(a + 1) } else { a + 1 };
            // Leave at least one window to every later machine.
            let most = n - (machines - k - 1);
            if least > most || time(k, a, least) > bound {
                return None;
            }
            let mut b = least;
            while b < most && time(k, a, b + 1) <= bound {
                b += 1;
            }
            cuts.push(b);
            a = b;
        }
        (time(workers, a, n) <= bound).then_some(cuts)
    };
    let (mut lo, mut hi) = (0u64, time(workers, 0, n) + w.worker + w.coordinator + 1);
    while greedy(hi).is_none() {
        hi = hi.saturating_mul(2).max(1);
    }
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if greedy(mid).is_some() {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    let cuts = greedy(hi).expect("the bound found keeps every machine under it");
    // The greedy cuts are the latest that keep the bound; on two machines
    // take the earliest cut that keeps it, so a tie goes to the worker's
    // smaller range.
    let cuts = if workers == 1 {
        let first = (lowest..cuts[0]).find(|&c| time(0, 0, c) <= hi && time(1, c, n) <= hi);
        vec![first.unwrap_or(cuts[0])]
    } else {
        cuts
    };
    let mut bounds = vec![0];
    bounds.extend(cuts.iter().copied());
    bounds.push(n);
    let times = (0..machines)
        .map(|k| time(k, bounds[k], bounds[k + 1]))
        .collect();
    Placed { cuts, times }
}

/// The cuts the rule places for `workers` workers over the block: the pass,
/// [`place`] under [`Weights::FITTED`], and the log line.
pub(crate) fn rule_cuts(
    program: &Elf,
    input: &[u8],
    window: usize,
    workers: usize,
) -> Result<Vec<usize>, Error> {
    let t = Instant::now();
    match count(program, input, window, |_| {}) {
        Ok(counts) => {
            let placed = place(&counts, workers, window, &Weights::FITTED);
            eprintln!("{}", describe(&counts, &placed, t.elapsed().as_secs_f64()));
            Ok(placed.cuts)
        }
        Err(refused) => even_cuts(program, input, window, workers, &refused),
    }
}

/// The fallback when the count pass refuses (off Linux x86-64, or any error
/// of its run): the block's windows counted by the plain interpreter, and the
/// cuts that give each machine as many windows ([`even`]). Every machine that
/// refuses alike takes the same cuts, and the attempt goes on; one log line
/// says so. An error of the interpreter too (the guest's own) is the
/// attempt's.
fn even_cuts(
    program: &Elf,
    input: &[u8],
    window: usize,
    workers: usize,
    refused: &Error,
) -> Result<Vec<usize>, Error> {
    let t = Instant::now();
    let windows = count_windows(program, input, window)?;
    let cuts = even(windows, workers);
    EVEN_FALLBACKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    eprintln!(
        "BLOCK CLUSTER CUT: the count pass refused ({refused}); the even cut {cuts:?} of {windows} windows · count {:.3}s",
        t.elapsed().as_secs_f64()
    );
    Ok(cuts)
}

/// Fallbacks to the even cut in this process ([`even_cuts`]).
static EVEN_FALLBACKS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(all(test, feature = "test-security"))]
pub(crate) fn even_fallbacks() -> usize {
    EVEN_FALLBACKS.load(std::sync::atomic::Ordering::Relaxed)
}

/// The block's windows of `window` cycles, by the plain interpreter.
fn count_windows(program: &Elf, input: &[u8], window: usize) -> Result<usize, Error> {
    let failed = |e: executor::vm::execution::ExecutorError| {
        Error::Prover(format!("the cut's window count: {e}"))
    };
    let mut vm = FastExecutor::new(program, input.to_vec()).map_err(failed)?;
    let mut windows = 0;
    while vm.resume_with_limit(window).map_err(failed)?.is_some() {
        windows += 1;
    }
    Ok(windows)
}

/// `workers` cuts that give each of `workers + 1` machines as many of
/// `windows` windows as can be, every machine at least one when there are
/// enough.
fn even(windows: usize, workers: usize) -> Vec<usize> {
    let machines = workers + 1;
    (1..machines)
        .map(|k| (k * windows / machines).clamp(k, windows.saturating_sub(machines - k).max(k)))
        .collect()
}

/// What a range started before its cut is known waits for: the first
/// range's end, or the last range's start.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum LateSide {
    End,
    Start,
}

/// A bound under every cut [`place`] can take, from the windows counted so
/// far: the floor once the block is known to be long enough for it, and on
/// two machines every window `c` whose side can only gain from moving the cut
/// past it. That is when the worker's time up to `c` is no more than the
/// coordinator's from `c` with the windows seen so far alone: the rest of
/// the block only adds to the coordinator's side, and every window costs at
/// least 1, so a cut at or before `c` leaves a larger largest time.
struct Lower {
    prefix: Vec<u64>,
    bound: usize,
}

impl Lower {
    fn new() -> Self {
        Self {
            prefix: vec![0],
            bound: 0,
        }
    }

    fn advance(&mut self, counts: &Counts, window: usize, workers: usize, w: &Weights) -> usize {
        while self.prefix.len() <= counts.windows() {
            let i = self.prefix.len() - 1;
            let next = self.prefix[i] + counts.cost(i, window, w);
            self.prefix.push(next);
        }
        let seen = counts.windows();
        let floor = floor_windows(window);
        if seen > 2 * floor {
            self.bound = self.bound.max(floor);
        }
        if workers == 1 && seen >= 2 {
            let total = self.prefix[seen];
            let fits = |c: usize| {
                self.prefix[c] + w.worker
                    <= total - self.prefix[c] + w.coordinator + w.prefix * c as u64
            };
            while self.bound + 1 < seen && fits(self.bound + 1) {
                self.bound += 1;
            }
        }
        self.bound
    }
}

/// [`rule_cuts`] for a range that runs before its cut is known
/// ([`super::range::LateCut`]): the bound as the pass goes, then the cut that
/// range waits for (`side`), after `before` has seen it. Returns every cut.
pub(super) fn place_late(
    program: &Elf,
    input: &[u8],
    window: usize,
    workers: usize,
    side: LateSide,
    late: &super::range::LateCut,
    before: impl FnOnce(usize),
) -> Result<Vec<usize>, Error> {
    let t = Instant::now();
    let mut lower = Lower::new();
    let counts = count(program, input, window, |counts| {
        late.set_lower(lower.advance(counts, window, workers, &Weights::FITTED));
    });
    let placed = match counts {
        Ok(counts) => {
            let placed = place(&counts, workers, window, &Weights::FITTED);
            eprintln!("{}", describe(&counts, &placed, t.elapsed().as_secs_f64()));
            Ok(placed.cuts)
        }
        Err(refused) => even_cuts(program, input, window, workers, &refused),
    };
    #[cfg_attr(not(test), allow(unused_mut))]
    let mut cuts = match placed {
        Ok(cuts) => cuts,
        Err(error) => {
            late.set(Err(error.to_string()));
            return Err(error);
        }
    };
    // A worker that ends its range one window short of the cut: the
    // coordinator's assembly refuses it.
    #[cfg(test)]
    if super::tcp::fault_is("auto-cut-short") {
        cuts[0] = cuts[0].saturating_sub(1).max(1);
    }
    let cut = match side {
        LateSide::End => cuts[0],
        LateSide::Start => *cuts.last().expect("a cut a worker"),
    };
    before(cut);
    late.set(Ok(cut));
    Ok(cuts)
}

/// The log line a read-out compares with a sweep's best cut.
pub(super) fn describe(counts: &Counts, placed: &Placed, seconds: f64) -> String {
    format!(
        "BLOCK CLUSTER CUT: windows {} · cycles {} · keccak {} · keccak256 {} · ecrec {} · ecsm {} · memcpy {} · other ecalls {} · cut {:?} · modelled time a machine {:?} ms (workers first) · pass {seconds:.3}s",
        counts.windows(),
        counts.cycles.iter().sum::<u64>(),
        counts.total(|c| c.of(KECCAK)),
        counts.total(|c| c.of(KECCAK256)),
        counts.total(|c| c.of(ECREC)),
        counts.total(|c| c.of(ECSM)),
        counts.total(|c| c.of(DMA_MEMCPY)),
        counts.total(|c| c.other),
        placed.cuts,
        placed.times.iter().map(|&t| t / 1000).collect::<Vec<_>>(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bump(calls: &mut EcallCounts, number: u64) {
        calls.top[(u64::MAX - number) as usize] += 1;
    }

    fn flat(n: usize, window: usize) -> Counts {
        Counts {
            cycles: vec![window as u64; n],
            calls: vec![EcallCounts::default(); n],
        }
    }

    #[test]
    fn two_machines_balance_their_modelled_times() {
        let w = Weights {
            window: 100,
            worker: 0,
            coordinator: 0,
            ..Weights::FITTED
        };
        let placed = place(&flat(100, 1 << 20), 1, 1 << 20, &w);
        assert_eq!(placed.cuts, vec![50]);
        // Each window costs its cycles' 100 and the 1 every window carries.
        assert_eq!(placed.times, vec![5050, 5050]);
        // A coordinator's fixed term moves the cut toward it by half the term.
        let w = Weights {
            coordinator: 1000,
            ..w
        };
        assert_eq!(place(&flat(100, 1 << 20), 1, 1 << 20, &w).cuts, vec![55]);
    }

    #[test]
    fn a_costly_call_moves_the_cut_away_from_its_window() {
        let w = Weights {
            window: 100,
            ecrec: 50,
            worker: 0,
            coordinator: 0,
            ..Weights::FITTED
        };
        let mut counts = flat(100, 1 << 20);
        for calls in &mut counts.calls[..10] {
            bump(calls, ECREC);
            bump(calls, ECREC);
        }
        // 10 windows at 201 each against 101: the worker's first 10 cost
        // 2010, so it takes 5 windows fewer than half.
        assert_eq!(place(&counts, 1, 1 << 20, &w).cuts, vec![45]);
    }

    #[test]
    fn the_cut_respects_the_floor_and_leaves_the_coordinator_a_window() {
        let w = Weights {
            window: 100,
            worker: 0,
            coordinator: 1_000_000,
            ..Weights::FITTED
        };
        // Everything would go to the worker: it keeps one window short of the
        // block's end.
        assert_eq!(place(&flat(100, 1 << 20), 1, 1 << 20, &w).cuts, vec![99]);
        let w = Weights {
            coordinator: 0,
            worker: 1_000_000,
            ..w
        };
        // Everything would go to the coordinator: the worker keeps the floor.
        assert_eq!(
            place(&flat(100, 1 << 20), 1, 1 << 20, &w).cuts,
            vec![floor_windows(1 << 20)]
        );
        // A short block has no floor.
        assert_eq!(place(&flat(8, 1 << 20), 1, 1 << 20, &w).cuts, vec![1]);
    }

    #[test]
    fn several_workers_share_by_the_same_bound() {
        let w = Weights {
            window: 100,
            worker: 0,
            coordinator: 0,
            ..Weights::FITTED
        };
        let placed = place(&flat(120, 4), 3, 4, &w);
        assert_eq!(placed.cuts.len(), 3);
        assert!(placed.times.iter().all(|&t| t == 3030), "{placed:?}");
    }

    #[test]
    fn the_rule_is_a_function_of_its_counts() {
        let mut counts = flat(77, 1 << 20);
        for (i, calls) in counts.calls.iter_mut().enumerate() {
            for _ in 0..i % 7 {
                bump(calls, KECCAK);
            }
            if i % 5 == 0 {
                bump(calls, ECREC);
            }
        }
        let a = place(&counts, 1, 1 << 20, &Weights::FITTED);
        let b = place(&counts.clone(), 1, 1 << 20, &Weights::FITTED);
        assert_eq!(a, b);
    }

    #[test]
    fn the_even_fallback_cut_gives_each_machine_as_many_windows() {
        assert_eq!(even(116, 1), vec![58]);
        assert_eq!(even(9, 1), vec![4]);
        assert_eq!(even(1, 1), vec![1]);
        assert_eq!(even(120, 3), vec![30, 60, 90]);
        assert_eq!(even(3, 3), vec![1, 2, 3]);
    }

    /// The bound a late range runs ahead by never passes the cut the rule
    /// takes at the end, whatever the block: windows of random cost, with
    /// and without fixed terms, a short block and a long one.
    #[test]
    fn the_late_bound_never_passes_the_final_cut() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for case in 0..200 {
            let n = 1 + (next() % 300) as usize;
            let mut counts = Counts::default();
            for _ in 0..n {
                let mut calls = EcallCounts::default();
                for _ in 0..next() % 40 {
                    bump(&mut calls, KECCAK256);
                }
                if next() % 9 == 0 {
                    bump(&mut calls, ECREC);
                }
                counts.cycles.push(1 + next() % (1 << 20));
                counts.calls.push(calls);
            }
            let w = Weights {
                worker: next() % 2_000_000,
                coordinator: next() % 2_000_000,
                ..Weights::FITTED
            };
            let cut = place(&counts, 1, 1 << 20, &w).cuts[0];
            let mut lower = Lower::new();
            let mut partial = Counts::default();
            for i in 0..n {
                partial.cycles.push(counts.cycles[i]);
                partial.calls.push(counts.calls[i].clone());
                let bound = lower.advance(&partial, 1 << 20, 1, &w);
                assert!(
                    bound <= cut,
                    "case {case}: bound {bound} past cut {cut} at {i} of {n}"
                );
            }
        }
    }

    /// The pass over a test program, twice: the same counts both times, its
    /// cycles the run's, its ECALLs seen.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn the_count_pass_is_deterministic_and_counts_every_cycle() {
        let elf = crate::test_utils::asm_elf_bytes("test_commit_split");
        let program = Elf::load(&elf).expect("the test program");
        let a = count(&program, &[], 4, |_| {}).expect("the pass");
        let b = count(&program, &[], 4, |_| {}).expect("the pass");
        assert_eq!(a, b);
        assert!(a.windows() > 1);
        assert!(a.cycles[..a.windows() - 1].iter().all(|&c| c == 4));
        assert!(a.calls.iter().map(|c| c.other).sum::<u64>() > 0, "{a:?}");
    }

    /// The pass and the rule over real blocks, named by
    /// `LV_CUT_BLOCKS=elf:input[,elf:input...]`: their counts, a window a
    /// line, and the cut the fitted weights take. Prints only.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    #[ignore = "reads real blocks named by LV_CUT_BLOCKS"]
    fn print_the_rule_on_named_blocks() {
        let Ok(blocks) = std::env::var("LV_CUT_BLOCKS") else {
            return;
        };
        let window = 1 << BLOCK_WINDOW_LOG2;
        for block in blocks.split(',') {
            let (elf, input) = block.split_once(':').expect("elf:input");
            let program = Elf::load(&std::fs::read(elf).unwrap()).unwrap();
            let input = std::fs::read(input).unwrap();
            let t = Instant::now();
            let counts = count(&program, &input, window, |_| {}).expect("the pass");
            let seconds = t.elapsed().as_secs_f64();
            for i in 0..counts.windows() {
                let c = &counts.calls[i];
                println!(
                    "CUT WINDOW {block} {i} cycles={} keccak={} keccak256={} ecrec={} ecsm={} memcpy={} other={}",
                    counts.cycles[i],
                    c.of(KECCAK),
                    c.of(KECCAK256),
                    c.of(ECREC),
                    c.of(ECSM),
                    c.of(DMA_MEMCPY),
                    c.other
                );
            }
            let placed = place(&counts, 1, window, &Weights::FITTED);
            println!("{block}: {}", describe(&counts, &placed, seconds));
        }
    }
}
