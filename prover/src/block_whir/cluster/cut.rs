//! Automatic cuts use the same state-only count pass on every host. It counts cycles and expensive
//! accelerator calls per window. [`place`] chooses the first cut minimizing the latest leaf's
//! estimated arrival at the join, including transfer and coordinator work; on two machines a
//! light block then moves that cut [`LIGHT_SHIFT`] windows left ([`light_block_cut`]). `range::assemble`
//! rejects a receipt whose range disagrees with the coordinator's cut. Proof verification accepts
//! any valid partition.

use super::*;
use executor::vm::fast::{EcallCounts, FastExecutor};

/// The syscall numbers the cost model weighs (`syscalls/src/syscalls.rs`).
const KECCAK: u64 = u64::MAX - 1;
const KECCAK256: u64 = u64::MAX - 4;
const ECSM: u64 = u64::MAX - 10;
const ECREC: u64 = u64::MAX - 11;
const DMA_MEMCPY: u64 = u64::MAX - 29;

/// The call classes whose tables the word memory format builds beside their
/// cycles: SHA-256 compressions, 256-bit arithmetic (multiply/add/subtract
/// mod, wide multiply-add, division) and the field calls (BLS12-381's and
/// BN254's base fields and quadratic extensions). Counted by the pass as
/// every call numbered from `u64::MAX - 31` up.
const SHA256: u64 = executor::vm::instruction::execution::SHA256_SYSCALL_NUMBER;
const ARITH256: [u64; 3] = [
    executor::arith::ARITH256_SYSCALL_NUMBER,
    executor::arith::ARITH256_WIDE_SYSCALL_NUMBER,
    executor::arith::ARITH256_DIV_SYSCALL_NUMBER,
];
const FIELD: [u64; 4] = [
    executor::fp381::FP381_SYSCALL_NUMBER,
    executor::fp381::FP2_381_SYSCALL_NUMBER,
    executor::fp381::FP254_SYSCALL_NUMBER,
    executor::fp381::FP2_254_SYSCALL_NUMBER,
];
/// The bn254 multiplication call: its call row and its steps' rows.
const BN254: u64 = executor::bn254::BN254_SYSCALL_NUMBER;

/// A window's calls of each class [`SHA256`], [`ARITH256`], [`FIELD`].
fn sha256_calls(calls: &EcallCounts) -> u64 {
    calls.of(SHA256)
}

fn arith256_calls(calls: &EcallCounts) -> u64 {
    ARITH256.iter().map(|&n| calls.of(n)).sum()
}

fn field_calls(calls: &EcallCounts) -> u64 {
    FIELD.iter().map(|&n| calls.of(n)).sum()
}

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
    /// One SHA-256 compression.
    pub sha256: u64,
    /// One 256-bit arithmetic call.
    pub arith256: u64,
    /// One field call.
    pub field: u64,
    /// One bn254 multiplication (a dense scalar: about 379 step rows).
    pub bn254: u64,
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
    /// Default cut weights estimate windows, accelerator calls, and the fixed cost from leaf
    /// completion to join readiness. They model the coordinator and worker roles separately.
    pub const FITTED: Self = Self {
        window: 35_140,
        keccak: 0,
        keccak256: 179,
        ecrec: 1_000,
        ecsm: 0,
        memcpy: 0,
        // Not fitted: the blocks above make none of these calls.
        sha256: 0,
        arith256: 0,
        // One microsecond a call, from a fixed-cut sweep of 26427147 (794,080 field
        // calls) on the 160-bit ext4 pair: cut 39 left the coordinator's leaf 0.95 s
        // behind the worker's and walled 11.13 s; cut 42 walled 10.50 s and 45 10.52 s.
        // This weight places 42; blocks without field calls keep their cuts.
        field: 1,
        // Fit from the two-machine leaf end times of blocks 26427147 and
        // 26551942, with the model's time scale calibrated on zero-call blocks.
        bn254: 1_100,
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
            + w.sha256 * sha256_calls(calls)
            + w.arith256 * arith256_calls(calls)
            + w.field * field_calls(calls)
            + w.bn254 * calls.of(BN254)
    }

    fn total(&self, f: impl Fn(&EcallCounts) -> u64) -> u64 {
        self.calls.iter().map(f).sum()
    }
}

/// What a worker that starts before its cut is known may run ahead by: once
/// the pass has seen more than twice this many cycles, every cut [`place`]
/// and [`place_staged`] can take is at least this many cycles in. The sum
/// rule on two machines takes [`ONE_WORKER_FLOOR_CYCLES`] instead.
pub(super) const FLOOR_CYCLES: usize = 1 << 24;

/// [`FLOOR_CYCLES`] for the sum rule with one worker: thirteen windows of
/// 2^20, where the light-block cut ([`light_block_cut`]) measured fastest on
/// light blocks and sixteen held it back.
const ONE_WORKER_FLOOR_CYCLES: usize = 13 << 20;

/// Below this many windows a two-machine block is light: [`place`] gives the
/// worker [`LIGHT_SHIFT`] windows fewer than the sum rule. Measured on the
/// n20 + n24 pair (compression 4): the sum rule's cut gives the worker about
/// three windows too many on blocks of 35-53 windows, and is already at the
/// measured best on the larger blocks 25481021 and 26427147.
const LIGHT_WINDOWS: usize = 60;

/// The windows a light block's cut moves to the coordinator.
const LIGHT_SHIFT: usize = 3;

/// The fewest windows the light-block shift leaves the worker, if the
/// floor is lower (it is not from [`LIGHT_FROM_WINDOWS`] on, where the
/// one-worker floor holds).
const LIGHT_MIN_WINDOWS: usize = 2;

/// The fewest windows a light block has: below it [`place`] keeps the sum
/// rule's cut. Measured on the n20 + n24 pair on blocks of 15-23 windows:
/// the shift lost up to 0.12 s where the two leaves already finish together,
/// and on block 26602446 (21 windows, cut 7 -> 4) it made the final wrap
/// proof 0.1 s slower, a cost of the cut that the sum rule does not model.
/// It is where the floor starts to hold ([`floor_holds`]) on blocks of
/// 2^20-cycle windows, so below it the cut is the one before the light rule.
const LIGHT_FROM_WINDOWS: usize = 33;

/// The light-block cut: on two machines and from [`LIGHT_FROM_WINDOWS`] up
/// to (not including) [`LIGHT_WINDOWS`] windows, `cut` less [`LIGHT_SHIFT`],
/// never below `lowest` nor [`LIGHT_MIN_WINDOWS`] (nor above `cut`); else
/// `cut`. The result is never below `cut` less the shift, which keeps the
/// late bound ([`Lower`]) at or below it.
fn light_block_cut(cut: usize, n: usize, lowest: usize) -> usize {
    if (LIGHT_FROM_WINDOWS..LIGHT_WINDOWS).contains(&n) {
        cut.saturating_sub(LIGHT_SHIFT)
            .max(LIGHT_MIN_WINDOWS.min(cut))
            .max(lowest)
    } else {
        cut
    }
}

/// [`FLOOR_CYCLES`] in windows (at least one).
pub(super) fn floor_windows(window: usize) -> usize {
    (FLOOR_CYCLES / window).max(1)
}

/// Whether a block of `n` windows is long enough for the sum rule's floor:
/// more than twice [`floor_windows`], for every worker count. The one-worker
/// floor is lower ([`sum_floor_windows`]) but holds from the same length, so
/// a shorter block takes the same cut as with the sixteen-window floor.
/// [`place`] and [`Lower`] take the same test, so the late bound never
/// reaches the floor on a block whose cut may be below it.
fn floor_holds(n: usize, window: usize) -> bool {
    n > 2 * floor_windows(window)
}

/// The sum rule's floor in windows: [`ONE_WORKER_FLOOR_CYCLES`] for one
/// worker, else [`floor_windows`].
fn sum_floor_windows(window: usize, workers: usize) -> usize {
    if workers == 1 {
        (ONE_WORKER_FLOOR_CYCLES / window).max(1)
    } else {
        floor_windows(window)
    }
}

/// The most cycles a count runs: the block's clock limit, past which no block
/// proves (`HISTORY_MAX_CYCLES + 1`, the CPU rows a block may have).
const MAX_COUNT_CYCLES: u64 = executor::vm::history::HISTORY_MAX_CYCLES + 1;

/// When a count gives up, read before each window: past its attempt's
/// deadline, once its attempt is cancelled, or once it has run
/// [`MAX_COUNT_CYCLES`] without the guest halting. Each ends the count with
/// the attempt's error; the count is not restarted.
#[derive(Clone, Copy)]
pub(crate) struct Stop<'a> {
    deadline: Option<Instant>,
    cancelled: &'a dyn Fn() -> bool,
    max_cycles: u64,
}

fn never() -> bool {
    false
}

impl<'a> Stop<'a> {
    /// No deadline and no cancellation: the clock limit alone (a count with
    /// no attempt around it, the local reference's).
    pub(crate) const UNBOUNDED: Stop<'static> = Stop {
        deadline: None,
        cancelled: &never,
        max_cycles: MAX_COUNT_CYCLES,
    };

    /// The attempt's deadline and its cancellation.
    pub(crate) fn new(deadline: Instant, cancelled: &'a dyn Fn() -> bool) -> Self {
        Self {
            deadline: Some(deadline),
            cancelled,
            max_cycles: MAX_COUNT_CYCLES,
        }
    }

    /// A test's clock limit in place of the block's.
    #[cfg(test)]
    pub(crate) fn with_max_cycles(self, max_cycles: u64) -> Self {
        Self { max_cycles, ..self }
    }

    /// The cycles the next window may run, at most `window` with `seen`
    /// cycles run so far, or why the count ends here.
    fn window(&self, window: usize, seen: u64) -> Result<usize, Error> {
        let stopped = |why: &str| Err(Error::Prover(format!("the cut's count stopped: {why}")));
        if (self.cancelled)() {
            return stopped("its attempt was cancelled");
        }
        if self
            .deadline
            .is_some_and(|deadline| Instant::now() >= deadline)
        {
            return stopped("its attempt's deadline passed");
        }
        match self.max_cycles.saturating_sub(seen) {
            0 => stopped(&format!("the guest ran {seen} cycles without halting")),
            left => Ok(usize::try_from(left).map_or(window, |left| window.min(left))),
        }
    }
}

/// Why [`count`] gave no counts.
#[derive(Debug)]
pub(super) enum CountEnd {
    /// The translated pass could not be built, or its run failed: the plain
    /// interpreter counts the windows ([`even_cuts`]).
    Refused(Error),
    /// The attempt's own end ([`Stop`]): no recount.
    Stopped(Error),
}

/// The count pass: the block's state-only run, a window at a time.
/// `on_window(seen)` is called after each window with the windows counted
/// so far. `stop` is read before each window.
pub(super) fn count(
    program: &Elf,
    input: &[u8],
    window: usize,
    stop: &Stop<'_>,
    mut on_window: impl FnMut(&Counts),
) -> Result<Counts, CountEnd> {
    let failed = |e: executor::vm::execution::ExecutorError| {
        CountEnd::Refused(Error::Prover(format!("the cut's count pass: {e}")))
    };
    let mut vm = new_pass(program, input).map_err(failed)?;
    // Whether the pass runs native code: an image refused (over the
    // translator's caps, or its mapping denied) leaves the interpreter.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    eprintln!(
        "BLOCK CLUSTER CUT PASS ENGINE: {} native code bytes (0: the interpreter)",
        vm.translated_code_bytes()
    );
    vm.enable_ecall_counts();
    let mut counts = Counts::default();
    let mut before = EcallCounts::default();
    let mut seen = 0;
    loop {
        let limit = stop.window(window, seen).map_err(CountEnd::Stopped)?;
        let cycles = advance(&mut vm, limit).map_err(failed)?;
        if cycles == 0 {
            break;
        }
        seen += cycles as u64;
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
    if math::env_word::switch_or("LV_CUT_PASS_REFUSES", false) {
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

/// When windows are fewer than machines, place strictly increasing cuts from `lowest`, including
/// cuts past the block end. The terminal range owns the halting window. Keep the cuts distinct so
/// its owner label can count earlier ranges that own windows.
fn short_block(n: usize, workers: usize, lowest: usize) -> (Vec<usize>, Vec<usize>) {
    let cuts: Vec<usize> = (0..workers).map(|k| lowest + k).collect();
    let last = n.saturating_sub(1);
    let bounds = std::iter::once(0)
        .chain(cuts.iter().map(|&cut| cut.min(last)))
        .chain(std::iter::once(n))
        .collect();
    (cuts, bounds)
}

/// The cut for `workers` workers and the coordinator over `counts`: of all
/// cuts that leave every machine at least one window and the first range at
/// least [`sum_floor_windows`] (when the block is long enough for it), the one
/// whose largest modelled time is smallest; the first on a tie. On two
/// machines that cut then goes through [`light_block_cut`], so a light block's
/// cut sits [`LIGHT_SHIFT`] windows left of that minimum (never below the
/// floor). A block of fewer windows than machines takes [`short_block`]'s
/// cuts. Integer arithmetic only: the same counts give the same cut on every
/// machine.
pub(super) fn place(counts: &Counts, workers: usize, window: usize, w: &Weights) -> Placed {
    let n = counts.windows();
    let machines = workers + 1;
    let cost: Vec<u64> = (0..n).map(|i| counts.cost(i, window, w)).collect();
    let mut prefix = vec![0u64; n + 1];
    for i in 0..n {
        prefix[i + 1] = prefix[i] + cost[i];
    }
    let floor = sum_floor_windows(window, workers);
    let lowest = if floor_holds(n, window) { floor } else { 1 };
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
        let (cuts, bounds) = short_block(n, workers, lowest);
        let times = (0..machines)
            .map(|k| time(k, bounds[k], bounds[k + 1]))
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
    // smaller range, then the light-block cut.
    let cuts = if workers == 1 {
        let first = (lowest..cuts[0]).find(|&c| time(0, 0, c) <= hi && time(1, c, n) <= hi);
        vec![light_block_cut(first.unwrap_or(cuts[0]), n, lowest)]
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

/// One stage's time over a range of windows, in microseconds: `fixed` once,
/// plus each window's 1, its cycles' share of a full window and its costly
/// calls. Every window adds at least 1, so a range's time grows strictly
/// with every window it takes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Form {
    pub fixed: u64,
    pub window: u64,
    pub keccak: u64,
    pub keccak256: u64,
    pub ecrec: u64,
    pub ecsm: u64,
    pub memcpy: u64,
    pub sha256: u64,
    pub arith256: u64,
    pub field: u64,
    pub bn254: u64,
}

impl Form {
    /// Window `i`'s share.
    fn of(&self, counts: &Counts, i: usize, window: usize) -> u64 {
        let calls = &counts.calls[i];
        1 + self.window * counts.cycles[i] / window as u64
            + self.keccak * calls.of(KECCAK)
            + self.keccak256 * calls.of(KECCAK256)
            + self.ecrec * calls.of(ECREC)
            + self.ecsm * calls.of(ECSM)
            + self.memcpy * calls.of(DMA_MEMCPY)
            + self.sha256 * sha256_calls(calls)
            + self.arith256 * arith256_calls(calls)
            + self.field * field_calls(calls)
            + self.bn254 * calls.of(BN254)
    }

    /// The running sums of each window's share: `sums[c]` over windows
    /// `0..c`.
    fn sums(&self, counts: &Counts, window: usize) -> Vec<u64> {
        let mut sums = Vec::with_capacity(counts.windows() + 1);
        sums.push(0);
        for i in 0..counts.windows() {
            let last = *sums.last().unwrap();
            sums.push(last + self.of(counts, i, window));
        }
        sums
    }

    fn extend(&self, sums: &mut Vec<u64>, counts: &Counts, window: usize) {
        while sums.len() <= counts.windows() {
            let i = sums.len() - 1;
            let last = sums[i];
            sums.push(last + self.of(counts, i, window));
        }
    }
}

/// A weights file's `key value` lines ([`Staged::from_text`]), each key
/// taken once.
struct Terms(std::collections::BTreeMap<String, String>);

impl Terms {
    fn read(text: &str) -> Result<Self, String> {
        let mut values = std::collections::BTreeMap::new();
        for line in text.lines() {
            let line = line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let mut words = line.split_whitespace();
            let (Some(key), Some(value), None) = (words.next(), words.next(), words.next()) else {
                return Err(format!("cut weights: not a `key value` line: {line}"));
            };
            if values.insert(key.to_string(), value.to_string()).is_some() {
                return Err(format!("cut weights: {key} twice"));
            }
        }
        Ok(Self(values))
    }

    /// The term `key`, or `default` when left out (`None`: required).
    fn int(&mut self, key: &str, default: Option<u64>) -> Result<u64, String> {
        match (self.0.remove(key), default) {
            (None, Some(default)) => Ok(default),
            (None, None) => Err(format!("cut weights: missing {key}")),
            (Some(v), _) => v
                .parse::<u64>()
                .map_err(|_| format!("cut weights: {key} is not a non-negative integer")),
        }
    }

    fn flag(&mut self, key: &str) -> Result<bool, String> {
        match self.int(key, None)? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(format!("cut weights: {key} is not 0 or 1")),
        }
    }

    fn form(&mut self, name: &str) -> Result<Form, String> {
        let mut term = |t: &str, default| self.int(&format!("{name}.{t}"), default);
        Ok(Form {
            fixed: term("fixed", None)?,
            window: term("window", None)?,
            keccak: term("keccak", Some(0))?,
            keccak256: term("keccak256", Some(0))?,
            ecrec: term("ecrec", Some(0))?,
            ecsm: term("ecsm", Some(0))?,
            memcpy: term("memcpy", Some(0))?,
            sha256: term("sha256", Some(0))?,
            arith256: term("arith256", Some(0))?,
            field: term("field", Some(0))?,
            bn254: term("bn254", Some(0))?,
        })
    }
}

/// Two-stage cut model in microseconds, measured on the coordinator's clock. For cut `c`, the
/// worker owns `0..c` and the coordinator owns `c..n` after replaying the prefix without a trace.
///
/// The binding point waits for the coordinator's finish, the worker's receipts, and global
/// commitments built from the worker's counts. From there each side proves its leaf, and the worker
/// transfers its leaf to the join. Minimize the binding time plus the later of the two remaining
/// paths. Fit the terms from stage timings with `scripts/cluster_cut_fit.py`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Staged {
    /// The weights' name, printed on the cut's line by every machine.
    pub id: String,
    pub worker_before: Form,
    pub coordinator_before: Form,
    /// The coordinator's prefix, a window.
    pub prefix: u64,
    /// The worker's last streamed commit to its counts at the coordinator.
    pub counts_flight: u64,
    /// The counts in to the global groups committed.
    pub globals: u64,
    /// The coordinator's last streamed commit to its seal being ready (its
    /// finish groups, the plan, the prepared roots, the receipts' layout).
    pub coordinator_tail: u64,
    /// The worker's last streamed commit to its last receipt in.
    pub worker_tail: u64,
    /// Bind to the worker's leaf proved (openings, leaf).
    pub worker_after: Form,
    /// The worker's leaf to its leg ready in the join.
    pub leaf_flight: u64,
    /// Bind to the coordinator's leg ready in the join.
    pub coordinator_after: Form,
}

impl Staged {
    /// Default weights apply to their fitted host roles and execution settings. Supply
    /// `cut-weights` for another setup.
    pub(crate) fn fitted() -> Self {
        Self {
            id: "fit-25368371-25475471-25481021-aot1-card1".into(),
            worker_before: Form {
                fixed: 638_703,
                window: 36_991,
                ..Form::default()
            },
            coordinator_before: Form {
                fixed: 711_780,
                window: 23_326,
                ..Form::default()
            },
            prefix: 3_625,
            counts_flight: 385_810,
            globals: 140_714,
            coordinator_tail: 382_258,
            worker_tail: 217_840,
            worker_after: Form {
                fixed: 522_906,
                window: 65_126,
                ..Form::default()
            },
            leaf_flight: 474_778,
            coordinator_after: Form {
                fixed: 850_745,
                window: 48_122,
                ..Form::default()
            },
        }
    }

    /// What the late bound and the argmin rely on: a window costs the
    /// coordinator at least as much traced as in its prefix.
    fn check(&self) -> Result<(), String> {
        if self.prefix > self.coordinator_before.window {
            return Err(format!(
                "cut weights {}: the prefix a window ({} us) exceeds the coordinator's traced window ({} us)",
                self.id, self.prefix, self.coordinator_before.window
            ));
        }
        Ok(())
    }

    /// The weights from their file (`cluster_cut_fit.py`'s weights output):
    /// a `key value` line a term, `#` comments, every term in integer
    /// microseconds. Keys: `id`, `prefix`, `counts_flight`,
    /// `globals`, `coordinator_tail`, `worker_tail`, `leaf_flight`, and for
    /// each form (`worker_before`, `coordinator_before`, `worker_after`,
    /// `coordinator_after`) `<form>.fixed` and `<form>.window`, with
    /// `<form>.keccak`, `.keccak256`, `.ecrec`, `.ecsm`, `.memcpy`,
    /// `.sha256`, `.arith256`, `.field`, `.bn254` 0 when
    /// left out. An unknown key, a repeated one or a missing one refuses the
    /// file. (A line format: the prover carries no JSON reader.)
    pub(crate) fn from_text(text: &str) -> Result<Self, String> {
        let mut terms = Terms::read(text)?;
        let worker_before = terms.form("worker_before")?;
        let coordinator_before = terms.form("coordinator_before")?;
        let worker_after = terms.form("worker_after")?;
        let coordinator_after = terms.form("coordinator_after")?;
        // Older files include two stack flags. Accept them without selecting a
        // different cut model.
        for key in ["stack.coordinator_translated", "stack.prepared_on_card"] {
            if terms.0.contains_key(key) {
                terms.flag(key)?;
            }
        }
        let weights = Self {
            worker_before,
            coordinator_before,
            prefix: terms.int("prefix", None)?,
            counts_flight: terms.int("counts_flight", None)?,
            globals: terms.int("globals", None)?,
            coordinator_tail: terms.int("coordinator_tail", None)?,
            worker_tail: terms.int("worker_tail", None)?,
            worker_after,
            leaf_flight: terms.int("leaf_flight", None)?,
            coordinator_after,
            id: terms
                .0
                .remove("id")
                .filter(|id: &String| id.len() <= 64)
                .ok_or("cut weights: missing id, or longer than 64 bytes")?,
        };
        if let Some(key) = terms.0.keys().next() {
            return Err(format!("cut weights: unknown key {key}"));
        }
        weights.check()?;
        Ok(weights)
    }

    /// The weights as [`Self::from_text`] reads them.
    #[cfg(test)]
    pub(crate) fn to_text(&self) -> String {
        let mut out = format!("id {}\n", self.id);
        for (name, f) in [
            ("worker_before", &self.worker_before),
            ("coordinator_before", &self.coordinator_before),
            ("worker_after", &self.worker_after),
            ("coordinator_after", &self.coordinator_after),
        ] {
            for (term, v) in [
                ("fixed", f.fixed),
                ("window", f.window),
                ("keccak", f.keccak),
                ("keccak256", f.keccak256),
                ("ecrec", f.ecrec),
                ("ecsm", f.ecsm),
                ("memcpy", f.memcpy),
                ("sha256", f.sha256),
                ("arith256", f.arith256),
                ("field", f.field),
                ("bn254", f.bn254),
            ] {
                out.push_str(&format!("{name}.{term} {v}\n"));
            }
        }
        for (key, v) in [
            ("prefix", self.prefix),
            ("counts_flight", self.counts_flight),
            ("globals", self.globals),
            ("coordinator_tail", self.coordinator_tail),
            ("worker_tail", self.worker_tail),
            ("leaf_flight", self.leaf_flight),
        ] {
            out.push_str(&format!("{key} {v}\n"));
        }
        out
    }
}

/// The rule a `windows auto` / `windows staged` topology places its cut by.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub(crate) enum CutRule {
    /// [`place`] under [`Weights::FITTED`] (`windows auto`).
    #[default]
    Sum,
    /// [`place_staged`] (`windows staged`).
    Staged(std::sync::Arc<Staged>),
}

impl CutRule {
    fn id(&self) -> &str {
        match self {
            Self::Sum => "sum-fitted-cl22-cl23-field1",
            Self::Staged(m) => &m.id,
        }
    }

    fn placement(&self) -> Placement<'_> {
        match self {
            Self::Sum => Placement::Sum(&Weights::FITTED),
            Self::Staged(model) => Placement::Staged(model),
        }
    }
}

enum Placement<'a> {
    Sum(&'a Weights),
    Staged(&'a Staged),
}

/// One range's sums of a form, `sums[b] - sums[a]` over windows `a..b`.
fn span(sums: &[u64], a: usize, b: usize) -> u64 {
    sums[b] - sums[a]
}

/// The model's sums over a block, each form's running sums.
struct StagedSums {
    worker_before: Vec<u64>,
    coordinator_before: Vec<u64>,
    worker_after: Vec<u64>,
    coordinator_after: Vec<u64>,
}

impl StagedSums {
    fn new(counts: &Counts, window: usize, m: &Staged) -> Self {
        Self {
            worker_before: m.worker_before.sums(counts, window),
            coordinator_before: m.coordinator_before.sums(counts, window),
            worker_after: m.worker_after.sums(counts, window),
            coordinator_after: m.coordinator_after.sums(counts, window),
        }
    }
}

/// The model's time for the worker ranges `bounds[k]..bounds[k+1]` (the
/// last range the coordinator's, `n` its end): the join's start, and each
/// machine's leg ready (workers first).
fn staged_time(m: &Staged, sums: &StagedSums, bounds: &[usize]) -> (u64, Vec<u64>) {
    let machines = bounds.len() - 1;
    let n = bounds[machines];
    let c = bounds[machines - 1];
    let coordinator = m.coordinator_before.fixed
        + span(&sums.coordinator_before, c, n)
        + m.prefix * c as u64
        + m.coordinator_tail;
    let workers = (0..machines - 1)
        .map(|k| m.worker_before.fixed + span(&sums.worker_before, bounds[k], bounds[k + 1]));
    let bind = workers
        .map(|e| e + (m.counts_flight + m.globals).max(m.worker_tail))
        .fold(coordinator, u64::max);
    let mut legs: Vec<u64> = (0..machines - 1)
        .map(|k| {
            bind + m.worker_after.fixed
                + span(&sums.worker_after, bounds[k], bounds[k + 1])
                + m.leaf_flight
        })
        .collect();
    legs.push(bind + m.coordinator_after.fixed + span(&sums.coordinator_after, c, n));
    (legs.iter().copied().max().unwrap(), legs)
}

/// The cut for `workers` workers and the coordinator under the two-stage
/// model ([`Staged`]): of all cuts that leave every machine at least one
/// window and the first range at least [`floor_windows`] (when the block is
/// long enough), the one whose join starts first; the first on a tie. With
/// several workers, each candidate coordinator start splits the windows
/// before it among the workers by the smallest largest worker time (before
/// and after Bind summed), then the model times the whole. A block of fewer
/// windows than machines takes [`short_block`]'s cuts. Integer arithmetic
/// only.
pub(super) fn place_staged(counts: &Counts, workers: usize, window: usize, m: &Staged) -> Placed {
    let n = counts.windows();
    let machines = workers + 1;
    let sums = StagedSums::new(counts, window, m);
    let floor = floor_windows(window);
    let lowest = if n > 2 * floor { floor } else { 1 };
    if n < machines {
        let (cuts, bounds) = short_block(n, workers, lowest);
        let (_, times) = staged_time(m, &sums, &bounds);
        return Placed { cuts, times };
    }
    let mut best: Option<(u64, Vec<usize>, Vec<u64>)> = None;
    for c in (lowest.max(workers))..n {
        let cuts = if workers == 1 {
            vec![c]
        } else {
            match split_workers(&sums, c, workers, lowest) {
                Some(mut cuts) => {
                    cuts.push(c);
                    cuts
                }
                None => continue,
            }
        };
        let mut bounds = vec![0];
        bounds.extend(cuts.iter().copied());
        bounds.push(n);
        let (t, times) = staged_time(m, &sums, &bounds);
        if best.as_ref().is_none_or(|(b, _, _)| t < *b) {
            best = Some((t, cuts, times));
        }
    }
    let (_, cuts, times) = best.expect("a block of at least as many windows as machines");
    Placed { cuts, times }
}

/// The first `workers - 1` cuts splitting windows `0..c` among `workers`
/// workers by the smallest largest worker time (before and after Bind
/// summed), the first at least `lowest`; `None` when they do not fit.
fn split_workers(sums: &StagedSums, c: usize, workers: usize, lowest: usize) -> Option<Vec<usize>> {
    let time =
        |a: usize, b: usize| span(&sums.worker_before, a, b) + span(&sums.worker_after, a, b);
    let greedy = |bound: u64| -> Option<Vec<usize>> {
        let mut cuts = Vec::with_capacity(workers - 1);
        let mut a = 0;
        for k in 0..workers - 1 {
            let least = if k == 0 { lowest.max(a + 1) } else { a + 1 };
            let most = c - (workers - 1 - k);
            if least > most || time(a, least) > bound {
                return None;
            }
            let mut b = least;
            while b < most && time(a, b + 1) <= bound {
                b += 1;
            }
            cuts.push(b);
            a = b;
        }
        (a < c && time(a, c) <= bound).then_some(cuts)
    };
    let (mut lo, mut hi) = (0u64, time(0, c) + 1);
    greedy(hi)?;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if greedy(mid).is_some() {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    greedy(hi)
}

/// [`Lower`] under the two-stage model, two machines: the largest `c` at
/// which, with the windows seen so far alone, the coordinator's side still
/// binds both meetings (its time to its seal ready at least the worker's
/// counts and receipts; its leg at least the worker's). Below it the join's
/// start falls strictly with every window the cut moves past (each window
/// costs the coordinator at least its prefix plus 1 traced, [`Staged::check`]);
/// the rest of the block only adds to the coordinator's side, so the final
/// cut is never below it.
struct LowerStaged {
    worker_before: Vec<u64>,
    coordinator_before: Vec<u64>,
    worker_after: Vec<u64>,
    coordinator_after: Vec<u64>,
    bound: usize,
}

impl LowerStaged {
    fn new() -> Self {
        Self {
            worker_before: vec![0],
            coordinator_before: vec![0],
            worker_after: vec![0],
            coordinator_after: vec![0],
            bound: 0,
        }
    }

    fn advance(&mut self, counts: &Counts, window: usize, workers: usize, m: &Staged) -> usize {
        m.worker_before
            .extend(&mut self.worker_before, counts, window);
        m.coordinator_before
            .extend(&mut self.coordinator_before, counts, window);
        m.worker_after
            .extend(&mut self.worker_after, counts, window);
        m.coordinator_after
            .extend(&mut self.coordinator_after, counts, window);
        let seen = counts.windows();
        let floor = floor_windows(window);
        if seen > 2 * floor {
            self.bound = self.bound.max(floor);
        }
        if workers == 1 && seen >= 2 {
            let binds = |c: usize| {
                let worker_seal = m.worker_before.fixed
                    + self.worker_before[c]
                    + (m.counts_flight + m.globals).max(m.worker_tail);
                let coordinator_seal = m.coordinator_before.fixed
                    + span(&self.coordinator_before, c, seen)
                    + m.prefix * c as u64
                    + m.coordinator_tail;
                let worker_leg = m.worker_after.fixed + self.worker_after[c] + m.leaf_flight;
                let coordinator_leg =
                    m.coordinator_after.fixed + span(&self.coordinator_after, c, seen);
                worker_seal <= coordinator_seal && worker_leg <= coordinator_leg
            };
            while self.bound + 1 < seen && binds(self.bound + 1) {
                self.bound += 1;
            }
        }
        self.bound
    }
}

/// The modelled cuts over the counted windows and their log line.
fn placed_cuts(
    counts: &Counts,
    workers: usize,
    window: usize,
    rule: &CutRule,
    seconds: f64,
) -> Vec<usize> {
    let placed = match rule.placement() {
        Placement::Sum(w) => place(counts, workers, window, w),
        Placement::Staged(m) => place_staged(counts, workers, window, m),
    };
    eprintln!("{}", describe(counts, &placed, seconds, rule.id()));
    placed.cuts
}

/// The cuts the rule places for `workers` workers over the block: the pass,
/// the selected model, and the log line. `stop` ends the pass and its
/// fallback ([`Stop`]).
pub(crate) fn rule_cuts(
    program: &Elf,
    input: &[u8],
    window: usize,
    workers: usize,
    rule: &CutRule,
    stop: &Stop<'_>,
) -> Result<Vec<usize>, Error> {
    let t = Instant::now();
    match count(program, input, window, stop, |_| {}) {
        Ok(counts) => Ok(placed_cuts(
            &counts,
            workers,
            window,
            rule,
            t.elapsed().as_secs_f64(),
        )),
        Err(CountEnd::Refused(refused)) => {
            even_cuts(program, input, window, workers, &refused, stop)
        }
        Err(CountEnd::Stopped(error)) => Err(error),
    }
}

/// The fallback when the count pass refuses (off Linux x86-64, or any error
/// of its run): the block's windows counted by the plain interpreter, and the
/// cuts that give each machine as many windows ([`even`]). Every machine that
/// refuses alike takes the same cuts, and the attempt goes on; one log line
/// says so. An error of the interpreter too (the guest's own), or its `stop`,
/// is the attempt's.
fn even_cuts(
    program: &Elf,
    input: &[u8],
    window: usize,
    workers: usize,
    refused: &Error,
    stop: &Stop<'_>,
) -> Result<Vec<usize>, Error> {
    let t = Instant::now();
    let windows = count_windows(program, input, window, stop)?;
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

/// The block's windows of `window` cycles, by the plain interpreter, `stop`
/// read before each window.
fn count_windows(
    program: &Elf,
    input: &[u8],
    window: usize,
    stop: &Stop<'_>,
) -> Result<usize, Error> {
    let failed = |e: executor::vm::execution::ExecutorError| {
        Error::Prover(format!("the cut's window count: {e}"))
    };
    let mut vm = FastExecutor::new(program, input.to_vec()).map_err(failed)?;
    let mut windows = 0;
    while vm.pc() != 0 {
        let limit = stop.window(window, vm.cycles())?;
        if vm.resume_with_limit(limit).map_err(failed)?.is_none() {
            break;
        }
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
/// least 1, so a cut at or before `c` leaves a larger largest time. Until
/// the pass has seen [`LIGHT_WINDOWS`] windows the block may be light, and
/// that window bound is lowered by the light-block shift ([`light_block_cut`]).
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
        let floor = sum_floor_windows(window, workers);
        if floor_holds(seen, window) {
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
            // Until the block is known not to be light, its cut may be the
            // light-block cut: the bound less its shift, never below the
            // floor (a block past twice the floor has the floor as `lowest`).
            // The light cut's window minimum only raises the final cut,
            // so this bound stays at or below it.
            if seen < LIGHT_WINDOWS {
                let least = if floor_holds(seen, window) { floor } else { 0 };
                return self.bound.saturating_sub(LIGHT_SHIFT).max(least);
            }
        }
        self.bound
    }
}

/// [`rule_cuts`] for a range that runs before its cut is known
/// ([`super::range::LateCut`]): the bound as the pass goes, then the cut that
/// range waits for (`side`), after `before` has seen it. Returns every cut.
/// `stop` ends the pass and its fallback ([`Stop`]).
#[allow(clippy::too_many_arguments)]
pub(super) fn place_late(
    program: &Elf,
    input: &[u8],
    window: usize,
    workers: usize,
    side: LateSide,
    late: &super::range::LateCut,
    rule: &CutRule,
    stop: &Stop<'_>,
    before: impl FnOnce(usize),
) -> Result<Vec<usize>, Error> {
    // A pass that starts late, so its range reaches the cut first.
    #[cfg(test)]
    if super::tcp::fault_is("slow-pass") {
        std::thread::sleep(std::time::Duration::from_millis(300));
    }
    let t = Instant::now();
    let placement = rule.placement();
    let mut lower = Lower::new();
    let mut staged = LowerStaged::new();
    let counts = count(program, input, window, stop, |counts| {
        // The block's size so far: a large block's kept pages go back.
        crate::alloc_purge::note_job_cycles(
            (counts.windows() as u64).saturating_mul(window as u64),
        );
        let bound = match &placement {
            Placement::Sum(w) => lower.advance(counts, window, workers, w),
            Placement::Staged(m) => staged.advance(counts, window, workers, m),
        };
        late.set_lower(bound);
    });
    let placed = match counts {
        Ok(counts) => Ok(placed_cuts(
            &counts,
            workers,
            window,
            rule,
            t.elapsed().as_secs_f64(),
        )),
        Err(CountEnd::Refused(refused)) => {
            even_cuts(program, input, window, workers, &refused, stop)
        }
        Err(CountEnd::Stopped(error)) => Err(error),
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
    late.set_placed(&cuts, cut);
    Ok(cuts)
}

/// The log line a read-out compares with a sweep's best cut.
pub(super) fn describe(counts: &Counts, placed: &Placed, seconds: f64, weights: &str) -> String {
    format!(
        "BLOCK CLUSTER CUT: windows {} · cycles {} · keccak {} · keccak256 {} · ecrec {} · ecsm {} · memcpy {} · sha256 {} · arith256 {} · field {} · bn254 {} · other ecalls {} · cut {:?} · modelled time a machine {:?} ms (workers first) · pass {seconds:.3}s · weights {weights}",
        counts.windows(),
        counts.cycles.iter().sum::<u64>(),
        counts.total(|c| c.of(KECCAK)),
        counts.total(|c| c.of(KECCAK256)),
        counts.total(|c| c.of(ECREC)),
        counts.total(|c| c.of(ECSM)),
        counts.total(|c| c.of(DMA_MEMCPY)),
        counts.total(sha256_calls),
        counts.total(arith256_calls),
        counts.total(field_calls),
        counts.total(|c| c.of(BN254)),
        counts.total(|c| c.other),
        placed.cuts,
        placed.times.iter().map(|&t| t / 1000).collect::<Vec<_>>(),
    )
}

/// `addi a0,a0,1; jal zero,-4`: a guest that never halts (a test's).
#[cfg(test)]
pub(super) fn endless() -> Elf {
    Elf {
        entry_point: 4,
        data: vec![executor::elf::Segment {
            base_addr: 4,
            values: vec![0x0015_0513, 0xffdf_f06f],
            is_executable: true,
        }],
    }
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

    /// The word memory format's call classes weigh in the cut, each call of
    /// a class by its class's weight: the 256-bit arithmetic calls' three
    /// numbers and the field calls' four each count as their class, and the
    /// bn254 multiplication as its own.
    ///
    /// Mutation: a class's numbers dropped from its sum (one arithmetic or
    /// field number left out).
    #[test]
    fn the_word_formats_calls_move_the_cut_by_their_class() {
        let w = Weights {
            window: 100,
            worker: 0,
            coordinator: 0,
            ..Weights::FITTED
        };
        for (class, numbers) in [
            ("sha256", &[SHA256][..]),
            ("arith256", &ARITH256[..]),
            ("field", &FIELD[..]),
            ("bn254", &[BN254][..]),
        ] {
            let w = Weights {
                sha256: if class == "sha256" { 25 } else { 0 },
                arith256: if class == "arith256" { 25 } else { 0 },
                field: if class == "field" { 25 } else { 0 },
                bn254: if class == "bn254" { 25 } else { 0 },
                ..w
            };
            for &number in numbers {
                let mut counts = flat(100, 1 << 20);
                for calls in &mut counts.calls[..10] {
                    for _ in 0..4 {
                        bump(calls, number);
                    }
                }
                // As two signature recoveries at 50 a window: 5 windows
                // fewer than half.
                assert_eq!(
                    place(&counts, 1, 1 << 20, &w).cuts,
                    vec![45],
                    "{class} call {}",
                    u64::MAX - number
                );
            }
        }
        // The cut line names each class's calls.
        let mut counts = flat(4, 1 << 20);
        bump(&mut counts.calls[0], SHA256);
        bump(&mut counts.calls[1], ARITH256[2]);
        bump(&mut counts.calls[2], FIELD[3]);
        bump(&mut counts.calls[2], FIELD[0]);
        bump(&mut counts.calls[3], BN254);
        let line = describe(&counts, &place(&counts, 1, 1 << 20, &w), 0.0, "w");
        assert!(
            line.contains("· sha256 1 · arith256 1 · field 2 · bn254 1 · other ecalls 0 ·"),
            "{line}"
        );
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
            vec![sum_floor_windows(1 << 20, 1)]
        );
        // A short block has no floor.
        assert_eq!(place(&flat(8, 1 << 20), 1, 1 << 20, &w).cuts, vec![1]);
    }

    /// Two machines below [`LIGHT_WINDOWS`] windows take the sum rule's cut
    /// less [`LIGHT_SHIFT`], never below the floor; from it on, the sum
    /// rule's cut. Flat windows and no fixed terms: the sum rule's cut is
    /// the earlier half, `floor(n / 2)`.
    ///
    /// Mutation: the shift dropped, the threshold moved, or the floor not
    /// kept.
    #[test]
    fn a_light_block_gives_the_worker_three_windows_fewer() {
        let window = 1 << 20;
        assert_eq!(sum_floor_windows(window, 1), 13);
        let w = Weights {
            window: 100,
            worker: 0,
            coordinator: 0,
            prefix: 0,
            ..Weights::FITTED
        };
        for (n, cut) in [
            (35, 14),
            (42, 18),
            (48, 21),
            (53, 23),
            (59, 26),
            (60, 30),
            (113, 56),
        ] {
            assert_eq!(
                place(&flat(n, window), 1, window, &w).cuts,
                vec![cut],
                "n {n}"
            );
        }
        // A sum-rule cut at or near the floor stays at the floor.
        let heavy = Weights {
            worker: 1_000_000,
            ..w
        };
        for n in [35, 42, 48, 53] {
            assert_eq!(
                place(&flat(n, window), 1, window, &heavy).cuts,
                vec![13],
                "n {n}"
            );
        }
        assert_eq!(place(&flat(113, window), 1, window, &heavy).cuts, vec![13]);
        // Several workers keep the sum rule's cuts.
        assert_eq!(place(&flat(48, window), 2, window, &w).cuts, vec![16, 32]);
        // Below [`LIGHT_FROM_WINDOWS`] (33) the cut is the one before the
        // light rule: no floor, no shift. Flat windows (half the block), a
        // worker term of about seven windows (a window costs 101:
        // `(n - 6) / 2`; 29 windows cut at 11, not the thirteen-window
        // floor), and a heavy worker (one window).
        let slow = Weights { worker: 700, ..w };
        for n in 14..=32 {
            assert_eq!(
                place(&flat(n, window), 1, window, &w).cuts,
                vec![n / 2],
                "n {n}"
            );
            assert_eq!(
                place(&flat(n, window), 1, window, &slow).cuts,
                vec![(n - 6) / 2],
                "slow, n {n}"
            );
            assert_eq!(
                place(&flat(n, window), 1, window, &heavy).cuts,
                vec![1],
                "heavy, n {n}"
            );
        }
        // From 33 windows the floor holds and the shift applies.
        assert_eq!(place(&flat(33, window), 1, window, &w).cuts, vec![13]);
        assert_eq!(place(&flat(33, window), 1, window, &slow).cuts, vec![13]);
        assert_eq!(place(&flat(33, window), 1, window, &heavy).cuts, vec![13]);
        // The window bounds: 32 keeps the cut, 33 and 59 shift it, 60 keeps
        // it; the shift never goes below the minimum nor above the cut.
        for n in [14, 26, 27, 32, LIGHT_WINDOWS] {
            assert_eq!(light_block_cut(20, n, 1), 20, "n {n}");
        }
        for n in [33, 59] {
            assert_eq!(light_block_cut(20, n, 1), 17, "n {n}");
            assert_eq!(light_block_cut(20, n, 13), 17, "n {n}");
            assert_eq!(light_block_cut(14, n, 13), 13, "n {n}");
        }
        for (cut, light) in [(1, 1), (2, 2), (3, 2), (4, 2), (5, 2), (6, 3), (9, 6)] {
            assert_eq!(light_block_cut(cut, 33, 1), light, "cut {cut}");
        }
        assert_eq!(light_block_cut(4, LIGHT_WINDOWS, 1), 4);
    }

    /// Several workers keep the sixteen-window floor, in the placement and in
    /// the late bound: 27 flat windows split 9 / 9 / 9 (a thirteen-window
    /// floor would force 13 / 13 / 1), and the bound reaches the floor only
    /// past 32 windows. The staged rule keeps it for one worker too (it takes
    /// no light-block shift): its one-worker cut on 27 flat windows is 10.
    ///
    /// Mutation: the one-worker floor for every worker count, or for the
    /// staged rule.
    #[test]
    fn several_workers_and_the_staged_rule_keep_the_sixteen_window_floor() {
        let window = 1 << 20;
        let counts = flat(27, window);
        assert_eq!(
            place(&counts, 2, window, &Weights::FITTED).cuts,
            vec![9, 18]
        );
        let staged = Staged::fitted();
        assert_eq!(place_staged(&counts, 1, window, &staged).cuts, vec![10]);
        let counts = flat(40, window);
        let mut lower = Lower::new();
        let mut lower_staged = LowerStaged::new();
        let mut partial = Counts::default();
        for i in 0..counts.windows() {
            partial.cycles.push(counts.cycles[i]);
            partial.calls.push(counts.calls[i].clone());
            let floor = if i + 1 > 32 { 16 } else { 0 };
            assert_eq!(
                lower.advance(&partial, window, 2, &Weights::FITTED),
                floor,
                "seen {}",
                i + 1
            );
            assert_eq!(
                lower_staged.advance(&partial, window, 2, &staged),
                floor,
                "staged, seen {}",
                i + 1
            );
        }
        assert_eq!(floor_windows(window), 16);
        assert_eq!(sum_floor_windows(window, 2), 16);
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
    fn the_even_fallback_cut_gives_each_machine_as_many_windows() {
        assert_eq!(even(116, 1), vec![58]);
        assert_eq!(even(9, 1), vec![4]);
        assert_eq!(even(1, 1), vec![1]);
        assert_eq!(even(120, 3), vec![30, 60, 90]);
        assert_eq!(even(3, 3), vec![1, 2, 3]);
    }

    /// ★ A block of fewer windows than machines, both rules, two to eight
    /// machines: one cut a worker, strictly increasing from the floor; with
    /// no floor on a block this short (windows of 2^20 cycles) the first `n - 1`
    /// workers take a window each, their cuts below `n`, and every other cut
    /// is past the block's end, so the last range starts at the halting
    /// window. Neither rule's late bound passes the first cut.
    ///
    /// Mutation: the earlier cut `min(k, n)` a worker (repeated cuts past the
    /// end, which the last range's owner labels refuse).
    #[test]
    fn a_block_shorter_than_its_machines_places_n_minus_one_workers() {
        let staged = Staged::fitted();
        for window in [1 << 20, 1 << 23] {
            let floor = floor_windows(window);
            for workers in 1..8 {
                for n in 1..=workers {
                    let counts = flat(n, window);
                    let lowest = if n > 2 * floor { floor } else { 1 };
                    let expected: Vec<usize> = (lowest..lowest + workers).collect();
                    let case = format!("window {window}, {workers} workers, {n} windows");
                    for placed in [
                        place(&counts, workers, window, &Weights::FITTED),
                        place_staged(&counts, workers, window, &staged),
                    ] {
                        assert_eq!(placed.cuts, expected, "{case}");
                        assert_eq!(placed.times.len(), workers + 1, "{case}");
                        if lowest == 1 {
                            assert!(placed.cuts[..n - 1].iter().all(|&c| c < n), "{case}");
                            assert!(placed.cuts[n - 1..].iter().all(|&c| c >= n), "{case}");
                        }
                    }
                    let (mut lower, mut lower_staged) = (Lower::new(), LowerStaged::new());
                    let mut partial = Counts::default();
                    for i in 0..n {
                        partial.cycles.push(counts.cycles[i]);
                        partial.calls.push(counts.calls[i].clone());
                        let bound = lower.advance(&partial, window, workers, &Weights::FITTED);
                        assert!(bound <= expected[0], "{case}: bound {bound}");
                        let bound = lower_staged.advance(&partial, window, workers, &staged);
                        assert!(bound <= expected[0], "{case}: staged bound {bound}");
                    }
                }
            }
        }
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
        // Blocks of 14..=60 windows, flat, across worker terms that put the
        // sum rule's cut from one window up to half the block: through the
        // length the floor holds from (33) and the light rule's bounds.
        for n in 14..=60 {
            for worker in [0, 300, 500, 700, 1_000, 1_500, 1_000_000] {
                let w = Weights {
                    window: 100,
                    worker,
                    coordinator: 0,
                    prefix: 0,
                    ..Weights::FITTED
                };
                let counts = flat(n, 1 << 20);
                let cut = place(&counts, 1, 1 << 20, &w).cuts[0];
                let mut lower = Lower::new();
                let mut partial = Counts::default();
                for i in 0..n {
                    partial.cycles.push(counts.cycles[i]);
                    partial.calls.push(counts.calls[i].clone());
                    let bound = lower.advance(&partial, 1 << 20, 1, &w);
                    assert!(
                        bound <= cut,
                        "n {n} worker {worker}: bound {bound} past cut {cut} at {i}"
                    );
                }
            }
        }
        for case in 0..400 {
            // Every other case a block of 14..=60 windows.
            let n = if case % 2 == 0 {
                14 + (next() % 47) as usize
            } else {
                1 + (next() % 300) as usize
            };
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

    fn xorshift(seed: u64) -> impl FnMut() -> u64 {
        let mut state = seed;
        move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        }
    }

    /// Random counts of `n` windows: full windows but the last, keccak-256
    /// calls and signature recoveries scattered.
    fn random_counts(n: usize, next: &mut impl FnMut() -> u64) -> Counts {
        let mut counts = Counts::default();
        for i in 0..n {
            let mut calls = EcallCounts::default();
            for _ in 0..next() % 40 {
                bump(&mut calls, KECCAK256);
            }
            if next().is_multiple_of(9) {
                bump(&mut calls, ECREC);
            }
            let cycles = if i + 1 == n {
                1 + next() % (1 << 20)
            } else {
                1 << 20
            };
            counts.cycles.push(cycles);
            counts.calls.push(calls);
        }
        counts
    }

    /// A random model that passes [`Staged::check`].
    fn random_model(next: &mut impl FnMut() -> u64) -> Staged {
        let mut form = |scale: u64| Form {
            fixed: next() % (3 * scale),
            window: 1 + next() % scale,
            keccak256: next() % 200,
            ecrec: next() % 2_000,
            ..Form::default()
        };
        let worker_before = form(50_000);
        let coordinator_before = form(50_000);
        let worker_after = form(60_000);
        let coordinator_after = form(60_000);
        Staged {
            id: "random".into(),
            prefix: next() % (coordinator_before.window + 1),
            worker_before,
            coordinator_before,
            counts_flight: next() % 800_000,
            globals: next() % 200_000,
            coordinator_tail: next() % 1_000_000,
            worker_tail: next() % 500_000,
            worker_after,
            leaf_flight: next() % 400_000,
            coordinator_after,
        }
    }

    /// The model's join start at cut `c`, computed window by window with no
    /// running sums: the reference [`place_staged`] is checked against.
    fn naive_time(counts: &Counts, window: usize, m: &Staged, c: usize) -> u64 {
        let n = counts.windows();
        let sum =
            |f: &Form, a: usize, b: usize| (a..b).map(|i| f.of(counts, i, window)).sum::<u64>();
        let worker = m.worker_before.fixed + sum(&m.worker_before, 0, c);
        let coordinator =
            m.coordinator_before.fixed + sum(&m.coordinator_before, c, n) + m.prefix * c as u64;
        let bind = (coordinator + m.coordinator_tail)
            .max(worker + m.counts_flight + m.globals)
            .max(worker + m.worker_tail);
        let worker_leg = m.worker_after.fixed + sum(&m.worker_after, 0, c) + m.leaf_flight;
        let coordinator_leg = m.coordinator_after.fixed + sum(&m.coordinator_after, c, n);
        bind + worker_leg.max(coordinator_leg)
    }

    /// The bound a late range runs ahead by under the two-stage model never
    /// passes the cut the rule takes at the end.
    #[test]
    fn the_staged_late_bound_never_passes_the_final_cut() {
        let mut next = xorshift(0x9e37_79b9_7f4a_7c15);
        let window = 1 << 20;
        for case in 0..300 {
            let n = 1 + (next() % 300) as usize;
            let counts = random_counts(n, &mut next);
            let m = random_model(&mut next);
            let cut = place_staged(&counts, 1, window, &m).cuts[0];
            let mut lower = LowerStaged::new();
            let mut partial = Counts::default();
            for i in 0..n {
                partial.cycles.push(counts.cycles[i]);
                partial.calls.push(counts.calls[i].clone());
                let bound = lower.advance(&partial, window, 1, &m);
                assert!(
                    bound <= cut,
                    "case {case}: bound {bound} past cut {cut} at {i} of {n}"
                );
            }
        }
    }

    /// The two meetings: while the counts' arrival sets Bind, a longer
    /// flight takes windows from the worker; while the legs set the join, a
    /// longer leaf flight does, and a longer coordinator tail (before Bind)
    /// then moves nothing; while the coordinator's seal sets Bind, its tail
    /// moves the cut nowhere either (it delays both legs alike).
    #[test]
    fn the_staged_cut_follows_the_binding_meeting() {
        let window = 1 << 20;
        let counts = flat(100, window);
        let form = |fixed, window| Form {
            fixed,
            window,
            ..Form::default()
        };
        let legs = Staged {
            id: "t".into(),
            worker_before: form(0, 30_000),
            coordinator_before: form(0, 30_000),
            prefix: 3_000,
            counts_flight: 0,
            globals: 0,
            coordinator_tail: 0,
            worker_tail: 0,
            worker_after: form(0, 40_000),
            leaf_flight: 0,
            coordinator_after: form(0, 40_000),
        };
        let cut = |m: &Staged| place_staged(&counts, 1, window, m).cuts[0];
        let base = cut(&legs);
        assert!(
            cut(&Staged {
                leaf_flight: 400_000,
                ..legs.clone()
            }) < base,
            "a longer leaf flight leaves the worker fewer windows"
        );
        assert_eq!(
            cut(&Staged {
                coordinator_tail: 100_000,
                ..legs.clone()
            }),
            base,
            "a coordinator tail that does not set Bind moves nothing"
        );
        // Bind set by the counts: the flight is long, the legs short.
        let counts_bind = Staged {
            counts_flight: 1_500_000,
            worker_after: form(0, 1_000),
            coordinator_after: form(0, 1_000),
            ..legs.clone()
        };
        let before = cut(&counts_bind);
        assert!(
            cut(&Staged {
                counts_flight: 2_500_000,
                ..counts_bind.clone()
            }) < before,
            "a longer counts flight leaves the worker fewer windows"
        );
    }

    /// Equal sides tie on two cuts: the first is taken. Every term fixed or
    /// nil, so each window weighs its 1 alone: on 11 windows the cuts 5 and
    /// 6 both start the join at the fixed legs plus 6.
    #[test]
    fn the_staged_cut_takes_the_first_of_a_tie() {
        let window = 1 << 20;
        let counts = flat(11, window);
        let fixed = |fixed| Form {
            fixed,
            ..Form::default()
        };
        let m = Staged {
            id: "t".into(),
            worker_before: fixed(0),
            coordinator_before: fixed(0),
            prefix: 0,
            counts_flight: 0,
            globals: 0,
            coordinator_tail: 0,
            worker_tail: 0,
            worker_after: fixed(1_000_000),
            leaf_flight: 0,
            coordinator_after: fixed(1_000_000),
        };
        assert_eq!(
            naive_time(&counts, window, &m, 5),
            naive_time(&counts, window, &m, 6)
        );
        assert!(naive_time(&counts, window, &m, 4) > naive_time(&counts, window, &m, 5));
        assert_eq!(place_staged(&counts, 1, window, &m).cuts, vec![5]);
    }

    #[test]
    fn staged_weights_round_trip_and_refuse_invalid_terms() {
        let m = Staged::fitted();
        let rule = CutRule::Staged(std::sync::Arc::new(m.clone()));
        assert!(matches!(rule.placement(), Placement::Staged(_)));
        assert!(matches!(CutRule::Sum.placement(), Placement::Sum(_)));
        let text = m.to_text();
        assert_eq!(Staged::from_text(&text).unwrap(), m);
        assert_eq!(
            Staged::from_text(&format!("# a comment\n{text}\n")).unwrap(),
            m
        );
        let refused = |text: String| assert!(Staged::from_text(&text).is_err(), "{text}");
        refused(text.replace(
            &format!("prefix {}", m.prefix),
            &format!("prefix {}", m.coordinator_before.window + 1),
        ));
        refused(text.replace("globals", "global"));
        refused(format!("{text}globals 1\n"));
        refused(text.replace(&format!("leaf_flight {}\n", m.leaf_flight), ""));
        refused(format!("{text}stack.prepared_on_card 2\n"));
        // The fit script's own output for these weights (its id renamed to
        // name the blocks) reads back to them.
        let from_script = "id fit-25368371-25475471-25481021-aot1-card1\nstack.coordinator_translated 1\nstack.prepared_on_card 1\nworker_before.fixed 638703\nworker_before.window 36991\nworker_before.keccak 0\nworker_before.keccak256 0\nworker_before.ecrec 0\nworker_before.ecsm 0\nworker_before.memcpy 0\ncoordinator_before.fixed 711780\ncoordinator_before.window 23326\ncoordinator_before.keccak 0\ncoordinator_before.keccak256 0\ncoordinator_before.ecrec 0\ncoordinator_before.ecsm 0\ncoordinator_before.memcpy 0\nworker_after.fixed 522906\nworker_after.window 65126\nworker_after.keccak 0\nworker_after.keccak256 0\nworker_after.ecrec 0\nworker_after.ecsm 0\nworker_after.memcpy 0\ncoordinator_after.fixed 850745\ncoordinator_after.window 48122\ncoordinator_after.keccak 0\ncoordinator_after.keccak256 0\ncoordinator_after.ecrec 0\ncoordinator_after.ecsm 0\ncoordinator_after.memcpy 0\nprefix 3625\ncounts_flight 385810\nglobals 140714\ncoordinator_tail 382258\nworker_tail 217840\nleaf_flight 474778\n";
        assert_eq!(Staged::from_text(from_script).unwrap(), Staged::fitted());
        // A call weight left out reads 0.
        let lean = text.replace(
            &format!("worker_before.ecrec {}\n", m.worker_before.ecrec),
            "",
        );
        assert_eq!(Staged::from_text(&lean).unwrap().worker_before.ecrec, 0);
        // The word format's call classes read back, each per form.
        let mut called = m.clone();
        called.worker_before.sha256 = 7;
        called.coordinator_after.arith256 = 11;
        called.worker_after.field = 13;
        called.coordinator_before.bn254 = 17;
        assert_eq!(Staged::from_text(&called.to_text()).unwrap(), called);
    }

    /// A count of a guest that never halts ends with the attempt's error at
    /// the clock limit, at its attempt's cancellation and at its deadline, in
    /// the translated pass and in the interpreter's window count alike (off
    /// Linux x86-64 the pass refuses and the interpreter counts); the pass's
    /// end is not counted again.
    ///
    /// Mutation: the clock limit, the cancellation or the deadline dropped
    /// from `Stop::window` (the count runs on to the block's clock limit, and
    /// the message names another end).
    #[test]
    fn a_count_of_a_guest_that_never_halts_stops_at_its_limit_cancellation_and_deadline() {
        let program = endless();
        let limited = Stop::UNBOUNDED.with_max_cycles(1 << 14);
        let error = count_windows(&program, &[], 1 << 10, &limited).unwrap_err();
        assert!(
            error.to_string().contains("16384 cycles without halting"),
            "{error}"
        );
        let error = rule_cuts(&program, &[], 1 << 10, 1, &CutRule::Sum, &limited).unwrap_err();
        assert!(error.to_string().contains("without halting"), "{error}");
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        assert!(matches!(
            count(&program, &[], 1 << 10, &limited, |_| {}),
            Err(CountEnd::Stopped(_))
        ));
        let cancelled = std::sync::atomic::AtomicBool::new(false);
        let stopped = || cancelled.load(std::sync::atomic::Ordering::Relaxed);
        let far = Instant::now() + std::time::Duration::from_secs(600);
        let start = Instant::now();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                std::thread::sleep(std::time::Duration::from_millis(100));
                cancelled.store(true, std::sync::atomic::Ordering::Relaxed);
            });
            let stop = Stop::new(far, &stopped);
            let error = rule_cuts(&program, &[], 1 << 12, 1, &CutRule::Sum, &stop).unwrap_err();
            assert!(error.to_string().contains("was cancelled"), "{error}");
        });
        let soon = Instant::now() + std::time::Duration::from_millis(100);
        let stop = Stop::new(soon, &never);
        let error = rule_cuts(&program, &[], 1 << 12, 1, &CutRule::Sum, &stop).unwrap_err();
        assert!(error.to_string().contains("deadline passed"), "{error}");
        assert!(start.elapsed() < std::time::Duration::from_secs(5));
    }

    /// The pass over a test program, twice: the same counts both times, its
    /// cycles the run's, its ECALLs seen.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn the_count_pass_is_deterministic_and_counts_every_cycle() {
        let elf = crate::test_utils::asm_elf_bytes("test_commit_split");
        let program = Elf::load(&elf).expect("the test program");
        let a = count(&program, &[], 4, &Stop::UNBOUNDED, |_| {}).expect("the pass");
        let b = count(&program, &[], 4, &Stop::UNBOUNDED, |_| {}).expect("the pass");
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
            let counts =
                count(&program, &input, window, &Stop::UNBOUNDED, |_| {}).expect("the pass");
            let seconds = t.elapsed().as_secs_f64();
            for i in 0..counts.windows() {
                let c = &counts.calls[i];
                println!(
                    "CUT WINDOW {block} {i} cycles={} keccak={} keccak256={} ecrec={} ecsm={} memcpy={} sha256={} arith256={} field={} bn254={} other={}",
                    counts.cycles[i],
                    c.of(KECCAK),
                    c.of(KECCAK256),
                    c.of(ECREC),
                    c.of(ECSM),
                    c.of(DMA_MEMCPY),
                    sha256_calls(c),
                    arith256_calls(c),
                    field_calls(c),
                    c.of(BN254),
                    c.other
                );
            }
            let placed = place(&counts, 1, window, &Weights::FITTED);
            println!(
                "{block}: {}",
                describe(&counts, &placed, seconds, "sum-fitted-cl22-cl23")
            );
            let staged = Staged::fitted();
            let placed = place_staged(&counts, 1, window, &staged);
            println!(
                "{block}: {}",
                describe(&counts, &placed, seconds, &staged.id)
            );
        }
    }
}
