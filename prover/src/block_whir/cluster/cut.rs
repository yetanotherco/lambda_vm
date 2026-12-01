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
    /// Fitted on N11 two-machine cut sweeps, blocks 25475471 / 25481021,
    /// jobs cl15, cl18 and cl19 (the stack without the early fill): the
    /// sweep's best cut 44 / 84 against this pass's counts of those blocks.
    /// A window's term is the sweep's slope: two windows moved across the cut
    /// move the two sides' leaf ends about 0.2 s apart. The worker's term is
    /// the leaf's measured transfer (cl16: 0.37 / 0.42 s); the coordinator's
    /// is what the sweep leaves once the windows' terms are in.
    ///
    /// How they were fitted (the script is the four equations below): with
    /// this pass's counts of the two blocks, solve for `window`, `keccak256`,
    /// `ecrec` and the coordinator's term so that (a) on each block the
    /// sweep's best cut (44 and 84) balances the two sides, and (b) the two
    /// sides' costs add up to the time both machines spend after Bind
    /// (about 3.7 s a machine on the median block, 7.3 s on the large, cl19's
    /// stage lines). Keccak permutations, scalar multiplications and the copy
    /// accelerator are left at 0: the blocks hold none of the first two, and
    /// copies follow cycles closely. The fit is exact on its two blocks; it
    /// says nothing yet about a third, and the early leaf fill moves the
    /// balance (cl22's sweep re-fits it).
    pub const FITTED: Self = Self {
        window: 25_300,
        keccak: 0,
        keccak256: 128,
        ecrec: 3_080,
        ecsm: 0,
        memcpy: 0,
        worker: 400_000,
        coordinator: 743_000,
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

    /// Window `i`'s cost under `w`.
    pub fn cost(&self, i: usize, window: usize, w: &Weights) -> u64 {
        let calls = &self.calls[i];
        w.window * self.cycles[i] / window as u64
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
    mut on_window: impl FnMut(usize),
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
        on_window(counts.windows());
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
            .map(|k| time(k, bounds[k].min(n), bounds[k + 1].min(n).max(bounds[k].min(n))))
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
    let counts = count(program, input, window, |_| {})?;
    let placed = place(&counts, workers, window, &Weights::FITTED);
    eprintln!("{}", describe(&counts, &placed, t.elapsed().as_secs_f64()));
    Ok(placed.cuts)
}

/// [`rule_cuts`] for the first range's late end: the lower bound as soon as
/// the pass has seen enough of the block, then the cut (or the pass's error).
pub(super) fn place_late(
    program: &Elf,
    input: &[u8],
    window: usize,
    workers: usize,
    late: &super::range::LateEnd,
) -> Result<usize, Error> {
    let t = Instant::now();
    let floor = floor_windows(window);
    let counts = count(program, input, window, |seen| {
        if seen == 2 * floor + 1 {
            late.set_lower(floor);
        }
    });
    let counts = match counts {
        Ok(counts) => counts,
        Err(error) => {
            late.set(Err(error.to_string()));
            return Err(error);
        }
    };
    let placed = place(&counts, workers, window, &Weights::FITTED);
    eprintln!("{}", describe(&counts, &placed, t.elapsed().as_secs_f64()));
    let cut = placed.cuts[0];
    // A worker that ends its range one window short of the cut: the
    // coordinator's assembly refuses it.
    #[cfg(test)]
    let cut = if super::tcp::fault_is("auto-cut-short") {
        cut.saturating_sub(1).max(1)
    } else {
        cut
    };
    late.set(Ok(cut));
    Ok(cut)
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
        placed
            .times
            .iter()
            .map(|&t| t / 1000)
            .collect::<Vec<_>>(),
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
        assert_eq!(placed.times, vec![5000, 5000]);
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
        // 10 windows at 200 each: the worker's first 10 cost 2000, so it
        // takes 5 windows fewer than half.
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
        assert!(placed.times.iter().all(|&t| t == 3000), "{placed:?}");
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
