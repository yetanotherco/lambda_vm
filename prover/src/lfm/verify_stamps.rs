//! Per-step wall time and resident memory for levels verification. [`record`] arms one thread for
//! the duration of its verifier call.

use std::cell::{Cell, RefCell};
use std::time::Instant;

/// One step of a verification: its name, its seconds, and the process's
/// resident set and peak resident set (Linux `VmRSS`, `VmHWM`; `None`
/// elsewhere) when it ended.
#[derive(Clone, Debug, PartialEq)]
pub struct VerifyStamp {
    pub step: String,
    pub secs: f64,
    pub resident: Option<u64>,
    pub peak: Option<u64>,
}

std::thread_local! {
    /// The armed recorder's stamps on this thread; `None` when unarmed.
    static STAMPS: RefCell<Option<Vec<VerifyStamp>>> = const { RefCell::new(None) };
    /// The last program finished on this thread: its compile's and its
    /// admission check's seconds ([`note_finish`]).
    static FINISH: Cell<Option<[f64; 2]>> = const { Cell::new(None) };
    /// The armed recorder's census lines on this thread ([`census`]); `None`
    /// when unarmed.
    static CENSUS: RefCell<Option<Vec<String>>> = const { RefCell::new(None) };
    /// Where the parts of the program being emitted on this thread end, as
    /// instruction counts ([`mark_part_end`]); kept only while armed.
    static PART_ENDS: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

/// Runs `f` with a recorder armed on this thread, and returns its result and
/// the steps it stamped, in order. A recorder armed already (a nested call)
/// is set aside and restored afterwards, its stamps untouched.
pub fn record<R>(f: impl FnOnce() -> R) -> (R, Vec<VerifyStamp>) {
    let (out, stamps, _) = record_with_census(f);
    (out, stamps)
}

/// [`record`], with the census lines the steps left ([`census`]): what each
/// level's program holds (rows by chip, addresses, constants, instructions
/// by part), in order. A report only, as the stamps are.
pub fn record_with_census<R>(f: impl FnOnce() -> R) -> (R, Vec<VerifyStamp>, Vec<String>) {
    struct Restore(Option<Vec<VerifyStamp>>, Option<Vec<String>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let (outer, outer_census) = (self.0.take(), self.1.take());
            STAMPS.with(|s| *s.borrow_mut() = outer);
            CENSUS.with(|c| *c.borrow_mut() = outer_census);
        }
    }
    let restore = Restore(
        STAMPS.with(|s| s.borrow_mut().replace(Vec::new())),
        CENSUS.with(|c| c.borrow_mut().replace(Vec::new())),
    );
    let out = f();
    let stamps = STAMPS.with(|s| s.borrow_mut().take()).unwrap_or_default();
    let census = CENSUS.with(|c| c.borrow_mut().take()).unwrap_or_default();
    drop(restore);
    (out, stamps, census)
}

/// Leaves a census line on this thread's armed recorder, if any; `line` is
/// not called when none is armed.
pub(crate) fn census(line: impl FnOnce() -> String) {
    if !armed() {
        return;
    }
    let line = line();
    CENSUS.with(|c| {
        if let Some(lines) = c.borrow_mut().as_mut() {
            lines.push(line);
        }
    });
}

/// Marks, while a recorder is armed on this thread, that a part of the
/// program being emitted (its front, a group, …) ends after `instrs`
/// instructions. Recording only: nothing is emitted.
pub(crate) fn mark_part_end(instrs: usize) {
    if armed() {
        PART_ENDS.with(|p| p.borrow_mut().push(instrs));
    }
}

#[cfg(test)]
std::thread_local! {
    /// PoC B census (tests only): labelled instruction positions of the program being emitted
    /// on this thread; `None` when unarmed.
    static POC_MARKS: RefCell<Option<Vec<(String, usize)>>> = const { RefCell::new(None) };
}

/// PoC B census (tests only): arms the labelled marks on this thread.
#[cfg(test)]
pub(crate) fn poc_marks_arm() {
    POC_MARKS.with(|m| *m.borrow_mut() = Some(Vec::new()));
}

/// PoC B census (tests only): the labelled marks since [`poc_marks_arm`], disarmed.
#[cfg(test)]
pub(crate) fn poc_marks_take() -> Vec<(String, usize)> {
    POC_MARKS
        .with(|m| m.borrow_mut().take())
        .unwrap_or_default()
}

/// PoC B census (tests only): marks that the region `label` ends after `at` instructions.
#[cfg(test)]
pub(crate) fn poc_mark(label: impl FnOnce() -> String, at: usize) {
    POC_MARKS.with(|m| {
        if let Some(v) = m.borrow_mut().as_mut() {
            v.push((label(), at));
        }
    });
}

/// The part ends marked on this thread since the last take, cleared.
pub(crate) fn take_part_ends() -> Vec<usize> {
    PART_ENDS.with(|p| std::mem::take(&mut *p.borrow_mut()))
}

/// Whether a recorder is armed on this thread.
pub(crate) fn armed() -> bool {
    STAMPS.with(|s| s.borrow().is_some())
}

/// Stamps `step` at `secs` on this thread's armed recorder, if any, with the
/// process's memory read now.
pub(crate) fn stamp(step: &str, secs: f64) {
    if !armed() {
        return;
    }
    let (resident, peak) = (status_bytes("VmRSS:"), status_bytes("VmHWM:"));
    push(step, secs, resident, peak);
}

/// [`stamp`] for a part of a step whose seconds were measured inside it and
/// reported when it returned: no memory is read, since a reading now would
/// be the whole step's, not this part's. The step's last part takes
/// [`stamp`].
pub(crate) fn stamp_part(step: &str, secs: f64) {
    if armed() {
        push(step, secs, None, None);
    }
}

/// Stamps and census lines recorded on another thread
/// ([`record_with_census`]), added to this thread's armed recorder, if any,
/// in their order.
pub(crate) fn replay(stamps: Vec<VerifyStamp>, census: Vec<String>) {
    if !armed() {
        return;
    }
    STAMPS.with(|s| {
        if let Some(own) = s.borrow_mut().as_mut() {
            own.extend(stamps);
        }
    });
    CENSUS.with(|c| {
        if let Some(own) = c.borrow_mut().as_mut() {
            own.extend(census);
        }
    });
}

fn push(step: &str, secs: f64, resident: Option<u64>, peak: Option<u64>) {
    STAMPS.with(|s| {
        if let Some(stamps) = s.borrow_mut().as_mut() {
            stamps.push(VerifyStamp {
                step: step.to_string(),
                secs,
                resident,
                peak,
            });
        }
    });
}

/// Record level `index`'s size, chip counts and part sizes using the boundaries from
/// [`mark_part_end`]. Consume the marks even when recording is disabled.
pub(crate) fn census_program(index: usize, program: &super::compiler::LfmProgram) {
    use super::instr::Instr;
    let ends = take_part_ends();
    if !armed() {
        return;
    }
    let t = Instant::now();
    let heap = |i: &Instr| -> usize {
        use std::mem::{size_of, size_of_val};
        match i {
            Instr::BitDec { bits, .. } => bits.capacity() * size_of::<(super::instr::Addr, u64)>(),
            Instr::B3l(k) => size_of_val(&**k),
            Instr::CapTable(c) => {
                size_of_val(&**c) + c.nodes.capacity() * size_of::<super::instr::Addr>()
            }
            _ => 0,
        }
    };
    let instrs = &program.instrs;
    // The parts: the marks inside the program, in order, then its end.
    let mut cuts: Vec<usize> = ends.into_iter().filter(|&e| e <= instrs.len()).collect();
    cuts.dedup();
    let parts: Vec<(usize, usize, usize)> = std::iter::once(0)
        .chain(cuts.iter().copied())
        .zip(cuts.iter().copied().chain(std::iter::once(instrs.len())))
        .map(|(from, to)| {
            let slice = &instrs[from..to];
            let consts = slice
                .iter()
                .filter(|i| matches!(i, Instr::Const { .. }))
                .count();
            (to - from, consts, slice.iter().map(heap).sum::<usize>())
        })
        .collect();
    let heap_total: usize = parts.iter().map(|p| p.2).sum();
    let g = &program.groups;
    let chips = [
        ("CONST", &g.const_),
        ("BALU", &g.balu),
        ("XALU", &g.xalu),
        ("SELECT", &g.select),
        ("BITDEC", &g.bitdec),
        ("LANES", &g.lanes),
        ("HINT", &g.hint),
        ("PUBLIC", &g.public),
        ("B3L_HEAD", &g.b3l),
        ("LEAN_MUX", &g.mux),
        ("LEAN_CAP", &g.cap),
        ("LEAN_CAP_READ", &g.cap_read),
    ];
    let cells: usize = chips.iter().map(|(_, c)| c.padded_rows * c.width).sum();
    let real: usize = chips.iter().map(|(_, c)| c.real_rows * c.width).sum();
    census(|| {
        format!(
            "level {index} program: {} instructions · {} addresses · {} constants · {} B an \
             instruction · {} B on the heap · {} publics · arena {:?} words · {real} real cells, \
             {cells} padded",
            instrs.len(),
            program.num_addrs,
            g.const_.real_rows,
            std::mem::size_of::<Instr>(),
            heap_total,
            program.public_len,
            program.arena_schema.lens,
        )
    });
    census(|| {
        let rows: Vec<String> = chips
            .iter()
            .map(|(name, c)| format!("{name} {}/{}x{}", c.real_rows, c.padded_rows, c.width))
            .collect();
        format!(
            "level {index} rows (real/padded x width): {}",
            rows.join(" · ")
        )
    });
    // The parts between the first and the last are the groups.
    let groups: &[(usize, usize, usize)] = match parts.len() {
        0..=2 => &[],
        n => &parts[1..n - 1],
    };
    let mut sizes: Vec<usize> = groups.iter().map(|p| p.0).collect();
    sizes.sort_unstable();
    census(|| {
        let front = parts.first().copied().unwrap_or_default();
        let tail = if parts.len() >= 2 {
            parts.last().copied().unwrap_or_default()
        } else {
            (0, 0, 0)
        };
        format!(
            "level {index} parts: front {} instructions ({} constants) · {} groups, \
             instructions min {} median {} max {} sum {} · tail {} ({} constants)",
            front.0,
            front.1,
            groups.len(),
            sizes.first().copied().unwrap_or(0),
            sizes.get(sizes.len() / 2).copied().unwrap_or(0),
            sizes.last().copied().unwrap_or(0),
            sizes.iter().sum::<usize>(),
            tail.0,
            tail.1,
        )
    });
    for (line, chunk) in groups.chunks(8).enumerate() {
        census(|| {
            let items: Vec<String> = chunk
                .iter()
                .enumerate()
                .map(|(k, (n, c, h))| format!("g{} {n}/{c}/{h}", line * 8 + k))
                .collect();
            format!(
                "level {index} groups (instructions/new constants/heap B): {}",
                items.join(" · ")
            )
        });
    }
    census(|| {
        format!(
            "level {index} census took {:.3}s",
            t.elapsed().as_secs_f64()
        )
    });
}

/// A field of `/proc/self/status` in bytes (Linux; `None` elsewhere).
fn status_bytes(field: &str) -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    status
        .lines()
        .find_map(|l| l.strip_prefix(field))
        .and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<u64>().ok())
        .map(|kib| kib << 10)
}

/// A clock over consecutive steps: each [`Lap::stamp`] stamps the seconds
/// since the last one (or since [`Lap::start`]).
pub(crate) struct Lap(Instant);

impl Lap {
    pub(crate) fn start() -> Self {
        Self(Instant::now())
    }

    /// The seconds since the last lap, without stamping; the clock restarts.
    pub(crate) fn take(&mut self) -> f64 {
        let secs = self.0.elapsed().as_secs_f64();
        self.0 = Instant::now();
        secs
    }

    /// Stamps `step` at the seconds since the last lap; the clock restarts.
    pub(crate) fn stamp(&mut self, step: &str) {
        let secs = self.take();
        stamp(step, secs);
    }
}

/// Leaves the seconds of a program's compile and admission check for the
/// caller that finished it ([`take_finish`]), on this thread.
pub(crate) fn note_finish(compile: f64, validate: f64) {
    FINISH.with(|c| c.set(Some([compile, validate])));
}

/// The last finished program's compile and admission seconds on this thread,
/// cleared; `None` when none was finished since the last take.
pub(crate) fn take_finish() -> Option<[f64; 2]> {
    FINISH.with(Cell::take)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An armed recorder keeps its stamps in order; a stamp with no recorder
    /// armed is dropped; a nested recorder sets the outer one aside and
    /// gives it back untouched.
    #[test]
    fn a_recorder_keeps_its_own_stamps_in_order() {
        stamp("unarmed", 1.0);
        assert!(!armed());
        let ((), outer) = record(|| {
            stamp("first", 0.5);
            let ((), inner) = record(|| stamp("inner", 0.25));
            assert_eq!(
                inner.iter().map(|s| s.step.as_str()).collect::<Vec<_>>(),
                ["inner"]
            );
            assert!(armed(), "the outer recorder is back");
            stamp("second", 0.75);
        });
        assert!(!armed());
        let steps: Vec<(&str, f64)> = outer.iter().map(|s| (s.step.as_str(), s.secs)).collect();
        assert_eq!(steps, [("first", 0.5), ("second", 0.75)]);
        let ((), none) = record(|| ());
        assert!(none.is_empty(), "a recorder starts empty");
    }

    /// Census lines and part ends are kept only while a recorder is armed,
    /// in order, and handed back with the stamps.
    #[test]
    fn a_census_is_kept_only_while_armed() {
        let _ = take_part_ends();
        census(|| unreachable!("no recorder armed: the line is not made"));
        mark_part_end(3);
        assert!(take_part_ends().is_empty());
        let ((), stamps, lines) = record_with_census(|| {
            stamp("step", 0.5);
            census(|| "first".to_string());
            mark_part_end(7);
            mark_part_end(9);
            census(|| "second".to_string());
        });
        assert_eq!(stamps.len(), 1);
        assert_eq!(lines, ["first", "second"]);
        assert_eq!(take_part_ends(), [7, 9]);
        assert!(take_part_ends().is_empty(), "taken once");
    }

    /// A program's finish seconds are taken once.
    #[test]
    fn a_finish_is_taken_once() {
        let _ = take_finish();
        note_finish(1.0, 2.0);
        assert_eq!(take_finish(), Some([1.0, 2.0]));
        assert_eq!(take_finish(), None);
    }
}
