//! Design B PoC (feature `canon-tiers`): the canonical tier rule (rule A, primary candidate) as a
//! format switch that both the prover and the verifier read, everywhere a level's tables are cut
//! from its rows ([`super::table_rows`], [`super::prepare_wlfm_built`],
//! [`crate::lfm::b3l_tables::B3lShape::of_program`]).
//!
//! The rule is a pure function of a level program's rows: the instruction chips (but the
//! constant-sized CONST and PUBLIC) take one joint tier `s` of an f8 ladder over a reference
//! program's rows (the least `s` at which every chip fits), the round tables their full chunks plus
//! the remainder rounded up to a multiple of 2^17 in binary pieces, and the lean tail (heads, muxes,
//! caps, cap reads) one joint tier of the same ladder over the reference's lean rows. The reference
//! is block 25475471's program at the same level (level 1: a program with a lean tail; above: the
//! nearer of levels 2 and 3 by XALU rows). Off: every function returns `None` and today's
//! layout is untouched.
//!
//! The covering rule (tier-gap lane): each level takes the first tier of [`RULE`] whose shape keeps
//! the level's natural group count, at level 1 at most two polynomials more, and does not go on
//! past a level the natural layout ends at (the wrap line); when every tier is refused, the forced
//! last resort [`FORCED`]. The choice is a deterministic function of the level's own prebuild
//! (made in [`crate::lfm::levels::prepare_as_level_bound`], which every prover and verifier
//! path goes through), so both sides reach it from the same program rows; no proof byte names it.
//! Census rule A's level-2 +5 % leg check is not applied (it needs the next level's program).

use super::{ChipCuts, ProgramRows, chip_chunk_rows_split, chip_cut, chip_split};
use crate::lfm::b3l_tables::B3lShape;
use crate::lfm::compiler::{NUM_CHIPS, chip};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::Mutex;

/// One tier of the covering rule: the instruction chips on one joint tier or each on its own,
/// the round remainder in 2^q pieces (`None`: the format's own round list), the lean tail on one
/// joint tier or each family on its own.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Tier {
    pub(crate) tag: &'static str,
    chipwise: bool,
    rounds: Option<u32>,
    tail_chipwise: bool,
}

const fn tier(tag: &'static str, chipwise: bool, rounds: Option<u32>, tail_chipwise: bool) -> Tier {
    Tier {
        tag,
        chipwise,
        rounds,
        tail_chipwise,
    }
}

/// The covering rule's candidates in preference order (census rule A + the EXT candidates).
pub(crate) const RULE: [Tier; 14] = [
    tier("primary", false, Some(17), false),
    tier("up-r16", false, Some(16), false),
    tier("up-r15", false, Some(15), false),
    tier("up-r14", false, Some(14), false),
    tier("up-r12", false, Some(12), false),
    tier("up-r10", false, Some(10), false),
    tier("chip", true, Some(17), false),
    tier("chip-r15", true, Some(15), false),
    tier("chip-r12", true, Some(12), false),
    tier("up-rnat", false, None, false),
    tier("chip-rnat", true, None, false),
    tier("tailchip", false, Some(17), true),
    tier("tailchip-r15", false, Some(15), true),
    tier("chip-tailchip-rnat", true, None, true),
];

/// The forced last resort: `up-r12` (keeps a small block's level count where q17 rounds do not).
pub(crate) const FORCED: usize = 4;

/// What the format functions cut a level's tables to.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Mode {
    Natural,
    Tier(usize),
}

type Key = ([usize; NUM_CHIPS], bool);

/// The chosen tier of every level program seen (by its rows).
static CHOICE: Mutex<BTreeMap<Key, usize>> = Mutex::new(BTreeMap::new());
/// One choice at a time.
static CHOOSING: Mutex<()> = Mutex::new(());
/// How long a format call waits for its level's tier before taking primary.
const WAIT: std::time::Duration = std::time::Duration::from_secs(20);

thread_local! {
    /// The mode under trial on this thread (a choice's shape builds), and the rows it saw.
    static TRIAL: Cell<Option<Mode>> = const { Cell::new(None) };
    static SEEN: std::cell::RefCell<Vec<ProgramRows>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn key(rows: &ProgramRows) -> Key {
    (rows.real, rows.lean_tail.is_some())
}

fn chosen_of(k: &Key) -> Option<usize> {
    CHOICE.lock().expect("choice").get(k).copied()
}

/// The mode for `rows`: this thread's trial's (recording the rows), else its chosen tier. A
/// format call ahead of its level's choice (a trace fill beside the prebuild) waits for it; past
/// [`WAIT`], primary.
fn mode(rows: &ProgramRows) -> Mode {
    if let Some(m) = TRIAL.with(Cell::get) {
        SEEN.with(|s| s.borrow_mut().push(*rows));
        return m;
    }
    let k = key(rows);
    let t0 = std::time::Instant::now();
    loop {
        if let Some(i) = chosen_of(&k) {
            return Mode::Tier(i);
        }
        if t0.elapsed() > WAIT {
            eprintln!("CANON-TIERS wait timeout: primary for rows {:?}", rows.real);
            return Mode::Tier(0);
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

/// Whether this thread is inside a choice (no nested choice).
pub(crate) fn in_trial() -> bool {
    TRIAL.with(Cell::get).is_some()
}

/// A guard over one level's choice: [`Choosing::trial`] runs a build on this thread under a mode
/// and returns the program rows it cut; [`Choosing::record`] fixes the tier for those rows.
pub(crate) struct Choosing {
    _g: std::sync::MutexGuard<'static, ()>,
}

impl Choosing {
    pub(crate) fn start() -> Self {
        Self {
            _g: CHOOSING.lock().unwrap_or_else(|e| e.into_inner()),
        }
    }

    pub(crate) fn trial<T>(&self, m: Mode, f: impl FnOnce() -> T) -> (T, Vec<ProgramRows>) {
        SEEN.with(|s| s.borrow_mut().clear());
        TRIAL.with(|c| c.set(Some(m)));
        let out = f();
        TRIAL.with(|c| c.set(None));
        let mut seen = SEEN.with(|s| std::mem::take(&mut *s.borrow_mut()));
        seen.dedup();
        (out, seen)
    }

    /// The tier already fixed for `rows`, if any.
    pub(crate) fn chosen(&self, rows: &ProgramRows) -> Option<usize> {
        chosen_of(&key(rows))
    }

    pub(crate) fn record(&self, rows: &ProgramRows, i: usize) {
        CHOICE.lock().expect("choice").insert(key(rows), i);
    }
}

/// Whether the canonical tiers are on (the `canon-tiers` feature): a verifier constant.
pub const CANON_TIERS: bool = cfg!(feature = "canon-tiers");

/// Steps of the ladder per octave (0.125 .. 8, then doubling).
const STEPS: i32 = 8;

/// Block 25475471's program rows (canon arm, r3d-l2host h3), levels 1, 2, 3.
const REFERENCE: [[usize; NUM_CHIPS]; 3] = [
    [
        9658, 1010382, 3218352, 147386, 589217, 1056928, 1079444, 52, 295464, 1341045, 0, 0, 0,
    ],
    [
        249, 186507, 444221, 42972, 50614, 144520, 212709, 54, 54900, 75663, 0, 0, 0,
    ],
    [
        249, 58797, 144129, 14324, 25065, 48777, 52638, 56, 16724, 24659, 0, 0, 0,
    ],
];

/// The LFM groups in [`super::table_rows`]' order (`None`: the fixed range group).
const LFM: [Option<usize>; 9] = [
    Some(chip::CONST),
    Some(chip::BALU),
    Some(chip::XALU),
    Some(chip::SELECT),
    Some(chip::BITDEC),
    Some(chip::LANES),
    Some(chip::HINT),
    Some(chip::PUBLIC),
    None,
];

fn ladder() -> Vec<f64> {
    let mut l: Vec<f64> = (-3 * STEPS..=3 * STEPS)
        .map(|k| 2f64.powf(k as f64 / STEPS as f64))
        .collect();
    while l.len() < 64 {
        let top = *l.last().expect("a scale");
        l.push(top * 2.0);
    }
    l
}

fn reference(rows: &ProgramRows) -> &'static [usize; NUM_CHIPS] {
    if rows.lean_tail.is_some() {
        return &REFERENCE[0];
    }
    let x = rows.real[chip::XALU] as f64;
    let mid = (REFERENCE[1][chip::XALU] as f64 * REFERENCE[2][chip::XALU] as f64).sqrt();
    if x >= mid {
        &REFERENCE[1]
    } else {
        &REFERENCE[2]
    }
}

/// The canonical chunk list of each LFM group (`None`: the group's natural list), or `None` when
/// the rule is off.
pub(super) fn lfm_lists(
    rows: &ProgramRows,
    cut: u32,
    cuts: &ChipCuts,
) -> Option<Vec<Option<Vec<usize>>>> {
    if !CANON_TIERS {
        return None;
    }
    let t = match mode(rows) {
        Mode::Natural => return None,
        Mode::Tier(i) => RULE[i],
    };
    let padded = crate::lfm::layout::padded_rows;
    let r = reference(rows);
    // Chips scaled: every instruction chip but the constant-sized ones, with reference rows.
    let scaled = |c: usize| c != chip::CONST && c != chip::PUBLIC && r[c] > 0;
    let lists_at = |s: f64| -> Vec<Option<Vec<usize>>> {
        LFM.iter()
            .map(|&c| {
                let c = c.filter(|&c| scaled(c))?;
                let target = ((r[c] as f64 * s).ceil() as usize).max(1);
                Some(chip_chunk_rows_split(
                    target,
                    padded(target),
                    chip_cut(Some(c), cut, cuts),
                    chip_split(Some(c), cuts),
                ))
            })
            .collect()
    };
    let fits = |lists: &[Option<Vec<usize>>]| {
        LFM.iter().zip(lists).all(|(&c, l)| match (c, l) {
            (Some(c), Some(l)) => rows.real[c] <= l.iter().sum::<usize>(),
            _ => true,
        })
    };
    if t.chipwise {
        // Each scaled chip on the least tier at which it fits on its own.
        let lad = ladder();
        return Some(
            (0..LFM.len())
                .map(|k| {
                    let c = LFM[k].filter(|&c| scaled(c))?;
                    lad.iter()
                        .map(|&s| lists_at(s)[k].clone())
                        .find(|l| {
                            l.as_ref()
                                .is_some_and(|l| rows.real[c] <= l.iter().sum::<usize>())
                        })
                        .flatten()
                })
                .collect(),
        );
    }
    ladder().into_iter().map(lists_at).find(|l| fits(l))
}

/// `r`'s binary pieces, largest first.
fn pieces(r: usize) -> Vec<usize> {
    (0..usize::BITS)
        .rev()
        .map(|b| 1usize << b)
        .filter(|&p| r & p != 0)
        .collect()
}

/// The canonical lean shape over the natural `shape` (rounds, heads, muxes, caps, cap reads);
/// nothing when the rule is off.
pub(crate) fn apply_lean(rows: &ProgramRows, shape: &mut B3lShape) {
    if !CANON_TIERS || shape.heads.is_empty() {
        return;
    }
    let t = match mode(rows) {
        Mode::Natural => return,
        Mode::Tier(i) => RULE[i],
    };
    let r = reference(rows);
    // Round tables: the full chunks, the remainder rounded up to 2^q pieces (`None`: as they are).
    if let (Some(&full), Some(round_q)) = (shape.rounds.iter().max(), t.rounds) {
        let mut rounds: Vec<usize> = shape.rounds.iter().copied().filter(|&x| x == full).collect();
        let rem: usize = shape.rounds.iter().filter(|&&x| x != full).sum();
        if rem > 0 {
            let q = rem.div_ceil(1 << round_q) << round_q;
            if q >= full {
                rounds.push(full);
            } else {
                rounds.extend(pieces(q));
            }
        }
        shape.rounds = rounds;
    }
    // The lean tail: one joint tier when every family with rows has reference rows.
    let fams = [chip::B3L, chip::MUX, chip::CAP, chip::CAP_READ];
    if !fams.iter().all(|&c| rows.real[c] == 0 || r[c] > 0) {
        return;
    }
    let shape_at = |s: f64| {
        let t = |c: usize| (r[c] as f64 * s).ceil() as usize;
        B3lShape::of_rows_with_tail(
            t(chip::B3L),
            0,
            t(chip::MUX),
            t(chip::CAP),
            t(chip::CAP_READ),
            rows.greedy_lean_tail,
            rows.lean_tail,
        )
    };
    let sum = |v: &[usize]| v.iter().sum::<usize>();
    let fit = |sh: &B3lShape| {
        rows.real[chip::B3L] <= sum(&sh.heads)
            && rows.real[chip::MUX] <= sum(&sh.muxes)
            && rows.real[chip::CAP] <= sum(&sh.caps)
            && rows.real[chip::CAP_READ] <= sum(&sh.cap_reads)
    };
    if t.tail_chipwise {
        // Each family on the least tier at which it fits on its own (kept when the whole fits).
        let lad = ladder();
        let pick = |f: &dyn Fn(&B3lShape) -> bool| lad.iter().map(|&s| shape_at(s)).find(|x| f(x));
        let mut sh = shape_at(lad[0]);
        if let Some(x) = pick(&|x| rows.real[chip::B3L] <= sum(&x.heads)) {
            sh.heads = x.heads;
        }
        if let Some(x) = pick(&|x| rows.real[chip::MUX] <= sum(&x.muxes)) {
            sh.muxes = x.muxes;
        }
        if let Some(x) = pick(&|x| rows.real[chip::CAP] <= sum(&x.caps)) {
            sh.caps = x.caps;
        }
        if let Some(x) = pick(&|x| rows.real[chip::CAP_READ] <= sum(&x.cap_reads)) {
            sh.cap_reads = x.cap_reads;
        }
        if fit(&sh) {
            shape.heads = sh.heads;
            shape.muxes = sh.muxes;
            shape.caps = sh.caps;
            shape.cap_reads = sh.cap_reads;
            return;
        }
    }
    if let Some(sh) = ladder().into_iter().map(shape_at).find(fit) {
        shape.heads = sh.heads;
        shape.muxes = sh.muxes;
        shape.caps = sh.caps;
        shape.cap_reads = sh.cap_reads;
    }
}
