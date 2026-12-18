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
//! past a level the natural layout ends at (the wrap line); when every tier is refused, the total
//! fallback: the least tier by (goes on past the natural layout's last level, groups, polynomials,
//! order), so every program has a tier. The ladders run at one density from 0.125 to 2^24 times
//! the reference (no doubling past 8x), so every chip fits a rung. The choice is a pure function
//! of the level's program rows and round
//! form: each candidate's table list and groups derived from the rows alone, on the choosing
//! thread, in [`crate::lfm::levels::prepare_as_level_bound`], which every prover and verifier path
//! goes through (its call site names the rows, [`level_rows`]). Fixed per rows; no proof byte
//! names it. Census rule A's level-2 +5 % leg check is not applied (it needs the next level's
//! program).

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

/// What the format functions cut a level's tables to.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Mode {
    Natural,
    Tier(usize),
}

type Key = ([usize; NUM_CHIPS], bool);

/// The chosen tier of every level program seen (by its rows).
static CHOICE: Mutex<BTreeMap<Key, usize>> = Mutex::new(BTreeMap::new());

thread_local! {
    /// The mode under trial on this thread (a choice's shape arithmetic).
    static TRIAL: Cell<Option<Mode>> = const { Cell::new(None) };
    /// The level about to be prepared on this thread: its rows and round form (set at the call
    /// site of [`crate::lfm::levels::prepare_as_level_bound`], read by its choice).
    static LEVEL: Cell<Option<(ProgramRows, Option<u8>)>> = const { Cell::new(None) };
}

fn key(rows: &ProgramRows) -> Key {
    (rows.real, rows.lean_tail.is_some())
}

/// The mode for `rows`: this thread's trial's, else its chosen tier, else primary.
fn mode(rows: &ProgramRows) -> Mode {
    if let Some(m) = TRIAL.with(Cell::get) {
        return m;
    }
    match CHOICE.lock().expect("choice").get(&key(rows)) {
        Some(&i) => Mode::Tier(i),
        None => Mode::Tier(0),
    }
}

/// Names the level about to be prepared on this thread until the guard drops.
pub(crate) struct LevelGuard(Option<(ProgramRows, Option<u8>)>);

impl Drop for LevelGuard {
    fn drop(&mut self) {
        LEVEL.with(|c| c.set(self.0));
    }
}

pub(crate) fn level_rows(rows: ProgramRows, rounds: Option<u8>) -> LevelGuard {
    LevelGuard(LEVEL.with(|c| c.replace(Some((rows, rounds)))))
}

/// The level named on this thread, if any.
pub(crate) fn level() -> Option<(ProgramRows, Option<u8>)> {
    LEVEL.with(Cell::get)
}

/// Whether this thread is inside a choice (no nested choice).
pub(crate) fn in_trial() -> bool {
    TRIAL.with(Cell::get).is_some()
}

/// The tier already fixed for `rows`, if any.
pub(crate) fn chosen(rows: &ProgramRows) -> Option<usize> {
    CHOICE.lock().expect("choice").get(&key(rows)).copied()
}

/// `f` under `m` on this thread.
pub(crate) fn trial<T>(m: Mode, f: impl FnOnce() -> T) -> T {
    let prev = TRIAL.with(|c| c.replace(Some(m)));
    let out = f();
    TRIAL.with(|c| c.set(prev));
    out
}

pub(crate) fn record(rows: &ProgramRows, i: usize) {
    CHOICE.lock().expect("choice").insert(key(rows), i);
}

/// Whether the canonical tiers are on (the `canon-tiers` feature): a verifier constant.
pub const CANON_TIERS: bool = cfg!(feature = "canon-tiers");

/// Steps of the ladder per octave, from 0.125 to 2^[`TOP_OCTAVE`].
const STEPS: i32 = 8;

/// The ladder's top: 2^24 times the reference's rows, at the same density as below 8x (the
/// total rule: a chip far past the reference pads at most one step, never to the next octave).
const TOP_OCTAVE: i32 = 24;

/// Block 25475471's program rows (canon arm, r3d-l2host h3), levels 1, 2, 3.
#[cfg(not(feature = "blake2b-320"))]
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

/// The 160-bit build's: block 25475471's program rows under blake2b-320 / ext4 / security-160 at
/// compression 3, levels 1, 2, 3 (design B 160 port, the canon arm over the 128 reference).
#[cfg(feature = "blake2b-320")]
const REFERENCE: [[usize; NUM_CHIPS]; 3] = [
    [
        75339, 1376844, 3769429, 279261, 785242, 2111039, 1443430, 54, 0, 4531170, 0, 0, 256569,
    ],
    [
        311, 566886, 1050019, 137970, 164449, 801665, 529240, 57, 0, 225466, 0, 0, 100405,
    ],
    [
        313, 230508, 440712, 55188, 90978, 336234, 192592, 60, 0, 90812, 0, 0, 40503,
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
    (-3 * STEPS..=TOP_OCTAVE * STEPS)
        .map(|k| 2f64.powf(k as f64 / STEPS as f64))
        .collect()
}

fn reference(rows: &ProgramRows) -> &'static [usize; NUM_CHIPS] {
    reference_index(rows).1
}

fn reference_index(rows: &ProgramRows) -> (usize, &'static [usize; NUM_CHIPS]) {
    if rows.lean_tail.is_some() {
        return (0, &REFERENCE[0]);
    }
    let x = rows.real[chip::XALU] as f64;
    let mid = (REFERENCE[1][chip::XALU] as f64 * REFERENCE[2][chip::XALU] as f64).sqrt();
    if x >= mid {
        (1, &REFERENCE[1])
    } else {
        (2, &REFERENCE[2])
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
    if !CANON_TIERS || shape.is_empty() {
        return;
    }
    let t = match mode(rows) {
        Mode::Natural => return,
        Mode::Tier(i) => RULE[i],
    };
    let r = reference(rows);
    // Round tables: the full chunks, the remainder rounded up to 2^q pieces (`None`: as they are).
    canon_rounds(&mut shape.rounds, t.rounds);
    #[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
    canon_rounds(&mut shape.b2l_rounds, t.rounds);
    // The lean tail: one joint tier when every family with rows has reference rows.
    let fams = [chip::B3L, chip::MUX, chip::CAP, chip::CAP_READ, chip::B2L];
    if !fams.iter().all(|&c| rows.real[c] == 0 || r[c] > 0) {
        return;
    }
    let shape_at = |s: f64| {
        let t = |c: usize| (r[c] as f64 * s).ceil() as usize;
        B3lShape::of_rows_with_tail(
            t(chip::B3L),
            t(chip::B2L),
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
            && rows.real[chip::B2L] <= sum(sh.b2l_heads())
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
        #[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
        if let Some(x) = pick(&|x| rows.real[chip::B2L] <= sum(x.b2l_heads())) {
            sh.b2l_heads = x.b2l_heads;
        }
        if fit(&sh) {
            shape.heads = sh.heads;
            shape.muxes = sh.muxes;
            shape.caps = sh.caps;
            shape.cap_reads = sh.cap_reads;
            #[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
            {
                shape.b2l_heads = sh.b2l_heads;
            }
            return;
        }
    }
    if let Some(sh) = ladder().into_iter().map(shape_at).find(fit) {
        shape.heads = sh.heads;
        shape.muxes = sh.muxes;
        shape.caps = sh.caps;
        shape.cap_reads = sh.cap_reads;
        #[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
        {
            shape.b2l_heads = sh.b2l_heads;
        }
    }
}

/// A round family's chunks: the full chunks, the remainder rounded up to 2^q pieces (`None`: as
/// they are).
fn canon_rounds(rounds: &mut Vec<usize>, round_q: Option<u32>) {
    if let (Some(full), Some(round_q)) = (rounds.iter().max().copied(), round_q) {
        let mut out: Vec<usize> = rounds.iter().copied().filter(|&x| x == full).collect();
        let rem: usize = rounds.iter().filter(|&&x| x != full).sum();
        if rem > 0 {
            let q = rem.div_ceil(1 << round_q) << round_q;
            if q >= full {
                out.push(full);
            } else {
                out.extend(pieces(q));
            }
        }
        *rounds = out;
    }
}
