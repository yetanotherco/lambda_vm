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
use std::sync::{Condvar, Mutex};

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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Natural,
    Tier(usize),
    /// Design B change U: a stated shape ([`stated`]): level 1 padded to the release's least
    /// covering tier ([`crate::lfm::designb_tier::TierFile::cover`]).
    Stated(usize),
}

/// Design B change U: a level's stated chunks (every LFM group's list in [`super::table_rows`]'
/// order, the lean tables' shape), registered once a process ([`register_stated`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Stated {
    pub(crate) lfm: Vec<Vec<usize>>,
    pub(crate) b3l: B3lShape,
}

/// Every stated shape of the process, by [`Mode::Stated`]'s index.
static STATED: Mutex<Vec<std::sync::Arc<Stated>>> = Mutex::new(Vec::new());

/// The index of `s` among the process's stated shapes (registered if new).
pub(crate) fn register_stated(s: Stated) -> usize {
    let mut g = STATED.lock().expect("stated");
    if let Some(i) = g.iter().position(|x| **x == s) {
        return i;
    }
    g.push(std::sync::Arc::new(s));
    g.len() - 1
}

/// Stated shape `i`.
fn stated(i: usize) -> std::sync::Arc<Stated> {
    std::sync::Arc::clone(&STATED.lock().expect("stated")[i])
}

type Key = ([usize; NUM_CHIPS], bool);

/// A choice: its mode and the order it was published in (the latest for a read with no
/// configuration named, [`mode`]).
type Choice = (Mode, u64);

/// The chosen tier of every level program seen, by its rows and the complete level configuration
/// it was chosen under ([`crate::lfm::levels`]' `canon_choose`: stop, index, chain kind, rate,
/// levers with their cuts, round form, lean tail). The same rows under another configuration get
/// their own entry, so a long-lived process picks what a fresh one does, and two levels of equal
/// rows under two configurations (two verifies at once) each read their own.
static CHOICE: Mutex<BTreeMap<Key, BTreeMap<String, Choice>>> = Mutex::new(BTreeMap::new());
/// The publication counter of [`CHOICE`].
static CHOICE_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Signalled on every [`record`] (a shape read waiting for its level's choice).
static CHOSEN: Condvar = Condvar::new();
/// How long a shape read waits for its level's choice before it refuses.
#[cfg(not(test))]
const CHOICE_WAIT: std::time::Duration = std::time::Duration::from_secs(60);
#[cfg(test)]
const CHOICE_WAIT: std::time::Duration = std::time::Duration::from_secs(2);

thread_local! {
    /// The mode under trial on this thread (a choice's shape arithmetic).
    static TRIAL: Cell<Option<Mode>> = const { Cell::new(None) };
    /// The level about to be prepared on this thread: its rows and round form (set at the call
    /// site of [`crate::lfm::levels::prepare_as_level_bound`], read by its choice).
    static LEVEL: Cell<Option<(ProgramRows, Option<u8>)>> = const { Cell::new(None) };
    /// The configuration the level named on this thread is chosen under ([`bind_config`], by
    /// `canon_choose`): this thread's shape reads take that configuration's choice.
    static LEVEL_CONFIG: std::cell::RefCell<Option<(Key, String)>> =
        const { std::cell::RefCell::new(None) };
}

fn key(rows: &ProgramRows) -> Key {
    (rows.real, rows.lean_tail.is_some())
}

/// The mode for `rows`: this thread's trial's, else its published tier under the configuration
/// this thread's level is chosen under ([`bind_config`]); a read on a thread with no level of
/// these rows bound (a fill on another thread) takes the latest choice for the rows. A read before
/// its level's choice is published waits for it; none published is refused, never a silent
/// default tier.
fn mode(rows: &ProgramRows) -> Mode {
    if let Some(m) = TRIAL.with(Cell::get) {
        return m;
    }
    let k = key(rows);
    let config = LEVEL_CONFIG.with(|c| {
        c.borrow()
            .as_ref()
            .filter(|(bound, _)| *bound == k)
            .map(|(_, config)| config.clone())
    });
    let pick = |m: &BTreeMap<Key, BTreeMap<String, Choice>>| -> Option<Mode> {
        let by = m.get(&k)?;
        match &config {
            Some(c) => by.get(c).map(|&(m, _)| m),
            None => by.values().max_by_key(|&&(_, seq)| seq).map(|&(m, _)| m),
        }
    };
    let g = CHOICE.lock().expect("choice");
    let (g, _) = CHOSEN
        .wait_timeout_while(g, CHOICE_WAIT, |m| pick(m).is_none())
        .expect("choice");
    let found = pick(&g);
    // Released before a refusal, so the panic does not poison the choices.
    drop(g);
    match found {
        Some(m) => m,
        None => panic!(
            "canon tiers: no tier chosen for a level's rows (a shape read before its level's choice)"
        ),
    }
}

/// Names the level about to be prepared on this thread until the guard drops (its configuration,
/// once bound, with it).
pub(crate) struct LevelGuard(Option<(ProgramRows, Option<u8>)>, Option<(Key, String)>);

impl Drop for LevelGuard {
    fn drop(&mut self) {
        LEVEL.with(|c| c.set(self.0));
        LEVEL_CONFIG.with(|c| *c.borrow_mut() = self.1.take());
    }
}

pub(crate) fn level_rows(rows: ProgramRows, rounds: Option<u8>) -> LevelGuard {
    LevelGuard(
        LEVEL.with(|c| c.replace(Some((rows, rounds)))),
        LEVEL_CONFIG.with(|c| c.borrow_mut().take()),
    )
}

/// The level named on this thread is chosen under `config`: this thread's shape reads of `rows`
/// take that configuration's choice until the level's guard drops.
pub(crate) fn bind_config(rows: &ProgramRows, config: &str) {
    LEVEL_CONFIG.with(|c| *c.borrow_mut() = Some((key(rows), config.to_string())));
}

/// The level named on this thread, if any.
pub(crate) fn level() -> Option<(ProgramRows, Option<u8>)> {
    LEVEL.with(Cell::get)
}

/// Whether this thread is inside a choice (no nested choice).
pub(crate) fn in_trial() -> bool {
    TRIAL.with(Cell::get).is_some()
}

/// The tier already fixed for `rows` under the level configuration `config`, if any.
#[cfg(test)]
pub(crate) fn chosen(rows: &ProgramRows, config: &str) -> Option<usize> {
    match chosen_mode(rows, config) {
        Some(Mode::Tier(i)) => Some(i),
        _ => None,
    }
}

/// The mode already fixed for `rows` under `config`, if any (a tier or a stated shape).
pub(crate) fn chosen_mode(rows: &ProgramRows, config: &str) -> Option<Mode> {
    CHOICE
        .lock()
        .expect("choice")
        .get(&key(rows))
        .and_then(|by| by.get(config))
        .map(|&(m, _)| m)
}

/// `f` under `m` on this thread.
pub(crate) fn trial<T>(m: Mode, f: impl FnOnce() -> T) -> T {
    let prev = TRIAL.with(|c| c.replace(Some(m)));
    let out = f();
    TRIAL.with(|c| c.set(prev));
    out
}

/// Tests only: until the guard drops, this thread cuts its levels at their natural tables. A test
/// that builds a level by hand has no level's choice to read.
#[cfg(test)]
pub(crate) fn natural_here() -> NaturalGuard {
    NaturalGuard(TRIAL.with(|c| c.replace(Some(Mode::Natural))))
}

/// Tests only: publishes the natural tables as `program`'s choice, for a test that fills or
/// prepares it on other threads, which read the published choice ([`mode`]).
#[cfg(test)]
pub(crate) fn publish_natural(program: &crate::lfm::compiler::LfmProgram) {
    let rows = ProgramRows::of(program);
    record_mode(&rows, "a test's natural tables".into(), Mode::Natural);
}

#[cfg(test)]
pub(crate) struct NaturalGuard(Option<Mode>);

#[cfg(test)]
impl Drop for NaturalGuard {
    fn drop(&mut self) {
        TRIAL.with(|c| c.set(self.0));
    }
}

/// Publishes tier `i` for `rows` under `config`.
#[cfg(test)]
pub(crate) fn record(rows: &ProgramRows, config: String, i: usize) {
    record_mode(rows, config, Mode::Tier(i));
}

/// Publishes mode `m` for `rows` under `config` (a tier, or under design B change U a stated
/// shape).
pub(crate) fn record_mode(rows: &ProgramRows, config: String, m: Mode) {
    let seq = CHOICE_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    CHOICE
        .lock()
        .expect("choice")
        .entry(key(rows))
        .or_default()
        .insert(config, (m, seq));
    CHOSEN.notify_all();
}

/// The configuration a recut last level's shape is published under, beside the level's own.
fn recut_config(config: &str) -> String {
    format!("{config} | last recut")
}

/// Publishes a level that ends its chain with its tables recut
/// ([`crate::lfm::designb_tier::last_recut`]): its tier `m` under `config`, which the stop
/// decision reads, and the recut shape `recut`, which the level is proved at. Both under one
/// lock, the recut one last, so a fill on another thread (which takes the latest choice for the
/// rows, [`mode`]) never cuts at the shape before the recut.
pub(crate) fn record_recut(rows: &ProgramRows, config: &str, m: Mode, recut: Mode) {
    let seq = CHOICE_SEQ.fetch_add(2, std::sync::atomic::Ordering::Relaxed);
    let mut g = CHOICE.lock().expect("choice");
    let by = g.entry(key(rows)).or_default();
    by.insert(config.to_string(), (m, seq));
    by.insert(recut_config(config), (recut, seq + 1));
    drop(g);
    CHOSEN.notify_all();
}

/// Whether the level bound on this thread ([`bind_config`]) was published with a recut
/// ([`record_recut`]).
pub(crate) fn has_recut() -> bool {
    LEVEL_CONFIG.with(|c| {
        c.borrow().as_ref().is_some_and(|(k, config)| {
            CHOICE
                .lock()
                .expect("choice")
                .get(k)
                .is_some_and(|by| by.contains_key(&recut_config(config)))
        })
    })
}

/// After the stop decision: this thread's shape reads of the level take its recut shape until the
/// level's guard drops.
pub(crate) fn bind_recut() {
    LEVEL_CONFIG.with(|c| {
        if let Some((_, config)) = c.borrow_mut().as_mut() {
            *config = recut_config(config);
        }
    });
}

/// Tests only: forget the choice for `rows` (as a fresh process has none).
#[cfg(all(test, feature = "canon-tiers"))]
pub(crate) fn forget(rows: &ProgramRows) {
    CHOICE.lock().expect("choice").remove(&key(rows));
}

/// Whether the canonical tiers are on (the `canon-tiers` feature): a verifier constant.
pub const CANON_TIERS: bool = cfg!(feature = "canon-tiers");

/// Steps of the ladder per octave, from 0.125 to 2^[`TOP_OCTAVE`].
const STEPS: i32 = 8;

/// The ladder's top: 2^24 times the reference's rows, at the same density as below 8x (the
/// total rule: a chip far past the reference pads at most one step, never to the next octave).
const TOP_OCTAVE: i32 = 24;

/// The ladder as a format constant, in integers: rung `j` is `2^((j − 24) / 8)` in 32-bit fixed
/// point (`round(2^((j − 24) / 8) · 2^32)`, half to even; `j = 0..=216`, 0.125 to 2^24). A rung's
/// row target is [`rung_target`]: no floating point, the same on every platform.
const LADDER: [u64; ((TOP_OCTAVE + 3) * STEPS + 1) as usize] = [
    0x20000000,
    0x22e57079,
    0x260dfc14,
    0x297fb5aa,
    0x2d413ccd,
    0x3159ca84,
    0x35d13f33,
    0x3ab031ba,
    0x40000000,
    0x45cae0f2,
    0x4c1bf829,
    0x52ff6b55,
    0x5a82799a,
    0x62b39509,
    0x6ba27e65,
    0x75606374,
    0x80000000,
    0x8b95c1e4,
    0x9837f052,
    0xa5fed6aa,
    0xb504f334,
    0xc5672a11,
    0xd744fccb,
    0xeac0c6e8,
    0x100000000,
    0x1172b83c8,
    0x1306fe0a3,
    0x14bfdad53,
    0x16a09e668,
    0x18ace5423,
    0x1ae89f996,
    0x1d5818dd0,
    0x200000000,
    0x22e570790,
    0x260dfc146,
    0x297fb5aa7,
    0x2d413ccd0,
    0x3159ca845,
    0x35d13f32b,
    0x3ab031b9f,
    0x400000000,
    0x45cae0f1f,
    0x4c1bf828c,
    0x52ff6b54e,
    0x5a82799a0,
    0x62b39508b,
    0x6ba27e657,
    0x75606373f,
    0x800000000,
    0x8b95c1e3f,
    0x9837f0519,
    0xa5fed6a9b,
    0xb504f3340,
    0xc5672a115,
    0xd744fccad,
    0xeac0c6e7e,
    0x1000000000,
    0x1172b83c7d,
    0x1306fe0a32,
    0x14bfdad536,
    0x16a09e667f,
    0x18ace5422b,
    0x1ae89f995b,
    0x1d5818dcfc,
    0x2000000000,
    0x22e57078fb,
    0x260dfc1463,
    0x297fb5aa6c,
    0x2d413cccfe,
    0x3159ca8455,
    0x35d13f32b6,
    0x3ab031b9f7,
    0x4000000000,
    0x45cae0f1f5,
    0x4c1bf828c7,
    0x52ff6b54d9,
    0x5a827999fd,
    0x62b39508ab,
    0x6ba27e656b,
    0x75606373ef,
    0x8000000000,
    0x8b95c1e3eb,
    0x9837f0518e,
    0xa5fed6a9b1,
    0xb504f333fa,
    0xc5672a1155,
    0xd744fccad7,
    0xeac0c6e7dd,
    0x10000000000,
    0x1172b83c7d5,
    0x1306fe0a31b,
    0x14bfdad5363,
    0x16a09e667f4,
    0x18ace5422aa,
    0x1ae89f995ad,
    0x1d5818dcfba,
    0x20000000000,
    0x22e57078faa,
    0x260dfc14637,
    0x297fb5aa6c5,
    0x2d413cccfe7,
    0x3159ca84554,
    0x35d13f32b5a,
    0x3ab031b9f75,
    0x40000000000,
    0x45cae0f1f54,
    0x4c1bf828c6e,
    0x52ff6b54d8b,
    0x5a827999fcf,
    0x62b39508aa8,
    0x6ba27e656b5,
    0x75606373ee9,
    0x80000000000,
    0x8b95c1e3ea9,
    0x9837f0518dc,
    0xa5fed6a9b15,
    0xb504f333f9e,
    0xc5672a11550,
    0xd744fccad6a,
    0xeac0c6e7dd2,
    0x100000000000,
    0x1172b83c7d51,
    0x1306fe0a31b7,
    0x14bfdad5362a,
    0x16a09e667f3c,
    0x18ace5422aa1,
    0x1ae89f995ad4,
    0x1d5818dcfba5,
    0x200000000000,
    0x22e57078faa3,
    0x260dfc14636e,
    0x297fb5aa6c54,
    0x2d413cccfe78,
    0x3159ca845542,
    0x35d13f32b5a7,
    0x3ab031b9f749,
    0x400000000000,
    0x45cae0f1f546,
    0x4c1bf828c6dc,
    0x52ff6b54d8a9,
    0x5a827999fcef,
    0x62b39508aa83,
    0x6ba27e656b4f,
    0x75606373ee92,
    0x800000000000,
    0x8b95c1e3ea8c,
    0x9837f0518db9,
    0xa5fed6a9b151,
    0xb504f333f9de,
    0xc5672a115507,
    0xd744fccad69d,
    0xeac0c6e7dd24,
    0x1000000000000,
    0x1172b83c7d518,
    0x1306fe0a31b71,
    0x14bfdad5362a2,
    0x16a09e667f3bd,
    0x18ace5422aa0e,
    0x1ae89f995ad3b,
    0x1d5818dcfba48,
    0x2000000000000,
    0x22e57078faa2f,
    0x260dfc14636e3,
    0x297fb5aa6c545,
    0x2d413cccfe77a,
    0x3159ca845541b,
    0x35d13f32b5a76,
    0x3ab031b9f7491,
    0x4000000000000,
    0x45cae0f1f545f,
    0x4c1bf828c6dc5,
    0x52ff6b54d8a8a,
    0x5a827999fcef3,
    0x62b39508aa837,
    0x6ba27e656b4eb,
    0x75606373ee922,
    0x8000000000000,
    0x8b95c1e3ea8bd,
    0x9837f0518db8b,
    0xa5fed6a9b1514,
    0xb504f333f9de6,
    0xc5672a115506e,
    0xd744fccad69d7,
    0xeac0c6e7dd244,
    0x10000000000000,
    0x1172b83c7d517b,
    0x1306fe0a31b715,
    0x14bfdad5362a27,
    0x16a09e667f3bcd,
    0x18ace5422aa0db,
    0x1ae89f995ad3ad,
    0x1d5818dcfba487,
    0x20000000000000,
    0x22e57078faa2f6,
    0x260dfc14636e2a,
    0x297fb5aa6c544e,
    0x2d413cccfe7799,
    0x3159ca845541b7,
    0x35d13f32b5a75b,
    0x3ab031b9f7490e,
    0x40000000000000,
    0x45cae0f1f545eb,
    0x4c1bf828c6dc55,
    0x52ff6b54d8a89c,
    0x5a827999fcef32,
    0x62b39508aa836d,
    0x6ba27e656b4eb5,
    0x75606373ee921d,
    0x80000000000000,
    0x8b95c1e3ea8bd7,
    0x9837f0518db8a9,
    0xa5fed6a9b15139,
    0xb504f333f9de65,
    0xc5672a115506db,
    0xd744fccad69d6b,
    0xeac0c6e7dd2439,
    0x100000000000000,
];

/// The tier rule's constants as one digest (its candidates, the reference rows, the ladder):
/// what a release key carries so a key names the rule its tiers follow (the verifier's ROM
/// reader recomputes the ROM digest that holds it).
pub(crate) fn rule_digest() -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"design-b canonical tier rule v1");
    h.update(&[u8::from(CANON_TIERS)]);
    for t in RULE {
        h.update(&(t.tag.len() as u64).to_le_bytes());
        h.update(t.tag.as_bytes());
        h.update(&[
            u8::from(t.chipwise),
            u8::from(t.tail_chipwise),
            t.rounds.map_or(0xff, |q| q as u8),
        ]);
    }
    for r in REFERENCE.iter().flatten() {
        h.update(&(*r as u64).to_le_bytes());
    }
    for x in LADDER {
        h.update(&x.to_le_bytes());
    }
    *h.finalize().as_bytes()
}

/// `ceil(r · rung j)`, exactly.
fn rung_target(r: usize, j: usize) -> usize {
    ((r as u128 * LADDER[j] as u128).div_ceil(1u128 << 32)) as usize
}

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

/// The rows of chip `c` that rung `j` of the ladder holds at level 1.
#[cfg(feature = "designb-v3")]
pub(crate) fn level1_rung(c: usize, j: usize) -> usize {
    rung_target(REFERENCE[0][c], j)
}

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

fn reference(rows: &ProgramRows) -> &'static [usize; NUM_CHIPS] {
    if rows.lean_tail.is_some() {
        return &REFERENCE[0];
    }
    // XALU rows at or past the geometric mean of the two references' (in integers: x² ≥ a·b).
    let x = rows.real[chip::XALU] as u128;
    let ab = REFERENCE[1][chip::XALU] as u128 * REFERENCE[2][chip::XALU] as u128;
    if x * x >= ab {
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
        Mode::Stated(i) => return Some(stated(i).lfm.iter().cloned().map(Some).collect()),
    };
    let padded = crate::lfm::layout::padded_rows;
    let r = reference(rows);
    // Chips scaled: every instruction chip but the constant-sized ones, with reference rows.
    let scaled = |c: usize| c != chip::CONST && c != chip::PUBLIC && r[c] > 0;
    let lists_at = |j: usize| -> Vec<Option<Vec<usize>>> {
        LFM.iter()
            .map(|&c| {
                let c = c.filter(|&c| scaled(c))?;
                let target = rung_target(r[c], j).max(1);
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
        return Some(
            (0..LFM.len())
                .map(|k| {
                    let c = LFM[k].filter(|&c| scaled(c))?;
                    (0..LADDER.len())
                        .map(|j| lists_at(j)[k].clone())
                        .find(|l| {
                            l.as_ref()
                                .is_some_and(|l| rows.real[c] <= l.iter().sum::<usize>())
                        })
                        .flatten()
                })
                .collect(),
        );
    }
    (0..LADDER.len()).map(lists_at).find(|l| fits(l))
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
        Mode::Stated(i) => {
            let st = stated(i);
            shape.rounds = st.b3l.rounds.clone();
            shape.heads = st.b3l.heads.clone();
            shape.muxes = st.b3l.muxes.clone();
            shape.caps = st.b3l.caps.clone();
            shape.cap_reads = st.b3l.cap_reads.clone();
            // The 160-bit suite's stated B2L chunks too (`levels::stated_b3l` reads them).
            #[cfg(feature = "blake2b-320")]
            {
                shape.b2l_rounds = st.b3l.b2l_rounds.clone();
                shape.b2l_heads = st.b3l.b2l_heads.clone();
            }
            return;
        }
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
    let shape_at = |j: usize| {
        let t = |c: usize| rung_target(r[c], j);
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
        let pick = |f: &dyn Fn(&B3lShape) -> bool| (0..LADDER.len()).map(shape_at).find(|x| f(x));
        let mut sh = shape_at(0);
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
    if let Some(sh) = (0..LADDER.len()).map(shape_at).find(fit) {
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The integer ladder cuts every reference row count to the row target the old
    /// floating-point ladder (`ceil(r · 2^(k/8))`) gave on this platform, at every rung: the
    /// format is unchanged where the old one was well defined.
    #[test]
    fn integer_ladder_matches_the_float_ladder_on_the_references() {
        let mut n = 0;
        for r in REFERENCE.iter().flatten().copied() {
            for (j, k) in (-3 * STEPS..=TOP_OCTAVE * STEPS).enumerate() {
                let s = 2f64.powf(k as f64 / STEPS as f64);
                assert_eq!(
                    rung_target(r, j),
                    (r as f64 * s).ceil() as usize,
                    "r {r} rung {k}"
                );
                n += 1;
            }
        }
        assert_eq!(LADDER[24], 1 << 32);
        assert_eq!(n, 3 * NUM_CHIPS * 217);
        // The geometric-mean split in integers: the same side as the float one around it.
        let (a, b) = (REFERENCE[1][chip::XALU], REFERENCE[2][chip::XALU]);
        let mid = ((a as f64) * (b as f64)).sqrt();
        for x in [mid.floor() as usize, mid.ceil() as usize, a, b] {
            let mut real = [0usize; NUM_CHIPS];
            real[chip::XALU] = x;
            let rows = ProgramRows {
                real,
                width: [0; NUM_CHIPS],
                greedy_lean_tail: false,
                lean_tail: None,
            };
            let want = if x as f64 >= mid {
                &REFERENCE[1]
            } else {
                &REFERENCE[2]
            };
            assert_eq!(reference(&rows), want, "x {x}");
        }
    }

    /// A shape read with no published tier is refused, never cut at a silent tier 0.
    #[test]
    fn no_published_tier_is_refused() {
        let mut real = [0usize; NUM_CHIPS];
        real[chip::XALU] = 7_777_777;
        let rows = ProgramRows {
            real,
            width: [0; NUM_CHIPS],
            greedy_lean_tail: false,
            lean_tail: Some(13),
        };
        let started = std::time::Instant::now();
        assert!(std::panic::catch_unwind(|| mode(&rows)).is_err());
        assert!(started.elapsed() >= CHOICE_WAIT);
        record(&rows, "c".into(), 3);
        assert!(matches!(mode(&rows), Mode::Tier(3)));
        assert_eq!(chosen(&rows, "c"), Some(3));
        assert_eq!(chosen(&rows, "d"), None);
    }

    /// ★ A stated shape that holds fewer rows than the program has in any one family is refused
    /// by name, never cut short; the shape the rows are cut to is taken as it is.
    #[cfg(feature = "canon-tiers")]
    #[test]
    fn a_stated_family_short_of_the_programs_rows_is_refused() {
        use super::super::{ChipCuts, chunks_under};
        let mut real = [0usize; NUM_CHIPS];
        for c in [
            chip::CONST,
            chip::BALU,
            chip::XALU,
            chip::SELECT,
            chip::BITDEC,
            chip::LANES,
            chip::HINT,
            chip::PUBLIC,
            chip::B3L,
            chip::MUX,
            chip::CAP,
            chip::CAP_READ,
        ] {
            real[c] = 3_000;
        }
        let rows = ProgramRows {
            real,
            width: [1; NUM_CHIPS],
            greedy_lean_tail: false,
            lean_tail: None,
        };
        let (lfm, b3l) = chunks_under(Mode::Natural, &rows, &ChipCuts::NONE).expect("the cut");
        let under = |lfm: &[Vec<usize>], b3l: &B3lShape| {
            let (lfm, b3l) = (lfm.to_vec(), b3l.clone());
            let m = Mode::Stated(register_stated(Stated { lfm, b3l }));
            chunks_under(m, &rows, &ChipCuts::NONE)
        };
        assert_eq!(under(&lfm, &b3l), Ok((lfm.clone(), b3l.clone())));
        // Each family in turn in one table too small for its rows.
        let short = |l: &[usize]| vec![l.iter().sum::<usize>().next_power_of_two() / 4];
        for k in 0..lfm.len() - 1 {
            let mut lfm = lfm.clone();
            lfm[k] = short(&lfm[k]);
            let e = under(&lfm, &b3l).expect_err("a short LFM group");
            assert!(e.starts_with(&format!("LFM group {k}:")), "{e}");
        }
        for k in 0..5 {
            let mut b3l = b3l.clone();
            let family = match k {
                0 => &mut b3l.rounds,
                1 => &mut b3l.heads,
                2 => &mut b3l.muxes,
                3 => &mut b3l.caps,
                _ => &mut b3l.cap_reads,
            };
            *family = short(family);
            let e = under(&lfm, &b3l).expect_err("a short lean family");
            assert!(e.starts_with(&format!("lean family {k}:")), "{e}");
        }
    }

    /// ★ A recut last level: the thread that decides the stop reads the tier before the recut
    /// until it binds the recut, a thread with no level bound reads the recut from the first, and
    /// equal rows under another configuration have no recut.
    #[test]
    fn a_recut_is_hidden_from_the_stop_decision_alone() {
        let mut real = [0usize; NUM_CHIPS];
        real[chip::XALU] = 5_432_101;
        let rows = ProgramRows {
            real,
            width: [0; NUM_CHIPS],
            greedy_lean_tail: false,
            lean_tail: None,
        };
        let unbound = || std::thread::scope(|s| s.spawn(|| mode(&rows)).join().expect("a mode"));
        // Twice: a long-lived prover decides the same rows again from the published choice.
        for _ in 0..2 {
            let _level = level_rows(rows, None);
            bind_config(&rows, "last");
            if chosen_mode(&rows, "last").is_none() {
                record_recut(&rows, "last", Mode::Tier(4), Mode::Stated(0));
            }
            assert_eq!(mode(&rows), Mode::Tier(4));
            assert_eq!(unbound(), Mode::Stated(0));
            assert!(has_recut());
            bind_recut();
            assert_eq!(mode(&rows), Mode::Stated(0));
        }
        let _level = level_rows(rows, None);
        bind_config(&rows, "not last");
        record(&rows, "not last".into(), 2);
        assert!(!has_recut());
        assert_eq!(mode(&rows), Mode::Tier(2));
    }

    /// ★ Two configurations with equal rows in one process each keep their own choice: a level
    /// bound to its configuration reads that one's, on threads running at once, whichever was
    /// published last.
    #[test]
    fn equal_rows_under_two_configs_read_their_own_choice() {
        let mut real = [0usize; NUM_CHIPS];
        real[chip::XALU] = 6_543_211;
        let rows = ProgramRows {
            real,
            width: [0; NUM_CHIPS],
            greedy_lean_tail: false,
            lean_tail: None,
        };
        record(&rows, "one card".into(), 1);
        record(&rows, "range leaf".into(), 2);
        assert_eq!(chosen(&rows, "one card"), Some(1));
        assert_eq!(chosen(&rows, "range leaf"), Some(2));
        std::thread::scope(|s| {
            for (config, want) in [("one card", 1), ("range leaf", 2)] {
                s.spawn(move || {
                    let _level = level_rows(rows, None);
                    bind_config(&rows, config);
                    for _ in 0..100 {
                        assert!(
                            matches!(mode(&rows), Mode::Tier(i) if i == want),
                            "{config}"
                        );
                    }
                });
            }
        });
        // A read with no level bound takes the latest choice for the rows.
        assert!(matches!(mode(&rows), Mode::Tier(2)));
        record(&rows, "one card".into(), 1);
        assert!(matches!(mode(&rows), Mode::Tier(1)));
        // The guard ends the binding.
        {
            let _level = level_rows(rows, None);
            bind_config(&rows, "range leaf");
            assert!(matches!(mode(&rows), Mode::Tier(2)));
        }
        assert!(matches!(mode(&rows), Mode::Tier(1)));
    }
}
