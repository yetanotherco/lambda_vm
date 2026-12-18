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
//! PoC only: no fallback candidates (the census' boundary checks are not applied), so a block
//! whose canonical layout crosses a group or the wrap line just proves under it.

use super::{ChipCuts, ProgramRows, chip_chunk_rows_split, chip_cut, chip_split};
use crate::lfm::b3l_tables::B3lShape;
use crate::lfm::compiler::{NUM_CHIPS, chip};

/// Whether the canonical tiers are on (the `canon-tiers` feature): a verifier constant.
pub const CANON_TIERS: bool = cfg!(feature = "canon-tiers");

/// Steps of the ladder per octave (0.125 .. 8, then doubling).
const STEPS: i32 = 8;
/// The round remainder's granularity.
const ROUND_Q: u32 = 17;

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
    let (k, r) = reference_index(rows);
    // PoC print: the program rows a level is tiered from (the 160 reference rows came from these).
    eprintln!(
        "CANON ROWS ref L{} lean_tail {:?} real {:?}",
        k + 1,
        rows.lean_tail,
        rows.real
    );
    r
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
    let found = ladder().into_iter().find(|&s| fits(&lists_at(s)));
    // PoC print: the joint scale and each scaled chip's real / canonical rows.
    if let Some(s) = found {
        let l = lists_at(s);
        let per: Vec<String> = LFM
            .iter()
            .zip(&l)
            .filter_map(|(&c, l)| {
                let (c, l) = (c?, l.as_ref()?);
                Some(format!("{c}:{}/{}", rows.real[c], l.iter().sum::<usize>()))
            })
            .collect();
        eprintln!("CANON LFM scale {s:.4} chip:real/canon {}", per.join(" "));
    }
    found.map(lists_at)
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
    let before = format!("{shape:?}");
    apply_lean_inner(rows, shape);
    eprintln!("CANON LEAN natural {before} canon {shape:?}");
}

fn apply_lean_inner(rows: &ProgramRows, shape: &mut B3lShape) {
    let r = reference(rows);
    // Round tables: the full chunks, the remainder rounded up to 2^ROUND_Q pieces.
    canon_rounds(&mut shape.rounds);
    #[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
    canon_rounds(&mut shape.b2l_rounds);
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

/// A round family's chunks: the full chunks, the remainder rounded up to 2^ROUND_Q pieces.
fn canon_rounds(rounds: &mut Vec<usize>) {
    if let Some(&full) = rounds.iter().max() {
        let mut out: Vec<usize> = rounds.iter().copied().filter(|&x| x == full).collect();
        let rem: usize = rounds.iter().filter(|&&x| x != full).sum();
        if rem > 0 {
            let q = rem.div_ceil(1 << ROUND_Q) << ROUND_Q;
            if q >= full {
                out.push(full);
            } else {
                out.extend(pieces(q));
            }
        }
        *rounds = out;
    }
}
