//! The VM's own tier file: for any program, one card, one file a compression. `cli program-key` puts it
//! in a package that is given no other.
//!
//! A proof is refused unless ONE entry has room for its level 1 in EVERY chip, so the file must end in an
//! entry that holds the most rows each chip can have ([`MOST_ROWS`]). The entries below it only save the
//! prover padding: a coarse set for any mix of tables ([`coarse_sizes`]) and a dense one where Ethereum
//! blocks lie ([`block_sizes`]). No entry is a block's own size: the dense ones are the format's rungs
//! ([`super::wlfm::canon_tiers`]), and blocks only told which of them to take.
//!
//! An entry holds the closing roots of the upper levels' programs, so the files are made again after a
//! change of those programs (`lean_plan ladder`, one process an entry, then `lean_plan tiermerge`). The
//! same source gives the same bytes.
//!
//! Compression 1 is the exception to the first rule. Its final proof holds one chain, so the format itself
//! refuses a larger run, by name, and `lean_plan ladder` refuses its size: that file holds every size one
//! chain closes.

use super::compiler::NUM_CHIPS;
use super::designb_tier::TierFile;
use super::last_level::ProofCompression;
use super::wlfm::canon_tiers::level1_rung;
use crate::block_whir::{B3_BASE_GROUP_POLYS, BLOCK_MAX_GROUPS};

type Rows = [usize; NUM_CHIPS];

/// Level 1's rows by chip as a sum of parts, each measured by the count pass on synthetic statements:
/// a kind and height of table at a time, 1 to 4 tables, sharing a group and in groups of their own.
struct Parts {
    /// Once a level.
    once: Rows,
    /// A group of tables, and each of its polynomials.
    group: Rows,
    polynomial: Rows,
    /// The most any one table adds.
    table: Rows,
    /// The most all the tables of a run add: the largest sum over the kinds, each cut where the prover
    /// cuts it and under its cap, that the cells of [`BLOCK_MAX_GROUPS`] groups and the block's cap on
    /// tables leave room for.
    tables: Rows,
}

// Chips: CONST, BALU, XALU, SELECT, BITDEC, LANES, HINT, PUBLIC, B3L, MUX, CAP, CAP_READ, B2L.
#[rustfmt::skip]
const PARTS: Parts = Parts {
    once:       [1_659, 100_241, 253_007, 7_074, 30_673, 70_783, 25_669, 4, 12_651, 79_351, 0, 0, 0],
    group:      [79, 43_129, 71_377, 10_243, 5_898, 19_301, 15_262, 0, 8_187, 88_510, 0, 0, 0],
    polynomial: [0, 36, 29_427, 0, 9, 3_691, 14_659, 0, 1_836, 6, 0, 0, 0],
    table:      [2_854, 8_028, 63_091, 0, 12_582, 13_606, 2_644, 0, 1_968, 1_338, 0, 0, 0],
    tables:     [9_594_481, 75_680_846, 150_581_824, 0, 73_708_320, 83_443_824, 18_257_617, 0,
                 12_816_534, 12_980_205, 0, 0, 0],
};

/// Level 1's public words, the same in every run.
const PUBLIC: usize = super::compiler::chip::PUBLIC;

/// `rows` and 5 % more: over the 13 statements at the format's caps that were counted, the sum of the
/// parts was short once, by 2.1 %. The public words are exact.
const fn with_allowance(rows: Rows) -> Rows {
    let mut out = rows;
    let mut c = 0;
    while c < NUM_CHIPS {
        if c != PUBLIC {
            out[c] = (rows[c] * 105).div_ceil(100);
        }
        c += 1;
    }
    out
}

/// The most rows by chip of a level 1 of `groups` groups, `polynomials` polynomials and `tables` tables.
const fn at_most(groups: usize, polynomials: usize, tables: usize) -> Rows {
    let mut out = PARTS.once;
    let mut c = 0;
    while c < NUM_CHIPS {
        let of_tables = tables.saturating_mul(PARTS.table[c]);
        out[c] += groups * PARTS.group[c]
            + polynomials * PARTS.polynomial[c]
            + if of_tables < PARTS.tables[c] {
                of_tables
            } else {
                PARTS.tables[c]
            };
        c += 1;
    }
    with_allowance(out)
}

/// The most rows by chip level 1 has over any statement the prover makes of a run: an upper bound of each
/// chip on its own, which no one statement reaches in all of them. It holds on every statement counted;
/// that no statement passes it is not proved. A statement no prover of ours makes can pass it: tables cut
/// shorter than the prover cuts them, or a table of up to 2^27 rows. It is the production posture's:
/// another query count has other rows.
pub(crate) const MOST_ROWS: Rows = at_most(
    BLOCK_MAX_GROUPS,
    BLOCK_MAX_GROUPS * B3_BASE_GROUP_POLYS,
    usize::MAX,
);

/// Refuses level-1 rows `rows` above what the parts allow for the statement's size: the parts no longer
/// describe level 1, and [`MOST_ROWS`], made of them, may be too small for some run.
pub(crate) fn holds(
    rows: &Rows,
    (groups, polynomials, tables): (usize, usize, usize),
) -> Result<(), String> {
    let most = at_most(groups, polynomials, tables);
    match (0..NUM_CHIPS).find(|&c| rows[c] > most[c]) {
        None => Ok(()),
        Some(c) => Err(format!(
            "level 1 has {} rows of chip {c}, and at most {} were expected of a run of {groups} groups, \
             {polynomials} polynomials and {tables} tables: the bound the largest tier entry is made \
             from does not hold: refused",
            rows[c], most[c]
        )),
    }
}

/// 2^(k/8) in thousandths.
const EIGHTHS: [usize; 8] = [1000, 1091, 1189, 1297, 1414, 1542, 1682, 1834];

/// Sizes for any mix of tables, by rows a chip: a run of so many groups with 3 or 4 polynomials each and
/// 2/8 or 5/8 of the tables' part that goes with that many groups. The groups go up in steps of 2^(1/8)
/// to 256, then of 2^(1/4) to the cap.
fn coarse_sizes() -> Vec<Rows> {
    let mut out = Vec::new();
    for step in (0..=8 * BLOCK_MAX_GROUPS.ilog2() as usize).filter(|s| *s <= 64 || s % 2 == 0) {
        let groups = EIGHTHS[step % 8] << (step / 8);
        for polynomials in [3, 4] {
            for eighths in [2, 5] {
                out.push(std::array::from_fn(|c| {
                    let group = PARTS.group[c] + polynomials * PARTS.polynomial[c];
                    let tables = PARTS.tables[c] * eighths / 8 * groups / BLOCK_MAX_GROUPS;
                    PARTS.once[c] + (group * groups + tables) / 1000
                }));
            }
        }
    }
    out
}

/// Sizes where Ethereum blocks lie, on the rungs the format cuts a level's tables to
/// ([`level1_rung`]), so that a block's own tier is most often one of them: the instruction chips on a
/// rung, the hash heads and the muxes on it or on one beside it, and the hash rounds, which the format
/// cuts in steps of 2^17, from 3/4 of what that rung's heads can have up to all of it.
///
/// Where to be dense was read off 2,226 mainnet blocks of December 2026: their rungs, how far apart
/// the two lie, the least share of the rounds and the height of the constants' table.
fn block_sizes() -> Vec<Rows> {
    use super::{b3l::ROUNDS, compiler::chip};
    const ROUNDS_STEP: usize = 1 << 17;
    let mut out = Vec::new();
    for rung in 4..=46usize {
        for lean in rung - 1..=rung + 1 {
            let heads = level1_rung(chip::B3L, lean);
            let most = (ROUNDS * heads).div_ceil(ROUNDS_STEP);
            for rounds in (1..=most).rev().step_by((most / 16).max(1)) {
                if 4 * rounds < 3 * most {
                    break;
                }
                for (constants, rungs) in [(16, 4..=30), (17, 22..=42), (18, 38..=46)] {
                    if !rungs.contains(&rung) {
                        continue;
                    }
                    let mut rows: Rows = std::array::from_fn(|c| match c {
                        chip::BALU..=chip::HINT => level1_rung(c, rung),
                        _ => 0,
                    });
                    rows[chip::CONST] = 1 << constants;
                    rows[PUBLIC] = PARTS.once[PUBLIC];
                    rows[chip::B3L] = heads.min(rounds * ROUNDS_STEP / ROUNDS);
                    rows[chip::MUX] = level1_rung(chip::MUX, lean);
                    out.push(rows);
                }
            }
        }
    }
    out
}

/// The sizes entries are made for, by rows a chip: the last is [`MOST_ROWS`].
pub(crate) fn sizes() -> Vec<Rows> {
    let mut out = coarse_sizes();
    out.extend(block_sizes());
    out.push(MOST_ROWS);
    out
}

/// The VM's files, each with its digest ([`TierFile::digest`]).
const FILES: [(ProofCompression, &[u8], [u8; 32]); 4] = [
    (
        ProofCompression::One,
        include_bytes!("ladder/compression-1.tiers"),
        [
            0xec, 0xfb, 0x7c, 0xb2, 0x18, 0x8a, 0xec, 0x99, 0xf9, 0x3c, 0x84, 0xf4, 0x6c, 0x30,
            0x9f, 0xd7, 0x87, 0xa2, 0xba, 0x65, 0x5e, 0x7b, 0x8c, 0x29, 0xa4, 0x05, 0x0d, 0x74,
            0x9f, 0xbe, 0xea, 0xa5,
        ],
    ),
    (
        ProofCompression::Two,
        include_bytes!("ladder/compression-2.tiers"),
        [
            0x17, 0x7a, 0xef, 0x3e, 0x28, 0x1d, 0x1d, 0xca, 0xcc, 0xf5, 0xf4, 0x79, 0x9c, 0xed,
            0xd0, 0xfa, 0x58, 0x94, 0x77, 0x7c, 0x44, 0x8a, 0xa8, 0xbd, 0xc7, 0x43, 0x6c, 0x6f,
            0x8a, 0x90, 0xf4, 0x95,
        ],
    ),
    (
        ProofCompression::Three,
        include_bytes!("ladder/compression-3.tiers"),
        [
            0xe7, 0xe9, 0xe6, 0x7d, 0xa1, 0xee, 0xcf, 0x40, 0x80, 0x55, 0xc1, 0x77, 0x0b, 0x5a,
            0xea, 0xca, 0xb1, 0x4b, 0x83, 0xff, 0x42, 0x1a, 0xcf, 0x3e, 0x70, 0x0d, 0x4c, 0x6d,
            0xb4, 0xfc, 0x25, 0x86,
        ],
    ),
    (
        ProofCompression::Four,
        include_bytes!("ladder/compression-4.tiers"),
        [
            0xdc, 0x36, 0x71, 0xef, 0xe0, 0x67, 0xe5, 0xb9, 0xd7, 0x3b, 0x88, 0x93, 0xfa, 0xba,
            0x6f, 0xd4, 0x35, 0x7f, 0x06, 0x5a, 0xba, 0xb1, 0xec, 0x9c, 0x1f, 0x54, 0xa8, 0x53,
            0x97, 0x93, 0xe0, 0xe5,
        ],
    ),
];

/// The VM's tier file for `compression`; `None` for one it has none for, and under the tests' posture,
/// whose programs are others.
pub(crate) fn file(compression: ProofCompression) -> Result<Option<&'static [u8]>, String> {
    if crate::security_posture::TEST_POSTURE {
        return Ok(None);
    }
    let Some((_, bytes, pin)) = FILES.iter().find(|f| f.0 == compression) else {
        return Ok(None);
    };
    match TierFile::digest(bytes) == *pin {
        true => Ok(Some(bytes)),
        false => Err("the VM's own tier file is not the one this source pins: refused".into()),
    }
}

/// The digest of the pins of all the VM's tier files, for the VM key.
pub(crate) fn digest() -> [u8; 32] {
    let mut hasher = blake3::Hasher::new_derive_key("lambda-vm VM tier files v1");
    for (compression, _, pin) in &FILES {
        hasher.update(&[compression.code()]).update(pin);
    }
    *hasher.finalize().as_bytes()
}

/// ★ The files are the ones this source makes: every size has its entry and no other is there, one entry
/// holds the most rows of every chip, and the smallest entry, built again, is the file's. A file made
/// before a change of the upper levels' programs is caught by the last: make the files again.
#[cfg(all(test, not(feature = "test-security")))]
#[test]
fn the_vms_tier_files_are_this_sources() {
    use super::designb_tier::tier_bytes;
    use super::whir_block::lean_plan::TierBuilder;
    let elf: &[u8] = include_bytes!("testdata/basic-program.elf");
    for (compression, ..) in &FILES {
        let bytes = file(*compression).expect("the pinned file").expect("one");
        let held = TierFile::from_bytes(bytes).expect("a tier file");
        // No file of compression 1 can: the sizes past what one chain closes are left out of it.
        let whole = *compression != ProofCompression::One;
        if whole {
            super::levels::holds_most_rows(&held, compression.last(), compression.stop()).unwrap();
        }
        let mut builder = TierBuilder::new(compression.code()).unwrap();
        builder.anchor_on_run(elf).expect("runs on no input");
        super::levels::on_own_tiers(|| {
            let sizes = builder.ladder_tiers()?;
            let mut keys: Vec<Vec<u8>> = sizes.iter().map(|s| s.2.clone()).collect();
            keys.sort();
            let mut there: Vec<Vec<u8>> = held.entries.iter().map(|e| tier_bytes(&e.l1)).collect();
            there.sort();
            keys.retain(|key| whole || there.contains(key));
            assert!(
                keys == there,
                "{} sizes, {} entries",
                keys.len(),
                there.len()
            );
            let (_, one) = builder.build_one(sizes[0].1)?.ok_or("a new entry")?;
            let one = TierFile::from_bytes(&one)?.entries.remove(0);
            assert!(held.entries.contains(&one), "the smallest entry differs");
            Ok::<_, String>(())
        })
        .unwrap();
    }
}
