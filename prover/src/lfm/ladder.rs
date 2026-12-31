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
//! same source gives the same bytes. Every change of a pinned digest gets a full derivation on another
//! machine: a wrong entry lets a false proof verify.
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

/// Level 1's rows by chip as a sum of parts.
///
/// Where the numbers come from: `table` and `polynomial` are measured, by the count pass on synthetic
/// statements of a kind and height of table at a time, 1 to 4 tables, sharing a group and in groups of
/// their own (`level1_rows_by_table` prints them; `polynomial` is the middle of its measures). `tables` is
/// the bound of a linear program over them, under the format's caps. `once` and `group` are FITTED: the
/// most that 1,647 planned runs of the Ethereum guest leave once the other parts are taken off, 2 % added.
/// So those runs are under the bound by construction, and are no test of it. Its tests are the statements
/// at the caps ([`with_allowance`]) and 2,000 mainnet blocks outside the fit, which reach 9 % of the
/// largest entry at most. The fit and the linear program were run outside this source.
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

/// `rows` and 5 % more: over 12 statements at the format's caps, the sum of the parts was short once, by
/// 2.1 %. The public words are exact.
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
/// that no statement passes it is not proved. It is the production posture's: another query count has other
/// rows.
///
/// It is taken at [`BLOCK_MAX_GROUPS`] chains, and a run at that cap opens one more, its prepared stack's:
/// 0.093 % of SELECT, less in every other chip, inside the 5 % allowed. With the allowance on top as well, a
/// run of 1,025 chains would be bounded 111,421 hash rounds above the largest entry; without it the parts
/// reach 95.3 % of that entry, and the most counted at the caps is 66 %. So the constant stays: it is one of
/// the sizes the files are made for.
///
/// What can pass it:
/// * Statements no prover of ours makes: tables cut shorter than the prover cuts them, or a table of up to
///   2^27 rows of a kind it cuts.
/// * One kind is not cut by our prover, ECREC_W, a row a signature recovery. Above 262,144 of them in a run
///   its table is more than 4 polynomials and opens more than one chain. The largest entry still holds such
///   a run up to 2^24 rows, over 8 million recoveries; past that the table alone takes hundreds of GB.
pub(crate) const MOST_ROWS: Rows = at_most(
    BLOCK_MAX_GROUPS,
    BLOCK_MAX_GROUPS * B3_BASE_GROUP_POLYS,
    usize::MAX,
);

/// What to say of level-1 rows `rows` above what the parts allow for a statement of so many chains
/// ([`super::whir_block::WhirBlockPlan::size`]), polynomials and tables; `None` if they are not. Such a run is provable
/// like any other that an entry covers. It says that the parts no longer describe level 1, so
/// [`MOST_ROWS`], made of them, may be too small for some run.
pub(crate) fn excess(
    rows: &Rows,
    (groups, polynomials, tables): (usize, usize, usize),
) -> Option<String> {
    const NAMES: [&str; NUM_CHIPS] = [
        "CONST", "BALU", "XALU", "SELECT", "BITDEC", "LANES", "HINT", "PUBLIC", "B3L", "MUX",
        "CAP", "CAP_READ", "B2L",
    ];
    let most = at_most(groups, polynomials, tables);
    let c = (0..NUM_CHIPS).find(|&c| rows[c] > most[c])?;
    Some(format!(
        "level 1 has {} rows of {}, {} more than expected of a run of {groups} chains, {polynomials} \
         polynomials and {tables} tables: the bound the largest tier entry is made from does not \
         describe this run. Please report it",
        rows[c],
        NAMES[c],
        rows[c] - most[c]
    ))
}

/// 2^(k/8) in thousandths.
const EIGHTHS: [usize; 8] = [1000, 1091, 1189, 1297, 1414, 1542, 1682, 1834];

/// Sizes for any mix of tables, by rows a chip: for 2^(step/8) groups, each of `steps` up to the cap, a run
/// of that many groups with so many polynomials each and so many eighths of the tables' part that goes with
/// them, for each of `mixes`.
fn sizes_by_groups(steps: impl Fn(usize) -> bool, mixes: &[(usize, usize)]) -> Vec<Rows> {
    let mut out = Vec::new();
    for step in (0..=8 * BLOCK_MAX_GROUPS.ilog2() as usize).filter(|s| steps(*s)) {
        let groups = EIGHTHS[step % 8] << (step / 8);
        for (polynomials, eighths) in mixes {
            out.push(std::array::from_fn(|c| {
                let group = PARTS.group[c] + polynomials * PARTS.polynomial[c];
                let tables = PARTS.tables[c] * eighths / 8 * groups / BLOCK_MAX_GROUPS;
                PARTS.once[c] + (group * groups + tables) / 1000
            }));
        }
    }
    out
}

/// The one-card sizes for any mix of tables: 3 or 4 polynomials a group and 2/8 or 5/8 of the tables' part.
/// The groups go up in steps of 2^(1/8) to 256, then of 2^(1/4) to the cap.
fn coarse_sizes() -> Vec<Rows> {
    let steps = |s| s <= 64 || s % 2 == 0;
    sizes_by_groups(steps, &[(3, 2), (3, 5), (4, 2), (4, 5)])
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

/// The [`block_sizes`], by place, that the two-card list leaves out: those whose wrap's shape at most two
/// sizes of the list have. Each of the 14 shapes would add about 100 pairs to the pair file to spare a few
/// halves some padding. `two_card_rare_sizes` checks them.
const TWO_CARD_RARE: [usize; 20] = [
    69, 75, 248, 249, 483, 643, 644, 657, 658, 661, 662, 722, 731, 737, 738, 747, 748, 752, 753,
    754,
];

/// The sizes the two-card list has an entry for, by rows a chip of ONE card's level 1, a range leaf, which
/// verifies its own groups and reads the roots of all: for any mix of tables a size each time the groups
/// double, and the one-card sizes for Ethereum blocks but the rare ones. A leaf has a public word more than a
/// whole run, its share of the sum.
///
/// The list ends before the first size whose wrap needs a chain of five levels even beside the smallest one:
/// [`TWO_CARD_GROUPS_END`] groups, and [`MOST_ROWS`] past it. A leaf that no size has room for in every chip
/// has no entry, and its block is to be proved on one card.
/// `sizes_past_the_two_card_list_take_five_levels` checks the end. No test that runs by itself does: run it
/// by hand after any change of how a wrap or a join is built.
#[cfg_attr(not(feature = "designb-v3"), allow(dead_code))]
pub(crate) fn two_card_sizes() -> Vec<Rows> {
    let kept = |(i, rows)| (!TWO_CARD_RARE.contains(&i)).then_some(rows);
    let mut out = sizes_by_groups(
        |s| s % 8 == 0 && 1 << (s / 8) < TWO_CARD_GROUPS_END,
        TWO_CARD_MIX,
    );
    out.extend(block_sizes().into_iter().enumerate().filter_map(kept));
    for rows in &mut out {
        rows[PUBLIC] = LEAF_PUBLIC;
    }
    out
}

/// The groups, a power of two, of the first size for any mix of tables past the two-card list.
const TWO_CARD_GROUPS_END: usize = 1024;

/// The polynomials a group and the eighths of the tables' part of those sizes.
const TWO_CARD_MIX: &[(usize, usize)] = &[(4, 5)];

/// A range leaf's public words: the four of a whole run's level 1 and the leaf's share of the sum.
const LEAF_PUBLIC: usize = PARTS.once[PUBLIC] + 1;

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

/// The VM's own files for a proof made on two cards, at compression 3: the list, an entry a size of
/// [`two_card_sizes`] with the wrap over it, and the pair file, an entry an ordered pair of the list's
/// distinct wrap shapes with the chain above the two. Each with its digest. The pair file's rule names the
/// list's digest too.
struct TwoCardFiles {
    list: (&'static [u8], [u8; 32]),
    pairs: (&'static [u8], [u8; 32]),
}

const TWO_CARDS: TwoCardFiles = TwoCardFiles {
    list: (
        include_bytes!("ladder/two-cards-3.list"),
        [
            0x4d, 0x4d, 0x18, 0xa5, 0x2b, 0x61, 0xfe, 0xc6, 0xd6, 0x26, 0x71, 0x44, 0x08, 0x2a,
            0x07, 0xf0, 0xaa, 0xd8, 0xfb, 0x63, 0x50, 0xad, 0xad, 0xf0, 0x49, 0x72, 0x52, 0xbb,
            0x5b, 0xa5, 0xff, 0x55,
        ],
    ),
    pairs: (
        include_bytes!("ladder/two-cards-3.pairs"),
        [
            0x90, 0x48, 0xee, 0x8a, 0xdc, 0x78, 0x83, 0x8a, 0xe5, 0x37, 0x38, 0xc5, 0xb1, 0x9f,
            0x12, 0x73, 0x3d, 0xd3, 0xa8, 0xfd, 0xc2, 0x4d, 0x40, 0x7a, 0x0c, 0xea, 0x84, 0x22,
            0x2f, 0x69, 0x22, 0x04,
        ],
    ),
};

/// The bytes of the VM's own list and pair file.
#[derive(Clone, Copy)]
#[cfg_attr(not(feature = "designb-v3"), allow(dead_code))]
pub(crate) struct TwoCardBytes {
    pub(crate) list: &'static [u8],
    pub(crate) pairs: &'static [u8],
}

/// The VM's own list and pair file in this build, `None` where [`file`] has none: the one way to their
/// bytes. They serve a package of any one-card compression: a proof made on two cards has the pair file's
/// ([`TierFile::range_compression`]).
#[cfg_attr(not(feature = "designb-v3"), allow(dead_code))]
pub(crate) fn two_card_files() -> Result<Option<TwoCardBytes>, String> {
    if !is_for_this_build() {
        return Ok(None);
    }
    let TwoCardFiles { list, pairs } = TWO_CARDS;
    match [list, pairs]
        .iter()
        .all(|(b, pin)| TierFile::digest(b) == *pin)
    {
        true => Ok(Some(TwoCardBytes {
            list: list.0,
            pairs: pairs.0,
        })),
        false => {
            Err("the VM's own two-card files are not the ones this source pins: refused".into())
        }
    }
}

/// What an entry's identity takes from the build's chains besides their schedule. A verifier of another
/// setting refuses every proof made with these entries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Setting {
    /// The target the query counts are sized for.
    bits: u8,
    hash: &'static str,
    /// The degree of the challenges' field.
    degree: usize,
}

/// The setting the files were made for: the release's.
const MADE_FOR: Setting = Setting {
    bits: 128,
    hash: "blake3-std",
    degree: 3,
};

/// This build's setting. The tests' posture has its own target, `security-160` too; `blake2b-256` and
/// `ext4` have another hash and another field.
fn here() -> Setting {
    Setting {
        bits: crate::security_posture::chain_security_bits(),
        hash: multilinear::whir_hash::WHIR_HASH_NAME,
        degree: crate::tables::types::EXT_DEGREE,
    }
}

impl std::fmt::Display for Setting {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self { bits, hash, degree } = self;
        write!(
            f,
            "{bits} bits with {hash} over an extension of degree {degree}"
        )
    }
}

/// The VM's tier file for `compression` in this build; `None` for one it has none for, and where the
/// chains have another setting than the one the files were made for.
pub(crate) fn file(compression: ProofCompression) -> Result<Option<&'static [u8]>, String> {
    file_for(here(), compression)
}

fn file_for(
    build: Setting,
    compression: ProofCompression,
) -> Result<Option<&'static [u8]>, String> {
    let Some((_, bytes, pin)) = FILES.iter().find(|f| f.0 == compression) else {
        return Ok(None);
    };
    if build != MADE_FOR {
        return Ok(None);
    }
    match TierFile::digest(bytes) == *pin {
        true => Ok(Some(bytes)),
        false => Err("the VM's own tier file is not the one this source pins: refused".into()),
    }
}

/// The refusal where a package needs a tier file and [`file`] has none.
pub(crate) fn no_file(compression: ProofCompression) -> String {
    no_file_for(here(), compression)
}

fn no_file_for(build: Setting, compression: ProofCompression) -> String {
    let code = compression.code();
    match build == MADE_FOR {
        true => format!(
            "the VM has no tier file for compression {code}: give one with --tiers: refused"
        ),
        false => format!(
            "the VM's tier files are for chains of {MADE_FOR}, and this build's chains have a target of \
             {build}: give a file made by this build for compression {code} (`lean_plan ladder`) with \
             --tiers: refused"
        ),
    }
}

/// Whether this build's chains have the setting the files, and [`MOST_ROWS`], were made for.
pub(crate) fn is_for_this_build() -> bool {
    here() == MADE_FOR
}

/// The digest of the pins of all the VM's tier files, for the VM key: each with its kind, one card's (1), two
/// cards' list (2) or pair file (3), and its compression.
pub(crate) fn digest() -> [u8; 32] {
    let mut hasher = blake3::Hasher::new_derive_key("lambda-vm VM tier files v2");
    let mut add = |kind: u8, compression: ProofCompression, pin: &[u8; 32]| {
        hasher.update(&[kind, compression.code()]).update(pin);
    };
    for (compression, _, pin) in &FILES {
        add(1, *compression, pin);
    }
    // The two-card files' compression is the pair file's; one list serves any.
    add(2, ProofCompression::Three, &TWO_CARDS.list.1);
    add(3, ProofCompression::Three, &TWO_CARDS.pairs.1);
    *hasher.finalize().as_bytes()
}

/// ★ Each file is the one its pin names, and a tier file with entries. In every posture.
#[cfg(test)]
#[test]
fn every_tier_file_has_its_digest() {
    for (compression, bytes, pin) in &FILES {
        assert_eq!(TierFile::digest(bytes), *pin, "{compression:?}");
        let held = TierFile::from_bytes(bytes).expect("a tier file");
        assert!(held.entries.len() > 700, "{compression:?}");
    }
}

/// ★ The files go only to a build whose chains have the setting they were made for, which the default build
/// has; any other is told so before a package is made. In every posture.
#[cfg(test)]
#[test]
fn a_build_of_another_chain_setting_gets_no_tier_file() {
    // In a build with none of the features that move it, the setting is the files'.
    if !cfg!(any(
        feature = "security-160",
        feature = "blake2b-256",
        feature = "ext4"
    )) {
        let production = Setting {
            bits: crate::multilinear_prove::CHAIN_SECURITY_BITS,
            ..here()
        };
        assert_eq!(production, MADE_FOR);
    }
    let of = |change: fn(&mut Setting)| {
        let mut setting = MADE_FOR;
        change(&mut setting);
        setting
    };
    let others = [
        of(|s| s.bits = crate::security_posture::TEST_CHAIN_SECURITY_BITS),
        of(|s| s.bits = 160),
        of(|s| s.hash = "blake2b-256"),
        of(|s| s.degree = 4),
    ];
    for (compression, bytes, _) in &FILES {
        assert_eq!(file_for(MADE_FOR, *compression), Ok(Some(*bytes)));
        for other in others {
            assert_eq!(file_for(other, *compression), Ok(None), "{other}");
            let said = no_file_for(other, *compression);
            assert!(said.contains(&other.to_string()), "{said}");
        }
    }
    let given = file(ProofCompression::Four).unwrap().is_some();
    assert_eq!(given, is_for_this_build(), "{}", here());
}

/// ★ The files are the ones this source makes: every size has its entry and no other is there, one entry
/// holds the most rows of every chip, and the smallest entry of each level count, built again, is the
/// file's. Each level count has programs of its own, so a file made before a change of the upper
/// levels is caught here: make the files again. Of the entries of 5 levels the smallest at compression 4 is
/// built too, 263 M rows and 25 GB; at 2 and 3 the smallest has 667 M rows, too large for a test.
#[cfg(all(test, not(feature = "test-security")))]
#[test]
fn the_vms_tier_files_are_this_sources() {
    use super::designb_tier::{tier_bytes, tier_rows};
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
            let mut built = 0;
            let most = if *compression == ProofCompression::Four {
                5
            } else {
                4
            };
            for levels in 2..=most {
                let of_levels = held
                    .entries
                    .iter()
                    .filter(|e| usize::from(e.levels) == levels);
                let Some(entry) = of_levels.min_by_key(|e| tier_rows(&e.l1)) else {
                    continue;
                };
                let key = tier_bytes(&entry.l1);
                let size = sizes.iter().find(|s| s.2 == key).expect("its size").1;
                let (rows, one) = builder.build_one(size)?.ok_or("a new entry")?;
                let one = TierFile::from_bytes(&one)?.entries.remove(0);
                assert!(
                    one == *entry,
                    "{compression:?}: the entry of {rows} rows and {levels} levels is not this \
                     source's: make the tier files again"
                );
                built += 1;
            }
            assert_eq!(built, if whole { most - 1 } else { 1 }, "{compression:?}");
            Ok::<_, String>(())
        })
        .unwrap();
    }
}

/// ★ A program much larger than the guest the parts were fitted on: its prepared stack takes a longer chain
/// than that guest's, and a run of few groups is still under the bound and has an entry. Counted without
/// the prepared stack, as the parts once were, the same run is over the bound: the case is reached.
#[cfg(all(test, not(feature = "test-security")))]
#[test]
fn a_large_programs_run_is_under_the_bound_and_has_an_entry() {
    use super::designb_host::tests as designb;
    use super::whir_block::lean_plan::TierBuilder;
    // 5 million instructions: halt, and no-ops never run.
    let elf = {
        let code: Vec<u8> = [0x05d0_0893u32, 0x0000_0073]
            .into_iter()
            .chain(std::iter::repeat_n(0x0000_0013, 5_000_000))
            .flat_map(u32::to_le_bytes)
            .collect();
        let (at, size) = (120u64, code.len() as u64);
        let mut elf = b"\x7fELF\x02\x01\x01".to_vec();
        elf.resize(16, 0);
        elf.extend([2u16, 243].iter().flat_map(|x| x.to_le_bytes()));
        elf.extend(1u32.to_le_bytes());
        elf.extend([0x1_0000u64, 64, 0].iter().flat_map(|x| x.to_le_bytes()));
        elf.extend(0u32.to_le_bytes());
        elf.extend(
            [64u16, 56, 1, 64, 0, 0]
                .iter()
                .flat_map(|x| x.to_le_bytes()),
        );
        elf.extend([1u32, 5].iter().flat_map(|x| x.to_le_bytes()));
        elf.extend(
            [at, 0x1_0000, 0x1_0000, size, size, 4096]
                .iter()
                .flat_map(|x| x.to_le_bytes()),
        );
        assert_eq!(elf.len() as u64, at);
        elf.extend(code);
        elf
    };
    let file = file(ProofCompression::Four).unwrap().unwrap();
    let file = TierFile::from_bytes(file).unwrap();
    let mut builder = TierBuilder::new(ProofCompression::Four.code()).unwrap();
    builder.anchor_on_run(&elf).expect("the program halts");
    assert_eq!(builder.anchor_excess(), None);
    builder.anchor_fits(&file).expect("an entry covers it");
    // One full group.
    let statement = designb::listed_statement(&elf, "KECCAK_RND:16:4").expect("a statement");
    let ((groups, polynomials, tables), rows) = designb::rows_of(&elf, &statement, 8).unwrap();
    assert_eq!(excess(&rows, (groups, polynomials, tables)), None);
    let without = (groups - 1, polynomials, tables);
    assert!(excess(&rows, without).is_some(), "{without:?}: {rows:?}");
}

/// ★ The sizes left out of the two-card list are the ones its rule names: counted with them, at most two
/// sizes have their wrap's shape. That at least three have each other block size's is
/// [`the_two_card_files_are_this_sources`]'s. The wraps left out are laid out, nothing committed; the
/// shapes of the others are the list's.
#[cfg(all(test, feature = "designb-v3", not(feature = "test-security")))]
#[test]
#[ignore = "lays out 20 wraps, one after the other: about 10 GB"]
fn two_card_rare_sizes() {
    use super::cluster_levels::{W_WRAP_PROFILE, WPlanBits, leaf_of_rows, w_wrap_prebuild};
    use super::designb_tier::{level1_tier, tier_bytes};
    use super::l1_key::LastShape;
    let (blocks, bits) = (block_sizes(), WPlanBits::of_format());
    // Each distinct leaf and its wrap's shape.
    let list = TierFile::from_bytes(TWO_CARDS.list.0).expect("a list");
    let entries = list.entries.iter();
    let mut shape_of: std::collections::BTreeMap<_, _> = entries
        .map(|e| (tier_bytes(&e.l1), tier_bytes(&e.last)))
        .collect();
    let mut rare = Vec::new();
    for i in TWO_CARD_RARE {
        let mut rows = blocks[i];
        rows[PUBLIC] = LEAF_PUBLIC;
        let leaf = leaf_of_rows(&bits, rows, crate::b2h::from32([0; 32])).unwrap();
        let (_, pre) = w_wrap_prebuild(&leaf, &bits, W_WRAP_PROFILE).unwrap();
        let shape = tier_bytes(&LastShape::of(pre.artifacts()));
        shape_of.insert(tier_bytes(&level1_tier(&leaf.artifacts)), shape.clone());
        rare.push((i, shape));
    }
    for (i, shape) in rare {
        let sharing = shape_of.values().filter(|s| **s == shape).count();
        assert!(sharing <= 2, "size {i}: {sharing}");
    }
}

/// ★ The two-card list ends where its rule says: the wrap of the next size for any mix of tables, and the
/// wrap of [`MOST_ROWS`], need a fifth level even beside the smallest wrap.
#[cfg(all(test, feature = "designb-v3", not(feature = "test-security")))]
#[test]
#[ignore = "builds two wraps past the list: about 88 GB, some minutes"]
fn sizes_past_the_two_card_list_take_five_levels() {
    use super::cluster_levels::{WList, WPlanBits, leaf_of_rows, w_release_wrap};
    use super::designb_tier::tier_rows;
    use super::whir_block::lean_plan::TwoCardBuilder;
    let list = WList::from_bytes(TWO_CARDS.list.0).expect("a list");
    let shapes = list.shapes();
    let smallest = shapes.iter().min_by_key(|e| tier_rows(&e.last)).unwrap();
    let builder = TwoCardBuilder::new().expect("the sizes");
    let next = |s: usize| 1 << (s / 8) == TWO_CARD_GROUPS_END && s.is_multiple_of(8);
    let past = sizes_by_groups(next, TWO_CARD_MIX);
    assert_eq!(past.len(), 1);
    for mut rows in past.into_iter().chain([MOST_ROWS]) {
        rows[PUBLIC] = LEAF_PUBLIC;
        let bits = WPlanBits::of_format();
        let leaf = leaf_of_rows(&bits, rows, crate::b2h::from32([0; 32])).unwrap();
        let (large, _) = w_release_wrap(&bits, &leaf).unwrap();
        for pair in [[*smallest, &large], [&large, *smallest]] {
            let entry = builder.pair_entry(&list, pair).unwrap();
            assert_eq!(entry.levels, 5, "{} rows", tier_rows(&large.last));
        }
    }
}

/// ★ A wrap's entry is a function of its leaf's tables alone: the same for two statements the leaf could
/// be bound to, and the leaf itself is not.
#[cfg(all(test, feature = "designb-v3", not(feature = "blake2b-320")))]
#[test]
fn an_entry_does_not_depend_on_the_leafs_statement() {
    use super::cluster_levels::{WPlanBits, leaf_of_rows, w_release_wrap};
    let bits = WPlanBits::of_format();
    let [a, b] = [1u8, 2].map(|n| {
        let leaf = leaf_of_rows(&bits, two_card_sizes()[0], crate::b2h::from32([n; 32])).unwrap();
        let entry = w_release_wrap(&bits, &leaf).unwrap().0;
        (leaf.artifacts.program_id, entry)
    });
    assert_ne!(a.0, b.0);
    assert!(a.1 == b.1);
}

/// ★ The two-card files are the ones their pins name, and the pair file has as many entries as the list's
/// wrap shapes have ordered pairs. In every posture.
///
/// Where the build's chains are the files', the identity each entry states is the one a verifier of this
/// build makes from the entry's shape and closing roots, for every entry: one with a wrong shape, root or
/// identity is caught here without a level built again. That the roots are the right program's is not.
#[cfg(all(test, not(feature = "blake2b-320")))]
#[test]
fn the_two_card_files_have_their_digests() {
    let TwoCardFiles { list, pairs } = TWO_CARDS;
    for (bytes, pin) in [list, pairs] {
        assert_eq!(TierFile::digest(bytes), pin);
    }
    let [list, pairs] = [list.0, pairs.0].map(|b| TierFile::from_bytes(b).expect("a tier file"));
    assert_eq!((list.first, pairs.first), (1, 2));
    let mut shapes: Vec<_> = list
        .entries
        .iter()
        .map(|e| super::designb_tier::tier_bytes(&e.last))
        .collect();
    shapes.sort();
    shapes.dedup();
    assert_eq!(shapes.len().pow(2), pairs.entries.len());
    if !is_for_this_build() {
        return;
    }
    for (i, e) in list.entries.iter().enumerate() {
        super::cluster_levels::WList::check_entry(e).unwrap_or_else(|e| panic!("size {i}: {e}"));
    }
    let last = ProofCompression::Three.last();
    for (i, e) in pairs.entries.iter().enumerate() {
        super::levels::tier_last_artifacts(e, last).unwrap_or_else(|e| panic!("pair {i}: {e}"));
    }
}

/// ★ The two-card files are the ones this source makes.
/// - Every size has its entry in the list and no other is there. At least three entries share the wrap shape
///   of each size for Ethereum blocks.
/// - The pair file is this list's and this build's by its rule, and holds every ordered pair of the list's
///   wrap shapes and no other.
/// - The smallest entries, built again, are the files': of the list, and of the pairs whose chain ends at
///   level 3 and at level 4. So is the entry in the middle of the list, and a pair of the two largest
///   shapes, whose chain ends at level 5. The first of them has more than one closing root.
///
/// A file made before a change of the wrap, the join or a level above is caught here: make both files again.
#[cfg(all(test, feature = "designb-v3", not(feature = "test-security")))]
#[test]
fn the_two_card_files_are_this_sources() {
    use super::cluster_levels::{WList, w_pair_key};
    use super::designb_tier::{TierEntry, tier_bytes, tier_rows};
    use super::whir_block::lean_plan::TwoCardBuilder;
    let files = two_card_files().expect("the pinned files");
    let files = files.expect("this build's");
    let list = WList::from_bytes(files.list).expect("a list");
    let pairs = TierFile::from_bytes(files.pairs).expect("a pair file");
    assert_eq!(pairs.range_compression(), Ok(ProofCompression::Three));
    let builder = TwoCardBuilder::new().expect("the sizes");

    let mut sizes = std::collections::BTreeMap::new();
    for rows in two_card_sizes() {
        let tier = builder.tier(rows);
        sizes.insert((tier_rows(&tier), tier_bytes(&tier)), ());
    }
    let mut entries: Vec<&TierEntry> = list.entries().iter().collect();
    entries.sort_by_key(|e| (tier_rows(&e.l1), tier_bytes(&e.l1)));
    let there = entries
        .iter()
        .map(|e| (tier_rows(&e.l1), tier_bytes(&e.l1)));
    assert!(sizes.into_keys().eq(there), "make the list again");

    let mut of_blocks: Vec<&TierEntry> = Vec::new();
    for (i, mut rows) in block_sizes().into_iter().enumerate() {
        if TWO_CARD_RARE.contains(&i) {
            continue;
        }
        rows[PUBLIC] = LEAF_PUBLIC;
        let tier = builder.tier(rows);
        let of = entries.iter().find(|e| e.l1 == tier).expect("its entry");
        if of_blocks.iter().any(|e| e.last == of.last) {
            continue;
        }
        let sharing = entries.iter().filter(|e| e.last == of.last).count();
        assert!(sharing >= 3, "size {i}: {sharing}");
        of_blocks.push(of);
    }

    assert!(
        pairs.rule == builder.pair_rule(&list),
        "make the pair file again"
    );
    let of_pair = |pair: [&TierEntry; 2]| {
        let key = w_pair_key(&pair.map(|e| e.last.clone()));
        pairs.lookup(&key).ok()
    };
    let shapes = list.shapes();
    let mut held = 0;
    for a in &shapes {
        held += shapes.iter().filter(|b| of_pair([a, b]).is_some()).count();
    }
    assert_eq!(held, pairs.entries.len(), "an entry of no pair");
    assert_eq!(shapes.len().pow(2), held, "a pair without an entry");

    for i in [0, entries.len() / 2] {
        let again = builder.wrap_entry(i).expect("the wrap builds");
        assert!(again == *entries[i], "entry {i}: make the list again");
    }
    // The pairs of a shape with itself, the smallest shapes first.
    let mut shapes = shapes;
    shapes.sort_by_key(|e| tier_rows(&e.last));
    for levels in [3, 4] {
        let ends = |e: &&&TierEntry| of_pair([**e, **e]).is_some_and(|p| p.levels == levels);
        let e = shapes.iter().find(ends).expect("a pair of these levels");
        let again = builder.pair_entry(&list, [*e, *e]);
        let again = again.expect("the pair builds");
        assert!(
            again == *of_pair([*e, *e]).expect("its entry"),
            "{levels} levels: make the pair file again"
        );
    }
    let [.., second, largest] = shapes[..] else {
        panic!("two shapes")
    };
    assert!(largest.last_roots.len() > 1);
    let pair = [largest, second];
    let again = builder.pair_entry(&list, pair).expect("the pair builds");
    assert_eq!(again.levels, 5);
    assert!(
        Some(&again) == of_pair(pair),
        "5 levels: make the pair file again"
    );
}

/// ★ A verifier takes a pair's entry of five levels: the file reads, the pair is found by its two shapes and
/// the last level is made from the entry. With a level cut off its end, or one added there, the last
/// identity is another level's and the entry is refused; a level count that is not that of the identities
/// does not even read.
#[cfg(all(test, feature = "designb-v3", not(feature = "test-security")))]
#[test]
fn an_entry_of_five_levels_is_taken_whole_and_no_other_way() {
    use super::cluster_levels::{WList, w_pair_key};
    use super::designb_tier::{TierEntry, tier_rows};
    use super::levels::tier_last_artifacts;
    let files = two_card_files().unwrap().expect("this build's");
    let pairs = TierFile::from_bytes(files.pairs).expect("a pair file");
    let list = WList::from_bytes(files.list).expect("a list");
    let mut shapes = list.shapes();
    shapes.sort_by_key(|e| tier_rows(&e.last));
    let [.., second, largest] = shapes[..] else {
        panic!("two shapes")
    };
    let last = ProofCompression::Three.last();
    let one = |entry: &TierEntry| {
        let file = TierFile::new_at(2, pairs.rule.clone(), vec![entry.clone()]);
        TierFile::from_bytes(&file.map(|f| f.to_bytes())?)
    };
    let mut five = 0;
    for pair in [[second, largest], [largest, second], [largest, largest]] {
        let key = w_pair_key(&pair.map(|e| e.last.clone()));
        let entry = pairs.lookup(&key).expect("the pair's entry");
        assert_eq!((entry.levels, entry.upper_ids.len()), (5, 3));
        let read = one(entry).expect("it reads");
        tier_last_artifacts(read.lookup(&key).unwrap(), last).expect("taken");
        five += 1;

        let mut cut = entry.clone();
        cut.upper_ids.pop();
        cut.levels -= 1;
        let mut added = entry.clone();
        added.upper_ids.push([7; 32]);
        added.levels += 1;
        for other in [cut, added] {
            let read = one(&other).expect("as many identities as levels");
            let e = tier_last_artifacts(&read.entries[0], last).err().unwrap();
            assert!(e.contains("last identity is not the one"), "{e}");
        }
        for levels in [4, 6] {
            let mut other = entry.clone();
            other.levels = levels;
            let e = one(&other).expect_err("another count");
            assert!(e.contains("upper identities"), "{e}");
        }
    }
    let stated = pairs.entries.iter().filter(|e| e.levels == 5).count();
    assert_eq!(five, stated, "no other pair takes five");
}

/// ★ The plan bits the two-card files are made under are those of a two-card statement's plan, whatever the
/// statement: the pair file's rule states them, and a verifier compares them with its plan's.
#[cfg(all(test, feature = "designb-v3", not(feature = "blake2b-320")))]
#[test]
fn a_two_card_plans_bits_are_the_formats() {
    use super::cluster_levels::{WPlanBits, cluster_plan_from};
    use super::designb_host::tests as designb;
    let elf: &[u8] = include_bytes!("testdata/basic-program.elf");
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let opts = super::proof::block_base_options_under(&format.zf);
    for spec in ["KECCAK_RND:16:8", "ECDAS:17:32,COPY_W:20:4"] {
        let statement = designb::listed_statement(elf, spec).expect("a statement");
        let map = designb::two_card_map(statement.groups.len()).expect("two leaves");
        let view = statement.view();
        let plan = cluster_plan_from(elf.into(), &opts, &format, view, None.into(), Some(&map));
        let plan = plan.expect("a plan");
        assert_eq!(WPlanBits::of(&plan), WPlanBits::of_format(), "{spec}");
    }
}
