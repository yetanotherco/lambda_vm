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
             {build}: give a file made by this build for compression {code} (`lean_plan ladder`, its last \
             entry among them) with --tiers: refused"
        ),
    }
}

/// Where to get a file with the largest entry, said of one without it.
pub(crate) fn whole_file() -> &'static str {
    whole_file_for(here())
}

fn whole_file_for(build: Setting) -> &'static str {
    match build == MADE_FOR {
        true => "Leave --tiers out for the VM's own file",
        false => "Add the last entry of `lean_plan ladder`, made by this build, to the file",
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
            assert!(!whole_file_for(other).contains("Leave --tiers out"));
        }
    }
    let given = file(ProofCompression::Four).unwrap().is_some();
    assert_eq!(given, here() == MADE_FOR, "{}", here());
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
