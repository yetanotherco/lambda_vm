//! The prepared stack of every run is in a key made from the ELF alone: the runs are counted and packed as
//! the prover packs them, and level 1 is derived as a verifier derives it, which looks each stack up in the
//! key and builds none. Nothing is proved. A run of one range and a run of two ranges list a stack in two
//! orders when DECODE is taller than a page.

use super::*;
use crate::lfm::verifier_key::KeyMode;
use crate::lfm::whir_block::{PreparedRootsFrom, WhirBlockPlan};

/// An RV64 instruction word: `imm[11:0] rs1 funct3 rd opcode`.
fn i(op: u32, f3: u32, rd: u32, rs1: u32, imm: i32) -> u32 {
    (imm as u32) << 20 | rs1 << 15 | f3 << 12 | rd << 7 | op
}

/// A guest of `instructions` instructions that writes one word in each of `n` pages in a row, `n` the
/// first word of its input, and commits nothing ([`guest_of`]).
fn page_guest(instructions: usize, sparse: bool) -> Vec<u8> {
    let (addi, slli) = (
        |rd, rs1, imm| i(0x13, 0, rd, rs1, imm),
        |rd, by| i(0x13, 1, rd, rd, by),
    );
    let code = [
        // x5 = the private input, x7 = its first word after the length.
        addi(5, 0, 255),
        slli(5, 24),
        i(0x03, 2, 7, 5, 4),
    ];
    let end = [
        addi(10, 0, 0),  // exit code 0
        addi(17, 0, 93), // halt
        0x0000_0073,     // ecall
    ];
    guest_of(
        [&code[..], &WRITE_PAGES, &end].concat(),
        instructions,
        sparse,
    )
}

/// Writes one word in each of x7 pages in a row from 2^33, and leaves x7 = 0.
const WRITE_PAGES: [u32; 9] = [
    // x6 = 2^33, x28 = a page's 2^18 bytes.
    0x0010_0313, // addi x6, x0, 1
    0x0213_1313, // slli x6, x6, 33
    0x0010_0e13, // addi x28, x0, 1
    0x012e_1e13, // slli x28, x28, 18
    // while x7 != 0 { [x6] = x28; x6 += x28; x7 -= 1 }
    0x0003_8a63, // beq x7, x0, +20
    0x01c3_3023, // sd x28, 0(x6)
    0x01c3_0333, // add x6, x6, x28
    0xfff3_8393, // addi x7, x7, -1
    0xff1f_f06f, // jal x0, -16
];

/// A guest of `instructions` instructions that writes one word in each of `n` pages in a row, runs for
/// 1.2 million cycles, more than one window of a range list, and commits nothing ([`guest_of`]).
fn long_guest(instructions: usize, sparse: bool, n: u32) -> Vec<u8> {
    let count = [
        (n + 0x800) & 0xffff_f000 | 0x3b7,    // lui x7, n's upper bits
        i(0x13, 0, 7, 7, (n & 0xfff) as i32), // addi x7, x7, n's lower bits
    ];
    let code = [
        0x0009_03b7,           // lui x7, 0x90
        i(0x13, 0, 7, 7, -1),  // addi x7, x7, -1
        0xfe03_9ee3,           // bne x7, x0, -4
        i(0x13, 0, 10, 0, 0),  // exit code 0
        i(0x13, 0, 17, 0, 93), // halt
        0x0000_0073,           // ecall
    ];
    guest_of(
        [&count[..], &WRITE_PAGES, &code].concat(),
        instructions,
        sparse,
    )
}

/// A guest that runs `code`, in one loaded segment of `instructions` instructions. What follows its end is
/// never run: it makes DECODE as tall as asked, and its bytes make the code's page dense. With `sparse`,
/// pages of 4 to 7 nonzero bytes are loaded too: which of them are dense depends on how many pages a run
/// has.
fn guest_of(mut code: Vec<u32>, instructions: usize, sparse: bool) -> Vec<u8> {
    assert!(instructions >= code.len());
    code.resize(instructions, 0x1234_52b7); // lui x5, 0x12345
    let code: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
    // (address, bytes, flags) a segment: the code, readable and executable, then the sparse pages.
    let mut segments = vec![(0x10_0000u64, code, 5u32)];
    let bytes = if sparse { 4..8 } else { 0..0 };
    segments.extend(bytes.map(|n| {
        let mut word = vec![1u8; n];
        word.resize(8, 0);
        (0x4000_0000 + ((n as u64) << 18), word, 4)
    }));
    let mut elf = b"\x7fELF\x02\x01\x01".to_vec();
    elf.resize(16, 0);
    for half in [2u16, 243] {
        elf.extend(half.to_le_bytes());
    }
    elf.extend(1u32.to_le_bytes());
    for word in [segments[0].0, 64, 0] {
        elf.extend(word.to_le_bytes());
    }
    elf.extend(0u32.to_le_bytes());
    for half in [64u16, 56, segments.len() as u16, 64, 0, 0] {
        elf.extend(half.to_le_bytes());
    }
    // A PT_LOAD each.
    let mut at = 0x1000u64;
    for (base, bytes, flags) in &segments {
        for half in [1u32, *flags] {
            elf.extend(half.to_le_bytes());
        }
        let len = bytes.len() as u64;
        for word in [at, *base, *base, len, len, 0x1000] {
            elf.extend(word.to_le_bytes());
        }
        at += len;
    }
    elf.resize(0x1000, 0);
    elf.extend(segments.into_iter().flat_map(|s| s.1));
    elf
}

/// The input that makes [`page_guest`] write `n` pages.
fn pages(n: u32) -> Vec<u8> {
    n.to_le_bytes().to_vec()
}

/// What the strict derivation of level 1's plan, which looks up each prepared stack, says of the guest's
/// run that writes `n` pages.
fn derived(elf: &[u8], key: &VerifierKey, n: u32) -> Result<(), String> {
    let program = Elf::load(elf).map_err(|e| format!("ELF: {e}"))?;
    let statement = counted(&program, elf, pages(n))?;
    let runtime: u64 = statement.runtime_page_ranges.iter().map(|r| r.count).sum();
    assert_eq!(runtime, u64::from(n), "the pages the run touches");
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let opts = crate::lfm::proof::block_base_options_under(&format.zf);
    let from = PreparedRootsFrom::Verifier(KeyMode::Strict(key));
    super::super::levels::level_plan_with(
        elf.into(),
        &opts,
        &format,
        statement.view(),
        from,
        None,
        false,
    )
    .map(drop)
}

const CASE: &str = "PREPARED_STACK_CASE";

/// Runs `cases` (instructions, with sparse pages or not, runtime pages), each in a process of its own: what counting a run holds grows with
/// its pages, about 2 MB each, and is not handed back. In a child: its one case.
fn each_alone(name: &str, cases: impl IntoIterator<Item = (usize, bool, u32)>) {
    if let Ok(case) = std::env::var(CASE) {
        let mut words = case.split(' ');
        let mut word = || words.next().expect("a word");
        let (instructions, sparse) = (word().parse().unwrap(), word() == "true");
        let elf = page_guest(instructions, sparse);
        let key = VerifierKey::from_elf(&elf).expect("a key");
        // Sparse pages: more than one set of them is dense, by the count of pages. Each set has a stack
        // for two ranges beside the one for one when DECODE is taller than a page.
        let orders = 1 + usize::from(instructions > 32_767);
        let stacks = key.stack_count();
        assert!(
            stacks.is_multiple_of(orders) && (stacks > orders) == sparse,
            "{stacks}"
        );
        let derived = derived(&elf, &key, word().parse().unwrap());
        return derived.unwrap_or_else(|e| panic!("{case}: {e}"));
    }
    for (instructions, sparse, n) in cases {
        let case = format!("{instructions} {sparse} {n}");
        assert!(
            !bound_files::alone(name, &[(CASE, case.as_ref())]),
            "the parent"
        );
    }
}

/// Programs whose DECODE has 2^15 rows (its two ends), 2^14, 2^16 and 2^19; a page table has 2^15.
const PROGRAMS: [usize; 5] = [16_384, 32_767, 16_383, 32_768, 262_144];

/// ★ The run's prepared stack is in the key: for a DECODE table shorter than a page, as tall and taller,
/// and for the numbers of runtime pages where the stack or its group could change.
///
/// - 0, 1 and every 2^k and 2^k + 1, for a guest with sparse pages: which of them are dense follows from
///   the count's next power of two, and the key builder visits one count in each interval. The largest
///   counts are in [`the_largest_runs_prepared_stack_is_in_the_key`].
/// - The counts about 3,925, where the page group passes its budget. A cut by height alone parts DECODE
///   from the dense pages there, and at every greater count when DECODE is as tall as the runs of 16
///   pages (2^19 rows).
#[test]
fn every_runs_prepared_stack_is_in_the_key() {
    let name = "lfm::program_key::stack_tests::every_runs_prepared_stack_is_in_the_key";
    let powers = (1..11).flat_map(|k| [1u32 << k, (1 << k) + 1]);
    let powers = [0, 1].into_iter().chain(powers).map(|n| (16_384, true, n));
    let cut = PROGRAMS
        .iter()
        .flat_map(|&p| [0, 3_924, 3_926].map(|n| (p, false, n)));
    each_alone(name, powers.chain(cut).chain([(262_144, false, 4_096)]));
}

/// The same up to the most pages a statement lists, 2^14.
#[test]
#[ignore = "counts a run of 16,384 pages: about 32 GB of memory"]
fn the_largest_runs_prepared_stack_is_in_the_key() {
    let name = "lfm::program_key::stack_tests::the_largest_runs_prepared_stack_is_in_the_key";
    let counts = [2_048u32, 2_049, 4_096, 4_097, 8_192, 8_193, 16_384];
    each_alone(
        name,
        PROGRAMS.iter().flat_map(|&p| counts.map(|n| (p, true, n))),
    );
}

/// The run of `elf` cut in two ranges, as the ranges' prover packs it: what says level 1's plan of it,
/// with the prepared roots a source gives. The run is counted once: it holds memory by its pages
/// ([`each_alone`]).
fn two_ranges(elf: &[u8]) -> impl Fn(PreparedRootsFrom<'_>) -> Result<WhirBlockPlan, String> {
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let opts = crate::lfm::proof::block_base_options_under(&format.zf);
    let options = crate::block_whir::BlockOptions::production();
    let (statement, (map, _), _) =
        crate::block_whir::range_statement_program(elf.into(), &[], &opts, &format, &options, &[1])
            .expect("a run of two ranges");
    let map = map.expect("two ranges");
    move |from| {
        let view = statement.view();
        crate::lfm::cluster_levels::cluster_plan_from(
            elf.into(),
            &opts,
            &format,
            view,
            from,
            Some(&map),
        )
    }
}

/// ★ The prepared stack of a run cut in two ranges is in the key, with the roots a commitment of its
/// columns has: for a DECODE table as tall as a page, whose stack is the one of a run of one range, and for
/// taller ones, whose stack is not. A run of more than 4,096 pages has one stack too, of another set of
/// dense pages: the pages it writes are no part of it.
#[test]
fn a_two_range_runs_prepared_stack_is_in_the_key() {
    let cases = [
        (32_767, false, 0),
        (32_768, true, 0),
        (32_768, true, 4_097),
        (262_144, false, 0),
    ];
    let mut dense = Vec::new();
    for (instructions, sparse, n) in cases {
        let elf = long_guest(instructions, sparse, n);
        let key = VerifierKey::from_elf(&elf).expect("a key");
        let plan = two_ranges(&elf);
        let of_key = plan(PreparedRootsFrom::Verifier(KeyMode::Strict(&key)))
            .unwrap_or_else(|e| panic!("{instructions} {n}: {e}"));
        let committed = plan(None.into()).expect("the committed plan");
        let stacks = |plan: &WhirBlockPlan| -> Vec<_> {
            let stacks = plan.prepared().iter();
            stacks
                .map(|p| (p.group, p.tables.clone(), p.roots.clone()))
                .collect()
        };
        assert_eq!(stacks(&of_key), stacks(&committed), "{instructions} {n}");
        assert_eq!(of_key.prepared().len(), 1, "{instructions}");
        let tall_last = of_key.prepared()[0].vars.is_sorted_by(|a, b| a <= b);
        assert!(tall_last, "{instructions}: DECODE is the last of the stack");
        dense.push(of_key.prepared()[0].tables.len());
    }
    assert_ne!(dense[1], dense[2], "the count of pages moves the dense set");
}
