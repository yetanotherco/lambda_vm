//! The lean walk's parts against the walk they replace (D-EXEC E1). The whole
//! builds are compared in `tests::windowed_builder_tests`; these pin each part.

use std::collections::HashMap;

use executor::vm::execution::Executor;

use super::*;
use crate::test_utils::asm_elf_bytes;

const PAGE: u64 = page::DEFAULT_PAGE_SIZE as u64;

/// A fixed xorshift stream.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

/// A plain and a lean memory state fed the same accesses.
struct Twin {
    plain: MemoryState,
    lean: MemoryState,
}

impl Twin {
    fn new() -> Self {
        let mut image: HashMap<u64, u8> = HashMap::new();
        for (k, addr) in [0, 7, PAGE - 1, PAGE, 3 * PAGE - 2, 12 * PAGE + 5, u64::MAX]
            .into_iter()
            .enumerate()
        {
            image.insert(addr, 0x10 + k as u8);
        }
        let plain = MemoryState::from_image(&image);
        let mut lean = MemoryState::from_image(&image);
        lean.lean = true;
        Self { plain, lean }
    }

    fn read(&mut self, addr: u64, count: usize) {
        assert_eq!(
            self.plain.read_bytes(addr, count),
            self.lean.read_bytes(addr, count),
            "read of {count} at {addr:#x}"
        );
    }

    fn write(&mut self, addr: u64, value: u64, count: usize, ts: u64) {
        self.plain.write_bytes(addr, value, count, ts);
        self.lean.write_bytes(addr, value, count, ts);
    }

    fn write_byte(&mut self, addr: u64, value: u8, ts: u64) {
        self.plain.write_byte(addr, value, ts);
        self.lean.write_byte(addr, value, ts);
    }

    /// The same cells set, the same pages allocated.
    fn same_cells(&self) {
        let cells = |m: &MemoryState| m.cells.iter().collect::<Vec<_>>();
        assert!(cells(&self.plain) == cells(&self.lean), "cells differ");
        assert_eq!(
            self.plain.cells.page_bases().collect::<Vec<_>>(),
            self.lean.cells.page_bases().collect::<Vec<_>>()
        );
    }
}

/// Lean memory accesses read and write what the plain ones do: an access
/// straddling a page, a first touch between two allocated pages (which moves
/// the upper page's index), accesses at the top of the address space and
/// wrapping past it, a store and a load of one byte with another page found in
/// between, single-byte writes among them, and a long random mix.
#[test]
fn lean_memory_accesses_are_the_plain_ones() {
    let mut t = Twin::new();
    t.read(3 * PAGE - 3, 8);
    t.write(3 * PAGE - 3, 0x0102_0304_0506_0708, 8, 10);
    t.read(3 * PAGE - 3, 8);
    t.read(3 * PAGE - 8, 8);

    t.write(10 * PAGE + 8, 0xaa, 1, 11);
    t.write(12 * PAGE, 0xbb, 2, 12);
    t.read(12 * PAGE, 8);
    t.write(11 * PAGE + 100, 0xcc, 4, 13);
    t.read(12 * PAGE, 8);
    t.read(10 * PAGE + 8, 8);
    t.read(11 * PAGE + 96, 8);

    t.write(u64::MAX - 7, u64::MAX, 8, 14);
    t.read(u64::MAX - 7, 8);
    t.write(u64::MAX - 3, 0x1122_3344_5566_7788, 8, 15);
    t.read(u64::MAX - 3, 8);
    t.read(0, 8);

    t.write(5 * PAGE + 1, 0x77, 1, 16);
    t.read(9 * PAGE, 4);
    t.read(5 * PAGE + 1, 1);
    t.read(5 * PAGE, 8);

    t.write_byte(20 * PAGE - 1, 0x55, 17);
    t.read(20 * PAGE - 4, 8);
    t.write_byte(4 * PAGE + 3, 0x66, 18);
    t.read(4 * PAGE, 8);
    t.write(4 * PAGE, 0, 0, 19);
    t.read(4 * PAGE, 8);
    t.same_cells();

    let spots = [
        0,
        PAGE - 4,
        PAGE,
        2 * PAGE - 1,
        7 * PAGE + 12,
        30 * PAGE,
        31 * PAGE - 6,
        0x8000_0000,
        u64::MAX - 5,
    ];
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    for ts in 100..40_000u64 {
        let r = rng.next();
        let addr = spots[(r % spots.len() as u64) as usize]
            .wrapping_add((r >> 8) % 16)
            .wrapping_sub(8);
        let count = [0, 1, 2, 4, 8][((r >> 16) % 5) as usize];
        match (r >> 20) % 3 {
            0 => t.read(addr, count),
            1 => t.write(addr, r >> 24, count, ts),
            _ => t.write_byte(addr, (r >> 24) as u8, ts),
        }
    }
    t.same_cells();
}

/// The one-pass routing builds every segment the per-segment filters build.
#[test]
fn the_one_pass_routing_is_the_routing() {
    for name in [
        "all_instructions_64",
        "lw_sw_offset_odd",
        "test_keccak_multi",
        "mulh_max",
    ] {
        let program = Elf::load(&asm_elf_bytes(name)).expect("the ELF loads");
        let logs = Executor::new(&program, Vec::new())
            .expect("the executor starts")
            .run()
            .expect("the program runs")
            .logs;
        let artifacts = DecodeArtifacts::from_elf(&program).expect("the decode artifacts");
        let cpu_ops = collect_cpu_ops(&logs, &artifacts.decode).expect("the CPU ops");
        let image = build_initial_image(&program, &[]);
        let register_init = register::register_init_from_entry_point(program.entry_point);
        let mut memory_state = MemoryState::from_image(&image);
        let mut register_state = RegisterState::from_init(&register_init);
        let mut walk = WalkOutputs::with_capacity(
            cpu_ops.len(),
            crate::tables::memw_aligned::MemwAlignedOrder::Lt,
        );
        collect_ops_from_cpu_into(
            &cpu_ops,
            &artifacts.decode,
            &mut memory_state,
            &mut register_state,
            &mut walk,
            true,
        )
        .expect("the walk");
        let show = |s: RoutedSegments| {
            let RoutedSegments {
                branch_ops,
                mul_filter,
                dvrm_filter,
                eq_ops,
                bytewise_ops,
                store_ops,
                shift_cpu32,
                mul_cpu32,
                dvrm_cpu32,
                bitwise_cpu32,
                lt_dvrm_filter,
                lt_dvrm_cpu32,
                mul_dvrm_filter,
                mul_dvrm_cpu32,
            } = s;
            format!(
                "{branch_ops:?}{mul_filter:?}{dvrm_filter:?}{eq_ops:?}{bytewise_ops:?}{store_ops:?}\
                 {shift_cpu32:?}{mul_cpu32:?}{dvrm_cpu32:?}{bitwise_cpu32:?}{lt_dvrm_filter:?}\
                 {lt_dvrm_cpu32:?}{mul_dvrm_filter:?}{mul_dvrm_cpu32:?}"
            )
        };
        assert_eq!(
            show(route_ops(
                &cpu_ops,
                &artifacts.decode,
                &walk.cpu32_ops,
                true
            )),
            show(route_ops_one_pass(
                &cpu_ops,
                &artifacts.decode,
                &walk.cpu32_ops,
                true
            )),
            "{name}"
        );
    }
}
