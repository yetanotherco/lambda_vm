use super::{
    CgroupValue, HostReading, MEMORY_RESERVE_PER_G, auto_wants, cgroup_memory, decision_bytes,
    drop_wanted, hand_off_need, memory_reserve_bytes, memory_short, memory_target_from,
    memory_target_knob, no_disk_room, parse_reserve_per_g, parse_target_gib, parse_tree_drop,
    pressure_line, real_decision_bytes, real_hand_off_need,
};
use crate::alloc_purge::{NoDisk, has_room};

const GIB: u64 = 1 << 30;

/// The memory target's knob is read under its name only (its old name
/// is unregistered and refuses the prove, [`crate::env_words`]); its
/// value is GiB above 0, else the machine's.
#[test]
fn the_memory_target_knob_reads_its_name_only() {
    let env = |pairs: &'static [(&'static str, &'static str)]| {
        move |name: &str| {
            pairs
                .iter()
                .find(|(n, _)| *n == name)
                .map(|(_, v)| v.to_string())
        }
    };
    assert_eq!(memory_target_knob(env(&[])), None);
    assert_eq!(
        memory_target_knob(env(&[("LAMBDA_VM_BLOCK_MEMORY_TARGET_GIB", "54")])),
        Some(54 * GIB)
    );
    assert_eq!(
        memory_target_knob(env(&[("LAMBDA_VM_BLOCK_SPILL_TARGET_GIB", "108.28")])),
        None,
        "the old name sets nothing"
    );
    assert_eq!(
        parse_target_gib(Some(" 2.5 ".to_string())),
        Some(5 * GIB / 2)
    );
    for none in [None, Some(""), Some("0")] {
        assert_eq!(parse_target_gib(none.map(str::to_string)), None, "{none:?}");
    }
    for bad in ["-1", "nan", "inf", "x"] {
        let refused = std::panic::catch_unwind(|| parse_target_gib(Some(bad.to_string())));
        assert!(refused.is_err(), "{bad:?} refuses the run");
    }
}

/// The cgroup memory files, v2 and v1, from fake `/proc/self/cgroup` texts
/// and cgroup trees: v2 at the process's path, v2's `max` falling through
/// to v1, v1 at its path or (a container without a cgroup namespace) at
/// the controller's root, a v1 controller sharing its hierarchy, and none
/// (#1013's test @ 035aef5d6, in a directory of its own).
#[test]
fn the_cgroup_memory_files_read_v2_then_v1() {
    let root = std::env::temp_dir().join(format!("im4b-whir-cgroup-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let put = |rel: &str, file: &str, value: &str| {
        let dir = root.join(rel);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(file), value).unwrap();
    };
    let read = |proc_cgroup: &str, v2, v1| cgroup_memory(proc_cgroup, &root, v2, v1);
    let limit = |proc_cgroup: &str| {
        read(
            proc_cgroup,
            CgroupValue::File("memory.max"),
            CgroupValue::File("memory.limit_in_bytes"),
        )
    };
    let charge = |proc_cgroup: &str| {
        read(
            proc_cgroup,
            CgroupValue::File("memory.current"),
            CgroupValue::File("memory.usage_in_bytes"),
        )
    };
    let inactive = |proc_cgroup: &str| {
        read(
            proc_cgroup,
            CgroupValue::Stat("inactive_file"),
            CgroupValue::Stat("total_inactive_file"),
        )
    };
    // v2 at the process's path, its charge and its inactive file pages,
    // read by their exact key (a decoy ending in the same name comes
    // first).
    put("a/b", "memory.max", "129584070656\n");
    put("a/b", "memory.current", "4096\n");
    put(
        "a/b",
        "memory.stat",
        "anon 100\nfile 9000\nx_inactive_file 1\nactive_file 10\ninactive_file 8192\n",
    );
    assert_eq!(limit("0::/a/b\n"), Some(129_584_070_656));
    assert_eq!(charge("0::/a/b\n"), Some(4096));
    assert_eq!(inactive("0::/a/b\n"), Some(8192));
    // v2 unlimited and no v1: no limit.
    put("c", "memory.max", "max\n");
    assert_eq!(limit("0::/c\n"), None);
    // A hybrid host, as FAST: the unified line names a path with no
    // memory files, and the memory controller's own cgroup is its root.
    // v1's inactive file pages are its hierarchical key, not the local
    // one that ends in the same name.
    put("memory", "memory.limit_in_bytes", "61774757888\n");
    put("memory", "memory.usage_in_bytes", "17855025152\n");
    put(
        "memory",
        "memory.stat",
        "cache 16000\ninactive_file 5\ntotal_cache 16000\ntotal_inactive_file 15180000000\n",
    );
    let fast = "12:memory:/docker/d005\n9:cpu,cpuacct:/docker/d005\n0::/docker/d005\n";
    assert_eq!(limit(fast), Some(61_774_757_888));
    assert_eq!(charge(fast), Some(17_855_025_152));
    assert_eq!(inactive(fast), Some(15_180_000_000));
    // v1 at the process's path wins over the controller's root, and a
    // controller sharing its hierarchy is found.
    put("memory/docker/d005", "memory.limit_in_bytes", "777\n");
    assert_eq!(limit(fast), Some(777));
    put("memory/p", "memory.limit_in_bytes", "888\n");
    assert_eq!(limit("4:cpu,memory:/p\n"), Some(888));
    // v2's `max` falls through to v1.
    assert_eq!(limit("4:memory:/p\n0::/c\n"), Some(888));
    // Nothing readable.
    assert_eq!(limit(""), None);
    assert_eq!(limit("5:pids:/x\n"), None);
    assert_eq!(inactive("0::/c\n"), None);
    let _ = std::fs::remove_dir_all(&root);
}

/// A reading the page-locked pool hid `hidden` bytes of: `hwm` and
/// `charged` netted, the raw figures with them.
fn pooled(hwm: u64, charged: u64, inactive_file: u64, hidden: u64) -> HostReading {
    HostReading {
        hwm,
        charged,
        inactive_file,
        raw_hwm: hwm + hidden,
        raw_charged: charged + hidden,
    }
}

/// ★ Without a pool the real-memory guard decides nothing: the rule reads
/// the same bytes and adds its reserve, so the guard never wants a table
/// out that the rule keeps, peak or partial reading, armed or not; the
/// walk's hand-off never asks more; and the real reading is the rule's.
#[test]
fn the_real_memory_guard_decides_nothing_without_a_pool() {
    let gib = |g: f64| (g * GIB as f64) as u64;
    let mut cases = 0;
    for hwm in [0, gib(20.0), gib(54.2), gib(92.0), gib(108.5), gib(140.0)] {
        for charged in [0, gib(30.0), gib(61.0), gib(109.0), gib(150.0)] {
            for inactive_file in [0, gib(2.0), gib(40.0)] {
                let reading = pooled(hwm, charged, inactive_file, 0);
                assert_eq!(reading.real_bytes(), reading.bytes());
                for target in [0, gib(54.0), gib(108.5), u64::MAX] {
                    for cycles in [0u64, 300_000_000, 600_000_000] {
                        assert!(
                            real_hand_off_need(reading.raw_hwm, target)
                                <= hand_off_need(reading.hwm, cycles, target)
                        );
                    }
                    for (now, allocator) in [
                        (false, None),
                        (true, None),
                        (true, Some(gib(70.0))),
                        (true, Some(0)),
                    ] {
                        let host = decision_bytes(&reading, allocator, now);
                        assert!(real_decision_bytes(&reading, now) <= host);
                        for extra in [0, gib(10.0)] {
                            for cells in [0, 10_000_000_000, 30_000_000_000] {
                                for bytes in [0, 64 << 20, gib(2.0)] {
                                    let (rule, guard) = auto_wants(
                                        &reading,
                                        host,
                                        now,
                                        extra,
                                        target,
                                        MEMORY_RESERVE_PER_G,
                                        cells,
                                        bytes,
                                    );
                                    assert!(
                                        rule || !guard,
                                        "hwm {hwm} charged {charged} inactive {inactive_file} \
                                         target {target} now {now} {allocator:?} extra {extra} \
                                         cells {cells} bytes {bytes}"
                                    );
                                    cases += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(cases > 10_000, "{cases}");
}

/// The target is the smaller of the cgroup limit and `MemTotal`, less
/// 10 GiB: v1's unlimited sentinel gives `MemTotal`'s, a limit above
/// `MemTotal` is capped, and with neither there is no target.
#[test]
fn the_memory_target_is_the_smaller_limit_less_ten_gib() {
    let total = 62_840_956u64 << 10;
    assert_eq!(
        memory_target_from(Some(61_774_757_888), Some(total)),
        61_774_757_888 - 10 * GIB
    );
    assert_eq!(
        memory_target_from(Some(9_223_372_036_854_771_712), Some(total)),
        total - 10 * GIB
    );
    assert_eq!(
        memory_target_from(Some(200 * GIB), Some(125 * GIB)),
        115 * GIB
    );
    assert_eq!(memory_target_from(None, Some(64 * GIB)), 54 * GIB);
    assert_eq!(
        memory_target_from(Some(129_584_070_656), None),
        129_584_070_656 - 10 * GIB
    );
    assert_eq!(memory_target_from(Some(8 * GIB), Some(16 * GIB)), 0);
    assert_eq!(memory_target_from(None, None), u64::MAX);
}

/// The `auto` rule wants a table out only once the host, its reserve and
/// the table would pass the target.
#[test]
fn the_auto_rule_wants_a_table_out_only_past_the_target() {
    let target = 110 * GIB;
    let cells = 10_000_000_000; // 10 G cells: a reserve of 6 + 16.5 GiB
    assert_eq!(
        memory_reserve_bytes(cells, MEMORY_RESERVE_PER_G),
        (22.5 * GIB as f64) as u64
    );
    // The knob's retune: 0.5 GiB per G cells is 6 + 5 GiB at 10 G cells;
    // unset is today's 1.65; a word that is not a number refuses.
    assert_eq!(memory_reserve_bytes(cells, 0.5), 11 * GIB);
    assert_eq!(parse_reserve_per_g(Some(" 0.5 ")), 0.5);
    assert_eq!(parse_reserve_per_g(Some("0")), 0.0);
    assert_eq!(parse_reserve_per_g(None), MEMORY_RESERVE_PER_G);
    for bad in ["-1", "nan", "inf", "x"] {
        let refused = std::panic::catch_unwind(|| parse_reserve_per_g(Some(bad)));
        assert!(refused.is_err(), "{bad:?} refuses the run");
    }
    let wanted =
        |target: u64, per_g: f64, host: u64| drop_wanted(target, per_g, cells, GIB, || host);
    assert!(!wanted(target, MEMORY_RESERVE_PER_G, 86 * GIB));
    assert!(wanted(target, MEMORY_RESERVE_PER_G, 87 * GIB));
    assert!(!wanted(u64::MAX, MEMORY_RESERVE_PER_G, u64::MAX));
    // At 0.5 GiB per G cells the same table waits until 98 GiB is passed.
    assert!(!wanted(target, 0.5, 98 * GIB));
    assert!(wanted(target, 0.5, 99 * GIB));
}

/// What a block with live regeneration gives the allocator's two boundary
/// purges to weigh:
/// the pressure line of its target, 85 % of it and not the target, and the
/// regeneration window's 16 GiB. On ZEN5 (target 108.28 GiB) the line is
/// 92.03 and the p90 block has room at both boundaries (VmRSS 66.75 and
/// 68.17 GiB, ZEN5 096); on a 64 GiB host (target 54) the line is 45.90 and
/// neither p90 (36.08, 45.60) nor the median (33.13, 33.16) has room: under
/// the target itself the median would have.
#[test]
fn a_no_disk_block_weighs_its_window_against_the_pressure_line() {
    let gib = |g: f64| (g * GIB as f64) as u64;
    let zen5 = 126_997_233_664 - 10 * GIB;
    let large = no_disk_room(true, zen5);
    assert_eq!(
        large,
        Some(NoDisk {
            line: pressure_line(zen5),
            headroom: 16 * GIB
        })
    );
    assert_eq!(pressure_line(zen5), zen5 / 20 * 17);
    assert!(memory_short(pressure_line(zen5) + 1, zen5));
    assert!(!memory_short(pressure_line(zen5), zen5));
    for resident in [66.75, 68.17] {
        assert!(has_room(large, Some(gib(resident))), "ZEN5 {resident}");
    }
    let small = no_disk_room(true, 54 * GIB);
    assert_eq!(small.map(|n| n.line), Some(54 * GIB / 20 * 17));
    assert!(pressure_line(54 * GIB).abs_diff(gib(45.9)) < 1 << 20);
    for resident in [36.08, 45.60, 33.13, 33.16] {
        assert!(!has_room(small, Some(gib(resident))), "64 GiB {resident}");
    }
}

/// The hand-off at the walk's end, against the rows its coefficient comes
/// from (I-WFULL §4.1; BIG, target 110.69 GiB, line 94.09): p90 (660 D,
/// VmHWM 85.19 at the walk's end, 584 windows of 2^20 cycles) hands back
/// ≈ 21.2 GiB, which its forecast puts at the line; full gas (86.81, 575)
/// ≈ 22.3; the median (653: 66.74, 285), p90 with nothing kept (660 S:
/// 48.57) and 1× hand back nothing; with no limit known, never. On a
/// 64 GiB host (target 54, line 45.9) a 40 GiB median walk does.
#[test]
fn the_hand_off_forecast_reads_660s_rows() {
    let big = 129_584_070_656 - 10 * GIB;
    let gib = |g: f64| (g * GIB as f64) as u64;
    let as_gib = |b: u64| b as f64 / GIB as f64;
    let windows = |n: u64| n << 20;
    let p90 = as_gib(hand_off_need(gib(85.19), windows(584), big));
    assert!((20.7..21.7).contains(&p90), "p90 hands back {p90:.2} GiB");
    let full = as_gib(hand_off_need(gib(86.81), windows(575), big));
    assert!(
        (21.8..22.8).contains(&full),
        "full gas hands back {full:.2} GiB"
    );
    assert_eq!(
        hand_off_need(gib(66.74), windows(285), big),
        0,
        "the median"
    );
    assert_eq!(
        hand_off_need(gib(48.57), windows(584), big),
        0,
        "p90, nothing kept"
    );
    assert_eq!(hand_off_need(gib(30.0), windows(30), big), 0, "1×");
    assert_eq!(hand_off_need(gib(85.19), windows(584), u64::MAX), 0);
    let small = memory_target_from(None, Some(64 * GIB));
    assert!(hand_off_need(gib(40.0), windows(285), small) > 0);
}

/// `LAMBDA_VM_BLOCK_TREE_DROP_LEVELS`: unset or empty is 8 on the card and
/// 4 on the host; `<card>` or `<card>,<host>` sets them; anything else is
/// refused.
#[test]
fn the_tree_drop_knob_reads_card_then_host_and_refuses_the_rest() {
    use multilinear::whir_commit::TreeDrop;
    let default = TreeDrop { device: 8, host: 4 };
    assert_eq!(parse_tree_drop(None), Ok(default));
    assert_eq!(parse_tree_drop(Some("")), Ok(default));
    assert_eq!(
        parse_tree_drop(Some("6")),
        Ok(TreeDrop { device: 6, host: 4 })
    );
    assert_eq!(
        parse_tree_drop(Some(" 6 , 5 ")),
        Ok(TreeDrop { device: 6, host: 5 })
    );
    assert_eq!(parse_tree_drop(Some("4,4")), Ok(TreeDrop::uniform(4)));
    for bad in ["x", "6,5,1", "6,", ",4", "-1", "6;5"] {
        assert!(parse_tree_drop(Some(bad)).is_err(), "{bad} must be refused");
    }
}

/// What the process holds: its resident set less the allocator's dirty pages
/// (resident past active), the resident set whole without the allocator's
/// statistics, and nothing where the resident set is not read.
#[test]
fn the_held_bytes_are_the_resident_set_less_the_allocators_dirty_pages() {
    use super::held_from;
    use crate::alloc_purge::AllocStats;
    const GIB: usize = 1 << 30;
    let stats = |active: usize, resident: usize| {
        Some(AllocStats {
            allocated: active,
            active,
            resident,
            mapped: resident,
            retained: 0,
        })
    };
    assert_eq!(held_from(None, stats(GIB, 2 * GIB)), 0);
    assert_eq!(held_from(Some(40 * GIB), None), 40 * GIB as u64);
    // 60 GiB resident after a large block, 21 of them freed and reusable.
    assert_eq!(
        held_from(Some(60 * GIB), stats(9 * GIB, 30 * GIB)),
        39 * GIB as u64
    );
    // The allocator counts a fresh extent before it is touched: never below 0.
    assert_eq!(held_from(Some(GIB), stats(0, 5 * GIB)), 0);
    assert_eq!(
        held_from(Some(7 * GIB), stats(3 * GIB, 2 * GIB)),
        7 * GIB as u64
    );
}

/// A resident prover keeps its freed pages between jobs only while its resident
/// set is under half the host's target and the host's working set under three
/// quarters: a one-host pair's two processes leave the next job room, and a
/// giant block's high-water is purged.
#[test]
fn retention_keeps_pages_under_half_the_target_only() {
    use super::retain_under;
    const G: usize = 1 << 30;
    // A 125 GB host: a 116 GiB target less the 10 GiB margin.
    let target = 106 * GIB;
    // Today's pair between jobs: ~45 GiB coordinator, ~73 GiB both, kept.
    assert!(retain_under(Some(46 * G), Some(73 * GIB), target));
    // Just under and at half the target.
    assert!(retain_under(Some(53 * G - 1), Some(60 * GIB), target));
    assert!(!retain_under(Some(53 * G), Some(60 * GIB), target));
    // Each process under half; the host's working set under three quarters
    // (79.5 GiB) kept, at or over it purged.
    assert!(retain_under(Some(46 * G), Some(79 * GIB), target));
    assert!(!retain_under(Some(46 * G), Some(80 * GIB), target));
    assert!(!retain_under(Some(46 * G), Some(100 * GIB), target));
    // A giant block's high-water (110-170 GiB) on the largest host (188 GiB).
    assert!(!retain_under(Some(110 * G), Some(120 * GIB), 178 * GIB));
    // No reading, no target: purge, today's behaviour.
    assert!(!retain_under(None, Some(GIB), target));
    assert!(!retain_under(Some(G), None, target));
    assert!(!retain_under(Some(G), Some(GIB), u64::MAX));
}

/// A memory decision taken on pages a boundary kept is taken again after the
/// release: a reading past both the pressure line and the drop line, then one
/// under both once the kept pages are gone, decides on the second. Without a
/// release, or with an unconstrained first verdict, the first reading stands
/// and nothing is released.
#[test]
fn a_decision_on_kept_pages_is_taken_again_after_the_release() {
    use super::decide_without_kept;
    use std::cell::Cell;
    let target = 106 * GIB;
    let drop_line = 100 * GIB;
    let reading = |bytes: u64| HostReading {
        hwm: bytes,
        raw_hwm: bytes,
        ..HostReading::default()
    };
    let wants = |r: &HostReading| (memory_short(r.bytes(), target), r.bytes() > drop_line);
    let constrained = |&(short, drop): &(bool, bool)| short || drop;
    // First reading with 20 GiB kept: past both lines (pressure 90.1 GiB, drop 100).
    let reads = [reading(102 * GIB), reading(82 * GIB)];
    let at = Cell::new(0);
    let read = || {
        let r = reads[at.get()];
        at.set(at.get() + 1);
        r
    };
    let (r, verdict) = decide_without_kept(read, wants, constrained, || true);
    assert_eq!(
        verdict,
        (false, false),
        "decided again without the kept pages"
    );
    assert_eq!(r.bytes(), 82 * GIB);
    assert_eq!(at.get(), 2);
    // Nothing kept: the first verdict stands.
    at.set(0);
    let (_, verdict) = decide_without_kept(read, wants, constrained, || false);
    assert_eq!(verdict, (true, true));
    assert_eq!(at.get(), 1);
    // An unconstrained verdict never releases.
    at.set(1);
    let released = Cell::new(false);
    let (_, verdict) = decide_without_kept(read, wants, constrained, || {
        released.set(true);
        true
    });
    assert_eq!(verdict, (false, false));
    assert!(!released.get());
}
