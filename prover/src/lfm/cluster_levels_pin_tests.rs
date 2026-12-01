//! The two-leaf programs and shipped files at the production posture.

use super::*;
use crate::lfm::wire::WireFormat;

/// The two leaves' and the join's program ids for the test fixture's block
/// and map, under the production parameters every level proves at.
#[test]
#[ignore = "GPU tier: proves a small range block at the production posture"]
fn two_leaf_program_ids_are_pinned_at_the_production_posture() {
    assert!(!std::hint::black_box(crate::security_posture::TEST_POSTURE));
    if !pin_process::deterministic() || last_wire() != Ok(WireFormat::Dedup) {
        pin_process::run_alone(
            "lfm::cluster_levels::production_pin::\
             two_leaf_program_ids_are_pinned_at_the_production_posture",
        );
        return;
    }
    let family = WlfmFamily::B3;
    let elf = crate::test_utils::asm_elf_bytes("test_commit_split");
    pin_process::check_pinned_elf(&elf);
    let format = range_block_format(family).unwrap();
    let opts = super::super::proof::block_base_options_under(&format.zf);
    let mut options = super::super::whir_block_tests::small_block_options();
    options.window_log2 = Some(2);
    options.max_rows.cpu = 8;
    options.drop_streamed_ops = true;
    // The fixture's cut: two ranges, each group labelled by its owner.
    let (base, _, (map, _)) = crate::block_whir::prove_range_reference(
        &elf,
        &[0x11],
        &opts,
        &format,
        &options,
        &[2],
        Clock::default(),
    )
    .unwrap();
    let map = map.expect("two ranges with groups");
    let plan = cluster_plan(&elf, &opts, &format, base.statement(), None, Some(&map)).unwrap();
    let builds: Vec<_> = (0..2)
        .map(|leaf| build_leaf(&plan, leaf, true).unwrap().build)
        .collect();
    let children = builds
        .iter()
        .map(|build| leaf_child(&plan, build))
        .collect::<Vec<_>>();
    // Each leaf's instruction columns, where its groups' labels are: the ids
    // hold no column, so a label change moves these pins alone.
    let columns: Vec<String> = builds
        .iter()
        .map(|build| {
            use sha2::Digest;
            let mut hash = sha2::Sha256::new();
            for table in &build.artifacts.evaluated {
                hash.update((table.len() as u64).to_le_bytes());
                for column in table {
                    hash.update((column.evals().len() as u64).to_le_bytes());
                    for value in column.evals() {
                        hash.update(value.canonical().to_le_bytes());
                    }
                }
            }
            format!("{:x}", hash.finalize())
        })
        .collect();
    assert_eq!(
        columns,
        [
            "70eeda701608f5a31c6efde2527aec7032e271fb6fc5c98d55b027fcf255acb5",
            "a32fc0dd03517877a47b84a542741b57d2e94529026e28f9274f768d4d11fd70",
        ]
    );
    let join = join_level(
        &children,
        &plan.child_layout(),
        LevelStop::DEFAULT,
        LastLevel::pinned(family),
        level_rounds(&plan),
        true,
        Some(cluster_bounds(&plan).unwrap().join),
    )
    .unwrap();
    let ids = children
        .iter()
        .map(|c| c.artifacts.program_id)
        .chain([join.build.artifacts.program_id])
        .map(|id| {
            id.iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>()
        })
        .collect::<Vec<_>>();
    assert_eq!(
        ids,
        [
            "ccbeceecba5cc164e7a7997083f4e1c2660125e30b2fdfda3a95f862d5357327",
            "a3c663b09cd1986fb52c19d552af72891672bfe4556d0da204c3e7e187d339bc",
            "d6fb529efb29bccb80bcfdf5ed06bf4d6885e1745c6ba5e9920d1eca60a7abf6",
        ]
    );
}

/// The ELF and the runner's published (statement, file) archive.
fn read_shipped_cluster_file() -> (Vec<u8>, OwnedBlockStatement, Vec<u8>) {
    let var = |name| std::env::var_os(name).unwrap_or_else(|| panic!("{name} is unset"));
    let elf = std::fs::read(var("LAMBDA_VM_CLUSTER_CHECK_ELF")).unwrap();
    let output = std::fs::read(var("LAMBDA_VM_CLUSTER_CHECK_OUTPUT")).unwrap();
    let mut aligned = rkyv::util::AlignedVec::<16>::with_capacity(output.len());
    aligned.extend_from_slice(&output);
    let (statement, file) =
        rkyv::from_bytes::<(OwnedBlockStatement, Vec<u8>), rkyv::rancor::Error>(&aligned).unwrap();
    (elf, statement, file)
}

/// The file verifies, and the same proof under a map with one group moved
/// to another leaf is refused. Prints each verification's seconds.
#[test]
#[ignore = "GPU tier: reads a cluster runner's output named in the environment"]
fn a_shipped_cluster_file_verifies_and_refuses_a_moved_map() {
    let (elf, statement, file) = read_shipped_cluster_file();
    let family = WlfmFamily::B3;
    let last = LastLevel::pinned(family);
    let start = std::time::Instant::now();
    verify_cluster_block_levels_file(&elf, statement.view(), family, &file).unwrap();
    eprintln!(
        "CLUSTER SHIPPED FILE VERIFY {:.3}s ({} bytes)",
        start.elapsed().as_secs_f64(),
        file.len()
    );
    let (map, points, wire, body) =
        cluster_file_parts(&file, last, statement.groups.len()).unwrap();
    let map = map.expect("a file with several leaves");
    let leaves = map.partition(statement.groups.len()).unwrap().num_leaves();
    // One group moved to the next leaf over, each leaf's groups still one
    // run: the last leaf's first group to the leaf before it, or that leaf's
    // last group into the last leaf.
    let mut moved = map.as_bytes().to_vec();
    let last_leaf = *moved.last().unwrap();
    let first_of_last = moved.iter().position(|&leaf| leaf == last_leaf).unwrap();
    let group = if moved.len() - first_of_last >= 2 {
        moved[first_of_last] = last_leaf - 1;
        first_of_last
    } else {
        moved[first_of_last - 1] = last_leaf;
        first_of_last - 1
    };
    let moved = LeafMap::decode(&moved, moved.len()).unwrap();
    let wire = match wire {
        0 => WireFormat::Rkyv,
        1 => WireFormat::Compact,
        _ => WireFormat::Dedup,
    };
    let altered = encode_file(
        &decode_body(file[6], body).unwrap(),
        last,
        wire,
        Some(&moved),
        &points,
    )
    .unwrap();
    let start = std::time::Instant::now();
    let error =
        verify_cluster_block_levels_file(&elf, statement.view(), family, &altered).unwrap_err();
    eprintln!(
        "CLUSTER MOVED MAP REFUSED {:.3}s: {leaves} leaves, group {group} moved: {error}",
        start.elapsed().as_secs_f64()
    );
    // Under the moved map each leaf is another program bound to another
    // statement: refused at a leaf's check, before the join's proof.
    assert!(error.starts_with("leaf "), "{error}");
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU tier: requires a production cluster reference 58 archive and its ELF"]
fn median_reference_card_artifacts_match_host() {
    let (elf, statement, file) = read_shipped_cluster_file();
    let last = LastLevel::pinned(WlfmFamily::B3);
    let (map, _, _, _) = cluster_file_parts(&file, last, statement.groups.len()).unwrap();
    let map = map.expect("two-leaf range reference");
    assert_eq!(map.partition.num_leaves(), 2);
    assert_card_artifacts_match_host(&elf, statement.view(), &map);
}

/// Capability instrument, not a gate: one block cut in ranges, proved through
/// the range reference's steps in this process under the port's range format
/// (split memory, FRI rounds, greedy lean tails) and under the range format
/// (`range_block_format`), with each leaf's and the join's committed cells
/// (main width × rows over every table), table count and proof bytes, and,
/// under the range format, the file check's verdict. The block is
/// `LV_CLFMT_ELF`, `LV_CLFMT_INPUT` and `LV_CLFMT_CUTS` (comma-separated
/// windows) under the production block options, or the pin test's fixture.
#[test]
#[ignore = "capability: the range format's leaf and join cells and proof sizes"]
fn capability_range_format_cells_and_sizes() {
    let family = WlfmFamily::B3;
    let last = LastLevel::pinned(family);
    let (elf, input, cuts, options) = match std::env::var_os("LV_CLFMT_ELF") {
        Some(path) => {
            let var = |name| std::env::var_os(name).unwrap_or_else(|| panic!("{name} is unset"));
            let cuts = var("LV_CLFMT_CUTS")
                .to_str()
                .unwrap()
                .split(',')
                .map(|cut| cut.parse().unwrap())
                .collect::<Vec<usize>>();
            (
                std::fs::read(path).unwrap(),
                std::fs::read(var("LV_CLFMT_INPUT")).unwrap(),
                cuts,
                crate::block_whir::BlockOptions::production(),
            )
        }
        None => {
            let mut options = super::super::whir_block_tests::small_block_options();
            options.window_log2 = Some(2);
            options.max_rows.cpu = 8;
            options.drop_streamed_ops = true;
            (
                crate::test_utils::asm_elf_bytes("test_commit_split"),
                vec![0x11],
                vec![2, 4],
                options,
            )
        }
    };
    let cost = |artifacts: &super::super::wlfm::WlfmArtifacts| {
        let shapes = artifacts.shapes(&artifacts.airs());
        let cells: u64 = shapes.iter().map(|&(w, h)| (w * h) as u64).sum();
        (cells, shapes.len())
    };
    for (arm, format, greedy) in [
        // Leaves bound as this tree binds them under both formats.
        ("old-format", replica_block_format(family).unwrap(), true),
        ("range", range_block_format(family).unwrap(), false),
    ] {
        let opts = super::super::proof::block_base_options_under(&format.zf);
        let start = Instant::now();
        let (base, prepared, (map, _)) = crate::block_whir::prove_range_reference(
            &elf,
            &input,
            &opts,
            &format,
            &options,
            &cuts,
            Clock::default(),
        )
        .unwrap();
        let map = map.expect("a range block with several leaves");
        eprintln!(
            "CLFMT {arm} base {:.3}s groups={} memory={:?} rounds={:?}",
            start.elapsed().as_secs_f64(),
            base.groups.len(),
            format.memory,
            format.b3_rounds
        );
        let mut plan = cluster_plan(
            &elf,
            &opts,
            &format,
            base.statement(),
            Some(&prepared),
            Some(&map),
        )
        .unwrap();
        plan.greedy_lean_tail = greedy;
        let mut leaves = Vec::new();
        for leaf in 0..plan.partition().num_leaves() {
            let start = Instant::now();
            let arena = block_leaf_arena(&plan, &base, leaf).unwrap();
            let (child, proof) = prove_leaf_staged(&plan, leaf, &arena, Clock::default()).unwrap();
            let (cells, tables) = cost(&child.artifacts);
            eprintln!(
                "CLFMT {arm} leaf {leaf} groups={} cells={cells} tables={tables} bytes={} {:.3}s",
                plan.partition().leaf(leaf).len(),
                super::super::wire::encode(&proof).len(),
                start.elapsed().as_secs_f64()
            );
            leaves.push((child, proof));
        }
        let start = Instant::now();
        let (children, proofs): (Vec<_>, Vec<_>) = leaves.into_iter().unzip();
        let program = join_program(&children, &plan.child_layout())
            .unwrap()
            .with_greedy_lean_tail(greedy);
        let level = levels::build_level_bound(
            program,
            family,
            level_rounds(&plan),
            false,
            (LevelStop::DEFAULT, 2),
            last,
            Some(cluster_bounds(&plan).unwrap().join),
        )
        .unwrap();
        let (cells, tables) = cost(&level.build.artifacts);
        let (join, points) = prove_built_join(&level, &children, proofs, Clock::default()).unwrap();
        drop(level);
        eprintln!(
            "CLFMT {arm} join cells={cells} tables={tables} bytes={} {:.3}s",
            super::super::wire::encode(&join).len(),
            start.elapsed().as_secs_f64()
        );
        if arm == "range" {
            let file = encode_file(&join, last, last_wire().unwrap(), Some(&map), &points).unwrap();
            let start = Instant::now();
            let verdict = verify_cluster_block_levels_file(&elf, base.statement(), family, &file);
            eprintln!(
                "CLFMT {arm} file bytes={} check {:.3}s: {}",
                file.len(),
                start.elapsed().as_secs_f64(),
                match &verdict {
                    Ok(()) => "ACCEPTED".to_string(),
                    Err(e) => format!("REFUSED {e}"),
                }
            );
            verdict.unwrap();
        }
    }
}
