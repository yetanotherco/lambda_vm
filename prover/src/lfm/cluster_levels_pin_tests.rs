//! The two-leaf programs and shipped files at the production posture.

use super::*;

/// The two leaves' and the shipped join's program ids for the test fixture's
/// block and map, under the production parameters every level proves at: the
/// join at the default profile's stop and last level, as `cli verify` derives
/// a 0x85 file's.
#[test]
#[ignore = "GPU tier: proves a small range block at the production posture"]
fn two_leaf_program_ids_are_pinned_at_the_production_posture() {
    assert!(!std::hint::black_box(crate::security_posture::TEST_POSTURE));
    if !pin_process::deterministic() {
        pin_process::run_alone(
            "lfm::cluster_levels::production_pin::\
             two_leaf_program_ids_are_pinned_at_the_production_posture",
        );
        return;
    }
    let elf = crate::test_utils::asm_elf_bytes("test_commit_split");
    pin_process::check_pinned_elf(&elf);
    let format = crate::block_whir::BlockFormat::DEFAULT;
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
            "bf3bc8a336bb2ef62cab5b9acdb3b66ad492fda0f22276bee0d8d72298f7243a",
            "b14e0f79f11d5d5f7afe6ffec36b954314f50607fe28daccdf8693673c8acab3",
        ]
    );
    // The shipped join: the default profile's stop and last level, as the
    // 0x85 file's verifier derives it.
    let join = join_level(
        &children,
        &plan.child_layout(),
        ProofCompression::DEFAULT.stop(),
        ProofCompression::DEFAULT.last(),
        level_rounds(&plan),
        true,
        Some(cluster_bounds(&plan).unwrap().join),
        false,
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
            "c0c4181cd42c95d5a0cf5c2cf5d0540f2965cc0e4542992a69918399d73d39df",
            "11ee1b45e01d54cb556b0a69f85e42eeae77fcccbc29dcee78b4eb53ab9d5b90",
            "fa1441d44b52943222ce8aaa56ec09296c3a0a2b1a2c0d9d2157878e5a7a9624",
        ]
    );
}

/// The ELF, and the runner's published 0x85 range file: its statement, its
/// last-level bytes and its profile.
fn read_shipped_cluster_file() -> (Vec<u8>, OwnedBlockStatement, Vec<u8>, ProofCompression) {
    let var = |name| std::env::var_os(name).unwrap_or_else(|| panic!("{name} is unset"));
    let elf = std::fs::read(var("LAMBDA_VM_CLUSTER_CHECK_ELF")).unwrap();
    let output = std::fs::read(var("LAMBDA_VM_CLUSTER_CHECK_OUTPUT")).unwrap();
    let (compression, file) =
        crate::lfm::levels_file::BlockLevelsFile::from_range_published(&output, None).unwrap();
    (elf, file.statement, file.last_level, compression)
}

/// A 0x85 file's leaf map and the bytes after it (its point sets and body).
fn range_map_and_rest(
    file: &[u8],
    compression: ProofCompression,
    groups: usize,
) -> (LeafMap, &[u8]) {
    let body = compression_file_parts(file, compression, CLUSTER_COMPRESSION_FILE_VERSION).unwrap();
    let mut reader = Reader::new(body);
    let size = reader.length(groups).unwrap();
    let map = LeafMap::decode(reader.take(size).unwrap(), groups).unwrap();
    (map, reader.rest())
}

/// The file verifies, and the same proof under a map with one group moved
/// to another leaf is refused. Prints each verification's seconds.
#[test]
#[ignore = "GPU tier: reads a cluster runner's output named in the environment"]
fn a_shipped_cluster_file_verifies_and_refuses_a_moved_map() {
    let (elf, statement, file, compression) = read_shipped_cluster_file();
    let start = std::time::Instant::now();
    verify_range_compression(&elf, statement.view(), &file, compression).unwrap();
    eprintln!(
        "CLUSTER SHIPPED FILE VERIFY {:.3}s ({} bytes)",
        start.elapsed().as_secs_f64(),
        file.len()
    );
    let (map, rest) = range_map_and_rest(&file, compression, statement.groups.len());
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
    let mut altered = range_compression_header(compression, &moved);
    altered.extend_from_slice(rest);
    let start = std::time::Instant::now();
    let error =
        verify_range_compression(&elf, statement.view(), &altered, compression).unwrap_err();
    eprintln!(
        "CLUSTER MOVED MAP REFUSED {:.3}s: {leaves} leaves, group {group} moved: {error}",
        start.elapsed().as_secs_f64()
    );
    // Under the moved map each leaf is another program bound to another
    // statement: refused at a leaf's points or by the final proof.
    assert!(
        error.starts_with("range leaf ") || error.contains("the range wrap does not verify"),
        "{error}"
    );
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU tier: requires a production cluster reference 58 archive and its ELF"]
fn median_reference_card_artifacts_match_host() {
    let (elf, statement, file, compression) = read_shipped_cluster_file();
    let (map, _) = range_map_and_rest(&file, compression, statement.groups.len());
    assert_eq!(map.partition.num_leaves(), 2);
    assert_card_artifacts_match_host(&elf, statement.view(), &map);
}

/// ★ A real block's 0x85 file whose join is digested (a further level
/// follows it; `LAMBDA_VM_TEST_RANGE_FILE`, `LAMBDA_VM_TEST_RANGE_ELF` and
/// `LAMBDA_VM_TEST_RANGE_PROFILE`, proved at the production posture) verifies,
/// and one coordinate changed in the join's point set, or in leaf 0's, is
/// refused by the final proof.
#[test]
#[ignore = "a real block's range file, named by the environment"]
fn a_range_file_refuses_a_changed_join_point() {
    let var = |name: &str| std::env::var(name).unwrap_or_else(|_| panic!("{name}"));
    let elf = std::fs::read(var("LAMBDA_VM_TEST_RANGE_ELF")).unwrap();
    let bytes = std::fs::read(var("LAMBDA_VM_TEST_RANGE_FILE")).unwrap();
    let level: ProofCompression = var("LAMBDA_VM_TEST_RANGE_PROFILE").parse().unwrap();
    let (leaves, sets, _) = range_file_with_a_changed_point(&elf, &bytes, level, &[]);
    assert!(
        sets > leaves,
        "the join is digested: {sets} point sets, {leaves} leaves"
    );
    let (_, _, refusals) = range_file_with_a_changed_point(&elf, &bytes, level, &[leaves, 0]);
    for (what, error) in ["the join", "leaf 0"].iter().zip(&refusals) {
        assert!(
            error.contains("the range wrap does not verify"),
            "{what}: {error}"
        );
        println!("RANGE CHANGED POINT {what}: refused: {error}");
    }
}
