//! PoC (zf/ext4): the basic program's base proof and its default level chain
//! (level 1 over the base, level 2 over level 1, compression 1) proved and
//! verified on the host, in whichever extension the build selects. Prints the
//! base and per-level seconds, each level program's fixed-chip cells and
//! `LFM_XALU` rows, the published file's bytes and the verify time. Run once
//! per field:
//!
//! ```text
//! cargo test -p lambda-vm-prover --test ext4_recursion -- --ignored --nocapture
//! cargo test -p lambda-vm-prover --features ext4 --test ext4_recursion -- --ignored --nocapture
//! ```
//!
//! The verifier derives every level program on the host (no key file, no
//! pinned program ID), so it runs under `ext4` before the pins are redone. It
//! needs `executor/program_artifacts/asm/basic_program.elf`
//! (`make compile-programs-asm`).

use lambda_vm_prover::lfm::airs::lfm_cell_counts;
use lambda_vm_prover::lfm::last_level::ProofCompression;
use lambda_vm_prover::lfm::levels::prove_blake3_block_compression;
use lambda_vm_prover::lfm::levels_file::BlockLevelsFile;
use lambda_vm_prover::tables::types::EXT_DEGREE;
use lambda_vm_prover::test_utils::asm_elf_bytes;

#[test]
#[ignore = "PoC measurement; proves a block and its levels"]
fn ext4_poc_basic_program_levels() {
    let elf = asm_elf_bytes("basic_program");
    let compression = ProofCompression::One;
    let t = std::time::Instant::now();
    let run = prove_blake3_block_compression(&elf, &[], compression, false).expect("prove");
    let wall = t.elapsed().as_secs_f64();
    println!(
        "EXT4-REC ext_degree={EXT_DEGREE} wall_s={wall:.3} base_s={:.3} proving_s={:.3}",
        run.times.base,
        run.proving_seconds()
    );
    for (k, level) in run.levels.iter().enumerate() {
        let (main, aux) = lfm_cell_counts(&level.program);
        let clock = &run.times.levels[k];
        println!(
            "EXT4-REC level={} instrs={} xalu_rows={} main_cells={main} aux_cells={aux} \
             fill_s={:.3} prove_s={:.3} end_s={:.3}",
            k + 1,
            level.program.instrs.len(),
            level.program.groups.xalu.real_rows,
            clock.fill,
            clock.prove,
            clock.end
        );
    }
    let file = BlockLevelsFile::of_compression(&run, compression).expect("file");
    let bytes = file.to_published_bytes(compression).expect("bytes");
    let t = std::time::Instant::now();
    let verdict = file.verify_compression(&elf, compression);
    let verify_ms = t.elapsed().as_secs_f64() * 1e3;
    println!(
        "EXT4-REC file_bytes={} verify_ms={verify_ms:.0} verdict={verdict:?}",
        bytes.len()
    );
    verdict.expect("the level chain verifies");

    // One byte of the last level's proof changed: refused.
    let mut tampered = bytes.clone();
    let at = tampered.len() - 64;
    tampered[at] ^= 1;
    let refused = BlockLevelsFile::from_published(&tampered, Some(compression))
        .and_then(|(c, f)| f.verify_compression(&elf, c));
    println!("EXT4-REC tampered byte {at}: {refused:?}");
    assert!(refused.is_err(), "a tampered proof was accepted");
}

#[cfg(all(feature = "cuda", feature = "ext4"))]
#[test]
#[ignore = "requires a CUDA device"]
fn xalu_cuda_matches_quartic_host_evaluation() {
    use lambda_vm_prover::lfm::airs::LFM_CHIP_NAMES;
    use lambda_vm_prover::lfm::wlfm::whir_lfm_airs;
    use lambda_vm_prover::tables::types::{FE, FEE, GoldilocksField};
    use math_cuda::argue_fused::{FusedBus, FusedZerocheck};
    use math_cuda::columns::DeviceColumns;
    use math_cuda::sumcheck::{ColumnFactors, ColumnSlot};
    use multilinear::eq::eq_evals;
    use multilinear::fused::Constraints;
    use multilinear::gpu::{extension_from_raw, extension_raw};
    use multilinear::gpu_fused::lower_fused;
    use multilinear::mle::Mle;
    use stark::multilinear_air::Uniforms;
    use stark::multilinear_table::TableLayout;
    use stark::proof::options::ProofOptions;

    let rows = 8;
    let airs = whir_lfm_airs(&ProofOptions::default_test_options());
    let slot = LFM_CHIP_NAMES
        .iter()
        .position(|name| *name == "LFM_XALU")
        .unwrap();
    let air = airs.air_refs()[slot];
    let layout = TableLayout::new(
        air.constraint_program(),
        air.constraints_meta(),
        air.bus_interactions(),
        air.trace_layout().0,
        3,
        Uniforms::default(),
    )
    .unwrap();
    let shape = layout.shape();
    let constraints = Constraints::<GoldilocksField>::from_extension(
        &shape.steps_as_ops(),
        shape.root_steps(),
        shape.selector_of_root(),
        shape.degree(),
    )
    .unwrap();
    let lowered = lower_fused(&constraints).expect("XALU lowers to CUDA");
    let raw = |value: &FEE| extension_raw(value).unwrap();
    let ext = |seed| FEE::new(std::array::from_fn(|i| FE::from(seed + i as u64)));
    let betas = multilinear::challenge_powers(&ext(5), shape.num_roots());
    let raw_betas: Vec<_> = betas.iter().flat_map(raw).collect();

    let width = layout.kinds().len();
    let columns: Vec<Vec<u64>> = (0..width)
        .map(|col| {
            (0..rows)
                .map(|row| ((row + 3) * (col + 5) + row * row * col) as u64)
                .collect()
        })
        .collect();
    let device =
        DeviceColumns::upload(&columns.iter().map(Vec::as_slice).collect::<Vec<_>>()).unwrap();
    let slots: Vec<_> = (0..width).map(ColumnSlot::Column).collect();
    let factors = ColumnFactors::new(&device.view(0, width), rows, &slots).unwrap();

    let tail = raw(&ext(13));
    let mut session = FusedZerocheck::new(
        factors.view(),
        lowered.device_program(&raw_betas),
        FusedBus {
            slots: &[],
            coeffs: &[],
            constant: [0; EXT_DEGREE],
        },
        &tail,
        &tail,
        16,
        5,
        None,
        |backend, bytes| backend.try_reserve(bytes).ok(),
    )
    .unwrap()
    .expect("device session");
    let first = [ext(21), ext(33)];
    let weights: Vec<_> = eq_evals(&first).iter().flat_map(raw).collect();
    let challenges: Vec<_> = first.iter().flat_map(raw).collect();
    session
        .fold2(
            &weights.try_into().unwrap(),
            &challenges.try_into().unwrap(),
        )
        .unwrap();

    let nodes = [0, 2, 3];
    let got = session.round(&nodes).unwrap();
    let columns: Vec<_> = columns
        .into_iter()
        .map(|col| Mle::new(col.into_iter().map(FE::from).collect()).unwrap())
        .collect();
    let mut expected = Vec::new();
    for node in nodes {
        let point = [first[0], first[1], FEE::from(node as u64)];
        let values: Vec<_> = columns
            .iter()
            .map(|col| col.evaluate_in(&point).unwrap())
            .collect();
        assert!(values.iter().any(|value| raw(value)[3] != 0));
        expected.push(shape.combine(&betas, &values));
    }
    let fourth_coordinates: Vec<_> = expected.iter().map(|value| raw(value)[3]).collect();
    assert!(fourth_coordinates.iter().all(|&limb| limb != 0));
    let got: Vec<FEE> = got
        .chunks_exact(EXT_DEGREE)
        .take(nodes.len())
        .map(extension_from_raw)
        .collect();
    assert_eq!(got, expected);
    eprintln!("XALU_CUDA_PARITY nodes={nodes:?} fourth_coordinates={fourth_coordinates:?}");
}
