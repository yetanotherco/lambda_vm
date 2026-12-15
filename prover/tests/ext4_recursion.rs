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
