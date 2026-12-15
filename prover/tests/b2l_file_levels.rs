//! PoC (zf/b2l-320): the basic program's base proof and its default level chain proved under the
//! build's WHIR hash (run it with `--features blake2b-256` or `blake2b-320`), then verified
//! through the PUBLISHED FILE: the bytes are written, read back with
//! `BlockLevelsFile::from_published`, and the decoded file is verified. A tampered byte is refused.
//!
//! ```text
//! cargo test --release -p lambda-vm-prover --features blake2b-320 --test b2l_file_levels -- --ignored --nocapture
//! ```
//!
//! Needs `executor/program_artifacts/asm/basic_program.elf` (`make compile-programs-asm`).

use lambda_vm_prover::lfm::last_level::ProofCompression;
use lambda_vm_prover::lfm::levels::prove_blake3_block_compression;
use lambda_vm_prover::lfm::levels_file::BlockLevelsFile;
use lambda_vm_prover::test_utils::asm_elf_bytes;

#[test]
#[ignore = "PoC measurement; proves a block and its levels"]
fn b2l_basic_program_levels_verify_from_the_published_file() {
    let hash = multilinear::whir_hash::WHIR_HASH_NAME;
    let elf = asm_elf_bytes("basic_program");
    let compression = ProofCompression::One;
    let t = std::time::Instant::now();
    let run = prove_blake3_block_compression(&elf, &[], compression, false).expect("prove");
    println!(
        "B2L-FILE hash={hash} wall_s={:.3} base_s={:.3} proving_s={:.3}",
        t.elapsed().as_secs_f64(),
        run.times.base,
        run.proving_seconds()
    );
    let file = BlockLevelsFile::of_compression(&run, compression).expect("file");
    let bytes = file.to_published_bytes(compression).expect("bytes");
    let t = std::time::Instant::now();
    let decoded = BlockLevelsFile::from_published(&bytes, Some(compression));
    let verdict = decoded
        .as_ref()
        .map_err(Clone::clone)
        .and_then(|(c, f)| f.verify_compression(&elf, *c));
    println!(
        "B2L-FILE hash={hash} file_bytes={} decode_ok={} verify_ms={:.0} verdict={verdict:?}",
        bytes.len(),
        decoded.is_ok(),
        t.elapsed().as_secs_f64() * 1e3
    );
    verdict.expect("the level chain verifies from its published file");

    let mut tampered = bytes.clone();
    let at = tampered.len() - 64;
    tampered[at] ^= 1;
    let refused = BlockLevelsFile::from_published(&tampered, Some(compression))
        .and_then(|(c, f)| f.verify_compression(&elf, c));
    println!("B2L-FILE hash={hash} tampered byte {at}: {refused:?}");
    assert!(refused.is_err(), "a tampered proof was accepted");
    println!("B2L-FILE hash={hash} verified");
}
