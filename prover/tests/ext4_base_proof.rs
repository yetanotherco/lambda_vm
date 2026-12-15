//! PoC (zf/ext4): the basic program proved and verified as one WHIR block
//! proof on the host, printing the challenge field's degree, the rkyv proof
//! bytes and the prove / verify wall times. Run once per field:
//!
//! ```text
//! cargo test -p lambda-vm-prover --test ext4_base_proof -- --ignored --nocapture
//! cargo test -p lambda-vm-prover --features ext4 --test ext4_base_proof -- --ignored --nocapture
//! ```
//!
//! An integration test, so it runs at the production security posture
//! (target 128, the production grinds). It needs
//! `executor/program_artifacts/asm/basic_program.elf` (`make compile-programs-asm`).

use lambda_vm_prover::block_whir::{
    BlockFormat, BlockOptions, BlockWhirProof, prove_block_whir_local_observed_groups,
    verify_block_whir,
};
use lambda_vm_prover::tables::types::{EXT_DEGREE, FEE};
use lambda_vm_prover::test_utils::asm_elf_bytes;
use stark::proof::options::ProofOptions;

/// The default format argues local lookups per group, so its prover is the
/// `local` entry point.
fn prove(elf: &[u8]) -> BlockWhirProof {
    prove_block_whir_local_observed_groups(
        elf,
        &[],
        &ProofOptions::default_test_options(),
        &BlockFormat::DEFAULT,
        &BlockOptions::production(),
        &|_, _| {},
        &|_| {},
    )
    .expect("prove")
    .0
}

fn verify(proof: &BlockWhirProof, elf: &[u8]) -> bool {
    verify_block_whir(
        proof,
        elf,
        &ProofOptions::default_test_options(),
        &BlockFormat::DEFAULT,
    )
    .unwrap_or(false)
}

#[test]
#[ignore = "PoC measurement; prints sizes and times"]
fn ext4_poc_basic_program_size_and_times() {
    let ext_bytes = core::mem::size_of::<FEE>();
    assert_eq!(ext_bytes, 8 * EXT_DEGREE);
    for name in ["basic_program"] {
        let elf = asm_elf_bytes(name);
        // Warm-up prove (thread pools, allocator), then the timed one.
        let _ = prove(&elf);
        let t = std::time::Instant::now();
        let proof = prove(&elf);
        let prove_s = t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        let ok = verify(&proof, &elf);
        let verify_s = t.elapsed().as_secs_f64();
        assert!(ok, "{name}: the honest proof verifies");
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&proof).expect("serialize");
        println!(
            "EXT4 ext_degree={EXT_DEGREE} ext_bytes={ext_bytes} hash={} program={name} proof_bytes={} prove_s={prove_s:.3} verify_s={verify_s:.3} blake3={}",
            multilinear::whir_hash::WHIR_HASH_NAME,
            bytes.len(),
            &blake3::hash(&bytes).to_hex()[..16]
        );
        // One tampered byte in a root is refused (the proof is load-bearing).
        let mut bad = proof.clone();
        if let Some(root) = bad.proof.roots.first_mut() {
            root[0] ^= 1;
            assert!(!verify(&bad, &elf), "{name}: a tampered root is refused");
            println!("EXT4 program={name} tampered_root_refused=true");
        }
    }
}
