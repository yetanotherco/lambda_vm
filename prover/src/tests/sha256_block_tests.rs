//! SHA-256 compression calls on blocks under the word memory format: a run
//! that makes them proves and verifies as a streamed block, its statement
//! naming the four SHA-256 call tables; a tampered public output, a statement
//! with the constant table left out or stated twice, and the same proof read
//! under the split memory format are refused; the guest's crypto provider's
//! SHA-256 (`sha256_cases`) proves; and the default entry (`prove`'s
//! levels) proves and verifies a block that calls it. A run that makes both
//! SHA-256 and 256-bit arithmetic calls proves with both finishes and through
//! the default entry, stating the seven kinds in increasing order of id.

use crate::block_whir::{
    BlockFormat, BlockWhirProof, Deviations, prove_block_whir_with, verify_block_whir,
};
use crate::call_tables::CallTable;
use crate::tables::MaxRowsConfig;
use crate::tables::fused_memory::MemoryFormat;
use crate::test_utils::asm_elf_bytes;
use stark::proof::options::ProofOptions;

fn format(memory: MemoryFormat) -> BlockFormat {
    BlockFormat::production()
        .with_memory(memory)
        .with_page_run(0)
}

fn prove(elf: &[u8], private: &[u8], format: &BlockFormat, stream_rest: bool) -> BlockWhirProof {
    let mut options = super::block_whir_tests::streamed(MaxRowsConfig::small(), 5, 9);
    options.layout_workers = 2;
    options.finish_stream = stream_rest;
    assert_eq!(options.rest_streams(), stream_rest);
    prove_block_whir_with(
        elf,
        private,
        &ProofOptions::default_test_options(),
        format,
        &options,
        &Deviations::default(),
    )
    .expect("prove")
    .0
}

fn verifies(proof: &BlockWhirProof, elf: &[u8], format: &BlockFormat) -> bool {
    verify_block_whir(proof, elf, &ProofOptions::default_test_options(), format).unwrap_or(false)
}

fn rust_elf_bytes(name: &str) -> Vec<u8> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../executor/program_artifacts/rust")
        .join(format!("{name}.elf"));
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// `test_sha256`'s four compressions on its own data, as the executor's
/// reference computes them: the state it commits.
fn test_sha256_output() -> Vec<u8> {
    let pad: [u8; 32] = std::array::from_fn(|i| i as u8 + 1);
    let mut state = [0u8; 32];
    for (i, w) in executor::sha256::IV.iter().enumerate() {
        state[4 * i..4 * i + 4].copy_from_slice(&w.to_be_bytes());
    }
    let after: [u8; 32] = std::array::from_fn(|i| i as u8 + 200);
    let mut message = [0u8; 64];
    message[..4].copy_from_slice(b"abc\x80");
    message[63] = 24;
    executor::sha256::compress(&mut state, &message);
    let mut block = [0u8; 64];
    block[..32].copy_from_slice(&state);
    block[32..].copy_from_slice(&after);
    executor::sha256::compress(&mut state, &block);
    block[..32].copy_from_slice(&pad);
    block[32..].copy_from_slice(&state);
    executor::sha256::compress(&mut state, &block);
    executor::sha256::compress(&mut state, &message);
    state.to_vec()
}

/// The pairs `[id, tables]` of the four SHA-256 kinds, one table each.
fn sha256_pairs() -> Vec<[u64; 2]> {
    [
        CallTable::Sha256,
        CallTable::Sha256Round,
        CallTable::Sha256Schedule,
        CallTable::Sha256K,
    ]
    .map(|kind| [kind.id(), 1])
    .to_vec()
}

/// ★ `test_sha256` (four compressions: separate operands, the block over the
/// state's words from below and from above, chained) proves and verifies as
/// a word block: its statement names one table of each SHA-256 kind, its
/// public output is the reference's; the proof does not verify under the
/// split memory format, a tampered output is refused, and a statement that
/// leaves the constant table out or states it twice is refused.
#[test]
fn a_word_block_with_sha256_calls_proves_and_verifies() {
    let elf = asm_elf_bytes("test_sha256");
    let words = format(MemoryFormat::Words);
    let proof = prove(&elf, &[], &words, true);
    assert!(verifies(&proof, &elf, &words), "the SHA-256 block verifies");
    assert_eq!(proof.call_tables, sha256_pairs(), "the four kinds' tables");
    assert_eq!(
        proof.public_output,
        test_sha256_output(),
        "the reference's state"
    );
    let whole = prove(&elf, &[], &words, false);
    assert!(verifies(&whole, &elf, &words), "the whole finish verifies");
    assert_eq!(whole.call_tables, proof.call_tables);
    assert_eq!(whole.public_output, proof.public_output);
    assert!(
        !verifies(&proof, &elf, &format(MemoryFormat::Split)),
        "refused under the split format"
    );

    let mut tampered = proof.clone();
    tampered.public_output[0] ^= 1;
    assert!(
        !verifies(&tampered, &elf, &words),
        "a tampered output is refused"
    );

    let mut omitted = proof.clone();
    omitted.call_tables.pop();
    let refused = verify_block_whir(
        &omitted,
        &elf,
        &ProofOptions::default_test_options(),
        &words,
    );
    assert!(
        matches!(&refused, Err(crate::Error::InvalidTableCounts(why))
            if why == "SHA256_K holds 1 table when SHA256 holds any, not 0"),
        "the constant table left out is refused by the kind relation: {refused:?}"
    );
    let mut twice = proof.clone();
    twice.call_tables.last_mut().unwrap()[1] = 2;
    let refused = verify_block_whir(&twice, &elf, &ProofOptions::default_test_options(), &words);
    assert!(
        matches!(&refused, Err(crate::Error::InvalidTableCounts(why)) if why.contains("SHA256_K")),
        "the constant table twice is refused by its cap: {refused:?}"
    );
    println!(
        "WORD SHA256 BLOCK: call tables {:?}, word tables {:?}, output {} bytes",
        proof.call_tables,
        proof.word_memory,
        proof.public_output.len()
    );
}

/// ★ What a user sees proving a SHA-256 call under the split format (the
/// tree pipeline's default memory format): the trace builder's refusal,
/// naming the call and the format it needs, before any table is built.
#[test]
fn a_sha256_call_under_the_split_format_is_refused_by_name() {
    let elf = asm_elf_bytes("test_sha256");
    let mut options = super::block_whir_tests::streamed(MaxRowsConfig::small(), 5, 9);
    options.layout_workers = 2;
    let refused = prove_block_whir_with(
        &elf,
        &[],
        &ProofOptions::default_test_options(),
        &format(MemoryFormat::Split),
        &options,
        &Deviations::default(),
    );
    let why = match refused {
        Err(err) => format!("{err:?}"),
        Ok(_) => panic!("a SHA-256 call proves under the split format"),
    };
    assert!(
        why.contains("the SHA-256 call at timestamp ")
            && why.contains(" is proven under the word memory format only"),
        "{why}"
    );
}

/// The `sha256_cases` input of `cases`: each message at its shift.
fn sha256_cases_input(cases: &[(&[u8], u8)]) -> Vec<u8> {
    let mut input = Vec::new();
    for (message, shift) in cases {
        input.extend_from_slice(&(message.len() as u32).to_le_bytes());
        input.push(*shift);
        input.extend_from_slice(message);
    }
    input
}

/// ★ The guest's crypto provider's SHA-256 (`LambdaVmEcsmCrypto::sha256`,
/// through the `sha256_cases` guest) on the empty message, "abc" at shift 3
/// and 200 bytes at shift 5 proves and verifies as a word block, its output
/// sha2's digests.
#[test]
fn the_providers_sha256_proves_as_a_word_block() {
    use sha2::Digest;
    let long: Vec<u8> = (0..200u32).map(|i| (i * 7 + 1) as u8).collect();
    let cases: [(&[u8], u8); 3] = [(b"", 0), (b"abc", 3), (&long, 5)];
    let input = sha256_cases_input(&cases);
    let elf = rust_elf_bytes("sha256_cases");
    let words = format(MemoryFormat::Words);
    let proof = prove(&elf, &input, &words, true);
    assert!(
        verifies(&proof, &elf, &words),
        "the provider's block verifies"
    );
    let expected: Vec<u8> = cases
        .iter()
        .flat_map(|(m, _)| <[u8; 32]>::from(sha2::Sha256::digest(m)))
        .collect();
    assert_eq!(proof.public_output, expected, "sha2's digests");
    assert_eq!(proof.call_tables, sha256_pairs());
}

/// ★ The default block entry over a run that calls SHA-256 (`test_sha256`):
/// `prove_blake3_block_compression` (what `prove` runs: the base under the
/// word memory format and its two levels) proves it, and
/// `verify_blake3_block_compression` (what `verify` runs) accepts the
/// last level's file; the same file is refused for a statement with another
/// public output. In a process of its own, as the default prover installs
/// the process format.
#[cfg(feature = "test-security")]
#[test]
fn a_block_with_sha256_calls_proves_through_the_default_entry() {
    let (ok, stdout, stderr) = crate::lfm::default_block_tests::child(
        "tests::sha256_block_tests::a_block_with_sha256_calls_in_a_process_of_its_own",
        &[(
            crate::lfm::levels::DEFAULT_BLOCK_CHILD_ENV,
            "sha256".to_string(),
        )],
    );
    for line in stdout.lines() {
        if let Some(at) = line.find("DEFAULT ENTRY SHA256 BLOCK") {
            println!("{}", &line[at..]);
        }
    }
    assert!(ok, "the SHA-256 block's child:\n{stdout}\n{stderr}");
}

/// Run by [`a_block_with_sha256_calls_proves_through_the_default_entry`].
#[cfg(feature = "test-security")]
#[test]
#[ignore = "run in a process of its own by a_block_with_sha256_calls_proves_through_the_default_entry"]
fn a_block_with_sha256_calls_in_a_process_of_its_own() {
    use crate::lfm::last_level::{ProofCompression, compression_file};
    use crate::lfm::levels::{
        DEFAULT_BLOCK_CHILD_ENV, prove_blake3_block_compression, verify_blake3_block_compression,
    };
    let level = ProofCompression::DEFAULT;
    assert_eq!(
        std::env::var(DEFAULT_BLOCK_CHILD_ENV).as_deref(),
        Ok("sha256"),
        "run by its parent"
    );
    let elf = asm_elf_bytes("test_sha256");
    let run = prove_blake3_block_compression(&elf, &[], level, true)
        .expect("the default entry proves the block");
    assert_eq!(run.proofs.len(), 2, "both recursive levels prove");
    let statement = run.base_proof.statement();
    assert_eq!(statement.public_output, test_sha256_output(), "the state");
    assert_eq!(statement.call_tables, sha256_pairs().as_slice());
    let file = compression_file(&run, level).expect("the file");
    verify_blake3_block_compression(&elf, statement, &file, level)
        .expect("the default verifier accepts the block");
    let mut other = test_sha256_output();
    other[0] ^= 1;
    let claimed = crate::block_whir::BlockStatement {
        public_output: &other,
        ..statement
    };
    let refused = verify_blake3_block_compression(&elf, claimed, &file, level);
    assert!(refused.is_err(), "another public output is refused");
    println!(
        "DEFAULT ENTRY SHA256 BLOCK: {} levels, last-level file {} bytes, call tables {:?}; \
         another output: {}",
        run.proofs.len(),
        file.len(),
        statement.call_tables,
        refused.unwrap_err()
    );
}

/// The seven kinds of a run that makes SHA-256 and 256-bit arithmetic calls,
/// one table each, in increasing order of id.
fn sha256_and_arithmetic_pairs() -> Vec<[u64; 2]> {
    let mut pairs = sha256_pairs();
    pairs.extend(
        [
            CallTable::Arith256,
            CallTable::Arith256Wide,
            CallTable::Arith256Div,
        ]
        .map(|kind| [kind.id(), 1]),
    );
    pairs
}

/// `test_sha256_arith256`'s committed output: `test_arith256`'s 64 bytes
/// (8 low, 2 high), then `test_sha256`'s state.
fn sha256_and_arithmetic_output() -> Vec<u8> {
    let mut output = vec![0; 64];
    output[0] = 8;
    output[32] = 2;
    output.extend(test_sha256_output());
    output
}

/// ★ Both call families in one word block (`test_sha256_arith256`: the four
/// arithmetic calls, then the four compressions): the streamed and the whole
/// finish each prove and verify it, both state the seven kinds in increasing
/// order of id and the committed output, and a tampered output is refused.
#[test]
fn a_word_block_with_sha256_and_arithmetic_calls_proves_with_both_finishes() {
    let elf = asm_elf_bytes("test_sha256_arith256");
    let words = format(MemoryFormat::Words);
    for stream_rest in [true, false] {
        let mut proof = prove(&elf, &[], &words, stream_rest);
        assert_eq!(
            proof.call_tables,
            sha256_and_arithmetic_pairs(),
            "stream {stream_rest}: the seven kinds"
        );
        assert_eq!(
            proof.public_output,
            sha256_and_arithmetic_output(),
            "stream {stream_rest}: the output"
        );
        assert!(
            verifies(&proof, &elf, &words),
            "stream {stream_rest}: verifies"
        );
        proof.public_output[0] ^= 1;
        assert!(
            !verifies(&proof, &elf, &words),
            "stream {stream_rest}: a tampered output is refused"
        );
    }
}

/// ★ The default block entry over the two-family run: the base and both
/// levels prove, the last level's file verifies for the seven-kind statement
/// and is refused for another output. In a process of its own.
#[cfg(feature = "test-security")]
#[test]
fn a_block_with_sha256_and_arithmetic_calls_proves_through_the_default_entry() {
    let (ok, stdout, stderr) = crate::lfm::default_block_tests::child(
        "tests::sha256_block_tests::a_block_with_sha256_and_arithmetic_calls_in_a_process_of_its_own",
        &[(
            crate::lfm::levels::DEFAULT_BLOCK_CHILD_ENV,
            "sha256-arith".to_string(),
        )],
    );
    for line in stdout.lines() {
        if let Some(at) = line.find("DEFAULT ENTRY TWO-FAMILY BLOCK") {
            println!("{}", &line[at..]);
        }
    }
    assert!(ok, "the two-family block's child:\n{stdout}\n{stderr}");
}

/// Run by [`a_block_with_sha256_and_arithmetic_calls_proves_through_the_default_entry`].
#[cfg(feature = "test-security")]
#[test]
#[ignore = "run in a process of its own by a_block_with_sha256_and_arithmetic_calls_proves_through_the_default_entry"]
fn a_block_with_sha256_and_arithmetic_calls_in_a_process_of_its_own() {
    use crate::lfm::last_level::{ProofCompression, compression_file};
    use crate::lfm::levels::{
        DEFAULT_BLOCK_CHILD_ENV, prove_blake3_block_compression, verify_blake3_block_compression,
    };
    let level = ProofCompression::DEFAULT;
    assert_eq!(
        std::env::var(DEFAULT_BLOCK_CHILD_ENV).as_deref(),
        Ok("sha256-arith"),
        "run by its parent"
    );
    let elf = asm_elf_bytes("test_sha256_arith256");
    let run = prove_blake3_block_compression(&elf, &[], level, true)
        .expect("the default entry proves the block");
    assert_eq!(run.proofs.len(), 2, "both recursive levels prove");
    let statement = run.base_proof.statement();
    assert_eq!(statement.public_output, sha256_and_arithmetic_output());
    assert_eq!(
        statement.call_tables,
        sha256_and_arithmetic_pairs().as_slice()
    );
    let file = compression_file(&run, level).expect("the file");
    verify_blake3_block_compression(&elf, statement, &file, level)
        .expect("the default verifier accepts the block");
    let mut other = sha256_and_arithmetic_output();
    other[64] ^= 1;
    let claimed = crate::block_whir::BlockStatement {
        public_output: &other,
        ..statement
    };
    let refused = verify_blake3_block_compression(&elf, claimed, &file, level);
    assert!(refused.is_err(), "another public output is refused");
    println!(
        "DEFAULT ENTRY TWO-FAMILY BLOCK: {} levels, last-level file {} bytes, call tables {:?}; \
         another output: {}",
        run.proofs.len(),
        file.len(),
        statement.call_tables,
        refused.unwrap_err()
    );
}
