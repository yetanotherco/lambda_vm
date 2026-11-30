//! The guest's KZG point evaluation (`0x0a`), in the VM: the vectors of
//! `crypto/ethrex-crypto/testdata` (provenance in its README) run through the
//! `kzg_bls_cases` guest, which calls ethrex's precompile entry with the block
//! guest's crypto provider, exactly as a block does. Each call's outcome is checked
//! byte for byte (output and gas on success, an exceptional halt on failure), and
//! the precompile's guest cycles a call are printed (`PRECOMPILE CYCLES` lines).
//!
//! The provider's host tests (`crypto/ethrex-crypto/src/tests`) run the same vectors
//! and the differential tests against ethrex's native backends on the host; these
//! check that the guest build gives the same answers.

use std::io::Read;

use executor::elf::Elf;
use executor::vm::execution::Executor;
use sha2::{Digest, Sha256};

const CASES_ELF: &str = "../../executor/program_artifacts/rust/kzg_bls_cases.elf";
const TESTDATA: &str = "../../crypto/ethrex-crypto/testdata";

/// What a precompile call did: the output and the gas charged, an exceptional halt
/// (the call fails, whatever the error), or any other error (the block aborts).
#[derive(Debug, Clone, PartialEq, Eq)]
enum Outcome {
    Success { output: Vec<u8>, gas: u64 },
    Halt,
    Internal,
}

/// One precompile call and the outcome it must have.
struct Call {
    name: String,
    address: u8,
    input: Vec<u8>,
    want: Outcome,
}

/// Bytes from hex digits (an optional `0x` prefix).
fn unhex(hex: &str) -> Vec<u8> {
    let hex = hex.strip_prefix("0x").unwrap_or(hex);
    assert!(hex.len().is_multiple_of(2), "odd hex length");
    (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).expect("hex digit"))
        .collect()
}

/// `calls` in one guest run: their outcomes, and the run's cycles.
fn run(calls: &[&Call]) -> (Vec<Outcome>, u64) {
    let elf = std::fs::read(CASES_ELF).expect("kzg_bls_cases.elf (make compile-programs-rust)");
    let program = Elf::load(&elf).unwrap();
    let mut input = Vec::new();
    for call in calls {
        input.push(call.address);
        input.extend_from_slice(&(call.input.len() as u32).to_le_bytes());
        input.extend_from_slice(&call.input);
    }
    let mut executor = Executor::new(&program, input).unwrap();
    let mut cycles = 0u64;
    while let Some(logs) = executor.resume().unwrap() {
        cycles += logs.len() as u64;
    }
    let output = executor.finish().unwrap().memory_values;
    (decode(&output, calls.len()), cycles)
}

/// The guest's records: `status u8 ‖ gas u64 ‖ len u32 ‖ output` a call.
fn decode(mut output: &[u8], calls: usize) -> Vec<Outcome> {
    let mut outcomes = Vec::with_capacity(calls);
    while !output.is_empty() {
        let status = output[0];
        let gas = u64::from_le_bytes(output[1..9].try_into().unwrap());
        let len = u32::from_le_bytes(output[9..13].try_into().unwrap()) as usize;
        let body = output[13..13 + len].to_vec();
        output = &output[13 + len..];
        outcomes.push(match status {
            0 => Outcome::Success { output: body, gas },
            1 => Outcome::Halt,
            _ => Outcome::Internal,
        });
    }
    assert_eq!(outcomes.len(), calls, "one record a call");
    outcomes
}

/// Runs `calls` in batches of `batch` calls a run and checks every outcome.
fn check_all(calls: &[Call], batch: usize) -> u64 {
    let mut cycles = 0;
    for chunk in calls.chunks(batch) {
        let refs: Vec<&Call> = chunk.iter().collect();
        let (outcomes, run_cycles) = run(&refs);
        cycles += run_cycles;
        for (call, got) in chunk.iter().zip(outcomes) {
            assert_eq!(got, call.want, "{}", call.name);
        }
    }
    cycles
}

/// The guest cycles of one call: a run with only that call, less the empty run.
fn cycles_of(call: &Call) -> u64 {
    let (outcomes, cycles) = run(&[call]);
    assert_eq!(outcomes, std::slice::from_ref(&call.want), "{}", call.name);
    let (_, empty) = run(&[]);
    let cycles = cycles - empty;
    println!(
        "PRECOMPILE CYCLES 0x{:02x} {}: {cycles}",
        call.address, call.name
    );
    cycles
}

/// The vectors of a gzipped geth / EIP-2537 JSON file under `testdata/`, as calls
/// to the precompile at `address`.
fn json_calls(path: &str, address: u8) -> Vec<Call> {
    let gz = std::fs::read(format!("{TESTDATA}/{path}")).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut json = Vec::new();
    flate2::read::GzDecoder::new(&gz[..])
        .read_to_end(&mut json)
        .unwrap();
    let cases: serde_json::Value = serde_json::from_slice(&json).unwrap();
    cases
        .as_array()
        .unwrap()
        .iter()
        .map(|case| {
            let text = |key: &str| case.get(key).and_then(|v| v.as_str());
            let name = text("Name").unwrap().to_string();
            let want = match (text("Expected"), text("ExpectedError")) {
                (Some(output), None) => Outcome::Success {
                    output: unhex(output),
                    gas: case.get("Gas").and_then(|g| g.as_u64()).unwrap(),
                },
                (None, Some(_)) => Outcome::Halt,
                _ => panic!("{path}: {name}: neither or both of Expected and ExpectedError"),
            };
            Call {
                name: format!("{path}: {name}"),
                address,
                input: unhex(text("Input").unwrap()),
                want,
            }
        })
        .collect()
}

// ── KZG point evaluation (0x0a) ─────────────────────────────────────────────────

/// The precompile's output on success: `FIELD_ELEMENTS_PER_BLOB` and the BLS12-381
/// group order, 32 bytes big-endian each.
const POINT_EVALUATION_OUTPUT: &str = "000000000000000000000000000000000000000000000000000000000000100073eda753299d7d483339d80809a1d80553bda402fffe5bfeffffffff00000001";

/// The consensus specs' `verify_kzg_proof` vectors as precompile calls: input
/// `versioned_hash ‖ z ‖ y ‖ commitment ‖ proof` with the commitment's versioned hash,
/// success on a valid proof and an exceptional halt on an invalid proof or input
/// (eight cases have a field of the wrong length, so a 191- or 193-byte input).
fn kzg_spec_calls() -> Vec<Call> {
    let text = std::fs::read_to_string(format!("{TESTDATA}/kzg/verify_kzg_proof.txt")).unwrap();
    text.lines()
        .filter(|line| !line.starts_with('#') && !line.trim().is_empty())
        .map(|line| {
            let f: Vec<&str> = line.split(' ').collect();
            assert_eq!(f.len(), 6, "{line}");
            let (commitment, z, y, proof) = (unhex(f[1]), unhex(f[2]), unhex(f[3]), unhex(f[4]));
            let mut hash: [u8; 32] = Sha256::digest(&commitment).into();
            hash[0] = 0x01;
            let want = match f[5] {
                "true" => Outcome::Success {
                    output: unhex(POINT_EVALUATION_OUTPUT),
                    gas: 50_000,
                },
                "false" | "null" => Outcome::Halt,
                other => panic!("{}: output {other}", f[0]),
            };
            Call {
                name: f[0].to_string(),
                address: 0x0a,
                input: [&hash[..], &z, &y, &commitment, &proof].concat(),
                want,
            }
        })
        .collect()
}

/// ★ All 122 spec vectors in the guest: success with the fixed output and 50,000 gas
/// on the 54 valid proofs, an exceptional halt on the other 68; then go-ethereum's
/// vector. Prints the guest cycles of a valid and an invalid proof of a random
/// polynomial, of the zero polynomial's proof (points at infinity) and of an invalid
/// encoding.
#[test]
fn point_evaluation_vectors_in_the_guest() {
    let calls = kzg_spec_calls();
    assert_eq!(calls.len(), 122);
    let valid = calls
        .iter()
        .filter(|c| matches!(c.want, Outcome::Success { .. }))
        .count();
    assert_eq!(valid, 54);
    let cycles = check_all(&calls, 16);
    println!("PRECOMPILE CYCLES 0x0a all 122 spec vectors: {cycles}");
    check_all(&json_calls("go-ethereum/pointEvaluation.json.gz", 0x0a), 1);

    let named = |name: &str| calls.iter().find(|c| c.name == name).unwrap();
    for name in [
        "verify_kzg_proof_case_correct_proof_6_5",
        "verify_kzg_proof_case_incorrect_proof_6_5",
        "verify_kzg_proof_case_correct_proof_0_0",
        "verify_kzg_proof_case_invalid_proof_0",
    ] {
        cycles_of(named(name));
    }
}
