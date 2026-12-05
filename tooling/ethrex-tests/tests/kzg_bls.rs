//! The guest's KZG point evaluation (`0x0a`) and BLS12-381 precompiles
//! (`0x0b`-`0x11`), in the VM: the vectors of `crypto/ethrex-crypto/testdata`
//! (provenance in its README) run through the `kzg_bls_cases` guest, which calls
//! ethrex's precompile entry with the block guest's crypto provider, exactly as a
//! block does. Each call's outcome is checked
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
const START_GAS: u64 = 1 << 40;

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
    run_with_gas(calls, START_GAS)
}

fn run_with_gas(calls: &[&Call], start_gas: u64) -> (Vec<Outcome>, u64) {
    let (outcomes, cycles, _) = run_guest(calls, start_gas, None);
    (outcomes, cycles)
}

fn run_guest(
    calls: &[&Call],
    start_gas: u64,
    count_fields: Option<[u64; 2]>,
) -> (Vec<Outcome>, u64, [usize; 2]) {
    use executor::vm::instruction::decoding::Instruction;

    let elf = std::fs::read(CASES_ELF).expect("kzg_bls_cases.elf (make compile-programs-rust)");
    let program = Elf::load(&elf).unwrap();
    let mut input = start_gas.to_le_bytes().to_vec();
    for call in calls {
        input.push(call.address);
        input.extend_from_slice(&(call.input.len() as u32).to_le_bytes());
        input.extend_from_slice(&call.input);
    }
    let mut executor = Executor::new(&program, input).unwrap();
    let mut cycles = 0u64;
    let mut counts = [0; 2];
    let mut candidates = Vec::new();
    while let Some(logs) = executor.resume().unwrap() {
        cycles += logs.len() as u64;
        if let Some([base, extension]) = count_fields {
            candidates.extend(logs.iter().filter_map(|log| {
                let index = match log.src1_val {
                    v if v == base => 0,
                    v if v == extension => 1,
                    _ => return None,
                };
                Some((log.current_pc, index))
            }));
            for (pc, index) in candidates.drain(..) {
                if matches!(
                    executor.instructions.get(pc),
                    Some(Instruction::EcallEbreak)
                ) {
                    counts[index] += 1;
                }
            }
        }
    }
    let output = executor.finish().unwrap().memory_values;
    (decode(&output, calls.len()), cycles, counts)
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
            1 | 2 => {
                assert_eq!(gas, 0);
                assert!(body.is_empty());
                if status == 1 {
                    Outcome::Halt
                } else {
                    Outcome::Internal
                }
            }
            _ => panic!("unknown guest precompile status {status}"),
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
    let gas = match call.want {
        Outcome::Success { gas, .. } => gas,
        _ => START_GAS,
    };
    use executor::fp381::{FP2_381_SYSCALL_NUMBER, FP381_SYSCALL_NUMBER};
    let (outcomes, cycles, [fp, fp2]) = run_guest(
        &[call],
        gas,
        Some([FP381_SYSCALL_NUMBER, FP2_381_SYSCALL_NUMBER]),
    );
    assert_eq!(outcomes, std::slice::from_ref(&call.want), "{}", call.name);
    let (_, empty) = run(&[]);
    let cycles = cycles - empty;
    println!(
        "PRECOMPILE CYCLES 0x{:02x} {}: {cycles} FP381={fp} FP2_381={fp2}",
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
    json_vector_calls(path, address, &json)
}

fn json_vector_calls(path: &str, address: u8, json: &[u8]) -> Vec<Call> {
    let cases: serde_json::Value = serde_json::from_slice(json).unwrap();
    cases
        .as_array()
        .unwrap()
        .iter()
        .map(|case| json_call(path, address, case))
        .collect()
}

fn json_call(path: &str, address: u8, case: &serde_json::Value) -> Call {
    let text = |key: &str| case.get(key).and_then(|v| v.as_str());
    let name = text("Name").unwrap();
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
    kzg_calls("verify_kzg_proof.txt")
}

fn kzg_calls(file: &str) -> Vec<Call> {
    let text = std::fs::read_to_string(format!("{TESTDATA}/kzg/{file}")).unwrap();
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
    let edge_cases = kzg_calls("point_evaluation_edge_cases.txt");
    assert_eq!(edge_cases.len(), 17);
    assert_eq!(
        edge_cases
            .iter()
            .filter(|c| c.want == Outcome::Halt)
            .count(),
        14
    );
    check_all(&edge_cases, 16);

    let named = |name: &str| calls.iter().find(|c| c.name == name).unwrap();
    for name in [
        "verify_kzg_proof_case_correct_proof_6_5",
        "verify_kzg_proof_case_incorrect_proof_6_5",
        "verify_kzg_proof_case_correct_proof_0_0",
        "verify_kzg_proof_case_invalid_proof_0",
    ] {
        cycles_of(named(name));
    }
    // Compare two successive calls with one to measure a steady-state call.
    let valid_proof = named("verify_kzg_proof_case_correct_proof_6_5");
    let (outcomes, two) = run(&[valid_proof, valid_proof]);
    assert_eq!(
        outcomes,
        [valid_proof.want.clone(), valid_proof.want.clone()]
    );
    let (_, one) = run(&[valid_proof]);
    println!("PRECOMPILE CYCLES 0x0a second valid proof: {}", two - one);
}

// ── BLS12-381 (0x0b-0x11) ───────────────────────────────────────────────────────

/// Every BLS12-381 vector file (EIP-2537 and go-ethereum) and its precompile.
const BLS_FILES: [(&str, u8); 36] = [
    ("eip-2537/add_G1_bls.json.gz", 0x0b),
    ("eip-2537/fail-add_G1_bls.json.gz", 0x0b),
    ("eip-2537/mul_G1_bls.json.gz", 0x0c),
    ("eip-2537/fail-mul_G1_bls.json.gz", 0x0c),
    ("eip-2537/msm_G1_bls.json.gz", 0x0c),
    ("eip-2537/fail-msm_G1_bls.json.gz", 0x0c),
    ("eip-2537/add_G2_bls.json.gz", 0x0d),
    ("eip-2537/fail-add_G2_bls.json.gz", 0x0d),
    ("eip-2537/mul_G2_bls.json.gz", 0x0e),
    ("eip-2537/fail-mul_G2_bls.json.gz", 0x0e),
    ("eip-2537/msm_G2_bls.json.gz", 0x0e),
    ("eip-2537/fail-msm_G2_bls.json.gz", 0x0e),
    ("eip-2537/pairing_check_bls.json.gz", 0x0f),
    ("eip-2537/fail-pairing_check_bls.json.gz", 0x0f),
    ("eip-2537/map_fp_to_G1_bls.json.gz", 0x10),
    ("eip-2537/fail-map_fp_to_G1_bls.json.gz", 0x10),
    ("eip-2537/map_fp2_to_G2_bls.json.gz", 0x11),
    ("eip-2537/fail-map_fp2_to_G2_bls.json.gz", 0x11),
    ("go-ethereum/blsG1Add.json.gz", 0x0b),
    ("go-ethereum/fail-blsG1Add.json.gz", 0x0b),
    ("go-ethereum/blsG1Mul.json.gz", 0x0c),
    ("go-ethereum/fail-blsG1Mul.json.gz", 0x0c),
    ("go-ethereum/blsG1MultiExp-subset.json.gz", 0x0c),
    ("go-ethereum/fail-blsG1MultiExp.json.gz", 0x0c),
    ("go-ethereum/blsG2Add.json.gz", 0x0d),
    ("go-ethereum/fail-blsG2Add.json.gz", 0x0d),
    ("go-ethereum/blsG2Mul.json.gz", 0x0e),
    ("go-ethereum/fail-blsG2Mul.json.gz", 0x0e),
    ("go-ethereum/blsG2MultiExp-subset.json.gz", 0x0e),
    ("go-ethereum/fail-blsG2MultiExp.json.gz", 0x0e),
    ("go-ethereum/blsPairing.json.gz", 0x0f),
    ("go-ethereum/fail-blsPairing.json.gz", 0x0f),
    ("go-ethereum/blsMapG1.json.gz", 0x10),
    ("go-ethereum/fail-blsMapG1.json.gz", 0x10),
    ("go-ethereum/blsMapG2.json.gz", 0x11),
    ("go-ethereum/fail-blsMapG2.json.gz", 0x11),
];

/// The MSM pairs of a call (0 for the other precompiles).
fn msm_pairs(call: &Call) -> usize {
    match call.address {
        0x0c => call.input.len() / 160,
        0x0e => call.input.len() / 288,
        _ => 0,
    }
}

/// The largest MSM the guest vector test runs: `KZG_BLS_GUEST_MSM_PAIRS`, default 8.
/// Larger MSMs run on the host (the provider's tests run every vector) and here on
/// request (the box job sets it to 1,000).
fn max_guest_msm_pairs() -> usize {
    std::env::var("KZG_BLS_GUEST_MSM_PAIRS")
        .ok()
        .map(|v| v.parse().expect("a pair count"))
        .unwrap_or(8)
}

/// ★ The BLS12-381 vectors in the guest: every vector of every file, except MSMs
/// above `KZG_BLS_GUEST_MSM_PAIRS` pairs, with its output and gas exactly or its
/// exceptional halt.
#[test]
fn bls_vectors_in_the_guest() {
    let max = max_guest_msm_pairs();
    let (mut run_count, mut skipped) = (0, 0);
    for (path, address) in BLS_FILES {
        let (calls, big): (Vec<Call>, Vec<Call>) = json_calls(path, address)
            .into_iter()
            .partition(|c| msm_pairs(c) <= max);
        let cycles = check_all(&calls, 8);
        println!(
            "PRECOMPILE CYCLES 0x{address:02x} {path}: {} vectors, {cycles} cycles",
            calls.len()
        );
        run_count += calls.len();
        skipped += big.len();
    }
    println!("BLS GUEST VECTORS: {run_count} run, {skipped} MSMs above {max} pairs left out");
    assert_eq!(run_count + skipped, 1_213, "every vector file read whole");
    assert!(run_count >= 850, "{run_count} vectors run");
}

#[test]
fn bls_edge_cases_in_the_guest() {
    let path = "bls_edge_cases.json";
    let json = std::fs::read(format!("{TESTDATA}/{path}")).unwrap();
    let cases: serde_json::Value = serde_json::from_slice(&json).unwrap();
    let calls: Vec<_> = cases
        .as_array()
        .unwrap()
        .iter()
        .map(|case| {
            json_call(
                path,
                case["Address"].as_u64().unwrap().try_into().unwrap(),
                case,
            )
        })
        .collect();
    assert_eq!(calls.len(), 26);
    check_all(&calls, 8);
}

#[test]
fn bls_full_geth_multiexps_in_the_guest() {
    let Ok(dir) = std::env::var("GETH_MULTIEXP_DIR") else {
        println!("GETH GUEST MULTIEXP: skipped (GETH_MULTIEXP_DIR unset)");
        return;
    };
    for (path, address, sha, count) in [
        (
            "blsG1MultiExp.json",
            0x0c,
            "b2603f681b9695e6ceb3cc7562c3c922b6db709882c26e84050774c0db7ce33a",
            154,
        ),
        (
            "blsG2MultiExp.json",
            0x0e,
            "f9b3fabe719b89883be935d7482805ac1fe734419e5ec77707dc262b0fdad926",
            153,
        ),
    ] {
        let json = std::fs::read(format!("{dir}/{path}")).unwrap();
        assert_eq!(format!("{:x}", Sha256::digest(&json)), sha, "{path}");
        let calls = json_vector_calls(path, address, &json);
        assert_eq!(calls.len(), count, "{path}");
        let cycles = check_all(&calls, 1);
        println!("GETH GUEST MULTIEXP: {path}, {count} vectors, {cycles} cycles");
    }
}

/// ★ The guest cycles of one call of each BLS12-381 precompile, on vectors: an
/// addition of two subgroup points, one-pair MSMs (a random scalar), MSMs at the
/// discount table's sizes, pairings of one to three pairs, and both maps.
#[test]
fn bls_cycles_a_call() {
    let named = |path: &str, address: u8, name: &str| {
        json_calls(path, address)
            .into_iter()
            .find(|c| c.name.ends_with(&format!(": {name}")))
            .unwrap_or_else(|| panic!("{path}: {name}"))
    };
    let mut calls = vec![
        named("eip-2537/add_G1_bls.json.gz", 0x0b, "bls_g1add_g1+p1"),
        named("eip-2537/add_G2_bls.json.gz", 0x0d, "bls_g2add_g2+p2"),
        named("eip-2537/mul_G1_bls.json.gz", 0x0c, "bls_g1mul_random*p1"),
        named("eip-2537/mul_G2_bls.json.gz", 0x0e, "bls_g2mul_random*p2"),
        named(
            "eip-2537/pairing_check_bls.json.gz",
            0x0f,
            "bls_pairing_non-degeneracy_e(P,Q)!= 1",
        ),
        named(
            "eip-2537/pairing_check_bls.json.gz",
            0x0f,
            "bls_pairing_e(aG1,bG2)=e(abG1,G2)",
        ),
        named(
            "eip-2537/pairing_check_bls.json.gz",
            0x0f,
            "bls_pairing_bilinearity_e(G1,G2)*e(P1,G2)*e(P1+G1,-G2)=1",
        ),
        named(
            "eip-2537/map_fp_to_G1_bls.json.gz",
            0x10,
            "bls_g1map_616263",
        ),
        named(
            "eip-2537/map_fp2_to_G2_bls.json.gz",
            0x11,
            "bls_g2map_616263",
        ),
    ];
    // Random multi-pair MSMs (go-ethereum's): 16 and 25 random pairs, 64 and 128; and
    // pairings of 2 and 10 pairs.
    for (path, address, name) in [
        (
            "go-ethereum/blsG1MultiExp-subset.json.gz",
            0x0c,
            "matter_g1_multiexp_0",
        ),
        (
            "go-ethereum/blsG1MultiExp-subset.json.gz",
            0x0c,
            "bls_g1multiexp_larger",
        ),
        (
            "go-ethereum/blsG1MultiExp-subset.json.gz",
            0x0c,
            "g1msm-64-jwasinger",
        ),
        (
            "go-ethereum/blsG1MultiExp-subset.json.gz",
            0x0c,
            "g1msm-128-jwasinger",
        ),
        (
            "go-ethereum/blsG2MultiExp-subset.json.gz",
            0x0e,
            "matter_g2_multiexp_0",
        ),
        (
            "go-ethereum/blsG2MultiExp-subset.json.gz",
            0x0e,
            "bls_g2multiexp_larger",
        ),
        (
            "go-ethereum/blsG2MultiExp-subset.json.gz",
            0x0e,
            "g2msm-64-jwasinger",
        ),
        (
            "go-ethereum/blsG2MultiExp-subset.json.gz",
            0x0e,
            "g2msm-128-jwasinger",
        ),
        ("go-ethereum/blsPairing.json.gz", 0x0f, "matter_pairing_0"),
        (
            "go-ethereum/blsPairing.json.gz",
            0x0f,
            "bls_pairing_10paircheckstrue",
        ),
    ] {
        calls.push(named(path, address, name));
    }
    for k in [2, 4, 8, 16, 32, 64, 128] {
        calls.push(named(
            "eip-2537/msm_G1_bls.json.gz",
            0x0c,
            &format!("bls_g1msm_discount_table_{k}"),
        ));
        calls.push(named(
            "eip-2537/msm_G2_bls.json.gz",
            0x0e,
            &format!("bls_g2msm_discount_table_{k}"),
        ));
    }
    let mut four = named(
        "eip-2537/pairing_check_bls.json.gz",
        0x0f,
        "bls_pairing_e(aG1,bG2)=e(abG1,G2)",
    );
    four.input = four.input.repeat(2);
    four.name.push_str(" twice (four nonidentity pairs)");
    let Outcome::Success { gas, output } = &mut four.want else {
        panic!("successful identity product")
    };
    assert_eq!(output.last(), Some(&1));
    *gas = 37_700 + 4 * 32_600;
    calls.push(four);
    for call in &calls {
        let cycles = cycles_of(call);
        if let Outcome::Success { gas, .. } = call.want {
            let (underfunded, _) = run_with_gas(&[call], gas - 1);
            assert_eq!(
                underfunded,
                [Outcome::Halt],
                "{} with one less gas",
                call.name
            );
            println!(
                "PRECOMPILE CYCLES/GAS 0x{:02x} {}: {:.1}",
                call.address,
                call.name,
                cycles as f64 / gas as f64
            );
        }
    }
}

#[path = "common/bn254_cases.rs"]
mod bn254_cases;

#[test]
fn bn254_vectors_and_random_differential_in_the_guest() {
    let mut calls = Vec::new();
    for (addr, file) in [(6, "bn256Add"), (7, "bn256ScalarMul"), (8, "bn256Pairing")] {
        calls.extend(json_calls(&format!("go-ethereum/{file}.json.gz"), addr));
    }
    let file = "execution-specs/bn254.json.gz";
    let mut data = Vec::new();
    flate2::read::GzDecoder::new(std::fs::File::open(format!("{TESTDATA}/{file}")).unwrap())
        .read_to_end(&mut data)
        .unwrap();
    let rows: Vec<serde_json::Value> = serde_json::from_slice(&data).unwrap();
    for row in rows {
        let call = json_call(file, row["Address"].as_u64().unwrap() as u8, &row);
        if let Some(gas) = row["StartGas"].as_u64() {
            let (out, _) = run_with_gas(&[&call], gas);
            assert_eq!(out, [call.want], "{}", call.name);
        } else {
            calls.push(call);
        }
    }
    for (i, (address, input, expected)) in bn254_cases::random_cases().into_iter().enumerate() {
        let want = expected.map_or(Outcome::Halt, |output| Outcome::Success {
            output,
            gas: bn254_cases::gas(address, input.len()),
        });
        calls.push(Call {
            name: format!("bn254 random {i}"),
            address,
            input,
            want,
        });
    }
    check_all(&calls, 8);
}

/// Also guards against a stale software-only ELF passing all answer comparisons.
#[test]
fn bn254_costs_in_the_guest() {
    use executor::fp381::{FP2_254_SYSCALL_NUMBER, FP254_SYSCALL_NUMBER};
    let (_, empty) = run(&[]);
    for (address, file, name, repeat) in [
        (6, "bn256Add", "chfast2", 1),
        (7, "bn256ScalarMul", "chfast2", 1),
        (8, "bn256Pairing", "one_point", 1),
        (8, "bn256Pairing", "jeff1", 1),
        (8, "bn256Pairing", "jeff1", 2),
    ] {
        let mut call = json_calls(&format!("go-ethereum/{file}.json.gz"), address)
            .into_iter()
            .find(|v| v.name.ends_with(&format!(": {name}")))
            .unwrap();
        if repeat == 2 {
            call.input = call.input.repeat(repeat);
            let Outcome::Success { gas, output } = &mut call.want else {
                panic!("successful vector")
            };
            assert_eq!(output.last(), Some(&1));
            *gas = bn254_cases::gas(address, call.input.len());
        }
        let (got, total, [fp, fp2]) = run_guest(
            &[&call],
            START_GAS,
            Some([FP254_SYSCALL_NUMBER, FP2_254_SYSCALL_NUMBER]),
        );
        // ecMul is one bn254 multiplication call.
        let (_, _, [mul, _]) = run_guest(
            &[&call],
            START_GAS,
            Some([
                executor::bn254::BN254_SYSCALL_NUMBER,
                FP2_254_SYSCALL_NUMBER,
            ]),
        );
        assert_eq!(mul, usize::from(address == 7), "{file} {name}");
        assert_eq!(got, [call.want]);
        assert!(fp > 0);
        assert_eq!(fp2 > 0, address == 8);
        println!(
            "BN254 {file} {name} x{repeat} cycles={} FP254={fp} FP2_254={fp2} BN254 MUL={mul}",
            total - empty
        );
    }
}

/// Compare generated guest calls against native blst. Random maps supply fresh
/// subgroup points for ADD, MSM and pairing, so inputs get past validation.
#[test]
fn bls_random_differential_in_the_guest() {
    use ethrex_crypto::{Crypto, NativeCrypto};
    fn padded(raw: &[u8]) -> Vec<u8> {
        raw.chunks_exact(48)
            .flat_map(|c| [&[0u8; 16][..], c].concat())
            .collect()
    }
    let mut calls = Vec::new();
    for seed in 0u8..12 {
        let field = |i: u8| {
            let mut out = [0u8; 48];
            out[..32].copy_from_slice(&Sha256::digest([seed, i, 0]));
            out[32..].copy_from_slice(&Sha256::digest([seed, i, 1])[..16]);
            out[0] &= 15;
            out
        };
        let make_g1 = |i| NativeCrypto.bls12_381_fp_to_g1(&field(i)).unwrap();
        let make_g2 = |i| {
            NativeCrypto
                .bls12_381_fp2_to_g2((field(i), field(i + 1)))
                .unwrap()
        };
        let p = make_g1(0);
        let q = make_g2(1);
        let p2 = make_g1(3);
        let q2 = make_g2(4);
        let g1 = |p: &[u8; 96]| (p[..48].try_into().unwrap(), p[48..].try_into().unwrap());
        let g2 = |p: &[u8; 192]| {
            (
                p[..48].try_into().unwrap(),
                p[48..96].try_into().unwrap(),
                p[96..144].try_into().unwrap(),
                p[144..].try_into().unwrap(),
            )
        };
        let scalar: [u8; 32] = Sha256::digest([seed, 6]).into();
        let mut push = |address, input, gas, output| {
            calls.push(Call {
                name: format!("blst differential {seed}/{address}"),
                address,
                input,
                want: Outcome::Success { gas, output },
            })
        };
        push(0x10, padded(&field(0)), 5500, padded(&p));
        push(
            0x11,
            [padded(&field(1)), padded(&field(2))].concat(),
            23800,
            padded(&q),
        );
        push(
            0x0b,
            [padded(&p), padded(&p2)].concat(),
            375,
            padded(&NativeCrypto.bls12_381_g1_add(g1(&p), g1(&p2)).unwrap()),
        );
        push(
            0x0d,
            [padded(&q), padded(&q2)].concat(),
            600,
            padded(&NativeCrypto.bls12_381_g2_add(g2(&q), g2(&q2)).unwrap()),
        );
        push(
            0x0c,
            [padded(&p), scalar.to_vec()].concat(),
            12000,
            padded(&NativeCrypto.bls12_381_g1_msm(&[(g1(&p), scalar)]).unwrap()),
        );
        push(
            0x0e,
            [padded(&q), scalar.to_vec()].concat(),
            22500,
            padded(&NativeCrypto.bls12_381_g2_msm(&[(g2(&q), scalar)]).unwrap()),
        );
        let mut boolean = vec![0; 32];
        boolean[31] = NativeCrypto
            .bls12_381_pairing_check(&[(g1(&p), g2(&q))])
            .unwrap()
            .into();
        push(0x0f, [padded(&p), padded(&q)].concat(), 70300, boolean);
    }
    use executor::fp381::{FP2_381_SYSCALL_NUMBER, FP381_SYSCALL_NUMBER};
    // A stale software-only ELF also passes output comparisons. Check actual
    // ECALL instructions individually for the first generated input per kind.
    for call in &calls[..7] {
        let (out, _, [base, extension]) = run_guest(
            &[call],
            START_GAS,
            Some([FP381_SYSCALL_NUMBER, FP2_381_SYSCALL_NUMBER]),
        );
        assert_eq!(out, std::slice::from_ref(&call.want), "{}", call.name);
        assert!(base + extension > 0, "{}", call.name);
        assert_eq!(
            extension != 0,
            matches!(call.address, 0x0d..=0x0f | 0x11),
            "{}",
            call.name
        );
    }
    check_all(&calls[7..], 7);
}

/// One successful call's field calls in the guest: its gas and its calls of
/// the two kinds `numbers` name, the outcome checked against the call's.
fn field_counts(call: &Call, numbers: [u64; 2]) -> (u64, [usize; 2]) {
    let Outcome::Success { gas, .. } = call.want else {
        panic!("{}: a successful call", call.name)
    };
    let (got, _, counts) = run_guest(&[call], START_GAS, Some(numbers));
    assert_eq!(got, std::slice::from_ref(&call.want), "{}", call.name);
    (gas, counts)
}

/// `call` with its input repeated `times` times (a pairing of `times` copies
/// of its pairs, whose product is the same 1 when the call's is), its gas
/// set by `gas` of the new input's length.
fn repeated(call: &Call, times: usize, gas: impl Fn(usize) -> u64) -> Call {
    let Outcome::Success { output, .. } = &call.want else {
        panic!("{}: a successful call", call.name)
    };
    assert_eq!(output.last(), Some(&1), "{}: a true product", call.name);
    let input = call.input.repeat(times);
    Call {
        name: format!("{} x{times}", call.name),
        address: call.address,
        want: Outcome::Success {
            output: output.clone(),
            gas: gas(input.len()),
        },
        input,
    }
}

/// ★ The call tables' caps against the field calls a precompile makes a gas:
/// for each field kind, the most rows a gas any measured call makes (every
/// successful bn254 vector of geth's, the KZG spec's valid proofs, EIP-2537's
/// additions and maps, MSMs of 1 to 128 pairs, pairings of 1 to 10 pairs),
/// and for the pairings the rows a gas of more pairs (a call of a vector's
/// pairs twice against once), so a pairing of any length is covered. A block
/// of 60 M gas spent on the worst of them alone, the CALL and transaction gas
/// left out (so an upper bound), fits each kind's 128 tables of 2^18 rows.
/// The previous four-bit BN254 guest needed 3,296 FP254 rows for an all-ones
/// scalar, or 0.549 rows per gas. A 60 M gas block with four 15 M gas
/// transactions made 32,103,040 rows (123 tables) with that guest.
/// Prints a `FIELD ROWS/GAS` line a precompile and kind, and one a kind.
/// MSMs above 128 pairs pay the largest discount, as at 128, while their rows
/// a pair do not grow (a model, not measured here).
#[test]
fn field_calls_at_60m_gas_fit_the_caps() {
    use executor::fp381::{
        FP2_254_SYSCALL_NUMBER, FP2_381_SYSCALL_NUMBER, FP254_SYSCALL_NUMBER, FP381_SYSCALL_NUMBER,
    };
    const KINDS: [&str; 4] = ["FP381", "FP2_381", "FP254", "FP2_254"];
    const BLS: [u64; 2] = [FP381_SYSCALL_NUMBER, FP2_381_SYSCALL_NUMBER];
    const BN: [u64; 2] = [FP254_SYSCALL_NUMBER, FP2_254_SYSCALL_NUMBER];
    let mut worst: [(f64, String); 4] = Default::default();
    // The same a precompile (its address) and kind.
    let mut by_address = std::collections::BTreeMap::<(u8, usize), (f64, String)>::new();
    let mut note = |address: u8, offset: usize, name: &str, gas: u64, counts: [usize; 2]| {
        for (i, &rows) in counts.iter().enumerate() {
            let per_gas = rows as f64 / gas as f64;
            let what = format!("{name} ({rows} rows, {gas} gas)");
            if per_gas > worst[offset + i].0 {
                worst[offset + i] = (per_gas, what.clone());
            }
            let entry = by_address.entry((address, offset + i)).or_default();
            if per_gas > entry.0 {
                *entry = (per_gas, what);
            }
        }
    };
    let successful = |calls: Vec<Call>| -> Vec<Call> {
        calls
            .into_iter()
            .filter(|c| matches!(c.want, Outcome::Success { .. }))
            .collect()
    };

    // bn254: every successful vector, and each true pairing's pairs again.
    for (address, file) in [(6, "bn256Add"), (7, "bn256ScalarMul"), (8, "bn256Pairing")] {
        for call in successful(json_calls(&format!("go-ethereum/{file}.json.gz"), address)) {
            let (gas, counts) = field_counts(&call, BN);
            note(address, 2, &call.name, gas, counts);
            if address == 8 && !call.input.is_empty() {
                let Outcome::Success { output, .. } = &call.want else {
                    unreachable!()
                };
                if output.last() == Some(&1) {
                    let twice = repeated(&call, 2, |len| 45_000 + 34_000 * (len / 192) as u64);
                    let (gas2, counts2) = field_counts(&twice, BN);
                    note(
                        address,
                        2,
                        &format!("{}: its pairs again", call.name),
                        gas2 - gas,
                        [counts2[0] - counts[0], counts2[1] - counts[1]],
                    );
                }
            }
        }
    }

    // KZG point evaluation: the valid spec proofs.
    for call in successful(kzg_spec_calls()) {
        let (gas, counts) = field_counts(&call, BLS);
        note(0x0a, 0, &call.name, gas, counts);
    }

    // EIP-2537: additions and maps whole; MSMs at the discount table's sizes;
    // pairings of 1 to 10 pairs, and each true one's pairs again.
    let mut bls = Vec::new();
    for (path, address) in [
        ("eip-2537/add_G1_bls.json.gz", 0x0b),
        ("eip-2537/add_G2_bls.json.gz", 0x0d),
        ("eip-2537/map_fp_to_G1_bls.json.gz", 0x10),
        ("eip-2537/map_fp2_to_G2_bls.json.gz", 0x11),
        ("eip-2537/mul_G1_bls.json.gz", 0x0c),
        ("eip-2537/mul_G2_bls.json.gz", 0x0e),
        ("eip-2537/pairing_check_bls.json.gz", 0x0f),
    ] {
        bls.extend(successful(json_calls(path, address)));
    }
    for k in [2, 4, 8, 16, 32, 64, 128] {
        for (path, address, g) in [
            ("eip-2537/msm_G1_bls.json.gz", 0x0c, "g1"),
            ("eip-2537/msm_G2_bls.json.gz", 0x0e, "g2"),
        ] {
            let name = format!(": bls_{g}msm_discount_table_{k}");
            bls.extend(
                json_calls(path, address)
                    .into_iter()
                    .filter(|c| c.name.ends_with(&name)),
            );
        }
    }
    bls.extend(
        json_calls("go-ethereum/blsPairing.json.gz", 0x0f)
            .into_iter()
            .filter(|c| c.name.ends_with(": bls_pairing_10paircheckstrue")),
    );
    for call in &bls {
        let (gas, counts) = field_counts(call, BLS);
        note(call.address, 0, &call.name, gas, counts);
        if let (0x0f, Outcome::Success { output, .. }) = (call.address, &call.want)
            && output.last() == Some(&1)
            && !call.input.is_empty()
        {
            let twice = repeated(call, 2, |len| 37_700 + 32_600 * (len / 384) as u64);
            let (gas2, counts2) = field_counts(&twice, BLS);
            note(
                call.address,
                0,
                &format!("{}: its pairs again", call.name),
                gas2 - gas,
                [counts2[0] - counts[0], counts2[1] - counts[1]],
            );
        }
    }

    for ((address, kind), (per_gas, by)) in &by_address {
        println!(
            "FIELD ROWS/GAS 0x{address:02x} {}: {per_gas:.4} by {by}; at 60 M gas {:.0} rows",
            KINDS[*kind],
            per_gas * 60e6
        );
    }
    let cap = (128u64 << 18) as f64;
    for (kind, (per_gas, by)) in KINDS.iter().zip(&worst) {
        let rows = per_gas * 60e6;
        let tables = (rows / (1u64 << 18) as f64).ceil();
        println!(
            "FIELD ROWS/GAS {kind}: {per_gas:.4} by {by}; at 60 M gas {rows:.0} rows, \
             {tables} tables of 128"
        );
        assert!(*per_gas > 0.0, "{kind}: measured");
        assert!(
            rows <= cap,
            "{kind}: {rows:.0} rows at 60 M gas over the cap"
        );
    }
}

#[path = "common/precompile_call.rs"]
mod precompile_call;
#[path = "common/repeated_g2.rs"]
mod repeated_g2;

fn repeated_g2_in_guest(curve: repeated_g2::Curve, fields: [u64; 2]) {
    let address = curve.address();
    let native_call = |input: Vec<u8>, name: String| {
        let want = match precompile_call::call(address, &input, &ethrex_crypto::NativeCrypto) {
            precompile_call::Outcome::Success { output, gas } => {
                assert_eq!(gas, curve.gas(input.len()), "{name}");
                Outcome::Success { output, gas }
            }
            precompile_call::Outcome::Halt => Outcome::Halt,
            other => panic!("{name}: {other:?}"),
        };
        Call {
            name,
            address,
            input,
            want,
        }
    };
    let calls: Vec<_> = repeated_g2::cases(curve, 64)
        .into_iter()
        .enumerate()
        .map(|(i, input)| native_call(input, format!("{curve:?} repeated G2 {i}")))
        .collect();
    check_all(&calls, 4);

    let [adjacent, separate] = repeated_g2::adjacency(curve)
        .map(|input| native_call(input, format!("{curve:?} adjacency")));
    assert_eq!(adjacent.want, separate.want);
    let (gas, [_, merged]) = field_counts(&adjacent, fields);
    let (_, [_, unmerged]) = field_counts(&separate, fields);
    assert!(
        merged > 0 && unmerged > merged,
        "{curve:?}: {unmerged} vs {merged}"
    );
    assert_eq!(run_with_gas(&[&adjacent], gas - 1).0, [Outcome::Halt]);

    // Both bad inputs halt. The field-call counts tell which validation
    // actually ran before that halt, even on the guest's consensus-only ABI.
    let fingerprints = repeated_g2::error_order(curve).map(|(prefix, both)| {
        let [first, competing] = [prefix, both].map(|input| {
            let call = native_call(input, format!("{curve:?} first error"));
            assert_eq!(call.want, Outcome::Halt);
            let (out, _, counts) = run_guest(&[&call], START_GAS, Some(fields));
            assert_eq!(out, [Outcome::Halt]);
            counts
        });
        assert_eq!(first, competing);
        first
    });
    assert_ne!(fingerprints[0], fingerprints[1]);
}

#[test]
fn bn254_pairing_repeated_g2_differential_in_the_guest() {
    use executor::fp381::{FP2_254_SYSCALL_NUMBER, FP254_SYSCALL_NUMBER};
    repeated_g2_in_guest(
        repeated_g2::Curve::Bn254,
        [FP254_SYSCALL_NUMBER, FP2_254_SYSCALL_NUMBER],
    );
}

#[test]
fn bls_pairing_repeated_g2_differential_in_the_guest() {
    use executor::fp381::{FP2_381_SYSCALL_NUMBER, FP381_SYSCALL_NUMBER};
    repeated_g2_in_guest(
        repeated_g2::Curve::Bls,
        [FP381_SYSCALL_NUMBER, FP2_381_SYSCALL_NUMBER],
    );
}
