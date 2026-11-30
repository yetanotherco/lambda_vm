//! The precompile vector files of `testdata/` (provenance in its README), and a
//! precompile call through ethrex's levm with a chosen `Crypto`: the code the guest
//! runs, from the input-length checks and the padding to the gas and the output.

use std::io::Read;

use ethrex_common::types::Fork;
use ethrex_common::{Address, Bytes};
use ethrex_crypto::Crypto;
use ethrex_levm::errors::VMError;
use ethrex_levm::precompiles::execute_precompile;
use sha2::{Digest, Sha256};

/// The fork the vectors run under. Mainnet runs Osaka; the KZG and BLS12-381
/// precompiles and their gas are the same from Prague (Cancun for KZG) on.
pub const FORK: Fork = Fork::Osaka;

/// What a precompile call did, the way consensus sees it: the output and the gas
/// it charged, or an exceptional halt (the call fails and its gas is gone; which
/// error it was does not matter), or an internal error (the block aborts).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    Success { output: Vec<u8>, gas: u64 },
    Halt,
    Internal(String),
}

/// The precompile at `0x00…00<address>` on `input`, under [`FORK`].
pub fn call(address: u8, input: &[u8], crypto: &dyn Crypto) -> Outcome {
    call_with_gas(address, input, crypto, 1 << 40)
}

pub fn call_with_gas(address: u8, input: &[u8], crypto: &dyn Crypto, start_gas: u64) -> Outcome {
    let mut gas = start_gas;
    let mut bytes = [0u8; 20];
    bytes[19] = address;
    let result = execute_precompile(
        Address::from(bytes),
        &Bytes::copy_from_slice(input),
        &mut gas,
        FORK,
        None,
        crypto,
        None,
    );
    match result {
        Ok(output) => Outcome::Success {
            output: output.to_vec(),
            gas: start_gas - gas,
        },
        Err(VMError::ExceptionalHalt(_)) => Outcome::Halt,
        Err(error) => Outcome::Internal(format!("{error:?}")),
    }
}

/// One vector of a geth or EIP-2537 file: its input, and the output and gas a
/// success must give (`None`: the call must fail).
pub struct Vector {
    pub name: String,
    pub input: Vec<u8>,
    pub expected: Option<(Vec<u8>, u64)>,
}

impl Vector {
    /// The outcome the vector asks for.
    pub fn outcome(&self) -> Outcome {
        match &self.expected {
            Some((output, gas)) => Outcome::Success {
                output: output.clone(),
                gas: *gas,
            },
            None => Outcome::Halt,
        }
    }
}

/// A vector file: its path under `testdata/`, the precompile it is for, and the
/// sha256 of its upstream file when it is that file byte for byte.
pub struct VectorFile {
    pub path: &'static str,
    pub address: u8,
    pub upstream_sha256: Option<&'static str>,
    gz: &'static [u8],
}

macro_rules! vector_file {
    ($path:literal, $address:literal, $sha:expr) => {
        VectorFile {
            path: $path,
            address: $address,
            upstream_sha256: $sha,
            gz: include_bytes!(concat!("../../testdata/", $path)),
        }
    };
}

/// Every BLS12-381 and point-evaluation vector file in `testdata/`.
pub const FILES: &[VectorFile] = &[
    // EIP-2537 (github.com/ethereum/EIPs b747d44e, assets/eip-2537/).
    vector_file!(
        "eip-2537/add_G1_bls.json.gz",
        0x0b,
        Some("224b9b22ddf72efb0cd9c8ffb6cd742d68af7b062e592e8b8a5378a22d6f9d02")
    ),
    vector_file!(
        "eip-2537/fail-add_G1_bls.json.gz",
        0x0b,
        Some("92a85348a2c172d6e12ce858566febdc9f8794f542b2a18826fa3f7170a62bfd")
    ),
    vector_file!(
        "eip-2537/mul_G1_bls.json.gz",
        0x0c,
        Some("86014a86e1b5404c99ce24ec2adb6c60e7d28b02eea25bb6526ab57033bd4fdb")
    ),
    vector_file!(
        "eip-2537/fail-mul_G1_bls.json.gz",
        0x0c,
        Some("724d7cac4158bc2ba1f5ee9ae4334ab79986c0673acfbdb614bac006a501d227")
    ),
    vector_file!(
        "eip-2537/msm_G1_bls.json.gz",
        0x0c,
        Some("9473ca855509a10238388355093e092fab46d80753e72a64b8c1accba8364f65")
    ),
    vector_file!(
        "eip-2537/fail-msm_G1_bls.json.gz",
        0x0c,
        Some("5ee5d24419ac8ee472502218b50e61cbb3a089734e5026934997f797448f7564")
    ),
    vector_file!(
        "eip-2537/add_G2_bls.json.gz",
        0x0d,
        Some("c4e5efd1d487ccb11aa171e44b40d20228cd6e251a83d967d30cdd0f45c06bf7")
    ),
    vector_file!(
        "eip-2537/fail-add_G2_bls.json.gz",
        0x0d,
        Some("e7ee1a0d2e67febb0da69310bf0cdd3f3b07cbe55fcf5045852e1025d98ac976")
    ),
    vector_file!(
        "eip-2537/mul_G2_bls.json.gz",
        0x0e,
        Some("7374aad7f1a9241f8c9f4cc6f71accef08e8212ff3269e6c9c01d7c3b04bcbb2")
    ),
    vector_file!(
        "eip-2537/fail-mul_G2_bls.json.gz",
        0x0e,
        Some("dbd724c6ba7ba655152df907951871ac652af5114905546e11ee394e40d9eb34")
    ),
    vector_file!(
        "eip-2537/msm_G2_bls.json.gz",
        0x0e,
        Some("198411e8e72830245866ad94e2f743fa2499ffb928ca7c2bd10a18ed842368ef")
    ),
    vector_file!(
        "eip-2537/fail-msm_G2_bls.json.gz",
        0x0e,
        Some("19537c408ed23e28c6353be570d6af6d4f351d3837efcffca7d16aa5a70d5011")
    ),
    vector_file!(
        "eip-2537/pairing_check_bls.json.gz",
        0x0f,
        Some("23c8ac73c4ff6c0f5078ac09298b301ea3fa051b59be1406f19145b3722f69b1")
    ),
    vector_file!(
        "eip-2537/fail-pairing_check_bls.json.gz",
        0x0f,
        Some("3480ea2a775096e71a099304ec62c529359e59b2ceaa2922c57ac4bfe8c804db")
    ),
    vector_file!(
        "eip-2537/map_fp_to_G1_bls.json.gz",
        0x10,
        Some("5b1c43fe67fe15feb9e748014b0357eea15d96b329cd6d7062ee81ff75624421")
    ),
    vector_file!(
        "eip-2537/fail-map_fp_to_G1_bls.json.gz",
        0x10,
        Some("9e419540a6cfa28ba90f011394cf84e8de9365e658ab8d2c0d580cdc09bc47b5")
    ),
    vector_file!(
        "eip-2537/map_fp2_to_G2_bls.json.gz",
        0x11,
        Some("c24c933038f7c0fdac2787d56ced7b97a02350f1501f0897eb5deb09bf30870c")
    ),
    vector_file!(
        "eip-2537/fail-map_fp2_to_G2_bls.json.gz",
        0x11,
        Some("7e7bbafb52d0cb7da3bf07c29e5396f9384980be3a700279901b6104a5c9422d")
    ),
    // go-ethereum (6fe8b63d, core/vm/testdata/precompiles/).
    vector_file!(
        "go-ethereum/pointEvaluation.json.gz",
        0x0a,
        Some("e831a6e4b7c848ae012e75adfe7724caeb95e2ecb79af7e853e26ccdbe5cdc9d")
    ),
    vector_file!(
        "go-ethereum/blsG1Add.json.gz",
        0x0b,
        Some("5422535e26e76c5ce11b463db4efb8031ced35e18062348a6a63bd392c555cac")
    ),
    vector_file!(
        "go-ethereum/fail-blsG1Add.json.gz",
        0x0b,
        Some("240555c02a269e381af81fc58cca0e4a36ef186938d8e994a56da0fd2f9a2ad1")
    ),
    vector_file!(
        "go-ethereum/blsG1Mul.json.gz",
        0x0c,
        Some("617b956de9b3bbbdda8c46d7702c2d82e2c93bc44c4986031875fc826a8e30d2")
    ),
    vector_file!(
        "go-ethereum/fail-blsG1Mul.json.gz",
        0x0c,
        Some("54328387084e0419884e06172053e876ac20efedb65a19ea736d778fde516c70")
    ),
    vector_file!("go-ethereum/blsG1MultiExp-subset.json.gz", 0x0c, None),
    vector_file!(
        "go-ethereum/fail-blsG1MultiExp.json.gz",
        0x0c,
        Some("68d9429031d410a16493dc13e0be795dd0ff603609dfc943f016c4b85438ce36")
    ),
    vector_file!(
        "go-ethereum/blsG2Add.json.gz",
        0x0d,
        Some("dda1457ba7e3d48dc48fc37f827c69d1a76e3b40652ddfb085db8e3914baf5a0")
    ),
    vector_file!(
        "go-ethereum/fail-blsG2Add.json.gz",
        0x0d,
        Some("a153b084e499c1c4a5ae86c9d09869d6398212e1816ce2d33011c4f6b3e374bd")
    ),
    vector_file!(
        "go-ethereum/blsG2Mul.json.gz",
        0x0e,
        Some("a7d52d2f6f9031dbce0a5af27b95ac81a500d3f35713b175b6e468c2a518099d")
    ),
    vector_file!(
        "go-ethereum/fail-blsG2Mul.json.gz",
        0x0e,
        Some("a75ba7cb25b8d13271e0b75e882d8fafe5995d7ca45e79dd14ae035a04d6ae60")
    ),
    vector_file!("go-ethereum/blsG2MultiExp-subset.json.gz", 0x0e, None),
    vector_file!(
        "go-ethereum/fail-blsG2MultiExp.json.gz",
        0x0e,
        Some("31a6f97c0993dd46da273cc8de4cbf39293cb4a49caae949f37ca97964930dbc")
    ),
    vector_file!(
        "go-ethereum/blsPairing.json.gz",
        0x0f,
        Some("163ca9fe1345bd310afe399350b008e2e649e2e0539caca5fb4e7281e1896f85")
    ),
    vector_file!(
        "go-ethereum/fail-blsPairing.json.gz",
        0x0f,
        Some("438333fb984ac7adef12bfad2d797f32d7c2480f8eaacf21bed16ae22453bf79")
    ),
    vector_file!(
        "go-ethereum/blsMapG1.json.gz",
        0x10,
        Some("0306496993880223cb3d56a718de6746dc3cfee77dae572b9ba30bbbc64d2b24")
    ),
    vector_file!(
        "go-ethereum/fail-blsMapG1.json.gz",
        0x10,
        Some("2dd3304500423bdf5aa1fa1d3886307f32b88b3cc913727d7ebc8adf0c0e8323")
    ),
    vector_file!(
        "go-ethereum/blsMapG2.json.gz",
        0x11,
        Some("8e3aa0a738693ef2b2eac2f12dfad9252642c30129bf8bfeab79dd59e7186700")
    ),
    vector_file!(
        "go-ethereum/fail-blsMapG2.json.gz",
        0x11,
        Some("101e4e994c1c265a8f49b1ea220f7ee9e9b208a63473fcd86a55a0d5e4a2bd37")
    ),
];

impl VectorFile {
    /// The file's JSON text.
    pub fn json(&self) -> Vec<u8> {
        let mut json = Vec::new();
        flate2::read::GzDecoder::new(self.gz)
            .read_to_end(&mut json)
            .unwrap_or_else(|e| panic!("{}: {e}", self.path));
        json
    }

    /// The file's vectors, in file order.
    pub fn vectors(&self) -> Vec<Vector> {
        parse_vectors(self.path, &self.json())
    }
}

/// The vectors of a geth / EIP-2537 JSON file: `Input`, `Name`, and either
/// `Expected` and `Gas` (success) or `ExpectedError` (failure).
pub fn parse_vectors(path: &str, json: &[u8]) -> Vec<Vector> {
    let cases: serde_json::Value =
        serde_json::from_slice(json).unwrap_or_else(|e| panic!("{path}: {e}"));
    let cases = cases
        .as_array()
        .unwrap_or_else(|| panic!("{path}: not a list"));
    cases.iter().map(|case| parse_vector(path, case)).collect()
}

pub fn parse_vector(path: &str, case: &serde_json::Value) -> Vector {
    let text = |key: &str| case.get(key).and_then(|v| v.as_str());
    let name = text("Name").unwrap_or_else(|| panic!("{path}: a case has no Name"));
    let input = unhex(text("Input").unwrap_or_else(|| panic!("{path}: {name}: no Input")));
    let expected = match (text("Expected"), text("ExpectedError")) {
        (Some(output), None) => {
            let gas = case
                .get("Gas")
                .and_then(|g| g.as_u64())
                .unwrap_or_else(|| panic!("{path}: {name}: no Gas"));
            Some((unhex(output), gas))
        }
        (None, Some(_)) => None,
        _ => panic!("{path}: {name}: neither or both of Expected and ExpectedError"),
    };
    Vector {
        name: name.to_string(),
        input,
        expected,
    }
}

/// Bytes from hex digits (an optional `0x` prefix).
pub fn unhex(hex: &str) -> Vec<u8> {
    let hex = hex.strip_prefix("0x").unwrap_or(hex);
    assert!(hex.len().is_multiple_of(2), "odd hex length");
    (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).expect("hex digit"))
        .collect()
}

/// sha256 of `bytes`, hex.
pub fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// A small deterministic generator for the random differential tests.
pub struct SplitMix(pub u64);

impl SplitMix {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn fill(&mut self, out: &mut [u8]) {
        for chunk in out.chunks_mut(8) {
            let word = self.next().to_le_bytes();
            chunk.copy_from_slice(&word[..chunk.len()]);
        }
    }

    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// ★ Each vector file is what the README says: the upstream file byte for byte
/// (its sha256), or a subset whose every case is well formed.
#[test]
fn vector_files_are_the_upstream_files() {
    for file in FILES {
        let json = file.json();
        if let Some(sha) = file.upstream_sha256 {
            assert_eq!(sha256_hex(&json), sha, "{}", file.path);
        }
        assert!(!file.vectors().is_empty(), "{}", file.path);
    }
}
