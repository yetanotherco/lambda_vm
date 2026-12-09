//! The precompile corpus schema both runners read: the host provider's tests
//! (`crypto/ethrex-crypto/src/tests/vectors.rs`) and the guest's
//! (`tests/kzg_bls.rs`), each through its own `#[path]` module. A geth /
//! EIP-2537 JSON case is `Name`, `Input`, and exactly one of `Expected` (with
//! `Gas`) and `ExpectedError`; a malformed case panics naming the file and the
//! case.

/// One vector of a geth or EIP-2537 file: its input, and the output and gas a
/// success must give (`None`: the call must fail).
pub struct Vector {
    pub name: String,
    pub input: Vec<u8>,
    pub expected: Option<(Vec<u8>, u64)>,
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
