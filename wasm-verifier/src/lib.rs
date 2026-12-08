//! WebAssembly bindings for the Lambda VM block proof verifier.
//!
//! `verify_stark(proof_bytes, vk_bytes)` is the EthProofs entry point:
//!
//! - `proof_bytes`: the published proof file `cli prove` writes (an ordinary
//!   or a range archive, any compression profile).
//! - `vk_bytes`: what the verifier must trust about the program. Our verifier
//!   derives the recursion programs from the guest ELF and the proof's
//!   statement, so the ELF itself is part of the key. The key is a container:
//!   `b"LVMWVK01"`, the ELF's length (u32, little-endian), the ELF, then an
//!   optional `cli verifier-key` file (its prepared roots; without them the
//!   verifier commits the ELF's fixed columns itself, about half a second
//!   more). A bare ELF is accepted too (no prepared roots).
//!
//! The chain configuration hash comes from the public network table (mainnet,
//! hoodi, sepolia); other chains are refused.

use prover::lfm::last_level::ProofCompression;
use prover::lfm::levels_file::{BlockLevelsFile, MAX_PUBLISHED_BYTES};
use prover::lfm::verifier_key::VerifierKey;
use wasm_bindgen::prelude::*;

#[cfg(feature = "threads")]
pub use wasm_bindgen_rayon::init_thread_pool;

#[cfg(all(feature = "threads", target_arch = "wasm32"))]
mod alloc;

/// Diagnostics (threads build): whether the verifier's scoped spawns run on
/// the pool (default) or serially on the calling thread.
#[cfg(all(feature = "threads", target_arch = "wasm32"))]
#[wasm_bindgen]
pub fn set_pool_spawns(on: bool) {
    math::thread::set_pool_spawns(on);
}

/// Diagnostics (threads build): pool only the scopes opened at locations
/// containing one of these comma-separated words; empty pools every scope.
#[cfg(all(feature = "threads", target_arch = "wasm32"))]
#[wasm_bindgen]
pub fn set_pool_filter(words: &str) {
    let words: Vec<String> = words
        .split(',')
        .filter(|w| !w.is_empty())
        .map(String::from)
        .collect();
    math::thread::set_pool_filter((!words.is_empty()).then_some(words));
}

/// Diagnostics (threads build): the pooled scopes' locations and spawn counts.
#[cfg(all(feature = "threads", target_arch = "wasm32"))]
#[wasm_bindgen]
pub fn pool_sites() -> String {
    math::thread::pool_sites()
        .iter()
        .map(|(at, n)| format!("{at} x{n}"))
        .collect::<Vec<_>>()
        .join("; ")
}

#[cfg(all(
    feature = "threads",
    target_arch = "wasm32",
    not(feature = "std-alloc")
))]
#[global_allocator]
static GLOBAL: alloc::ShardedDlmalloc = alloc::ShardedDlmalloc;

const VK_MAGIC: &[u8; 8] = b"LVMWVK01";
const ELF_MAGIC: &[u8; 4] = b"\x7fELF";

/// Installs the panic hook (messages reach the console). EthProofs' loader
/// calls `main()` once after the import.
#[wasm_bindgen]
pub fn main() {
    console_error_panic_hook::set_once();
}

/// The trusted program: the guest ELF and, optionally, its verifier key.
struct Trusted<'a> {
    elf: &'a [u8],
    key: Option<VerifierKey>,
}

fn parse_vk(vk: &[u8]) -> Result<Trusted<'_>, String> {
    if vk.starts_with(ELF_MAGIC) {
        return Ok(Trusted { elf: vk, key: None });
    }
    let rest = vk
        .strip_prefix(VK_MAGIC.as_slice())
        .ok_or("vk must start with LVMWVK01 or be a guest ELF")?;
    let len: [u8; 4] = rest
        .get(..4)
        .ok_or("vk too short")?
        .try_into()
        .expect("four bytes");
    let len = u32::from_le_bytes(len) as usize;
    let elf = rest.get(4..4 + len).ok_or("vk shorter than its ELF")?;
    let key_bytes = &rest[4 + len..];
    let key = if key_bytes.is_empty() {
        None
    } else {
        Some(VerifierKey::from_bytes(key_bytes).map_err(|e| format!("verifier key: {e}"))?)
    };
    Ok(Trusted { elf, key })
}

/// The verdict and what the proof states.
struct Verdict {
    compression: ProofCompression,
    range: bool,
    output: Result<executor::ethrex_output::EthrexOutput, String>,
    public_output: Vec<u8>,
}

fn verify(proof: &[u8], trusted: &Trusted<'_>) -> Result<Verdict, String> {
    if proof.len() > MAX_PUBLISHED_BYTES {
        return Err(format!(
            "the block proof exceeds {MAX_PUBLISHED_BYTES} bytes"
        ));
    }
    let range = BlockLevelsFile::is_range_published(proof);
    let (compression, file) = if range {
        BlockLevelsFile::from_range_published(proof, None)?
    } else {
        BlockLevelsFile::from_published(proof, None)?
    };
    let output = match &trusted.key {
        Some(key) => key.verify_ethrex(trusted.elf, &file, compression, range, None),
        None if range => file.verify_range_compression_ethrex(trusted.elf, compression, None),
        None => file.verify_compression_ethrex(trusted.elf, compression, None),
    };
    Ok(Verdict {
        compression,
        range,
        output,
        public_output: file.statement.public_output.clone(),
    })
}

/// Verify a block proof against the trusted program `vk_bytes`. Returns
/// `true` when the proof is accepted, `false` when it is refused; throws on
/// a malformed key or proof file.
#[wasm_bindgen]
pub fn verify_stark(proof_bytes: &[u8], vk_bytes: &[u8]) -> Result<bool, JsValue> {
    console_error_panic_hook::set_once();
    let trusted = parse_vk(vk_bytes).map_err(|e| JsValue::from_str(&e))?;
    let verdict = verify(proof_bytes, &trusted).map_err(|e| JsValue::from_str(&e))?;
    Ok(verdict.output.is_ok())
}

/// [`verify_stark`] with a report: a JSON object with `valid`, `error`,
/// `compression`, `range`, the stated public output and, when accepted, the
/// ethrex output's fields. `steps` holds the verifier's step timings.
#[wasm_bindgen]
pub fn verify_stark_report(proof_bytes: &[u8], vk_bytes: &[u8]) -> Result<String, JsValue> {
    console_error_panic_hook::set_once();
    let trusted = parse_vk(vk_bytes).map_err(|e| JsValue::from_str(&e))?;
    let (verdict, stamps) = prover::lfm::verify_stamps::record(|| verify(proof_bytes, &trusted));
    let verdict = verdict.map_err(|e| JsValue::from_str(&e))?;
    let mut json = String::from("{");
    json += &format!("\"valid\":{}", verdict.output.is_ok());
    json += &format!(",\"compression\":{}", verdict.compression.code());
    json += &format!(",\"range\":{}", verdict.range);
    json += &format!(",\"keyed\":{}", trusted.key.is_some());
    json += &format!(",\"public_output\":\"{}\"", hex(&verdict.public_output));
    match &verdict.output {
        Ok(out) => {
            json += &format!(",\"chain_id\":{}", out.chain_id);
            json += &format!(",\"chain_config_hash\":\"{}\"", out.chain_config_hash);
            json += &format!(
                ",\"initial_state_hash\":\"{}\"",
                hex(&out.initial_state_hash)
            );
            json += &format!(",\"final_state_hash\":\"{}\"", hex(&out.final_state_hash));
            json += &format!(",\"last_block_hash\":\"{}\"", hex(&out.last_block_hash));
        }
        Err(e) => json += &format!(",\"error\":{}", json_str(e)),
    }
    json += ",\"steps\":[";
    for (i, s) in stamps.iter().enumerate() {
        if i > 0 {
            json += ",";
        }
        json += &format!("[{},{:.4}]", json_str(&s.step), s.secs);
    }
    json += "]}";
    Ok(json)
}

/// Build `vk_bytes` from the guest ELF: the container with the ELF and its
/// verifier key (the prepared roots the verifier would otherwise commit on
/// every proof). Same key as `cli verifier-key <elf>`.
#[wasm_bindgen]
pub fn make_vk(elf_bytes: &[u8]) -> Result<Vec<u8>, JsValue> {
    console_error_panic_hook::set_once();
    if !elf_bytes.starts_with(ELF_MAGIC) {
        return Err(JsValue::from_str("not an ELF"));
    }
    let key = VerifierKey::from_elf(elf_bytes).map_err(|e| JsValue::from_str(&e))?;
    Ok(vk_container(elf_bytes, &key.to_bytes()))
}

/// Build `vk_bytes` from the guest ELF and a `cli verifier-key` file.
#[wasm_bindgen]
pub fn make_vk_with_key(elf_bytes: &[u8], key_bytes: &[u8]) -> Result<Vec<u8>, JsValue> {
    VerifierKey::from_bytes(key_bytes).map_err(|e| JsValue::from_str(&e))?;
    Ok(vk_container(elf_bytes, key_bytes))
}

/// The BLAKE3 of the guest ELF inside `vk_bytes` (the program identity).
#[wasm_bindgen]
pub fn vk_elf_blake3(vk_bytes: &[u8]) -> Result<String, JsValue> {
    let trusted = parse_vk(vk_bytes).map_err(|e| JsValue::from_str(&e))?;
    Ok(blake3::hash(trusted.elf).to_hex().to_string())
}

fn vk_container(elf: &[u8], key: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + elf.len() + key.len());
    out.extend_from_slice(VK_MAGIC);
    out.extend_from_slice(&(elf.len() as u32).to_le_bytes());
    out.extend_from_slice(elf);
    out.extend_from_slice(key);
    out
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn json_str(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out += "\\\"",
            '\\' => out += "\\\\",
            c if (c as u32) < 0x20 => out += &format!("\\u{:04x}", c as u32),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}
