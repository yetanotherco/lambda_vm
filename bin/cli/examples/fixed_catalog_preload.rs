//! Linux benchmark for an authenticated catalog. Pass ELF, pinned hex root, path directory,
//! proof for the first entry, then one or more INDEX=ENTRY arguments.
//! Build with `blake2b-320,ext4,security-160,route2-160`.

prover::require_production_build!();

#[cfg(feature = "route2-160")]
#[path = "../src/proof_process.rs"]
mod proof_process;

#[cfg(feature = "route2-160")]
fn memory(stage: &str) {
    let status = std::fs::read_to_string("/proc/self/status").expect("Linux process status");
    let stats = prover::alloc_purge::stats().expect("jemalloc statistics");
    let rss = status
        .lines()
        .find(|line| line.starts_with("VmRSS:"))
        .unwrap();
    let hwm = status
        .lines()
        .find(|line| line.starts_with("VmHWM:"))
        .unwrap();
    println!(
        "MEM {stage} | {rss} | {hwm} | allocated {} B | active {} B | allocator resident {} B",
        stats.allocated, stats.active, stats.resident
    );
}

#[cfg(feature = "route2-160")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::fs::{self, File};
    use std::hint::black_box;
    use std::io::Read;
    use std::path::Path;
    use std::time::Instant;

    use prover::lfm::levels_file::MAX_PUBLISHED_BYTES;
    use prover::lfm::route2_fixed::{
        LoadedFixedKey, fixed_entry_compression, read_fixed_key_file, time_fixed_verify,
    };
    use prover::lfm::route2_key_catalog::{authenticate_entry, read_path};

    let args: Vec<String> = std::env::args().skip(1).collect();
    let [elf_path, root_hex, path_dir, proof_path, entries @ ..] = args.as_slice() else {
        return Err("usage: fixed_catalog_preload ELF ROOT PATH_DIR PROOF INDEX=ENTRY ...".into());
    };
    if entries.is_empty()
        || root_hex.len() != 80
        || !root_hex.bytes().all(|byte| byte.is_ascii_hexdigit())
    {
        return Err("provide an 80-digit root and at least one INDEX=ENTRY".into());
    }
    let mut root = [0; 40];
    for (byte, pair) in root.iter_mut().zip(root_hex.as_bytes().chunks_exact(2)) {
        *byte = u8::from_str_radix(std::str::from_utf8(pair)?, 16)?;
    }

    prover::alloc_purge::install(proof_process::allocator::HOOKS);
    for line in proof_process::posture_lines() {
        println!("{line}");
    }
    let elf = fs::read(elf_path)?;
    memory("before preload");

    let mut keys = Vec::with_capacity(entries.len());
    let mut timings = Vec::with_capacity(entries.len());
    let start = Instant::now();
    for entry in entries {
        let (index, filename) = entry.split_once('=').ok_or("expected INDEX=ENTRY")?;
        let index: usize = index.parse()?;
        let bytes = read_fixed_key_file(Path::new(filename))?;
        let path = read_path(&Path::new(path_dir).join(format!("{index}.r2cp")))?;
        authenticate_entry(&root, &bytes, &path)?;
        let compression = fixed_entry_compression(&bytes)?;
        let load = Instant::now();
        let key = LoadedFixedKey::load(&bytes, &elf, compression)?;
        let seconds = load.elapsed().as_secs_f64();
        if !key.keyed() {
            return Err(format!("entry {index} took the derived path").into());
        }
        timings.push((index, seconds));
        keys.push(key);
    }
    let elapsed = start.elapsed().as_secs_f64();
    memory("after preload");
    println!("PRELOAD {} entries {elapsed:.6} s", keys.len());
    for (index, seconds) in timings {
        println!("LOAD {index} {seconds:.6} s");
    }

    if keys.len() > 1 {
        const PASSES: usize = 100_000;
        let start = Instant::now();
        for _ in 0..PASSES {
            for index in 0..keys.len() {
                let key = &keys[black_box(index)];
                black_box(key.compression());
            }
        }
        println!(
            "SWITCH {:.3} ns/selection over {} resident indexed selections",
            start.elapsed().as_secs_f64() * 1e9 / (PASSES * keys.len()) as f64,
            PASSES * keys.len()
        );
    }

    let mut proof = Vec::new();
    File::open(proof_path)?
        .take(MAX_PUBLISHED_BYTES as u64 + 1)
        .read_to_end(&mut proof)?;
    if proof.len() > MAX_PUBLISHED_BYTES {
        return Err("proof exceeds the published size limit".into());
    }
    let (first, warm, accepted) = time_fixed_verify(&keys[0], &proof, None, 20)?;
    println!(
        "ACCEPTED tuple {} | first {:.3} ms | warm median {:.3} ms (20) | chain {}",
        keys[0].tuple_name(),
        first * 1e3,
        warm * 1e3,
        accepted.chain_config_hash
    );
    memory("after verify");
    drop(keys);
    memory("after drop");
    Ok(())
}

#[cfg(not(feature = "route2-160"))]
fn main() -> std::process::ExitCode {
    eprintln!("Build with --features blake2b-320,ext4,security-160,route2-160");
    std::process::ExitCode::FAILURE
}
