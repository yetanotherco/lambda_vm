use std::{
    fs::{self, File},
    io::Read,
    path::Path,
    time::Instant,
};

use prover::lfm::{
    levels_file::{BlockLevelsFile, MAX_PUBLISHED_BYTES},
    verifier_key::VerifierKey,
};

prover::require_production_build!();

#[path = "../src/proof_process.rs"]
mod proof_process;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    prover::env_words::check_environment()?;
    prover::alloc_purge::install(proof_process::allocator::HOOKS);
    for line in proof_process::posture_lines() {
        eprintln!("{line}");
    }

    let mut args = std::env::args_os().skip(1);
    let elf = args
        .next()
        .ok_or("usage: pair_overhead_verify ELF KEY PROOF [PROOF...]")?;
    let key = args.next().ok_or("missing ordinary verifier key")?;
    let elf = fs::read(elf)?;
    let key = VerifierKey::from_bytes(&fs::read(key)?)?;

    let mut proofs = args.peekable();
    if proofs.peek().is_none() {
        return Err("missing ordinary range proof".into());
    }
    for path in proofs {
        let mut bytes = Vec::new();
        File::open(&path)?
            .take(MAX_PUBLISHED_BYTES as u64 + 1)
            .read_to_end(&mut bytes)?;
        if bytes.len() > MAX_PUBLISHED_BYTES {
            return Err("range proof exceeds the published limit".into());
        }

        let mut samples = [0.0; 6];
        for sample in &mut samples {
            let start = Instant::now();
            let (compression, proof) = BlockLevelsFile::from_range_published(&bytes, None)?;
            key.verify_ethrex(&elf, &proof, compression, true, None)?;
            *sample = start.elapsed().as_secs_f64() * 1e3;
        }
        let [first, mut warm @ ..] = samples;
        warm.sort_by(f64::total_cmp);
        println!(
            "ORDINARY KEYED ACCEPTED {} | first {:.3} ms | warm median {:.3} ms | warm max {:.3} ms | samples {:?}",
            Path::new(&path).display(),
            first,
            warm[2],
            warm[4],
            warm,
        );
    }
    Ok(())
}
