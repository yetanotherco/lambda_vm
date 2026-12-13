//! Verifies a published block proof of a guest whose public output is not an
//! Ethereum block's (the `cli verify` command decodes that output and checks
//! its chain configuration): the proof alone, as `BlockLevelsFile`'s
//! `verify_compression` checks it. For measurement guests such as
//! `blake2f_cases`. CPU only.
//!
//! Usage: `verify_raw <proof> <elf>`; prints `Verification succeeded` and the
//! public output's length, or exits 1 with the refusal.

use lambda_vm_prover::lfm::levels_file::BlockLevelsFile;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        eprintln!("usage: verify_raw <proof> <elf>");
        std::process::exit(2);
    }
    let bytes = std::fs::read(&args[1]).expect("the proof file reads");
    let elf = std::fs::read(&args[2]).expect("the ELF reads");
    let start = std::time::Instant::now();
    let verdict = BlockLevelsFile::from_published(&bytes, None).and_then(|(level, file)| {
        file.verify_compression(&elf, level)?;
        Ok(file)
    });
    match verdict {
        Ok(_) => println!(
            "Verification succeeded ({} proof bytes, {:.3} s)",
            bytes.len(),
            start.elapsed().as_secs_f64()
        ),
        Err(e) => {
            println!("Verification failed: {e}");
            std::process::exit(1);
        }
    }
}
