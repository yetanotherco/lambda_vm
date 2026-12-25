//! A program package's commands: the VM key, a program's package from its ELF, its proofs and their
//! verification (`prover::lfm::program_key`).

use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{Subcommand, ValueHint};
use executor::ethrex_output::ChainConfigHash;
use prover::lfm::last_level::ProofCompression;
use prover::lfm::output_slot;
use prover::lfm::program_key::{self, App, NewProgram, Prover, Verifier, VmKey};
use prover::lfm::verify_stamps;

use super::{
    ProofOutput, compression_parser, hex, print_verify_steps, prove_block_to, read_block_proof,
    read_private_input, read_verifier_key,
};

#[derive(Subcommand)]
pub enum ProgramCommand {
    /// Write the VM's generic key, which names no program
    ///
    /// It is made by the build that will verify. Where another build proves (one with the card), its
    /// stamp goes in too: `vm-key -o vm.key --prover-stamp $(<that cli> build-stamp)`.
    VmKey {
        /// Where to write the key
        #[arg(short, long, value_hint = ValueHint::FilePath)]
        output: PathBuf,
        /// The stamp of the build that proves (default: this build proves too)
        #[arg(long, value_name = "HEX")]
        prover_stamp: Option<String>,
    },

    /// Print this build's stamp
    BuildStamp,

    /// Make a program's package from its ELF: its key, its ELF and its tier entries
    ///
    /// The program is run on each input (the empty one if none is given) to size its entries; nothing
    /// is proved. A proof whose shape no entry covers is refused by name.
    ProgramKey {
        /// The VM key
        #[arg(value_hint = ValueHint::FilePath)]
        vm: PathBuf,
        /// The trusted guest ELF
        #[arg(value_hint = ValueHint::FilePath)]
        elf: PathBuf,
        /// The program commits its output, of any length, with the SDK's `commit_output`: the public
        /// output is a digest of it, and the output's bytes go with the proof
        #[arg(long, required_unless_present_any = ["output_len", "ethrex"])]
        digest: bool,
        /// The program commits its output's own bytes, this many: 0, 32 or 192
        #[arg(long, value_name = "BYTES", conflicts_with_all = ["digest", "ethrex"])]
        output_len: Option<u32>,
        /// The output is the ethrex guest's, verified under a chain configuration
        #[arg(long, conflicts_with = "digest")]
        ethrex: bool,
        /// An input the program is run on (repeatable)
        #[arg(long, value_hint = ValueHint::FilePath)]
        input: Vec<PathBuf>,
        /// Tier entries above the largest run, each 2^(1/4) more rows than the one before
        #[arg(long, default_value = "0")]
        tier_rungs: u32,
        /// Take this tier file, made before for the same length of public output, and do not run the
        /// program. Its entries are trusted as the ELF is: a wrong one lets a false proof verify.
        /// Take only a file you made, or build its entries again with `check-package`
        #[arg(long, conflicts_with_all = ["input", "tier_rungs"], value_hint = ValueHint::FilePath)]
        tiers: Option<PathBuf>,
        /// The compression profile the program is proved at
        #[arg(long, value_parser = compression_parser(), default_value = "4")]
        compression: ProofCompression,
        /// The package's directory, which must not exist
        #[arg(short, long, value_hint = ValueHint::DirPath)]
        output: PathBuf,
    },

    /// Derive a package's prepared roots and tier entries again from its ELF, and compare
    ///
    /// A verify trusts both. Run it on a package someone else made, or on one made with someone
    /// else's `--tiers` file: a difference is refused by name. Nothing is proved; an entry takes
    /// some seconds. The package of a tuned release is refused: its files are not made from the ELF.
    CheckPackage {
        /// The program's package
        #[arg(value_hint = ValueHint::DirPath)]
        package: PathBuf,
        /// The input the program is run on, once (default: the empty one)
        #[arg(long, value_hint = ValueHint::FilePath)]
        input: Option<PathBuf>,
    },

    /// Make the package of the ethrex guest from its tuned release files
    ///
    /// The files are the ones the release words name (`LAMBDA_DESIGNB_*`), each held to the
    /// release's verifier key.
    ImportRelease {
        /// The VM key
        #[arg(value_hint = ValueHint::FilePath)]
        vm: PathBuf,
        /// The trusted guest ELF
        #[arg(value_hint = ValueHint::FilePath)]
        elf: PathBuf,
        /// The release's verifier key (`LVKEY`)
        #[arg(long, value_hint = ValueHint::FilePath)]
        verifier_key: PathBuf,
        /// The release's prover key, for a package that also proves
        #[arg(long, requires = "prover_bundle", value_hint = ValueHint::FilePath)]
        prover_key: Option<PathBuf>,
        /// The bundle the prover key pins
        #[arg(long, requires = "prover_key", value_hint = ValueHint::FilePath)]
        prover_bundle: Option<PathBuf>,
        /// The compression profile the release is made for
        #[arg(long, value_parser = compression_parser())]
        compression: ProofCompression,
        /// The package's directory, which must not exist
        #[arg(short, long, value_hint = ValueHint::DirPath)]
        output: PathBuf,
    },

    /// Prove a package's program
    ProveProgram {
        /// The program's package
        #[arg(value_hint = ValueHint::DirPath)]
        package: PathBuf,
        /// The program's private input
        #[arg(long, value_hint = ValueHint::FilePath)]
        input: Option<PathBuf>,
        /// Print the proving time and the levels' split
        #[arg(long)]
        time: bool,
        /// Where to write the output of a program in digest mode, for its verifier: the program is
        /// run once more to read it
        #[arg(long, value_hint = ValueHint::FilePath)]
        output_file: Option<PathBuf>,
        /// Where to write the proof
        #[arg(short, long, value_hint = ValueHint::FilePath)]
        output: PathBuf,
    },

    /// Verify proofs of a package's program, and print the program key they were checked against
    VerifyProgram {
        /// The program's package
        #[arg(value_hint = ValueHint::DirPath)]
        package: PathBuf,
        /// The proofs, each verified by the same verifier; the first refusal stops
        #[arg(required = true, num_args = 1.., value_hint = ValueHint::FilePath)]
        proofs: Vec<PathBuf>,
        /// The output each proof is of, one a proof and in their order, for a program in digest mode
        #[arg(long, value_hint = ValueHint::FilePath)]
        output_file: Vec<PathBuf>,
        /// For a program in digest mode, without its outputs: establish only the digest each proof
        /// states, and check no output
        #[arg(long, conflicts_with = "output_file")]
        digest_only: bool,
        /// Trusted chain configuration hash of an ethrex guest's chain outside the public table
        #[arg(long, value_name = "HEX")]
        chain_config_hash: Option<ChainConfigHash>,
        /// Print the verifier's steps
        #[arg(long)]
        time: bool,
    },
}

pub fn run(command: ProgramCommand) -> Result<(), String> {
    match command {
        ProgramCommand::VmKey {
            output,
            prover_stamp,
        } => {
            let key = VmKey::of_this_build(prover_stamp.map(|s| stamp(&s)).transpose()?)?;
            std::fs::write(&output, key.to_bytes())
                .map_err(|e| format!("Failed to write {}: {e}", output.display()))?;
            println!("VM key {} in {}", hex(&key.id()), output.display());
            Ok(())
        }
        ProgramCommand::BuildStamp => {
            println!("{}", hex(&program_key::build_stamp()));
            Ok(())
        }
        ProgramCommand::ProgramKey {
            vm,
            elf,
            digest,
            output_len,
            ethrex,
            input,
            tier_rungs,
            tiers,
            compression,
            output,
        } => {
            let t = Instant::now();
            let vm = VmKey::from_bytes(&read(&vm)?)?;
            let elf = read(&elf)?;
            let inputs = input
                .iter()
                .map(|path| read_private_input(Some(path)))
                .collect::<Result<Vec<_>, _>>()?;
            let tiers = tiers.map(|path| read(&path)).transpose()?;
            let new = NewProgram {
                elf: &elf,
                app: match (ethrex, digest) {
                    (true, _) => App::Ethrex,
                    (_, true) => App::Digest,
                    _ => App::Raw,
                },
                output_len,
                compression,
                inputs: &inputs,
                rungs: tier_rungs,
                tiers: tiers.as_deref(),
            };
            let made = program_key::create(&vm, &new, &output)?;
            let [roots, runs, tiers] = made.seconds;
            println!("Program key: {}", hex(&made.key));
            println!("Program: {} (BLAKE3 of the ELF)", hex(&made.program));
            println!(
                "Package {}: {} prepared stacks, {} tier entries in {:.3}s (roots {roots:.3} runs \
                 {runs:.3} tiers {tiers:.3})",
                output.display(),
                made.stacks,
                made.tiers,
                t.elapsed().as_secs_f64()
            );
            Ok(())
        }
        ProgramCommand::CheckPackage { package, input } => {
            let t = Instant::now();
            let input = read_private_input(input.as_ref())?;
            let (stacks, tiers) = program_key::check(&package, input)?;
            println!(
                "Package {}: {stacks} prepared stacks and {tiers} tier entries are the ones its ELF \
                 gives, in {:.3}s",
                package.display(),
                t.elapsed().as_secs_f64()
            );
            Ok(())
        }
        ProgramCommand::ImportRelease {
            vm,
            elf,
            verifier_key,
            prover_key,
            prover_bundle,
            compression,
            output,
        } => {
            let vm = VmKey::from_bytes(&read(&vm)?)?;
            let elf = read(&elf)?;
            let verifier = read_verifier_key(Some(&verifier_key))?.ok_or("no verifier key")?;
            let prover = read_verifier_key(prover_key.as_deref())?.zip(prover_bundle);
            let key = program_key::import(
                &vm,
                &elf,
                (App::Ethrex, 192),
                compression,
                (verifier, prover),
                &output,
            )?;
            println!("Program key: {}", hex(&key.digest()));
            println!("Program: {} (BLAKE3 of the ELF)", hex(&key.program()));
            Ok(())
        }
        ProgramCommand::ProveProgram {
            package,
            input,
            time,
            output_file,
            output,
        } => {
            let prover = Prover::bind(&package)?;
            let input = read_private_input(input.as_ref())?;
            let stream_wrap = prover::lfm::last_level::wrap_stream_setting()?;
            println!("Program key: {}", hex(&prover.key()));
            println!("Program: {} (BLAKE3 of the ELF)", hex(&prover.program()));
            if output_file.is_some() && prover.app() != App::Digest {
                return Err("--output-file is for a program in digest mode: refused".into());
            }
            if let Some(path) = output_file {
                let elf =
                    executor::elf::Elf::load(prover.elf()).map_err(|e| format!("ELF: {e}"))?;
                let bytes = output_slot::output_of_run(&elf, input.clone())?;
                std::fs::write(&path, &bytes)
                    .map_err(|e| format!("Failed to write {}: {e}", path.display()))?;
                println!("Output of {} bytes in {}", bytes.len(), path.display());
            }
            prove_block_to(
                prover.elf(),
                &input,
                ProofOutput::Held(&output, &|public_output| prover.takes(public_output)),
                (time, false),
                false,
                prover.compression(),
                stream_wrap,
            )
            .map(drop)
        }
        ProgramCommand::VerifyProgram {
            package,
            proofs,
            output_file,
            digest_only,
            chain_config_hash,
            time,
        } => verify(
            &package,
            &proofs,
            (&output_file, digest_only),
            chain_config_hash,
            time,
        ),
    }
}

/// A stamp's 64 hex digits.
fn stamp(hex: &str) -> Result<[u8; 32], String> {
    let digit = |i: usize| u8::from_str_radix(hex.get(2 * i..2 * i + 2)?, 16).ok();
    let bytes: Option<Vec<u8>> = (0..32).map(digit).collect();
    bytes
        .filter(|_| hex.len() == 64)
        .and_then(|b| b.try_into().ok())
        .ok_or_else(|| format!("{hex}: not a build's stamp (64 hex digits)"))
}

fn read(path: &Path) -> Result<Vec<u8>, String> {
    std::fs::read(path).map_err(|e| format!("Failed to read {}: {e}", path.display()))
}

fn verify(
    package: &Path,
    proofs: &[PathBuf],
    (outputs, digest_only): (&[PathBuf], bool),
    chain: Option<ChainConfigHash>,
    time: bool,
) -> Result<(), String> {
    let t = Instant::now();
    let verifier = Verifier::bind(package)?;
    println!(
        "Bound to program key {} (ELF {}) in {:.4}s",
        hex(&verifier.key()),
        hex(&verifier.program()),
        t.elapsed().as_secs_f64()
    );
    if !outputs.is_empty() && (verifier.app() != App::Digest || outputs.len() != proofs.len()) {
        return Err(format!(
            "--output-file is for a program in digest mode, one a proof: {} for {} proofs",
            outputs.len(),
            proofs.len()
        ));
    }
    if digest_only != (verifier.app() == App::Digest && outputs.is_empty()) {
        return Err(match digest_only {
            true => "--digest-only is for a program in digest mode: refused".into(),
            false => "the program states only a digest of its output, and no output was given to \
                      check: give --output-file, one a proof, or --digest-only to establish the \
                      digest alone: refused"
                .to_string(),
        });
    }
    for (i, path) in proofs.iter().enumerate() {
        let given = outputs.get(i).map(|path| read(path)).transpose()?;
        let t = Instant::now();
        let bytes = read_block_proof(path)?;
        let read = t.elapsed().as_secs_f64();
        let start = Instant::now();
        // What the program wrote, as this verify can state it.
        let check = || match (verifier.app(), &given) {
            (App::Raw, _) => verifier
                .verify(&bytes)
                .map(|v| (v.key, v.program, format!("Output: {}", hex(&v.output)))),
            (App::Ethrex, _) => verifier.verify_ethrex(&bytes, chain).map(|v| {
                let hash = v.output.chain_config_hash;
                let said = format!("Chain configuration hash: {hash}");
                (v.key, v.program, said)
            }),
            (App::Digest, Some(output)) => verifier.verify_output(&bytes, output).map(|v| {
                let n = output.len();
                (v.key, v.program, format!("Output: the {n} bytes given"))
            }),
            (App::Digest, None) => verifier.verify_digest(&bytes).map(|v| {
                let d = v.output;
                let said = format!(
                    "Output digest: {} (hash id {}) {}: the digest alone is established, NO OUTPUT \
                     WAS CHECKED",
                    d.hash,
                    d.id,
                    hex(&d.digest)
                );
                (v.key, v.program, said)
            }),
        };
        let verdict = if time {
            let (verdict, stamps, census) = verify_stamps::record_with_census(check);
            print_verify_steps(read, &stamps);
            for line in &census {
                println!("VERIFY CENSUS: {line}");
            }
            verdict
        } else {
            check()
        };
        let (key, program, said) = verdict.map_err(|e| format!("Verification failed: {e}"))?;
        let s = start.elapsed().as_secs_f64();
        println!(
            "VERIFY FILE {i} {}: verified in {s:.4}s, program key {} (ELF {})",
            path.display(),
            hex(&key),
            hex(&program)
        );
        println!("{said}");
    }
    Ok(())
}
