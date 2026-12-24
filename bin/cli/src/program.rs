//! A program package's commands: the VM key, a program's package from its ELF, its proofs and their
//! verification (`prover::lfm::program_key`).

use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{Subcommand, ValueHint};
use executor::ethrex_output::ChainConfigHash;
use prover::lfm::last_level::ProofCompression;
use prover::lfm::program_key::{self, App, NewProgram, Verifier, VmKey};
use prover::lfm::verify_stamps;

use super::{
    ProofOutput, compression_parser, hex, print_verify_steps, prove_block_to, read_block_proof,
    read_private_input, read_verifier_key,
};

#[derive(Subcommand)]
pub enum ProgramCommand {
    /// Write the VM's generic key and its files, which name no program
    VmKey {
        /// The directory to write (`vm.key` and the VM's own files)
        #[arg(short, long, value_hint = ValueHint::DirPath)]
        output: PathBuf,
    },

    /// Make a program's package from its ELF: its key, its ELF and its tier entries
    ///
    /// The program is run on each input (the empty one if none is given) to size its entries; nothing
    /// is proved. A proof whose shape no entry covers is refused by name.
    ProgramKey {
        /// The VM key's directory
        #[arg(value_hint = ValueHint::DirPath)]
        vm: PathBuf,
        /// The trusted guest ELF
        #[arg(value_hint = ValueHint::FilePath)]
        elf: PathBuf,
        /// The length of the program's public output in bytes: 0, 32 or 192
        #[arg(long)]
        output_len: u32,
        /// The output is the ethrex guest's, verified under a chain configuration
        #[arg(long)]
        ethrex: bool,
        /// An input the program is run on (repeatable)
        #[arg(long, value_hint = ValueHint::FilePath)]
        input: Vec<PathBuf>,
        /// Tier entries above the largest run, each 2^(1/4) more rows than the one before
        #[arg(long, default_value = "0")]
        tier_rungs: u32,
        /// The compression profile the program is proved at
        #[arg(long, value_parser = compression_parser(), default_value = "4")]
        compression: ProofCompression,
        /// The package's directory, which must not exist
        #[arg(short, long, value_hint = ValueHint::DirPath)]
        output: PathBuf,
    },

    /// Make the package of the ethrex guest from its tuned release files
    ///
    /// The files are the ones the release words name (`LAMBDA_DESIGNB_*`), each held to the
    /// release's verifier key.
    ImportRelease {
        /// The VM key's directory
        #[arg(value_hint = ValueHint::DirPath)]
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
        /// The VM key's directory
        #[arg(value_hint = ValueHint::DirPath)]
        vm: PathBuf,
        /// The program's package
        #[arg(value_hint = ValueHint::DirPath)]
        package: PathBuf,
        /// The program's private input
        #[arg(long, value_hint = ValueHint::FilePath)]
        input: Option<PathBuf>,
        /// Print the proving time and the levels' split
        #[arg(long)]
        time: bool,
        /// Where to write the proof
        #[arg(short, long, value_hint = ValueHint::FilePath)]
        output: PathBuf,
    },

    /// Verify proofs of a package's program, and print the program they are of
    VerifyProgram {
        /// The VM key's directory
        #[arg(value_hint = ValueHint::DirPath)]
        vm: PathBuf,
        /// The program's package
        #[arg(value_hint = ValueHint::DirPath)]
        package: PathBuf,
        /// The proofs, each verified by the same verifier; the first refusal stops
        #[arg(required = true, num_args = 1.., value_hint = ValueHint::FilePath)]
        proofs: Vec<PathBuf>,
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
        ProgramCommand::VmKey { output } => {
            let key = VmKey::create(&output)?;
            println!("VM key {} in {}", hex(&key.id()), output.display());
            Ok(())
        }
        ProgramCommand::ProgramKey {
            vm,
            elf,
            output_len,
            ethrex,
            input,
            tier_rungs,
            compression,
            output,
        } => {
            let t = Instant::now();
            let vm = VmKey::load(&vm)?;
            let elf = read(&elf)?;
            let inputs = input
                .iter()
                .map(|path| read_private_input(Some(path)))
                .collect::<Result<Vec<_>, _>>()?;
            let new = NewProgram {
                elf: &elf,
                app: if ethrex { App::Ethrex } else { App::Raw },
                output_len,
                compression,
                inputs: &inputs,
                rungs: tier_rungs,
            };
            let made = program_key::create(&vm, &new, &output)?;
            let [roots, runs, tiers] = made.seconds;
            println!("Program: {} (BLAKE3 of the ELF)", hex(&made.program));
            println!("Program key: {}", hex(&made.key));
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
        ProgramCommand::ImportRelease {
            vm,
            elf,
            verifier_key,
            prover_key,
            prover_bundle,
            compression,
            output,
        } => {
            let vm = VmKey::load(&vm)?;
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
            println!("Program: {} (BLAKE3 of the ELF)", hex(&key.program()));
            println!("Program key: {}", hex(&key.digest()));
            Ok(())
        }
        ProgramCommand::ProveProgram {
            vm,
            package,
            input,
            time,
            output,
        } => {
            let (elf, level, program) = program_key::bind_prover(&vm, &package)?;
            let input = read_private_input(input.as_ref())?;
            let stream_wrap = prover::lfm::last_level::wrap_stream_setting()?;
            println!("Program: {}", hex(&program));
            prove_block_to(
                &elf,
                &input,
                ProofOutput::Replace(&output),
                (time, false),
                false,
                level,
                stream_wrap,
            )
            .map(drop)
        }
        ProgramCommand::VerifyProgram {
            vm,
            package,
            proofs,
            chain_config_hash,
            time,
        } => verify(&vm, &package, &proofs, chain_config_hash, time),
    }
}

fn read(path: &Path) -> Result<Vec<u8>, String> {
    std::fs::read(path).map_err(|e| format!("Failed to read {}: {e}", path.display()))
}

fn verify(
    vm: &Path,
    package: &Path,
    proofs: &[PathBuf],
    chain: Option<ChainConfigHash>,
    time: bool,
) -> Result<(), String> {
    let t = Instant::now();
    let verifier = Verifier::bind(vm, package)?;
    println!(
        "Bound to program {} (key {}) in {:.4}s",
        hex(&verifier.program()),
        hex(&verifier.key()),
        t.elapsed().as_secs_f64()
    );
    for (i, path) in proofs.iter().enumerate() {
        let t = Instant::now();
        let bytes = read_block_proof(path)?;
        let read = t.elapsed().as_secs_f64();
        let start = Instant::now();
        let check = || match verifier.app() {
            App::Raw => verifier.verify(&bytes).map(|v| (v.program, v.output, None)),
            App::Ethrex => verifier
                .verify_ethrex(&bytes, chain)
                .map(|v| (v.program, Vec::new(), Some(v.output.chain_config_hash))),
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
        let (program, output, chain) = verdict.map_err(|e| format!("Verification failed: {e}"))?;
        let s = start.elapsed().as_secs_f64();
        println!(
            "VERIFY FILE {i} {}: verified in {s:.4}s, program {}",
            path.display(),
            hex(&program)
        );
        match chain {
            Some(hash) => println!("Chain configuration hash: {hash}"),
            None => println!("Output: {}", hex(&output)),
        }
    }
    Ok(())
}
