//! A program package's commands: the VM key, a program's package from its ELF, its proofs and their
//! verification (`prover::lfm::program_key`).

use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{Subcommand, ValueHint};
use executor::ethrex_output::{ChainConfigHash, EthrexOutput};
use prover::cluster_runner::{
    ResidentCoordinator, ensure_publishable, publish, publish_new_together,
};
use prover::lfm::last_level::ProofCompression;
use prover::lfm::output_slot;
use prover::lfm::program_key::{self, App, NewProgram, Prover, SharedFiles, Verifier, VmKey};
use prover::lfm::verify_stamps;

use super::{
    Memory, ProofOutput, compression_parser, hex, print_verify_steps, prove_block_to,
    prove_series_blocks, read_block_proof, read_private_input, read_verifier_key, series_blocks,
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
    /// The entries are the VM's own, the same for every program, up to the largest run it can prove.
    /// Nothing is proved.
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
        /// An input the program is run on (repeatable): its output must have the form named above, and
        /// with `--rom` the bodies the run needs that the ROM lacks go in the package
        #[arg(long, value_hint = ValueHint::FilePath)]
        input: Vec<PathBuf>,
        /// Take this tier file in place of the VM's own. A file with no entry that holds the largest run is
        /// refused, and an `--input` that no entry covers.
        /// Its entries are trusted as the ELF is: a wrong one lets a false proof verify.
        /// Take only a file you made, or build its entries again with `check-package`
        #[arg(long, value_hint = ValueHint::FilePath)]
        tiers: Option<PathBuf>,
        /// Take this ROM of level-1 bodies, made once for every program, in place of the VM's empty
        /// one. The bodies the program's runs need and the ROM lacks go in a file of the package; one
        /// that neither holds is derived by the verifier itself
        #[arg(long, requires = "macros", value_hint = ValueHint::FilePath)]
        rom: Option<PathBuf>,
        /// Take this macro library, made once for every program with the ROM
        #[arg(long, requires = "rom", value_hint = ValueHint::FilePath)]
        macros: Option<PathBuf>,
        /// The compression profile the program is proved at
        #[arg(long, value_parser = compression_parser(), default_value = "4")]
        compression: ProofCompression,
        /// The package's directory, which must not exist
        #[arg(short, long, value_hint = ValueHint::DirPath)]
        output: PathBuf,
    },

    /// Derive a package's prepared roots and own level-1 bodies again, and hold its tier file
    ///
    /// A verify trusts them. Run it on a package someone else made, or on one made with someone
    /// else's `--tiers` file: a difference is refused by name. The VM's own tier file is compared with the
    /// one in this program's source, byte for byte; the entries of any other are derived again. A package over a shared ROM needs every
    /// input it was made with: a body that no run given here derives is refused. Nothing is proved. The package of a tuned release is refused: its files are not made
    /// from the ELF.
    CheckPackage {
        /// The program's package
        #[arg(value_hint = ValueHint::DirPath)]
        package: PathBuf,
        /// An input the program is run on (repeatable). Without one the program is run on the empty input
        /// where a run is needed: beside a shared ROM, for a tier file that is not the VM's, and with
        /// `--derive-tiers`
        #[arg(long, value_hint = ValueHint::FilePath)]
        input: Vec<PathBuf>,
        /// Your own copy of the shared ROM the package was made with
        #[arg(long, requires = "macros", value_hint = ValueHint::FilePath)]
        rom: Option<PathBuf>,
        /// Your own copy of the shared macro library the package was made with
        #[arg(long, requires = "rom", value_hint = ValueHint::FilePath)]
        macros: Option<PathBuf>,
        /// Derive the entries of the VM's own tier file too, in place of comparing the file with the one
        /// in this program's source: some hours, one entry after the other, and 78 GB of memory for the
        /// largest. A program that can not run on the empty input needs one `--input`, any it accepts; the
        /// ethrex guest is one
        #[arg(long)]
        derive_tiers: bool,
    },

    /// Say whether a package's proofs of some inputs would be refused, with nothing proved
    ///
    /// Each input is run, and planned as `prove-program` plans it up to its commitments; then the
    /// package's verifier derives all it checks a proof against, in a process of its own, from that
    /// statement in a file with no last proof. One line an input, `PLAN` and a JSON object. Fails if an
    /// input would be refused, or if the package-time count, the prove and the verifier plan it
    /// differently. No proof is made or checked. It runs in a host build alone, which plans as a card
    /// build packs.
    PlanCheck {
        /// The program's package
        #[arg(value_hint = ValueHint::DirPath)]
        package: PathBuf,
        /// An input the program is run on (repeatable)
        #[arg(long, required = true, num_args = 1.., value_hint = ValueHint::FilePath)]
        input: Vec<PathBuf>,
        /// The command line program of the build the package's verifier is (default: this one)
        #[arg(long, value_hint = ValueHint::FilePath)]
        verifier: Option<PathBuf>,
        /// The chain configuration hash the verifier is given: needed for an ethrex guest's run on a chain
        /// it does not know, whose proof `verify-program` takes with it alone
        #[arg(long, value_name = "HEX")]
        chain_config_hash: Option<ChainConfigHash>,
        /// The verifier also derives level 1 whole and compares it with what it took from the files
        #[arg(long)]
        full: bool,
        /// Plan from the package-time count alone, in less time and memory: the prove's own packing and its
        /// level-1 program are left out, so a difference between the count and the prove is not seen
        #[arg(long)]
        counted: bool,
        /// Keep each input's planned file in this directory, under the input's name without its extension and
        /// with `.plan`: a published file with no last proof, which `verify-program` refuses. It holds the statement a proof of the input would make
        #[arg(long, value_hint = ValueHint::DirPath)]
        files: Option<PathBuf>,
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
    ///
    /// With `--topology` on several cards: this process coordinates that topology's workers, each a
    /// `worker TOPOLOGY ID --package PACKAGE` with the same package. A run cut in ranges gives a proof of
    /// the compression of the package's pair file, and one proved as a single range a proof of the
    /// package's own. Check either with `verify-program`.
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
        /// Where to write the output of a program in digest mode, for its verifier, a new file as the
        /// proof is: the program is run once more to read it
        #[arg(long, conflicts_with = "topology", value_hint = ValueHint::FilePath)]
        output_file: Option<PathBuf>,
        /// Where to write the proof, a new file: one that exists is refused before proving
        #[arg(
            short,
            long,
            required_unless_present = "inputs",
            value_hint = ValueHint::FilePath
        )]
        output: Option<PathBuf>,
        /// Coordinate this TCP topology's workers (the file `worker` reads)
        #[arg(long, conflicts_with = "time", value_hint = ValueHint::FilePath)]
        topology: Option<PathBuf>,
        /// With `--topology`: prove a series, one input path a line of this file or of stdin (`-`), as
        /// `prove --inputs` does
        #[arg(
            long,
            conflicts_with_all = ["input", "output"],
            requires_all = ["topology", "output_dir"],
            value_hint = ValueHint::FilePath
        )]
        inputs: Option<PathBuf>,
        /// The directory `--inputs` writes its proofs to
        #[arg(long, requires = "inputs", value_hint = ValueHint::DirPath)]
        output_dir: Option<PathBuf>,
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
        /// How much memory to take for a heavy statement, against time; the verdict is the same
        #[arg(long = "memory-mode", value_enum, default_value_t)]
        memory: Memory,
        /// Print the verifier's steps
        #[arg(long)]
        time: bool,
    },
}

/// The inputs a program is run on, in the order given.
fn read_inputs(paths: &[PathBuf]) -> Result<Vec<Vec<u8>>, String> {
    let read = |path| read_private_input(Some(path));
    paths.iter().map(read).collect()
}

pub fn run(command: ProgramCommand) -> Result<(), String> {
    match command {
        ProgramCommand::VmKey {
            output,
            prover_stamp,
        } => {
            let key = VmKey::of_this_build(prover_stamp.map(|s| stamp(&s)).transpose()?)?;
            publish(&output, &key.to_bytes())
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
            tiers,
            rom,
            macros,
            compression,
            output,
        } => {
            let t = Instant::now();
            let vm = VmKey::from_bytes(&read(&vm)?)?;
            let elf = read(&elf)?;
            let inputs = read_inputs(&input)?;
            let given = tiers;
            let tiers = given.as_deref().map(read).transpose()?;
            let shared = shared(rom.zip(macros))?;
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
                tiers: tiers.as_deref(),
                shared: shared.as_ref(),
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
            if shared.is_some() {
                println!(
                    "Its own level-1 bodies, beside the shared ROM: {}",
                    made.own_bodies
                );
            }
            match made.two_cards {
                Some(two) => println!(
                    "Two cards: {} sizes of a card's level 1 and {} pairs of them, the VM's own. A proof \
                     made on two cards has compression {}, one made on one card {compression}",
                    two.sizes, two.pairs, two.compression
                ),
                None => println!(
                    "One card only: the VM's files for two cards are for another chain setting"
                ),
            }
            if compression == ProofCompression::One {
                println!(
                    "Compression 1 proves small runs only: its final proof holds one chain, and a run that \
                     no tier entry covers is refused by name. Compressions 2, 3 and 4 have an entry for \
                     the largest run"
                );
            }
            if compression != ProofCompression::One && !made.holds_every_run {
                println!(
                    "This build's chains have another setting than the one the VM's tier files were made \
                     for, so the file given was not held to the largest run: a run that no entry of it \
                     covers is refused by name. Give an --input to check one"
                );
            }
            if let Some(path) = given {
                println!(
                    "The tier entries were taken from {}, not derived: `check-package` builds them \
                     again from the ELF",
                    path.display()
                );
            }
            Ok(())
        }
        ProgramCommand::CheckPackage {
            package,
            input,
            rom,
            macros,
            derive_tiers,
        } => {
            let t = Instant::now();
            let inputs = read_inputs(&input)?;
            let shared = shared(rom.zip(macros))?;
            let held = program_key::check(&package, &inputs, shared.as_ref(), derive_tiers)?;
            println!("Program key: {}", hex(&held.key));
            println!("Program: {} (BLAKE3 of the ELF)", hex(&held.program));
            println!(
                "Package {}: its {} prepared stacks{} were derived again from its ELF and are equal, in \
                 {:.3}s",
                package.display(),
                held.stacks,
                match held.vm_tiers {
                    true => String::new(),
                    false => format!(" and {} tier entries", held.tiers),
                },
                t.elapsed().as_secs_f64()
            );
            if held.vm_tiers {
                println!(
                    "Its tier file ({} entries) is the VM's own, the one in this program's source, and was \
                     not derived again: `--derive-tiers` does it",
                    held.tiers
                );
            }
            if let Some(two) = held.two_cards {
                println!(
                    "Its files for two cards ({} sizes, {} pairs) are the VM's own too, and were not derived \
                     again: `--derive-tiers` is for the one-card file alone",
                    two.sizes, two.pairs
                );
            }
            if shared.is_some() {
                println!(
                    "Its {} level-1 bodies of its own were derived again from {} run(s) of the ELF and \
                     are equal, and the file holds no other. The shared ROM and macro library it pins \
                     are the ones given here, which were not derived",
                    held.own_bodies, held.runs
                );
            }
            Ok(())
        }
        ProgramCommand::PlanCheck {
            package,
            input,
            verifier,
            chain_config_hash,
            full,
            counted,
            files,
        } => crate::plan_check::run(
            &package,
            &input,
            verifier,
            chain_config_hash,
            (full, counted),
            files.as_deref(),
        ),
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
            topology: Some(topology),
            inputs,
            output,
            output_dir,
            ..
        } => {
            if let Some(output) = &output {
                writable(output, None)?;
            }
            // Read before the coordinator starts: a bad list is refused at once.
            let series = match (&inputs, &output_dir) {
                (Some(inputs), Some(dir)) => Some((series_blocks(inputs, dir)?, dir)),
                _ => None,
            };
            let prover = Prover::bind(&package)?;
            let input = read_private_input(input.as_ref())?;
            prover::lfm::last_level::wrap_stream_setting()?;
            println!("Program key: {}", hex(&prover.key()));
            println!("Program: {} (BLAKE3 of the ELF)", hex(&prover.program()));
            let cards = std::env::var("LAMBDA_VM_CARDS").unwrap_or_else(|_| "0".into());
            let named = |e: Box<dyn std::error::Error>| format!("cluster: {e}");
            let mut coordinator =
                ResidentCoordinator::of_package(&topology, prover, &cards).map_err(named)?;
            match (series, output) {
                (Some((series, dir)), _) => prove_series_blocks(coordinator, series, dir),
                (None, Some(output)) => {
                    let (seconds, cycles) = coordinator
                        .prove_unchecked_to(&input, &output)
                        .map_err(named)?;
                    println!(
                        "Proof of {cycles} cycles in {seconds:.3}s, not checked here: {}",
                        output.display()
                    );
                    Ok(())
                }
                _ => Err("give --output, or --inputs with --output-dir".into()),
            }
        }
        ProgramCommand::ProveProgram {
            package,
            input,
            time,
            output_file,
            output,
            ..
        } => {
            let output = output.ok_or("give --output")?;
            writable(&output, output_file.as_deref())?;
            let prover = Prover::bind(&package)?;
            let input = read_private_input(input.as_ref())?;
            let stream_wrap = prover::lfm::last_level::wrap_stream_setting()?;
            println!("Program key: {}", hex(&prover.key()));
            println!("Program: {} (BLAKE3 of the ELF)", hex(&prover.program()));
            let given = match &output_file {
                None => None,
                Some(_) if prover.app() != App::Digest => {
                    return Err("--output-file is for a program in digest mode: refused".into());
                }
                Some(path) => {
                    let elf =
                        executor::elf::Elf::load(prover.elf()).map_err(|e| format!("ELF: {e}"))?;
                    Some((path, output_slot::output_of_run(&elf, input.clone())?))
                }
            };
            // The files are placed once the proof's own statement is one the package's verifier takes
            // and states that output. They are two steps, the output first: a reader can meet the
            // output alone, never the proof alone (a power loss can leave either). A file already at
            // either place makes the write fail, and is not replaced (`publish_new_together`).
            let write = |public_output: &[u8], proof: &[u8]| {
                let refused = |e| format!("the proof is not written: {e}");
                prover.takes(public_output).map_err(refused)?;
                let mut files = Vec::new();
                if let Some((path, bytes)) = &given {
                    output_slot::holds(public_output, bytes).map_err(refused)?;
                    files.push((path.as_path(), &bytes[..]));
                }
                files.push((output.as_path(), proof));
                publish_new_together(&files).map_err(|e| format!("writing the proof: {e}"))?;
                if let Some((path, bytes)) = &given {
                    println!("Output of {} bytes in {}", bytes.len(), path.display());
                }
                Ok(())
            };
            prove_block_to(
                prover.elf(),
                &input,
                ProofOutput::Held(&output, &write),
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
            memory,
            time,
        } => verify(
            &package,
            &proofs,
            (&output_file, digest_only),
            chain_config_hash,
            memory,
            time,
        ),
    }
}

/// Refuses, before a proof is made, a place that is taken or that no file could be put at
/// ([`ensure_publishable`]), and one place for the proof and its output, also through another path to
/// one directory. Two names that differ by letter case alone, on a volume that ignores it, are refused
/// only when the files are written.
fn writable(proof: &Path, output: Option<&Path>) -> Result<(), String> {
    let place = |path: &Path| -> Result<PathBuf, String> {
        let failed = |e| format!("{}: {e}", path.display());
        let name = path
            .file_name()
            .ok_or_else(|| format!("{}: not a file's name: refused", path.display()))?;
        let dir = match path.parent() {
            Some(dir) if !dir.as_os_str().is_empty() => dir,
            _ => Path::new("."),
        };
        ensure_publishable(path).map_err(failed)?;
        Ok(dir.canonicalize().map_err(failed)?.join(name))
    };
    let at = place(proof)?;
    if let Some(output) = output
        && place(output)? == at
    {
        return Err(format!(
            "{}: one file for the proof and for the output: refused",
            at.display()
        ));
    }
    Ok(())
}

/// A shared ROM and macro library, read and held whole.
fn shared(paths: Option<(PathBuf, PathBuf)>) -> Result<Option<SharedFiles>, String> {
    paths
        .map(|(rom, macros)| SharedFiles::of(read(&rom)?, read(&macros)?))
        .transpose()
}

/// A stamp's 64 hex digits.
fn stamp(hex: &str) -> Result<[u8; 32], String> {
    let digit = |i: usize| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).ok();
    // Hex digits alone: a number's parser also takes a sign.
    let digits = hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit());
    let bytes: Option<Vec<u8>> = digits.then(|| (0..32).map(digit).collect()).flatten();
    bytes
        .and_then(|b| b.try_into().ok())
        .ok_or_else(|| format!("{hex}: not a build's stamp (64 hex digits)"))
}

fn read(path: &Path) -> Result<Vec<u8>, String> {
    std::fs::read(path).map_err(|e| format!("Failed to read {}: {e}", path.display()))
}

/// What a verify takes from the package without deriving it again, and what settles it: the key pins it
/// all, `check-package` derives the roots and holds the tier file. The advice to run it is left out for an ethrex package: it may be a tuned release's, whose files
/// `check-package` refuses because the ELF alone does not give them.
fn trusted(app: App) -> String {
    let said = "The package's prepared roots, its tier entries and any ROM, macro library or bundle it \
                was made with were not derived from its ELF here: compare the program key with a \
                known-good one";
    match app {
        App::Ethrex => said.into(),
        App::Raw | App::Digest => format!(
            "{said}, or run `check-package`, which derives the roots, holds the tier file to the VM's own \
             (`--derive-tiers` derives its entries too) and a shared ROM and macro library to your copies"
        ),
    }
}

/// The ethrex guest's output, a field a line.
fn ethrex_lines(output: &EthrexOutput) -> String {
    let count = &output.transaction_count;
    let count = match count.split_last_chunk::<8>() {
        Some((high, low)) if high.iter().all(|b| *b == 0) => u64::from_be_bytes(*low).to_string(),
        _ => format!("0x{}", hex(count)),
    };
    format!(
        "Initial state hash: 0x{}\nFinal state hash: 0x{}\nLast block hash: 0x{}\nChain ID: {}\n\
         Transaction count: {count}\nChain configuration hash: {}",
        hex(&output.initial_state_hash),
        hex(&output.final_state_hash),
        hex(&output.last_block_hash),
        output.chain_id,
        output.chain_config_hash
    )
}

fn verify(
    package: &Path,
    proofs: &[PathBuf],
    (outputs, digest_only): (&[PathBuf], bool),
    chain: Option<ChainConfigHash>,
    memory: Memory,
    time: bool,
) -> Result<(), String> {
    let t = Instant::now();
    let verifier = Verifier::bind(package)?.with_memory(memory.into());
    println!(
        "Bound to program key {} (ELF {}) in {:.4}s",
        hex(&verifier.key()),
        hex(&verifier.program()),
        t.elapsed().as_secs_f64()
    );
    println!("{}", trusted(verifier.app()));
    if !outputs.is_empty() && (verifier.app() != App::Digest || outputs.len() != proofs.len()) {
        return Err(format!(
            "--output-file is for a program in digest mode, one a proof: {} for {} proofs",
            outputs.len(),
            proofs.len()
        ));
    }
    if chain.is_some() && verifier.app() != App::Ethrex {
        return Err(
            "--chain-config-hash is for an ethrex guest, and the package is another program's, so it \
             would check nothing: refused"
                .into(),
        );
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
            (App::Ethrex, _) => verifier
                .verify_ethrex(&bytes, chain)
                .map(|v| (v.key, v.program, ethrex_lines(&v.output))),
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
        let bodies_before = prover::bodies_derived();
        let second = super::SecondPass::before();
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
        let misfits = second.found(path);
        let (key, program, said) = verdict.map_err(|e| format!("Verification failed: {e}"))?;
        let s = start.elapsed().as_secs_f64();
        println!(
            "VERIFY FILE {i} {}: verified in {s:.4}s, program key {} (ELF {})",
            path.display(),
            hex(&key),
            hex(&program)
        );
        println!("{said}");
        println!(
            "Level-1 bodies in no file of the package, derived here: {}",
            prover::bodies_derived() - bodies_before
        );
        println!("{misfits}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stamp_is_64_hex_digits() {
        assert_eq!(stamp(&"0a".repeat(32)), Ok([10; 32]));
        assert_eq!(stamp(&"FF".repeat(32)), Ok([255; 32]));
        for bad in [
            "+1".repeat(32),
            "0a".repeat(31),
            "0a".repeat(33),
            "é".repeat(32),
        ] {
            stamp(&bad).expect_err(&bad);
        }
    }

    /// A verify says what it took from the package, and names `check-package` only where that command
    /// takes the package.
    #[test]
    fn a_verify_says_what_it_did_not_derive() {
        for (app, advised) in [(App::Raw, true), (App::Digest, true), (App::Ethrex, false)] {
            let said = trusted(app);
            assert!(said.contains("not derived from its ELF here"), "{said}");
            assert!(said.contains("compare the program key"), "{said}");
            assert_eq!(said.contains("`check-package`"), advised, "{said}");
        }
    }

    #[test]
    fn an_ethrex_output_is_printed_by_field() {
        let mut bytes = [0; 192];
        for (i, field) in bytes.chunks_mut(32).enumerate() {
            match i {
                3 | 4 => field[30..].copy_from_slice(&[1, i as u8]),
                _ => field.fill(i as u8 + 1),
            }
        }
        let lines = |bytes: &[u8]| ethrex_lines(&EthrexOutput::decode(bytes).unwrap());
        let of = |byte: &str| byte.repeat(32);
        let want = format!(
            "Initial state hash: 0x{}\nFinal state hash: 0x{}\nLast block hash: 0x{}\n\
             Chain ID: 259\nTransaction count: 260\nChain configuration hash: 0x{}",
            of("01"),
            of("02"),
            of("03"),
            of("06")
        );
        assert_eq!(lines(&bytes), want);
        // A count past 64 bits is not cut.
        bytes[128] = 9;
        let count = format!("Transaction count: 0x09{}0104", "00".repeat(29));
        assert!(lines(&bytes).contains(&count));
    }

    #[test]
    fn a_proof_and_its_output_go_to_two_files() {
        let dir = tempfile::tempdir().unwrap();
        let at = |name: &str| dir.path().join(name);
        writable(&at("p"), None).expect("a new file");
        writable(&at("p"), Some(&at("o"))).expect("two new files");
        std::fs::create_dir(at("d")).unwrap();
        std::fs::write(at("f"), b"a proof made before").unwrap();
        let same = "one file for the proof and for the output";
        for (proof, output, word) in [
            (at("p"), at("p"), same),
            (at("p"), at("d/../p"), same),
            (at("d"), at("o"), "already exists"),
            (at("p"), at("d"), "already exists"),
            (at("f"), at("o"), "already exists"),
            (at("p"), at("f"), "already exists"),
        ] {
            let e = writable(&proof, Some(&output)).unwrap_err();
            assert!(e.contains(word), "{e}");
        }
        writable(&at("absent/p"), None).expect_err("no such directory");
        // Refused whichever of the two it is.
        for name in ["p.1.0.tmp", "p.1.0.0.link", "o/"] {
            let (odd, plain) = (at(name), at("p"));
            writable(&odd, Some(&plain)).expect_err(name);
            writable(&plain, Some(&odd)).expect_err(name);
        }
    }
}
