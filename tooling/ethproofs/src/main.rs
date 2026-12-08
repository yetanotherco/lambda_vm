use std::{
    io::{self, BufRead, Read, Write},
    os::unix::process::CommandExt,
    path::PathBuf,
    process::{Command, ExitCode},
};

use clap::{Parser, Subcommand};
use prover::block_whir::cluster_tcp::Topology;
use prover::cluster_runner::{ResidentCoordinator, RunError, resident_worker};
use prover::lfm::last_level::ProofCompression;

#[path = "../../../bin/cli/src/proof_process.rs"]
mod proof_process;

prover::require_production_build!();

#[derive(Parser)]
struct Args {
    #[command(subcommand)]
    role: Role,
}

#[derive(Subcommand)]
enum Role {
    /// Prove GP2 inputs in order, reading one input path per line until stdin closes.
    Follow {
        elf: PathBuf,
        #[arg(long)]
        topology: PathBuf,
        #[arg(long)]
        output_dir: PathBuf,
        #[arg(long, default_value = "0")]
        cards: String,
        #[arg(long, default_value = "4")]
        compression: ProofCompression,
    },
    /// Serve the coordinator as a resident worker.
    Worker {
        topology: PathBuf,
        id: usize,
        elf: PathBuf,
        /// Directory of pre-staged inputs named by their BLAKE3 digest.
        #[arg(long)]
        input_dir: Option<PathBuf>,
    },
}

fn main() -> ExitCode {
    env_logger::init();
    prover::alloc_purge::install(proof_process::allocator::HOOKS);
    match run(Args::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("ethproofs-realtime: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: Args) -> Result<(), RunError> {
    prover::env_words::check_environment()?;
    for line in proof_process::posture_lines() {
        eprintln!("{line}");
    }
    match args.role {
        Role::Follow {
            elf,
            topology,
            output_dir,
            cards,
            compression,
        } => {
            select_cards(&cards)?;
            std::fs::create_dir_all(&output_dir)?;
            let mut coordinator = ResidentCoordinator::new(&topology, &elf, compression, &cards)?;
            let mut failed = false;
            let mut stdout = io::stdout().lock();
            let mut stdin = io::stdin().lock();
            let mut number = 0;
            while let Some(path) = read_input_path(&mut stdin)? {
                number += 1;
                let output = output_dir.join(format!("{number}.proof"));
                let result = coordinator.prove_file_to(&PathBuf::from(path), &output);
                match result {
                    Ok(public_output) => writeln!(
                        stdout,
                        "PROOF {number} ACCEPTED public_output={public_output}"
                    )?,
                    Err(error) => {
                        failed = true;
                        eprintln!("PROOF {number} FAILED {error}");
                        writeln!(stdout, "PROOF {number} FAILED")?;
                    }
                }
                stdout.flush()?;
            }
            if failed {
                return Err("one or more inputs failed".into());
            }
        }
        Role::Worker {
            topology,
            id,
            elf,
            input_dir,
        } => {
            select_cards(&Topology::read(&topology)?.worker_cards(id)?)?;
            resident_worker(&topology, id, &elf, input_dir.as_deref())?;
        }
    }
    Ok(())
}

/// Only the executable can re-exec to set platform state before CUDA starts.
fn select_cards(cards: &str) -> Result<(), RunError> {
    if cfg!(feature = "cuda") && std::env::var("LAMBDA_VM_CARDS").as_deref() != Ok(cards) {
        return Err(Command::new(std::env::current_exe()?)
            .args(std::env::args_os().skip(1))
            .env("LAMBDA_VM_CARDS", cards)
            .exec()
            .into());
    }
    Ok(())
}

const MAX_INPUT_PATH_BYTES: usize = 4096;

fn read_input_path(reader: &mut impl BufRead) -> io::Result<Option<String>> {
    let mut bytes = Vec::new();
    // Allow CRLF and one extra byte to identify an oversized line, even
    // when stdin never supplies a newline.
    if reader
        .take((MAX_INPUT_PATH_BYTES + 3) as u64)
        .read_until(b'\n', &mut bytes)?
        == 0
    {
        return Ok(None);
    }
    if bytes.last() == Some(&b'\n') {
        bytes.pop();
        if bytes.last() == Some(&b'\r') {
            bytes.pop();
        }
    }
    if bytes.len() > MAX_INPUT_PATH_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "input path exceeds 4096 bytes",
        ));
    }
    String::from_utf8(bytes)
        .map(Some)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlong_input_path_is_refused_without_reading_the_whole_line() {
        let mut input = io::Cursor::new(vec![b'x'; MAX_INPUT_PATH_BYTES * 2]);
        assert_eq!(
            read_input_path(&mut input).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(input.position(), (MAX_INPUT_PATH_BYTES + 3) as u64);
    }

    #[test]
    fn a_maximum_length_path_allows_crlf_and_keeps_the_next_line() {
        let mut input =
            io::Cursor::new(format!("{}\r\nsecond\n", "x".repeat(MAX_INPUT_PATH_BYTES)));
        assert_eq!(
            read_input_path(&mut input).unwrap().unwrap().len(),
            MAX_INPUT_PATH_BYTES
        );
        assert_eq!(
            read_input_path(&mut input).unwrap().as_deref(),
            Some("second")
        );
        assert!(read_input_path(&mut input).unwrap().is_none());
    }
}
