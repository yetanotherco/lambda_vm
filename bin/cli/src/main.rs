//! Lambda VM CLI - execute, prove, and verify RISC-V programs.

prover::require_production_build!();

use std::fs::File;
use std::io::{self, BufRead, BufWriter, Read, Write};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use clap::builder::{PossibleValue, PossibleValuesParser, TypedValueParser};
use prover::cluster_runner;
use prover::lfm::last_level::{ProofCompression, compression_setting};
use prover::lfm::levels_file::{BlockLevelsFile, MAX_PUBLISHED_BYTES};
use prover::lfm::route2_key_catalog::CatalogDigest;
use prover::lfm::verifier_key::VerifierKey;

use clap::{Parser, Subcommand, ValueHint};
use executor::ethrex_output::ChainConfigHash;

fn compression_parser() -> impl TypedValueParser<Value = ProofCompression> {
    PossibleValuesParser::new(
        ProofCompression::ALL.map(|level| PossibleValue::new(level.word()).help(level.help())),
    )
    .try_map(|word| word.parse::<ProofCompression>())
}

mod proof_process;
use proof_process::{allocator, posture_lines};

use executor::vm::instruction::decoding::Instruction;
use executor::vm::instruction::execution::{Accelerator, SyscallNumbers};
use executor::{elf::Elf, flamegraph::FlamegraphGenerator, vm::execution::Executor};

#[cfg(feature = "jemalloc-stats")]
mod heap_tracker {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::thread;
    use std::time::Duration;

    use tikv_jemalloc_ctl::{epoch, stats};

    pub struct HeapTracker {
        stop: Arc<AtomicBool>,
        peak: Arc<AtomicUsize>,
        handle: Option<thread::JoinHandle<()>>,
    }

    impl HeapTracker {
        pub fn start() -> Self {
            let stop = Arc::new(AtomicBool::new(false));
            let peak = Arc::new(AtomicUsize::new(0));
            let stop_clone = stop.clone();
            let peak_clone = peak.clone();

            let handle = thread::spawn(move || {
                while !stop_clone.load(Ordering::Relaxed) {
                    // Refresh jemalloc's cached stats
                    epoch::advance().ok();
                    if let Ok(allocated) = stats::allocated::read() {
                        peak_clone.fetch_max(allocated, Ordering::Relaxed);
                    }
                    thread::sleep(Duration::from_millis(10));
                }
                // One final sample after stop signal
                epoch::advance().ok();
                if let Ok(allocated) = stats::allocated::read() {
                    peak_clone.fetch_max(allocated, Ordering::Relaxed);
                }
            });

            Self {
                stop,
                peak,
                handle: Some(handle),
            }
        }

        pub fn stop(mut self) -> usize {
            self.shutdown();
            self.peak.load(Ordering::Relaxed)
        }

        fn shutdown(&mut self) {
            self.stop.store(true, Ordering::Relaxed);
            if let Some(h) = self.handle.take() {
                h.join().ok();
            }
        }
    }

    impl Drop for HeapTracker {
        fn drop(&mut self) {
            self.shutdown();
        }
    }
}

#[derive(Parser)]
#[command(author, version, about = "Lambda VM - RISC-V zkVM", long_about = None)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

mod estimate;

#[derive(Subcommand)]
enum Commands {
    /// Compare guest executions using proving cost points
    ///
    /// Lower scores indicate cheaper executions to prove. Use point
    /// differences and ratios to compare inputs or versions of a guest.
    Estimate {
        /// ELF to run
        #[arg(value_hint = ValueHint::FilePath)]
        elf: PathBuf,
        /// Private input for ELF
        #[arg(long, value_hint = ValueHint::FilePath)]
        input: Option<PathBuf>,
        /// Compare against this ELF and report point differences and B/A ratios
        #[arg(long, value_hint = ValueHint::FilePath)]
        compare: Option<PathBuf>,
        /// Private input for the second ELF
        #[arg(long, requires = "compare", value_hint = ValueHint::FilePath)]
        input2: Option<PathBuf>,
    },
    /// Execute an ELF program without generating a proof
    Execute {
        /// Path to the ELF file
        #[arg(value_parser, value_hint = ValueHint::FilePath)]
        elf: PathBuf,

        /// Path to the private input file
        #[arg(long, value_hint = ValueHint::FilePath)]
        private_input: Option<PathBuf>,

        /// Generate flamegraph folded stacks to file
        #[arg(long, value_hint = ValueHint::FilePath)]
        flamegraph: Option<PathBuf>,

        /// Key the folded stacks by raw hex address instead of resolving
        /// through the ELF symtab (pairs with scripts/enrich_flamegraph.py).
        /// Only meaningful with --flamegraph.
        #[arg(long, requires = "flamegraph")]
        flamegraph_raw: bool,

        /// Checkpoint the flamegraph's folded output to --flamegraph every N
        /// cycles, so a killed run still leaves usable (partial) output on
        /// disk. Only meaningful with --flamegraph.
        #[arg(long, requires = "flamegraph")]
        flamegraph_checkpoint_cycles: Option<u64>,

        /// Stop execution early once at least this many cycles have run.
        #[arg(long)]
        cycle_budget: Option<u64>,

        /// Print the dynamic instruction (cycle) count, plus `Keccak calls` /
        /// `Ecrec calls` / `Dma calls` (accelerator syscall invocations), and for
        /// DMA the `Dma bytes` copied and the `Dma rows` those copies add to the
        /// trace before its power-of-two padding. One `memcpy` is chunked into
        /// several DMA ecalls, so the byte and row lines, not the call count, are
        /// what the copies cost. The accelerator lines are omitted when combined
        /// with --flamegraph (that path has no per-log data).
        #[arg(long)]
        cycles: bool,
    },

    /// Prove a RISC-V program with a BLAKE3 WHIR base and two recursion levels
    ///
    /// The file contains the execution statement, the last recursion proof
    /// and the evaluation points for the first level's instruction columns.
    /// The prover checks RAM by aligned 8-byte words. This supports halt, the
    /// copy accelerator (memcpy, memmove, memset and commit), keccak256, ECREC,
    /// SHA-256 compression, MULMOD and MODEXP, BLS12-381 and BN254 base and
    /// extension field calls, the bn254 G1 scalar multiplication and the
    /// JUMPDEST analysis of an EVM code. An
    /// unsupported syscall stops the proof with
    /// an error naming it. Run `verify` on the written proof. Proving on a GPU
    /// needs a `--features cuda` build.
    ///
    /// With `--topology`, this process coordinates the TCP topology's workers
    /// (`worker`): each run's file is published at the output, then checked;
    /// a refused file is recorded in `OUTPUT.refused` and replaced with a
    /// checked local proof. Run `verify --statement` on that file.
    /// Exit code 3: every file was published, but not checked, because this
    /// build needs `--verifier-key` for the check and none was given.
    #[command(alias = "prove-block")]
    Prove {
        /// Path to the guest ELF
        #[arg(value_parser, value_hint = ValueHint::FilePath)]
        elf: PathBuf,

        /// Private input read by the guest with `get_private_input()`
        #[arg(long, alias = "private-input", value_hint = ValueHint::FilePath)]
        input: Option<PathBuf>,

        /// Output path for the proof
        #[arg(
            short,
            long,
            value_hint = ValueHint::FilePath,
            required_unless_present = "inputs",
            conflicts_with = "inputs"
        )]
        output: Option<PathBuf>,

        /// Prove several blocks in this one process, one after another: a file
        /// listing one private input path a line, or `-` to read paths from stdin
        /// as they arrive (blank lines and lines
        /// starting with `#` are skipped; an input may repeat). Each proof is
        /// written to `--output-dir` as `<position>-<input file stem>.proof`,
        /// a new file published whole (a block whose file already exists, as
        /// in a series restarted in the same directory, is reported failed),
        /// and each block prints a `BLOCK SERIES` line with the levels
        /// driver's clock, the block's wall (input read to proof written) and
        /// the memory after it (resident set, peak, free memory, compaction
        /// stalls and huge page fallbacks during the block; Linux). The pinned pool is
        /// locked once, by the first block. A failed block is reported and
        /// the next one proved; the exit fails if any block failed. With stdin,
        /// each line is flushed and the levels clock excludes the pool lock.
        /// With `--topology`, one resident coordinator proves every block with
        /// the topology's resident workers (`worker --guest`); its levels
        /// clock runs from the start of the block's proving to its proof in
        /// memory, every pair attempt, retry and local fallback included, and
        /// leaves out the pool lock. The published file is not checked here
        /// (verify it with `verify --statement`).
        #[arg(
            long,
            value_hint = ValueHint::FilePath,
            conflicts_with = "input",
            requires = "output_dir"
        )]
        inputs: Option<PathBuf>,

        /// The directory `--inputs` writes its proofs to
        // Also `conflicts_with = "output"`: clap drops the `requires` when a
        // present `--output` conflicts with `--inputs`, which would let
        // `--output-dir` be ignored silently.
        #[arg(
            long,
            value_hint = ValueHint::DirPath,
            requires = "inputs",
            conflicts_with = "output"
        )]
        output_dir: Option<PathBuf>,

        /// Recursion pipeline (levels)
        #[arg(long, value_parser = block_pipeline, default_value = "levels")]
        pipeline: String,

        /// Proof compression profile. The flag overrides LAMBDA_VM_COMPRESSION.
        /// The default is 1. Added times are relative to level 1.
        #[arg(long, value_parser = compression_parser())]
        compression: Option<ProofCompression>,

        /// Print the levels driver's proving time: its raw clock, from its
        /// start (after the allocator's purge and the card's settle) to the
        /// last level's proof in memory. It includes the process's one-time
        /// lock of the pinned-memory pool, which the base takes at its entry
        /// (the `BLOCK PINNED POOL LOCKED` line gives its seconds), and leaves
        /// out reading the files, encoding and writing the proof.
        #[arg(long, conflicts_with = "topology")]
        time: bool,

        /// Print the BLAKE3 digest of the last level's file
        #[arg(long, conflicts_with = "topology")]
        digest: bool,

        /// Prove on route 2's fixed chain and write its file (version 6) when the
        /// statement is eligible (route 2 governs it, its call kinds are keyed, it
        /// is within the 2 KiB statement cap and its output is 192 bytes);
        /// otherwise prove today's chain and file, with one line saying why.
        /// `--fixed=require` refuses an ineligible statement before level 1.
        /// With `--topology` (one worker): the pair's fixed chain (route 2 pair,
        /// stage 1; no fallback yet, so prefer is require) and its file (version 8).
        #[arg(
            long,
            num_args = 0..=1,
            default_missing_value = "prefer",
            value_parser = ["prefer", "require", "require-committed"]
        )]
        fixed: Option<String>,

        /// Prove under a fixed-key ceiling, with missing groups masked
        #[arg(long, value_hint = ValueHint::FilePath, requires = "fixed", conflicts_with = "topology")]
        ceiling_key: Option<PathBuf>,

        /// Coordinate this TCP topology's workers (the file `worker` reads)
        #[arg(long, value_hint = ValueHint::FilePath)]
        topology: Option<PathBuf>,

        /// Prove the block this many times with `--topology`, each run
        /// published and, if it can be (`--verifier-key`), checked before the
        /// next starts
        #[arg(long, requires = "topology", default_value = "1")]
        runs: NonZeroUsize,

        /// The release's verifier key, with `--topology`: the release files this coordinator
        /// loaded must be the ones it pins, or it does not start. A build that reads release
        /// files takes `fallback local` only with the key. With `--output`, each
        /// published file is then checked under it, and one that cannot be checked is an error; a
        /// build that reads release files needs the key for that: without it the file is
        /// published, reported as NOT CHECKED and the exit code is 3. With `--inputs` the files
        /// are not checked here
        #[arg(long, value_hint = ValueHint::FilePath, requires = "topology", conflicts_with = "fixed")]
        verifier_key: Option<PathBuf>,

        /// Prove under layout v3 with no K / C and piece bundle: only for the recordings a new
        /// bundle is made from (both sides of a topology take it). A verifier whose key pins a
        /// bundle refuses these proofs. Without the flag such a prove is refused at its start,
        /// and the flag is refused when a bundle is named
        #[arg(long)]
        no_kc_bundle: bool,
    },

    /// Serve a TCP topology's `prove --topology` coordinator as one worker
    ///
    /// The coordinator streams the ELF and input unless the worker has a
    /// verified copy in its configured input directory. Under CUDA the
    /// process re-executes itself with the worker's cards from the topology.
    Worker {
        /// Path to the topology file
        #[arg(value_hint = ValueHint::FilePath)]
        topology: PathBuf,

        /// This worker's index in the topology
        id: usize,

        /// How many of the coordinator's runs to serve
        #[arg(long, alias = "attempts", default_value = "1")]
        runs: NonZeroUsize,

        /// Serve a resident coordinator (`prove --inputs --topology`) block
        /// after block for this guest ELF, until the process is stopped
        #[arg(long, value_hint = ValueHint::FilePath, conflicts_with = "runs")]
        guest: Option<PathBuf>,

        /// Look up inputs as DIR/<lowercase BLAKE3 digest in hex>.
        ///
        /// Set this to a directory you control and populate only with files
        /// you intend to share with the authenticated coordinator. The
        /// coordinator supplies lengths and digests and learns which files
        /// match. With this option omitted, all input bytes are streamed.
        #[arg(long, value_name = "DIR", value_hint = ValueHint::DirPath)]
        input_dir: Option<PathBuf>,

        /// Prove under layout v3 with no K / C and piece bundle: only for the recordings a new
        /// bundle is made from (both sides of a topology take it). A verifier whose key pins a
        /// bundle refuses these proofs. Without the flag such a prove is refused at its start,
        /// and the flag is refused when a bundle is named
        #[arg(long)]
        no_kc_bundle: bool,
    },

    /// Verify an ethrex block proof produced by `prove`
    ///
    /// The public output must be the ethrex guest's, under the chain
    /// configuration hash of its network or `--chain-config-hash`. The
    /// verifier derives both recursion programs from the trusted ELF and
    /// the claimed statement, checks the first level's instruction columns at
    /// the file's points against the digest the last proof publishes, and
    /// verifies the last proof. Its time grows with the stated execution.
    #[command(alias = "verify-block")]
    Verify {
        /// Path to the proof
        #[arg(value_parser, value_hint = ValueHint::FilePath)]
        proof: PathBuf,

        /// Path to the trusted guest ELF
        #[arg(value_parser, value_hint = ValueHint::FilePath)]
        elf: PathBuf,

        /// Trusted chain configuration hash for a chain outside the public network table
        #[arg(long, value_name = "HEX", conflicts_with = "statement")]
        chain_config_hash: Option<ChainConfigHash>,

        /// Verify a `prove --topology` file for this statement (an archived
        /// statement, or `-` for the one published with the file): the
        /// proof only, for any guest. Prints `CLUSTER VERIFY ACCEPTED` with
        /// the chain configuration the output states; no policy is checked
        #[arg(long, value_hint = ValueHint::FilePath)]
        statement: Option<PathBuf>,

        /// Recursion pipeline (levels)
        #[arg(long, value_parser = block_pipeline, default_value = "levels")]
        pipeline: String,

        /// Require this compression profile. With `--fixed-key` and no `--compression`, the
        /// profile is the one the entry names (never the environment's).
        #[arg(long, value_parser = compression_parser(), conflicts_with = "statement")]
        compression: Option<ProofCompression>,

        /// Trusted key file, recommended for one-shot verification.
        ///
        /// Trust it like the verifier binary and the guest ELF. A wrong root
        /// can let a proof for another program pass. Never take roots from a
        /// proof file. Reuse relies on BLAKE3 collision resistance for the
        /// full prepared stack digest.
        #[arg(long, value_hint = ValueHint::FilePath)]
        verifier_key: Option<PathBuf>,

        /// Print the verifier's time: the verification alone, after the
        /// proof, ELF and optional key are read. It also prints one
        /// `VERIFY STEP:` line a step of the verifier's derivation, with its
        /// seconds and the process's resident set and peak after it
        #[arg(long, conflicts_with = "statement")]
        time: bool,

        /// Verify a route-2 fixed-chain file against this fixed-key entry. With a trusted
        /// `--key-manifest`, the keyed load builds the last level from the entry's stated
        /// predecessor. The 160-bit suite also supports keyed load without a manifest when
        /// the caller already trusts the entry like a verifying key.
        /// A full derivation checks every recorded field against the ELF and the entry's
        /// statement. The 128-bit suite derives without a manifest. Both suites derive with
        /// `--check-key`, a missing predecessor, a stale stamp or a chain environment setting.
        /// With `--time` the entry load and proof verification are timed separately.
        /// Without `--compression` the entry's profile supplies it.
        #[arg(long, group = "fixed_verification", value_hint = ValueHint::FilePath, conflicts_with_all = ["statement", "verifier_key", "fixed_catalog_root"])]
        fixed_key: Option<PathBuf>,

        /// Trust this suite-width catalog root and authenticate --entry with --path before loading it
        #[arg(long, group = "fixed_verification", value_name = "HEX", value_parser = fixed_catalog_root, requires_all = ["entry", "path"], conflicts_with_all = ["statement", "verifier_key"])]
        fixed_catalog_root: Option<CatalogDigest>,

        /// Fixed-key entry to authenticate under the trusted catalog root
        #[arg(long, requires = "fixed_catalog_root", value_hint = ValueHint::FilePath)]
        entry: Option<PathBuf>,

        /// Membership path for --entry
        #[arg(long, requires = "fixed_catalog_root", value_hint = ValueHint::FilePath)]
        path: Option<PathBuf>,

        /// With fixed verification: verify the file this many more times in the process (the entry
        /// stays loaded) and print the warm median.
        #[arg(long, default_value_t = 0, requires = "fixed_verification")]
        repeat: usize,

        /// More files verified after the first in the same process, each with its own verdict:
        /// with fixed verification under the same loaded entry; else (block levels) with the
        /// process's caches warm, as a resident verifier sees them. The first refusal stops.
        #[arg(long, num_args = 1.., value_hint = ValueHint::FilePath, conflicts_with = "statement")]
        more_proofs: Vec<PathBuf>,

        /// With fixed verification: audit the entry: re-derive the chain from the ELF and the entry's
        /// statement and compare every recorded field (slow), instead of the keyed load.
        #[arg(long, requires = "fixed_verification")]
        check_key: bool,

        /// With `--fixed-key`: a key manifest (`sha256sum` output, one line per entry,
        /// `<sha256>  <name>`; the names are advisory, `K-C-W-E-F-P.r2fk` by convention). The
        /// entry's sha256 must be one of its digests, or the verify is refused before the load.
        /// Required for the 128-bit keyed load. Use the trusted manifest published by the
        /// deployment supplying the entries.
        #[arg(long, value_hint = ValueHint::FilePath, requires = "fixed_key")]
        key_manifest: Option<PathBuf>,
    },

    /// Build a trusted verifier key from the guest ELF
    VerifierKey {
        /// Path to the trusted guest ELF
        #[arg(value_hint = ValueHint::FilePath)]
        elf: PathBuf,

        /// Verify a published proof and include its prepared roots (repeatable)
        #[arg(long, value_hint = ValueHint::FilePath)]
        proof: Vec<PathBuf>,

        /// Where to write the verifier key
        #[arg(short, long, value_hint = ValueHint::FilePath)]
        output: PathBuf,
    },

    /// Build a route 2 fixed key from a trusted ELF and a proof statement or a shape
    FixedKey {
        /// Path to the trusted guest ELF
        #[arg(value_hint = ValueHint::FilePath)]
        elf: PathBuf,

        /// A fixed-chain file whose statement the entry is built from
        #[arg(long, value_hint = ValueHint::FilePath, required_unless_present = "tuple", conflicts_with = "tuple")]
        proof: Option<PathBuf>,

        /// Group counts in K-C-W-E-F-P order
        #[arg(long, value_parser = fixed_key_tuple, requires = "profile")]
        tuple: Option<[u8; 6]>,

        /// Enroll the shape with a joint committed final.
        #[arg(long, requires = "tuple")]
        committed_final: bool,

        /// Capacity profile for a shape (Tight, Overflow, Pair, Pair-Six)
        #[arg(long, requires = "tuple")]
        profile: Option<String>,

        /// The proof's compression, or the suite's default fixed profile for a shape, when omitted.
        #[arg(long, value_parser = compression_parser())]
        compression: Option<ProofCompression>,

        /// A provenance label: the block number
        #[arg(long, default_value_t = 0)]
        block: u64,

        /// Build a ceiling entry that verifies admitted tuples within its group limits
        #[arg(long)]
        ceiling: bool,

        /// Comma-separated group boundaries of a joined fixed proof, including 0 and the group count
        #[arg(
            long,
            value_delimiter = ',',
            num_args = 1,
            requires = "proof",
            conflicts_with = "ceiling"
        )]
        leaf_cuts: Vec<usize>,

        /// Where to write the entry
        #[arg(short, long, value_hint = ValueHint::FilePath)]
        output: PathBuf,
    },

    /// Build a trusted fixed-key catalog and write one authentication path per input entry
    FixedCatalog {
        /// Fixed-key entries to enroll. Paths are numbered in input order, starting at zero
        #[arg(required = true, value_hint = ValueHint::FilePath)]
        entries: Vec<PathBuf>,

        /// New directory for the authentication paths and the root
        #[arg(short, long, value_hint = ValueHint::DirPath)]
        output_dir: PathBuf,
    },

    /// Prove a program's WHIR base and verify it on the host
    ///
    /// The base `prove` proves under its levels, in the same format (7-round
    /// BLAKE3, RAM checked by aligned 8-byte words). The process declares
    /// itself base-only before anything is proved, so no recursion runs.
    /// Prints the phase stamps, the base's seconds, its serialized bytes, the
    /// host verifier's seconds and verdict. Needs a `--features cuda` build to
    /// run on the card.
    #[command(alias = "prove-block-base")]
    ProveBase {
        /// Path to the guest ELF
        #[arg(value_parser, value_hint = ValueHint::FilePath)]
        elf: PathBuf,

        /// The program's private input (the guest reads it with `get_private_input()`)
        #[arg(long, value_hint = ValueHint::FilePath)]
        input: Option<PathBuf>,

        /// Where to write the base proof's rkyv bytes (not written when omitted).
        /// The file has no version: only a build with the same base proof layout
        /// reads it back, and a file made by another build is refused as one of
        /// another shape.
        #[arg(short, long, value_hint = ValueHint::FilePath)]
        output: Option<PathBuf>,

        /// The base hash (b3).
        #[arg(long, value_parser = block_base_family, default_value = "b3")]
        base: String,
    },

    /// Release gate of a design B K / C bundle: verify each proof under a version-7 key with the
    /// K / C walk in its shadow arm (the bundle's replay must equal capture). Passes when every
    /// proof verifies and every record of the bundle is visited; run it under `env -i` with only
    /// PATH and the design B paths (anything else refuses)
    KcReleaseGate {
        /// Path to the trusted guest ELF
        #[arg(value_hint = ValueHint::FilePath)]
        elf: PathBuf,

        /// The version-7 verifier key that pins the bundle
        #[arg(long, value_hint = ValueHint::FilePath)]
        verifier_key: PathBuf,

        /// The same release's bundle for the prover's build (the one the pair's coordinator and
        /// workers read): it must equal this build's in every byte but the build's stamp
        #[arg(long, value_hint = ValueHint::FilePath)]
        prover_bundle: PathBuf,

        /// The published block proofs (the release corpus)
        #[arg(required = true, num_args = 1.., value_hint = ValueHint::FilePath)]
        proofs: Vec<PathBuf>,
    },
}

fn block_pipeline(value: &str) -> Result<String, String> {
    match value {
        "levels" => Ok(value.to_owned()),
        "tree" => Err("--pipeline tree was removed".into()),
        _ => Err("the supported pipeline is levels".into()),
    }
}

fn block_base_family(value: &str) -> Result<String, String> {
    match value {
        "b3" => Ok(value.to_owned()),
        "p1" | "poseidon" | "poseidon1" => Err("the Poseidon1 block base was removed".into()),
        _ => Err("the supported block base is b3".into()),
    }
}

/// Refuse retired options by name even when the invocation is otherwise
/// incomplete. After `--`, command-line arguments are paths.
fn removed_proof_flag<'a>(
    command: Option<&str>,
    args: &'a [std::ffi::OsString],
) -> Option<&'a str> {
    if !matches!(command, Some("prove" | "verify")) {
        return None;
    }

    args.iter()
        .skip(2)
        .take_while(|arg| *arg != "--")
        .filter_map(|arg| arg.to_str())
        .map(|arg| arg.split('=').next().unwrap_or(arg))
        .find(|flag| {
            matches!(
                *flag,
                "--blowup"
                    | "--cells"
                    | "--cycles"
                    | "--elements"
                    | "--whir"
                    | "--continuations"
                    | "--epoch-size-log2"
            )
        })
}

fn main() -> ExitCode {
    env_logger::init();
    prover::alloc_purge::install(allocator::HOOKS);
    let args: Vec<_> = std::env::args_os().collect();
    let invoked = args.get(1).and_then(|arg| arg.to_str());
    let alias = match invoked {
        Some("prove-block") => Some(("prove-block", "prove")),
        Some("verify-block") => Some(("verify-block", "verify")),
        Some("prove-block-base") => Some(("prove-block-base", "prove-base")),
        _ => None,
    };
    if let Some((old, new)) = alias {
        eprintln!("warning: `{old}` is deprecated; use `{new}`");
    }
    let command = alias.map(|(_, new)| new).or(invoked);
    if let Some(flag) = removed_proof_flag(command, &args) {
        eprintln!("{flag} was removed");
        return ExitCode::FAILURE;
    }
    let cli = Cli::parse_from(args);
    if let Commands::Prove {
        ceiling_key: Some(path),
        fixed,
        ..
    } = &cli.command
    {
        match prover::lfm::route2_fixed::read_fixed_key_file(path).and_then(|bytes| {
            prover::lfm::route2_ceiling::set_ceiling_key(&bytes, fixed_request(fixed.as_deref()))
        }) {
            Ok(tuple) => eprintln!("CEILING KEY {tuple}: {}", path.display()),
            Err(e) => {
                eprintln!("--ceiling-key: {e}");
                return ExitCode::FAILURE;
            }
        }
    }
    // Before the first proof: the posture bounds the block prover's memory
    // and selects its grind search.
    if matches!(
        cli.command,
        Commands::Prove { .. }
            | Commands::Verify { .. }
            | Commands::VerifierKey { .. }
            | Commands::FixedKey { .. }
            | Commands::ProveBase { .. }
            | Commands::Worker { .. }
            | Commands::KcReleaseGate { .. }
    ) {
        // A LAMBDA_VM_* or LFM_* word this build does not read refuses the
        // command before anything runs (`prover::env_words`).
        if let Err(why) = prover::env_words::check_environment() {
            eprintln!("{why}");
            return ExitCode::FAILURE;
        }
        for line in posture_lines() {
            eprintln!("{line}");
        }
    }

    if let Commands::Prove {
        no_kc_bundle: true, ..
    }
    | Commands::Worker {
        no_kc_bundle: true, ..
    } = &cli.command
        && let Err(why) = prover::lfm::release_files::allow_no_bundle()
    {
        eprintln!("{why}");
        return ExitCode::FAILURE;
    }

    match cli.command {
        Commands::Estimate {
            elf,
            input,
            compare,
            input2,
        } => match estimate::run(&elf, input.as_ref(), compare.as_ref(), input2.as_ref()) {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("{error}");
                ExitCode::FAILURE
            }
        },
        Commands::Execute {
            elf,
            private_input,
            flamegraph,
            flamegraph_raw,
            flamegraph_checkpoint_cycles,
            cycle_budget,
            cycles,
        } => cmd_execute(
            elf,
            private_input,
            FlamegraphCliOptions {
                path: flamegraph,
                raw: flamegraph_raw,
                checkpoint_cycles: flamegraph_checkpoint_cycles,
            },
            cycle_budget,
            cycles,
        ),
        Commands::Prove {
            elf,
            input,
            output: Some(output),
            compression,
            topology: Some(topology),
            runs,
            fixed,
            verifier_key,
            ..
        } => report_runner(
            read_verifier_key(verifier_key.as_deref())
                .map_err(Into::into)
                .and_then(|key| {
                    cluster_runner::prove(
                        &topology,
                        &elf,
                        input.as_deref(),
                        &output,
                        runs,
                        compression,
                        fixed_request(fixed.as_deref()),
                        key.as_ref(),
                    )
                }),
        ),
        Commands::Prove {
            elf,
            inputs: Some(inputs),
            output_dir: Some(output_dir),
            compression,
            topology: Some(topology),
            fixed,
            verifier_key,
            ..
        } => report_block_levels(cmd_prove_cluster_series(
            &elf,
            &inputs,
            &output_dir,
            &topology,
            compression,
            fixed_request(fixed.as_deref()),
            verifier_key.as_deref(),
        )),
        Commands::Prove {
            elf,
            inputs: Some(inputs),
            output_dir: Some(output_dir),
            time,
            digest,
            compression,
            topology: None,
            fixed,
            ..
        } => report_block_levels(cmd_prove_block_series(
            &elf,
            &inputs,
            &output_dir,
            time,
            digest,
            compression,
            fixed_request(fixed.as_deref()),
        )),
        Commands::Prove {
            elf,
            input,
            output: Some(output),
            time,
            digest,
            compression,
            topology: None,
            fixed,
            ..
        } => report_block_levels(cmd_prove_block_levels(
            &elf,
            input.as_ref(),
            &output,
            time,
            digest,
            compression,
            fixed_request(fixed.as_deref()),
        )),
        // Clap requires `--output` unless `--inputs` is given, `--inputs`
        // requires `--output-dir` and conflicts with `--topology`.
        Commands::Prove { .. } => {
            eprintln!("prove: give --output, or --inputs with --output-dir");
            ExitCode::FAILURE
        }
        Commands::Worker {
            topology,
            id,
            guest: Some(guest),
            input_dir,
            ..
        } => report_runner(cluster_runner::resident_worker(
            &topology,
            id,
            &guest,
            input_dir.as_deref(),
        )),
        Commands::Worker {
            topology,
            id,
            runs,
            input_dir,
            guest: None,
            ..
        } => report_runner(cluster_runner::worker_with_inputs(
            &topology,
            id,
            runs,
            input_dir.as_deref(),
        )),
        Commands::Verify {
            proof,
            elf,
            statement: Some(statement),
            verifier_key,
            ..
        } => match read_verifier_key(verifier_key.as_deref()) {
            Ok(key) => report_runner(
                cluster_runner::verify_with_key(&elf, statement.as_os_str(), &proof, key.as_ref())
                    .map(|line| println!("{line}")),
            ),
            Err(why) => report_block_levels(Err(why)),
        },
        Commands::Verify {
            proof,
            elf,
            chain_config_hash,
            time,
            compression,
            fixed_key,
            fixed_catalog_root,
            entry,
            path,
            repeat,
            more_proofs,
            check_key,
            key_manifest,
            statement: None,
            ..
        } if fixed_key.is_some() || fixed_catalog_root.is_some() => report_block_levels((|| {
            let entry = fixed_key.or(entry).ok_or("missing fixed-key entry")?;
            cmd_verify_fixed(
                &proof,
                &more_proofs,
                &elf,
                &entry,
                time,
                chain_config_hash,
                compression,
                repeat,
                check_key,
                key_manifest.as_deref(),
                fixed_catalog_root.as_ref().zip(path.as_deref()),
            )
        })(
        )),
        Commands::Verify {
            proof,
            elf,
            chain_config_hash,
            time,
            compression,
            verifier_key,
            more_proofs,
            statement: None,
            ..
        } => report_block_levels(cmd_verify_block_levels(
            &proof,
            &more_proofs,
            &elf,
            time,
            chain_config_hash,
            compression,
            verifier_key.as_deref(),
        )),
        Commands::FixedKey {
            elf,
            proof,
            tuple,
            committed_final,
            profile,
            compression,
            block,
            ceiling,
            leaf_cuts,
            output,
        } => report_block_levels((|| -> Result<(), String> {
            let elf = std::fs::read(&elf).map_err(|e| format!("Failed to read ELF file: {e}"))?;
            use prover::lfm::route2_fixed::{
                build_ceiling_key_entry, build_fixed_giant_key_entry, build_fixed_key_entry,
                build_fixed_shape_key_entry,
            };
            let (bytes, line) = match (proof, tuple, profile) {
                (Some(proof), None, None) => {
                    let file = read_block_proof(&proof)?;
                    if !leaf_cuts.is_empty() {
                        build_fixed_giant_key_entry(&elf, &file, compression, &leaf_cuts, block)?
                    } else if ceiling {
                        build_ceiling_key_entry(&elf, &file, compression, block)?
                    } else {
                        build_fixed_key_entry(&elf, &file, compression, block)?
                    }
                }
                (None, Some(tuple), Some(profile)) => build_fixed_shape_key_entry(
                    &elf,
                    tuple,
                    &profile,
                    compression,
                    block,
                    committed_final,
                    ceiling,
                )?,
                _ => return Err("provide either --proof or --tuple with --profile".into()),
            };
            std::fs::write(&output, &bytes)
                .map_err(|e| format!("Failed to write {}: {e}", output.display()))?;
            println!("{line} | {}", output.display());
            Ok(())
        })()),
        Commands::FixedCatalog {
            entries,
            output_dir,
        } => report_block_levels(cmd_fixed_catalog(&entries, &output_dir)),
        Commands::VerifierKey { elf, proof, output } => {
            report_block_levels(cmd_verifier_key(&elf, &proof, &output))
        }
        Commands::ProveBase {
            elf, input, output, ..
        } => cmd_prove_block_base(elf, input, output),
        Commands::KcReleaseGate {
            elf,
            verifier_key,
            prover_bundle,
            proofs,
        } => report_block_levels(cmd_kc_release_gate(
            &elf,
            &verifier_key,
            &prover_bundle,
            &proofs,
        )),
    }
}

/// `kc-release-gate`: the K / C bundle's release gate (`prover::lfm::kc_release::kc_release_gate`).
fn cmd_kc_release_gate(
    elf: &Path,
    key: &Path,
    prover_bundle: &Path,
    proofs: &[PathBuf],
) -> Result<(), String> {
    let prover_bundle = std::fs::read(prover_bundle)
        .map_err(|e| format!("Failed to read {}: {e}", prover_bundle.display()))?;
    let elf = std::fs::read(elf).map_err(|e| format!("Failed to read ELF file: {e}"))?;
    let key = read_verifier_key(Some(key))?.ok_or("no verifier key")?;
    let proofs = proofs
        .iter()
        .map(|p| Ok((p.display().to_string(), read_block_proof(p)?)))
        .collect::<Result<Vec<_>, String>>()?;
    for line in prover::lfm::kc_release::kc_release_gate(&elf, &key, &prover_bundle, &proofs)? {
        println!("{line}");
    }
    Ok(())
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// The exit code of a topology prove that published files it could not check.
const EXIT_NOT_CHECKED: u8 = 3;

/// The TCP runner's exit: its error on stderr, prefixed `cluster:`.
fn report_runner(result: Result<(), cluster_runner::RunError>) -> ExitCode {
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("cluster: {e}");
            if e.is::<cluster_runner::NotChecked>() {
                return ExitCode::from(EXIT_NOT_CHECKED);
            }
            ExitCode::FAILURE
        }
    }
}

fn report_block_levels(result: Result<(), String>) -> ExitCode {
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}

/// `prove --fixed`'s word as the prover's request (none: today's chain).
fn fixed_request(word: Option<&str>) -> prover::lfm::levels::FixedRequest {
    use prover::lfm::levels::FixedRequest;
    match word {
        None => FixedRequest::Off,
        Some("require") => FixedRequest::Require,
        Some("require-committed") => FixedRequest::RequireCommitted,
        Some(_) => FixedRequest::Prefer,
    }
}

fn cmd_prove_block_levels(
    elf: &Path,
    input: Option<&PathBuf>,
    output: &Path,
    time: bool,
    digest: bool,
    compression: Option<ProofCompression>,
    fixed: prover::lfm::levels::FixedRequest,
) -> Result<(), String> {
    let level = compression_setting(compression)?.unwrap_or(ProofCompression::DEFAULT);
    let stream_wrap = prover::lfm::last_level::wrap_stream_setting()?;
    let elf = std::fs::read(elf).map_err(|e| format!("Failed to read ELF file: {e}"))?;
    let input = read_private_input(input)?;
    #[cfg(feature = "jemalloc-stats")]
    let tracker = heap_tracker::HeapTracker::start();

    prove_block_to(
        &elf,
        &input,
        ProofOutput::Replace(output),
        (time, false),
        digest,
        level,
        stream_wrap,
        fixed,
    )?;
    #[cfg(feature = "jemalloc-stats")]
    println!("Peak heap: {} MB", tracker.stop() / (1024 * 1024));
    Ok(())
}

/// A series block: its input and output paths, or its line and why that
/// line names no input, which the series reports FAILED and goes on.
type SeriesBlock = Result<(PathBuf, PathBuf), (String, String)>;

/// A series block whose line names no input: its FAILED line.
fn print_unnamed_block(index: usize, total: &str, (line, why): (String, String)) {
    println!("BLOCK SERIES {index}/{total}: {line} · FAILED after 0.000s: {why}");
}

/// Prove a list or a stream in one process, keeping the pool locked between
/// blocks. Stdin has no total until EOF, so it uses `?` in the block lines.
fn cmd_prove_block_series(
    elf: &Path,
    inputs: &Path,
    output_dir: &Path,
    time: bool,
    digest: bool,
    compression: Option<ProofCompression>,
    fixed: prover::lfm::levels::FixedRequest,
) -> Result<(), String> {
    let level = compression_setting(compression)?.unwrap_or(ProofCompression::DEFAULT);
    let stream_wrap = prover::lfm::last_level::wrap_stream_setting()?;
    let (stdin, total, blocks) = series_blocks(inputs, output_dir)?;
    std::fs::create_dir_all(output_dir)
        .map_err(|e| format!("Failed to create {output_dir:?}: {e}"))?;
    let elf = std::fs::read(elf).map_err(|e| format!("Failed to read ELF file: {e}"))?;
    let series = Instant::now();
    let mut count = 0;
    let mut failed = 0;
    for (index, block) in blocks.enumerate() {
        let index = index + 1;
        count = index;
        let (input, output) = match block? {
            Ok(paths) => paths,
            Err(unnamed) => {
                print_unnamed_block(index, &total, unnamed);
                failed += 1;
                flush_series_line(stdin)?;
                continue;
            }
        };
        let before = ProcMemory::read();
        let wall = Instant::now();
        let lock_before = if stdin {
            prover::block_whir::pinned_pool_lock_seconds()
        } else {
            0.0
        };
        let proved = std::fs::read(&input)
            .map_err(|e| format!("Failed to read private input file {input:?}: {e}"))
            .and_then(|bytes| {
                prove_block_to(
                    &elf,
                    &bytes,
                    ProofOutput::New(&output),
                    (time, stdin),
                    digest,
                    level,
                    stream_wrap,
                    fixed,
                )
            });
        let wall = wall.elapsed().as_secs_f64();
        let lock = if stdin {
            prover::block_whir::pinned_pool_lock_seconds() - lock_before
        } else {
            0.0
        };
        let memory = ProcMemory::read().line(&before);
        let pool = if stdin && lock > 0.0 {
            format!(" · pool lock {lock:.3}s")
        } else {
            String::new()
        };
        match proved {
            Ok((levels, cycles)) => {
                // A stdin series is resident: its one-time pool lock is left out.
                let levels = (levels - lock).max(0.0);
                println!(
                    "BLOCK SERIES {index}/{total}: {} · levels {levels:.3}s · wall {wall:.3}s{pool} · {memory} · cycles {cycles}{} · proof {}",
                    input.display(),
                    bundle_field(),
                    output.display()
                );
            }
            Err(e) => {
                println!(
                    "BLOCK SERIES {index}/{total}: {} · FAILED after {wall:.3}s{pool} · {memory}: {e}",
                    input.display()
                );
                failed += 1;
            }
        }
        flush_series_line(stdin)?;
    }
    println!(
        "BLOCK SERIES DONE: {} of {count} proved in {:.3}s",
        count - failed,
        series.elapsed().as_secs_f64()
    );
    if failed == 0 {
        Ok(())
    } else {
        Err(format!("{failed} block(s) failed"))
    }
}

/// A stdin series flushes each block's line as it is printed.
fn flush_series_line(stdin: bool) -> Result<(), String> {
    if stdin {
        io::stdout()
            .flush()
            .map_err(|e| format!("Failed to flush the block result: {e}"))?;
    }
    Ok(())
}

/// Each block of a series, or the read error that ends it.
type SeriesBlocks<'a> = Box<dyn Iterator<Item = Result<SeriesBlock, String>> + 'a>;

/// The blocks of `--inputs`: whether they come from stdin, their total (`?`
/// for stdin) and each block's input and output paths.
fn series_blocks<'a>(
    inputs: &Path,
    output_dir: &'a Path,
) -> Result<(bool, String, SeriesBlocks<'a>), String> {
    if inputs == Path::new("-") {
        Ok((
            true,
            "?".into(),
            series_lines(io::stdin().lock(), output_dir),
        ))
    } else {
        let list = std::fs::read_to_string(inputs)
            .map_err(|e| format!("Failed to read the input list {inputs:?}: {e}"))?;
        let blocks = series_outputs(&list, output_dir)?;
        let total = blocks.len().to_string();
        Ok((
            false,
            total,
            Box::new(blocks.into_iter().map(|b| Ok(Ok(b)))),
        ))
    }
}

/// A stream's blocks, one an input line as it arrives (blank and `#` lines
/// skipped). A line that names no file, or is not UTF-8, is its position's
/// FAILED block and the series goes on; only a failed read ends it.
fn series_lines<'a>(stream: impl BufRead + 'a, output_dir: &'a Path) -> SeriesBlocks<'a> {
    let blocks = stream
        .split(b'\n')
        .filter_map(|line| match line {
            Ok(bytes) => {
                let text = String::from_utf8_lossy(&bytes).into_owned();
                let utf8 = std::str::from_utf8(&bytes).is_ok();
                is_series_input(&text).then_some(Ok((text, utf8)))
            }
            Err(e) => Some(Err(format!("Failed to read an input path from stdin: {e}"))),
        })
        .enumerate()
        .map(move |(index, line)| {
            line.map(|(text, utf8)| {
                let text = text.trim();
                if utf8 {
                    series_output(text, output_dir, index + 1)
                } else {
                    Err((text.to_owned(), "the input path is not UTF-8".into()))
                }
            })
        });
    Box::new(blocks)
}

/// The block's cycles in millions estimated from its GP2 input's size (a fit
/// over 180 mainnet blocks of 3–117 M cycles; R² 0.78), never below 1.
fn estimated_mcycles(input_bytes: u64) -> f64 {
    (-5.48 + 9.168 * input_bytes as f64 / 1e6).max(1.0)
}

// Below 14 million estimated cycles, the coordinator proves on its own card.
const PAIR_ALONE_BELOW_MCYCLES: f64 = 14.0;

/// The piece bundle a block was proved with, as a verifier's refusal names it.
fn bundle_field() -> String {
    prover::lfm::release_files::bundle_name()
        .map(|name| format!(" · bundle {name}"))
        .unwrap_or_default()
}

/// Prove the input series with one resident coordinator and workers.
fn cmd_prove_cluster_series(
    elf: &Path,
    inputs: &Path,
    output_dir: &Path,
    topology: &Path,
    compression: Option<ProofCompression>,
    fixed: prover::lfm::levels::FixedRequest,
    verifier_key: Option<&Path>,
) -> Result<(), String> {
    let level = compression_setting(compression)?.unwrap_or(ProofCompression::DEFAULT);
    let stream_wrap = prover::lfm::last_level::wrap_stream_setting()?;
    let key = read_verifier_key(verifier_key)?;
    // Read once, within the cluster's limit: the pair and the local blocks
    // prove the same bytes ([`cluster_runner::ResidentCoordinator::elf`]).
    let elf =
        cluster_runner::read_guest_elf(elf).map_err(|e| format!("Failed to read ELF file: {e}"))?;
    let (stdin, total, blocks) = series_blocks(inputs, output_dir)?;
    std::fs::create_dir_all(output_dir)
        .map_err(|e| format!("Failed to create {output_dir:?}: {e}"))?;
    // Route 2 pair, piece 5: a fixed series' coordinator may run with no card list (its closing
    // levels are one card's); every other series names card 0.
    let cards = std::env::var("LAMBDA_VM_CARDS").unwrap_or_else(|_| {
        if fixed == prover::lfm::levels::FixedRequest::Off {
            "0".into()
        } else {
            String::new()
        }
    });
    let mut coordinator =
        cluster_runner::ResidentCoordinator::new(topology, elf, level, &cards, key.as_ref(), fixed)
            .map_err(|e| format!("cluster: {e}"))?;
    let series = Instant::now();
    let mut count = 0;
    let mut failed = 0;
    for (index, block) in blocks.enumerate() {
        let index = index + 1;
        count = index;
        let (input, output) = match block? {
            Ok(paths) => paths,
            Err(unnamed) => {
                print_unnamed_block(index, &total, unnamed);
                failed += 1;
                flush_series_line(stdin)?;
                continue;
            }
        };
        let before = ProcMemory::read();
        let wall = Instant::now();
        let lock_before = prover::block_whir::pinned_pool_lock_seconds();
        let size = std::fs::metadata(&input).map_or(0, |m| m.len());
        let pair = estimated_mcycles(size) >= PAIR_ALONE_BELOW_MCYCLES;
        let mode = if pair { "pair" } else { "alone" };
        let proved = if pair && fixed != prover::lfm::levels::FixedRequest::Off {
            // Route 2 pair, piece 5: the pair's fixed chain and its file (version 8).
            coordinator
                .prove_fixed_file_to(&input, &output, fixed)
                .map_err(|e| e.to_string())
        } else if pair {
            coordinator
                .prove_file_unchecked_to(&input, &output)
                .map_err(|e| e.to_string())
        } else {
            std::fs::read(&input)
                .map_err(|e| format!("Failed to read private input file {input:?}: {e}"))
                .and_then(|bytes| {
                    prove_block_to(
                        coordinator.elf(),
                        &bytes,
                        ProofOutput::New(&output),
                        (false, true),
                        false,
                        level,
                        stream_wrap,
                        fixed,
                    )
                })
        };
        let wall = wall.elapsed().as_secs_f64();
        let lock = prover::block_whir::pinned_pool_lock_seconds() - lock_before;
        let memory = ProcMemory::read().line(&before);
        let pool = if lock > 0.0 {
            format!(" · pool lock {lock:.3}s")
        } else {
            String::new()
        };
        match proved {
            Ok((levels, cycles)) => {
                // One resident coordinator: a one-time pool lock is left out.
                let levels = (levels - lock).max(0.0);
                println!(
                    "BLOCK SERIES {index}/{total}: {} · levels {levels:.3}s · wall {wall:.3}s{pool} · {memory} · cycles {cycles} · {mode} · input {size} B{} · proof {}",
                    input.display(),
                    bundle_field(),
                    output.display()
                );
            }
            Err(e) => {
                println!(
                    "BLOCK SERIES {index}/{total}: {} · FAILED after {wall:.3}s{pool} · {memory}: {e}",
                    input.display()
                );
                failed += 1;
            }
        }
        flush_series_line(stdin)?;
        coordinator.purge();
    }
    println!(
        "BLOCK SERIES DONE: {} of {count} proved in {:.3}s",
        count - failed,
        series.elapsed().as_secs_f64()
    );
    if failed == 0 {
        Ok(())
    } else {
        Err(format!("{failed} block(s) failed"))
    }
}

fn is_series_input(line: &str) -> bool {
    let line = line.trim();
    !line.is_empty() && !line.starts_with('#')
}

fn series_output(line: &str, output_dir: &Path, index: usize) -> SeriesBlock {
    let input = PathBuf::from(line);
    let stem = input
        .file_stem()
        .ok_or_else(|| (line.to_owned(), format!("the input {line:?} names no file")))?
        .to_string_lossy();
    let output = output_dir.join(format!("{index:03}-{stem}.proof"));
    Ok((input, output))
}

/// Read a file list before proving, so an invalid path fails the whole list.
fn series_outputs(list: &str, output_dir: &Path) -> Result<Vec<(PathBuf, PathBuf)>, String> {
    let blocks = list
        .lines()
        .filter(|line| is_series_input(line))
        .enumerate()
        .map(|(index, line)| series_output(line.trim(), output_dir, index + 1))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|(_, why)| why)?;
    if blocks.is_empty() {
        return Err("the input list names no input".into());
    }
    Ok(blocks)
}

/// The process's and the machine's memory, read from `/proc` (Linux; every
/// field `None` elsewhere): resident set and its peak, free memory, and the
/// compaction stalls and transparent huge page fallbacks counted so far.
struct ProcMemory {
    rss_kib: Option<u64>,
    hwm_kib: Option<u64>,
    free_kib: Option<u64>,
    compact_stall: Option<u64>,
    thp_fault_fallback: Option<u64>,
}

impl ProcMemory {
    fn read() -> Self {
        let field = |text: &Option<String>, key: &str| {
            text.as_deref()?
                .lines()
                .find_map(|l| l.strip_prefix(key))
                .and_then(|rest| rest.split_whitespace().next()?.parse().ok())
        };
        let status = std::fs::read_to_string("/proc/self/status").ok();
        let meminfo = std::fs::read_to_string("/proc/meminfo").ok();
        let vmstat = std::fs::read_to_string("/proc/vmstat").ok();
        Self {
            rss_kib: field(&status, "VmRSS:"),
            hwm_kib: field(&status, "VmHWM:"),
            free_kib: field(&meminfo, "MemFree:"),
            compact_stall: field(&vmstat, "compact_stall "),
            thp_fault_fallback: field(&vmstat, "thp_fault_fallback "),
        }
    }

    /// `rss … · peak … · memfree … · compact_stall +n · thp_fault_fallback +n`,
    /// the counters as their change since `before`.
    fn line(&self, before: &Self) -> String {
        let gib = |kib: Option<u64>| {
            kib.map_or_else(
                || "n/a".to_string(),
                |k| format!("{:.2} GiB", k as f64 / f64::from(1u32 << 20)),
            )
        };
        let delta = |now: Option<u64>, then: Option<u64>| match (now, then) {
            (Some(now), Some(then)) => format!("+{}", now.saturating_sub(then)),
            _ => "n/a".to_string(),
        };
        format!(
            "rss {} · peak {} · memfree {} · compact_stall {} · thp_fault_fallback {}",
            gib(self.rss_kib),
            gib(self.hwm_kib),
            gib(self.free_kib),
            delta(self.compact_stall, before.compact_stall),
            delta(self.thp_fault_fallback, before.thp_fault_fallback),
        )
    }
}

/// Where [`prove_block_to`] writes its file.
#[derive(Clone, Copy)]
enum ProofOutput<'a> {
    /// One-shot `--output`: written over, as a rerun expects.
    Replace(&'a Path),
    /// A series position, which restarts at 1: refused before the proof if
    /// the path exists, then published only while it is still absent, from a
    /// synced temporary file ([`cluster_runner::publish_new`]). An earlier
    /// proof is never truncated, and an interruption leaves no partial file.
    New(&'a Path),
}

/// Prove one block and write its published file to `output`, with `prove`'s
/// lines. Returns the levels driver's raw clock and the guest cycle count.
#[allow(clippy::too_many_arguments)]
fn prove_block_to(
    elf: &[u8],
    input: &[u8],
    output: ProofOutput<'_>,
    timing: (bool, bool),
    digest: bool,
    level: ProofCompression,
    stream_wrap: bool,
    fixed: prover::lfm::levels::FixedRequest,
) -> Result<(f64, u64), String> {
    use prover::lfm::levels::prove_blake3_block_compression_fixed;
    use prover::lfm::levels_file::BlockLevelsFile;

    if let ProofOutput::New(output) = output {
        cluster_runner::ensure_absent(output).map_err(|e| e.to_string())?;
    }
    let run = prove_blake3_block_compression_fixed(elf, input, level, stream_wrap, fixed)
        .map_err(|e| format!("Block proof failed: {e}"))?;
    let end = run.proving_seconds();
    // G0 (measure only): per level its prove, its build (prepare, commit of
    // the prepared stacks, cells, place), its rows and binding, both modes.
    for (k, level) in run.levels.iter().enumerate() {
        let a = &level.build.artifacts;
        let rows: u64 = a.table_num_vars.iter().map(|&v| 1u64 << v).sum();
        let clock = run.times.levels.get(k);
        let build = run.times.builds.get(k);
        println!(
            "G0 LEVEL {}: prep {:?} rows {rows} tables {} prove {:.3} end {:.3} | build prepare {:.3} commit {:.3} cells {} place {:?}",
            k + 1,
            a.prep,
            a.table_num_vars.len(),
            clock.map_or(0.0, |c| c.prove),
            clock.map_or(0.0, |c| c.end),
            build.map_or(0.0, |b| b.prepare),
            build.map_or(0.0, |b| b.commit),
            build.map_or(0, |b| b.cells),
            build.map(|b| b.place),
        );
    }
    // The file follows the run's chain (one decision with its leaf and chain): route 2's fixed
    // file (version 6) for a fixed run, today's otherwise.
    let pinned = run.is_fixed();
    let (bytes, file) = if pinned {
        (
            prover::lfm::pinned_poc::pinned_poc_report(elf, &run, level)?,
            None,
        )
    } else {
        let file = BlockLevelsFile::of_compression(&run, level)?;
        (file.to_published_bytes(level)?, Some(file))
    };
    println!(
        "G0 RESULT: mode {} proving {end:.3} file_bytes {}",
        if pinned { "pinned" } else { "control" },
        bytes.len()
    );
    let output = match output {
        ProofOutput::Replace(output) => {
            std::fs::write(output, &bytes)
                .map_err(|e| format!("Failed to write {output:?}: {e}"))?;
            output
        }
        ProofOutput::New(output) => {
            cluster_runner::publish_new(output, &bytes)
                .map_err(|e| format!("Failed to publish {output:?}: {e}"))?;
            output
        }
    };
    eprintln!("Block proof written to {output:?} ({} bytes)", bytes.len());
    if let Some(file) = &file {
        println!("Output: {}", hex(&file.statement.public_output));
        if digest {
            println!(
                "BLOCK LAST LEVEL DIGEST: {} (blake3 of the last-level file's {} bytes)",
                &blake3::hash(&file.last_level).to_hex()[..32],
                file.last_level.len()
            );
        }
    }
    let (time, series_timing) = timing;
    if time {
        if pinned {
            // Each opening holds one WHIR chain per polynomial or folded run.
            let base = (&run.base_proof.proof, &run.base_proof.prepared);
            let levels = run
                .proofs
                .iter()
                .map(|level| (&level.proof, &level.prepared));
            let chains: Vec<usize> = std::iter::once(base)
                .chain(levels)
                .map(|(proof, prepared)| {
                    proof
                        .columns
                        .iter()
                        .chain(prepared)
                        .chain(proof.preprocessed.iter())
                        .map(|opening| opening.polys.len())
                        .sum()
                })
                .collect();
            let total: usize = chains.iter().sum();
            eprintln!("BLOCK WHIR CHAINS: M {total} · base and levels {chains:?}");
            if cfg!(all(feature = "security-160", feature = "route2-160"))
                && level.requested() == ProofCompression::Five
                && total > 0
            {
                let floor = 160.77 - (total as f64).log2();
                eprintln!("BLOCK WHIR JOHNSON FLOOR: {floor:.4} bits over {total} chains");
            }
        }
        let base = &run.base_stamps;
        eprintln!("BLOCK BASE: {:.3}s", run.times.base);
        eprintln!(
            "BLOCK PHASES: execute {:.3} · build {:.3} · prep {:.3} · A {:.3} · B {:.3}",
            base.execute, base.build, base.prep, base.phase_a, base.phase_b,
        );
        for (index, level) in run.times.levels.iter().enumerate() {
            eprintln!(
                "BLOCK LEVEL {}: execute {:.3} · fill {:.3} · prove {:.3} · end {:.3}",
                index + 1,
                level.executed - level.execute_from,
                level.fill,
                level.prove,
                level.end,
            );
        }
        // Level 1's chain on the driver's clock (route-2 B7a diagnostics): when the base ended,
        // the plan and the program were ready (walk, compile, validation), when its execution
        // started and its pieces landed (the packer's words and each wave), and the executor's
        // own split.
        {
            let t = &run.times;
            let l = &t.landing;
            let l1 = t.levels.first();
            let busy: f64 = l.landed.iter().map(|&(_, _, s)| s).sum();
            let last = l
                .landed
                .iter()
                .map(|&(_, at, s)| at + s)
                .fold(l.front.0 + l.front.1, f64::max);
            let last_arrival = l.arrivals.iter().map(|&(_, at)| at).fold(0.0, f64::max);
            eprintln!(
                "BLOCK LEVEL 1 CHAIN: base end {:.3} · planned {:.3} · emitted {:.3} · emit walk/compile/validate {:.3}/{:.3}/{:.3} · plan split {:?} · compile split {:?} · builder end {:?} · execute from {:.3} · setup {:.3} · front at {:.3} wave {:.3} · last arrival {:.3} · words {} groups {:.3}s · pieces {} waves {:.3}s · last piece end {:.3} · executed {:.3} · execute tail {:.3}",
                t.base,
                t.planned,
                t.emitted,
                t.emit_split.0,
                t.emit_split.1,
                t.emit_split.2,
                t.plan_split,
                t.compile_split,
                t.builder_end,
                l1.map_or(0.0, |x| x.execute_from),
                l.setup,
                l.front.0,
                l.front.1,
                last_arrival,
                l.words.0,
                l.words.1,
                l.landed.len(),
                busy,
                last,
                l1.map_or(0.0, |x| x.executed),
                t.execute_tail,
            );
            if let Some(x) = &t.level1_exec {
                eprintln!("BLOCK LEVEL 1 EXEC SPLIT: {x:?}");
            }
        }
        for (index, level) in run.levels.iter().enumerate() {
            let nv = &level.build.artifacts.table_num_vars;
            let padded: u64 = nv.iter().map(|&v| 1u64 << v).sum();
            eprintln!(
                "BLOCK LEVEL {} ROWS: {} instrs · padded rows {padded} over {} tables · largest 2^{}",
                index + 1,
                level.program.instrs.len(),
                nv.len(),
                nv.iter().max().copied().unwrap_or(0)
            );
        }
        let bins = format!("{:?}", prover::block_whir::BlockFormat::DEFAULT.argue);
        let base_bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&run.base_proof)
            .map(|b| b.len())
            .unwrap_or(0);
        eprintln!("BLOCK BASE BYTES: {base_bytes} · argue {bins}");
        for (name, rows) in run.call_table_rows() {
            eprintln!("BLOCK CALL TABLE {name}: {rows} rows");
        }
        eprintln!("BLOCK SECURITY: {}", prover::security_posture::name());
    }
    if time && !series_timing {
        println!("Cycles: {}", run.base_stamps.executor.cycles);
        println!("Proving time: {end:.3}s (the levels driver's clock, base and recursion levels)");
    }
    Ok((end, run.base_stamps.executor.cycles))
}

fn read_block_proof(proof: &Path) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    File::open(proof)
        .and_then(|file| {
            file.take(MAX_PUBLISHED_BYTES as u64 + 1)
                .read_to_end(&mut bytes)
        })
        .map_err(|e| format!("Failed to read block proof: {e}"))?;
    if bytes.len() > MAX_PUBLISHED_BYTES {
        return Err(format!(
            "the block proof exceeds {MAX_PUBLISHED_BYTES} bytes"
        ));
    }
    Ok(bytes)
}

fn parse_block_proof(
    bytes: &[u8],
    expected: Option<ProofCompression>,
) -> Result<(bool, ProofCompression, BlockLevelsFile), String> {
    let range = BlockLevelsFile::is_range_published(bytes);
    let (level, file) = if range {
        BlockLevelsFile::from_range_published(bytes, expected)?
    } else {
        BlockLevelsFile::from_published(bytes, expected)?
    };
    Ok((range, level, file))
}

fn cmd_verifier_key(elf: &Path, proofs: &[PathBuf], output: &Path) -> Result<(), String> {
    let elf = std::fs::read(elf).map_err(|e| format!("Failed to read ELF file: {e}"))?;
    let mut key = VerifierKey::from_elf(&elf)?;
    let elf_stacks = key.stack_count();
    let mut accepted = 0;
    for proof in proofs {
        let mut verify = || {
            let bytes = read_block_proof(proof)?;
            let (range, level, file) = parse_block_proof(&bytes, None)?;
            key.add_proof(&elf, &file, level, range)
        };
        match verify() {
            Ok(()) => accepted += 1,
            Err(why) => eprintln!("{}: REFUSED: {why}", proof.display()),
        }
    }
    if !proofs.is_empty() && accepted == 0 {
        return Err("no proof accepted".into());
    }
    let dir = output
        .parent()
        .filter(|dir| !dir.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut temp = tempfile::NamedTempFile::new_in(dir)
        .map_err(|e| format!("Failed to create temporary verifier key: {e}"))?;
    temp.write_all(&key.to_bytes())
        .map_err(|e| format!("Failed to write verifier key: {e}"))?;
    temp.persist(output)
        .map_err(|e| format!("Failed to publish verifier key {}: {e}", output.display()))?;
    println!(
        "Built {} verifier key entries from {elf_stacks} ELF stack variant(s) and {accepted} accepted proof(s)",
        key.stack_count(),
    );
    if accepted != proofs.len() {
        return Err(format!(
            "wrote the verifier key with {accepted} of {} supplied proofs accepted",
            proofs.len()
        ));
    }
    Ok(())
}

fn read_verifier_key(path: Option<&Path>) -> Result<Option<VerifierKey>, String> {
    path.map(|path| {
        let bytes = std::fs::read(path)
            .map_err(|e| format!("Failed to read verifier key {}: {e}", path.display()))?;
        VerifierKey::from_bytes(&bytes)
            .map_err(|e| format!("Invalid verifier key {}: {e}", path.display()))
    })
    .transpose()
}

fn fixed_key_tuple(word: &str) -> Result<[u8; 6], String> {
    let error = || "expected six counts (0–255) in K-C-W-E-F-P order".to_owned();
    word.split('-')
        .map(str::parse::<u8>)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| error())?
        .try_into()
        .map_err(|_| error())
}

fn fixed_catalog_root(word: &str) -> Result<CatalogDigest, String> {
    let width = prover::lfm::route2_key_catalog::DIGEST_BYTES * 2;
    let error = || format!("expected a {width}-digit hexadecimal fixed catalog root");
    if word.len() != width || !word.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(error());
    }
    let mut root = [0; prover::lfm::route2_key_catalog::DIGEST_BYTES];
    for (i, byte) in root.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&word[2 * i..2 * i + 2], 16).map_err(|_| error())?;
    }
    Ok(root)
}

fn cmd_fixed_catalog(entries: &[PathBuf], output: &Path) -> Result<(), String> {
    use prover::lfm::route2_fixed::read_fixed_key_file;
    use prover::lfm::route2_key_catalog::FixedCatalog;

    let start = Instant::now();
    let bytes = entries
        .iter()
        .map(|path| read_fixed_key_file(path))
        .collect::<Result<Vec<_>, _>>()?;
    let catalog = FixedCatalog::build(&bytes)?;
    let build_ms = start.elapsed().as_secs_f64() * 1e3;
    std::fs::create_dir(output)
        .map_err(|e| format!("fixed catalog directory {}: {e}", output.display()))?;
    for (i, path) in catalog.paths.iter().enumerate() {
        let file = output.join(format!("{i}.r2cp"));
        std::fs::write(&file, path)
            .map_err(|e| format!("fixed catalog path {}: {e}", file.display()))?;
    }
    let root = hex(&catalog.root);
    std::fs::write(output.join("root"), format!("{root}\n"))
        .map_err(|e| format!("fixed catalog root: {e}"))?;
    println!(
        "FIXED CATALOG ROOT: {root} | {} entries | build {build_ms:.3} ms",
        entries.len()
    );
    Ok(())
}

/// `verify --fixed-key`: route 2's fixed-key verifier (piece 9). The entry is loaded once; each
/// file (the first, then `--more-proofs`) prints `FIXED VERIFY ACCEPTED`; with `--time`, the
/// read, the entry's load, and each file's first verify and warm median.
#[allow(clippy::too_many_arguments)]
fn cmd_verify_fixed(
    proof: &Path,
    more: &[PathBuf],
    elf: &Path,
    entry: &Path,
    time: bool,
    chain_config_hash: Option<ChainConfigHash>,
    expected: Option<ProofCompression>,
    repeat: usize,
    check_key: bool,
    key_manifest: Option<&Path>,
    catalog: Option<(&CatalogDigest, &Path)>,
) -> Result<(), String> {
    use prover::lfm::route2_fixed::LoadedFixedKey;
    use prover::lfm::route2_key_catalog::{authenticate_entry, read_path};

    let read = Instant::now();
    let elf = std::fs::read(elf).map_err(|e| format!("Failed to read ELF file: {e}"))?;
    let entry = prover::lfm::route2_fixed::read_fixed_key_file(entry)?;
    let authenticated = if let Some((root, path)) = catalog {
        let start = Instant::now();
        let authenticated = authenticate_entry(root, &entry, &read_path(path)?)?;
        if time {
            let ms = start.elapsed().as_secs_f64() * 1e3;
            println!("FIXED CATALOG AUTH: {ms:.3} ms");
        }
        Some(authenticated)
    } else {
        None
    };
    let manifest = key_manifest
        .map(prover::lfm::route2_fixed::read_key_manifest_file)
        .transpose()?;
    let read = read.elapsed().as_secs_f64();
    let load = Instant::now();
    let key = match authenticated {
        Some(entry) => LoadedFixedKey::load_with_catalog(entry, &elf, expected, check_key)?,
        None => LoadedFixedKey::load_with_manifest(
            &entry,
            &elf,
            expected,
            check_key,
            manifest.as_deref(),
        )?,
    };
    let load_s = load.elapsed().as_secs_f64();
    if time {
        println!(
            "FIXED KEY LOAD: read {read:.4} s | entry load {load_s:.3} s | check-key {check_key} \
             | keyed {} | tuple {} | entry {} B | RAYON_NUM_THREADS {}",
            key.keyed(),
            key.tuple_name(),
            entry.len(),
            std::env::var("RAYON_NUM_THREADS").unwrap_or_else(|_| "unset".into())
        );
    }
    for path in std::iter::once(proof).chain(more.iter().map(PathBuf::as_path)) {
        // Bounded like today's verify (final reviews, Opus M4): at most the published cap is read.
        let bytes = read_block_proof(path)?;
        let (first_s, warm, accepted) = prover::lfm::route2_fixed::time_fixed_verify_samples(
            &key,
            &bytes,
            chain_config_hash,
            repeat,
        )
        .map_err(|e| format!("{}: {e}", path.display()))?;
        let warm_s = warm.get(warm.len() / 2).copied().unwrap_or(first_s);
        let warm_max = warm.last().copied().unwrap_or(first_s);
        println!(
            "FIXED VERIFY ACCEPTED ({} B) {}",
            bytes.len(),
            path.display()
        );
        println!("Chain configuration hash: {}", accepted.chain_config_hash);
        println!("Output: {}", hex(&accepted.output));
        if time {
            println!(
                "FIXED VERIFY TIME: {} | first verify {:.2} ms | warm median {:.2} ms over {repeat} | warm max {:.2} ms",
                path.display(),
                first_s * 1e3,
                warm_s * 1e3,
                warm_max * 1e3,
            );
        }
    }
    Ok(())
}

fn cmd_verify_block_levels(
    proof: &Path,
    more: &[PathBuf],
    elf: &Path,
    time: bool,
    chain_config_hash: Option<ChainConfigHash>,
    expected: Option<ProofCompression>,
    verifier_key: Option<&Path>,
) -> Result<(), String> {
    use prover::lfm::verify_stamps;

    let read = Instant::now();
    let elf = std::fs::read(elf).map_err(|e| format!("Failed to read ELF file: {e}"))?;
    let key = read_verifier_key(verifier_key)?;
    let mut read = Some(read);
    for (i, proof) in std::iter::once(proof)
        .chain(more.iter().map(PathBuf::as_path))
        .enumerate()
    {
        let t_read = read.take().unwrap_or_else(Instant::now);
        let bytes = read_block_proof(proof)?;
        let read = t_read.elapsed().as_secs_f64();
        let start = Instant::now();
        let (range, level, file) = parse_block_proof(&bytes, expected)?;
        // The public output's chain configuration is checked before the proof.
        let verify = || {
            if let Some(key) = &key {
                key.verify_ethrex(&elf, &file, level, range, chain_config_hash)
            } else if range {
                file.verify_range_compression_ethrex(&elf, level, chain_config_hash)
            } else {
                file.verify_compression_ethrex(&elf, level, chain_config_hash)
            }
        };
        let chains_before = prover::chains_verified();
        let verdict = if time {
            let (verdict, stamps, census) = verify_stamps::record_with_census(verify);
            print_verify_steps(read, &stamps);
            for line in &census {
                println!("VERIFY CENSUS: {line}");
            }
            verdict
        } else {
            verify()
        };
        let output = verdict.map_err(|e| format!("Verification failed: {e}"))?;
        eprintln!("Verification succeeded!");
        println!(
            "WHIR opening chains verified: {}",
            prover::chains_verified() - chains_before
        );
        println!("Chain configuration hash: {}", output.chain_config_hash);
        println!("Output: {}", hex(&file.statement.public_output));
        if time {
            println!("Verification time: {:.3}s", start.elapsed().as_secs_f64());
        }
        if !more.is_empty() {
            println!(
                "VERIFY FILE {i} {}: verified in {:.3}s",
                proof.display(),
                start.elapsed().as_secs_f64()
            );
        }
    }
    Ok(())
}

/// `verify --time`'s step lines: the input files read (before the
/// verification time starts), then each step the verifier stamped, in order,
/// with the process's resident set and peak after it, then their sum.
fn print_verify_steps(read: f64, stamps: &[prover::lfm::verify_stamps::VerifyStamp]) {
    let gib = |bytes: Option<u64>| {
        bytes.map_or_else(
            || "n/a".to_string(),
            |b| format!("{:.2} GiB", b as f64 / f64::from(1u32 << 30)),
        )
    };
    println!("VERIFY STEP: read input files {read:.3}s (before the verification time)");
    for s in stamps {
        // A part of a step reported when the step returned carries no
        // memory reading: the step's last part carries the step's.
        let memory = match (s.resident, s.peak) {
            (None, None) => String::new(),
            (resident, peak) => format!(" · resident {} · peak {}", gib(resident), gib(peak)),
        };
        println!("VERIFY STEP: {} {:.3}s{memory}", s.step, s.secs);
    }
    println!(
        "VERIFY STEPS: {} stamped, {:.3}s in all",
        stamps.len(),
        stamps.iter().map(|s| s.secs).sum::<f64>()
    );
}

/// `prove-base`: the default block's base proof (the one `prove` proves
/// under its levels), then its host verification. The process declares
/// base-only first (`prover::base_only`), so its recursion entry points
/// refuse to run.
fn cmd_prove_block_base(
    elf_path: PathBuf,
    input_path: Option<PathBuf>,
    output_path: Option<PathBuf>,
) -> ExitCode {
    use prover::lfm::block_settings::base_line;
    use stark::proof::options::BaseFormat;
    prover::base_only::declare();
    let (format, opts, options) = match prover::lfm::levels::default_block_base() {
        Ok(base) => base,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };
    let elf_data = match std::fs::read(&elf_path) {
        Ok(data) => data,
        Err(e) => {
            eprintln!("Failed to read ELF file: {e}");
            return ExitCode::FAILURE;
        }
    };
    let input = match read_private_input(input_path.as_ref()) {
        Ok(input) => input,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };
    eprintln!("{}", base_line(&format.zf.base));
    if format.zf.base == BaseFormat::B3_WHIR {
        eprintln!(
            "BLOCK BASE FINAL POLY: {:?}",
            prover::block_whir::B3_BASE_FINAL
        );
        eprintln!("BLOCK BASE CAP: {}", prover::block_whir::B3_BASE_CAP);
        eprintln!(
            "BLOCK BASE GROUP POLYS: {} · tag {}",
            format.group_polys,
            String::from_utf8_lossy(&prover::block_whir::block_format_tag(&format))
        );
        eprintln!(
            "BLOCK BASE ROUNDS: {:?} · card drop {}",
            format.b3_rounds, options.drop_levels
        );
        eprintln!("BLOCK BASE GKR LADDER: {:?}", format.argue.ladder());
    }
    eprintln!(
        "BLOCK BASE ONLY: base {:?} · group {:?} · blowup {} · leaves {:?} · trees {:?} · no \
         recursion in this process",
        format.zf.base.hash,
        format.group,
        format.zf.whir_blowup,
        format.zf.whir_leaves,
        format.zf.whir_trees,
    );
    #[cfg(feature = "cuda")]
    stark::grinding::reset_gpu_grind_calls();
    // The allocator watermark `prove` runs its base under
    // (`LAMBDA_VM_ALLOC_WATERMARK`), so the base's memory behaves as there.
    let watermark = prover::alloc_purge::start_watermark(prover::block_whir::memory_target_bytes());
    let t = Instant::now();
    // The default format argues local lookups per group: its proof type
    // carries every group's local argue.
    let proved = prover::block_whir::prove_block_whir_local_observed_groups(
        &elf_data,
        &input,
        &opts,
        &format,
        &options,
        &|_, _| {},
        &|_| {},
    );
    let base_secs = t.elapsed().as_secs_f64();
    // The base's allocator peak (`ALLOC PEAK base`, as `prove` prints it).
    if let Some(peak) = prover::alloc_purge::peak_window() {
        eprintln!("ALLOC PEAK base: {peak}");
    }
    drop(watermark);
    let (proof, stamps) = match proved {
        Ok(proved) => proved,
        Err(e) => {
            eprintln!("Base proof failed: {e:?}");
            return ExitCode::FAILURE;
        }
    };
    eprint!("{}", stamps.report());
    #[cfg(feature = "cuda")]
    eprintln!(
        "BLOCK BASE GRINDS ON THE CARD: keccak {} · b3 {}",
        stark::grinding::gpu_grind_calls(),
        stark::grinding::gpu_grind_calls_b3()
    );
    #[cfg(feature = "cuda")]
    eprintln!(
        "BLOCK BASE HOST COMMITS: {} (stacked commits the card declined)",
        prover::block_whir::host_commit_fallbacks()
    );
    if format.zf.base == BaseFormat::B3_WHIR {
        let (host_encodes, claim_batches, tiled) = prover::block_whir::round_form_counts();
        eprintln!(
            "BLOCK BASE ROUND FORM: {:?} · successors encoded on the host {host_encodes} · \
             shift-claim batches on the card {claim_batches} · row-tiled {tiled}",
            format.b3_rounds
        );
        let (from_stacks, reencoded) = prover::block_whir::coset_counts();
        eprintln!(
            "BLOCK BASE COSET OPENINGS: from the stacks {from_stacks} · re-encoded {reencoded} \
             (round-0 openings of coset-ordered trees)"
        );
    }
    {
        let (host, one_copy, per_point) = prover::block_whir::final_message_reads();
        eprintln!(
            "BLOCK BASE FINAL READS: one-copy {one_copy} · host {host} · per-point {per_point} (final \
             rounds' message reads)"
        );
    }
    let bytes = match rkyv::to_bytes::<rkyv::rancor::Error>(&proof) {
        Ok(bytes) => bytes.to_vec(),
        Err(e) => {
            eprintln!("Failed to serialize the base proof: {e}");
            return ExitCode::FAILURE;
        }
    };
    let digest = blake3::hash(&bytes).to_hex();
    if let Some(path) = &output_path
        && let Err(e) = std::fs::write(path, &bytes)
    {
        eprintln!("Failed to write {path:?}: {e}");
        return ExitCode::FAILURE;
    }
    let t = Instant::now();
    let verified = prover::block_whir::verify_block_whir(&proof, &elf_data, &opts, &format);
    let verify_secs = t.elapsed().as_secs_f64();
    let verdict = match &verified {
        Ok(true) => "verified".to_string(),
        Ok(false) => "REFUSED".to_string(),
        Err(e) => format!("ERROR {e:?}"),
    };
    println!(
        "BLOCK BASE ONLY RESULT: base {:?} · prove {base_secs:.3} s · phase A {:.3} s · phase B \
         {:.3} s · proof {} bytes (blake3 {}) · host verify {verify_secs:.3} s {verdict} · peak \
         VmHWM {}",
        format.zf.base.hash,
        stamps.phase_a,
        stamps.phase_b,
        bytes.len(),
        &digest[..32],
        vm_hwm().unwrap_or_else(|| "unread".to_string()),
    );
    if matches!(verified, Ok(true)) {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

/// This process's peak resident set (`VmHWM`, Linux), as `/proc` prints it.
fn vm_hwm() -> Option<String> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    status
        .lines()
        .find(|l| l.starts_with("VmHWM:"))
        .map(|l| l["VmHWM:".len()..].trim().to_string())
}

fn read_private_input(path: Option<&PathBuf>) -> Result<Vec<u8>, String> {
    match path {
        Some(path) => {
            eprintln!("Reading private input file...");
            std::fs::read(path).map_err(|e| format!("Failed to read private input file: {e}"))
        }
        None => Ok(vec![]),
    }
}

/// Write the flamegraph's current (possibly partial) folded output to
/// `output_path`, replacing any previous contents. Used both for the final
/// write and for periodic checkpoints during a long run.
///
/// Writes to a `tempfile` in the same directory, flushes it, then persists
/// (renames) it over `output_path` — the whole file is replaced atomically,
/// so a kill mid-write can never leave `output_path` empty or torn (the
/// previous good checkpoint stays put until the new one is fully on disk).
fn write_flamegraph_checkpoint(
    output_path: &PathBuf,
    generator: &FlamegraphGenerator,
    raw: bool,
) -> Result<(), String> {
    let dir = output_path.parent().unwrap_or_else(|| Path::new("."));
    let tmp = tempfile::NamedTempFile::new_in(dir)
        .map_err(|e| format!("Failed to create temp output file: {e}"))?;

    let mut writer = BufWriter::new(tmp.as_file());
    let result = if raw {
        generator.write_folded_raw(&mut writer)
    } else {
        generator.write_folded(&mut writer)
    };
    result.map_err(|e| format!("Failed to write flamegraph output: {e:?}"))?;
    writer
        .flush()
        .map_err(|e| format!("Failed to flush flamegraph output: {e}"))?;
    drop(writer);

    tmp.persist(output_path)
        .map_err(|e| format!("Failed to replace {output_path:?} with temp output: {e}"))?;
    Ok(())
}

/// Flamegraph-related flags grouped so `cmd_execute` doesn't need a flat
/// 8-argument signature.
struct FlamegraphCliOptions {
    path: Option<PathBuf>,
    raw: bool,
    checkpoint_cycles: Option<u64>,
}

/// One tally per [`Accelerator`] variant, printed by `execute --cycles`.
#[derive(Default)]
struct AccelCounts {
    /// KECCAK rows: `⌊len / 136⌋ + 1` per Keccak-256 call.
    keccak: u64,
    /// Keccak-256 (buffer) calls; their permutations are counted in `keccak`.
    keccak256: u64,
    ecrec: u64,
    /// SHA-256 compressions: one call each.
    sha256: u64,
    /// BLS12-381 field calls: base field, and its quadratic extension.
    fp381: u64,
    fp2_381: u64,
    fp254: u64,
    fp2_254: u64,
    dma: u64,
    arith256: u64,
    arith256_wide: u64,
    arith256_div: u64,
    /// bn254 G1 scalar multiplications.
    bn254: u64,
    /// BLAKE2b compressions (their rounds are in memory, not in the log).
    blake2b: u64,
    /// JUMPDEST analyses, their code bytes and their JUMPDEST rows (a row a
    /// 64 bytes of a code).
    jumpdest: u64,
    jumpdest_bytes: u64,
    jumpdest_rows: u64,
    /// Bytes copied and DMA table rows those copies consume. ECREC costs the
    /// same per call, so DMA is the only accelerator whose report needs
    /// a size next to its count: one `memcpy` becomes as many ecalls as the
    /// guest stub chunks it into, which makes `dma` alone a poor cost proxy.
    dma_bytes: u64,
    dma_rows: u64,
}

impl AccelCounts {
    /// Exhaustive `match`: a new `Accelerator` variant is a compile error here,
    /// so it cannot be executed without also being reported. `dst_val` is the
    /// ECALL's logged operands: `dst_val` is the chunk's byte count for DMA and
    /// unused for the others; `rows` is the COPY row count the executor derived
    /// at the ecall. The width follows from `count` alone today, so the row count is
    /// recoverable from it; the slot is kept because the AIR permits a schedule that
    /// reads both ends' residues and a future one may.
    fn tally(&mut self, accelerator: Accelerator, dst_val: u64, rows: u64) {
        match accelerator {
            // `rows` is the call's permutation count (the executor logs it in
            // `src2_val`).
            Accelerator::Keccak256 => {
                self.keccak256 += 1;
                self.keccak += rows;
            }
            Accelerator::Ecrec => self.ecrec += 1,
            Accelerator::Sha256 => self.sha256 += 1,
            Accelerator::Arith256 => self.arith256 += 1,
            Accelerator::Arith256Wide => self.arith256_wide += 1,
            Accelerator::Arith256Div => self.arith256_div += 1,
            Accelerator::Bn254 => self.bn254 += 1,
            Accelerator::Blake2b => self.blake2b += 1,
            // `dst_val` is the code's length and `rows` its bitmap words.
            Accelerator::Jumpdest => {
                self.jumpdest += 1;
                self.jumpdest_bytes += dst_val;
                self.jumpdest_rows += rows;
            }
            Accelerator::Fp381 => self.fp381 += 1,
            Accelerator::Fp2Bls381 => self.fp2_381 += 1,
            Accelerator::Fp254 => self.fp254 += 1,
            Accelerator::Fp2Bn254 => self.fp2_254 += 1,
            Accelerator::Dma => {
                self.dma += 1;
                self.dma_bytes += dst_val;
                self.dma_rows += rows;
            }
        }
    }
}

/// Classifies one executed instruction as an accelerator syscall invocation.
///
/// Delegates to the executor's canonical `SyscallNumbers::accelerator()` so the
/// CLI's counts equal the prover's chip-trigger counts by construction: the
/// prover sets its call flags from `f.ecall && log.src1_val ==
/// <SYSCALL_NUMBER>`. Here `f.ecall` is the instruction at the log's
/// `current_pc` being `EcallEbreak`, and `src1_val` carries a7 (the syscall
/// number) on ECALL logs. (`get_private_input` is a memory-mapped read, not a
/// syscall, so it never reaches this path.)
fn accelerator_of(instruction: Option<&Instruction>, src1_val: u64) -> Option<Accelerator> {
    if !matches!(instruction, Some(Instruction::EcallEbreak)) {
        return None;
    }
    SyscallNumbers::try_from(src1_val)
        .ok()
        .and_then(|s| s.accelerator())
}

fn cmd_execute(
    elf_path: PathBuf,
    private_input_path: Option<PathBuf>,
    flamegraph: FlamegraphCliOptions,
    cycle_budget: Option<u64>,
    cycles: bool,
) -> ExitCode {
    let elf_data = match std::fs::read(&elf_path) {
        Ok(data) => data,
        Err(e) => {
            eprintln!("Failed to read ELF file: {}", e);
            return ExitCode::FAILURE;
        }
    };

    let program = match Elf::load(&elf_data) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("Failed to load ELF program: {:?}", e);
            return ExitCode::FAILURE;
        }
    };

    let private_inputs = match read_private_input(private_input_path.as_ref()) {
        Ok(inputs) => inputs,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };

    // Accelerator invocation counts, tallied only in the plain streaming path
    // below (the flamegraph path drives execution inside the executor and does
    // not expose per-log data). `None` means "not counted", so the accel lines
    // are omitted rather than printed as misleading zeros.
    let mut accel_counts: Option<AccelCounts> = None;

    let cycle_count = if let Some(ref output_path) = flamegraph.path {
        // Shared execute+flamegraph path (executor::flamegraph) instead of
        // hand-rolling the SymbolTable/Executor/drive-loop wiring here.
        let mut next_checkpoint = flamegraph.checkpoint_cycles;
        let result = executor::flamegraph::run_with_flamegraph(
            &elf_data,
            &program,
            private_inputs,
            cycle_budget,
            |total_cycles, generator| {
                let Some(threshold) = next_checkpoint else {
                    return;
                };
                if total_cycles < threshold {
                    return;
                }
                if let Err(e) = write_flamegraph_checkpoint(output_path, generator, flamegraph.raw)
                {
                    eprintln!("Warning: flamegraph checkpoint failed: {e}");
                }
                next_checkpoint = flamegraph.checkpoint_cycles.map(|step| threshold + step);
            },
        );

        let (generator, result) = result;
        let run = match result {
            Ok(run) => run,
            Err(e) => {
                eprintln!("Execution failed: {:?}", e);
                // Best-effort: persist whatever the generator accumulated
                // before the fault instead of discarding it outright.
                match write_flamegraph_checkpoint(output_path, &generator, flamegraph.raw) {
                    Ok(()) => eprintln!(
                        "Partial flamegraph written to {:?} ({} instructions)",
                        output_path,
                        generator.total_instructions()
                    ),
                    Err(e) => eprintln!("Warning: failed to write partial flamegraph: {e}"),
                }
                return ExitCode::FAILURE;
            }
        };

        if let Err(e) = write_flamegraph_checkpoint(output_path, &generator, flamegraph.raw) {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
        eprintln!(
            "Flamegraph written to {:?} ({} instructions)",
            output_path,
            generator.total_instructions()
        );
        // As the plain run: the proof of a run reads x10 = 0 at the halt
        // call, so a run that exits with any other code is no success.
        if let Some(exit_code) = run.exit_code.filter(|&code| code != 0) {
            eprintln!("The program halted with exit code {exit_code}");
            return ExitCode::FAILURE;
        }

        run.cycles
    } else {
        let mut executor = match Executor::new(&program, private_inputs) {
            Ok(e) => e,
            Err(e) => {
                eprintln!("Failed to create executor: {:?}", e);
                return ExitCode::FAILURE;
            }
        };

        let mut cycle_count: u64 = 0;
        let mut counts = AccelCounts::default();
        // Reused per chunk: `(current_pc, a7, dst_val)` for logs whose a7 matches
        // an accelerator syscall number. This is a cheap superset — a non-ECALL
        // instruction can hold the same value in src1 — that `accelerator_of`
        // confirms below, once the chunk's `&Log` borrow (tied to the executor's
        // `&mut`) is released so the instruction cache can be read again.
        let mut accel_candidates: Vec<(u64, u64, u64, u64)> = Vec::new();
        loop {
            let logs = match executor.resume_budgeted(cycle_count, cycle_budget) {
                Ok(logs) => logs,
                Err(e) => {
                    eprintln!("Execution failed: {:?}", e);
                    return ExitCode::FAILURE;
                }
            };
            let Some(logs) = logs else { break };
            cycle_count += logs.len() as u64;
            if cycles {
                for log in logs {
                    if SyscallNumbers::try_from(log.src1_val)
                        .map(|s| s.accelerator().is_some())
                        .unwrap_or(false)
                    {
                        accel_candidates.push((
                            log.current_pc,
                            log.src1_val,
                            log.dst_val,
                            log.src2_val,
                        ));
                    }
                }
            }
            // `logs` is no longer used, so the executor's `&mut` borrow is free
            // and the instruction cache can be read to confirm each candidate.
            for (pc, a7, dst_val, rows) in accel_candidates.drain(..) {
                if let Some(accelerator) = accelerator_of(executor.instructions.get(pc), a7) {
                    counts.tally(accelerator, dst_val, rows);
                }
            }
            if cycle_budget.is_some_and(|budget| cycle_count >= budget) {
                break;
            }
        }

        // pc 0 is the halted state (only the halt call enters it); a run
        // stopped by the cycle budget has no exit code yet.
        let halted = executor.pc() == 0;
        let exit_code = match executor.finish() {
            Ok(values) => values.register_values.0,
            Err(e) => {
                eprintln!("Failed to finish execution: {:?}", e);
                return ExitCode::FAILURE;
            }
        };
        // The proof of a run reads x10 = 0 at the halt call: a run that
        // exits with any other code has none, and is no success here either.
        if halted && exit_code != 0 {
            eprintln!("The program halted with exit code {exit_code}");
            return ExitCode::FAILURE;
        }

        if cycles {
            accel_counts = Some(counts);
        }
        cycle_count
    };

    if cycles {
        println!("Cycles: {}", cycle_count);
        if let Some(counts) = accel_counts {
            println!("Keccak calls: {}", counts.keccak);
            println!("Keccak256 calls: {}", counts.keccak256);
            println!("Ecrec calls: {}", counts.ecrec);
            println!("Sha256 calls: {}", counts.sha256);
            println!("Blake2b calls: {}", counts.blake2b);
            println!("Fp381 calls: {}", counts.fp381);
            println!("Fp2_381 calls: {}", counts.fp2_381);
            println!("Fp254 calls: {}", counts.fp254);
            println!("Fp2_254 calls: {}", counts.fp2_254);
            println!("Dma calls: {}", counts.dma);
            println!("Dma bytes: {}", counts.dma_bytes);
            println!("Dma rows: {}", counts.dma_rows);
            println!("Arith256 calls: {}", counts.arith256);
            println!("Arith256Wide calls: {}", counts.arith256_wide);
            println!("Arith256Div calls: {}", counts.arith256_div);
            println!("Bn254 calls: {}", counts.bn254);
            println!("Jumpdest calls: {}", counts.jumpdest);
            println!("Jumpdest bytes: {}", counts.jumpdest_bytes);
            println!("Jumpdest rows: {}", counts.jumpdest_rows);
        }
    }

    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    /// A stream's line that names no file, or is not UTF-8, is its
    /// position's FAILED block and the series goes on at the next position;
    /// blank and `#` lines take none; only a failed read ends the series.
    ///
    /// Mutation: a bad line read as a read error (the series ends there).
    #[test]
    fn a_bad_series_line_fails_its_block_and_the_series_goes_on() {
        let dir = Path::new("out");
        let stream: &[u8] = b"a/b.in\n/\n\n# note\n\xff.in\r\nc.in\n";
        let blocks: Vec<_> = series_lines(stream, dir).collect();
        assert_eq!(blocks.len(), 4, "{blocks:?}");
        let named = |input: &str, output: &str| Ok(Ok((PathBuf::from(input), dir.join(output))));
        assert_eq!(blocks[0], named("a/b.in", "001-b.proof"));
        assert!(
            matches!(&blocks[1], Ok(Err((line, why))) if line == "/" && why.contains("names no file")),
            "{blocks:?}"
        );
        assert!(
            matches!(&blocks[2], Ok(Err((_, why))) if why.contains("not UTF-8")),
            "{blocks:?}"
        );
        assert_eq!(blocks[3], named("c.in", "004-c.proof"));
        struct Broken;
        impl Read for Broken {
            fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
                Err(io::Error::other("the pipe is gone"))
            }
        }
        let mut broken = series_lines(io::BufReader::new(Broken), dir);
        assert!(matches!(broken.next(), Some(Err(e)) if e.contains("the pipe is gone")));
    }

    /// A series never replaces a proof: a position whose file exists (a
    /// series restarted in the same directory) fails before it proves, and
    /// the earlier file is left as it was.
    ///
    /// Mutation: the series written like a one-shot `--output` (the proof is
    /// attempted, and its error is another).
    #[test]
    fn a_series_block_refuses_an_existing_proof_before_proving() {
        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("001-block.proof");
        std::fs::write(&output, b"an earlier proof").unwrap();
        let error = prove_block_to(
            b"",
            b"",
            ProofOutput::New(&output),
            (false, true),
            false,
            ProofCompression::DEFAULT,
            false,
            prover::lfm::levels::FixedRequest::Off,
        )
        .unwrap_err();
        assert!(error.contains("already exists"), "{error}");
        assert_eq!(std::fs::read(&output).unwrap(), b"an earlier proof");
    }

    /// `verify` checks the chain configuration on both compression paths: the
    /// CLI calls the version-9 and range entries only in their `_ethrex`
    /// forms, never the proof-only ones. (The names are split so that this
    /// test's own text matches neither.)
    #[test]
    fn verify_calls_only_the_compression_entries_that_check_the_chain_configuration() {
        let source = include_str!("main.rs");
        for bare in [
            concat!("verify_compression", "(&elf"),
            concat!("verify_range_compression", "(&elf"),
        ] {
            assert!(!source.contains(bare), "a proof-only call: `{bare}`");
        }
        for checked in [
            concat!("verify_compression", "_ethrex(&elf"),
            concat!("verify_range_compression", "_ethrex(&elf"),
        ] {
            assert_eq!(source.matches(checked).count(), 1, "`{checked}`");
        }
    }

    /// The TCP roles: `prove --topology` (with `--runs`, which needs it),
    /// `worker TOPOLOGY ID` (`--attempts` the old name of its `--runs`), and
    /// `verify --statement`, which checks the proof only and so takes none of
    /// the chain or profile flags.
    #[test]
    fn the_cluster_roles_take_their_arguments() {
        let ok = |args: &[&str]| Cli::command().try_get_matches_from(args).is_ok();
        let prove = ["cli", "prove", "guest.elf", "-o", "block.proof"];
        assert!(ok(
            &[&prove[..], &["--topology", "t", "--runs", "2"]].concat()
        ));
        assert!(ok(&[
            &prove[..],
            &["--topology", "t", "--compression", "2", "--input", "in"]
        ]
        .concat()));
        assert!(
            !ok(&[&prove[..], &["--runs", "2"]].concat()),
            "--runs needs --topology"
        );
        for flag in ["--time", "--digest"] {
            assert!(
                !ok(&[&prove[..], &["--topology", "t", flag]].concat()),
                "{flag}"
            );
        }
        assert!(!ok(
            &[&prove[..], &["--topology", "t", "--runs", "0"]].concat()
        ));
        for runs in [&[][..], &["--runs", "2"], &["--attempts", "2"]] {
            assert!(ok(&[&["cli", "worker", "t", "0"][..], runs].concat()));
        }
        for bad in [
            &["cli", "worker", "t"][..],
            &["cli", "worker", "t", "x"],
            &["cli", "worker", "t", "0", "--runs", "0"],
        ] {
            assert!(!ok(bad), "{bad:?}");
        }
        let verify = ["cli", "verify", "block.proof", "guest.elf", "--statement"];
        assert!(ok(&[&verify[..], &["-"]].concat()));
        assert!(ok(&[&verify[..], &["statement.bin"]].concat()));
        let hash = "11".repeat(32);
        assert!(ok(&[
            "cli",
            "verify",
            "block.proof",
            "guest.elf",
            "--chain-config-hash",
            &hash
        ]));
        for extra in [
            &["--time"][..],
            &["--compression", "2"],
            &["--chain-config-hash", &hash],
        ] {
            assert!(!ok(&[&verify[..], &["-"], extra].concat()), "{extra:?}");
        }
    }

    /// `prove` takes the ELF, an optional input and a required output;
    /// `verify` the proof and the ELF.
    #[test]
    fn the_block_commands_take_their_arguments() {
        let ok = |args: &[&str]| Cli::command().try_get_matches_from(args).is_ok();
        assert!(ok(&["cli", "prove", "guest.elf", "-o", "block.proof"]));
        assert!(ok(&[
            "cli",
            "prove",
            "guest.elf",
            "--input",
            "block.bin",
            "-o",
            "block.proof",
            "--time",
            "--digest"
        ]));
        assert!(!ok(&["cli", "prove", "guest.elf"]), "an output is required");
        assert!(ok(&["cli", "verify", "block.proof", "guest.elf", "--time"]));
        assert!(
            !ok(&["cli", "verify", "block.proof"]),
            "the ELF is required"
        );
        for args in [
            &["cli", "prove", "guest.elf", "-o", "block.proof"][..],
            &["cli", "verify", "block.proof", "guest.elf"][..],
        ] {
            assert!(ok(&[args, &["--pipeline", "levels"]].concat()));
            let error = Cli::try_parse_from([args, &["--pipeline", "tree"]].concat())
                .err()
                .expect("the tree pipeline was removed");
            assert!(error.to_string().contains("--pipeline tree was removed"));
            for flag in [
                "--tree-file",
                "--group",
                "--blowup",
                "--leaves",
                "--trees",
                "--leaf-double-from",
                "--leaf-query",
                "--argue-pack",
                "--memory",
                "--page-run",
                "--base-hash",
            ] {
                let error = Cli::try_parse_from([args, &[flag]].concat())
                    .err()
                    .expect("the flag is absent");
                assert_eq!(
                    error.kind(),
                    clap::error::ErrorKind::UnknownArgument,
                    "{flag}"
                );
            }
        }
    }

    /// `prove --inputs` needs `--output-dir` and refuses `--output` and
    /// `--input`; it takes `--topology` (a resident coordinator); plain
    /// `prove` still needs `--output`. `worker --guest` serves resident.
    #[test]
    fn the_series_prove_takes_a_list_and_a_directory() {
        use prover::lfm::levels::FixedRequest;
        let ok = |args: &[&str]| Cli::try_parse_from(args).is_ok();
        let series = [
            "cli",
            "prove",
            "g.elf",
            "--inputs",
            "l.txt",
            "--output-dir",
            "d",
        ];
        assert!(ok(&series));
        assert!(ok(&[&series[..], &["--time", "--digest"]].concat()));
        assert!(!ok(&["cli", "prove", "g.elf", "--inputs", "l.txt"]));
        assert!(!ok(&[
            "cli",
            "prove",
            "g.elf",
            "--output-dir",
            "d",
            "-o",
            "p"
        ]));
        assert!(!ok(&["cli", "prove", "g.elf"]));
        for extra in [&["-o", "p"][..], &["--input", "i"]] {
            assert!(!ok(&[&series[..], extra].concat()), "{extra:?}");
        }
        assert!(ok(&[&series[..], &["--topology", "t"]].concat()));
        // The coordinator's own release files are held to the key at its start.
        let keyed = ["--topology", "t", "--verifier-key", "k"];
        assert!(ok(&[&series[..], &keyed].concat()));
        assert!(!ok(&[&series[..], &keyed[2..]].concat()));
        assert!(ok(&["cli", "worker", "t", "0", "--guest", "g.elf"]));
        assert!(!ok(&[
            "cli", "worker", "t", "0", "--guest", "g.elf", "--runs", "2"
        ]));
        assert!(ok(&["cli", "prove", "g.elf", "-o", "p"]));
        // `--fixed`: prefer by default, `require` on request, no other word.
        for (args, want) in [
            (&["cli", "prove", "g.elf", "-o", "p"][..], FixedRequest::Off),
            (
                &["cli", "prove", "g.elf", "-o", "p", "--fixed"][..],
                FixedRequest::Prefer,
            ),
            (
                &["cli", "prove", "g.elf", "-o", "p", "--fixed=require"][..],
                FixedRequest::Require,
            ),
        ] {
            match Cli::try_parse_from(args).map(|c| c.command) {
                Ok(Commands::Prove { fixed, .. }) => {
                    assert_eq!(fixed_request(fixed.as_deref()), want, "{args:?}");
                }
                _ => panic!("{args:?} parses"),
            }
        }
        assert!(!ok(&["cli", "prove", "g.elf", "-o", "p", "--fixed=always"]));
        // Route 2 pair, piece 5: a topology takes `--fixed` (the pair's fixed chain).
        assert!(ok(&[
            "cli",
            "prove",
            "g.elf",
            "-o",
            "p",
            "--fixed",
            "--topology",
            "t"
        ]));
        match Cli::try_parse_from(series).map(|c| c.command) {
            Ok(Commands::Prove {
                inputs: Some(inputs),
                output_dir: Some(dir),
                output: None,
                ..
            }) => {
                assert_eq!(inputs, Path::new("l.txt"));
                assert_eq!(dir, Path::new("d"));
            }
            _ => panic!("prove --inputs parses"),
        }
    }

    /// The input list: one path a line, blanks and `#` lines skipped, each
    /// proof named by its position and its input's stem, so an input may
    /// repeat; an empty list is refused.
    #[test]
    fn the_series_list_names_one_proof_per_input() {
        let dir = Path::new("out");
        let list = "# blocks\n/a/b1.bin\n\n  /c/b2.bin  \n/a/b1.bin\n";
        let got = series_outputs(list, dir).unwrap();
        assert_eq!(
            got,
            vec![
                (PathBuf::from("/a/b1.bin"), dir.join("001-b1.proof")),
                (PathBuf::from("/c/b2.bin"), dir.join("002-b2.proof")),
                (PathBuf::from("/a/b1.bin"), dir.join("003-b1.proof")),
            ]
        );
        assert!(series_outputs("# none\n\n", dir).is_err());
    }

    /// A block's memory line: the counters as changes, unread fields `n/a`.
    #[test]
    fn the_series_memory_line_reports_changes() {
        let at = |stall, rss| ProcMemory {
            rss_kib: rss,
            hwm_kib: Some(2 << 20),
            free_kib: None,
            compact_stall: stall,
            thp_fault_fallback: Some(7),
        };
        assert_eq!(
            at(Some(15), Some(1 << 20)).line(&at(Some(10), None)),
            "rss 1.00 GiB · peak 2.00 GiB · memfree n/a · compact_stall +5 · thp_fault_fallback +0"
        );
        assert!(
            at(None, None)
                .line(&at(Some(1), None))
                .contains("compact_stall n/a")
        );
    }

    /// `prove-base` proves the default block's base: it takes no format flag.
    #[test]
    fn the_base_only_command_takes_no_format_flag() {
        let command = &["cli", "prove-base", "guest.elf"][..];
        for flag in ["--group", "--blowup", "--leaves", "--trees"] {
            let error = Cli::try_parse_from([command, &[flag, "x"]].concat())
                .err()
                .expect("the flag is absent");
            assert_eq!(
                error.kind(),
                clap::error::ErrorKind::UnknownArgument,
                "{flag}"
            );
        }
    }

    /// `prove-base` takes `--base b3` and refuses the old base; `prove` and `verify` take no `--base` at all.
    #[test]
    fn the_base_only_command_takes_its_base_and_the_block_commands_none() {
        let ok = |args: &[&str]| Cli::try_parse_from(args).is_ok();
        let base = ["cli", "prove-base", "guest.elf"];
        assert!(ok(&base));
        assert!(ok(&[&base[..], &["--base", "b3"]].concat()));
        let old = Cli::try_parse_from([&base[..], &["--base", "p1"]].concat())
            .err()
            .expect("the removed base is refused");
        assert!(old.to_string().contains("was removed"));
        for word in ["blake3", "keccak", ""] {
            assert!(!ok(&[&base[..], &["--base", word]].concat()), "{word:?}");
        }
        match Cli::try_parse_from(base).map(|c| c.command) {
            Ok(Commands::ProveBase { base, .. }) => assert_eq!(base, "b3"),
            _ => panic!("prove-base parses"),
        }
        let prove = ["cli", "prove", "guest.elf", "-o", "block.proof"];
        let verify = ["cli", "verify", "block.proof", "guest.elf"];
        for cmd in [&prove[..], &verify[..]] {
            assert!(!ok(&[cmd, &["--base", "b3"]].concat()));
        }
    }

    /// The binary runs the allocator posture it compiles in: jemalloc never
    /// purges (`opt.dirty_decay_ms` and `opt.muzzy_decay_ms` are -1), unless
    /// `_RJEM_MALLOC_CONF` says otherwise. Deleting the `malloc_conf` export
    /// turns this red.
    #[test]
    fn the_binary_runs_its_never_purge_posture() {
        if std::env::var_os("_RJEM_MALLOC_CONF").is_some() {
            println!("_RJEM_MALLOC_CONF is set: the compiled posture is overridden, not read");
            return;
        }
        assert_eq!(allocator::decay_ms(), Some((-1, -1)));
        #[cfg(target_os = "linux")]
        assert_eq!(
            allocator::thp(),
            Some(("always".to_string(), "always".to_string())),
            "on Linux the posture asks for transparent huge pages"
        );
    }

    /// The hooks the binary installs reach its jemalloc: the prover reads the
    /// statistics through them, and the purge hands back the pages 512 freed
    /// buffers of 1 MiB left behind (under the never-purge posture they stay
    /// resident until then).
    #[test]
    fn the_installed_hooks_read_and_purge_this_binarys_jemalloc() {
        prover::alloc_purge::install(allocator::HOOKS);
        let resident = || {
            prover::alloc_purge::stats()
                .expect("the prover reads the installed hooks")
                .resident
        };
        let buffers: Vec<Vec<u8>> = (0..512).map(|_| vec![1u8; 1 << 20]).collect();
        drop(buffers);
        let retained = resident();
        assert!((allocator::HOOKS.purge_all)(), "the purge runs");
        let purged = resident();
        assert!(
            retained >= purged + (256 << 20),
            "resident {} → {} MiB: the purge returned less than half of 512 MiB freed",
            retained >> 20,
            purged >> 20
        );
    }

    /// The chip each syscall must drive, written out here rather than read back
    /// from `SyscallNumbers::accelerator()`. Comparing the CLI against the
    /// executor alone would pass if both agreed on the wrong answer — a chip
    /// demoted to `None` has to fail somewhere, and this is that somewhere.
    ///
    /// Cross-checked row by row against `SyscallNumbers::ALL`, which the
    /// executor's macro generates from the enum, so a new syscall fails the test
    /// until it gets a row here.
    const EXPECTED_ACCELERATORS: &[(SyscallNumbers, Option<Accelerator>)] = &[
        (SyscallNumbers::Keccak256, Some(Accelerator::Keccak256)),
        (SyscallNumbers::Ecrec, Some(Accelerator::Ecrec)),
        (SyscallNumbers::Sha256, Some(Accelerator::Sha256)),
        (SyscallNumbers::Arith256, Some(Accelerator::Arith256)),
        (
            SyscallNumbers::Arith256Wide,
            Some(Accelerator::Arith256Wide),
        ),
        (SyscallNumbers::Arith256Div, Some(Accelerator::Arith256Div)),
        (SyscallNumbers::Bn254, Some(Accelerator::Bn254)),
        (SyscallNumbers::Jumpdest, Some(Accelerator::Jumpdest)),
        (SyscallNumbers::Blake2b, Some(Accelerator::Blake2b)),
        (SyscallNumbers::Fp381, Some(Accelerator::Fp381)),
        (SyscallNumbers::Fp2Bls381, Some(Accelerator::Fp2Bls381)),
        (SyscallNumbers::Fp254, Some(Accelerator::Fp254)),
        (SyscallNumbers::Fp2Bn254, Some(Accelerator::Fp2Bn254)),
        (SyscallNumbers::DmaMemcpy, Some(Accelerator::Dma)),
        (SyscallNumbers::DmaMemset, Some(Accelerator::Dma)),
        (SyscallNumbers::Print, None),
        (SyscallNumbers::Panic, None),
        (SyscallNumbers::Commit, None),
        (SyscallNumbers::Halt, None),
        (SyscallNumbers::Bswap64, None),
    ];

    // `accelerator_of` must match the prover's `CpuOperation::from_log`: count an
    // invocation only when the instruction is an ECALL AND a7 is the accelerator
    // syscall number.
    #[test]
    fn accelerator_of_mirrors_prover_classification() {
        let ecall = Instruction::EcallEbreak;

        for &syscall in SyscallNumbers::ALL {
            let rows = EXPECTED_ACCELERATORS
                .iter()
                .filter(|(listed, _)| *listed == syscall)
                .count();
            assert_eq!(
                rows, 1,
                "{syscall:?} needs exactly one row in EXPECTED_ACCELERATORS"
            );
        }

        for &(syscall, expected) in EXPECTED_ACCELERATORS {
            assert_eq!(
                accelerator_of(Some(&ecall), syscall.raw()),
                expected,
                "ECALL with a7 of {syscall:?} must classify as {expected:?}"
            );
            // A non-ECALL instruction whose src1 happens to equal a syscall a7
            // must not count — this is the `f.ecall &&` guard the prover applies.
            assert_eq!(
                accelerator_of(Some(&Instruction::Fence), syscall.raw()),
                None,
                "non-ECALL with a7 of {syscall:?} must not count"
            );
            // No decoded instruction at the pc (cache miss) counts as neither.
            assert_eq!(accelerator_of(None, syscall.raw()), None);
        }
    }

    // Every tallied accelerator gets its own counter: no two variants may share
    // a field, and each must land in the one the report prints.
    #[test]
    fn accel_counts_tallies_each_accelerator_separately() {
        for &(_, expected_accelerator) in EXPECTED_ACCELERATORS {
            let Some(accelerator) = expected_accelerator else {
                continue;
            };
            let mut counts = AccelCounts::default();
            counts.tally(accelerator, 0, 0);
            assert_eq!(
                counts.keccak
                    + counts.keccak256
                    + counts.ecrec
                    + counts.sha256
                    + counts.dma
                    + counts.arith256
                    + counts.arith256_wide
                    + counts.arith256_div
                    + counts.bn254
                    + counts.jumpdest
                    + counts.blake2b
                    + counts.fp381
                    + counts.fp2_381
                    + counts.fp254
                    + counts.fp2_254,
                1,
                "{accelerator:?} must increment exactly one counter"
            );
            let expected = match accelerator {
                Accelerator::Keccak256 => counts.keccak256,
                Accelerator::Ecrec => counts.ecrec,
                Accelerator::Sha256 => counts.sha256,
                Accelerator::Fp381 => counts.fp381,
                Accelerator::Fp2Bls381 => counts.fp2_381,
                Accelerator::Fp254 => counts.fp254,
                Accelerator::Fp2Bn254 => counts.fp2_254,
                Accelerator::Dma => counts.dma,
                Accelerator::Arith256 => counts.arith256,
                Accelerator::Arith256Wide => counts.arith256_wide,
                Accelerator::Arith256Div => counts.arith256_div,
                Accelerator::Bn254 => counts.bn254,
                Accelerator::Jumpdest => counts.jumpdest,
                Accelerator::Blake2b => counts.blake2b,
            };
            assert_eq!(
                expected, 1,
                "{accelerator:?} must increment its own counter"
            );
        }
    }

    // The byte and row lines are what make the DMA report a cost figure rather
    // than a call count, so they must accumulate across chunked ecalls and use
    // the executor's row formula — the same one trace generation sizes with.
    #[test]
    fn accel_counts_sizes_dma_calls() {
        let mut counts = AccelCounts::default();
        // Rows as the executor derives them at each ecall.
        for bytes in [256, 256, 8, 3, 0] {
            let rows =
                executor::vm::instruction::execution::copy_trace_rows(0x1000, 0x2000, bytes, false);
            counts.tally(Accelerator::Dma, bytes, rows);
        }

        assert_eq!(counts.dma, 5, "every DMA ecall counts as one call");
        assert_eq!(counts.dma_bytes, 523);
        // The rows are the executor's, derived where src, dst and count are all known;
        // the report only sums them.
        assert_eq!(counts.dma_rows, 32 + 32 + 1 + 3 + 1);

        // The other accelerators must leave the DMA size lines alone.
        let mut others = AccelCounts::default();
        others.tally(Accelerator::Keccak256, 200, 2);
        others.tally(Accelerator::Ecrec, 72, 0);
        assert_eq!((others.dma, others.dma_bytes, others.dma_rows), (0, 0, 0));
    }
}
