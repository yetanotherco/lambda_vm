//! Process runner for the block levels over a configured TCP topology.
//!
//! `cluster prove` publishes each run's proof file at OUTPUT first and checks
//! it right after, including when a range join uses early leaf artifacts. Neither
//! OUTPUT nor its marker carries trust. A consumer reads the
//! `(OwnedBlockStatement, file)` pair, compares the statement with the one it
//! expects (program, input, outputs), and verifies the file itself:
//! `verify_cluster_block_levels_file` for a range topology's file (it also
//! reads a one-leaf file), `verify_block_levels_file_with_chain_config` for a
//! replica file. Both check the ethrex output's chain configuration hash
//! against the known networks before the proof (the `_with_chain_config`
//! forms take a trusted hash for any other chain). `verify_cluster_vm_file`
//! and `verify_block_levels_file` check the proof alone.
//! `cluster verify ELF STATEMENT FILE` checks a published range file and the
//! statement the consumer expects on the command line with
//! `verify_cluster_vm_file`: the proof only, for any guest. It applies no
//! chain configuration policy; its accept line names the chain configuration
//! the verified output states ([`chain_config_report`]), which an ethrex
//! block's consumer compares with the configuration it trusts (or runs
//! `executor::ethrex_output::EthrexOutput::check_chain_config` on the output).
//!
//! When the check refuses run k's file, the runner adds the line
//! `run k: <reason>` to `OUTPUT.refused`, proves the block locally, checks
//! that proof, and replaces OUTPUT with it once. The entry is written before
//! the local proof starts. If writing it, the local proof or its check fails,
//! the process exits with an error and OUTPUT still holds the refused file
//! (with the marker entry, unless writing the marker was what failed).
//!
//! What the marker does not say:
//! - No marker, or no entry for a run, does not mean the file passed. The
//!   check runs after publication; a kill, panic or crash before it ends
//!   leaves the unchecked file at OUTPUT and writes no entry.
//! - An entry can describe a file that is no longer at OUTPUT: it stays after
//!   the local replacement and after later runs overwrite OUTPUT.
//! - Entries are keyed by run number only, and run numbers restart at 1 with
//!   each invocation. An accepted run k of a later invocation clears an
//!   earlier invocation's entry for run k; entries above the later
//!   invocation's `--runs` are never cleared.
//!
//! With `--runs`, the check and any recovery finish before the next run
//! starts. Overlapping checks with later blocks is future work because host
//! derivation for the check would compete with the next block for CPU time.

use std::{
    ffi::{OsStr, OsString},
    fs::{self, OpenOptions},
    io::{ErrorKind, Write},
    num::NonZeroUsize,
    os::unix::process::CommandExt,
    path::{Path, PathBuf},
    process::{Command, ExitCode},
    time::Instant,
};

use lambda_vm_prover::{
    block_whir::{
        BlockFormat, BlockOptions, OwnedBlockStatement,
        cluster_tcp::{Topology, alone_runs, local_fallbacks, serve_attempts},
    },
    lfm::{
        cluster_levels::{
            UncheckedClusterFile, VerifiedClusterFile, check_shipment,
            prove_cluster_block_compression_unchecked, prove_cluster_block_levels_unchecked,
            prove_range_compression_reference_unchecked, prove_range_levels_reference_unchecked,
            prove_replica_levels_unchecked, range_block_format, replica_block_format,
            verify_cluster_vm_file,
        },
        last_level::{ProofCompression, compression_setting},
        levels_file::{BlockLevelsFile, MAX_PUBLISHED_BYTES},
        proof::block_base_options_under,
    },
    zf_format::ZfFormat,
};

type RunError = Box<dyn std::error::Error>;

#[cfg(all(test, feature = "test-security"))]
use lambda_vm_prover::lfm::cluster_levels::prove_range_levels_reference;

const USAGE: &str = "usage: cluster [--family blake3] worker TOPOLOGY ID [--attempts N] | \
                     cluster [--family blake3] prove TOPOLOGY ELF INPUT|- OUTPUT [--runs N] [--compression 1|2|3|4] | \
                     cluster [--family blake3] reference WINDOWS|- ELF INPUT|- OUTPUT [--compression 1|2|3|4] | \
                     cluster [--family blake3] verify ELF STATEMENT|- FILE";

// The CLI's allocator posture (`bin/cli/src/main.rs`): jemalloc, never
// purging, and on Linux transparent huge pages
// ([`lambda_vm_prover::alloc_purge::NEVER_PURGE_CONF`]). Without it this binary
// ran the platform allocator, unlike the one-machine prover it is timed
// against. Not in the lib's test build, which installs its own.
#[cfg(not(test))]
#[global_allocator]
static ALLOC: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

#[cfg(not(test))]
#[allow(non_upper_case_globals)]
#[unsafe(export_name = "_rjem_malloc_conf")]
pub static malloc_conf: Option<&'static core::ffi::c_char> = Some(unsafe {
    &*(lambda_vm_prover::alloc_purge::NEVER_PURGE_CONF.as_ptr() as *const core::ffi::c_char)
});

/// This binary's jemalloc for the prover's purge points and statistics
/// (`lambda_vm_prover::alloc_purge`), as the CLI installs it, and the line
/// that reads its posture back.
#[cfg(not(test))]
mod allocator {
    use lambda_vm_prover::alloc_purge::{AllocStats, AllocatorHooks};

    pub const HOOKS: AllocatorHooks = AllocatorHooks { stats, purge_all };

    /// jemalloc's statistics, the epoch turned first.
    fn stats() -> Option<AllocStats> {
        use tikv_jemalloc_ctl::{epoch, stats};
        epoch::advance().ok()?;
        Some(AllocStats {
            allocated: stats::allocated::read().ok()?,
            active: stats::active::read().ok()?,
            resident: stats::resident::read().ok()?,
            mapped: stats::mapped::read().ok()?,
            retained: stats::retained::read().ok()?,
        })
    }

    /// `arena.<MALLCTL_ARENAS_ALL>.purge`, a control that neither reads nor
    /// writes.
    fn purge_all() -> bool {
        // SAFETY: the name is NUL-terminated, and a control that takes no
        // value is called with null pointers and zero lengths.
        let rc = unsafe {
            tikv_jemalloc_sys::mallctl(
                c"arena.4096.purge".as_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
            )
        };
        if rc != 0 {
            eprintln!("ALLOC PURGE: arena.4096.purge returned {rc}");
        }
        rc == 0
    }

    /// `CLUSTER ALLOCATOR: jemalloc dirty_decay_ms=.. muzzy_decay_ms=.. thp=..`,
    /// read back from the running allocator.
    pub fn posture() -> String {
        // SAFETY: NUL-terminated names of `ssize_t` options.
        let decay = |name: &[u8]| unsafe { tikv_jemalloc_ctl::raw::read::<isize>(name) }.ok();
        let thp = || {
            // SAFETY: a NUL-terminated name of a `const char *` option jemalloc
            // keeps for the process's life.
            let ptr: *const std::ffi::c_char =
                unsafe { tikv_jemalloc_ctl::raw::read(b"opt.thp\0") }.ok()?;
            (!ptr.is_null()).then(|| {
                // SAFETY: a non-null option string is NUL-terminated.
                unsafe { std::ffi::CStr::from_ptr(ptr) }
                    .to_string_lossy()
                    .into_owned()
            })
        };
        // Whether jemalloc serves this process's allocations: its count of
        // live bytes grows by a probe's 16 MiB.
        let serves = || {
            use tikv_jemalloc_ctl::{epoch, stats};
            epoch::advance().ok()?;
            let before = stats::allocated::read().ok()?;
            let probe = std::hint::black_box(Vec::<u8>::with_capacity(16 << 20));
            epoch::advance().ok()?;
            let after = stats::allocated::read().ok()?;
            drop(probe);
            Some(after >= before + (16 << 20))
        };
        format!(
            "CLUSTER ALLOCATOR: jemalloc serves={:?} dirty_decay_ms={:?} muzzy_decay_ms={:?} thp={:?}",
            serves(),
            decay(b"opt.dirty_decay_ms\0"),
            decay(b"opt.muzzy_decay_ms\0"),
            thp()
        )
    }
}

/// The block's production posture, as the CLI's `apply_posture` sets it
/// (`lambda_vm_prover::lfm::block_settings::POSTURE`): each knob the
/// environment leaves unset, the precomputed-tree cache's cap by the host
/// target. Every role sets it in its own process. Returns its line.
///
/// # Safety
///
/// Sets environment variables: no other thread may exist.
#[cfg(not(test))]
unsafe fn apply_posture() -> String {
    use lambda_vm_prover::lfm::block_settings::{
        POSTURE, POSTURE_TREE_CACHE_KNOB, posture_tree_cache_cap,
    };
    let (mut set, mut kept) = (Vec::new(), Vec::new());
    for &(name, value) in POSTURE {
        if let Ok(v) = std::env::var(name) {
            kept.push(format!("{name}={v}"));
            continue;
        }
        let value = if name == POSTURE_TREE_CACHE_KNOB {
            posture_tree_cache_cap(lambda_vm_prover::block_whir::memory_target_bytes())
        } else {
            value
        };
        // SAFETY: the caller's: no other thread exists.
        unsafe { std::env::set_var(name, value) };
        set.push(format!("{name}={value}"));
    }
    let words = |w: Vec<String>| {
        if w.is_empty() {
            "none".to_string()
        } else {
            w.join(" ")
        }
    };
    format!(
        "CLUSTER POSTURE SET: {} · from the environment: {}",
        words(set),
        words(kept)
    )
}

fn main() -> ExitCode {
    #[cfg(not(test))]
    {
        lambda_vm_prover::alloc_purge::install(allocator::HOOKS);
        eprintln!("{}", allocator::posture());
        // SAFETY: still single-threaded: nothing has been spawned.
        eprintln!("{}", unsafe { apply_posture() });
    }
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("cluster: {e}");
            ExitCode::FAILURE
        }
    }
}

fn repetitions(args: &[OsString], flag: &str) -> Result<NonZeroUsize, RunError> {
    match args {
        [] => Ok(NonZeroUsize::MIN),
        [option, count] if option == flag => count
            .to_str()
            .and_then(|count| count.parse().ok())
            .ok_or_else(|| format!("{flag} must be a positive integer").into()),
        _ => Err(USAGE.into()),
    }
}

#[derive(Clone, Copy)]
struct ProveSettings {
    runs: NonZeroUsize,
    compression: Option<ProofCompression>,
}

fn prove_settings(
    args: &[OsString],
    range: bool,
    repeats: bool,
) -> Result<ProveSettings, RunError> {
    let mut runs = None;
    let mut compression = None;
    let mut options = args.chunks_exact(2);
    for pair in &mut options {
        match pair[0].to_str() {
            Some("--runs") if repeats && runs.is_none() => {
                runs = Some(repetitions(pair, "--runs")?);
            }
            Some("--compression") if range && compression.is_none() => {
                compression = Some(
                    pair[1]
                        .to_str()
                        .ok_or("compression level must be text")?
                        .parse()?,
                );
            }
            _ => return Err(USAGE.into()),
        }
    }
    if !options.remainder().is_empty() {
        return Err(USAGE.into());
    }
    Ok(ProveSettings {
        runs: runs.unwrap_or(NonZeroUsize::MIN),
        compression: if range {
            Some(compression_setting(compression)?.unwrap_or(ProofCompression::DEFAULT))
        } else {
            None
        },
    })
}

/// The range format, installed as the process format before anything reads
/// it: the production block options read the process format
/// (`BlockOptions::production`'s tree drop), so a range command installs it
/// first, as the default block prover does.
fn install_range_format() -> Result<BlockFormat, RunError> {
    let format = range_block_format()?;
    ZfFormat::install(format.zf)?;
    Ok(format)
}

fn run(args: &[OsString]) -> Result<(), RunError> {
    let command = match args {
        [flag, family, command @ ..] if flag == "--family" => match family.to_str() {
            Some("blake3" | "b3") => command,
            Some("poseidon" | "p1") => {
                return Err("the Poseidon1 cluster family was removed".into());
            }
            _ => return Err("--family supports blake3".into()),
        },
        _ => args,
    };
    match command {
        [mode, topology, id, rest @ ..] if mode == "worker" => {
            let attempts = repetitions(rest, "--attempts")?;
            let topology = Topology::read(Path::new(topology))?;
            let id = id
                .to_str()
                .ok_or("worker index must be a number")?
                .parse()?;
            let cards = topology.worker_cards(id)?;
            if cfg!(feature = "cuda") && std::env::var("LAMBDA_VM_CARDS").as_deref() != Ok(&cards) {
                // CUDA and Rayon read their environment at initialization.
                return Err(Command::new(std::env::current_exe()?)
                    .args(args)
                    .env("LAMBDA_VM_CARDS", cards)
                    .exec()
                    .into());
            }
            let format = if topology.range_cuts().is_some() {
                install_range_format()?
            } else {
                replica_block_format()?
            };
            let opts = block_base_options_under(&format.zf);
            serve_attempts(&topology, id, &opts, &format, attempts)?;
        }
        [mode, topology, elf, input, output, rest @ ..] if mode == "prove" => {
            // The flags' shape is checked before any file is read; whether
            // `--compression` is allowed depends on the topology's kind.
            prove_settings(rest, true, true)?;
            let topology = Topology::read(Path::new(topology))?;
            let range = topology.range_cuts().is_some();
            let settings = prove_settings(rest, range, true)?;
            if range {
                install_range_format()?;
            }
            let options = BlockOptions::production();
            let elf = fs::read(elf)?;
            let input = if input == OsStr::new("-") {
                Vec::new()
            } else {
                fs::read(input)?
            };
            prove_runs(
                &topology,
                &elf,
                &input,
                &options,
                settings,
                Path::new(output),
            )?;
        }
        [mode, cuts, elf, input, output, rest @ ..] if mode == "reference" => {
            let compression = prove_settings(rest, true, false)?
                .compression
                .ok_or("range compression level missing")?;
            let cuts = cuts.to_str().ok_or("window boundaries must be text")?;
            let cuts = if cuts == "-" {
                Vec::new()
            } else {
                cuts.split(',')
                    .map(str::parse)
                    .collect::<Result<Vec<usize>, _>>()?
            };
            install_range_format()?;
            let elf = fs::read(elf)?;
            let input = if input == OsStr::new("-") {
                Vec::new()
            } else {
                fs::read(input)?
            };
            let shipment = prove_range_compression_reference_unchecked(
                &elf,
                &input,
                &BlockOptions::production(),
                &cuts,
                compression,
            )?;
            let verified = check_shipment(shipment)?;
            let clock = verified.stage_clock();
            let file = verified.into_archive_bytes()?;
            clock.mark("outer-encode-done");
            publish(Path::new(output), &file)?;
            clock.mark("PUBLISHED");
        }
        [mode, elf, statement, file] if mode == "verify" => {
            // As every range command: the range format is the process's.
            install_range_format()?;
            println!(
                "{}",
                verify_line(&fs::read(elf)?, statement, Path::new(file))?
            );
        }
        _ => return Err(USAGE.into()),
    }
    Ok(())
}

/// `cluster verify`'s verdict: the accept line ([`accepted_line`]) of the
/// statement [`verify_published`] accepted, or its refusal, which carries
/// nothing about the chain configuration.
fn verify_line(elf: &[u8], statement: &OsStr, file: &Path) -> Result<String, RunError> {
    let statement = verify_published(elf, statement, file)?;
    Ok(accepted_line(&statement.public_output))
}

/// `cluster verify`'s line for an accepted file: the chain configuration the
/// verified public output states ([`chain_config_report`]), as a fixed status
/// word (`chain_config_status=canonical|not_canonical|unknown|none`, for
/// scripts) and in words, then the output. Built only from the statement
/// [`verify_published`] accepted, after it accepted; a refusal prints nothing
/// about the configuration.
fn accepted_line(public_output: &[u8]) -> String {
    let (status, report) = chain_config_report(public_output);
    format!(
        "CLUSTER VERIFY ACCEPTED chain_config_status={status} chain_config={report} \
         public_output={}",
        public_output
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    )
}

/// What a verified public output says about the chain configuration it was
/// executed under, for `cluster verify`, which checks the proof only and
/// applies no configuration policy (`verify-block` and the
/// `_with_chain_config` library entries do). Meaningful for the ethrex guest
/// only: the consumer supplies the ELF, and another guest's 192-byte output
/// also decodes. A network is named only when both its chain ID and its hash
/// match the public table; a known chain ID under another hash says so, and
/// never names that network alone. Returns the status word (`canonical`: a
/// known chain under its own hash; `not_canonical`: a known chain ID under
/// another hash; `unknown`: a chain ID not in the table; `none`: not an
/// ethrex output) and the words.
fn chain_config_report(public_output: &[u8]) -> (&'static str, String) {
    use executor::ethrex_output::{EthrexOutput, KNOWN_CHAINS};
    let Ok(output) = EthrexOutput::decode(public_output) else {
        return (
            "none",
            "none (not an ethrex output: no chain configuration to report)".to_string(),
        );
    };
    let (id, hash) = (output.chain_id, output.chain_config_hash);
    match KNOWN_CHAINS.iter().find(|&&(known, _, _)| known == id) {
        Some(&(_, name, canonical)) if canonical == hash => (
            "canonical",
            format!("{hash} ({name}, chain ID {id}; no policy checked)"),
        ),
        Some(&(_, name, _)) => (
            "not_canonical",
            format!(
                "{hash} (chain ID {id} is {name}'s, but this is NOT {name}'s configuration; no \
                 policy checked)"
            ),
        ),
        None => (
            "unknown",
            format!(
                "{hash} (chain ID {id}: NOT A KNOWN PUBLIC CHAIN; compare it with the chain's \
                 trusted hash)"
            ),
        ),
    }
}

/// `cluster verify ELF STATEMENT FILE`: FILE as `cluster prove` and `cluster
/// reference` publish it (one archive of the statement and the proof file),
/// STATEMENT the statement the caller expects in the same encoding (an
/// archived `OwnedBlockStatement`), or `-` for the statement published with
/// FILE, whose public output the caller then compares with what it expects
/// (printed on acceptance). A FILE published for another statement is
/// refused; then the public range verifier alone decides: a 0x83 file by
/// `verify_range_compression` under the profile its header names, any other
/// by `verify_cluster_vm_file`, which reads a range file of one leaf or of
/// several, and refuses any other file by its version (a default one-machine
/// file among them) before deriving anything. Both check the proof only, for
/// any guest: an ethrex block's consumer compares the chain configuration the
/// accept line reports ([`chain_config_report`]) with the one it trusts.
/// Returns the statement the file was accepted for.
fn verify_published(
    elf: &[u8],
    statement: &OsStr,
    file: &Path,
) -> Result<OwnedBlockStatement, RunError> {
    type Published = (OwnedBlockStatement, Vec<u8>);
    let mut file_bytes = Vec::new();
    use std::io::Read;
    fs::File::open(file)?
        .take(MAX_PUBLISHED_BYTES as u64 + 1)
        .read_to_end(&mut file_bytes)?;
    if file_bytes.len() > MAX_PUBLISHED_BYTES {
        return Err(format!("the published proof exceeds {MAX_PUBLISHED_BYTES} bytes").into());
    }
    let file = file_bytes;
    let (published, proof, compression) = if BlockLevelsFile::is_range_published(&file) {
        let (compression, file) = BlockLevelsFile::from_range_published(&file, None)?;
        (file.statement, file.last_level, Some(compression))
    } else if BlockLevelsFile::is_published(&file) {
        let (compression, file) = BlockLevelsFile::from_published(&file, None)?;
        (file.statement, file.last_level, Some(compression))
    } else {
        let (statement, proof) =
            rkyv::from_bytes::<Published, rkyv::rancor::Error>(&aligned(&file))?;
        (statement, proof, None)
    };
    let statement = if statement == OsStr::new("-") {
        published
    } else {
        let expected = aligned(&fs::read(statement)?);
        let expected = rkyv::from_bytes::<OwnedBlockStatement, rkyv::rancor::Error>(&expected)?;
        let bytes = |statement: &OwnedBlockStatement| {
            rkyv::to_bytes::<rkyv::rancor::Error>(statement).map(|bytes| bytes.to_vec())
        };
        if bytes(&expected)? != bytes(&published)? {
            return Err("FILE was published for another statement than STATEMENT".into());
        }
        expected
    };
    if let Some(compression) = compression {
        if BlockLevelsFile::is_range_published(&file) {
            lambda_vm_prover::lfm::cluster_levels::verify_range_compression(
                elf,
                statement.view(),
                &proof,
                compression,
            )?;
        } else {
            lambda_vm_prover::lfm::levels::verify_blake3_block_compression(
                elf,
                statement.view(),
                &proof,
                compression,
            )?;
        }
    } else {
        verify_cluster_vm_file(elf, statement.view(), &proof)?;
    }
    Ok(statement)
}

/// `bytes` at an archive's alignment.
fn aligned(bytes: &[u8]) -> rkyv::util::AlignedVec<16> {
    let mut aligned = rkyv::util::AlignedVec::<16>::with_capacity(bytes.len());
    aligned.extend_from_slice(bytes);
    aligned
}

fn prove_runs(
    topology: &Topology,
    elf: &[u8],
    input: &[u8],
    options: &BlockOptions,
    settings: ProveSettings,
    output: &Path,
) -> Result<(), RunError> {
    let marker = refused_marker(output);
    let cuts = topology.range_cuts();
    for number in 1..=settings.runs.get() {
        let start = Instant::now();
        let fallbacks = local_fallbacks();
        let alone = alone_runs();
        let mut shipment = if let Some(compression) = settings.compression {
            prove_cluster_block_compression_unchecked(elf, input, options, topology, compression)?
        } else if cuts.is_some() {
            prove_cluster_block_levels_unchecked(elf, input, options, topology)?
        } else {
            prove_replica_levels_unchecked(elf, input, options, Some(topology))?
        };
        let clock = shipment.stage_clock();
        let file = shipment.to_archive_bytes()?;
        clock.mark("outer-encode-done");
        publish(output, &file)?;
        eprintln!(
            "{}",
            published_line(
                number,
                local_fallbacks() != fallbacks,
                alone_runs() != alone,
                start.elapsed().as_secs_f64()
            )
        );
        clock.mark("PUBLISHED");
        shipment.release_join_level();

        clock.mark("file-check-start");
        let check_start = Instant::now();
        let checked = check_published(number, output, shipment);
        let check_wall = check_start.elapsed().as_secs_f64();
        clock.mark("file-check-end");
        match checked {
            Ok(_) => {
                eprintln!("CLUSTER FILE CHECK {number} ACCEPTED {check_wall:.6}");
                update_refused_marker(&marker, number, None)?;
            }
            Err(reason) => {
                let reason = one_line(&reason);
                eprintln!("CLUSTER FILE CHECK {number} REFUSED {check_wall:.6} {reason}");
                replace_refused(number, output, &marker, &reason, || {
                    let local = match (cuts, settings.compression) {
                        (Some(cuts), Some(compression)) => {
                            prove_range_compression_reference_unchecked(
                                elf,
                                input,
                                options,
                                cuts,
                                compression,
                            )
                        }
                        (Some(cuts), None) => {
                            prove_range_levels_reference_unchecked(elf, input, options, cuts)
                        }
                        (None, _) => prove_replica_levels_unchecked(elf, input, options, None),
                    }?;
                    let checked = check_replacement(number, output, local)?;
                    checked.into_archive_bytes()
                })?;
                eprintln!(
                    "CLUSTER PROVE RUN {number} REPUBLISHED LOCAL WALL {:.6}",
                    start.elapsed().as_secs_f64()
                );
            }
        }
    }
    Ok(())
}

/// The wall line printed once a run's file is published. A run whose TCP
/// attempt fell back to a local proof says so in place of `PUBLISHED`, so a
/// timing read that counts `PUBLISHED WALL` lines never counts a local proof
/// as a cluster run. A block the coordinator proved alone
/// (`LAMBDA_VM_CLUSTER_ALONE`) says `PUBLISHED ALONE`.
fn published_line(number: usize, fell_back: bool, alone: bool, wall: f64) -> String {
    if fell_back {
        format!("CLUSTER PROVE RUN {number} LOCAL FALLBACK WALL {wall:.6}")
    } else if alone {
        format!("CLUSTER PROVE RUN {number} PUBLISHED ALONE WALL {wall:.6}")
    } else {
        format!("CLUSTER PROVE RUN {number} PUBLISHED WALL {wall:.6}")
    }
}

fn check_published(
    _number: usize,
    _output: &Path,
    shipment: UncheckedClusterFile<'_>,
) -> Result<VerifiedClusterFile, String> {
    #[cfg(all(test, feature = "test-security"))]
    tests::tcp::observe_publication(_number, _output)?;
    check_shipment(shipment)
}

fn check_replacement(
    _number: usize,
    _output: &Path,
    local: UncheckedClusterFile<'_>,
) -> Result<VerifiedClusterFile, String> {
    #[cfg(all(test, feature = "test-security"))]
    tests::tcp::observe_replacement(_number, _output)?;
    check_shipment(local)
}

/// After run `number`'s published file was refused: record the refusal in
/// the marker, then build the checked local replacement, then publish it, in
/// that order. On an error before the publication OUTPUT still holds the
/// refused file.
fn replace_refused<B: AsRef<[u8]>>(
    number: usize,
    output: &Path,
    marker: &Path,
    reason: &str,
    replacement: impl FnOnce() -> Result<B, String>,
) -> Result<(), RunError> {
    let refused = |what: String| {
        format!(
            "run {number}: the published file {} was refused ({reason}) and is still in place; {what}",
            output.display()
        )
    };
    update_refused_marker(marker, number, Some(reason))
        .map_err(|e| refused(format!("writing {} failed: {e}", marker.display())))?;
    let bytes = replacement().map_err(|e| {
        refused(format!(
            "its local replacement failed: {e}; {} names the run",
            marker.display()
        ))
    })?;
    publish(output, bytes.as_ref()).map_err(|e| {
        format!("run {number}: publishing the local replacement after a refusal failed: {e}")
    })?;
    Ok(())
}

fn refused_marker(output: &Path) -> PathBuf {
    let mut name = output.as_os_str().to_os_string();
    name.push(".refused");
    name.into()
}

/// A refusal reason as one marker line, so a reason cannot add an entry for
/// another run.
fn one_line(reason: &str) -> String {
    reason.replace(['\r', '\n'], " ")
}

fn update_refused_marker(
    marker: &Path,
    number: usize,
    reason: Option<&str>,
) -> std::io::Result<()> {
    let previous = match fs::read_to_string(marker) {
        Ok(text) => text,
        Err(error) if error.kind() == ErrorKind::NotFound => String::new(),
        Err(error) => return Err(error),
    };
    let prefix = format!("run {number}: ");
    let mut entries = previous
        .lines()
        .filter(|line| !line.starts_with(&prefix))
        .collect::<Vec<_>>();
    let entry;
    if let Some(reason) = reason {
        entry = format!("{prefix}{}", one_line(reason));
        entries.push(&entry);
    } else if entries.len() == previous.lines().count() {
        return Ok(());
    }
    if entries.is_empty() {
        fs::remove_file(marker)?;
        sync_directory(marker)
    } else {
        let mut text = entries.join("\n");
        text.push('\n');
        publish(marker, text.as_bytes())
    }
}

/// How many temporary names `publish` tries before giving up.
const TEMPORARY_NAMES: u32 = 1000;

/// Replace `output` atomically and durably. The bytes go to a new temporary
/// file beside it (so on the same filesystem), which is synced and renamed
/// over `output`; the directory is synced after the rename. Readers opening
/// `output` see the old file or the complete new one. A temporary left by an
/// earlier process with the same pid is skipped, never reused or removed.
fn publish(output: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let (temporary, file) = create_temporary(output)?;
    let result = write_synced(file, bytes).and_then(|()| fs::rename(&temporary, output));
    if result.is_err() {
        let _ = fs::remove_file(temporary);
    }
    result?;
    sync_directory(output)
}

fn create_temporary(output: &Path) -> std::io::Result<(PathBuf, fs::File)> {
    let name = output.file_name().unwrap_or_default();
    let pid = std::process::id();
    let mut index = 0;
    loop {
        let mut temporary = name.to_os_string();
        temporary.push(format!(".{pid}.{index}.tmp"));
        let temporary = output.with_file_name(temporary);
        match OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&temporary)
        {
            Ok(file) => return Ok((temporary, file)),
            Err(error)
                if error.kind() == ErrorKind::AlreadyExists && index + 1 < TEMPORARY_NAMES =>
            {
                index += 1;
            }
            Err(error) => return Err(error),
        }
    }
}

fn write_synced(mut file: fs::File, bytes: &[u8]) -> std::io::Result<()> {
    file.write_all(bytes)?;
    file.sync_all()
}

/// Sync the directory holding `path`, so a rename or removal there survives
/// a crash.
fn sync_directory(path: &Path) -> std::io::Result<()> {
    let directory = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    fs::File::open(directory)?.sync_all()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 192-byte ethrex output of chain `id` under configuration `hash`.
    fn ethrex_output(id: u64, hash: executor::ethrex_output::ChainConfigHash) -> Vec<u8> {
        let mut bytes = vec![0x11; 96];
        bytes.extend_from_slice(&[0; 24]);
        bytes.extend_from_slice(&id.to_be_bytes());
        bytes.extend_from_slice(&[0; 32]);
        bytes.extend_from_slice(&hash.0);
        bytes
    }

    /// ★ The accept line names a network only when the chain ID and the hash
    /// both match its table entry: mainnet under its hash is named; mainnet's
    /// chain ID under a hash one bit away is said not to be mainnet's
    /// configuration and never reads as a bare "mainnet"; an unknown chain is
    /// flagged; ethrex's 160-byte output and a test program's output report
    /// none.
    #[test]
    fn the_accept_line_names_a_chain_only_when_its_id_and_hash_both_match() {
        use executor::ethrex_output::{ChainConfigHash, KNOWN_CHAINS};
        let (_, _, mainnet) = KNOWN_CHAINS[0];
        let line = accepted_line(&ethrex_output(1, mainnet));
        assert!(
            line.starts_with(&format!(
                "CLUSTER VERIFY ACCEPTED chain_config_status=canonical chain_config={mainnet} \
                 (mainnet, chain ID 1; no policy checked) public_output=1111"
            )),
            "{line}"
        );
        let mut moved = mainnet;
        moved.0[31] ^= 1;
        let line = accepted_line(&ethrex_output(1, moved));
        assert!(
            line.contains(&format!(
                "chain_config={moved} (chain ID 1 is mainnet's, but this is NOT mainnet's \
                 configuration"
            )),
            "{line}"
        );
        assert!(!line.contains("(mainnet"), "{line}");
        assert!(
            line.contains(" chain_config_status=not_canonical "),
            "{line}"
        );
        for &(id, name, hash) in &KNOWN_CHAINS[1..] {
            let line = accepted_line(&ethrex_output(id, hash));
            assert!(line.contains(&format!("({name}, chain ID {id};")), "{line}");
            assert!(line.contains(" chain_config_status=canonical "), "{line}");
            // Another network's hash under mainnet's chain ID names neither.
            let line = accepted_line(&ethrex_output(1, hash));
            assert!(line.contains("NOT mainnet's configuration"), "{line}");
            assert!(
                line.contains(" chain_config_status=not_canonical "),
                "{line}"
            );
            assert!(!line.contains(&format!("({name}")), "{line}");
        }
        let unknown = ChainConfigHash([0x5a; 32]);
        let line = accepted_line(&ethrex_output(424_242, unknown));
        assert!(
            line.contains(&format!(
                "chain_config={unknown} (chain ID 424242: NOT A KNOWN PUBLIC CHAIN"
            )),
            "{line}"
        );
        assert!(line.contains(" chain_config_status=unknown "), "{line}");
        // A known network's hash under an unknown chain ID names no network.
        let line = accepted_line(&ethrex_output(424_242, mainnet));
        assert!(line.contains("NOT A KNOWN PUBLIC CHAIN"), "{line}");
        assert!(!line.contains("(mainnet"), "{line}");
        let short = &ethrex_output(1, mainnet)[..160];
        for output in [short, &[0xaa, 0xbb, 0xcc, 0xdd][..]] {
            let line = accepted_line(output);
            assert!(
                line.starts_with(
                    "CLUSTER VERIFY ACCEPTED chain_config_status=none chain_config=none (not an \
                     ethrex output: no chain configuration to report) public_output="
                ),
                "{line}"
            );
        }
    }

    /// A refused file prints nothing about the chain configuration: a file
    /// whose statement states mainnet's output, published as a range file
    /// (0x83), as a one-machine file (version 5) and as the older range
    /// archive (0x82), each over a junk proof, is refused, and the refusal
    /// names neither the configuration nor the chain.
    #[test]
    fn a_refused_file_says_nothing_about_the_chain_configuration() {
        use executor::ethrex_output::KNOWN_CHAINS;
        use lambda_vm_prover::lfm::last_level::CLUSTER_COMPRESSION_FILE_VERSION;
        let (_, _, mainnet) = KNOWN_CHAINS[0];
        let statement = OwnedBlockStatement {
            table_num_vars: vec![21, 16, 6],
            runtime_page_ranges: Vec::new(),
            table_counts: lambda_vm_prover::TableCounts {
                cpu: 1,
                lt: 1,
                memw: 0,
                memw_aligned: 0,
                load: 0,
                mul: 0,
                dvrm: 0,
                shift: 0,
                branch: 0,
                memw_register: 0,
                eq: 0,
                bytewise: 0,
                store: 0,
                cpu32: 0,
                keccak: 0,
                keccak_rnd: 0,
                ecsm: 0,
                ecdas: 0,
                hint: 0,
                copy: 0,
                blake3: 0,
                is_wh: 0,
                ecrec: 0,
            },
            public_output: ethrex_output(1, mainnet),
            num_private_input_pages: 0,
            groups: vec![vec![0, 1], vec![2]],
            fused_memory: [0; 2],
            word_memory: [0; 7],
            call_tables: Vec::new(),
        };
        let junk = vec![9u8; 64];
        let one = BlockLevelsFile {
            magic: BlockLevelsFile::MAGIC,
            statement: statement.clone(),
            last_level: junk.clone(),
        }
        .to_published_bytes(ProofCompression::One)
        .unwrap();
        let mut range = one.clone();
        range[8] = CLUSTER_COMPRESSION_FILE_VERSION;
        let archive = rkyv::to_bytes::<rkyv::rancor::Error>(&(statement, junk))
            .unwrap()
            .to_vec();
        let dir = scratch("refused-config");
        for (name, bytes) in [("0x83", range), ("v5", one), ("0x82", archive)] {
            let path = dir.join(name);
            fs::write(&path, bytes).unwrap();
            let error = verify_line(b"not an elf", OsStr::new("-"), &path)
                .expect_err(name)
                .to_string();
            for word in [
                "chain_config",
                "chain configuration",
                "mainnet",
                &mainnet.to_string(),
                "CLUSTER VERIFY ACCEPTED",
            ] {
                assert!(!error.contains(word), "{name}: `{word}` in {error}");
            }
        }
        let _ = fs::remove_dir_all(&dir);
    }

    /// A fresh directory for one test, named by the test and the pid.
    fn scratch(test: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("cluster-{test}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir(&dir).unwrap();
        dir
    }

    #[test]
    fn accepting_a_run_clears_only_its_refusal() {
        let dir = scratch("marker");
        let marker = refused_marker(&dir.join("proof"));
        update_refused_marker(&marker, 2, Some("first reason")).unwrap();
        update_refused_marker(&marker, 20, Some("second reason")).unwrap();
        update_refused_marker(&marker, 1, None).unwrap();
        assert_eq!(
            fs::read_to_string(&marker).unwrap(),
            "run 2: first reason\nrun 20: second reason\n"
        );
        update_refused_marker(&marker, 2, None).unwrap();
        assert_eq!(
            fs::read_to_string(&marker).unwrap(),
            "run 20: second reason\n"
        );
        update_refused_marker(&marker, 20, None).unwrap();
        assert!(!marker.exists());
        fs::remove_dir(dir).unwrap();
    }

    /// ★ A reason holding a line break stays one entry: it cannot leave an
    /// entry for another run after its own run is accepted.
    ///
    /// Mutation: the reason written to the marker as given.
    #[test]
    fn a_reason_cannot_add_an_entry_for_another_run() {
        let dir = scratch("reason");
        let marker = refused_marker(&dir.join("proof"));
        update_refused_marker(&marker, 2, Some("bad\nrun 7: forged\r\nend")).unwrap();
        assert_eq!(
            fs::read_to_string(&marker).unwrap(),
            "run 2: bad run 7: forged  end\n"
        );
        update_refused_marker(&marker, 2, None).unwrap();
        assert!(!marker.exists(), "an entry outlived its run's acceptance");
        fs::remove_dir(dir).unwrap();
    }

    /// ★ A run that fell back to a local proof is named so on its wall
    /// line, and that line does not hold a cluster run's `PUBLISHED WALL`.
    ///
    /// Mutation: the fallback ignored and the line is the cluster run's.
    #[test]
    fn a_run_that_fell_back_is_logged_as_a_fallback() {
        assert_eq!(
            published_line(2, false, false, 1.5),
            "CLUSTER PROVE RUN 2 PUBLISHED WALL 1.500000"
        );
        let fell_back = published_line(2, true, false, 1.5);
        assert_eq!(
            fell_back,
            "CLUSTER PROVE RUN 2 LOCAL FALLBACK WALL 1.500000"
        );
        assert!(!fell_back.contains("PUBLISHED WALL"));
        // A block proved alone is not a cluster run either.
        let alone = published_line(2, false, true, 1.5);
        assert_eq!(alone, "CLUSTER PROVE RUN 2 PUBLISHED ALONE WALL 1.500000");
        assert!(!alone.contains("PUBLISHED WALL"));
    }

    /// ★ After a refusal the marker names the run before the local
    /// replacement starts, while OUTPUT still holds the refused file; the
    /// replacement is then published over it.
    ///
    /// Mutation: the marker written after the replacement is published.
    #[test]
    fn the_refusal_is_recorded_before_the_replacement_starts() {
        let dir = scratch("order");
        let output = dir.join("proof");
        let marker = refused_marker(&output);
        publish(&output, b"refused").unwrap();
        let mut seen = None;
        replace_refused(3, &output, &marker, "bad file", || {
            seen = Some((fs::read_to_string(&marker).ok(), fs::read(&output).unwrap()));
            Ok(b"local".to_vec())
        })
        .unwrap();
        assert_eq!(
            seen,
            Some((Some("run 3: bad file\n".into()), b"refused".to_vec()))
        );
        assert_eq!(fs::read(&output).unwrap(), b"local");
        assert_eq!(fs::read_to_string(&marker).unwrap(), "run 3: bad file\n");
        fs::remove_dir_all(dir).unwrap();
    }

    /// ★ A local replacement that fails ends in an error that says the
    /// refused file is still published; OUTPUT keeps it and the marker
    /// names the run.
    ///
    /// Mutation: a failed replacement ignored and the refusal reported as
    /// handled.
    #[test]
    fn a_failed_replacement_leaves_the_refused_file_and_its_entry() {
        let dir = scratch("failed");
        let output = dir.join("proof");
        let marker = refused_marker(&output);
        publish(&output, b"refused").unwrap();
        let error = replace_refused(4, &output, &marker, "bad file", || {
            Err::<Vec<u8>, _>("the replacement does not verify".into())
        })
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("was refused") && error.contains("does not verify"),
            "{error}"
        );
        assert_eq!(fs::read(&output).unwrap(), b"refused");
        assert_eq!(fs::read_to_string(&marker).unwrap(), "run 4: bad file\n");
        fs::remove_dir_all(dir).unwrap();
    }

    /// ★ When the marker cannot be written, the runner stops before any
    /// replacement and its error says the published file was refused.
    ///
    /// Mutation: the marker write's error ignored.
    #[test]
    fn a_marker_that_cannot_be_written_stops_before_the_replacement() {
        let dir = scratch("unwritable");
        let output = dir.join("proof");
        let marker = refused_marker(&output);
        publish(&output, b"refused").unwrap();
        fs::create_dir(&marker).unwrap();
        let mut replaced = false;
        let error = replace_refused(5, &output, &marker, "bad file", || {
            replaced = true;
            Ok(b"local".to_vec())
        })
        .unwrap_err()
        .to_string();
        assert!(!replaced, "the replacement ran without a marker");
        assert!(
            error.contains("was refused") && error.contains("writing"),
            "{error}"
        );
        assert_eq!(fs::read(&output).unwrap(), b"refused");
        fs::remove_dir_all(dir).unwrap();
    }

    /// ★ A temporary left by an earlier process with the same pid does not
    /// block publication, and is left alone.
    ///
    /// Mutation: one temporary name per pid.
    #[test]
    fn a_stale_temporary_does_not_block_publication() {
        let dir = scratch("stale");
        let output = dir.join("proof");
        let stale = dir.join(format!("proof.{}.0.tmp", std::process::id()));
        fs::write(&stale, b"stale").unwrap();
        publish(&output, b"new").unwrap();
        assert_eq!(fs::read(&output).unwrap(), b"new");
        assert_eq!(fs::read(&stale).unwrap(), b"stale");
        let left = fs::read_dir(&dir).unwrap().count();
        assert_eq!(left, 2, "publication left a temporary behind");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn repeat_counts_default_to_one_and_accept_positive_values() {
        for flag in ["--attempts", "--runs"] {
            assert_eq!(repetitions(&[], flag).unwrap().get(), 1);
            assert_eq!(
                repetitions(&[flag.into(), "2".into()], flag).unwrap().get(),
                2
            );
        }
    }

    #[test]
    fn repeat_counts_reject_invalid_arguments() {
        for flag in ["--attempts", "--runs"] {
            for count in ["0", "-1", "two", "999999999999999999999999999999999999"] {
                let error = repetitions(&[flag.into(), count.into()], flag).unwrap_err();
                assert!(error.to_string().contains("positive integer"), "{error}");
            }
            for args in [
                vec![flag.into()],
                vec!["--unknown".into(), "2".into()],
                vec![flag.into(), "2".into(), flag.into(), "3".into()],
            ] {
                assert_eq!(repetitions(&args, flag).unwrap_err().to_string(), USAGE);
            }
        }

        for args in [
            ["worker", "missing-topology", "0", "--runs", "2"].as_slice(),
            [
                "prove",
                "missing-topology",
                "elf",
                "-",
                "out",
                "--attempts",
                "2",
            ]
            .as_slice(),
        ] {
            let args: Vec<_> = args.iter().map(OsString::from).collect();
            assert_eq!(run(&args).unwrap_err().to_string(), USAGE);
        }
        // The Poseidon family is refused by name before any file is read.
        let args: Vec<_> = ["--family", "poseidon", "verify", "elf", "-", "file"]
            .iter()
            .map(OsString::from)
            .collect();
        assert_eq!(
            run(&args).unwrap_err().to_string(),
            "the Poseidon1 cluster family was removed",
            "the Poseidon family"
        );
    }

    #[cfg(feature = "test-security")]
    pub(super) mod tcp {
        use super::*;
        use lambda_vm_prover::lfm::levels::verify_block_levels_file;
        use std::{cell::RefCell, io::Read, net::TcpListener, os::unix::fs::MetadataExt};

        /// The forced reason holds a line break and a fake entry, so every
        /// forced refusal also shows that the marker keeps one line a run.
        const FORCED_REASON: &str = "forced shipment refusal\nrun 9: forged";
        const FORCED_ENTRY: &str = "forced shipment refusal run 9: forged";

        #[derive(Clone, Copy)]
        enum Refusal {
            None,
            /// The check of this run's published file refuses.
            Shipment(usize),
            /// This run's published file and its local replacement are
            /// both refused.
            Replacement(usize),
            /// A worker's proof disagrees with its already-landed pieces.
            #[cfg(feature = "test-faults")]
            Leaf,
        }

        #[derive(Default)]
        struct PublicationProbe {
            refuse: Option<usize>,
            refuse_replacement: Option<usize>,
            /// Run number, bytes and inode at OUTPUT when the check starts.
            published: Vec<(usize, Vec<u8>, u64)>,
            /// Run number, marker text and inode at OUTPUT when the local
            /// replacement's check starts.
            replacements: Vec<(usize, Option<String>, u64)>,
        }

        thread_local! {
            static PROBE: RefCell<PublicationProbe> = RefCell::default();
        }

        fn test_name(name: &str) -> String {
            let (_, path) = module_path!().split_once("::").unwrap();
            format!("{path}::{name}")
        }

        pub(crate) fn observe_publication(number: usize, output: &Path) -> Result<(), String> {
            let mut file = fs::File::open(output).unwrap();
            let inode = file.metadata().unwrap().ino();
            let mut bytes = Vec::new();
            file.read_to_end(&mut bytes).unwrap();
            PROBE.with_borrow_mut(|probe| {
                probe.published.push((number, bytes, inode));
                if probe.refuse == Some(number) {
                    return Err(FORCED_REASON.into());
                }
                Ok(())
            })
        }

        pub(crate) fn observe_replacement(number: usize, output: &Path) -> Result<(), String> {
            let marker = fs::read_to_string(refused_marker(output)).ok();
            let inode = fs::metadata(output).unwrap().ino();
            PROBE.with_borrow_mut(|probe| {
                probe.replacements.push((number, marker, inode));
                if probe.refuse_replacement == Some(number) {
                    return Err("forced replacement refusal".into());
                }
                Ok(())
            })
        }

        #[test]
        #[ignore = "GPU tier: cluster worker subprocess entry"]
        fn worker_process() {
            let path = std::env::var_os("LAMBDA_VM_TEST_REPEAT_TOPOLOGY").unwrap();
            run(&[
                "--family".into(),
                "blake3".into(),
                "worker".into(),
                path,
                "0".into(),
                "--attempts".into(),
                "2".into(),
            ])
            .unwrap();
        }

        /// `windows auto` with `LAMBDA_VM_CLUSTER_ALONE=1` (the caller's
        /// environment): the coordinator proves the test program alone.
        const ALONE_AUTO: &[usize] = &[usize::MAX];

        fn compare_runs(cuts: &[usize], refusal: Refusal) {
            for var in [
                "LAMBDA_VM_FIXED_TRACE_HASH",
                "LAMBDA_VM_DETERMINISTIC_GRIND",
            ] {
                assert_eq!(std::env::var(var).as_deref(), Ok("1"), "set {var}=1");
            }
            // As the runner: the range format installed before the production
            // options read the process format (the replica format's is the same).
            install_range_format().unwrap();
            let elf = lambda_vm_prover::test_utils::asm_elf_bytes("test_commit_split");
            let mut options = BlockOptions::production();
            if lambda_vm_prover::security_posture::TEST_POSTURE {
                options.max_rows = lambda_vm_prover::MaxRowsConfig::small();
            }
            if !cuts.is_empty() {
                options.window_log2 = Some(2);
                options.max_rows.cpu = 8;
            }
            // The clock test compares its two checked runs. The CUDA tier
            // also compares with an independently generated reference in the
            // topology's proof format.
            let alone = cuts == ALONE_AUTO;
            // Proved alone: the one-range file, the reference with no cut.
            let reference_cuts = if alone { &[][..] } else { cuts };
            let expected = (!lambda_vm_prover::security_posture::TEST_POSTURE).then(|| {
                let reference = if cuts.is_empty() {
                    check_shipment(
                        prove_replica_levels_unchecked(&elf, &[], &options, None).unwrap(),
                    )
                    .unwrap()
                } else {
                    prove_range_levels_reference(&elf, &[], &options, reference_cuts).unwrap()
                };
                rkyv::to_bytes::<rkyv::rancor::Error>(&reference.into_parts()).unwrap()
            });

            let reserve = || TcpListener::bind("127.0.0.1:0").unwrap();
            let coordinator = reserve();
            let worker = reserve();
            let address = worker.local_addr().unwrap();
            let open_ms = if lambda_vm_prover::security_posture::TEST_POSTURE {
                240000
            } else {
                90000
            };
            let mut text = format!(
                "coordinator {}\nworker {address} 0 {:064x}\ndeadlines-ms 15000 60000 {open_ms}\n",
                coordinator.local_addr().unwrap(),
                1,
            );
            if alone {
                text.push_str("windows auto\n");
            } else if let [cut] = cuts {
                text.push_str(&format!("windows {cut}\n"));
            }
            let topology = Topology::parse(&text).unwrap();
            let dir = std::env::temp_dir().join(format!(
                "cluster-repeat-{}-{}",
                std::process::id(),
                address.port()
            ));
            fs::create_dir(&dir).unwrap();
            let path = dir.join("topology");
            let output = dir.join("proof");
            let marker = refused_marker(&output);
            update_refused_marker(&marker, 1, Some("prior refusal")).unwrap();
            fs::write(&path, text).unwrap();
            drop(worker);
            let mut worker = Command::new(std::env::current_exe().unwrap());
            worker
                .args([
                    "--exact",
                    &test_name("worker_process"),
                    "--ignored",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env("LAMBDA_VM_TEST_REPEAT_TOPOLOGY", &path)
                .env("LAMBDA_VM_CARDS", "0")
                .env("RAYON_NUM_THREADS", "2")
                .env_remove("LAMBDA_VM_CLUSTER_LEAF_PROOF_FIRST");
            #[cfg(feature = "test-faults")]
            if let Refusal::Leaf = refusal {
                worker.env("LAMBDA_VM_CLUSTER_TEST_FAULT", "leaf-proof-altered");
            }
            let worker_log = dir.join("worker.log");
            if lambda_vm_prover::security_posture::TEST_POSTURE {
                // Keep the two processes' writes to stderr from interleaving
                // inside a stamp. Forward the worker log after it exits.
                worker.stderr(fs::File::create(&worker_log).unwrap());
            }
            let mut child = worker.spawn().unwrap();
            let runs = repetitions(&["--runs".into(), "2".into()], "--runs").unwrap();
            PROBE.with_borrow_mut(|probe| match refusal {
                Refusal::None => {}
                #[cfg(feature = "test-faults")]
                Refusal::Leaf => {}
                Refusal::Shipment(number) => probe.refuse = Some(number),
                Refusal::Replacement(number) => {
                    probe.refuse = Some(number);
                    probe.refuse_replacement = Some(number);
                }
            });
            let settings = ProveSettings {
                runs,
                compression: None,
            };
            let result = prove_runs(&topology, &elf, &[], &options, settings, &output);
            let probe = PROBE.with_borrow_mut(std::mem::take);
            if result.is_err() {
                let _ = child.kill();
            }
            let status = child.wait().unwrap();
            if lambda_vm_prover::security_posture::TEST_POSTURE {
                eprint!("{}", fs::read_to_string(worker_log).unwrap());
            }

            #[cfg(feature = "test-faults")]
            if let Refusal::Leaf = refusal {
                let error = result.expect_err("the altered leaf must fail before publication");
                assert!(
                    error.to_string().contains("disagrees with its proof"),
                    "{error}"
                );
                assert!(probe.published.is_empty());
                assert!(!output.exists());
                fs::remove_dir_all(dir).unwrap();
                return;
            }

            if let Refusal::Replacement(number) = refusal {
                let error = result.expect_err("a refused replacement must end in an error");
                let error = error.to_string();
                assert!(
                    error.contains("was refused") && error.contains("forced replacement refusal"),
                    "{error}"
                );
                assert_eq!(probe.published.len(), number, "no run after the failure");
                let (_, refused, refused_inode) = probe.published.last().unwrap();
                assert_eq!(probe.replacements.len(), 1);
                assert_eq!(fs::read(&output).unwrap(), *refused, "OUTPUT was replaced");
                assert_eq!(fs::metadata(&output).unwrap().ino(), *refused_inode);
                assert_eq!(
                    fs::read_to_string(&marker).unwrap(),
                    format!("run {number}: {FORCED_ENTRY}\n"),
                );
                fs::remove_dir_all(dir).unwrap();
                return;
            }

            result.unwrap();
            assert!(status.success(), "worker exited with {status}");
            assert_eq!(probe.published.len(), 2);
            let expected = expected.as_deref().unwrap_or(&probe.published[0].1);
            for (i, (number, bytes, _)) in probe.published.iter().enumerate() {
                assert_eq!(*number, i + 1);
                assert!(
                    bytes.as_slice() == expected,
                    "published run {number} differs from the checked reference"
                );
            }
            let bytes = fs::read(&output).unwrap();
            assert!(bytes.as_slice() == expected);
            let final_inode = fs::metadata(&output).unwrap().ino();
            let published_inode = probe.published.last().unwrap().2;
            if let Refusal::Shipment(number) = refusal {
                let entry = format!("run {number}: {FORCED_ENTRY}\n");
                // The refusal was on disk, and the refused file still at
                // OUTPUT, when the replacement's check started.
                assert_eq!(
                    probe.replacements,
                    [(number, Some(entry.clone()), published_inode)]
                );
                assert_ne!(final_inode, published_inode, "expected local replacement");
                assert_eq!(fs::read_to_string(&marker).unwrap(), entry);
            } else {
                assert!(probe.replacements.is_empty());
                assert_eq!(final_inode, published_inode);
                assert!(!marker.exists());
            }
            if cuts.is_empty() || matches!(refusal, Refusal::Shipment(_)) {
                let mut aligned = rkyv::util::AlignedVec::<16>::with_capacity(bytes.len());
                aligned.extend_from_slice(&bytes);
                let (statement, file) = rkyv::from_bytes::<
                    (OwnedBlockStatement, Vec<u8>),
                    rkyv::rancor::Error,
                >(&aligned)
                .unwrap();
                if cuts.is_empty() {
                    verify_block_levels_file(&elf, statement.view(), &file).unwrap();
                } else {
                    verify_cluster_vm_file(&elf, statement.view(), &file).unwrap();
                }
            }
            fs::remove_dir_all(dir).unwrap();
        }

        #[test]
        #[ignore = "GPU tier: two TCP replica proofs in the same processes"]
        fn replica_runs_match_local_reference() {
            compare_runs(&[], Refusal::None);
        }

        #[test]
        #[ignore = "GPU tier: two TCP range proofs in the same processes"]
        fn range_runs_match_local_reference() {
            compare_runs(&[2], Refusal::None);
        }

        /// Where a range file of several leaves keeps its parts
        /// (`last_level::cluster_file_parts`' layout: magic, version, format
        /// code and encoding, the map's length, the map, its 32-byte
        /// checksum, one points block a leaf, the proof): the map's first
        /// byte, leaf 0's first point's first coordinate, the proof's first
        /// byte.
        fn range_file_parts(file: &[u8]) -> (usize, usize, usize) {
            let u32_at =
                |at: usize| u32::from_le_bytes(file[at..at + 4].try_into().unwrap()) as usize;
            let (map, len) = (11, u32_at(7));
            assert!(len > 0, "a file of several leaves");
            let leaves = usize::from(*file[map..map + len].iter().max().unwrap()) + 1;
            let mut at = map + len + 32;
            // Leaf 0's point count, then its first point's coordinate count.
            let point = at + 4 + 1;
            for _ in 0..leaves {
                let points = u32_at(at);
                at += 4;
                for _ in 0..points {
                    // A coordinate count, then three u64 a coordinate.
                    at += 1 + usize::from(file[at]) * 24;
                }
            }
            (map, point, at)
        }

        /// ★ `cluster verify ELF STATEMENT FILE`: the range file of two
        /// leaves the one-process range prover publishes is accepted, under
        /// the statement given and under `-` (the statement published with
        /// it); one byte flipped in its leaf map, in leaf 0's first point or
        /// in the join's proof is refused, and so is the file under another
        /// block's statement; a default one-machine file (a replica proof's)
        /// is refused by its version's name before anything is derived.
        #[test]
        #[ignore = "one range proof and one replica proof of the test program"]
        fn verify_accepts_a_published_range_file_and_refuses_each_flipped_part() {
            install_range_format().unwrap();
            let dir = scratch("verify");
            let elf = lambda_vm_prover::test_utils::asm_elf_bytes("test_commit_split");
            let elf_path = dir.join("elf");
            fs::write(&elf_path, &elf).unwrap();
            let mut options = BlockOptions::production();
            if lambda_vm_prover::security_posture::TEST_POSTURE {
                options.max_rows = lambda_vm_prover::MaxRowsConfig::small();
            }
            let replica_options = options.clone();
            options.window_log2 = Some(2);
            options.max_rows.cpu = 8;
            let range = prove_range_levels_reference(&elf, &[], &options, &[2])
                .unwrap()
                .into_parts();
            let published = rkyv::to_bytes::<rkyv::rancor::Error>(&range)
                .unwrap()
                .to_vec();
            let (statement, file) = range;
            let statement_path = dir.join("statement");
            fs::write(
                &statement_path,
                rkyv::to_bytes::<rkyv::rancor::Error>(&statement).unwrap(),
            )
            .unwrap();
            let verify = |statement: &Path, published: &[u8]| -> Result<(), String> {
                let output = dir.join("published");
                fs::write(&output, published).unwrap();
                run(&[
                    "verify".into(),
                    elf_path.clone().into(),
                    statement.into(),
                    output.into(),
                ])
                .map_err(|e| e.to_string())
            };
            verify(&statement_path, &published).expect("the published file");
            verify(Path::new("-"), &published).expect("under its published statement");
            // A test program's output states no chain configuration: the
            // accept line says so and the file is still accepted.
            assert!(
                accepted_line(&statement.public_output)
                    .contains("chain_config=none (not an ethrex output"),
                "{}",
                accepted_line(&statement.public_output)
            );
            let (map, point, proof) = range_file_parts(&file);
            let half = proof + (file.len() - proof) / 2;
            for (part, at, why) in [
                ("map", map, "altered leaf map"),
                ("point", point, "leaf 0"),
                ("proof", half, ""),
            ] {
                let mut flipped = file.clone();
                flipped[at] ^= 1;
                let flipped =
                    rkyv::to_bytes::<rkyv::rancor::Error>(&(statement.view().to_owned(), flipped))
                        .unwrap();
                let error = verify(&statement_path, &flipped).expect_err(part);
                assert!(error.contains(why), "{part}: {error}");
                println!("VERIFY REFUSED flipped {part}: {error}");
            }
            let replica =
                prove_replica_levels_unchecked(&elf, &[], &replica_options, None).unwrap();
            let default = rkyv::to_bytes::<rkyv::rancor::Error>(replica.contents()).unwrap();
            let error = verify(Path::new("-"), &default).expect_err("a default file");
            assert!(
                error.contains("a default last-level file, not a range file"),
                "{error}"
            );
            println!("VERIFY REFUSED default file: {error}");
            let error = verify(&statement_path, &default).expect_err("another statement");
            assert!(error.contains("published for another statement"), "{error}");
            fs::remove_dir_all(dir).unwrap();
        }

        /// Two runs of a block the coordinator proves alone
        /// (`LAMBDA_VM_CLUSTER_ALONE=1`, set by the caller): the same checked
        /// one-range file each time, the worker standing down twice.
        #[test]
        #[ignore = "two runs proved alone beside a standing-down worker"]
        fn alone_runs_match_the_one_range_reference() {
            assert_eq!(
                std::env::var("LAMBDA_VM_CLUSTER_ALONE").as_deref(),
                Ok("1"),
                "run with LAMBDA_VM_CLUSTER_ALONE=1"
            );
            compare_runs(ALONE_AUTO, Refusal::None);
        }

        /// ★ The alone runs' wall lines and stages: each run `PUBLISHED
        /// ALONE`, none a fallback; on the coordinator's clock the count pass,
        /// the decision (with its window count and threshold), the alone
        /// prove, then `PUBLISHED`; each worker attempt only stands down.
        #[test]
        #[cfg(not(feature = "cuda"))]
        #[ignore = "runs two alone proofs and the worker on the host"]
        fn alone_runs_log_their_stages_in_order() {
            use std::collections::BTreeMap;
            let output = Command::new(std::env::current_exe().unwrap())
                .args([
                    "--ignored",
                    "--exact",
                    &test_name("alone_runs_match_the_one_range_reference"),
                    "--nocapture",
                ])
                .env("LAMBDA_VM_FIXED_TRACE_HASH", "1")
                .env("LAMBDA_VM_DETERMINISTIC_GRIND", "1")
                .env("LAMBDA_VM_CLUSTER_ALONE", "1")
                .env_remove("LAMBDA_VM_CLUSTER_ALONE_BELOW")
                .env("RAYON_NUM_THREADS", "4")
                .output()
                .unwrap();
            let stderr = String::from_utf8(output.stderr).unwrap();
            assert!(output.status.success(), "{}\n{stderr}", output.status);
            let mut lines = stderr.lines();
            for prefix in [
                "CLUSTER PROVE RUN 1 PUBLISHED ALONE WALL ",
                "CLUSTER FILE CHECK 1 ACCEPTED ",
                "CLUSTER PROVE RUN 2 PUBLISHED ALONE WALL ",
                "CLUSTER FILE CHECK 2 ACCEPTED ",
            ] {
                assert!(
                    lines.any(|line| line.starts_with(prefix)),
                    "missing or out of order: {prefix}\n{stderr}"
                );
            }
            assert!(!stderr.contains("LOCAL FALLBACK"), "{stderr}");
            let mut attempts = BTreeMap::<(String, String), Vec<String>>::new();
            for line in stderr.lines() {
                let Some(line) = line.strip_prefix("CLUSTER STAGE ") else {
                    continue;
                };
                let fields: Vec<_> = line.split_whitespace().collect();
                attempts
                    .entry((fields[0].to_string(), fields[1].to_string()))
                    .or_default()
                    .push(fields[2].to_string());
                if fields[2] == "alone-decided" {
                    assert!(
                        fields[5].starts_with("windows=") && fields[6] == "threshold=29",
                        "{line}"
                    );
                }
            }
            let roles: Vec<_> = attempts.keys().map(|(role, _)| role.as_str()).collect();
            assert_eq!(
                roles.iter().filter(|&&role| role == "C").count(),
                2,
                "{attempts:?}"
            );
            assert_eq!(
                roles.iter().filter(|&&role| role == "W0").count(),
                2,
                "{attempts:?}"
            );
            for ((role, attempt), stages) in &attempts {
                let at = |stage: &str| {
                    stages
                        .iter()
                        .position(|s| s == stage)
                        .unwrap_or_else(|| panic!("{role} {attempt}: no {stage}: {stages:?}"))
                };
                let order: &[&str] = if role == "C" {
                    &[
                        "attempt-start",
                        "input-checked",
                        "count-pass-start",
                        "alone-decided",
                        "alone-prove-start",
                        "outer-encode-done",
                        "PUBLISHED",
                    ]
                } else {
                    &["attempt-start", "stood-down"]
                };
                for pair in order.windows(2) {
                    assert!(
                        at(pair[0]) < at(pair[1]),
                        "{role} {attempt}: {pair:?} {stages:?}"
                    );
                }
                if role == "C" {
                    for never in ["split-decided", "start-sent-W0", "execute-start"] {
                        assert!(!stages.iter().any(|s| s == never), "{role}: {never}");
                    }
                } else {
                    assert_eq!(stages.len(), 2, "{role} {attempt}: {stages:?}");
                }
            }
        }

        /// Default scheduling with the opt-in overlap settings unset.
        #[test]
        #[cfg(not(feature = "cuda"))]
        #[ignore = "runs the full TCP range proofs and reference on the host"]
        fn both_range_roles_log_their_stages_in_order() {
            stage_order(false, Tail::Off, false);
        }

        /// Every overhead cut on: prepared roots beside the last commits, the
        /// leaf program at Bind, the early join and compact counts.
        #[test]
        #[cfg(not(feature = "cuda"))]
        #[ignore = "runs the full TCP range proofs and reference on the host"]
        fn both_range_roles_log_their_stages_in_order_with_every_cut() {
            stage_order(true, Tail::Off, false);
        }

        /// Every cut and the coordinator's tail words on: its commit chain
        /// from its own build, Assign once every range is described, the
        /// receipts' preparation before its commits are joined, the counts
        /// added on a thread of their own, and Assign sent on another.
        #[test]
        #[cfg(not(feature = "cuda"))]
        #[ignore = "runs the full TCP range proofs and reference on the host"]
        fn both_range_roles_log_their_stages_in_order_with_the_tail_words() {
            stage_order(true, Tail::All, false);
        }

        /// As above with the counts added on the coordinator's own thread,
        /// once Assign is out.
        #[test]
        #[cfg(not(feature = "cuda"))]
        #[ignore = "runs the full TCP range proofs and reference on the host"]
        fn both_range_roles_log_their_stages_in_order_with_the_counts_after_assign() {
            stage_order(true, Tail::CountsAfterAssign, false);
        }

        #[test]
        #[cfg(not(feature = "cuda"))]
        #[ignore = "runs the full TCP range proofs on the host"]
        fn both_range_roles_log_their_stages_with_early_proof_and_publication() {
            stage_order(true, Tail::Off, true);
        }

        #[test]
        #[cfg(feature = "test-faults")]
        #[ignore = "faulted TCP worker and join proof before publication"]
        fn an_altered_deferred_leaf_never_publishes() {
            for word in [
                "LAMBDA_VM_CLUSTER_EARLY_JOIN",
                "LAMBDA_VM_CLUSTER_LEAF_PIECES",
                "LAMBDA_VM_CLUSTER_JOIN_PROOFS_AFTER_FILL",
            ] {
                assert_eq!(std::env::var(word).as_deref(), Ok("1"), "set {word}=1");
            }
            compare_runs(&[2], Refusal::Leaf);
        }

        /// The coordinator's scheduling words between its build and the seal.
        #[cfg(not(feature = "cuda"))]
        #[derive(Clone, Copy, PartialEq)]
        enum Tail {
            /// Every word off: the commit chain, Assign and the counts after
            /// every reader is done.
            Off,
            /// The first three words: the counts after Assign, on the
            /// coordinator's thread.
            CountsAfterAssign,
            /// All four, and Assign sent on a thread of its own.
            All,
        }

        #[cfg(not(feature = "cuda"))]
        fn stage_order(cuts: bool, tail: Tail, drops: bool) {
            use lambda_vm_prover::block_whir::cluster_tcp::EARLY_JOIN_ENV;
            use std::collections::BTreeMap;

            assert!(
                std::hint::black_box(lambda_vm_prover::security_posture::TEST_POSTURE),
                "run this test in the prover lib-test binary with test-security"
            );
            let counts_at_finish =
                std::env::var("LAMBDA_VM_CLUSTER_COUNTS_AT_FINISH").as_deref() == Ok("1");
            let knobs = [
                "LAMBDA_VM_CLUSTER_PREPARED_ROOTS_BESIDE",
                "LAMBDA_VM_CLUSTER_LEAF_AT_BIND",
                EARLY_JOIN_ENV,
                "LAMBDA_VM_CLUSTER_COMPACT_COUNTS",
            ];
            let mut command = Command::new(std::env::current_exe().unwrap());
            command
                .args([
                    "--ignored",
                    "--exact",
                    &test_name("a_refused_range_file_is_replaced_with_a_checked_local_proof"),
                    "--nocapture",
                ])
                .env("LAMBDA_VM_FIXED_TRACE_HASH", "1")
                .env("LAMBDA_VM_DETERMINISTIC_GRIND", "1")
                .env_remove("LAMBDA_VM_CLUSTER_EARLY_BIND")
                .env(
                    "LAMBDA_VM_CLUSTER_COUNTS_AT_FINISH",
                    if counts_at_finish { "1" } else { "0" },
                )
                .env("RAYON_NUM_THREADS", "4");
            for knob in [
                "LAMBDA_VM_CLUSTER_OWNER_GROUPS",
                "LAMBDA_VM_CLUSTER_EARLY_COMMITS",
                "LAMBDA_VM_CLUSTER_LEAF_AT_ASSIGN",
                "LAMBDA_VM_CLUSTER_STREAM_LEAF",
                "LAMBDA_VM_CLUSTER_VALIDATE_BESIDE",
                "LAMBDA_VM_CLUSTER_STREAM_JOIN",
            ] {
                command.env_remove(knob);
            }
            for knob in knobs {
                if cuts {
                    command.env(knob, "1");
                } else {
                    command.env_remove(knob);
                }
            }
            for word in [
                "LAMBDA_VM_CLUSTER_LEAF_PROOF_FIRST",
                "LAMBDA_VM_CLUSTER_PUBLISH_FIRST",
                "LAMBDA_VM_CLUSTER_JOIN_PROOFS_AFTER_FILL",
                "LAMBDA_VM_CLUSTER_LEAF_PIECES",
                "LAMBDA_VM_CLUSTER_OWN_LEAF_PIECES",
                "LAMBDA_VM_CLUSTER_LEAF_CHECKS_BESIDE_JOIN",
                "LAMBDA_VM_CLUSTER_LEAF_FILL_EARLY",
                "LAMBDA_VM_CLUSTER_PREFIXES_PREBUILT",
            ] {
                if drops {
                    command.env(word, "1");
                } else {
                    command.env_remove(word);
                }
            }
            let tail_words = [
                "LAMBDA_VM_CLUSTER_FINISH_COMMITS_AT_BUILD",
                "LAMBDA_VM_CLUSTER_ASSIGN_AT_RANGE_READY",
                "LAMBDA_VM_CLUSTER_RECEIPT_PREP_BESIDE",
                "LAMBDA_VM_CLUSTER_GLOBAL_COMMITS_AT_COUNTS",
                "LAMBDA_VM_CLUSTER_ASSIGN_SENT_BESIDE",
            ];
            for (k, word) in tail_words.into_iter().enumerate() {
                let on = match tail {
                    Tail::Off => false,
                    Tail::CountsAfterAssign => k < 3,
                    Tail::All => true,
                };
                if on {
                    command.env(word, "1");
                } else {
                    command.env_remove(word);
                }
            }
            let output = command.output().unwrap();
            let stderr = String::from_utf8(output.stderr).unwrap();
            assert!(
                output.status.success(),
                "{}\n{}\n{stderr}",
                output.status,
                String::from_utf8_lossy(&output.stdout)
            );

            if std::env::var_os("LAMBDA_VM_CLUSTER_TEST_LOGS").is_some() {
                eprint!("{stderr}");
            }

            if drops {
                let bytes_logged = stderr.lines().filter(|line| {
                    line.starts_with("CLUSTER TCP: worker 0 leaf: ")
                        && line.contains(" bytes, then the whole proof ")
                });
                assert_eq!(bytes_logged.count(), 2, "{stderr}");
            }
            let mut lines = stderr.lines();
            for prefix in [
                "CLUSTER PROVE RUN 1 PUBLISHED WALL ",
                "CLUSTER FILE CHECK 1 ACCEPTED ",
                "CLUSTER PROVE RUN 2 PUBLISHED WALL ",
                "CLUSTER FILE CHECK 2 REFUSED ",
                "CLUSTER PROVE RUN 2 REPUBLISHED LOCAL WALL ",
            ] {
                assert!(
                    lines.any(|line| line.starts_with(prefix)),
                    "missing or out of order: {prefix}\n{stderr}"
                );
            }

            let mut attempts = BTreeMap::<_, BTreeMap<_, BTreeMap<_, _>>>::new();
            for line in stderr.lines() {
                let Some(line) = line.strip_prefix("CLUSTER STAGE ") else {
                    continue;
                };
                let fields: Vec<_> = line.split_whitespace().collect();
                let [role, attempt, stage, t, unix, extra @ ..] = fields.as_slice() else {
                    panic!("malformed stage: {line}");
                };
                assert!(matches!(*role, "C" | "W0"), "{line}");
                assert_eq!(attempt.len(), 32, "{line}");
                assert!(attempt.bytes().all(|b| b.is_ascii_hexdigit()), "{line}");
                let unix = unix
                    .strip_prefix("unix_ms=")
                    .unwrap()
                    .parse::<u64>()
                    .unwrap_or_else(|error| panic!("invalid wall clock ({error}): {line}"));
                assert!(unix > 0, "{line}");
                let t = t.strip_prefix("t=").unwrap().parse::<f64>().unwrap();
                if stage.starts_with("base-opening-group-") {
                    let [seconds] = extra else {
                        panic!("missing group seconds: {line}")
                    };
                    assert!(
                        seconds
                            .strip_prefix("seconds=")
                            .unwrap()
                            .parse::<f64>()
                            .unwrap()
                            >= 0.0
                    );
                } else {
                    // A stage's own measurements follow as `key=value` words
                    // (a level's `execute=` and `fill=`, its prove's phases).
                    assert!(
                        extra.iter().all(|word| word
                            .split_once('=')
                            .is_some_and(|(k, v)| { !k.is_empty() && !v.is_empty() })),
                        "{line}"
                    );
                }
                let role_stages = attempts
                    .entry(*attempt)
                    .or_default()
                    .entry(*role)
                    .or_default();
                assert!(
                    role_stages.insert(*stage, t).is_none(),
                    "duplicate stage: {line}"
                );
            }

            let tcp: Vec<_> = attempts
                .values()
                .filter(|roles| roles["C"].contains_key("start-sent-W0"))
                .collect();
            assert_eq!(tcp.len(), 2, "{stderr}");
            let order = |stages: &BTreeMap<&str, f64>, names: &[&str]| {
                for (before, after) in names.iter().zip(&names[1..]) {
                    let t = |name: &str| {
                        *stages
                            .get(name)
                            .unwrap_or_else(|| panic!("missing {name}: {stages:?}"))
                    };
                    assert!(
                        t(before) <= t(after),
                        "{before} must precede {after}: {stages:?}"
                    );
                }
            };
            let leaf = [
                "leaf-plan-done",
                "leaf-emit-done",
                "leaf-compile-done",
                "leaf-prepare-done",
                "leaf-build-done",
                "leaf-prove-start",
                "leaf-prove-end",
            ];
            for roles in tcp {
                let c = &roles["C"];
                let w = &roles["W0"];
                // The coordinator's own thread, from its build to Assign: by
                // default it waits for every reader (ranges and counts),
                // then starts its commit chain; under the tail words the
                // chain starts at its build and Assign once every range is
                // described.
                let to_assign: &[&str] = if tail == Tail::Off {
                    &[
                        "wait-range-readers",
                        "range-readers-done",
                        "own-commits-spawned",
                        "plan-assembled",
                    ]
                } else {
                    &[
                        "own-commits-spawned",
                        "wait-range-metas",
                        "range-metas-done",
                        "plan-assembled",
                    ]
                };
                // Assign on this thread, unless sent beside (all the words).
                let assign_here: &[&str] = if tail == Tail::All {
                    &[]
                } else {
                    &["assign-encode-done", "assign-sent-W0"]
                };
                let main: Vec<&str> = [
                    "attempt-start",
                    "input-checked",
                    "wait-worker-connect-W0",
                    "worker-connected-W0",
                    "start-sent-W0",
                    "input-sent-W0",
                    "execute-start",
                    "execute-prefix-done",
                    "execute-range-done",
                    "range-build-done",
                ]
                .into_iter()
                .chain(to_assign.iter().copied())
                .chain(assign_here.iter().copied())
                .chain([
                    "prepared-roots-done",
                    "wait-receipts",
                    "receipts-received",
                    "seal-start",
                    "receipts-gathered",
                    "seal-done",
                    "bind-encode-done",
                    "bind-sent-W0",
                    "base-openings-start",
                    "base-openings-end",
                    "leaf-arena-done",
                ])
                .collect();
                order(c, &main);
                order(
                    c,
                    &[
                        "input-sent-W0",
                        "stream-closed-received-W0",
                        "range-ready-received-W0",
                        "range-readers-done",
                    ],
                );
                if counts_at_finish {
                    order(
                        c,
                        &[
                            "input-sent-W0",
                            "range-counts-received-W0",
                            "range-ready-received-W0",
                        ],
                    );
                } else {
                    order(
                        c,
                        &[
                            "range-ready-received-W0",
                            "range-counts-received-W0",
                            "range-readers-done",
                        ],
                    );
                }
                order(c, &["bind-sent-W0", "leaf-plan-done"]);
                order(
                    c,
                    &[
                        "prepared-frame-done",
                        "prepared-stacks-done",
                        "prepared-roots-done",
                    ],
                );
                // The commit chain: finish groups, then the global groups
                // once every range's counts are in; joined before the
                // receipts' wait.
                order(
                    c,
                    &[
                        "own-commits-spawned",
                        "final-commits-start",
                        "global-groups-received",
                        "final-commits-done",
                        "own-commits-joined",
                        "wait-receipts",
                    ],
                );
                match tail {
                    Tail::Off => {
                        order(c, &["range-readers-done", "final-commits-start"]);
                        for stage in ["wait-range-metas", "range-metas-done", "range-counts-added"]
                        {
                            assert!(!c.contains_key(stage), "{stage}: {c:?}");
                        }
                    }
                    Tail::CountsAfterAssign | Tail::All => {
                        order(c, &["range-build-done", "own-commits-spawned"]);
                        order(c, &["range-ready-received-W0", "range-metas-done"]);
                        // The receipts' preparation from the plan, beside
                        // the prepared groups' commit, before the commits
                        // are joined.
                        order(
                            c,
                            &[
                                "plan-assembled",
                                "prepared-frame-done",
                                "prepared-stacks-done",
                                "receipt-layouts-done",
                                "local-digests-done",
                                "descriptors-done",
                                "own-commits-joined",
                                "wait-receipts",
                            ],
                        );
                        order(
                            c,
                            &[
                                "prepared-stacks-done",
                                "prepared-roots-done",
                                "own-commits-joined",
                            ],
                        );
                        order(
                            c,
                            &[
                                "range-counts-received-W0",
                                "range-readers-done",
                                "range-counts-added",
                                "own-commits-joined",
                            ],
                        );
                        if tail == Tail::All {
                            // Assign on its own thread, joined before the
                            // coordinator's commits.
                            order(
                                c,
                                &[
                                    "plan-assembled",
                                    "assign-encode-done",
                                    "assign-sent-W0",
                                    "own-commits-joined",
                                ],
                            );
                        }
                        if tail == Tail::CountsAfterAssign {
                            // The counts on this thread, once Assign is out.
                            order(
                                c,
                                &[
                                    "assign-sent-W0",
                                    "range-readers-done",
                                    "range-counts-added",
                                    "prepared-frame-done",
                                ],
                            );
                        }
                    }
                }
                let early = [
                    "leaf-artifacts-local",
                    "leaf-artifacts-received-W0",
                    "leaf-artifacts-sent",
                ];
                if cuts {
                    order(
                        c,
                        &[
                            "leaf-plan-done",
                            "leaf-artifacts-local",
                            "leaf-artifacts-ready",
                        ],
                    );
                    order(
                        c,
                        &[
                            "leaf-artifacts-received-W0",
                            "leaf-received-W0",
                            "leaf-relay-done",
                        ],
                    );
                } else {
                    // No early frame; each serial step after the one it waited on.
                    for name in early {
                        assert!(!c.contains_key(name) && !w.contains_key(name), "{name}");
                    }
                    order(
                        c,
                        &[
                            "final-commits-done",
                            "prepared-roots-done",
                            "bind-sent-W0",
                            "leaf-plan-done",
                        ],
                    );
                    order(
                        c,
                        &[
                            "leaf-received-W0",
                            "leaf-relay-done",
                            "finish-done",
                            "leaf-artifacts-ready",
                        ],
                    );
                }
                order(
                    c,
                    &[
                        "leaf-prove-end",
                        "wait-leaf-relay",
                        "leaf-relay-done",
                        "finish-sent-W0",
                        "wait-finish-W0",
                        "finish-received-W0",
                        "finish-done",
                    ],
                );
                if !drops {
                    order(c, &["finish-done", "join-prove-start"]);
                }
                order(
                    c,
                    &[
                        "leaf-artifacts-ready",
                        "join-compile-start",
                        "join-compile-end",
                        "join-build-start",
                        "join-build-end",
                        "join-prove-start",
                        "join-prove-end",
                        "file-encode-start",
                        "inner-encode-done",
                        "outer-encode-done",
                        "PUBLISHED",
                        "file-check-start",
                        "file-check-end",
                    ],
                );
                order(
                    c,
                    &["join-leaves-checked", "file-encode-start", "PUBLISHED"],
                );
                if drops {
                    order(c, &["PUBLISHED", "join-level-dropped", "file-check-start"]);
                    order(
                        c,
                        &[
                            "leaf-prove-end",
                            "leaf-received-local",
                            "leaf-level-dropped",
                            "join-local-card-free",
                            "join-prove-start",
                        ],
                    );
                    order(
                        w,
                        &[
                            "leaf-prove-end",
                            "leaf-sent",
                            "leaf-level-dropped",
                            "opened-all-sent",
                        ],
                    );
                    for stage in ["join-proof-read-0", "join-proof-read-1"] {
                        order(c, &["join-fill-done", stage, "join-leaves-checked"]);
                    }
                } else {
                    order(
                        c,
                        &["join-prove-end", "join-level-dropped", "file-encode-start"],
                    );
                    order(w, &["leaf-prove-end", "leaf-level-dropped", "leaf-sent"]);
                    if cuts {
                        order(c, &["leaf-level-dropped", "leaf-received-local"]);
                    }
                    for stage in ["join-proof-read-0", "join-proof-read-1"] {
                        order(c, &[stage, "join-fill-done"]);
                    }
                }
                order(
                    w,
                    &[
                        "attempt-start",
                        "wait-input",
                        "input-received",
                        "input-checked",
                        "elf-loaded",
                        "execute-start",
                        "execute-range-done",
                        "range-build-done",
                        "range-ready-sent",
                        // Each group labelled by owner: every commit and
                        // receipt before Assign.
                        "final-commits-done",
                        "receipts-sent",
                        "wait-assign",
                        "assign-received",
                        "wait-bind",
                        "bind-received",
                        "seal-checked",
                        "base-openings-start",
                        "base-openings-end",
                        "leaf-arena-done",
                    ],
                );
                order(
                    w,
                    &[
                        "execute-range-done",
                        "stream-closed-sent",
                        "range-build-done",
                    ],
                );
                if counts_at_finish {
                    order(
                        w,
                        &[
                            "execute-start",
                            "range-counts-early-sent",
                            "range-build-done",
                        ],
                    );
                    assert!(!w.contains_key("range-counts-sent"), "{w:?}");
                } else {
                    order(
                        w,
                        &[
                            "range-ready-sent",
                            "range-counts-sent",
                            "final-commits-done",
                        ],
                    );
                    assert!(!w.contains_key("range-counts-early-sent"), "{w:?}");
                }
                if cuts {
                    order(
                        w,
                        &["leaf-build-done", "leaf-artifacts-sent", "leaf-prove-start"],
                    );
                }
                order(
                    w,
                    &[
                        "leaf-build-done",
                        "leaf-prove-start",
                        "leaf-prove-end",
                        "leaf-sent",
                        "opened-all-sent",
                        "wait-finish",
                        "finish-received",
                        "finish-sent",
                    ],
                );
                for stages in [c, w] {
                    order(stages, &leaf);
                    order(
                        stages,
                        &["base-openings-start", "owner-groups", "base-openings-end"],
                    );
                    order(
                        stages,
                        &[
                            "base-openings-end",
                            "leaf-group-sender-closing",
                            "leaf-group-channel-closed",
                        ],
                    );
                    order(
                        stages,
                        &[
                            "leaf-last-group",
                            "leaf-group-channel-closed",
                            "leaf-stream-done",
                            "leaf-arena-done",
                        ],
                    );
                    order(
                        stages,
                        &[
                            "leaf-arena-done",
                            "leaf-card-request",
                            "leaf-card-acquired",
                            "leaf-build-done",
                        ],
                    );
                    order(
                        stages,
                        &[
                            "leaf-last-group",
                            "leaf-stream-filled",
                            "leaf-group-channel-closed",
                        ],
                    );
                    order(stages, &["leaf-prove-end", "leaf-level-dropped"]);
                    for stage in ["leaf-validate-done", "leaf-prebuild-done"] {
                        order(stages, &["leaf-compile-done", stage, "leaf-prepare-done"]);
                    }
                    order(stages, &["leaf-fill-done", "leaf-prove-start"]);
                    order(stages, &["leaf-arena-done", "leaf-prepare-done"]);
                    order(stages, &["base-openings-end", "leaf-prepare-done"]);
                    order(
                        stages,
                        &["execute-start", "streamed-commits-done", "range-build-done"],
                    );
                    // No machine waits for another's group count.
                    for stage in ["wait-index-base", "index-base-received"] {
                        assert!(!stages.contains_key(stage), "{stage}: {stages:?}");
                    }
                    order(
                        stages,
                        &[
                            "owner-groups",
                            "opened-parts-dropped",
                            "leaf-group-sender-closing",
                        ],
                    );
                    let groups: Vec<_> = stages
                        .keys()
                        .filter(|name| name.starts_with("base-opening-group-"))
                        .collect();
                    assert!(!groups.is_empty());
                    for group in groups {
                        order(stages, &["base-openings-start", group, "owner-groups"]);
                    }
                }
                order(
                    w,
                    &["assign-received", "leaf-assign-start", "leaf-plan-done"],
                );
                if drops {
                    order(
                        w,
                        &[
                            "leaf-prebuild-done",
                            "leaf-prebuild-joined",
                            "leaf-arena-done",
                        ],
                    );
                    order(w, &["leaf-assign-checked", "leaf-arena-done"]);
                } else {
                    order(
                        w,
                        &[
                            "leaf-prebuild-done",
                            "leaf-assign-checked",
                            "leaf-arena-done",
                        ],
                    );
                }
                order(w, &["seal-checked", "leaf-assign-checked"]);
                order(c, &["join-fill-done", "join-prove-start"]);
                if cuts {
                    order(c, &["leaf-artifacts-received-W0", "leaf-artifacts-ready"]);
                    if !drops {
                        order(c, &["leaf-received-W0", "join-fill-done"]);
                    }
                }
            }
        }

        #[test]
        #[ignore = "GPU tier: refusal after publication and checked local re-proof"]
        fn a_refused_range_file_is_replaced_with_a_checked_local_proof() {
            compare_runs(&[2], Refusal::Shipment(2));
        }

        #[test]
        #[ignore = "GPU tier: replica refusal after publication and checked local re-proof"]
        fn a_refused_replica_file_is_replaced_with_a_checked_local_proof() {
            compare_runs(&[], Refusal::Shipment(2));
        }

        #[test]
        #[ignore = "GPU tier: a refused file whose local replacement is refused too"]
        fn a_refused_replacement_ends_in_an_error_with_the_refused_file_in_place() {
            compare_runs(&[2], Refusal::Replacement(1));
        }
    }
}
