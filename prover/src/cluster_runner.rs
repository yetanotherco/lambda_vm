//! Process runner for the block levels over a configured TCP topology: the
//! `cli worker` and `cli prove --topology` roles and `cli verify --statement`.
//!
//! `cli prove --topology` publishes each run's proof file at OUTPUT first and
//! checks it right after, including when a range join uses early leaf
//! artifacts. Neither OUTPUT nor its marker carries trust. A run publishes a
//! range file (a one-card file when the block ends as one range); a
//! consumer compares its statement with the one it expects (program, input,
//! outputs) and verifies it with
//! `BlockLevelsFile::verify_range_compression_ethrex` (or
//! `verify_compression_ethrex` for a one-card file), which checks the ethrex
//! output's chain configuration hash before the proof.
//! `cli verify FILE ELF --statement STATEMENT` ([`verify`]) checks a published
//! file and the statement the consumer expects on the command line: the proof
//! only, for any guest. It applies no chain configuration policy; its accept
//! line names the chain configuration the verified output states
//! ([`chain_config_report`]), which an ethrex block's consumer compares with
//! the configuration it trusts (or runs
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
    ffi::OsStr,
    fs::{self, OpenOptions},
    io::{self, ErrorKind, Read, Write},
    num::NonZeroUsize,
    os::unix::process::CommandExt,
    path::{Path, PathBuf},
    process::Command,
    time::Instant,
};

#[cfg(all(
    feature = "parallel",
    feature = "designb-v3",
    not(feature = "blake2b-320")
))]
use crate::lfm::program_key::Prover;
use crate::{
    block_whir::{
        BlockFormat, BlockOptions, OwnedBlockStatement,
        cluster_tcp::{
            ClusterGuest, ELF_LIMIT, INPUT_LIMIT, Session, Topology, local_fallbacks,
            serve_attempts_with_inputs, serve_resident,
        },
    },
    lfm::{
        cluster_levels::{
            Compressions, UncheckedClusterFile, VerifiedClusterFile, check_shipment,
            prove_cluster_attempt, prove_cluster_block_compression_unchecked,
            prove_range_compression_reference_unchecked,
        },
        last_level::{ProofCompression, compression_setting},
        levels_file::{BlockLevelsFile, MAX_PUBLISHED_BYTES},
        proof::block_base_options_under,
        release_files::{ReleaseFiles, hold_chain},
        verifier_key::VerifierKey,
    },
    zf_format::ZfFormat,
};

/// A runner error, printed by the CLI.
pub type RunError = Box<dyn std::error::Error>;

/// Every run proved and published its file, and this many were not checked: no verifier key was
/// given and the build takes its release files only under one. The CLI gives it an exit code of
/// its own, so a script cannot take such a run for a checked one.
#[derive(Debug)]
pub struct NotChecked(usize);

impl std::fmt::Display for NotChecked {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} published file(s) NOT CHECKED: no --verifier-key was given",
            self.0
        )
    }
}

impl std::error::Error for NotChecked {}

#[cfg(all(test, feature = "test-security"))]
use crate::lfm::cluster_levels::prove_range_compression_reference;

#[derive(Clone, Copy)]
struct ProveSettings {
    runs: NonZeroUsize,
    compression: ProofCompression,
}

/// The range format, installed as the process format before anything reads
/// it: the production block options read the process format
/// (`BlockOptions::production`'s tree drop), so a range command installs it
/// first, as the default block prover does.
fn install_range_format() -> Result<BlockFormat, RunError> {
    let format = crate::block_whir::BlockFormat::DEFAULT;
    ZfFormat::install(format.zf)?;
    Ok(format)
}

/// `cli worker TOPOLOGY ID [--runs N]`: serve `attempts` proofs as worker
/// `id` of `topology`. Under CUDA the process re-executes itself with the
/// worker's cards in `LAMBDA_VM_CARDS` first (CUDA and Rayon read their
/// environment at initialization).
pub fn worker(topology: &Path, id: usize, attempts: NonZeroUsize) -> Result<(), RunError> {
    worker_with_inputs(topology, id, attempts, None)
}

/// Serve as a worker with an optional directory of inputs named by BLAKE3 digest.
pub fn worker_with_inputs(
    topology: &Path,
    id: usize,
    attempts: NonZeroUsize,
    input_dir: Option<&Path>,
) -> Result<(), RunError> {
    crate::setup::install();
    let topology = Topology::read(topology)?;
    let cards = topology.worker_cards(id)?;
    select_cards(&cards)?;
    crate::block_whir::declare_pair_worker();
    let format = install_range_format()?;
    let opts = block_base_options_under(&format.zf);
    serve_attempts_with_inputs(&topology, id, &opts, &format, attempts, input_dir)?;
    Ok(())
}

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

/// Serve successive jobs in one process, including after a failed attempt.
pub fn resident_worker(
    topology: &Path,
    id: usize,
    elf: &Path,
    input_dir: Option<&Path>,
) -> Result<(), RunError> {
    let topology = Topology::read(topology)?;
    select_cards(&topology.worker_cards(id)?)?;
    crate::setup::install();
    crate::block_whir::declare_pair_worker();
    let format = install_range_format()?;
    let opts = block_base_options_under(&format.zf);
    serve_resident(
        &topology,
        id,
        &opts,
        &format,
        read_limited_file(elf, ELF_LIMIT)?,
        input_dir,
    )?;
    Ok(())
}

/// [`resident_worker`] for the program of `package`, whose files this process is bound to: the coordinator
/// is bound to the same package.
#[cfg(all(
    feature = "parallel",
    feature = "designb-v3",
    not(feature = "blake2b-320")
))]
pub fn resident_package_worker(
    topology: &Path,
    id: usize,
    package: &Path,
    input_dir: Option<&Path>,
) -> Result<(), RunError> {
    let topology = Topology::read(topology)?;
    // First: it may start this process again, and a process is bound once.
    select_cards(&topology.worker_cards(id)?)?;
    crate::setup::install();
    crate::block_whir::declare_pair_worker();
    let prover = Prover::bind(package)?;
    hold_chain(prover.cluster_compressions()?, topology.workers())?;
    let format = install_range_format()?;
    let opts = block_base_options_under(&format.zf);
    let elf = prover.elf().to_vec();
    serve_resident(&topology, id, &opts, &format, elf, input_dir)?;
    Ok(())
}

fn require_cards(cards: &str) -> Result<(), RunError> {
    if cards.is_empty() {
        return Ok(());
    }
    if cfg!(feature = "cuda") && std::env::var("LAMBDA_VM_CARDS").as_deref() != Ok(cards) {
        return Err(format!("set LAMBDA_VM_CARDS={cards} before CUDA initializes").into());
    }
    Ok(())
}

fn read_limited(reader: impl Read, limit: usize) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    reader.take(limit as u64 + 1).read_to_end(&mut bytes)?;
    if bytes.len() > limit {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            format!("input exceeds {limit} bytes"),
        ));
    }
    Ok(bytes)
}

fn read_limited_file(path: &Path, limit: usize) -> io::Result<Vec<u8>> {
    read_limited(fs::File::open(path)?, limit)
        .map_err(|error| io::Error::new(error.kind(), format!("{}: {error}", path.display())))
}

/// A coordinator whose own release files are not the ones the release's key pins would have every
/// file it proves refused, a local fallback's too: with a key given it does not start, and the
/// error names the file. A key this build cannot verify under ([`VerifierKey::check_build`]) is
/// refused first: no file it proves could be checked.
fn hold_release_files(elf: &[u8], key: Option<&VerifierKey>) -> Result<(), RunError> {
    let Some(key) = key else {
        return Ok(());
    };
    key.check(elf)?;
    key.check_build()
        .map_err(|why| format!("--verifier-key: {why}"))?;
    ReleaseFiles::hold_loaded(key).map_err(|why| format!("--verifier-key: {why}: refused").into())
}

/// A build that proves under release files takes `fallback local` only with the release's key. A
/// local proof rests on this coordinator's own files alone, and without the key nothing says that
/// they are the release's.
fn fallback_has_a_key(fallback: bool, keyed: bool) -> Result<(), RunError> {
    if !crate::lfm::release_files::RELEASE_BUILD || !fallback || keyed {
        return Ok(());
    }
    Err(
        "`fallback local` needs --verifier-key in this build, which holds this coordinator's own \
         release files to the release; give the key or drop the line: refused"
            .into(),
    )
}

/// An in-process coordinator that accepts different private inputs.
pub struct ResidentCoordinator {
    topology: Topology,
    session: Session,
    options: BlockOptions,
    compression: Compressions,
    /// The package proved from: its verifier's rules for a public output are asked before a file is
    /// published.
    #[cfg(all(
        feature = "parallel",
        feature = "designb-v3",
        not(feature = "blake2b-320")
    ))]
    package: Option<Prover>,
}

/// Read a guest ELF within the cluster's limit, once for a whole series
/// ([`ResidentCoordinator::new`]).
pub fn read_guest_elf(elf: &Path) -> io::Result<Vec<u8>> {
    read_limited_file(elf, ELF_LIMIT)
}

impl ResidentCoordinator {
    /// A coordinator whose session proves `elf` ([`read_guest_elf`]'s bytes), refused if the
    /// release files it loaded are not the ones `key` pins ([`hold_release_files`]).
    pub fn new(
        topology: &Path,
        elf: Vec<u8>,
        compression: ProofCompression,
        cards: &str,
        key: Option<&VerifierKey>,
    ) -> Result<Self, RunError> {
        require_cards(cards)?;
        crate::setup::install();
        install_range_format()?;
        hold_release_files(&elf, key)?;
        let topology = Topology::read(topology)?;
        fallback_has_a_key(topology.local_fallback(), key.is_some())?;
        let compression = compression.into();
        hold_chain(compression, topology.workers())?;
        Ok(Self {
            topology,
            session: Session::new(elf, key.is_some())?,
            options: BlockOptions::production(),
            compression,
            #[cfg(all(
                feature = "parallel",
                feature = "designb-v3",
                not(feature = "blake2b-320")
            ))]
            package: None,
        })
    }

    /// A coordinator whose session proves the program of the package `prover` is bound to. The package's
    /// files were held to its key when it was bound, so `fallback local` needs no other key. A worker is
    /// bound to the same package ([`resident_package_worker`]): the two compare their files when they
    /// connect.
    #[cfg(all(
        feature = "parallel",
        feature = "designb-v3",
        not(feature = "blake2b-320")
    ))]
    pub fn of_package(topology: &Path, prover: Prover, cards: &str) -> Result<Self, RunError> {
        require_cards(cards)?;
        crate::setup::install();
        install_range_format()?;
        let topology = Topology::read(topology)?;
        let compression = prover.cluster_compressions()?;
        hold_chain(compression, topology.workers())?;
        Ok(Self {
            topology,
            session: Session::new(prover.elf().to_vec(), true)?,
            options: BlockOptions::production(),
            compression,
            package: Some(prover),
        })
    }

    pub fn prove(&mut self, input: &[u8]) -> Result<VerifiedClusterFile, RunError> {
        let result = (|| {
            let shipment = prove_cluster_attempt(
                ClusterGuest::Session(&self.session),
                input,
                &self.options,
                &self.topology,
                self.compression,
                self.session.keyed(),
            )?;
            let clock = shipment.stage_clock();
            clock.mark("file-check-start");
            let checked = check_shipment(shipment, None);
            clock.mark("file-check-end");
            Ok(checked?)
        })();
        if result.is_err() {
            self.session.close_peers();
        }
        // A failed job keeps nothing: its cycles were reset when the levels
        // ended, so the keep rule would not see a large job.
        crate::alloc_purge::purge_resident_job(result.is_ok());
        result
    }

    /// Read a private input within the wire limit, prove it and publish the
    /// file at `output` without the coordinator's own file check: the caller
    /// verifies the published file with the public verifier. Returns the
    /// proving seconds, from the start of the proving call (every attempt,
    /// retry and fallback in it) to the proof in memory, and the cycles.
    pub fn prove_file_unchecked_to(
        &mut self,
        input: &Path,
        output: &Path,
    ) -> Result<(f64, u64), RunError> {
        let input = read_limited_file(input, INPUT_LIMIT)?;
        self.prove_unchecked_to(&input, output)
    }

    /// [`Self::prove_file_unchecked_to`] of a private input in memory.
    pub fn prove_unchecked_to(
        &mut self,
        input: &[u8],
        output: &Path,
    ) -> Result<(f64, u64), RunError> {
        ensure_absent(output)?;
        let result = (|| -> Result<(f64, u64), RunError> {
            let start = std::time::Instant::now();
            let shipment = prove_cluster_attempt(
                ClusterGuest::Session(&self.session),
                input,
                &self.options,
                &self.topology,
                self.compression,
                self.session.keyed(),
            )?;
            let proving_seconds = shipment.proving_seconds_since(start);
            let clock = shipment.stage_clock();
            #[cfg(all(
                feature = "parallel",
                feature = "designb-v3",
                not(feature = "blake2b-320")
            ))]
            if let Some(package) = &self.package {
                let refused = |e| format!("the proof is not written: {e}");
                package
                    .takes(&shipment.contents().0.public_output)
                    .map_err(refused)?;
            }
            let bytes = shipment.to_archive_bytes()?;
            clock.mark("outer-encode-done");
            publish_new(output, &bytes)?;
            clock.mark("PUBLISHED");
            Ok((proving_seconds, shipment.cycles))
        })();
        if result.is_err() {
            self.session.close_peers();
            // A failed job keeps nothing (the caller's purge then finds
            // nothing to return).
            crate::alloc_purge::purge_resident_job(false);
        }
        result
    }

    /// Return the freed host pages of the last job.
    pub fn purge(&self) {
        crate::alloc_purge::purge_resident_job(true);
    }

    /// Read a private input within the wire limit, then prove and publish it.
    pub fn prove_file_to(&mut self, input: &Path, output: &Path) -> Result<String, RunError> {
        let input = read_limited_file(input, INPUT_LIMIT)?;
        self.prove_to(&input, output)
    }

    /// Publish into a new path only after the coordinator's proof check succeeds.
    pub fn prove_to(&mut self, input: &[u8], output: &Path) -> Result<String, RunError> {
        ensure_absent(output)?;
        let proof = self.prove(input)?;
        let public_output = proof
            .statement()
            .public_output
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        let clock = proof.stage_clock();
        let bytes = proof.into_archive_bytes()?;
        clock.mark("outer-encode-done");
        publish_new(output, &bytes)?;
        Ok(public_output)
    }
}

/// `cli prove ELF --topology TOPOLOGY [--input INPUT] -o OUTPUT [--runs N]
/// [--compression N]`: this process coordinates `topology` and publishes
/// each run's file at `output`, checks it, and replaces a refused file with a
/// checked local proof (the module's description). Without `--compression`
/// the profile is `LAMBDA_VM_COMPRESSION`'s, else the default. A design B build takes its
/// release files only under the key that pins them (`key`, `--verifier-key`): without one it
/// says that the published file was not checked and ends in [`NotChecked`]; with one, a file
/// that cannot be checked is an error.
#[allow(clippy::too_many_arguments)]
pub fn prove(
    topology: &Path,
    elf: &Path,
    input: Option<&Path>,
    output: &Path,
    runs: NonZeroUsize,
    compression: Option<ProofCompression>,
    key: Option<&VerifierKey>,
) -> Result<(), RunError> {
    crate::setup::install();
    let topology = Topology::read(topology)?;
    let settings = ProveSettings {
        runs,
        compression: compression_setting(compression)?.unwrap_or(ProofCompression::DEFAULT),
    };
    install_range_format()?;
    let options = BlockOptions::production();
    let elf_bytes = read_limited_file(elf, ELF_LIMIT)?;
    let input_bytes = match input {
        Some(input) => read_limited_file(input, INPUT_LIMIT)?,
        None => Vec::new(),
    };
    hold_release_files(&elf_bytes, key)?;
    fallback_has_a_key(topology.local_fallback(), key.is_some())?;
    hold_chain(settings.compression.into(), topology.workers())?;
    prove_runs(
        &topology,
        &elf_bytes,
        &input_bytes,
        &options,
        settings,
        output,
        key,
    )
}

/// `cli verify FILE ELF --statement STATEMENT`: [`verify_published`]'s check
/// under the range format (as every range command), and its accept line.
pub fn verify(elf: &Path, statement: &OsStr, file: &Path) -> Result<String, RunError> {
    verify_with_key(elf, statement, file, None)
}

/// Verify a published proof for the claimed statement with an optional
/// trusted key, as in [`verify`].
pub fn verify_with_key(
    elf: &Path,
    statement: &OsStr,
    file: &Path,
    key: Option<&VerifierKey>,
) -> Result<String, RunError> {
    crate::setup::install();
    install_range_format()?;
    verify_line(&fs::read(elf)?, statement, file, key)
}

/// `cli verify --statement`'s verdict: the accept line ([`accepted_line`]) of the
/// statement [`verify_published`] accepted, or its refusal, which carries
/// nothing about the chain configuration.
fn verify_line(
    elf: &[u8],
    statement: &OsStr,
    file: &Path,
    key: Option<&VerifierKey>,
) -> Result<String, RunError> {
    let statement = verify_published(elf, statement, file, key)?;
    Ok(accepted_line(&statement.public_output))
}

/// `cli verify --statement`'s line for an accepted file: the chain configuration the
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
/// executed under, for `cli verify --statement`, which checks the proof only and
/// applies no configuration policy (`verify` and the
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

/// `cli verify FILE ELF --statement STATEMENT`: FILE a published block proof
/// (`LVBLOCK3`: a range file, or a one-card file), STATEMENT the
/// statement the caller expects as an archived `OwnedBlockStatement`, or `-`
/// for the statement published with FILE, whose public output the caller
/// then compares with what it expects (printed on acceptance). Any other
/// FILE is refused before anything is derived, and so is a FILE published
/// for another statement; then the public verifier alone decides: a 0x85
/// file by `verify_range_compression`, a one-card file by
/// `verify_blake3_block_compression`, each under the profile its header
/// names. Both check the proof only, for any guest: an ethrex block's
/// consumer compares the chain configuration the accept line reports
/// ([`chain_config_report`]) with the one it trusts. Returns the statement
/// the file was accepted for.
fn verify_published(
    elf: &[u8],
    statement: &OsStr,
    file: &Path,
    key: Option<&VerifierKey>,
) -> Result<OwnedBlockStatement, RunError> {
    let mut file_bytes = Vec::new();
    use std::io::Read;
    fs::File::open(file)?
        .take(MAX_PUBLISHED_BYTES as u64 + 1)
        .read_to_end(&mut file_bytes)?;
    if file_bytes.len() > MAX_PUBLISHED_BYTES {
        return Err(format!("the published proof exceeds {MAX_PUBLISHED_BYTES} bytes").into());
    }
    let file = file_bytes;
    let range = BlockLevelsFile::is_range_published(&file);
    let (compression, mut published) = if range {
        BlockLevelsFile::from_range_published(&file, None)?
    } else if BlockLevelsFile::is_published(&file) {
        BlockLevelsFile::from_published(&file, None)?
    } else {
        return Err("FILE is not a published block proof (no LVBLOCK3 header)".into());
    };
    if statement != OsStr::new("-") {
        let expected = aligned(&fs::read(statement)?);
        let expected = rkyv::from_bytes::<OwnedBlockStatement, rkyv::rancor::Error>(&expected)?;
        let bytes = |statement: &OwnedBlockStatement| {
            rkyv::to_bytes::<rkyv::rancor::Error>(statement).map(|bytes| bytes.to_vec())
        };
        if bytes(&expected)? != bytes(&published.statement)? {
            return Err("FILE was published for another statement than STATEMENT".into());
        }
        published.statement = expected;
    }
    if let Some(key) = key {
        key.verify(elf, &published, compression, range)?;
    } else if range {
        published.verify_range_compression(elf, compression)?;
    } else {
        published.verify_compression(elf, compression)?;
    }
    Ok(published.statement)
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
    key: Option<&VerifierKey>,
) -> Result<(), RunError> {
    let marker = refused_marker(output);
    let cuts = topology.range_cuts();
    let mut not_checked = 0;
    for number in 1..=settings.runs.get() {
        let start = Instant::now();
        let fallbacks = local_fallbacks();
        let mut shipment = prove_cluster_block_compression_unchecked(
            elf,
            input,
            options,
            topology,
            settings.compression,
            key.is_some(),
        )?;
        let clock = shipment.stage_clock();
        let file = shipment.to_archive_bytes()?;
        clock.mark("outer-encode-done");
        publish(output, &file)?;
        eprintln!(
            "{}",
            published_line(
                number,
                local_fallbacks() != fallbacks,
                start.elapsed().as_secs_f64()
            )
        );
        clock.mark("PUBLISHED");
        shipment.release_join_level();

        // Neither accepted nor refused: the published file stays, and so does the marker.
        if let Some(why) = shipment.unchecked_without(key)? {
            let line = not_checked_line(number, output, &why);
            if key.is_some() {
                return Err(line.into());
            }
            eprintln!("{line}");
            not_checked += 1;
            continue;
        }
        clock.mark("file-check-start");
        let check_start = Instant::now();
        let misfits = crate::replay_misfits();
        let checked = check_published(number, output, shipment, key);
        let misfits = crate::replay_misfits() - misfits;
        let check_wall = check_start.elapsed().as_secs_f64();
        clock.mark("file-check-end");
        match checked {
            Ok(_) => {
                eprintln!("{}", file_accepted_line(number, check_wall, misfits));
                update_refused_marker(&marker, number, None)?;
            }
            Err(reason) => {
                let reason = one_line(&reason);
                eprintln!("CLUSTER FILE CHECK {number} REFUSED {check_wall:.6} {reason}");
                replace_refused(number, output, &marker, &reason, || {
                    let local = prove_range_compression_reference_unchecked(
                        elf,
                        input,
                        options,
                        cuts,
                        settings.compression,
                    )?;
                    let checked = check_replacement(number, output, local, key)?;
                    checked.into_archive_bytes()
                })?;
                eprintln!(
                    "CLUSTER PROVE RUN {number} REPUBLISHED LOCAL WALL {:.6}",
                    start.elapsed().as_secs_f64()
                );
            }
        }
    }
    if not_checked > 0 {
        return Err(NotChecked(not_checked).into());
    }
    Ok(())
}

/// The wall line printed once a run's file is published. A run whose TCP
/// attempt fell back to a local proof says so in place of `PUBLISHED`, so a
/// timing read that counts `PUBLISHED WALL` lines never counts a local proof
/// as a cluster run.
fn published_line(number: usize, fell_back: bool, wall: f64) -> String {
    if fell_back {
        format!("CLUSTER PROVE RUN {number} LOCAL FALLBACK WALL {wall:.6}")
    } else {
        format!("CLUSTER PROVE RUN {number} PUBLISHED WALL {wall:.6}")
    }
}

/// The line of a run whose published file passed this process's check, with `misfits` recorded groups that
/// did not fit ([`crate::replay_misfits`]): a verifier from before the second pass refuses such a file.
fn file_accepted_line(number: usize, wall: f64, misfits: usize) -> String {
    let line = format!("CLUSTER FILE CHECK {number} ACCEPTED {wall:.6}");
    if misfits == 0 {
        return line;
    }
    format!(
        "{line} MISFIT: {misfits} recorded groups did not fit, their own runs used (see DBV REPLAY \
         MISFIT above); a verifier without the second pass refuses this file"
    )
}

/// The line of a run whose published file this process cannot check.
fn not_checked_line(number: usize, output: &Path, why: &str) -> String {
    format!(
        "CLUSTER FILE CHECK {number} NOT CHECKED: {why}; {} is published, verify it with the \
         release's key",
        output.display()
    )
}

fn check_published(
    _number: usize,
    _output: &Path,
    shipment: UncheckedClusterFile<'_>,
    key: Option<&VerifierKey>,
) -> Result<VerifiedClusterFile, String> {
    #[cfg(all(test, feature = "test-security"))]
    tests::tcp::observe_publication(_number, _output)?;
    check_shipment(shipment, key)
}

fn check_replacement(
    _number: usize,
    _output: &Path,
    local: UncheckedClusterFile<'_>,
    key: Option<&VerifierKey>,
) -> Result<VerifiedClusterFile, String> {
    #[cfg(all(test, feature = "test-security"))]
    tests::tcp::observe_replacement(_number, _output)?;
    check_shipment(local, key)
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
pub fn publish(output: &Path, bytes: &[u8]) -> std::io::Result<()> {
    publish_with(output, bytes, |temporary, output| {
        fs::rename(temporary, output)
    })
}

/// Refuse a path that already exists (a dangling link included): checked
/// before a proof, so a taken name costs no proving; [`publish_new`] refuses
/// it again when it publishes.
pub fn ensure_absent(output: &Path) -> io::Result<()> {
    match fs::symlink_metadata(output) {
        Ok(_) => Err(io::Error::new(
            ErrorKind::AlreadyExists,
            format!("{} already exists", output.display()),
        )),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

/// Linking the synced tempfile installs a complete file only if the destination
/// is still absent. The tempfile is in the output directory.
pub fn publish_new(output: &Path, bytes: &[u8]) -> io::Result<()> {
    publish_with(output, bytes, |temporary, output| {
        fs::hard_link(temporary, output)?;
        fs::remove_file(temporary)
    })
}

/// Whether [`publish_new_together`] can put a file at `output`, asked before a proof is made for it:
/// the path ends in a file's name, one that no temporary beside another file has, nothing is there,
/// and the directory takes a new file and a hard link to one.
pub fn ensure_publishable(output: &Path) -> io::Result<()> {
    ensure_publishable_with(output, |from, to| fs::hard_link(from, to))
}

fn ensure_publishable_with(
    output: &Path,
    link: impl Fn(&Path, &Path) -> io::Result<()>,
) -> io::Result<()> {
    let refused = |why: &str| Err(io::Error::new(ErrorKind::InvalidInput, why));
    // `file_name` also takes `out/` and `out/.` for `out`; a link to those fails.
    let path = output.as_os_str().as_encoded_bytes();
    let Some(name) = output.file_name() else {
        return refused("the path has no file name");
    };
    if !path.ends_with(name.as_encoded_bytes()) {
        return refused("the path does not end in a file name");
    }
    let name = name.to_string_lossy().to_lowercase();
    if name.ends_with(".tmp") || name.ends_with(".link") {
        return refused("a name in .tmp or .link is for temporary files: take another");
    }
    ensure_absent(output)?;
    let (temporary, _) = create_temporary(output)?;
    let mut names = vec![temporary];
    let mut result = Err(ErrorKind::AlreadyExists.into());
    for index in 0..TEMPORARY_NAMES {
        let other = names[0].with_extension(format!("{index}.link"));
        result = link(&names[0], &other);
        match &result {
            Ok(()) => names.push(other),
            Err(error) if error.kind() == ErrorKind::AlreadyExists => continue,
            Err(_) => {}
        }
        break;
    }
    let result = result.map_err(|e| {
        let why = "the file system there refuses hard links, which this command needs";
        io::Error::new(e.kind(), format!("{why}: {e}"))
    });
    reported(result, removed(names.iter().map(PathBuf::as_path)))
}

/// [`publish_new`] for files that go together: each is written whole beside its place, then linked
/// there, which never replaces a file. When one can't be, the ones this call put in their places are
/// removed again. Any that can't be removed is named in the error, as is a sync that failed with both
/// in place. A reader between the links can meet some alone, and a crash can leave some, or temporaries.
pub fn publish_new_together(files: &[(&Path, &[u8])]) -> io::Result<()> {
    let (mut staged, mut placed) = (Vec::new(), 0);
    let mut run = || {
        for (output, bytes) in files {
            let (temporary, file) = create_temporary(output)?;
            staged.push(temporary);
            write_synced(file, bytes)?;
        }
        for ((output, _), temporary) in files.iter().zip(&staged) {
            fs::hard_link(temporary, output)?;
            placed += 1;
        }
        Ok(())
    };
    let result: io::Result<()> = run();
    let undone = if result.is_ok() { 0 } else { placed };
    let undone = files[..undone].iter().map(|(output, _)| *output);
    reported(
        result,
        removed(undone.chain(staged.iter().map(PathBuf::as_path))),
    )?;
    let synced = files.iter().try_for_each(|(at, _)| sync_directory(at));
    synced.map_err(in_place)
}

/// Removes files this process made; those it couldn't, by name.
fn removed<'a>(names: impl Iterator<Item = &'a Path>) -> Option<String> {
    let failed = |name: &Path| {
        let error = fs::remove_file(name).err()?;
        Some(format!("{} ({error})", name.display()))
    };
    let left: Vec<_> = names.filter_map(failed).collect();
    (!left.is_empty()).then(|| format!("not removed: {}", left.join(", ")))
}

/// `result`, with the files `left` behind: in its error, or else in a warning.
fn reported(result: io::Result<()>, left: Option<String>) -> io::Result<()> {
    match (result, left) {
        (Err(error), Some(left)) => Err(io::Error::new(error.kind(), format!("{error}; {left}"))),
        (Ok(()), Some(left)) => {
            eprintln!("WARNING: temporary files {left}");
            Ok(())
        }
        (result, None) => result,
    }
}

/// The words of a sync that failed once the files were in their places.
fn in_place(error: io::Error) -> io::Error {
    let said = format!("the files are in place, but their directory is not synced: {error}");
    io::Error::new(error.kind(), said)
}

fn publish_with(
    output: &Path,
    bytes: &[u8],
    install: impl FnOnce(&Path, &Path) -> io::Result<()>,
) -> io::Result<()> {
    let (temporary, file) = create_temporary(output)?;
    let result = write_synced(file, bytes).and_then(|()| install(&temporary, output));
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

    /// Only a build under release files needs the key, and only for the fallback.
    #[test]
    fn a_local_fallback_under_release_files_needs_the_key() {
        fallback_has_a_key(false, false).unwrap();
        fallback_has_a_key(true, true).unwrap();
        let refused = fallback_has_a_key(true, false);
        assert_eq!(refused.is_err(), crate::lfm::release_files::RELEASE_BUILD);
    }

    /// A coordinator of a build without design B refuses a key that pins a design B release file, by
    /// name, before it starts a job: the one-shot prove publishes nothing, and the resident one is
    /// refused before it reads its topology. The resident call under a key that pins none gets past
    /// it, to the topology that is not there.
    #[cfg(all(not(feature = "canon-tiers"), not(feature = "blake2b-320")))]
    #[test]
    fn a_coordinator_without_design_b_refuses_a_design_b_key_at_its_start() {
        let elf = include_bytes!("lfm/testdata/basic-program.elf");
        let dir = scratch("design-b-key");
        let (guest, output) = (dir.join("guest.elf"), dir.join("block.proof"));
        let topology = dir.join("topology");
        fs::write(&guest, elf).unwrap();
        let resident = |key: &VerifierKey| {
            let absent = dir.join("no-topology");
            let level = ProofCompression::DEFAULT;
            match ResidentCoordinator::new(&absent, elf.to_vec(), level, "", Some(key)) {
                Ok(_) => panic!("no topology"),
                Err(e) => e.to_string(),
            }
        };
        let plain = VerifierKey::new(elf);
        let unpinned = resident(&plain);
        assert!(!unpinned.contains("design B"), "{unpinned}");
        let pinned = VerifierKey::new(elf).with_designb_macros([1; 32]);
        let want = "--verifier-key: a design B verifier key (it pins the release macros)";
        let e = resident(&pinned);
        assert!(e.starts_with(want), "{e}");
        // No worker listens at the topology's address: the refusal comes before one is asked.
        fs::write(
            &topology,
            "coordinator 127.0.0.1:1\nworker 127.0.0.1:2 0 -\nwindows auto\n",
        )
        .unwrap();
        let runs = NonZeroUsize::MIN;
        let e = prove(&topology, &guest, None, &output, runs, None, Some(&pinned))
            .unwrap_err()
            .to_string();
        assert!(e.starts_with(want), "{e}");
        assert!(!output.exists(), "nothing is published");
        fs::remove_dir_all(dir).unwrap();
    }

    /// The coordinator's line for an accepted file is as it was when every recorded group fitted, and says so
    /// when one did not.
    #[test]
    fn a_misfit_is_on_the_file_checks_line() {
        let line = |misfits| file_accepted_line(3, 0.5, misfits);
        assert_eq!(line(0), "CLUSTER FILE CHECK 3 ACCEPTED 0.500000");
        assert!(line(2).starts_with(&format!("{} MISFIT: 2 recorded", line(0))));
    }

    #[test]
    fn an_oversized_input_is_refused_after_one_extra_byte() {
        let mut input = io::Cursor::new([0; 256]);
        let error = read_limited(&mut input, 16).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidData);
        assert_eq!(input.position(), 17);
    }

    #[test]
    fn files_that_go_together_are_all_new_or_none_is_left() {
        let dir = scratch("together");
        let at = |name: &str| dir.join(name);
        let count = || fs::read_dir(&dir).unwrap().count();
        let (a, b, d) = (at("a"), at("b"), at("d"));
        for place in [&a, &b] {
            ensure_publishable(place).unwrap();
        }
        assert_eq!(count(), 0, "the question leaves nothing");
        publish_new_together(&[(&a, b"a"), (&b, b"b")]).unwrap();
        assert_eq!(fs::read(&a).unwrap(), b"a");
        assert_eq!(fs::read(&b).unwrap(), b"b");
        assert_eq!(count(), 2, "no temporary left");
        // A place taken, by a file or by a directory, is refused before and at the write, whichever
        // of the two it is: what was there stays, and nothing new does.
        fs::create_dir(&d).unwrap();
        let c = at("c");
        for taken in [&a, &d] {
            let kind = ensure_publishable(taken).unwrap_err().kind();
            assert_eq!(kind, ErrorKind::AlreadyExists);
            for pair in [[&c, taken], [taken, &c]] {
                let files = pair.map(|place| (place.as_path(), &b"new"[..]));
                let error = publish_new_together(&files).unwrap_err();
                assert_eq!(error.kind(), ErrorKind::AlreadyExists);
                assert_eq!((fs::read(&a).unwrap(), count()), (b"a".to_vec(), 3));
            }
        }
        // One place given twice.
        publish_new_together(&[(&c, b"1"), (&c, b"2")]).unwrap_err();
        assert_eq!(count(), 3);
        ensure_publishable(&at("absent/c")).unwrap_err();
        // The second can't be staged: the first is not put in its place.
        let nowhere = at("absent/c");
        for pair in [[&c, &nowhere], [&nowhere, &c]] {
            let files = pair.map(|place| (place.as_path(), &b"new"[..]));
            let error = publish_new_together(&files).unwrap_err();
            assert_eq!((error.kind(), count()), (ErrorKind::NotFound, 3));
        }
        let error = in_place(io::Error::from(ErrorKind::PermissionDenied));
        assert!(error.to_string().starts_with("the files are in place"));
        assert_eq!(error.kind(), ErrorKind::PermissionDenied);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_place_no_file_could_be_put_at_is_refused_before() {
        let dir = scratch("publishable");
        let at = |name: &str| dir.join(name);
        let refused = |place: PathBuf, word: &str| {
            let error = ensure_publishable(&place).unwrap_err().to_string();
            assert!(error.contains(word), "{}: {error}", place.display());
            assert_eq!(fs::read_dir(&dir).unwrap().count(), 0);
        };
        // A name a temporary could have, beside another file or in the question itself.
        let pid = std::process::id();
        for name in [
            format!("out.{pid}.0.tmp"),
            format!("out.{pid}.0.0.link"),
            "OUT.TMP".into(),
            "out.Link".into(),
        ] {
            refused(at(&name), "is for temporary files");
        }
        refused(at("out/"), "does not end in a file name");
        refused(at("out/."), "does not end in a file name");
        refused(at("absent/.."), "has no file name");
        ensure_publishable(&at("out.tmp.proof")).unwrap();
        // A file system that refuses the link, and a probe's name that is taken.
        let none = |_: &Path, _: &Path| Err(io::Error::from(ErrorKind::Unsupported));
        let error = ensure_publishable_with(&at("out"), none).unwrap_err();
        assert!(error.to_string().contains("refuses hard links"), "{error}");
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 0);
        let taken = at(&format!("out.{pid}.0.0.link"));
        fs::write(&taken, b"theirs").unwrap();
        ensure_publishable(&at("out")).unwrap();
        assert_eq!(fs::read(&taken).unwrap(), b"theirs");
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_file_that_is_not_removed_is_named() {
        let dir = scratch("left");
        let (there, gone) = (dir.join("there"), dir.join("gone"));
        fs::write(&there, b"").unwrap();
        let left = removed([there.as_path(), &gone].into_iter()).unwrap();
        assert!(!there.exists());
        assert!(left.contains("gone") && !left.contains("there"), "{left}");
        let error = reported(Err(ErrorKind::NotFound.into()), Some(left)).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::NotFound);
        assert!(error.to_string().contains("not removed: "), "{error}");
        reported(Ok(()), Some("not removed: x".into())).expect("a warning alone");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_resident_publication_cannot_replace_a_path_created_after_the_precheck() {
        let dir = scratch("new-proof");
        let output = dir.join("block.proof");
        let nonexistent = dir.join("absent");
        ensure_absent(&output).unwrap();
        std::os::unix::fs::symlink(&nonexistent, &output).unwrap();
        assert_eq!(
            ensure_absent(&output).unwrap_err().kind(),
            ErrorKind::AlreadyExists
        );
        assert_eq!(
            publish_new(&output, b"proof").unwrap_err().kind(),
            ErrorKind::AlreadyExists
        );
        assert_eq!(fs::read_link(&output).unwrap(), nonexistent);
        fs::remove_file(&output).unwrap();
        publish_new(&output, b"proof").unwrap();
        assert_eq!(
            publish_new(&output, b"another proof").unwrap_err().kind(),
            ErrorKind::AlreadyExists
        );
        assert_eq!(fs::read(&output).unwrap(), b"proof");
        fs::remove_dir_all(dir).unwrap();
    }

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
    /// (0x85), as a one-machine file (version 9) and as the older range
    /// archive (0x82), each over a junk proof, is refused, and the refusal
    /// names neither the configuration nor the chain.
    #[test]
    fn a_refused_file_says_nothing_about_the_chain_configuration() {
        use crate::lfm::last_level::CLUSTER_COMPRESSION_FILE_VERSION;
        use executor::ethrex_output::KNOWN_CHAINS;
        let (_, _, mainnet) = KNOWN_CHAINS[0];
        let statement = mainnet_statement();
        let junk = vec![9u8; 64];
        let one = BlockLevelsFile {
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
        for (name, bytes) in [("0x85", range), ("v9", one), ("0x82", archive)] {
            let path = dir.join(name);
            fs::write(&path, bytes).unwrap();
            let error = verify_line(b"not an elf", OsStr::new("-"), &path, None)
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

    /// ★ A published file whose outer version is a retired one (the
    /// uncompressed range files 0x81 and 0x82, the rkyv-era version 4) is
    /// refused by that version before anything is derived, by both readers
    /// and by `cli verify --statement`'s ([`verify_published`]), each naming
    /// the version it read and the one it takes. RED target: the version
    /// checks of `BlockLevelsFile::read_published`.
    #[test]
    fn a_retired_outer_version_is_refused_by_number_before_any_derivation() {
        use crate::lfm::cluster_levels::DERIVATIONS;
        use crate::lfm::last_level::{CLUSTER_LAST_FILE_VERSION, CLUSTER_POINTS_FILE_VERSION};
        let one = BlockLevelsFile {
            statement: mainnet_statement(),
            last_level: vec![9u8; 64],
        }
        .to_published_bytes(ProofCompression::One)
        .unwrap();
        let derived = || DERIVATIONS.with(std::cell::Cell::get);
        let before = derived();
        let dir = scratch("retired-outer");
        for version in [CLUSTER_LAST_FILE_VERSION, CLUSTER_POINTS_FILE_VERSION, 4] {
            let mut bytes = one.clone();
            bytes[8] = version;
            let error = BlockLevelsFile::from_published(&bytes, None).unwrap_err();
            assert_eq!(
                error,
                format!(
                    "block proof version {version:#x}, expected {:#x}",
                    crate::lfm::last_level::LAST_FILE_VERSION_COMPRESSION
                )
            );
            let error = BlockLevelsFile::from_range_published(&bytes, None).unwrap_err();
            assert_eq!(
                error,
                format!(
                    "block proof version {version:#x}, expected {:#x}",
                    crate::lfm::last_level::CLUSTER_COMPRESSION_FILE_VERSION
                )
            );
            let path = dir.join(format!("{version:#x}"));
            fs::write(&path, &bytes).unwrap();
            let error = verify_published(b"not an elf", OsStr::new("-"), &path, None)
                .map(|_| ())
                .unwrap_err()
                .to_string();
            assert!(
                error.contains(&format!(
                    "block proof version {version:#x}, expected {:#x}",
                    crate::lfm::last_level::LAST_FILE_VERSION_COMPRESSION
                )),
                "{version:#x}: {error}"
            );
        }
        assert_eq!(derived(), before, "nothing derived");
        let _ = fs::remove_dir_all(&dir);
    }

    /// A statement stating mainnet's ethrex output, for files a test refuses.
    fn mainnet_statement() -> OwnedBlockStatement {
        use executor::ethrex_output::KNOWN_CHAINS;
        let (_, _, mainnet) = KNOWN_CHAINS[0];
        OwnedBlockStatement {
            table_num_vars: vec![21, 16, 6],
            runtime_page_ranges: Vec::new(),
            table_counts: crate::TableCounts {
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
            split: None,
        }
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

    #[cfg(feature = "test-security")]
    pub(super) mod tcp {
        use super::*;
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
        #[ignore = "GPU tier: runner worker subprocess entry"]
        fn worker_process() {
            let path = std::env::var_os("LAMBDA_VM_TEST_REPEAT_TOPOLOGY").unwrap();
            worker(Path::new(&path), 0, NonZeroUsize::new(2).unwrap()).unwrap();
        }

        fn compare_runs(cuts: &[usize], refusal: Refusal) {
            for var in [
                "LAMBDA_VM_FIXED_TRACE_HASH",
                "LAMBDA_VM_DETERMINISTIC_GRIND",
            ] {
                assert_eq!(std::env::var(var).as_deref(), Ok("1"), "set {var}=1");
            }
            // As the runner: the range format installed before the production
            // options read the process format.
            install_range_format().unwrap();
            let elf = crate::test_utils::asm_elf_bytes("test_commit_split");
            let input = [1];
            let mut options = BlockOptions::production();
            if crate::security_posture::TEST_POSTURE {
                options.max_rows = crate::MaxRowsConfig::small();
            }
            if !cuts.is_empty() {
                options.window_log2 = Some(2);
                options.max_rows.cpu = 8;
            }
            // The clock test compares its two checked runs. The CUDA tier
            // also compares with an independently generated reference in the
            // topology's proof format.
            // A run publishes at the default profile.
            let compression = ProofCompression::DEFAULT;
            let expected = (!crate::security_posture::TEST_POSTURE).then(|| {
                prove_range_compression_reference(&elf, &input, &options, cuts, compression)
                    .unwrap()
                    .into_archive_bytes()
                    .unwrap()
            });

            let reserve = || TcpListener::bind("127.0.0.1:0").unwrap();
            let coordinator = reserve();
            let worker = reserve();
            let address = worker.local_addr().unwrap();
            let open_ms = if crate::security_posture::TEST_POSTURE {
                240000
            } else {
                90000
            };
            let mut text = format!(
                "coordinator {}\nworker {address} 0 {:064x}\ndeadlines-ms 15000 60000 {open_ms}\n",
                coordinator.local_addr().unwrap(),
                1,
            );
            if let [cut] = cuts {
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
                .env("RAYON_NUM_THREADS", "2");
            #[cfg(feature = "test-faults")]
            if let Refusal::Leaf = refusal {
                worker.env("LAMBDA_VM_CLUSTER_TEST_FAULT", "leaf-proof-altered");
            }
            let worker_log = dir.join("worker.log");
            if crate::security_posture::TEST_POSTURE {
                // Keep the two processes' writes to stderr from interleaving
                // inside a stamp. Forward the worker log after it exits.
                worker.stderr(fs::File::create(&worker_log).unwrap());
            }
            let mut child = worker.spawn().unwrap();
            let runs = NonZeroUsize::new(2).unwrap();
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
            let settings = ProveSettings { runs, compression };
            let result = prove_runs(&topology, &elf, &input, &options, settings, &output, None);
            let probe = PROBE.with_borrow_mut(std::mem::take);
            if result.is_err() {
                let _ = child.kill();
            }
            let status = child.wait().unwrap();
            if crate::security_posture::TEST_POSTURE {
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
            if matches!(refusal, Refusal::Shipment(_)) {
                verify_published(&elf, OsStr::new("-"), &output, None).unwrap();
            }
            fs::remove_dir_all(dir).unwrap();
        }

        #[test]
        #[ignore = "GPU tier: two TCP range proofs in the same processes"]
        fn range_runs_match_local_reference() {
            compare_runs(&[2], Refusal::None);
        }

        /// Where a published range file keeps its parts: the leaf map's first
        /// byte (after the `LVBLOCK3` header, the statement, the last-level
        /// header and the map's one-byte length), and the final body's
        /// middle byte.
        fn range_file_parts(published: &[u8], last_level: &[u8], groups: usize) -> (usize, usize) {
            assert!(groups < 128, "a one-byte map length");
            let last = published.len() - last_level.len();
            (
                last + crate::lfm::last_level::LAST_FILE_HEADER + 1,
                published.len() - last_level.len() / 4,
            )
        }

        /// ★ `cli verify FILE ELF --statement STATEMENT`: the range file
        /// of two leaves the one-process range prover publishes is accepted,
        /// under the statement given and under `-` (the statement published
        /// with it); one byte flipped in its leaf map or in its final proof is
        /// refused, and so is the file under another block's statement; a
        /// legacy (statement, file) archive is refused as not a published
        /// file before anything is derived.
        #[test]
        #[ignore = "one range proof of the test program"]
        fn verify_accepts_a_published_range_file_and_refuses_each_flipped_part() {
            install_range_format().unwrap();
            let dir = scratch("verify");
            let elf = crate::test_utils::asm_elf_bytes("test_commit_split");
            let elf_path = dir.join("elf");
            fs::write(&elf_path, &elf).unwrap();
            let mut options = BlockOptions::production();
            if crate::security_posture::TEST_POSTURE {
                options.max_rows = crate::MaxRowsConfig::small();
            }
            options.window_log2 = Some(2);
            options.max_rows.cpu = 8;
            let range = prove_range_compression_reference(
                &elf,
                &[],
                &options,
                &[2],
                ProofCompression::DEFAULT,
            )
            .unwrap();
            let published = range.into_archive_bytes().unwrap();
            let (_, read) = BlockLevelsFile::from_range_published(&published, None).unwrap();
            let (statement, file) = (read.statement, read.last_level);
            let statement_path = dir.join("statement");
            fs::write(
                &statement_path,
                rkyv::to_bytes::<rkyv::rancor::Error>(&statement).unwrap(),
            )
            .unwrap();
            let verify = |statement: &Path, published: &[u8]| -> Result<(), String> {
                let output = dir.join("published");
                fs::write(&output, published).unwrap();
                verify(&elf_path, statement.as_os_str(), &output)
                    .map(drop)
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
            let (map, body) = range_file_parts(&published, &file, statement.groups.len());
            for (part, at, why) in [("map", map, ""), ("proof", body, "")] {
                let mut flipped = published.clone();
                flipped[at] ^= 1;
                let error = verify(&statement_path, &flipped).expect_err(part);
                assert!(error.contains(why), "{part}: {error}");
                println!("VERIFY REFUSED flipped {part}: {error}");
            }
            // The legacy (statement, last level) archive is no published file.
            let archive =
                rkyv::to_bytes::<rkyv::rancor::Error>(&(statement.clone(), file.clone())).unwrap();
            let error = verify(Path::new("-"), &archive).expect_err("an archive");
            assert!(error.contains("not a published block proof"), "{error}");
            println!("VERIFY REFUSED archive: {error}");
            let mut other = statement.clone();
            other.public_output.push(0);
            let other_path = dir.join("other-statement");
            fs::write(
                &other_path,
                rkyv::to_bytes::<rkyv::rancor::Error>(&other).unwrap(),
            )
            .unwrap();
            let error = verify(&other_path, &published).expect_err("another statement");
            assert!(error.contains("published for another statement"), "{error}");
            fs::remove_dir_all(dir).unwrap();
        }

        #[test]
        #[cfg(not(feature = "cuda"))]
        #[ignore = "runs the full TCP range proofs on the host"]
        fn both_range_roles_log_their_stages_in_order() {
            stage_order();
        }

        #[test]
        #[cfg(feature = "test-faults")]
        #[ignore = "faulted TCP worker and join proof before publication"]
        fn an_altered_deferred_leaf_never_publishes() {
            compare_runs(&[2], Refusal::Leaf);
        }

        #[cfg(not(feature = "cuda"))]
        fn stage_order() {
            use std::collections::BTreeMap;

            assert!(
                std::hint::black_box(crate::security_posture::TEST_POSTURE),
                "run this test in the prover lib-test binary with test-security"
            );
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
                .env("RAYON_NUM_THREADS", "4");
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

            let bytes_logged = stderr.lines().filter(|line| {
                line.starts_with("CLUSTER TCP: worker 0 leaf: ")
                    && line.contains(" bytes, then the whole proof ")
            });
            assert_eq!(bytes_logged.count(), 2, "{stderr}");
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
                    // The file stage's debug-formatted lists use comma-space.
                    let measurements = extra.join(" ");
                    let measurements = if *stage == "range-file-parts" {
                        measurements.replace(", ", ",")
                    } else {
                        measurements
                    };
                    assert!(
                        measurements.split_whitespace().all(|word| word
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
                let main: Vec<&str> = [
                    "attempt-start",
                    "input-checked",
                    "wait-worker-connect-W0",
                    "worker-connected-W0",
                    "start-sent-W0",
                    "execute-start",
                    "execute-prefix-done",
                    "execute-range-done",
                    "range-build-done",
                ]
                .into_iter()
                .chain([
                    "own-commits-spawned",
                    "wait-range-metas",
                    "range-metas-done",
                    "plan-assembled",
                    "assign-encode-done",
                    "assign-sent-W0",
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
                        "stream-closed-received-W0",
                        "range-ready-received-W0",
                        "range-readers-done",
                    ],
                );
                order(
                    c,
                    &[
                        "start-sent-W0",
                        "range-counts-received-W0",
                        "range-ready-received-W0",
                    ],
                );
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
                        "global-tables-made",
                        "global-groups-received",
                        "own-commits-joined",
                    ],
                );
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
                order(
                    c,
                    &[
                        "inner-encode-done",
                        "join-level-dropped",
                        "outer-encode-done",
                        "PUBLISHED",
                        "file-check-start",
                    ],
                );
                order(
                    c,
                    &[
                        "leaf-prove-end",
                        "leaf-level-dropped",
                        "leaf-received-local",
                    ],
                );
                order(
                    c,
                    &[
                        "leaf-level-dropped",
                        "join-local-card-free",
                        "join-prove-start",
                    ],
                );
                order(
                    w,
                    &[
                        "leaf-prove-end",
                        "leaf-level-dropped",
                        "leaf-sent",
                        "opened-all-sent",
                    ],
                );
                for stage in ["join-proof-read-0", "join-proof-read-1"] {
                    order(c, &["join-fill-done", stage, "join-leaves-checked"]);
                }
                order(
                    w,
                    &[
                        "attempt-start",
                        "wait-input",
                        "input-received",
                        "elf-loaded",
                        "input-checked",
                        "execute-start",
                        "execute-range-done",
                        "range-build-done",
                        "range-ready-sent",
                        "final-commits-done",
                        "receipts-sent",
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
                order(w, &["wait-assign", "assign-received", "wait-bind"]);
                order(
                    w,
                    &[
                        "execute-start",
                        "range-counts-early-sent",
                        "range-build-done",
                    ],
                );
                assert!(!w.contains_key("range-counts-sent"), "{w:?}");
                order(
                    w,
                    &["leaf-build-done", "leaf-artifacts-sent", "leaf-prove-start"],
                );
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
                // The worker's leaf starts at Bind, from the sealed plan's
                // prepared roots: nothing of it before.
                order(
                    w,
                    &[
                        "assign-received",
                        "bind-received",
                        "seal-checked",
                        "leaf-plan-done",
                        "leaf-arena-done",
                    ],
                );
                for stage in ["leaf-assign-start", "leaf-assign-checked"] {
                    assert!(!w.contains_key(stage), "{stage}: {w:?}");
                }
                order(c, &["join-fill-done", "join-prove-start"]);
                order(c, &["leaf-artifacts-received-W0", "leaf-artifacts-ready"]);
            }
        }

        #[test]
        #[ignore = "GPU tier: refusal after publication and checked local re-proof"]
        fn a_refused_range_file_is_replaced_with_a_checked_local_proof() {
            compare_runs(&[2], Refusal::Shipment(2));
        }

        #[test]
        #[ignore = "GPU tier: a refused file whose local replacement is refused too"]
        fn a_refused_replacement_ends_in_an_error_with_the_refused_file_in_place() {
            compare_runs(&[2], Refusal::Replacement(1));
        }
    }
}
