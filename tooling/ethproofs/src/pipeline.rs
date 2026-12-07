//! One block, start to end: queued, witness, input, proving, proof, cycles,
//! local verification, proved. The prover runs as the `cli` binary, so the
//! proof and its time are those of the binary we benchmark.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use serde_json::Value;

use crate::client::{PostOutcome, Sink, printable};
use crate::parse;
use crate::payload::{BlockRef, Proved, Stage, verifier_id};

/// The executables this client drives.
#[derive(Clone, Debug)]
pub struct Tools {
    /// The lambda-vm `cli` binary (`prove`, `execute`, `verify`).
    pub cli: PathBuf,
    /// `tooling/ethrex-block-converter`'s binary: cache JSON to guest input.
    pub converter: PathBuf,
    /// `ethrex-replay` (only for [`Witness::Rpc`]).
    pub replay: Option<PathBuf>,
}

/// Where the block's witness comes from.
#[derive(Clone, Debug)]
pub enum Witness {
    /// An `ethrex-replay` cache JSON already on disk.
    Cache(PathBuf),
    /// Fetched by `ethrex-replay cache block <n> --rpc-url <url>`; the node must
    /// serve `debug_executionWitness` (reth, ethrex) or `eth_getProof`.
    Rpc { url: String, network: String },
}

/// One block to prove.
#[derive(Clone, Debug)]
pub struct BlockJob {
    pub block_number: u64,
    pub cluster_id: u64,
    /// The trusted guest ELF (ethrex).
    pub elf: PathBuf,
    pub witness: Witness,
    /// Receives the input, proof, logs and the full proved body.
    pub work_dir: PathBuf,
    /// `cli prove --compression` (1 to 4).
    pub compression: u8,
    /// Run `cli verify` on the file before posting it (default on).
    pub verify: bool,
}

/// What happened, for the log and the caller.
#[derive(Clone, Debug, PartialEq)]
pub struct BlockReport {
    pub block_number: u64,
    pub fetch_ms: u64,
    pub convert_ms: u64,
    /// The CLI's own proving time (execution, base and recursion levels).
    pub proving_time_ms: u64,
    /// Wall time of the `cli prove` process (reads, posture, write included).
    pub prove_wall_ms: u64,
    pub cycles: Option<u64>,
    pub verify_ms: Option<u64>,
    pub proof_bytes: usize,
    pub verifier_id: String,
    pub proof_path: PathBuf,
    pub proved_body_path: PathBuf,
    pub outcomes: Vec<(Stage, PostOutcome)>,
}

struct Ran {
    stdout: String,
    ms: u64,
}

/// Runs `program args`, writes its stdout and stderr to `log`, and refuses a
/// non-zero exit.
fn run(program: &Path, args: &[&std::ffi::OsStr], log: &Path) -> Result<Ran, String> {
    let start = Instant::now();
    let output = Command::new(program)
        .args(args)
        .output()
        .map_err(|e| format!("cannot run {}: {e}", program.display()))?;
    let ms = start.elapsed().as_millis() as u64;
    let mut text = Vec::new();
    text.extend_from_slice(b"== stdout\n");
    text.extend_from_slice(&output.stdout);
    text.extend_from_slice(b"\n== stderr\n");
    text.extend_from_slice(&output.stderr);
    std::fs::write(log, &text).map_err(|e| format!("cannot write {}: {e}", log.display()))?;
    if !output.status.success() {
        return Err(format!(
            "{} failed ({}); see {}",
            program.display(),
            output.status,
            log.display()
        ));
    }
    Ok(Ran {
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        ms,
    })
}

fn post(
    sink: &mut dyn Sink,
    stage: Stage,
    body: &Value,
    log: &mut dyn Write,
    outcomes: &mut Vec<(Stage, PostOutcome)>,
) -> Result<(), String> {
    let outcome = sink.post(stage.path(), body)?;
    let _ = writeln!(log, "ETHPROOFS {:?}: {:?}", stage, outcome);
    outcomes.push((stage, outcome));
    Ok(())
}

/// Proves `job`'s block and posts its three stages to `sink`. Nothing is
/// posted as proved unless the proof was produced, measured and (with
/// `job.verify`) accepted by `cli verify`.
pub fn run_block(
    job: &BlockJob,
    tools: &Tools,
    sink: &mut dyn Sink,
    log: &mut dyn Write,
) -> Result<BlockReport, String> {
    if !(1..=4).contains(&job.compression) {
        return Err(format!(
            "compression {} is not a profile (1 to 4)",
            job.compression
        ));
    }
    let n = job.block_number;
    std::fs::create_dir_all(&job.work_dir)
        .map_err(|e| format!("cannot create {}: {e}", job.work_dir.display()))?;
    let elf = std::fs::read(&job.elf)
        .map_err(|e| format!("cannot read the ELF {}: {e}", job.elf.display()))?;
    let at = |name: String| job.work_dir.join(name);
    let block = BlockRef {
        block_number: n,
        cluster_id: job.cluster_id,
    };
    let block_body = serde_json::to_value(&block).map_err(|e| e.to_string())?;
    let mut outcomes = Vec::new();

    post(sink, Stage::Queued, &block_body, log, &mut outcomes)?;

    // The witness (data fetching: outside the proving time).
    let (cache, network, fetch_ms) = match &job.witness {
        Witness::Cache(path) => (path.clone(), None, 0),
        Witness::Rpc { url, network } => {
            let replay = tools
                .replay
                .as_ref()
                .ok_or("an RPC witness needs the ethrex-replay binary")?;
            let dir = at("cache".into());
            std::fs::create_dir_all(&dir)
                .map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
            let number = n.to_string();
            let ran = run(
                replay,
                &[
                    "cache".as_ref(),
                    "block".as_ref(),
                    number.as_ref(),
                    "--rpc-url".as_ref(),
                    url.as_ref(),
                    "--cache-dir".as_ref(),
                    dir.as_os_str(),
                ],
                &at(format!("fetch_{n}.log")),
            )?;
            let cache = dir.join(format!("cache_{network}_{n}.json"));
            if !cache.is_file() {
                return Err(format!(
                    "ethrex-replay wrote no {}; see fetch_{n}.log",
                    cache.display()
                ));
            }
            (cache, Some(network.clone()), ran.ms)
        }
    };

    // The guest input, checked to be this block.
    let input = at(format!("input_{n}.bin"));
    let ran = run(
        &tools.converter,
        &[cache.as_os_str(), input.as_os_str()],
        &at(format!("convert_{n}.log")),
    )?;
    let converted = parse::converted(&ran.stdout)
        .ok_or("the converter's output names no block; see the convert log")?;
    if converted.blocks != 1 || converted.first_block != n {
        return Err(format!(
            "the witness holds {} block(s) from #{}, not block {n}",
            converted.blocks, converted.first_block
        ));
    }
    if let Some(network) = network
        && converted.network.to_lowercase() != network.to_lowercase()
    {
        return Err(format!(
            "the witness is from {}, not {network}",
            converted.network
        ));
    }
    let convert_ms = ran.ms;

    post(sink, Stage::Proving, &block_body, log, &mut outcomes)?;

    // The proof, timed by the CLI's own clock.
    let proof_path = at(format!("proof_{n}.bin"));
    let compression = job.compression.to_string();
    let ran = run(
        &tools.cli,
        &[
            "prove".as_ref(),
            job.elf.as_os_str(),
            "--input".as_ref(),
            input.as_os_str(),
            "--output".as_ref(),
            proof_path.as_os_str(),
            "--compression".as_ref(),
            compression.as_ref(),
            "--time".as_ref(),
        ],
        &at(format!("prove_{n}.log")),
    )?;
    let proving_time_ms = parse::proving_time_ms(&ran.stdout)
        .ok_or("`cli prove --time` printed no proving time; see the prove log")?;
    let prove_wall_ms = ran.ms;
    let proof = std::fs::read(&proof_path)
        .map_err(|e| format!("cannot read the proof {}: {e}", proof_path.display()))?;

    // Cycles: a second, untimed execution.
    let ran = run(
        &tools.cli,
        &[
            "execute".as_ref(),
            job.elf.as_os_str(),
            "--private-input".as_ref(),
            input.as_os_str(),
            "--cycles".as_ref(),
        ],
        &at(format!("execute_{n}.log")),
    )?;
    let cycles = parse::cycles(&ran.stdout);

    // Never post a proof our own verifier refuses.
    let verify_ms = if job.verify {
        let ran = run(
            &tools.cli,
            &[
                "verify".as_ref(),
                proof_path.as_os_str(),
                job.elf.as_os_str(),
                "--compression".as_ref(),
                compression.as_ref(),
            ],
            &at(format!("verify_{n}.log")),
        )?;
        Some(ran.ms)
    } else {
        None
    };

    let verifier_id = verifier_id(&elf, job.compression);
    let proved = Proved::new(block, proving_time_ms, cycles, &proof, verifier_id.clone())?;
    let proved_body = serde_json::to_value(&proved).map_err(|e| e.to_string())?;
    let proved_body_path = at(format!("proved_{n}.json"));
    std::fs::write(&proved_body_path, proved_body.to_string())
        .map_err(|e| format!("cannot write {}: {e}", proved_body_path.display()))?;
    let _ = writeln!(
        log,
        "ETHPROOFS BLOCK {n}: proving_time {proving_time_ms} ms (cli wall {prove_wall_ms} ms) · \
         cycles {} · proof {} B · fetch {fetch_ms} ms · convert {convert_ms} ms · verify {} · {}",
        cycles.map_or("n/a".into(), |c| c.to_string()),
        proof.len(),
        verify_ms.map_or("skipped".into(), |ms| format!("{ms} ms")),
        printable(&proved_body),
    );

    post(sink, Stage::Proved, &proved_body, log, &mut outcomes)?;

    Ok(BlockReport {
        block_number: n,
        fetch_ms,
        convert_ms,
        proving_time_ms,
        prove_wall_ms,
        cycles,
        verify_ms,
        proof_bytes: proof.len(),
        verifier_id,
        proof_path,
        proved_body_path,
        outcomes,
    })
}
