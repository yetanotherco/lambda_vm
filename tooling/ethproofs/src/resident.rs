use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::affinity;
use crate::pipeline::{CappedLog, LOG_CAP, without_secrets};

/// A block reply naming one of these failed on the card.
const REPLY_DEVICE_FAILURE: [&str; 3] = ["DeviceFailed", "marked failed", "CUDA_ERROR"];
/// Stderr lines that mean the process's CUDA context is lost for good: the
/// prover marked a card failed, or the driver reported a sticky error. Every
/// later block of that process would fall back to the host (12-18: 160-226 s
/// a block, every one failed); a fresh process gets a fresh context.
const STDERR_DEVICE_FAILURE: [&[u8]; 4] = [
    b"marked failed",
    b"CUDA_ERROR_LAUNCH_TIMEOUT",
    b"CUDA_ERROR_ILLEGAL_ADDRESS",
    b"CUDA_ERROR_LAUNCH_FAILED",
];

pub struct ResidentProver {
    cli: PathBuf,
    guest: PathBuf,
    output_dir: PathBuf,
    compression: u8,
    /// Two-machine mode: the `cli` coordinates this topology's workers.
    topology: Option<PathBuf>,
    /// One capped log for every session of the run: the prover's stderr and
    /// its result lines. A dead session's stderr reader may still drain into
    /// it while the next session starts; one instance rotates it once.
    log: Arc<Mutex<CappedLog>>,
    log_path: PathBuf,
    session: Option<Session>,
}

pub(crate) struct Proof {
    pub path: PathBuf,
    pub proving_time_ms: u64,
    pub cycles: u64,
    pub wall_ms: u64,
    pub pool_lock_ms: Option<u64>,
}

impl ResidentProver {
    pub fn start(
        cli: &Path,
        guest: &Path,
        work_dir: &Path,
        compression: u8,
        topology: Option<&Path>,
    ) -> Result<Self, String> {
        let output_dir = std::path::absolute(work_dir.join("proofs"))
            .map_err(|e| format!("cannot resolve the proofs directory: {e}"))?;
        std::fs::create_dir_all(&output_dir)
            .map_err(|e| format!("cannot create {}: {e}", output_dir.display()))?;
        let log_path = output_dir
            .parent()
            .unwrap_or(&output_dir)
            .join("resident.log");
        let log = CappedLog::open(log_path.clone(), LOG_CAP)
            .map_err(|e| format!("cannot open resident prover log: {e}"))?;
        let mut prover = Self {
            cli: cli.to_owned(),
            guest: guest.to_owned(),
            output_dir,
            compression,
            topology: topology.map(Path::to_owned),
            log: Arc::new(Mutex::new(log)),
            log_path,
            session: None,
        };
        prover.restart()?;
        Ok(prover)
    }

    fn restart(&mut self) -> Result<(), String> {
        drop(self.session.take());
        // Each session numbers its outputs from 001: an output a dead session
        // published but never reported would refuse the next session's block
        // of the same name. Every proof the client keeps was moved out of
        // here when its reply arrived.
        let _ = std::fs::remove_dir_all(&self.output_dir);
        std::fs::create_dir_all(&self.output_dir)
            .map_err(|e| format!("cannot create {}: {e}", self.output_dir.display()))?;
        self.session = Some(Session::start(self)?);
        Ok(())
    }

    pub(crate) fn prove(&mut self, input: &Path, timeout: Duration) -> Result<Proof, String> {
        let input = std::path::absolute(input)
            .map_err(|e| format!("cannot resolve the private input path: {e}"))?;
        let input = input
            .to_str()
            .filter(|path| !path.contains(['\n', '\r']))
            .ok_or("resident input paths must be UTF-8 without line breaks")?;
        if self
            .session
            .as_ref()
            .is_some_and(|session| session.device_failed.load(Ordering::Relaxed))
        {
            eprintln!("Resident prover lost its card after its last block: starting a fresh one");
            drop(self.session.take());
        }
        if self.session.is_none() {
            self.restart()?;
        }
        let session = self.session.as_mut().unwrap();
        match session.prove(input, timeout) {
            Ok(Ok(proof)) => Ok(proof),
            Ok(Err(failure)) if is_device_failure(&failure) => {
                // The card failed: this process's CUDA context is lost, so
                // replace the process now, before the next block arrives.
                eprintln!("Resident prover reported a device failure: starting a fresh one");
                match self.restart() {
                    Ok(()) => Err(format!("{failure}; the resident prover was restarted")),
                    Err(restart) => Err(format!(
                        "{failure}; restarting the resident prover failed: {restart}"
                    )),
                }
            }
            Ok(result) => result,
            Err(error) => {
                let error = format!("{error}; see {}", session.log_path.display());
                match self.restart() {
                    Ok(()) => Err(error),
                    Err(restart) => Err(format!("{error}; restart failed: {restart}")),
                }
            }
        }
    }
}

fn is_device_failure(reply: &str) -> bool {
    REPLY_DEVICE_FAILURE
        .iter()
        .any(|marker| reply.contains(marker))
}

/// Whether `bytes`, read after `carry` (the end of the previous read), hold a
/// device-failure marker; keeps the end of `bytes` in `carry` so a marker
/// split across two reads is found.
fn stderr_device_failure(carry: &mut Vec<u8>, bytes: &[u8]) -> bool {
    carry.extend_from_slice(bytes);
    let found = STDERR_DEVICE_FAILURE
        .iter()
        .any(|marker| carry.windows(marker.len()).any(|window| window == *marker));
    let keep = STDERR_DEVICE_FAILURE
        .iter()
        .map(|m| m.len())
        .max()
        .unwrap_or(1)
        - 1;
    let cut = carry.len().saturating_sub(keep);
    carry.drain(..cut);
    found
}

struct Session {
    child: Child,
    /// Set by the stderr reader when the prover reports a lost card.
    device_failed: Arc<AtomicBool>,
    requests: Option<Sender<String>>,
    replies: Receiver<Result<String, String>>,
    io: Option<JoinHandle<()>>,
    log_path: PathBuf,
    position: usize,
}

impl Session {
    fn start(prover: &ResidentProver) -> Result<Self, String> {
        let log = Arc::clone(&prover.log);
        let log_path = prover.log_path.clone();
        let mut command = Command::new(&prover.cli);
        without_secrets(affinity::prover(&mut command))
            .env("LAMBDA_VM_CARDS", "0")
            .arg("prove")
            .arg(&prover.guest)
            .args(["--inputs", "-", "--output-dir"])
            .arg(&prover.output_dir);
        match &prover.topology {
            // The coordinator prints its levels clock without `--time`.
            Some(topology) => command
                .args(["--compression", &prover.compression.to_string()])
                .arg("--topology")
                .arg(topology),
            None => command.args(["--time", "--compression", &prover.compression.to_string()]),
        };
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("cannot start resident prover {}: {e}", prover.cli.display()))?;
        let mut stdin = child.stdin.take().unwrap();
        let mut stdout = BufReader::new(child.stdout.take().unwrap());
        let mut stderr = child.stderr.take().unwrap();
        // Detached: it ends when the pipe closes, and keeps reading after a
        // failed write so the prover never blocks on its stderr.
        let pump_log = Arc::clone(&log);
        let device_failed = Arc::new(AtomicBool::new(false));
        let pump_failed = Arc::clone(&device_failed);
        let pump = thread::Builder::new()
            .name("resident-prover-stderr".into())
            .spawn(move || {
                let mut buffer = [0; 8192];
                let mut carry = Vec::new();
                while let Ok(read @ 1..) = stderr.read(&mut buffer) {
                    if stderr_device_failure(&mut carry, &buffer[..read]) {
                        pump_failed.store(true, Ordering::Relaxed);
                    }
                    let mut log = pump_log.lock().unwrap_or_else(PoisonError::into_inner);
                    let _ = log.write(&buffer[..read]);
                }
            });
        let (requests, inbox) = mpsc::channel::<String>();
        let (outbox, replies) = mpsc::channel();
        let io = thread::Builder::new()
            .name("resident-prover-io".into())
            .spawn(move || {
                for (index, input) in inbox.into_iter().enumerate() {
                    let prefix = format!("BLOCK SERIES {}/?: {input} · ", index + 1);
                    let response = writeln!(stdin, "{input}")
                        .and_then(|()| stdin.flush())
                        .map_err(|e| format!("cannot send input to resident prover: {e}"))
                        .and_then(|()| read_result(&mut stdout, &log, &prefix));
                    let failed = response.is_err();
                    if outbox.send(response).is_err() || failed {
                        break;
                    }
                }
            });
        let io = match io.and_then(|io| pump.map(|_| io)) {
            Ok(io) => io,
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("cannot start resident prover I/O thread: {e}"));
            }
        };
        eprintln!(
            "Resident prover PID {} logging to {}",
            child.id(),
            log_path.display()
        );
        Ok(Self {
            child,
            device_failed,
            requests: Some(requests),
            replies,
            io: Some(io),
            log_path,
            position: 0,
        })
    }

    // An outer error means the conversation is no longer usable. The inner
    // result is the CLI's reply for this block, which can report failure.
    fn prove(&mut self, input: &str, timeout: Duration) -> Result<Result<Proof, String>, String> {
        let start = Instant::now();
        self.requests
            .as_ref()
            .unwrap()
            .send(input.to_owned())
            .map_err(|_| "resident prover stopped accepting inputs")?;
        let line = self.replies.recv_timeout(timeout).map_err(|e| match e {
            mpsc::RecvTimeoutError::Timeout => {
                format!("resident prover exceeded its {timeout:?} timeout")
            }
            mpsc::RecvTimeoutError::Disconnected => "resident prover exited before replying".into(),
        })??;
        self.position += 1;
        if line.starts_with("FAILED ") {
            return Ok(Err(format!(
                "resident prover block {} {line}; see {}",
                self.position,
                self.log_path.display()
            )));
        }
        let (metrics, path) = line
            .split_once(" · proof ")
            .ok_or("resident prover did not report a proof path")?;
        let mut fields = metrics.split(" · ");
        let proving_time_ms = seconds_ms(
            fields
                .next()
                .and_then(|field| field.strip_prefix("levels ")),
        )
        .filter(|ms| *ms > 0)
        .ok_or("resident prover did not report a valid proving time")?;
        let mut pool_lock_ms = None;
        let mut cycles = None;
        for field in fields {
            if let Some(value) = field.strip_prefix("cycles ") {
                cycles = value.parse().ok();
            }
            if let Some(ms) = seconds_ms(field.strip_prefix("pool lock ")) {
                pool_lock_ms = Some(ms);
            }
        }
        let cycles = cycles.ok_or("resident prover did not report a valid cycle count")?;
        Ok(Ok(Proof {
            path: PathBuf::from(path),
            proving_time_ms,
            cycles,
            wall_ms: start.elapsed().as_millis() as u64,
            pool_lock_ms,
        }))
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        drop(self.requests.take());
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(io) = self.io.take() {
            let _ = io.join();
        }
    }
}

fn read_result(
    stdout: &mut impl BufRead,
    log: &Mutex<CappedLog>,
    prefix: &str,
) -> Result<String, String> {
    let mut line = Vec::new();
    loop {
        line.clear();
        if stdout
            .read_until(b'\n', &mut line)
            .map_err(|e| format!("cannot read resident prover output: {e}"))?
            == 0
        {
            return Err("resident prover exited before replying".into());
        }
        log.lock()
            .unwrap_or_else(PoisonError::into_inner)
            .write(&line)
            .map_err(|e| format!("cannot write resident prover log: {e}"))?;
        if let Some(result) = String::from_utf8_lossy(&line)
            .trim_end_matches('\n')
            .strip_prefix(prefix)
        {
            return Ok(result.to_owned());
        }
    }
}

fn seconds_ms(value: Option<&str>) -> Option<u64> {
    let seconds: f64 = value?.strip_suffix('s')?.parse().ok()?;
    (seconds.is_finite() && seconds >= 0.0).then(|| (seconds * 1000.0).round() as u64)
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn reuses_the_prover_and_restarts_after_exit_or_timeout() {
        let work = tempfile::tempdir().unwrap();
        let cli = work.path().join("cli");
        std::fs::write(
            &cli,
            r#"#!/bin/sh
set -eu
[ "$1 $3 $4 $5 $7 $8 $9" = "prove --inputs - --output-dir --time --compression 4" ]
i=0
while IFS= read -r input; do
    i=$((i + 1))
    case "$input" in
        */exit) exit 17;;
        */timeout) IFS= read -r more;;
        */fail) printf 'BLOCK SERIES %s/?: %s · FAILED after 0.1s\n' "$i" "$input"; continue;;
    esac
    printf 'BLOCK SERIES %s/?: %s · levels 1.234s · wall 2.345s · pool lock 1.111s · cycles 4242 · proof %s/%s.proof\n' "$i" "$input" "$6" "$i"
done
"#,
        )
        .unwrap();
        std::fs::set_permissions(&cli, std::fs::Permissions::from_mode(0o755)).unwrap();
        let mut prover =
            ResidentProver::start(&cli, Path::new("guest"), work.path(), 4, None).unwrap();
        let pid = |prover: &ResidentProver| prover.session.as_ref().unwrap().child.id();
        let first = pid(&prover);
        let timeout = Duration::from_secs(5);
        let proof = prover.prove(Path::new("input one"), timeout).unwrap();
        assert_eq!(proof.proving_time_ms, 1234);
        assert_eq!(proof.cycles, 4242);
        assert_eq!(proof.pool_lock_ms, Some(1111));
        assert!(proof.path.ends_with("proofs/1.proof"));
        assert!(prover.prove(Path::new("fail"), timeout).is_err());
        let proof = prover.prove(Path::new("input two"), timeout).unwrap();
        assert!(proof.path.ends_with("proofs/3.proof"));
        assert_eq!(pid(&prover), first);

        let error = prover.prove(Path::new("exit"), timeout).err().unwrap();
        assert!(error.contains("exited before replying"), "{error}");
        let second = pid(&prover);
        assert_ne!(second, first);
        let proof = prover.prove(Path::new("input three"), timeout).unwrap();
        assert!(proof.path.ends_with("proofs/1.proof"));

        let error = prover
            .prove(Path::new("timeout"), Duration::from_millis(100))
            .err()
            .unwrap();
        assert!(error.contains("exceeded"), "{error}");
        assert_ne!(pid(&prover), second);
        let proof = prover.prove(Path::new("input four"), timeout).unwrap();
        assert!(proof.path.ends_with("proofs/1.proof"));
    }

    fn device_cli(work: &Path) -> PathBuf {
        let cli = work.join("cli");
        // Every session checks it was started the way `Session::start` starts
        // one (no client secret, `LAMBDA_VM_CARDS=0`), then answers per input:
        // `devfail` = a block reply naming a device failure; `hang` = the same
        // reply, then it ignores TERM and stops reading; `marked` = a proof,
        // with the card marked failed on stderr; anything else = a proof.
        std::fs::write(
            &cli,
            r#"#!/bin/sh
set -eu
[ -z "${ETHPROOFS_API_KEY:-}" ] && [ -z "${ETHPROOFS_RPC_URL:-}" ] && [ "${LAMBDA_VM_CARDS:-}" = 0 ] || exit 3
i=0
while IFS= read -r input; do
    i=$((i + 1))
    case "$input" in
        */devfail|*/hang)
            printf 'BLOCK SERIES %s/?: %s · FAILED after 4.073s: Block proof failed: proving error: DeviceFailed { stage: "fused round" }\n' "$i" "$input"
            case "$input" in */hang) trap '' TERM HUP; while :; do sleep 0.2; done;; esac
            continue;;
        */marked) echo "[gpu] card 0: marked failed (its phase-B work failed)" >&2;;
    esac
    : > "$6/$i.proof"
    printf 'BLOCK SERIES %s/?: %s · levels 1.000s · cycles 1 · proof %s/%s.proof\n' "$i" "$input" "$6" "$i"
done
"#,
        )
        .unwrap();
        std::fs::set_permissions(&cli, std::fs::Permissions::from_mode(0o755)).unwrap();
        cli
    }

    fn alive(pid: u32) -> bool {
        Command::new("kill")
            .args(["-0", &pid.to_string()])
            .stderr(Stdio::null())
            .status()
            .unwrap()
            .success()
    }

    /// 12-18: a card failure (CUDA_ERROR_LAUNCH_TIMEOUT) left the resident
    /// prover with a lost CUDA context; every later block fell back to the
    /// host and failed. A block reply naming a device failure replaces the
    /// process at once, through `Session::start` (invariant 6: the fresh
    /// prover inherits no secret), and the next block proves on the new one.
    #[test]
    fn a_device_failure_replaces_the_prover_before_the_next_block() {
        let work = tempfile::tempdir().unwrap();
        let cli = device_cli(work.path());
        let mut prover =
            ResidentProver::start(&cli, Path::new("guest"), work.path(), 3, None).unwrap();
        let pid = |prover: &ResidentProver| prover.session.as_ref().unwrap().child.id();
        let timeout = Duration::from_secs(5);
        prover.prove(Path::new("one"), timeout).unwrap();
        let first = pid(&prover);
        let error = prover.prove(Path::new("devfail"), timeout).err().unwrap();
        assert!(error.contains("DeviceFailed"), "{error}");
        assert!(
            error.contains("the resident prover was restarted"),
            "{error}"
        );
        let second = pid(&prover);
        assert_ne!(second, first);
        assert!(!alive(first), "the failed prover {first} is still running");
        let proof = prover.prove(Path::new("two"), timeout).unwrap();
        assert!(
            proof.path.ends_with("proofs/1.proof"),
            "{}",
            proof.path.display()
        );
        assert_eq!(pid(&prover), second);
    }

    /// A card marked failed on stderr while the block still proved (host
    /// fallback): the proof is kept (its file is not cleared before the
    /// pipeline moves it), and the next block starts on a fresh prover.
    #[test]
    fn a_card_marked_failed_on_stderr_replaces_the_prover_at_the_next_block() {
        let work = tempfile::tempdir().unwrap();
        let cli = device_cli(work.path());
        let mut prover =
            ResidentProver::start(&cli, Path::new("guest"), work.path(), 3, None).unwrap();
        let pid = |prover: &ResidentProver| prover.session.as_ref().unwrap().child.id();
        let timeout = Duration::from_secs(5);
        let first = pid(&prover);
        let proof = prover.prove(Path::new("marked"), timeout).unwrap();
        assert!(proof.path.is_file(), "{}", proof.path.display());
        assert_eq!(pid(&prover), first);
        let flag = Arc::clone(&prover.session.as_ref().unwrap().device_failed);
        let deadline = Instant::now() + Duration::from_secs(5);
        while !flag.load(Ordering::Relaxed) && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(10));
        }
        assert!(flag.load(Ordering::Relaxed), "stderr marker not seen");
        let proof = prover.prove(Path::new("next"), timeout).unwrap();
        assert!(
            proof.path.ends_with("proofs/1.proof"),
            "{}",
            proof.path.display()
        );
        assert_ne!(pid(&prover), first);
        assert!(!alive(first));
    }

    /// Invariant 3: replacing a prover that ignores TERM and stops reading
    /// is bounded (it is killed, not asked).
    #[test]
    fn replacing_a_hung_prover_is_bounded() {
        let work = tempfile::tempdir().unwrap();
        let cli = device_cli(work.path());
        let mut prover =
            ResidentProver::start(&cli, Path::new("guest"), work.path(), 3, None).unwrap();
        let start = Instant::now();
        let error = prover
            .prove(Path::new("hang"), Duration::from_secs(5))
            .err()
            .unwrap();
        assert!(
            error.contains("the resident prover was restarted"),
            "{error}"
        );
        assert!(
            start.elapsed() < Duration::from_secs(3),
            "{:?}",
            start.elapsed()
        );
        prover
            .prove(Path::new("after"), Duration::from_secs(5))
            .unwrap();
    }

    /// A failure that is not the card's keeps the prover; only a device
    /// marker in the reply counts.
    #[test]
    fn only_device_markers_count() {
        assert!(is_device_failure(
            "FAILED after 4.073s: proving error: DeviceFailed { stage: \"fused round\" }"
        ));
        assert!(is_device_failure(
            "FAILED: DriverError(CUDA_ERROR_LAUNCH_TIMEOUT)"
        ));
        assert!(!is_device_failure("FAILED after 0.1s: guest panicked"));
    }

    /// The stderr marker is found when a read splits it, and the carried
    /// bytes stay bounded (invariant 5).
    #[test]
    fn stderr_markers_split_across_reads_are_found() {
        let mut carry = Vec::new();
        assert!(!stderr_device_failure(
            &mut carry,
            b"[gpu] card 0: marked fa"
        ));
        assert!(stderr_device_failure(
            &mut carry,
            b"iled (its phase-B work failed)\n"
        ));
        let mut carry = Vec::new();
        for _ in 0..1000 {
            assert!(!stderr_device_failure(&mut carry, &[b'x'; 8192]));
        }
        assert!(carry.len() < 64, "{}", carry.len());
        assert!(stderr_device_failure(
            &mut carry,
            b"DriverError(CUDA_ERROR_ILLEGAL_ADDRESS)"
        ));
    }

    /// neon final review 2: a session that published its first proof and
    /// died before reporting it leaves `001-<name>.proof` behind. The next
    /// session numbers from 001 again, and the same input proves.
    #[test]
    fn a_restart_clears_a_dead_session_output() {
        let work = tempfile::tempdir().unwrap();
        let cli = work.path().join("cli");
        // Outputs are create-only, as the real cli's are. The first session
        // publishes, then exits before its reply.
        std::fs::write(
            &cli,
            r#"#!/bin/sh
set -eu
i=0
while IFS= read -r input; do
    i=$((i + 1))
    out="$6/$(printf %03d "$i")-$(basename "$input").proof"
    if [ -e "$out" ]; then
        printf 'BLOCK SERIES %s/?: %s · FAILED %s already exists\n' "$i" "$input" "$out"
        continue
    fi
    : > "$out"
    if [ ! -e "$6/../died" ]; then : > "$6/../died"; exit 17; fi
    printf 'BLOCK SERIES %s/?: %s · levels 1.000s · cycles 1 · proof %s\n' "$i" "$input" "$out"
done
"#,
        )
        .unwrap();
        std::fs::set_permissions(&cli, std::fs::Permissions::from_mode(0o755)).unwrap();
        let mut prover =
            ResidentProver::start(&cli, Path::new("guest"), work.path(), 4, None).unwrap();
        let input = work.path().join("block-7/input_7.bin");
        let timeout = Duration::from_secs(5);
        let error = prover.prove(&input, timeout).err().unwrap();
        assert!(error.contains("exited before replying"), "{error}");
        let proof = prover.prove(&input, timeout).unwrap();
        assert!(proof.path.ends_with("proofs/001-input_7.bin.proof"));
        assert!(proof.path.is_file());
    }
}
