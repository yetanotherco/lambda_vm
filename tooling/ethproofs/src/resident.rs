use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::affinity;
use crate::pipeline::{CappedLog, LOG_CAP, without_secrets};

pub struct ResidentProver {
    cli: PathBuf,
    guest: PathBuf,
    output_dir: PathBuf,
    compression: u8,
    /// Two-machine mode: the `cli` coordinates this topology's workers.
    topology: Option<PathBuf>,
    /// One machine, fixed keys: `prove --fixed --fixed-entries DIR`.
    fixed_entries: Option<PathBuf>,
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
    /// The `Fixed entry:` line's name, for a fixed-chain file.
    pub fixed_entry: Option<String>,
}

impl ResidentProver {
    pub fn start(
        cli: &Path,
        guest: &Path,
        work_dir: &Path,
        compression: u8,
        topology: Option<&Path>,
        fixed_entries: Option<&Path>,
    ) -> Result<Self, String> {
        if topology.is_some() && fixed_entries.is_some() {
            return Err("fixed keys are a one-machine mode: not with a topology".into());
        }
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
            fixed_entries: fixed_entries.map(Path::to_owned),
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
        if self.session.is_none() {
            self.restart()?;
        }
        let session = self.session.as_mut().unwrap();
        match session.prove(input, timeout) {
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

struct Session {
    child: Child,
    requests: Option<Sender<String>>,
    replies: Receiver<Result<(String, Option<String>), String>>,
    io: Option<JoinHandle<()>>,
    log_path: PathBuf,
    position: usize,
}

impl Session {
    fn start(prover: &ResidentProver) -> Result<Self, String> {
        let log = Arc::clone(&prover.log);
        let log_path = prover.log_path.clone();
        let mut command = Command::new(&prover.cli);
        // Route 2's fixed chain proves on one card in the default card mode:
        // the card list (indexed cards) refuses it by name, so it is left
        // unset with fixed entries and the host exposes the one card.
        if prover.fixed_entries.is_none() {
            command.env("LAMBDA_VM_CARDS", "0");
        }
        without_secrets(affinity::prover(&mut command))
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
        if let Some(dir) = &prover.fixed_entries {
            command.arg("--fixed").arg("--fixed-entries").arg(dir);
        }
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
        let pump = thread::Builder::new()
            .name("resident-prover-stderr".into())
            .spawn(move || {
                let mut buffer = [0; 8192];
                while let Ok(read @ 1..) = stderr.read(&mut buffer) {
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
        let (line, fixed_entry) = self.replies.recv_timeout(timeout).map_err(|e| match e {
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
            fixed_entry,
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
) -> Result<(String, Option<String>), String> {
    let mut line = Vec::new();
    // This block's lines come before its result line.
    let mut fixed_entry = None;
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
        let text = String::from_utf8_lossy(&line);
        let text = text.trim_end_matches('\n');
        if let Some(result) = text.strip_prefix(prefix) {
            return Ok((result.to_owned(), fixed_entry));
        }
        if let Some(name) = crate::parse::fixed_entry(text) {
            fixed_entry = Some(name);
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
            ResidentProver::start(&cli, Path::new("guest"), work.path(), 4, None, None).unwrap();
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
            ResidentProver::start(&cli, Path::new("guest"), work.path(), 4, None, None).unwrap();
        let input = work.path().join("block-7/input_7.bin");
        let timeout = Duration::from_secs(5);
        let error = prover.prove(&input, timeout).err().unwrap();
        assert!(error.contains("exited before replying"), "{error}");
        let proof = prover.prove(&input, timeout).unwrap();
        assert!(proof.path.ends_with("proofs/001-input_7.bin.proof"));
        assert!(proof.path.is_file());
    }
}
