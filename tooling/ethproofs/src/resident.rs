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

/// Driver errors after which a process's CUDA context is lost for good: the
/// device is usable again only from a new process. After one, every later
/// block of that process falls back to the host (12-18: 160-226 s a block,
/// every one failed); a fresh process gets a fresh context.
const STICKY_CUDA_ERRORS: [&str; 6] = [
    "CUDA_ERROR_LAUNCH_TIMEOUT",
    "CUDA_ERROR_ILLEGAL_ADDRESS",
    "CUDA_ERROR_LAUNCH_FAILED",
    "CUDA_ERROR_ILLEGAL_INSTRUCTION",
    "CUDA_ERROR_MISALIGNED_ADDRESS",
    "CUDA_ERROR_HARDWARE_STACK_ERROR",
];
/// Device-failure replacements allowed per window. Past them the prover is
/// kept, one alert line is logged, and the box watchdog is the backstop.
const REPLACEMENTS: usize = 3;
const REPLACEMENT_WINDOW: Duration = Duration::from_secs(600);
/// Teardown bounds: TERM to the prover's process group, KILL after the
/// first, and after the second the client stops waiting for it.
const TERM_GRACE: Duration = Duration::from_secs(2);
const KILL_GRACE: Duration = Duration::from_secs(5);
const IO_JOIN_GRACE: Duration = Duration::from_secs(2);
/// Stderr is checked line by line; a longer line is checked in parts.
const LINE_CAP: usize = 4096;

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
    /// When the last device-failure replacements happened (at most
    /// [`REPLACEMENTS`], all within [`REPLACEMENT_WINDOW`]).
    replacements: Vec<Instant>,
    /// The budget's alert was logged and no replacement happened since.
    budget_alerted: bool,
    /// The current session has proved a block. Its first block pays the
    /// process's one-time setup, so it is a warm-up block: proved, not
    /// reported.
    warm: bool,
    /// Shared with the fetcher: the next block the prover takes will be a
    /// fresh session's first, so its queued status is held back.
    warmup_next: Arc<AtomicBool>,
    /// Off for a single requested block, which is always reported.
    skip_warmup: bool,
    /// [`Self::next_block`] chose the session for the next block: `prove`
    /// keeps it, so the warm-up decision and the proof share one session.
    readied: bool,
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
            replacements: Vec::new(),
            budget_alerted: false,
            warm: false,
            warmup_next: Arc::new(AtomicBool::new(true)),
            skip_warmup: true,
            readied: false,
        };
        prover.restart()?;
        Ok(prover)
    }

    fn restart(&mut self) -> Result<(), String> {
        self.warm = false;
        self.set_warmup_next(true);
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

    /// Whether the next block the prover takes will be a fresh session's
    /// first (read by the fetcher, which holds that block's queued post).
    pub fn warmup_next(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.warmup_next)
    }

    /// Readies a session for the next block: replaces one that lost its card
    /// or starts one when there is none. Whether that block is the session's
    /// first, a warm-up block that pays the process's one-time setup.
    /// The next [`Self::prove`] proves on this same session.
    pub(crate) fn next_block(&mut self) -> Result<bool, String> {
        self.readied = false;
        self.ready_session()?;
        self.readied = true;
        self.set_warmup_next(false);
        Ok(self.skip_warmup && !self.warm)
    }

    /// Reports every block, the first included (the single-block mode).
    pub fn reporting_every_block(mut self) -> Self {
        self.skip_warmup = false;
        self.set_warmup_next(false);
        self
    }

    fn set_warmup_next(&self, cold: bool) {
        self.warmup_next
            .store(self.skip_warmup && cold, Ordering::SeqCst);
    }

    fn ready_session(&mut self) -> Result<(), String> {
        if self.session.as_ref().is_some_and(Session::lost_card) && self.may_replace() {
            eprintln!("Resident prover lost its card after its last block: starting a fresh one");
            drop(self.session.take());
        }
        if self.session.is_none() {
            self.restart()?;
        }
        Ok(())
    }

    pub(crate) fn prove(&mut self, input: &Path, timeout: Duration) -> Result<Proof, String> {
        let result = self.prove_block(input, timeout);
        if result.is_ok() {
            self.warm = true;
        }
        // A failed first block leaves the session cold, and a session that
        // lost its card is replaced before the next block: either way the
        // next block is a warm-up block.
        let cold = !self.warm || self.session.as_ref().is_none_or(Session::lost_card);
        self.set_warmup_next(cold);
        result
    }

    fn prove_block(&mut self, input: &Path, timeout: Duration) -> Result<Proof, String> {
        // Chosen once per block: a card lost after `next_block` decided
        // whether this block is a warm-up is handled at the block after it.
        let readied = std::mem::take(&mut self.readied);
        let input = std::path::absolute(input)
            .map_err(|e| format!("cannot resolve the private input path: {e}"))?;
        let input = input
            .to_str()
            .filter(|path| !path.contains(['\n', '\r']))
            .ok_or("resident input paths must be UTF-8 without line breaks")?;
        if !readied {
            self.ready_session()?;
        }
        let session = self
            .session
            .as_mut()
            .ok_or("the resident prover has no session")?;
        match session.prove(input, timeout) {
            Ok(Ok(proof)) => Ok(proof),
            Ok(Err(failure)) if session.lost_card() => {
                // The card failed: this process's CUDA context is lost, so
                // replace the process now, before the next block arrives.
                if !self.may_replace() {
                    return Err(format!(
                        "{failure}; the resident prover was NOT restarted: {REPLACEMENTS} \
                         replacements in the last {} s",
                        REPLACEMENT_WINDOW.as_secs()
                    ));
                }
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

    /// Takes one device-failure replacement from the budget, or logs (once)
    /// that it is spent.
    fn may_replace(&mut self) -> bool {
        let now = Instant::now();
        self.replacements
            .retain(|at| now.duration_since(*at) < REPLACEMENT_WINDOW);
        if self.replacements.len() < REPLACEMENTS {
            self.replacements.push(now);
            self.budget_alerted = false;
            return true;
        }
        if !self.budget_alerted {
            eprintln!(
                "ETHPROOFS ALERT resident prover: {REPLACEMENTS} device-failure replacements in \
                 the last {} s; keeping the current prover (the box watchdog restarts the client)",
                REPLACEMENT_WINDOW.as_secs()
            );
            self.budget_alerted = true;
        }
        false
    }
}

/// Whether `text` names a sticky driver error (the whole code, not a prefix
/// of a longer one).
fn has_sticky_error(text: &str) -> bool {
    STICKY_CUDA_ERRORS.iter().any(|code| {
        text.match_indices(code).any(|(at, _)| {
            !text[at + code.len()..].starts_with(|c: char| c.is_ascii_uppercase() || c == '_')
        })
    })
}

/// A raw block reply (as the cli wrote it, before the client adds a log
/// path) that failed on the card: the prover's `DeviceFailed` error or a
/// sticky driver error.
fn reply_lost_card(reply: &str) -> bool {
    reply.starts_with("FAILED ") && (reply.contains("DeviceFailed {") || has_sticky_error(reply))
}

/// One whole stderr line that means the card is lost: the prover's own
/// verdict (`[gpu] card N: marked failed`, `[gpu] two-card: the second card
/// is marked failed`) or a sticky driver error.
fn stderr_line_lost_card(line: &str) -> bool {
    if let Some(rest) = line.strip_prefix("[gpu] card ") {
        let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
        if digits > 0 && rest[digits..].starts_with(": marked failed") {
            return true;
        }
    }
    line.starts_with("[gpu] two-card: the second card is marked failed") || has_sticky_error(line)
}

/// Cuts the prover's stderr into lines for [`stderr_line_lost_card`]. A line
/// longer than [`LINE_CAP`] is checked in overlapping parts, only for sticky
/// errors past its first part, so the buffer stays bounded.
#[derive(Default)]
struct StderrLines {
    line: Vec<u8>,
    continued: bool,
}

impl StderrLines {
    fn feed(&mut self, bytes: &[u8]) -> bool {
        let mut lost = false;
        for &byte in bytes {
            if byte == b'\n' {
                lost |= self.check();
                self.line.clear();
                self.continued = false;
                continue;
            }
            self.line.push(byte);
            if self.line.len() >= LINE_CAP {
                lost |= self.check();
                self.line = self.line.split_off(LINE_CAP - 64);
                self.continued = true;
            }
        }
        lost
    }

    fn check(&self) -> bool {
        let text = String::from_utf8_lossy(&self.line);
        if self.continued {
            has_sticky_error(&text)
        } else {
            stderr_line_lost_card(&text)
        }
    }
}

/// Sends `signal` to the process group `leader` leads.
#[cfg(unix)]
fn signal_group(leader: u32, signal: libc::c_int) {
    if let Ok(leader) = libc::pid_t::try_from(leader)
        && leader > 1
    {
        // SAFETY: kill(2) takes plain integers; a negative pid names the
        // process group the prover leads (it is spawned with its own).
        unsafe { libc::kill(-leader, signal) };
    }
}

/// Waits for `child` up to `bound`; whether it was reaped.
fn wait_bounded(child: &mut Child, bound: Duration) -> bool {
    let deadline = Instant::now() + bound;
    loop {
        match child.try_wait() {
            Ok(Some(_)) | Err(_) => return true,
            Ok(None) if Instant::now() >= deadline => return false,
            Ok(None) => thread::sleep(Duration::from_millis(10)),
        }
    }
}

struct Session {
    child: Child,
    /// Set when the prover reports a lost card: by the stderr reader, or by
    /// a failed block's reply.
    device_failed: Arc<AtomicBool>,
    requests: Option<Sender<String>>,
    replies: Receiver<Result<String, String>>,
    io: Option<JoinHandle<()>>,
    log_path: PathBuf,
    position: usize,
}

impl Session {
    fn lost_card(&self) -> bool {
        self.device_failed.load(Ordering::Relaxed)
    }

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
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            // Its own process group, so a teardown reaches anything it starts.
            command.process_group(0);
            // Out of the client's group, it must still die with the client:
            // the stop scripts kill the client's process group.
            #[cfg(target_os = "linux")]
            // SAFETY: prctl(2) is async-signal-safe and only sets this
            // child's parent-death signal.
            unsafe {
                command.pre_exec(|| {
                    if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                    Ok(())
                });
            }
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
        let device_failed = Arc::new(AtomicBool::new(false));
        let pump_failed = Arc::clone(&device_failed);
        let pump = thread::Builder::new()
            .name("resident-prover-stderr".into())
            .spawn(move || {
                let mut buffer = [0; 8192];
                let mut lines = StderrLines::default();
                while let Ok(read @ 1..) = stderr.read(&mut buffer) {
                    if lines.feed(&buffer[..read]) {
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
            if reply_lost_card(&line) {
                self.device_failed.store(true, Ordering::Relaxed);
            }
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
    /// Bounded: TERM to the prover's group, KILL after [`TERM_GRACE`], and
    /// past [`KILL_GRACE`] (a process stuck in the driver) the client goes on
    /// without it. Never panics.
    fn drop(&mut self) {
        drop(self.requests.take());
        let leader = self.child.id();
        #[cfg(unix)]
        signal_group(leader, libc::SIGTERM);
        #[cfg(not(unix))]
        let _ = self.child.kill();
        let mut reaped = wait_bounded(&mut self.child, TERM_GRACE);
        // Anything the prover started that outlived it or ignored TERM.
        #[cfg(unix)]
        signal_group(leader, libc::SIGKILL);
        if !reaped {
            let _ = self.child.kill();
            reaped = wait_bounded(&mut self.child, KILL_GRACE);
        }
        if !reaped {
            eprintln!(
                "Resident prover {leader} did not exit {KILL_GRACE:?} after KILL; going on without it"
            );
        }
        if let Some(io) = self.io.take() {
            let deadline = Instant::now() + IO_JOIN_GRACE;
            while !io.is_finished() && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(10));
            }
            if io.is_finished() {
                let _ = io.join();
            }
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
        */devfail|*/hang|*/spawn)
            case "$input" in */spawn) ( trap '' TERM; while :; do sleep 0.2; done ) & echo $! > "$6/../desc.pid";; esac
            printf 'BLOCK SERIES %s/?: %s · FAILED after 4.073s: Block proof failed: proving error: DeviceFailed { stage: "fused round" }\n' "$i" "$input"
            case "$input" in */hang) trap '' TERM HUP; while :; do sleep 0.2; done;; esac
            continue;;
        */fail) printf 'BLOCK SERIES %s/?: %s · FAILED after 0.1s: guest panicked\n' "$i" "$input"; continue;;
        */noise)
            echo "note: card not marked failed" >&2
            echo '[whir] device commit (parts) failed: DriverError(CUDA_ERROR_OUT_OF_MEMORY, "out of memory"); encoding on the host' >&2;;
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

    /// Running (a zombie waiting for its reaper is not).
    fn alive(pid: u32) -> bool {
        if Path::new("/proc/self/stat").exists() {
            return std::fs::read_to_string(format!("/proc/{pid}/stat")).is_ok_and(|stat| {
                stat.rsplit_once(") ")
                    .is_some_and(|(_, rest)| !rest.starts_with('Z'))
            });
        }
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
            start.elapsed() < Duration::from_secs(10),
            "{:?}",
            start.elapsed()
        );
        prover
            .prove(Path::new("after"), Duration::from_secs(5))
            .unwrap();
    }

    /// Teardown reaches what the prover started (its own process group),
    /// even a descendant that ignores TERM, within a bound.
    #[test]
    fn teardown_reaches_what_the_prover_started() {
        let work = tempfile::tempdir().unwrap();
        let cli = device_cli(work.path());
        let mut prover =
            ResidentProver::start(&cli, Path::new("guest"), work.path(), 3, None).unwrap();
        let start = Instant::now();
        let error = prover
            .prove(Path::new("spawn"), Duration::from_secs(5))
            .err()
            .unwrap();
        assert!(
            error.contains("the resident prover was restarted"),
            "{error}"
        );
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "{:?}",
            start.elapsed()
        );
        let descendant: u32 = std::fs::read_to_string(work.path().join("desc.pid"))
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        while alive(descendant) && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(20));
        }
        assert!(
            !alive(descendant),
            "descendant {descendant} survived the teardown"
        );
        prover
            .prove(Path::new("after"), Duration::from_secs(5))
            .unwrap();
    }

    /// At most REPLACEMENTS device-failure replacements per window; then the
    /// prover is kept and still used.
    #[test]
    fn replacements_stop_at_the_budget() {
        let work = tempfile::tempdir().unwrap();
        let cli = device_cli(work.path());
        let mut prover =
            ResidentProver::start(&cli, Path::new("guest"), work.path(), 3, None).unwrap();
        let pid = |prover: &ResidentProver| prover.session.as_ref().unwrap().child.id();
        let timeout = Duration::from_secs(5);
        for _ in 0..REPLACEMENTS {
            let before = pid(&prover);
            let error = prover.prove(Path::new("devfail"), timeout).err().unwrap();
            assert!(
                error.contains("the resident prover was restarted"),
                "{error}"
            );
            assert_ne!(pid(&prover), before);
        }
        let kept = pid(&prover);
        let error = prover.prove(Path::new("devfail"), timeout).err().unwrap();
        assert!(error.contains("was NOT restarted"), "{error}");
        assert_eq!(pid(&prover), kept);
        prover.prove(Path::new("next"), timeout).unwrap();
        assert_eq!(pid(&prover), kept);
    }

    /// Ordinary failures, ordinary stderr and a log path full of markers
    /// keep the prover: only the cli's raw reply and the card's own words
    /// count.
    #[test]
    fn only_the_cards_own_words_replace_the_prover() {
        let work = tempfile::tempdir().unwrap();
        let dir = work
            .path()
            .join("DeviceFailed { CUDA_ERROR_LAUNCH_TIMEOUT } marked failed");
        std::fs::create_dir_all(&dir).unwrap();
        let cli = device_cli(&dir);
        let mut prover = ResidentProver::start(&cli, Path::new("guest"), &dir, 3, None).unwrap();
        let pid = |prover: &ResidentProver| prover.session.as_ref().unwrap().child.id();
        let first = pid(&prover);
        let timeout = Duration::from_secs(5);
        let error = prover.prove(Path::new("fail"), timeout).err().unwrap();
        assert!(
            error.contains("DeviceFailed {"),
            "the log path is in it: {error}"
        );
        assert!(!error.contains("restarted"), "{error}");
        prover.prove(Path::new("noise"), timeout).unwrap();
        thread::sleep(Duration::from_millis(300));
        assert!(!prover.session.as_ref().unwrap().lost_card());
        prover.prove(Path::new("next"), timeout).unwrap();
        assert_eq!(pid(&prover), first);
    }

    #[test]
    fn device_markers_are_the_cards_own_words() {
        assert!(reply_lost_card(
            "FAILED after 4.073s · rss 54.91 GiB: Block proof failed: the block proves: \
             proving error: DeviceFailed { stage: \"fused round\" }"
        ));
        assert!(reply_lost_card(
            "FAILED after 9s: DriverError(CUDA_ERROR_LAUNCH_TIMEOUT, \"the launch timed out\")"
        ));
        assert!(!reply_lost_card("FAILED after 0.1s: guest panicked"));
        assert!(!reply_lost_card(
            "FAILED after 1s: DriverError(CUDA_ERROR_OUT_OF_MEMORY, \"out of memory\")"
        ));
        assert!(!reply_lost_card(
            "levels 1.0s · cycles 1 · proof /DeviceFailed {/1.proof"
        ));
        assert!(stderr_line_lost_card(
            "[gpu] card 0: marked failed (its phase-B work failed)"
        ));
        assert!(stderr_line_lost_card(
            "[gpu] two-card: the second card is marked failed (x); every later prove uses card 0"
        ));
        assert!(stderr_line_lost_card(
            "[whir] device commit (parts) of 2^25 evaluations at blowup 2^1 failed: \
             DriverError(CUDA_ERROR_LAUNCH_TIMEOUT, \"the launch timed out\")"
        ));
        assert!(!stderr_line_lost_card("note: card not marked failed"));
        assert!(!stderr_line_lost_card("[gpu] card 0 was not marked failed"));
        assert!(!stderr_line_lost_card(
            "[whir] device commit failed: DriverError(CUDA_ERROR_OUT_OF_MEMORY, \"x\"); \
             encoding on the host"
        ));
        assert!(!stderr_line_lost_card(
            "CUDA_ERROR_LAUNCH_FAILED_SOMETHING_ELSE"
        ));
    }

    /// A marker split across reads is found; a marker not at a line's start
    /// is not; a line without end keeps the buffer bounded and is still
    /// checked for sticky errors (invariant 5).
    #[test]
    fn stderr_lines_split_across_reads_and_bounded() {
        let mut lines = StderrLines::default();
        assert!(!lines.feed(b"[gpu] card 1: marked fa"));
        assert!(lines.feed(b"iled (x)\n"));
        let mut lines = StderrLines::default();
        assert!(!lines.feed(b"note: [gpu] card 0: marked failed\n"));
        for _ in 0..1000 {
            assert!(!lines.feed(&[b'x'; 8192]));
        }
        assert!(lines.line.len() <= LINE_CAP, "{}", lines.line.len());
        assert!(lines.feed(b"DriverError(CUDA_ERROR_ILLEGAL_ADDRESS)\n"));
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

    /// The session is chosen once per block: a card lost after `next_block`
    /// decided this block is not a warm-up does not swap in a fresh session
    /// (whose slow first proof would then be reported); the block after it
    /// gets the fresh session, as its warm-up block.
    #[test]
    fn a_block_proves_on_the_session_next_block_chose() {
        let work = tempfile::tempdir().unwrap();
        let cli = device_cli(work.path());
        let mut prover =
            ResidentProver::start(&cli, Path::new("guest"), work.path(), 3, None).unwrap();
        let pid = |prover: &ResidentProver| prover.session.as_ref().unwrap().child.id();
        let timeout = Duration::from_secs(5);
        assert!(prover.next_block().unwrap());
        prover.prove(Path::new("one"), timeout).unwrap();
        assert!(!prover.next_block().unwrap());
        let chosen = pid(&prover);
        let session = prover.session.as_ref().unwrap();
        session.device_failed.store(true, Ordering::Relaxed);
        prover.prove(Path::new("two"), timeout).unwrap();
        assert_eq!(pid(&prover), chosen);
        assert!(prover.warmup_next.load(Ordering::SeqCst));
        assert!(prover.next_block().unwrap());
        assert_ne!(pid(&prover), chosen);
    }
}
