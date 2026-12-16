//! Route 2's fixed chain: the entries this run publishes under, and the
//! resident verifier that keeps them loaded.
//!
//! The run's entries are a pinned copy of the operator's directory and key
//! manifest (lane 125's `sha256sum` format). The client does not parse the
//! manifest: the verifier (`cli fixed-verifier`) is its one reader, and an
//! entry is READY only when the verifier reports it LOADED. A fixed file of a
//! ready entry is verified before it is posted; any other fixed file is posted
//! at once, its entry derived off the proving hosts, then verified.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};

use crate::affinity;
use crate::parse::{self, BlockHash};
use crate::pipeline::without_secrets;

/// The largest manifest read (lane 125's cap).
pub const MAX_MANIFEST_BYTES: u64 = 1 << 20;
/// The largest entry read: the enrolled entries are about 7 KB.
pub const MAX_ENTRY_BYTES: u64 = 1 << 20;
/// The verifier loads every entry before READY (about 0.5 s each): one
/// deadline for the whole start.
const READY_DEADLINE: Duration = Duration::from_secs(600);

fn read_capped(path: &Path, cap: u64) -> Result<Vec<u8>, String> {
    let file = fs::File::open(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut bytes = Vec::new();
    file.take(cap + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    if bytes.len() as u64 > cap {
        return Err(format!("{} is over {cap} bytes", path.display()));
    }
    Ok(bytes)
}

/// `name` when it is a catalog name exactly (`<six counts>-<profile>`, no
/// surrounding space or second line).
fn catalog_name(name: &str) -> Option<&str> {
    (parse::fixed_entry(&format!("Fixed entry: {name}")).as_deref() == Some(name)).then_some(name)
}

fn remove_pinned(path: &Path) -> Result<(), String> {
    if let Ok(meta) = fs::metadata(path) {
        let mut p = meta.permissions();
        #[allow(clippy::permissions_set_readonly_false)]
        p.set_readonly(false);
        let _ = fs::set_permissions(path, p);
        fs::remove_file(path).map_err(|e| format!("cannot remove {}: {e}", path.display()))?;
    }
    Ok(())
}

fn write_read_only(path: &Path, bytes: &[u8]) -> Result<(), String> {
    remove_pinned(path)?;
    fs::write(path, bytes)
        .and_then(|()| {
            let mut p = fs::metadata(path)?.permissions();
            p.set_readonly(true);
            fs::set_permissions(path, p)
        })
        .map_err(|e| format!("cannot pin {}: {e}", path.display()))
}

/// The run's entries: a pinned directory and a pinned copy of the manifest,
/// and the READY set (what the verifier reported LOADED, with the BLAKE3 of
/// each entry's bytes), shared by every clone.
#[derive(Clone, Debug)]
pub struct Catalog {
    /// `<name>.r2fk` each.
    pub entries: PathBuf,
    /// The run's manifest: the operator's, plus a line per derived entry.
    pub manifest: PathBuf,
    ready: Arc<Mutex<BTreeMap<String, String>>>,
}

impl Catalog {
    pub fn new(entries: PathBuf, manifest: PathBuf, ready: BTreeMap<String, String>) -> Self {
        Self {
            entries,
            manifest,
            ready: Arc::new(Mutex::new(ready)),
        }
    }

    /// The BLAKE3 of the READY entry `name`, if it is ready.
    pub fn digest(&self, name: &str) -> Option<String> {
        self.lock().get(name).cloned()
    }

    /// The READY names.
    pub fn names(&self) -> Vec<String> {
        self.lock().keys().cloned().collect()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, BTreeMap<String, String>> {
        self.ready.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.entries.join(format!("{name}.r2fk"))
    }

    /// The READY set is exactly `loaded` (the verifier's LOADED names): each
    /// one's BLAKE3 read from its pinned file; every other pinned entry is
    /// removed, so no later step can take it for ready.
    fn set_loaded(
        &self,
        loaded: &BTreeSet<String>,
        provisional: &BTreeSet<String>,
    ) -> Result<Vec<String>, String> {
        let mut ready = BTreeMap::new();
        let mut not_loaded = Vec::new();
        for name in loaded.difference(provisional) {
            let bytes = read_capped(&self.path(name), MAX_ENTRY_BYTES)?;
            ready.insert(name.clone(), blake3::hash(&bytes).to_hex().to_string());
        }
        for path in fs::read_dir(&self.entries)
            .map_err(|e| format!("cannot read {}: {e}", self.entries.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
        {
            let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
            if !ready.contains_key(stem) && !provisional.contains(stem) {
                // An entry the verifier would not load: its blocks are now
                // posted before their check (the missing-entry policy).
                eprintln!(
                    "ETHPROOFS ALERT FIXED ENTRY NOT LOADED {}: removed; its blocks are posted \
                     before their check",
                    path.display()
                );
                not_loaded.push(stem.to_owned());
                remove_pinned(&path)?;
            }
        }
        *self.lock() = ready;
        Ok(not_loaded)
    }

    /// Rewrite the run's manifest at once (a temporary file renamed over
    /// it): a verifier that reads it meanwhile sees the old or the new text.
    fn rewrite_manifest(&self, text: &str) -> Result<(), String> {
        let tmp = self.manifest.with_extension("tmp");
        fs::write(&tmp, text)
            .and_then(|()| fs::rename(&tmp, &self.manifest))
            .map_err(|e| format!("cannot rewrite {}: {e}", self.manifest.display()))
    }

    fn manifest_line(name: &str, bytes: &[u8]) -> String {
        format!("{:x}  {name}.r2fk\n", Sha256::digest(bytes))
    }

    /// Pin an entry derived during the run: written read-only into the run's
    /// entries, its sha256 appended to the run's manifest. Returns its BLAKE3;
    /// it is READY only once the verifier loads it ([`ResidentVerifier::load`]).
    /// Refused when `name` is ready already or is no catalog name.
    pub fn pin(&self, name: &str, bytes: &[u8]) -> Result<String, String> {
        catalog_name(name).ok_or_else(|| format!("{name:?} is not a catalog name"))?;
        if self.digest(name).is_some() {
            return Err(format!("the entry {name} is ready already"));
        }
        write_read_only(&self.path(name), bytes)?;
        let mut text = String::from_utf8(read_capped(&self.manifest, MAX_MANIFEST_BYTES)?)
            .map_err(|_| "the run's manifest is not UTF-8".to_string())?;
        if !text.is_empty() && !text.ends_with('\n') {
            text.push('\n');
        }
        text.push_str(&Self::manifest_line(name, bytes));
        self.rewrite_manifest(&text)?;
        Ok(blake3::hash(bytes).to_hex().to_string())
    }

    /// Undo [`Self::pin`] of `bytes` under `name`: the manifest line goes,
    /// the pinned file moves to `to` (kept as evidence).
    fn unpin(&self, name: &str, bytes: &[u8], to: &Path) -> Result<(), String> {
        let line = Self::manifest_line(name, bytes);
        let text = String::from_utf8(read_capped(&self.manifest, MAX_MANIFEST_BYTES)?)
            .map_err(|_| "the run's manifest is not UTF-8".to_string())?;
        self.rewrite_manifest(&text.replacen(&line, "", 1))?;
        let path = self.path(name);
        if let Some(parent) = to.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let _ = fs::copy(&path, to);
        remove_pinned(&path)
    }

    /// Pin the operator's entries and manifest into `run_dir`: every
    /// `<name>.r2fk` of `dir` whose stem is exactly a catalog name, and the
    /// manifest as it is. Which of them are READY is the verifier's answer
    /// ([`ResidentVerifier::start`]).
    pub fn enroll(dir: &Path, manifest: &Path, run_dir: &Path) -> Result<Self, String> {
        let text = read_capped(manifest, MAX_MANIFEST_BYTES)?;
        let entries = run_dir.join("fixed-entries");
        fs::create_dir_all(&entries)
            .map_err(|e| format!("cannot create {}: {e}", entries.display()))?;
        let pinned_manifest = run_dir.join("fixed-manifest.sha256");
        fs::write(&pinned_manifest, &text)
            .map_err(|e| format!("cannot write {}: {e}", pinned_manifest.display()))?;
        let mut paths: Vec<PathBuf> = fs::read_dir(dir)
            .map_err(|e| format!("cannot read {}: {e}", dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "r2fk"))
            .collect();
        paths.sort();
        for path in paths {
            let Some(name) = path
                .file_stem()
                .and_then(|s| s.to_str())
                .and_then(catalog_name)
            else {
                eprintln!("FIXED ENTRY SKIP {}: not a catalog name", path.display());
                continue;
            };
            match read_capped(&path, MAX_ENTRY_BYTES) {
                Ok(bytes) => write_read_only(&entries.join(format!("{name}.r2fk")), &bytes)?,
                Err(why) => eprintln!("FIXED ENTRY SKIP {why}"),
            }
        }
        Ok(Self::new(entries, pinned_manifest, BTreeMap::new()))
    }
}

/// What the fixed verifier accepted.
#[derive(Debug)]
pub struct Accepted {
    pub chain_config_hash: String,
    pub block_hash: BlockHash,
    pub ms: u64,
}

/// What an accepted line must echo: the BLAKE3 of the bytes posted, of the
/// entry's bytes, and the file's compression code.
#[derive(Clone, Debug)]
pub struct Expected {
    pub proof_blake3: String,
    pub entry_blake3: String,
    pub compression: u8,
}

/// A verifier line that is not this request's answer.
#[derive(Debug)]
enum Reply {
    /// `FIXED VERIFY REFUSED`: the conversation is intact.
    Refused(String),
    /// Anything else: the conversation can no longer be trusted.
    Garbled(String),
}

/// One `FIXED VERIFY ACCEPTED <ms> ms <name> chain <hash> blake3 <hex> entry
/// <hex> compression <code> output <hex>` line, checked against `expected`.
fn accepted_line(line: &str, name: &str, expected: &Expected) -> Result<Accepted, Reply> {
    if let Some(why) = line.strip_prefix("FIXED VERIFY REFUSED ") {
        return Err(Reply::Refused(format!("refused: {why}")));
    }
    let garbled = |why: &str| Reply::Garbled(format!("{why}: {}", truncated(line)));
    let rest = line
        .strip_prefix("FIXED VERIFY ACCEPTED ")
        .ok_or_else(|| garbled("unexpected verifier line"))?;
    let (ms, rest) = rest.split_once(" ms ").ok_or_else(|| garbled("no time"))?;
    let (got, rest) = rest
        .split_once(" chain ")
        .ok_or_else(|| garbled("no chain"))?;
    if got != name {
        return Err(garbled(&format!("verified under {got}, not {name}")));
    }
    let (chain, rest) = rest
        .split_once(" blake3 ")
        .ok_or_else(|| garbled("no proof digest"))?;
    let (proof, rest) = rest
        .split_once(" entry ")
        .ok_or_else(|| garbled("no entry digest"))?;
    let (entry, rest) = rest
        .split_once(" compression ")
        .ok_or_else(|| garbled("no compression"))?;
    let (compression, output) = rest
        .split_once(" output ")
        .ok_or_else(|| garbled("no output"))?;
    if proof != expected.proof_blake3 {
        return Err(garbled("the verified bytes are not the posted bytes"));
    }
    if entry != expected.entry_blake3 {
        return Err(garbled("the verified entry is not the ready entry"));
    }
    if compression.parse::<u8>().ok() != Some(expected.compression) {
        return Err(garbled("the verified compression is not the file's"));
    }
    let block_hash = parse::verified_hash(&format!("Output: {output}"))
        .ok_or_else(|| garbled("no 192-byte output"))?;
    Ok(Accepted {
        chain_config_hash: chain.to_owned(),
        block_hash,
        ms: ms.parse::<f64>().map_or(0, |ms| ms.round() as u64),
    })
}

type Session = (Child, ChildStdin, Receiver<String>);

/// `cli fixed-verifier` (the cuda-less cli): every pinned entry loaded once,
/// one stdin line per file. Restarted after any failure of the conversation.
/// No chain configuration hash is passed: the verifier's own table then
/// accepts chain ID 1 and refuses every unknown chain ID.
pub struct ResidentVerifier {
    cli: PathBuf,
    elf: PathBuf,
    catalog: Catalog,
    log: PathBuf,
    session: Option<Session>,
    /// Derived entries pinned and not yet checked: never READY, even when a
    /// restart loads them.
    provisional: BTreeSet<String>,
    /// What the last start loaded, and what it would not.
    loaded: BTreeSet<String>,
    not_loaded: Vec<String>,
}

impl ResidentVerifier {
    pub fn start(cli: &Path, elf: &Path, catalog: Catalog, log: &Path) -> Result<Self, String> {
        let mut verifier = Self {
            cli: cli.to_owned(),
            elf: elf.to_owned(),
            catalog,
            log: log.to_owned(),
            session: None,
            provisional: BTreeSet::new(),
            loaded: BTreeSet::new(),
            not_loaded: Vec::new(),
        };
        verifier.restart()?;
        Ok(verifier)
    }

    fn stop(&mut self) {
        if let Some((mut child, _, _)) = self.session.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }

    fn restart(&mut self) -> Result<(), String> {
        self.stop();
        let log = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.log)
            .map_err(|e| format!("cannot open {}: {e}", self.log.display()))?;
        let mut command = Command::new(&self.cli);
        let mut child = without_secrets(affinity::side(&mut command))
            .arg("fixed-verifier")
            .arg(&self.elf)
            .arg("--entries")
            .arg(&self.catalog.entries)
            .arg("--key-manifest")
            .arg(&self.catalog.manifest)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(log)
            .spawn()
            .map_err(|e| format!("cannot start {} fixed-verifier: {e}", self.cli.display()))?;
        let stdin = child.stdin.take().unwrap();
        let stdout: ChildStdout = child.stdout.take().unwrap();
        let (tx, rx) = mpsc::channel();
        let log_path = self.log.clone();
        thread::Builder::new()
            .name("fixed-verifier-stdout".into())
            .spawn(move || {
                let mut log = fs::OpenOptions::new().append(true).open(&log_path).ok();
                for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                    if let Some(log) = log.as_mut() {
                        let _ = writeln!(log, "{}", truncated(&line));
                    }
                    if tx.send(line).is_err() {
                        break;
                    }
                }
            })
            .map_err(|e| format!("cannot start the fixed verifier's reader: {e}"))?;
        let start = Instant::now();
        let deadline = start + READY_DEADLINE;
        let mut loaded = BTreeSet::new();
        let ready = loop {
            let left = deadline.saturating_duration_since(Instant::now());
            let line = match rx.recv_timeout(left) {
                Ok(line) => line,
                Err(_) => break Err("the fixed verifier did not get ready".to_string()),
            };
            if line.starts_with("FIXED VERIFIER READY") {
                eprintln!("{line} in {:.1} s", start.elapsed().as_secs_f64());
                break Ok(());
            }
            if let Some(rest) = line.strip_prefix("FIXED VERIFIER LOADED ") {
                let name = rest.split(" | ").next().unwrap_or("");
                if let Some(name) = catalog_name(name) {
                    loaded.insert(name.to_owned());
                }
            } else if line.starts_with("FIXED VERIFIER SKIP") {
                eprintln!("{line}");
            }
        };
        self.session = Some((child, stdin, rx));
        match ready.and_then(|()| self.catalog.set_loaded(&loaded, &self.provisional)) {
            Ok(not_loaded) => self.not_loaded = not_loaded,
            Err(why) => {
                self.stop();
                return Err(why);
            }
        }
        self.loaded = loaded.clone();
        eprintln!(
            "Fixed entries ready: {} ({})",
            loaded.len(),
            loaded.iter().cloned().collect::<Vec<_>>().join(", ")
        );
        Ok(())
    }

    /// One request and its one reply line. `Err(None)`: the session timed
    /// out; `Err(Some(_))`: it is gone (exited, or its pipe broke).
    fn ask(&mut self, request: &str, timeout: Duration) -> Result<String, Option<String>> {
        if let Some((child, _, _)) = self.session.as_mut()
            && !matches!(child.try_wait(), Ok(None))
        {
            self.stop();
        }
        if self.session.is_none() {
            self.restart().map_err(Some)?;
        }
        let (_, stdin, rx) = self.session.as_mut().unwrap();
        let sent = writeln!(stdin, "{request}").and_then(|()| stdin.flush());
        let reply = match sent {
            Err(e) => Err(Some(format!("cannot reach the fixed verifier: {e}"))),
            Ok(()) => rx.recv_timeout(timeout).map_err(|e| match e {
                RecvTimeoutError::Timeout => None,
                RecvTimeoutError::Disconnected => Some("the fixed verifier exited".to_string()),
            }),
        };
        if reply.is_err() {
            self.stop();
        }
        reply
    }

    /// [`Self::ask`], asked once more on a fresh session when the verifier
    /// died (not when it hung: a hang fails at once).
    fn ask_retry(&mut self, request: &str, timeout: Duration) -> Result<String, String> {
        match self.ask(request, timeout) {
            Ok(line) => Ok(line),
            Err(None) => Err("the fixed verifier did not answer".into()),
            Err(Some(why)) => {
                eprintln!("FIXED VERIFIER RESTART: {why}");
                self.ask(request, timeout)
                    .map_err(|e| e.unwrap_or_else(|| "the fixed verifier did not answer".into()))
            }
        }
    }

    /// Verify `proof` under the READY entry `name`: the reply must echo the
    /// posted bytes' BLAKE3 (`proof_blake3`), the ready entry's and the file's
    /// compression; any other reply ends the session.
    pub fn verify(
        &mut self,
        name: &str,
        proof: &Path,
        proof_blake3: &str,
        compression: u8,
        timeout: Duration,
    ) -> Result<Accepted, String> {
        let path = proof
            .to_str()
            .filter(|p| !p.contains(['\n', '\r', '\t']))
            .ok_or("fixed proof paths must be UTF-8 without tabs or line breaks")?;
        let entry_blake3 = self
            .catalog
            .digest(name)
            .ok_or_else(|| format!("no ready entry {name}"))?;
        self.verify_entry(
            name,
            path,
            proof_blake3,
            compression,
            &entry_blake3,
            timeout,
        )
    }

    /// [`Self::verify`] under the entry whose bytes hash to `entry_blake3`
    /// (a provisional one, too).
    fn verify_entry(
        &mut self,
        name: &str,
        path: &str,
        proof_blake3: &str,
        compression: u8,
        entry_blake3: &str,
        timeout: Duration,
    ) -> Result<Accepted, String> {
        let entry_blake3 = entry_blake3.to_owned();
        let expected = Expected {
            proof_blake3: proof_blake3.to_owned(),
            entry_blake3,
            compression,
        };
        let line = self.ask_retry(&format!("{name}\t{path}"), timeout)?;
        accepted_line(&line, name, &expected).map_err(|reply| match reply {
            Reply::Refused(why) => why,
            Reply::Garbled(why) => {
                self.stop();
                why
            }
        })
    }

    pub fn catalog(&self) -> &Catalog {
        &self.catalog
    }

    /// The operator's entries the last start would not load.
    pub fn not_loaded(&self) -> &[String] {
        &self.not_loaded
    }

    /// A derived entry, checked on the posted file it was derived from, all
    /// under this one lock: pinned (file and manifest line), loaded
    /// (`+<name>`), the file verified under it and its verdict checked by
    /// `check` (block and chain); READY only when both pass, else unpinned
    /// (moved to `quarantine`). `Ok(Err(_))`: the file was refused (an
    /// invalid proof, or an entry not to trust); `Err`: the check was not done.
    #[allow(clippy::too_many_arguments)]
    pub fn check_derived(
        &mut self,
        name: &str,
        bytes: &[u8],
        proof: &Path,
        proof_blake3: &str,
        compression: u8,
        quarantine: &Path,
        timeout: Duration,
        check: impl FnOnce(&Accepted) -> Result<(), String>,
    ) -> Result<Result<Accepted, String>, String> {
        let path = proof
            .to_str()
            .filter(|p| !p.contains(['\n', '\r', '\t']))
            .ok_or("fixed proof paths must be UTF-8 without tabs or line breaks")?
            .to_owned();
        let digest = self.catalog.pin(name, bytes)?;
        self.provisional.insert(name.to_owned());
        let result = self.load_provisional(name, timeout).and_then(|()| {
            match self.verify_entry(name, &path, proof_blake3, compression, &digest, timeout) {
                Ok(accepted) => Ok(check(&accepted).map(|()| accepted)),
                // A refusal is the file's verdict; anything else is the
                // conversation's.
                Err(why) if why.starts_with("refused: ") => Ok(Err(why)),
                Err(why) => Err(why),
            }
        });
        self.provisional.remove(name);
        match result {
            Ok(Ok(accepted)) => {
                self.catalog.lock().insert(name.to_owned(), digest);
                Ok(Ok(accepted))
            }
            other => {
                self.catalog.unpin(name, bytes, quarantine)?;
                eprintln!(
                    "ETHPROOFS FIXED ENTRY QUARANTINED {name}: not ready; kept at {}",
                    quarantine.display()
                );
                other
            }
        }
    }

    fn load_provisional(&mut self, name: &str, timeout: Duration) -> Result<(), String> {
        if self.session.is_none() {
            // A new session loads every pinned entry, this one among them.
            self.restart()?;
            return if self.loaded.contains(name) {
                Ok(())
            } else {
                Err(format!("the fixed verifier did not load {name}"))
            };
        }
        let line = self.ask_retry(&format!("+{name}"), timeout)?;
        if line.starts_with(&format!("FIXED VERIFIER LOADED {name} ")) {
            Ok(())
        } else {
            Err(format!("the fixed verifier did not load {name}: {line}"))
        }
    }
}

/// Deadlines of the derive host's steps (`cli fixed-key` takes 31-50 s and
/// its audit as long again; a copy is a few hundred KB).
pub const STEP_DEADLINE: Duration = Duration::from_secs(60);
pub const BUILD_DEADLINE: Duration = Duration::from_secs(300);

/// Why a derivation did not give an entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeriveError {
    /// ssh or scp could not reach the derive host (ssh's exit 255, or a copy
    /// that failed): worth one retry.
    Down(String),
    /// A step ran past its deadline and was killed.
    TimedOut(String),
    /// The host answered and the derivation or its audit failed, or the host
    /// runs another cli build than the verifier's.
    Failed(String),
}

impl std::fmt::Display for DeriveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Down(why) | Self::TimedOut(why) | Self::Failed(why) => f.write_str(why),
        }
    }
}

/// Where a missing entry is derived: an ssh destination (`[user@]host`, or
/// `ssh://[user@]host[:port]`) that is neither the coordinator nor a worker,
/// and the path of the cuda-less `cli` there, the verifier's build (checked
/// by digest). The derivation is the verifier's own: `cli fixed-key` from
/// the trusted ELF and the file's statement, then audited there by `cli
/// verify --fixed-key --check-key` (the chain re-derived from the ELF and the
/// entry's statement, every field compared) before the client takes it.
#[derive(Clone, Debug)]
pub struct DeriveHost {
    pub host: String,
    pub cli: String,
    /// The `ssh` and `scp` programs (stand-ins in tests).
    pub ssh: PathBuf,
    pub scp: PathBuf,
    /// The deadline of `cli fixed-key` and of its audit ([`BUILD_DEADLINE`]).
    pub build_deadline: Duration,
}

/// A word quoted for the remote shell.
fn quoted(word: &str) -> String {
    format!("'{}'", word.replace('\'', r"'\''"))
}

impl DeriveHost {
    pub fn new(host: String, cli: String) -> Self {
        Self {
            host,
            cli,
            ssh: "ssh".into(),
            scp: "scp".into(),
            build_deadline: BUILD_DEADLINE,
        }
    }

    const ALIVE: [&'static str; 8] = [
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=20",
        "-o",
        "ServerAliveInterval=10",
        "-o",
        "ServerAliveCountMax=3",
    ];

    fn ssh(&self, remote: String) -> Command {
        let mut c = Command::new(&self.ssh);
        c.args(Self::ALIVE).arg(&self.host).arg(remote);
        c
    }

    fn scp(&self) -> Command {
        let mut c = Command::new(&self.scp);
        c.arg("-q").args(Self::ALIVE);
        c
    }

    fn scp_target(&self, path: &str) -> (Vec<String>, String) {
        // scp spells the port -P and takes no ssh:// URI for a remote path.
        let (port, host) = match self.host.strip_prefix("ssh://") {
            Some(rest) => match rest.rsplit_once(':') {
                Some((host, port)) if port.bytes().all(|b| b.is_ascii_digit()) => {
                    (vec!["-P".to_owned(), port.to_owned()], host.to_owned())
                }
                _ => (Vec::new(), rest.to_owned()),
            },
            None => (Vec::new(), self.host.clone()),
        };
        (port, format!("{host}:{path}"))
    }

    /// One step under `deadline`: its stdout, or why not. Output goes to
    /// files (no pipe can stall the wait); a step past its deadline is killed.
    fn run(
        command: Command,
        what: &str,
        log: &Path,
        deadline: Duration,
    ) -> Result<String, DeriveError> {
        Self::exec(command, what, log, deadline)?.1
    }

    /// [`Self::run`] with the stdout kept on failure too.
    fn exec(
        mut command: Command,
        what: &str,
        log: &Path,
        deadline: Duration,
    ) -> Result<(String, Result<String, DeriveError>), DeriveError> {
        use wait_timeout::ChildExt;
        let out_path = log.with_extension("step.out");
        let err_path = log.with_extension("step.err");
        let failed = |why: String| DeriveError::Failed(format!("{what}: {why}"));
        let out = fs::File::create(&out_path).map_err(|e| failed(e.to_string()))?;
        let err = fs::File::create(&err_path).map_err(|e| failed(e.to_string()))?;
        let mut child = without_secrets(&mut command)
            .stdin(Stdio::null())
            .stdout(out)
            .stderr(err)
            .spawn()
            .map_err(|e| failed(e.to_string()))?;
        let status = child
            .wait_timeout(deadline)
            .map_err(|e| failed(e.to_string()))?;
        let status = match status {
            Some(status) => Some(status),
            None => {
                let _ = child.kill();
                let _ = child.wait();
                None
            }
        };
        let stdout = fs::read_to_string(&out_path).unwrap_or_default();
        let stderr = fs::read_to_string(&err_path).unwrap_or_default();
        let _ = fs::remove_file(&out_path);
        let _ = fs::remove_file(&err_path);
        if let Ok(mut f) = fs::OpenOptions::new().create(true).append(true).open(log) {
            let _ = writeln!(f, "== {what} ({status:?})\n{stdout}{stderr}");
        }
        let tail = || {
            // The last line of stderr, else of stdout.
            stderr
                .lines()
                .rev()
                .chain(stdout.lines().rev())
                .find(|l| !l.trim().is_empty())
                .unwrap_or("")
                .to_owned()
        };
        let result = match status {
            None => Err(DeriveError::TimedOut(format!(
                "{what}: no answer in {} s",
                deadline.as_secs()
            ))),
            Some(s) if s.success() => Ok(stdout.clone()),
            // ssh's own failure (the host unreachable, refused, dropped).
            Some(s) if s.code() == Some(255) => Err(DeriveError::Down(format!(
                "{what}: the derive host is unreachable: {}",
                tail()
            ))),
            Some(s) => Err(DeriveError::Failed(format!(
                "{what} failed ({s}): {}",
                tail()
            ))),
        };
        Ok((stdout, result))
    }

    /// The SHA-256 of the derive host's cli.
    pub fn cli_digest(&self, log: &Path) -> Result<String, DeriveError> {
        let out = Self::run(
            self.ssh(format!("sha256sum -- {}", quoted(&self.cli))),
            "derive: cli digest",
            log,
            STEP_DEADLINE,
        )?;
        let digest = out.split_whitespace().next().unwrap_or("");
        if digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit()) {
            Ok(digest.to_ascii_lowercase())
        } else {
            Err(DeriveError::Failed(format!(
                "derive: no digest of {}: {}",
                self.cli,
                out.trim()
            )))
        }
    }

    /// Derive the entry `name` of the fixed file `proof` (block `block`) on
    /// the derive host and audit it there: the ELF and the file go to a fresh
    /// directory, `cli fixed-key` builds the entry (it must carry `name`),
    /// `cli verify --fixed-key --check-key` re-derives and compares it, and the
    /// entry comes back as bytes; the directory is removed. Every step has a
    /// deadline.
    pub fn derive(
        &self,
        elf: &Path,
        proof: &Path,
        block: u64,
        name: &str,
        log: &Path,
    ) -> Result<Vec<u8>, DeriveError> {
        let dir = Self::run(
            self.ssh("mktemp -d /tmp/ethproofs-derive.XXXXXX".into()),
            "derive: mktemp",
            log,
            STEP_DEADLINE,
        )?
        .trim()
        .to_owned();
        if !dir.starts_with("/tmp/ethproofs-derive.")
            || !dir[22..].bytes().all(|b| b.is_ascii_alphanumeric())
        {
            return Err(DeriveError::Failed(format!(
                "derive: unexpected directory {dir:?}"
            )));
        }
        let result = (|| {
            let (port, target) = self.scp_target(&format!("{dir}/"));
            let mut up = self.scp();
            up.args(&port).arg(elf).arg(proof).arg(&target);
            // A copy that failed is the host's or the link's.
            Self::run(up, "derive: upload", log, STEP_DEADLINE).map_err(down)?;
            let file_name = |p: &Path| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .map(|n| quoted(&format!("{dir}/{n}")))
                    .ok_or_else(|| DeriveError::Failed(format!("derive: no name {}", p.display())))
            };
            let (elf_at, proof_at) = (file_name(elf)?, file_name(proof)?);
            let cli = quoted(&self.cli);
            let entry_at = quoted(&format!("{dir}/entry.r2fk"));
            let built = Self::run(
                self.ssh(format!(
                    "{cli} fixed-key {elf_at} --proof {proof_at} --block {block} -o {entry_at}"
                )),
                "derive: fixed-key",
                log,
                self.build_deadline,
            )?;
            if !built.contains(&format!("| entry {name} |")) {
                return Err(DeriveError::Failed(format!(
                    "derive: the built entry is not {name}: {}",
                    built.trim()
                )));
            }
            // The audit: the entry's chain re-derived and every field
            // compared. Its load line comes before the verify, so a refused
            // proof under an audited entry is the proof's (checked here).
            let (out, audit) = Self::exec(
                self.ssh(format!(
                    "{cli} verify {proof_at} {elf_at} --fixed-key {entry_at} --check-key --time"
                )),
                "derive: audit",
                log,
                self.build_deadline,
            )?;
            let audited = out
                .lines()
                .any(|l| l.starts_with("FIXED KEY LOAD:") && l.contains("| check-key true |"));
            match audit {
                // Audited; a refused proof is left to the client's own check.
                Ok(_) | Err(DeriveError::Failed(_)) if audited => {}
                Ok(_) => {
                    return Err(DeriveError::Failed(
                        "derive: the audit printed no audited load".into(),
                    ));
                }
                Err(DeriveError::Failed(why)) => {
                    return Err(DeriveError::Failed(format!(
                        "derive: the audit refused the entry: {why}"
                    )));
                }
                Err(e) => return Err(e),
            }
            let (port, target) = self.scp_target(&format!("{dir}/entry.r2fk"));
            let local = log.with_extension("r2fk");
            let mut back = self.scp();
            back.args(&port).arg(&target).arg(&local);
            Self::run(back, "derive: download", log, STEP_DEADLINE).map_err(down)?;
            read_capped(&local, MAX_ENTRY_BYTES).map_err(DeriveError::Failed)
        })();
        let _ = Self::run(
            self.ssh(format!("rm -rf {}", quoted(&dir))),
            "derive: clean",
            log,
            STEP_DEADLINE,
        );
        result
    }
}

/// A copy's failure is the host's or the link's.
fn down(e: DeriveError) -> DeriveError {
    match e {
        DeriveError::Failed(why) => DeriveError::Down(why),
        other => other,
    }
}

impl Drop for ResidentVerifier {
    fn drop(&mut self) {
        if let Some((mut child, _, _)) = self.session.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn truncated(line: &str) -> &str {
    match line.char_indices().nth(400) {
        Some((i, _)) => &line[..i],
        None => line,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TIGHT: &str = "4-3-0-0-3-1-tight";
    const PAIR: &str = "4-3-0-0-3-1-pair";
    const OVER: &str = "1-0-0-0-2-1-overflow";

    fn output_hex() -> String {
        let mut out = [0u8; 192];
        out[64..96].copy_from_slice(&[0x11; 32]);
        out.iter().map(|b| format!("{b:02x}")).collect()
    }

    fn b3(bytes: &[u8]) -> String {
        blake3::hash(bytes).to_hex().to_string()
    }

    /// The pinned copy holds every entry whose stem is exactly a catalog name
    /// and the manifest byte for byte: the client never parses it (the
    /// verifier is its one reader), so a manifest the verifier would refuse
    /// is the verifier's call.
    #[test]
    fn enrollment_pins_catalog_names_and_the_manifest_as_is() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("src");
        fs::create_dir(&src).unwrap();
        fs::write(src.join(format!("{TIGHT}.r2fk")), b"a").unwrap();
        fs::write(src.join(format!("{TIGHT} .r2fk")), b"b").unwrap();
        fs::write(src.join("not-a-name.r2fk"), b"c").unwrap();
        let manifest = dir.path().join("manifest");
        let text = format!("  {}  {TIGHT}.r2fk\n", "a".repeat(64));
        fs::write(&manifest, &text).unwrap();
        let catalog = Catalog::enroll(&src, &manifest, &dir.path().join("run")).unwrap();
        let pinned: Vec<_> = fs::read_dir(&catalog.entries)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        assert_eq!(pinned, [format!("{TIGHT}.r2fk")]);
        assert_eq!(fs::read_to_string(&catalog.manifest).unwrap(), text);
        assert!(
            catalog.names().is_empty(),
            "nothing is ready before the verifier"
        );
    }

    /// A fake `cli fixed-verifier` (no chain configuration hash passed): it
    /// loads every pinned entry but the overflow one, echoes the proof digest
    /// `P` and each entry's digest from `b3_<name>`, dies once on a path
    /// ending in `dieonce`, and garbles a reply on `garble`.
    #[cfg(unix)]
    fn fake_verifier(dir: &Path) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let cli = dir.join("cli");
        let d = dir.display();
        let hex = output_hex();
        fs::write(
            &cli,
            format!(
                "#!/bin/sh\nset -eu\n\
                 [ \"$1 $3 $5 $#\" = \"fixed-verifier --entries --key-manifest 6\" ]\n\
                 for f in \"$4\"/*.r2fk; do n=$(basename \"$f\" .r2fk); case \"$n\" in\n\
                 {OVER}) echo \"FIXED VERIFIER SKIP $f: not listed\";;\n\
                 *) echo \"FIXED VERIFIER LOADED $n | 5 | keyed true | 0.5 s\";; esac; done\n\
                 echo 'FIXED VERIFIER READY'\n\
                 while IFS= read -r line; do case \"$line\" in\n\
                 +*) echo \"FIXED VERIFIER LOADED ${{line#+}} | 5 | keyed true | 0.1 s\";;\n\
                 *dieonce) if [ ! -e '{d}/died' ]; then touch '{d}/died'; exit 3; fi\n\
                 echo \"FIXED VERIFY ACCEPTED 40.00 ms {TIGHT} chain 0xab blake3 P entry $(cat '{d}/b3_{TIGHT}') compression 5 output {hex}\";;\n\
                 *garble) echo 'FIXED VERIFY ACCEPTED garbled';;\n\
                 '{TIGHT}\t'*|'{PAIR}\t'*) n=\"${{line%%\t*}}\"\n\
                 echo \"FIXED VERIFY ACCEPTED 40.00 ms $n chain 0xab blake3 P entry $(cat '{d}/b3_'$n) compression 5 output {hex}\";;\n\
                 *) echo 'FIXED VERIFY REFUSED x: no loaded entry';; esac; done\n"
            ),
        )
        .unwrap();
        fs::set_permissions(&cli, fs::Permissions::from_mode(0o755)).unwrap();
        cli
    }

    /// The pinned entries and the fake verifier: TIGHT loads, OVER is
    /// skipped.
    #[cfg(unix)]
    fn started(dir: &Path) -> ResidentVerifier {
        let src = dir.join("src");
        fs::create_dir(&src).unwrap();
        fs::write(src.join(format!("{TIGHT}.r2fk")), b"tight").unwrap();
        fs::write(src.join(format!("{OVER}.r2fk")), b"over").unwrap();
        fs::write(dir.join(format!("b3_{TIGHT}")), b3(b"tight")).unwrap();
        let manifest = dir.join("manifest");
        fs::write(&manifest, "").unwrap();
        let catalog = Catalog::enroll(&src, &manifest, &dir.join("run")).unwrap();
        ResidentVerifier::start(
            &fake_verifier(dir),
            Path::new("elf"),
            catalog,
            &dir.join("log"),
        )
        .unwrap()
    }

    /// Ready = what the verifier reported LOADED: a skipped entry is not
    /// ready and its pinned copy is removed.
    #[cfg(unix)]
    #[test]
    fn the_ready_set_is_what_the_verifier_loaded() {
        let dir = tempfile::tempdir().unwrap();
        let v = started(dir.path());
        assert_eq!(v.catalog().names(), [TIGHT]);
        assert_eq!(v.catalog().digest(TIGHT), Some(b3(b"tight")));
        assert!(v.catalog().digest(OVER).is_none());
        assert!(!v.catalog().entries.join(format!("{OVER}.r2fk")).exists());
        // An operator entry it would not load is named (alerted).
        assert_eq!(v.not_loaded(), [OVER]);
    }

    /// One process for every file; the accepted line must echo the posted
    /// bytes' digest, the ready entry's and the compression, or the session
    /// ends; a refusal keeps it; a verifier that dies is restarted and the
    /// same file asked again.
    #[cfg(unix)]
    #[test]
    fn the_resident_verifier_checks_the_echo_and_retries_a_dead_one() {
        let dir = tempfile::tempdir().unwrap();
        let mut v = started(dir.path());
        let t = Duration::from_secs(5);
        let pid = |v: &ResidentVerifier| v.session.as_ref().unwrap().0.id();
        let first = pid(&v);
        let a = v.verify(TIGHT, Path::new("/p/1"), "P", 5, t).unwrap();
        assert_eq!((a.ms, a.block_hash), (40, [0x11; 32]));
        assert_eq!(pid(&v), first, "one process for every file");
        // Not ready: refused before the verifier is asked.
        let e = v.verify(OVER, Path::new("/p/2"), "P", 5, t).unwrap_err();
        assert!(e.contains("no ready entry"), "{e}");
        // Other bytes than the posted ones, another compression: refused,
        // and the session ends.
        let e = v.verify(TIGHT, Path::new("/p/3"), "Q", 5, t).unwrap_err();
        assert!(e.contains("not the posted bytes"), "{e}");
        assert!(v.session.is_none());
        let e = v.verify(TIGHT, Path::new("/p/4"), "P", 6, t).unwrap_err();
        assert!(e.contains("not the file's"), "{e}");
        let e = v
            .verify(TIGHT, Path::new("/p/garble"), "P", 5, t)
            .unwrap_err();
        assert!(e.contains("no time"), "{e}");
        assert!(v.session.is_none());
        // The verifier dies on this file once: restarted, asked again.
        v.verify(TIGHT, Path::new("/p/dieonce"), "P", 5, t).unwrap();
        assert!(dir.path().join("died").exists());
        assert!(v.verify(TIGHT, Path::new("/p/\t4"), "P", 5, t).is_err());
    }

    /// A derived entry is checked on its own file under the lock: pinned
    /// (file and one manifest line, written whole), loaded, verified; READY
    /// only once that check passes. A ready name is not pinned again; a
    /// restart reloads it.
    #[cfg(unix)]
    #[test]
    fn a_derived_entry_is_ready_only_after_its_check() {
        let dir = tempfile::tempdir().unwrap();
        let mut v = started(dir.path());
        let catalog = v.catalog().clone();
        let t = Duration::from_secs(5);
        fs::write(dir.path().join(format!("b3_{PAIR}")), b3(b"derived")).unwrap();
        let q = dir.path().join("q/x.r2fk");
        let accepted = v
            .check_derived(PAIR, b"derived", Path::new("/p/5"), "P", 5, &q, t, |a| {
                assert!(v_ready_is_none(&catalog), "not ready during its check");
                assert_eq!(a.block_hash, [0x11; 32]);
                Ok(())
            })
            .unwrap()
            .unwrap();
        assert_eq!(accepted.ms, 40);
        assert_eq!(
            catalog.digest(PAIR),
            Some(b3(b"derived")),
            "shared by clones"
        );
        let text = fs::read_to_string(&catalog.manifest).unwrap();
        assert!(text.ends_with(&format!("{:x}  {PAIR}.r2fk\n", Sha256::digest(b"derived"))));
        assert!(
            !catalog.manifest.with_extension("tmp").exists(),
            "renamed over"
        );
        assert!(catalog.pin(PAIR, b"again").is_err());
        assert!(catalog.pin("../x", b"x").is_err());
        v.stop();
        v.verify(PAIR, Path::new("/p/6"), "P", 5, t).unwrap();
        assert_eq!(catalog.names(), [PAIR, TIGHT]);
    }

    fn v_ready_is_none(catalog: &Catalog) -> bool {
        catalog.digest(PAIR).is_none()
    }

    /// A derived entry whose own check fails is quarantined: not ready, its
    /// manifest line gone, its file moved out of the entries; a later
    /// restart does not load it.
    #[cfg(unix)]
    #[test]
    fn a_derived_entry_that_fails_its_check_is_quarantined() {
        let dir = tempfile::tempdir().unwrap();
        let mut v = started(dir.path());
        let catalog = v.catalog().clone();
        let before = fs::read_to_string(&catalog.manifest).unwrap();
        fs::write(dir.path().join(format!("b3_{PAIR}")), b3(b"derived")).unwrap();
        let q = dir.path().join("q/pair-7.r2fk");
        let refused = v
            .check_derived(
                PAIR,
                b"derived",
                Path::new("/p/7"),
                "P",
                5,
                &q,
                Duration::from_secs(5),
                |_| Err("the verified output names block 0x22".into()),
            )
            .unwrap()
            .unwrap_err();
        assert!(refused.contains("0x22"), "{refused}");
        assert!(catalog.digest(PAIR).is_none());
        assert_eq!(fs::read_to_string(&catalog.manifest).unwrap(), before);
        assert!(!catalog.entries.join(format!("{PAIR}.r2fk")).exists());
        assert_eq!(fs::read(&q).unwrap(), b"derived");
        v.stop();
        v.verify(TIGHT, Path::new("/p/8"), "P", 5, Duration::from_secs(5))
            .unwrap();
        assert_eq!(catalog.names(), [TIGHT]);
    }

    #[test]
    fn reads_the_verifier_lines() {
        let hex = output_hex();
        let expected = Expected {
            proof_blake3: "aa".into(),
            entry_blake3: "bb".into(),
            compression: 6,
        };
        let line = format!(
            "FIXED VERIFY ACCEPTED 43.21 ms n chain 0xab blake3 aa entry bb compression 6 output {hex}"
        );
        let a = accepted_line(&line, "n", &expected).unwrap();
        assert_eq!(
            (a.ms, a.block_hash, a.chain_config_hash.as_str()),
            (43, [0x11; 32], "0xab")
        );
        assert!(matches!(
            accepted_line(&line, "m", &expected),
            Err(Reply::Garbled(_))
        ));
        for (from, to) in [(" aa ", " ab "), (" bb ", " bc "), (" 6 ", " 5 ")] {
            let changed = line.replacen(from, to, 1);
            assert!(matches!(
                accepted_line(&changed, "n", &expected),
                Err(Reply::Garbled(_))
            ));
        }
        assert!(matches!(
            accepted_line("FIXED VERIFY REFUSED n: bad", "n", &expected),
            Err(Reply::Refused(_))
        ));
    }
}
