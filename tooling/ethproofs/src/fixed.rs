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
    fn set_loaded(&self, loaded: &BTreeSet<String>) -> Result<(), String> {
        let mut ready = BTreeMap::new();
        for name in loaded {
            let bytes = read_capped(&self.path(name), MAX_ENTRY_BYTES)?;
            ready.insert(name.clone(), blake3::hash(&bytes).to_hex().to_string());
        }
        for path in fs::read_dir(&self.entries)
            .map_err(|e| format!("cannot read {}: {e}", self.entries.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
        {
            let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
            if !ready.contains_key(stem) {
                eprintln!("FIXED ENTRY NOT LOADED {}: removed", path.display());
                remove_pinned(&path)?;
            }
        }
        *self.lock() = ready;
        Ok(())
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
        let sha = format!("{:x}", Sha256::digest(bytes));
        fs::OpenOptions::new()
            .append(true)
            .open(&self.manifest)
            .and_then(|mut m| writeln!(m, "{sha}  {name}.r2fk"))
            .map_err(|e| format!("cannot append to {}: {e}", self.manifest.display()))?;
        Ok(blake3::hash(bytes).to_hex().to_string())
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
}

impl ResidentVerifier {
    pub fn start(cli: &Path, elf: &Path, catalog: Catalog, log: &Path) -> Result<Self, String> {
        let mut verifier = Self {
            cli: cli.to_owned(),
            elf: elf.to_owned(),
            catalog,
            log: log.to_owned(),
            session: None,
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
        if let Err(why) = ready.and_then(|()| self.catalog.set_loaded(&loaded)) {
            self.stop();
            return Err(why);
        }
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

    /// Load the entry `name`, pinned since the start (`+<name>`), whose bytes
    /// hash to `digest`; READY once LOADED.
    pub fn load(&mut self, name: &str, digest: &str, timeout: Duration) -> Result<(), String> {
        catalog_name(name).ok_or_else(|| format!("{name:?} is not a catalog name"))?;
        if self.session.is_none() {
            // A new session loads every pinned entry, this one among them.
            self.restart()?;
        } else {
            let line = self.ask_retry(&format!("+{name}"), timeout)?;
            if !line.starts_with(&format!("FIXED VERIFIER LOADED {name} ")) {
                return Err(format!("the fixed verifier did not load {name}: {line}"));
            }
            self.catalog
                .lock()
                .insert(name.to_owned(), digest.to_owned());
        }
        match self.catalog.digest(name) {
            Some(d) if d == digest => Ok(()),
            Some(_) => Err(format!("the loaded entry {name} is not the derived one")),
            None => Err(format!("the fixed verifier did not load {name}")),
        }
    }
}

/// Where a missing entry is derived: an ssh destination (`[user@]host`, or
/// `ssh://[user@]host[:port]`) that is neither the coordinator nor a worker,
/// and the path of a cuda-less `cli` there of the verifier's build (the
/// entry's chain-code stamp names its features). The derivation is the
/// verifier's own: `cli fixed-key` from the trusted ELF and the file's
/// statement.
#[derive(Clone, Debug)]
pub struct DeriveHost {
    pub host: String,
    pub cli: String,
    /// The `ssh` and `scp` programs (stand-ins in tests).
    pub ssh: PathBuf,
    pub scp: PathBuf,
}

impl DeriveHost {
    pub fn new(host: String, cli: String) -> Self {
        Self {
            host,
            cli,
            ssh: "ssh".into(),
            scp: "scp".into(),
        }
    }

    fn ssh(&self) -> Command {
        let mut c = Command::new(&self.ssh);
        c.args(["-o", "BatchMode=yes", "-o", "ConnectTimeout=20"])
            .arg(&self.host);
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

    fn run(mut command: Command, what: &str, log: &Path) -> Result<String, String> {
        let out = without_secrets(&mut command)
            .stdin(Stdio::null())
            .output()
            .map_err(|e| format!("{what}: {e}"))?;
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        if let Ok(mut f) = fs::OpenOptions::new().create(true).append(true).open(log) {
            let _ = writeln!(f, "== {what}\n{text}");
        }
        if out.status.success() {
            Ok(String::from_utf8_lossy(&out.stdout).into_owned())
        } else {
            Err(format!(
                "{what} failed ({}); see {}",
                out.status,
                log.display()
            ))
        }
    }

    /// Derive the entry `name` of the fixed file `proof` (block `block`) on
    /// the derive host: the ELF and the file go to a fresh directory there,
    /// `cli fixed-key` builds the entry, which comes back as bytes; the
    /// directory is removed. The built entry must carry `name`.
    pub fn derive(
        &self,
        elf: &Path,
        proof: &Path,
        block: u64,
        name: &str,
        log: &Path,
    ) -> Result<Vec<u8>, String> {
        let mut mk = self.ssh();
        mk.args(["mktemp", "-d", "/tmp/ethproofs-derive.XXXXXX"]);
        let dir = Self::run(mk, "derive: mktemp", log)?.trim().to_owned();
        if !dir.starts_with("/tmp/ethproofs-derive.") || dir.contains(char::is_whitespace) {
            return Err(format!("derive: unexpected directory {dir:?}"));
        }
        let result = (|| {
            let (port, target) = self.scp_target(&format!("{dir}/"));
            let mut up = Command::new(&self.scp);
            up.args(["-q", "-o", "BatchMode=yes"])
                .args(&port)
                .arg(elf)
                .arg(proof)
                .arg(&target);
            Self::run(up, "derive: upload", log)?;
            let elf_name = elf.file_name().and_then(|n| n.to_str()).ok_or("ELF name")?;
            let proof_name = proof
                .file_name()
                .and_then(|n| n.to_str())
                .ok_or("proof name")?;
            let mut build = self.ssh();
            build.arg(format!(
                "{} fixed-key {dir}/{elf_name} --proof {dir}/{proof_name} --block {block} -o {dir}/entry.r2fk",
                self.cli
            ));
            let built = Self::run(build, "derive: fixed-key", log)?;
            if !built.contains(&format!("| entry {name} |")) {
                return Err(format!(
                    "derive: the built entry is not {name}: {}",
                    built.trim()
                ));
            }
            let (port, target) = self.scp_target(&format!("{dir}/entry.r2fk"));
            let local = log.with_extension("r2fk");
            let mut down = Command::new(&self.scp);
            down.args(["-q", "-o", "BatchMode=yes"])
                .args(&port)
                .arg(&target)
                .arg(&local);
            Self::run(down, "derive: download", log)?;
            read_capped(&local, MAX_ENTRY_BYTES)
        })();
        let mut rm = self.ssh();
        rm.args(["rm", "-rf", &dir]);
        let _ = Self::run(rm, "derive: clean", log);
        result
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

    /// A derived entry: pinned (file and manifest line), ready only once the
    /// verifier loads it; a ready name is not pinned again.
    #[cfg(unix)]
    #[test]
    fn a_derived_entry_is_ready_once_loaded() {
        let dir = tempfile::tempdir().unwrap();
        let mut v = started(dir.path());
        let catalog = v.catalog().clone();
        let digest = catalog.pin(PAIR, b"derived").unwrap();
        assert_eq!(digest, b3(b"derived"));
        assert!(catalog.digest(PAIR).is_none(), "pinned is not ready");
        let text = fs::read_to_string(&catalog.manifest).unwrap();
        assert!(text.contains(&format!("{:x}  {PAIR}.r2fk", Sha256::digest(b"derived"))));
        fs::write(dir.path().join(format!("b3_{PAIR}")), &digest).unwrap();
        v.load(PAIR, &digest, Duration::from_secs(5)).unwrap();
        assert_eq!(
            catalog.digest(PAIR),
            Some(digest.clone()),
            "shared by clones"
        );
        v.verify(PAIR, Path::new("/p/5"), "P", 5, Duration::from_secs(5))
            .unwrap();
        assert!(catalog.pin(PAIR, b"again").is_err());
        assert!(catalog.pin("../x", b"x").is_err());
        // A restart reloads the pinned set, the derived entry among them.
        v.stop();
        v.verify(PAIR, Path::new("/p/6"), "P", 5, Duration::from_secs(5))
            .unwrap();
        assert_eq!(catalog.names(), [PAIR, TIGHT]);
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
