//! Route 2's fixed chain: the enrolled entries this run may prove and publish
//! under, and the resident verifier that keeps them loaded.
//!
//! An entry is enrolled for the run only when its sha256 is in the key
//! manifest (a set of digests, `sha256sum` output: lane 125's format, the
//! same file `cli verify --key-manifest` reads). Listed entries are copied
//! into the run's directory, read-only; the prover sees only that copy, so a
//! block whose entry is unlisted or altered proves on the ordinary chain.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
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

/// The manifest's digests. Every line that is not blank and not a `#`
/// comment is `<64 hex digits><whitespace><name>`; anything else refuses the
/// whole manifest. Names are advisory.
pub fn manifest_digests(text: &str) -> Result<BTreeSet<String>, String> {
    let mut digests = BTreeSet::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (digest, name) = line
            .split_once(char::is_whitespace)
            .ok_or_else(|| format!("key manifest: a line with no name: {line:?}"))?;
        if digest.len() != 64
            || !digest.bytes().all(|b| b.is_ascii_hexdigit())
            || name.trim().is_empty()
        {
            return Err(format!("key manifest: not a sha256sum line: {line:?}"));
        }
        digests.insert(digest.to_ascii_lowercase());
    }
    Ok(digests)
}

/// The run's enrolled entries: a pinned directory of listed entries and a
/// pinned copy of the manifest.
#[derive(Clone, Debug)]
pub struct Catalog {
    /// `<name>.r2fk` each, every one listed in the manifest.
    pub entries: PathBuf,
    /// The manifest, passed to every fixed verify.
    pub manifest: PathBuf,
    /// The BLAKE3 of each enrolled entry's bytes, by catalog name.
    pub blake3: BTreeMap<String, String>,
}

impl Catalog {
    /// Copy every entry of `dir` whose sha256 `manifest` lists into
    /// `run_dir/fixed-entries`; an unlisted entry is left out with a line on
    /// stderr (its blocks prove on the ordinary chain).
    pub fn enroll(dir: &Path, manifest: &Path, run_dir: &Path) -> Result<Self, String> {
        let text = String::from_utf8(read_capped(manifest, MAX_MANIFEST_BYTES)?)
            .map_err(|_| format!("the key manifest {} is not UTF-8", manifest.display()))?;
        let digests = manifest_digests(&text)?;
        let entries = run_dir.join("fixed-entries");
        fs::create_dir_all(&entries)
            .map_err(|e| format!("cannot create {}: {e}", entries.display()))?;
        let pinned_manifest = run_dir.join("fixed-manifest.sha256");
        fs::write(&pinned_manifest, &text)
            .map_err(|e| format!("cannot write {}: {e}", pinned_manifest.display()))?;
        let mut names: Vec<PathBuf> = fs::read_dir(dir)
            .map_err(|e| format!("cannot read {}: {e}", dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "r2fk"))
            .collect();
        names.sort();
        let mut blake3 = BTreeMap::new();
        for path in names {
            let name = path
                .file_stem()
                .and_then(|s| s.to_str())
                .filter(|s| parse::fixed_entry(&format!("Fixed entry: {s}")).is_some())
                .map(str::to_owned);
            let Some(name) = name else {
                eprintln!("FIXED ENTRY SKIP {}: not a catalog name", path.display());
                continue;
            };
            let bytes = match read_capped(&path, MAX_ENTRY_BYTES) {
                Ok(bytes) => bytes,
                Err(why) => {
                    eprintln!("FIXED ENTRY SKIP {why}");
                    continue;
                }
            };
            let sha = format!("{:x}", Sha256::digest(&bytes));
            if !digests.contains(&sha) {
                eprintln!(
                    "FIXED ENTRY SKIP {}: sha256 {sha} is not in the key manifest",
                    path.display()
                );
                continue;
            }
            let pinned = entries.join(format!("{name}.r2fk"));
            fs::write(&pinned, &bytes)
                .and_then(|()| {
                    let mut p = fs::metadata(&pinned)?.permissions();
                    p.set_readonly(true);
                    fs::set_permissions(&pinned, p)
                })
                .map_err(|e| format!("cannot pin {}: {e}", pinned.display()))?;
            blake3.insert(name, blake3::hash(&bytes).to_hex().to_string());
        }
        eprintln!(
            "Fixed entries enrolled: {} ({})",
            blake3.len(),
            blake3.keys().cloned().collect::<Vec<_>>().join(", ")
        );
        Ok(Self {
            entries,
            manifest: pinned_manifest,
            blake3,
        })
    }
}

/// What the fixed verifier accepted.
#[derive(Debug)]
pub struct Accepted {
    pub chain_config_hash: String,
    pub block_hash: BlockHash,
    pub ms: u64,
}

/// One `FIXED VERIFY ACCEPTED <ms> ms <name> chain <hash> output <hex>` line.
pub fn accepted_line(line: &str, name: &str) -> Result<Accepted, String> {
    if let Some(why) = line.strip_prefix("FIXED VERIFY REFUSED ") {
        return Err(format!("refused: {why}"));
    }
    let rest = line
        .strip_prefix("FIXED VERIFY ACCEPTED ")
        .ok_or_else(|| format!("unexpected verifier line: {line}"))?;
    let (ms, rest) = rest.split_once(" ms ").ok_or("no time")?;
    let (got, rest) = rest.split_once(" chain ").ok_or("no chain")?;
    if got != name {
        return Err(format!("verified under {got}, not {name}"));
    }
    let (chain, output) = rest.split_once(" output ").ok_or("no output")?;
    let block_hash =
        parse::verified_hash(&format!("Output: {output}")).ok_or("no 192-byte output")?;
    Ok(Accepted {
        chain_config_hash: chain.to_owned(),
        block_hash,
        ms: ms.parse::<f64>().map_or(0, |ms| ms.round() as u64),
    })
}

/// `cli fixed-verifier`: every enrolled entry loaded once, one stdin line
/// per file. Restarted after any failure of the conversation.
pub struct ResidentVerifier {
    cli: PathBuf,
    elf: PathBuf,
    catalog: Catalog,
    chain_config_hash: String,
    log: PathBuf,
    session: Option<(Child, ChildStdin, Receiver<String>)>,
}

impl ResidentVerifier {
    pub fn start(
        cli: &Path,
        elf: &Path,
        catalog: Catalog,
        chain_config_hash: &str,
        log: &Path,
    ) -> Result<Self, String> {
        let mut verifier = Self {
            cli: cli.to_owned(),
            elf: elf.to_owned(),
            catalog,
            chain_config_hash: chain_config_hash.to_owned(),
            log: log.to_owned(),
            session: None,
        };
        verifier.restart()?;
        Ok(verifier)
    }

    fn restart(&mut self) -> Result<(), String> {
        if let Some((mut child, _, _)) = self.session.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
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
            .args(["--chain-config-hash", &self.chain_config_hash])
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
        // Every entry loads before the first block (about 0.5 s each).
        let start = Instant::now();
        loop {
            let line = rx
                .recv_timeout(Duration::from_secs(600))
                .map_err(|_| "the fixed verifier did not get ready".to_string())?;
            if line.starts_with("FIXED VERIFIER READY") {
                eprintln!("{line} in {:.1} s", start.elapsed().as_secs_f64());
                break;
            }
            if line.starts_with("FIXED VERIFIER SKIP") {
                eprintln!("{line}");
            }
        }
        self.session = Some((child, stdin, rx));
        Ok(())
    }

    /// Verify `proof` under the entry `name`.
    pub fn verify(
        &mut self,
        name: &str,
        proof: &Path,
        timeout: Duration,
    ) -> Result<Accepted, String> {
        let path = proof
            .to_str()
            .filter(|p| !p.contains(['\n', '\r', '\t']))
            .ok_or("fixed proof paths must be UTF-8 without tabs or line breaks")?;
        if self.session.is_none() {
            self.restart()?;
        }
        let (_, stdin, rx) = self.session.as_mut().unwrap();
        let reply = writeln!(stdin, "{name}\t{path}")
            .and_then(|()| stdin.flush())
            .map_err(|e| format!("cannot reach the fixed verifier: {e}"))
            .and_then(|()| {
                rx.recv_timeout(timeout)
                    .map_err(|_| "the fixed verifier did not answer".to_string())
            });
        match reply {
            Ok(line) => accepted_line(&line, name),
            Err(why) => {
                // The conversation is lost: the next block starts a new one.
                if let Some((mut child, _, _)) = self.session.take() {
                    let _ = child.kill();
                    let _ = child.wait();
                }
                Err(why)
            }
        }
    }

    pub fn catalog(&self) -> &Catalog {
        &self.catalog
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

    #[test]
    fn the_manifest_is_a_set_of_digests() {
        let a = "a".repeat(64);
        let b = "B".repeat(64);
        let text = format!("# header\n\n{a}  4-3-0-0-3-1-tight.r2fk\n{b} any name\n");
        let set = manifest_digests(&text).unwrap();
        assert!(set.contains(&a) && set.contains(&"b".repeat(64)));
        assert!(manifest_digests(&format!("{a}")).is_err());
        assert!(manifest_digests("abc  x.r2fk").is_err());
        assert!(manifest_digests(&format!("{}  x", "g".repeat(64))).is_err());
    }

    #[test]
    fn only_listed_entries_are_enrolled() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("src");
        fs::create_dir(&src).unwrap();
        fs::write(src.join("4-3-0-0-3-1-tight.r2fk"), b"listed").unwrap();
        fs::write(src.join("1-0-0-0-2-1-overflow.r2fk"), b"unlisted").unwrap();
        fs::write(src.join("not-a-name.r2fk"), b"listed").unwrap();
        let sha = format!("{:x}", Sha256::digest(b"listed"));
        let manifest = dir.path().join("manifest");
        fs::write(&manifest, format!("{sha}  4-3-0-0-3-1-tight.r2fk\n")).unwrap();
        let run = dir.path().join("run");
        let catalog = Catalog::enroll(&src, &manifest, &run).unwrap();
        assert_eq!(
            catalog.blake3.keys().collect::<Vec<_>>(),
            ["4-3-0-0-3-1-tight"]
        );
        assert!(catalog.entries.join("4-3-0-0-3-1-tight.r2fk").exists());
        assert!(!catalog.entries.join("1-0-0-0-2-1-overflow.r2fk").exists());
        // A tampered entry (its digest not listed) is left out.
        fs::write(src.join("4-3-0-0-3-1-tight.r2fk"), b"listeD").unwrap();
        let catalog = Catalog::enroll(&src, &manifest, &dir.path().join("run2")).unwrap();
        assert!(catalog.blake3.is_empty());
    }

    /// The resident verifier against a fake `cli fixed-verifier`: it waits
    /// for READY, sends `<name>\t<path>` and reads one line a file; after
    /// the process dies, the next file starts a new one.
    #[cfg(unix)]
    #[test]
    fn the_resident_verifier_keeps_one_process_and_restarts() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let mut out = [0u8; 192];
        out[64..96].copy_from_slice(&[0x11; 32]);
        let hex: String = out.iter().map(|b| format!("{b:02x}")).collect();
        let cli = dir.path().join("cli");
        fs::write(
            &cli,
            format!(
                "#!/bin/sh\nset -eu\n[ \"$1 $3 $5 $7 $8\" = \"fixed-verifier --entries --key-manifest --chain-config-hash 0xab\" ]\n\
                 echo 'FIXED VERIFIER LOADED n | c5 | keyed true | 0.5 s'\necho 'FIXED VERIFIER READY 1 entries'\n\
                 while IFS= read -r line; do case \"$line\" in\n\
                 *die) exit 3;;\n\
                 n'\t'*) echo \"FIXED VERIFY ACCEPTED 40.00 ms n chain 0xab output {hex}\";;\n\
                 *) echo \"FIXED VERIFY REFUSED x: no loaded entry\";; esac; done\n"
            ),
        )
        .unwrap();
        fs::set_permissions(&cli, fs::Permissions::from_mode(0o755)).unwrap();
        let catalog = Catalog {
            entries: dir.path().to_owned(),
            manifest: dir.path().join("m"),
            blake3: BTreeMap::new(),
        };
        let mut v = ResidentVerifier::start(
            &cli,
            Path::new("elf"),
            catalog,
            "0xab",
            &dir.path().join("log"),
        )
        .unwrap();
        let t = Duration::from_secs(5);
        let pid = |v: &ResidentVerifier| v.session.as_ref().unwrap().0.id();
        let first = pid(&v);
        let a = v.verify("n", Path::new("/p/1"), t).unwrap();
        assert_eq!((a.ms, a.block_hash), (40, [0x11; 32]));
        assert!(v.verify("x", Path::new("/p/2"), t).is_err());
        assert_eq!(pid(&v), first, "one process for every file");
        assert!(v.verify("n", Path::new("/p/die"), t).is_err());
        assert!(v.session.is_none());
        assert!(v.verify("n", Path::new("/p/3"), t).is_ok());
        assert_ne!(pid(&v), first);
        assert!(v.verify("n", Path::new("/p/\t4"), t).is_err());
    }

    #[test]
    fn reads_the_verifier_lines() {
        let mut out = [0u8; 192];
        out[64..96].copy_from_slice(&[0x11; 32]);
        let hex: String = out.iter().map(|b| format!("{b:02x}")).collect();
        let line = format!("FIXED VERIFY ACCEPTED 43.21 ms n chain 0xab output {hex}");
        let a = accepted_line(&line, "n").unwrap();
        assert_eq!(
            (a.ms, a.block_hash, a.chain_config_hash.as_str()),
            (43, [0x11; 32], "0xab")
        );
        assert!(accepted_line(&line, "m").is_err());
        assert!(accepted_line("FIXED VERIFY REFUSED n: bad", "n").is_err());
    }
}
