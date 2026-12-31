//! A package's two files for two cards at the only posture whose packages hold them: a proof made on two
//! cards verified, and what a coordinator, a worker and a verifier refuse of files that are not the
//! package's own, before anything is proved or derived.

use super::*;
use cluster_levels::{DERIVATIONS, JOINS_DERIVED, WList};
use std::sync::atomic::Ordering::SeqCst;

const CASE: &str = "TWO_CARD_CASE";
const DIR: &str = "TWO_CARD_DIR";
const NOT_NAMED: &str = "is not the one the pinned range tier file names";
/// A program of 64 instructions with no output (`executor/programs/asm/all_instructions_64.s`), and the proof
/// of its run cut in two ([`make_the_proof`]).
const ELF: &[u8] = include_bytes!("testdata/two-cards-program.elf");
const PROOF: &[u8] = include_bytes!("testdata/two-cards-levels.wproof");

fn test_name(test: &str) -> String {
    format!("lfm::program_key::two_card_tests::{test}")
}

/// Runs `test` once for each of `cases`, each in a process of its own; in it, the case.
fn case_of(test: &str, cases: &[&str]) -> Option<String> {
    if let Ok(case) = std::env::var(CASE) {
        return Some(case);
    }
    for case in cases {
        bound_files::alone(&test_name(test), &[(CASE, case.as_ref())]);
    }
    None
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("two-cards-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The package of [`ELF`] at `dir`.
fn made(dir: &Path) -> PathBuf {
    let new = NewProgram {
        elf: ELF,
        app: App::Raw,
        output_len: Some(0),
        compression: ProofCompression::Four,
        inputs: &[],
        tiers: None,
        shared: None,
    };
    let package = dir.join("guest.pkg");
    create(&VmKey::of_this_build(None).unwrap(), &new, &package).expect("made");
    package
}

/// The package `made` again at `package`, with `list` and `pairs` for two cards and a key that pins `pairs`.
pub(super) fn with_files(made: &Path, package: &Path, list: Option<&[u8]>, pairs: &[u8]) {
    let files = package.join("files");
    std::fs::create_dir_all(&files).unwrap();
    for file in std::fs::read_dir(made.join("files")).unwrap().flatten() {
        std::fs::copy(file.path(), files.join(file.file_name())).unwrap();
    }
    std::fs::copy(made.join("guest.elf"), package.join("guest.elf")).unwrap();
    std::fs::remove_file(files.join(NAMES[W_LIST])).unwrap();
    if let Some(list) = list {
        std::fs::write(files.join(NAMES[W_LIST]), list).unwrap();
    }
    std::fs::write(files.join(NAMES[RANGE_TIERS]), pairs).unwrap();
    let mut key = ProgramKey::from_bytes(&read(&made.join("program.key")).unwrap()).unwrap();
    key.key = key.key.with_designb_range_tiers(TierFile::digest(pairs));
    std::fs::write(package.join("program.key"), key.to_bytes()).unwrap();
}

fn vms() -> ladder::TwoCardBytes {
    ladder::two_card_files().unwrap().expect("this build's")
}

/// The VM's list without its last size: a valid list, and not the one the VM's pair file names.
fn another_list() -> WList {
    let mut entries = WList::from_bytes(vms().list).unwrap().entries().to_vec();
    entries.pop();
    WList::new(entries).unwrap()
}

/// The VM's pair file without its last pair, for the list `list`.
fn another_pair_file(list: &WList) -> Vec<u8> {
    let (three, bits) = (
        ProofCompression::Three,
        cluster_levels::WPlanBits::of_format(),
    );
    let rule = cluster_levels::w_rule(three.stop(), three.last(), 2, &list.digest(), &bits);
    let mut entries = TierFile::from_bytes(vms().pairs).unwrap().entries;
    entries.pop();
    TierFile::new_at(2, rule, entries).unwrap().to_bytes()
}

/// ★ A proof made on two cards verifies under its package, with no join program made, and with a byte changed
/// it does not. A package whose list is another valid one, or is gone, is refused before anything is derived.
#[test]
fn a_two_card_proof_verifies_under_its_package() {
    let cases = ["its own files", "another list", "no list"];
    let test = "a_two_card_proof_verifies_under_its_package";
    let Some(case) = case_of(test, &cases) else {
        return;
    };
    let dir = scratch("verify");
    let mut package = made(&dir);
    let list = match case.as_str() {
        "another list" => Some(Some(another_list().to_bytes())),
        "no list" => Some(None),
        _ => None,
    };
    if let Some(list) = &list {
        let other = dir.join("other.pkg");
        with_files(&package, &other, list.as_deref(), vms().pairs);
        package = other;
    }
    let verifier = Verifier::bind(&package).expect("bound");
    let derived = || DERIVATIONS.with(std::cell::Cell::get);
    assert!(BlockLevelsFile::is_range_published(PROOF));
    let verdict = verifier.verify(PROOF);
    if list.is_some() {
        let e = verdict.unwrap_err();
        assert!(e.contains(NOT_NAMED), "{e}");
        assert_eq!(derived(), 0, "refused before a leaf is derived");
    } else {
        verdict.expect("verified");
        assert_eq!(derived(), 1);
        for at in (10..PROOF.len()).step_by(PROOF.len() / 10) {
            let mut other = PROOF.to_vec();
            other[at] ^= 1;
            assert!(verifier.verify(&other).is_err(), "byte {at}");
        }
        assert_eq!(JOINS_DERIVED.load(SeqCst), 0);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Two free addresses of this machine, as a topology of `workers` workers.
#[cfg(feature = "parallel")]
fn topology(dir: &Path, workers: u8) -> PathBuf {
    let free = || std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let ports: Vec<_> = (0..=workers).map(|_| free()).collect();
    let mut text = "windows auto\n".to_string();
    for (k, port) in ports.iter().enumerate() {
        let address = port.local_addr().unwrap();
        text += &match k {
            0 => format!("coordinator {address}\n"),
            k => format!("worker {address} 0 {k:064x}\n"),
        };
    }
    let path = dir.join("topology");
    std::fs::write(&path, text).unwrap();
    path
}

/// ★ A coordinator and a worker start with the list the pair file names, and with the number of machines it is
/// for: with another list, with none and with three machines each is refused, by name. A prover on one card,
/// which reads no list, is bound all the same.
#[cfg(feature = "parallel")]
#[test]
fn a_cluster_starts_only_with_its_packages_files() {
    use crate::cluster_runner::{ResidentCoordinator, resident_package_worker};
    let cases = ["another list", "no list", "three machines", "its own files"];
    let test = "a_cluster_starts_only_with_its_packages_files";
    let Some(case) = case_of(test, &cases) else {
        return;
    };
    let dir = scratch("start");
    let mut package = made(&dir);
    let list = match case.as_str() {
        "another list" => Some(another_list().to_bytes()),
        "no list" => None,
        _ => Some(vms().list.to_vec()),
    };
    if list.as_deref() != Some(vms().list) {
        let other = dir.join("other.pkg");
        with_files(&package, &other, list.as_deref(), vms().pairs);
        package = other;
    }
    let word = match case.as_str() {
        "three machines" => Some("machine"),
        "its own files" => None,
        _ => Some(NOT_NAMED),
    };
    let topology = topology(&dir, if word == Some("machine") { 2 } else { 1 });
    let prover = Prover::bind(&package).expect("one card proves without the list");
    let started = ResidentCoordinator::of_package(&topology, prover, "");
    let Some(word) = word else {
        started.expect("a coordinator that is ready");
        std::fs::remove_dir_all(&dir).unwrap();
        return;
    };
    let coordinator = started.err().expect("refused").to_string();
    // One that is not refused serves until it is stopped.
    let (done, worker) = std::sync::mpsc::channel();
    let at = package.clone();
    std::thread::spawn(move || {
        let ended = resident_package_worker(&topology, 0, &at, None);
        done.send(ended.map_err(|e| e.to_string()))
    });
    let worker = worker.recv_timeout(std::time::Duration::from_secs(60));
    let worker = worker.expect("a worker that is not refused").unwrap_err();
    for e in [coordinator, worker] {
        assert!(e.contains(word), "{case}: {e}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// ★ A worker of the same program whose package has another pair file, or another list with the pair file of
/// that list, is refused when it connects, by the name of what differs. No proof is written.
#[cfg(feature = "parallel")]
#[test]
fn a_worker_with_another_packages_files_is_refused_by_name() {
    use crate::cluster_runner::{ResidentCoordinator, resident_package_worker};
    let test = "a_worker_with_another_packages_files_is_refused_by_name";
    if let Ok(role) = std::env::var(CASE) {
        let dir = PathBuf::from(std::env::var(DIR).unwrap());
        let topology = dir.join("topology");
        if let Some(package) = role.strip_prefix("worker ") {
            resident_package_worker(&topology, 0, &dir.join(package), None).unwrap();
            return;
        }
        let prover = Prover::bind(&dir.join("guest.pkg")).expect("bound");
        let mut coordinator = ResidentCoordinator::of_package(&topology, prover, "").unwrap();
        let output = dir.join("proof");
        let e = coordinator.prove_unchecked_to(&[], &output).unwrap_err();
        let e = e.to_string();
        println!("{role}: {e}");
        assert!(e.contains("release files differ"), "{e}");
        for (file, differs) in [(RANGE_TIERS, true), (W_LIST, role.contains("list"))] {
            assert_eq!(e.contains(FILES[file].1), differs, "{e}");
        }
        assert!(!output.exists());
        return;
    }
    let dir = scratch("connect");
    let package = made(&dir);
    topology(&dir, 1);
    let (own, other) = (WList::from_bytes(vms().list).unwrap(), another_list());
    for (name, list) in [("pairs.pkg", own), ("list.pkg", other)] {
        let pairs = another_pair_file(&list);
        with_files(&package, &dir.join(name), Some(&list.to_bytes()), &pairs);
        let vars = |role| [(CASE, role), (DIR, dir.as_os_str())];
        let (worker, coordinator) = (format!("worker {name}"), format!("coordinator, {name}"));
        let name = test_name(test);
        let mut worker = bound_files::child(&name, &vars(worker.as_ref()))
            .spawn()
            .unwrap();
        let vars = vars(coordinator.as_ref());
        let run = std::panic::catch_unwind(|| bound_files::alone(&name, &vars));
        worker.kill().unwrap();
        worker.wait().unwrap();
        run.unwrap();
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Makes [`PROOF`] on a card, at `TWO_CARD_DIR`: the run of [`ELF`] cut in two, both halves in one process.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "card: makes the stored proof"]
fn make_the_proof() {
    if !bound_files::alone(&test_name("make_the_proof"), &[]) {
        return;
    }
    let dir = scratch("make");
    let prover = Prover::bind(&made(&dir)).expect("bound");
    let level = prover.cluster_compressions().unwrap().ranges;
    let mut options = crate::block_whir::BlockOptions::production();
    options.window_log2 = Some(2);
    options.max_rows.cpu = 8;
    let made = cluster_levels::prove_range_compression_reference_unchecked(
        prover.elf(),
        &[],
        &options,
        &[2],
        level,
    );
    let proof = made.expect("proved").to_archive_bytes().unwrap();
    assert!(BlockLevelsFile::is_range_published(&proof));
    let to = PathBuf::from(std::env::var(DIR).expect("a directory"));
    write(&to.join("two-cards-levels.wproof"), &proof).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
}
