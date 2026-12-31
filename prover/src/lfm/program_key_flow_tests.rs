//! A program package from its ELF to a verified proof, each role in a process of its own as a user
//! runs them: made, proved, verified, and imported from release files. The digest slot is held end to
//! end: what the guest hashed, the slot the proof states and the bytes the verifier hashes.

use super::*;
use crate::lfm::levels::prove_blake3_block_compression;
use crate::tables::trace_builder::estimate::counted_statement;

const NAME: &str = "lfm::program_key::flow_tests::a_package_is_made_proved_and_verified";
const ROLE: &str = "PROGRAM_KEY_ROLE";
const DIR: &str = "PROGRAM_KEY_DIR";
/// Its last byte is not zero, so a zero added and a byte cut are both other outputs.
const INPUT: &[u8] = b"an output that is not a whole number of words long";

fn guest() -> Vec<u8> {
    crate::lfm::output_slot::tests::digest_guest()
}

/// The parent runs one child a role, in the order a user would; each child checks its own part.
#[test]
fn a_package_is_made_proved_and_verified() {
    if let Ok(role) = std::env::var(ROLE) {
        let dir = PathBuf::from(std::env::var(DIR).unwrap());
        return match role.as_str() {
            "make" => make(&dir),
            "make shared" => make_shared(&dir),
            "prove shared" => prove(&dir),
            "verify shared" => verify(&dir, "shared.pkg"),
            "verify" => verify(&dir, "guest.pkg"),
            "verify without the two-card files" => verify_without_two_cards(&dir, None),
            "verify without the two-card list" => verify_without_two_cards(&dir, Some(PAIRS)),
            "import" => import_it(&dir),
            "import a library that does not fit" => import_unfit(&dir),
            "verify the import" => verify(&dir, "imported.pkg"),
            "verify a wrong length" => verify_a_wrong_length(&dir),
            "recorded files" => recorded_files(&dir.join("recorded")),
            "recorded bundle" => recorded_bundle(&dir.join("recorded"), &dir.join("proof")),
            "recorded prove" => prove_recorded(&dir.join("recorded")),
            "recorded verify" => verify_in_batches(&dir.join("recorded")),
            "recorded misfit" => verify_a_misfit_in_batches(&dir.join("recorded"), MISFIT),
            "recorded misfit of level 1" => {
                verify_a_misfit_in_batches(&dir.join("recorded"), MISFIT_OF_LEVEL_1)
            }
            "prove what the files lack" => prove_uncovered(&dir),
            "verify what the files lack" => verify_uncovered(&dir),
            other => panic!("no role {other}"),
        };
    }
    let dir = std::env::temp_dir().join(format!("program-key-flow-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let files = dir.join("guest.pkg/files");
    let mut named = [MACROS, BUNDLE, ROM, TIERS].map(|f| (FILES[f].1, files.join(NAMES[f])));
    named[2].1 = dir.join("rom-link");
    let recorded =
        [MACROS, ROM, TIERS, BUNDLE].map(|f| (FILES[f].1, dir.join("recorded").join(NAMES[f])));
    for role in [
        "make",
        "make shared",
        "prove shared",
        "verify shared",
        "verify",
        "verify without the two-card files",
        "verify without the two-card list",
        "import a library that does not fit",
        "import",
        "verify the import",
        "verify a wrong length",
        "prove what the files lack",
        "verify what the files lack",
        "recorded files",
        "recorded bundle",
        "recorded prove",
        "recorded verify",
        "recorded misfit",
        "recorded misfit of level 1",
    ] {
        let mut vars = vec![
            (ROLE, role.as_ref()),
            (DIR, dir.as_os_str()),
            ("DEFAULT_BLOCK_CHILD", "1".as_ref()),
        ];
        if role == "import" {
            vars.extend(named.iter().map(|(env, path)| (*env, path.as_os_str())));
        }
        let given = match role {
            "recorded bundle" => 3,
            "recorded prove" | "recorded verify" => 4,
            "recorded misfit" | "recorded misfit of level 1" => 3,
            _ => 0,
        };
        let given = recorded[..given].iter();
        vars.extend(given.map(|(env, path)| (*env, path.as_os_str())));
        let misfit = match role {
            "recorded misfit" => Some(MISFIT),
            "recorded misfit of level 1" => Some(MISFIT_OF_LEVEL_1),
            _ => None,
        };
        let misfit = misfit.map(|f| dir.join("recorded").join(f));
        if let Some(misfit) = &misfit {
            vars.push((FILES[BUNDLE].1, misfit.as_os_str()));
        }
        let library = dir.join("library");
        if role == "import a library that does not fit" {
            let plan = host::tests::plan_with_macro_groups(&guest());
            std::fs::write(&library, sched2::macros_of(&plan).0).unwrap();
            // The release's ROM and tier file, and this library in place of its own.
            vars.extend(
                named[2..]
                    .iter()
                    .map(|(env, path)| (*env, path.as_os_str())),
            );
            vars.push((FILES[MACROS].1, library.as_os_str()));
        }
        let t = std::time::Instant::now();
        assert!(!bound_files::alone(NAME, &vars), "the parent");
        println!("PROGRAM KEY FLOW {role}: {:.1}s", t.elapsed().as_secs_f64());
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

fn make(dir: &Path) {
    let new = NewProgram {
        elf: &guest(),
        app: App::Digest,
        output_len: None,
        compression: ProofCompression::Four,
        inputs: &[INPUT.to_vec()],
        tiers: None,
        shared: None,
    };
    let vm = VmKey::of_this_build(None).unwrap();
    let package = dir.join("guest.pkg");
    create(&vm, &new, &package).expect("made");
    #[cfg(unix)]
    std::os::unix::fs::symlink("guest.pkg/files/rom.bin", dir.join("rom-link")).unwrap();

    // What is refused before any work: a place taken, another VM's key, and a tier file that covers
    // nothing.
    let elsewhere = dir.join("other.pkg");
    let e = create(&vm, &new, &package).err().unwrap();
    assert!(e.contains("already exists"), "{e}");
    let stale = VmKey {
        rom: [7; 32],
        ..vm.clone()
    };
    let e = create(&stale, &new, &elsewhere).err().unwrap();
    assert!(e.contains("its ROM is"), "{e}");
    let file = read(&package.join("files/one-card.tiers")).unwrap();
    let rule = TierFile::from_bytes(&file).unwrap().rule;
    let none = TierFile::new(rule, Vec::new()).unwrap().to_bytes();
    let with = |tiers: &[u8], app, output_len| {
        let new = NewProgram {
            app,
            output_len,
            tiers: Some(tiers),
            inputs: &[],
            ..new
        };
        create(&vm, &new, &elsewhere).err().unwrap()
    };
    let e = with(&none, App::Digest, None);
    assert!(e.contains("no entry"), "{e}");
    // The file serves a program with another output.
    let raw = NewProgram {
        app: App::Raw,
        output_len: Some(32),
        tiers: Some(&file),
        inputs: &[],
        ..new
    };
    create(&vm, &raw, &elsewhere).expect("one tier file for every output");
    let same = read(&elsewhere.join("files/one-card.tiers")).unwrap();
    assert_eq!(same, file);
    std::fs::remove_dir_all(&elsewhere).unwrap();
    let left = std::fs::read_dir(dir).unwrap().count();
    assert_eq!(left, 2, "the package and the link alone");
}

/// A package over a ROM shared by programs, which lacks three bodies of the run, and a copy whose file
/// of own bodies holds none of the three, pinned again by its key: no file holds what the run needs, as
/// when a block has leaves of a form that neither the ROM's statements nor the package's runs had.
fn make_shared(dir: &Path) {
    let (shared, all, own) = tests::shared_but_three(&guest(), INPUT);
    let new = NewProgram {
        elf: &guest(),
        app: App::Digest,
        output_len: None,
        compression: ProofCompression::Four,
        inputs: &[INPUT.to_vec()],
        tiers: None,
        shared: Some(&shared),
    };
    let vm = VmKey::of_this_build(None).unwrap();
    let package = dir.join("shared.pkg");
    let made = create(&vm, &new, &package).expect("made");
    assert_eq!(made.own_bodies, 3);

    let lacks = dir.join("lacks.pkg");
    std::fs::create_dir_all(lacks.join("files")).unwrap();
    std::fs::copy(package.join("guest.elf"), lacks.join("guest.elf")).unwrap();
    for file in std::fs::read_dir(package.join("files")).unwrap() {
        let file = file.unwrap();
        std::fs::copy(file.path(), lacks.join("files").join(file.file_name())).unwrap();
    }
    let none = own_file(&tests::part(&all, &[]));
    let mut key = ProgramKey::from_bytes(&read(&package.join("program.key")).unwrap()).unwrap();
    key.own_bodies = Some(host::index_pin(&none).unwrap());
    write(&lacks.join("files").join(OWN_BODIES), &none).unwrap();
    write(&lacks.join("program.key"), &key.to_bytes()).unwrap();
    let ids: String = own.iter().map(|h| format!("{h:032x}\n")).collect();
    write(&dir.join("lacking"), ids.as_bytes()).unwrap();
}

/// The program's proof under the package imported for another length of output.
fn verify_a_wrong_length(dir: &Path) {
    let proof = read(&dir.join("proof")).unwrap();
    let verifier = Verifier::bind(&dir.join("wrong-length.pkg")).expect("bound to verify");
    let e = verifier.verify(&proof).unwrap_err();
    assert!(e.contains("the proof states 48 public bytes"), "{e}");
}

/// ★ A run is proved under a package whose files lack bodies that it needs.
fn prove_uncovered(dir: &Path) {
    let prover = Prover::bind(&dir.join("lacks.pkg")).expect("bound to prove");
    let level = prover.compression();
    let run = prove_blake3_block_compression(prover.elf(), INPUT, level, true).expect("proved");
    let file = BlockLevelsFile::of_compression(&run, level).unwrap();
    let proof = file.to_published_bytes(level).unwrap();
    write(&dir.join("proof of what the files lack"), &proof).unwrap();
}

/// ★ And verified: the walk takes the three bodies it derived. So is the proof made under the package
/// that holds them. An altered output is refused as ever.
fn verify_uncovered(dir: &Path) {
    let verifier = Verifier::bind(&dir.join("lacks.pkg")).expect("bound to verify");
    let walks = || super::super::kc_bundle::GATE_WALKS.lock().unwrap();
    *walks() = Some(Default::default());
    for name in ["proof of what the files lack", "proof"] {
        let proof = read(&dir.join(name)).unwrap();
        verifier.verify_output(&proof, INPUT).expect("verified");
        let e = verifier.verify_output(&proof, b"another").unwrap_err();
        assert!(e.contains("is not the one the proof states"), "{e}");
    }
    let counted = walks().take().expect("the walks' count");
    let ids = counted.local.iter().map(|h| format!("{h:032x}\n"));
    let taken: String = ids.collect();
    let lacking = String::from_utf8(read(&dir.join("lacking")).unwrap()).unwrap();
    assert_eq!(taken, lacking, "the bodies the walks took themselves");
    // A release gate over such a proof fails: a release's ROM is to hold every body.
    let e = counted.every_template_held("a proof").unwrap_err();
    assert!(e.contains("the ROM lacks 3 templates"), "{e}");
}

/// The one proof, made under the package over a shared ROM. The other packages of the program pin the
/// same tier file, and their verifiers take it too.
fn prove(dir: &Path) {
    let package = dir.join("shared.pkg");
    let prover = Prover::bind(&package).expect("bound to prove");
    let e = Verifier::bind(&package).err().expect("one role a process");
    assert!(e.contains("in the other role"), "{e}");
    let elf = executor::elf::Elf::load(prover.elf()).unwrap();
    let output = output_slot::output_of_run(&elf, INPUT.to_vec()).expect("the output");
    assert_eq!(output, INPUT);
    let level = prover.compression();
    let run = prove_blake3_block_compression(prover.elf(), INPUT, level, true).expect("proved");
    let file = BlockLevelsFile::of_compression(&run, level).unwrap();
    prover.takes(&file.statement.public_output).expect("a slot");
    output_slot::holds(&file.statement.public_output, &output).expect("the output's slot");
    // The tier entries are built for the statement counted from a run: it is the prove's own.
    let counted = counted_statement(&elf, INPUT.to_vec()).unwrap();
    assert_eq!(format!("{counted:?}"), format!("{:?}", file.statement));
    let proof = file.to_published_bytes(level).unwrap();
    write(&dir.join("proof"), &proof).unwrap();
}

/// The VM's pair file. A package of this posture has none, nor a list.
const PAIRS: &[u8] = include_bytes!("ladder/two-cards-3.pairs");

/// A one-card proof verifies under a key that pins a pair file for two cards, whose list is not there: with
/// `pairs` in the package, or without that file either. Only a range proof reads them.
fn verify_without_two_cards(dir: &Path, pairs: Option<&[u8]>) {
    let name = match pairs {
        Some(_) => "no-list.pkg",
        None => "bare.pkg",
    };
    let (made, bare) = (dir.join("guest.pkg"), dir.join(name));
    let files = bare.join("files");
    std::fs::create_dir_all(&files).unwrap();
    for file in std::fs::read_dir(made.join("files")).unwrap().flatten() {
        std::fs::copy(file.path(), files.join(file.file_name())).unwrap();
    }
    std::fs::copy(made.join("guest.elf"), bare.join("guest.elf")).unwrap();
    if let Some(pairs) = pairs {
        write(&files.join(NAMES[RANGE_TIERS]), pairs).unwrap();
    }
    let mut key = ProgramKey::from_bytes(&read(&made.join("program.key")).unwrap()).unwrap();
    let pin = pairs.map_or([7; 32], TierFile::digest);
    key.key = key.key.with_designb_range_tiers(pin);
    write(&bare.join("program.key"), &key.to_bytes()).unwrap();
    assert_eq!(files.join(NAMES[RANGE_TIERS]).exists(), pairs.is_some());
    assert!(!files.join(NAMES[W_LIST]).exists());
    verify(dir, name);
}

/// Verifies the proof under `package`, then every output and slot that is not the proof's.
fn verify(dir: &Path, package: &str) {
    let package = dir.join(package);
    let proof = read(&dir.join("proof")).unwrap();
    let verifier = Verifier::bind(&package).expect("bound to verify");
    let again = Verifier::bind(&package).expect("the same package again");
    assert_eq!(verifier.key(), again.key());
    let of_elf = *blake3::hash(&guest()).as_bytes();
    let v = verifier.verify_output(&proof, INPUT).expect("verified");
    assert_eq!((v.key, v.program), (verifier.key(), of_elf));
    let v = again.verify_digest(&proof).expect("verified");
    assert_eq!((v.output.hash, v.output.id), ("Keccak-256", 1));

    let refused = |proof: &[u8], output: &[u8], word: &str| {
        let e = verifier.verify_output(proof, output).unwrap_err();
        assert!(e.contains(word), "{word}: {e}");
    };
    let other = "is not the one the proof states";
    refused(&proof, b"another output", other);
    refused(&proof, &[INPUT, &[0]].concat(), other);
    refused(&proof, &INPUT[..INPUT.len() - 1], other);
    refused(&proof, b"", other);
    // The slot in the proof file: another version, another hash, a byte outside the fields.
    let slot = [&[1u8, 1, 0, 0, 0, 0, 0, 0][..], &v.output.digest].concat();
    let at = proof.windows(slot.len()).position(|w| w == slot);
    let at = at.expect("the file states the slot");
    for (byte, word) in [
        (0, "version"),
        (1, "unknown hash"),
        (4, "outside its fields"),
        (8, other),
        (47, "outside its fields"),
    ] {
        let mut bad = proof.clone();
        bad[at + byte] ^= 0x80;
        refused(&bad, INPUT, word);
    }
    // A digest changed in the file, with no output to compare: the proof refuses it.
    let mut bad = proof.clone();
    bad[at + 8] ^= 0x80;
    let e = verifier.verify_digest(&bad).unwrap_err();
    assert!(e.contains("does not verify"), "{e}");
    // The other entry points are not this program's.
    let e = verifier.verify(&proof).unwrap_err();
    assert!(e.contains("a digest's"), "{e}");
    let e = verifier.verify_ethrex(&proof, None).unwrap_err();
    assert!(e.contains("not an ethrex guest"), "{e}");
}

/// A release whose macro library names bodies that its ROM lacks, each file the one its key pins: no
/// package is made of it.
fn import_unfit(dir: &Path) {
    let made = ProgramKey::from_bytes(&read(&dir.join("guest.pkg/program.key")).unwrap()).unwrap();
    let library = sched2::MacroTop::of_bytes(read(&dir.join("library")).unwrap()).unwrap();
    let key = VerifierKey::from_elf(&guest())
        .unwrap()
        .with_designb_tiers(made.key.designb_tiers().unwrap())
        .with_designb_rom(made.vm.rom)
        .with_designb_macros(library.digest);
    let (vm, no) = (VmKey::of_this_build(None).unwrap(), dir.join("no.pkg"));
    let of = (App::Digest, SLOT_BYTES as u32);
    let e = import(&vm, &guest(), of, made.compression, (key, None), &no).unwrap_err();
    assert!(e.contains("under the ROM beside it: macro "), "{e}");
    assert!(!no.exists());
}

/// The made package's files as a release would name them: by the environment, under one key that pins
/// each.
fn import_it(dir: &Path) {
    let made = dir.join("guest.pkg");
    let key = ProgramKey::from_bytes(&read(&made.join("program.key")).unwrap()).unwrap();
    let vm = VmKey::of_this_build(None).unwrap();
    let release = |prover| key.joined(prover).unwrap();
    let prover = (release(true), made.join("files").join(PROVER_BUNDLE));
    let into = dir.join("imported.pkg");
    let slot = (App::Digest, SLOT_BYTES as u32);
    let refused = |of, compression, verifier: VerifierKey, prover, word: &str| {
        let no = dir.join("no.pkg");
        let e = import(&vm, &guest(), of, compression, (verifier, prover), &no).unwrap_err();
        assert!(e.contains(word), "{word}: {e}");
        assert!(!no.exists());
    };
    let level = key.compression;
    let other = release(false).with_designb_tiers([7; 32]);
    refused(
        slot,
        level,
        other,
        None,
        "is not the one the verifier key pins",
    );
    let bare = VerifierKey::from_elf(&guest()).unwrap();
    refused(slot, level, bare, None, "pins no one-card tier file");
    // Every pin of the release and no prepared stack.
    let unlisted = VerifierKey::new(&guest())
        .with_designb_tiers([7; 32])
        .with_designb_kc_bundle([7; 32]);
    refused(
        slot,
        level,
        unlisted,
        None,
        "no prepared stack by its inputs",
    );
    let three = ProofCompression::Three;
    refused(slot, three, release(false), None, "another chain rule");
    // The release's files are for every output, so none of them contradicts a wrong length: the
    // package made takes no proof of the program ([`verify_a_wrong_length`]).
    let wrong = dir.join("wrong-length.pkg");
    let raw = import(
        &vm,
        &guest(),
        (App::Raw, 32),
        level,
        (release(false), None),
        &wrong,
    )
    .expect("a package for another length");
    let e = raw.takes(&[0; SLOT_BYTES]).unwrap_err();
    assert!(e.contains("states 48 public bytes"), "{e}");
    let short = (App::Digest, 32);
    refused(short, level, release(false), None, "32 public bytes");
    let wrong = (release(true), made.join("files").join(NAMES[ROM]));
    let word = "not the one the prover's key pins";
    refused(slot, level, release(false), Some(wrong), word);

    let given = (release(false), Some(prover));
    let imported = import(&vm, &guest(), slot, level, given, &into).expect("imported");
    assert_eq!(imported.program(), key.program());
    // Copies, also of what a link named: the release may change under them.
    for name in NAMES.iter().take(4) {
        let file = into.join("files").join(name);
        assert!(std::fs::symlink_metadata(&file).unwrap().is_file());
        std::fs::write(made.join("files").join(name), b"changed").unwrap();
    }
}

/// A release with recorded files, made in the order a real one is: here the bodies of the guest's run, an
/// empty macro library (so small a run has no K, C or E group) and the tier file, and the key that pins
/// them; then the bundle, recorded from the proof there is; then a proof under them.
fn recorded_files(dir: &Path) {
    std::fs::create_dir(dir).unwrap();
    let elf = guest();
    let statement = counted(&Elf::load(&elf).unwrap(), &elf, INPUT.to_vec()).unwrap();
    let plan = host::tests::plan_of_statement(&elf, &statement);
    let macros = vm_files().1;
    let rom = own_file(&host::derived_bodies(&plan).unwrap());
    let shared = SharedFiles::of(rom.clone(), macros.clone()).expect("shared files");
    let new = NewProgram {
        elf: &elf,
        app: App::Digest,
        output_len: None,
        compression: ProofCompression::Four,
        inputs: &[INPUT.to_vec()],
        tiers: None,
        shared: Some(&shared),
    };
    let package = dir.join("package");
    create(&VmKey::of_this_build(None).unwrap(), &new, &package).expect("made");
    let made = ProgramKey::from_bytes(&read(&package.join("program.key")).unwrap()).unwrap();
    let key = VerifierKey::from_elf(&elf)
        .unwrap()
        .with_designb_tiers(made.key.designb_tiers().unwrap())
        .with_designb_rom(host::index_pin(&rom).unwrap())
        .with_designb_macros(sched2::MacroTop::of_bytes(macros.clone()).unwrap().digest);
    std::fs::copy(
        package.join("files").join(NAMES[TIERS]),
        dir.join(NAMES[TIERS]),
    )
    .unwrap();
    write(&dir.join(NAMES[ROM]), &rom).unwrap();
    write(&dir.join(NAMES[MACROS]), &macros).unwrap();
    write(&dir.join("key"), &key.to_bytes()).unwrap();
}

fn prove_recorded(dir: &Path) {
    let level = ProofCompression::Four;
    let run = prove_blake3_block_compression(&guest(), INPUT, level, true).expect("proved");
    let file = BlockLevelsFile::of_compression(&run, level).unwrap();
    write(&dir.join("proof"), &file.to_published_bytes(level).unwrap()).unwrap();
}

fn recorded_bundle(dir: &Path, recording: &Path) {
    let key = VerifierKey::from_bytes(&read(&dir.join("key")).unwrap()).unwrap();
    let recording = read(recording).unwrap();
    let rom = || Ok(key.designb_rom().unwrap());
    let verify = || {
        let (level, file) = BlockLevelsFile::from_published(&recording, None)?;
        key.verify(&guest(), &file, level, false).map(drop)
    };
    let (bundle, line) =
        super::super::kc_release::bundle_of(&guest(), rom, 1, verify).expect("a bundle");
    println!("{line}");
    let key = key.with_designb_kc_bundle(*blake3::hash(&bundle).as_bytes());
    write(&dir.join(NAMES[BUNDLE]), &bundle).unwrap();
    write(&dir.join("key with a bundle"), &key.to_bytes()).unwrap();
    // The bundle with another literal in each piece template that has one, and without the last leaf of
    // each that can lose it: the first changes level 1's digest, the second makes level 1 itself refuse.
    use super::super::file_tamper_tests::{bundle_with_a_misfit, bundle_without_last_leaves};
    let bodies = host::parse_rom(&read(&dir.join(NAMES[ROM])).unwrap()).unwrap();
    for (name, misfit) in [
        (MISFIT, bundle_with_a_misfit(&bundle, 3)),
        (
            MISFIT_OF_LEVEL_1,
            bundle_without_last_leaves(&bundle, &bodies),
        ),
    ] {
        assert!(misfit != bundle, "{name}: a template to change");
        let key = VerifierKey::from_bytes(&key.to_bytes())
            .unwrap()
            .with_designb_kc_bundle(*blake3::hash(&misfit).as_bytes());
        write(&dir.join(name), &misfit).unwrap();
        write(&dir.join(format!("{name}.key")), &key.to_bytes()).unwrap();
    }
}

const MISFIT: &str = "misfit.bin";
const MISFIT_OF_LEVEL_1: &str = "misfit-of-level-1.bin";

/// ★ A second pass in batches: a real proof under the pinned bundle `misfit`, whose templates do not fit its
/// groups, is refused by the first pass (by the last proof, or by level 1 itself) and accepted by the second,
/// which takes nothing from the bundle in either sweep of any batch, and names the groups: the same ones, by
/// the same words, in batches of one group, in one batch and in one pass. A damaged proof is refused.
fn verify_a_misfit_in_batches(dir: &Path, misfit: &str) {
    use super::super::levels::{At, FIRST_REFUSALS};
    use sched2::batches::{FOR_TEST, Limits};
    let level = ProofCompression::Four;
    let proof = read(&dir.join("proof")).unwrap();
    let mut damaged = proof.clone();
    *damaged.last_mut().unwrap() ^= 1;
    let mut named = Vec::new();
    for batch in [None, Some(1), Some(usize::MAX)] {
        *FOR_TEST.lock().unwrap() = Some(Limits {
            most: batch.map_or(usize::MAX, |_| 1),
            begin_whole: batch != Some(usize::MAX),
            batch: batch.unwrap_or(0),
        });
        let verify = |bytes: &[u8]| {
            let key = read(&dir.join(format!("{misfit}.key"))).unwrap();
            let key = VerifierKey::from_bytes(&key).unwrap();
            let (_, file) = BlockLevelsFile::from_published(bytes, Some(level)).unwrap();
            host::WALKS.lock().unwrap().clear();
            host::NAMED.lock().unwrap().clear();
            FIRST_REFUSALS.lock().unwrap().clear();
            let before = (crate::second_passes(), crate::replay_misfits());
            let verdict = key.verify(&guest(), &file, level, false).map(drop);
            let walks = std::mem::take(&mut *host::WALKS.lock().unwrap());
            let passes = crate::second_passes() - before.0;
            let names = std::mem::take(&mut *host::NAMED.lock().unwrap());
            assert_eq!(names.len(), crate::replay_misfits() - before.1);
            (verdict, passes, names, walks)
        };
        let (verdict, passes, misfits, walks) = verify(&proof);
        assert_eq!(verdict, Ok(()), "{batch:?}");
        assert_eq!(passes, 1, "{batch:?}");
        // Another digest of level 1 is refused by the layer relation, and by nothing before it.
        let first = std::mem::take(&mut *FIRST_REFUSALS.lock().unwrap());
        println!("FIRST PASS under {misfit}, {batch:?}: {first:?}");
        let at = match misfit {
            MISFIT => At::Relation,
            _ => At::Levels,
        };
        assert!(first.len() == 1 && first[0].0 == at, "{first:?}");
        let (first, second) = match walks[..] {
            [first, second] => (Some(first), second),
            // A first walk that level 1 refused in a batch is not listed.
            [second] if misfit == MISFIT_OF_LEVEL_1 => (None, second),
            _ => panic!("{batch:?}: {walks:?}"),
        };
        assert_eq!(second[1..], [0; 3], "the second takes nothing");
        if let Some(first) = first {
            assert!(first[3] > 0, "the first stamps: {first:?}");
            assert_eq!(first[0], second[0], "both go one way");
        }
        match batch {
            None => assert_eq!(second[0], 0),
            Some(1) => assert!(second[0] > 1, "several batches: {second:?}"),
            Some(_) => assert_eq!(second[0], 1),
        }
        named.push(misfits);
        let (verdict, passes, ..) = verify(&damaged);
        assert!(verdict.is_err() && passes <= 1, "{batch:?}");
    }
    assert!(
        !named[0].is_empty() && named.iter().all(|n| *n == named[0]),
        "{named:?}"
    );
}

/// ★ A real proof under a release with recorded files is accepted when level 1 is derived in batches, by
/// the verifier as it ships, with piece calls stamped from the bundle in them, whether a batch is one group
/// or all, also with level 1 held to the whole program's. A damaged proof is refused, and one pass gives
/// the same verdicts. (Replayed groups in batches: `batches_give_the_whole_walks_level_1`.)
fn verify_in_batches(dir: &Path) {
    use sched2::batches::{FOR_TEST, Limits};
    let read_key = || {
        let bytes = read(&dir.join("key with a bundle")).unwrap();
        VerifierKey::from_bytes(&bytes).unwrap()
    };
    let level = ProofCompression::Four;
    let proof = read(&dir.join("proof")).unwrap();
    let mut damaged = proof.clone();
    *damaged.last_mut().unwrap() ^= 1;
    // The verdict and the walk of one verify: its batches, captured and replayed groups, stamped calls.
    let verify = |bytes: &[u8], memory| {
        let (_, file) = BlockLevelsFile::from_published(bytes, Some(level)).unwrap();
        host::WALKS.lock().unwrap().clear();
        let key = read_key().with_memory(memory);
        let verdict = key.verify(&guest(), &file, level, false).map(drop);
        let walks = std::mem::take(&mut *host::WALKS.lock().unwrap());
        // A damaged proof may be refused by a second pass.
        assert!(walks.len() == 1 || verdict.is_err());
        (verdict, walks[0])
    };
    let (verdict, [batches, taken @ ..]) = verify(&proof, VerifyMemory::OnePass);
    verdict.expect("in one pass");
    assert_eq!(batches, 0);
    assert!(taken[2] > 0, "stamped calls: {taken:?}");
    let refused = verify(&damaged, VerifyMemory::OnePass).0.unwrap_err();
    for full in [false, true] {
        super::super::designb_host::FULL_CHECK.store(full, std::sync::atomic::Ordering::SeqCst);
        for batch in [1, usize::MAX] {
            *FOR_TEST.lock().unwrap() = Some(Limits {
                most: 1,
                begin_whole: batch == 1,
                batch,
            });
            let (verdict, walk) = verify(&proof, VerifyMemory::Low);
            verdict.expect("in batches");
            assert_eq!(walk[0] > 1, batch == 1, "{walk:?}");
            assert_eq!(walk[1..], taken, "taken as in one pass");
            assert_eq!(verify(&damaged, VerifyMemory::Low).0.unwrap_err(), refused);
        }
    }
}
