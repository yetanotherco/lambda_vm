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
            "prove" => prove(&dir),
            "verify" => verify(&dir, "guest.pkg"),
            "import" => import_it(&dir),
            "verify the import" => verify(&dir, "imported.pkg"),
            other => panic!("no role {other}"),
        };
    }
    let dir = std::env::temp_dir().join(format!("program-key-flow-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let files = dir.join("guest.pkg/files");
    let mut named = [MACROS, BUNDLE, ROM, TIERS].map(|f| (FILES[f].1, files.join(NAMES[f])));
    named[2].1 = dir.join("rom-link");
    for role in ["make", "prove", "verify", "import", "verify the import"] {
        let mut vars = vec![
            (ROLE, role.as_ref()),
            (DIR, dir.as_os_str()),
            ("DEFAULT_BLOCK_CHILD", "1".as_ref()),
        ];
        if role == "import" {
            vars.extend(named.iter().map(|(env, path)| (*env, path.as_os_str())));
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
        rungs: 0,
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
    // Asks that can't be met.
    for (rungs, tiers, word) in [
        (65, None, "at most 64"),
        (1, Some(&file[..]), "runs or entries"),
        (0, Some(&file[..]), "runs or entries"),
    ] {
        let new = NewProgram {
            rungs,
            tiers,
            ..new
        };
        let e = create(&vm, &new, &elsewhere).err().unwrap();
        assert!(e.contains(word), "{word}: {e}");
    }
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

fn prove(dir: &Path) {
    let package = dir.join("guest.pkg");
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
    write(&dir.join("proof"), &file.to_published_bytes(level).unwrap()).unwrap();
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
    // package made takes no proof of the program.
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
    std::fs::remove_dir_all(&wrong).unwrap();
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
