//! The two halves of a verifying key, and the verifier made from them.
//!
//! * [`VmKey`]: the generic half. The format of this build and the pins of the VM's own files (an
//!   empty level-1 ROM and an empty macro library). It names no program.
//! * [`ProgramKey`]: a program's half. The digest of its ELF, the roots of its prepared stacks, the
//!   length of its public output, and the pins of the files made for it: always its tier file; for a
//!   program with a tuned release, also its ROM, macros, bundle, range tiers and W list, each in the
//!   place of the VM's own.
//! * [`Verifier`]: both halves bound once to a process ([`Verifier::bind`]). It takes proof bytes
//!   and gives back the program they were checked against, so no digest is left to the caller.
//!
//! A program package is a directory: `program.key`, `guest.elf` and `files/`. Whoever makes it
//! chooses the program: it is trusted as the verifier binary is, never taken from who sends a proof.
//!
//! No check of a proof lives here. The two halves are joined into a [`VerifierKey`] that pins every
//! file the bound process reads, and each pin, id and refusal stays where that key is checked
//! ([`super::designb_host::verify`], [`super::designb_tier`], [`VerifierKey::check`]).

use std::path::{Path, PathBuf};

use executor::ethrex_output::{ChainConfigHash, EthrexOutput};

use super::bound_files::{self, BUNDLE, FILES, MACROS, RANGE_TIERS, ROM, TIERS, W_LIST};
use super::designb_host::{sched2, verify as host};
use super::designb_tier::TierFile;
use super::last_level::ProofCompression;
use super::levels_file::BlockLevelsFile;
use super::verifier_key::VerifierKey;
use super::whir_block::lean_plan::TierBuilder;
use super::wire::Reader;

const VM_MAGIC: &[u8; 8] = b"LVVMKEY\x01";
const PROGRAM_MAGIC: &[u8; 8] = b"LVPROGK\x01";

/// The output lengths a package is made for in this version.
pub const OUTPUT_LENGTHS: [u32; 3] = [0, 32, 192];

/// A package's file for each place of [`FILES`] (the bundle: the verifier's), and the prover's bundle.
const NAMES: [&str; FILES.len()] = [
    "macros.bin",
    "bundle-verifier.bin",
    "rom.bin",
    "one-card.tiers",
    "range.tiers",
    "w.list",
];
const PROVER_BUNDLE: &str = "bundle-prover.bin";

fn read(path: &Path) -> Result<Vec<u8>, String> {
    std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))
}

fn write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    std::fs::write(path, bytes).map_err(|e| format!("{}: {e}", path.display()))
}

fn hex(d: &[u8]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

fn array(r: &mut Reader<'_>) -> Result<[u8; 32], String> {
    Ok(r.take(32)?.try_into().expect("32 bytes"))
}

/// The generic half of a verifying key: this build's format and the VM's own files.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VmKey {
    format: [u8; 32],
    rom: [u8; 32],
    macros: [u8; 32],
}

impl VmKey {
    /// This build's generic key and its two files, made from the VM alone and written to `dir`.
    pub fn create(dir: &Path) -> Result<Self, String> {
        let rom = host::rom_file(std::iter::empty());
        let macros = sched2::macros_bytes(&[]);
        let key = Self {
            format: super::verifier_key::format_digest(),
            rom: host::index_pin(&rom)?,
            macros: sched2::MacroFile::open(macros.clone())?.digest,
        };
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        write(&dir.join(NAMES[ROM]), &rom)?;
        write(&dir.join(NAMES[MACROS]), &macros)?;
        write(&dir.join("vm.key"), &key.to_bytes())?;
        Ok(key)
    }

    /// The generic key of `dir`, refused if another build made it.
    pub fn load(dir: &Path) -> Result<Self, String> {
        let key = Self::from_bytes(&read(&dir.join("vm.key"))?)?;
        if key.format != super::verifier_key::format_digest() {
            return Err("the VM key's format differs from this verifier's: refused".into());
        }
        Ok(key)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        [&VM_MAGIC[..], &self.format, &self.rom, &self.macros].concat()
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut r = Reader::new(bytes);
        let magic = r.take(VM_MAGIC.len())?;
        if magic.starts_with(b"LVKEY\0\0") {
            return Err(
                "a verifier key of one program (LVKEY), not the VM's: split it with \
                 `cli import-release`: refused"
                    .into(),
            );
        }
        if magic != VM_MAGIC {
            return Err("not a VM key (magic or version): refused".into());
        }
        let key = Self {
            format: array(&mut r)?,
            rom: array(&mut r)?,
            macros: array(&mut r)?,
        };
        match r.left() {
            0 => Ok(key),
            n => Err(format!("{n} bytes past the VM key: refused")),
        }
    }

    /// The digest a program key names the VM key it was made for by.
    pub fn id(&self) -> [u8; 32] {
        blake3::derive_key("lambda-vm VM key id v1", &self.to_bytes())
    }
}

/// What a program's public output is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum App {
    /// Bytes the caller reads.
    Raw,
    /// The ethrex guest's output, under a chain configuration ([`Verifier::verify_ethrex`]).
    Ethrex,
}

/// A program's half of a verifying key.
#[derive(Debug)]
pub struct ProgramKey {
    /// [`VmKey::id`] of the VM key it was made for.
    vm: [u8; 32],
    app: App,
    compression: ProofCompression,
    output_len: u32,
    /// The bundle a prover of this program reads (the card build's); the verifier's is `key`'s pin.
    prover_bundle: Option<[u8; 32]>,
    /// The ELF's digest, its prepared roots and the pins of the program's own files.
    key: VerifierKey,
}

impl ProgramKey {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = PROGRAM_MAGIC.to_vec();
        out.extend_from_slice(&self.vm);
        out.push(match self.app {
            App::Raw => 0,
            App::Ethrex => 1,
        });
        out.push(self.compression.code());
        out.extend_from_slice(&self.output_len.to_le_bytes());
        out.push(u8::from(self.prover_bundle.is_some()));
        out.extend(self.prover_bundle.iter().flatten());
        out.extend(self.key.to_bytes());
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut r = Reader::new(bytes);
        let magic = r.take(PROGRAM_MAGIC.len())?;
        if magic.starts_with(b"LVKEY\0\0") {
            return Err(
                "a verifier key of the format before program keys (LVKEY): make the package again \
                 with `cli import-release`: refused"
                    .into(),
            );
        }
        if magic != PROGRAM_MAGIC {
            return Err("not a program key (magic or version): refused".into());
        }
        let vm = array(&mut r)?;
        let app = match r.take(1)?[0] {
            0 => App::Raw,
            1 => App::Ethrex,
            x => {
                return Err(format!(
                    "a program key of an unknown application {x}: refused"
                ));
            }
        };
        let compression = ProofCompression::from_compression_code(r.take(1)?[0])?;
        let output_len = u32::from_le_bytes(r.take(4)?.try_into().expect("4 bytes"));
        let prover_bundle = match r.take(1)?[0] {
            0 => None,
            1 => Some(array(&mut r)?),
            x => return Err(format!("a program key's flags byte {x:#x}: refused")),
        };
        let key = VerifierKey::from_bytes(r.rest())?;
        let out = Self {
            vm,
            app,
            compression,
            output_len,
            prover_bundle,
            key,
        };
        if out.to_bytes() != bytes {
            return Err("a program key not in its one encoding: refused".into());
        }
        Ok(out)
    }

    /// The program's identity: BLAKE3 of its ELF, the same for every package of one program.
    pub fn program(&self) -> [u8; 32] {
        *self.key.elf_digest().as_bytes()
    }

    /// The digest of the whole key: the program with its prepared roots, its output length and its
    /// files. A package from someone else is the one they published only if this digest is theirs:
    /// [`Self::program`] alone does not cover the roots.
    pub fn digest(&self) -> [u8; 32] {
        blake3::derive_key("lambda-vm program key v1", &self.to_bytes())
    }

    /// The one key a verifier (or, with `prover`, a prover) of this program holds its files to.
    fn over(&self, vm: &VmKey, prover: bool) -> Result<VerifierKey, String> {
        if self.vm != vm.id() {
            return Err(format!(
                "the program key was made for the VM key {}.., not {}..: refused",
                &hex(&self.vm)[..16],
                &hex(&vm.id())[..16]
            ));
        }
        let mut key = VerifierKey::from_bytes(&self.key.to_bytes())?;
        if key.designb_rom().is_none() {
            key = key.with_designb_rom(vm.rom);
        }
        if key.designb_macros().is_none() {
            key = key.with_designb_macros(vm.macros);
        }
        if prover && key.designb_kc_bundle().is_some() {
            let pin = self.prover_bundle.ok_or(
                "the program's key pins a bundle for its verifier and none for a prover: a proof \
                 made without it would be refused: refused",
            )?;
            key = key.with_designb_kc_bundle(pin);
        }
        Ok(key)
    }
}

/// How a program package is made ([`create`]).
pub struct NewProgram<'a> {
    pub elf: &'a [u8],
    pub app: App,
    pub output_len: u32,
    pub compression: ProofCompression,
    /// The inputs the program is run on to size its tier entries (none: the empty input).
    pub inputs: &'a [Vec<u8>],
    /// Entries above the largest run's, each 2^(1/4) more rows on every chip than the one before.
    pub rungs: u32,
}

/// What [`create`] built.
pub struct Created {
    pub program: [u8; 32],
    pub key: [u8; 32],
    pub stacks: usize,
    pub tiers: usize,
    /// Seconds of the prepared roots, of the runs and of the tier entries.
    pub seconds: [f64; 3],
}

fn new_dir(dst: &Path) -> Result<PathBuf, String> {
    if dst.exists() {
        return Err(format!("{} exists: refused", dst.display()));
    }
    let files = dst.join("files");
    std::fs::create_dir_all(&files).map_err(|e| format!("{}: {e}", files.display()))?;
    Ok(files)
}

/// Makes the package of a program at `dst` from its ELF and the VM key: its prepared roots, and one
/// tier entry for the shape of each run and `rungs` above the largest. No proof is made or read. A
/// block whose shape no entry covers is refused by name, by the prover and by the verifier.
pub fn create(vm: &VmKey, new: &NewProgram<'_>, dst: &Path) -> Result<Created, String> {
    if !OUTPUT_LENGTHS.contains(&new.output_len) {
        return Err(format!(
            "a public output of {} bytes: a package is made for {OUTPUT_LENGTHS:?}: refused",
            new.output_len
        ));
    }
    if let Some((name, env)) = FILES.iter().find(|f| bound_files::named(f.1).is_some()) {
        return Err(format!(
            "{env} names a {name}: a program package is made without release files: refused"
        ));
    }
    let t = std::time::Instant::now();
    let key = VerifierKey::from_elf(new.elf)?;
    let roots_s = t.elapsed().as_secs_f64();

    let program = executor::elf::Elf::load(new.elf).map_err(|e| format!("ELF: {e}"))?;
    let mut builder = TierBuilder::new(new.compression.code())?;
    let (mut run_s, mut tier_s) = (0.0, 0.0);
    let empty = [Vec::new()];
    let inputs = if new.inputs.is_empty() {
        &empty[..]
    } else {
        new.inputs
    };
    for (i, input) in inputs.iter().enumerate() {
        let t = std::time::Instant::now();
        let statement =
            crate::tables::trace_builder::estimate::counted_statement(&program, input.clone())
                .map_err(|e| format!("run {i}: {e}"))?;
        run_s += t.elapsed().as_secs_f64();
        if statement.public_output.len() != new.output_len as usize {
            return Err(format!(
                "run {i} of the program wrote {} public bytes, the package is for {}: refused",
                statement.public_output.len(),
                new.output_len
            ));
        }
        let t = std::time::Instant::now();
        let (fresh, rows, _) = builder.add(new.elf, statement.view(), &key)?;
        tier_s += t.elapsed().as_secs_f64();
        eprintln!("PROGRAM KEY run {i}: tier of {rows} rows, new {fresh}");
    }
    if new.rungs > 0 {
        let t = std::time::Instant::now();
        let (candidates, made) = builder.ceilings(new.rungs, (0, 1))?;
        tier_s += t.elapsed().as_secs_f64();
        eprintln!("PROGRAM KEY ceilings: {candidates} candidates, {made} new tiers");
    }
    let tiers = builder.len();
    let file = builder.finish()?;
    let key = ProgramKey {
        vm: vm.id(),
        app: new.app,
        compression: new.compression,
        output_len: new.output_len,
        prover_bundle: None,
        key: key.with_designb_tiers(TierFile::digest(&file)),
    };
    let files = new_dir(dst)?;
    write(&files.join(NAMES[TIERS]), &file)?;
    write(&dst.join("guest.elf"), new.elf)?;
    write(&dst.join("program.key"), &key.to_bytes())?;
    Ok(Created {
        program: key.program(),
        key: key.digest(),
        stacks: key.key.stack_count(),
        tiers,
        seconds: [roots_s, run_s, tier_s],
    })
}

/// Makes the package of a program with a tuned release at `dst`: `verifier` is the release's verifier
/// key and `prover` the prover's (the same but for the bundle, `prover_bundle`), and the files are
/// the ones the release words name. Every file is held to its pin here, and again whenever the
/// package is used; none is changed.
pub fn import(
    vm: &VmKey,
    elf: &[u8],
    (app, output_len): (App, u32),
    compression: ProofCompression,
    (verifier, prover): (VerifierKey, Option<(VerifierKey, PathBuf)>),
    dst: &Path,
) -> Result<ProgramKey, String> {
    verifier.check(elf)?;
    let pins = [
        verifier.designb_macros(),
        verifier.designb_kc_bundle(),
        verifier.designb_rom(),
        verifier.designb_tiers(),
        verifier.designb_range_tiers(),
    ];
    let digest = |file: usize, path: &Path| -> Result<[u8; 32], String> {
        Ok(match file {
            MACROS => sched2::MacroTop::of_path(&path.to_string_lossy())?.digest,
            ROM => host::index_pin(&read(path)?)?,
            _ => *blake3::hash(&read(path)?).as_bytes(),
        })
    };
    let hold = |name: &str, file: usize, path: &Path, pin: [u8; 32]| {
        if digest(file, path)? != pin {
            return Err(format!(
                "the {name} {} is not the one the verifier key pins: refused",
                path.display()
            ));
        }
        Ok(())
    };
    let mut take: Vec<(PathBuf, &str)> = Vec::new();
    for (file, (name, env)) in FILES.iter().enumerate() {
        let path = std::env::var_os(env).map(PathBuf::from);
        let pin = pins.get(file).copied().flatten();
        match (path, pin) {
            (Some(path), Some(pin)) => {
                hold(name, file, &path, pin)?;
                take.push((path, NAMES[file]));
            }
            // The W list is named by the range tier file's rule, which a use of it holds.
            (Some(path), None) if file == W_LIST => take.push((path, NAMES[file])),
            (Some(_), None) => {
                return Err(format!("the verifier key pins no {name} ({env}): refused"));
            }
            (None, Some(_)) => return Err(format!("the verifier key pins a {name}: set {env}")),
            (None, None) => {}
        }
    }
    let prover_bundle = match prover {
        None => None,
        Some((key, path)) => {
            let pin = key
                .designb_kc_bundle()
                .ok_or("the prover's key pins no bundle: refused")?;
            let bundle = verifier
                .designb_kc_bundle()
                .ok_or("the verifier's key pins no bundle: refused")?;
            if key.with_designb_kc_bundle(bundle).to_bytes() != verifier.to_bytes() {
                return Err(
                    "the prover's and the verifier's keys differ beyond their bundles: refused"
                        .into(),
                );
            }
            hold("prover's bundle", BUNDLE, &path, pin)?;
            take.push((path, PROVER_BUNDLE));
            Some(pin)
        }
    };
    let key = ProgramKey {
        vm: vm.id(),
        app,
        compression,
        output_len,
        prover_bundle,
        key: verifier,
    };
    let files = new_dir(dst)?;
    for (from, to) in take {
        let to = files.join(to);
        // The same bytes under one more name where the file system can, else a copy.
        std::fs::hard_link(&from, &to)
            .or_else(|_| std::fs::copy(&from, &to).map(drop))
            .map_err(|e| format!("{} to {}: {e}", from.display(), to.display()))?;
    }
    write(&dst.join("guest.elf"), elf)?;
    write(&dst.join("program.key"), &key.to_bytes())?;
    Ok(key)
}

/// A package opened for one use and its files bound to the process ([`bound_files::bind`]).
struct Bound {
    program: ProgramKey,
    key: VerifierKey,
    elf: Vec<u8>,
}

fn open(vm_dir: &Path, package: &Path, prover: bool) -> Result<Bound, String> {
    let vm = VmKey::load(vm_dir)?;
    let program = ProgramKey::from_bytes(&read(&package.join("program.key"))?)
        .map_err(|e| format!("{}: {e}", package.display()))?;
    let elf = read(&package.join("guest.elf"))?;
    let key = program.over(&vm, prover)?;
    key.check(&elf)
        .map_err(|e| format!("{}: {e}", package.display()))?;
    let own = &program.key;
    let files = package.join("files");
    let path = |dir: &Path, name: &str| Some(dir.join(name).to_string_lossy().into_owned());
    let mut paths: [Option<String>; FILES.len()] = Default::default();
    paths[MACROS] = match own.designb_macros() {
        Some(_) => path(&files, NAMES[MACROS]),
        None => path(vm_dir, NAMES[MACROS]),
    };
    // Only a verifier reads the ROM.
    paths[ROM] = match (prover, own.designb_rom()) {
        (true, _) => None,
        (false, Some(_)) => path(&files, NAMES[ROM]),
        (false, None) => path(vm_dir, NAMES[ROM]),
    };
    if own.designb_kc_bundle().is_some() {
        let name = if prover { PROVER_BUNDLE } else { NAMES[BUNDLE] };
        paths[BUNDLE] = path(&files, name);
    }
    paths[TIERS] = path(&files, NAMES[TIERS]);
    if own.designb_range_tiers().is_some() {
        paths[RANGE_TIERS] = path(&files, NAMES[RANGE_TIERS]);
        if files.join(NAMES[W_LIST]).exists() {
            paths[W_LIST] = path(&files, NAMES[W_LIST]);
        }
    }
    bound_files::bind(
        blake3::derive_key("lambda-vm bound program v1", &key.to_bytes()),
        paths,
    )?;
    Ok(Bound { program, key, elf })
}

/// What a prover of a package's program proves with: its ELF and its compression. The process is
/// bound to the package's files, each held to the program's key.
pub fn bind_prover(
    vm_dir: &Path,
    package: &Path,
) -> Result<(Vec<u8>, ProofCompression, [u8; 32]), String> {
    let b = open(vm_dir, package, true)?;
    super::release_files::hold_program(&b.key)?;
    Ok((b.elf, b.program.compression, b.program.program()))
}

/// A proof that verified: the program it is of, and what the program wrote.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Verified<T> {
    /// [`ProgramKey::program`] of the bound program.
    pub program: [u8; 32],
    pub output: T,
}

/// The verifier of one program: the VM's key and the program's package, bound to this process.
pub struct Verifier {
    program: ProgramKey,
    key: VerifierKey,
    elf: Vec<u8>,
}

impl Verifier {
    /// Binds this process to the program of `package` under the VM key of `vm_dir`, once: the VM
    /// key is this build's, the program key was made for it and for the package's ELF. Each file is
    /// held to its pin before it is parsed, at the first proof.
    pub fn bind(vm_dir: &Path, package: &Path) -> Result<Self, String> {
        let Bound { program, key, elf } = open(vm_dir, package, false)?;
        Ok(Self { program, key, elf })
    }

    /// The bound program's identity ([`ProgramKey::program`]).
    pub fn program(&self) -> [u8; 32] {
        self.program.program()
    }

    /// The bound program key's digest ([`ProgramKey::digest`]).
    pub fn key(&self) -> [u8; 32] {
        self.program.digest()
    }

    /// What the bound program's output is.
    pub fn app(&self) -> App {
        self.program.app
    }

    fn parse(&self, proof: &[u8]) -> Result<(bool, BlockLevelsFile), String> {
        let range = BlockLevelsFile::is_range_published(proof);
        if range && self.key.designb_range_tiers().is_none() {
            return Err(
                "a range proof, and the program's package is for one-card proofs: refused".into(),
            );
        }
        let want = Some(self.program.compression);
        let (_, file) = if range {
            BlockLevelsFile::from_range_published(proof, want)?
        } else {
            BlockLevelsFile::from_published(proof, want)?
        };
        let n = file.statement.public_output.len();
        if n != self.program.output_len as usize {
            return Err(format!(
                "the proof states {n} public bytes, the program's package {}: refused",
                self.program.output_len
            ));
        }
        Ok((range, file))
    }

    /// Verifies a published proof of the bound program.
    pub fn verify(&self, proof: &[u8]) -> Result<Verified<Vec<u8>>, String> {
        if self.program.app != App::Raw {
            return Err(
                "the bound program's output is checked under a chain configuration: use \
                 `verify_ethrex`: refused"
                    .into(),
            );
        }
        let (range, file) = self.parse(proof)?;
        self.key
            .verify(&self.elf, &file, self.program.compression, range)?;
        Ok(Verified {
            program: self.program(),
            output: file.statement.public_output,
        })
    }

    /// Verifies a published proof of the bound ethrex guest; its chain configuration is checked
    /// before the proof.
    pub fn verify_ethrex(
        &self,
        proof: &[u8],
        chain: Option<ChainConfigHash>,
    ) -> Result<Verified<EthrexOutput>, String> {
        if self.program.app != App::Ethrex {
            return Err("the bound program is not an ethrex guest: refused".into());
        }
        let (range, file) = self.parse(proof)?;
        let output =
            self.key
                .verify_ethrex(&self.elf, &file, self.program.compression, range, chain)?;
        Ok(Verified {
            program: self.program(),
            output,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vm() -> VmKey {
        VmKey {
            format: super::super::verifier_key::format_digest(),
            rom: [1; 32],
            macros: [2; 32],
        }
    }

    fn program(elf: &[u8], pins: impl FnOnce(VerifierKey) -> VerifierKey) -> ProgramKey {
        ProgramKey {
            vm: vm().id(),
            app: App::Raw,
            compression: ProofCompression::Four,
            output_len: 32,
            prover_bundle: None,
            key: pins(VerifierKey::new(elf).with_designb_tiers([4; 32])),
        }
    }

    /// Both keys read back as they were written, and no other encoding is taken: one of the format
    /// before them is refused by name.
    #[test]
    fn each_key_has_one_encoding_and_an_old_key_is_refused_by_name() {
        let bytes = vm().to_bytes();
        assert_eq!(VmKey::from_bytes(&bytes), Ok(vm()));
        let mut p = program(b"elf", |k| k.with_designb_kc_bundle([5; 32]));
        p.prover_bundle = Some([6; 32]);
        for p in [p, program(b"elf", |k| k)] {
            let bytes = p.to_bytes();
            assert_eq!(ProgramKey::from_bytes(&bytes).unwrap().to_bytes(), bytes);
            for cut in [bytes.len() - 1, 8, 20, 40, 47] {
                ProgramKey::from_bytes(&bytes[..cut]).expect_err("a key cut short");
            }
            let mut long = bytes.clone();
            long.push(0);
            ProgramKey::from_bytes(&long).expect_err("bytes past the key");
            // The application, the compression and the flags byte.
            for at in [40, 41, 46] {
                let mut bad = bytes.clone();
                bad[at] = 0xee;
                ProgramKey::from_bytes(&bad).expect_err("an unknown code");
            }
        }
        VmKey::from_bytes(&[&bytes[..], &[0]].concat()).expect_err("bytes past the key");
        VmKey::from_bytes(&bytes[..bytes.len() - 1]).expect_err("a key cut short");
        let old = VerifierKey::new(b"elf").to_bytes();
        let e = VmKey::from_bytes(&old).unwrap_err();
        assert!(e.contains("LVKEY") && e.contains("import-release"), "{e}");
        let e = ProgramKey::from_bytes(&old).unwrap_err();
        assert!(e.contains("LVKEY") && e.contains("import-release"), "{e}");
    }

    /// The joined key pins every file a verifier reads: the program's own where it has one, else the
    /// VM's. It is made only under the VM key the program key names.
    #[test]
    fn the_joined_key_pins_the_programs_files_over_the_vms() {
        let bare = program(b"elf", |k| k);
        let key = bare.over(&vm(), false).unwrap();
        assert_eq!(key.designb_rom(), Some([1; 32]));
        assert_eq!(key.designb_macros(), Some([2; 32]));
        assert_eq!(key.designb_tiers(), Some([4; 32]));
        assert_eq!(key.designb_kc_bundle(), None);
        key.check(b"elf").expect("its own ELF");
        key.check(b"elg").expect_err("another ELF");

        let mut tuned = program(b"elf", |k| {
            k.with_designb_rom([7; 32])
                .with_designb_macros([8; 32])
                .with_designb_kc_bundle([5; 32])
        });
        let key = tuned.over(&vm(), false).unwrap();
        assert_eq!(key.designb_rom(), Some([7; 32]));
        assert_eq!(key.designb_macros(), Some([8; 32]));
        assert_eq!(key.designb_kc_bundle(), Some([5; 32]));
        // A prover needs its own build's bundle.
        let e = tuned.over(&vm(), true).unwrap_err();
        assert!(e.contains("none for a prover"), "{e}");
        tuned.prover_bundle = Some([6; 32]);
        let key = tuned.over(&vm(), true).unwrap();
        assert_eq!(key.designb_kc_bundle(), Some([6; 32]));

        let other = VmKey {
            rom: [3; 32],
            ..vm()
        };
        let e = bare.over(&other, false).unwrap_err();
        assert!(e.contains("made for the VM key"), "{e}");
    }

    /// One program has one identity whatever files its package holds; the key's digest tells the
    /// packages apart.
    #[test]
    fn a_programs_identity_is_its_elfs() {
        let bare = program(b"elf", |k| k);
        let tuned = program(b"elf", |k| k.with_designb_rom([7; 32]));
        assert_eq!(bare.program(), *blake3::hash(b"elf").as_bytes());
        assert_eq!(bare.program(), tuned.program());
        assert_ne!(bare.digest(), tuned.digest());
        assert_ne!(bare.program(), program(b"elg", |k| k).program());
    }
}
