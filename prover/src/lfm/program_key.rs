//! The two halves of a verifying key, and the verifier made from them.
//!
//! * [`VmKey`]: the generic half. The format, the pins of the VM's own files (an empty level-1 ROM,
//!   an empty macro library and the tier files) and the stamps of the verifier's and the prover's builds. It names
//!   no program.
//! * [`ProgramKey`]: a program's half, with the whole VM key it was made for inside. The digest of its
//!   ELF, the roots of its prepared stacks, the length of its public output, and the pins of the
//!   files made for it: its tier file and its bundle, one a build; for a program with a tuned
//!   release, also its ROM, macros, range tiers and W list, the first two in place of the VM's.
//! * [`Verifier`]: both halves bound once to a process ([`Verifier::bind`]). It takes proof bytes
//!   and gives back the program key they were checked against ([`Verified::key`]). Whoever takes a
//!   package from someone else compares that digest: the ELF's alone covers neither the prepared
//!   roots nor the tier file, and a wrong one of either can let another program's proof pass.
//!   [`check`] derives the roots again from the ELF. It holds a tier file to the VM's own, byte for
//!   byte, and derives the entries of any other; of the VM's own if asked.
//!
//! A program package is a directory, `program.key`, `guest.elf` and `files/`, and all that a prover
//! or a verifier of the program reads. A program with no recordings has an EMPTY bundle: valid, pinned
//! like any other, and the same for its prover and its verifier but for the stamp. Whoever makes it
//! chooses the program: it is trusted as the verifier binary is, never taken from who sends a proof.
//!
//! No check of a proof lives here. The two halves are joined into a [`VerifierKey`] that pins every
//! file the bound process reads, and each pin, id and refusal stays where that key is checked
//! ([`super::designb_host::verify`], [`super::designb_tier`], [`VerifierKey::check`]).

use std::path::{Path, PathBuf};

use executor::elf::Elf;
use executor::ethrex_output::{ChainConfigHash, EthrexOutput};

use super::bound_files::{self, BUNDLE, FILES, MACROS, RANGE_TIERS, ROM, TIERS, W_LIST};
use super::cluster_levels;
use super::designb_host::{Body, RomMap, sched2, template_difference, verify as host};
use super::designb_tier::TierFile;
use super::kc_bundle::{self, KC_SOURCE_DIGEST};
use super::ladder;
use super::last_level::ProofCompression;
use super::levels_file::BlockLevelsFile;
use super::output_slot::{self, OutputDigest, SLOT_BYTES};
use super::release_files::MOST_MACHINES;
use super::verifier_key::VerifierKey;
use super::whir_block::lean_plan::{TierBuilder, release_table};
use super::wire::Reader;
use crate::block_whir::{OwnedBlockStatement, packed_statement};
use crate::tables::trace_builder::estimate;

const VM_MAGIC: &[u8; 8] = b"LVVMKEY\x02";
/// Version 2: the flags byte with bit 1, the pin of the program's own bodies beside a shared ROM.
const PROGRAM_MAGIC: &[u8; 8] = b"LVPROGK\x02";

/// The raw output lengths a package is made for in this version; [`App::Digest`] takes any output.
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
/// The program's own level-1 bodies, beside a ROM shared by programs.
const OWN_BODIES: &str = "own-bodies.bin";

fn read(path: &Path) -> Result<Vec<u8>, String> {
    std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))
}

fn write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    use std::io::Write as _;
    std::fs::File::create(path)
        .and_then(|mut file| file.write_all(bytes).and_then(|()| file.sync_all()))
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// Refuses a package's destination that exists: asked before the work, and again by [`publish`].
fn absent(dst: &Path) -> Result<(), String> {
    crate::cluster_runner::ensure_absent(dst).map_err(|e| format!("{e}: refused"))
}

/// Writes a package's `files` (by their names in it) and puts it at `dst` whole: it is made in a
/// directory beside `dst` and renamed, so nobody ever opens part of one, and a write that fails
/// leaves nothing in the way of the next. A package, or any file, that another process puts at `dst`
/// meanwhile is never replaced; an EMPTY directory made there after the last look at it is.
fn publish(dst: &Path, files: &[(PathBuf, &[u8])]) -> Result<(), String> {
    struct Staged(PathBuf);
    impl Drop for Staged {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    absent(dst)?;
    let failed = |e: std::io::Error| format!("{}: {e}", dst.display());
    if let Some(parent) = dst.parent() {
        std::fs::create_dir_all(parent).map_err(failed)?;
    }
    let mut name = dst
        .file_name()
        .ok_or_else(|| format!("{}: not a directory's name: refused", dst.display()))?
        .to_os_string();
    name.push(format!(".{}.tmp", std::process::id()));
    let beside = dst.with_file_name(name);
    std::fs::create_dir(&beside).map_err(|e| format!("{}: {e}", beside.display()))?;
    let staged = Staged(beside);
    std::fs::create_dir(staged.0.join("files")).map_err(failed)?;
    for (name, bytes) in files {
        write(&staged.0.join(name), bytes)?;
    }
    absent(dst)?;
    std::fs::rename(&staged.0, dst).map_err(failed)
}

fn hex(d: &[u8]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

fn array(r: &mut Reader<'_>) -> Result<[u8; 32], String> {
    Ok(r.take(32)?.try_into().expect("32 bytes"))
}

/// The generic half of a verifying key: the format, the VM's own files and the two builds that read
/// a package.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VmKey {
    format: [u8; 32],
    rom: [u8; 32],
    macros: [u8; 32],
    /// The VM's own tier files' ([`ladder::digest`]).
    tiers: [u8; 32],
    /// The chain-code stamps of the build that verifies and of the one that proves: a bundle is made
    /// for one of them ([`super::kc_bundle`]).
    verifier: [u8; 32],
    prover: [u8; 32],
}

/// The VM's own files: a ROM of no body and a macro library of no record.
fn vm_files() -> (Vec<u8>, Vec<u8>) {
    (
        host::rom_file_of(&[], std::iter::empty()),
        sched2::macros_file_of(&[]),
    )
}

/// This build's chain-code stamp, which a VM key holds for the build in each role.
pub fn build_stamp() -> [u8; 32] {
    KC_SOURCE_DIGEST
}

impl VmKey {
    const BYTES: usize = 8 + 6 * 32;

    /// The generic key of this build as the verifier, with the build of stamp `prover` as the prover
    /// (none: this one proves too).
    pub fn of_this_build(prover: Option<[u8; 32]>) -> Result<Self, String> {
        let (rom, macros) = vm_files();
        Ok(Self {
            format: super::verifier_key::format_digest(),
            rom: host::index_pin(&rom)?,
            macros: sched2::MacroTop::of_bytes(macros)?.digest,
            tiers: ladder::digest(),
            verifier: KC_SOURCE_DIGEST,
            prover: prover.unwrap_or(KC_SOURCE_DIGEST),
        })
    }

    /// Whether this build takes a package made for this key, as its prover or as its verifier: all
    /// of the key is what this build makes itself, but the stamp of the other role's build.
    fn held(&self, prover: bool) -> Result<(), String> {
        self.of_this_vm()?;
        match prover {
            true => Self::same("prover", self.prover, KC_SOURCE_DIGEST),
            false => Self::same("verifier", self.verifier, KC_SOURCE_DIGEST),
        }
    }

    /// Whether the key is this build's in all but the two stamps.
    fn of_this_vm(&self) -> Result<(), String> {
        let mine = Self::of_this_build(None)?;
        Self::same("format", self.format, mine.format)?;
        Self::same("ROM", self.rom, mine.rom)?;
        Self::same("macro library", self.macros, mine.macros)?;
        Self::same("tier files' digest", self.tiers, mine.tiers)
    }

    /// Whether this build may make or check a package of this key: the key is this VM's, and this build
    /// is one of the two it names. An entry's closing roots are the upper levels' programs, so a third
    /// build would put its own programs in a package stamped for the two.
    fn made_here(&self) -> Result<(), String> {
        self.of_this_vm()?;
        if ![self.verifier, self.prover].contains(&KC_SOURCE_DIGEST) {
            return Err(format!(
                "a VM key for the builds {}.. (verifier) and {}.. (prover), and this build is {}..: \
                 make or check a package with one of those two: refused",
                &hex(&self.verifier)[..16],
                &hex(&self.prover)[..16],
                &hex(&KC_SOURCE_DIGEST)[..16]
            ));
        }
        Ok(())
    }

    fn same(what: &str, theirs: [u8; 32], own: [u8; 32]) -> Result<(), String> {
        if theirs != own {
            return Err(format!(
                "a package made for another build's VM key (its {what} is {}.., this build's \
                 {}..): refused",
                &hex(&theirs)[..16],
                &hex(&own)[..16]
            ));
        }
        Ok(())
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        [
            &VM_MAGIC[..],
            &self.format,
            &self.rom,
            &self.macros,
            &self.tiers,
            &self.verifier,
            &self.prover,
        ]
        .concat()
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
            return Err(
                "not a VM key of this version (magic or version): make the VM key and the package again \
                 with this build: refused"
                    .into(),
            );
        }
        let key = Self {
            format: array(&mut r)?,
            rom: array(&mut r)?,
            macros: array(&mut r)?,
            tiers: array(&mut r)?,
            verifier: array(&mut r)?,
            prover: array(&mut r)?,
        };
        match r.left() {
            0 => Ok(key),
            n => Err(format!("{n} bytes past the VM key: refused")),
        }
    }

    /// The key's digest, for a log.
    pub fn id(&self) -> [u8; 32] {
        blake3::derive_key("lambda-vm VM key id v1", &self.to_bytes())
    }

    /// The empty bundle of a program for the build of stamp `stamp`: every section empty, made for
    /// `elf`, its shape table and the ROM and the macros of the digests given.
    fn empty_bundle(
        elf: &[u8],
        stamp: &[u8; 32],
        (rom, macros): ([u8; 32], [u8; 32]),
    ) -> Result<Vec<u8>, String> {
        let ids = kc_bundle::ReleaseIds {
            elf: *blake3::hash(elf).as_bytes(),
            shape_table: release_table(elf)?.digest(),
            rom,
            macros,
        };
        let none = Default::default();
        Ok(kc_bundle::write_bundle_with(
            &ids,
            stamp,
            &none,
            &none,
            &none,
            &[],
            &none,
        ))
    }
}

/// What a program's public output is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum App {
    /// Bytes the caller reads.
    Raw,
    /// The ethrex guest's output, under a chain configuration ([`Verifier::verify_ethrex`]).
    Ethrex,
    /// One digest slot, version 1 ([`output_slot`]), of an output of any length
    /// ([`Verifier::verify_output`]).
    Digest,
}

impl App {
    /// Whether some call of a verifier takes `public_output` in this application's form. An unknown
    /// chain's configuration is the verifying caller's to trust.
    fn takes(self, public_output: &[u8]) -> Result<(), String> {
        match self {
            App::Raw => Ok(()),
            App::Ethrex => EthrexOutput::decode(public_output)?
                .check_known_chain()
                .map(drop),
            App::Digest => output_slot::digest_of(public_output).map(drop),
        }
    }

    /// The public bytes every proof of such a program states, where the application fixes them.
    fn output_len(self) -> Option<u32> {
        match self {
            App::Raw => None,
            App::Ethrex => Some(192),
            App::Digest => Some(SLOT_BYTES as u32),
        }
    }
}

/// A program's half of a verifying key.
#[derive(Debug)]
pub struct ProgramKey {
    /// The VM key it was made for.
    vm: VmKey,
    app: App,
    compression: ProofCompression,
    output_len: u32,
    /// The bundle a prover of this program reads (the card build's); the verifier's is `key`'s pin.
    prover_bundle: Option<[u8; 32]>,
    /// The file of the program's own level-1 bodies (its index digest), beside a ROM shared by
    /// programs, which `key` pins.
    own_bodies: Option<[u8; 32]>,
    /// The ELF's digest, its prepared roots and the pins of the program's own files.
    key: VerifierKey,
}

impl ProgramKey {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = PROGRAM_MAGIC.to_vec();
        out.extend(self.vm.to_bytes());
        out.push(match self.app {
            App::Raw => 0,
            App::Ethrex => 1,
            App::Digest => 2,
        });
        out.push(self.compression.code());
        out.extend_from_slice(&self.output_len.to_le_bytes());
        let flags = [&self.prover_bundle, &self.own_bodies].map(|pin| u8::from(pin.is_some()));
        out.push(flags[0] | flags[1] << 1);
        out.extend(self.prover_bundle.iter().flatten());
        out.extend(self.own_bodies.iter().flatten());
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
        if magic == b"LVPROGK\x01" {
            return Err(
                "a program key of version 1, whose files are of an earlier format: make the \
                 package again: refused"
                    .into(),
            );
        }
        if magic != PROGRAM_MAGIC {
            return Err("not a program key (magic or version): refused".into());
        }
        let vm = VmKey::from_bytes(r.take(VmKey::BYTES)?)?;
        let app = match r.take(1)?[0] {
            0 => App::Raw,
            1 => App::Ethrex,
            2 => App::Digest,
            x => {
                return Err(format!(
                    "a program key of an unknown application {x}: refused"
                ));
            }
        };
        let compression = ProofCompression::from_compression_code(r.take(1)?[0])?;
        let output_len = u32::from_le_bytes(r.take(4)?.try_into().expect("4 bytes"));
        let flags = r.take(1)?[0];
        if flags > 3 {
            return Err(format!("a program key's flags byte {flags:#x}: refused"));
        }
        let mut pin = |bit: u8| (flags & bit != 0).then(|| array(&mut r)).transpose();
        let (prover_bundle, own_bodies) = (pin(1)?, pin(2)?);
        let key = VerifierKey::from_bytes(r.rest())?;
        let out = Self {
            vm,
            app,
            compression,
            output_len,
            prover_bundle,
            own_bodies,
            key,
        };
        if own_bodies.is_some() && out.key.designb_rom().is_none() {
            return Err(
                "a program key with a file of the program's own bodies and no shared ROM: refused"
                    .into(),
            );
        }
        if app.output_len().is_some_and(|n| n != output_len) {
            return Err(format!(
                "a program key of {app:?} output with {output_len} public bytes: refused"
            ));
        }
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

    /// Refuses a public output of another length than this package's.
    fn holds_length(&self, public_output: &[u8]) -> Result<(), String> {
        let n = public_output.len();
        if n != self.output_len as usize {
            return Err(format!(
                "the proof states {n} public bytes, the program's package {}: refused",
                self.output_len
            ));
        }
        Ok(())
    }

    /// Whether a verifier of this program takes a proof that states `public_output`: its length, and
    /// the form the application gives it.
    fn takes(&self, public_output: &[u8]) -> Result<(), String> {
        self.holds_length(public_output)?;
        self.app.takes(public_output)
    }

    /// [`check`] of this key, `elf`'s, and the files `files` of its package.
    fn check(
        &self,
        elf: &[u8],
        (tiers, own): (&[u8], Option<&[u8]>),
        inputs: &[Vec<u8>],
        shared: Option<&SharedFiles>,
        derive: bool,
    ) -> Result<(usize, (usize, bool), usize), String> {
        let ids = shared.map_or((self.vm.rom, self.vm.macros), |s| (s.rom, s.macros));
        let bundle = |stamp| -> Result<Option<[u8; 32]>, String> {
            let bytes = VmKey::empty_bundle(elf, stamp, ids)?;
            Ok(Some(*blake3::hash(&bytes).as_bytes()))
        };
        let named = shared.map(|_| ids);
        for (what, holds) in [
            ("ROM", self.key.designb_rom() == named.map(|n| n.0)),
            (
                "macro library",
                self.key.designb_macros() == named.map(|n| n.1),
            ),
            (
                "range tier file",
                self.key.designb_range_tiers()
                    == ladder::two_card_files()?.map(|f| TierFile::digest(f.pairs)),
            ),
            (
                "verifier's bundle",
                self.key.designb_kc_bundle() == bundle(&self.vm.verifier)?,
            ),
            (
                "prover's bundle",
                self.prover_bundle == bundle(&self.vm.prover)?,
            ),
        ] {
            if !holds {
                return Err(format!(
                    "the package pins a {what} that is not made from the ELF alone{}, so nothing \
                     here can derive it again: refused",
                    match shared {
                        Some(_) => " and the shared ROM and macro library given",
                        None => "",
                    }
                ));
            }
        }
        let fresh = VerifierKey::from_elf(elf)?;
        fresh.same_stacks(&self.key)?;
        if self.key.designb_tiers() != Some(TierFile::digest(tiers)) {
            return Err("the tier file is not the one the program key pins: refused".into());
        }
        let file = one_card_tiers(tiers, self.compression)?;
        holds_the_top(&file, self.compression)?;
        let own = match (shared, own, self.own_bodies) {
            (None, None, None) => None,
            (Some(shared), Some(own), Some(pin)) if host::index_pin(own)? == pin => {
                Some((shared, own))
            }
            (Some(_), Some(_), Some(_)) => {
                return Err(
                    "the file of the program's own bodies is not the one the program key pins: \
                     refused"
                        .into(),
                );
            }
            _ => {
                return Err(
                    "a file of the program's own bodies goes with a shared ROM: refused".into(),
                );
            }
        };
        let program = Elf::load(elf).map_err(|e| format!("ELF: {e}"))?;
        let mut builder = TierBuilder::new(self.compression.code())?;
        let mut derived = RomMap::default();
        let vms = !derive && ladder::file(self.compression)? == Some(tiers);
        let runs = match own.is_none() && vms {
            true => inputs,
            false => runs_of(inputs),
        };
        for (i, input) in runs.iter().enumerate() {
            let named = |e: String| format!("run {i} of the program: {e}");
            let statement = counted(&program, elf, input.clone()).map_err(named)?;
            self.takes(&statement.public_output).map_err(named)?;
            super::levels::on_own_tiers(|| {
                builder.anchor_on(elf, statement.view(), &fresh)?;
                run_fits(&builder, i, &file).map_err(named)?;
                match own {
                    Some((shared, _)) => shared.lacks(builder.anchor_bodies()?, &mut derived),
                    None => Ok(()),
                }
            })?;
        }
        let own = match own {
            Some((shared, own)) => shared.holds_own(&derived, own)?,
            None => 0,
        };
        if !vms {
            super::levels::on_own_tiers(|| builder.holds_entries(&file))?;
        }
        Ok((fresh.stack_count(), (file.entries.len(), vms), own))
    }

    /// The one key a verifier (or, with `prover`, a prover) of this program holds its files to.
    fn joined(&self, prover: bool) -> Result<VerifierKey, String> {
        let mut key = VerifierKey::from_bytes(&self.key.to_bytes())?;
        if key.designb_rom().is_none() {
            key = key.with_designb_rom(self.vm.rom);
        }
        if key.designb_macros().is_none() {
            key = key.with_designb_macros(self.vm.macros);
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

/// A ROM and a macro library made once for every program, held whole: each body and each record to
/// its digest and its own rules.
pub struct SharedFiles {
    rom_file: Vec<u8>,
    macros_file: Vec<u8>,
    bodies: RomMap,
    /// The pins a key holds: the ROM's index digest and the macros' header digest.
    rom: [u8; 32],
    macros: [u8; 32],
}

impl SharedFiles {
    /// Refuses a file that does not read whole, a ROM of no body (a package without a shared ROM has the
    /// VM's empty one), and a macro library with a record that names a template the ROM lacks: a proof
    /// that used it would be refused.
    pub fn of(rom_file: Vec<u8>, macros_file: Vec<u8>) -> Result<Self, String> {
        let named = |e: String| format!("the shared ROM: {e}");
        let rom = host::index_pin(&rom_file).map_err(named)?;
        let bodies = host::parse_rom(&rom_file).map_err(named)?;
        if bodies.is_empty() {
            return Err(named("no body: refused".into()));
        }
        let named = |e: String| format!("the shared macro library: {e}");
        let top = sched2::MacroTop::of_bytes(macros_file.clone()).map_err(named)?;
        let macros = top.digest;
        let library = sched2::MacroFile::of_top(top).map_err(named)?;
        library.check_records().map_err(named)?;
        library_fits(&library, &bodies).map_err(named)?;
        Ok(Self {
            rom_file,
            macros_file,
            bodies,
            rom,
            macros,
        })
    }

    /// Adds to `own` the bodies among `derived` that the ROM lacks. One id names one body: another
    /// body under an id the ROM or `own` holds is refused.
    fn lacks(&self, derived: RomMap, own: &mut RomMap) -> Result<(), String> {
        for (h, body) in derived {
            let held = self.bodies.get(&h).or_else(|| own.get(&h));
            match held {
                None => drop(own.insert(h, body)),
                Some(held) => same_body(h, held, &body)?,
            }
        }
        Ok(())
    }

    /// Holds the file `file` of a program's own bodies to the ones its runs give and the ROM lacks,
    /// `derived` ([`Self::lacks`]): those bodies, the same, and no other. Returns how many.
    fn holds_own(&self, derived: &RomMap, file: &[u8]) -> Result<usize, String> {
        let own = host::parse_rom(file)?;
        if let Some(h) = own.keys().find(|h| self.bodies.contains_key(h)) {
            return Err(format!("the template {h:032x} is the ROM's too: refused"));
        }
        for (h, body) in derived {
            let held = own.get(h).ok_or_else(|| {
                format!("the template {h:032x} of these runs is in no file of the package: refused")
            })?;
            same_body(*h, held, body)?;
        }
        let other: Vec<&u128> = own.keys().filter(|h| !derived.contains_key(h)).collect();
        if let Some(h) = other.iter().min() {
            return Err(format!(
                "{} of the {} bodies in the file of the program's own (the first {h:032x}) come from \
                 none of the runs checked: give every --input the package was made with: refused",
                other.len(),
                own.len()
            ));
        }
        if file != own_file(derived) {
            return Err(
                "the file of the program's own bodies is not in its one encoding: refused".into(),
            );
        }
        Ok(own.len())
    }
}

/// Refuses a macro library with a record that is not usable under the ROM of `bodies`: each one as a verify
/// uses it, whose templates are taken from the ROM alone.
fn library_fits(library: &sched2::MacroFile, bodies: &RomMap) -> Result<(), String> {
    let facts = bodies.iter().map(|(h, b)| (*h, host::Facts::of(b)));
    sched2::units::check_macros(library, bodies, &facts.collect())
        .map(drop)
        .map_err(|e| format!("under the ROM beside it: {e}: refused"))
}

/// Refuses two bodies under one template id.
fn same_body(h: u128, a: &Body, b: &Body) -> Result<(), String> {
    match template_difference(a, b) {
        None => Ok(()),
        Some(what) => Err(format!(
            "two bodies of the template {h:032x} ({what}): refused"
        )),
    }
}

/// The inputs a program is run on: `inputs`, or the empty one where none is given.
fn runs_of(inputs: &[Vec<u8>]) -> &[Vec<u8>] {
    const EMPTY: &[Vec<u8>] = &[Vec::new()];
    if inputs.is_empty() { EMPTY } else { inputs }
}

/// The file of a program's own bodies.
fn own_file(own: &RomMap) -> Vec<u8> {
    let bytes = |(h, b): (&u128, &std::sync::Arc<Body>)| (*h, host::named_body_bytes(b, ("", 0)));
    host::rom_file_of_bodies(own.iter().map(bytes).collect())
}

/// How a program package is made ([`create`]).
pub struct NewProgram<'a> {
    pub elf: &'a [u8],
    pub app: App,
    /// The public bytes of a raw output; the other applications fix their own.
    pub output_len: Option<u32>,
    pub compression: ProofCompression,
    /// Inputs the program is run on: each run's output is held to the application's form, and the bodies
    /// it needs that a shared ROM lacks go in the package. Beside a shared ROM, none is the empty input.
    pub inputs: &'a [Vec<u8>],
    /// A tier file in place of the VM's own ([`ladder`]), trusted as the ELF is ([`tiers_of`]).
    pub tiers: Option<&'a [u8]>,
    /// A ROM and a macro library made once for every program, in place of the VM's empty ones. The
    /// bodies of the runs that the ROM lacks, the program's own, go in a file of the package.
    pub shared: Option<&'a SharedFiles>,
}

/// A package's tier entries, and what its runs gave.
struct Tiers {
    file: Vec<u8>,
    entries: usize,
    /// The bodies of the runs that a shared ROM lacks.
    own: RomMap,
    /// Seconds of the runs and of the entries.
    seconds: [f64; 2],
}

/// Refuses a compression whose proofs no verifier of this build takes, or that a key can't name.
fn verifiable(compression: ProofCompression) -> Result<(), String> {
    ProofCompression::from_compression_code(compression.code())?;
    super::last_level::refuse_w_before_grind(compression.last())
}

/// The one-card tier file `file`, held to what a package claims with it: entries of one card's chain
/// at `compression`, at least one, each with a block's public words.
fn one_card_tiers(file: &[u8], compression: ProofCompression) -> Result<TierFile, String> {
    verifiable(compression)?;
    let read = TierFile::from_bytes(file)?;
    if read.first != 1 {
        return Err("a tier file of a range join, and a package is for one card: refused".into());
    }
    read.check_rule(compression.stop(), compression.last())?;
    if read.entries.is_empty() {
        return Err("a tier file with no entry, which covers no proof: refused".into());
    }
    read.holds_public_words()?;
    // Each entry's identity as a verifier of this build makes it, from its last shape and roots: another
    // chain setting gives another, and every proof under the entry would be refused. No root is derived.
    for (i, entry) in read.entries.iter().enumerate() {
        super::levels::tier_last_artifacts(entry, compression.last()).map_err(|e| {
            format!("tier entry {i}: {e} (damaged, or made by a build of another chain setting)")
        })?;
    }
    Ok(read)
}

/// Refuses to make a package over a tier file that some run's level 1 could outgrow in one chip
/// ([`super::levels::holds_most_rows`]). `false` where it is not asked. At compression 1 no file can meet it:
/// a final proof holds one chain there, so the format itself refuses a larger run. In a build whose chains
/// have another setting than the VM's files, the most rows are not known: they were counted for that one.
fn holds_the_top(tiers: &TierFile, compression: ProofCompression) -> Result<bool, String> {
    if compression == ProofCompression::One || !ladder::is_for_this_build() {
        return Ok(false);
    }
    super::levels::holds_most_rows(tiers, compression.last(), compression.stop())?;
    Ok(true)
}

/// Holds the run `builder` is anchored on to the package's tier file: refused if no entry covers it, and a
/// line if it has more rows than its size explains, which changes nothing for the run.
fn run_fits(builder: &TierBuilder, run: usize, tiers: &TierFile) -> Result<(), String> {
    if let Some(excess) = builder.anchor_excess() {
        eprintln!("WARNING: run {run} of the program: {excess}");
    }
    builder.anchor_fits(tiers)
}

/// What [`create`] built.
pub struct Created {
    pub program: [u8; 32],
    pub key: [u8; 32],
    pub stacks: usize,
    pub tiers: usize,
    /// The tier file was held to the most rows any run can have. Where not (compression 1, a build of another
    /// chain setting), a run may find no entry, and is refused by name.
    pub holds_every_run: bool,
    /// What the package holds for proofs made on two cards; `None` in a build of another chain setting.
    pub two_cards: Option<TwoCards>,
    /// The program's own bodies, beside a shared ROM.
    pub own_bodies: usize,
    /// Seconds of the prepared roots, of the runs and of the tier entries.
    pub seconds: [f64; 3],
}

/// The statement of a run of `program`, whose ELF is `elf`: as counted
/// ([`counted_statement`](estimate::counted_statement)), or as the prove packs it where the count passes
/// the block's cap on groups. A prove of such a run packs its tables again, another way, which the count
/// does not do; the prove's own packing is run then, up to its commitments ([`packed_statement`]).
fn counted(program: &Elf, elf: &[u8], input: Vec<u8>) -> Result<OwnedBlockStatement, String> {
    let e = match estimate::counted_statement(program, input.clone()) {
        Ok(statement) => return Ok(statement),
        Err(e) => e.to_string(),
    };
    if !e.contains(crate::block_whir::GROUP_CAP_REFUSAL) {
        return Err(e);
    }
    if cfg!(feature = "cuda") {
        return Err(format!(
            "{e}. A prove packs such a run another way, which this command does only in a host build: \
             the run may well be provable. Give the input to the build without a card: refused"
        ));
    }
    eprintln!("RUN COUNT: {e}; packing the run as a prove does");
    let (format, opts, options) = super::levels::default_block_base()?;
    packed_statement(elf.into(), &input, &opts, &format, &options)
        .map(|(statement, _)| statement)
        .map_err(|e| e.to_string())
}

/// The tier entries of a new package: those of the file given, or of the VM's own; and, beside a shared
/// ROM, the bodies the runs need that it lacks.
///
/// The entries of a file are taken as they are: a file is trusted as the ELF is, since an entry's closing
/// roots ARE the last level's program, and a wrong one lets a false proof pass. [`check`] builds those of
/// another file than the VM's again. An entry depends on the level-1 shape alone, not on the program nor
/// on its output. Under the tests' posture, for which the VM has no file, the entries are the runs'.
fn tiers_of(new: &NewProgram<'_>, output_len: u32, key: &VerifierKey) -> Result<Tiers, String> {
    let file = match new.tiers {
        Some(file) => Some(file),
        None => ladder::file(new.compression)?,
    };
    if file.is_none() && !crate::security_posture::TEST_POSTURE {
        return Err(ladder::no_file(new.compression));
    }
    let given = file.map(|file| one_card_tiers(file, new.compression));
    let given = given.transpose()?;
    let mut own = RomMap::default();
    let runs = match given.is_some() && new.shared.is_none() {
        true => new.inputs,
        false => runs_of(new.inputs),
    };
    let program = Elf::load(new.elf).map_err(|e| format!("ELF: {e}"))?;
    let mut builder = TierBuilder::new(new.compression.code())?;
    let (mut run_s, mut tier_s) = (0.0, 0.0);
    for (i, input) in runs.iter().enumerate() {
        let t = std::time::Instant::now();
        let statement =
            counted(&program, new.elf, input.clone()).map_err(|e| format!("run {i}: {e}"))?;
        run_s += t.elapsed().as_secs_f64();
        if statement.public_output.len() != output_len as usize {
            return Err(format!(
                "run {i} of the program wrote {} public bytes, the package is for {}: refused",
                statement.public_output.len(),
                output_len
            ));
        }
        let form = new.app.takes(&statement.public_output);
        form.map_err(|e| format!("run {i} of the program: {e}"))?;
        let t = std::time::Instant::now();
        super::levels::on_own_tiers(|| {
            if let Some(tiers) = &given {
                builder
                    .anchor_on(new.elf, statement.view(), key)
                    .and_then(|()| run_fits(&builder, i, tiers))
                    .map_err(|e| format!("run {i} of the program: {e}"))?;
            } else {
                let (fresh, rows, _) = builder.add(new.elf, statement.view(), key)?;
                eprintln!("PROGRAM KEY run {i}: tier of {rows} rows, new {fresh}");
            }
            if let Some(shared) = new.shared {
                shared.lacks(builder.anchor_bodies()?, &mut own)?;
                eprintln!(
                    "PROGRAM KEY run {i}: {} bodies of its own so far",
                    own.len()
                );
            }
            Ok::<_, String>(())
        })?;
        tier_s += t.elapsed().as_secs_f64();
    }
    let (entries, file) = match (given, file) {
        (Some(read), Some(file)) => (read.entries.len(), file.to_vec()),
        _ => (builder.len(), builder.finish()?),
    };
    Ok(Tiers {
        entries,
        file,
        own,
        seconds: [run_s, tier_s],
    })
}

/// Makes the package of a program at `dst` from its ELF and the VM key: its prepared roots and
/// its tier entries ([`tiers_of`]). No proof is made or read.
pub fn create(vm: &VmKey, new: &NewProgram<'_>, dst: &Path) -> Result<Created, String> {
    let output_len = match (new.app.output_len(), new.output_len) {
        (Some(n), None) => n,
        (None, Some(n)) if OUTPUT_LENGTHS.contains(&n) => n,
        (None, Some(n)) => {
            return Err(format!(
                "a public output of {n} bytes: a package is made for a raw output of \
                 {OUTPUT_LENGTHS:?} bytes, or for a digest of any output: refused"
            ));
        }
        (Some(_), Some(_)) => return Err("the application fixes its output's length".into()),
        (None, None) => return Err("a raw output needs its length".into()),
    };
    bound_files::none_yet()?;
    absent(dst)?;
    vm.made_here()?;
    verifiable(new.compression)?;
    let t = std::time::Instant::now();
    let key = VerifierKey::from_elf(new.elf)?;
    let roots_s = t.elapsed().as_secs_f64();

    let tiers = tiers_of(new, output_len, &key)?;
    let holds_every_run = holds_the_top(&TierFile::from_bytes(&tiers.file)?, new.compression)?;
    let ids = new
        .shared
        .map_or((vm.rom, vm.macros), |s| (s.rom, s.macros));
    let bundles = [&vm.verifier, &vm.prover].map(|stamp| VmKey::empty_bundle(new.elf, stamp, ids));
    let [bundle, prover_bundle] = bundles;
    let (bundle, prover_bundle) = (bundle?, prover_bundle?);
    let own = new.shared.map(|_| own_file(&tiers.own));
    let key = match new.shared {
        Some(s) => key.with_designb_rom(s.rom).with_designb_macros(s.macros),
        None => key,
    };
    let key = ProgramKey {
        vm: vm.clone(),
        app: new.app,
        compression: new.compression,
        output_len,
        prover_bundle: Some(*blake3::hash(&prover_bundle).as_bytes()),
        own_bodies: own.as_deref().map(host::index_pin).transpose()?,
        key: key
            .with_designb_tiers(TierFile::digest(&tiers.file))
            .with_designb_kc_bundle(*blake3::hash(&bundle).as_bytes()),
    };
    let two_cards = ladder::two_card_files()?;
    let key = match two_cards {
        Some(f) => ProgramKey {
            key: (key.key).with_designb_range_tiers(TierFile::digest(f.pairs)),
            ..key
        },
        None => key,
    };
    let (vm_rom, vm_macros) = vm_files();
    let (rom, macros) = match new.shared {
        Some(s) => (&s.rom_file, &s.macros_file),
        None => (&vm_rom, &vm_macros),
    };
    let key_bytes = key.to_bytes();
    let in_files = |name: &str| Path::new("files").join(name);
    let mut files: Vec<(PathBuf, &[u8])> = vec![
        (in_files(NAMES[TIERS]), &tiers.file),
        (in_files(NAMES[BUNDLE]), &bundle),
        (in_files(PROVER_BUNDLE), &prover_bundle),
        (in_files(NAMES[ROM]), rom),
        (in_files(NAMES[MACROS]), macros),
        ("guest.elf".into(), new.elf),
        ("program.key".into(), &key_bytes),
    ];
    files.extend(own.iter().map(|own| (in_files(OWN_BODIES), &own[..])));
    if let Some(f) = two_cards {
        files.push((in_files(NAMES[RANGE_TIERS]), f.pairs));
        files.push((in_files(NAMES[W_LIST]), f.list));
    }
    publish(dst, &files)?;
    Ok(Created {
        two_cards: two_cards.map(TwoCards::of).transpose()?,
        program: key.program(),
        key: key.digest(),
        stacks: key.key.stack_count(),
        tiers: tiers.entries,
        holds_every_run,
        own_bodies: tiers.own.len(),
        seconds: [roots_s, tiers.seconds[0], tiers.seconds[1]],
    })
}

/// Makes the package of a program with a tuned release at `dst`: `verifier` is the release's verifier
/// key and `prover` the prover's (the same but for the bundle, `prover_bundle`), and the files are
/// the ones the release words name. Each file is read once: what is held to its pin, parsed whole and
/// checked against what the package claims is what the package gets, a copy that no later change of
/// the release reaches. A release that can't do what the package claims is refused before one is made,
/// but for the length of a raw output: the files serve every length, so it is the caller's word, and a
/// package of a wrong one takes no proof of the program.
pub fn import(
    vm: &VmKey,
    elf: &[u8],
    (app, output_len): (App, u32),
    compression: ProofCompression,
    (verifier, prover): (VerifierKey, Option<(VerifierKey, PathBuf)>),
    dst: &Path,
) -> Result<ProgramKey, String> {
    absent(dst)?;
    vm.held(false)?;
    verifier.check(elf)?;
    let pins = [
        verifier.designb_macros(),
        verifier.designb_kc_bundle(),
        verifier.designb_rom(),
        verifier.designb_tiers(),
        verifier.designb_range_tiers(),
    ];
    if pins[TIERS].is_none() {
        return Err(format!(
            "the release's verifier key pins no {}, which every proof needs: refused",
            FILES[TIERS].0
        ));
    }
    // The verifier finds a prepared stack by its inputs alone.
    if !verifier.has_inputs() {
        return Err(
            "the release's verifier key lists no prepared stack by its inputs, so its \
                    verifier finds none: make the key again: refused"
                .into(),
        );
    }
    let prover_pin = match &prover {
        None => None,
        Some((key, _)) => {
            let pin = key
                .designb_kc_bundle()
                .ok_or("the prover's key pins no bundle: refused")?;
            let bundle = pins[BUNDLE].ok_or("the verifier's key pins no bundle: refused")?;
            let as_verifier = VerifierKey::from_bytes(&key.to_bytes())?;
            if as_verifier.with_designb_kc_bundle(bundle).to_bytes() != verifier.to_bytes() {
                return Err(
                    "the prover's and the verifier's keys differ beyond their bundles: refused"
                        .into(),
                );
            }
            Some(pin)
        }
    };
    let key = ProgramKey {
        vm: vm.clone(),
        app,
        compression,
        output_len,
        prover_bundle: prover_pin,
        own_bodies: None,
        key: verifier,
    };
    // The reader's own rules for the application, its output and the compression.
    ProgramKey::from_bytes(&key.to_bytes())?;
    let joined = key.joined(false)?;

    let mut files: Vec<(&str, Vec<u8>)> = Vec::new();
    let mut names_list = None;
    let (mut library, mut bodies) = (None, RomMap::default());
    for (file, (name, env)) in FILES.iter().enumerate() {
        let path = std::env::var_os(env).map(PathBuf::from);
        let pin = pins.get(file).copied().flatten();
        let bytes = match (path, pin) {
            (Some(path), pin) if pin.is_some() || file == W_LIST => read(&path)?,
            (Some(_), _) => {
                return Err(format!("the verifier key pins no {name} ({env}): refused"));
            }
            (None, Some(_)) => return Err(format!("the verifier key pins a {name}: set {env}")),
            // Where the release has no ROM or macros of its own, the VM's.
            (None, None) if file == ROM => vm_files().0,
            (None, None) if file == MACROS => vm_files().1,
            (None, None) => continue,
        };
        let named = |e: String| format!("the {name} ({env}): {e}");
        let digest = match file {
            MACROS => {
                sched2::MacroTop::of_bytes(bytes.clone())
                    .map_err(named)?
                    .digest
            }
            ROM => host::index_pin(&bytes).map_err(named)?,
            _ => *blake3::hash(&bytes).as_bytes(),
        };
        if pin.is_some_and(|pin| pin != digest) {
            return Err(format!(
                "the {name} ({env}) is not the one the verifier key pins: refused"
            ));
        }
        match file {
            MACROS => {
                let top = sched2::MacroTop::of_bytes(bytes.clone()).map_err(named)?;
                let read = sched2::MacroFile::of_top(top).map_err(named)?;
                read.check_records().map_err(named)?;
                library = Some(read);
            }
            ROM => bodies = host::parse_rom(&bytes).map_err(named)?,
            BUNDLE => bundle_of(&bytes, &vm.verifier, &joined, elf).map_err(named)?,
            TIERS => {
                let read = one_card_tiers(&bytes, compression).map_err(named)?;
                holds_the_top(&read, compression).map_err(named)?;
            }
            RANGE_TIERS => {
                let read = TierFile::from_bytes(&bytes).map_err(named)?;
                let (stop, last) = (compression.stop(), compression.last());
                let w = cluster_levels::is_w_rule(&read.rule);
                super::last_level::refuse_w_last_without_w(last, w).map_err(named)?;
                // Design W's whole rule names its list too, and is held below.
                let chain = |n| match w {
                    true => read.is_range_chain(stop, last, n),
                    false => read.rule == TierFile::range_rule(stop, last, n),
                };
                let leaves = (2..=MOST_MACHINES).find(|&n| chain(n));
                let leaves = leaves.filter(|_| read.first == 2 && !read.entries.is_empty());
                let leaves = leaves.ok_or_else(|| {
                    named(format!(
                        "not a range join's at --compression {}, or empty: refused",
                        compression.word()
                    ))
                })?;
                read.holds_words(cluster_levels::range_file_words(w, leaves))
                    .map_err(named)?;
                names_list = w.then_some(read.rule);
            }
            _ => {
                let list = cluster_levels::WList::from_bytes(&bytes).map_err(named)?;
                let rule = names_list.take().ok_or_else(|| {
                    named("the release's range tier file names none: unset it: refused".into())
                })?;
                let (stop, last) = (compression.stop(), compression.last());
                let bits = cluster_levels::WPlanBits::of_format();
                let whole =
                    |n| rule == cluster_levels::w_rule(stop, last, n, &list.digest(), &bits);
                if !(2..=MOST_MACHINES).any(whole) {
                    return Err(named(
                        "not the one the release's range tier file names, or that file states \
                         another design W rule than this build's: refused"
                            .into(),
                    ));
                }
            }
        }
        files.push((NAMES[file], bytes));
    }
    if let Some(library) = &library {
        let named = |e| format!("the release's {}: {e}", FILES[MACROS].0);
        library_fits(library, &bodies).map_err(named)?;
    }
    if names_list.is_some() {
        return Err(format!(
            "the release's range tier file names a {}: set {}",
            FILES[W_LIST].0, FILES[W_LIST].1
        ));
    }
    if let (Some(pin), Some((_, path))) = (prover_pin, &prover) {
        let bytes = read(path)?;
        let named = |e: String| format!("the prover's bundle {}: {e}", path.display());
        if *blake3::hash(&bytes).as_bytes() != pin {
            return Err(named("not the one the prover's key pins: refused".into()));
        }
        bundle_of(&bytes, &vm.prover, &joined, elf).map_err(named)?;
        let mine = files.iter().find(|f| f.0 == NAMES[BUNDLE]);
        let mine = &mine.ok_or("the verifier's bundle is not given: refused")?.1;
        // One build in both roles has one bundle; two builds' differ in the stamp alone.
        if bytes != *mine {
            kc_bundle::same_after_the_stamp(&bytes, mine).map_err(named)?;
        }
        files.push((PROVER_BUNDLE, bytes));
    }
    let key_bytes = key.to_bytes();
    let mut all: Vec<(PathBuf, &[u8])> = files
        .iter()
        .map(|(name, bytes)| (Path::new("files").join(name), &bytes[..]))
        .collect();
    all.push(("guest.elf".into(), elf));
    all.push(("program.key".into(), &key_bytes));
    publish(dst, &all)?;
    Ok(key)
}

/// Holds a bundle to the build of stamp `stamp`, which is to read it, and to the release of `key`.
fn bundle_of(bytes: &[u8], stamp: &[u8; 32], key: &VerifierKey, elf: &[u8]) -> Result<(), String> {
    let bundle = kc_bundle::KcBundle::parse_for(bytes, stamp)?;
    host::bundle_is_for("given", &bundle, key)?;
    // The walk's own rule (`host::walk_on`), which would refuse every proof.
    if bundle.ids.shape_table != release_table(elf)?.digest() {
        return Err("made for another release shape table than this ELF's: refused".into());
    }
    Ok(())
}

/// A package opened for one use and its files bound to the process ([`bound_files::bind`]).
struct Bound {
    program: ProgramKey,
    key: VerifierKey,
    elf: Vec<u8>,
}

fn open(package: &Path, prover: bool) -> Result<Bound, String> {
    let named = |e: String| format!("{}: {e}", package.display());
    let program = ProgramKey::from_bytes(&read(&package.join("program.key"))?).map_err(named)?;
    program.vm.held(prover).map_err(named)?;
    let elf = read(&package.join("guest.elf"))?;
    let key = program.joined(prover)?;
    key.check(&elf).map_err(named)?;
    let files = package.join("files");
    let path = |name: &str| Some(files.join(name));
    let mut paths: [Option<PathBuf>; FILES.len()] = Default::default();
    paths[MACROS] = path(NAMES[MACROS]);
    paths[TIERS] = path(NAMES[TIERS]);
    // Only a verifier reads the ROM.
    if !prover {
        paths[ROM] = path(NAMES[ROM]);
    }
    if key.designb_kc_bundle().is_some() {
        paths[BUNDLE] = path(if prover { PROVER_BUNDLE } else { NAMES[BUNDLE] });
    }
    if key.designb_range_tiers().is_some() {
        paths[RANGE_TIERS] = path(NAMES[RANGE_TIERS]);
        if files.join(NAMES[W_LIST]).exists() {
            paths[W_LIST] = path(NAMES[W_LIST]);
        }
    }
    // The process is bound under the whole program key and the role: what a handle reports and applies
    // beyond the files (the output's mode and length, the compression) is one for the process too.
    let id = [&program.digest()[..], &[u8::from(prover)]].concat();
    let own = program.own_bodies.filter(|_| !prover);
    let own = own.map(|pin| (files.join(OWN_BODIES), pin));
    bound_files::bind(
        blake3::derive_key("lambda-vm bound program v2", &id),
        paths,
        own,
    )?;
    Ok(Bound { program, key, elf })
}

/// What a prover of a package's program proves with. The process is bound to the package's files,
/// each held to the program's key.
pub struct Prover {
    program: ProgramKey,
    elf: Vec<u8>,
    /// The compression of the package's range tier file, if it has one.
    ranges: Option<ProofCompression>,
}

impl Prover {
    /// Binds this process to prove the program of `package`, once. A run that needs a level-1 body
    /// neither the package's ROM nor its file of the program's own bodies holds is proved like any
    /// other: its verifier derives that body itself.
    pub fn bind(package: &Path) -> Result<Self, String> {
        let Bound { program, key, elf } = open(package, true)?;
        super::release_files::hold_program(&key)?;
        // Its pin was held just now.
        let ranges = match key.designb_range_tiers() {
            Some(_) => Some(super::designb_tier::required_range_tiers()?.range_compression()?),
            None => None,
        };
        Ok(Self {
            program,
            elf,
            ranges,
        })
    }

    /// The compression of a cluster's proofs that the package's verifier takes: a block proved as one range
    /// has the package's own, and one proved as several has its pair file's. Refused for a package without
    /// one.
    pub fn cluster_compressions(&self) -> Result<cluster_levels::Compressions, String> {
        let ranges = self.ranges.ok_or(
            "the package has no files for two cards, so its verifier takes no proof made on them: refused",
        )?;
        Ok(cluster_levels::Compressions {
            one_range: self.program.compression,
            ranges,
        })
    }

    pub fn elf(&self) -> &[u8] {
        &self.elf
    }

    /// The compression profile the package's verifier takes.
    pub fn compression(&self) -> ProofCompression {
        self.program.compression
    }

    /// What the program's output is.
    pub fn app(&self) -> App {
        self.program.app
    }

    /// The program's identity ([`ProgramKey::program`]).
    pub fn program(&self) -> [u8; 32] {
        self.program.program()
    }

    /// The program key's digest ([`ProgramKey::digest`]).
    pub fn key(&self) -> [u8; 32] {
        self.program.digest()
    }

    /// Refuses a proof's public output that the package's verifier would: asked before a proof is
    /// published.
    pub fn takes(&self, public_output: &[u8]) -> Result<(), String> {
        self.program.takes(public_output)
    }
}

/// Derives again from the package's ELF what its key and its tier file only state, and compares:
/// the prepared roots, the pins of the empty files, and each tier entry, under the statements of the
/// runs on `inputs` (none: the empty input). The entries of the VM's own tier file are not derived unless
/// `derive` asks for it: the file is compared with this source's, byte for byte. A run on `inputs` that no
/// entry covers is refused. A proof's verify trusts them. `Ok` names the program key held: a package checked
/// here is the one a verifier is bound to later only if that key's digest is the same. The files of a
/// tuned release are not made from the ELF alone, so its package is refused here by name.
///
/// A package made with a ROM and a macro library shared by programs is held to `shared`, the caller's
/// own copy of them, and its file of the program's own bodies to exactly the ones the runs give: a
/// package made from several inputs passes with the same inputs.
pub fn check(
    package: &Path,
    inputs: &[Vec<u8>],
    shared: Option<&SharedFiles>,
    derive: bool,
) -> Result<Checked, String> {
    bound_files::none_yet()?;
    let program = ProgramKey::from_bytes(&read(&package.join("program.key"))?)?;
    program.vm.made_here()?;
    let elf = read(&package.join("guest.elf"))?;
    program.key.check(&elf)?;
    let tiers = read(&package.join("files").join(NAMES[TIERS]))?;
    let own = package.join("files").join(OWN_BODIES);
    let own = program.own_bodies.map(|_| read(&own)).transpose()?;
    let files = (&tiers[..], own.as_deref());
    let (stacks, (tiers, vm_tiers), own_bodies) =
        program.check(&elf, files, inputs, shared, derive)?;
    Ok(Checked {
        two_cards: TwoCards::held(&package.join("files"))?,
        key: program.digest(),
        program: program.program(),
        stacks,
        tiers,
        vm_tiers,
        own_bodies,
        runs: runs_of(inputs).len(),
    })
}

/// The VM's own files for proofs made on two cards, in a package.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TwoCards {
    /// The sizes of a card's level 1 with an entry, and the pairs of them.
    pub sizes: usize,
    pub pairs: usize,
    /// The compression of such a proof, the pair file's: the package's own is its one-card proofs'.
    pub compression: ProofCompression,
}

impl TwoCards {
    fn of(files: ladder::TwoCardBytes) -> Result<Self, String> {
        let pairs = TierFile::from_bytes(files.pairs)?;
        Ok(Self {
            sizes: TierFile::from_bytes(files.list)?.entries.len(),
            pairs: pairs.entries.len(),
            compression: pairs.range_compression()?,
        })
    }

    /// Holds the two files in `files` to the VM's own, byte for byte. Their entries are not derived again.
    fn held(files: &Path) -> Result<Option<Self>, String> {
        let Some(vms) = ladder::two_card_files()? else {
            return Ok(None);
        };
        for (file, vms) in [(RANGE_TIERS, vms.pairs), (W_LIST, vms.list)] {
            if read(&files.join(NAMES[file]))? != vms {
                return Err(format!(
                    "the package's {} is not the VM's own: refused",
                    NAMES[file]
                ));
            }
        }
        Self::of(vms).map(Some)
    }
}

/// What [`check`] held.
pub struct Checked {
    /// The two-card files are the VM's own, byte for byte; `None` in a build that has none.
    pub two_cards: Option<TwoCards>,
    /// [`ProgramKey::digest`] of the package's key.
    pub key: [u8; 32],
    /// [`ProgramKey::program`] of the package's key: its ELF alone.
    pub program: [u8; 32],
    pub stacks: usize,
    pub tiers: usize,
    /// The tier file is the VM's own, byte for byte, and its entries were not derived again.
    pub vm_tiers: bool,
    /// The bodies of the program's own file, each derived again from the runs.
    pub own_bodies: usize,
    /// The runs of the program they were derived from.
    pub runs: usize,
}

/// A proof that verified: the program it is of, and what the program wrote.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Verified<T> {
    /// [`ProgramKey::digest`] of the bound program: all the proof was checked against, and what to
    /// compare with the digest a package's publisher gives.
    pub key: [u8; 32],
    /// [`ProgramKey::program`] of the bound program: its ELF alone.
    pub program: [u8; 32],
    pub output: T,
}

/// The form of a published proof: made as several ranges or as one, and its compression.
#[derive(Clone, Copy)]
struct Form {
    range: bool,
    compression: ProofCompression,
}

/// The verifier of one program: its package, bound to this process.
pub struct Verifier {
    program: ProgramKey,
    key: VerifierKey,
    elf: Vec<u8>,
}

impl Verifier {
    /// Binds this process to the program of `package`, once: the VM key inside is this build's and
    /// the program key was made for the package's ELF. Each file is held to its pin at the first proof:
    /// the ROM and the macros before they are parsed, the tier files and the bundle by the digest of
    /// the bytes parsed.
    pub fn bind(package: &Path) -> Result<Self, String> {
        let Bound { program, key, elf } = open(package, false)?;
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

    /// The proof's file and its form. A one-card proof has the package's compression. A range proof has the
    /// one of the range tier file the key pins, held to the pin before its rule is read: never the one the
    /// proof's header states, which is refused if it is another. Neither file for two cards is read for a
    /// one-card proof.
    fn parse(&self, proof: &[u8]) -> Result<(Form, BlockLevelsFile), String> {
        let range = BlockLevelsFile::is_range_published(proof);
        let compression = match (range, self.key.designb_range_tiers()) {
            (false, _) => self.program.compression,
            (true, None) => {
                return Err(
                    "a range proof, and the program's package is for one-card proofs: refused"
                        .into(),
                );
            }
            (true, Some(_)) => {
                super::designb_tier::check_range_tiers_pin(Some(&self.key))?;
                super::designb_tier::required_range_tiers()?.range_compression()?
            }
        };
        let (_, file) = if range {
            BlockLevelsFile::from_range_published(proof, Some(compression))?
        } else {
            BlockLevelsFile::from_published(proof, Some(compression))?
        };
        self.program.holds_length(&file.statement.public_output)?;
        Ok((Form { range, compression }, file))
    }

    /// Verifies the proof of `file`, of the form `form`, under the bound key.
    fn holds(&self, form: Form, file: &BlockLevelsFile) -> Result<(), String> {
        self.key
            .verify(&self.elf, file, form.compression, form.range)
            .map(drop)
    }

    /// `output`, of a proof that verified.
    fn verified<T>(&self, output: T) -> Verified<T> {
        Verified {
            key: self.key(),
            program: self.program(),
            output,
        }
    }

    /// Verifies a published proof of the bound program.
    pub fn verify(&self, proof: &[u8]) -> Result<Verified<Vec<u8>>, String> {
        let other = match self.program.app {
            App::Raw => None,
            App::Ethrex => Some("checked under a chain configuration: use `verify_ethrex`"),
            App::Digest => Some("a digest's: use `verify_output` or `verify_digest`"),
        };
        if let Some(other) = other {
            return Err(format!("the bound program's output is {other}: refused"));
        }
        let (form, file) = self.parse(proof)?;
        self.holds(form, &file)?;
        Ok(self.verified(file.statement.public_output))
    }

    /// The proof's file, for a program in digest mode.
    fn parse_digest(&self, proof: &[u8]) -> Result<(Form, BlockLevelsFile), String> {
        if self.program.app != App::Digest {
            return Err(
                "the bound program's public output is its own bytes, not a digest: refused".into(),
            );
        }
        self.parse(proof)
    }

    /// Verifies a published proof of the bound program, in digest mode, and that `output` is the
    /// output it states: the bytes are hashed here.
    pub fn verify_output(&self, proof: &[u8], output: &[u8]) -> Result<Verified<()>, String> {
        let (form, file) = self.parse_digest(proof)?;
        output_slot::holds(&file.statement.public_output, output)?;
        self.holds(form, &file)?;
        Ok(self.verified(()))
    }

    /// [`Self::verify_output`] for a caller without the output. It establishes only that the program
    /// stated this digest under this hash: NO output is checked, and nothing ties any bytes to it
    /// until the caller hashes them as [`output_slot`] says.
    pub fn verify_digest(&self, proof: &[u8]) -> Result<Verified<OutputDigest>, String> {
        let (form, file) = self.parse_digest(proof)?;
        let output = output_slot::digest_of(&file.statement.public_output)?;
        self.holds(form, &file)?;
        Ok(self.verified(output))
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
        let (form, file) = self.parse(proof)?;
        let output =
            self.key
                .verify_ethrex(&self.elf, &file, form.compression, form.range, chain)?;
        Ok(self.verified(output))
    }
}

#[path = "plan_check.rs"]
pub mod plan_check;

#[cfg(all(test, feature = "test-security"))]
#[path = "program_key_flow_tests.rs"]
mod flow_tests;

#[cfg(test)]
#[path = "program_key_stack_tests.rs"]
mod stack_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn vm() -> VmKey {
        VmKey {
            format: super::super::verifier_key::format_digest(),
            rom: [1; 32],
            macros: [2; 32],
            tiers: [8; 32],
            verifier: [3; 32],
            prover: [9; 32],
        }
    }

    fn program(elf: &[u8], pins: impl FnOnce(VerifierKey) -> VerifierKey) -> ProgramKey {
        ProgramKey {
            vm: vm(),
            app: App::Raw,
            compression: ProofCompression::Four,
            output_len: 32,
            prover_bundle: None,
            own_bodies: None,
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
            for cut in [bytes.len() - 1, 8, 20, 208, 215] {
                ProgramKey::from_bytes(&bytes[..cut]).expect_err("a key cut short");
            }
            let mut long = bytes.clone();
            long.push(0);
            ProgramKey::from_bytes(&long).expect_err("bytes past the key");
            // The application, the compression and the flags byte.
            for at in [208, 209, 214] {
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
        let key = bare.joined(false).unwrap();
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
        let key = tuned.joined(false).unwrap();
        assert_eq!(key.designb_rom(), Some([7; 32]));
        assert_eq!(key.designb_macros(), Some([8; 32]));
        assert_eq!(key.designb_kc_bundle(), Some([5; 32]));
        // A prover needs its own build's bundle.
        let e = tuned.joined(true).unwrap_err();
        assert!(e.contains("none for a prover"), "{e}");
        tuned.prover_bundle = Some([6; 32]);
        let key = tuned.joined(true).unwrap();
        assert_eq!(key.designb_kc_bundle(), Some([6; 32]));
    }

    /// A build takes a package only under the VM key it makes itself; the other role's build is not
    /// its to check. Each difference is refused by its name.
    #[test]
    fn a_package_of_another_builds_vm_key_is_refused_by_name() {
        let mine = VmKey::of_this_build(Some([9; 32])).unwrap();
        mine.held(false).expect("this build verifies");
        let e = mine.held(true).unwrap_err();
        assert!(
            e.contains("another build's VM key") && e.contains("its prover is"),
            "{e}"
        );
        VmKey::of_this_build(None)
            .unwrap()
            .held(true)
            .expect("one build in both roles");
        let other = [7; 32];
        for (key, what) in [
            (
                VmKey {
                    format: other,
                    ..mine.clone()
                },
                "its format is",
            ),
            (
                VmKey {
                    rom: other,
                    ..mine.clone()
                },
                "its ROM is",
            ),
            (
                VmKey {
                    macros: other,
                    ..mine.clone()
                },
                "its macro library is",
            ),
            (
                VmKey {
                    verifier: other,
                    ..mine.clone()
                },
                "its verifier is",
            ),
        ] {
            let e = key.held(false).unwrap_err();
            assert!(e.contains(what), "{e}");
        }
    }

    /// ★ A build that is neither of the two a VM key names makes no package of that key and checks none:
    /// the tier entries it would derive are its own upper levels'. Each of the two may do both.
    #[test]
    fn a_third_build_makes_and_checks_no_package() {
        let (me, other) = (KC_SOURCE_DIGEST, [7; 32]);
        let vm = |verifier, prover| VmKey {
            verifier,
            prover,
            ..VmKey::of_this_build(None).unwrap()
        };
        for (verifier, prover) in [(me, me), (me, other), (other, me)] {
            vm(verifier, prover).made_here().expect("one of the two");
        }
        let third = vm(other, [8; 32]);
        third.of_this_vm().expect("this VM's in all but the stamps");
        let refused = |e: String| {
            assert!(
                e.contains("make or check a package with one of those two"),
                "{e}"
            );
        };
        let dir = std::env::temp_dir().join(format!("third-build-{}", std::process::id()));
        let package = dir.join("guest.pkg");
        let new = NewProgram {
            elf: b"never read",
            app: App::Digest,
            output_len: None,
            compression: ProofCompression::Four,
            inputs: &[],
            tiers: None,
            shared: None,
        };
        refused(create(&third, &new, &package).err().expect("a third build"));
        assert!(!package.exists());
        std::fs::create_dir_all(&package).unwrap();
        let mut key = program(b"elf", |k| k.with_designb_tiers([5; 32]));
        key.vm = third;
        write(&package.join("program.key"), &key.to_bytes()).unwrap();
        refused(
            check(&package, &[], None, false)
                .err()
                .expect("a third build"),
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The empty bundle of each build parses under that build's stamp alone, holds nothing, and
    /// differs from the other build's in the stamp alone.
    #[test]
    fn the_empty_bundles_differ_in_their_stamp_alone() {
        let elf = include_bytes!("testdata/poc_rodata_commit.elf");
        let vm = VmKey::of_this_build(Some([9; 32])).unwrap();
        let mine = VmKey::empty_bundle(elf, &vm.verifier, (vm.rom, vm.macros)).unwrap();
        let other = VmKey::empty_bundle(elf, &vm.prover, (vm.rom, vm.macros)).unwrap();
        assert_eq!((mine.len(), other.len()), (204, 204));
        let b = kc_bundle::KcBundle::parse(&mine).expect("this build's");
        assert!(b.records.is_empty() && b.pieces_len == 0 && b.closed.is_empty());
        assert_eq!((b.ids.rom, b.ids.macros), (vm.rom, vm.macros));
        let e = kc_bundle::KcBundle::parse(&other)
            .err()
            .expect("the other build's");
        assert!(e.contains("made by another build"), "{e}");
        kc_bundle::same_after_the_stamp(&other, &mine).expect("the stamp alone");
    }

    /// A bundle whose shape table is not its ELF's makes every walk refuse, so none is imported.
    #[test]
    fn a_bundle_of_another_shape_table_is_refused() {
        let elf = include_bytes!("testdata/poc_rodata_commit.elf");
        let vm = VmKey::of_this_build(None).unwrap();
        let key = VerifierKey::new(elf)
            .with_designb_rom(vm.rom)
            .with_designb_macros(vm.macros);
        let mut bundle = VmKey::empty_bundle(elf, &vm.verifier, (vm.rom, vm.macros)).unwrap();
        bundle_of(&bundle, &vm.verifier, &key, elf).expect("its own");
        // After the magic, the version, the domain, the stamp and the ELF's id.
        bundle[88] ^= 1;
        let e = bundle_of(&bundle, &vm.verifier, &key, elf).unwrap_err();
        assert!(e.contains("another release shape table"), "{e}");
    }

    /// No package is made for a compression whose proofs this build's verifier refuses, also with a
    /// tier file that states its chain.
    #[test]
    fn a_compression_no_verifier_takes_is_refused() {
        let five = ProofCompression::Five;
        let rule = TierFile::rule(five.stop(), five.last());
        let file = TierFile::new(rule, Vec::new()).unwrap().to_bytes();
        let e = one_card_tiers(&file, five).unwrap_err();
        assert!(e.contains("before its own query grind"), "{e}");
        let e = verifiable(ProofCompression::FiveWide).unwrap_err();
        assert!(e.contains("compression level 6"), "{e}");
        verifiable(ProofCompression::Three).unwrap();
        verifiable(ProofCompression::Four).unwrap();
    }

    /// The application fixes its output's length: a key that states another one is refused.
    #[test]
    fn a_digest_key_states_a_slots_bytes() {
        let mut p = program(b"elf", |k| k);
        (p.app, p.output_len) = (App::Digest, 48);
        ProgramKey::from_bytes(&p.to_bytes()).expect("a slot");
        for (app, n) in [(App::Digest, 32), (App::Digest, 0), (App::Ethrex, 48)] {
            (p.app, p.output_len) = (app, n);
            let e = ProgramKey::from_bytes(&p.to_bytes()).unwrap_err();
            assert!(e.contains("public bytes"), "{e}");
        }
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

    /// A prover publishes no proof its package's verifier refuses for its public output: one of
    /// another length, or, in digest mode, 48 bytes that are not a slot.
    #[test]
    fn a_prover_takes_the_outputs_its_verifier_takes() {
        let mut p = program(b"elf", |k| k);
        p.takes(&[0; 32]).expect("the package's length");
        for n in [0, 31, 33, 64] {
            let e = p.takes(&vec![0; n]).unwrap_err();
            assert!(e.contains("public bytes"), "{e}");
        }
        // Mainnet's chain ID with another configuration, which no trusted hash makes acceptable; an
        // unknown chain is the verifying caller's to judge.
        (p.app, p.output_len) = (App::Ethrex, 192);
        let mut output = [0; 192];
        output[127] = 1;
        let e = p.takes(&output).unwrap_err();
        assert!(e.contains("mainnet (chain ID 1)"), "{e}");
        output[126] = 1;
        p.takes(&output).expect("chain 257");
        (p.app, p.output_len) = (App::Digest, 48);
        let e = p.takes(&[0; 48]).unwrap_err();
        assert!(e.contains("version 0"), "{e}");
        let e = p.takes(&[0; 32]).unwrap_err();
        assert!(e.contains("public bytes"), "{e}");
    }

    /// A program's package end to end but for a proof, in one process, for a prover of another build, as
    /// a verifier's build with no card makes it: made from the ELF alone,
    /// checked, and then bound, which making it must not have prevented. A key with another root and
    /// a tier file with another entry, each pinned by its key, are refused by the check alone.
    #[test]
    fn a_package_made_here_is_checked_and_bound_here() {
        let name = "lfm::program_key::tests::a_package_made_here_is_checked_and_bound_here";
        if !bound_files::alone(name, &[]) {
            return;
        }
        let elf = output_slot::tests::digest_guest();
        let dir = std::env::temp_dir().join(format!("program-key-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let package = dir.join("guest.pkg");
        let input = b"an output of any length".to_vec();
        let new = NewProgram {
            elf: &elf,
            app: App::Digest,
            output_len: None,
            compression: ProofCompression::Four,
            inputs: std::slice::from_ref(&input),
            tiers: None,
            shared: None,
        };
        let vm = VmKey::of_this_build(Some([9; 32])).unwrap();
        let made = create(&vm, &new, &package).expect("made");
        // The VM's own tier file, whatever the input; under the tests' posture, for which it has none,
        // the run's entry.
        let vms = ladder::file(ProofCompression::Four).unwrap();
        let entries = vms.map(|file| TierFile::from_bytes(file).unwrap().entries.len());
        assert_eq!(entries.is_none(), crate::security_posture::TEST_POSTURE);
        assert_eq!(made.tiers, entries.unwrap_or(1));
        let held = check(&package, new.inputs, None, false).expect("held");
        assert_eq!((held.stacks, held.tiers), (made.stacks, made.tiers));
        assert_eq!(held.vm_tiers, entries.is_some());
        assert_eq!((held.key, held.program), (made.key, made.program));

        let key = || ProgramKey::from_bytes(&read(&package.join("program.key")).unwrap()).unwrap();
        let tiers = read(&package.join("files/one-card.tiers")).unwrap();
        // The last bytes of the key are a prepared root's.
        let mut root = key().to_bytes();
        *root.last_mut().unwrap() ^= 1;
        let root = ProgramKey::from_bytes(&root).unwrap();
        assert_eq!(root.program(), made.program);
        assert_ne!(root.digest(), made.key);
        let e = root
            .check(&elf, (&tiers, None), new.inputs, None, false)
            .unwrap_err();
        assert!(e.contains("prepared stacks are not the ELF's"), "{e}");
        // A file with no entry, pinned again.
        let rule = TierFile::from_bytes(&tiers).unwrap().rule;
        let none = TierFile::new(rule, Vec::new()).unwrap().to_bytes();
        let mut empty = key();
        empty.key = empty.key.with_designb_tiers(TierFile::digest(&none));
        let e = empty
            .check(&elf, (&none, None), new.inputs, None, false)
            .unwrap_err();
        assert!(e.contains("no entry"), "{e}");
        // An entry with another closing root and the identity it gives, as a verifier would take it.
        let mut file = TierFile::from_bytes(&tiers).unwrap();
        let entry = &mut file.entries[0];
        entry.last_roots[0][0] ^= 1;
        let last = new.compression.last();
        let wrong = super::super::levels::tier_last_artifacts(entry, last);
        assert!(wrong.is_err(), "its stated identity is still the old one");
        let tiers = file.to_bytes();
        let mut pinned = key();
        pinned.key = pinned.key.with_designb_tiers(TierFile::digest(&tiers));
        let e = pinned
            .check(&elf, (&tiers, None), new.inputs, None, false)
            .unwrap_err();
        assert!(e.contains("tier entry 0"), "{e}");

        let verifier = Verifier::bind(&package).expect("bound in the process that made it");
        assert_eq!(
            (verifier.key(), verifier.program()),
            (made.key, made.program)
        );
        Verifier::bind(&package).expect("the same package again");
        let e = Prover::bind(&package)
            .err()
            .expect("not the prover's build");
        assert!(e.contains("its prover is"), "{e}");
        // The same place, files and roots under a key of another output mode: another program key.
        let mut raw = key();
        raw.app = App::Raw;
        write(&package.join("program.key"), &raw.to_bytes()).unwrap();
        let e = Verifier::bind(&package).err().expect("another key");
        assert!(e.contains("bound to another program"), "{e}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// ★ A package of any one-card compression holds the VM's own files for two cards, its key pins the pair
    /// file, and `check` holds both to the VM's bytes. A range proof's compression is the pinned file's: a
    /// header that states another is refused, the package's own too, and nothing is read of a file that is
    /// not the pinned one. A one-card proof is read as before, the two files absent or not.
    #[cfg(not(feature = "test-security"))]
    #[test]
    fn a_package_holds_the_vms_two_card_files() {
        const CASE: &str = "TWO_CARD_PACKAGE_CASE";
        const CASES: [&str; 4] = ["whole", "another pair file", "neither file", "another pin"];
        let name = "lfm::program_key::tests::a_package_holds_the_vms_two_card_files";
        let Ok(case) = std::env::var(CASE) else {
            for case in CASES {
                bound_files::alone(name, &[(CASE, case.as_ref())]);
            }
            return;
        };
        let elf = include_bytes!("testdata/basic-program.elf");
        let dir = std::env::temp_dir().join(format!("two-card-package-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let vm = VmKey::of_this_build(None).unwrap();
        let level = ProofCompression::Four;
        let package = dir.join("guest.pkg");
        for (level, package) in [
            (ProofCompression::Two, dir.join("two.pkg")),
            (level, package.clone()),
        ] {
            let new = NewProgram {
                elf,
                app: App::Raw,
                output_len: Some(0),
                compression: level,
                inputs: &[],
                tiers: None,
                shared: None,
            };
            let made = create(&vm, &new, &package).expect("made");
            let two = made.two_cards.expect("this build's");
            assert_eq!(two.compression, ProofCompression::Three);
            let held = check(&package, &[], None, false).expect("held");
            assert_eq!(held.two_cards, Some(two));
        }
        let vms = ladder::two_card_files().unwrap().unwrap();
        let [pairs, list] = [RANGE_TIERS, W_LIST].map(|f| package.join("files").join(NAMES[f]));
        assert!(read(&pairs).unwrap() == vms.pairs && read(&list).unwrap() == vms.list);
        let refused = |word: &str| {
            let e = check(&package, &[], None, false).err().expect(word);
            assert!(e.contains(word), "{word}: {e}");
        };
        let changed = |bytes: &[u8]| {
            let mut bytes = bytes.to_vec();
            bytes[100] ^= 1;
            bytes
        };
        // The two bytes after a proof's magic: its form, and the compression it states.
        use super::super::last_level::{CLUSTER_COMPRESSION_FILE_VERSION, block_file_version};
        let head = |form: u8, compression: ProofCompression| -> Vec<u8> {
            [&b"LVBLOCK3"[..], &[form, compression.code()], &[0; 64]].concat()
        };
        let range = |c| head(CLUSTER_COMPRESSION_FILE_VERSION, c);
        let one = |c| head(block_file_version(c), c);
        let says = |verifier: &Verifier, proof: &[u8]| verifier.verify(proof).unwrap_err();
        let states = "block proof compression level";
        match case.as_str() {
            "whole" => {
                let verifier = Verifier::bind(&package).expect("bound");
                for c in [ProofCompression::One, ProofCompression::Two, level] {
                    let e = says(&verifier, &range(c));
                    assert!(e.contains(states) && e.contains("expected 3"), "{c}: {e}");
                }
                let e = says(&verifier, &one(ProofCompression::Three));
                assert!(e.contains(states) && e.contains("expected 4"), "{e}");
                for proof in [range(ProofCompression::Three), one(level)] {
                    let e = says(&verifier, &proof);
                    assert!(!e.contains(states), "past the header: {e}");
                }
            }
            "another pair file" => {
                std::fs::write(&list, changed(vms.list)).unwrap();
                refused("w.list is not the VM's own");
                std::fs::write(&list, vms.list).unwrap();
                // Another file of the same rule: its first entry is gone.
                let mut file = TierFile::from_bytes(vms.pairs).unwrap();
                file.entries.remove(0);
                std::fs::write(&pairs, file.to_bytes()).unwrap();
                refused("range.tiers is not the VM's own");
                let verifier = Verifier::bind(&package).expect("bound");
                let e = says(&verifier, &range(ProofCompression::Three));
                assert!(e.contains("is not the one the verifier key pins"), "{e}");
            }
            "neither file" => {
                std::fs::remove_file(&pairs).unwrap();
                std::fs::remove_file(&list).unwrap();
                refused("range.tiers");
                let verifier = Verifier::bind(&package).expect("bound");
                let e = says(&verifier, &one(level));
                assert!(!e.contains("range.tiers"), "{e}");
                let e = says(&verifier, &range(ProofCompression::Three));
                assert!(e.contains("range.tiers"), "{e}");
            }
            "another pin" => {
                let at = package.join("program.key");
                let mut key = ProgramKey::from_bytes(&read(&at).unwrap()).unwrap();
                key.key = key.key.with_designb_range_tiers([7; 32]);
                std::fs::write(&at, key.to_bytes()).unwrap();
                refused("pins a range tier file that is not made from the ELF alone");
            }
            other => panic!("no case {other}"),
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A tool: packages beside `TWO_CARD_PACKAGE` whose two-card files lack what a block needs, each pinned
    /// again, so that a coordinator and a worker meet a block two cards cannot prove. `TWO_CARD_ROWS` has the
    /// rows by chip of the block's two leaves, a line each. The VM's two files are named by the environment.
    /// - `no-pair`: the pair file without the entry of those two leaves' wraps.
    /// - `no-size`: the list with its first sizes alone, too small for them, and the pairs of those.
    #[cfg(not(feature = "test-security"))]
    #[test]
    #[ignore = "a tool: writes packages for a run on a card"]
    fn packages_that_lack_an_entry() {
        use super::super::designb_tier::tier_rows;
        let path = |name: &str| PathBuf::from(std::env::var(name).expect("a path"));
        let made = path("TWO_CARD_PACKAGE");
        let vms = ladder::two_card_files().unwrap().unwrap();
        let list = cluster_levels::WList::from_bytes(vms.list).unwrap();
        let pairs = TierFile::from_bytes(vms.pairs).unwrap();
        let bits = cluster_levels::WPlanBits::of_format();
        let rows = String::from_utf8(read(&path("TWO_CARD_ROWS")).unwrap()).unwrap();
        let rows = rows.lines().map(|line| {
            let rows: Vec<usize> = line.split(',').map(|x| x.trim().parse().unwrap()).collect();
            rows.try_into().expect("13 chips")
        });
        let rows: Vec<[usize; 13]> = rows.collect();
        let gone = cluster_levels::pair_of_rows(rows.try_into().expect("two leaves")).unwrap();
        let write = |name: &str, list: Vec<u8>, pairs: TierFile| {
            let package = made.with_file_name(name);
            std::fs::create_dir_all(package.join("files")).unwrap();
            for file in std::fs::read_dir(made.join("files")).unwrap().flatten() {
                let to = package.join("files").join(file.file_name());
                std::fs::copy(file.path(), to).unwrap();
            }
            std::fs::copy(made.join("guest.elf"), package.join("guest.elf")).unwrap();
            let pairs = pairs.to_bytes();
            std::fs::write(package.join("files").join(NAMES[W_LIST]), list).unwrap();
            std::fs::write(package.join("files").join(NAMES[RANGE_TIERS]), &pairs).unwrap();
            let mut key =
                ProgramKey::from_bytes(&read(&made.join("program.key")).unwrap()).unwrap();
            key.key = key.key.with_designb_range_tiers(TierFile::digest(&pairs));
            std::fs::write(package.join("program.key"), key.to_bytes()).unwrap();
        };
        let mut kept = pairs.entries.clone();
        kept.retain(|e| e.l1 != gone);
        assert_eq!(kept.len() + 1, pairs.entries.len());
        let kept = TierFile::new_at(2, pairs.rule.clone(), kept).unwrap();
        write("no-pair.pkg", vms.list.to_vec(), kept);

        let mut entries = list.entries().to_vec();
        entries.sort_by_key(|e| tier_rows(&e.l1));
        entries.truncate(2);
        let few = cluster_levels::WList::new(entries).unwrap();
        let three = ProofCompression::Three;
        let rule = cluster_levels::w_rule(three.stop(), three.last(), 2, &few.digest(), &bits);
        let kept = TierFile::new_at(2, rule, pairs.entries[..1].to_vec()).unwrap();
        write("no-size.pkg", few.to_bytes(), kept);
    }

    /// ★ The verify of a real two-card proof under its package makes no join program: it takes the last level
    /// from the pair's entry. The proof with another compression in its header, or with a byte changed
    /// anywhere, is refused. `TWO_CARD_PACKAGE` is the ethrex guest's package, `TWO_CARD_PROOF` a proof.
    #[cfg(not(feature = "test-security"))]
    #[test]
    #[ignore = "needs a two-card proof made on a card, and its package"]
    fn a_two_card_verify_makes_no_join() {
        let path = |name: &str| PathBuf::from(std::env::var(name).expect("a path"));
        let verifier = Verifier::bind(&path("TWO_CARD_PACKAGE")).expect("bound");
        let proof = read(&path("TWO_CARD_PROOF")).expect("a proof");
        assert!(BlockLevelsFile::is_range_published(&proof));
        verifier.verify_ethrex(&proof, None).expect("verified");
        let joins = &cluster_levels::JOINS_DERIVED;
        assert_eq!(joins.load(std::sync::atomic::Ordering::SeqCst), 0);
        assert_eq!(proof[9], ProofCompression::Three.code());
        for code in [1, 2, 4, 5] {
            let mut other = proof.clone();
            other[9] = code;
            let e = verifier.verify_ethrex(&other, None).unwrap_err();
            assert!(e.contains("expected 3"), "{code}: {e}");
        }
        for at in (10..proof.len()).step_by(proof.len() / 40) {
            let mut other = proof.clone();
            other[at] ^= 1;
            assert!(verifier.verify_ethrex(&other, None).is_err(), "byte {at}");
        }
    }

    /// ★ A tier file without its largest entry is refused where a package is made and where one is checked,
    /// whatever program it is for; at compression 1, whose files can hold none, it is taken. Beside a tier
    /// file given, an input is run.
    #[cfg(not(feature = "test-security"))]
    #[test]
    fn a_tier_file_without_the_largest_entry_makes_and_passes_no_package() {
        let name = "lfm::program_key::tests::a_tier_file_without_the_largest_entry_makes_and_passes_no_package";
        if !bound_files::alone(name, &[]) {
            return;
        }
        let elf = output_slot::tests::digest_guest();
        let dir = std::env::temp_dir().join(format!("no-top-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let vm = VmKey::of_this_build(None).unwrap();
        let without_the_top = |level: ProofCompression| {
            let whole = ladder::file(level).unwrap().expect("the VM's");
            let mut file = TierFile::from_bytes(whole).unwrap();
            let rows = |e: &super::super::designb_tier::TierEntry| {
                super::super::designb_tier::tier_rows(&e.l1)
            };
            let top = file.entries.iter().map(rows).max().unwrap();
            file.entries.retain(|e| rows(e) < top);
            file.to_bytes()
        };
        let new = |level, tiers, inputs| NewProgram {
            elf: &elf,
            app: App::Digest,
            output_len: None,
            compression: level,
            inputs,
            tiers,
            shared: None,
        };
        let four = without_the_top(ProofCompression::Four);
        let at = |name: &str| dir.join(name);
        let made = create(
            &vm,
            &new(ProofCompression::Four, Some(&four), &[]),
            &at("no"),
        );
        let e = made.err().expect("no largest entry");
        assert!(
            e.contains("no entry of the tier file holds the most rows"),
            "{e}"
        );
        assert!(!at("no").exists());
        // The same file in a package whose key pins it.
        create(&vm, &new(ProofCompression::Four, None, &[]), &at("vms")).expect("the VM's");
        let mut key =
            ProgramKey::from_bytes(&read(&at("vms").join("program.key")).unwrap()).unwrap();
        key.key = key.key.with_designb_tiers(TierFile::digest(&four));
        let e = key
            .check(&elf, (&four, None), &[], None, false)
            .unwrap_err();
        assert!(
            e.contains("no entry of the tier file holds the most rows"),
            "{e}"
        );
        let one = without_the_top(ProofCompression::One);
        let input = [b"an output".to_vec()];
        create(
            &vm,
            &new(ProofCompression::One, Some(&one), &input),
            &at("one"),
        )
        .expect("taken");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Every body of the run of `elf` on `input`, three of their ids, and shared files whose ROM holds the
    /// others, with the VM's empty macro library.
    pub(super) fn shared_but_three(elf: &[u8], input: &[u8]) -> (SharedFiles, RomMap, Vec<u128>) {
        let program = Elf::load(elf).unwrap();
        let statement = counted(&program, elf, input.to_vec()).unwrap();
        let mut builder = TierBuilder::new(ProofCompression::Four.code()).unwrap();
        let key = VerifierKey::from_elf(elf).unwrap();
        builder.anchor_on(elf, statement.view(), &key).unwrap();
        let all = builder.anchor_bodies().unwrap();
        let mut ids: Vec<u128> = all.keys().copied().collect();
        ids.sort_unstable();
        let rest = ids.split_off(3);
        let rom = own_file(&part(&all, &rest));
        let shared = SharedFiles::of(rom, vm_files().1).expect("shared files");
        (shared, all, ids)
    }

    /// ★ A macro library whose record names a body the shared ROM lacks is refused when the two are read, on
    /// every command: no package is made over them, whose proofs its verifier would refuse.
    #[test]
    fn shared_macros_name_only_the_shared_roms_bodies() {
        let elf = output_slot::tests::digest_guest();
        let plan = host::tests::plan_with_macro_groups(&elf);
        let mut bodies = host::derived_bodies(&plan).expect("the bodies");
        let (macros, named) = sched2::macros_of(&plan);
        SharedFiles::of(own_file(&bodies), macros.clone()).expect("a ROM of every body");
        let h = named.first().expect("a macro names a body");
        bodies.remove(h).expect("a body of the plan");
        let e = SharedFiles::of(own_file(&bodies), macros).err();
        let e = e.expect("a record names a body the ROM lacks");
        assert!(
            e.contains("the shared macro library: under the ROM beside it"),
            "{e}"
        );
        assert!(e.contains(&format!("{h:032x}")), "{e}");
    }

    /// The bodies `ids` of `all`.
    pub(super) fn part(all: &RomMap, ids: &[u128]) -> RomMap {
        ids.iter().map(|h| (*h, all[h].clone())).collect()
    }

    /// ★ A ROM shared by programs: the package holds the bodies the program's run needs and the ROM
    /// lacks, in a file its key pins. The check derives them again and refuses the package without the
    /// shared files, with another file of own bodies, and with one that lacks a body of the run; the
    /// key has one encoding, and none without a shared ROM.
    #[test]
    fn a_package_over_a_shared_rom_holds_its_own_bodies() {
        let name = "lfm::program_key::tests::a_package_over_a_shared_rom_holds_its_own_bodies";
        if !bound_files::alone(name, &[]) {
            return;
        }
        let elf = output_slot::tests::digest_guest();
        // The second run is longer, so level 1 has other templates.
        let inputs = [b"an output".to_vec(), vec![7; 5000]];
        let (shared, all, own) = shared_but_three(&elf, &inputs[0]);
        let part = |ids: &[u128]| part(&all, ids);
        let e = SharedFiles::of(own_file(&part(&[])), vm_files().1);
        let e = e.err().expect("an empty ROM");
        assert!(e.contains("no body"), "{e}");

        let dir = std::env::temp_dir().join(format!("shared-rom-{}", std::process::id()));
        let package = dir.join("guest.pkg");
        let new = NewProgram {
            elf: &elf,
            app: App::Digest,
            output_len: None,
            compression: ProofCompression::Four,
            inputs: &inputs[..1],
            tiers: None,
            shared: Some(&shared),
        };
        let vm = VmKey::of_this_build(None).unwrap();
        let made = create(&vm, &new, &package).expect("made");
        assert_eq!(made.own_bodies, 3);
        let held = check(&package, new.inputs, Some(&shared), false).expect("held");
        assert_eq!((held.key, held.own_bodies, held.runs), (made.key, 3, 1));
        let e = check(&package, new.inputs, None, false)
            .err()
            .expect("no shared files");
        assert!(e.contains("pins a ROM"), "{e}");

        let key = || ProgramKey::from_bytes(&read(&package.join("program.key")).unwrap()).unwrap();
        assert_eq!(key().key.designb_rom(), Some(shared.rom));
        let tiers = read(&package.join("files/one-card.tiers")).unwrap();
        let with = |own: &[u8], pin| {
            let mut key = key();
            key.own_bodies = pin;
            let files = (&tiers[..], Some(own));
            key.check(&elf, files, new.inputs, Some(&shared), false)
                .unwrap_err()
        };
        let pin = |file: &[u8]| Some(host::index_pin(file).unwrap());
        let two = own_file(&part(&own[1..]));
        let e = with(&two, key().own_bodies);
        assert!(e.contains("not the one the program key pins"), "{e}");
        let e = with(&two, pin(&two));
        assert!(e.contains("in no file of the package"), "{e}");
        let of_rom = shared.bodies.keys().next().expect("a body");
        let twice = own_file(&part(&[&own[..], &[*of_rom]].concat()));
        let e = with(&twice, pin(&twice));
        assert!(e.contains("is the ROM's too"), "{e}");
        let e = with(&two, None);
        assert!(e.contains("goes with a shared ROM"), "{e}");
        // Made from two runs, it is checked with the same two and not with one of them.
        let both = NewProgram {
            inputs: &inputs,
            ..new
        };
        let from_both = dir.join("both.pkg");
        let two_runs = create(&vm, &both, &from_both).expect("made from two runs");
        assert!(two_runs.own_bodies > 3, "{}", two_runs.own_bodies);
        let held = check(&from_both, &inputs, Some(&shared), false).expect("held to both runs");
        assert_eq!(
            (held.own_bodies, held.runs),
            (two_runs.own_bodies, inputs.len())
        );
        let e = check(&from_both, &inputs[..1], Some(&shared), false).err();
        let e = e.expect("a run is missing");
        assert!(e.contains("come from none of the runs checked"), "{e}");
        assert!(e.contains("give every --input"), "{e}");

        // The key's encoding: a pin of own bodies stands only beside a pinned ROM.
        assert_eq!(
            key().to_bytes(),
            read(&package.join("program.key")).unwrap()
        );
        let mut bare = self::program(b"elf", |k| k);
        bare.own_bodies = Some([7; 32]);
        let e = ProgramKey::from_bytes(&bare.to_bytes()).unwrap_err();
        assert!(e.contains("no shared ROM"), "{e}");
        let mut old = key().to_bytes();
        old[7] = 1;
        let e = ProgramKey::from_bytes(&old).unwrap_err();
        assert!(e.contains("program key of version 1"), "{e}");

        // Making and checking packages over a shared ROM left this process free to bind one.
        let verifier = Verifier::bind(&package).expect("bound in the process that made it");
        assert_eq!(verifier.key(), made.key);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
