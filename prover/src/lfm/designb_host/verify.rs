//! Design B's verifier for level 1: the digested instruction columns at the proof's own points,
//! from the release key's ROM of bodies and a per-block schedule, with no level-1 program
//! compiled, laid out or built.
//!
//! * The key ([`ReleaseKey`]): every level-1 body (a column template: per chip, each cell a
//!   constant or a word plus an offset) by its template id. Read once per process from the file
//!   [`KEY_ENV`] names. The walk derives the template of each leaf it emits: it compares it in full
//!   with the key's, and uses its own where the key holds none. A template that a record names and
//!   the ROM does not hold is refused by name.
//! * The schedule ([`level1_schedule`]): per leaf of level 1, its template id and its words
//!   (write base, B3L base, B2L base, outside words, value slots). ONE function: the walk
//!   (`sched2`), in every `canon-tiers` build (which `designb-v3` implies). A build without it
//!   refuses.
//! * The layout is the prover's: the same affine runs ([`super::affine_runs`]) and pages
//!   ([`super::layout`]) as [`super::order_fast_full`], B3L in emission order
//!   ([`super::B3L_PAGED`]).
//! * The values: each paged chip table's columns at its point as page sums
//!   ([`super::eval_chip`] on the pages inside the table, cut where a page straddles two
//!   tables); the B3L chip's tables from its rows in emission order, made from the bodies; the
//!   fixed tables as the pieces fold makes them ([`super::super::pieces::fixed_sums`]).

use std::sync::{Arc, OnceLock};

use rayon::prelude::*;

use super::super::pieces::{LevelFrame, fixed_sums};
use super::super::wlfm::{ProgramRows, TableRows, TableSource, WlfmArtifacts};
use super::{Body, Entry, NONE, NUM_CHIPS, Page, RomMap, compiler};
use crate::tables::types::{FE, FEE};

/// The environment variable that names the release key's level-1 ROM file (`DBROM005`).
pub(crate) const KEY_ENV: &str = "LAMBDA_DESIGNB_KEY";

/// The environment variable that names the release macros of K and C groups (`DBMAC006`,
/// [`super::sched2::MacroFile`]). Unset: every group is emitted (the walk as before).
#[cfg(feature = "canon-tiers")]
pub(crate) const MACROS_ENV: &str = "LAMBDA_DESIGNB_MACROS";

/// The release macros [`MACROS_ENV`] names, read once a process: (path, file).
#[cfg(feature = "canon-tiers")]
type LoadedMacros = (String, super::sched2::MacroFile);

/// The release macros [`MACROS_ENV`] names, read up to their header once a process and the header
/// checked against its stated digest, nothing parsed: (path, header digest, the top until
/// [`release_macros`] parses it).
#[cfg(feature = "canon-tiers")]
type ReadMacros = (
    String,
    super::sched2::MacroDigest,
    std::sync::Mutex<Option<super::sched2::MacroTop>>,
);

#[cfg(feature = "canon-tiers")]
fn macros_as_read() -> Result<Option<&'static ReadMacros>, String> {
    static TOP: OnceLock<Result<Option<ReadMacros>, String>> = OnceLock::new();
    TOP.get_or_init(|| match super::super::bound_files::named(MACROS_ENV) {
        Some(path) => {
            let top = super::sched2::MacroTop::of_path(&path)
                .map_err(|e| format!("the design B release macros {}: {e}", path.display()))?;
            let path = path.display().to_string();
            Ok(Some((path, top.digest, std::sync::Mutex::new(Some(top)))))
        }
        None => Ok(None),
    })
    .as_ref()
    .map(Option::as_ref)
    .map_err(Clone::clone)
}

/// The header digest of the release macros [`MACROS_ENV`] names (checked against the file, its
/// header not parsed); `None` when the variable is unset.
#[cfg(feature = "canon-tiers")]
pub(crate) fn release_macros_digest() -> Result<Option<[u8; 32]>, String> {
    Ok(macros_as_read()?.map(|(_, d, _)| *d))
}

/// The release macros [`MACROS_ENV`] names, their header parsed once a process from the top
/// [`macros_as_read`] read. A verify entry asks [`check_macros_pin`] first, which parses only a
/// header the verifier key pins; a caller with no key (a prover, a release tool) parses its own.
#[cfg(feature = "canon-tiers")]
pub(crate) fn release_macros() -> Result<Option<&'static LoadedMacros>, String> {
    static MACROS: OnceLock<Result<Option<LoadedMacros>, String>> = OnceLock::new();
    MACROS
        .get_or_init(|| {
            let Some((path, _, top)) = macros_as_read()? else {
                return Ok(None);
            };
            let t = std::time::Instant::now();
            let top = top
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take()
                .ok_or_else(|| {
                    format!("the design B release macros {path}: its header was parsed already")
                })?;
            let m = super::sched2::MacroFile::of_top(top)
                .map_err(|e| format!("the design B release macros {path}: {e}"))?;
            eprintln!(
                "DBV MACROS: {} K / C / E macros indexed in {:.0} ms from {path} (header \
                 digest {}; a record is read, hashed, decoded and checked on first use)",
                m.len(),
                t.elapsed().as_secs_f64() * 1e3,
                hex32(&m.digest)
            );
            Ok(Some((path.clone(), m)))
        })
        .as_ref()
        .map(Option::as_ref)
        .map_err(Clone::clone)
}

/// ★ Every release macro as a verify uses it ([`super::sched2::units::check_macros`]), under the
/// release ROM, and under layout v3 its closed items
/// ([`super::sched2::kcclose::ClosedLib::check_every`]): the release's own check, since a verify
/// checks only the records its block asks for. Returns the number of records.
#[cfg(all(
    feature = "parallel",
    feature = "canon-tiers",
    not(feature = "blake2b-320")
))]
pub(crate) fn check_every_release_macro() -> Result<usize, String> {
    let rom = release_key()?.ok_or("no design B ROM (LAMBDA_DESIGNB_KEY)")?;
    let (path, file) =
        release_macros()?.ok_or("no design B release macros (LAMBDA_DESIGNB_MACROS)")?;
    let named = |e: String| format!("the design B release macros {path}: {e}");
    let n = super::sched2::units::check_macros(file, &rom.rom, &rom.facts).map_err(named)?;
    let lib = super::sched2::kcclose::closed_lib()?.ok_or("no release macros")?;
    let closed = lib.check_every(file.keys()).map_err(named)?;
    if closed != n {
        return Err(named(format!("{closed} records closed of {n}")));
    }
    Ok(n)
}

#[cfg(feature = "canon-tiers")]
fn hex32(d: &[u8; 32]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// Whether [`check_macros_pin`] accepted the release macros against the verifier key.
#[cfg(feature = "canon-tiers")]
static MACROS_PINNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// ★ The release macros ([`MACROS_ENV`]) are taken only if the verifier key pins their digest
/// (a version-3 key, [`super::super::verifier_key::VerifierKey::designb_macros`]). A macro file
/// with no key, under a key that pins none, or whose digest is not the pinned one is refused by
/// name, BEFORE its header is parsed ([`release_macros`] parses only after the pin held). A key's
/// pin with no macro file given is fine (every group is emitted). Without `canon-tiers` the walk
/// is not built and no macro is read.
pub(crate) fn check_macros_pin(
    key: Option<&super::super::verifier_key::VerifierKey>,
) -> Result<(), String> {
    #[cfg(feature = "canon-tiers")]
    if let Some((path, digest, _)) = macros_as_read()? {
        // The pin is compared with the digest of the header as read, before the header is
        // parsed: the parser only reads a header the key vouches for.
        macros_pin_holds(path, digest, key)?;
        release_macros()?;
        MACROS_PINNED.store(true, std::sync::atomic::Ordering::SeqCst);
    }
    #[cfg(not(feature = "canon-tiers"))]
    let _ = key;
    Ok(())
}

/// [`check_macros_pin`]'s rule: the release macros of digest `digest` (the file at `path`) against
/// the pin of `key`. It touches no state and is built in every test set, so each refusal is
/// tested without the release files.
#[cfg(any(test, feature = "canon-tiers"))]
fn macros_pin_holds(
    path: &str,
    digest: &[u8; 32],
    key: Option<&super::super::verifier_key::VerifierKey>,
) -> Result<(), String> {
    let hex = |d: &[u8; 32]| d.iter().map(|b| format!("{b:02x}")).collect::<String>();
    match key.and_then(|k| k.designb_macros()) {
        Some(pin) if pin == *digest => Ok(()),
        Some(pin) => Err(format!(
            "the design B release macros {path} (digest {}) are not the ones the verifier key \
             pins ({}): refused",
            hex(digest),
            hex(&pin)
        )),
        None => Err(format!(
            "the design B release macros {path} (digest {}): the verifier key pins no release \
             macros: refused",
            hex(digest)
        )),
    }
}

/// ★ The level-1 ROM ([`KEY_ENV`]) is taken only if the verifier key pins the index digest of the
/// bytes this process read ([`rom_index`]; a version-6 key,
/// [`super::super::verifier_key::VerifierKey::designb_rom`]): a ROM under no key, under a key that
/// pins none, whose index does not read or is not the pinned one is refused by name, BEFORE one
/// of its bodies is parsed ([`pin_then_parse`]); the parser then holds each body to its index
/// digest, so it only ever takes bytes the key vouches for. A file that holds the pin is parsed here (once a process),
/// so one that does not parse is refused here too. The path is never read again: the digest is
/// of the bytes [`rom_as_read`] read, the same bytes [`parse_rom`] then takes. No ROM given:
/// nothing (the key's pin, if any, names no file in use).
pub(crate) fn check_rom_pin(
    key: Option<&super::super::verifier_key::VerifierKey>,
) -> Result<(), String> {
    match rom_as_read()? {
        Some(file) => pin_then_parse(file, key.and_then(|k| k.designb_rom()), || {
            release_key().map(|_| ())
        }),
        None => Ok(()),
    }
}

/// [`check_rom_pin`]'s order: the digest of the file's bytes against the key's `pin` first, and
/// only a file that holds it reaches `parse`.
fn pin_then_parse(
    file: &RomRead,
    pin: Option<[u8; 32]>,
    parse: impl FnOnce() -> Result<(), String>,
) -> Result<(), String> {
    let digest = file.digest.as_ref().map_err(|e| {
        format!(
            "the design B level-1 ROM {}: {e}: refused before any body is read",
            file.path
        )
    })?;
    rom_pin_holds(&file.path, digest, pin)?;
    parse()
}

/// [`check_rom_pin`]'s rule: the parsed ROM's digest `digest` (of the file at `path`) against the
/// key's `pin`.
fn rom_pin_holds(path: &str, digest: &[u8; 32], pin: Option<[u8; 32]>) -> Result<(), String> {
    let hex = |d: &[u8; 32]| d.iter().map(|b| format!("{b:02x}")).collect::<String>();
    match pin {
        Some(pin) if pin == *digest => Ok(()),
        Some(pin) => Err(format!(
            "the design B level-1 ROM {path} (digest {}) is not the one the verifier key pins \
             ({}): refused",
            hex(digest),
            hex(&pin)
        )),
        None => Err(format!(
            "the design B level-1 ROM {path} (digest {}): the verifier key pins no ROM (a \
             version-6 key): refused",
            hex(digest)
        )),
    }
}

/// The K / C bundle `b` of `path` was made for the release `key` is of: its ELF, ROM and macros.
#[cfg(all(feature = "parallel", feature = "canon-tiers"))]
pub(crate) fn bundle_is_for(
    path: &str,
    b: &super::super::kc_bundle::KcBundle,
    key: &super::super::verifier_key::VerifierKey,
) -> Result<(), String> {
    use super::super::kc_bundle::hex;
    let ids = [
        ("ELF", Some(*key.elf_digest().as_bytes()), b.ids.elf),
        ("ROM", key.designb_rom(), b.ids.rom),
        ("release macros", key.designb_macros(), b.ids.macros),
    ];
    for (what, keyed, made) in ids {
        if keyed != Some(made) {
            return Err(format!(
                "the design B K / C bundle {path} was made for another {what} ({}; the verifier \
                 key's {}): refused",
                hex(&made),
                keyed.map_or("none".into(), |k| hex(&k))
            ));
        }
    }
    Ok(())
}

/// [`check_kc_pin`]'s rule for a bundle given under a key that pins one: the parsed bytes' digest
/// is the key's `pin`, and the bundle was made for the key's release ([`bundle_is_for`]). It
/// touches no state, so the release gate asks it before it reads a proof.
#[cfg(all(feature = "parallel", feature = "canon-tiers"))]
pub(crate) fn kc_pin_holds(
    path: &str,
    b: &super::super::kc_bundle::KcBundle,
    pin: [u8; 32],
    key: &super::super::verifier_key::VerifierKey,
) -> Result<(), String> {
    use super::super::kc_bundle::hex;
    if pin != b.file_digest {
        return Err(format!(
            "the design B K / C bundle {path} (digest {}) is not the one the verifier key pins \
             ({}): refused",
            hex(&b.file_digest),
            hex(&pin)
        ));
    }
    bundle_is_for(path, b, key)
}

/// ★ kcsound stage 3: the K / C bundle ([`super::super::kc_bundle::KC_BUNDLE_ENV`]) is taken only
/// under a version-7 verifier key that pins the digest of the bytes this process parsed
/// ([`super::super::verifier_key::VerifierKey::designb_kc_bundle`]); a key that pins one needs the
/// bundle given. A bundle under a key that pins none (a version-6 key), a pin with no bundle, a
/// bundle whose parsed bytes are not the pinned ones, or one made for another release (its ELF,
/// ROM or macros ids against the key's own pins) is refused by name. Accepted, the walk runs its
/// K / C replay ([`super::sched2::KcWalk`]). Without the walk (no `canon-tiers`) nothing is read.
/// Returns the [`KcPin`] the entry passes down to its walk ([`level1_schedule`]).
pub(crate) fn check_kc_pin<'a>(
    key: Option<&super::super::verifier_key::VerifierKey>,
    took: &'a ByKey,
) -> Result<KcPin<'a>, String> {
    #[cfg(all(feature = "parallel", feature = "canon-tiers"))]
    {
        use super::super::kc_bundle::{KC_BUNDLE_ENV, KC_PINNED, hex, release_bundle};
        let pin = key.and_then(|k| k.designb_kc_bundle());
        match (release_bundle()?, pin) {
            (None, None) => {}
            (Some((path, b)), None) => {
                return Err(format!(
                    "the design B K / C bundle {path} (digest {}): the verifier key pins no K / C \
                     bundle (a version-6 key): refused",
                    hex(&b.file_digest)
                ));
            }
            (None, Some(pin)) => {
                return Err(format!(
                    "the verifier key pins a design B K / C bundle ({}) but none is given \
                     ({KC_BUNDLE_ENV}): refused",
                    hex(&pin)
                ));
            }
            (Some((path, b)), Some(pin)) => {
                kc_pin_holds(path, b, pin, key.expect("a pin has a key"))?;
                KC_PINNED.store(true, std::sync::atomic::Ordering::SeqCst);
            }
        }
    }
    #[cfg(not(all(feature = "parallel", feature = "canon-tiers")))]
    let _ = key;
    Ok(KcPin(Pass::First, took))
}

/// ★ A verify entry checked its key's K / C pin ([`check_kc_pin`], called by the two verify
/// entries alone): the one way a walk gets a K / C mode (review R-KCREPLAY-RO C2). The field is
/// private, so only this module makes one; the entry passes it down to its walk
/// ([`level1_schedule`]). A walk without it (a diagnostic: the lean_plan example's key rows) runs
/// with no bundle, whatever a verify earlier in the same process pinned.
#[derive(Clone, Copy, Debug)]
pub(crate) struct KcPin<'a>(Pass, &'a ByKey);

/// What a verify's walks took by key alone, with nothing of the group's own to hold it to: the K / C groups
/// replayed from the pinned bundle's records, the piece calls stamped from its templates and the leaves
/// stamped, those of hint runs too. Written once a walk has walked its groups, or one of them failed, so
/// that every refusal after that can say so. A walk that a panic ends has no count: it stays open.
#[derive(Debug, Default)]
pub(crate) struct ByKey {
    taken: [std::sync::atomic::AtomicUsize; 3],
    open: std::sync::atomic::AtomicUsize,
}

impl ByKey {
    #[cfg_attr(not(feature = "canon-tiers"), allow(dead_code))]
    pub(crate) fn walk_begins(&self) {
        self.open.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }

    /// The walk that began has walked its groups, or refused one, and took `taken`.
    #[cfg_attr(not(feature = "canon-tiers"), allow(dead_code))]
    pub(crate) fn walk_ends(&self, taken: [usize; 3]) {
        for (n, more) in self.taken.iter().zip(taken) {
            n.fetch_add(more, std::sync::atomic::Ordering::SeqCst);
        }
        self.open.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }

    /// The groups, the piece calls and the leaves taken, and whether a walk that takes them never ended;
    /// `None`: nothing was taken by key and every walk ended. Leaves with no piece call are hint runs', which
    /// come from the group's own first hint and not from the release.
    pub(crate) fn taken(&self) -> Option<([usize; 3], bool)> {
        let of = |n: &std::sync::atomic::AtomicUsize| n.load(std::sync::atomic::Ordering::SeqCst);
        let (taken, open) = (
            std::array::from_fn(|i| of(&self.taken[i])),
            of(&self.open) > 0,
        );
        (taken[..2] != [0; 2] || open).then_some((taken, open))
    }
}

/// Which pass of a verify a walk is of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pass {
    /// The one every verify makes: under a pinned bundle the K / C groups are replayed from their records
    /// and the pieces stamped from their templates, by key alone.
    First,
    /// The one after a refusal that a record not fitting its group would give: every group emitted.
    Second,
}

impl<'a> KcPin<'a> {
    /// A first pass's pin with no key checked (tests).
    #[cfg(test)]
    pub(crate) fn for_test(took: &'a ByKey) -> Self {
        Self(Pass::First, took)
    }

    /// What this verify's walks took by key alone.
    pub(crate) fn took(self) -> &'a ByKey {
        self.1
    }

    /// The second pass's pin, once: a second pass has none after it. None either under the full check
    /// or the release gate's arm: there the first walk was already held to every group's emission, and a
    /// record that does not fit is to fail the gate.
    pub(crate) fn second_pass(self) -> Option<Self> {
        #[cfg(all(feature = "parallel", feature = "canon-tiers"))]
        let arm = super::super::kc_bundle::KC_SHADOW_ARM.load(std::sync::atomic::Ordering::SeqCst);
        #[cfg(not(all(feature = "parallel", feature = "canon-tiers")))]
        let arm = false;
        self.second_pass_unless(arm, super::full_check())
    }

    /// [`Self::second_pass`], with the release gate's arm (`arm`) and the full check (`full`) as given.
    pub(crate) fn second_pass_unless(self, arm: bool, full: bool) -> Option<Self> {
        (self.0 == Pass::First && !arm && !full).then_some(Self(Pass::Second, self.1))
    }
}

/// The release key's level-1 part: every body by its template id.
pub(crate) struct ReleaseKey {
    pub(crate) rom: RomMap,
    /// The ids of `rom` that come from the bound program's own file, not from the ROM its key shares
    /// with other programs. A leaf the walk emits is held to such a body like to any other; a macro or
    /// bundle record that names one is refused ([`super::sched2`]'s `local_bodies`).
    #[cfg_attr(not(feature = "canon-tiers"), allow(dead_code))]
    pub(crate) own: std::collections::HashSet<u128>,
    /// Each body's address facts ([`Facts`]), for the schedule's memory premises.
    pub(crate) facts: FactsMap,
    /// The file's index digest ([`rom_index`]; every body is held to it through its index
    /// entry): the verifier key's ROM pin is held to it ([`check_rom_pin`]).
    #[cfg_attr(not(feature = "canon-tiers"), allow(dead_code))]
    pub(crate) file_digest: [u8; 32],
    pub(crate) path: String,
}

#[cfg(feature = "canon-tiers")]
impl ReleaseKey {
    /// The templates a macro or bundle record may name: the ROM's, without the bound program's own. The
    /// walk counts every other one as lacking ([`super::sched2`]'s `local_bodies`).
    fn shared_ids(&self) -> std::collections::HashSet<u128> {
        let shared = |h: &&u128| !self.own.contains(h);
        self.rom.keys().filter(shared).copied().collect()
    }
}

/// The ROM file [`KEY_ENV`] names, as read: its path, its index digest ([`index_pin`]: the index
/// bytes hashed, nothing parsed; an error when the file is too short to hold the index its header
/// counts), and the bytes themselves until [`release_key`] parses them.
pub(crate) struct RomRead {
    path: String,
    digest: Result<[u8; 32], String>,
    read: std::time::Duration,
    bytes: std::sync::Mutex<Option<Vec<u8>>>,
}

impl RomRead {
    fn of(path: String, bytes: Vec<u8>, read: std::time::Duration) -> Self {
        Self {
            path,
            digest: index_pin(&bytes),
            read,
            bytes: std::sync::Mutex::new(Some(bytes)),
        }
    }

    /// The bytes, once: the parser's.
    fn take(&self) -> Option<Vec<u8>> {
        self.bytes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
    }
}

/// The file [`KEY_ENV`] names, read and hashed once a process and not parsed; `None` when the
/// variable is unset. A verify holds its digest to the key's pin before [`release_key`] parses it
/// ([`check_rom_pin`]).
fn rom_as_read() -> Result<Option<&'static RomRead>, String> {
    static FILE: OnceLock<Result<Option<RomRead>, String>> = OnceLock::new();
    FILE.get_or_init(|| match super::super::bound_files::named(KEY_ENV) {
        Some(path) => {
            let t = std::time::Instant::now();
            let bytes = std::fs::read(&path)
                .map_err(|e| format!("the design B release key {}: {e}", path.display()))?;
            let read = t.elapsed();
            Ok(Some(RomRead::of(path.display().to_string(), bytes, read)))
        }
        None => Ok(None),
    })
    .as_ref()
    .map(Option::as_ref)
    .map_err(Clone::clone)
}

/// ★ The bodies of a ROM shared by programs with the ones of the bound program's own file, `own`: a
/// ROM file like it, held to the index digest `pin` of the program key before anything of it is
/// parsed, then to every rule of [`parse_rom`]. Refuses a template both hold. A template neither holds
/// is the walk's to derive, as under a ROM alone. Returns the ids of the program's own too.
fn with_own_bodies(
    mut rom: RomMap,
    own: &[u8],
    pin: &[u8; 32],
) -> Result<(RomMap, std::collections::HashSet<u128>), String> {
    let own = own_bodies_of(own, pin, |h| rom.contains_key(h))?;
    let ids = own.keys().copied().collect();
    rom.extend(own);
    Ok((rom, ids))
}

/// The bodies of a program's own file `own`: its index held to `pin` before anything of it is parsed, then
/// every rule of [`parse_rom`], and no template that the ROM beside it holds (`shared`).
pub(crate) fn own_bodies_of(
    own: &[u8],
    pin: &[u8; 32],
    shared: impl Fn(&u128) -> bool,
) -> Result<RomMap, String> {
    if index_pin(own)? != *pin {
        return Err("not the file the program key pins: refused before any body is read".into());
    }
    let own = parse_rom(own)?;
    match own.keys().find(|h| shared(h)) {
        Some(h) => Err(format!("the template {h:032x} is the ROM's too: refused")),
        None => Ok(own),
    }
}

/// Whether a ROM file is named and was read ([`KEY_ENV`]). Parses nothing.
pub(crate) fn rom_given() -> bool {
    matches!(rom_as_read(), Ok(Some(_)))
}

/// The key [`KEY_ENV`] names, parsed once per process from the bytes [`rom_as_read`] read; `None`
/// when the variable is unset. A verify entry asks [`check_rom_pin`] first, which parses only a
/// file the verifier key pins; a caller with no key (a prover, a release tool) parses its own
/// file.
pub(crate) fn release_key() -> Result<Option<&'static ReleaseKey>, String> {
    static KEY: OnceLock<Result<Option<ReleaseKey>, String>> = OnceLock::new();
    KEY.get_or_init(|| {
        let Some(file) = rom_as_read()? else {
            return Ok(None);
        };
        let path = &file.path;
        let t = std::time::Instant::now();
        let bytes = file.take().ok_or_else(|| {
            format!("the design B release key {path}: its bytes were parsed already")
        })?;
        let rom = parse_rom(&bytes).map_err(|e| format!("the design B release key {path}: {e}"))?;
        let (rom, own) = match super::super::bound_files::own_bodies() {
            None => (rom, Default::default()),
            Some((own, pin)) => {
                let named = |e: String| format!("the program's own bodies {}: {e}", own.display());
                let bytes = std::fs::read(own).map_err(|e| named(e.to_string()))?;
                with_own_bodies(rom, &bytes, pin).map_err(named)?
            }
        };
        let facts = rom.par_iter().map(|(h, b)| (*h, Facts::of(b))).collect();
        eprintln!(
            "DBV KEY: the release key read in {:.0} ms ({} bodies; the index pinned, each body \
             held to its digest and checked; made once a process)",
            (file.read + t.elapsed()).as_secs_f64() * 1e3,
            rom.len()
        );
        Ok(Some(ReleaseKey {
            rom,
            own,
            facts,
            file_digest: file.digest.clone()?,
            path: path.clone(),
        }))
    })
    .as_ref()
    .map(Option::as_ref)
    .map_err(Clone::clone)
}

/// A ROM file as the release build writes it (`DBROM005`, little endian): the magic, the ROM's
/// index digest ([`rom_index`]: what the verifier key's ROM pin holds), the body count, the index
/// (per body, in strictly increasing id order: its template id (u128), its byte length (u64) and
/// the BLAKE3 of its bytes), then the bodies in index order, each its label, instruction count,
/// word count, first value word, and per chip its rows, width and cells (a canonical u64 constant
/// and a u32 word each). `DBROM002` (one digest over every body, recomputed in full on every load)
/// is refused by name.
pub(crate) const ROM_MAGIC: &[u8; 8] = b"DBROM005";

/// Bytes of one index entry: id, length, digest.
const ROM_ENTRY: usize = 16 + 8 + 32;

/// A `DBROM005` file's index as read: each body's id, byte range and digest, and the index digest
/// recomputed over the index and this build's format constants.
pub(crate) struct RomIndex {
    pub(crate) digest: [u8; 32],
    pub(crate) bodies: Vec<(u128, std::ops::Range<usize>, [u8; 32])>,
}

/// ★ The index of a `DBROM005` file and its digest, BLAKE3 over a domain string, the body count,
/// the index bytes, and the format constants a key carries (the canonical tier rule's digest and
/// the release constant list, as `DBROM002`'s digest hashed them): so a ROM made under other
/// constants has another digest. Refuses another magic (`DBROM002` by name), a truncated index, a
/// header digest that is not the one recomputed, ids not strictly increasing, and body lengths
/// that do not tile the rest of the file exactly. Looks at no body's bytes.
pub(crate) fn rom_index(d: &[u8]) -> Result<RomIndex, String> {
    rom_index_of(d, d.len())
}

/// [`rom_index`] of a file of `len` bytes whose header and index `d` begins with.
fn rom_index_of(d: &[u8], len: usize) -> Result<RomIndex, String> {
    let digest = index_pin(d)?;
    let want: [u8; 32] = d[8..40].try_into().expect("32 bytes");
    let n = u64::from_le_bytes(d[40..48].try_into().expect("8 bytes"));
    let index_len = n as usize * ROM_ENTRY;
    let index = &d[48..48 + index_len];
    if digest != want {
        return Err("the ROM index digest differs from its header".into());
    }
    let mut at = 48 + index_len;
    let mut bodies = Vec::with_capacity(index_len / ROM_ENTRY);
    for (b, e) in index.chunks_exact(ROM_ENTRY).enumerate() {
        let h = u128::from_le_bytes(e[..16].try_into().expect("16 bytes"));
        if bodies
            .last()
            .is_some_and(|(l, _, _): &(u128, _, _)| *l >= h)
        {
            return Err(format!(
                "index entry {b} ({h:032x}): the ids are not strictly increasing"
            ));
        }
        let size = u64::from_le_bytes(e[16..24].try_into().expect("8 bytes"));
        let end = usize::try_from(size)
            .ok()
            .and_then(|l| at.checked_add(l))
            .filter(|&end| end <= len)
            .ok_or_else(|| format!("body {b} ({h:032x}): {size} bytes past the file's end"))?;
        bodies.push((h, at..end, e[24..].try_into().expect("32 bytes")));
        at = end;
    }
    if at != len {
        return Err(format!("{} bytes past the last body", len - at));
    }
    Ok(RomIndex { digest, bodies })
}

/// ★ The digest a verifier key's ROM pin holds for the `DBROM005` file `d`: the index bytes hashed
/// ([`index_digest`]) as the header's count delimits them, with nothing else read (no id, length or
/// body looked at), so the pin is checked before any structure of the file is parsed
/// ([`pin_then_parse`]); [`rom_index`] then parses the index of a pinned file. Refuses another magic
/// (`DBROM002` by name) and an index past the file's end.
pub(crate) fn index_pin(d: &[u8]) -> Result<[u8; 32], String> {
    let magic = d.get(..8).ok_or("truncated at byte 0")?;
    if magic == b"DBROM002" {
        return Err(
            "a DBROM002 file (the ROM format before per-body digests): refused; give the release's \
             DBROM005 ROM"
                .into(),
        );
    }
    if magic == b"DBROM003" {
        return Err(
            "a DBROM003 file, whose bodies publish the block's output and read one program's root \
             among the VM's constants: refused; give the release's DBROM005 ROM"
                .into(),
        );
    }
    if magic == b"DBROM004" {
        return Err(
            "a DBROM004 file, whose body ids do not cover a template's width, word count and \
             first value word: refused; give the release's DBROM005 ROM"
                .into(),
        );
    }
    if magic != ROM_MAGIC {
        return Err("not a DBROM005 file".into());
    }
    let n = u64::from_le_bytes(
        d.get(40..48)
            .ok_or("truncated at byte 40")?
            .try_into()
            .expect("8 bytes"),
    );
    let index = usize::try_from(n)
        .ok()
        .and_then(|n| n.checked_mul(ROM_ENTRY))
        .and_then(|l| d.get(48..48usize.checked_add(l)?))
        .ok_or_else(|| format!("an index of {n} bodies past the file's end"))?;
    Ok(index_digest(n, index))
}

/// ★ A `DBROM005` file's bodies ([`rom_index`] first): each body's bytes held to its index digest,
/// then parsed and checked on its own, beside the others ([`parse_body`]). Every rule `DBROM002`'s
/// reader checked on one body holds here per body; the order and the digest over all bodies are
/// the index's (the release tool runs the whole-ROM checks before it writes the file).
pub(crate) fn parse_rom(d: &[u8]) -> Result<RomMap, String> {
    let index = rom_index(d)?;
    let bodies = index
        .bodies
        .par_iter()
        .enumerate()
        .map(|(b, (h, range, digest))| {
            let bytes = &d[range.clone()];
            if blake3::hash(bytes).as_bytes() != digest {
                return Err(format!(
                    "body {b} ({h:032x}): its bytes are not its index digest's"
                ));
            }
            parse_body(b, *h, bytes).map(|body| (*h, Arc::new(body)))
        })
        .collect::<Result<Vec<_>, String>>()?;
    let mut rom = RomMap::with_capacity_and_hasher(bodies.len(), Default::default());
    rom.extend(bodies);
    Ok(rom)
}

/// One body's bytes ([`parse_rom`]'s layout), stored under id `h` (body `b` of the index): refuses
/// a truncated or overlong body, a chip whose cells are not rows times width, a cell whose word is
/// past the body's words, value words that start past them, more words than its cells can name, a
/// constant that is not below the field's modulus (each constant has one encoding), and a body that
/// is not its id's template ([`super::body_id`]). Every length is checked against the bytes left
/// before anything is reserved for it, and no sum or product of lengths can wrap.
fn parse_body(b: usize, h: u128, d: &[u8]) -> Result<Body, String> {
    /// The Goldilocks modulus.
    const P: u64 = 0xffff_ffff_0000_0001;
    let mut at = 0usize;
    let mut take = |n: usize| -> Result<&[u8], String> {
        let s = at
            .checked_add(n)
            .and_then(|end| d.get(at..end))
            .ok_or_else(|| format!("body {b} ({h:032x}): truncated at byte {at}"))?;
        at += n;
        Ok(s)
    };
    let u32_ = |s: &[u8]| u32::from_le_bytes(s.try_into().expect("4 bytes"));
    let u64_ = |s: &[u8]| u64::from_le_bytes(s.try_into().expect("8 bytes"));
    let ll = u32_(take(4)?) as usize;
    // The label and the instruction count are diagnostics: only the test harnesses keep them.
    let _label = take(ll)?;
    #[cfg(test)]
    let label: &'static str = Box::leak(
        String::from_utf8_lossy(_label)
            .into_owned()
            .into_boxed_str(),
    );
    let _n_instrs = u32_(take(4)?);
    let n_words = u32_(take(4)?);
    let val0 = u32_(take(4)?);
    // The value words start among the body's words.
    if val0 > n_words {
        return Err(format!(
            "body {b} ({h:032x}): its value words start at {val0} of {n_words}"
        ));
    }
    let mut rows = [0u32; NUM_CHIPS];
    let mut width = [0usize; NUM_CHIPS];
    let mut cst: [Vec<FE>; NUM_CHIPS] = Default::default();
    let mut word: [Vec<u32>; NUM_CHIPS] = Default::default();
    for c in 0..NUM_CHIPS {
        rows[c] = u32_(take(4)?);
        width[c] = u32_(take(4)?) as usize;
        let k = u64_(take(8)?);
        // Two u32 factors: their product fits a u64.
        if k != u64::from(rows[c]) * width[c] as u64 {
            return Err(format!(
                "body {b} ({h:032x}) chip {c}: {k} cells for {} rows of {}",
                rows[c], width[c]
            ));
        }
        let size = usize::try_from(k)
            .ok()
            .and_then(|k| k.checked_mul(12))
            .ok_or_else(|| format!("body {b} ({h:032x}) chip {c}: {k} cells"))?;
        // The cells are in the body's bytes before room is made for them.
        let cells = take(size)?;
        let k = size / 12;
        cst[c].reserve(k);
        word[c].reserve(k);
        for cell in cells.chunks_exact(12) {
            let w = u32_(&cell[8..]);
            if w != NONE && w >= n_words {
                return Err(format!(
                    "body {b} ({h:032x}) chip {c}: a cell of word {w} of {n_words}"
                ));
            }
            let v = u64_(&cell[..8]);
            if v >= P {
                return Err(format!(
                    "body {b} ({h:032x}) chip {c}: a constant {v:#x} that is not below the \
                     field's modulus"
                ));
            }
            cst[c].push(FE::from(v));
            word[c].push(w);
        }
    }
    // Every word from the first outside one up is some cell's ([`super::derive`]), so a body holds
    // no more of them than cells ([`Facts::of`] makes room by the words).
    let cells: usize = word.iter().map(Vec::len).sum();
    if n_words as usize > super::W_EXT0 as usize + cells {
        return Err(format!(
            "body {b} ({h:032x}): {n_words} words for {cells} cells"
        ));
    }
    if at != d.len() {
        return Err(format!(
            "body {b} ({h:032x}): {} bytes past its end",
            d.len() - at
        ));
    }
    let body = Body {
        rows,
        width,
        cst,
        word,
        n_words,
        val0,
        #[cfg(test)]
        n_instrs: _n_instrs,
        #[cfg(test)]
        label,
        #[cfg(any(test, feature = "canon-tiers"))]
        nz: Default::default(),
    };
    if super::body_id(&body) != h {
        return Err(format!(
            "body {b} is stored under {h:032x}, which is not its template's id"
        ));
    }
    Ok(body)
}

/// One body's bytes as [`parse_body`] reads them, under the label and with the instruction count
/// `named` (diagnostics, which no reader but a test's keeps).
#[cfg(any(test, feature = "designb-v3"))]
pub(crate) fn named_body_bytes(b: &Body, named: (&str, u32)) -> Vec<u8> {
    let (label, n_instrs) = named;
    let cells: usize = b.cst.iter().map(Vec::len).sum();
    let mut v = Vec::with_capacity(cells * 12 + 64 + label.len());
    v.extend_from_slice(&(label.len() as u32).to_le_bytes());
    v.extend_from_slice(label.as_bytes());
    v.extend_from_slice(&n_instrs.to_le_bytes());
    v.extend_from_slice(&b.n_words.to_le_bytes());
    v.extend_from_slice(&b.val0.to_le_bytes());
    for c in 0..NUM_CHIPS {
        v.extend_from_slice(&b.rows[c].to_le_bytes());
        v.extend_from_slice(&(b.width[c] as u32).to_le_bytes());
        v.extend_from_slice(&(b.cst[c].len() as u64).to_le_bytes());
        for (x, w) in b.cst[c].iter().zip(&b.word[c]) {
            v.extend_from_slice(&super::canon(x).to_le_bytes());
            v.extend_from_slice(&w.to_le_bytes());
        }
    }
    v
}

/// ★ The `DBROM005` file of bodies given as bytes ([`named_body_bytes`]), each under its id ([`parse_rom`]'s
/// inverse): the index in id order, its digest in the header ([`rom_index`]'s rule).
#[cfg(any(test, feature = "designb-v3"))]
pub(crate) fn rom_file_of_bodies(mut all: Vec<(u128, Vec<u8>)>) -> Vec<u8> {
    all.sort_unstable_by_key(|x| x.0);
    let mut index = Vec::with_capacity(all.len() * ROM_ENTRY);
    for (h, bytes) in &all {
        index.extend_from_slice(&h.to_le_bytes());
        index.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        index.extend_from_slice(blake3::hash(bytes).as_bytes());
    }
    rom_file_of(&index, all.iter().map(|x| x.1.as_slice()))
}

/// The file of an index and its bodies, with the index's digest in the header: a program package's
/// empty ROM (no index, no body), and the tests' files.
#[cfg(any(test, feature = "designb-v3"))]
pub(crate) fn rom_file_of<'a>(index: &[u8], bodies: impl Iterator<Item = &'a [u8]>) -> Vec<u8> {
    let n = (index.len() / ROM_ENTRY) as u64;
    let mut v = ROM_MAGIC.to_vec();
    v.extend_from_slice(&[0; 32]);
    v.extend_from_slice(&n.to_le_bytes());
    v.extend_from_slice(index);
    for b in bodies {
        v.extend_from_slice(b);
    }
    v[8..40].copy_from_slice(&index_digest(n, index));
    v
}

/// [`rom_index`]'s digest of an index of `n` bodies.
fn index_digest(n: u64, index: &[u8]) -> [u8; 32] {
    let mut hs = blake3::Hasher::new();
    hs.update(b"design-b release rom v5");
    hs.update(&n.to_le_bytes());
    hs.update(index);
    hs.update(&super::super::wlfm::canon_tiers::rule_digest());
    let release = super::super::l1_release::release_words();
    hs.update(&(release.len() as u64).to_le_bytes());
    for w in release.iter() {
        for x in w.iter() {
            hs.update(&super::canon(x).to_le_bytes());
        }
    }
    *hs.finalize().as_bytes()
}

/// [`Facts`] by template digest (probed only).
pub(crate) type FactsMap = crate::lfm::builder::WordMap<u128, Facts>;

/// What the memory premises read of a body: the extent of its own writes and of each outside
/// run it reads. A body's own cells are its writes' addresses ([`super::relocate`]: an address is
/// relocated to the write base only if the leaf writes it), so they lie in
/// `[base, base + span)`; outside word `k`'s cells read `[word, word + ext_len[k])`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Facts {
    pub(crate) span: u64,
    pub(crate) ext_len: Vec<u64>,
}

impl Facts {
    pub(crate) fn of(b: &Body) -> Self {
        let ext = (b.val0.saturating_sub(super::W_EXT0)) as usize;
        let mut f = Facts {
            span: 0,
            ext_len: vec![0; ext],
        };
        for c in 0..NUM_CHIPS {
            for (cst, &w) in b.cst[c].iter().zip(&b.word[c]) {
                if w == super::W_LOCAL {
                    f.span = f.span.max(super::canon(cst) + 1);
                } else if w != NONE && w >= super::W_EXT0 && w < b.val0 {
                    let k = (w - super::W_EXT0) as usize;
                    f.ext_len[k] = f.ext_len[k].max(super::canon(cst) + 1);
                }
            }
        }
        f
    }
}

/// Entry `e`'s word `w` at repeat `q` (`base + q·stride`; the entry is exact, [`exact`]).
fn word_at(e: &Entry, w: usize, q: u64) -> u64 {
    (i128::from(e.base[w]) + i128::from(q) * i128::from(e.stride[w])) as u64
}

/// Every word of every repeat of `e` lies in `[0, 2^64)` (so `base + q·stride` is the leaf's word
/// exactly, in the integers and in the field), its words and strides of one length.
pub(crate) fn exact(e: &Entry) -> bool {
    let last = i128::from(e.count.max(1) - 1);
    let word = 0..=i128::from(u64::MAX);
    e.count > 0
        && e.base.len() == e.stride.len()
        && e.base
            .iter()
            .zip(&e.stride)
            .all(|(&b, &d)| word.contains(&(i128::from(b) + i128::from(d) * last)))
}

/// One entry's writes: `count` intervals `[start + p·stride, + span)`; a contiguous one (one
/// interval, or `stride = span`) is kept as one interval of `span·count`. In program order they
/// tile upwards, so a list of them is in address order.
pub(crate) type Prog = (u64, u64, u64, u64);

pub(crate) fn prog(start: u64, stride: u64, span: u64, count: u64) -> Prog {
    if count == 1 || stride == span {
        (start, span * count, span * count, 1)
    } else {
        (start, stride, span, count)
    }
}

/// `[lo, hi)` lies inside the addresses `progs` write (intervals that touch are one).
pub(crate) fn covers(progs: &[Prog], lo: u64, hi: u64) -> bool {
    let mut i = progs.partition_point(|p| p.0 <= lo);
    if i == 0 {
        return false;
    }
    let (start, stride, span, count) = progs[i - 1];
    let k = ((lo - start) / stride).min(count - 1);
    let mut end = start + k * stride + span;
    if lo >= end {
        return false;
    }
    let mut last = k == count - 1;
    while hi > end {
        // Past an interval: only the last of its progression can touch the next one.
        match progs.get(i) {
            Some(&(s, _, sp, c)) if last && s == end => {
                end = s + sp;
                last = c == 1;
                i += 1;
            }
            _ => return false,
        }
    }
    true
}

/// ★ The memory argument's premises on the schedule (Fable G3, the schedule's half; the bodies'
/// half is checked when the ROM is built): with send counts as witness at every level, a cell
/// two rows send, or a send at the sink, lets a prover pick the value a read receives.
/// * the sink: no leaf writes address 0 (every writing leaf's base is at least 1);
/// * one writer per address: the leaves' write extents, in program order, tile upwards without
///   overlap (each starts at or past the previous one's end);
/// * reads have writers: every outside run a leaf reads lies inside the extents of the leaves
///   before it (so never at the sink, never past what is written, never in a gap).
///
/// Per entry, the same verdict as leaf by leaf ([`check_premises_leaves`], its tests). First, in
/// program order, the writes: an entry's are one progression (its write-base stride at least
/// its span), each entry's progressions before it counted. Then every entry's reads, in
/// parallel, against the progressions before it and its own earlier repeats: a read whose
/// repeats all lie in one written interval before the entry is one check, any other is checked
/// repeat by repeat. Returns the reads checked repeat by repeat.
///
/// Under the walk's units (page order v2) the units' premises are checked from their records
/// ([`super::sched2::units::check_premises_v2`]: a record's own structure once, each instance at
/// its interface), the front's and the tail's entries here.
pub(crate) fn check_premises(key: &ReleaseKey, sched: &EntrySchedule) -> Result<usize, String> {
    let key = sched.bodies(key);
    #[cfg(feature = "canon-tiers")]
    if let Some(v) = &sched.v2 {
        return super::sched2::units::check_premises_v2(key, v);
    }
    // Checked by the second sweep, each stretch before it is evaluated ([`level1_values`]).
    #[cfg(feature = "canon-tiers")]
    if sched.batches.is_some() {
        return Ok(0);
    }
    premises_entries(key, sched.entries()?, &mut Vec::new(), &mut 0)
}

/// [`check_premises`] on `entries` (in program order) after the writes `progs` (their frontier
/// `end`), which it extends with theirs. Returns the reads checked repeat by repeat.
pub(crate) fn premises_entries(
    key: &ReleaseKey,
    entries: &[Entry],
    progs: &mut Vec<Prog>,
    end: &mut u64,
) -> Result<usize, String> {
    use super::W_LOCAL;
    let w0 = super::W_EXT0 as usize;
    let wl = W_LOCAL as usize;
    // Each entry's facts (a change of template is one map lookup), its exactness and words.
    const CHUNK: usize = 1 << 12;
    let facts: Vec<&Facts> = entries
        .par_chunks(CHUNK)
        .map(|es| -> Result<Vec<&Facts>, String> {
            let mut last: Option<(u128, &Facts)> = None;
            es.iter()
                .map(|e| {
                    let (h, i) = (e.body, e.first_seg);
                    let f = match last {
                        Some((lh, f)) if lh == h => f,
                        _ => {
                            let f = key.facts.get(&h).ok_or_else(|| {
                                format!(
                                    "design B verify: leaf {i}'s template {h:032x} has no facts"
                                )
                            })?;
                            last = Some((h, f));
                            f
                        }
                    };
                    if !exact(e) {
                        return Err(format!("design B verify: leaf {i}'s entry is not exact"));
                    }
                    if e.base.len() < w0 + f.ext_len.len() {
                        return Err(format!("design B verify: leaf {i} has too few words"));
                    }
                    Ok(f)
                })
                .collect()
        })
        .collect::<Result<Vec<_>, String>>()?
        .concat();
    // The writes, in program order: leaf q of an entry writes [b + q·s, + span).
    let mut before: Vec<u32> = Vec::with_capacity(entries.len());
    for (e, f) in entries.iter().zip(&facts) {
        before.push(progs.len() as u32);
        if f.span == 0 {
            continue;
        }
        let i = e.first_seg;
        let n = u64::from(e.count);
        let (b, s) = (e.base[wl], e.stride[wl]);
        if b == 0 {
            return Err(format!(
                "design B verify: leaf {i} writes the sink (address 0): refused"
            ));
        }
        if b < *end {
            return Err(format!(
                "design B verify: leaf {i} writes from {b}, inside the {end} addresses the \
                 leaves before it wrote (refused: one writer an address)"
            ));
        }
        if n > 1 && (s < 0 || (s as u64) < f.span) {
            return Err(format!(
                "design B verify: leaf {} writes from {}, inside the {} addresses the leaves \
                 before it wrote (refused: one writer an address)",
                i + 1,
                word_at(e, wl, 1),
                b + f.span
            ));
        }
        *end = word_at(e, wl, n - 1)
            .checked_add(f.span)
            .ok_or_else(|| format!("design B verify: leaf {i}'s writes overflow"))?;
        progs.push(prog(b, s as u64, f.span, n));
    }
    // The reads, every entry in parallel.
    let progs: &[Prog] = progs;
    let one_by_one = entries
        .par_iter()
        .zip(&facts)
        .zip(&before)
        .with_min_len(256)
        .map(|((e, f), &k)| -> Result<usize, String> {
            let pre = &progs[..k as usize];
            let i = e.first_seg;
            let n = u64::from(e.count);
            let (b, s) = (e.base[wl], e.stride[wl]);
            // Repeat q's own writes before it: `[b, b + q·span)` when contiguous, else q
            // intervals.
            let contiguous = n == 1 || s as u64 == f.span;
            let own_end = |q: u64, lo: u64| -> Option<u64> {
                if f.span == 0 || q == 0 || lo < b {
                    return None;
                }
                if contiguous {
                    let e = b + q * f.span;
                    return (lo < e).then_some(e);
                }
                let p = (lo - b) / s as u64;
                let at = b + p * s as u64;
                (p < q && lo < at + f.span).then_some(at + f.span)
            };
            let covered = |q: u64, lo: u64, hi: u64| -> bool {
                if f.span == 0 || q == 0 || hi <= b {
                    covers(pre, lo, hi)
                } else if lo >= b {
                    own_end(q, lo).is_some_and(|e| hi <= e)
                } else {
                    // Across the entry's base: the extents before it end exactly at b (they lie
                    // below the frontier, at most b), and its own earlier repeats go on from b.
                    covers(pre, lo, b) && own_end(q, b).is_some_and(|e| hi <= e)
                }
            };
            let mut one = 0usize;
            for (k, &len) in f.ext_len.iter().enumerate() {
                if len == 0 {
                    continue;
                }
                let w = w0 + k;
                let (a, z) = (word_at(e, w, 0), word_at(e, w, n - 1));
                let (lo, top) = (a.min(z), a.max(z));
                // Every repeat inside one interval written before the entry: one check.
                if lo != 0 && top.checked_add(len).is_some_and(|t| covers(pre, lo, t)) {
                    continue;
                }
                let r = e.stride[w].unsigned_abs();
                // The repeats, from the lowest, one a step of a gapped progression written
                // before the entry (its stride the read's), each inside its own interval.
                if lo != 0 && n > 1 {
                    let j = pre.partition_point(|p| p.0 <= lo);
                    if let Some(&(st, sd, sp, c)) = j.checked_sub(1).and_then(|j| pre.get(j))
                        && c > 1
                        && sd == r
                    {
                        let k0 = (lo - st) / sd;
                        let o = lo - st - k0 * sd;
                        if o.checked_add(len).is_some_and(|x| x <= sp) && k0 + n <= c {
                            continue;
                        }
                    }
                }
                // A chain: the read moves with the entry's writes (`stride = s`) and starts
                // `d` below its base. Repeat q reads inside its own earlier repeats from
                // q* = ceil(d / s) on, all alike (contiguous: the read ends at or below the
                // repeat's base; gapped: it lies in one earlier interval); the repeats before q*
                // are checked one by one.
                let mut n_check = n;
                if f.span > 0 && n > 1 && e.stride[w] == s && s > 0 && a < b {
                    let (d, su) = (b - a, s as u64);
                    let qs = d.div_ceil(su);
                    let alike = if contiguous {
                        len <= d
                    } else {
                        (qs * su - d).checked_add(len).is_some_and(|x| x <= f.span)
                    };
                    if alike {
                        n_check = qs.min(n);
                    }
                }
                let refuse = |q: u64| {
                    format!(
                        "design B verify: leaf {} reads addresses {}..+{len}, which no leaf \
                         before it writes (refused: a read needs its one writer)",
                        i + q as usize,
                        word_at(e, w, q)
                    )
                };
                if e.stride[w] == 0 || n == 1 {
                    return Err(refuse(0));
                }
                one += n_check as usize;
                for q in 0..n_check {
                    let lo = word_at(e, w, q);
                    if lo == 0 || !lo.checked_add(len).is_some_and(|t| covered(q, lo, t)) {
                        return Err(refuse(q));
                    }
                }
            }
            Ok(one)
        })
        .try_reduce(|| 0, |a, b| Ok(a + b))?;
    Ok(one_by_one)
}

/// Level 1's schedule as the prover pages it (page order version 2 without the walk, layout v3 under it): its leaves'
/// affine runs in program order, none crossing a unit edge, those outside the units EXACTLY each
/// stretch's ([`super::affine_runs_v2`]), never one word a leaf; the units (the groups of the
/// plan, leaf ranges); and under the walk its units as records at their interfaces (the
/// evaluation then takes each record's inner sums once, [`super::sched2::units`]).
pub(crate) struct EntrySchedule {
    /// Empty under the walk's units: made on first use ([`Self::entries`]), off the shape's path.
    pub(crate) entries: Vec<Entry>,
    pub(crate) leaves: usize,
    pub(crate) units: Vec<(usize, usize)>,
    #[cfg(feature = "canon-tiers")]
    pub(crate) v2: Option<super::sched2::units::V2>,
    /// Layout v3 ([`super::L1_ORDER_VERSION`] 3): level 1's items, made from
    /// the walk ([`Self::page_items`]); the paged chips are evaluated from them, and refused
    /// without them ([`level1_values`]).
    #[cfg(feature = "canon-tiers")]
    pub(crate) v3: Option<super::sched2::items::V3>,
    /// A program with more leaves than a walk holds: `v2` and `v3` are none and level 1 is derived
    /// again, a batch of groups at a time, as it is evaluated ([`super::sched2::batches`]).
    #[cfg(feature = "canon-tiers")]
    batches: Option<Batches>,
    /// The K / C bundle this schedule's walk was pinned to, whose closed items [`Self::page_items`]
    /// may take.
    #[cfg(feature = "canon-tiers")]
    shipped: Option<&'static super::super::kc_bundle::KcBundle>,
    #[cfg(feature = "canon-tiers")]
    pub(crate) lazy: OnceLock<Result<Vec<Entry>, String>>,
    /// The release key with the templates neither file holds that this schedule's walk derived itself
    /// ([`super::sched2::EntryWalk::local`]); `None` when none was needed.
    pub(crate) local: Option<Box<ReleaseKey>>,
}

/// The first sweep of a program walked in batches, and what the second takes ([`level1_values`]).
#[cfg(feature = "canon-tiers")]
struct Batches {
    swept: super::sched2::batches::Swept,
    state: &'static WalkState,
    kc: super::sched2::KcWalk,
    of: super::super::whir_block::PartsOf,
    /// The identity of the plan the first sweep walked.
    plan: multilinear::whir_commit::Commitment,
}

impl EntrySchedule {
    /// The bodies this schedule is read with: `key`'s, and the ones its own walk derived.
    fn bodies<'k>(&'k self, key: &'k ReleaseKey) -> &'k ReleaseKey {
        self.local.as_deref().unwrap_or(key)
    }

    /// Layout v3's items over the walk's leaves (each group cut by the walk), checked to expand to
    /// them exactly ([`super::sched2::items::verifier_v3`]). They take about as much memory again as
    /// the walk, so a verifier makes them once the statement's tier and points are accepted
    /// (`levels::keyed_shape`); the rows by chip ([`Self::totals`]) do not need them. `plan`, `of` and
    /// `key` are the schedule's own.
    pub(crate) fn page_items(
        &mut self,
        plan: &super::super::whir_block::WhirBlockPlan,
        of: super::super::whir_block::PartsOf,
        key: &ReleaseKey,
    ) -> Result<(), String> {
        #[cfg(feature = "canon-tiers")]
        {
            // Made and checked a batch at a time by both sweeps.
            if self.batches.is_some() {
                return Ok(());
            }
            let table = super::super::whir_block::lean_plan::release_table(plan.elf_bytes())?;
            let v2 = self
                .v2
                .as_ref()
                .ok_or("design B verify: layout v3 needs the walk's units")?;
            let (rom, workers) = (&self.bodies(key).rom, rayon::current_num_threads());
            let (v3, line) = super::sched2::items::verifier_v3(
                plan,
                (of, 0..plan.s2_groups_of(of)?.len()),
                table,
                v2,
                rom,
                workers,
                self.shipped,
            )
            .map_err(|e| format!("design B verify: {e}"))?;
            eprintln!("DBV L1 V3: {line}");
            self.v3 = Some(v3);
            Ok(())
        }
        #[cfg(not(feature = "canon-tiers"))]
        {
            let _ = (plan, of, key);
            Err("design B verify: this build has no level-1 walk: refused".into())
        }
    }

    /// The schedule's entries: as made, or under the walk's units made from the walk once.
    pub(crate) fn entries(&self) -> Result<&[Entry], String> {
        #[cfg(feature = "canon-tiers")]
        if self.entries.is_empty()
            && let Some(v) = &self.v2
        {
            return self
                .lazy
                .get_or_init(|| v.walk_entries(rayon::current_num_threads()))
                .as_deref()
                .map_err(Clone::clone);
        }
        #[cfg(feature = "canon-tiers")]
        if self.batches.is_some() {
            return Err("design B verify: a schedule in batches holds no entries".into());
        }
        Ok(&self.entries)
    }

    /// Level 1's rows by chip over the schedule: each entry's template's rows times its repeats
    /// (checked arithmetic). Level 1's shape is built from these (`levels::keyed_shape`), the
    /// schedule being the verifier's own derivation of the program; a leaf whose template the
    /// key lacks is refused by name.
    pub(crate) fn totals(&self, key: &ReleaseKey) -> Result<[usize; NUM_CHIPS], String> {
        #[cfg(feature = "canon-tiers")]
        if let Some(v) = &self.v2 {
            return v.totals();
        }
        #[cfg(feature = "canon-tiers")]
        if let Some(b) = &self.batches {
            return Ok(b.swept.totals);
        }
        let overflow = || "design B verify: level 1's rows overflow".to_string();
        let mut totals = [0usize; NUM_CHIPS];
        let mut last: Option<(u128, &Body)> = None;
        for e in &self.entries {
            let body = match last {
                Some((h, b)) if h == e.body => b,
                _ => {
                    let b: &Body = self.bodies(key).rom.get(&e.body).ok_or_else(|| {
                        format!(
                            "design B verify: level 1 leaf {} has template {:032x}, which the \
                             release key {} does not hold: refused",
                            e.first_seg, e.body, key.path
                        )
                    })?;
                    last = Some((e.body, b));
                    b
                }
            };
            for (total, &rows) in totals.iter_mut().zip(&body.rows) {
                *total = (rows as usize)
                    .checked_mul(e.count as usize)
                    .and_then(|r| total.checked_add(r))
                    .ok_or_else(overflow)?;
            }
        }
        Ok(totals)
    }
}

/// ★ THE schedule source of the verifier: program `of` of `plan` (the closed block, or a
/// two-card range leaf) by the walk ([`walk_schedule`]). A build without the walk (no
/// `canon-tiers`) refuses. A template the key lacks is the one the walk derived itself
/// ([`super::sched2::EntryWalk::local`]), and refused by name when a record names it. `kc` is the
/// verify entry's [`KcPin`] (none: a walk with no K / C bundle).
pub(crate) fn level1_schedule(
    plan: &super::super::whir_block::WhirBlockPlan,
    of: super::super::whir_block::PartsOf,
    key: &ReleaseKey,
    kc: Option<KcPin>,
) -> Result<EntrySchedule, String> {
    #[cfg(feature = "canon-tiers")]
    {
        walk_schedule(plan, of, key, kc)
    }
    #[cfg(not(feature = "canon-tiers"))]
    {
        let _ = (plan, of, key, kc);
        Err(
            "design B verify: this build has no level-1 walk (build with designb-v3): refused"
                .into(),
        )
    }
}

/// The walk's state in a verifier, made once a process from the key: the key's bodies as its
/// ROM, no memo (every group is emitted on a builder of its own and cut into its leaves; nothing
/// is learned), the release shape table of the plan's ELF.
#[cfg(feature = "canon-tiers")]
struct WalkState {
    kept: std::sync::Mutex<Kept>,
    memo: super::sched2::Memo,
    mask: [Vec<bool>; NUM_CHIPS],
    scratch: std::sync::Mutex<Vec<(Vec<super::Instr>, Vec<u64>)>>,
    release: std::collections::HashSet<u128>,
    /// The release macros ([`MACROS_ENV`]), if any.
    macros: Option<&'static LoadedMacros>,
    /// Each release macro's structure (page order version 2's inner layout), made once.
    preps: super::sched2::units::PrepCache,
}

#[cfg(feature = "canon-tiers")]
impl WalkState {
    /// The context of a walk with the caches `rom` and `dmap`.
    fn ctx<'a>(
        &'a self,
        (rom, dmap): (&'a super::Rom, &'a super::sched2::DMap),
        table: &'static super::super::whir_block::lean_plan::ShapeTable,
        kc: super::sched2::KcWalk,
    ) -> super::sched2::Ctx<'a> {
        super::sched2::Ctx {
            rom,
            dmap,
            memo: &self.memo,
            mask: &self.mask,
            table,
            scratch: &self.scratch,
            learn: false,
            lean: false,
            // A K, C or E group's macro: structure only (the walk takes the group's literal lanes from
            // its own stripped emission).
            disk: match self.macros {
                Some((_, file)) => super::sched2::Disk::Macros(file),
                None => super::sched2::Disk::None,
            },
            capture: self.macros.is_some(),
            kc,
        }
    }
}

/// The walk's units of a schedule (page order v2 from the records), when it has them.
#[cfg(feature = "canon-tiers")]
type Units = super::sched2::units::V2;
#[cfg(not(feature = "canon-tiers"))]
type Units = std::convert::Infallible;

#[cfg(feature = "canon-tiers")]
fn units_of(sched: &EntrySchedule) -> Option<&Units> {
    sched.v2.as_ref()
}
#[cfg(not(feature = "canon-tiers"))]
fn units_of(_: &EntrySchedule) -> Option<&Units> {
    None
}

/// The front's and the tail's entries.
#[cfg(feature = "canon-tiers")]
fn units_flat(v: &Units) -> &[Entry] {
    &v.entries
}
#[cfg(not(feature = "canon-tiers"))]
fn units_flat(v: &Units) -> &[Entry] {
    match *v {}
}

/// The front's entries, the tail's, and the tail's first leaf.
#[cfg(feature = "canon-tiers")]
fn units_front_tail(v: &Units) -> (&[Entry], &[Entry], usize) {
    let tail_from = v.leaves
        - v.entries[v.n_front..]
            .iter()
            .map(|e| e.count as usize)
            .sum::<usize>();
    (&v.entries[..v.n_front], &v.entries[v.n_front..], tail_from)
}
#[cfg(not(feature = "canon-tiers"))]
fn units_front_tail(v: &Units) -> (&[Entry], &[Entry], usize) {
    match *v {}
}

/// The units' rows by chip, their leaves and their records' bodies (each record's once).
#[cfg(feature = "canon-tiers")]
fn units_totals<'k>(
    key: &'k ReleaseKey,
    v: &Units,
) -> Result<([usize; NUM_CHIPS], usize, Vec<&'k Body>), String> {
    let (t, n, ids) = v.unit_totals();
    let bodies =
        ids.iter()
            .map(|h| {
                key.rom.get(h).map(|b| &**b).ok_or_else(|| {
                    format!("design B verify: a unit's template {h:032x} is not held")
                })
            })
            .collect::<Result<_, String>>()?;
    let mut tu = [0usize; NUM_CHIPS];
    for c in 0..NUM_CHIPS {
        tu[c] = usize::try_from(t[c]).map_err(|_| "design B verify: level 1's rows overflow")?;
    }
    Ok((tu, n, bodies))
}
#[cfg(not(feature = "canon-tiers"))]
fn units_totals<'k>(
    _: &'k ReleaseKey,
    v: &Units,
) -> Result<([usize; NUM_CHIPS], usize, Vec<&'k Body>), String> {
    match *v {}
}

/// Layout v3's items of a schedule (under [`super::L1_ORDER_VERSION`] 3).
#[cfg(feature = "canon-tiers")]
type V3 = super::sched2::items::V3;
#[cfg(not(feature = "canon-tiers"))]
type V3 = std::convert::Infallible;

#[cfg(feature = "canon-tiers")]
fn v3_of(sched: &EntrySchedule) -> Option<&V3> {
    sched.v3.as_ref()
}
#[cfg(not(feature = "canon-tiers"))]
fn v3_of(_: &EntrySchedule) -> Option<&V3> {
    None
}

/// The items' rows by chip.
#[cfg(feature = "canon-tiers")]
fn v3_totals(v: &V3) -> Result<[u64; NUM_CHIPS], String> {
    v.totals()
}
#[cfg(not(feature = "canon-tiers"))]
fn v3_totals(v: &V3) -> Result<[u64; NUM_CHIPS], String> {
    match *v {}
}

/// The layout's items.
#[cfg(feature = "canon-tiers")]
fn v3_items(v: &V3) -> Vec<super::Item> {
    v.layout()
}
#[cfg(not(feature = "canon-tiers"))]
fn v3_items(v: &V3) -> Vec<super::Item> {
    match *v {}
}

/// One table's columns from its pages of the items ([`super::sched2::items::eval_rel`]).
#[cfg(feature = "canon-tiers")]
fn v3_eval(v: &V3, rom: &RomMap, c: usize, pages: &[Page], r: &[FEE], width: usize) -> Vec<FEE> {
    let mut ph = [0f64; 3];
    let (out, _) = super::sched2::items::eval_rel(
        c, &v.items, &v.tmpls, &v.reds, pages, rom, r, width, &mut ph,
    );
    for (t, ns) in V3_EVAL_NS.iter().zip(ph) {
        t.fetch_add(ns as u64, std::sync::atomic::Ordering::Relaxed);
    }
    out
}

/// [`v3_eval`]'s phase clocks, summed over tables since the last report: the point's tables, the
/// templates' sums, the pages.
static V3_EVAL_NS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// [`V3_EVAL_NS`] in milliseconds, set back to zero.
pub(crate) fn take_v3_eval_ms() -> [f64; 3] {
    core::array::from_fn(|i| {
        V3_EVAL_NS[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6
    })
}
#[cfg(not(feature = "canon-tiers"))]
fn v3_eval(v: &V3, _: &RomMap, _: usize, _: &[Page], _: &[FEE], _: usize) -> Vec<FEE> {
    match *v {}
}

/// The leaves holding B3L rows, in program order, as entries.
#[cfg(feature = "canon-tiers")]
fn units_b3l(v: &Units, rom: &RomMap) -> Result<Vec<Entry>, String> {
    v.b3l_entries(rom)
}
#[cfg(not(feature = "canon-tiers"))]
fn units_b3l(v: &Units, _: &RomMap) -> Result<Vec<Entry>, String> {
    match *v {}
}

/// [`level1_schedule`] by the walk: its group records resolved into entries with no leaf
/// expanded ([`super::sched2::schedule_entries`]).
#[cfg(feature = "canon-tiers")]
fn walk_schedule(
    plan: &super::super::whir_block::WhirBlockPlan,
    of: super::super::whir_block::PartsOf,
    key: &ReleaseKey,
    pin: Option<KcPin>,
) -> Result<EntrySchedule, String> {
    use super::sched2;
    static STATE: OnceLock<Result<WalkState, String>> = OnceLock::new();
    let t_state = std::time::Instant::now();
    let state = STATE
        .get_or_init(|| {
            // Layout v3: the pinned piece library's templates the walk stamps.
            sched2::stamp::load(&key.rom, &key.own, &key.facts)?;
            Ok(WalkState {
                kept: std::sync::Mutex::new(Kept::of(&key.rom)),
                memo: Default::default(),
                mask: super::mult_mask(),
                scratch: Default::default(),
                release: key.shared_ids(),
                macros: release_macros()?,
                preps: Default::default(),
            })
        })
        .as_ref()
        .map_err(Clone::clone)?;
    // The walk works on its own copy of what earlier walks kept, and only one that returns gives its
    // additions back: a walk that is refused or unwinds leaves nothing and takes nothing from a walk
    // beside it. A whole walk given up at the limit is no refusal: the batches go on with its copy, and
    // what it derived is kept with theirs once they return. A proof refused after its walk returned
    // leaves them too. Each was derived and checked here, and is a function of its leaf's structure alone.
    let mine = lock_kept(&state.kept).caches();
    let walked = walk_on(state, (&mine.rom, &mine.dmap), t_state, plan, of, key, pin)?;
    lock_kept(&state.kept).merge(&key.rom, mine);
    Ok(walked)
}

/// ★ Every template level 1 of `plan` is made of, by its id: the walk with no ROM, no macro and no
/// bundle, which emits every group and derives and checks each body itself. It reads no release file,
/// asks for none, and keeps nothing for a later walk.
#[cfg(feature = "designb-v3")]
pub(crate) fn derived_bodies(
    plan: &super::super::whir_block::WhirBlockPlan,
) -> Result<RomMap, String> {
    use super::sched2;
    let (rom, dmap, memo, scratch) = Default::default();
    let mask = super::mult_mask();
    let ctx = sched2::Ctx {
        rom: &rom,
        dmap: &dmap,
        memo: &memo,
        mask: &mask,
        table: super::super::whir_block::lean_plan::release_table(plan.elf_bytes())?,
        scratch: &scratch,
        learn: false,
        lean: false,
        disk: sched2::Disk::None,
        capture: false,
        kc: sched2::KcWalk::Apart,
    };
    let (none, facts, preps) = Default::default();
    let walked = sched2::schedule_entries(
        &ctx,
        plan,
        super::super::whir_block::PartsOf::Closed,
        &Default::default(),
        rayon::current_num_threads(),
        &mut sched2::Stats::default(),
        Some((&none, &facts, &preps)),
        usize::MAX,
    )?;
    match (walked.missing.first(), walked.local) {
        (None, Some((rom, _))) => Ok(rom),
        (Some(h), _) => Err(format!("the template {h:032x} was not derived by its walk")),
        (None, None) => Err("level 1 has no template".into()),
    }
}

/// The bodies and leaf shapes the walks of a process hand on to the next ones. Both are caches: an
/// entry not kept is derived again.
#[cfg(any(test, feature = "canon-tiers"))]
struct Kept {
    /// The release ROM's bodies, and the ones a walk derived itself.
    rom: std::collections::HashMap<u128, Option<Arc<Body>>>,
    /// Each leaf shape met and its body's id, which `rom` holds.
    dmap: super::sched2::Shapes,
}

/// One walk's own copy of [`Kept`], and the bodies and shapes it started with.
#[cfg(any(test, feature = "canon-tiers"))]
struct WalkCaches {
    rom: super::Rom,
    dmap: super::sched2::DMap,
    from: (usize, usize),
}

/// The kept caches. Only [`Kept::merge`] writes them, after its walk returned, so a lock a panic
/// poisoned holds whole maps.
#[cfg(any(test, feature = "canon-tiers"))]
fn lock_kept(kept: &std::sync::Mutex<Kept>) -> std::sync::MutexGuard<'_, Kept> {
    kept.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The most shapes kept: honest blocks level off at a few hundred.
#[cfg(any(test, feature = "canon-tiers"))]
const SHAPE_CAP: usize = 1 << 16;

/// The most bodies kept that the release ROM does not hold: a guest's own are in the hundreds.
#[cfg(any(test, feature = "canon-tiers"))]
const LOCAL_CAP: usize = 1 << 12;

#[cfg(any(test, feature = "canon-tiers"))]
fn shape_count(shapes: &super::sched2::Shapes) -> usize {
    shapes.values().map(Vec::len).sum()
}

#[cfg(any(test, feature = "canon-tiers"))]
impl Kept {
    /// The release ROM's bodies, no shape.
    fn of(release: &RomMap) -> Self {
        Self {
            rom: release
                .iter()
                .map(|(h, b)| (*h, Some(Arc::clone(b))))
                .collect(),
            dmap: Default::default(),
        }
    }

    /// A walk's own copy.
    fn caches(&self) -> WalkCaches {
        WalkCaches {
            rom: std::sync::Mutex::new(self.rom.clone()),
            dmap: std::sync::Mutex::new(self.dmap.clone()),
            from: (self.rom.len(), shape_count(&self.dmap)),
        }
    }

    /// Takes what a walk that returned added to its copy. One id names one body for the life of the
    /// process: a walk that derived another one under an id kept since it started gives nothing.
    /// The caps hold for what is kept with the walk's additions, not for the walk alone: past one,
    /// the caches start again from the release ROM.
    fn merge(&mut self, release: &RomMap, walk: WalkCaches) {
        let (Ok(rom), Ok(dmap)) = (walk.rom.into_inner(), walk.dmap.into_inner()) else {
            return;
        };
        // A walk only adds: with the sizes it started with, it added nothing.
        if (rom.len(), shape_count(&dmap)) == walk.from {
            return;
        }
        let differs = rom.iter().any(|(h, body)| {
            matches!((self.rom.get(h), body), (Some(Some(held)), Some(body))
                if !Arc::ptr_eq(held, body) && super::template_difference(held, body).is_some())
        });
        if differs {
            return;
        }
        for (h, body) in rom {
            self.rom.entry(h).or_insert(body);
        }
        for (digest, leaves) in dmap {
            let held = self.dmap.entry(digest).or_default();
            for leaf in leaves {
                if !held.iter().any(|h| h.0 == leaf.0) {
                    held.push(leaf);
                }
            }
        }
        if self.rom.len() > release.len() + LOCAL_CAP || shape_count(&self.dmap) > SHAPE_CAP {
            *self = Self::of(release);
        }
    }
}

/// Tests: each walk of the process: its batches (0: one pass), its groups captured by the macros, those of
/// them replayed from the bundle, its stamped calls.
#[cfg(all(test, feature = "canon-tiers"))]
pub(crate) static WALKS: std::sync::Mutex<Vec<[usize; 4]>> = std::sync::Mutex::new(Vec::new());

/// Tests: the misfits the process's walks named, as printed.
#[cfg(all(test, feature = "canon-tiers"))]
pub(crate) static NAMED: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// [`walk_schedule`] on the process's walk state `state` (made from `t_state`).
#[cfg(feature = "canon-tiers")]
fn walk_on(
    state: &'static WalkState,
    (rom, dmap): (&super::Rom, &super::sched2::DMap),
    t_state: std::time::Instant,
    plan: &super::super::whir_block::WhirBlockPlan,
    of: super::super::whir_block::PartsOf,
    key: &ReleaseKey,
    pin: Option<KcPin>,
) -> Result<EntrySchedule, String> {
    use super::sched2;
    // The release shape table of the plan's ELF, the plan's own (kept a process, by ELF).
    let table = super::super::whir_block::lean_plan::release_table(plan.elf_bytes())?;
    // ★ The K / C replay (review R-KCREPLAY-RO C2): the walk's context carries the bundle the
    // verifier key pinned ([`super::super::kc_bundle::pinned_bundle`]) only when the verify entry
    // passed its [`KcPin`] down; this is the one place a mode with one is made (a program walked in
    // batches takes this same mode for its second sweep, [`Batches::again`]). Replay is the default;
    // the release gate's shadow arm, set in code ([`super::super::kc_release::kc_release_gate`]),
    // compares it with capture instead. No pin (a diagnostic walk): no bundle.
    #[cfg(feature = "parallel")]
    let kc = match pin {
        Some(KcPin(pass, _)) => {
            let first = sched2::KcWalk::of(
                super::super::kc_bundle::pinned_bundle(),
                super::super::kc_bundle::KC_SHADOW_ARM.load(std::sync::atomic::Ordering::SeqCst),
            );
            match pass {
                Pass::First => first,
                Pass::Second => first.emitting_all(state.macros.map(|(_, file)| file))?,
            }
        }
        None => sched2::KcWalk::Off,
    };
    #[cfg(not(feature = "parallel"))]
    let kc = {
        let _ = pin;
        sched2::KcWalk::Off
    };
    // The pinned K / C bundle was made for this release shape table.
    #[cfg(feature = "parallel")]
    if let Some(b) = kc.bundle()
        && b.ids.shape_table != table.digest()
    {
        return Err(format!(
            "design B verify: the K / C bundle was made for another release shape table ({}, \
             this ELF's {}): refused",
            super::super::kc_bundle::hex(&b.ids.shape_table),
            super::super::kc_bundle::hex(&table.digest())
        ));
    }
    let ctx = state.ctx((rom, dmap), table, kc);
    if state.macros.is_some() && !MACROS_PINNED.load(std::sync::atomic::Ordering::SeqCst) {
        return Err(
            "design B verify: the release macros are read but no verifier key pinned them: \
             refused"
                .into(),
        );
    }
    let state_ms = t_state.elapsed().as_secs_f64() * 1e3;
    let mut st = sched2::Stats::default();
    let workers = rayon::current_num_threads();
    let t_walk = std::time::Instant::now();
    // No page layout from the walk: the evaluation lays out its own pages (`level1_values`).
    let with_units = Some((&key.rom, &key.facts, &state.preps));
    let limits = sched2::batches::limits(plan, of, workers)?;
    // Under the full check nothing is taken unseen: one pass holds each group to its emission, and level 1's
    // columns are held to the whole program's in either way of walking.
    #[cfg(feature = "parallel")]
    let took = pin
        .filter(|_| matches!(kc, sched2::KcWalk::Replay(_)) && !super::full_check())
        .map(KcPin::took);
    #[cfg(not(feature = "parallel"))]
    let took: Option<&ByKey> = None;
    if let Some(took) = took {
        took.walk_begins();
    }
    let walked = if limits.begin_whole {
        sched2::schedule_entries(
            &ctx,
            plan,
            of,
            &state.release,
            workers,
            &mut st,
            with_units,
            limits.most,
        )
    } else {
        Err(sched2::PAST_MOST.into())
    };
    let mut swept = None;
    let ws = match walked {
        Err(e) if e == sched2::PAST_MOST => {
            st = sched2::Stats::default();
            let walker = sched2::batches::Walker::new(&ctx, plan, of, &state.preps);
            let first = sched2::batches::first_sweep(
                &walker,
                &state.release,
                (&key.rom, &key.facts),
                limits.batch,
                &mut st,
            );
            first.map(|first| {
                swept = first.swept;
                if let Some(s) = &swept {
                    eprintln!(
                        "DBV WALK: over {} leaves: {} leaves derived in {} batches, twice",
                        limits.most,
                        s.leaves,
                        s.batches()
                    );
                }
                sched2::EntryWalk {
                    entries: Vec::new(),
                    leaves: swept.as_ref().map_or(0, |s| s.leaves),
                    missing: first.missing,
                    local: first.local,
                    units: Vec::new(),
                    v2: None,
                }
            })
        }
        walked => walked,
    };
    // Before a refusal of the walk's own: what it took by key alone, and the groups it found not to fit.
    if let Some(took) = took {
        took.walk_ends([st.kc_replayed, st.stamped, st.stamped_leaves]);
    }
    #[cfg(feature = "parallel")]
    if !st.misfits.is_empty() {
        crate::REPLAY_MISFITS.fetch_add(st.misfits.len(), std::sync::atomic::Ordering::Relaxed);
        let statement = &super::super::kc_bundle::hex(plan.id())[..16];
        for m in &st.misfits {
            eprintln!("DBV REPLAY MISFIT: statement {statement}: {m}; the group's own run is used");
            #[cfg(test)]
            NAMED.lock().unwrap().push(m.to_string());
        }
    }
    let mut ws = ws?;
    // The templates the walk emitted that neither file holds, as it derived them.
    let local = ws.local.take().map(|(rom, facts)| {
        let taken = rom.len() - key.rom.len();
        crate::BODIES_DERIVED.fetch_add(taken, std::sync::atomic::Ordering::Relaxed);
        eprintln!(
            "DBV LOCAL BODIES: {taken} templates the release key does not hold, derived by this walk"
        );
        Box::new(ReleaseKey {
            rom,
            own: key.own.clone(),
            facts,
            file_digest: key.file_digest,
            path: key.path.clone(),
        })
    });
    let walk_ms = t_walk.elapsed().as_secs_f64() * 1e3;
    // The walk's split (wall ms: front, groups, tail, expand, then the flat schedule and the page
    // layout; CPU ms summed over the group threads: emission of the groups, their post-processing).
    let pp = st.post_parts;
    // Per group (wall ms on its thread): the largest three and the sum (the critical path is at
    // least the largest; the sum over the threads the ideal).
    let mut gm: Vec<(f64, usize, char)> =
        st.group_ms.iter().map(|&(g, c, ms)| (ms, g, c)).collect();
    gm.sort_by(|a, b| b.0.total_cmp(&a.0));
    eprintln!(
        "DBV WALK GROUPS: {} groups, sum {:.0} ms on {workers} threads (ideal {:.0} ms), largest {}",
        gm.len(),
        gm.iter().map(|g| g.0).sum::<f64>(),
        gm.iter().map(|g| g.0).sum::<f64>() / workers.max(1) as f64,
        gm.iter()
            .take(4)
            .map(|g| format!("{:.0} ms (group {} {})", g.0, g.1, g.2))
            .collect::<Vec<_>>()
            .join(", ")
    );
    eprintln!(
        "DBV WALK: state {state_ms:.0} ms (made once a process) | walk {walk_ms:.0} ms = front \
         {:.0} + groups {:.0} + tail {:.0} + entries {:.0} (no leaf expanded: {} entries over {} \
         leaves, {} leaves one by one) + ids {:.0} + units {:.0} | {} groups: {} emitted ({} hold an earlier one's record), {} captured by the \
         release macros ({} misfits, {} by structure), {} leaves emitted, {} instrs, {} new shapes | CPU ms: emit \
         {:.0} post {:.0} (selects {:.0} cut {:.0} prefix {:.0} bodies {:.0} recipes {:.0}) | {} of {} \
         piece calls stamped ({} not in the release: {} instrs; {} held, their body run: {} instrs), {} \
         leaves stamped, {} groups back to full emission, {} checked \
         against it",
        st.front_ms,
        st.groups_ms,
        st.tail_ms,
        st.entries_ms,
        st.entries,
        st.leaves,
        st.literal_leaves,
        st.flat_ms,
        st.units_ms,
        st.groups,
        st.groups - st.captured,
        st.shared,
        st.captured,
        st.capture_mismatch,
        st.stream_mismatch,
        st.leaves_emitted,
        st.instrs_emitted,
        st.new_digests,
        st.emit_ms,
        st.post_ms,
        pp[0],
        pp[1],
        pp[2],
        pp[3],
        pp[4],
        st.stamped,
        st.v3_calls,
        st.ran_missed.0,
        st.ran_missed.1,
        st.ran_held.0,
        st.ran_held.1,
        st.stamped_leaves,
        st.stamp_fallback,
        st.stamp_checked
    );
    for line in &st.class_lines {
        eprintln!("DBV WALK CLASSES: {line}");
    }
    #[cfg(feature = "parallel")]
    match kc {
        sched2::KcWalk::Replay(_) => eprintln!(
            "DBV KC REPLAY: {} K / C groups taken from the pinned bundle's records (nothing \
             emitted), {} captured with no record, {} records used",
            st.kc_replayed,
            st.kc_shadow_uncovered,
            st.kc_hits
                .iter()
                .collect::<std::collections::BTreeSet<_>>()
                .len()
        ),
        sched2::KcWalk::Shadow(_) => {
            eprintln!(
                "DBV KC SHADOW: {} K / C groups captured: {} equal on the replay (the pinned \
                 bundle), {} not replayable (capture alone), 0 differ",
                st.kc_shadow_equal + st.kc_shadow_uncovered,
                st.kc_shadow_equal,
                st.kc_shadow_uncovered
            );
            super::super::kc_bundle::gate_hits(&st.kc_hits, st.kc_shadow_uncovered);
        }
        sched2::KcWalk::Off if super::super::kc_bundle::collecting() => eprintln!(
            "DBV KC SHADOW: {} K / C groups captured: {} equal on the replay (the generation's \
             process maps), {} not replayable (capture alone), 0 differ",
            st.kc_shadow_equal + st.kc_shadow_uncovered,
            st.kc_shadow_equal,
            st.kc_shadow_uncovered
        ),
        sched2::KcWalk::Off | sched2::KcWalk::Apart | sched2::KcWalk::Emitted(..) => {}
    }
    #[cfg(test)]
    WALKS.lock().unwrap().push([
        swept.as_ref().map_or(0, |s| s.batches()),
        st.captured,
        st.kc_replayed,
        st.stamped,
    ]);
    if let Some(h) = ws.missing.iter().find(|h| key.own.contains(h)) {
        return Err(format!(
            "design B verify: a macro or bundle record names the template {h:032x}, which only the \
             program's own bodies hold: a record's templates are taken from the shared ROM {} \
             alone: refused",
            key.path
        ));
    }
    if let Some(h) = ws.missing.first() {
        return Err(format!(
            "design B verify: level 1 has {} templates the release key {} does not hold (first \
             {h:032x}): refused",
            ws.missing.len(),
            key.path
        ));
    }
    // The release generation's piece recording (`lean_plan kcbundle`) or cut check: on the
    // verifier's own plan and walk; nothing when neither runs.
    sched2::prec::on_walk(&ctx, plan, of)?;
    // Shipped closed items only from the bundle this walk's pin put in its context.
    #[cfg(feature = "parallel")]
    let shipped = kc.bundle();
    #[cfg(not(feature = "parallel"))]
    let shipped = None;
    Ok(EntrySchedule {
        entries: ws.entries,
        leaves: ws.leaves,
        units: ws.units,
        v2: ws.v2,
        v3: None,
        batches: swept.map(|swept| Batches {
            swept,
            state,
            kc,
            of,
            plan: *plan.id(),
        }),
        shipped,
        lazy: OnceLock::new(),
        local,
    })
}

/// Places `p` (chip coordinates) in the tables `tabs` (`(from, padded)` in row order), cut in
/// halves until each part lies inside one table at an offset its size divides.
fn place(p: Page, tabs: &[(u64, u64)], out: &mut [Vec<Page>]) -> Result<(), String> {
    let size = 1u64 << (p.k + p.d);
    let i = tabs.partition_point(|t| t.0 <= p.offset);
    if i == 0 {
        return Err(format!(
            "a page at row {} before the chip's tables",
            p.offset
        ));
    }
    let (from, padded) = tabs[i - 1];
    let local = p.offset - from;
    if p.offset + size <= from + padded && local.is_multiple_of(size) {
        out[i - 1].push(Page { offset: local, ..p });
        return Ok(());
    }
    if size == 1 {
        return Err(format!("row {} lies past the chip's tables", p.offset));
    }
    let half = size / 2;
    let (a, b) = if p.k > 0 {
        (
            Page { k: p.k - 1, ..p },
            Page {
                k: p.k - 1,
                q0: p.q0 + (1 << (p.k - 1)),
                offset: p.offset + half,
                ..p
            },
        )
    } else {
        (
            Page { d: p.d - 1, ..p },
            Page {
                d: p.d - 1,
                start: p.start + (1 << (p.d - 1)),
                offset: p.offset + half,
                ..p
            },
        )
    };
    place(a, tabs, out)?;
    place(b, tabs, out)
}

/// Seconds of each stage of [`level1_values`] (a report).
#[derive(Default, Debug, Clone, Copy)]
pub(crate) struct Stamps {
    /// The per-leaf checks (body, words, chip totals); `runs` includes them.
    pub(crate) checks: f64,
    pub(crate) runs: f64,
    pub(crate) layout: f64,
    pub(crate) paged: f64,
    pub(crate) b3l: f64,
    pub(crate) fixed: f64,
    /// The memory premises' reads checked one by one here: a schedule's in batches ([`check_premises`]).
    pub(crate) one_by_one: usize,
}

/// What [`check_entries`] gives a chunk: its entries' bodies, its rows per chip, its leaves.
type EntryChecks<'k> = (Vec<&'k Body>, [usize; NUM_CHIPS], usize);

/// [`level1_values`]'s per-entry checks on the entries `es`: each entry's body (a change of
/// template is one map lookup), its words against its template (an exact entry, [`exact`]), and
/// the chips' row totals and the leaves over its repeats.
fn check_entries<'k>(key: &'k ReleaseKey, es: &[Entry]) -> Result<EntryChecks<'k>, String> {
    let mut out: Vec<&Body> = Vec::with_capacity(es.len());
    let mut totals = [0usize; NUM_CHIPS];
    let mut leaves = 0usize;
    let mut last: Option<(u128, &Body)> = None;
    for e in es {
        let (h, i) = (e.body, e.first_seg);
        let body = match last {
            Some((lh, b)) if lh == h => b,
            _ => {
                let b: &Body = key.rom.get(&h).ok_or_else(|| {
                    format!(
                        "design B verify: level 1 leaf {i} has template {h:032x}, which the \
                         release key {} does not hold: refused",
                        key.path
                    )
                })?;
                last = Some((h, b));
                b
            }
        };
        if e.base.len() != body.n_words as usize || !exact(e) {
            return Err(format!(
                "design B verify: level 1 leaf {i} has {} words; its template {h:032x} has {}",
                e.base.len(),
                body.n_words
            ));
        }
        for c in 0..NUM_CHIPS {
            totals[c] += body.rows[c] as usize * e.count as usize;
        }
        leaves += e.count as usize;
        out.push(body);
    }
    Ok((out, totals, leaves))
}

/// The B3L chip's rows by leaf, in program order: each leaf's B3L rows at its B3L base word (the
/// rows of the leaves before it), an entry's first repeat at the rows before it, its stride the
/// rows of one repeat; refused otherwise. Returns the work in chunks of at most 1,024 repeats
/// (entry, first repeat, end repeat, the chunk's first row) and the rows in all, `from` those of the
/// leaves before `entries`.
type B3lChunk = (usize, u64, u64, usize);
fn b3l_chunks(
    entries: &[Entry],
    bodies: &[&Body],
    w: usize,
    from: usize,
) -> Result<(Vec<B3lChunk>, usize), String> {
    let c = compiler::chip::B3L;
    let mut chunks = Vec::new();
    let mut at = from as u64;
    for (ei, (e, body)) in entries.iter().zip(bodies).enumerate() {
        let r = body.rows[c] as usize;
        if r == 0 {
            continue;
        }
        if body.cst[c].len() != r * w || body.word[c].len() != r * w {
            return Err(format!(
                "design B verify: template {:032x}'s B3L cells are not its {r} rows of {w}",
                e.body
            ));
        }
        let (b, d) = (e.base[super::W_B3 as usize], e.stride[super::W_B3 as usize]);
        if b != at || (e.count > 1 && d != r as i64) {
            let i = if b != at {
                e.first_seg
            } else {
                e.first_seg + 1
            };
            return Err(format!(
                "design B verify: leaf {i}'s B3L base {} is not the {} rows before it",
                if b != at {
                    b
                } else {
                    word_at(e, super::W_B3 as usize, 1)
                },
                if b != at { at } else { at + r as u64 }
            ));
        }
        let n = u64::from(e.count);
        let mut q = 0u64;
        while q < n {
            let q1 = (q + 1024).min(n);
            chunks.push((ei, q, q1, (at + q * r as u64) as usize));
            q = q1;
        }
        at += r as u64 * n;
    }
    Ok((chunks, at as usize))
}

/// Refuses leaves whose B3L rows are not the chip's, more or fewer: a missing leaf's rows would count as
/// zero.
fn b3l_rows_fit(total: usize, real: usize) -> Result<(), String> {
    if total != real {
        return Err(format!(
            "design B verify: the leaves hold {total} B3L rows, the chip {real}"
        ));
    }
    Ok(())
}

/// ★ The B3L chip's tables (`tables`: (table, first row, real rows), each with weights in
/// `frame`) at their points, from the leaves' bodies with no row matrix. A B3L cell is its
/// body's constant, or the constant plus one of the leaf's words; by linearity each table's
/// column `j` is `Σ_(body, row) cst_j · Σ weight + Σ_(body, row) Σ weight · word_j`: per row,
/// its weight added once into its (body, inner row)'s weight sum and once times each distinct
/// word of that inner row (about 5 products a row, not 21), the constants and the words
/// distributed to their columns once per table at the end. The same sums as the matrix fold
/// ([`b3l_values_by_rows`], the reference the tests hold it to): the field is exact, the terms
/// only regrouped. Rows past every table are not counted (as the fold, which reads only the
/// tables' rows); a table past the chip's `real` rows is refused. The leaves may be a stretch of the
/// program's, their rows `chunks` ([`b3l_chunks`]): the caller holds the rows of all of them to `real`
/// ([`b3l_rows_fit`]).
#[allow(clippy::type_complexity)]
fn b3l_sums(
    (entries, bodies, chunks): (&[Entry], &[&Body], &[B3lChunk]),
    w: usize,
    real: usize,
    tables: &[(usize, usize, usize)],
    frame: &LevelFrame,
) -> Result<Vec<(usize, Vec<FEE>)>, String> {
    let c = compiler::chip::B3L;
    for &(t, from, n) in tables {
        if n == 0 {
            continue;
        }
        if from + n > real {
            return Err(format!(
                "design B verify: B3L table {t} past the chip's rows"
            ));
        }
        let weights = frame.weights[t]
            .as_ref()
            .expect("a digested table's weights");
        if n > weights.rows() {
            return Err(format!(
                "design B verify: B3L table {t}: {:?}",
                multilinear::Error::VariableCountMismatch {
                    expected: weights.rows(),
                    got: n,
                }
            ));
        }
    }
    // Each distinct body (by address) its virtual columns: per inner row, one for the row's
    // weight, then one per distinct word.
    struct RowCols {
        weight: usize,
        words: Vec<(u32, usize)>,
    }
    let mut body_of: crate::lfm::builder::WordMap<*const Body, usize> = Default::default();
    let mut plans: Vec<(&Body, Vec<RowCols>)> = Vec::new();
    let mut entry_plan: Vec<usize> = vec![usize::MAX; entries.len()];
    let mut vcols = 0usize;
    for (ei, body) in bodies.iter().enumerate() {
        let r = body.rows[c] as usize;
        if r == 0 {
            continue;
        }
        let id = *body as *const Body;
        let p = *body_of.entry(id).or_insert_with(|| {
            let rows = (0..r)
                .map(|k| {
                    let weight = vcols;
                    vcols += 1;
                    let mut words: Vec<(u32, usize)> = Vec::new();
                    for &wd in &body.word[c][k * w..(k + 1) * w] {
                        if wd != NONE && !words.iter().any(|x| x.0 == wd) {
                            words.push((wd, vcols));
                            vcols += 1;
                        }
                    }
                    RowCols { weight, words }
                })
                .collect();
            plans.push((body, rows));
            plans.len() - 1
        });
        entry_plan[ei] = p;
    }
    // The tables in row order, for the walk over each chunk's rows.
    let mut order: Vec<usize> = (0..tables.len()).filter(|&i| tables[i].2 > 0).collect();
    order.sort_by_key(|&i| tables[i].1);
    // One table's running sums in one task: the low weights' sums of the current block, the
    // virtual columns it touched, and the whole sums.
    struct Acc {
        block: usize,
        low: Vec<FEE>,
        live: Vec<usize>,
        on: Vec<bool>,
        sums: Vec<FEE>,
    }
    let flush = |acc: &mut Acc, high: &[FEE]| {
        let h = &high[acc.block];
        for v in acc.live.drain(..) {
            acc.sums[v] += h * &acc.low[v];
            acc.low[v] = FEE::zero();
            acc.on[v] = false;
        }
    };
    let per_task = chunks
        .par_iter()
        .fold(
            || -> Vec<Option<Acc>> { (0..tables.len()).map(|_| None).collect() },
            |mut accs, &(ei, q0, q1, row0)| {
                let (e, (_, rows)) = (&entries[ei], &plans[entry_plan[ei]]);
                let r = rows.len();
                let end = row0 + (q1 - q0) as usize * r;
                let mut oi = order.partition_point(|&i| tables[i].1 + tables[i].2 <= row0);
                while let Some(&ti) = order.get(oi) {
                    let (t, from, n) = tables[ti];
                    if from >= end {
                        break;
                    }
                    oi += 1;
                    let (lo, hi) = (row0.max(from), end.min(from + n));
                    if lo >= hi {
                        continue;
                    }
                    let weights = frame.weights[t]
                        .as_ref()
                        .expect("a digested table's weights");
                    let (lowbits, high, lw) = weights.parts();
                    let mask = (1usize << lowbits) - 1;
                    let acc = accs[ti].get_or_insert_with(|| Acc {
                        block: 0,
                        low: vec![FEE::zero(); vcols],
                        live: Vec::new(),
                        on: vec![false; vcols],
                        sums: vec![FEE::zero(); vcols],
                    });
                    let off = lo - row0;
                    let (mut q, mut k) = (q0 + (off / r) as u64, off % r);
                    for local in lo - from..hi - from {
                        let block = local >> lowbits;
                        if block != acc.block {
                            flush(acc, high);
                            acc.block = block;
                        }
                        let lwt = &lw[local & mask];
                        let rc = &rows[k];
                        let v = rc.weight;
                        if !acc.on[v] {
                            acc.on[v] = true;
                            acc.live.push(v);
                        }
                        acc.low[v] += *lwt;
                        for &(wd, v) in &rc.words {
                            let word = word_at(e, wd as usize, q);
                            if word == 0 {
                                continue;
                            }
                            if !acc.on[v] {
                                acc.on[v] = true;
                                acc.live.push(v);
                            }
                            acc.low[v] += FE::from(word) * lwt;
                        }
                        k += 1;
                        if k == r {
                            k = 0;
                            q += 1;
                        }
                    }
                }
                accs
            },
        )
        .map(|mut accs| {
            for (ti, acc) in accs.iter_mut().enumerate() {
                if let Some(acc) = acc {
                    let weights = frame.weights[tables[ti].0]
                        .as_ref()
                        .expect("a digested table's weights");
                    flush(acc, weights.parts().1);
                }
            }
            accs.into_iter()
                .map(|a| a.map(|a| a.sums))
                .collect::<Vec<Option<Vec<FEE>>>>()
        })
        .reduce(
            || (0..tables.len()).map(|_| None).collect(),
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(b) {
                    match (x.as_mut(), y) {
                        (Some(x), Some(y)) => {
                            for (p, q) in x.iter_mut().zip(y) {
                                *p += q;
                            }
                        }
                        (None, Some(y)) => *x = Some(y),
                        (_, None) => {}
                    }
                }
                a
            },
        );
    // Each table's columns: the virtual columns distributed by the bodies' cells.
    Ok(tables
        .iter()
        .zip(per_task)
        .map(|(&(t, _, _), vs)| {
            let mut sum = vec![FEE::zero(); w];
            if let Some(vs) = vs {
                for (body, rows) in &plans {
                    for (k, rc) in rows.iter().enumerate() {
                        let weight = &vs[rc.weight];
                        let cells = k * w..(k + 1) * w;
                        for ((out, cst), &wd) in sum
                            .iter_mut()
                            .zip(&body.cst[c][cells.clone()])
                            .zip(&body.word[c][cells])
                        {
                            if *cst != FE::zero() {
                                *out += *cst * weight;
                            }
                            if wd != NONE {
                                let v =
                                    rc.words.iter().find(|x| x.0 == wd).expect("a row's word").1;
                                *out += vs[v];
                            }
                        }
                    }
                }
            }
            (t, sum)
        })
        .collect())
}

/// ★ Level 1's digested values from the key and `sched`: for each table of `tables` (the
/// level's tables with instruction columns, `(table, height, count)` in table order), its
/// columns at its point (`points`, in the same order). `a` and `rows` are the level's shape
/// (the count pass's); `b3_lean` the builder's lean select pass. Multiplicity columns are zero
/// (the bodies leave them out; the digest drops them under witness multiplicities).
///
/// A schedule walked in batches ([`super::sched2::batches`]) is derived again here, each stretch of the
/// program evaluated and dropped before the next, its memory premises checked first: a column at a
/// point is a sum over the rows, so it is the sum of the stretches' ([`Level1Sums`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn level1_values(
    plan: &super::super::whir_block::WhirBlockPlan,
    key: &ReleaseKey,
    sched: &EntrySchedule,
    a: &WlfmArtifacts,
    rows: &ProgramRows,
    b3_lean: bool,
    tables: &[(usize, u8, usize)],
    points: &[Vec<FEE>],
) -> Result<(Vec<Vec<FEE>>, Stamps), String> {
    let key = sched.bodies(key);
    let mut sums = Level1Sums::new(key, a, rows, b3_lean, tables, points)?;
    #[cfg(feature = "canon-tiers")]
    if let Some(b) = &sched.batches {
        sums.page_from(&b.swept.pages)?;
        let one_by_one = b.again(plan, key, |v2, v3| {
            let stretch = Leaves::Units(v2);
            sums.count(&stretch, Some(v3))?;
            sums.add(&stretch, Some(v3))
        })?;
        sums.stamps.one_by_one = one_by_one;
        sums.check_counts(sched.leaves)?;
        return sums.finish();
    }
    #[cfg(not(feature = "canon-tiers"))]
    let _ = plan;
    // Under the walk's units (page order v2 evaluated from the records) no leaf of a unit is an
    // entry: the front's and the tail's entries are checked as entries, each unit by its record
    // (`Prep`: every template held, its word count the run's) and its interface (`Iface`: every
    // word it resolves in [0, 2^64), every argument and literal lane it reads held). Else every
    // leaf's entries.
    let leaves = match units_of(sched) {
        Some(v) => Leaves::Units(v),
        None => Leaves::Entries(sched.entries()?, &sched.units),
    };
    // Layout v3: the paged chips from the items (the units' checks and B3L as under v2).
    let v3 = v3_of(sched);
    sums.count(&leaves, v3)?;
    sums.check_counts(sched.leaves)?;
    sums.add(&leaves, v3)?;
    sums.finish()
}

/// The leaves of a schedule, or of a stretch of one.
enum Leaves<'s> {
    /// The walk's units, with the front's and the tail's entries.
    Units(&'s Units),
    /// Every leaf's entries, and the units' leaves.
    Entries(&'s [Entry], &'s [(usize, usize)]),
}

#[cfg(feature = "canon-tiers")]
impl Batches {
    /// The second sweep ([`super::sched2::batches::Swept::again`]) of the plan the first walked: each
    /// stretch to `each`. Its walks compare every leaf they derive with the bodies of `key`, the ones the
    /// stretch is evaluated with, whatever the process kept meanwhile. Returns the reads checked one by
    /// one.
    fn again(
        &self,
        plan: &super::super::whir_block::WhirBlockPlan,
        key: &ReleaseKey,
        mut each: impl FnMut(&Units, &V3) -> Result<(), String>,
    ) -> Result<usize, String> {
        if *plan.id() != self.plan {
            return Err(
                "design B verify: a schedule in batches of another statement: refused".into(),
            );
        }
        let table = super::super::whir_block::lean_plan::release_table(plan.elf_bytes())?;
        let mut mine = lock_kept(&self.state.kept).caches();
        let held = key.rom.iter().map(|(h, b)| (*h, Some(Arc::clone(b))));
        mine.rom
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .extend(held);
        let ctx = self.state.ctx((&mine.rom, &mine.dmap), table, self.kc);
        let walker = super::sched2::batches::Walker::new(&ctx, plan, self.of, &self.state.preps);
        self.swept
            .again(&walker, key, |s| each(&s.v2, &s.v3))
            .map_err(|e| format!("design B verify: {e}"))
    }
}

/// [`level1_values`]' sums, over the stretches of the program added so far, in program order.
struct Level1Sums<'a> {
    key: &'a ReleaseKey,
    rows: &'a ProgramRows,
    tables: &'a [(usize, u8, usize)],
    points: &'a [Vec<FEE>],
    trows: Vec<TableRows>,
    /// Each table's place in `tables`.
    point_of: Vec<Option<usize>>,
    /// The frame's weights: the B3L chip's tables (emission order) and the fixed tables.
    frame: LevelFrame,
    values: Vec<Option<Vec<FEE>>>,
    /// The rows by chip of the bodies counted, of the items counted (with items), and the leaves.
    totals: [usize; NUM_CHIPS],
    item_totals: Option<[u64; NUM_CHIPS]>,
    leaves: usize,
    /// Program in stretches: where each chip's next page of each size goes, and where the last one ends.
    next: Option<Box<[[super::PageCounts; NUM_CHIPS]; 2]>>,
    /// The B3L rows added.
    b3l: usize,
    stamps: Stamps,
}

/// Adds a table's columns over more rows to those so far, as many.
fn add_columns(held: &mut Option<Vec<FEE>>, more: Vec<FEE>) -> Result<(), String> {
    match held {
        Some(held) if held.len() != more.len() => {
            return Err(format!(
                "design B verify: a table of {} columns has {} in another stretch",
                held.len(),
                more.len()
            ));
        }
        Some(held) => {
            for (h, m) in held.iter_mut().zip(more) {
                *h += m;
            }
        }
        None => *held = Some(more),
    }
    Ok(())
}

impl<'a> Level1Sums<'a> {
    fn new(
        key: &'a ReleaseKey,
        a: &'a WlfmArtifacts,
        rows: &'a ProgramRows,
        b3_lean: bool,
        tables: &'a [(usize, u8, usize)],
        points: &'a [Vec<FEE>],
    ) -> Result<Self, String> {
        // The level's tables, and a point for each one with instruction columns.
        let (trows, _, _) =
            super::super::wlfm::table_rows(rows, super::super::wlfm::wlfm_chunk_log(), &a.cuts)?;
        if trows.len() != a.counts.len() {
            return Err(format!(
                "design B verify: {} tables for {} column counts",
                trows.len(),
                a.counts.len()
            ));
        }
        #[cfg(test)]
        {
            *L1_SEEN.lock().expect("the capture") =
                Some((trows.clone(), tables.to_vec(), points.to_vec()));
        }
        let mut point_of: Vec<Option<usize>> = vec![None; trows.len()];
        for (k, &(t, nv, count)) in tables.iter().enumerate() {
            if t >= trows.len() || count != a.counts[t] || points[k].len() != nv as usize {
                return Err(format!(
                    "design B verify: digested table {t} does not fit the shape"
                ));
            }
            point_of[t] = Some(k);
        }
        let frame = LevelFrame::new(trows.clone(), &a.counts, points, rows.real, b3_lean)
            .map_err(|r| r.text())?;
        Ok(Self {
            key,
            rows,
            tables,
            points,
            trows,
            point_of,
            frame,
            values: vec![None; tables.len()],
            totals: [0; NUM_CHIPS],
            item_totals: None,
            leaves: 0,
            next: None,
            b3l: 0,
            stamps: Stamps::default(),
        })
    }

    /// The program comes in stretches, with `pages` pages in all.
    #[cfg(feature = "canon-tiers")]
    fn page_from(&mut self, pages: &[super::PageCounts; NUM_CHIPS]) -> Result<(), String> {
        let mut next = Box::new([[[0; 64]; NUM_CHIPS]; 2]);
        for (c, counts) in pages.iter().enumerate() {
            next[0][c] = super::page_starts(counts)?;
            for (b, &n) in counts.iter().enumerate() {
                // The product and the sum are in range: `page_starts` made them.
                next[1][c][b] = next[0][c][b] + (n << (63 - b));
            }
        }
        self.next = Some(next);
        Ok(())
    }

    /// Checks the leaves of a stretch and counts them: every entry's body, its words against its
    /// template, the entries one after the other over their leaves, each body's widths, in parallel
    /// chunks; a change of template is one map lookup.
    fn count(&mut self, stretch: &Leaves<'_>, v3: Option<&V3>) -> Result<(), String> {
        let t = std::time::Instant::now();
        let (key, rows) = (self.key, self.rows);
        let checked: &[Entry] = match stretch {
            Leaves::Entries(e, _) => e,
            Leaves::Units(v) => units_flat(v),
        };
        const CHUNK: usize = 1 << 12;
        let parts: Vec<(Vec<&Body>, [usize; NUM_CHIPS], usize)> = checked
            .par_chunks(CHUNK)
            .map(|es| check_entries(key, es))
            .collect::<Result<_, String>>()?;
        let mut bodies: Vec<&Body> = Vec::with_capacity(checked.len());
        let mut totals = [0usize; NUM_CHIPS];
        let mut leaves = 0usize;
        for (b, t, n) in parts {
            bodies.extend(b);
            for c in 0..NUM_CHIPS {
                totals[c] += t[c];
            }
            leaves += n;
        }
        let follow = |es: &[Entry], from: usize| {
            es.iter()
                .scan(from, |at, e| {
                    let ok = e.first_seg == *at;
                    *at += e.count as usize;
                    Some(ok)
                })
                .all(|ok| ok)
        };
        let in_order = match stretch {
            Leaves::Entries(e, _) => follow(e, 0),
            Leaves::Units(v) => {
                let (ut, ul, ub) = units_totals(key, v)?;
                for c in 0..NUM_CHIPS {
                    totals[c] += ut[c];
                }
                leaves += ul;
                bodies.extend(ub);
                let (front, tail, tail_from) = units_front_tail(v);
                follow(front, 0) && follow(tail, tail_from)
            }
        };
        if !in_order {
            return Err("design B verify: the schedule's entries do not follow its leaves".into());
        }
        for c in 0..NUM_CHIPS {
            self.totals[c] += totals[c];
            if let Some(b) = bodies.iter().find(|b| b.width[c] != rows.width[c]) {
                return Err(format!(
                    "design B verify: a body of chip {c} is {} wide; level 1's chip {}",
                    b.width[c], rows.width[c]
                ));
            }
        }
        self.leaves += leaves;
        if let Some(v) = v3 {
            let held = self.item_totals.get_or_insert([0; NUM_CHIPS]);
            for (h, n) in held.iter_mut().zip(v3_totals(v)?) {
                *h = h
                    .checked_add(n)
                    .ok_or("design B verify: level 1's rows overflow")?;
            }
        }
        let t = t.elapsed().as_secs_f64();
        self.stamps.checks += t;
        self.stamps.runs += t;
        Ok(())
    }

    /// The leaves counted are the schedule's, and their rows by chip the shape's: the bodies' and the
    /// items'.
    fn check_counts(&self, leaves: usize) -> Result<(), String> {
        if self.leaves != leaves {
            return Err("design B verify: the schedule's entries do not follow its leaves".into());
        }
        for c in 0..NUM_CHIPS {
            let real = self.rows.real[c];
            if self.totals[c] != real {
                return Err(format!(
                    "design B verify: the schedule's bodies hold {} rows of chip {c}; level 1's shape \
                     {real}",
                    self.totals[c]
                ));
            }
            if let Some(t) = self.item_totals
                && t[c] != real as u64
            {
                return Err(format!(
                    "design B verify: layout v3's items hold {} rows of chip {c}; level 1's \
                     shape {real}",
                    t[c]
                ));
            }
        }
        Ok(())
    }

    /// `pages` (by chip) placed in the chips' tables: per digested table its chip and its pages.
    fn jobs(&self, pages: &[Vec<Page>]) -> Result<Vec<(usize, usize, Vec<Page>)>, String> {
        let mut jobs: Vec<(usize, usize, Vec<Page>)> = Vec::new();
        for c in (0..NUM_CHIPS).filter(|&c| c != compiler::chip::B3L || super::B3L_PAGED) {
            let mine: Vec<(usize, &TableRows)> = self
                .trows
                .iter()
                .enumerate()
                .filter(|(_, tr)| matches!(tr.source, TableSource::Chip { chip, .. } if chip == c))
                .collect();
            if mine.is_empty() {
                if !pages[c].is_empty() {
                    return Err(format!("design B verify: chip {c} has rows and no table"));
                }
                continue;
            }
            let tabs: Vec<(u64, u64)> = mine
                .iter()
                .map(|(_, tr)| match tr.source {
                    TableSource::Chip { from, .. } => (from as u64, tr.padded as u64),
                    _ => unreachable!(),
                })
                .collect();
            let mut out: Vec<Vec<Page>> = vec![Vec::new(); mine.len()];
            for p in &pages[c] {
                place(*p, &tabs, &mut out)?;
            }
            for ((t, _), ps) in mine.iter().zip(out) {
                // A stretch with no page in a table adds nothing to it.
                if self.point_of[*t].is_some_and(|k| self.values[k].is_none() || !ps.is_empty()) {
                    jobs.push((c, *t, ps));
                }
            }
        }
        Ok(jobs)
    }

    /// Adds a stretch's rows to the tables of the paged chips and of B3L.
    fn add(&mut self, stretch: &Leaves<'_>, v3: Option<&V3>) -> Result<(), String> {
        use compiler::chip;
        let (key, rows, points) = (self.key, self.rows, self.points);
        // Under the walk, layout v3's items' pages; else (a schedule with no items, the tests') the
        // entries' pages in page order version 2 through each unit's inner layout
        // ([`super::layout_v2_entries`]).
        let t = std::time::Instant::now();
        let pages: Vec<Vec<Page>> = match (v3, stretch, &mut self.next) {
            (Some(v), _, None) => {
                let items = v3_items(v);
                (0..NUM_CHIPS)
                    .into_par_iter()
                    .map(|c| super::layout_items_chip(&items, c))
                    .collect()
            }
            #[cfg(feature = "canon-tiers")]
            (Some(v), _, Some(next)) => {
                let items = v3_items(v);
                next[0]
                    .par_iter_mut()
                    .enumerate()
                    .map(|(c, next)| super::layout_stretch_chip(&items, c, next))
                    .collect()
            }
            (None, Leaves::Entries(e, units), None) => super::layout_v2_entries(e, units, &key.rom)
                .map_err(|e| format!("design B verify: level 1's page order v2: {e}"))?,
            _ => return Err("design B verify: level 1's paged chips have no evaluation".into()),
        };
        self.stamps.layout += t.elapsed().as_secs_f64();

        // Paged chips: the pages placed in their tables, each table summed at its point.
        let t = std::time::Instant::now();
        let point_of = &self.point_of;
        let paged: Vec<(usize, Vec<FEE>)> = self
            .jobs(&pages)?
            .par_iter()
            .map(|(c, t, ps)| {
                let k = point_of[*t].expect("a digested table");
                let (r, width) = (&points[k], rows.width[*c]);
                let sums = match (v3, stretch) {
                    (Some(v), _) => v3_eval(v, &key.rom, *c, ps, r, width),
                    (None, Leaves::Entries(e, _)) => {
                        super::eval_chip(*c, e, ps, &key.rom, r, width)
                    }
                    (None, Leaves::Units(_)) => unreachable!("no pages without items"),
                };
                (k, sums)
            })
            .collect();
        for (k, v) in paged {
            add_columns(&mut self.values[k], v)?;
        }
        self.stamps.paged += t.elapsed().as_secs_f64();

        let t = std::time::Instant::now();
        if !super::B3L_PAGED && rows.real[chip::B3L] > 0 {
            let c = chip::B3L;
            // The leaves holding B3L rows, in program order: under the units each unit's runs at its
            // interface ([`units_b3l`]), else the entries.
            let b3_owned: Vec<Entry>;
            let b3_entries: &[Entry] = match stretch {
                Leaves::Entries(e, _) => e,
                Leaves::Units(v) => {
                    b3_owned = units_b3l(v, &key.rom)?;
                    &b3_owned
                }
            };
            let bodies: Vec<&Body> = b3_entries
                .iter()
                .map(|e| {
                    key.rom.get(&e.body).map(|b| &**b).ok_or_else(|| {
                        format!("design B verify: template {:032x} not held", e.body)
                    })
                })
                .collect::<Result<_, String>>()?;
            let b3_tables: Vec<(usize, usize, usize)> = self
                .trows
                .iter()
                .enumerate()
                .filter_map(|(t, tr)| match tr.source {
                    TableSource::Chip { chip, from, real } if chip == c => {
                        self.point_of[t].map(|_| (t, from, real))
                    }
                    _ => None,
                })
                .collect();
            let (w, real) = (rows.width[c], rows.real[c]);
            let (chunks, total) = b3l_chunks(b3_entries, &bodies, w, self.b3l)?;
            self.b3l = total;
            if self.next.is_none() {
                b3l_rows_fit(total, real)?;
            }
            let leaves = (b3_entries, &bodies[..], &chunks[..]);
            for (t, v) in b3l_sums(leaves, w, real, &b3_tables, &self.frame)? {
                let k = self.point_of[t].expect("a digested table");
                add_columns(&mut self.values[k], v)?;
            }
        }
        self.stamps.b3l += t.elapsed().as_secs_f64();
        Ok(())
    }

    /// The values, every stretch added.
    fn finish(mut self) -> Result<(Vec<Vec<FEE>>, Stamps), String> {
        // In stretches: every page the starts were made for was placed, and every B3L row counted.
        if let Some(next) = &self.next {
            if next[0] != next[1] {
                return Err(
                    "design B verify: level 1's pages are not those its layout was made for: refused"
                        .into(),
                );
            }
            b3l_rows_fit(self.b3l, self.rows.real[compiler::chip::B3L])?;
        }
        let t = std::time::Instant::now();
        for (t, v) in fixed_sums(&self.frame).map_err(|r| r.text())? {
            if let Some(k) = self.point_of[t] {
                self.values[k] = Some(v);
            }
        }
        self.stamps.fixed = t.elapsed().as_secs_f64();
        let values = self
            .values
            .into_iter()
            .zip(self.tables)
            .map(|(v, &(t, _, count))| match v {
                Some(v) if v.len() == count => Ok(v),
                Some(v) => Err(format!(
                    "design B verify: table {t} evaluated {} columns of {count}",
                    v.len()
                )),
                None => Err(format!("design B verify: table {t} has no evaluation")),
            })
            .collect::<Result<_, _>>()?;
        Ok((values, self.stamps))
    }
}

#[cfg(test)]
#[path = "verify_testkit.rs"]
mod testkit;
#[cfg(test)]
pub(crate) use testkit::*;

#[cfg(test)]
pub(crate) mod tests {
    use super::super::body_id;
    use super::*;

    /// ★ The ROM is held to the key's pin on the digest of the bytes parsed: a key that pins no
    /// ROM, or another ROM, is refused by name; the pinned digest is accepted.
    #[test]
    fn an_unpinned_or_substituted_rom_is_refused() {
        let parsed = *blake3::hash(b"the ROM bytes parsed").as_bytes();
        let other = *blake3::hash(b"a substituted ROM").as_bytes();
        let e = rom_pin_holds("rom.bin", &parsed, None).unwrap_err();
        assert!(e.contains("pins no ROM"), "{e}");
        let e = rom_pin_holds("rom.bin", &parsed, Some(other)).unwrap_err();
        assert!(e.contains("is not the one the verifier key pins"), "{e}");
        assert!(rom_pin_holds("rom.bin", &parsed, Some(parsed)).is_ok());
    }

    /// ★ The K / C bundle's rule under a key that pins one, as the verify entries and the release
    /// gate ask it: a bundle whose bytes are not the pinned ones is refused, and so is the pinned
    /// bundle of another release (its ELF, ROM or macros are not the key's own).
    #[cfg(all(feature = "parallel", feature = "canon-tiers"))]
    #[test]
    fn a_bundle_off_the_keys_pin_or_release_is_refused() {
        use super::super::super::kc_bundle::{
            KC_SOURCE_DIGEST, KcBundle, ReleaseIds, write_bundle,
        };
        use super::super::super::verifier_key::VerifierKey;
        let elf = b"the guest";
        let ids = ReleaseIds {
            elf: *blake3::hash(elf).as_bytes(),
            shape_table: [2; 32],
            rom: [3; 32],
            macros: [4; 32],
        };
        let none = std::collections::BTreeMap::new();
        let bytes = write_bundle(&ids, &KC_SOURCE_DIGEST, &none, &none, &none, &[]);
        let b = KcBundle::parse(&bytes).expect("an empty bundle of this build");
        let key = |elf: &[u8], rom: u8| {
            VerifierKey::new(elf)
                .with_designb_rom([rom; 32])
                .with_designb_macros([4; 32])
                .with_designb_kc_bundle(b.file_digest)
        };
        assert_eq!(
            kc_pin_holds("kc.bin", &b, b.file_digest, &key(elf, 3)),
            Ok(())
        );
        let why = kc_pin_holds("kc.bin", &b, [9; 32], &key(elf, 3)).unwrap_err();
        assert!(
            why.contains("is not the one the verifier key pins"),
            "{why}"
        );
        let why = kc_pin_holds("kc.bin", &b, b.file_digest, &key(b"another guest", 3)).unwrap_err();
        assert!(why.contains("was made for another ELF"), "{why}");
        let why = kc_pin_holds("kc.bin", &b, b.file_digest, &key(elf, 5)).unwrap_err();
        assert!(why.contains("was made for another ROM"), "{why}");
    }

    /// The plan of a synthetic statement of `elf` that has K, C and E groups, the classes a macro takes.
    #[cfg(feature = "designb-v3")]
    pub(crate) fn plan_with_macro_groups(elf: &[u8]) -> crate::lfm::whir_block::WhirBlockPlan {
        plan_of_spec(elf, &crate::lfm::designb_host::tests::Spec::Gov { h: 0 })
    }

    /// The plan of the synthetic statement `spec` of `elf`.
    #[cfg(feature = "designb-v3")]
    pub(crate) fn plan_of_spec(
        elf: &[u8],
        spec: &crate::lfm::designb_host::tests::Spec,
    ) -> crate::lfm::whir_block::WhirBlockPlan {
        use crate::lfm::designb_host::tests::spec_statement;
        plan_of_statement(elf, &spec_statement(elf, spec).expect("a statement"))
    }

    /// The plan of `statement` of `elf`, its prepared stacks committed here.
    #[cfg(feature = "designb-v3")]
    pub(crate) fn plan_of_statement(
        elf: &[u8],
        statement: &crate::block_whir::OwnedBlockStatement,
    ) -> crate::lfm::whir_block::WhirBlockPlan {
        use crate::lfm::verifier_key::{KeyMode, VerifierKey};
        use crate::lfm::whir_block::PreparedRootsFrom;
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let key = std::sync::Mutex::new(VerifierKey::from_elf(elf).expect("the key"));
        let from = PreparedRootsFrom::Verifier(KeyMode::CaptureInputs(&key));
        let (elf, view) = (elf.into(), statement.view());
        crate::lfm::levels::level_plan_with(elf, &opts, &format, view, from, None, false)
            .expect("a plan")
    }

    /// ★ The verifier's walk takes a template that a macro record names from the shared ROM alone. Three
    /// keys hold the same bodies, each the right one, and differ in which are the program's own: none; every
    /// one that no record names, which the walk emits and takes; every one that a record names, of which the
    /// ones of a captured group are refused by id. Two lack bodies: every one that no record names, which
    /// the walk derives and takes beside the captured groups; every one that a record names, refused.
    #[cfg(feature = "designb-v3")]
    #[test]
    fn a_macro_record_takes_no_body_of_the_programs_own() {
        use crate::lfm::designb_host::sched2::{MacroFile, macros_of};
        const ROLE: &str = "RECORD_NAMES_ROLE";
        let elf = crate::lfm::output_slot::tests::digest_guest();
        let plan = plan_with_macro_groups(&elf);
        let Ok(role) = std::env::var(ROLE) else {
            let name = format!("record-names-{}", std::process::id());
            let path = std::env::temp_dir().join(name);
            std::fs::write(&path, macros_of(&plan).0).unwrap();
            for role in ["none", "emitted", "named", "emitted absent", "named absent"] {
                let vars = [(ROLE, role.as_ref()), (MACROS_ENV, path.as_os_str())];
                let test = "lfm::designb_host::verify::tests::\
                            a_macro_record_takes_no_body_of_the_programs_own";
                assert!(!crate::lfm::bound_files::alone(test, &vars), "the parent");
            }
            std::fs::remove_file(&path).unwrap();
            return;
        };
        let file = MacroFile::open_path(&std::env::var(MACROS_ENV).unwrap()).expect("the macros");
        let named = file.named_templates().expect("the records");
        let rom = derived_bodies(&plan).expect("the bodies");
        let picked = |h: &u128| match role.split(' ').next().unwrap() {
            "none" => false,
            "emitted" => !named.contains(h),
            _ => named.contains(h),
        };
        let apart: std::collections::HashSet<u128> =
            rom.keys().filter(|h| picked(h)).copied().collect();
        assert_eq!(apart.is_empty(), role == "none");
        let absent = role.ends_with("absent");
        let (mut rom, mut own) = (rom, apart.clone());
        if absent {
            rom.retain(|h, _| !apart.contains(h));
            own.clear();
        }
        let facts = rom.iter().map(|(h, b)| (*h, Facts::of(b))).collect();
        let pins =
            crate::lfm::verifier_key::VerifierKey::new(&elf).with_designb_macros(file.digest);
        check_macros_pin(Some(&pins)).expect("the pinned macros");
        let key = ReleaseKey {
            rom,
            own,
            facts,
            file_digest: [0; 32],
            path: "test".into(),
        };
        let of = crate::lfm::whir_block::PartsOf::Closed;
        let walked =
            level1_schedule(&plan, of, &key, None).and_then(|mut s| s.page_items(&plan, of, &key));
        if role.starts_with("named") {
            let e = walked.expect_err("a record names it");
            let why = match absent {
                true => "templates the release key test does not hold",
                false => "a macro or bundle record names the template",
            };
            assert!(e.contains(why), "{e}");
            assert!(
                apart.iter().any(|h| e.contains(&format!("{h:032x}"))),
                "{e}"
            );
            return;
        }
        walked.unwrap_or_else(|e| panic!("{role}: {e}"));
        let derived = if absent { apart.len() } else { 0 };
        assert_eq!(crate::bodies_derived(), derived, "{role}");
    }

    /// ★ Level 1 derived in batches of groups is level 1 walked whole: the rows by chip, the leaves and
    /// every digested column at random points, for a group a batch, a few and all in one, of captured
    /// groups and emitted ones whose templates the walk derives itself; for a closed block and for each
    /// leaf of a range file. Then again under a pinned bundle made from this plan's own walk, with
    /// groups replayed from it and calls stamped. One leaf decides which way a program goes. What the first sweep tells the
    /// second is held to it: each change of it is refused. Last, under a bundle that does not fit the plan's
    /// groups: [`a_second_pass_decides_level_1s_refusal`].
    #[cfg(feature = "designb-v3")]
    #[test]
    fn batches_give_the_whole_walks_level_1() {
        use crate::lfm::designb_host::sched2::{MacroFile, batches, macros_of};
        use crate::lfm::whir_block::PartsOf;
        const TEST: &str = "lfm::designb_host::verify::tests::batches_give_the_whole_walks_level_1";
        let elf = crate::lfm::output_slot::tests::digest_guest();
        // Its CPU, KECCAK_RND and ECDAS tables fill slots: C groups, and one K group (`macros_of` records
        // no more of a key).
        let spec = crate::lfm::designb_host::tests::Spec::Slot {
            cpu: 13,
            krnd: 5,
            ecdas: 0,
            h: 0,
            runtime: &[],
            private: 0,
        };
        let mut plan = plan_of_spec(&elf, &spec);
        const STEP: &str = "BATCHES_STEP";
        const OUT: &str = "BATCHES_BUNDLE_OUT";
        use crate::lfm::kc_bundle::{KC_BUNDLE_ENV, release_bundle};
        let Ok(step) = std::env::var(STEP) else {
            let dir = std::env::temp_dir().join(format!("batches-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            let [macros, rom, bundle, level_1] =
                ["macros", "rom", "bundle", "level 1"].map(|f| dir.join(f));
            std::fs::write(&macros, macros_of(&plan).0).unwrap();
            let bodies = derived_bodies(&plan).expect("the bodies");
            let bodies = bodies
                .iter()
                .map(|(h, b)| (*h, named_body_bytes(b, ("", 0))));
            std::fs::write(&rom, rom_file_of_bodies(bodies.collect())).unwrap();
            for (step, named) in [
                ("derive", OUT),
                ("collect", OUT),
                ("replay", KC_BUNDLE_ENV),
                ("misfit", KC_BUNDLE_ENV),
            ] {
                if step == "misfit" {
                    let made = std::fs::read(&bundle).unwrap();
                    let short = crate::lfm::file_tamper_tests::bundle_without_last_leaves;
                    let misfit = short(&made, &derived_bodies(&plan).expect("the bodies"));
                    assert!(misfit != made, "a template of several leaves");
                    std::fs::write(&bundle, misfit).unwrap();
                }
                let vars = [
                    (LEVEL_1, level_1.as_os_str()),
                    (STEP, step.as_ref()),
                    (MACROS_ENV, macros.as_os_str()),
                    (KEY_ENV, rom.as_os_str()),
                    (named, bundle.as_os_str()),
                ];
                assert!(!crate::lfm::bound_files::alone(TEST, &vars), "the parent");
            }
            std::fs::remove_dir_all(&dir).unwrap();
            return;
        };
        let file = MacroFile::open_path(&std::env::var(MACROS_ENV).unwrap()).expect("the macros");
        let named = file.named_templates().expect("the records");
        let mut rom = derived_bodies(&plan).expect("the bodies");
        if step == "derive" {
            rom.retain(|h, _| named.contains(h));
        }
        let rom_pin = index_pin(&std::fs::read(std::env::var(KEY_ENV).unwrap()).unwrap()).unwrap();
        let mut pins =
            crate::lfm::verifier_key::VerifierKey::new(&elf).with_designb_macros(file.digest);
        check_macros_pin(Some(&pins)).expect("the pinned macros");
        // The pin a verify entry would hand down.
        let (took, mut pin) = (ByKey::default(), None);
        if let Some((_, b)) = release_bundle().expect("the bundle, if any") {
            pins = pins
                .with_designb_rom(rom_pin)
                .with_designb_kc_bundle(b.file_digest);
            pin = Some(check_kc_pin(Some(&pins), &took).expect("the pinned bundle"));
        }
        assert_eq!(pin.is_some(), ["replay", "misfit"].contains(&step.as_str()));
        let key = ReleaseKey {
            facts: rom.iter().map(|(h, b)| (*h, Facts::of(b))).collect(),
            rom,
            own: Default::default(),
            file_digest: [0; 32],
            path: "test".into(),
        };
        let of = PartsOf::Closed;
        if step == "collect" {
            let walk = || level1_schedule(&plan, of, &key, None).map(drop);
            let (bundle, line) =
                crate::lfm::kc_release::bundle_of(&elf, || Ok(rom_pin), 1, walk).expect("a bundle");
            println!("{line}");
            std::fs::write(std::env::var(OUT).unwrap(), bundle).unwrap();
            return;
        }
        if step == "misfit" {
            return a_second_pass_decides_level_1s_refusal(&plan, &key, pin.expect("a pin"));
        }
        // Who runs the verifier decides which way, and nothing else does.
        use crate::lfm::verifier_key::VerifyMemory;
        for (memory, most, batch) in [
            (VerifyMemory::Low, 1 << 20, 1 << 20),
            (VerifyMemory::OnePass, usize::MAX, 0),
            (VerifyMemory::Auto, batches::MOST_LEAVES, 64 << 16),
        ] {
            plan.memory = memory;
            let limits = batches::limits(&plan, of, 64).unwrap();
            assert_eq!((limits.most, limits.batch), (most, batch), "{memory:?}");
            // Under the small limit the number of groups may tell already.
            let whole = limits.begin_whole || memory == VerifyMemory::Low;
            assert!(whole, "{memory:?}: a small program");
        }
        batches_are_the_whole(&plan, of, &key, pin);
        // Two cards: the first groups one's, the others the other's.
        let n = plan.num_groups();
        let map: Vec<u8> = (0..n).map(|g| u8::from(g >= n / 2)).collect();
        let map = crate::lfm::cluster_levels::LeafMap::decode(&map, n).expect("a leaf map");
        let plan = plan.with_cluster_leaf_map(&map).expect("a range plan");
        for leaf in 0..2 {
            batches_are_the_whole(&plan, PartsOf::Leaf(leaf), &key, pin);
        }
    }

    /// The file where the walk under the bundle that fits leaves its tables' heights and level 1's digest.
    #[cfg(feature = "designb-v3")]
    const LEVEL_1: &str = "BATCHES_LEVEL_1";

    /// A point for each table of these heights, the same ones every time.
    #[cfg(feature = "designb-v3")]
    fn points_of(heights: impl Iterator<Item = usize>) -> Vec<Vec<FEE>> {
        let mut seed = 7u64;
        let mut draw = || {
            seed = seed.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(1);
            FE::from(seed >> 1)
        };
        heights
            .map(|n| {
                (0..n)
                    .map(|_| FEE::from_raw([draw(), draw(), draw()]))
                    .collect()
            })
            .collect()
    }

    /// ★ Under a pinned bundle whose piece templates lack a leaf, level 1 itself is refused, before anything
    /// reads its digest: the walk, the shape, the points, the premises and the evaluation are the verifier's
    /// own. The second pass takes nothing from the bundle and gives the digest that the walk under the
    /// bundle that fits gave, so the true claim is accepted. Another digest is refused by the second pass
    /// too, and so are points of another shape, by level 1 both times.
    #[cfg(feature = "designb-v3")]
    fn a_second_pass_decides_level_1s_refusal(
        plan: &crate::lfm::whir_block::WhirBlockPlan,
        key: &ReleaseKey,
        pin: KcPin,
    ) {
        use crate::lfm::last_level::ProofCompression;
        use crate::lfm::levels::{PiecesLevel, Refused, keyed_shape, with_second_pass};
        let level_1 = std::fs::read_to_string(std::env::var(LEVEL_1).unwrap()).unwrap();
        let (heights, claim) = level_1.split_once('\n').expect("two lines");
        let points = points_of(heights.split(' ').map(|n| n.parse().unwrap()));
        let level = ProofCompression::Four;
        let digest = |points: &[Vec<FEE>], pin: Option<KcPin>| -> Result<String, String> {
            let of = PiecesLevel {
                of: crate::lfm::whir_block::PartsOf::Closed,
                name: "level 1",
                at: (level.stop(), 1),
                last: level.last(),
                bound: *plan.id(),
            };
            let mut lap = crate::lfm::verify_stamps::Lap::start();
            let s = keyed_shape(plan, key, of, points, false, &mut lap, pin)?;
            check_premises(key, &s.sched)?;
            let a = &s.build.artifacts;
            let lean = plan.closed_block_builder().b3_lean();
            let (values, _) =
                level1_values(plan, key, &s.sched, a, &s.rows, lean, &s.tables, &s.points)?;
            let words = crate::lfm::wlfm::digest_of_values(a, &s.tables, &s.points, &values)?;
            Ok(format!("{words:?}"))
        };
        // The verdict on `claim` at `points`, and each pass's refusal and what its walk took.
        let verify = |points: &[Vec<FEE>], claim: &str| {
            let (mut passes, before) = (Vec::new(), crate::second_passes());
            let taken = || pin.took().taken().map_or([0; 3], |(taken, _)| taken);
            let verdict = with_second_pass(Some(pin), plan.id(), |pin| {
                let earlier = taken();
                let made = digest(points, pin);
                let now = taken();
                let took: [usize; 3] = std::array::from_fn(|i| now[i] - earlier[i]);
                passes.push((made.as_ref().err().cloned(), took));
                (made? == claim)
                    .then_some(())
                    .ok_or_else(|| Refused::by_check("LayerRelationMismatch", "another".into()))
            });
            let [(first, took), (second, _)] = &passes[..] else {
                panic!("{passes:?}")
            };
            assert_eq!(crate::second_passes() - before, 1);
            println!("LEVEL 1 REFUSED: {first:?} after {took:?}; then {second:?}: {verdict:?}");
            assert!(
                first.is_some() && took[1] > 0,
                "level 1 refuses: {passes:?}"
            );
            let last = *WALKS.lock().unwrap().last().expect("a walk that returned");
            assert_eq!(last[1..], [0; 3], "the second takes nothing");
            (verdict, second.clone())
        };
        let named = crate::replay_misfits();
        assert_eq!(verify(&points, claim), (Ok(()), None));
        assert!(crate::replay_misfits() > named, "the groups are named");
        assert_eq!(
            verify(&points, "another digest"),
            (Err("another".into()), None)
        );
        let (verdict, second) = verify(&points[1..], claim);
        assert!(second.is_some() && verdict == Err(second.unwrap()));
    }

    /// [`batches_give_the_whole_walks_level_1`] for the program `of` of `plan`.
    #[cfg(feature = "designb-v3")]
    fn batches_are_the_whole(
        plan: &crate::lfm::whir_block::WhirBlockPlan,
        of: crate::lfm::whir_block::PartsOf,
        key: &ReleaseKey,
        pin: Option<KcPin>,
    ) {
        use crate::lfm::designb_host::sched2::batches;
        use crate::lfm::levels::level1_shape_for_tiers;
        let closed = matches!(of, crate::lfm::whir_block::PartsOf::Closed);
        // The schedule of a walk that holds at most `most` leaves, else batches of about `batch`.
        let walk = |most: usize, batch: usize| {
            *batches::FOR_TEST.lock().unwrap() = Some(batches::Limits {
                most,
                begin_whole: true,
                batch,
            });
            let mut s = level1_schedule(plan, of, key, pin).expect("a schedule");
            s.page_items(plan, of, key).expect("the items");
            s
        };
        // What the last walk took from the release: its captured groups, those replayed, its stamped calls.
        let taken = || {
            let [_, taken @ ..] = *WALKS.lock().unwrap().last().unwrap();
            taken
        };
        let whole = walk(usize::MAX, 0);
        let want_taken = taken();
        let [captured, replayed, stamped] = want_taken;
        assert!(captured > 0 || !closed, "K and C groups");
        match pin {
            None => assert_eq!([replayed, stamped], [0; 2]),
            // One card's groups may all be of one sort.
            Some(_) if !closed => assert!(replayed + stamped > 0, "{want_taken:?}"),
            Some(_) => assert!(replayed > 0 && stamped > 0, "{want_taken:?}"),
        }
        let totals = whole.totals(key).unwrap();
        let level = crate::lfm::last_level::ProofCompression::Four;
        let (rows, build) = level1_shape_for_tiers(plan, totals, level).expect("a shape");
        let a = &build.artifacts;
        let tables = a.digested_tables();
        let points = points_of(tables.iter().map(|t| usize::from(t.1)));
        let lean = plan.closed_block_builder().b3_lean();
        let values = |s: &EntrySchedule| {
            check_premises(key, s)?;
            level1_values(plan, key, s, a, &rows, lean, &tables, &points).map(|v| v.0)
        };
        let want = values(&whole).expect("the whole walk's values");
        let digest = |v: &[Vec<FEE>]| {
            crate::lfm::wlfm::digest_of_values(a, &tables, &points, v).expect("a digest")
        };
        let want_digest = digest(&want);
        if closed && pin.is_some() {
            let heights: Vec<String> = tables.iter().map(|t| t.1.to_string()).collect();
            let level_1 = format!("{}\n{want_digest:?}", heights.join(" "));
            std::fs::write(std::env::var(LEVEL_1).unwrap(), level_1).unwrap();
        }
        assert!(whole.batches.is_none() && want.iter().flatten().any(|x| *x != FEE::zero()));

        let units = whole.v2.as_ref().unwrap();
        let in_groups: usize = units.preps.iter().map(|p| p.leaves).sum();
        assert!(
            walk(in_groups, 1).batches.is_none(),
            "as many as it may hold"
        );
        let groups = units.preps.len();
        for (most, leaves) in [
            (in_groups - 1, 1),
            (1, 1),
            (1, in_groups / 3),
            (1, usize::MAX),
        ] {
            let s = walk(most, leaves);
            assert_eq!(taken(), want_taken, "{most} {leaves}");
            let n = s.batches.as_ref().expect("batches").swept.batches();
            match leaves {
                1 => assert!(n > 1 && n <= groups, "{n} batches of {groups} groups"),
                usize::MAX => assert_eq!(n, 1),
                // As many as the threads begin at once may be all.
                _ => assert!(n < groups, "{n} batches of {groups} groups"),
            }
            assert!(s.entries().is_err_and(|e| e.contains("holds no entries")));
            assert_eq!((s.totals(key).unwrap(), s.leaves), (totals, whole.leaves));
            let got = values(&s).expect("the batches' values");
            assert!(
                got == want && digest(&got) == want_digest,
                "{most} {leaves}"
            );
        }
        if !closed {
            return;
        }
        let mut s = walk(1, 1);
        s.batches.as_mut().unwrap().plan[0] ^= 1;
        let e = values(&s).expect_err("another plan");
        assert!(e.contains("of another statement"), "{e}");
        for (what, change, why) in batches::CHANGES {
            let mut s = walk(1, 1);
            change(&mut s.batches.as_mut().unwrap().swept);
            let e = values(&s).expect_err(what);
            assert!(e.contains(why), "{what}: {e}");
        }
    }

    /// A one-chip body (chip CONST) of one row: `cells` as (constant, word), `n_words` words.
    pub(crate) fn body(cells: &[(u64, u32)], n_words: u32) -> Body {
        let mut rows = [0u32; NUM_CHIPS];
        let mut width = [0usize; NUM_CHIPS];
        let mut cst: [Vec<FE>; NUM_CHIPS] = Default::default();
        let mut word: [Vec<u32>; NUM_CHIPS] = Default::default();
        rows[0] = 1;
        width[0] = cells.len();
        cst[0] = cells.iter().map(|c| FE::from(c.0)).collect();
        word[0] = cells.iter().map(|c| c.1).collect();
        Body {
            rows,
            width,
            cst,
            word,
            n_words,
            val0: n_words,
            n_instrs: 1,
            label: "test",
            nz: Default::default(),
        }
    }

    /// ★ The B3L tables folded with no row matrix are the matrix fold's: random leaves of
    /// four B3L bodies (one row and three, words shared between cells and cells with a constant
    /// and a word, zero words), repeated and strided, over tables cut inside a repeat and inside
    /// a body, under heights below, at and above the low table's 2^12 rows, one table past the
    /// last row (zero) and one with no rows.
    #[test]
    fn b3l_without_the_row_matrix_is_the_matrix_fold() {
        use super::super::super::wlfm::TableRows;
        let c = compiler::chip::B3L;
        let w = 21usize;
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut rng = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        // A body of `r` B3L rows: each cell a constant, a word (of 1..5) or both.
        let mut b3_body = |r: usize, n_words: u32| -> Body {
            let mut b = body(&[], n_words);
            b.rows = [0; NUM_CHIPS];
            b.rows[c] = r as u32;
            b.width[c] = w;
            for _ in 0..r * w {
                let (cst, wd) = match rng() % 4 {
                    0 => (0, NONE),
                    1 => (rng() % 1000, NONE),
                    2 => (0, 1 + (rng() % (u64::from(n_words) - 1)) as u32),
                    _ => (rng() % 50, 1 + (rng() % (u64::from(n_words) - 1)) as u32),
                };
                b.cst[c].push(FE::from(cst));
                b.word[c].push(wd);
            }
            b
        };
        let bodies_owned = [b3_body(1, 4), b3_body(3, 6), b3_body(2, 3), b3_body(1, 2)];
        let mut rng = {
            let mut seed = 0x9E37_79B9_7F4A_7C15u64;
            move || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed
            }
        };
        let mut entries = Vec::new();
        let mut bodies: Vec<&Body> = Vec::new();
        let mut at = 0u64;
        while at < 9000 {
            let bi = (rng() % 4) as usize;
            let body = &bodies_owned[bi];
            let r = u64::from(body.rows[c]);
            let count = 1 + (rng() % 40) as u32;
            let n = body.n_words as usize;
            // Every repeat's word at or above zero: bases from 200, strides in -3..=3, 40
            // repeats at most.
            let mut base: Vec<u64> = (0..n).map(|_| 200 + rng() % 3_000_000).collect();
            let mut stride: Vec<i64> = (0..n).map(|_| (rng() % 7) as i64 - 3).collect();
            if rng() % 5 == 0 {
                base[n - 1] = 0;
                stride[n - 1] = 0;
            }
            base[super::super::W_B3 as usize] = at;
            stride[super::super::W_B3 as usize] = r as i64;
            entries.push(Entry {
                body: bi as u128,
                first_seg: entries.len(),
                count,
                seg_stride: 1,
                base,
                stride,
            });
            bodies.push(body);
            at += r * u64::from(count);
        }
        let real = at as usize;
        let cuts = [
            (0usize, 3usize, 2usize),
            (3, 4093, 12),
            (4096, 4100, 13),
            (8196, real - 8196 - 5, 10),
            (real, 0, 2),
        ];
        let mut trows = Vec::new();
        let mut tables = Vec::new();
        let mut points = Vec::new();
        for (t, &(from, n, vars)) in cuts.iter().enumerate() {
            let vars = vars.max((n.max(1)).next_power_of_two().trailing_zeros() as usize);
            trows.push(TableRows {
                source: TableSource::Chip {
                    chip: c,
                    from,
                    real: n,
                },
                width: w,
                padded: 1 << vars,
            });
            points.push(
                (0..vars)
                    .map(|_| FEE::new([FE::from(rng()), FE::from(rng()), FE::from(rng())]))
                    .collect::<Vec<FEE>>(),
            );
            tables.push((t, from, n));
        }
        let mut totals = [0usize; NUM_CHIPS];
        totals[c] = real;
        let counts = vec![w; trows.len()];
        let frame = LevelFrame::new(trows, &counts, &points, totals, false).unwrap();
        let new = b3l_values(&entries, &bodies, w, real, &tables, &frame).unwrap();
        let old = b3l_values_by_rows(&entries, &bodies, w, real, &tables, &frame).unwrap();
        assert_eq!(new.len(), old.len());
        for ((t, a), (u, b)) in new.iter().zip(&old) {
            assert_eq!(t, u);
            assert_eq!(a, b, "B3L table {t}");
        }
        assert!(new[0].1.iter().any(|v| *v != FEE::zero()));
        // Rows the chip has and the leaves do not (the last entry missing), or the reverse.
        let last = entries.len() - 1;
        let short = b3l_values(&entries[..last], &bodies[..last], w, real, &tables, &frame);
        let e = short.unwrap_err();
        assert!(
            e.contains("B3L rows, the chip") && !e.contains(&format!("hold {real} ")),
            "{e}"
        );
        let e = b3l_values(&entries, &bodies, w, real - 1, &tables, &frame).unwrap_err();
        assert!(
            e.ends_with(&format!("B3L rows, the chip {}", real - 1)),
            "{e}"
        );
        // A leaf whose B3L base is not the rows before it is refused by both.
        let mut bad = entries.clone();
        bad[1].base[super::super::W_B3 as usize] += 1;
        assert!(b3l_values(&bad, &bodies, w, real, &tables, &frame).is_err());
        assert!(b3l_values_by_rows(&bad, &bodies, w, real, &tables, &frame).is_err());
    }

    const W: u128 = 1; // writes base + 0, base + 1
    const R: u128 = 2; // reads word 3 + 0, word 3 + 1; writes base + 0

    fn key() -> ReleaseKey {
        let mut rom = RomMap::default();
        rom.insert(W, Arc::new(body(&[(0, 0), (1, 0), (7, NONE)], 3)));
        rom.insert(R, Arc::new(body(&[(0, 3), (1, 3), (0, 0)], 4)));
        let facts = rom.iter().map(|(h, b)| (*h, Facts::of(b))).collect();
        ReleaseKey {
            rom,
            own: Default::default(),
            facts,
            file_digest: [0; 32],
            path: "test".into(),
        }
    }

    fn leaf_sched(leaves: &[(u128, &[u64])]) -> LeafSchedule {
        LeafSchedule::of(leaves.iter().map(|l| (l.0, l.1.to_vec())).collect())
    }

    /// The leaves' affine runs with no template checked (what the checks then refuse).
    fn raw(leaves: &[(u128, &[u64])]) -> EntrySchedule {
        EntrySchedule {
            entries: super::super::affine_runs(leaves, |p| p.0, |p| p.1),
            leaves: leaves.len(),
            units: Vec::new(),
            #[cfg(feature = "canon-tiers")]
            v2: None,
            #[cfg(feature = "canon-tiers")]
            v3: None,
            #[cfg(feature = "canon-tiers")]
            batches: None,
            #[cfg(feature = "canon-tiers")]
            shipped: None,
            #[cfg(feature = "canon-tiers")]
            lazy: OnceLock::new(),
            local: None,
        }
    }

    /// The leaves as the verifier holds them: their affine runs.
    fn sched(leaves: &[(u128, &[u64])]) -> EntrySchedule {
        EntrySchedule::of_leaves(&key(), &leaf_sched(leaves), Vec::new())
            .expect("words fit their templates")
    }

    /// Per entry, the premises give leaf by leaf's verdict: random schedules of a writer, a
    /// gapped writer, a reader of its own earlier repeats (a chain), a strided reader and a
    /// non-writing reader, words near and off the honest ones so runs form and break.
    #[test]
    fn premises_per_entry_match_leaf_by_leaf() {
        // G: writes base + 0 (span 1) and allocates 3 (its repeats leave gaps); C: reads word 3
        // + 0..2, writes base + 0..2 (a chain reads its predecessor); N: reads word 3 + 0, no
        // write (kind 5 walks the G bases in order: a read stepping through a gapped writer);
        // H: G's gaps and a chain (reads word 3 + 0, writes base + 0, allocates 3).
        const G: u128 = 3;
        const C: u128 = 4;
        const N: u128 = 5;
        const H: u128 = 6;
        let mut k = key();
        k.rom.insert(G, Arc::new(body(&[(0, 0), (9, NONE)], 3)));
        k.rom
            .insert(C, Arc::new(body(&[(0, 3), (1, 3), (0, 0), (1, 0)], 4)));
        k.rom.insert(N, Arc::new(body(&[(0, 3), (5, NONE)], 4)));
        k.rom.insert(H, Arc::new(body(&[(0, 3), (0, 0)], 4)));
        k.facts = k.rom.iter().map(|(h, b)| (*h, Facts::of(b))).collect();
        let mut x = 0x2545_f491_4f6c_dd1du64;
        let mut rnd = move |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        let (mut agree, mut accepted) = (0usize, 0usize);
        for _ in 0..20_000 {
            let mut leaves: Vec<(u128, Vec<u64>)> = Vec::new();
            let mut next = 1 + rnd(2);
            let mut last_write = 0u64;
            let mut g_bases: Vec<u64> = Vec::new();
            let mut g_at = 0usize;
            let n = 1 + rnd(14) as usize;
            let mut kind = rnd(7);
            for _ in 0..n {
                // A run of one kind for a while, then another.
                if rnd(4) == 0 {
                    kind = rnd(7);
                    g_at = rnd(g_bases.len() as u64 + 1) as usize;
                }
                let jitter = |v: u64, r: u64| {
                    if r == 0 {
                        v.saturating_sub(1)
                    } else if r == 1 {
                        v + 1
                    } else {
                        v
                    }
                };
                let (h, words) = match kind {
                    0 => (W, vec![next, 0, 0]),
                    1 => (G, vec![next, 0, 0]),
                    2 => (C, vec![next, 0, 0, last_write]),
                    3 => (R, vec![next, 0, 0, 1 + rnd(next.max(1))]),
                    4 => (N, vec![0, 0, 0, 1 + rnd(next.max(1))]),
                    5 => {
                        let a = g_bases.get(g_at).copied().unwrap_or(1 + rnd(next.max(1)));
                        g_at += 1;
                        (N, vec![0, 0, 0, a])
                    }
                    _ => (H, vec![next, 0, 0, last_write]),
                };
                let mut words = words;
                let r = rnd(12);
                if r < 3 {
                    let w = rnd(words.len() as u64) as usize;
                    words[w] = jitter(words[w], r);
                }
                let span = k.facts[&h].span;
                let alloc = if h == G || h == H { 3 } else { span };
                if span > 0 {
                    last_write = words[0];
                    next = words[0] + alloc;
                }
                if h == G || h == H {
                    g_bases.push(words[0]);
                }
                leaves.push((h, words));
            }
            let refs: Vec<(u128, &[u64])> = leaves.iter().map(|l| (l.0, l.1.as_slice())).collect();
            let by_leaf = check_premises_leaves(&k, &leaf_sched(&refs)).is_ok();
            let es =
                EntrySchedule::of_leaves(&k, &leaf_sched(&refs), Vec::new()).expect("words fit");
            let by_entry = check_premises(&k, &es).is_ok();
            assert_eq!(by_leaf, by_entry, "verdicts differ on {leaves:?}");
            agree += 1;
            accepted += usize::from(by_leaf);
        }
        assert!(
            accepted > 1_000 && agree - accepted > 1_000,
            "both verdicts met: {accepted} of {agree}"
        );
    }

    #[test]
    fn facts_read_the_extents() {
        let k = key();
        assert_eq!(
            k.facts[&W],
            Facts {
                span: 2,
                ext_len: vec![]
            }
        );
        assert_eq!(
            k.facts[&R],
            Facts {
                span: 1,
                ext_len: vec![2]
            }
        );
    }

    /// Level 1's rows by chip from the schedule (its shape's on the key path): each leaf's body's
    /// rows, a run of one template counted once a leaf; a template the key lacks is refused.
    #[test]
    fn schedule_totals_sum_each_leafs_body_and_refuse_an_unknown_template() {
        let mut k = key();
        let mut wide = body(&[(0, 0)], 1);
        wide.rows[0] = 3;
        wide.rows[2] = 5;
        k.rom.insert(9, Arc::new(wide));
        let s = raw(&[
            (W, &[1, 0, 0]),
            (W, &[4, 0, 0]),
            (9, &[0]),
            (R, &[3, 0, 0, 1]),
            (9, &[0]),
        ]);
        let mut want = [0usize; NUM_CHIPS];
        want[0] = 1 + 1 + 3 + 1 + 3;
        want[2] = 5 + 5;
        assert_eq!(s.totals(&k).expect("known templates"), want);
        let e = raw(&[(W, &[1, 0, 0]), (77, &[0])]).totals(&k).unwrap_err();
        assert!(e.contains("does not hold"), "{e}");
    }

    /// The honest schedule passes; each premise's mutant is refused by that premise.
    #[test]
    fn premises_refuse_each_mutant() {
        let k = key();
        let ok = sched(&[(W, &[1, 0, 0]), (R, &[3, 0, 0, 1])]);
        check_premises(&k, &ok).expect("an honest schedule");
        // A write at the sink.
        let e = check_premises(&k, &sched(&[(W, &[0, 0, 0]), (R, &[3, 0, 0, 1])])).unwrap_err();
        assert!(e.contains("writes the sink"), "{e}");
        // Two writers at one address: the reader's base inside the writer's extent.
        let e = check_premises(&k, &sched(&[(W, &[1, 0, 0]), (R, &[2, 0, 0, 1])])).unwrap_err();
        assert!(e.contains("one writer an address"), "{e}");
        // A read of the sink.
        let e = check_premises(&k, &sched(&[(W, &[1, 0, 0]), (R, &[3, 0, 0, 0])])).unwrap_err();
        assert!(e.contains("needs its one writer"), "{e}");
        // A read past what the leaves before it wrote (its own write, then a later one).
        let e = check_premises(&k, &sched(&[(W, &[1, 0, 0]), (R, &[3, 0, 0, 2])])).unwrap_err();
        assert!(e.contains("needs its one writer"), "{e}");
        // A read in a gap no leaf writes (addresses 3 and 4 between two writers).
        let gap = sched(&[(W, &[1, 0, 0]), (W, &[5, 0, 0]), (R, &[7, 0, 0, 3])]);
        let e = check_premises(&k, &gap).unwrap_err();
        assert!(e.contains("needs its one writer"), "{e}");
        // The same reads inside written extents pass (two writers that touch merge).
        let touch = sched(&[(W, &[1, 0, 0]), (W, &[3, 0, 0]), (R, &[5, 0, 0, 2])]);
        check_premises(&k, &touch).expect("reads across two touching extents");
    }

    /// A `DBROM005` file of `bodies`, each stored under the id given with these bytes, in the
    /// order given (the index entries as listed; the reader wants them in id order).
    fn rom_raw(bodies: &[(u128, Vec<u8>)]) -> Vec<u8> {
        let mut index = Vec::new();
        for (h, bytes) in bodies {
            index.extend_from_slice(&h.to_le_bytes());
            index.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
            index.extend_from_slice(blake3::hash(bytes).as_bytes());
        }
        rom_file_of(&index, bodies.iter().map(|b| b.1.as_slice()))
    }

    fn refused(d: &[u8]) -> String {
        match parse_rom(d) {
            Ok(_) => panic!("a malformed key read"),
            Err(e) => e,
        }
    }

    /// ★ The key reader takes a well-formed file and refuses each malformed one: a DBROM002 file
    /// by name, another magic, a truncated or overlong file, an index digest that differs from its
    /// header, ids out of order or twice, a body whose bytes are not its index digest's, a body
    /// under an id that is not its template's, a cell past the body's words, value words that
    /// start past them, more words than cells to name them, a body with bytes past its end. Each
    /// body's own rules are checked whatever its place.
    #[test]
    fn rom_reader_refuses_malformed_keys() {
        let (a, b) = (body(&[(0, 0), (1, 0)], 3), body(&[(0, 3), (5, NONE)], 4));
        let (ia, ib) = (body_id(&a), body_id(&b));
        assert_ne!(ia, ib);
        let good = rom_file([(ia, &a), (ib, &b)].into_iter());
        let rom = parse_rom(&good).expect("a well-formed key");
        assert_eq!(rom.len(), 2);
        assert_eq!(Facts::of(&rom[&ib]), Facts::of(&b));
        assert_eq!(rom_index(&good).expect("an index").bodies.len(), 2);
        let mut two = good.clone();
        two[..8].copy_from_slice(b"DBROM002");
        assert!(refused(&two).contains("a DBROM002 file"));
        two[..8].copy_from_slice(b"DBROM003");
        assert!(refused(&two).contains("a DBROM003 file"));
        two[..8].copy_from_slice(b"DBROM004");
        assert!(refused(&two).contains("a DBROM004 file"));
        let mut magic = good.clone();
        magic[7] = b'9';
        assert!(refused(&magic).contains("not a DBROM005 file"));
        // A program's own bodies beside a shared ROM: under their pin alone, none of the ROM's.
        let of = |h: u128, b: &Body| rom_file([(h, b)].into_iter());
        let (shared, own) = (of(ia, &a), of(ib, &b));
        let pin = index_pin(&own).unwrap();
        let both = with_own_bodies(parse_rom(&shared).unwrap(), &own, &pin).expect("both");
        assert_eq!((both.0.len(), both.1), (2, [ib].into()));
        let with = |own: &[u8], pin: &[u8; 32]| {
            let e = with_own_bodies(parse_rom(&shared).unwrap(), own, pin);
            e.map(drop).unwrap_err()
        };
        assert!(with(&own, &[0; 32]).contains("not the file the program key pins"));
        assert!(with(&shared, &index_pin(&shared).unwrap()).contains("is the ROM's too"));
        let mut bad = own.clone();
        *bad.last_mut().unwrap() ^= 1;
        assert!(with(&bad, &pin).contains("not its index digest's"));
        assert!(refused(&good[..good.len() - 1]).contains("past the file's end"));
        let mut long = good.clone();
        long.push(0);
        assert!(refused(&long).contains("past the last body"));
        let mut dig = good.clone();
        dig[8] ^= 1;
        assert!(refused(&dig).contains("index digest differs"));
        // Ids out of order, and twice (the index digest recomputed: the header is honest).
        let (lo, hi) = if ia < ib {
            ((ia, &a), (ib, &b))
        } else {
            ((ib, &b), (ia, &a))
        };
        let raw = |x: &[(u128, &Body)]| -> Vec<(u128, Vec<u8>)> {
            x.iter().map(|(h, b)| (*h, body_bytes(b))).collect()
        };
        assert!(refused(&rom_raw(&raw(&[hi, lo]))).contains("not strictly increasing"));
        assert!(refused(&rom_raw(&raw(&[lo, lo]))).contains("not strictly increasing"));
        // A body byte changed under its index entry (the index and its digest honest).
        let mut flip = good.clone();
        let last = flip.len() - 1;
        flip[last] ^= 1;
        assert!(refused(&flip).contains("not its index digest's"));
        // Each body under the other's id (ids in order, digests of the bytes given).
        let swapped = rom_raw(&[(lo.0, body_bytes(hi.1)), (hi.0, body_bytes(lo.1))]);
        assert!(refused(&swapped).contains("not its template's id"));
        // A cell whose word is past the body's words.
        let wide = body(&[(0, 9)], 3);
        let e = refused(&rom_raw(&[(body_id(&wide), body_bytes(&wide))]));
        assert!(e.contains("word 9"), "{e}");
        // Value words that start past the body's words. The id covers both counts, so each file here
        // states the id of the body it holds.
        let mut past = body(&[(0, 0), (1, 0)], 3);
        past.val0 = 4;
        assert_ne!(body_id(&past), ia);
        let e = refused(&rom_raw(&[(body_id(&past), body_bytes(&past))]));
        assert!(e.contains("value words start at 4 of 3"), "{e}");
        // More words than the three fixed ones and one a cell: 5 of two cells read, 6 do not.
        let mut many = body(&[(0, 0), (1, 0)], 5);
        let five = body_id(&many);
        assert_ne!(five, ia, "the word count is in the id");
        parse_rom(&rom_file([(five, &many)].into_iter())).expect("a word a cell");
        assert!(refused(&rom_raw(&[(ia, body_bytes(&many))])).contains("not its template's id"));
        (many.n_words, many.val0) = (6, 6);
        let e = refused(&rom_raw(&[(body_id(&many), body_bytes(&many))]));
        assert!(e.contains("6 words for 2 cells"), "{e}");
        // A body with a byte past its end.
        let mut extra = body_bytes(&a);
        extra.push(0);
        assert!(refused(&rom_raw(&[(ia, extra)])).contains("past its end"));
        // A changed cell constant under the honest body's id.
        let a2 = body(&[(0, 0), (2, 0)], 3);
        let e = refused(&rom_raw(&[(ia, body_bytes(&a2))]));
        assert!(e.contains("not its template's id"), "{e}");
    }

    /// The key reader refuses a constant that is not below the field's modulus (the same value
    /// has one encoding only), and cell counts whose byte size wraps, without reserving for them.
    #[test]
    fn rom_reader_refuses_a_constant_past_the_modulus_and_a_wrapping_size() {
        const P: u64 = 0xffff_ffff_0000_0001;
        let a = body(&[(5, 0), (1, 0)], 3);
        let ia = body_id(&a);
        parse_rom(&rom_file([(ia, &a)].into_iter())).expect("a well-formed key");
        // The first cell's constant, 5, written as 5 + p: the same field element.
        let mut big = body_bytes(&a);
        let five = big
            .windows(8)
            .position(|w| w == 5u64.to_le_bytes())
            .expect("the constant 5");
        big[five..five + 8].copy_from_slice(&(5 + P).to_le_bytes());
        assert_eq!(FE::from(5 + P), FE::from(5u64));
        assert!(refused(&rom_raw(&[(ia, big)])).contains("not below the field's modulus"));
        // Chip 0 with 2^31 rows of 2^31: 2^62 cells, whose 12 bytes each wrap to 0 in a u64.
        let mut v = Vec::new();
        v.extend_from_slice(&0u32.to_le_bytes());
        for word in [1u32, 1, 1, 1 << 31, 1 << 31] {
            v.extend_from_slice(&word.to_le_bytes());
        }
        v.extend_from_slice(&(1u64 << 62).to_le_bytes());
        assert!(refused(&rom_raw(&[(0, v)])).contains("4611686018427387904 cells"));
        // A label length past the body's end reads as truncated.
        let long = u32::MAX.to_le_bytes().to_vec();
        assert!(refused(&rom_raw(&[(0, long)])).contains("truncated"));
        // An index of more bodies than the file holds is refused before room is made for it.
        let mut many = rom_file([(ia, &a)].into_iter());
        many[40..48].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(refused(&many).contains("past the file's end"));
    }

    /// ★ The ROM is held to the key's pin before a body is parsed: under a key that pins no ROM,
    /// or another one, the refusal is the pin's and the parser is never called; a file whose
    /// index does not read is refused before the pin; under the key that pins its index digest
    /// it is parsed.
    #[test]
    fn a_rom_off_the_keys_pin_is_refused_before_it_is_parsed() {
        let a = body(&[(0, 0), (1, 0)], 3);
        let mut bytes = rom_file([(body_id(&a), &a)].into_iter());
        // A body byte changed: the index (and so the pin) still read, the body does not.
        let last = bytes.len() - 1;
        bytes[last] ^= 1;
        let file = RomRead::of("rom.bin".into(), bytes, std::time::Duration::ZERO);
        let pin = *file.digest.as_ref().expect("the index reads");
        let parsed = std::cell::Cell::new(0);
        let parse = || {
            parsed.set(parsed.get() + 1);
            parse_rom(&file.take().expect("the bytes, once")).map(|_| ())
        };
        let other = *blake3::hash(b"another ROM").as_bytes();
        let why = pin_then_parse(&file, Some(other), parse).unwrap_err();
        assert!(
            why.contains("is not the one the verifier key pins"),
            "{why}"
        );
        let why = pin_then_parse(&file, None, parse).unwrap_err();
        assert!(why.contains("pins no ROM"), "{why}");
        assert_eq!(parsed.get(), 0, "an unpinned file reached the parser");
        // Under its own pin the file is parsed, and refused for what its body holds.
        let why = pin_then_parse(&file, Some(pin), parse).unwrap_err();
        assert_eq!(parsed.get(), 1);
        assert!(why.contains("not its index digest's"), "{why}");
        assert!(file.take().is_none());
        // `rompin` gives no pin for that file: its bodies are checked first.
        let tampered = {
            let mut b = rom_file([(body_id(&a), &a)].into_iter());
            let last = b.len() - 1;
            b[last] ^= 1;
            b
        };
        assert_eq!(index_pin(&tampered), Ok(pin));
        let e = crate::lfm::kc_release::designb_rom_pin(&tampered).expect_err("no pin");
        assert!(e.contains("not its index digest's"), "{e}");
        let honest = rom_file([(body_id(&a), &a)].into_iter());
        assert_eq!(crate::lfm::kc_release::designb_rom_pin(&honest), Ok(pin));
        // The pin is taken over the index bytes before their structure is read: an index whose
        // ids go back is refused by the pin under another key, and by the parser only under its
        // own pin.
        let b2 = body(&[(0, 3), (5, NONE)], 4);
        let (lo, hi) = {
            let (x, y) = ((body_id(&a), &a), (body_id(&b2), &b2));
            if x.0 < y.0 { (x, y) } else { (y, x) }
        };
        let back = RomRead::of(
            "rom.bin".into(),
            rom_raw(&[(hi.0, body_bytes(hi.1)), (lo.0, body_bytes(lo.1))]),
            std::time::Duration::ZERO,
        );
        let own = *back.digest.as_ref().expect("the index bytes hash");
        let why = pin_then_parse(&back, Some(pin), || panic!("parsed")).unwrap_err();
        assert!(
            why.contains("is not the one the verifier key pins"),
            "{why}"
        );
        let why = pin_then_parse(&back, Some(own), || {
            parse_rom(&back.take().expect("the bytes")).map(|_| ())
        })
        .unwrap_err();
        assert!(why.contains("not strictly increasing"), "{why}");
        // A file whose index does not read: refused by name, never parsed, whatever the pin.
        let junk = RomRead::of(
            "rom.bin".into(),
            b"no parser takes this".to_vec(),
            std::time::Duration::ZERO,
        );
        let why = pin_then_parse(&junk, Some(pin), || panic!("parsed")).unwrap_err();
        assert!(why.contains("not a DBROM005 file: refused before"), "{why}");
    }

    /// ★ The release macros are taken only under a key that pins their digest: with no key, under
    /// a key that pins no macros, and under a key that pins other macros they are refused by name;
    /// under the key that pins them they are taken.
    #[test]
    fn macros_pin_refuses_no_key_no_pin_and_another_pin() {
        use super::super::super::verifier_key::VerifierKey;
        let digest = [0xab; 32];
        let ab = "ab".repeat(32);
        let why = macros_pin_holds("m.bin", &digest, None).unwrap_err();
        let unpinned = format!(
            "the design B release macros m.bin (digest {ab}): the verifier key pins no release \
             macros: refused"
        );
        assert_eq!(why, unpinned);
        let bare = VerifierKey::new(b"elf");
        assert_eq!(
            macros_pin_holds("m.bin", &digest, Some(&bare)).unwrap_err(),
            unpinned
        );
        let other = VerifierKey::new(b"elf").with_designb_macros([0xcd; 32]);
        assert_eq!(
            macros_pin_holds("m.bin", &digest, Some(&other)).unwrap_err(),
            format!(
                "the design B release macros m.bin (digest {ab}) are not the ones the verifier \
                 key pins ({}): refused",
                "cd".repeat(32)
            )
        );
        let pinned = VerifierKey::new(b"elf").with_designb_macros(digest);
        assert_eq!(macros_pin_holds("m.bin", &digest, Some(&pinned)), Ok(()));
    }

    /// ★ A walk works on a copy: one that is refused or panics leaves the kept caches as they were,
    /// and one that returns hands on what it added, unless another body is kept under one of its ids.
    /// Past a cap the caches start again from the release ROM, also when only two walks' additions
    /// together pass it.
    #[test]
    fn only_a_walk_that_returns_changes_the_kept_caches() {
        let release = key().rom;
        let of = |n: u64| Arc::new(body(&[(n, NONE)], 3));
        let kept = std::sync::Mutex::new(Kept::of(&release));
        let sizes = || {
            let k = lock_kept(&kept);
            (k.rom.len() - release.len(), k.dmap.len())
        };
        let add = |walk: &WalkCaches, id: u128, b| {
            walk.rom.lock().unwrap().insert(id, Some(b));
            let shape: Arc<[u64]> = Arc::from(vec![id as u64]);
            let mut shapes = walk.dmap.lock().unwrap();
            shapes.entry(id).or_default().push((shape, (id, 0)));
        };
        // Refused: its copy is dropped.
        let refused = lock_kept(&kept).caches();
        add(&refused, 1 << 90, of(1));
        drop(refused);
        assert_eq!(sizes(), (0, 0));
        // Unwound, its locks held.
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mine = lock_kept(&kept).caches();
            add(&mine, 1 << 90, of(1));
            let _held = mine.rom.lock().unwrap();
            panic!("a walk that panics");
        }));
        assert!(unwound.is_err());
        assert_eq!(sizes(), (0, 0));
        // Two walks side by side: both hand on theirs.
        let one = lock_kept(&kept).caches();
        let two = lock_kept(&kept).caches();
        add(&one, 1 << 90, of(1));
        add(&two, 1 << 91, of(2));
        lock_kept(&kept).merge(&release, one);
        lock_kept(&kept).merge(&release, two);
        assert_eq!(sizes(), (2, 2));
        // Another body under an id kept: nothing of that walk is taken.
        let clash = Kept::of(&release).caches();
        add(&clash, 1 << 90, of(7));
        add(&clash, 1 << 92, of(3));
        lock_kept(&kept).merge(&release, clash);
        assert_eq!(sizes(), (2, 2));
        // Past the cap of derived bodies.
        let many = lock_kept(&kept).caches();
        for i in 0..=LOCAL_CAP as u128 {
            many.rom.lock().unwrap().insert((1 << 93) + i, None);
        }
        lock_kept(&kept).merge(&release, many);
        assert_eq!(sizes(), (0, 0));
        // Each of two walks within the cap, of bodies and then of shapes: what is kept is held to it.
        let within = lock_kept(&kept).caches();
        for i in 1..LOCAL_CAP as u128 {
            within.rom.lock().unwrap().insert((1 << 93) + i, None);
        }
        lock_kept(&kept).merge(&release, within);
        assert_eq!(sizes(), (LOCAL_CAP - 1, 0));
        let one = lock_kept(&kept).caches();
        let two = lock_kept(&kept).caches();
        one.rom.lock().unwrap().insert(1 << 94, None);
        two.rom.lock().unwrap().insert(1 << 95, None);
        lock_kept(&kept).merge(&release, one);
        assert_eq!(sizes(), (LOCAL_CAP, 0));
        lock_kept(&kept).merge(&release, two);
        assert_eq!(sizes(), (0, 0));
        let shapes = |from: u64, n: usize| {
            let walk = Kept::of(&release).caches();
            let leaf = |i| (Arc::from(vec![i]), (W, 0));
            let all = (from..from + n as u64).map(|i| (u128::from(i), vec![leaf(i)]));
            walk.dmap.lock().unwrap().extend(all);
            walk
        };
        lock_kept(&kept).merge(&release, shapes(0, SHAPE_CAP));
        assert_eq!(shape_count(&lock_kept(&kept).dmap), SHAPE_CAP);
        lock_kept(&kept).merge(&release, shapes(1 << 40, 1));
        assert_eq!(shape_count(&lock_kept(&kept).dmap), 0);
    }

    /// `eq(r, i)` by the definition: `r[0]` the highest bit of `i`.
    #[cfg(feature = "canon-tiers")]
    fn eq_def(r: &[FEE], i: u64) -> FEE {
        r.iter().enumerate().fold(FEE::one(), |e, (k, x)| {
            if (i >> (r.len() - 1 - k)) & 1 == 1 {
                &e * x
            } else {
                &e * &(&FEE::one() - x)
            }
        })
    }

    /// Chip `c`'s rows cut in tables `(from, padded, real)`: full ones of `2^k`, then the rest padded
    /// (at times to twice its power of two).
    #[cfg(feature = "canon-tiers")]
    fn cut_tables(
        total: u64,
        g: &mut super::super::sched2::units::tests::Rng,
    ) -> Vec<(u64, u64, u64)> {
        let cap = 1u64 << (2 + g.below(7));
        let (mut out, mut at) = (Vec::new(), 0u64);
        while total - at > cap {
            out.push((at, cap, cap));
            at += cap;
        }
        let rest = total - at;
        out.push((at, rest.next_power_of_two().max(4) << g.below(2), rest));
        out
    }

    /// Row `j` of a fixed table, written out from its definition (zero past its content).
    #[cfg(feature = "canon-tiers")]
    fn fixed_row(s: &TableSource, j: usize) -> Vec<u64> {
        let rounds = |from: usize, n: usize, m: usize, width: usize| -> Vec<u64> {
            let i = from + j;
            let mut v = vec![0u64; width];
            if i < m * n {
                (v[0], v[1], v[2]) = (1, (i / m) as u64 + 1, (i % m) as u64);
                if width > 3 {
                    v[3 + (i % m) % 10] = 1;
                }
            }
            v
        };
        match *s {
            TableSource::Range { from, real } => vec![if j < real { (from + j) as u64 } else { 0 }],
            TableSource::Rounds { from, compressions } => rounds(from, compressions, 7, 3),
            TableSource::B2lRounds { from, compressions } => rounds(from, compressions, 12, 13),
            TableSource::Bytes if j < 1 << 16 => {
                let (a, b) = (j as u64 % 256, j as u64 / 256);
                vec![a, b, a ^ b, (a ^ b) % 16, (a ^ b) / 16]
            }
            TableSource::Bytes => vec![0; 5],
            TableSource::Spread if j < 1 << 17 => {
                let mut at = 0usize;
                for k in [16u32, 15, 12, 8, 4] {
                    if j < at + (1 << k) {
                        let x = (j - at) as u64;
                        let digits = (0..k).map(|b| ((x >> b) & 1) << (2 * b)).sum();
                        return vec![u64::from(k), digits];
                    }
                    at += 1 << k;
                }
                vec![16, 0]
            }
            TableSource::Spread => vec![0; 2],
            TableSource::Chip { .. } => unreachable!("not a fixed table"),
        }
    }

    /// ★ Each fixed table (range, BLAKE3 and BLAKE2b rounds, bytes, spread) against the sum over
    /// its rows one by one, at random points; heights at, below and above the content, starts inside a
    /// compression. The sums come out under their own table's index, in order, and only for the fixed
    /// tables with columns; the rows are the ones the prover commits.
    #[test]
    #[cfg(feature = "canon-tiers")]
    fn the_fixed_tables_match_the_sum_over_their_rows() {
        use super::super::super::wlfm::TableRows;
        use super::super::super::{b3l_tables, blake2b_lean, blake3_lean, trace};
        use super::super::sched2::units::tests::Rng;
        let cases = 60u64;
        let (bytes, spread, range) = (
            blake3_lean::table_prep_columns(),
            blake2b_lean::spread_prep_data(),
            trace::range_group().data,
        );
        // The prover's row, where it commits one.
        let committed = |s: &TableSource, j: usize| -> Option<Vec<FE>> {
            Some(match *s {
                TableSource::Range { from, real } if j < real => vec![range[from + j]],
                TableSource::Rounds { from, compressions } => {
                    b3l_tables::round_prep(from + j, compressions)
                        .map(FE::from)
                        .to_vec()
                }
                TableSource::B2lRounds { from, compressions } => {
                    b3l_tables::b2l_round_prep(from + j, compressions)
                        .map(FE::from)
                        .to_vec()
                }
                TableSource::Bytes if j < 1 << 16 => bytes.iter().map(|c| c[j]).collect(),
                TableSource::Spread if j < 1 << 17 => spread[2 * j..2 * j + 2].to_vec(),
                _ => return None,
            })
        };
        // Tables by kind (range, rounds, B2L rounds, bytes, spread), those with zero rows past the
        // content, those whose start is inside a compression, those left out (no columns).
        let (mut n, mut taller, mut inside, mut left) = ([0usize; 5], 0usize, 0usize, 0usize);
        let mut bad: Vec<String> = Vec::new();
        for seed in 0..cases {
            let g = &mut Rng::new(seed ^ 0xF1ED);
            let mut trows: Vec<TableRows> = Vec::new();
            let mut counts: Vec<usize> = Vec::new();
            for k in 0..6 + g.below(8) {
                let big = k == 0 && seed % 4 == 0;
                let vars = if big { 13 + g.below(4) } else { 2 + g.below(9) } as usize;
                let rows = 1usize << vars;
                let pick = if k == 1 && seed % 6 == 0 {
                    8 + (seed / 6) % 2
                } else {
                    g.below(8)
                };
                let (source, width, vars) = match pick {
                    0 => (
                        TableSource::Chip {
                            chip: 0,
                            from: 0,
                            real: rows,
                        },
                        3,
                        vars,
                    ),
                    1 | 2 => {
                        let real = match g.below(3) {
                            0 => rows.min(1 << 16),
                            _ => g.below(rows.min(1 << 16) as u64 + 1) as usize,
                        };
                        let from = g.below((1 << 16) - real as u64 + 1) as usize;
                        (TableSource::Range { from, real }, 1, vars)
                    }
                    3..=7 => {
                        let b2 = pick >= 6;
                        let m = if b2 { 12 } else { 7 };
                        let from = if g.below(3) == 0 {
                            0
                        } else {
                            g.below(4 * rows as u64) as usize
                        };
                        // The content ends before, inside or past the table.
                        let compressions = (from + g.below(2 * rows as u64) as usize) / m;
                        if b2 {
                            (TableSource::B2lRounds { from, compressions }, 13, vars)
                        } else {
                            (TableSource::Rounds { from, compressions }, 3, vars)
                        }
                    }
                    8 => (TableSource::Bytes, 5, 16 + g.below(2) as usize),
                    _ => (TableSource::Spread, 2, 17),
                };
                trows.push(TableRows {
                    source,
                    width,
                    padded: 1 << vars,
                });
                counts.push(if pick < 8 && g.below(6) == 0 {
                    0
                } else {
                    width
                });
            }
            let points: Vec<Vec<FEE>> = trows
                .iter()
                .zip(&counts)
                .filter(|x| *x.1 > 0)
                .map(|(t, _)| {
                    (0..t.padded.trailing_zeros())
                        .map(|_| {
                            FEE::new([FE::from(g.word()), FE::from(g.next()), FE::from(g.word())])
                        })
                        .collect()
                })
                .collect();
            let frame = LevelFrame::new(trows.clone(), &counts, &points, [0; NUM_CHIPS], false)
                .expect("a frame");
            let got = fixed_sums(&frame).expect("the fixed sums");
            // The tables with columns, each with its point; the fixed ones of them, in order.
            let with: Vec<usize> = (0..trows.len()).filter(|&t| counts[t] > 0).collect();
            left += trows.len() - with.len();
            let want: Vec<(usize, &Vec<FEE>)> = with
                .iter()
                .zip(&points)
                .filter(|(t, _)| !matches!(trows[**t].source, TableSource::Chip { .. }))
                .map(|(t, r)| (*t, r))
                .collect();
            if got.iter().map(|x| x.0).ne(want.iter().map(|x| x.0)) {
                bad.push(format!("seed {seed}: the sums are of other tables"));
                continue;
            }
            for ((t, v), (_, r)) in got.iter().zip(&want) {
                let table = &trows[*t];
                let mut sum = vec![FEE::zero(); table.width];
                let mut zeros = 0usize;
                for j in 0..table.padded {
                    let row: Vec<FE> = fixed_row(&table.source, j)
                        .into_iter()
                        .map(FE::from)
                        .collect();
                    if let Some(theirs) = committed(&table.source, j) {
                        assert_eq!(row, theirs, "row {j} of {:?}", table.source);
                    }
                    if row.iter().all(|x| *x == FE::zero()) {
                        zeros += 1;
                        continue;
                    }
                    let e = eq_def(r, j as u64);
                    for (o, x) in sum.iter_mut().zip(&row) {
                        *o += x * &e;
                    }
                }
                let (kind, m) = match table.source {
                    TableSource::Range { .. } => (0, 1),
                    TableSource::Rounds { .. } => (1, 7),
                    TableSource::B2lRounds { .. } => (2, 12),
                    TableSource::Bytes => (3, 1),
                    _ => (4, 1),
                };
                n[kind] += 1;
                taller += usize::from(zeros > 1);
                if let TableSource::Rounds { from, .. } | TableSource::B2lRounds { from, .. } =
                    table.source
                {
                    inside += usize::from(from % m != 0);
                }
                if *v != sum {
                    bad.push(format!(
                        "seed {seed} table {t} {:?} of {} rows",
                        table.source, table.padded
                    ));
                }
            }
        }
        println!(
            "FIXED TABLES: {cases} cases; range {}, rounds {}, B2L rounds {}, bytes {}, spread {}; {taller} \
             taller than their content, {inside} starting inside a compression, {left} without columns",
            n[0], n[1], n[2], n[3], n[4]
        );
        assert!(
            bad.is_empty(),
            "{} differ, first {:?}",
            bad.len(),
            &bad[..bad.len().min(8)]
        );
        assert!(
            n.iter().all(|x| *x > 0) && taller > 0 && inside > 0 && left > 0,
            "a case never reached"
        );
    }

    /// ★ Both evaluators, the flat entries' and the B3L sums against the definition: every row
    /// of the prover's page order (its leaf's constant plus its word), times `eq` at its index, summed
    /// one by one, the rows past the real ones zero. Random templates, recipes of every kind, counts,
    /// strides, offsets and table cuts; words up to 2^64 - 1.
    #[test]
    #[cfg(feature = "canon-tiers")]
    fn the_evaluators_match_the_sum_over_the_rows() {
        use super::super::super::wlfm::TableRows;
        use super::super::sched2::items::{RL, eval_rel, tests as it};
        use super::super::sched2::units::eval_v2;
        use super::super::sched2::units::tests::{Case, PT_CHIPS, Rng, case, pt_rom};
        use super::super::{
            eval_chip, layout_items_chip, layout_v2_entries, page_order_v2, page_order_v3,
        };
        let cases = 300u64;
        let point = |padded: u64, g: &mut Rng| -> Vec<FEE> {
            (0..padded.trailing_zeros())
                .map(|_| FEE::new([FE::from(g.word()), FE::from(g.next()), FE::from(g.word())]))
                .collect()
        };
        // Every row of chip `c` in emission order: (leaf, row of its body).
        let rows_of =
            |rom: &RomMap, leaves: &[(u128, Vec<u64>)], c: usize| -> Vec<(usize, usize)> {
                leaves
                    .iter()
                    .enumerate()
                    .flat_map(|(l, (b, _))| (0..rom[b].rows[c] as usize).map(move |r| (l, r)))
                    .collect()
            };
        let direct = |rom: &RomMap,
                      leaves: &[(u128, Vec<u64>)],
                      c: usize,
                      rows: &[(usize, usize)],
                      r: &[FEE]| {
            let w = rom.values().next().unwrap().width[c];
            let mut out = vec![FEE::zero(); w];
            for (i, &(l, rr)) in rows.iter().enumerate() {
                let (e, b) = (eq_def(r, i as u64), &rom[&leaves[l].0]);
                for (col, o) in out.iter_mut().enumerate() {
                    let (cst, wd) = (b.cst[c][rr * w + col], b.word[c][rr * w + col]);
                    let word = if wd == NONE {
                        0
                    } else {
                        leaves[l].1[wd as usize]
                    };
                    *o += &(cst + FE::from(word)) * &e;
                }
            }
            out
        };
        let place_all =
            |pages: &[Page], tabs: &[(u64, u64, u64)], cut: &mut usize| -> Vec<Vec<Page>> {
                let t: Vec<(u64, u64)> = tabs.iter().map(|t| (t.0, t.1)).collect();
                let mut out = vec![Vec::new(); tabs.len()];
                for p in pages {
                    place(*p, &t, &mut out).expect("placed");
                }
                *cut += out.iter().map(Vec::len).sum::<usize>() - pages.len();
                out
            };
        let (mut n, mut cut, mut seen, mut took) = ([0usize; 5], 0usize, [0usize; 5], [0usize; 4]);
        let mut rules = [0usize; 4];
        let mut bad: Vec<String> = Vec::new();
        for seed in 0..cases {
            let g = &mut Rng::new(seed ^ 0xD815);
            let k: Case = case(seed);
            for (a, b) in seen.iter_mut().zip(k.seen) {
                *a += b;
            }
            let seg_rows: Vec<[u32; NUM_CHIPS]> =
                k.leaves.iter().map(|l| k.rom[&l.0].rows).collect();
            let order2 = page_order_v2(&k.leaves, |p| p.0, |p| &p.1[..], &seg_rows, &k.units)
                .expect("order 2");
            let flat = layout_v2_entries(&k.entries, &k.units, &k.rom).expect("the flat pages");
            // As the verifier evaluates them: what the evaluation does not read is freed.
            let (v3, t) = it::v3_of_case(&k, g, true);
            for (a, b) in took.iter_mut().zip(t) {
                *a += b;
            }
            let (syn, syn_leaves) = it::shared_lanes(&k.rom, g);
            for r in v3.reds.iter().chain(&syn.reds) {
                rules[0] += usize::from(!r.dfold);
                for x in &r.map {
                    rules[match x {
                        RL::Const(_) => 1,
                        RL::Rel(..) => 2,
                        RL::Expl(_) => 3,
                    }] += 1;
                }
            }
            let its = |v: &super::super::sched2::items::V3| -> Vec<(usize, usize, [u64; NUM_CHIPS], u32)> {
                v.items.iter().map(|i| (i.leaf0, i.per, v.tmpls[i.tmpl].rows, i.n)).collect()
            };
            let order3 = page_order_v3(&its(&v3), &seg_rows).expect("order 3");
            let syn_rows: Vec<[u32; NUM_CHIPS]> =
                syn_leaves.iter().map(|l| k.rom[&l.0].rows).collect();
            let order_s = page_order_v3(&its(&syn), &syn_rows).expect("the shared lanes' order");
            for c in PT_CHIPS {
                let w = k.rom.values().next().unwrap().width[c];
                let em = rows_of(&k.rom, &k.leaves, c);
                let tabs = cut_tables(em.len() as u64, g);
                let at = |o: &[u32],
                          t: &(u64, u64, u64),
                          em: &[(usize, usize)]|
                 -> Vec<(usize, usize)> {
                    o[t.0 as usize..(t.0 + t.2) as usize]
                        .iter()
                        .map(|&x| em[x as usize])
                        .collect()
                };
                let p2 = place_all(&layout_items_chip(&k.v.items, c), &tabs, &mut cut);
                let pf = place_all(&flat[c], &tabs, &mut cut);
                let p3 = place_all(&layout_items_chip(&v3.layout(), c), &tabs, &mut cut);
                for (ti, t) in tabs.iter().enumerate() {
                    let r = point(t.1, g);
                    let want2 = direct(&k.rom, &k.leaves, c, &at(&order2[c], t, &em), &r);
                    let want3 = direct(&k.rom, &k.leaves, c, &at(&order3[c], t, &em), &r);
                    let units = eval_v2(&k.v, &k.rom, c, &p2[ti], &r, w).expect("the units");
                    let fl = eval_chip(c, &k.entries, &pf[ti], &k.rom, &r, w);
                    let (rel, _) = eval_rel(
                        c,
                        &v3.items,
                        &v3.tmpls,
                        &v3.reds,
                        &p3[ti],
                        &k.rom,
                        &r,
                        w,
                        &mut [0.0; 3],
                    );
                    for (i, ok) in [units == want2, fl == want2, rel == want3]
                        .into_iter()
                        .enumerate()
                    {
                        n[i] += 1;
                        if !ok {
                            bad.push(format!("seed {seed} chip {c} table {ti} evaluator {i}"));
                        }
                    }
                }
                let em = rows_of(&k.rom, &syn_leaves, c);
                let tabs = cut_tables(em.len() as u64, g);
                let ps = place_all(&layout_items_chip(&syn.layout(), c), &tabs, &mut cut);
                for (ti, t) in tabs.iter().enumerate() {
                    let r = point(t.1, g);
                    let want = direct(&k.rom, &syn_leaves, c, &at(&order_s[c], t, &em), &r);
                    let (rel, _) = eval_rel(
                        c,
                        &syn.items,
                        &syn.tmpls,
                        &syn.reds,
                        &ps[ti],
                        &k.rom,
                        &r,
                        w,
                        &mut [0.0; 3],
                    );
                    n[3] += 1;
                    if rel != want {
                        bad.push(format!("seed {seed} chip {c} table {ti} shared lanes"));
                    }
                }
            }
            // B3L: emission order, no pages; the units' own entries.
            let c = compiler::chip::B3L;
            let em = rows_of(&k.rom, &k.leaves, c);
            let w = k.rom.values().next().unwrap().width[c];
            let tabs = cut_tables(em.len() as u64, g);
            let es = k.v.b3l_entries(&k.rom).expect("the B3L entries");
            let bodies: Vec<&Body> = es.iter().map(|e| &*k.rom[&e.body]).collect();
            let points: Vec<Vec<FEE>> = tabs.iter().map(|t| point(t.1, g)).collect();
            let trows: Vec<TableRows> = tabs
                .iter()
                .map(|t| TableRows {
                    source: TableSource::Chip {
                        chip: c,
                        from: t.0 as usize,
                        real: t.2 as usize,
                    },
                    width: w,
                    padded: t.1 as usize,
                })
                .collect();
            let mut totals = [0usize; NUM_CHIPS];
            totals[c] = em.len();
            let frame = LevelFrame::new(trows, &vec![w; tabs.len()], &points, totals, false)
                .expect("a frame");
            let tables: Vec<(usize, usize, usize)> = tabs
                .iter()
                .enumerate()
                .map(|(i, t)| (i, t.0 as usize, t.2 as usize))
                .collect();
            let got = b3l_values(&es, &bodies, w, em.len(), &tables, &frame).expect("the B3L sums");
            for ((t, v), tab) in got.iter().zip(&tabs) {
                let rows = &em[tab.0 as usize..(tab.0 + tab.2) as usize];
                n[4] += 1;
                if *v != direct(&k.rom, &k.leaves, c, rows, &points[*t]) {
                    bad.push(format!("seed {seed} B3L table {t}"));
                }
            }
        }
        println!(
            "EVALUATORS: {cases} cases; tables checked: units {}, flat {}, layout v3 {}, shared lanes {}, B3L {}; \
             {cut} pages cut at table edges; runs with strided cells {}, strided front ends {}, two lanes \
             a leaf {}, negative strides {}, one repeat {}; groups direct / fitted / cut / glue {took:?}; \
             unfolded reductions {}, lanes constant / relative / explicit {:?}",
            n[0],
            n[1],
            n[2],
            n[3],
            n[4],
            seen[0],
            seen[1],
            seen[2],
            seen[3],
            seen[4],
            rules[0],
            &rules[1..]
        );
        let _ = pt_rom;
        assert!(
            bad.is_empty(),
            "{} tables differ, first {:?}",
            bad.len(),
            &bad[..bad.len().min(12)]
        );
        assert!(
            cut > 0 && seen.iter().chain(&took).chain(&rules).all(|x| *x > 0),
            "a case never reached"
        );
    }

    /// A page that straddles two tables is cut into parts that each sit inside one table at an
    /// offset their size divides, covering the same rows in the same order.
    #[test]
    fn pages_are_cut_at_table_edges() {
        // Tables of 4 and 8 rows; a 2-repeat x 4-row page at offset 0 straddles the first edge.
        let tabs = [(0u64, 4u64), (4, 8)];
        let p = Page {
            e: 0,
            d: 2,
            k: 1,
            start: 0,
            q0: 0,
            offset: 0,
        };
        let mut out = vec![Vec::new(); 2];
        place(p, &tabs, &mut out).expect("placed");
        let rows = |t: usize, p: &Page| -> Vec<(u64, u32, u32)> {
            let from = tabs[t].0;
            (0..1u64 << (p.k + p.d))
                .map(|i| {
                    let (q, j) = (i >> p.d, i & ((1 << p.d) - 1));
                    (from + p.offset + i, p.q0 + q as u32, p.start + j as u32)
                })
                .collect()
        };
        let mut got: Vec<(u64, u32, u32)> = Vec::new();
        for (t, ps) in out.iter().enumerate() {
            for p in ps {
                assert!(p.offset + (1 << (p.k + p.d)) <= tabs[t].1);
                assert_eq!(p.offset % (1 << (p.k + p.d)), 0);
                got.extend(rows(t, p));
            }
        }
        got.sort();
        let want: Vec<(u64, u32, u32)> = (0..8u64)
            .map(|i| (i, (i >> 2) as u32, (i & 3) as u32))
            .collect();
        assert_eq!(got, want);
        // A page past the last table is refused.
        let far = Page { offset: 12, ..p };
        assert!(place(far, &tabs, &mut out).is_err());
    }
}
