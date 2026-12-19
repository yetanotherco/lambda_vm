//! Design B's K / C release bundle (kcsound stage 3): the digest -> bytes maps a K / C key names
//! (each table's own and each class's bus decisions, tags 7 and 8; each table's fixed rows, tag
//! 13), made at release by this build's classifier (`lean_plan kcbundle`) and pinned by a
//! version-7 verifier key (its flags bit 4, [`super::verifier_key::VerifierKey::designb_kc_bundle`]).
//! A verifier takes these maps from the bundle, never from the proof.
//!
//! File (`LVKCB1`, little endian, canonical): the magic, a u32 format version, the key grammar's
//! domain string (u32 length, then its bytes), the K / C body's source digest
//! ([`KC_SOURCE_DIGEST`]), the release ids it was made for (ELF, release shape table, ROM file,
//! release macros; 32 bytes each), then two sections, each a u32 count and its entries in strictly
//! increasing digest order: (a) bus decisions: digest, u32 length, the bytes (tag 8's form of one
//! bus); (b) fixed rows: digest, u32 length, the bytes (tag 14, then the row list). Every digest is
//! BLAKE3 over the domain string and the entry's bytes, as the classifier takes it.
//!
//! The loader ([`KcBundle::parse`]) refuses by name: another magic, version or domain, another
//! source digest, a truncated or overlong file, a section out of order or with a repeated digest,
//! an entry whose digest is not its bytes', an entry that does not decode.
//!
//! Shadow mode (the landed default under a version-7 key): each K / C group the release macros
//! capture also runs the decoded-key arm with its bus decisions and fixed rows from the bundle;
//! capture's output is used, and any difference refuses the proof
//! ([`super::designb_host::sched2`]). A group whose key names a digest the bundle lacks is not
//! decodable: it takes capture alone (completeness, never soundness).

// The generation (`collect_*`) and the source field are read by `kc_release` (canon-tiers).
#![cfg_attr(
    not(all(feature = "canon-tiers", not(feature = "blake2b-320"))),
    allow(dead_code)
)]

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use super::kc_shape::KC_SHAPE_DOMAIN;

/// A process map's lookup by digest (the decoded arm's source outside a bundle).
type Lookup<'a, T> = &'a dyn Fn(&[u8; 32]) -> Option<Arc<T>>;

/// A section's entries as parsed: each digest and its bytes.
type Entries<'a> = Vec<([u8; 32], &'a [u8])>;

/// The bundle's magic and its format version.
pub(crate) const KC_BUNDLE_MAGIC: &[u8; 8] = b"LVKCB1\0\0";
pub(crate) const KC_BUNDLE_VERSION: u32 = 1;

/// The bundle file the verifier reads (pinned by the version-7 key).
pub(crate) const KC_BUNDLE_ENV: &str = "LAMBDA_DESIGNB_KC_BUNDLE";

/// BLAKE3 of the K / C body's sources (`build.rs`: the kc-body crate, the classifier, the key
/// grammar, the adapter and the builder; sorted paths and bytes), compiled in. A bundle made by
/// another build is refused.
pub(crate) const KC_SOURCE_DIGEST: [u8; 32] = hex32_const(env!("LAMBDA_VM_KC_SOURCE"));

const fn hex32_const(s: &str) -> [u8; 32] {
    let b = s.as_bytes();
    assert!(b.len() == 64, "LAMBDA_VM_KC_SOURCE is 64 hex digits");
    let mut out = [0u8; 32];
    let mut i = 0;
    while i < 32 {
        out[i] = (nib(b[2 * i]) << 4) | nib(b[2 * i + 1]);
        i += 1;
    }
    out
}

const fn nib(c: u8) -> u8 {
    match c {
        b'0'..=b'9' => c - b'0',
        b'a'..=b'f' => c - b'a' + 10,
        _ => panic!("LAMBDA_VM_KC_SOURCE is lowercase hex"),
    }
}

/// The release a bundle was made for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) struct ReleaseIds {
    pub(crate) elf: [u8; 32],
    pub(crate) shape_table: [u8; 32],
    pub(crate) rom: [u8; 32],
    pub(crate) macros: [u8; 32],
}

/// A parsed bundle: its maps, its ids and the digest of the bytes parsed (the key's pin is held
/// to it, never to a re-read of the path).
pub(crate) struct KcBundle {
    pub(crate) ids: ReleaseIds,
    pub(crate) source: [u8; 32],
    pub(crate) buses: HashMap<[u8; 32], Arc<Vec<u8>>>,
    pub(crate) rows: HashMap<[u8; 32], Arc<Vec<Option<u64>>>>,
    pub(crate) file_digest: [u8; 32],
}

/// An entry's digest: BLAKE3 over the key grammar's domain and its bytes.
pub(crate) fn entry_digest(bytes: &[u8]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(KC_SHAPE_DOMAIN);
    h.update(bytes);
    *h.finalize().as_bytes()
}

/// The bundle's bytes ([`KcBundle::parse`]'s inverse): entries sorted by digest (a map's order).
pub(crate) fn write_bundle(
    ids: &ReleaseIds,
    source: &[u8; 32],
    buses: &BTreeMap<[u8; 32], Vec<u8>>,
    rows: &BTreeMap<[u8; 32], Vec<u8>>,
) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(KC_BUNDLE_MAGIC);
    out.extend_from_slice(&KC_BUNDLE_VERSION.to_le_bytes());
    out.extend_from_slice(&(KC_SHAPE_DOMAIN.len() as u32).to_le_bytes());
    out.extend_from_slice(KC_SHAPE_DOMAIN);
    out.extend_from_slice(source);
    for id in [&ids.elf, &ids.shape_table, &ids.rom, &ids.macros] {
        out.extend_from_slice(id);
    }
    for section in [buses, rows] {
        let n = u32::try_from(section.len()).expect("a bundle section's count fits");
        out.extend_from_slice(&n.to_le_bytes());
        for (digest, bytes) in section {
            out.extend_from_slice(digest);
            let len = u32::try_from(bytes.len()).expect("a bundle entry's length fits");
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(bytes);
        }
    }
    out
}

struct Rd<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Rd<'a> {
    fn take(&mut self, n: usize, what: &str) -> Result<&'a [u8], String> {
        let end = self
            .at
            .checked_add(n)
            .filter(|&e| e <= self.b.len())
            .ok_or_else(|| format!("the K / C bundle is truncated at its {what}"))?;
        let out = &self.b[self.at..end];
        self.at = end;
        Ok(out)
    }
    fn u32(&mut self, what: &str) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4, what)?.try_into().unwrap()))
    }
    fn d32(&mut self, what: &str) -> Result<[u8; 32], String> {
        Ok(self.take(32, what)?.try_into().unwrap())
    }
}

impl KcBundle {
    /// Parses and checks a bundle (every refusal by name; see the module doc).
    pub(crate) fn parse(bytes: &[u8]) -> Result<Self, String> {
        let mut r = Rd { b: bytes, at: 0 };
        if r.take(8, "magic")? != KC_BUNDLE_MAGIC {
            return Err("not a K / C bundle (magic)".into());
        }
        let version = r.u32("version")?;
        if version != KC_BUNDLE_VERSION {
            return Err(format!("a K / C bundle of format version {version}"));
        }
        let n = r.u32("domain length")? as usize;
        if r.take(n, "domain")? != KC_SHAPE_DOMAIN {
            return Err("a K / C bundle of another key grammar (domain)".into());
        }
        let source = r.d32("source digest")?;
        if source != KC_SOURCE_DIGEST {
            return Err(format!(
                "a K / C bundle made by another build of the K / C body (source digest {}, this \
                 build's {})",
                hex(&source),
                hex(&KC_SOURCE_DIGEST)
            ));
        }
        let ids = ReleaseIds {
            elf: r.d32("ELF id")?,
            shape_table: r.d32("shape table id")?,
            rom: r.d32("ROM id")?,
            macros: r.d32("macros id")?,
        };
        let mut section = |name: &str| -> Result<Entries<'_>, String> {
            let n = r.u32(name)? as usize;
            let mut out: Vec<([u8; 32], &[u8])> = Vec::with_capacity(n.min(1 << 20));
            for _ in 0..n {
                let digest = r.d32(name)?;
                let len = r.u32(name)? as usize;
                let body = r.take(len, name)?;
                if let Some((last, _)) = out.last()
                    && *last >= digest
                {
                    return Err(format!(
                        "the K / C bundle's {name} are out of order or repeat a digest ({})",
                        hex(&digest)
                    ));
                }
                if entry_digest(body) != digest {
                    return Err(format!(
                        "a K / C bundle entry of its {name} is not its digest's ({})",
                        hex(&digest)
                    ));
                }
                out.push((digest, body));
            }
            Ok(out)
        };
        let bus_entries = section("bus decisions")?;
        let row_entries = section("fixed rows")?;
        if r.at != bytes.len() {
            return Err(format!(
                "the K / C bundle has {} trailing bytes",
                bytes.len() - r.at
            ));
        }
        let mut buses = HashMap::with_capacity(bus_entries.len());
        for (digest, body) in bus_entries {
            if super::whir_block::kc::decode_bus_bytes(body).is_none() {
                return Err(format!(
                    "a K / C bundle bus entry does not decode ({})",
                    hex(&digest)
                ));
            }
            buses.insert(digest, Arc::new(body.to_vec()));
        }
        let mut rows = HashMap::with_capacity(row_entries.len());
        for (digest, body) in row_entries {
            let list = super::whir_block::kc::decode_fixed_rows_bytes(body).ok_or_else(|| {
                format!(
                    "a K / C bundle fixed-rows entry does not decode ({})",
                    hex(&digest)
                )
            })?;
            rows.insert(digest, Arc::new(list));
        }
        Ok(Self {
            ids,
            source,
            buses,
            rows,
            file_digest: *blake3::hash(bytes).as_bytes(),
        })
    }
}

pub(crate) fn hex(d: &[u8; 32]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// The bundle [`KC_BUNDLE_ENV`] names, read and parsed once a process; `None` when unset.
pub(crate) fn release_bundle() -> Result<Option<&'static (String, KcBundle)>, String> {
    static BUNDLE: std::sync::OnceLock<Result<Option<(String, KcBundle)>, String>> =
        std::sync::OnceLock::new();
    BUNDLE
        .get_or_init(|| match std::env::var(KC_BUNDLE_ENV) {
            Ok(path) => {
                let bytes = std::fs::read(&path)
                    .map_err(|e| format!("the design B K / C bundle {path}: {e}"))?;
                let b = KcBundle::parse(&bytes)
                    .map_err(|e| format!("the design B K / C bundle {path}: {e}"))?;
                eprintln!(
                    "DBV KC BUNDLE: {path}: {} bus decisions, {} fixed-row lists, digest {}",
                    b.buses.len(),
                    b.rows.len(),
                    hex(&b.file_digest)
                );
                Ok(Some((path, b)))
            }
            Err(_) => Ok(None),
        })
        .as_ref()
        .map(Option::as_ref)
        .map_err(Clone::clone)
}

/// Whether [`super::designb_host::verify::check_kc_pin`] accepted the bundle against the verifier
/// key (shadow mode runs only then).
pub(crate) static KC_PINNED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Where the decoded arm takes the bytes a key names by digest.
#[derive(Clone, Copy)]
pub(crate) enum DecodeFrom {
    /// The process maps the classifier fills (tests; the release's own generation).
    Process,
    /// The pinned bundle only (a verifier's shadow mode).
    Bundle(&'static KcBundle),
}

thread_local! {
    /// The decoded arm's source on this thread (`None`: the process maps).
    pub(crate) static DECODE_FROM: std::cell::Cell<Option<DecodeFrom>> =
        const { std::cell::Cell::new(None) };
    /// Set when a bundle lookup on this thread missed a digest (the group is not decodable).
    pub(crate) static BUNDLE_MISS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Set by the K / C arm when its group took the decoded arm on this thread (the classifier
    /// admitted it and its key decoded).
    pub(crate) static DECODED_TOOK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The release generation's collector (`lean_plan kcbundle`): every digest some decoded key named,
/// with its bytes from the process maps.
#[derive(Default)]
pub(crate) struct Collect {
    pub(crate) buses: BTreeMap<[u8; 32], Vec<u8>>,
    pub(crate) rows: BTreeMap<[u8; 32], Vec<u8>>,
}

pub(crate) static COLLECT: std::sync::Mutex<Option<Collect>> = std::sync::Mutex::new(None);

/// Whether the release generation's collector is on.
pub(crate) fn collecting() -> bool {
    COLLECT
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .is_some()
}

/// The walk's shadow source: the pinned bundle under a version-7 key, the process maps while the
/// release generation collects, else none (today's capture path alone).
pub(crate) fn shadow_source() -> Option<DecodeFrom> {
    if KC_PINNED.load(std::sync::atomic::Ordering::SeqCst)
        && let Ok(Some((_, b))) = release_bundle()
    {
        return Some(DecodeFrom::Bundle(b));
    }
    collecting().then_some(DecodeFrom::Process)
}

/// One bus's decision bytes by digest from this thread's source (a bundle miss is recorded).
pub(crate) fn bus_bytes(digest: &[u8; 32], process: Lookup<'_, Vec<u8>>) -> Option<Arc<Vec<u8>>> {
    match DECODE_FROM.with(std::cell::Cell::get) {
        Some(DecodeFrom::Bundle(b)) => {
            let got = b.buses.get(digest).cloned();
            if got.is_none() {
                BUNDLE_MISS.with(|m| m.set(true));
            }
            got
        }
        _ => {
            let got = process(digest);
            if let Some(bytes) = &got
                && let Some(c) = COLLECT
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .as_mut()
            {
                c.buses.entry(*digest).or_insert_with(|| bytes.to_vec());
            }
            got
        }
    }
}

/// One table's fixed rows by digest from this thread's source (a bundle miss is recorded).
pub(crate) fn fixed_rows(
    digest: &[u8; 32],
    process: Lookup<'_, Vec<Option<u64>>>,
) -> Option<Arc<Vec<Option<u64>>>> {
    match DECODE_FROM.with(std::cell::Cell::get) {
        Some(DecodeFrom::Bundle(b)) => {
            let got = b.rows.get(digest).cloned();
            if got.is_none() {
                BUNDLE_MISS.with(|m| m.set(true));
            }
            got
        }
        _ => {
            let got = process(digest);
            if let Some(rows) = &got
                && let Some(c) = COLLECT
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .as_mut()
            {
                c.rows
                    .entry(*digest)
                    .or_insert_with(|| super::whir_block::kc::fixed_rows_bytes(rows));
            }
            got
        }
    }
}

/// Starts the release generation's collector (`lean_plan kcbundle`).
pub(crate) fn collect_begin() {
    *COLLECT
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Collect::default());
}

/// Ends the collector: the bundle of every digest named since [`collect_begin`], for `ids`.
pub(crate) fn collect_finish(ids: &ReleaseIds) -> Result<Vec<u8>, String> {
    let c = COLLECT
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .take()
        .ok_or("the K / C bundle collector is not on")?;
    let bytes = write_bundle(ids, &KC_SOURCE_DIGEST, &c.buses, &c.rows);
    // The generation's own output passes the loader.
    KcBundle::parse(&bytes)?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[allow(clippy::type_complexity)]
    fn sample() -> (
        ReleaseIds,
        BTreeMap<[u8; 32], Vec<u8>>,
        BTreeMap<[u8; 32], Vec<u8>>,
    ) {
        let ids = ReleaseIds {
            elf: [1; 32],
            shape_table: [2; 32],
            rom: [3; 32],
            macros: [4; 32],
        };
        // One bus with no interaction (a valid tag-8 form: its count, zero) and two fixed-row
        // lists, each under its digest.
        let mut buses = BTreeMap::new();
        let empty = 0u64.to_le_bytes().to_vec();
        buses.insert(entry_digest(&empty), empty);
        let mut rows = BTreeMap::new();
        for list in [vec![None, Some(7u64)], vec![Some(1), Some(2), None]] {
            let bytes = super::super::whir_block::kc::fixed_rows_bytes(&list);
            rows.insert(entry_digest(&bytes), bytes);
        }
        (ids, buses, rows)
    }

    /// The bundle round-trips, and the loader refuses by name: a tampered byte in an entry (its
    /// digest), another source digest, another domain or version, entries out of order, a repeated
    /// digest, trailing bytes, a truncation, an entry that does not decode.
    #[test]
    fn kc_bundle_round_trip_and_refusals() {
        let (ids, buses, rows) = sample();
        let bytes = write_bundle(&ids, &KC_SOURCE_DIGEST, &buses, &rows);
        let b = KcBundle::parse(&bytes).expect("the bundle parses");
        assert_eq!(b.ids, ids);
        assert_eq!(b.buses.len(), buses.len());
        assert_eq!(b.rows.len(), rows.len());
        for list in [vec![None, Some(7u64)], vec![Some(1), Some(2), None]] {
            let d = entry_digest(&super::super::whir_block::kc::fixed_rows_bytes(&list));
            assert_eq!(*b.rows[&d], list);
        }
        assert_eq!(b.file_digest, *blake3::hash(&bytes).as_bytes());
        let refused = |bad: &[u8], what: &str| {
            KcBundle::parse(bad)
                .err()
                .unwrap_or_else(|| panic!("{what}: accepted"))
        };
        // A tampered byte in the last entry's body: its digest no longer holds.
        let mut t = bytes.clone();
        *t.last_mut().unwrap() ^= 1;
        assert!(refused(&t, "tampered").contains("is not its digest"));
        // Another build's source digest.
        let other = write_bundle(&ids, &[9; 32], &buses, &rows);
        assert!(refused(&other, "source").contains("another build"));
        // Another domain.
        let mut t = bytes.clone();
        t[16] ^= 1;
        assert!(refused(&t, "domain").contains("domain"));
        // Another version.
        let mut t = bytes.clone();
        t[8] = 2;
        assert!(refused(&t, "version").contains("format version"));
        // Trailing bytes, and a truncation.
        let mut t = bytes.clone();
        t.push(0);
        assert!(refused(&t, "trailing").contains("trailing"));
        assert!(refused(&bytes[..bytes.len() - 1], "truncated").contains("truncated"));
        // Out of order / repeated: the fixed-row section written in reverse, then doubled.
        let head = 8 + 4 + 4 + KC_SHAPE_DOMAIN.len() + 32 + 4 * 32;
        let mut sec_a = Vec::new();
        sec_a.extend_from_slice(&(buses.len() as u32).to_le_bytes());
        for (d, v) in &buses {
            sec_a.extend_from_slice(d);
            sec_a.extend_from_slice(&(v.len() as u32).to_le_bytes());
            sec_a.extend_from_slice(v);
        }
        let entry = |d: &[u8; 32], v: &Vec<u8>| {
            let mut e = d.to_vec();
            e.extend_from_slice(&(v.len() as u32).to_le_bytes());
            e.extend_from_slice(v);
            e
        };
        let rev: Vec<u8> = rows.iter().rev().flat_map(|(d, v)| entry(d, v)).collect();
        let mut t = bytes[..head].to_vec();
        t.extend_from_slice(&sec_a);
        t.extend_from_slice(&(rows.len() as u32).to_le_bytes());
        t.extend_from_slice(&rev);
        assert!(refused(&t, "order").contains("out of order"));
        let (d0, v0) = rows.iter().next().unwrap();
        let mut t = bytes[..head].to_vec();
        t.extend_from_slice(&sec_a);
        t.extend_from_slice(&2u32.to_le_bytes());
        t.extend_from_slice(&entry(d0, v0));
        t.extend_from_slice(&entry(d0, v0));
        assert!(refused(&t, "repeat").contains("repeat a digest"));
        // An entry whose bytes hash right but do not decode (a bus of one interaction, cut).
        let junk = vec![1u8, 0, 0, 0, 0, 0, 0, 0];
        let mut bad = buses.clone();
        bad.insert(entry_digest(&junk), junk);
        let t = write_bundle(&ids, &KC_SOURCE_DIGEST, &bad, &rows);
        assert!(refused(&t, "undecodable").contains("does not decode"));
    }
}
