//! Design B's K / C release bundle (kcsound stage 3): the digest -> bytes maps a K / C key names
//! (each table's own and each class's bus decisions, tags 7 and 8; each table's fixed rows, tag
//! 13), made at release by this build's classifier (`lean_plan kcbundle`) and pinned by a
//! version-7 verifier key (its flags bit 4, [`super::verifier_key::VerifierKey::designb_kc_bundle`]).
//! A verifier takes these maps from the bundle, never from the proof.
//!
//! File (`LVKCB1`, little endian, canonical): the magic, a u32 format version, the key grammar's
//! domain string (u32 length, then its bytes), the K / C body's source digest
//! ([`KC_SOURCE_DIGEST`]), the release ids it was made for (ELF, release shape table, ROM file,
//! release macros; 32 bytes each), then three sections, each a u32 count and its entries in
//! strictly increasing digest order: (a) bus decisions: digest, u32 length, the bytes (tag 8's form
//! of one bus); (b) fixed rows: digest, u32 length, the bytes (tag 14, then the row list); (c) K / C
//! records: a key's digest ([`super::kc_shape::KcShape::digest`]), u32 length, the record
//! ([`KcRecord`]). An (a) or (b) digest is BLAKE3 over the domain string and the entry's bytes, as
//! the classifier takes it; a (c) digest is the key's, and its record is what this build's K / C
//! body emitted for that key at release: the group's structural stream digest, address count, bus
//! outputs and its literal lanes as recipes (a constant, or the commit label's / the fork index's
//! bytes placed and the group's affine lane, each from the plan's own functions).
//!
//! The loader ([`KcBundle::parse`]) refuses by name: another magic, version or domain, another
//! source digest, a truncated or overlong file, a section out of order or with a repeated digest,
//! an entry whose digest is not its bytes', an entry that does not decode.
//!
//! Shadow mode (the landed default under a version-7 key): each K / C group the release macros
//! capture is also replayed from its key's record (classify, the record by the key's digest, the
//! literal lanes from the recipes; no emission); the record's structure, outputs and lanes must be
//! capture's, else the proof is refused ([`super::designb_host::sched2`]); capture's output is
//! used. A group whose key the bundle lacks is not replayable: it takes capture alone
//! (completeness, never soundness).

// The generation (`collect_*`) and the source field are read by `kc_release` (canon-tiers).
#![cfg_attr(
    not(all(feature = "canon-tiers", not(feature = "blake2b-320"))),
    allow(dead_code)
)]

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use super::kc_shape::{AffId, KC_SHAPE_DOMAIN};

/// A process map's lookup by digest (the decoded arm's source outside a bundle).
type Lookup<'a, T> = &'a dyn Fn(&[u8; 32]) -> Option<Arc<T>>;

/// A section's entries as parsed: each digest and its bytes.
type Entries<'a> = Vec<([u8; 32], &'a [u8])>;

/// The bundle's magic and its format version.
pub(crate) const KC_BUNDLE_MAGIC: &[u8; 8] = b"LVKCB1\0\0";
pub(crate) const KC_BUNDLE_VERSION: u32 = 2;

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
    /// Section (c): each K / C key's record, by the key's digest.
    pub(crate) records: HashMap<[u8; 32], KcRecord>,
    pub(crate) file_digest: [u8; 32],
}

/// A literal lane derived from the plan: `k` plus the commit label's little-endian byte `i` placed
/// at byte `pos` for each `(pos, i)` of `lab`, the fork index's likewise (`fork`), plus component
/// `c` of the group's affine lane `a` (its classifier lanes, [`super::kc_shape::affine_lanes`],
/// whose id at `a` must be `id`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Derived {
    pub(crate) slot: u32,
    pub(crate) k: u64,
    pub(crate) lab: Vec<(u8, u8)>,
    pub(crate) fork: Vec<(u8, u8)>,
    pub(crate) aff: Option<(u32, AffId, u8)>,
}

/// A K / C key's record (section (c)): what this build's K / C body emits for any group of that
/// key, made at release ([`collect_record`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct KcRecord {
    /// The structural stream digest (`DBSTREAM02`), the address count and the bus outputs (own
    /// offsets) of the group's stripped run.
    pub(crate) stream: [u8; 32],
    pub(crate) addrs: u64,
    pub(crate) outputs: Vec<(u64, u64)>,
    /// Every literal lane's constant part, in capture order (a lane with no derived part is this).
    pub(crate) consts: Vec<u64>,
    /// The derived lanes, by slot, strictly increasing.
    pub(crate) derived: Vec<Derived>,
}

impl KcRecord {
    /// The group's literal lanes from its plan values: the commit label, the fork index (its plan
    /// index `g`) and its classifier lanes. `Err` when an affine lane's id is not the record's.
    pub(crate) fn lanes_of(
        &self,
        label: u64,
        fork: u64,
        lanes: &[(AffId, [u64; 4])],
    ) -> Result<Vec<u64>, String> {
        let mut out = self.consts.clone();
        for d in &self.derived {
            let mut v = d.k;
            for &(pos, i) in &d.lab {
                v = v.wrapping_add(((label >> (8 * i as u32)) & 0xff) << (8 * pos as u32));
            }
            for &(pos, i) in &d.fork {
                v = v.wrapping_add(((fork >> (8 * i as u32)) & 0xff) << (8 * pos as u32));
            }
            if let Some((a, id, c)) = d.aff {
                match lanes.get(a as usize) {
                    Some((at, lane)) if *at == id => v = v.wrapping_add(lane[c as usize]),
                    _ => {
                        return Err(format!(
                            "its record's affine lane {a} is not the group's ({id:?})"
                        ));
                    }
                }
            }
            out[d.slot as usize] = v;
        }
        Ok(out)
    }

    /// The record's bytes ([`Self::decode`]'s inverse).
    pub(crate) fn encode(&self) -> Vec<u8> {
        let mut o = Vec::with_capacity(64 + 8 * self.consts.len() + 64 * self.derived.len());
        o.extend_from_slice(&self.stream);
        o.extend_from_slice(&self.addrs.to_le_bytes());
        o.extend_from_slice(&(self.outputs.len() as u32).to_le_bytes());
        for (a, b) in &self.outputs {
            o.extend_from_slice(&a.to_le_bytes());
            o.extend_from_slice(&b.to_le_bytes());
        }
        o.extend_from_slice(&(self.consts.len() as u32).to_le_bytes());
        for c in &self.consts {
            o.extend_from_slice(&c.to_le_bytes());
        }
        o.extend_from_slice(&(self.derived.len() as u32).to_le_bytes());
        for d in &self.derived {
            o.extend_from_slice(&d.slot.to_le_bytes());
            o.extend_from_slice(&d.k.to_le_bytes());
            for pairs in [&d.lab, &d.fork] {
                o.push(pairs.len() as u8);
                for &(p, i) in pairs.iter() {
                    o.extend_from_slice(&[p, i]);
                }
            }
            match d.aff {
                None => o.push(0),
                Some((a, id, c)) => {
                    o.push(1);
                    o.extend_from_slice(&a.to_le_bytes());
                    o.push(id.set);
                    for x in [id.table, id.interaction, id.component, id.part] {
                        o.extend_from_slice(&x.to_le_bytes());
                    }
                    o.push(c);
                }
            }
        }
        o
    }

    /// A record from its bytes; `None` unless they are one canonical record (slots in range and
    /// strictly increasing, byte places and indices below 8, a component below 4, nothing after).
    pub(crate) fn decode(bytes: &[u8]) -> Option<Self> {
        let mut r = Rd { b: bytes, at: 0 };
        let stream = r.d32("").ok()?;
        let u64_ = |r: &mut Rd<'_>| -> Option<u64> {
            Some(u64::from_le_bytes(r.take(8, "").ok()?.try_into().ok()?))
        };
        let addrs = u64_(&mut r)?;
        let n = r.u32("").ok()? as usize;
        let mut outputs = Vec::with_capacity(n.min(1 << 16));
        for _ in 0..n {
            outputs.push((u64_(&mut r)?, u64_(&mut r)?));
        }
        let n = r.u32("").ok()? as usize;
        let mut consts = Vec::with_capacity(n.min(1 << 24));
        for _ in 0..n {
            consts.push(u64_(&mut r)?);
        }
        let n = r.u32("").ok()? as usize;
        let mut derived: Vec<Derived> = Vec::with_capacity(n.min(1 << 20));
        for _ in 0..n {
            let slot = r.u32("").ok()?;
            if slot as usize >= consts.len() || derived.last().is_some_and(|d| d.slot >= slot) {
                return None;
            }
            let k = u64_(&mut r)?;
            let pairs = |r: &mut Rd<'_>| -> Option<Vec<(u8, u8)>> {
                let m = r.take(1, "").ok()?[0] as usize;
                let raw = r.take(2 * m, "").ok()?;
                let v: Vec<(u8, u8)> = raw.chunks(2).map(|p| (p[0], p[1])).collect();
                v.iter().all(|&(p, i)| p < 8 && i < 8).then_some(v)
            };
            let lab = pairs(&mut r)?;
            let fork = pairs(&mut r)?;
            let aff = match r.take(1, "").ok()?[0] {
                0 => None,
                1 => {
                    let a = r.u32("").ok()?;
                    let set = r.take(1, "").ok()?[0];
                    let mut f = [0u32; 4];
                    for x in &mut f {
                        *x = r.u32("").ok()?;
                    }
                    let c = r.take(1, "").ok()?[0];
                    if c >= 4 {
                        return None;
                    }
                    let id = AffId {
                        set,
                        table: f[0],
                        interaction: f[1],
                        component: f[2],
                        part: f[3],
                    };
                    Some((a, id, c))
                }
                _ => return None,
            };
            derived.push(Derived {
                slot,
                k,
                lab,
                fork,
                aff,
            });
        }
        (r.at == bytes.len()).then_some(Self {
            stream,
            addrs,
            outputs,
            consts,
            derived,
        })
    }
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
    records: &BTreeMap<[u8; 32], Vec<u8>>,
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
    for section in [buses, rows, records] {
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
        // `hashed`: an entry's digest is its bytes' (sections (a), (b)); a record's is its key's.
        let mut section = |name: &str, hashed: bool| -> Result<Entries<'_>, String> {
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
                if hashed && entry_digest(body) != digest {
                    return Err(format!(
                        "a K / C bundle entry of its {name} is not its digest's ({})",
                        hex(&digest)
                    ));
                }
                out.push((digest, body));
            }
            Ok(out)
        };
        let bus_entries = section("bus decisions", true)?;
        let row_entries = section("fixed rows", true)?;
        let record_entries = section("records", false)?;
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
        let mut records = HashMap::with_capacity(record_entries.len());
        for (digest, body) in record_entries {
            let rec = KcRecord::decode(body).ok_or_else(|| {
                format!("a K / C bundle record does not decode ({})", hex(&digest))
            })?;
            records.insert(digest, rec);
        }
        Ok(Self {
            ids,
            source,
            buses,
            rows,
            records,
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
                    "DBV KC BUNDLE: {path}: {} bus decisions, {} fixed-row lists, {} records, \
                     digest {}",
                    b.buses.len(),
                    b.rows.len(),
                    b.records.len(),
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
    /// Each K / C key's record as the generation builds it, by the key's digest.
    pub(crate) records: BTreeMap<[u8; 32], GenRec>,
}

/// The release generation's state of one K / C key's record: the first group of the key gives the
/// structure, its lanes, the commit label's and the fork index's byte places (runs of the K / C
/// body with the absorbed label / fork index moved, `census_hook::OVR_*`) and each lane's affine
/// candidates (an instance-kind table's own lane of equal value); every later group of the key
/// narrows the candidates to those equal in it too and marks the lanes whose rest varies.
pub(crate) struct GenRec {
    pub(crate) stream: [u8; 32],
    pub(crate) addrs: u64,
    pub(crate) outputs: Vec<(u64, u64)>,
    pub(crate) cap0: Vec<u64>,
    pub(crate) label0: u64,
    pub(crate) fork0: u64,
    /// The label's and the fork index's byte places, by slot.
    pub(crate) places: BTreeMap<u32, Places>,
    /// The affine candidates, by slot.
    pub(crate) cands: BTreeMap<u32, Vec<(u32, AffId, u8)>>,
    /// The slots whose value less its label / fork part varied between groups.
    pub(crate) varies: std::collections::BTreeSet<u32>,
    pub(crate) groups: u32,
    /// Why the key gets no record (it is left out: its groups keep capture).
    pub(crate) bad: Option<String>,
}

/// A slot's label and fork-index byte places (`(pos, i)`: byte `i` at byte `pos`).
pub(crate) type Places = (Vec<(u8, u8)>, Vec<(u8, u8)>);

fn placed(pairs: &[(u8, u8)], x: u64) -> u64 {
    pairs.iter().fold(0u64, |v, &(pos, i)| {
        v.wrapping_add(((x >> (8 * i as u32)) & 0xff) << (8 * pos as u32))
    })
}

impl GenRec {
    /// Slot `j`'s value less its label / fork part under `label` and `fork`.
    pub(crate) fn rest(&self, j: u32, v: u64, label: u64, fork: u64) -> u64 {
        match self.places.get(&j) {
            Some((lab, fk)) => v
                .wrapping_sub(placed(lab, label))
                .wrapping_sub(placed(fk, fork)),
            None => v,
        }
    }

    /// One more group of the key (its stripped run fits the key's structure: the caller checked
    /// its stream, address count and outputs against the first's).
    pub(crate) fn narrow(
        &mut self,
        cap: &[u64],
        label: u64,
        fork: u64,
        lanes: &[(AffId, [u64; 4])],
    ) {
        self.groups += 1;
        if cap.len() != self.cap0.len() {
            self.bad = Some(format!(
                "{} literal lanes, its first group {}",
                cap.len(),
                self.cap0.len()
            ));
            return;
        }
        for (j, &v) in cap.iter().enumerate() {
            let j = j as u32;
            let r = self.rest(j, v, label, fork);
            if r != self.rest(j, self.cap0[j as usize], self.label0, self.fork0) {
                self.varies.insert(j);
            }
            if let Some(c) = self.cands.get_mut(&j) {
                c.retain(|&(a, id, k)| {
                    lanes
                        .get(a as usize)
                        .is_some_and(|(at, lane)| *at == id && lane[k as usize] == r)
                });
            }
        }
    }

    /// The key's record, or why it has none.
    pub(crate) fn finish(&self) -> Result<KcRecord, String> {
        if let Some(why) = &self.bad {
            return Err(why.clone());
        }
        let mut derived = Vec::new();
        for j in 0..self.cap0.len() as u32 {
            let r0 = self.rest(j, self.cap0[j as usize], self.label0, self.fork0);
            let (lab, fork) = self.places.get(&j).cloned().unwrap_or_default();
            let aff = self.cands.get(&j).and_then(|c| c.first().copied());
            if aff.is_none() && self.varies.contains(&j) {
                return Err(format!("literal lane {j} varies with no plan source"));
            }
            if aff.is_some() || !lab.is_empty() || !fork.is_empty() {
                derived.push(Derived {
                    slot: j,
                    // An affine candidate equals the lane's rest exactly.
                    k: if aff.is_some() { 0 } else { r0 },
                    lab,
                    fork,
                    aff,
                });
            }
        }
        Ok(KcRecord {
            stream: self.stream,
            addrs: self.addrs,
            outputs: self.outputs.clone(),
            consts: self.cap0.clone(),
            derived,
        })
    }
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
    let mut records = BTreeMap::new();
    for (digest, g) in &c.records {
        match g.finish() {
            Ok(rec) => {
                records.insert(*digest, rec.encode());
            }
            Err(why) => eprintln!(
                "KCBUNDLE: key {} ({} groups) gets no record: {why}",
                &hex(digest)[..16],
                g.groups
            ),
        }
    }
    let bytes = write_bundle(ids, &KC_SOURCE_DIGEST, &c.buses, &c.rows, &records);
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
        let records = sample_records();
        let bytes = write_bundle(&ids, &KC_SOURCE_DIGEST, &buses, &rows, &records);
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
        // A tampered byte in the last fixed-rows entry's body (no records after it): its digest no
        // longer holds.
        let mut t = write_bundle(&ids, &KC_SOURCE_DIGEST, &buses, &rows, &BTreeMap::new());
        // Its last byte before the records' count (four bytes, zero).
        let at = t.len() - 5;
        t[at] ^= 1;
        assert!(refused(&t, "tampered").contains("is not its digest"));
        // A record is keyed by its key's digest, not its bytes': a tampered record that still
        // decodes parses, and the file digest (the version-7 key's pin) is what refuses it.
        let mut t = bytes.clone();
        *t.last_mut().unwrap() ^= 1;
        let tb = KcBundle::parse(&t).expect("a record's component 0 -> 1 still decodes");
        assert_ne!(tb.file_digest, b.file_digest);
        assert_ne!(tb.records[&[7; 32]], b.records[&[7; 32]]);
        // Another build's source digest.
        let other = write_bundle(&ids, &[9; 32], &buses, &rows, &records);
        assert!(refused(&other, "source").contains("another build"));
        // Another domain.
        let mut t = bytes.clone();
        t[16] ^= 1;
        assert!(refused(&t, "domain").contains("domain"));
        // Another version (the records-less version 1).
        let mut t = bytes.clone();
        t[8] = 1;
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
        let t = write_bundle(&ids, &KC_SOURCE_DIGEST, &bad, &rows, &records);
        assert!(refused(&t, "undecodable").contains("does not decode"));
        // A record that does not decode (one byte cut), and records out of order.
        let mut bad = records.clone();
        let (d, v) = bad.iter().next().map(|(d, v)| (*d, v.clone())).unwrap();
        bad.insert(d, v[..v.len() - 1].to_vec());
        let t = write_bundle(&ids, &KC_SOURCE_DIGEST, &buses, &rows, &bad);
        assert!(refused(&t, "record undecodable").contains("record does not decode"));
        let mut tail = bytes.clone();
        let last = tail.len() - 1;
        tail[last] ^= 0xff;
        assert!(
            KcBundle::parse(&tail).is_err(),
            "a record's last byte flipped"
        );
    }

    fn sample_record() -> KcRecord {
        let id = AffId {
            set: 0,
            table: 1,
            interaction: 2,
            component: 0,
            part: 3,
        };
        KcRecord {
            stream: [5; 32],
            addrs: 77,
            outputs: vec![(1, 2), (3, 4)],
            consts: vec![10, 20, 30, 40],
            derived: vec![
                Derived {
                    slot: 1,
                    k: 100,
                    lab: vec![(0, 0), (1, 1)],
                    fork: vec![(4, 0)],
                    aff: None,
                },
                Derived {
                    slot: 3,
                    k: 0,
                    lab: Vec::new(),
                    fork: Vec::new(),
                    aff: Some((1, id, 0)),
                },
            ],
        }
    }

    fn sample_records() -> BTreeMap<[u8; 32], Vec<u8>> {
        let mut m = BTreeMap::new();
        m.insert([7; 32], sample_record().encode());
        m
    }

    /// The generation's record: label / fork byte places, an affine candidate narrowed to the
    /// lane that follows a group's own value, a constant kept; the record's lanes reproduce every
    /// group's; a lane that varies with no plan source gives no record.
    #[test]
    fn kc_genrec_derives_and_narrows() {
        let id = |interaction: u32| AffId {
            set: 0,
            table: 0,
            interaction,
            component: 0,
            part: 1,
        };
        // Lane 0: a constant; lane 1: the label's byte 0 at byte 0, plus 5; lane 2: affine lane 1
        // (both affine lanes equal in the first group); lane 3: the fork index's byte 0 at byte 1.
        let group = |label: u64, fork: u64, a0: u64, a1: u64| {
            let lanes = vec![(id(0), [a0, 0, 0, 0]), (id(1), [a1, 0, 0, 0])];
            let cap = vec![42, 5 + (label & 0xff), a1, (fork & 0xff) << 8];
            (cap, lanes)
        };
        let (cap0, lanes0) = group(3, 2, 900, 900);
        let mut places = BTreeMap::new();
        places.insert(1u32, (vec![(0u8, 0u8)], Vec::new()));
        places.insert(3u32, (Vec::new(), vec![(1u8, 0u8)]));
        let mut cands = BTreeMap::new();
        cands.insert(2u32, vec![(0u32, id(0), 0u8), (1u32, id(1), 0u8)]);
        let mut g = GenRec {
            stream: [1; 32],
            addrs: 9,
            outputs: Vec::new(),
            cap0: cap0.clone(),
            label0: 3,
            fork0: 2,
            places,
            cands,
            varies: Default::default(),
            groups: 1,
            bad: None,
        };
        let (cap1, lanes1) = group(7, 4, 800, 1_000);
        g.narrow(&cap1, 7, 4, &lanes1);
        assert_eq!(
            g.cands[&2],
            vec![(1, id(1), 0)],
            "narrowed to the lane that follows"
        );
        let rec = g.finish().expect("a record");
        for (cap, label, fork, lanes) in [(&cap0, 3, 2, &lanes0), (&cap1, 7, 4, &lanes1)] {
            assert_eq!(&rec.lanes_of(label, fork, lanes).unwrap(), cap);
        }
        let (cap2, lanes2) = group(1, 1, 5, 6);
        assert_eq!(rec.lanes_of(1, 1, &lanes2).unwrap(), cap2, "out of sample");
        // A constant lane that varies (no candidate): no record.
        let mut bad = cap1.clone();
        bad[0] = 43;
        g.narrow(&bad, 7, 4, &lanes1);
        assert!(g.finish().unwrap_err().contains("varies"));
    }

    /// A record round-trips, its lanes follow the label, the fork index and the affine lane, an
    /// affine lane of another id is refused, and a non-canonical record does not decode.
    #[test]
    fn kc_record_lanes_and_refusals() {
        let rec = sample_record();
        assert_eq!(KcRecord::decode(&rec.encode()), Some(rec.clone()));
        let id = rec.derived[1].aff.unwrap().1;
        let other = AffId { part: 4, ..id };
        let lanes = vec![(other, [0; 4]), (id, [9_000, 1, 2, 3])];
        // slot 1: 100 + label byte 0 at 0 + label byte 1 at 1 + fork byte 0 at 4.
        let got = rec.lanes_of(0x0302, 6, &lanes).expect("lanes");
        assert_eq!(got, vec![10, 100 + 0x02 + 0x0300 + (6 << 32), 30, 9_000]);
        let swapped = vec![(id, [9_000, 1, 2, 3]), (other, [0; 4])];
        assert!(rec.lanes_of(0, 0, &swapped).is_err(), "another lane id");
        // A slot out of range, slots not increasing, a component of 4: not canonical.
        let mut r = rec.clone();
        r.derived[1].slot = 4;
        assert!(KcRecord::decode(&r.encode()).is_none());
        let mut r = rec.clone();
        r.derived[1].slot = 1;
        assert!(KcRecord::decode(&r.encode()).is_none());
        let mut r = rec.clone();
        r.derived[1].aff = Some((1, id, 4));
        assert!(KcRecord::decode(&r.encode()).is_none());
        let mut bytes = rec.encode();
        bytes.push(0);
        assert!(KcRecord::decode(&bytes).is_none(), "trailing byte");
    }
}
