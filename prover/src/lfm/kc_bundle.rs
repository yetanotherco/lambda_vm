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
//! bytes placed and the group's affine lane, each from the plan's own functions). Then (format
//! version 3) section (d), the piece library (piece review F4): a u32 length and that many bytes,
//! empty when the release has none; else the release form of
//! [`super::builder::kc_piece::PieceRelease`] (its modes, level 1's order, the replayable
//! templates by key digest, the hint keys, each F / W / P group's frozen call cut), parsed
//! strictly. Pinned with the rest of the file by the version-7 key's bit 4.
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
pub(crate) const KC_BUNDLE_VERSION: u32 = 3;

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
    /// Section (d): the piece library (`None`: the release has none; every piece runs its body).
    /// Decoded only by a build that takes pieces; another build keeps its length.
    #[cfg(any(test, feature = "canon-tiers"))]
    pub(crate) pieces: Option<super::builder::kc_piece::PieceRelease>,
    pub(crate) pieces_len: usize,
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
    pieces: &[u8],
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
    let n = u32::try_from(pieces.len()).expect("the piece library's length fits");
    out.extend_from_slice(&n.to_le_bytes());
    out.extend_from_slice(pieces);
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
        let pieces_len = r.u32("piece library length")? as usize;
        let pieces_bytes = r.take(pieces_len, "piece library")?;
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
        #[cfg(any(test, feature = "canon-tiers"))]
        let pieces = if pieces_bytes.is_empty() {
            None
        } else {
            Some(super::builder::kc_piece::PieceRelease::parse(pieces_bytes)?)
        };
        #[cfg(not(any(test, feature = "canon-tiers")))]
        let _ = pieces_bytes;
        Ok(Self {
            ids,
            source,
            buses,
            rows,
            records,
            #[cfg(any(test, feature = "canon-tiers"))]
            pieces,
            pieces_len,
            file_digest: *blake3::hash(bytes).as_bytes(),
        })
    }
}

pub(crate) fn hex(d: &[u8; 32]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// The pinned bundle's piece library (section (d)): `None` when [`KC_BUNDLE_ENV`] is unset or the
/// bundle carries none (every piece runs its body).
#[cfg(any(test, feature = "canon-tiers"))]
#[cfg_attr(not(test), allow(dead_code))] // the verifier's item path (lane I2) takes it
pub(crate) fn release_pieces()
-> Result<Option<&'static super::builder::kc_piece::PieceRelease>, String> {
    Ok(release_bundle()?.and_then(|(_, b)| b.pieces.as_ref()))
}

/// The bundle [`KC_BUNDLE_ENV`] names, read and parsed once a process; `None` when unset.
pub(crate) fn release_bundle() -> Result<Option<&'static (String, KcBundle)>, String> {
    static BUNDLE: std::sync::OnceLock<Result<Option<(String, KcBundle)>, String>> =
        std::sync::OnceLock::new();
    BUNDLE
        .get_or_init(|| match std::env::var(KC_BUNDLE_ENV) {
            Ok(path) => {
                let t0 = std::time::Instant::now();
                let bytes = std::fs::read(&path)
                    .map_err(|e| format!("the design B K / C bundle {path}: {e}"))?;
                let b = KcBundle::parse(&bytes)
                    .map_err(|e| format!("the design B K / C bundle {path}: {e}"))?;
                eprintln!(
                    "DBV KC BUNDLE: {path}: {} bus decisions, {} fixed-row lists, {} records, \
                     piece library {} bytes, digest {}, {} bytes read and parsed in {:.2} ms",
                    b.buses.len(),
                    b.rows.len(),
                    b.records.len(),
                    b.pieces_len,
                    hex(&b.file_digest),
                    bytes.len(),
                    t0.elapsed().as_secs_f64() * 1e3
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
    /// Section (d)'s release form, when the generation recorded a piece library
    /// ([`set_collected_pieces`]); empty: none.
    pub(crate) pieces: Vec<u8>,
}

/// Hands the generation section (d)'s bytes (a piece library's release form,
/// [`super::builder::kc_piece::PieceLib::release_bytes`]).
#[cfg_attr(not(test), allow(dead_code))] // the generation's piece recording takes it
pub(crate) fn set_collected_pieces(bytes: Vec<u8>) -> Result<(), String> {
    COLLECT
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .as_mut()
        .ok_or("the K / C bundle collector is not on")?
        .pieces = bytes;
    Ok(())
}

/// The release generation's state of one K / C key's record. The key's first group derives it
/// ([`GenRec::derive`]): its structure, its constants, the commit label's and the fork index's
/// byte places (runs of the K / C body with the absorbed label / fork index moved,
/// `census_hook::OVR_LABEL / OVR_FORK`) and each literal lane's affine source (a run with every
/// affine coefficient and constant of the group's buses moved to its marker,
/// `census_hook::OVR_AFF`: a lane that moves is that one source's value, else the key gets no
/// record). Every later group of the key must give the record's own lanes
/// ([`KcRecord::lanes_of`]) and structure, else the key gets no record.
pub(crate) struct GenRec {
    /// The key's record, or why it has none (its groups keep capture).
    pub(crate) rec: Result<KcRecord, String>,
    pub(crate) groups: u32,
}

/// A slot's label and fork-index byte places (`(pos, i)`: byte `i` at byte `pos`).
pub(crate) type Places = (Vec<(u8, u8)>, Vec<(u8, u8)>);

fn placed(pairs: &[(u8, u8)], x: u64) -> u64 {
    pairs.iter().fold(0u64, |v, &(pos, i)| {
        v.wrapping_add(((x >> (8 * i as u32)) & 0xff) << (8 * pos as u32))
    })
}

/// A stripped run's structure: its stream digest, address count and outputs (own offsets).
pub(crate) type Structure<'a> = (Option<&'a [u8; 32]>, u64, &'a [(u64, u64)]);

/// What a key's first group gives the generation: its stripped run's structure (stream digest,
/// address count, outputs), its literal lanes `cap`, its plan values (`label`, `fork`, `lanes`),
/// the label / fork byte places by slot, and its literal lanes with every affine source at its
/// marker (`marked`: same structure, the caller checked).
pub(crate) struct FirstGroup<'a> {
    pub(crate) stream: [u8; 32],
    pub(crate) addrs: u64,
    pub(crate) outputs: &'a [(u64, u64)],
    pub(crate) cap: &'a [u64],
    pub(crate) label: u64,
    pub(crate) fork: u64,
    pub(crate) lanes: &'a [(AffId, [u64; 4])],
    pub(crate) places: BTreeMap<u32, Places>,
    pub(crate) marked: &'a [u64],
}

impl GenRec {
    /// The key's record from its first group: a lane whose marked value differs from its own is
    /// derived from the one affine source whose marker it then equals (less its label / fork
    /// part), and its own value must be that source's (no constant part); a lane that moves with
    /// no source, or with one whose value is not the lane's, gives no record.
    pub(crate) fn derive(f: FirstGroup<'_>) -> Self {
        Self {
            rec: Self::derive_rec(f),
            groups: 1,
        }
    }

    fn derive_rec(f: FirstGroup<'_>) -> Result<KcRecord, String> {
        use super::kc_shape::aff_marker;
        if f.marked.len() != f.cap.len() {
            return Err("moving the affine sources changes the literal count".into());
        }
        let mut by_marker: HashMap<u64, (u32, AffId, u8)> = HashMap::new();
        for (a, (id, _)) in f.lanes.iter().enumerate() {
            for c in 0..crate::tables::types::EXT_DEGREE {
                if by_marker
                    .insert(aff_marker(*id, c), (a as u32, *id, c as u8))
                    .is_some()
                {
                    return Err("two affine sources share a marker".into());
                }
            }
        }
        let rest = |j: u32, v: u64| match f.places.get(&j) {
            Some((lab, fk)) => v
                .wrapping_sub(placed(lab, f.label))
                .wrapping_sub(placed(fk, f.fork)),
            None => v,
        };
        let mut derived = Vec::new();
        for (j, (&v, &m)) in f.cap.iter().zip(f.marked).enumerate() {
            let j = j as u32;
            let aff = if m == v {
                None
            } else {
                let Some(&(a, id, c)) = by_marker.get(&rest(j, m)) else {
                    return Err(format!(
                        "literal lane {j} moves with the affine sources but is no one source"
                    ));
                };
                if f.lanes[a as usize].1[c as usize] != rest(j, v) {
                    return Err(format!(
                        "literal lane {j}: its affine source {a} ({id:?}, component {c}) is not \
                         its value"
                    ));
                }
                Some((a, id, c))
            };
            let (lab, fork) = f.places.get(&j).cloned().unwrap_or_default();
            if aff.is_some() || !lab.is_empty() || !fork.is_empty() {
                derived.push(Derived {
                    slot: j,
                    k: if aff.is_some() { 0 } else { rest(j, v) },
                    lab,
                    fork,
                    aff,
                });
            }
        }
        let rec = KcRecord {
            stream: f.stream,
            addrs: f.addrs,
            outputs: f.outputs.to_vec(),
            consts: f.cap.to_vec(),
            derived,
        };
        // The record reproduces the group it came from.
        if rec.lanes_of(f.label, f.fork, f.lanes)? != f.cap {
            return Err("the record does not reproduce its first group".into());
        }
        Ok(rec)
    }

    /// One more group of the key: its structure and its literal lanes must be the record's.
    pub(crate) fn narrow(
        &mut self,
        (stream, addrs, outputs): Structure<'_>,
        cap: &[u64],
        label: u64,
        fork: u64,
        lanes: &[(AffId, [u64; 4])],
    ) {
        self.groups += 1;
        let group = self.groups;
        let Ok(rec) = &self.rec else {
            return;
        };
        if stream != Some(&rec.stream) || addrs != rec.addrs || outputs != rec.outputs {
            self.rec = Err(format!("group {group} of the key differs in structure"));
            return;
        }
        match rec.lanes_of(label, fork, lanes) {
            Ok(v) if v == cap => {}
            Ok(v) => {
                let at = v.iter().zip(cap).position(|(a, b)| a != b);
                self.rec = Err(format!(
                    "group {group}'s literal lanes are not its record's (first difference at \
                     {at:?})"
                ));
            }
            Err(e) => self.rec = Err(format!("group {group}: {e}")),
        }
    }

    /// The key's record, or why it has none.
    pub(crate) fn finish(&self) -> Result<KcRecord, String> {
        self.rec.clone()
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
    let bytes = write_bundle(
        ids,
        &KC_SOURCE_DIGEST,
        &c.buses,
        &c.rows,
        &records,
        &c.pieces,
    );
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
        let bytes = write_bundle(&ids, &KC_SOURCE_DIGEST, &buses, &rows, &records, &[]);
        let b = KcBundle::parse(&bytes).expect("the bundle parses");
        assert!(b.pieces.is_none() && b.pieces_len == 0);
        // Section (d) is parsed strictly by the piece library's parser.
        let t = write_bundle(&ids, &KC_SOURCE_DIGEST, &buses, &rows, &records, &[9]);
        let e = KcBundle::parse(&t).err().expect("refused");
        assert!(e.contains("the piece library"), "{e}");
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
        let mut t = write_bundle(
            &ids,
            &KC_SOURCE_DIGEST,
            &buses,
            &rows,
            &BTreeMap::new(),
            &[],
        );
        // Its last byte before the records' count and the piece library's length (four bytes
        // each, zero).
        let at = t.len() - 9;
        t[at] ^= 1;
        assert!(refused(&t, "tampered").contains("is not its digest"));
        // A record is keyed by its key's digest, not its bytes': a tampered record that still
        // decodes parses, and the file digest (the version-7 key's pin) is what refuses it.
        let mut t = bytes.clone();
        let at = t.len() - 5;
        t[at] ^= 1;
        let tb = KcBundle::parse(&t).expect("a record's component 0 -> 1 still decodes");
        assert_ne!(tb.file_digest, b.file_digest);
        assert_ne!(tb.records[&[7; 32]], b.records[&[7; 32]]);
        // Another build's source digest.
        let other = write_bundle(&ids, &[9; 32], &buses, &rows, &records, &[]);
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
        let t = write_bundle(&ids, &KC_SOURCE_DIGEST, &bad, &rows, &records, &[]);
        assert!(refused(&t, "undecodable").contains("does not decode"));
        // A record that does not decode (one byte cut), and records out of order.
        let mut bad = records.clone();
        let (d, v) = bad.iter().next().map(|(d, v)| (*d, v.clone())).unwrap();
        bad.insert(d, v[..v.len() - 1].to_vec());
        let t = write_bundle(&ids, &KC_SOURCE_DIGEST, &buses, &rows, &bad, &[]);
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

    /// The generation's record: label / fork byte places, the affine source located by its marker
    /// (two sources of equal value told apart), a constant kept; the record's lanes reproduce
    /// every group's, in and out of sample; a lane that moves to no source, a lane with a
    /// constant part on its source, a later group off the record: no record.
    #[test]
    fn kc_genrec_derives_and_narrows() {
        use super::super::kc_shape::aff_marker;
        let id = |interaction: u32| AffId {
            set: 0,
            table: 0,
            interaction,
            component: 0,
            part: 1,
        };
        // Lane 0: a constant; lane 1: the label's byte 0 at byte 0, plus 5; lane 2: affine
        // source 1 (both sources equal in the first group); lane 3: the fork index's byte 0 at
        // byte 1.
        let group = |label: u64, fork: u64, a0: u64, a1: u64| {
            let lanes = vec![(id(0), [a0, 0, 0, 0]), (id(1), [a1, 0, 0, 0])];
            let cap = vec![42, 5 + (label & 0xff), a1, (fork & 0xff) << 8];
            (cap, lanes)
        };
        let (cap0, lanes0) = group(3, 2, 900, 900);
        let mut places = BTreeMap::new();
        places.insert(1u32, (vec![(0u8, 0u8)], Vec::new()));
        places.insert(3u32, (Vec::new(), vec![(1u8, 0u8)]));
        let none: Vec<(u64, u64)> = Vec::new();
        let first = |marked: &[u64]| {
            GenRec::derive(FirstGroup {
                stream: [1; 32],
                addrs: 9,
                outputs: &none,
                cap: &cap0,
                label: 3,
                fork: 2,
                lanes: &lanes0,
                places: places.clone(),
                marked,
            })
        };
        let mut marked = cap0.clone();
        marked[2] = aff_marker(id(1), 0);
        let mut g = first(&marked);
        let rec = g.finish().expect("a record");
        let d2 = rec.derived.iter().find(|d| d.slot == 2).expect("lane 2");
        assert_eq!(
            (d2.k, d2.aff),
            (0, Some((1, id(1), 0))),
            "source 1 by its marker"
        );
        let (cap1, lanes1) = group(7, 4, 800, 1_000);
        g.narrow((Some(&[1; 32]), 9, &none), &cap1, 7, 4, &lanes1);
        let rec = g.finish().expect("still a record");
        for (cap, label, fork, lanes) in [(&cap0, 3, 2, &lanes0), (&cap1, 7, 4, &lanes1)] {
            assert_eq!(&rec.lanes_of(label, fork, lanes).unwrap(), cap);
        }
        let (cap2, lanes2) = group(1, 1, 5, 6);
        assert_eq!(rec.lanes_of(1, 1, &lanes2).unwrap(), cap2, "out of sample");
        // A lane that moves to no source's marker.
        let mut wrong = marked.clone();
        wrong[0] = 7;
        assert!(
            first(&wrong)
                .finish()
                .unwrap_err()
                .contains("no one source")
        );
        // A lane that moves to a source whose value is not its own (a constant part).
        let mut off = marked.clone();
        off[1] = 3 + aff_marker(id(0), 0);
        assert!(
            first(&off)
                .finish()
                .unwrap_err()
                .contains("is not its value")
        );
        // A constant lane that varies in a later group (no source moves it).
        let mut bad = cap1.clone();
        bad[0] = 43;
        g.narrow((Some(&[1; 32]), 9, &none), &bad, 7, 4, &lanes1);
        assert!(g.finish().unwrap_err().contains("not its record's"));
        // A later group of another structure.
        let mut h = first(&marked);
        h.narrow((Some(&[2; 32]), 9, &none), &cap1, 7, 4, &lanes1);
        assert!(h.finish().unwrap_err().contains("structure"));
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
