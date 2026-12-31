//! Design B's K / C release bundle (kcsound stage 3): the digest -> bytes maps a K / C key names
//! (each table's own and each class's bus decisions, tags 7 and 8; each table's fixed rows, tag
//! 13), made at release by this build's classifier (`lean_plan kcbundle`) and pinned by a
//! version-7 verifier key (its flags bit 4, [`super::verifier_key::VerifierKey::designb_kc_bundle`]).
//! A verifier takes these maps from the bundle, never from the proof.
//!
//! File (`LVKCB1`, little endian, canonical): the magic, a u32 format version, the key grammar's
//! domain string (u32 length, then its bytes), the source digest of the build that made it
//! ([`KC_SOURCE_DIGEST`]: the chain-code stamp), the release ids it was made for (ELF, release
//! shape table, ROM file, release macros: the shape table's id 32 bytes, the other three the key
//! suite's digests, [`super::verifier_key::KEY_DIGEST_BYTES`], 32 or 40 bytes), then three sections, each a u32 count and its entries in
//! strictly increasing digest order: (a) bus decisions: digest, u32 length, the bytes (tag 8's form
//! of one bus); (b) fixed rows: digest, u32 length, the bytes (tag 14, then the row list); (c) K / C
//! records: a key's digest ([`super::kc_shape::KcShape::digest`]), u32 length, the record
//! ([`KcRecord`]). Every entry's digest is of the key suite's width and hash. An (a) or (b) digest
//! is taken over the domain string and the entry's bytes, as the classifier takes it; a (c) digest is the key's, and its record is what this build's K / C
//! body emitted for that key at release: the group's structural stream digest, address count, bus
//! outputs and its literal lanes as recipes (a constant, or the commit label's / the fork index's
//! bytes placed and the group's affine lane, each from the plan's own functions). Then (format
//! version 3) section (d), the piece library (piece review F4): a u32 length and that many bytes,
//! empty when the release has none; else the release form of
//! [`super::builder::kc_piece::PieceRelease`] (its modes, level 1's order, the replayable
//! templates by key digest, the hint keys), parsed strictly. Then (format version 4) section (e), the
//! release macros' closed items (layout v3): a u32 count and its entries in strictly increasing
//! digest order, each a macro key's digest ([`closed_digest`], the key suite's width), u32 length, and that record's closed
//! items in their shipped form ([`super::designb_host::sched2::kcclose::encode`]); kept as bytes and
//! decoded at a record's first use, where the verifier holds them to the record with the same check
//! as items it searched itself. Pinned with the rest of the file by the version-7 key's bit 4.
//! Format version 5 has version 4's layout: its keys state the prologue's layout and no program's
//! root, and a template says which of its fresh rows answer pooled requests. Version 6 has the same
//! layout: its templates and records name bodies by ids that cover the whole template
//! ([`super::designb_host::body_id`]).
//!
//! The loader ([`KcBundle::parse`]) refuses by name: another magic, version or domain, another
//! source digest, a truncated or overlong file, a section out of order or with a repeated digest,
//! an entry whose digest is not its bytes', an entry that does not decode.
//!
//! Replay (the default under a version-7 key, review R-KCREPLAY-RO): each admitted K / C group
//! whose key has a record takes it (classify, the record by the key's digest, the literal lanes
//! from the recipes over the group's own plan values; nothing emitted) when the record's structure
//! is the release macro's. A group whose key the bundle lacks takes capture (completeness, never
//! soundness). The walk gets the bundle only from its context, which the verifier's walk alone
//! fills (`sched2::Ctx::kc`). The shadow arm (set in code by the release gate,
//! [`super::kc_release::kc_release_gate`], never by the environment) captures every group and
//! refuses the proof unless the replay's structure, outputs and lanes are capture's.

// The generation (`collect_*`) and the source field are read by `kc_release` (canon-tiers).
#![cfg_attr(not(feature = "canon-tiers"), allow(dead_code))]

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use super::kc_shape::{AffId, KC_SHAPE_DOMAIN};
use super::verifier_key::{KEY_DIGEST_BYTES, KeyDigest, KeyHasher, key_digest, key_hex};

/// A process map's lookup by digest (the decoded arm's source outside a bundle).
type Lookup<'a, T> = &'a dyn Fn(&KeyDigest) -> Option<Arc<T>>;

/// A section's entries as parsed: each digest and its bytes.
type Entries<'a> = Vec<(KeyDigest, &'a [u8])>;

/// The bundle's magic and its format version: 6, and under `blake2b-320` 6 with 160 in its third
/// byte (its ELF, ROM and macros ids and section (e)'s digests are the 160-bit key suite's, 40
/// bytes), so a bundle of
/// one key suite is refused by the other's build by name.
pub(crate) const KC_BUNDLE_MAGIC: &[u8; 8] = b"LVKCB1\0\0";
pub(crate) const KC_BUNDLE_VERSION: u32 = if cfg!(feature = "blake2b-320") {
    6 | (160 << 16)
} else {
    6
};

/// The key suite a bundle format version `version` names.
fn version_suite(version: u32) -> &'static str {
    match version >> 16 {
        0 => "the 128-bit key suite's",
        160 => "the 160-bit key suite's",
        _ => "an unknown key suite's",
    }
}

/// The bundle file the verifier reads (pinned by the version-7 key).
pub(crate) const KC_BUNDLE_ENV: &str = "LAMBDA_DESIGNB_KC_BUNDLE";

/// Review R-KCREPLAY-RO F1: the bundle's source binding is this build's chain-code stamp
/// (`prover/chain_code.rs`, `LAMBDA_VM_CHAIN_CODE`: every file under `src/` plus the manifest and
/// any build script of the prover, of every crate it reaches by path dependencies and of the CLI;
/// the workspace's `Cargo.toml`, `Cargo.lock` and `rust-toolchain.toml`; the enabled cargo
/// features), compiled in. No hand-kept file list: any change to an input of the K / C emission
/// (the transcript labels in the stark crate, the slot plan, the bus semantics, a dependency, a
/// feature) moves it, and a bundle made by another build is refused. A bundle is therefore made
/// by a generation binary with the verifier's own feature set.
pub(crate) const KC_SOURCE_DIGEST: [u8; 32] = hex32_const(env!("LAMBDA_VM_CHAIN_CODE"));

const fn hex32_const(s: &str) -> [u8; 32] {
    let b = s.as_bytes();
    assert!(b.len() == 64, "LAMBDA_VM_CHAIN_CODE is 64 hex digits");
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
        _ => panic!("LAMBDA_VM_CHAIN_CODE is lowercase hex"),
    }
}

/// The release a bundle was made for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ReleaseIds {
    pub(crate) elf: KeyDigest,
    pub(crate) shape_table: [u8; 32],
    pub(crate) rom: KeyDigest,
    pub(crate) macros: KeyDigest,
}

impl Default for ReleaseIds {
    fn default() -> Self {
        Self {
            elf: [0; KEY_DIGEST_BYTES],
            shape_table: [0; 32],
            rom: [0; KEY_DIGEST_BYTES],
            macros: [0; KEY_DIGEST_BYTES],
        }
    }
}

/// A parsed bundle: its maps, its ids and the digest of the bytes parsed (the key's pin is held
/// to it, never to a re-read of the path).
pub(crate) struct KcBundle {
    pub(crate) ids: ReleaseIds,
    pub(crate) source: [u8; 32],
    pub(crate) buses: HashMap<KeyDigest, Arc<Vec<u8>>>,
    pub(crate) rows: HashMap<KeyDigest, Arc<Vec<Option<u64>>>>,
    /// Section (c): each K / C key's record, by the key's digest.
    pub(crate) records: HashMap<KeyDigest, KcRecord>,
    /// Section (d): the piece library (`None`: the release has none; every piece runs its body).
    /// Decoded only by a build that takes pieces; another build keeps its length.
    #[cfg(any(test, feature = "canon-tiers"))]
    pub(crate) pieces: Option<super::builder::kc_piece::PieceRelease>,
    pub(crate) pieces_len: usize,
    /// Section (e): each release macro's closed items, shipped form, by the key's digest.
    pub(crate) closed: HashMap<KeyDigest, Vec<u8>>,
    pub(crate) file_digest: KeyDigest,
}

/// A release macro key's digest in section (e): the key suite's hash over a domain string and the
/// key.
pub(crate) fn closed_digest(key: &str) -> KeyDigest {
    let mut h = KeyHasher::new();
    h.update(b"design-b kc closed items v1\0");
    h.update(key.as_bytes());
    h.finalize()
}

impl KcBundle {
    /// Section (e)'s shipped closed items of the release macro of key `key`, if any.
    pub(crate) fn closed_items(&self, key: &str) -> Option<&[u8]> {
        self.closed.get(&closed_digest(key)).map(Vec::as_slice)
    }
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
/// key, made at release ([`KcRecord::derive`], gathered by [`collect_finish`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct KcRecord {
    /// The structural stream digest (`DBSTREAM02`), the address count and the bus outputs (own
    /// offsets) of the group's stripped run.
    pub(crate) stream: KeyDigest,
    pub(crate) addrs: u64,
    pub(crate) outputs: Vec<(u64, u64)>,
    /// Every literal lane's constant part, in capture order (a lane with no derived part is this); 0
    /// for a derived lane, which is [`Derived::k`] and its places, never this.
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
    /// strictly increasing, each 0 among the literal lanes, byte places and indices below 8, a
    /// component below 4, nothing after) whose lanes are field elements for every plan value: each
    /// literal lane's constant below the modulus, and no derived lane able to reach it
    /// ([`Self::check_no_wrap`], which the generation asks too).
    pub(crate) fn decode(bytes: &[u8]) -> Option<Self> {
        let mut r = Rd { b: bytes, at: 0 };
        let stream = r.dkey("").ok()?;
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
            // A derived slot's stored value is never read, so it has one form: 0.
            if consts.get(slot as usize) != Some(&0)
                || derived.last().is_some_and(|d| d.slot >= slot)
            {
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
        let rec = Self {
            stream,
            addrs,
            outputs,
            consts,
            derived,
        };
        let canonical = rec.consts.iter().all(|&c| u128::from(c) < P);
        (r.at == bytes.len() && canonical && rec.check_no_wrap().is_ok()).then_some(rec)
    }
}

/// An entry's digest: the key suite's over the key grammar's domain and its bytes.
pub(crate) fn entry_digest(bytes: &[u8]) -> KeyDigest {
    let mut h = KeyHasher::new();
    h.update(KC_SHAPE_DOMAIN);
    h.update(bytes);
    h.finalize()
}

/// The bundle's bytes ([`KcBundle::parse`]'s inverse): entries sorted by digest (a map's order).
#[cfg(test)]
pub(crate) fn write_bundle(
    ids: &ReleaseIds,
    source: &[u8; 32],
    buses: &BTreeMap<KeyDigest, Vec<u8>>,
    rows: &BTreeMap<KeyDigest, Vec<u8>>,
    records: &BTreeMap<KeyDigest, Vec<u8>>,
    pieces: &[u8],
) -> Vec<u8> {
    write_bundle_with(ids, source, buses, rows, records, pieces, &BTreeMap::new())
}

/// [`write_bundle`] with section (e), `closed`.
pub(crate) fn write_bundle_with(
    ids: &ReleaseIds,
    source: &[u8; 32],
    buses: &BTreeMap<KeyDigest, Vec<u8>>,
    rows: &BTreeMap<KeyDigest, Vec<u8>>,
    records: &BTreeMap<KeyDigest, Vec<u8>>,
    pieces: &[u8],
    closed: &BTreeMap<KeyDigest, Vec<u8>>,
) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(KC_BUNDLE_MAGIC);
    out.extend_from_slice(&KC_BUNDLE_VERSION.to_le_bytes());
    out.extend_from_slice(&(KC_SHAPE_DOMAIN.len() as u32).to_le_bytes());
    out.extend_from_slice(KC_SHAPE_DOMAIN);
    out.extend_from_slice(source);
    for id in [&ids.elf[..], &ids.shape_table, &ids.rom, &ids.macros] {
        out.extend_from_slice(id);
    }
    fn section(out: &mut Vec<u8>, section: &BTreeMap<KeyDigest, Vec<u8>>) {
        let n = u32::try_from(section.len()).expect("a bundle section's count fits");
        out.extend_from_slice(&n.to_le_bytes());
        for (digest, bytes) in section {
            out.extend_from_slice(digest);
            let len = u32::try_from(bytes.len()).expect("a bundle entry's length fits");
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(bytes);
        }
    }
    for s in [buses, rows, records] {
        section(&mut out, s);
    }
    let n = u32::try_from(pieces.len()).expect("the piece library's length fits");
    out.extend_from_slice(&n.to_le_bytes());
    out.extend_from_slice(pieces);
    section(&mut out, closed);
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
    fn dkey(&mut self, what: &str) -> Result<KeyDigest, String> {
        Ok(self.take(KEY_DIGEST_BYTES, what)?.try_into().unwrap())
    }
}

impl KcBundle {
    /// Parses and checks a bundle (every refusal by name; see the module doc).
    pub(crate) fn parse(bytes: &[u8]) -> Result<Self, String> {
        Self::parse_for(bytes, &KC_SOURCE_DIGEST)
    }

    /// [`Self::parse`] against the source digest `want` (this build's, outside the tests).
    pub(crate) fn parse_for(bytes: &[u8], want: &[u8; 32]) -> Result<Self, String> {
        let mut r = Rd { b: bytes, at: 0 };
        if r.take(8, "magic")? != KC_BUNDLE_MAGIC {
            return Err("not a K / C bundle (magic)".into());
        }
        let version = r.u32("version")?;
        if version != KC_BUNDLE_VERSION {
            return Err(format!(
                "a K / C bundle of format version {} ({}; this build reads version {}, {})",
                version & 0xffff,
                version_suite(version),
                KC_BUNDLE_VERSION & 0xffff,
                version_suite(KC_BUNDLE_VERSION)
            ));
        }
        let n = r.u32("domain length")? as usize;
        if r.take(n, "domain")? != KC_SHAPE_DOMAIN {
            return Err("a K / C bundle of another key grammar (domain)".into());
        }
        let source = r.d32("source digest")?;
        if source != *want {
            return Err(format!(
                "a K / C bundle made by another build (chain-code stamp {}, this build's {})",
                hex(&source),
                hex(want)
            ));
        }
        let ids = ReleaseIds {
            elf: r.dkey("ELF id")?,
            shape_table: r.d32("shape table id")?,
            rom: r.dkey("ROM id")?,
            macros: r.dkey("macros id")?,
        };
        // `hashed`: an entry's digest is its bytes' (sections (a), (b)); a record's is its key's,
        // and so is a closed items entry's.
        fn section<'b>(r: &mut Rd<'b>, name: &str, hashed: bool) -> Result<Entries<'b>, String> {
            let n = r.u32(name)? as usize;
            // An entry takes at least its digest and its length.
            if n > (r.b.len() - r.at) / (KEY_DIGEST_BYTES + 4) {
                return Err(format!("the K / C bundle is truncated at its {name}"));
            }
            let mut out: Entries<'b> = Vec::with_capacity(n);
            for _ in 0..n {
                let digest = r.dkey(name)?;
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
        }
        let bus_entries = section(&mut r, "bus decisions", true)?;
        let row_entries = section(&mut r, "fixed rows", true)?;
        let record_entries = section(&mut r, "records", false)?;
        let pieces_len = r.u32("piece library length")? as usize;
        let pieces_bytes = r.take(pieces_len, "piece library")?;
        let closed: HashMap<KeyDigest, Vec<u8>> = section(&mut r, "closed items", false)?
            .into_iter()
            .map(|(d, b)| (d, b.to_vec()))
            .collect();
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
            closed,
            file_digest: key_digest(bytes),
        })
    }
}

/// Where a bundle's stamp lies: after the magic, the format version, the domain's length and the
/// domain.
fn stamp_at(bytes: &[u8]) -> Result<std::ops::Range<usize>, String> {
    let mut r = Rd { b: bytes, at: 0 };
    if r.take(8, "magic")? != KC_BUNDLE_MAGIC {
        return Err("not a K / C bundle (magic)".into());
    }
    r.u32("version")?;
    let n = r.u32("domain length")? as usize;
    r.take(n, "domain")?;
    let at = r.at;
    r.d32("source digest")?;
    Ok(at..r.at)
}

/// Tests' release tool: the ids of the ROM and the macros a bundle states ([`ReleaseIds`], after the
/// stamp: the ELF's, the shape table's, the ROM's, the macros') set to `rom` and `macros`.
#[cfg(test)]
pub(crate) fn set_release_files(bytes: &mut [u8], rom: &KeyDigest, macros: &KeyDigest) {
    let rom_at = stamp_at(bytes).expect("a bundle").end + KEY_DIGEST_BYTES + 32;
    let macros_at = rom_at + KEY_DIGEST_BYTES;
    bytes[rom_at..macros_at].copy_from_slice(rom);
    bytes[macros_at..macros_at + KEY_DIGEST_BYTES].copy_from_slice(macros);
}

/// A bundle's name for people: the first 8 bytes of the BLAKE3 of its bytes without the stamp. A
/// release's two bundles differ in the stamp alone ([`same_after_the_stamp`]), so the prover that
/// made a file and the verifier that refuses it print one name, or two when their releases differ.
/// The name identifies, it doesn't authenticate: a verifier key pins the full digest, stamp
/// included ([`super::designb_host::verify::check_kc_pin`]).
fn name_of(bytes: &[u8]) -> Result<String, String> {
    let stamp = stamp_at(bytes)?;
    let mut h = blake3::Hasher::new();
    h.update(&bytes[..stamp.start]).update(&bytes[stamp.end..]);
    Ok(hex(h.finalize().as_bytes())[..16].to_string())
}

/// [`name_of`] the bundle this process read, or why it has none to give. Only printed: nothing is
/// decided by it. The file is read a second time, and only if the name is asked for, so that a
/// verify which refuses nothing doesn't pay a second hash of the bundle.
pub(crate) fn loaded_name() -> Option<&'static str> {
    static NAME: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    NAME.get_or_init(|| {
        let (path, bundle) = release_bundle().ok()??;
        let bytes = std::fs::read(path).ok()?;
        let same = key_digest(&bytes) == bundle.file_digest;
        let name = same.then(|| name_of(&bytes).ok()).flatten();
        Some(name.unwrap_or_else(|| "its file has changed since it was read".into()))
    })
    .as_deref()
}

/// A release has two bundles, one made by the prover's build and one by the verifier's: the stamp
/// covers the cargo features, so each build takes its own alone. Both must say the same, since the
/// prover pages by one what the verifier reads by the other: `prover` equals `verifier` in every
/// byte but the stamp. The error names the first byte that differs.
pub(crate) fn same_after_the_stamp(prover: &[u8], verifier: &[u8]) -> Result<(), String> {
    let (p, v) = (stamp_at(prover)?, stamp_at(verifier)?);
    if prover[p.clone()] == verifier[v.clone()] {
        return Err("both bundles were made by one build: give the prover build's".into());
    }
    let differs = |a: &[u8], b: &[u8], from: usize| -> Option<usize> {
        let common = a.iter().zip(b).position(|(x, y)| x != y);
        common
            .or((a.len() != b.len()).then(|| a.len().min(b.len())))
            .map(|at| from + at)
    };
    let first = differs(&prover[..p.start], &verifier[..v.start], 0)
        .or_else(|| differs(&prover[p.end..], &verifier[v.end..], p.end));
    match first {
        None => Ok(()),
        Some(at) => Err(format!(
            "the prover's bundle ({} bytes) and the verifier's ({} bytes) differ at byte {at}, \
             outside their stamps: they were not made from the same recordings",
            prover.len(),
            verifier.len()
        )),
    }
}

pub(crate) fn hex(d: &[u8]) -> String {
    key_hex(d)
}

/// The pinned bundle's piece library (section (d)): `None` when [`KC_BUNDLE_ENV`] is unset or the
/// bundle carries none (every piece runs its body).
#[cfg(any(test, feature = "canon-tiers"))]
pub(crate) fn release_pieces()
-> Result<Option<&'static super::builder::kc_piece::PieceRelease>, String> {
    Ok(release_bundle()?.and_then(|(_, b)| b.pieces.as_ref()))
}

/// The bundle [`KC_BUNDLE_ENV`] names, read and parsed once a process; `None` when unset.
pub(crate) fn release_bundle() -> Result<Option<&'static (String, KcBundle)>, String> {
    static BUNDLE: std::sync::OnceLock<Result<Option<(String, KcBundle)>, String>> =
        std::sync::OnceLock::new();
    BUNDLE
        .get_or_init(|| match super::bound_files::named(KC_BUNDLE_ENV) {
            Some(path) => {
                let t0 = std::time::Instant::now();
                let read = std::fs::read(&path);
                let path = path.display().to_string();
                let bytes = read.map_err(|e| format!("the design B K / C bundle {path}: {e}"))?;
                let b = KcBundle::parse(&bytes)
                    .map_err(|e| format!("the design B K / C bundle {path}: {e}"))?;
                eprintln!(
                    "DBV KC BUNDLE: {path}: {} bus decisions, {} fixed-row lists, {} records, \
                     piece library {} bytes, closed items of {} macros ({} bytes), digest {}, {} \
                     bytes read and parsed in {:.2} ms",
                    b.buses.len(),
                    b.rows.len(),
                    b.records.len(),
                    b.pieces_len,
                    b.closed.len(),
                    b.closed.values().map(Vec::len).sum::<usize>(),
                    hex(&b.file_digest),
                    bytes.len(),
                    t0.elapsed().as_secs_f64() * 1e3
                );
                Ok(Some((path, b)))
            }
            None => Ok(None),
        })
        .as_ref()
        .map(Option::as_ref)
        .map_err(Clone::clone)
}

/// Whether [`super::designb_host::verify::check_kc_pin`] accepted the bundle against the verifier
/// key (the replay and its shadow arm run only then).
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
    pub(crate) buses: BTreeMap<KeyDigest, Vec<u8>>,
    pub(crate) rows: BTreeMap<KeyDigest, Vec<u8>>,
    /// Each K / C key's record as the generation builds it, by the key's digest.
    pub(crate) records: BTreeMap<KeyDigest, GenRec>,
    /// Section (d)'s release form, when the generation recorded a piece library
    /// ([`set_collected_pieces`]); empty: none.
    pub(crate) pieces: Vec<u8>,
    /// Section (e): the release macros' closed items ([`set_collected_closed`]); empty: none.
    pub(crate) closed: BTreeMap<KeyDigest, Vec<u8>>,
}

/// Hands the generation section (e) (the release macros' closed items, each searched and checked,
/// [`super::designb_host::sched2::kcclose::ClosedLib::shipped_section`]).
#[cfg_attr(not(feature = "canon-tiers"), allow(dead_code))]
pub(crate) fn set_collected_closed(closed: BTreeMap<KeyDigest, Vec<u8>>) -> Result<(), String> {
    COLLECT
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .as_mut()
        .ok_or("the K / C bundle collector is not on")?
        .closed = closed;
    Ok(())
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
    /// Review F1's generation gate: the key's first group as stored (its plan values and its
    /// capture), re-checked against the record the written bundle parses to
    /// ([`check_stored`]).
    pub(crate) stored: Option<Stored>,
}

/// A key's stored group: its plan values (`label`, `fork`, `lanes`) and what capture gave
/// (structure and literal lanes).
#[derive(Clone)]
pub(crate) struct Stored {
    pub(crate) label: u64,
    pub(crate) fork: u64,
    pub(crate) lanes: Vec<(AffId, [u64; 4])>,
    pub(crate) stream: KeyDigest,
    pub(crate) addrs: u64,
    pub(crate) outputs: Vec<(u64, u64)>,
    pub(crate) cap: Vec<u64>,
}

/// Review R-KCREPLAY-RO F1, the generation gate: every record of the bundle as the verifier's
/// loader parsed it from the written bytes must reproduce its key's stored group (the record's
/// structure is the group's, and [`KcRecord::lanes_of`] over the group's plan values gives its
/// captured lanes). `Err` refuses the generation (no bundle is written).
pub(crate) fn check_stored(
    parsed: &KcBundle,
    made: &BTreeMap<KeyDigest, KcRecord>,
    stored: &BTreeMap<KeyDigest, Stored>,
) -> Result<(), String> {
    // Review R-KCREPLAY-RO ruling 2: the parsed records are the generation's own, field for
    // field (a byte place a stored group's values do not exercise is compared too).
    if parsed.records.len() != made.len() {
        return Err(format!(
            "the bundle parses to {} records, the generation made {}",
            parsed.records.len(),
            made.len()
        ));
    }
    for (d, rec) in &parsed.records {
        if made.get(d) != Some(rec) {
            return Err(format!(
                "the bundle's record {} is not the one the generation made",
                &hex(d)[..16]
            ));
        }
    }
    for (d, rec) in &parsed.records {
        let Some(g) = stored.get(d) else {
            return Err(format!(
                "the bundle's record {} has no stored group",
                &hex(d)[..16]
            ));
        };
        if rec.stream != g.stream || rec.addrs != g.addrs || rec.outputs != g.outputs {
            return Err(format!(
                "the bundle's record {} is not its stored group's structure",
                &hex(d)[..16]
            ));
        }
        if rec.lanes_of(g.label, g.fork, &g.lanes)? != g.cap {
            return Err(format!(
                "the bundle's record {} does not give its stored group's lanes",
                &hex(d)[..16]
            ));
        }
    }
    Ok(())
}

/// A slot's label and fork-index byte places (`(pos, i)`: byte `i` at byte `pos`).
pub(crate) type Places = (Vec<(u8, u8)>, Vec<(u8, u8)>);

fn placed(pairs: &[(u8, u8)], x: u64) -> u64 {
    pairs.iter().fold(0u64, |v, &(pos, i)| {
        v.wrapping_add(((x >> (8 * i as u32)) & 0xff) << (8 * pos as u32))
    })
}

/// A stripped run's structure: its stream digest, address count and outputs (own offsets).
pub(crate) type Structure<'a> = (Option<&'a KeyDigest>, u64, &'a [(u64, u64)]);

/// What a key's first group gives the generation: its stripped run's structure (stream digest,
/// address count, outputs), its literal lanes `cap`, its plan values (`label`, `fork`, `lanes`),
/// the label / fork byte places by slot, its literal lanes with every affine source at its
/// marker (`marked`: same structure, the caller checked) and at its second marker (`marked_hi`,
/// [`super::kc_shape::aff_marker_hi`], review F3), and its stream's count of reads no rule names
/// (`undeclared`, review F2: the stream digest's `UNDECLARED` reads).
pub(crate) struct FirstGroup<'a> {
    pub(crate) stream: KeyDigest,
    pub(crate) addrs: u64,
    pub(crate) outputs: &'a [(u64, u64)],
    pub(crate) cap: &'a [u64],
    pub(crate) label: u64,
    pub(crate) fork: u64,
    pub(crate) lanes: &'a [(AffId, [u64; 4])],
    pub(crate) places: BTreeMap<u32, Places>,
    pub(crate) marked: &'a [u64],
    pub(crate) marked_hi: &'a [u64],
    pub(crate) undeclared: u64,
}

/// The Goldilocks modulus.
const P: u128 = 0xffff_ffff_0000_0001;

impl KcRecord {
    /// Review R-KCREPLAY-RO F4: `Err` when a derived lane of [`Self::lanes_of`] could reach `p`
    /// (its u64 sum wrap or leave the canonical range) for some plan value: its constant part,
    /// every placed label / fork byte at `0xff`, and its affine component at `p - 1`, summed
    /// without wrapping, must stay below `p`.
    pub(crate) fn check_no_wrap(&self) -> Result<(), String> {
        for d in &self.derived {
            let placed: u128 = d
                .lab
                .iter()
                .chain(&d.fork)
                .map(|&(pos, _)| 0xffu128 << (8 * pos as u32))
                .sum();
            let top = u128::from(d.k) + placed + if d.aff.is_some() { P - 1 } else { 0 };
            if top >= P {
                return Err(format!(
                    "literal lane {}: its label / fork bytes and affine part can reach p",
                    d.slot
                ));
            }
        }
        Ok(())
    }
}

impl GenRec {
    /// The key's record from its first group: a lane whose marked value differs from its own is
    /// derived from the one affine source whose marker it then equals (less its label / fork
    /// part), and its own value must be that source's (no constant part); a lane that moves with
    /// no source, or with one whose value is not the lane's, gives no record.
    pub(crate) fn derive(f: FirstGroup<'_>) -> Self {
        let stored = Stored {
            label: f.label,
            fork: f.fork,
            lanes: f.lanes.to_vec(),
            stream: f.stream,
            addrs: f.addrs,
            outputs: f.outputs.to_vec(),
            cap: f.cap.to_vec(),
        };
        Self {
            rec: Self::derive_rec(f),
            groups: 1,
            stored: Some(stored),
        }
    }

    fn derive_rec(f: FirstGroup<'_>) -> Result<KcRecord, String> {
        use super::kc_shape::{aff_marker, aff_marker_hi};
        // Review F2: a read no rule names is digested by its absolute address, which the key does
        // not fix; such a group's structure may follow the front's layout.
        if f.undeclared != 0 {
            return Err(format!(
                "its stream has {} reads no rule names (absolute addresses)",
                f.undeclared
            ));
        }
        if f.marked.len() != f.cap.len() || f.marked_hi.len() != f.cap.len() {
            return Err("moving the affine sources changes the literal count".into());
        }
        let mut by_marker: HashMap<u64, (u32, AffId, u8)> = HashMap::new();
        let mut his: std::collections::HashSet<u64> = std::collections::HashSet::new();
        for (a, (id, _)) in f.lanes.iter().enumerate() {
            for c in 0..crate::tables::types::EXT_DEGREE {
                if by_marker
                    .insert(aff_marker(*id, c), (a as u32, *id, c as u8))
                    .is_some()
                    || !his.insert(aff_marker_hi(*id, c))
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
        for (j, ((&v, &m), &mh)) in f.cap.iter().zip(f.marked).zip(f.marked_hi).enumerate() {
            let j = j as u32;
            let aff = if m == v && mh == v {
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
                // Review F3: the second, independent marker run must move it to the same
                // source's second marker.
                if rest(j, mh) != aff_marker_hi(id, c as usize) {
                    return Err(format!(
                        "literal lane {j}: the second marker run does not give its affine source \
                         {a} ({id:?}, component {c})"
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
        // A derived lane's value is this group's own: kept, the record's bytes, which the key pins,
        // would follow the group that happened to come first.
        let mut consts = f.cap.to_vec();
        for d in &derived {
            consts[d.slot as usize] = 0;
        }
        let rec = KcRecord {
            stream: f.stream,
            addrs: f.addrs,
            outputs: f.outputs.to_vec(),
            consts,
            derived,
        };
        // The record reproduces the group it came from.
        if rec.lanes_of(f.label, f.fork, f.lanes)? != f.cap {
            return Err("the record does not reproduce its first group".into());
        }
        rec.check_no_wrap()?;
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

/// The bundle a verifier key pinned in this process ([`KC_PINNED`]), else none. Read by the
/// verifier's walk (`designb_host::verify::walk_schedule`), which puts it in the walk's context
/// (`sched2::Ctx::kc`), and by a refusal's words ([`super::release_files::last_proof_refusal`]).
pub(crate) fn pinned_bundle() -> Option<&'static KcBundle> {
    if KC_PINNED.load(std::sync::atomic::Ordering::SeqCst)
        && let Ok(Some((_, b))) = release_bundle()
    {
        return Some(b);
    }
    None
}

/// The test arm: the verifier's walk compares the replay with capture (shadow) instead of
/// replaying. Set in code by the release gate alone ([`super::kc_release::kc_release_gate`]; the
/// census test `kc_replay_is_verifier_only`); never by the environment. It only adds work: a
/// shadow walk captures every group and refuses a replay that differs.
pub(crate) static KC_SHADOW_ARM: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// The release gate's tally: per record (by key digest) the K / C groups whose replay equalled
/// capture, and the captured groups with no record.
pub(crate) type GateTally = (BTreeMap<KeyDigest, u64>, u64);

/// The release gate's tally while it runs ([`GateTally`]).
pub(crate) static GATE_HITS: std::sync::Mutex<Option<GateTally>> = std::sync::Mutex::new(None);

/// A shadow walk's visits, into the release gate's tally (nothing while no gate runs).
pub(crate) fn gate_hits(hits: &[KeyDigest], uncovered: usize) {
    if let Some((m, u)) = GATE_HITS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .as_mut()
    {
        for d in hits {
            *m.entry(*d).or_default() += 1;
        }
        *u += uncovered as u64;
    }
}

/// What the release gate's walks showed beside the K / C records ([`GATE_HITS`]).
#[derive(Default)]
pub(crate) struct GateWalks {
    /// Groups that have a release macro and didn't fit it: all of them, and those whose structure
    /// differs. Such a group is emitted in full and its proof accepted, so nothing else shows it.
    pub(crate) misfits: [usize; 2],
    /// Templates a walk took from its own derivation because the ROM holds none: a release's ROM is
    /// to hold every one, and such a proof is accepted, so nothing else shows it.
    pub(crate) local: std::collections::BTreeSet<u128>,
    /// Calls stamped, by template digest, of walks whose leaves the full-emission walk gave too.
    pub(crate) stamped: BTreeMap<[u8; 32], u64>,
}

/// [`GateWalks`] while the release gate runs.
pub(crate) static GATE_WALKS: std::sync::Mutex<Option<GateWalks>> = std::sync::Mutex::new(None);

/// Adds to the release gate's [`GATE_WALKS`] (nothing while no gate runs).
pub(crate) fn gate_walk(add: impl FnOnce(&mut GateWalks)) {
    if let Some(w) = GATE_WALKS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .as_mut()
    {
        add(w);
    }
}

impl GateWalks {
    /// How many of the bundle's `templates` (digest, label, whether it holds leaves) some
    /// full-emission walk cross-checked, and by name the ones it never did. A template with
    /// leaves that no walk stamped fails the gate: a verifier would give its calls leaves that
    /// nothing here compared with their body's. One without leaves is never stamped (its calls
    /// run the body), so it is named and fails nothing.
    pub(crate) fn templates_checked(
        &self,
        templates: &[([u8; 32], String, bool)],
    ) -> Result<Vec<String>, String> {
        let never: Vec<_> = templates
            .iter()
            .filter(|(d, _, _)| !self.stamped.contains_key(d))
            .collect();
        let unchecked = never.iter().filter(|(_, _, leaves)| *leaves).count();
        let mut lines = vec![format!(
            "KC RELEASE GATE: {} of {} piece templates stamped at least once under the full \
             emission ({} calls), {} never ({} of them without leaves)",
            templates.len() - never.len(),
            templates.len(),
            self.stamped.values().sum::<u64>(),
            never.len(),
            never.len() - unchecked
        )];
        lines.extend(never.iter().map(|(d, label, leaves)| {
            format!(
                "KC RELEASE GATE: never stamped{}: {label} {}",
                if *leaves { ", with leaves" } else { "" },
                &hex(d)[..16]
            )
        }));
        if unchecked > 0 {
            return Err(format!(
                "{}\nKC RELEASE GATE: FAIL: {unchecked} of {} piece templates hold leaves that no \
                 proof here stamped under the full emission: add proofs that call them, or make \
                 the bundle without them",
                lines.join("\n"),
                templates.len()
            ));
        }
        Ok(lines)
    }

    /// Refuses proof `name` when a walk of it needed a template the ROM does not hold.
    pub(crate) fn every_template_held(&self, name: &str) -> Result<(), String> {
        if self.local.is_empty() {
            return Ok(());
        }
        let ids: Vec<String> = self.local.iter().map(|h| format!("{h:032x}")).collect();
        Err(format!(
            "KC RELEASE GATE: FAIL: {name}: the ROM lacks {} templates, which the walk derived \
             itself: {}",
            ids.len(),
            ids.join(", ")
        ))
    }

    /// Refuses proof `name` when a group of its walks has a release macro it doesn't fit.
    pub(crate) fn every_macro_fits(&self, name: &str) -> Result<(), String> {
        let [all, structure] = self.misfits;
        if all == 0 && structure == 0 {
            return Ok(());
        }
        Err(format!(
            "KC RELEASE GATE: FAIL: {name}: {all} groups that have a release macro don't fit it \
             ({structure} by structure): their records are lost, and they are emitted in full"
        ))
    }
}

/// Review R-KCREPLAY-RO C1, the release gate's verdict: every record of the bundle (`records`)
/// was visited by some proof (`visits`: per proof its name and its per-record equal groups), else
/// `Err` naming the unvisited records. `Ok`: one line per record (its groups and the proofs that
/// cover it, the first three named), then the summary.
pub(crate) fn gate_verdict(
    records: &[KeyDigest],
    visits: &[(String, BTreeMap<KeyDigest, u64>)],
    uncovered: u64,
) -> Result<Vec<String>, String> {
    let mut lines = Vec::new();
    let mut unvisited = Vec::new();
    let mut groups = 0u64;
    for d in records {
        let by: Vec<(&str, u64)> = visits
            .iter()
            .filter_map(|(p, m)| m.get(d).map(|&n| (p.as_str(), n)))
            .collect();
        let n: u64 = by.iter().map(|x| x.1).sum();
        groups += n;
        if by.is_empty() {
            unvisited.push(hex(d)[..16].to_string());
        }
        lines.push(format!(
            "KC RELEASE GATE: record {}: {n} groups equal in {} proofs{}{}",
            &hex(d)[..16],
            by.len(),
            if by.is_empty() { "" } else { ": " },
            by.iter()
                .take(3)
                .map(|(p, n)| format!("{p} ({n})"))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    if let Some(d) = visits
        .iter()
        .flat_map(|(_, m)| m.keys())
        .find(|d| !records.contains(d))
    {
        return Err(format!(
            "KC RELEASE GATE: a visit to record {}, which the bundle does not hold",
            &hex(d)[..16]
        ));
    }
    if !unvisited.is_empty() {
        return Err(format!(
            "{}\nKC RELEASE GATE: FAIL: {} of {} records unvisited by the {} proofs ({}): add \
             proofs that hit them",
            lines.join("\n"),
            unvisited.len(),
            records.len(),
            visits.len(),
            unvisited.join(", ")
        ));
    }
    lines.push(format!(
        "KC RELEASE GATE: PASS: {} of {} records visited by {} proofs, {groups} K / C groups \
         equal on the replay, {uncovered} captured with no record, 0 differences",
        records.len(),
        records.len(),
        visits.len()
    ));
    Ok(lines)
}

/// One bus's decision bytes by digest from this thread's source (a bundle miss is recorded).
pub(crate) fn bus_bytes(digest: &KeyDigest, process: Lookup<'_, Vec<u8>>) -> Option<Arc<Vec<u8>>> {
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
    digest: &KeyDigest,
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
    let mut made = BTreeMap::new();
    for (digest, g) in &c.records {
        match g.finish() {
            Ok(rec) => {
                records.insert(*digest, rec.encode());
                made.insert(*digest, rec);
            }
            Err(why) => eprintln!(
                "KCBUNDLE: key {} ({} groups) gets no record: {why}",
                &hex(digest)[..16],
                g.groups
            ),
        }
    }
    let bytes = write_bundle_with(
        ids,
        &KC_SOURCE_DIGEST,
        &c.buses,
        &c.rows,
        &records,
        &c.pieces,
        &c.closed,
    );
    // The generation's own output passes the loader, and every record it parses to reproduces
    // its key's stored group (review F1's gate).
    let parsed = KcBundle::parse(&bytes)?;
    let stored: BTreeMap<KeyDigest, Stored> = c
        .records
        .iter()
        .filter(|(d, _)| records.contains_key(*d))
        .filter_map(|(d, g)| g.stored.clone().map(|s| (*d, s)))
        .collect();
    if stored.len() != records.len() {
        return Err("a K / C record has no stored group".into());
    }
    check_stored(&parsed, &made, &stored)?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[allow(clippy::type_complexity)]
    fn sample() -> (
        ReleaseIds,
        BTreeMap<KeyDigest, Vec<u8>>,
        BTreeMap<KeyDigest, Vec<u8>>,
    ) {
        let ids = ReleaseIds {
            elf: [1; KEY_DIGEST_BYTES],
            shape_table: [2; 32],
            rom: [3; KEY_DIGEST_BYTES],
            macros: [4; KEY_DIGEST_BYTES],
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
        // The test tool's edit of the ROM's and the macros' ids touches those two alone.
        let mut t = bytes.clone();
        set_release_files(&mut t, &[8; KEY_DIGEST_BYTES], &[9; KEY_DIGEST_BYTES]);
        let mut want = ids;
        (want.rom, want.macros) = ([8; KEY_DIGEST_BYTES], [9; KEY_DIGEST_BYTES]);
        assert_eq!(KcBundle::parse(&t).expect("parses").ids, want);
        assert_eq!(b.rows.len(), rows.len());
        for list in [vec![None, Some(7u64)], vec![Some(1), Some(2), None]] {
            let d = entry_digest(&super::super::whir_block::kc::fixed_rows_bytes(&list));
            assert_eq!(*b.rows[&d], list);
        }
        assert_eq!(b.file_digest, key_digest(&bytes));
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
        // Its last byte before the records' count, the piece library's length and the closed
        // items' count (four bytes each, zero).
        let at = t.len() - 13;
        t[at] ^= 1;
        assert!(refused(&t, "tampered").contains("is not its digest"));
        // A record is keyed by its key's digest, not its bytes': a tampered record that still
        // decodes parses, and the file digest (the version-7 key's pin) is what refuses it.
        let mut t = bytes.clone();
        let at = t.len() - 9;
        t[at] ^= 1;
        let tb = KcBundle::parse(&t).expect("a record's component 0 -> 1 still decodes");
        assert_ne!(tb.file_digest, b.file_digest);
        assert_ne!(
            tb.records[&[7; KEY_DIGEST_BYTES]],
            b.records[&[7; KEY_DIGEST_BYTES]]
        );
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
        // The format before section (e) (closed items), refused by name.
        let mut t = bytes.clone();
        t[8] = 3;
        assert!(refused(&t, "version 3").contains("format version 3"));
        // The suite's tag, byte for byte: format 6, then 160 in the third byte under blake2b-320.
        // The other key suite's bundle (its ids another width) is refused by both suites' names,
        // and so is a tag no suite has.
        let (own, other, words) = if cfg!(feature = "blake2b-320") {
            (
                [6, 0, 0xa0, 0],
                [6, 0, 0, 0],
                "format version 6 (the 128-bit key suite's; this build reads version 6, the \
                 160-bit key suite's)",
            )
        } else {
            (
                [6, 0, 0, 0],
                [6, 0, 0xa0, 0],
                "format version 6 (the 160-bit key suite's; this build reads version 6, the \
                 128-bit key suite's)",
            )
        };
        assert_eq!(bytes[8..12], own);
        let mut t = bytes.clone();
        t[8..12].copy_from_slice(&other);
        let e = refused(&t, "suite");
        assert!(e.contains(words), "{e}");
        t[10] = 0x80;
        assert!(refused(&t, "tag").contains("an unknown key suite's"));
        // Trailing bytes, and a truncation.
        let mut t = bytes.clone();
        t.push(0);
        assert!(refused(&t, "trailing").contains("trailing"));
        assert!(refused(&bytes[..bytes.len() - 1], "truncated").contains("truncated"));
        // Out of order / repeated: the fixed-row section written in reverse, then doubled.
        let head = 8 + 4 + 4 + KC_SHAPE_DOMAIN.len() + 32 + 32 + 3 * KEY_DIGEST_BYTES;
        let mut sec_a = Vec::new();
        sec_a.extend_from_slice(&(buses.len() as u32).to_le_bytes());
        for (d, v) in &buses {
            sec_a.extend_from_slice(d);
            sec_a.extend_from_slice(&(v.len() as u32).to_le_bytes());
            sec_a.extend_from_slice(v);
        }
        let entry = |d: &KeyDigest, v: &Vec<u8>| {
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
        // The last record's last byte (before the piece library's length and the closed items'
        // count).
        let mut tail = bytes.clone();
        let last = tail.len() - 9;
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
            stream: [5; KEY_DIGEST_BYTES],
            addrs: 77,
            outputs: vec![(1, 2), (3, 4)],
            consts: vec![10, 0, 30, 0],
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

    /// ★ Under the 160-bit suite everything the bundle finds an entry by is BLAKE2b-320, 40 bytes,
    /// recomputed here with the hash itself: a group key's digest (section (c)), and the digests by
    /// which the key names its parts, a table's fixed rows (as section (b) stores them) and the
    /// release prologue.
    #[cfg(feature = "blake2b-320")]
    #[test]
    fn a_160_group_keys_digests_are_blake2b_320() {
        use super::super::designb_host::sched2::prologue_digest_of;
        use super::super::whir_block::kc::{fixed_rows_bytes, fixed_rows_digest};
        use digest::Digest;
        let hash = |d: &[u8]| -> [u8; 40] { crypto::hash::blake2b::Blake2b320::digest(d).into() };
        let mut w = super::super::kc_shape::KeyW::new();
        w.u64(7);
        let key = w.finish();
        assert_eq!(key.digest(), hash(key.as_bytes()));
        let rows = [None, Some(7u64)];
        let named = [&b"KCSHAPE2"[..], &fixed_rows_bytes(&rows)].concat();
        assert_eq!(fixed_rows_digest(&rows), hash(&named));
        assert_eq!(entry_digest(&fixed_rows_bytes(&rows)), hash(&named));
        // A program's root is stated by its place alone, a word of the VM's list with its value.
        let vm = super::super::l1_release::release_words()[0];
        let vm: [u64; 4] = vm.map(|x| math::field::element::FieldElement::canonical(&x));
        let mut said = b"KCPROLO2".to_vec();
        let words = [&[2u64, 9, 0, 11, 4][..], &vm].concat();
        said.extend(words.iter().flat_map(|w| w.to_le_bytes()));
        assert_eq!(prologue_digest_of(&[(9, [5, 6, 7, 8]), (11, vm)]), hash(&said));
    }

    fn sample_records() -> BTreeMap<KeyDigest, Vec<u8>> {
        let mut m = BTreeMap::new();
        m.insert([7; KEY_DIGEST_BYTES], sample_record().encode());
        m
    }

    /// A record that stores a value in a derived slot is refused: nothing reads it, so two bundles
    /// of one release could differ there. A plain lane's value is read, so any is kept.
    #[test]
    fn a_value_in_a_derived_slot_is_refused() {
        let rec = sample_record();
        assert_eq!(KcRecord::decode(&rec.encode()), Some(rec.clone()));
        for d in &rec.derived {
            let mut r = rec.clone();
            r.consts[d.slot as usize] = 1;
            assert_eq!(KcRecord::decode(&r.encode()), None, "slot {}", d.slot);
        }
        let mut r = rec.clone();
        r.consts[0] += 1;
        assert_eq!(KcRecord::decode(&r.encode()), Some(r));
    }

    /// The generation's record: label / fork byte places, the affine source located by its marker
    /// (two sources of equal value told apart), a constant kept; the record's lanes reproduce
    /// every group's, in and out of sample; a lane that moves to no source, a lane with a
    /// constant part on its source, a later group off the record: no record.
    #[test]
    fn kc_genrec_derives_and_narrows() {
        use super::super::kc_shape::{aff_marker, aff_marker_hi};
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
        let mut marked_hi = cap0.clone();
        marked_hi[2] = aff_marker_hi(id(1), 0);
        let first_with = |marked: &[u64], marked_hi: &[u64], undeclared: u64| {
            GenRec::derive(FirstGroup {
                stream: [1; KEY_DIGEST_BYTES],
                addrs: 9,
                outputs: &none,
                cap: &cap0,
                label: 3,
                fork: 2,
                lanes: &lanes0,
                places: places.clone(),
                marked,
                marked_hi,
                undeclared,
            })
        };
        let first = |marked: &[u64]| first_with(marked, &marked_hi, 0);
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
        g.narrow(
            (Some(&[1; KEY_DIGEST_BYTES]), 9, &none),
            &cap1,
            7,
            4,
            &lanes1,
        );
        let rec = g.finish().expect("still a record");
        for (cap, label, fork, lanes) in [(&cap0, 3, 2, &lanes0), (&cap1, 7, 4, &lanes1)] {
            assert_eq!(&rec.lanes_of(label, fork, lanes).unwrap(), cap);
        }
        let (cap2, lanes2) = group(1, 1, 5, 6);
        assert_eq!(rec.lanes_of(1, 1, &lanes2).unwrap(), cap2, "out of sample");
        // Whichever group of the key comes first, the record is the same bytes.
        let (mut marked1, mut hi1) = (cap1.clone(), cap1.clone());
        (marked1[2], hi1[2]) = (aff_marker(id(1), 0), aff_marker_hi(id(1), 0));
        let other = GenRec::derive(FirstGroup {
            stream: [1; KEY_DIGEST_BYTES],
            addrs: 9,
            outputs: &none,
            cap: &cap1,
            label: 7,
            fork: 4,
            lanes: &lanes1,
            places: places.clone(),
            marked: &marked1,
            marked_hi: &hi1,
            undeclared: 0,
        });
        assert_eq!(other.finish().expect("a record").encode(), rec.encode());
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
        g.narrow(
            (Some(&[1; KEY_DIGEST_BYTES]), 9, &none),
            &bad,
            7,
            4,
            &lanes1,
        );
        assert!(g.finish().unwrap_err().contains("not its record's"));
        // A later group of another structure.
        let mut h = first(&marked);
        h.narrow(
            (Some(&[2; KEY_DIGEST_BYTES]), 9, &none),
            &cap1,
            7,
            4,
            &lanes1,
        );
        assert!(h.finish().unwrap_err().contains("structure"));
        // Review F2: a stream with a read no rule names (an absolute address) gets no record.
        assert!(
            first_with(&marked, &marked_hi, 1)
                .finish()
                .unwrap_err()
                .contains("no rule names")
        );
        // Review F3: the second marker run must move lane 2 to the same source's second marker
        // (here to source 0's).
        let mut hi_off = marked_hi.clone();
        hi_off[2] = aff_marker_hi(id(0), 0);
        assert!(
            first_with(&marked, &hi_off, 0)
                .finish()
                .unwrap_err()
                .contains("second marker run")
        );
    }

    /// Review R-KCREPLAY-RO F3 (the reviewer's probe, kept): a literal an adapter computes from a
    /// bus value by a non-injective function that agrees on the real value and on the low marker
    /// (here: whether the value is a wrapped negative, at or above 2^63). With one marker run
    /// (the second run given the same low-marker lanes) the derivation takes the lane as a
    /// constant and `lanes_of` would stamp 0 where the adapter gives 1: the gap. With the second,
    /// independent run (markers in [2^63, p)) the lane moves to no source and the key gets no
    /// record.
    #[test]
    fn review_marker_probe_misses_a_non_injective_lane() {
        use super::super::kc_shape::{aff_marker, aff_marker_hi};
        let id = AffId {
            set: 0,
            table: 0,
            interaction: 0,
            component: 0,
            part: 1,
        };
        let adapter = |src: u64| u64::from(src >= 1 << 63);
        let real = 5u64;
        let lanes = vec![(id, [real, 0, 0, 0])];
        let cap = vec![adapter(real)];
        let marked = vec![adapter(aff_marker(id, 0))];
        let marked_hi = vec![adapter(aff_marker_hi(id, 0))];
        let none: Vec<(u64, u64)> = Vec::new();
        let derive = |marked_hi: &[u64]| {
            GenRec::derive(FirstGroup {
                stream: [1; KEY_DIGEST_BYTES],
                addrs: 1,
                outputs: &none,
                cap: &cap,
                label: 0,
                fork: 0,
                lanes: &lanes,
                places: BTreeMap::new(),
                marked: &marked,
                marked_hi,
                undeclared: 0,
            })
            .finish()
        };
        // The gap with one marker set.
        let rec = derive(&marked).expect("one marker run takes the lane as a constant");
        assert!(rec.derived.is_empty());
        let p_minus_1 = 0xffff_ffff_0000_0000u64;
        let other = vec![(id, [p_minus_1, 0, 0, 0])];
        assert_ne!(
            rec.lanes_of(0, 0, &other).unwrap(),
            vec![adapter(p_minus_1)]
        );
        // Closed by the second marker run.
        assert!(aff_marker_hi(id, 0) >= 1 << 63 && u128::from(aff_marker_hi(id, 0)) < P);
        assert!(derive(&marked_hi).unwrap_err().contains("no one source"));
    }

    /// Review R-KCREPLAY-RO F4: a derived lane whose constant part plus its placed label / fork
    /// bytes (each at 0xff) and affine part (at p - 1) can reach p is refused at generation.
    #[test]
    fn kc_record_refuses_a_lane_that_can_wrap() {
        let rec = sample_record();
        rec.check_no_wrap()
            .expect("the sample's lanes stay below p");
        let mut r = rec.clone();
        r.derived[0].k = (P - 1 - 0xff - 0xff00 - (0xff << 32)) as u64;
        r.check_no_wrap().expect("at p - 1 exactly");
        r.derived[0].k += 1;
        assert!(r.check_no_wrap().unwrap_err().contains("can reach p"));
        // A placed byte on an affine lane can carry it past p.
        let mut r = rec.clone();
        r.derived[1].lab = vec![(0, 0)];
        assert!(r.check_no_wrap().unwrap_err().contains("can reach p"));
    }

    /// A record whose lanes could leave the field is refused when the bundle is read, not only
    /// when it is made: a literal lane's constant at the modulus, and a derived lane that can
    /// reach it.
    #[test]
    fn kc_record_decode_refuses_lanes_that_leave_the_field() {
        let rec = sample_record();
        assert_eq!(KcRecord::decode(&rec.encode()), Some(rec.clone()));
        let plain = (0..rec.consts.len())
            .find(|&i| rec.derived.iter().all(|d| d.slot as usize != i))
            .expect("a lane with no derived part");
        let mut r = rec.clone();
        r.consts[plain] = (P - 1) as u64;
        assert_eq!(KcRecord::decode(&r.encode()), Some(r.clone()));
        r.consts[plain] = P as u64;
        assert_eq!(KcRecord::decode(&r.encode()), None, "a constant at p");
        let mut r = rec.clone();
        r.derived[0].k = (P - 1 - 0xff - 0xff00 - (0xff << 32)) as u64;
        assert_eq!(KcRecord::decode(&r.encode()), Some(r.clone()), "at p - 1");
        r.derived[0].k += 1;
        assert!(r.check_no_wrap().is_err());
        assert_eq!(
            KcRecord::decode(&r.encode()),
            None,
            "a lane that can reach p"
        );
    }

    /// Review R-KCREPLAY-RO F1's generation gate: the record the written bundle parses to must
    /// reproduce its key's stored group (structure and lanes), else the generation is refused.
    #[test]
    fn kc_generation_gate_checks_the_parsed_bundle() {
        let (ids, buses, rows) = sample();
        let rec = sample_record();
        let id = rec.derived[1].aff.unwrap().1;
        let lanes = vec![(AffId { part: 4, ..id }, [0; 4]), (id, [9_000, 1, 2, 3])];
        let stored = Stored {
            label: 0x0302,
            fork: 6,
            lanes: lanes.clone(),
            stream: rec.stream,
            addrs: rec.addrs,
            outputs: rec.outputs.clone(),
            cap: rec.lanes_of(0x0302, 6, &lanes).unwrap(),
        };
        let mut st = BTreeMap::new();
        st.insert([7; KEY_DIGEST_BYTES], stored.clone());
        let parsed = |r: &KcRecord| {
            let mut m = BTreeMap::new();
            m.insert([7; KEY_DIGEST_BYTES], r.encode());
            KcBundle::parse(&write_bundle(
                &ids,
                &KC_SOURCE_DIGEST,
                &buses,
                &rows,
                &m,
                &[],
            ))
            .unwrap()
        };
        let made = |r: &KcRecord| BTreeMap::from([([7; KEY_DIGEST_BYTES], r.clone())]);
        check_stored(&parsed(&rec), &made(&rec), &st).expect("the honest record");
        let mut r = rec.clone();
        r.consts[0] += 1;
        assert!(
            check_stored(&parsed(&r), &made(&r), &st)
                .unwrap_err()
                .contains("lanes")
        );
        let mut r = rec.clone();
        r.addrs += 1;
        assert!(
            check_stored(&parsed(&r), &made(&r), &st)
                .unwrap_err()
                .contains("structure")
        );
        assert!(
            check_stored(&parsed(&rec), &made(&rec), &BTreeMap::new())
                .unwrap_err()
                .contains("no stored group")
        );
        // Ruling 2: a parsed record that is not the made one is refused even where the stored
        // group's values agree with it (a label byte place at a byte the stored label has zero).
        let mut r = rec.clone();
        r.derived[0].lab.push((7, 7));
        assert_eq!(
            r.lanes_of(0x0302, 6, &lanes).unwrap(),
            stored.cap,
            "the stored group does not see it"
        );
        assert!(
            check_stored(&parsed(&r), &made(&rec), &st)
                .unwrap_err()
                .contains("not the one the generation made")
        );
        assert!(
            check_stored(&parsed(&rec), &BTreeMap::new(), &st)
                .unwrap_err()
                .contains("the generation made 0")
        );
    }

    /// A proof with a group that has a release macro and doesn't fit it fails the release gate, by
    /// either count; one with none passes.
    #[test]
    fn a_group_off_its_release_macro_fails_the_gate() {
        use super::GateWalks;
        let walks = |misfits| GateWalks {
            misfits,
            ..Default::default()
        };
        assert_eq!(walks([0, 0]).every_macro_fits("p"), Ok(()));
        for misfits in [[1, 0], [0, 1], [8, 8]] {
            let e = walks(misfits).every_macro_fits("p").unwrap_err();
            assert!(e.contains("p: ") && e.contains("don't fit it"), "{e}");
        }
    }

    /// A proof that needed a template the ROM lacks fails the release gate, which names it.
    #[test]
    fn a_template_the_rom_lacks_fails_the_gate() {
        let mut w = super::GateWalks::default();
        assert_eq!(w.every_template_held("p"), Ok(()));
        w.local.extend([0xb, 0xa]);
        let e = w.every_template_held("p").unwrap_err();
        assert!(e.contains("FAIL: p: the ROM lacks 2 templates"), "{e}");
        assert!(e.contains(&format!("{:032x}, {:032x}", 0xa, 0xb)), "{e}");
    }

    /// The release gate counts the templates a full emission cross-checked and names the others.
    /// One that holds leaves and was never stamped fails it; one without leaves does not.
    #[test]
    fn the_gate_fails_on_a_template_with_leaves_it_never_stamped() {
        use super::GateWalks;
        let t = |d: u8, label: &str, leaves: bool| ([d; 32], label.to_string(), leaves);
        let all = [t(1, "one", true), t(2, "two", false)];
        let mut w = GateWalks::default();
        w.stamped.insert([1; 32], 3);
        // The one never stamped holds no leaves: named, and the gate goes on.
        let lines = w
            .templates_checked(&all)
            .expect("only a leafless one is left");
        assert!(lines[0].contains("1 of 2 piece templates") && lines[0].contains("(3 calls), 1"));
        assert_eq!(lines.len(), 2);
        assert!(lines[1].ends_with("never stamped: two 0202020202020202"));
        // The same one with leaves: the gate fails, and still names it.
        let with_leaves = [t(1, "one", true), t(2, "two", true)];
        let why = w.templates_checked(&with_leaves).unwrap_err();
        assert!(
            why.contains("never stamped, with leaves: two 0202020202020202")
                && why.contains("FAIL: 1 of 2 piece templates hold leaves"),
            "{why}"
        );
        // Nothing stamped at all (a gate whose walks called no piece): every template with leaves.
        let why = GateWalks::default().templates_checked(&all).unwrap_err();
        assert!(why.contains("FAIL: 1 of 2"), "{why}");
        w.stamped.insert([2; 32], 1);
        assert_eq!(w.templates_checked(&with_leaves).map(|l| l.len()), Ok(1));
    }

    /// Review R-KCREPLAY-RO F1: the bundle's source digest is this build's chain-code stamp, whose
    /// closure covers inputs outside `lfm` (the stark crate's commit label, the slot plan, the
    /// lock file); a change to one of them (simulated: one byte of the stark crate's file in the
    /// stamp's own rule) gives another stamp, and a bundle made under it is refused.
    /// Two builds' bundles of one release differ in the stamp alone. One other byte on either side
    /// of it, a longer file and the same build's bundle twice are each refused.
    /// They also have one name ([`name_of`]), and a bundle with other bytes has another.
    #[test]
    fn two_builds_bundles_of_a_release_differ_in_the_stamp_alone() {
        let bundle = |domain: &[u8], stamp: u8, rest: &[u8]| {
            let mut b = KC_BUNDLE_MAGIC.to_vec();
            b.extend_from_slice(&KC_BUNDLE_VERSION.to_le_bytes());
            b.extend_from_slice(&(domain.len() as u32).to_le_bytes());
            b.extend_from_slice(domain);
            b.extend_from_slice(&[stamp; 32]);
            b.extend_from_slice(rest);
            b
        };
        let verifier = bundle(b"domain", 1, b"records");
        same_after_the_stamp(&bundle(b"domain", 2, b"records"), &verifier).expect("the same");
        let name = |b: &[u8]| name_of(b).expect("a name");
        assert_eq!(name(&bundle(b"domain", 2, b"records")), name(&verifier));
        assert_ne!(name(&bundle(b"domain", 2, b"recorde")), name(&verifier));
        assert_eq!(name(&verifier).len(), 16);
        name_of(b"not a bundle").expect_err("no stamp");
        for (prover, why) in [
            (bundle(b"domain", 1, b"records"), "one build"),
            (bundle(b"domain", 2, b"recordz"), "differ at byte"),
            (bundle(b"domain", 2, b"records+"), "differ at byte"),
            (bundle(b"domaiN", 2, b"records"), "differ at byte"),
            (b"not a bundle at all".to_vec(), "magic"),
        ] {
            let e = same_after_the_stamp(&prover, &verifier).unwrap_err();
            assert!(e.contains(why), "{e}");
        }
    }

    #[test]
    fn kc_bundle_is_bound_to_the_chain_code() {
        use crate::chain_code::{chain_crates, chain_digest, chain_files, read_all};
        assert_eq!(KC_SOURCE_DIGEST, super::super::l1_key::chain_code());
        let manifest = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let ws = manifest.parent().unwrap().to_path_buf();
        let crates = chain_crates(&manifest, &[ws.join("bin/cli")]).unwrap();
        let files = chain_files(&ws, &crates).unwrap();
        for f in [
            "crypto/stark/src/multilinear_block.rs",
            "prover/src/block_whir/slot_plan.rs",
            "prover/src/lfm/whir_bus.rs",
            "prover/src/lfm/sched2.rs",
            "prover/kc-body/src/lib.rs",
            "prover/build.rs",
            "prover/chain_code.rs",
            "Cargo.lock",
            "rust-toolchain.toml",
        ] {
            assert!(files.iter().any(|(r, _)| r == f), "{f} is in the stamp");
        }
        let mut bytes = read_all(&files).unwrap();
        let features: Vec<String> = env!("LAMBDA_VM_CHAIN_CODE_FEATURES")
            .split(',')
            .filter(|f| !f.is_empty())
            .map(str::to_string)
            .collect();
        let here = chain_digest(&bytes, &features);
        let at = bytes
            .iter()
            .position(|(r, _)| r == "crypto/stark/src/multilinear_block.rs")
            .unwrap();
        bytes[at].1.push(b' ');
        let moved = chain_digest(&bytes, &features);
        assert_ne!(here, moved);
        let (ids, buses, rows) = sample();
        let made = write_bundle(&ids, &moved, &buses, &rows, &sample_records(), &[]);
        assert!(
            KcBundle::parse_for(&made, &here)
                .err()
                .expect("refused")
                .contains("another build")
        );
        KcBundle::parse_for(&made, &moved).expect("its own build's");
        // Another feature set, another stamp.
        let mut more = features.clone();
        more.push("CUDA".into());
        assert_ne!(here, chain_digest(&read_all(&files).unwrap(), &more));
    }

    /// The last argument of the call `text` starts with, its whole argument list read: up to the
    /// parenthesis that closes the call's own, split at the commas outside every inner bracket.
    /// `None`: no such list, or one with a quote or a comment, whose brackets this does not tell
    /// apart.
    fn last_argument(text: &str) -> Option<&str> {
        let open = text.find('(')?;
        let (mut depth, mut from, mut last) = (0usize, open + 1, None);
        for (i, c) in text[open..].char_indices().map(|(i, c)| (open + i, c)) {
            match c {
                '(' | '[' | '{' => depth += 1,
                ')' | ']' | '}' => depth -= 1,
                '"' | '\'' | '/' => return None,
                _ => {}
            }
            if depth == 0 || (depth == 1 && c == ',') {
                let arg = text[from..i].trim();
                // A comma after the last argument adds none.
                if !arg.is_empty() {
                    last = Some(arg);
                }
                from = i + 1;
            }
            if depth == 0 {
                return last;
            }
        }
        None
    }

    /// The census below reads a call's whole argument list: a pin passed inside a nested call, or
    /// after one whose own list ends in `None`, is not taken for no pin.
    #[test]
    fn a_pin_in_a_nested_call_is_not_taken_for_none() {
        for none in [
            "f(a, b, None)?;",
            "f(\n    g(a, Some(p)),\n    None,\n)",
            "f(None)",
        ] {
            assert_eq!(last_argument(none), Some("None"), "{none}");
        }
        for pin in [
            "f(a, of(b, None), rom, Some(pin));",
            "f(a, rom, pin_or(p, None));",
            "f(a, rom, Some(pin(b, None)))",
        ] {
            assert_ne!(last_argument(pin), Some("None"), "{pin}");
            // (The slice to the first closing parenthesis ends the same way as a call with none.)
            let first = &pin[..pin.find(')').unwrap()];
            assert!(first.ends_with(", None"), "{pin}");
        }
        assert_eq!(last_argument("f(a, [b, None], pin,)"), Some("pin"));
        for unread in ["f(a, None", "f(a /* ) */, None)", "f(\")\", None)"] {
            assert_eq!(last_argument(unread), None, "{unread}");
        }
    }

    /// Review R-KCREPLAY-RO F5: the K / C replay is verifier-only. `kc_replay` refuses unless a
    /// verifier key pinned the bundle (`KC_PINNED`); the flag is set in one place,
    /// `check_kc_pin`, whose only callers are the verify entries (the one-card compression verify
    /// and the two-card range check); and `kc_replay` is called only from the verifier's walk
    /// (`sched2.rs`). A source census over `prover/src` (the needles are split so this test
    /// does not count itself).
    #[test]
    fn kc_replay_is_verifier_only() {
        fn walk(d: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
            for e in std::fs::read_dir(d).unwrap() {
                let p = e.unwrap().path();
                if p.is_dir() {
                    walk(&p, out);
                } else if p.extension().is_some_and(|x| x == "rs") {
                    out.push(p);
                }
            }
        }
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut files = Vec::new();
        walk(&root, &mut files);
        // (file, enclosing fn) of every line holding `needle`, definitions left out.
        let sites = |needle: &str, def: &str| -> Vec<(String, String)> {
            let mut v = Vec::new();
            for f in &files {
                let text = std::fs::read_to_string(f).unwrap();
                let lines: Vec<&str> = text.lines().collect();
                for (i, l) in lines.iter().enumerate() {
                    if !l.contains(needle) || l.contains(def) || l.trim_start().starts_with("//") {
                        continue;
                    }
                    let func = lines[..i]
                        .iter()
                        .rev()
                        .find_map(|x| {
                            let at = x.find("fn ")?;
                            let name = &x[at + 3..];
                            Some(name[..name.find(['(', '<'])?].to_string())
                        })
                        .unwrap_or_default();
                    let rel = f
                        .strip_prefix(&root)
                        .unwrap()
                        .to_string_lossy()
                        .into_owned();
                    v.push((rel, func));
                }
            }
            v.sort();
            v
        };
        let store = sites(concat!("KC_PINNED", ".store("), concat!("fn ", "x"));
        assert_eq!(
            store,
            vec![("lfm/designb_host/verify.rs".into(), "check_kc_pin".into())]
        );
        let pin = sites(concat!("check_kc_pin", "("), concat!("fn ", "check_kc_pin"));
        assert_eq!(
            pin,
            vec![
                (
                    "lfm/cluster_levels.rs".into(),
                    "check_range_compression".into()
                ),
                (
                    "lfm/levels.rs".into(),
                    "verify_blake3_block_compression_using".into()
                ),
            ]
        );
        let replay = sites(concat!("kc_replay", "("), concat!("fn ", "kc_replay"));
        // The second is a second pass's comparison: it gives back words alone, never a record.
        assert!(
            ["walk_parts", "replay_misfit"].iter().all(|by| replay
                .iter()
                .any(|(f, func)| f == "lfm/sched2.rs" && func == by))
                && replay.iter().all(|(f, func)| f == "lfm/sched2.rs"
                    && ["walk_parts", "replay_misfit"].contains(&func.as_str())),
            "{replay:?}"
        );
        let compares = sites(
            concat!("replay_misfit", "("),
            concat!("fn ", "replay_misfit"),
        );
        assert_eq!(
            compares,
            vec![("lfm/sched2.rs".to_string(), "walk_parts".to_string())]
        );
        // Review R-KCREPLAY-RO C2: the replay's bundle travels in the walk's context
        // (`sched2::Ctx::kc`), which only the verifier's walk fills: the mode is made in one place,
        // `walk_on` (called by `walk_schedule` alone), and a bundle-carrying mode is built only by
        // `KcWalk::of`.
        let of = sites(concat!("KcWalk", "::of("), concat!("fn ", "x"));
        assert_eq!(
            of,
            vec![("lfm/designb_host/verify.rs".into(), "walk_on".into())]
        );
        let on = sites(concat!("walk_on", "("), concat!("fn ", "walk_on"));
        assert_eq!(
            on,
            vec![("lfm/designb_host/verify.rs".into(), "walk_schedule".into())]
        );
        // ... and `walk_schedule` makes a bundle-carrying mode only with the verify entry's pin
        // (`KcPin`, made by `check_kc_pin` alone, whose callers are the two verify entries
        // above), which the entry passes down (`verify_levels_with_points` / the range check ->
        // `keyed_shape` -> `level1_schedule` -> `walk_schedule`). The lean_plan example's key
        // rows diagnostic walks without one, so it never replays, whatever a verify earlier in
        // the same process pinned.
        let made = sites(
            concat!("KcPin", "(Pass::First, "),
            concat!("struct ", "KcPin"),
        );
        assert_eq!(
            made,
            vec![("lfm/designb_host/verify.rs".into(), "check_kc_pin".into())]
        );
        // A second pass's pin comes from a first pass's alone, asked for in one place; its walk is
        // made from the first pass's mode, and there alone.
        for (needle, at) in [
            (
                concat!("Self", "(Pass::Second, "),
                ("lfm/designb_host/verify.rs", "second_pass_unless"),
            ),
            (
                concat!(".second_pass_unless", "(arm, super::full_check())"),
                ("lfm/designb_host/verify.rs", "second_pass"),
            ),
            (
                concat!("KcPin", "::second_pass"),
                ("lfm/levels.rs", "with_second_pass"),
            ),
            (
                concat!(".emitting_all", "("),
                ("lfm/designb_host/verify.rs", "walk_on"),
            ),
        ] {
            let found = sites(needle, concat!("fn ", "x"));
            assert_eq!(
                found,
                vec![(at.0.to_string(), at.1.to_string())],
                "{needle}"
            );
        }
        // The two verify entries, one card's and two cards', alone make passes.
        let passes = sites(
            concat!("with_second_pass", "(kc"),
            concat!("fn ", "with_second_pass"),
        );
        assert_eq!(passes, pin);
        let callers = |f: &str| sites(&format!("{f}("), &format!("fn {f}"));
        let pairs = |v: &[(&str, &str)]| -> Vec<(String, String)> {
            v.iter()
                .map(|(a, b)| (a.to_string(), b.to_string()))
                .collect()
        };
        assert_eq!(
            callers("walk_schedule"),
            pairs(&[("lfm/designb_host/verify.rs", "level1_schedule")])
        );
        assert_eq!(
            callers("level1_schedule"),
            pairs(&[
                // A test's walk, with no pin.
                (
                    "lfm/designb_host/verify.rs",
                    "a_macro_record_takes_no_body_of_the_programs_own"
                ),
                ("lfm/lean_plan.rs", "compare_key_rows"),
                ("lfm/levels.rs", "keyed_shape"),
                // A test-only harness, held to no pin below.
                ("lfm/sched2_fpwexp.rs", "hybrid"),
            ])
        );
        assert_eq!(
            callers("keyed_shape"),
            pairs(&[
                ("lfm/cluster_levels.rs", "check_range_compression"),
                ("lfm/levels.rs", "level1_shape"),
            ])
        );
        // The two diagnostics' walks pass no pin, at every call.
        for f in ["lfm/lean_plan.rs", "lfm/sched2_fpwexp.rs"] {
            let text = std::fs::read_to_string(root.join(f)).unwrap();
            let calls: Vec<usize> = text
                .match_indices(concat!("level1_schedule", "("))
                .map(|(at, _)| at)
                .collect();
            assert!(!calls.is_empty(), "{f}");
            for at in calls {
                assert_eq!(
                    last_argument(&text[at..]),
                    Some("None"),
                    "the walk of {f} must pass no K / C pin"
                );
            }
        }
        for (v, by) in [
            (
                concat!("Self", "::Replay("),
                &["of", "bundle", "emitting_all"][..],
            ),
            (concat!("Self", "::Shadow("), &["of", "bundle"][..]),
            (
                concat!("Self", "::Emitted("),
                &["emitting_all", "bundle"][..],
            ),
        ] {
            let made = sites(v, concat!("fn ", "x"));
            assert!(!made.is_empty());
            assert!(
                made.iter()
                    .all(|(f, func)| f == "lfm/sched2.rs" && by.contains(&func.as_str())),
                "{v}: {made:?}"
            );
        }
        for (v, allowed) in [
            (
                concat!("KcWalk", "::Replay("),
                &[
                    ("lfm/sched2.rs", "walk_parts"),
                    ("lfm/designb_host/verify.rs", "walk_on"),
                ][..],
            ),
            (
                concat!("KcWalk", "::Shadow("),
                &[("lfm/designb_host/verify.rs", "walk_on")][..],
            ),
            (
                concat!("KcWalk", "::Emitted("),
                &[
                    ("lfm/sched2.rs", "record_group"),
                    ("lfm/sched2.rs", "schedule_entries"),
                    ("lfm/sched2.rs", "walk_parts"),
                    ("lfm/designb_host/verify.rs", "walk_on"),
                ][..],
            ),
        ] {
            for (f, func) in sites(v, concat!("fn ", "x")) {
                assert!(
                    allowed.contains(&(f.as_str(), func.as_str())),
                    "{v} (a pattern only) at {f} {func}"
                );
            }
        }
        // The test arm is set in code by the release gate alone.
        let arm = sites(concat!("KC_SHADOW_ARM", ".store("), concat!("fn ", "x"));
        assert_eq!(
            arm,
            vec![("lfm/kc_release.rs".into(), "kc_release_gate".into())]
        );
        // Who walks: the non-test callers of `walk_parts` and of the verifier's entry walk. A
        // test site is in a test-only file or below its file's `mod tests {`.
        let non_test = |needle: &str, def: &str| -> std::collections::BTreeSet<(String, String)> {
            let test_only = ["lfm/sched2_desc.rs", "lfm/sched2_kcreplay.rs"];
            let mut v = std::collections::BTreeSet::new();
            for f in &files {
                let rel = f
                    .strip_prefix(&root)
                    .unwrap()
                    .to_string_lossy()
                    .into_owned();
                if test_only.contains(&rel.as_str()) {
                    continue;
                }
                let text = std::fs::read_to_string(f).unwrap();
                let lines: Vec<&str> = text.lines().collect();
                let tests_at = lines
                    .iter()
                    .position(|l| matches!(l.trim_end(), "mod tests {" | "pub(crate) mod tests {"))
                    .unwrap_or(lines.len());
                for (i, l) in lines[..tests_at].iter().enumerate() {
                    if !l.contains(needle) || l.contains(def) || l.trim_start().starts_with("//") {
                        continue;
                    }
                    let func = lines[..i]
                        .iter()
                        .rev()
                        .find_map(|x| {
                            let at = x.find("fn ")?;
                            let name = &x[at + 3..];
                            Some(name[..name.find(['(', '<'])?].to_string())
                        })
                        .unwrap_or_default();
                    v.insert((rel.clone(), func));
                }
            }
            v
        };
        let walkers = non_test(concat!("walk_parts", "("), concat!("fn ", "walk_parts"));
        assert_eq!(
            walkers.into_iter().collect::<Vec<_>>(),
            vec![
                ("lfm/sched2.rs".to_string(), "schedule_entries".to_string()),
                ("lfm/sched2.rs".to_string(), "walk_emitting_all".to_string()),
                ("lfm/sched2_prec.rs".to_string(), "closed_walk".to_string()),
                (
                    "lfm/sched2_testkit.rs".to_string(),
                    "schedule_of_v2_of".to_string(),
                ),
                (
                    "lfm/sched2_testkit.rs".to_string(),
                    "schedule_plan".to_string(),
                ),
            ]
        );
        // The walk with every group emitted, of the full check and of a second pass, takes no record,
        // replay or stamp, and is refused if it did.
        let text = std::fs::read_to_string(root.join("lfm/sched2.rs")).unwrap();
        let body = |name: &str| {
            let at = text.find(&format!("fn {name}(")).unwrap();
            &text[at..at + text[at..].find("\n}\n").unwrap()]
        };
        let all = body("walk_emitting_all");
        for x in ["disk: Disk::None,", "capture: false,", "memo: &memo,"] {
            assert!(all.contains(x), "{x}");
        }
        assert_eq!(all.matches(concat!("walk_parts", "(")).count(), 1);
        assert!(all.contains(concat!("walk_parts", "(&full, ")));
        assert!(all.contains("nothing_taken(st, calls, 0)?;"));
        assert_eq!(
            non_test(
                concat!("walk_emitting_all", "("),
                concat!("fn ", "walk_emitting_all")
            )
            .into_iter()
            .collect::<Vec<_>>(),
            ["full_emission", "schedule_entries"]
                .map(|f| ("lfm/sched2.rs".to_string(), f.to_string()))
        );
        assert!(
            body("full_emission").contains(concat!("walk_emitting_all", "(ctx, KcWalk::Off, "))
        );
        // The release's recording walks on a context of its own, with no bundle.
        let text = std::fs::read_to_string(root.join("lfm/sched2_prec.rs")).unwrap();
        let at = text.find(concat!("fn ", "closed_walk(")).unwrap();
        let body = &text[at..at + text[at..].find("\n}\n").unwrap()];
        let walk = &body[body.find("let walk = Ctx {").unwrap()..];
        let own = &walk[..walk.find("};").unwrap()];
        assert!(own.contains("kc: super::KcWalk::Off,") && !own.contains(".."));
        assert_eq!(body.matches(concat!("walk_parts", "(")).count(), 1);
        assert!(body.contains(concat!("walk_parts", "(&walk, ")));
        let entries = non_test(
            concat!("schedule_entries", "("),
            concat!("fn ", "schedule_entries"),
        );
        assert_eq!(
            entries.into_iter().collect::<Vec<_>>(),
            ["derived_bodies", "walk_on"]
                .map(|f| ("lfm/designb_host/verify.rs".to_string(), f.to_string()))
        );
        // The walk that derives a program's own bodies takes no record, no replay and no ROM, and
        // asks for no release file.
        let text = std::fs::read_to_string(root.join("lfm/designb_host/verify.rs")).unwrap();
        let at = text.find(concat!("fn ", "derived_bodies(")).unwrap();
        let body = &text[at..at + text[at..].find("\n}\n").unwrap()];
        for x in [
            "disk: sched2::Disk::None,",
            "capture: false,",
            "kc: sched2::KcWalk::Apart,",
            "let (rom, dmap, memo, scratch) = Default::default();",
        ] {
            assert!(body.contains(x), "{x}");
        }
    }

    /// The verifier walk's mode: a pinned bundle replays by default and shadows only under the
    /// release gate's arm; no bundle, no replay. The release gate passes only when every record is
    /// visited, and names an unvisited one.
    #[test]
    fn kc_replay_is_the_default_and_the_gate_visits_every_record() {
        use super::super::designb_host::sched2::KcWalk;
        let (ids, buses, rows) = sample();
        let b: &'static KcBundle = Box::leak(Box::new(
            KcBundle::parse(&write_bundle(
                &ids,
                &KC_SOURCE_DIGEST,
                &buses,
                &rows,
                &sample_records(),
                &[],
            ))
            .unwrap(),
        ));
        // (Through a binding, so the census above counts the one real call site.)
        let mode = KcWalk::of;
        assert!(matches!(mode(Some(b), false), KcWalk::Replay { .. }));
        assert!(matches!(mode(Some(b), true), KcWalk::Shadow { .. }));
        assert!(matches!(mode(None, false), KcWalk::Off));
        assert!(matches!(mode(None, true), KcWalk::Off));
        assert!(KcWalk::default().bundle().is_none());
        let recs = [[1; KEY_DIGEST_BYTES], [2; KEY_DIGEST_BYTES]];
        let visit = |p: &str, ds: &[KeyDigest]| {
            (
                p.to_string(),
                ds.iter().map(|d| (*d, 3)).collect::<BTreeMap<_, _>>(),
            )
        };
        let ok = gate_verdict(
            &recs,
            &[
                visit("a", &[[1; KEY_DIGEST_BYTES]]),
                visit("b", &[[2; KEY_DIGEST_BYTES], [1; KEY_DIGEST_BYTES]]),
            ],
            4,
        )
        .unwrap();
        assert!(
            ok.last().unwrap().contains("PASS: 2 of 2 records"),
            "{ok:?}"
        );
        assert!(
            ok[0].contains("6 groups equal in 2 proofs: a (3), b (3)"),
            "{ok:?}"
        );
        let e = gate_verdict(&recs, &[visit("a", &[[1; KEY_DIGEST_BYTES]])], 0).unwrap_err();
        assert!(e.contains("FAIL: 1 of 2 records unvisited") && e.contains("0202020202020202"));
        let e = gate_verdict(
            &recs,
            &[visit(
                "a",
                &[
                    [1; KEY_DIGEST_BYTES],
                    [2; KEY_DIGEST_BYTES],
                    [9; KEY_DIGEST_BYTES],
                ],
            )],
            0,
        )
        .unwrap_err();
        assert!(e.contains("does not hold"), "{e}");
        assert!(gate_verdict(&recs, &[], 0).is_err());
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
