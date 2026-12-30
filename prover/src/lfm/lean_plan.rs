//! Round 3d piece 4: the lean plan for the design-B host verifier, and the profile of today's
//! plan it replaces. A child of `whir_block` (it reads the plan's private fields to compare).
//!
//! Measurement entry points only for now (`examples/lean_plan.rs`): nothing on a verifier path
//! calls this module.

use std::collections::HashMap;
use std::time::Instant;

use super::*;
use crate::block_whir::OwnedBlockStatement;

/// The statement a published block proof file states (ordinary, fixed or range form), its pair
/// split dropped (the design-B host lane's reading).
pub fn statement_of_published(bytes: &[u8]) -> Result<OwnedBlockStatement, String> {
    use crate::lfm::levels_file::BlockLevelsFile as F;
    // A shape-only statement (the all-blocks producer's `.stm`): the statement's rkyv bytes.
    let mut aligned = rkyv::util::AlignedVec::<16>::new();
    aligned.extend_from_slice(bytes);
    if let Ok(mut s) = rkyv::from_bytes::<OwnedBlockStatement, rkyv::rancor::Error>(&aligned) {
        s.split = None;
        return Ok(s);
    }
    let read = F::from_published(bytes, None).or_else(|_| F::from_range_published(bytes, None));
    let mut s = match read {
        Ok((_, f)) => f.statement,
        // An earlier format's file: its statement alone.
        Err(e) => crate::lfm::levels_file::statement_of_any_version(bytes)
            .map_err(|e2| format!("not a block file: {e} ({e2})"))?,
    };
    s.split = None;
    Ok(s)
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// Today's plan (`level_plan_with`, the design-B host's derivation) on `statement`, `iters`
/// times in this process with the prepared roots given (as from a key), split by its laps; the
/// frame's own laps and route-2 admission and governance timed on their own.
pub fn profile_today(
    elf: &[u8],
    statement: &OwnedBlockStatement,
    iters: usize,
) -> Result<String, String> {
    use crate::block_whir::BlockFormat;
    let format = BlockFormat::DEFAULT;
    let opts = super::super::proof::block_base_options_under(&format.zf);
    let st = statement.view();
    let t = Instant::now();
    let first = super::super::levels::level_plan_with(
        elf.into(),
        &opts,
        &format,
        st,
        PreparedRootsFrom::Commit,
        None,
        false,
    )?;
    let commit_s = t.elapsed().as_secs_f64();
    let _ = take_plan_split();
    let roots: Vec<(usize, Vec<Commitment>)> = first
        .prepared()
        .iter()
        .map(|p| (p.group, p.roots.clone()))
        .collect();
    let mut out = String::new();
    let local_groups = first
        .local
        .as_ref()
        .map_or(0, |l| l.classes.iter().filter(|c| c.is_some()).count());
    out.push_str(&format!(
        "first plan (roots committed) {commit_s:.3}s | groups {} tables {} local groups {} ladder_caps {:?} route2_labels {}\n",
        first.groups.len(),
        first.frame.order.len(),
        local_groups,
        first.ladder_caps,
        first.commit_labels.is_some(),
    ));
    let parsed = executor::elf::Elf::load(elf).map_err(|e| format!("{e}"))?;
    let mut parts: [Vec<f64>; 6] = Default::default();
    let mut walls = Vec::new();
    let mut walls_kept = Vec::new();
    let mut flaps: std::collections::BTreeMap<&'static str, Vec<f64>> = Default::default();
    let mut admit = Vec::new();
    let mut gov = Vec::new();
    for _ in 0..iters {
        let t = Instant::now();
        let plan = super::super::levels::level_plan_with(
            elf.into(),
            &opts,
            &format,
            st,
            PreparedRootsFrom::Given(&roots),
            None,
            false,
        )?;
        walls.push(t.elapsed().as_secs_f64());
        let split = take_plan_split().ok_or("no split")?;
        for (k, s) in split.iter().enumerate() {
            parts[k].push(*s);
        }
        drop(plan);
        // The ELF image kept by the process.
        let t = Instant::now();
        let plan = super::super::levels::level_plan_with(
            crate::block_whir::BlockProgram::loaded(elf, &parsed),
            &opts,
            &format,
            st,
            PreparedRootsFrom::Given(&roots),
            None,
            false,
        )?;
        walls_kept.push(t.elapsed().as_secs_f64());
        let _ = take_plan_split();
        drop(plan);
        // The frame's own laps.
        let mut laps = Vec::new();
        let frame = crate::block_whir::block_frame_laps(
            st,
            crate::block_whir::BlockProgram::loaded(elf, &parsed),
            &opts,
            &format,
            Some(&mut laps),
        )
        .map_err(|e| format!("{e:?}"))?;
        for (n, s) in laps {
            flaps.entry(n).or_default().push(s);
        }
        let t = Instant::now();
        if crate::block_whir::ROUTE2_SLOT_GROUPS {
            let _ = crate::block_whir::slot_plan::l1_admit(&frame, &format)?;
        }
        admit.push(t.elapsed().as_secs_f64());
        let t = Instant::now();
        let g = r2_governs_in(&frame, &format);
        gov.push(t.elapsed().as_secs_f64());
        if let Err(e) = &g
            && !flaps.contains_key("gov_reason")
        {
            out.push_str(&format!("governance: not governed: {e}\n"));
            flaps.insert("gov_reason", Vec::new());
        }
    }
    flaps.remove("gov_reason");
    let names = [
        "frame(+admit+gov)",
        "local lookups",
        "prepared (roots given)",
        "group costs",
        "receiver check",
        "measure",
    ];
    out.push_str(&format!(
        "plan wall median {:.1} ms (ELF kept by the process: {:.1} ms) over {iters}\n",
        median(&mut walls) * 1e3,
        median(&mut walls_kept) * 1e3
    ));
    for (k, n) in names.iter().enumerate() {
        out.push_str(&format!("  {n}: {:.1} ms\n", median(&mut parts[k]) * 1e3));
    }
    for (n, mut v) in flaps {
        out.push_str(&format!(
            "  frame lap {n}: {:.1} ms\n",
            median(&mut v) * 1e3
        ));
    }
    out.push_str(&format!(
        "  l1_admit {:.1} ms, governance {:.1} ms\n",
        median(&mut admit) * 1e3,
        median(&mut gov) * 1e3
    ));
    Ok(out)
}

// ============================ the lean plan ============================

use crate::block_whir::{KeyedFrame, KindFacts};
use crate::lfm::l1_key::KindRecord;
use stark::lookup::BusInteraction;

/// The largest table height (in variables) the table enumerates.
const MAX_ENUM_VARS: usize = 26;

/// One table shape of the shape table: a kind at a width and a height.
type ShapeKey = (String, usize, usize);

/// What the lean plan reads of one (kind, width, height): the table's layout, its bus shapes (for
/// the class split), its preprocessed count and its local digest. For an instance kind
/// ([`R2_INSTANCE_KINDS`]) the bus shapes and the digest are the canonical body's (every instance
/// value 0): the lean plan replaces both by the table's own, from the statement.
struct ShapeEntry {
    /// What the entry shares with its kind's other heights.
    kind: std::sync::Arc<KindShape>,
    num_vars: usize,
    /// The kind's layout at this height, made the first time it is read ([`Self::layout`]).
    layout: std::sync::OnceLock<TableLayout<'static, GoldilocksField, GoldilocksExtension>>,
    digest: stark::multilinear_block::TableDigest,
}

/// A kind's part of its [`ShapeEntry`]s, the same at every height: the layout built at one of them
/// ([`TableLayout::at_num_vars`] gives the others), and the bus shapes, which read the layout's
/// slots and no height.
struct KindShape {
    layout: TableLayout<'static, GoldilocksField, GoldilocksExtension>,
    buses: Vec<InteractionShape<GoldilocksExtension>>,
    preprocessed: usize,
    family: String,
}

impl ShapeEntry {
    fn layout(&self) -> &TableLayout<'static, GoldilocksField, GoldilocksExtension> {
        self.layout
            .get_or_init(|| self.kind.layout.at_num_vars(self.num_vars))
    }
}

/// An instance kind's bus: the table's own interactions (`air`'s) laid out on its entry's slots
/// (`interaction_shapes`, as [`Shapes::build`] lays them out).
#[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
fn instance_bus(
    entry: &ShapeEntry,
    air: &DynAir<'_>,
    name: &str,
) -> Result<Vec<InteractionShape<GoldilocksExtension>>, String> {
    let slots = entry.layout().slot_of();
    stark::multilinear_logup::interaction_shapes(air.bus_interactions(), slots.len(), |column| {
        slots
            .get(column)
            .copied()
            .ok_or(multilinear::Error::UnknownPolynomial {
                index: column,
                len: slots.len(),
            })
    })
    .map_err(|e| format!("{name}: bus: {e:?}"))
}

/// Shapes the release table lacked, built from the table's own AIR ([`ShapeTable::shapes_for`]).
#[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
pub static S2_SHAPE_MISSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Test switch (the example's mutation run): when set, the prototype's [`member`] reads an
/// instance table's canonical bus and digest instead of the table's own. The key path does not
/// read it.
pub static CANONICAL_INSTANCES: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// The per-kind x per-height shape table, per release and ELF: every kind the format can produce
/// (route 2's `format_kinds`), each kind's record (`canonical_kind_records`: the fixed key's K
/// facts), the ELF's pages by kind, and every (kind, width, height 0..=26)'s layout, bus shapes and
/// digest from the release's canonical AIR of the kind (`canonical_kind_airs`, the catalog block;
/// the instance kinds from `d10_bodies`). Built from the release and the ELF alone: no statement.
#[derive(Default)]
pub struct ShapeTable {
    kinds: std::collections::BTreeMap<String, KindRecord>,
    facts: HashMap<String, KindFacts>,
    genesis: Vec<crate::tables::page::PageConfig>,
    shapes: HashMap<ShapeKey, ShapeEntry>,
    /// The ELF's pages as the genesis routing reads them (base, private, nonzero bytes), by base.
    elf_pages: Vec<crate::genesis::GenesisPage>,
    /// DECODE's prepared columns and height (the ELF's).
    decode: (usize, usize),
    /// [`Self::digest`], made once.
    digest: std::sync::OnceLock<[u8; 32]>,
    /// The proof options and the block format the entries were made under (Debug renderings, the
    /// key [`canonical_kind_airs`] caches its catalog by): [`Self::check_made_for`].
    made_for: (String, String),
    /// The table's build time, seconds.
    pub build_s: f64,
    /// This table's identity a process ([`Self::id`]): `0` for a default (empty) table.
    #[cfg_attr(
        not(all(feature = "parallel", any(test, feature = "canon-tiers"))),
        allow(dead_code)
    )]
    id: u64,
}

/// Whether an instance table's interactions are its kind's up to their constants: as many, each
/// on the same bus in the same direction.
fn same_but_constants(own: &[BusInteraction], canon: &[BusInteraction]) -> bool {
    own.len() == canon.len()
        && own
            .iter()
            .zip(canon)
            .all(|(a, b)| a.bus_id == b.bus_id && a.is_sender == b.is_sender)
}

/// The canonical AIR a shape-table kind is enumerated from.
fn release_air(
    kind: &str,
    catalog: &'static KindAirs,
    d10: &'static D10Bodies,
) -> Result<&'static DynAir<'static>, String> {
    match d10.record_air(kind) {
        Some(air) => Ok(air),
        None => catalog.get(kind),
    }
}

impl ShapeTable {
    /// This table's identity a process: one number per [`Self::from_release`] call, never reused
    /// (a counter), so a cache keyed by it never answers for another table at the same address.
    /// `0` (a default, empty table) names no table: no cache keys on it.
    #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// One digest over the release table (a verifier key's shape-table field): every entry in
    /// (kind, width, height) order, its table digest, preprocessed count and family, then every
    /// kind record. Host data only.
    pub fn digest(&self) -> [u8; 32] {
        *self.digest.get_or_init(|| self.digest_of_entries())
    }

    fn digest_of_entries(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"lean-plan shape table v1");
        let mut keys: Vec<&ShapeKey> = self.shapes.keys().collect();
        keys.sort();
        for k in keys {
            let e = &self.shapes[k];
            let (preprocessed, family) = (e.kind.preprocessed, &e.kind.family);
            h.update(format!("{k:?}|{:?}|{preprocessed}|{family}\n", e.digest).as_bytes());
        }
        for (k, r) in &self.kinds {
            h.update(format!("{k}|{r:?}\n").as_bytes());
        }
        *h.finalize().as_bytes()
    }

    /// Refuses a derivation under other proof options or another block format than this table's:
    /// its kinds, widths and bus constants are theirs.
    pub(super) fn check_made_for(
        &self,
        opts: &crate::ProofOptions,
        format: &BlockFormat,
    ) -> Result<(), String> {
        let (o, f) = &self.made_for;
        for (what, held, given) in [
            ("proof options", o, format!("{opts:?}")),
            ("block format", f, format!("{format:?}")),
        ] {
            if *held != given {
                return Err(format!(
                    "the release shape table was made under other {what}: refused"
                ));
            }
        }
        Ok(())
    }

    /// ★ Every table of a block against its release entry, before the plan and the walk take the
    /// entry's layout and bus constants for it: the table's own interactions are the entry's. An
    /// instance kind ([`R2_INSTANCE_KINDS`]) carries per-block constants, and its bus is always
    /// taken from its own AIR, so there only the number, buses and directions must be the
    /// entry's. A shape the table lacks is built from the table's own AIR: nothing to compare.
    pub(super) fn check_airs(
        &self,
        refs: &[&DynAir<'_>],
        shapes: &[(usize, usize)],
    ) -> Result<(), String> {
        for (t, (air, &(w, h))) in refs.iter().zip(shapes).enumerate() {
            let name = air.name();
            let kind = name.split(['[', ':']).next().unwrap_or(name);
            let Some(entry) = self.shapes.get(&(kind.to_string(), w, h)) else {
                continue;
            };
            let (own, held) = (
                air.bus_interactions(),
                entry.kind.layout.statement().interactions,
            );
            let same = if R2_INSTANCE_KINDS.contains(&kind) {
                same_but_constants(own, held)
            } else {
                own == held
            };
            if !same {
                return Err(format!(
                    "{name} (table {t}): its interactions are not its release entry's: refused"
                ));
            }
        }
        Ok(())
    }

    /// The release table of `elf` under the default format.
    pub fn from_release(elf: &[u8]) -> Result<Self, String> {
        let t = Instant::now();
        let format = BlockFormat::DEFAULT;
        let opts = super::super::proof::block_base_options_under(&format.zf);
        let parsed = executor::elf::Elf::load(elf).map_err(|e| format!("{e}"))?;
        let page_configs = crate::Traces::page_configs_from_elf(&parsed);
        let genesis = crate::block_whir::light_page_configs(&page_configs);
        let decoded = crate::tables::decode::decoded_for_verifier(
            elf,
            &parsed,
            &crate::block_whir::block_format_tag(&format),
        )
        .map_err(|e| format!("the ELF does not decode: {e:?}"))?;
        // The AIRs are kept for the process: the layouts borrow them. Taken first, with the parsed
        // program: the records read the same catalog from the process cache.
        let catalog: &'static KindAirs = Box::leak(Box::new(canonical_kind_airs(
            crate::block_whir::BlockProgram::loaded(elf, &parsed),
            &decoded,
            &opts,
            &format,
        )?));
        let records =
            super::super::l1_kind_records::canonical_kind_records(elf, &decoded, &format)?;
        let facts = super::super::l1_admit::kind_facts(&records);
        let d10: &'static D10Bodies = Box::leak(Box::new(d10_bodies(&opts)?));
        let kinds: Vec<&'static str> = super::super::l1_kind_records::format_kinds(&format);
        // Each kind on its own thread, built at the first height its AIR admits: a layout and its
        // buses read no height ([`TableLayout::at_num_vars`]), a digest does.
        let per_kind: Vec<Vec<(ShapeKey, ShapeEntry)>> =
            on_plan_threads(kinds.len(), |k| -> Result<_, String> {
                let kind = kinds[k];
                let air = release_air(kind, catalog, d10)?;
                let w = stark::traits::AIR::trace_layout(air).0;
                let preprocessed = if air.is_preprocessed() {
                    air.num_precomputed_columns()
                } else {
                    0
                };
                let name = air.name();
                let family = name.split('[').next().unwrap_or(name).to_string();
                // A height the AIR refuses to lay out is left out: today's plan refuses it at
                // `Shapes::build`. Only its boundary constraints can refuse one height and admit
                // another.
                let heights: Vec<usize> = (0..=MAX_ENUM_VARS)
                    .filter(|&h| {
                        crate::multilinear_prove::refuse_boundary_constraints(air, h).is_ok()
                    })
                    .collect();
                let Some(&first) = heights.first() else {
                    return Ok(Vec::new());
                };
                let Ok(one) = Shapes::build(&[air], &[(w, first)], &[0]) else {
                    return Ok(Vec::new());
                };
                let shared = std::sync::Arc::new(KindShape {
                    layout: one.layouts.into_iter().next().ok_or("a layout")?,
                    buses: one.buses.into_iter().next().ok_or("a bus")?,
                    preprocessed,
                    family,
                });
                let mut out = Vec::with_capacity(heights.len());
                for h in heights {
                    let digest = stark::multilinear_block::table_digest::<
                        GoldilocksExtension,
                        multilinear::whir_hash::WhirSponge,
                    >(h, w, preprocessed, air.bus_interactions());
                    out.push((
                        (kind.to_string(), w, h),
                        ShapeEntry {
                            kind: shared.clone(),
                            num_vars: h,
                            layout: Default::default(),
                            digest,
                        },
                    ));
                }
                Ok(out)
            })?;
        let shapes: HashMap<ShapeKey, ShapeEntry> = per_kind.into_iter().flatten().collect();
        let mut elf_pages: Vec<crate::genesis::GenesisPage> = page_configs
            .iter()
            .map(|c| crate::genesis::GenesisPage {
                page_base: c.page_base,
                is_private_input: c.is_private_input,
                nonzero: if c.is_private_input {
                    0
                } else {
                    crate::genesis::nonzero_entries(c)
                },
            })
            .collect();
        elf_pages.sort_by_key(|p| p.page_base);
        let decode = (
            catalog.get("DECODE")?.num_precomputed_columns(),
            decoded.num_vars(),
        );
        Ok(Self {
            kinds: records.into_iter().map(|r| (r.kind.clone(), r)).collect(),
            facts,
            genesis,
            shapes,
            elf_pages,
            decode,
            digest: Default::default(),
            made_for: (format!("{opts:?}"), format!("{format:?}")),
            build_s: t.elapsed().as_secs_f64(),
            id: {
                static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
                NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            },
        })
    }

    /// Whether this table holds the (kind, width, height) entry [`Self::shapes_for`] takes a
    /// table's layout (its DAG included) from.
    #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
    pub(crate) fn holds(&self, kind: &str, width: usize, height: usize) -> bool {
        self.shapes.contains_key(&(kind.to_string(), width, height))
    }

    /// Whether [`Self::shapes_for`] takes a table's bus shapes from its (kind, width, height)
    /// entry too: an entry this table holds, of a kind that is not an instance kind (an instance
    /// kind's buses are the table's own interactions).
    #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
    pub(crate) fn holds_bus(&self, kind: &str, width: usize, height: usize) -> bool {
        !R2_INSTANCE_KINDS.contains(&kind) && self.holds(kind, width, height)
    }

    /// `tables`' shapes from this table (the key path's plan and walk), as [`Shapes::build`]
    /// gives them:
    /// each table's layout and buses from its (kind, width, height) entry; an instance kind's buses
    /// from the table's own interactions laid out on the entry's slots (as [`member`] does). A
    /// shape the table lacks falls back to [`Shapes::build`] and is counted ([`S2_SHAPE_MISSES`]).
    #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
    pub(crate) fn shapes_for<'a>(
        &'static self,
        refs: &[&'a DynAir<'a>],
        shapes: &[(usize, usize)],
        tables: &[usize],
    ) -> Result<Shapes<'a>, String> {
        let mut layouts = Vec::with_capacity(tables.len());
        let mut buses = Vec::with_capacity(tables.len());
        for &t in tables {
            let air = refs[t];
            let name = air.name();
            let kind = name.split(['[', ':']).next().unwrap_or(name);
            let (w, h) = shapes[t];
            let Some(entry) = self.shapes.get(&(kind.to_string(), w, h)) else {
                S2_SHAPE_MISSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let one = Shapes::build(refs, shapes, &[t])?;
                layouts.extend(one.layouts);
                buses.extend(one.buses);
                continue;
            };
            layouts.push(entry.layout().clone());
            if R2_INSTANCE_KINDS.contains(&kind) {
                buses.push(instance_bus(entry, air, name)?);
            } else {
                buses.push(entry.kind.buses.clone());
            }
        }
        Ok(Shapes::from_parts(layouts, buses))
    }

    /// The classifier's view of [`Self::shapes_for`], nothing cloned: each table's layout (its
    /// entry's, by reference) and bus (its entry's by reference; an instance kind's laid out from
    /// the table's own interactions, as [`Self::shapes_for`] lays it out). `None` when a table's
    /// shape is not held (where [`Self::shapes_for`] builds it): the caller takes that path.
    #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
    #[allow(clippy::type_complexity)]
    pub(crate) fn shape_refs(
        &'static self,
        refs: &[&DynAir<'_>],
        shapes: &[(usize, usize)],
        tables: &[usize],
    ) -> Result<
        Option<
            Vec<(
                &'static TableLayout<'static, GoldilocksField, GoldilocksExtension>,
                std::borrow::Cow<'static, [InteractionShape<GoldilocksExtension>]>,
            )>,
        >,
        String,
    > {
        let mut out = Vec::with_capacity(tables.len());
        for &t in tables {
            let air = refs[t];
            let name = air.name();
            let kind = name.split(['[', ':']).next().unwrap_or(name);
            let (w, h) = shapes[t];
            let Some(entry) = self.shapes.get(&(kind.to_string(), w, h)) else {
                return Ok(None);
            };
            let bus = if R2_INSTANCE_KINDS.contains(&kind) {
                std::borrow::Cow::Owned(instance_bus(entry, air, name)?)
            } else {
                std::borrow::Cow::Borrowed(entry.kind.buses.as_slice())
            };
            out.push((entry.layout(), bus));
        }
        Ok(Some(out))
    }

    /// Table `t`'s bus branch key, `whir_bus::affine_branch_key` of its
    /// buses as [`Self::shapes_for`] gives them, without cloning the entry. With `cache`, a kind
    /// that is not an instance kind takes its entry's key from a process cache (a function of the
    /// release table's entry alone).
    #[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
    pub(crate) fn branch_key_for<'a>(
        &'static self,
        refs: &[&'a DynAir<'a>],
        shapes: &[(usize, usize)],
        t: usize,
        cache: bool,
    ) -> Result<u64, String> {
        use std::sync::{Mutex, OnceLock};
        static CACHE: OnceLock<Mutex<HashMap<(usize, String, usize, usize), u64>>> =
            OnceLock::new();
        let air = refs[t];
        let name = air.name();
        let kind = name.split(['[', ':']).next().unwrap_or(name);
        let (w, h) = shapes[t];
        let Some(entry) = self.shapes.get(&(kind.to_string(), w, h)) else {
            let one = Shapes::build(refs, shapes, &[t])?;
            return Ok(crate::lfm::whir_bus::affine_branch_key(&one.buses[0]));
        };
        if R2_INSTANCE_KINDS.contains(&kind) {
            let slots = entry.layout().slot_of();
            let bus = stark::multilinear_logup::interaction_shapes(
                air.bus_interactions(),
                slots.len(),
                |column| {
                    slots
                        .get(column)
                        .copied()
                        .ok_or(multilinear::Error::UnknownPolynomial {
                            index: column,
                            len: slots.len(),
                        })
                },
            )
            .map_err(|e| format!("{name}: bus: {e:?}"))?;
            return Ok(crate::lfm::whir_bus::affine_branch_key(&bus));
        }
        if !cache {
            return Ok(crate::lfm::whir_bus::affine_branch_key(&entry.kind.buses));
        }
        let ck = (self as *const Self as usize, kind.to_string(), w, h);
        let c = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Some(&v) = c.lock().unwrap().get(&ck) {
            return Ok(v);
        }
        let v = crate::lfm::whir_bus::affine_branch_key(&entry.kind.buses);
        c.lock().unwrap().insert(ck, v);
        Ok(v)
    }

    /// Entries, kinds.
    pub fn size(&self) -> (usize, usize) {
        (self.shapes.len(), self.kinds.len())
    }
}

/// Each instance table's value (D10) from the statement's frame: a CPU table's `ts_base` (4 x the
/// rows of the CPU tables before it, `cpu::timestamp_bases`), REGISTER's `final_pc_ts` (4 x every
/// CPU row + 1, `cpu::final_pc_timestamp`), a page table's [`crate::tables::page_w::PageTable`].
struct Instances<'f> {
    frame: &'f KeyedFrame,
    cpu_ts: Vec<Option<u64>>,
    final_pc_ts: u64,
    first_page: usize,
}

impl<'f> Instances<'f> {
    fn of(frame: &'f KeyedFrame, statement: &BlockStatement<'_>) -> Result<Self, String> {
        let mut rows = 0u64;
        let mut cpu_ts = vec![None; frame.kinds.len()];
        for (t, kind) in frame.kinds.iter().enumerate() {
            if kind == "CPU" {
                cpu_ts[t] = Some(crate::tables::cpu::TIMESTAMP_STRIDE * rows);
                rows += 1u64 << frame.shapes[t].1;
            }
        }
        let first_page = if frame.counts.page_tables.is_empty() {
            frame.kinds.len()
        } else {
            let families = frame.counts.families(statement.table_counts);
            crate::family_start(crate::AirFamily::Page, |f| families.count(f))
        };
        Ok(Self {
            frame,
            cpu_ts,
            final_pc_ts: crate::tables::cpu::final_pc_timestamp(rows),
            first_page,
        })
    }

    /// Table `t`'s own interactions when its kind is an instance kind: the generators its AIR is
    /// built from (`table_airs::create_cpu_air`, `create_register_air`, `create_page_table_air`).
    fn interactions(&self, t: usize) -> Result<Option<Vec<BusInteraction>>, String> {
        let kind = self.frame.kinds[t].as_str();
        Ok(match kind {
            "CPU" => Some(crate::tables::cpu::bus_interactions(
                self.cpu_ts[t].ok_or("a CPU table's ts_base")?,
            )),
            "REGISTER" => Some(crate::tables::register::inrow::bus_interactions(
                self.final_pc_ts,
            )),
            "PAGE_W" | "PAGE_Z" | "PAGE_P" => {
                let table = t
                    .checked_sub(self.first_page)
                    .and_then(|k| self.frame.counts.page_tables.get(k))
                    .ok_or_else(|| format!("{kind} table {t} is not a page table"))?;
                Some(crate::tables::page_w::page_table_interactions(
                    table,
                    &self.frame.counts.page_configs,
                )?)
            }
            _ => None,
        })
    }
}

/// One member of a local group: its entry and, for an instance kind, its own bus shapes and
/// digest.
struct Member<'e> {
    entry: &'e ShapeEntry,
    buses: std::borrow::Cow<'e, [InteractionShape<GoldilocksExtension>]>,
    digest: stark::multilinear_block::TableDigest,
}

/// Table `t`'s member: the entry at its (kind, width, height), and for an instance kind the
/// table's own interactions laid out on the entry's slots (`interaction_shapes`, as
/// [`Shapes::build`] does) and hashed at its height ([`stark::multilinear_block::table_digest`]).
fn member<'e>(
    table: &'e ShapeTable,
    frame: &KeyedFrame,
    inst: &Instances<'_>,
    t: usize,
) -> Result<Member<'e>, String> {
    let key = (frame.kinds[t].clone(), frame.shapes[t].0, frame.shapes[t].1);
    let entry = table
        .shapes
        .get(&key)
        .ok_or_else(|| format!("shape {key:?} is not in the shape table"))?;
    let own = if CANONICAL_INSTANCES.load(std::sync::atomic::Ordering::Relaxed) {
        None
    } else {
        inst.interactions(t)?
    };
    let Some(own) = own else {
        return Ok(Member {
            entry,
            buses: std::borrow::Cow::Borrowed(&entry.kind.buses),
            digest: entry.digest,
        });
    };
    // The instance must be the canonical body's bus up to its constants.
    let canon = entry.layout().statement().interactions;
    if !same_but_constants(&own, canon) {
        return Err(format!(
            "{} (table {t}): its interactions are not its kind's",
            frame.names[t]
        ));
    }
    let slots = entry.layout().slot_of();
    let buses = stark::multilinear_logup::interaction_shapes(&own, slots.len(), |column| {
        slots
            .get(column)
            .copied()
            .ok_or(multilinear::Error::UnknownPolynomial {
                index: column,
                len: slots.len(),
            })
    })
    .map_err(|e| format!("{} (table {t}): bus: {e:?}", frame.names[t]))?;
    let (w, v) = frame.shapes[t];
    let digest = stark::multilinear_block::table_digest::<
        GoldilocksExtension,
        multilinear::whir_hash::WhirSponge,
    >(v, w, entry.kind.preprocessed, &own);
    Ok(Member {
        entry,
        buses: std::borrow::Cow::Owned(buses),
        digest,
    })
}

/// What the design-B host verifier reads of a statement's plan: the statement's checks passed,
/// the frame (names, kinds, shapes, order, group sizes, stack layouts and domains), route 2's
/// ladder caps and commit labels, and the local digests and class split.
pub struct LeanPlan {
    pub(crate) frame: KeyedFrame,
    pub ladder_caps: Vec<Option<usize>>,
    pub labels: Option<Vec<usize>>,
    pub digests: Vec<stark::multilinear_block::TableDigest>,
    pub(crate) classes: Vec<Option<std::sync::Arc<GroupClasses>>>,
    pub prepared: Vec<LeanPrepared>,
}

/// A prepared stack's layout (today's [`PlannedPrepared`] without its roots, which the key holds).
pub struct LeanPrepared {
    pub group: usize,
    /// `(slot in the group's table order, table index, prefix length)`, in stack order.
    pub tables: Vec<(usize, usize, usize)>,
    pub vars: Vec<usize>,
    pub layout: StackedLayout,
    pub domain: Domain<GoldilocksField>,
}

/// The prepared stacks of `statement` (DECODE and the dense genesis pages, as
/// `block_whir::prepared_table_list` and `group_prepared` find them), from the keyed frame and the
/// table's ELF facts: the routing reads each page's nonzero count from the ELF's pages by base
/// (as route 2's removed fixed key read it), never a page's bytes per statement.
fn lean_prepared(
    table: &ShapeTable,
    frame: &KeyedFrame,
    statement: &BlockStatement<'_>,
    format: &BlockFormat,
) -> Result<Vec<LeanPrepared>, String> {
    if !format.prepared {
        return Ok(Vec::new());
    }
    let configs = &frame.counts.page_configs;
    let families = frame.counts.families(statement.table_counts);
    let first_page = crate::family_start(crate::AirFamily::Page, |f| families.count(f));
    let decode = crate::family_start(crate::AirFamily::Decode, |f| families.count(f));
    if frame.names.get(decode).map(String::as_str) != Some("DECODE") {
        return Err("prepared tables: DECODE is not at its family's place".into());
    }
    let pages: Vec<crate::genesis::GenesisPage> = configs
        .iter()
        .map(|c| crate::genesis::GenesisPage {
            page_base: c.page_base,
            is_private_input: c.is_private_input,
            nonzero: if c.is_private_input {
                0
            } else {
                table
                    .elf_pages
                    .binary_search_by_key(&c.page_base, |p| p.page_base)
                    .map_or(0, |i| table.elf_pages[i].nonzero)
            },
        })
        .collect();
    let genesis_pages = pages.iter().filter(|p| !p.is_private_input).count();
    let num_vars = crate::tables::page_w::NUM_VARS;
    let plan = crate::genesis::genesis_stack_plan_of_pages(&pages, num_vars, genesis_pages);
    let mut tables: Vec<(usize, (usize, usize))> = vec![(decode, table.decode)];
    for route in plan.routes.iter().filter(|route| route.dense) {
        let page = route.table;
        let at = frame
            .counts
            .page_tables
            .iter()
            .position(|t| t.first == page && t.kind == crate::tables::page_w::PageTableKind::Page)
            .ok_or_else(|| {
                format!(
                    "prepared tables: the dense page {:#x} is not a page table of its own",
                    route.page_base
                )
            })?;
        tables.push((
            first_page + at,
            (crate::tables::page_w::NUM_PREPROCESSED_COLS, num_vars),
        ));
    }
    tables.sort_by_key(|&(t, _)| t);
    let stacks = crate::block_whir::group_prepared(tables, statement.groups)
        .map_err(|e| format!("prepared stacks: {e:?}"))?;
    let config = &frame.stacks.config;
    let round_form = matches!(
        config.format.rounds,
        multilinear::whir_chain::RoundForm::Whir(_)
    );
    stacks
        .into_iter()
        .map(|stack| {
            let group = stack.group;
            let start = statement.groups[..group]
                .iter()
                .map(Vec::len)
                .sum::<usize>();
            let shapes: Vec<(usize, usize)> = stack.tables.iter().map(|&(_, _, s)| s).collect();
            let layout = stark::multilinear_table::global_layout(&shapes, config.format.stack)
                .map_err(|e| format!("prepared group {group}: {e:?}"))?;
            if round_form {
                check_round_form_height(
                    format_args!("prepared group {group}'s stack"),
                    layout.n_stack(),
                )?;
            }
            let domain = Domain::<GoldilocksField>::new(layout.n_stack() + config.log_blowup)
                .map_err(|e| format!("prepared group {group}: {e:?}"))?;
            Ok(LeanPrepared {
                group,
                tables: stack
                    .tables
                    .iter()
                    .map(|&(position, t, (n, _))| (position - start, t, n))
                    .collect(),
                vars: shapes.iter().map(|&(_, v)| v).collect(),
                layout,
                domain,
            })
        })
        .collect()
}

thread_local! {
    static LEAN_LAPS: std::cell::RefCell<Vec<[f64; 5]>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The release shape table of `elf` ([`ShapeTable::from_release`]), built once a process for
/// each ELF (by its BLAKE3 digest) and kept: design B's key-path verifier reads it in its plan
/// ([`PreparedRootsFrom::VerifierLean`]) and its walk.
pub(crate) fn release_table(elf: &[u8]) -> Result<&'static ShapeTable, String> {
    type Held = Vec<([u8; 32], &'static ShapeTable)>;
    static TABLES: std::sync::Mutex<Held> = std::sync::Mutex::new(Vec::new());
    let id = *blake3::hash(elf).as_bytes();
    let mut held = TABLES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, table)) = held.iter().find(|(d, _)| *d == id) {
        return Ok(table);
    }
    let table: &'static ShapeTable = Box::leak(Box::new(ShapeTable::from_release(elf)?));
    held.push((id, table));
    Ok(table)
}

/// Governance (rules 0-4) over the statement's
/// keyed descriptor (`l1_admit::Desc::of_statement_keyed`, each kind's facts and record from
/// the release table) in place of the AIR frame's (`Desc::of_frame`): the same rules in the same
/// order, the same verdict (route 2's design N3: the keyed frame is the AIR frame's; compared by
/// [`compare_verifier_plans`]). As [`r2_governs_in`], a rule that panics makes the statement not
/// governed.
pub(crate) fn lean_governs(
    table: &ShapeTable,
    statement: &BlockStatement<'_>,
    format: &BlockFormat,
) -> Result<R2Governed, String> {
    let rules = || -> Result<R2Governed, String> {
        let named = |rule: usize| move |e: String| format!("{}: {e}", R2_GOV_RULES[rule]);
        r2_rules_0_and_1(format, true)?;
        let kinds: Vec<KindRecord> = table.kinds.values().cloned().collect();
        let (_, desc) = super::super::l1_admit::Desc::of_statement_keyed(
            *statement,
            &table.genesis,
            format,
            &kinds,
            &table.facts,
        )
        .map_err(named(3))?;
        let admitted = super::super::l1_admit::admit(
            &desc,
            super::super::l1_admit::Enforce { rule4: true },
            None,
        )
        .map_err(|(rule, e)| named(rule)(e))?;
        Ok(R2Governed {
            ladder_caps: admitted.caps,
        })
    };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(rules)) {
        Ok(verdict) => verdict,
        Err(panic) => {
            let why = panic
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| panic.downcast_ref::<&str>().copied())
                .unwrap_or("no message");
            Err(format!("governance: a rule panicked ({why})"))
        }
    }
}

/// The lean plan of `statement` over `table`.
pub fn lean_plan(table: &ShapeTable, statement: BlockStatement<'_>) -> Result<LeanPlan, String> {
    let mut laps = [0.0f64; 5];
    let mut at = Instant::now();
    let mut lap = |k: usize| {
        laps[k] = at.elapsed().as_secs_f64();
        at = Instant::now();
    };
    let format = BlockFormat::DEFAULT;
    for (t, &num_vars) in statement.table_num_vars.iter().enumerate() {
        check_round_form_height(format_args!("table {t}"), usize::from(num_vars))?;
    }
    let kinds: Vec<KindRecord> = table.kinds.values().cloned().collect();
    let (frame, desc) = super::super::l1_admit::Desc::of_statement_keyed(
        statement,
        &table.genesis,
        &format,
        &kinds,
        &table.facts,
    )?;
    lap(0);
    // Route-2 admission's labels: each group's class from its (kind, height) list.
    let labels = if crate::block_whir::ROUTE2_SLOT_GROUPS {
        if statement.split.is_some() && !crate::block_whir::slot_plan::route2_governs(&format) {
            return Err("a pair's split record under a format route 2 does not govern".into());
        }
        let mut at = 0usize;
        let classes: Vec<Option<char>> = frame
            .stacks
            .sizes
            .iter()
            .zip(&frame.stacks.stack_layouts)
            .map(|(&size, layout)| {
                let members: Vec<(String, usize)> = frame.stacks.order[at..at + size]
                    .iter()
                    .map(|&t| (frame.kinds[t].clone(), frame.shapes[t].1))
                    .collect();
                at += size;
                crate::block_whir::slot_plan::class_of(&members, layout.num_polys())
            })
            .collect();
        Some(crate::block_whir::slot_plan::split_labels(
            &classes,
            statement.split.as_ref(),
        )?)
    } else {
        None
    };
    lap(1);
    // Governance in the ladders mode: rules 0-2, then the admission core's caps; a statement it
    // does not govern takes straight ladders.
    let ladder_caps = r2_rules_0_and_1(&format, true)
        .ok()
        .and_then(|()| {
            super::super::l1_admit::admit(
                &desc,
                super::super::l1_admit::Enforce { rule4: true },
                None,
            )
            .ok()
        })
        .map_or_else(Vec::new, |a| a.caps);
    let prepared = lean_prepared(table, &frame, &statement, &format)?;
    lap(2);
    let planning = batched_cap(&frame.stacks.config)?;
    if matches!(
        frame.stacks.config.format.rounds,
        multilinear::whir_chain::RoundForm::Whir(_)
    ) {
        for (group, layout) in frame.stacks.stack_layouts.iter().enumerate() {
            check_round_form_height(format_args!("group {group}'s stack"), layout.n_stack())?;
        }
    }
    let mut digests = Vec::new();
    let mut classes = Vec::new();
    if format.local_lookups() {
        let buses = crate::tables::local_bytes::LOCAL_BUSES;
        let mut at = 0usize;
        let mut seen: Vec<(ClassKey, std::sync::Arc<GroupClasses>)> = Vec::new();
        let inst = Instances::of(&frame, &statement)?;
        for &size in &frame.stacks.sizes {
            let list = &frame.stacks.order[at..at + size];
            at += size;
            let entries: Vec<&ShapeEntry> = list
                .iter()
                .map(|&t| {
                    let key = (frame.kinds[t].clone(), frame.shapes[t].0, frame.shapes[t].1);
                    table
                        .shapes
                        .get(&key)
                        .ok_or_else(|| format!("shape {key:?} is not in the shape table"))
                })
                .collect::<Result<_, _>>()?;
            let sends = list.iter().any(|&t| {
                table
                    .facts
                    .get(&frame.kinds[t])
                    .is_some_and(|f| f.sends_local)
            });
            let local = entries.iter().any(|e| {
                e.layout()
                    .statement()
                    .interactions
                    .iter()
                    .any(|i| buses.contains(&i.bus_id))
            });
            if !sends && !local {
                digests.extend(
                    list.iter()
                        .map(|_| [0u8; multilinear::whir_hash::WHIR_DIGEST_BYTES]),
                );
                classes.push(None);
                continue;
            }
            // A group that reads digests or splits classes: each member's own bus and digest
            // (an instance kind's from the statement).
            let members: Vec<Member<'_>> = list
                .iter()
                .map(|&t| member(table, &frame, &inst, t))
                .collect::<Result<_, _>>()?;
            for m in &members {
                digests.push(if sends {
                    m.digest
                } else {
                    [0u8; multilinear::whir_hash::WHIR_DIGEST_BYTES]
                });
            }
            if !local {
                classes.push(None);
                continue;
            }
            let key: ClassKey = members
                .iter()
                .map(|m| {
                    (
                        m.digest,
                        m.entry.kind.family.clone(),
                        m.entry.layout().shape().degree(),
                        m.entry.layout().kinds().len(),
                    )
                })
                .collect();
            if let Some((_, c)) = seen.iter().find(|(k, _)| *k == key) {
                classes.push(Some(c.clone()));
                continue;
            }
            let c = std::sync::Arc::new(lean_classes(&members, &buses, planning)?);
            seen.push((key, c.clone()));
            classes.push(Some(c));
        }
    }
    lap(3);
    LEAN_LAPS.with(|l| l.borrow_mut().push(laps));
    Ok(LeanPlan {
        frame,
        ladder_caps,
        labels,
        digests,
        classes,
        prepared,
    })
}

/// The lean plan against today's (`level_plan_with`, roots given): `Ok(differences)`.
pub fn compare(
    table: &ShapeTable,
    elf: &[u8],
    statement: BlockStatement<'_>,
    roots: Option<&[(usize, Vec<Commitment>)]>,
) -> (Result<(), String>, Result<(), String>, Vec<String>) {
    let format = BlockFormat::DEFAULT;
    let opts = super::super::proof::block_base_options_under(&format.zf);
    let lean = lean_plan(table, statement);
    // The corpus has one prepared stack per ELF (DECODE and the ELF's PAGE_W tables): the same
    // roots, in the group that holds DECODE.
    let moved: Option<Vec<(usize, Vec<Commitment>)>> = match (roots, &lean) {
        (Some([(_, r)]), Ok(l)) => {
            let mut at = 0usize;
            l.frame
                .stacks
                .sizes
                .iter()
                .enumerate()
                .find_map(|(g, &size)| {
                    let hit = l.frame.stacks.order[at..at + size]
                        .iter()
                        .any(|&t| l.frame.names[t].starts_with("DECODE"));
                    at += size;
                    hit.then(|| vec![(g, r.clone())])
                })
        }
        _ => None,
    };
    let roots = moved.as_deref().or(roots);
    let today = super::super::levels::level_plan_with(
        elf.into(),
        &opts,
        &format,
        statement,
        roots.map_or(PreparedRootsFrom::Commit, PreparedRootsFrom::Given),
        None,
        false,
    );
    let today = match today {
        Err(e) if e.contains("supplied prepared roots are for other groups") => {
            super::super::levels::level_plan_with(
                elf.into(),
                &opts,
                &format,
                statement,
                PreparedRootsFrom::Commit,
                None,
                false,
            )
        }
        other => other,
    };
    let _ = take_plan_split();
    let mut diffs = Vec::new();
    if let (Ok(p), Ok(l)) = (&today, &lean) {
        let f = &p.frame;
        if f.order != l.frame.stacks.order {
            diffs.push("order".into());
        }
        if f.sizes != l.frame.stacks.sizes {
            diffs.push("sizes".into());
        }
        if f.shapes != l.frame.shapes {
            diffs.push("shapes".into());
        }
        if format!("{:?}", f.stack_layouts) != format!("{:?}", l.frame.stacks.stack_layouts) {
            diffs.push("stack layouts".into());
        }
        if format!("{:?}", f.domains) != format!("{:?}", l.frame.stacks.domains) {
            diffs.push("domains".into());
        }
        if f.local_base != l.frame.local_base {
            diffs.push("local base".into());
        }
        if p.ladder_caps != l.ladder_caps {
            diffs.push(format!(
                "ladder caps {:?} vs {:?}",
                p.ladder_caps, l.ladder_caps
            ));
        }
        if p.commit_labels != l.labels {
            diffs.push("labels".into());
        }
        let today_prepared: Vec<_> = p
            .prepared()
            .iter()
            .map(|x| {
                (
                    x.group,
                    x.tables.clone(),
                    x.vars.clone(),
                    format!("{:?}", x.layout),
                    format!("{:?}", x.domain),
                )
            })
            .collect();
        let lean_prepared: Vec<_> = l
            .prepared
            .iter()
            .map(|x| {
                (
                    x.group,
                    x.tables.clone(),
                    x.vars.clone(),
                    format!("{:?}", x.layout),
                    format!("{:?}", x.domain),
                )
            })
            .collect();
        if today_prepared != lean_prepared {
            diffs.push(format!(
                "prepared stacks {:?} vs {:?}",
                today_prepared
                    .iter()
                    .map(|x| (x.0, x.1.clone()))
                    .collect::<Vec<_>>(),
                lean_prepared
                    .iter()
                    .map(|x| (x.0, x.1.clone()))
                    .collect::<Vec<_>>()
            ));
        }
        match &p.local {
            None => {
                if !l.classes.is_empty() {
                    diffs.push("local on one side".into());
                }
            }
            Some(local) => {
                if local.digests != l.digests {
                    let which: Vec<String> = local
                        .digests
                        .iter()
                        .zip(&l.digests)
                        .enumerate()
                        .filter(|(_, (a, b))| a != b)
                        .map(|(k, _)| l.frame.names[l.frame.stacks.order[k]].clone())
                        .collect();
                    diffs.push(format!("digests differ: {which:?}"));
                }
                if local.classes.len() != l.classes.len() {
                    diffs.push("class count".into());
                }
                for (g, (a, b)) in local.classes.iter().zip(&l.classes).enumerate() {
                    match (a, b) {
                        (None, None) => {}
                        (Some(a), Some(b)) => {
                            let sig = |c: &GroupClasses| {
                                let side = |s: &super::super::whir_batch::ClassShapes| {
                                    (
                                        s.members.clone(),
                                        s.buses.iter().map(Vec::len).collect::<Vec<_>>(),
                                        s.buses
                                            .iter()
                                            .flatten()
                                            .map(|i| (i.bus_id, i.elements.len()))
                                            .collect::<Vec<_>>(),
                                        format!("{:?}", s.plan),
                                    )
                                };
                                (c.tables, side(&c.global), side(&c.local))
                            };
                            if sig(a) != sig(b) {
                                diffs.push(format!("group {g} class split"));
                            } else if !same_buses(&a.global.buses, &b.global.buses)
                                || !same_buses(&a.local.buses, &b.local.buses)
                            {
                                diffs.push(format!("group {g} class split constants"));
                            }
                        }
                        _ => diffs.push(format!("group {g} local on one side")),
                    }
                }
            }
        }
    }
    (today.map(|_| ()), lean.map(|_| ()), diffs)
}

/// The lean plan's laps since the last take (keyed frame + description, labels, governance,
/// local digests + class split): medians in ms.
pub fn take_lean_laps() -> String {
    let v = LEAN_LAPS.with(|l| std::mem::take(&mut *l.borrow_mut()));
    if v.is_empty() {
        return String::new();
    }
    let names = [
        "frame+desc",
        "labels",
        "governance+prepared",
        "local+classes",
    ];
    names
        .iter()
        .enumerate()
        .map(|(k, n)| {
            let mut x: Vec<f64> = v.iter().map(|l| l[k]).collect();
            format!("{n} {:.2}", median(&mut x) * 1e3)
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// The lean plan's time on `statement`, `iters` times: median seconds.
pub fn time_lean(
    table: &ShapeTable,
    statement: BlockStatement<'_>,
    iters: usize,
) -> Result<f64, String> {
    let _ = take_lean_laps();
    let mut v = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t = Instant::now();
        let p = lean_plan(table, statement)?;
        v.push(t.elapsed().as_secs_f64());
        drop(p);
    }
    Ok(median(&mut v))
}

/// The prepared roots today's plan commits for `statement` (one per ELF on the corpus).
pub fn roots_of(
    elf: &[u8],
    statement: BlockStatement<'_>,
) -> Result<Vec<(usize, Vec<Commitment>)>, String> {
    let format = BlockFormat::DEFAULT;
    let opts = super::super::proof::block_base_options_under(&format.zf);
    let p = super::super::levels::level_plan_with(
        elf.into(),
        &opts,
        &format,
        statement,
        PreparedRootsFrom::Commit,
        None,
        false,
    )?;
    let _ = take_plan_split();
    Ok(p.prepared()
        .iter()
        .map(|p| (p.group, p.roots.clone()))
        .collect())
}

/// The statement faults: each a mutant of `s` and its name.
pub fn faults(s: &OwnedBlockStatement) -> Vec<(&'static str, OwnedBlockStatement)> {
    let mut out = Vec::new();
    let n = s.table_num_vars.len();
    let mut m = s.clone();
    m.table_num_vars[n - 1] = m.table_num_vars[n - 1].wrapping_add(1);
    out.push(("last table height +1", m));
    let mut m = s.clone();
    m.table_num_vars[0] = m.table_num_vars[0].wrapping_add(1);
    out.push(("first table height +1", m));
    let mut m = s.clone();
    m.table_num_vars[n / 2] = m.table_num_vars[n / 2].saturating_sub(1);
    out.push(("middle table height -1", m));
    let mut m = s.clone();
    m.table_num_vars[n / 3] = 30;
    out.push(("a table at 2^30", m));
    if s.groups.len() > 1 {
        let mut m = s.clone();
        let t = m.groups[0].pop().unwrap();
        m.groups[1].push(t);
        out.push(("a table moved to the next group", m));
        let mut m = s.clone();
        let a = m.groups[0][0];
        let last = m.groups.len() - 1;
        m.groups[0][0] = m.groups[last][0];
        m.groups[last][0] = a;
        out.push(("first tables of first and last group swapped", m));
        let mut m = s.clone();
        let g = m.groups.remove(0);
        m.groups.push(g);
        out.push(("first group moved last", m));
        let mut m = s.clone();
        let g = m.groups.pop().unwrap();
        m.groups[0].extend(g);
        out.push(("last group merged into the first", m));
    }
    let mut m = s.clone();
    m.groups[0].push(0);
    out.push(("a table stated twice", m));
    let mut m = s.clone();
    m.table_num_vars.push(16);
    out.push(("one height too many", m));
    let mut m = s.clone();
    m.public_output.push(0);
    out.push(("public output one byte longer", m));
    let mut m = s.clone();
    m.num_private_input_pages += 1;
    out.push(("one more private input page", m));
    if !s.runtime_page_ranges.is_empty() {
        let mut m = s.clone();
        m.runtime_page_ranges.pop();
        out.push(("one runtime page range fewer", m));
    }
    let mut m = s.clone();
    m.word_memory[0] += 1;
    out.push(("word memory count +1", m));
    let mut m = s.clone();
    m.split = Some([1, 0, 0, 0, 0]);
    out.push(("a split record", m));
    out
}

/// [`Shapes::classes`] over the group's members: the same split and plans; each member's class
/// buses are its own interaction shapes (an instance kind's from the statement) filtered to the
/// class (`interaction_shapes` maps interaction by interaction, and `split_by_class` keeps their
/// order), so no interaction is probed again.
fn lean_classes(
    members: &[Member<'_>],
    buses: &[u64],
    planning: BatchedPlanning,
) -> Result<GroupClasses, String> {
    let statements: Vec<_> = members
        .iter()
        .map(|m| m.entry.layout().statement())
        .collect();
    let class = |local: bool| -> Result<super::super::whir_batch::ClassShapes, String> {
        let split =
            stark::multilinear_table::batched::ClassTables::split(&statements, buses, local);
        let class_statements = split
            .statements(&statements)
            .map_err(|e| format!("a class's statements: {e:?}"))?;
        let shapes: Vec<stark::multilinear_table::ArgueShape> = class_statements
            .iter()
            .map(stark::multilinear_table::ArgueShape::of)
            .collect();
        let plan = stark::multilinear_table::argue_plan_packed(
            &shapes,
            planning.bin_log_cells,
            planning.pack,
        );
        let class_buses = split
            .members
            .iter()
            .map(|&t| {
                members[t]
                    .buses
                    .iter()
                    .zip(statements[t].interactions)
                    .filter(|(_, i)| buses.contains(&i.bus_id) == local)
                    .map(|(shape, _)| shape.clone())
                    .collect()
            })
            .collect();
        Ok(super::super::whir_batch::ClassShapes {
            members: split.members,
            buses: class_buses,
            plan,
        })
    };
    Ok(GroupClasses {
        tables: members.len(),
        global: class(false)?,
        local: class(true)?,
        src: None,
    })
}

/// Two classes' bus shapes equal in every field: bus ids, numerators and elements, terms AND
/// constants (an instance table's constants are per block).
fn same_buses(
    a: &[Vec<InteractionShape<GoldilocksExtension>>],
    b: &[Vec<InteractionShape<GoldilocksExtension>>],
) -> bool {
    let affine = |x: &multilinear::logup::Affine<GoldilocksExtension>,
                  y: &multilinear::logup::Affine<GoldilocksExtension>| {
        x.terms() == y.terms() && x.constant_term() == y.constant_term()
    };
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            x.len() == y.len()
                && x.iter().zip(y).all(|(p, q)| {
                    p.bus_id == q.bus_id
                        && affine(&p.numerator, &q.numerator)
                        && p.elements.len() == q.elements.len()
                        && p.elements
                            .iter()
                            .zip(&q.elements)
                            .all(|(e, f)| affine(e, f))
                })
        })
}

// ====================== design B's key-path plan, compared ======================

/// Two groups' class splits: their signature (members, bus ids, element counts, plans), then every
/// bus field, constants included ([`same_buses`]).
fn classes_diff(
    a: &[Option<std::sync::Arc<GroupClasses>>],
    b: &[Option<std::sync::Arc<GroupClasses>>],
) -> Vec<String> {
    let mut diffs = Vec::new();
    if a.len() != b.len() {
        diffs.push(format!("class count {} vs {}", a.len(), b.len()));
    }
    let sig = |c: &GroupClasses| {
        let side = |s: &super::super::whir_batch::ClassShapes| {
            (
                s.members.clone(),
                s.buses.iter().map(Vec::len).collect::<Vec<_>>(),
                s.buses
                    .iter()
                    .flatten()
                    .map(|i| (i.bus_id, i.elements.len()))
                    .collect::<Vec<_>>(),
                format!("{:?}", s.plan),
            )
        };
        (c.tables, side(&c.global), side(&c.local))
    };
    for (g, (a, b)) in a.iter().zip(b).enumerate() {
        match (a, b) {
            (None, None) => {}
            (Some(a), Some(b)) => {
                if sig(a) != sig(b) {
                    diffs.push(format!("group {g} class split"));
                } else if !same_buses(&a.global.buses, &b.global.buses)
                    || !same_buses(&a.local.buses, &b.local.buses)
                {
                    diffs.push(format!("group {g} class split constants"));
                }
            }
            _ => diffs.push(format!("group {g} local on one side")),
        }
    }
    diffs
}

/// Every field of two verifier plans that the design-B key path reads, compared (`today`: the
/// full derivation, [`PreparedRootsFrom::Verifier`]; `lean`: [`PreparedRootsFrom::VerifierLean`]):
/// the frame's order, sizes, shapes, stack layouts and domains, the statement's calls and output,
/// the groups, the prepared stacks (roots included), the partition, the labels, the ladder caps,
/// the statement's identity and the local lookups (buses, digests, class
/// splits with their constants). Not the group costs: the lean plan derives none.
pub(crate) fn compare_verifier_plans(today: &WhirBlockPlan, lean: &WhirBlockPlan) -> Vec<String> {
    // Every field by name: a new one does not compile here until it is compared below or joins
    // the second list, the fields that may differ.
    let WhirBlockPlan {
        frame,
        statement_calls: _,
        greedy_lean_tail: _,
        cap_mux: _,
        public_output: _,
        groups: _,
        prepared: _,
        partition: _,
        commit_labels: _,
        leaf_query: _,
        id: _,
        local: _,
        ladder_caps: _,
        // Not compared: the root cache's bookkeeping, and the costs and measured rows, which the
        // lean plan leaves at zero and one leaf's partition does not read.
        pending_roots: _,
        recent_roots: _,
        costs: _,
        cost_parts: _,
        loads: _,
        front: _,
        #[cfg(test)]
            interned_literals_for_test: _,
    } = today;
    let crate::block_whir::BlockFrame {
        tag: _,
        shapes: _,
        config: _,
        order: _,
        sizes: _,
        stack_layouts: _,
        domains: _,
        local_base: _,
        proof_options: _,
        split: _,
        // Not compared: both plans build them by the one `block_frame_laps` from the statement and
        // the ELF. What the plans read of the AIRs is in the shapes and the local lookups below.
        decoded: _,
        page_configs: _,
        page_tables: _,
        airs: _,
    } = frame;
    let mut diffs = Vec::new();
    let mut check = |name: &str, same: bool| {
        if !same {
            diffs.push(name.to_string());
        }
    };
    let (f, l) = (&today.frame, &lean.frame);
    check("tag", f.tag == l.tag);
    check(
        "chain config",
        format!("{:?}", f.config) == format!("{:?}", l.config),
    );
    check(
        "proof options",
        format!("{:?}", f.proof_options) == format!("{:?}", l.proof_options),
    );
    check(
        "pair split",
        format!("{:?}", f.split) == format!("{:?}", l.split),
    );
    check("order", f.order == l.order);
    check("sizes", f.sizes == l.sizes);
    check("shapes", f.shapes == l.shapes);
    check(
        "stack layouts",
        format!("{:?}", f.stack_layouts) == format!("{:?}", l.stack_layouts),
    );
    check(
        "domains",
        format!("{:?}", f.domains) == format!("{:?}", l.domains),
    );
    check("local base", f.local_base == l.local_base);
    check(
        "statement calls",
        today.statement_calls == lean.statement_calls,
    );
    check("public output", today.public_output == lean.public_output);
    check("groups", today.groups == lean.groups);
    check(
        "cap mux",
        format!("{:?}", today.cap_mux) == format!("{:?}", lean.cap_mux),
    );
    check(
        "greedy lean tail",
        today.greedy_lean_tail == lean.greedy_lean_tail,
    );
    check(
        "leaf query",
        format!("{:?}", today.leaf_query) == format!("{:?}", lean.leaf_query),
    );
    check("id", today.id == lean.id);
    let prepared = |p: &WhirBlockPlan| -> Vec<String> {
        p.prepared
            .iter()
            .map(|x| {
                format!(
                    "{} {:?} {:?} {:?} {:?} {:?}",
                    x.group, x.tables, x.vars, x.roots, x.layout, x.domain
                )
            })
            .collect()
    };
    check("prepared stacks", prepared(today) == prepared(lean));
    check("partition", today.partition == lean.partition);
    check("labels", today.commit_labels == lean.commit_labels);
    if today.ladder_caps != lean.ladder_caps {
        diffs.push(format!(
            "ladder caps {:?} vs {:?}",
            today.ladder_caps, lean.ladder_caps
        ));
    }
    match (&today.local, &lean.local) {
        (None, None) => {}
        (Some(a), Some(b)) => {
            if a.buses != b.buses {
                diffs.push("local buses".into());
            }
            if a.digests != b.digests {
                diffs.push("local digests".into());
            }
            diffs.extend(classes_diff(&a.classes, &b.classes));
        }
        _ => diffs.push("local lookups on one side".into()),
    }
    diffs
}

/// Design B's key-path plan against the full verifier plan on `statement`, both under the
/// release verifier key `key` (strict roots): `(today, lean, differences, today's seconds, the
/// lean plan's seconds)`; the lean plan reads [`release_table`].
pub fn compare_key_plans(
    elf: &[u8],
    statement: BlockStatement<'_>,
    key: &crate::lfm::verifier_key::VerifierKey,
) -> (
    Result<(), String>,
    Result<(), String>,
    Vec<String>,
    f64,
    f64,
) {
    let format = BlockFormat::DEFAULT;
    let opts = super::super::proof::block_base_options_under(&format.zf);
    let derive = |roots: PreparedRootsFrom<'_>| {
        let t = Instant::now();
        let plan = super::super::levels::level_plan_with(
            elf.into(),
            &opts,
            &format,
            statement,
            roots,
            Some(super::super::merkle_cap::CapMux::Packed),
            false,
        );
        let _ = take_plan_split();
        (plan, t.elapsed().as_secs_f64())
    };
    let table = match release_table(elf) {
        Ok(t) => t,
        Err(e) => return (Err(e.clone()), Err(e), Vec::new(), 0.0, 0.0),
    };
    let (today, today_s) = derive(PreparedRootsFrom::Verifier(KeyMode::Strict(key)));
    let (lean, lean_s) = derive(PreparedRootsFrom::VerifierLean(KeyMode::Strict(key), table));
    let diffs = match (&today, &lean) {
        (Ok(a), Ok(b)) => compare_verifier_plans(a, b),
        _ => Vec::new(),
    };
    (today.map(|_| ()), lean.map(|_| ()), diffs, today_s, lean_s)
}

/// Whether this build can compare level 1's rows ([`compare_key_rows`], `lean_plan keyplan` with
/// `LP_ROWS=1`): one side is the level-1 walk's, which only a build with the design B features has.
/// A tool asks it before its first job.
pub fn key_rows_have_the_walk() -> Result<(), String> {
    if cfg!(all(feature = "canon-tiers", not(feature = "blake2b-320"))) {
        return Ok(());
    }
    Err(
        "level 1's rows by the walk (LP_ROWS=1) need design B's walk, which only a BLAKE3 build \
         with the feature designb-v3 has (no blake2b-320 build does): refused"
            .into(),
    )
}

/// Level 1's rows by chip both ways on `statement` under the release verifier key `key` and the
/// design B ROM `LAMBDA_DESIGNB_KEY` names: the count pass's over the full plan
/// ([`WhirBlockPlan::count_parts`], `pieces::plan_pieces`) and the walk's schedule's over the lean
/// plan (`LeafSchedule::totals`, the key path's): `(count, walk, count seconds, walk seconds)`.
/// Refused before any work in a build without the walk ([`key_rows_have_the_walk`]).
#[cfg(not(feature = "blake2b-320"))]
pub fn compare_key_rows(
    elf: &[u8],
    statement: BlockStatement<'_>,
    key: &crate::lfm::verifier_key::VerifierKey,
) -> Result<(Vec<usize>, Vec<usize>, f64, f64), String> {
    key_rows_have_the_walk()?;
    let format = BlockFormat::DEFAULT;
    let opts = super::super::proof::block_base_options_under(&format.zf);
    let rom = super::super::designb_host::verify::release_key()?
        .ok_or("no design B ROM (LAMBDA_DESIGNB_KEY)")?;
    let table = release_table(elf)?;
    let derive = |roots: PreparedRootsFrom<'_>| {
        let plan = super::super::levels::level_plan_with(
            elf.into(),
            &opts,
            &format,
            statement,
            roots,
            Some(super::super::merkle_cap::CapMux::Packed),
            false,
        );
        let _ = take_plan_split();
        plan
    };
    let today = derive(PreparedRootsFrom::Verifier(KeyMode::Strict(key)))?;
    let t = Instant::now();
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
    let counts = today.count_parts(PartsOf::Closed, workers)?;
    let pieces =
        super::super::pieces::plan_pieces(&counts, today.closed_block_builder().b3_lean())?;
    let count_s = t.elapsed().as_secs_f64();
    drop(today);
    let lean = derive(PreparedRootsFrom::VerifierLean(KeyMode::Strict(key), table))?;
    let t = Instant::now();
    // A diagnostic walk: no verify entry's K / C pin, so no bundle (review R-KCREPLAY-RO C2).
    let sched =
        super::super::designb_host::verify::level1_schedule(&lean, PartsOf::Closed, rom, None)?;
    let walk = sched.totals(rom)?;
    let walk_s = t.elapsed().as_secs_f64();
    Ok((pieces.totals.to_vec(), walk.to_vec(), count_s, walk_s))
}

/// Design B change U census: level 1's rows by chip by the count pass under the strict release
/// verifier key `key`, then its tier key ([`super::super::levels::designb_tier_key`]):
/// `(tier key, level 1's id, rows by chip, level 2's instructions when asked, seconds)`.
#[cfg(not(feature = "blake2b-320"))]
#[allow(clippy::type_complexity)]
pub fn tier_key_census(
    elf: &[u8],
    statement: BlockStatement<'_>,
    key: &crate::lfm::verifier_key::VerifierKey,
    level2: bool,
) -> Result<
    (
        String,
        multilinear::whir_commit::Commitment,
        Vec<usize>,
        Option<Vec<crate::lfm::instr::Instr>>,
        f64,
    ),
    String,
> {
    let format = BlockFormat::DEFAULT;
    let opts = super::super::proof::block_base_options_under(&format.zf);
    let t = Instant::now();
    let plan = super::super::levels::level_plan_with(
        elf.into(),
        &opts,
        &format,
        statement,
        PreparedRootsFrom::Verifier(KeyMode::Strict(key)),
        Some(super::super::merkle_cap::CapMux::Packed),
        false,
    )?;
    let _ = take_plan_split();
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
    let counts = plan.count_parts(PartsOf::Closed, workers)?;
    let pieces = super::super::pieces::plan_pieces(&counts, plan.closed_block_builder().b3_lean())?;
    let (key, id, instrs) = super::super::levels::designb_tier_key(&plan, pieces.totals, level2)?;
    Ok((
        key,
        id,
        pieces.totals.to_vec(),
        instrs,
        t.elapsed().as_secs_f64(),
    ))
}

/// ★ Design B change U, the release's tier file builder ([`crate::lfm::designb_tier`]): every
/// statement's level-1 tier (level 1's rows by chip by the count pass under the strict release
/// verifier key, its shape as the verifier's key path builds it), each new tier's chain derived,
/// admitted and committed once.
#[cfg(not(feature = "blake2b-320"))]
pub struct TierBuilder {
    compression: crate::lfm::last_level::ProofCompression,
    entries: Vec<crate::lfm::designb_tier::TierEntry>,
    seen: std::collections::BTreeSet<Vec<u8>>,
    /// Every statement's level-1 rows by chip (the ceilings' input).
    totals: Vec<[usize; crate::lfm::compiler::NUM_CHIPS]>,
    /// The last statement's plan: the synthetic ceilings' (its identity enters no upper level).
    anchor: Option<WhirBlockPlan>,
    /// The level-1 rows of the statement last anchored on ([`Self::anchor_on`]).
    #[cfg(feature = "designb-v3")]
    anchor_rows: Option<[usize; crate::lfm::compiler::NUM_CHIPS]>,
}

#[cfg(not(feature = "blake2b-320"))]
impl TierBuilder {
    /// A builder under compression `code` (the cli's `--compression`).
    pub fn new(code: u8) -> Result<Self, String> {
        if !crate::lfm::designb_tier::TIER_KEY {
            return Err("the tier file is built by a change-U build (feature designb-v3)".into());
        }
        let compression = crate::lfm::last_level::ProofCompression::from_compression_code(code)?;
        // No verifier takes a chain that ends in design W's old last level, so no file states one.
        crate::lfm::last_level::refuse_w_before_grind(compression.last())?;
        Ok(Self {
            compression,
            entries: Vec::new(),
            seen: Default::default(),
            totals: Vec::new(),
            anchor: None,
            #[cfg(feature = "designb-v3")]
            anchor_rows: None,
        })
    }

    /// The tier of level-1 rows `totals` on `plan`, its chain built when new: `(new, tier rows)`.
    fn add_totals(
        &mut self,
        plan: &WhirBlockPlan,
        totals: [usize; crate::lfm::compiler::NUM_CHIPS],
    ) -> Result<(bool, u64), String> {
        let (_rows, build) =
            super::super::levels::level1_shape_for_tiers(plan, totals, self.compression)?;
        let tier = crate::lfm::designb_tier::level1_tier(&build.artifacts);
        let bytes = crate::lfm::designb_tier::tier_bytes(&tier);
        let rows = crate::lfm::designb_tier::tier_rows(&tier);
        if self.seen.contains(&bytes) {
            return Ok((false, rows));
        }
        let entry = super::super::levels::designb_tier_entry(plan, totals, self.compression)?;
        if entry.l1 != tier {
            return Err("the tier chain's level-1 tier is not the shape's".into());
        }
        self.seen.insert(bytes);
        self.entries.push(entry);
        Ok((true, rows))
    }

    /// `statement`'s level-1 rows by chip recorded for the ceilings, no tier built.
    pub fn add_totals_only(
        &mut self,
        elf: &[u8],
        statement: BlockStatement<'_>,
        key: &crate::lfm::verifier_key::VerifierKey,
    ) -> Result<(), String> {
        let (plan, totals) = level1_totals(elf, statement, key)?;
        self.totals.push(totals);
        self.anchor = Some(plan);
        Ok(())
    }

    /// Ceiling tiers over every statement added so far: the prefix maxima of their rows by chip
    /// (statements ordered by total rows; each prefix's componentwise maximum), then `rungs` rungs
    /// above the largest, each 2^(1/4) more on every chip; of those, the ones of shard
    /// `shard.0` of `shard.1` (by index). Each new tier's chain is built.
    /// Returns `(candidates, new tiers)`.
    pub fn ceilings(
        &mut self,
        rungs: u32,
        shard: (usize, usize),
    ) -> Result<(usize, usize), String> {
        let plan = self
            .anchor
            .take()
            .ok_or("no statement added: no plan for the ceilings")?;
        let mut candidates = self.prefix_maxima();
        let m = candidates.last().copied().unwrap_or_default();
        for k in 1..=rungs {
            let f = 2f64.powf(f64::from(k) / 4.0);
            candidates.push(m.map(|x| (x as f64 * f).ceil() as usize));
        }
        let mut new = 0;
        for (_, c) in candidates
            .iter()
            .enumerate()
            .filter(|(i, _)| i % shard.1.max(1) == shard.0)
        {
            match self.add_totals(&plan, *c) {
                Ok((true, _)) => new += 1,
                Ok((false, _)) => {}
                Err(e) => eprintln!("TIERBUILD ceiling {c:?} ERROR {e}"),
            }
        }
        self.anchor = Some(plan);
        Ok((candidates.len(), new))
    }

    /// The statements' rows by chip ordered by total rows: each prefix's componentwise maximum.
    fn prefix_maxima(&self) -> Vec<[usize; crate::lfm::compiler::NUM_CHIPS]> {
        let mut order = self.totals.clone();
        order.sort_by_key(|t| t.iter().sum::<usize>());
        let mut out: Vec<[usize; crate::lfm::compiler::NUM_CHIPS]> = Vec::new();
        let mut m = [0usize; crate::lfm::compiler::NUM_CHIPS];
        for t in &order {
            for (a, &b) in m.iter_mut().zip(t) {
                *a = (*a).max(b);
            }
            if out.last() != Some(&m) {
                out.push(m);
            }
        }
        out
    }

    /// Every template of the last statement's level 1, derived
    /// ([`derived_bodies`](crate::lfm::designb_host::verify::derived_bodies)).
    #[cfg(feature = "designb-v3")]
    pub(crate) fn anchor_bodies(&self) -> Result<crate::lfm::designb_host::RomMap, String> {
        let plan = self.anchor.as_ref().ok_or("no statement added: no plan")?;
        crate::lfm::designb_host::verify::derived_bodies(plan)
    }

    /// The builder anchored on `statement`'s plan for tiers built from rows alone (the plan gives
    /// the round form; its identity enters no upper level under change U).
    pub fn anchor_on(
        &mut self,
        elf: &[u8],
        statement: BlockStatement<'_>,
        key: &crate::lfm::verifier_key::VerifierKey,
    ) -> Result<(), String> {
        let (plan, _rows) = level1_totals(elf, statement, key)?;
        self.anchor = Some(plan);
        #[cfg(feature = "designb-v3")]
        {
            self.anchor_rows = Some(_rows);
        }
        Ok(())
    }

    /// What to say of the statement anchored on if it has more level-1 rows than its size explains
    /// ([`crate::lfm::ladder::excess`]).
    #[cfg(feature = "designb-v3")]
    pub(crate) fn anchor_excess(&self) -> Option<String> {
        let (plan, rows) = (self.anchor.as_ref()?, self.anchor_rows.as_ref()?);
        crate::lfm::ladder::excess(rows, plan.size())
    }

    /// Refuses tier file `file` if no entry has room for the statement anchored on: its proof would be
    /// refused.
    #[cfg(feature = "designb-v3")]
    pub(crate) fn anchor_fits(
        &self,
        file: &crate::lfm::designb_tier::TierFile,
    ) -> Result<(), String> {
        let anchored = self.anchor.as_ref().zip(self.anchor_rows);
        let (plan, rows) = anchored.ok_or("no anchor: no plan")?;
        let needs = super::super::levels::level1_needs(plan, rows, self.compression)?;
        match file.cover(&needs) {
            Some(_) => Ok(()),
            None => Err(format!(
                "no entry of the tier file has room for level 1's rows ({rows:?}), so no proof of this \
                 run would verify{}: refused",
                match self.compression {
                    crate::lfm::last_level::ProofCompression::One =>
                        ". Compression 1 proves small runs only: take 2, 3 or 4",
                    _ => "",
                }
            )),
        }
    }

    /// The builder anchored on the run of `elf` on no input ([`Self::anchor_on`]): which program it is
    /// changes no entry.
    #[cfg(feature = "designb-v3")]
    pub fn anchor_on_run(&mut self, elf: &[u8]) -> Result<(), String> {
        let program = executor::elf::Elf::load(elf).map_err(|e| format!("ELF: {e}"))?;
        let statement =
            crate::tables::trace_builder::estimate::counted_statement(&program, Vec::new())
                .map_err(|e| e.to_string())?;
        let key = crate::lfm::verifier_key::VerifierKey::from_elf(elf)?;
        self.anchor_on(elf, statement.view(), &key)
    }

    /// The sizes of the VM's own tier file ([`crate::lfm::ladder`]) that have a tier of their own, each
    /// with the rows of that tier, the smallest first.
    #[cfg(feature = "designb-v3")]
    pub fn ladder(&self) -> Result<Vec<(u64, [usize; crate::lfm::compiler::NUM_CHIPS])>, String> {
        let sizes = self.ladder_tiers()?;
        Ok(sizes
            .into_iter()
            .map(|(rows, size, _)| (rows, size))
            .collect())
    }

    /// [`Self::ladder`], each size with its tier's key.
    #[cfg(feature = "designb-v3")]
    #[allow(clippy::type_complexity)]
    pub(crate) fn ladder_tiers(
        &self,
    ) -> Result<Vec<(u64, [usize; crate::lfm::compiler::NUM_CHIPS], Vec<u8>)>, String> {
        let plan = self.anchor.as_ref().ok_or("no anchor: no plan")?;
        let mut seen = std::collections::BTreeSet::new();
        let mut out = Vec::new();
        for size in crate::lfm::ladder::sizes() {
            let (_, build) =
                super::super::levels::level1_shape_for_tiers(plan, size, self.compression)?;
            let tier = crate::lfm::designb_tier::level1_tier(&build.artifacts);
            let key = crate::lfm::designb_tier::tier_bytes(&tier);
            if seen.insert(key.clone()) {
                out.push((crate::lfm::designb_tier::tier_rows(&tier), size, key));
            }
        }
        out.sort();
        Ok(out)
    }

    /// Every tier of tier file `bytes` marked as built (none entered here): the tiers a resumed
    /// or later build skips. Returns the entries read.
    pub fn seed(&mut self, bytes: &[u8]) -> Result<usize, String> {
        let f = crate::lfm::designb_tier::TierFile::from_bytes(bytes)?;
        for e in &f.entries {
            self.seen
                .insert(crate::lfm::designb_tier::tier_bytes(&e.l1));
        }
        Ok(f.entries.len())
    }

    /// The ceiling candidates of rows `totals` in build order: the componentwise maximum, `rungs`
    /// rungs above it (each 2^(1/4) more on every chip), then every `step`-th prefix maximum below
    /// it (statements ordered by total rows; each prefix's componentwise maximum), the largest
    /// first.
    pub fn ceiling_candidates(
        totals: &[[usize; crate::lfm::compiler::NUM_CHIPS]],
        rungs: u32,
        step: usize,
    ) -> Vec<[usize; crate::lfm::compiler::NUM_CHIPS]> {
        let mut order = totals.to_vec();
        order.sort_by_key(|t| t.iter().sum::<usize>());
        let mut prefix: Vec<[usize; crate::lfm::compiler::NUM_CHIPS]> = Vec::new();
        let mut m = [0usize; crate::lfm::compiler::NUM_CHIPS];
        for t in &order {
            for (a, &b) in m.iter_mut().zip(t) {
                *a = (*a).max(b);
            }
            if prefix.last() != Some(&m) {
                prefix.push(m);
            }
        }
        let mut out = vec![m];
        for k in 1..=rungs {
            let f = 2f64.powf(f64::from(k) / 4.0);
            out.push(m.map(|x| (x as f64 * f).ceil() as usize));
        }
        let below = prefix.len().saturating_sub(1);
        out.extend(
            prefix[..below]
                .iter()
                .rev()
                .enumerate()
                .filter(|(i, _)| (i + 1) % step.max(1) == 0)
                .map(|(_, c)| *c),
        );
        out
    }

    /// Rows `c`'s tier on the anchor, its chain built when new: `Ok(Some((tier rows, a tier
    /// file of that one entry)))`, or `Ok(None)` when the tier is built already.
    pub fn build_one(
        &mut self,
        c: [usize; crate::lfm::compiler::NUM_CHIPS],
    ) -> Result<Option<(u64, Vec<u8>)>, String> {
        let plan = self
            .anchor
            .take()
            .ok_or("no anchor: no plan for the tier")?;
        let r = self.add_totals(&plan, c);
        self.anchor = Some(plan);
        let (new, rows) = r?;
        if !new {
            return Ok(None);
        }
        let entry = self.entries.pop().ok_or("the new entry")?;
        let (stop, last) = (self.compression.stop(), self.compression.last());
        let file = crate::lfm::designb_tier::TierFile::new(
            crate::lfm::designb_tier::TierFile::rule(stop, last),
            vec![entry],
        )?;
        Ok(Some((rows, file.to_bytes())))
    }

    /// Entry `index` of tier file `bytes` rebuilt under this build's chain rule from its key
    /// alone: `(what the rebuild did to the last level, a tier file of that one entry)`. The file
    /// is a one-card file (keyed by level 1's tier), a range file (the join's tier) or, with its W
    /// list `w_list`, design W's range file (a pair of wrap shapes); its rule must be this build's,
    /// with or without the last level's recut. Only the cut of the last level may differ: the
    /// rebuilt chain's last program, at the tables the entry states, must give the entry's closing
    /// roots and identity ([`super::super::levels::holds_old_last`]); the rebuild keeps the level
    /// count, the identity of every level below the last, the last level's chip tables and the lean
    /// rows it had, and an entry it does not recut is the old one whole.
    pub fn rebuild_entry(
        &self,
        bytes: &[u8],
        index: usize,
        w_list: Option<&[u8]>,
    ) -> Result<(String, Vec<u8>), String> {
        use crate::lfm::cluster_levels as cl;
        use crate::lfm::designb_tier::TierFile;
        let plan = self
            .anchor
            .as_ref()
            .ok_or("no anchor: no plan for the tier")?;
        let list = w_list.map(cl::WList::from_bytes).transpose()?;
        let file = TierFile::from_bytes(bytes)?;
        let old = file.entries.get(index).ok_or("no such tier entry")?;
        let bits = cl::WPlanBits::of(plan);
        let (rule, leaves, old_last) = self.rebuilt_rule(&file, list.as_ref(), &bits)?;
        let held = crate::lfm::designb_tier::OldEntry {
            entry: old,
            last: old_last,
        };
        let new = match &list {
            Some(list) => {
                w_release_reads_no_list()?;
                cl::set_w_release();
                cl::w_range_entry_of_list(&bits, held, list, leaves, self.compression)?
            }
            None if file.first == 2 => {
                cl::range_tier_entry_of_shape(plan, held, leaves, self.compression)?
            }
            None => super::super::levels::tier_entry_of_shape(plan, held, self.compression)?,
        };
        let regrind = old_last != self.compression.last();
        let line = moves_only_the_last_cut(old, &new, regrind)
            .map_err(|e| format!("entry {index}: {e}"))?;
        let file = TierFile::new_at(file.first, rule, vec![new])?;
        Ok((line, file.to_bytes()))
    }

    /// Refuses one-card tier file `file` unless every entry is, whole, the one this build makes for
    /// its key.
    #[cfg_attr(not(feature = "designb-v3"), allow(dead_code))]
    pub(crate) fn holds_entries(
        &self,
        file: &crate::lfm::designb_tier::TierFile,
    ) -> Result<(), String> {
        let plan = self
            .anchor
            .as_ref()
            .ok_or("no anchor: no plan for the tier")?;
        for (i, entry) in file.entries.iter().enumerate() {
            let held = crate::lfm::designb_tier::OldEntry {
                entry,
                last: self.compression.last(),
            };
            let rows = crate::lfm::designb_tier::tier_rows(&entry.l1);
            let named = |e: String| format!("tier entry {i} ({rows} rows): {e}");
            let made = super::super::levels::tier_entry_of_shape(plan, held, self.compression)
                .map_err(named)?;
            if made != *entry {
                return Err(named(
                    "not the entry this build makes for its shape: refused".into(),
                ));
            }
            eprintln!("TIER ENTRY {i} of {rows} rows: built again, equal");
        }
        Ok(())
    }

    /// The rule a rebuild of `file` writes, its leaf count (1: one card) and the last level of the
    /// file's own rule. The rule is this build's, which the file must state with or without the last
    /// level's recut and with or without its query grind ([`LastLevel::grind`]), the two changes a
    /// rebuild of the last levels makes.
    ///
    /// [`LastLevel::grind`]: crate::lfm::last_level::LastLevel::grind
    fn rebuilt_rule(
        &self,
        file: &crate::lfm::designb_tier::TierFile,
        list: Option<&crate::lfm::cluster_levels::WList>,
        bits: &crate::lfm::cluster_levels::WPlanBits,
    ) -> Result<(Vec<u8>, usize, crate::lfm::last_level::LastLevel), String> {
        use crate::lfm::{designb_tier::TierFile, last_level::LastLevel};
        let (stop, last) = (self.compression.stop(), self.compression.last());
        // The rule of a file of `n` leaves (1: one card) whose last level is `last`.
        let rule_of = |last: LastLevel, n: usize| match list {
            _ if n == 1 => TierFile::rule(stop, last),
            Some(list) => crate::lfm::cluster_levels::w_rule(stop, last, n, &list.digest(), bits),
            None => TierFile::range_rule(stop, last, n),
        };
        // The leaf count of a range file is read back from its rule.
        let leaves = match (file.first, list) {
            (1, None) => 1..=1,
            (2, _) => 2..=crate::lfm::levels::MAX_LEVELS,
            _ => return Err("a W list beside a one-card tier file: refused".into()),
        };
        let before_grind = LastLevel {
            grind: None,
            ..last
        };
        [last, before_grind]
            .into_iter()
            .flat_map(|old| leaves.clone().map(move |n| (old, n)))
            .find(|&(old, n)| TierFile::is_rule_or_before_recut(&file.rule, &rule_of(old, n)))
            .map(|(old, n)| (rule_of(last, n), n, old))
            .ok_or_else(|| {
                "the tier file's rule is not this build's, with or without the last level's recut \
                 and query grind: refused"
                    .into()
            })
    }

    /// A one-entry file `done` an earlier run of [`Self::rebuild_entry`] left for entry `index` of
    /// tier file `bytes`: refused unless it states the rule a rebuild writes now and that entry's
    /// key, and moves nothing but the cut of its last level. Its roots are not built again: only
    /// the run that wrote it held them to the old entry.
    pub fn check_rebuilt(
        &self,
        bytes: &[u8],
        index: usize,
        w_list: Option<&[u8]>,
        done: &[u8],
    ) -> Result<String, String> {
        use crate::lfm::cluster_levels as cl;
        use crate::lfm::designb_tier::TierFile;
        let plan = self
            .anchor
            .as_ref()
            .ok_or("no anchor: no plan for the tier")?;
        let list = w_list.map(cl::WList::from_bytes).transpose()?;
        let file = TierFile::from_bytes(bytes)?;
        let old = file.entries.get(index).ok_or("no such tier entry")?;
        let (rule, _, old_last) =
            self.rebuilt_rule(&file, list.as_ref(), &cl::WPlanBits::of(plan))?;
        let done = TierFile::from_bytes(done)?;
        let [new] = &done.entries[..] else {
            return Err(format!(
                "entry {index}: a leftover of {} entries: refused",
                done.entries.len()
            ));
        };
        if done.first != file.first || done.rule != rule {
            return Err(format!(
                "entry {index}: a leftover of another rule: refused"
            ));
        }
        moves_only_the_last_cut(old, new, old_last != self.compression.last())
            .map_err(|e| format!("entry {index}: a leftover: {e}"))
    }

    /// Rows `c`'s level-1 tier on the anchor under the release tier file (`LAMBDA_DESIGNB_TIERS`):
    /// its tier rows when the file has the tier or covers it (padded), the refusal otherwise.
    pub fn covered_rows(&self, c: [usize; crate::lfm::compiler::NUM_CHIPS]) -> Result<u64, String> {
        let plan = self
            .anchor
            .as_ref()
            .ok_or("no anchor: no plan for the tier")?;
        let (_rows, build) =
            super::super::levels::level1_shape_for_tiers(plan, c, self.compression)?;
        Ok(crate::lfm::designb_tier::tier_rows(
            &crate::lfm::designb_tier::level1_tier(&build.artifacts),
        ))
    }

    /// Rows `c`'s own tier on the anchor, nothing built: the rows it holds by group of tables, the
    /// instruction chips' then the lean families'.
    pub fn room_of(&self, c: [usize; crate::lfm::compiler::NUM_CHIPS]) -> Result<Vec<u64>, String> {
        let plan = self
            .anchor
            .as_ref()
            .ok_or("no anchor: no plan for the tier")?;
        let (_rows, build) = super::super::levels::on_own_tiers(|| {
            super::super::levels::level1_shape_for_tiers(plan, c, self.compression)
        })?;
        let tier = crate::lfm::designb_tier::level1_tier(&build.artifacts);
        let sum = |l: &Vec<u32>| l.iter().map(|&n| u64::from(n)).sum();
        Ok(tier.lfm_chunks.iter().chain(&tier.b3l).map(sum).collect())
    }

    /// `statement`'s tier, its chain built when the tier is new: `(new, tier rows, seconds)`.
    pub fn add(
        &mut self,
        elf: &[u8],
        statement: BlockStatement<'_>,
        key: &crate::lfm::verifier_key::VerifierKey,
    ) -> Result<(bool, u64, f64), String> {
        let t = Instant::now();
        let (plan, totals) = level1_totals(elf, statement, key)?;
        let (new, rows) = self.add_totals(&plan, totals)?;
        self.totals.push(totals);
        self.anchor = Some(plan);
        Ok((new, rows, t.elapsed().as_secs_f64()))
    }

    /// The entries so far.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether no entry is built yet.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The tier file's bytes.
    pub fn finish(self) -> Result<Vec<u8>, String> {
        let (stop, last) = (self.compression.stop(), self.compression.last());
        Ok(crate::lfm::designb_tier::TierFile::new(
            crate::lfm::designb_tier::TierFile::rule(stop, last),
            self.entries,
        )?
        .to_bytes())
    }
}

/// What a rebuild did to entry `old`'s last level, `new` being the rebuilt entry; refused where it
/// has another key or moves more than the cut of the last level's lean tables. With `regrind` the
/// rebuild also gives the last level its own query grind: its identity, which hashes the grind,
/// must then move, in a kept shape too, and a kept shape's closing roots must not.
#[cfg(not(feature = "blake2b-320"))]
fn moves_only_the_last_cut(
    old: &crate::lfm::designb_tier::TierEntry,
    new: &crate::lfm::designb_tier::TierEntry,
    regrind: bool,
) -> Result<String, String> {
    fn below(
        e: &crate::lfm::designb_tier::TierEntry,
    ) -> Option<&[multilinear::whir_commit::Commitment]> {
        e.upper_ids.split_last().map(|(_, below)| below)
    }
    let rows = |l: &[u32]| l.iter().map(|&n| u64::from(n)).sum::<u64>();
    if new.l1 != old.l1 {
        return Err("another entry's key: refused".into());
    }
    let kept = new.last == old.last;
    if kept && (new.last_roots != old.last_roots || (!regrind && new != old)) {
        return Err("kept in its shape with another root or identity: refused".into());
    }
    if regrind && new.last_id()? == old.last_id()? {
        return Err("another query grind under the old identity: refused".into());
    }
    if new.levels != old.levels
        || below(new) != below(old)
        || new.last.lfm_chunks != old.last.lfm_chunks
        || new.last.rounds != old.last.rounds
        || new
            .last
            .b3l
            .iter()
            .zip(&old.last.b3l)
            .any(|(n, o)| rows(n) < rows(o))
    {
        return Err("the rebuild moves more than the last level's lean tables: refused".into());
    }
    Ok(format!(
        "levels {} last {} lean {:?} -> {:?}",
        new.levels,
        if kept { "kept" } else { "recut" },
        old.last.b3l,
        new.last.b3l
    ))
}

/// Refusal tests of design B change U: `file` with `statement`'s tier entry changed by `mode`
/// (`drop`: the entry removed; `root`: a byte of its last closing root flipped, its last identity
/// kept; `rootid`: the same flip with the last identity recomputed from the shape and the flipped
/// roots; `swap`: the entry's chain replaced by another entry's). Compression `code`.
#[cfg(not(feature = "blake2b-320"))]
pub fn tier_tamper(
    elf: &[u8],
    statement: BlockStatement<'_>,
    key: &crate::lfm::verifier_key::VerifierKey,
    file: &[u8],
    mode: &str,
    code: u8,
) -> Result<Vec<u8>, String> {
    use crate::lfm::designb_tier::{TierFile, level1_tier};
    let compression = crate::lfm::last_level::ProofCompression::from_compression_code(code)?;
    let (plan, totals) = level1_totals(elf, statement, key)?;
    let (_rows, build) = super::super::levels::level1_shape_for_tiers(&plan, totals, compression)?;
    let tier = level1_tier(&build.artifacts);
    let mut f = TierFile::from_bytes(file)?;
    tamper_entry(&mut f, &tier, mode, compression)?;
    Ok(TierFile::new_at(f.first, f.rule, f.entries)?.to_bytes())
}

/// [`tier_tamper`]'s edit of `f`'s entry of `tier` by `mode`.
fn tamper_entry(
    f: &mut crate::lfm::designb_tier::TierFile,
    tier: &crate::lfm::l1_key::LastShape,
    mode: &str,
    compression: crate::lfm::last_level::ProofCompression,
) -> Result<(), String> {
    let i = f
        .entries
        .iter()
        .position(|e| e.l1 == *tier)
        .ok_or("the statement's tier is not in the file")?;
    match mode {
        "drop" => {
            f.entries.remove(i);
        }
        "root" | "rootid" => {
            let e = &mut f.entries[i];
            e.last_roots[0][0] ^= 1;
            if mode == "rootid" {
                let last = compression.last();
                let levers = super::super::levels::levers_bound(
                    last,
                    super::super::levels::ChainKind::TierClosing,
                    usize::from(e.levels),
                    true,
                );
                let u = |l: &[u32]| l.iter().map(|&n| n as usize).collect::<Vec<usize>>();
                let s = &e.last;
                // The BLAKE2b suites' shape has two more fields (empty here).
                #[cfg_attr(
                    not(any(feature = "blake2b-256", feature = "blake2b-320")),
                    allow(clippy::needless_update)
                )]
                let b3l = crate::lfm::b3l_tables::B3lShape {
                    rounds: u(&s.b3l[0]),
                    heads: u(&s.b3l[1]),
                    muxes: u(&s.b3l[2]),
                    caps: u(&s.b3l[3]),
                    cap_reads: u(&s.b3l[4]),
                    ..Default::default()
                };
                let a = crate::lfm::wlfm::closing_artifacts_from_shape(
                    s.lfm_chunks.iter().map(|c| u(c)).collect(),
                    b3l,
                    last.rate,
                    levers,
                    s.rounds,
                    e.last_roots.clone(),
                )?;
                *e.upper_ids.last_mut().ok_or("no upper level")? = a.program_id;
            }
        }
        "swap" => {
            let j = (0..f.entries.len())
                .filter(|&j| j != i && f.entries[j].levels == f.entries[i].levels)
                .min_by_key(|&j| i.abs_diff(j))
                .ok_or("no other entry of the same depth")?;
            let other = f.entries[j].clone();
            let e = &mut f.entries[i];
            e.upper_ids = other.upper_ids;
            e.last = other.last;
            e.last_roots = other.last_roots;
        }
        m => return Err(format!("unknown tamper mode {m}")),
    }
    Ok(())
}

/// ★ Design B change U on two cards: the RANGE tier file of the published range files `proofs`
/// (one entry a join tier: the chain above the join built on the host, the leaves and the join
/// derived as the verifier derives them under `key`), under the range rule of their leaf count.
/// Each proof's line: its join tier's rows and whether it was new.
pub fn range_tier_build(
    elf: &[u8],
    proofs: &[Vec<u8>],
    key: &crate::lfm::verifier_key::VerifierKey,
) -> Result<(Vec<u8>, Vec<String>), String> {
    use crate::lfm::designb_tier::{TierFile, tier_rows};
    use crate::lfm::levels_file::BlockLevelsFile;
    let mut entries = Vec::new();
    let mut rule: Option<Vec<u8>> = None;
    let mut lines = Vec::new();
    for bytes in proofs {
        let (compression, file) = BlockLevelsFile::from_range_published(bytes, None)?;
        crate::lfm::last_level::refuse_w_before_grind(compression.last())?;
        let t = Instant::now();
        let built = crate::lfm::cluster_levels::range_tier_built(
            elf,
            file.statement.view(),
            &file.last_level,
            compression,
            key.read_mode(),
            true,
        )?;
        let r = TierFile::range_rule(compression.stop(), compression.last(), built.leaves);
        match &rule {
            None => rule = Some(r),
            Some(x) if *x != r => return Err("range files of two chain rules".into()),
            _ => {}
        }
        let entry = built.entry.ok_or("no chain built")?;
        lines.push(format!(
            "join tier rows {} levels {} new {} s {:.3}",
            tier_rows(&built.tier),
            entry.levels,
            !entries
                .iter()
                .any(|e: &crate::lfm::designb_tier::TierEntry| e.l1 == entry.l1),
            t.elapsed().as_secs_f64()
        ));
        entries.push(entry);
    }
    let file = TierFile::new_at(2, rule.ok_or("no range file")?, entries)?;
    Ok((file.to_bytes(), lines))
}

/// Design W's release (the `wrangetier` example; this process is a W release build from here on,
/// [`crate::lfm::cluster_levels::set_w_release`]): from the published range files `proofs` (U or
/// W files of the same blocks: only their leaves are read), the W list (each leaf tier's wrap
/// built on the host, keyed by the leaf tier) and then the range tier file (the join of catalog
/// legs over the list's wraps and the levels above it, one entry a pair of wrap shapes, its rule
/// naming the list's digest). Returns the range tier file then the list after it, the list's
/// length in the last 8 bytes (the example writes the list beside the range file); each proof's
/// line: its wrap-pair entry's levels and whether it was new.
pub fn w_range_tier_build(
    elf: &[u8],
    proofs: &[Vec<u8>],
    key: &crate::lfm::verifier_key::VerifierKey,
    rows: Option<&WRows<'_>>,
) -> Result<(Vec<u8>, Vec<String>), String> {
    use crate::lfm::cluster_levels::{WList, w_release_join, w_release_wrap, w_rule};
    w_release_reads_no_list()?;
    crate::lfm::cluster_levels::set_w_release();
    use crate::lfm::designb_tier::{TierFile, tier_bytes};
    use crate::lfm::levels_file::BlockLevelsFile;
    let mut blocks = Vec::new();
    let mut rule_of = None;
    let mut bits_of = None;
    for bytes in proofs {
        let (compression, file) = BlockLevelsFile::from_range_published(bytes, None)?;
        crate::lfm::last_level::refuse_w_before_grind(compression.last())?;
        let built = crate::lfm::cluster_levels::range_tier_built(
            elf,
            file.statement.view(),
            &file.last_level,
            compression,
            key.read_mode(),
            false,
        )?;
        let (bits, leaves) = built.w.ok_or("a W build without its leaves")?;
        // Every W level is built under one set of plan bits, the ones the rule states.
        match bits_of {
            None => bits_of = Some(bits),
            Some(b) if b != bits => return Err("range files of two W plan bits: refused".into()),
            _ => {}
        }
        match rule_of {
            None => rule_of = Some((compression, built.leaves)),
            Some((c, n)) if c != compression || n != built.leaves => {
                return Err("range files of two chain rules".into());
            }
            _ => {}
        }
        blocks.push((bits, leaves));
    }
    let (compression, nleaves) = rule_of.ok_or("no range file")?;
    let bits = bits_of.ok_or("no range file")?;
    // The list's leaves: one a leaf tier, the range files' first, then (from rows) the release
    // census's leaves and the ceiling tiers above them.
    let mut todo: std::collections::BTreeMap<Vec<u8>, crate::lfm::wlfm_leg::WlfmChild> =
        Default::default();
    let files_leaves = rows.is_none_or(|r| r.files_leaves);
    for (_, leaves) in blocks.iter().filter(|_| files_leaves) {
        for leaf in leaves {
            let tier = tier_bytes(&crate::lfm::designb_tier::level1_tier(&leaf.artifacts));
            todo.entry(tier).or_insert_with(|| leaf.clone());
        }
    }
    let from_files = todo.len();
    // A tier both a range file and a rows line give: its rows leaf's wrap must be the file's (a
    // check that a leaf of rows alone stands for the block's leaf).
    let mut twins: Vec<(Vec<u8>, crate::lfm::wlfm_leg::WlfmChild)> = Vec::new();
    let mut ceilings = 0usize;
    if let Some(spec) = rows {
        #[cfg(feature = "blake2b-320")]
        {
            let _ = spec;
            return Err("design W's release from rows is the BLAKE3 build's".into());
        }
        #[cfg(not(feature = "blake2b-320"))]
        {
            let (census, ceil) = w_rows_leaves(elf, key, spec, &bits, nleaves)?;
            let files: std::collections::BTreeSet<Vec<u8>> = todo.keys().cloned().collect();
            for (tier, child) in census {
                if files.contains(&tier) {
                    if !twins.iter().any(|(t, _)| *t == tier) {
                        twins.push((tier, child));
                    }
                } else {
                    todo.entry(tier).or_insert(child);
                }
            }
            for (tier, child) in ceil {
                if let std::collections::btree_map::Entry::Vacant(slot) = todo.entry(tier) {
                    ceilings += 1;
                    slot.insert(child);
                }
            }
        }
    }
    eprintln!(
        "W LIST leaves {} ({from_files} from the range files, {} more from rows, {ceilings} of \
         them ceiling tiers; {} rows tiers also in the files)",
        todo.len(),
        todo.len() - from_files,
        twins.len()
    );
    // The list: one wrap a leaf tier, built in parallel.
    let t = Instant::now();
    // (tier, leaf, a twin's check only)
    let jobs: Vec<(Vec<u8>, crate::lfm::wlfm_leg::WlfmChild, bool)> = todo
        .iter()
        .map(|(t, c)| (t.clone(), c.clone(), false))
        .chain(twins.iter().map(|(t, c)| (t.clone(), c.clone(), true)))
        .collect();
    let built = par_map(&jobs, |(_, leaf, _)| w_release_wrap(&bits, leaf))?;
    let mut wraps: std::collections::BTreeMap<Vec<u8>, crate::lfm::wlfm::WlfmArtifacts> =
        Default::default();
    let mut list_entries = Vec::new();
    let mut twin_entries = Vec::new();
    for ((tier, _, twin), (entry, wrap)) in jobs.into_iter().zip(built) {
        if twin {
            twin_entries.push((tier, entry));
            continue;
        }
        wraps.insert(tier, wrap);
        list_entries.push(entry);
    }
    for (tier, entry) in &twin_entries {
        let file = list_entries
            .iter()
            .find(|e| tier_bytes(&e.l1) == *tier)
            .ok_or("a twin tier without its file entry")?;
        if file != entry {
            return Err(
                "a leaf of rows alone gives another wrap than the range file's leaf of its tier: \
                 refused"
                    .into(),
            );
        }
    }
    eprintln!(
        "W LIST {} wraps built in {:.1} s ({} twins equal)",
        list_entries.len(),
        t.elapsed().as_secs_f64(),
        twin_entries.len()
    );
    let list = WList::new(list_entries)?;
    let list_bytes = list.to_bytes();
    // The joins: the cross product of the list's wrap shapes (every ordered pair, built from the
    // list, not from the pairs observed), so every pair of covered leaves has its join. A join is
    // a function of its wraps' shapes, the plan bits (one for the file) and the list's depth: one
    // wrap of each shape stands for its shape.
    let mut shapes: std::collections::BTreeMap<Vec<u8>, crate::lfm::wlfm::WlfmArtifacts> =
        Default::default();
    for wrap in wraps.values() {
        shapes
            .entry(tier_bytes(&crate::lfm::l1_key::LastShape::of(wrap)))
            .or_insert_with(|| wrap.clone());
    }
    let reps: Vec<&crate::lfm::wlfm::WlfmArtifacts> = shapes.values().collect();
    let pairs: Vec<[crate::lfm::wlfm::WlfmArtifacts; 2]> = reps
        .iter()
        .flat_map(|a| reps.iter().map(move |b| [(*a).clone(), (*b).clone()]))
        .collect();
    eprintln!(
        "W TABLE {} list entries, {} wrap shapes, {} joins (the cross product)",
        list.entries().len(),
        reps.len(),
        pairs.len()
    );
    let mut keys = std::collections::BTreeSet::new();
    for pair in &pairs {
        if !keys.insert(tier_bytes(&crate::lfm::cluster_levels::w_wraps_key(pair))) {
            return Err("one W key, two joins: refused".into());
        }
    }
    let t = Instant::now();
    let entries = par_map(&pairs, |pair| {
        w_release_join(&bits, pair, &list, compression, None)
    })?;
    eprintln!(
        "W TABLE built in {:.1} s ({} workers)",
        t.elapsed().as_secs_f64(),
        release_workers()
    );
    // Each proof's line: its wrap pair's entry (in the table by construction).
    let mut lines = Vec::new();
    if !files_leaves {
        lines.extend(
            blocks
                .iter()
                .map(|_| "the plan bits only (leaves not listed)".to_string()),
        );
    }
    for (_, leaves) in blocks.iter().filter(|_| files_leaves) {
        let pair = leaves
            .iter()
            .map(|leaf| {
                wraps
                    .get(&tier_bytes(&crate::lfm::designb_tier::level1_tier(
                        &leaf.artifacts,
                    )))
                    .cloned()
                    .ok_or("a leaf without its wrap")
            })
            .collect::<Result<Vec<_>, _>>()?;
        let key = crate::lfm::cluster_levels::w_wraps_key(&pair);
        let e = entries
            .iter()
            .find(|e| e.l1 == key)
            .ok_or("a block's wrap pair is not in the cross product")?;
        lines.push(format!("W pair levels {} in table true", e.levels));
    }
    let digest = TierFile::digest(&list_bytes);
    let file = TierFile::new_at(
        2,
        w_rule(
            compression.stop(),
            compression.last(),
            nleaves,
            &digest,
            &bits,
        ),
        entries,
    )?;
    let mut out = file.to_bytes();
    let n = list_bytes.len() as u64;
    out.extend_from_slice(&list_bytes);
    out.extend_from_slice(&n.to_le_bytes());
    Ok((out, lines))
}

/// Design W's release from rows ([`w_range_tier_build`]): the census plan of an anchor block, the
/// release census's leaves (one a line: `[<tag> ]<tier hex>/<9 LFM needs>/<7 lean needs>/<rounds>`,
/// the corpus census's `leaf<k>=` value, or 13 rows by chip `a,b,..`) and the ceiling tiers above
/// them (one-card U's rule, [`TierBuilder::ceiling_candidates`]: the componentwise maximum,
/// `rungs` rungs of 2^(1/4) above it, every `step`-th prefix maximum below it, 0 or 1 every one).
pub struct WRows<'a> {
    pub anchor: &'a [u8],
    pub topology: &'a std::path::Path,
    pub lines: &'a str,
    pub rungs: u32,
    pub step: usize,
    /// Whether the range files' leaves are listed too (else they give the plan bits, the
    /// compression and the leaf count only: a test release whose list is the rows' alone).
    pub files_leaves: bool,
}

/// A W release build makes its list: a W list set in the environment would pad its leaves to that
/// list's tiers (the levels' least-cover rule), so it is refused by name.
fn w_release_reads_no_list() -> Result<(), String> {
    if crate::lfm::bound_files::given("LAMBDA_DESIGNB_W_LIST") {
        return Err(
            "a W release builds its own list, its leaves on their own tiers: unset \
             LAMBDA_DESIGNB_W_LIST (refused)"
                .into(),
        );
    }
    Ok(())
}

/// The workers a release build runs its builds on: a quarter of this process's cores.
fn release_workers() -> usize {
    std::thread::available_parallelism().map_or(4, |n| (n.get() / 4).max(1))
}

/// `f` over `items` on [`release_workers`] threads, the results in item order.
fn par_map<T: Sync, R: Send>(
    items: &[T],
    f: impl Fn(&T) -> Result<R, String> + Sync,
) -> Result<Vec<R>, String> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let parts: Vec<Result<Vec<(usize, R)>, String>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..release_workers().min(items.len().max(1)))
            .map(|_| {
                scope.spawn(|| {
                    let mut out = Vec::new();
                    loop {
                        let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(item) = items.get(k) else { break };
                        out.push((k, f(item)?));
                    }
                    Ok(out)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| Err("a release build panicked".into()))
            })
            .collect()
    });
    let mut out = Vec::with_capacity(items.len());
    for part in parts {
        out.extend(part?);
    }
    out.sort_by_key(|(k, _)| *k);
    Ok(out.into_iter().map(|(_, r)| r).collect())
}

/// One rows line of [`WRows`]: the census's tier hex when given, and the rows by chip (LFM chips
/// 0-7 the first eight LFM needs, B3L / MUX / CAP / CAP_READ the lean needs 1-4: the census's
/// needs are those chips' rows; the ninth LFM need is the fixed range group's).
#[cfg(not(feature = "blake2b-320"))]
fn w_rows_line(
    line: &str,
) -> Result<(Option<String>, [usize; crate::lfm::compiler::NUM_CHIPS]), String> {
    let v = line.split_whitespace().last().ok_or("an empty rows line")?;
    let nums = |s: &str| -> Result<Vec<usize>, String> {
        s.split(',')
            .map(|x| {
                x.parse::<usize>()
                    .map_err(|e| format!("a rows line {v}: {e}"))
            })
            .collect()
    };
    let mut rows = [0usize; crate::lfm::compiler::NUM_CHIPS];
    let parts: Vec<&str> = v.split('/').collect();
    match parts.len() {
        1 => {
            let r = nums(parts[0])?;
            if r.len() != rows.len() {
                return Err(format!(
                    "a rows line of {} chips, not {}",
                    r.len(),
                    rows.len()
                ));
            }
            rows.copy_from_slice(&r);
            Ok((None, rows))
        }
        4 => {
            let (lfm, lean) = (nums(parts[1])?, nums(parts[2])?);
            if lfm.len() != 9 || lean.len() != 7 {
                return Err(format!("a rows line {v}: 9 LFM needs and 7 lean needs"));
            }
            rows[..8].copy_from_slice(&lfm[..8]);
            rows[8..12].copy_from_slice(&lean[1..5]);
            Ok((Some(parts[0].to_string()), rows))
        }
        _ => Err(format!(
            "a rows line {v}: <hex>/<lfm>/<lean>/<rounds> or 13 rows"
        )),
    }
}

/// [`WRows`]' leaves on the anchor's plan, held to the range files' plan bits `bits` and leaf
/// count `nleaves`: the census's (each rebuilt tier equal to the census's hex when given), then
/// the ceilings', each keyed by its tier bytes. A ceiling that does not build is skipped, by name.
#[cfg(not(feature = "blake2b-320"))]
#[allow(clippy::type_complexity)]
fn w_rows_leaves(
    elf: &[u8],
    key: &crate::lfm::verifier_key::VerifierKey,
    spec: &WRows<'_>,
    bits: &crate::lfm::cluster_levels::WPlanBits,
    nleaves: usize,
) -> Result<
    (
        Vec<(Vec<u8>, crate::lfm::wlfm_leg::WlfmChild)>,
        Vec<(Vec<u8>, crate::lfm::wlfm_leg::WlfmChild)>,
    ),
    String,
> {
    use crate::lfm::cluster_levels::w_release_leaf_of_rows;
    use crate::lfm::designb_tier::{level1_tier, tier_bytes, tier_rows};
    let (plan, leaves, anchor_bits) =
        crate::lfm::cluster_levels::w_release_anchor(elf, spec.anchor, spec.topology, key)?;
    if anchor_bits != *bits || leaves != nleaves {
        return Err(
            "the anchor's W plan bits or leaf count are not the range files': refused".into(),
        );
    }
    let hex = |b: &[u8]| b.iter().map(|x| format!("{x:02x}")).collect::<String>();
    let mut lines = Vec::new();
    for line in spec.lines.lines().map(str::trim).filter(|l| !l.is_empty()) {
        let l = w_rows_line(line)?;
        if !lines.contains(&l) {
            lines.push(l);
        }
    }
    let census = par_map(&lines, |(want, rows)| {
        let child = w_release_leaf_of_rows(&plan, *rows)?;
        let tier = tier_bytes(&level1_tier(&child.artifacts));
        if let Some(want) = want
            && hex(&tier) != *want
        {
            return Err(format!(
                "a rows line's rebuilt leaf tier is not its census tier (rows {rows:?}): refused"
            ));
        }
        Ok((tier, child))
    })?;
    let all: Vec<[usize; crate::lfm::compiler::NUM_CHIPS]> =
        lines.iter().map(|(_, r)| *r).collect();
    let candidates = TierBuilder::ceiling_candidates(&all, spec.rungs, spec.step);
    let ceil = par_map(&candidates, |rows| {
        Ok(w_release_leaf_of_rows(&plan, *rows)
            .map_err(|e| eprintln!("W CEILING rows {rows:?} ERROR {e}"))
            .ok())
    })?;
    let mut out = Vec::new();
    for (k, (rows, child)) in candidates.iter().zip(ceil).enumerate() {
        let Some(child) = child else { continue };
        let t = level1_tier(&child.artifacts);
        eprintln!(
            "W CEILING {k} rows {} tier rows {} tier {}",
            rows.iter()
                .map(|x| x.to_string())
                .collect::<Vec<_>>()
                .join(","),
            tier_rows(&t),
            hex(&tier_bytes(&t))
        );
        out.push((tier_bytes(&t), child));
    }
    eprintln!(
        "W ROWS {} census lines ({} distinct tiers), {} ceiling candidates ({} built)",
        lines.len(),
        census
            .iter()
            .map(|(t, _)| t)
            .collect::<std::collections::BTreeSet<_>>()
            .len(),
        candidates.len(),
        out.len()
    );
    Ok((census, out))
}

/// Measurement only: the wrap shape of every size of the VM's own tier list, in leaf form. Prints a
/// `SIZE` line a size (its leaf) and a `WRAP` line a distinct leaf of rows in `from..to`, the
/// smallest first, as it is done, on `workers` threads; `check` of them (evenly spaced) are built
/// whole and compared.
#[cfg(all(feature = "designb-v3", not(feature = "blake2b-320")))]
pub fn wrap_shape_census(
    (from, to): (u64, u64),
    workers: usize,
    check: usize,
) -> Result<(), String> {
    use crate::lfm::cluster_levels as cl;
    use crate::lfm::designb_tier::{level1_tier, tier_bytes, tier_rows};
    use crate::lfm::l1_key::LastShape;
    w_release_reads_no_list()?;
    cl::set_w_release();
    let text = |t: &LastShape| {
        let l = |l: &Vec<u32>| l.iter().map(u32::to_string).collect::<Vec<_>>().join("+");
        t.lfm_chunks
            .iter()
            .chain(t.b3l.iter())
            .map(l)
            .collect::<Vec<_>>()
            .join(",")
    };
    let mut seen = std::collections::BTreeSet::new();
    let mut leaves = Vec::new();
    for (i, rows) in crate::lfm::ladder::sizes().into_iter().enumerate() {
        let leaf = cl::census_leaf(rows)?;
        let t = level1_tier(&leaf.artifacts);
        let key = blake3::hash(&tier_bytes(&t)).to_hex()[..12].to_string();
        println!("SIZE {i} {key} {} {rows:?} {}", tier_rows(&t), text(&t));
        if seen.insert(key.clone()) && (from..to).contains(&tier_rows(&t)) {
            leaves.push((tier_rows(&t), key, leaf));
        }
    }
    leaves.sort_by_key(|l| l.0);
    println!("LEAVES {} in range", leaves.len());
    let every = leaves.len().checked_div(check).unwrap_or(usize::MAX).max(1);
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some((rows, key, leaf)) = leaves.get(k) else {
                        break;
                    };
                    let t = std::time::Instant::now();
                    match cl::census_wrap(leaf, check > 0 && k % every == 0) {
                        Ok((real, shape, built)) => println!(
                            "WRAP {key} {rows} {} {} {real:?} {} secs {:.2} built {built:.2}",
                            &blake3::hash(&tier_bytes(&shape)).to_hex()[..12],
                            tier_rows(&shape),
                            text(&shape),
                            t.elapsed().as_secs_f64() - built,
                        ),
                        Err(e) => println!("ERROR {key} {rows} {e}"),
                    }
                }
            });
        }
    });
    Ok(())
}

/// Measurement only: under leaf map `map` (none: the whole run in one program), the rows by chip of
/// each level-1 program of `statement`, over what the parts allow the whole run and over the most
/// rows of the tier list. A `LEAF` line a program, and a `PREP` line a prepared stack.
#[cfg(all(feature = "designb-v3", not(feature = "blake2b-320")))]
pub(crate) fn print_leaf_rows(
    name: &str,
    elf: &[u8],
    statement: BlockStatement<'_>,
    map: Option<&crate::lfm::cluster_levels::LeafMap>,
) -> Result<(), String> {
    let format = BlockFormat::DEFAULT;
    let opts = super::super::proof::block_base_options_under(&format.zf);
    let plan = crate::lfm::cluster_levels::cluster_plan_from(
        elf.into(),
        &opts,
        &format,
        statement,
        None.into(),
        map,
    )?;
    let _ = take_plan_split();
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
    let names = plan.table_names();
    let owner = |g: usize| map.map_or(0, |m| m.as_bytes()[g]);
    for p in plan.prepared() {
        let slots: Vec<usize> = p.tables.iter().map(|t| t.0).collect();
        let one_run = slots.windows(2).all(|w| w[1] == w[0] + 1);
        let kinds: Vec<&str> = p.tables.iter().map(|t| names[t.1].as_str()).collect();
        println!(
            "PREP {name} stacks {} group {} of {} leaf {} tables {} slots {slots:?} one run {one_run} \
             {}..{}",
            plan.prepared().len(),
            p.group,
            plan.num_groups(),
            owner(p.group),
            slots.len(),
            kinds[0],
            kinds[kinds.len() - 1]
        );
    }
    let size = plan.size();
    let parts: Vec<PartsOf> = match map {
        None => vec![PartsOf::Closed],
        Some(m) => (0..m.num_leaves()).map(PartsOf::Leaf).collect(),
    };
    for (k, part) in parts.into_iter().enumerate() {
        let counts = plan.count_parts(part, workers)?;
        let lean = plan.closed_block_builder().b3_lean();
        let rows = super::super::pieces::plan_pieces(&counts, lean)?.totals;
        let own = match map {
            None => plan.num_groups(),
            Some(m) => m.as_bytes().iter().filter(|&&l| usize::from(l) == k).count(),
        };
        let (of_run, of_most) = crate::lfm::ladder::shares(&rows, size);
        println!(
            "LEAF {name} {k} own {own} size {size:?} of run's bound {of_run:.4} of most {of_most:.4} \
             {rows:?}"
        );
    }
    Ok(())
}

/// Measurement only: [`print_leaf_rows`] for the whole run and for splits of its groups in two.
#[cfg(all(feature = "designb-v3", not(feature = "blake2b-320")))]
pub(crate) fn print_splits(
    name: &str,
    elf: &[u8],
    statement: BlockStatement<'_>,
) -> Result<(), String> {
    let groups = statement.groups.len();
    print_leaf_rows(name, elf, statement, None)?;
    let mut at = vec![1, groups / 4, groups / 2, 3 * groups / 4, groups.saturating_sub(1)];
    at.sort_unstable();
    at.dedup();
    for first in at.into_iter().filter(|&f| f > 0 && f < groups) {
        let bytes: Vec<u8> = (0..groups).map(|g| u8::from(g >= first)).collect();
        let map = crate::lfm::cluster_levels::LeafMap::decode(&bytes, groups)?;
        print_leaf_rows(&format!("{name}@{first}"), elf, statement, Some(&map))?;
    }
    Ok(())
}

/// Measurement only: [`print_splits`] over planned files.
#[cfg(all(feature = "designb-v3", not(feature = "blake2b-320")))]
pub fn leaf_rows_of_plans(elf: &[u8], files: &[String], halves_only: bool) {
    for f in files {
        let name = f.rsplit('/').next().unwrap_or(f);
        let r = std::fs::read(f)
            .map_err(|e| e.to_string())
            .and_then(|b| statement_of_published(&b))
            .and_then(|st| {
                if !halves_only {
                    return print_splits(name, elf, st.view());
                }
                let n = st.view().groups.len();
                let bytes: Vec<u8> = (0..n).map(|g| u8::from(g >= n / 2)).collect();
                let map = crate::lfm::cluster_levels::LeafMap::decode(&bytes, n)?;
                print_leaf_rows(&format!("{name}@{}", n / 2), elf, st.view(), Some(&map))
            });
        if let Err(e) = r {
            println!("NOLEAF {f} {e}");
        }
    }
}

/// Measurement only: the two-card statement of `input` cut by the coordinator's rule and at `parts`
/// (percents of the rule's cut), nothing committed: [`print_leaf_rows`] of each.
#[cfg(all(feature = "designb-v3", not(feature = "blake2b-320")))]
pub fn leaf_rows_of_run(
    name: &str,
    elf: &[u8],
    input: &[u8],
    parts: &[usize],
) -> Result<(), String> {
    use crate::block_whir::{BlockOptions, BlockProgram, cluster::cut};
    let format = BlockFormat::DEFAULT;
    crate::zf_format::ZfFormat::install(format.zf)?;
    let opts = super::super::proof::block_base_options_under(&format.zf);
    let options = BlockOptions::production();
    let window = crate::block_whir::cluster::tcp::validate_options(&options)
        .map_err(|e| e.to_string())?;
    let parsed = executor::elf::Elf::load(elf).map_err(|e| e.to_string())?;
    let rule = cut::rule_cuts(
        &parsed,
        input,
        window,
        1,
        &Default::default(),
        &cut::Stop::UNBOUNDED,
    )
    .map_err(|e| e.to_string())?;
    println!("CUTS {name} {rule:?}");
    for &percent in parts {
        let cuts: Vec<usize> = rule.iter().map(|c| (c * percent / 100).max(1)).collect();
        let t = Instant::now();
        let program: BlockProgram<'_> = elf.into();
        let made = crate::block_whir::range_statement_program(
            program, input, &opts, &format, &options, &cuts,
        );
        let said = format!("{name}%{percent}");
        match made {
            Ok((st, (map, _), cycles)) => {
                let map = map.as_ref();
                println!(
                    "RANGE {said} cuts {cuts:?} cycles {cycles} map {:?} in {:.1}s",
                    map.map(|m| m.as_bytes().to_vec()),
                    t.elapsed().as_secs_f64()
                );
                print_leaf_rows(&said, elf, st.view(), map)?;
            }
            Err(e) => println!("NORANGE {said} cuts {cuts:?} {e}"),
        }
    }
    Ok(())
}

/// Measurement only: the shapes [`wrap_shape_census`] prints, a line each.
#[cfg(all(feature = "designb-v3", not(feature = "blake2b-320")))]
fn shapes_of_text(
    text: &str,
    rounds: Option<u8>,
) -> Result<Vec<crate::lfm::l1_key::LastShape>, String> {
    text.lines()
        .map(|line| {
            let mut l = line.split(',').map(|f| {
                f.split('+')
                    .filter(|x| !x.is_empty())
                    .map(|x| x.parse::<u32>().map_err(|e| format!("{x}: {e}")))
                    .collect::<Result<Vec<_>, _>>()
            });
            let lfm_chunks = l.by_ref().take(9).collect::<Result<_, _>>()?;
            let b3l: Vec<_> = l.collect::<Result<_, _>>()?;
            let b3l = b3l.try_into().map_err(|_| "not 7 lean families")?;
            Ok(crate::lfm::l1_key::LastShape {
                lfm_chunks,
                b3l,
                rounds,
            })
        })
        .collect()
}

/// Measurement only: a line of `lines` is a name and rows by chip, comma-separated. For each leaf: the
/// tables of its own tier, the entry of the tier list that covers it, that entry's tables, and whether
/// the top entry has room.
#[cfg(all(feature = "designb-v3", not(feature = "blake2b-320")))]
pub fn leaf_covers(lines: &str) -> Result<(), String> {
    use crate::lfm::cluster_levels as cl;
    use crate::lfm::designb_tier::{level1_tier, tier_bytes, tier_rows};
    use crate::lfm::l1_key::LastShape;
    w_release_reads_no_list()?;
    cl::set_w_release();
    let tier = |rows| -> Result<(LastShape, usize), String> {
        let leaf = cl::census_leaf(rows)?;
        Ok((level1_tier(&leaf.artifacts), leaf.artifacts.table_num_vars.len()))
    };
    let key_of = |t: &LastShape| blake3::hash(&tier_bytes(t)).to_hex()[..12].to_string();
    let mut list: Vec<LastShape> = Vec::new();
    let mut counts = Vec::new();
    // The top is the last size, and stays last.
    for rows in crate::lfm::ladder::sizes() {
        let (t, n) = tier(rows)?;
        if !list.contains(&t) {
            let chunks: usize = t.lfm_chunks.iter().chain(&t.b3l).map(Vec::len).sum();
            println!("ENTRY {} tables {n} chunks {chunks}", key_of(&t));
            list.push(t);
            counts.push(n);
        }
    }
    for line in lines.lines() {
        let (name, rows) = line.split_once(' ').ok_or("a name and rows")?;
        let rows: Vec<usize> = rows
            .split(',')
            .map(|x| x.trim().parse().map_err(|e| format!("{x}: {e}")))
            .collect::<Result<_, _>>()?;
        let rows = <[usize; 13]>::try_from(rows).map_err(|_| "not 13 chips")?;
        let (own, n) = tier(rows)?;
        let (cover, top) = crate::lfm::levels::census_cover(
            &cl::census_leaf_rows(rows),
            cl::census_rounds(),
            &own,
            &list,
        )?;
        let said = cover.map(|i| {
            format!("{} {} {}", key_of(&list[i]), counts[i], tier_rows(&list[i]))
        });
        println!(
            "COVER {name} own {n} {} entry {} top {top}",
            tier_rows(&own),
            said.unwrap_or("none 0 0".into())
        );
    }
    Ok(())
}

/// Measurement only: one join over the wrap shapes `a` and `b` (line numbers of `shapes`) and the
/// levels above it, built whole under compression 3; the wraps are stated, not built.
#[cfg(all(feature = "designb-v3", not(feature = "blake2b-320")))]
pub fn join_alone(shapes: &str, a: usize, b: usize, depth_of: u32) -> Result<(), String> {
    use crate::lfm::cluster_levels as cl;
    use crate::lfm::last_level::ProofCompression;
    w_release_reads_no_list()?;
    cl::set_w_release();
    let shapes = shapes_of_text(shapes, cl::census_rounds())?;
    let wraps = [a, b]
        .map(|i| cl::census_closing(&shapes[i], ProofCompression::Four, 2))
        .into_iter()
        .collect::<Result<Vec<_>, _>>()?;
    let leaf = cl::census_leaf(crate::lfm::ladder::sizes()[0])?;
    let l1 = crate::lfm::designb_tier::level1_tier(&leaf.artifacts);
    let entries = (0..depth_of)
        .map(|i| {
            let mut e = cl::WList::entry_of_wrap(l1.clone(), &wraps[0]);
            e.l1.lfm_chunks[0].push(1 << (i % 20));
            e.l1.lfm_chunks[1].push(1 << (i / 20 % 20));
            e.l1.lfm_chunks[2].push(1 << (i / 400));
            e.upper_ids[0] = *blake3::hash(&i.to_le_bytes()).as_bytes();
            e
        })
        .collect();
    let list = cl::WList::new(entries)?;
    let t = Instant::now();
    let r = cl::w_release_join(
        &cl::WPlanBits::of_format(),
        &wraps,
        &list,
        ProofCompression::Three,
        None,
    );
    println!(
        "JOIN {a} {b} {:?} {:.1}s",
        r.map(|e| e.levels),
        t.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Measurement only: the wrap of size `i` of the tier list, built whole.
#[cfg(all(feature = "designb-v3", not(feature = "blake2b-320")))]
pub fn wrap_alone(i: usize) -> Result<(), String> {
    use crate::lfm::cluster_levels as cl;
    w_release_reads_no_list()?;
    cl::set_w_release();
    let leaf = cl::census_leaf(crate::lfm::ladder::sizes()[i])?;
    let t = Instant::now();
    let (e, _) = cl::w_release_wrap(&cl::WPlanBits::of_format(), &leaf)?;
    println!(
        "WRAPONE {i} rows {} {:.1}s",
        crate::lfm::designb_tier::tier_rows(&e.last),
        t.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Measurement only: the levels of the chain over pairs of wrap shapes. `shapes`: a shape a line, as
/// [`wrap_shape_census`] prints it; `pairs`: two line numbers a line.
#[cfg(all(feature = "designb-v3", not(feature = "blake2b-320")))]
pub fn wrap_pair_levels(shapes: &str, pairs: &str, workers: usize) -> Result<(), String> {
    use crate::lfm::cluster_levels as cl;
    use crate::lfm::l1_key::LastShape;
    w_release_reads_no_list()?;
    cl::set_w_release();
    let (_, one, _) = cl::census_wrap(&cl::census_leaf(crate::lfm::ladder::sizes()[0])?, false)?;
    let shapes = shapes_of_text(shapes, one.rounds)?;
    let pairs: Vec<Vec<usize>> = pairs
        .lines()
        .map(|l| l.split(' ').map(|x| x.parse().expect("a line number")).collect())
        .collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(p) = pairs.get(k) else { break };
                    let t = Instant::now();
                    let r = cl::census_pair_levels([&shapes[p[0]], &shapes[p[1]]], 10);
                    println!("LV {} {} {r:?} {:.2}", p[0], p[1], t.elapsed().as_secs_f64());
                }
            });
        }
    });
    Ok(())
}

/// Measurement only: the pair entry over the wraps of sizes `a` and `b` of the VM's own tier list,
/// built whole under compression 3, timed. The list its join walks is filled up to `depth_of` entries
/// with made-up ones, so the walk has the full list's depth.
#[cfg(all(feature = "designb-v3", not(feature = "blake2b-320")))]
pub fn wrap_pair_time(a: usize, b: usize, depth_of: usize) -> Result<(), String> {
    use crate::lfm::cluster_levels as cl;
    use crate::lfm::designb_tier::tier_rows;
    w_release_reads_no_list()?;
    cl::set_w_release();
    let sizes = crate::lfm::ladder::sizes();
    let bits = cl::WPlanBits::of_format();
    let (mut entries, mut wraps) = (Vec::new(), Vec::new());
    let t = Instant::now();
    for i in [a, b] {
        let leaf = cl::census_leaf(sizes[i])?;
        let (entry, wrap) = cl::w_release_wrap(&bits, &leaf)?;
        println!("PAIR wrap of size {i} rows {}", tier_rows(&entry.last));
        if !entries.contains(&entry) {
            entries.push(entry);
        }
        wraps.push(wrap);
    }
    let wraps_s = t.elapsed().as_secs_f64();
    for i in 0..depth_of.saturating_sub(entries.len()) as u32 {
        let mut e = entries[0].clone();
        e.l1.lfm_chunks[0].push(1 << (i % 20));
        e.l1.lfm_chunks[1].push(1 << (i / 20 % 20));
        e.l1.lfm_chunks[2].push(1 << (i / 400));
        e.upper_ids[0] = *blake3::hash(&i.to_le_bytes()).as_bytes();
        entries.push(e);
    }
    let list = cl::WList::new(entries)?;
    let t = Instant::now();
    let three = crate::lfm::last_level::ProofCompression::Three;
    let entry = cl::w_release_join(&bits, &wraps, &list, three, None);
    let join_s = t.elapsed().as_secs_f64();
    match entry {
        Ok(e) => println!(
            "PAIR {a} {b} wraps {wraps_s:.1}s join and above {join_s:.1}s levels {} last rows {}",
            e.levels,
            tier_rows(&e.last)
        ),
        Err(e) => println!("PAIR {a} {b} wraps {wraps_s:.1}s ERROR after {join_s:.1}s {e}"),
    }
    Ok(())
}

/// Design W's leaf tiers of rows (the coverage census's ceilings, nothing built above them): each
/// rows line of `lines` ([`WRows`]' format) on the anchor's plan, its tier hex or its error.
#[cfg(not(feature = "blake2b-320"))]
pub fn w_leaf_tiers_of_rows(
    elf: &[u8],
    key: &crate::lfm::verifier_key::VerifierKey,
    anchor: &[u8],
    topology: &std::path::Path,
    lines: &str,
) -> Result<Vec<Result<(u64, String), String>>, String> {
    use crate::lfm::designb_tier::{level1_tier, tier_bytes, tier_rows};
    w_release_reads_no_list()?;
    crate::lfm::cluster_levels::set_w_release();
    let (plan, _, _) = crate::lfm::cluster_levels::w_release_anchor(elf, anchor, topology, key)?;
    let rows: Vec<_> = lines
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(w_rows_line)
        .collect::<Result<_, _>>()?;
    par_map(&rows, |(_, r)| {
        Ok(
            crate::lfm::cluster_levels::w_release_leaf_of_rows(&plan, *r).map(|c| {
                let t = level1_tier(&c.artifacts);
                (
                    tier_rows(&t),
                    tier_bytes(&t).iter().map(|x| format!("{x:02x}")).collect(),
                )
            }),
        )
    })
}

/// Design W's list check cost: each entry of the W list `list` held to its shape and roots as the
/// verifier holds each used entry ([`crate::lfm::cluster_levels::WList::check_entry`]), timed
/// on this thread. Returns each entry's (tier rows of its wrap, seconds).
pub fn w_list_check_times(list: &[u8]) -> Result<Vec<(u64, f64)>, String> {
    let list = crate::lfm::cluster_levels::WList::from_bytes(list)?;
    list.entries()
        .iter()
        .map(|e| {
            let t = Instant::now();
            crate::lfm::cluster_levels::WList::check_entry(e)?;
            Ok((
                crate::lfm::designb_tier::tier_rows(&e.last),
                t.elapsed().as_secs_f64(),
            ))
        })
        .collect()
}

/// Design W's refusal fixtures: the W list `list` with the entry of the published range file
/// `proof`'s leaf 0 changed by `mode` (`id`: its wrap identity's first byte; `root`: its first
/// closing root's; `swap`: another entry's wrap), and the range tier file `range` with its rule
/// naming the changed list (so the list's digest check passes and the next check is the one
/// tested). Returns (list, range).
pub fn w_list_tamper(
    elf: &[u8],
    proof: &[u8],
    key: &crate::lfm::verifier_key::VerifierKey,
    list: &[u8],
    range: &[u8],
    mode: &str,
) -> Result<(Vec<u8>, Vec<u8>), String> {
    crate::lfm::cluster_levels::set_w_release();
    use crate::lfm::cluster_levels::{WList, w_rule};
    use crate::lfm::designb_tier::TierFile;
    use crate::lfm::levels_file::BlockLevelsFile;
    let (compression, published) = BlockLevelsFile::from_range_published(proof, None)?;
    let built = crate::lfm::cluster_levels::range_tier_built(
        elf,
        published.statement.view(),
        &published.last_level,
        compression,
        key.read_mode(),
        false,
    )?;
    let (bits, leaves) = built.w.ok_or("not a W range file")?;
    let list = WList::from_bytes(list)?;
    let (i, _) = list.lookup(&leaves[0].artifacts)?;
    let mut entries = list.entries().to_vec();
    match mode {
        "id" => entries[i].upper_ids[0][0] ^= 1,
        "root" => entries[i].last_roots[0][0] ^= 1,
        "swap" => {
            let j = if i == 0 { 1 } else { i - 1 };
            let other = entries.get(j).cloned().ok_or("a one-entry list")?;
            entries[i].upper_ids = other.upper_ids;
            entries[i].last = other.last;
            entries[i].last_roots = other.last_roots;
        }
        m => return Err(format!("unknown W list tamper mode {m}")),
    }
    let changed = WList::new(entries)?;
    let mut f = TierFile::from_bytes(range)?;
    f.rule = w_rule(
        compression.stop(),
        compression.last(),
        built.leaves,
        &changed.digest(),
        &bits,
    );
    Ok((changed.to_bytes(), f.to_bytes()))
}

/// ★ [`tier_tamper`] for a RANGE tier file: the entry of the published range file `proof`'s join
/// tier changed by `mode` (`drop`, `root`, `rootid`, `swap`).
pub fn range_tier_tamper(
    elf: &[u8],
    proof: &[u8],
    key: &crate::lfm::verifier_key::VerifierKey,
    file: &[u8],
    mode: &str,
) -> Result<Vec<u8>, String> {
    use crate::lfm::designb_tier::TierFile;
    use crate::lfm::levels_file::BlockLevelsFile;
    let (compression, published) = BlockLevelsFile::from_range_published(proof, None)?;
    let built = crate::lfm::cluster_levels::range_tier_built(
        elf,
        published.statement.view(),
        &published.last_level,
        compression,
        key.read_mode(),
        false,
    )?;
    let mut f = TierFile::from_bytes(file)?;
    tamper_entry(&mut f, &built.tier, mode, compression)?;
    Ok(TierFile::new_at(f.first, f.rule, f.entries)?.to_bytes())
}

/// Merges tier files built in shards: one entry a tier, a tier built twice must have the same
/// chain (a check of the builds), the same chain rule in every file. With `old`, the file the
/// shards rebuild ([`TierBuilder::rebuild_entry`]): the merged file must have that file's keys,
/// every one and no other.
#[cfg(not(feature = "blake2b-320"))]
pub fn merge_tier_files(files: &[Vec<u8>], old: Option<&[u8]>) -> Result<(Vec<u8>, usize), String> {
    use crate::lfm::designb_tier::TierFile;
    let mut rule = None;
    let mut entries = Vec::new();
    for bytes in files {
        let f = TierFile::from_bytes(bytes)?;
        match &rule {
            None => rule = Some(f.rule.clone()),
            Some(r) if *r != f.rule => return Err("tier files of two chain rules".into()),
            _ => {}
        }
        entries.extend(f.entries);
    }
    let all = entries.len();
    // A range tier file (keyed by level 2) merges as one.
    let first = files
        .first()
        .map(|b| TierFile::from_bytes(b).map(|f| f.first))
        .transpose()?
        .unwrap_or(1);
    let f = TierFile::new_at(first, rule.ok_or("no tier file")?, entries)?;
    let _ = all;
    if let Some(old) = old {
        let old = TierFile::from_bytes(old)?;
        let missing = |of: &TierFile, from: &TierFile| {
            of.entries
                .iter()
                .filter(|e| from.lookup(&e.l1).is_err())
                .count()
        };
        let (lost, added) = (missing(&old, &f), missing(&f, &old));
        if old.first != f.first || lost + added != 0 {
            return Err(format!(
                "the merged file has not the old file's keys ({lost} missing, {added} of its own): \
                 refused"
            ));
        }
    }
    let n = f.entries.len();
    Ok((f.to_bytes(), n))
}

/// `statement`'s plan under the strict release verifier key and level 1's rows by chip by the
/// count pass.
#[cfg(not(feature = "blake2b-320"))]
fn level1_totals(
    elf: &[u8],
    statement: BlockStatement<'_>,
    key: &crate::lfm::verifier_key::VerifierKey,
) -> Result<(WhirBlockPlan, [usize; crate::lfm::compiler::NUM_CHIPS]), String> {
    let format = BlockFormat::DEFAULT;
    let opts = super::super::proof::block_base_options_under(&format.zf);
    let plan = super::super::levels::level_plan_with(
        elf.into(),
        &opts,
        &format,
        statement,
        PreparedRootsFrom::Verifier(KeyMode::Strict(key)),
        Some(super::super::merkle_cap::CapMux::Packed),
        false,
    )?;
    let _ = take_plan_split();
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
    let counts = plan.count_parts(PartsOf::Closed, workers)?;
    let pieces = super::super::pieces::plan_pieces(&counts, plan.closed_block_builder().b3_lean())?;
    Ok((plan, pieces.totals))
}

/// [`compare_key_rows`] under `blake2b-320`: design B's key path is the BLAKE3 build's.
#[cfg(feature = "blake2b-320")]
pub fn compare_key_rows(
    _: &[u8],
    _: BlockStatement<'_>,
    _: &crate::lfm::verifier_key::VerifierKey,
) -> Result<(Vec<usize>, Vec<usize>, f64, f64), String> {
    Err("design B's key path is the BLAKE3 build's".into())
}

/// ★ Design B change U on two cards, the corpus census line of block `input` under `topology` and
/// compression `code` ([`crate::lfm::cluster_levels::range_join_census`]): `cuts=.. cycles=..
/// leaves=.. leaf_tier_rows=a,b tier_rows=.. tier=<hex> rows=<13 by chip> synth=<the join's tier
/// rebuilt from its rows alone equals it>`, or `one-range`.
#[cfg(not(feature = "blake2b-320"))]
pub fn range_census_line(
    elf: &[u8],
    input: &[u8],
    topology: &std::path::Path,
    code: u8,
    key: &crate::lfm::verifier_key::VerifierKey,
) -> Result<String, String> {
    use crate::lfm::designb_tier::{tier_bytes, tier_rows};
    let compression = crate::lfm::last_level::ProofCompression::from_compression_code(code)?;
    let c = crate::lfm::cluster_levels::range_join_census(elf, input, topology, compression, key)?;
    let list = |v: &[usize]| {
        v.iter()
            .map(|x| x.to_string())
            .collect::<Vec<_>>()
            .join(",")
    };
    let Some(j) = c.join else {
        return Ok(format!(
            "cuts={} cycles={} one-range",
            list(&c.cuts),
            c.cycles
        ));
    };
    let hex = |b: &[u8]| b.iter().map(|x| format!("{x:02x}")).collect::<String>();
    Ok(format!(
        "cuts={} cycles={} leaves={} leaf_tier_rows={} tier_rows={} tier={} rows={}",
        list(&c.cuts),
        c.cycles,
        j.leaves,
        j.leaf_tier_rows
            .iter()
            .map(|x| x.to_string())
            .collect::<Vec<_>>()
            .join(","),
        tier_rows(&j.tier),
        hex(&tier_bytes(&j.tier)),
        list(&j.rows),
    ))
}

/// ★ The range join tier of rows by chip `rows` on the census plan of block `anchor`
/// ([`crate::lfm::cluster_levels::range_join_ceiling`]): under this process's range tier file
/// (`LAMBDA_DESIGNB_RANGE_TIERS`), the covered tier or the refusal; unset, the natural tier.
/// With `chain`, a range tier file of that one entry (its chain built). Returns `(tier rows, tier
/// hex, file)`.
#[cfg(not(feature = "blake2b-320"))]
pub fn range_join_tier_of_rows(
    elf: &[u8],
    anchor: &[u8],
    topology: &std::path::Path,
    code: u8,
    rows: [usize; crate::lfm::compiler::NUM_CHIPS],
    leaves: usize,
    chain: bool,
    key: &crate::lfm::verifier_key::VerifierKey,
) -> Result<(u64, String, Option<Vec<u8>>), String> {
    use crate::lfm::designb_tier::{TierFile, tier_bytes, tier_rows};
    let compression = crate::lfm::last_level::ProofCompression::from_compression_code(code)?;
    let (tier, entry) = crate::lfm::cluster_levels::range_join_ceiling(
        elf,
        anchor,
        topology,
        compression,
        rows,
        chain,
        key,
    )?;
    let hex = tier_bytes(&tier)
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect::<String>();
    let file = entry
        .map(|e| {
            TierFile::new_at(
                2,
                TierFile::range_rule(compression.stop(), compression.last(), leaves),
                vec![e],
            )
            .map(|f| f.to_bytes())
        })
        .transpose()?;
    Ok((tier_rows(&tier), hex, file))
}

/// ★ A COVERAGE-ONLY range tier file (never pinned, never a release file): the join tiers `tiers`
/// (hex, [`range_census_line`]'s `tier=`) as entries whose chains are placeholders, for the
/// census's cover check alone (the prover's and verifier's cover reads the entries' join tiers;
/// nothing here can verify a proof).
#[cfg(not(feature = "blake2b-320"))]
pub fn range_coverage_file(tiers: &[String], leaves: usize, code: u8) -> Result<Vec<u8>, String> {
    use crate::lfm::designb_tier::{TierEntry, TierFile};
    use crate::lfm::l1_key::LastShape;
    let compression = crate::lfm::last_level::ProofCompression::from_compression_code(code)?;
    let entries = tiers
        .iter()
        .map(|h| {
            let bytes = (0..h.len() / 2)
                .map(|i| u8::from_str_radix(&h[2 * i..2 * i + 2], 16))
                .collect::<Result<Vec<u8>, _>>()
                .map_err(|e| format!("a tier's hex: {e}"))?;
            let mut r = crate::lfm::wire::Reader::new(&bytes);
            let l1 = LastShape::get(&mut r)?;
            if r.left() != 0 {
                return Err("bytes after a tier".to_string());
            }
            Ok(TierEntry {
                l1,
                levels: 3,
                upper_ids: vec![[0u8; 32]],
                last: LastShape {
                    lfm_chunks: Vec::new(),
                    b3l: Default::default(),
                    rounds: None,
                },
                last_roots: Vec::new(),
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(TierFile::new_at(
        2,
        TierFile::range_rule(compression.stop(), compression.last(), leaves),
        entries,
    )?
    .to_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only a build with the walk compares level 1's rows; another says so before any work: the
    /// comparison itself is refused for that, whatever ELF, statement or ROM it is given.
    #[test]
    fn a_build_without_the_walk_refuses_the_row_comparison_first() {
        let walk = cfg!(all(feature = "canon-tiers", not(feature = "blake2b-320")));
        assert_eq!(key_rows_have_the_walk().is_ok(), walk);
        #[cfg(not(any(feature = "canon-tiers", feature = "blake2b-320")))]
        {
            let bytes = include_bytes!("testdata/basic-program-levels-v58.wproof");
            let statement = statement_of_published(bytes).expect("the fixture's statement");
            let key = crate::lfm::verifier_key::VerifierKey::new(b"no guest");
            let e = compare_key_rows(b"no guest", statement.view(), &key).unwrap_err();
            assert!(e.contains("LP_ROWS=1") && e.contains("designb-v3"), "{e}");
        }
    }

    /// ★ The release shape table is the VM's: every program's has one digest, though it is built from
    /// an ELF. A bundle states it, so a bundle made with one program's table is held to the same
    /// table under another's.
    #[test]
    fn every_programs_shape_table_is_one() {
        let of = |elf: &[u8]| ShapeTable::from_release(elf).expect("a table").digest();
        let other = include_bytes!("testdata/range-levels-vba.elf");
        assert_ne!(ELF, other);
        assert_eq!(of(ELF), of(other));
        assert_eq!(of(ELF), of(include_bytes!("testdata/basic-program.elf")));
    }

    /// ★ The release shape table, which builds a kind once and shares it across the heights, holds
    /// what building every (kind, height) on its own gives: the same heights held and left out,
    /// and for each the same layout, bus shapes (every field: `Debug` is derived), digest,
    /// preprocessed count and family.
    #[test]
    fn the_shape_table_is_every_height_built_on_its_own() {
        let elf: &[u8] = include_bytes!("testdata/poc_rodata_commit.elf");
        let table = ShapeTable::from_release(elf).expect("the release table");
        let format = BlockFormat::DEFAULT;
        let opts = super::super::super::proof::block_base_options_under(&format.zf);
        let parsed = executor::elf::Elf::load(elf).expect("the ELF loads");
        let tag = crate::block_whir::block_format_tag(&format);
        let decoded = crate::tables::decode::decoded_for_verifier(elf, &parsed, &tag)
            .expect("the ELF decodes");
        let catalog: &'static KindAirs = Box::leak(Box::new(
            canonical_kind_airs(elf.into(), &decoded, &opts, &format).expect("the kind AIRs"),
        ));
        let d10: &'static D10Bodies = Box::leak(Box::new(d10_bodies(&opts).expect("D10")));
        let kinds = super::super::super::l1_kind_records::format_kinds(&format);
        let held = on_plan_threads(kinds.len(), |k| -> Result<usize, String> {
            let kind = kinds[k];
            let air = release_air(kind, catalog, d10)?;
            let w = stark::traits::AIR::trace_layout(air).0;
            let preprocessed = if air.is_preprocessed() {
                air.num_precomputed_columns()
            } else {
                0
            };
            let mut held = 0;
            for h in 0..=MAX_ENUM_VARS {
                let entry = table.shapes.get(&(kind.to_string(), w, h));
                let Ok(alone) = Shapes::build(&[air], &[(w, h)], &[0]) else {
                    assert!(entry.is_none(), "{kind} at {h}: held, its AIR refuses it");
                    continue;
                };
                let entry = entry.ok_or_else(|| format!("{kind} at {h}: not held"))?;
                assert!(
                    format!("{:?}", entry.layout()) == format!("{:?}", alone.layouts[0]),
                    "{kind} at {h}: another layout"
                );
                assert!(
                    format!("{:?}", entry.kind.buses) == format!("{:?}", alone.buses[0]),
                    "{kind} at {h}: other bus shapes"
                );
                let digest = stark::multilinear_block::table_digest::<
                    GoldilocksExtension,
                    multilinear::whir_hash::WhirSponge,
                >(h, w, preprocessed, air.bus_interactions());
                assert_eq!(entry.digest, digest, "{kind} at {h}: another digest");
                assert_eq!(entry.kind.preprocessed, preprocessed, "{kind}");
                assert_eq!(
                    Some(entry.kind.family.as_str()),
                    air.name().split('[').next(),
                    "{kind}"
                );
                held += 1;
            }
            Ok(held)
        })
        .expect("every admitted height is held");
        assert_eq!(held.iter().sum::<usize>(), table.shapes.len(), "no other");
        assert!(table.shapes.len() > kinds.len() * MAX_ENUM_VARS / 2);
    }

    use crate::block_whir::slot_plan;
    use crate::lfm::cluster_levels::{LeafMap, cluster_plan_from, range_leaf_source};
    use crate::lfm::designb_host::tests::{Spec, spec_statement, two_card_map};

    const ELF: &[u8] = include_bytes!("testdata/poc_rodata_commit.elf");

    fn base() -> (BlockFormat, crate::ProofOptions) {
        let format = BlockFormat::DEFAULT;
        let opts = super::super::super::proof::block_base_options_under(&format.zf);
        (format, opts)
    }

    fn frame_of(st: &OwnedBlockStatement) -> Result<BlockFrame, String> {
        let (format, opts) = base();
        crate::block_whir::block_frame(st.view(), ELF, &opts, &format).map_err(|e| format!("{e:?}"))
    }

    /// Two block-like statements (no proof) that differ in every per-block input: the number and
    /// heights of the CPU, KECCAK_RND and ECDAS tables, every other table's height, the runtime
    /// page ranges, the private pages and the public output's bytes. Groups in the prover's order.
    fn two_statements() -> [OwnedBlockStatement; 2] {
        let slot = |cpu, krnd, ecdas, h, runtime, private| Spec::Slot {
            cpu,
            krnd,
            ecdas,
            h,
            runtime,
            private,
        };
        let specs = [
            (slot(2, 1, 1, 8, &[2], 1), 0u8),
            (slot(3, 6, 2, 10, &[1, 3], 3), 7),
        ];
        specs.map(|(spec, byte)| {
            let mut st = spec_statement(ELF, &spec).expect("a block-like statement");
            st.public_output = vec![byte; 32];
            in_the_provers_order(st)
        })
    }

    /// `st` with its groups as the prover states them: each group's tables height-descending, its
    /// LOCAL_BYTES last, the groups in the canonical class order.
    fn in_the_provers_order(mut st: OwnedBlockStatement) -> OwnedBlockStatement {
        let raw = frame_of(&st).expect("its frame");
        let at = raw.local_base.unwrap_or(usize::MAX);
        for group in &mut st.groups {
            group.sort_by_key(|&t| {
                let t = t as usize;
                (t >= at, std::cmp::Reverse(raw.shapes[t].1))
            });
        }
        let raw = frame_of(&st).expect("its frame");
        let order = slot_plan::canonical_order(&slot_plan::frame_labels(&raw));
        st.groups = slot_plan::stated_groups(&st.groups, &order, at);
        st
    }

    /// The verifier's plan of `st` (two cards: under the leaf map `map`), with or without the
    /// release table, its prepared stacks committed on the host.
    fn plan_of(
        st: &OwnedBlockStatement,
        map: Option<&LeafMap>,
        lean: bool,
    ) -> Result<WhirBlockPlan, String> {
        let (format, opts) = base();
        let roots = if lean {
            PreparedRootsFrom::VerifierLean(KeyMode::Host, release_table(ELF)?)
        } else {
            PreparedRootsFrom::Verifier(KeyMode::Host)
        };
        let plan = cluster_plan_from(ELF.into(), &opts, &format, st.view(), roots, map);
        let _ = take_plan_split();
        plan
    }

    /// One-card and two-card statements with their leaf maps.
    fn cases() -> Vec<(&'static str, OwnedBlockStatement, Option<LeafMap>)> {
        let [a, b] = two_statements();
        let map = |st: &OwnedBlockStatement| two_card_map(st.groups.len()).expect("a leaf map");
        let (ma, mb) = (map(&a), map(&b));
        vec![
            ("one card", a.clone(), None),
            ("one card, another block", b.clone(), None),
            ("two cards", a, Some(ma)),
            ("two cards, another block", b, Some(mb)),
        ]
    }

    /// ★ The plan read off the release table is the full plan, field by field
    /// ([`compare_verifier_plans`]), on one card and under a two-card leaf map, and every
    /// statement fault gets the same verdict from both, with the same reason.
    #[test]
    fn the_lean_plan_is_the_full_plan_on_one_card_and_on_two() {
        let (mut same, mut refused) = (0, 0);
        let mut check = |name: &str, st: &OwnedBlockStatement, map: Option<&LeafMap>| match (
            plan_of(st, map, false),
            plan_of(st, map, true),
        ) {
            (Ok(full), Ok(lean)) => {
                let diffs = compare_verifier_plans(&full, &lean);
                assert!(diffs.is_empty(), "{name}: {diffs:?}");
                same += 1;
                Some(full)
            }
            (Err(full), Err(lean)) => {
                assert_eq!(full, lean, "{name}");
                refused += 1;
                None
            }
            (full, lean) => panic!(
                "{name}: full {:?}, lean {:?}",
                full.map(drop),
                lean.map(drop)
            ),
        };
        let cases = cases();
        let plans: Vec<WhirBlockPlan> = cases
            .iter()
            .map(|(name, st, map)| check(name, st, map.as_ref()).expect(name))
            .collect();
        for (name, st, map) in [&cases[0], &cases[2]] {
            for (fault, st) in faults(st) {
                let map = match map {
                    Some(_) => two_card_map(st.groups.len()).ok(),
                    None => None,
                };
                check(&format!("{name}, {fault}"), &st, map.as_ref());
            }
        }
        assert!(same >= 4 && refused > 0, "{same} equal, {refused} refused");
        // The compare sees another block's plan, and the same block's on two cards.
        assert!(!compare_verifier_plans(&plans[0], &plans[1]).is_empty());
        assert!(!compare_verifier_plans(&plans[0], &plans[2]).is_empty());
    }

    /// ★ Over two blocks that differ in every per-block input, each table's own AIR is its release
    /// entry (its layout and its bus, built from each), and no kind outside [`R2_INSTANCE_KINDS`]
    /// has interactions that move with the block: a new per-block constant fails here until its
    /// kind joins the list. Every listed kind does carry one.
    #[test]
    fn the_kinds_that_move_with_the_block_are_the_instance_kinds() {
        let table = release_table(ELF).expect("the release table");
        let (format, opts) = base();
        let parsed = executor::elf::Elf::load(ELF).expect("the ELF loads");
        let tag = crate::block_whir::block_format_tag(&format);
        let decoded = crate::tables::decode::decoded_for_verifier(ELF, &parsed, &tag)
            .expect("the ELF decodes");
        let kinds = canonical_kind_airs(ELF.into(), &decoded, &opts, &format).expect("the kinds");
        type Kinds = std::collections::BTreeSet<String>;
        let [a, mut b] = two_statements();
        b.public_output.truncate(64);
        let (mut moved, mut seen) = (Kinds::new(), Kinds::new());
        let mut compared = 0;
        for st in [a, b] {
            let frame = frame_of(&st).expect("the frame");
            let refs = frame.airs.air_refs();
            table
                .check_airs(&refs, &frame.shapes)
                .expect("the release's");
            r2_check_kind_airs(&frame, &kinds).expect("each kind's canonical AIR");
            for (t, air) in refs.iter().enumerate() {
                let kind = slot_plan::kind_of(air.name());
                let (w, h) = frame.shapes[t];
                assert!(table.holds(&kind, w, h), "{kind} at {h}: no entry");
                let own = Shapes::build(&refs, &frame.shapes, &[t]).expect("the table's own");
                let held = table.shapes_for(&refs, &frame.shapes, &[t]).expect("held");
                // The bus the plan and the walk read, then the layout: its factors and constraint
                // program, and the interactions it carries (an instance kind's hold the release's
                // constants there, which no reader of the plan takes).
                assert!(
                    format!("{:?}", own.buses) == format!("{:?}", held.buses),
                    "{} at {h}: the release table gives another bus",
                    air.name()
                );
                let (o, l) = (own.layouts[0].statement(), held.layouts[0].statement());
                assert!(
                    o.slot_of == l.slot_of && format!("{:?}", o.shape) == format!("{:?}", l.shape),
                    "{} at {h}: the release table gives another layout",
                    air.name()
                );
                assert_eq!(own.layouts[0].num_vars(), held.layouts[0].num_vars());
                assert!(same_but_constants(o.interactions, l.interactions));
                if o.interactions != l.interactions {
                    moved.insert(kind.clone());
                }
                seen.insert(kind);
                compared += 1;
            }
        }
        // Every listed kind is in the blocks, and all but PAGE_W move there: the ELF's one data page
        // is at base 0, its release entry's.
        let listed: Kinds = R2_INSTANCE_KINDS.iter().map(|k| k.to_string()).collect();
        assert!(listed.is_subset(&seen), "{seen:?}");
        let mut want = listed;
        want.remove("PAGE_W");
        assert_eq!(moved, want, "over {compared} tables");
        // Each listed kind's interactions move with its own parameter.
        let d10 = d10_bodies(&opts).expect("the instance kinds' bodies");
        for kind in R2_INSTANCE_KINDS {
            let (at_0, at_1) = match kind {
                "CPU" => (&d10.cpu[0], &d10.cpu[1]),
                "REGISTER" => (&d10.register[0], &d10.register[1]),
                _ => (&d10.pages[kind][0], &d10.pages[kind][1]),
            };
            let moves = at_0.bus_interactions() != at_1.bus_interactions();
            assert!(moves, "{kind} carries no per-block constant");
        }
    }

    /// ★ An ordinary kind whose interactions carry a per-block constant (LOCAL_BYTES, one received
    /// value moved by the block's private page count) is refused by name when the plan is derived.
    /// Nothing else would see it: its release entry still gives the plan the release's constant.
    #[test]
    fn a_kind_with_a_per_block_constant_is_refused_by_name() {
        use crate::tables::local_bytes::{bus_interactions, cols};
        use stark::lookup::{BusValue, LinearTerm};
        let table = release_table(ELF).expect("the release table");
        let [st, _] = two_statements();
        plan_of(&st, None, true)
            .map(drop)
            .expect("the honest kinds");
        let mut own = bus_interactions();
        own[0].values[0] = BusValue::Linear(vec![
            LinearTerm::Column {
                coefficient: 1,
                column: cols::X,
            },
            LinearTerm::Constant(st.num_private_input_pages as i64),
        ]);
        crate::LOCAL_BYTES_INTERACTIONS_FOR_TEST.with(|c| *c.borrow_mut() = Some(own.clone()));
        let map = two_card_map(st.groups.len()).expect("a leaf map");
        let got = [None, Some(&map)].map(|map| plan_of(&st, map, true).map(drop));
        let frame = frame_of(&st);
        crate::LOCAL_BYTES_INTERACTIONS_FOR_TEST.with(|c| *c.borrow_mut() = None);
        for got in got {
            let e = got.expect_err("refused");
            assert!(
                e.starts_with("LOCAL_BYTES[0] (table ")
                    && e.ends_with("its interactions are not its release entry's: refused"),
                "{e}"
            );
        }
        let frame = frame.expect("the frame builds");
        let refs = frame.airs.air_refs();
        let t = refs
            .iter()
            .position(|a| a.name() == "LOCAL_BYTES[0]")
            .expect("the table");
        let bus = |s: Result<Shapes<'_>, String>| format!("{:?}", s.expect("its shape").buses);
        assert_ne!(
            bus(Shapes::build(&refs, &frame.shapes, &[t])),
            bus(table.shapes_for(&refs, &frame.shapes, &[t])),
            "the entry hides the moved constant"
        );
        // An instance kind may move a constant, not its interactions' number, bus or direction.
        let canon = bus_interactions();
        assert!(same_but_constants(&own, &canon));
        assert!(!same_but_constants(&own[1..], &canon));
        let mut sends = canon.clone();
        sends[0].is_sender = !sends[0].is_sender;
        assert!(!same_but_constants(&sends, &canon));
        let mut other = canon.clone();
        other[0].bus_id += 1;
        assert!(!same_but_constants(&other, &canon));
    }

    /// A derivation under other proof options or another block format than the release table's is
    /// refused by name.
    #[test]
    fn the_release_table_is_refused_under_another_format() {
        let table = release_table(ELF).expect("the release table");
        let (format, opts) = base();
        table.check_made_for(&opts, &format).expect("its own");
        let mut other = opts.clone();
        other.grinding_factor ^= 1;
        let forms = crate::tables::keccak_rnd::KeccakRndForm::LeanLocal;
        let mut lean_format = BlockFormat {
            keccak_rnd: forms,
            ..format
        };
        if format!("{lean_format:?}") == format!("{format:?}") {
            lean_format.keccak_rnd = crate::tables::keccak_rnd::KeccakRndForm::Lean;
        }
        let [st, _] = two_statements();
        for (opts, format, what) in [
            (&other, &format, "proof options"),
            (&opts, &lean_format, "block format"),
        ] {
            let want = format!("the release shape table was made under other {what}: refused");
            assert_eq!(table.check_made_for(opts, format), Err(want.clone()));
            let roots = PreparedRootsFrom::VerifierLean(KeyMode::Host, table);
            let got = cluster_plan_from(ELF.into(), opts, format, st.view(), roots, None);
            let e = got.map(drop).expect_err("refused");
            // Another format may refuse the statement's frame before the plan reads the table.
            assert!(
                e == want || (what == "block format" && e.starts_with("statement: ")),
                "{e}"
            );
        }
    }

    /// ★ Governance from the release records gives the AIR frame's verdict: the same caps, or a
    /// refusal by the same rule, over two blocks, every statement fault, and each class's ladder
    /// cap set at the block's tallest bin (governed) and one step under it (refused by rule 4).
    #[test]
    fn lean_governance_is_the_frames_over_the_faults_and_at_the_cap_edges() {
        use crate::lfm::l1_counts::{CAP_OVERRIDE, cap_of, counted_bins};
        let table = release_table(ELF).expect("the release table");
        let (format, _) = base();
        let rule = |e: &str| R2_GOV_RULES.iter().position(|r| e.starts_with(r));
        // `Ok`: the caps; `Err`: the rule that refused (both sides').
        let both = |name: &str, st: &OwnedBlockStatement, frame: &BlockFrame| {
            let s = st.view();
            let full = r2_governs_in(frame, &format);
            let lean = lean_governs(table, &s, &format);
            match (full, lean) {
                (Ok(f), Ok(l)) => {
                    assert_eq!(f.ladder_caps, l.ladder_caps, "{name}");
                    Ok(())
                }
                (Err(f), Err(l)) => {
                    assert!(
                        rule(&f).is_some() && rule(&f) == rule(&l),
                        "{name}: {f} / {l}"
                    );
                    Err(rule(&f))
                }
                (f, l) => panic!("{name}: full {:?}, lean {:?}", f.map(drop), l.map(drop)),
            }
        };
        let (mut honest, mut governed, mut refused, mut edges) = (0, 0, 0, 0);
        let gov = [8, 10].map(|h| {
            let mut st = spec_statement(ELF, &Spec::Gov { h }).expect("a statement");
            st.public_output = Vec::new();
            in_the_provers_order(st)
        });
        for st in two_statements().into_iter().chain(gov) {
            let frame = frame_of(&st).expect("the frame");
            let taken = both("no fault", &st, &frame).is_ok();
            honest += usize::from(taken);
            for (fault, st) in faults(&st) {
                // A statement the frame refuses never reaches governance.
                let Ok(frame) = frame_of(&st) else { continue };
                match both(fault, &st, &frame) {
                    Ok(()) => governed += 1,
                    Err(_) => refused += 1,
                }
            }
            if !taken {
                continue;
            }
            let bins = counted_bins(&frame, &format).expect("the bins");
            let classes: std::collections::BTreeSet<char> = bins.iter().map(|b| b.class).collect();
            for class in classes.into_iter().filter(|&c| cap_of(c).is_some()) {
                let steps = bins
                    .iter()
                    .filter(|b| b.class == class)
                    .map(|b| b.steps.len());
                let most = steps.max().expect("a bin");
                let at = |cap: usize| {
                    CAP_OVERRIDE.with(|c| c.set(Some((class, cap))));
                    let got = both(&format!("class {class}, cap {cap}"), &st, &frame);
                    CAP_OVERRIDE.with(|c| c.set(None));
                    got
                };
                assert_eq!(at(most), Ok(()), "class {class}: {most} steps at its cap");
                assert_eq!(at(most - 1), Err(Some(4)), "class {class}: one step over");
                edges += 1;
            }
        }
        println!(
            "governance: {honest} of 4 blocks governed; faults {governed} governed, {refused} \
             refused; {edges} cap edges"
        );
        assert!(honest > 0 && refused > 0 && edges > 0);
    }

    /// ★ Level 1's program from the release table's plan and shapes is the full derivation's,
    /// instruction by instruction: one card's, and each range leaf's of two cards.
    #[test]
    #[ignore = "emits level 1 of four statements twice; box only"]
    fn the_lean_plan_emits_the_full_plans_level_1() {
        let table = release_table(ELF).expect("the release table");
        for (name, st, map) in cases() {
            let programs = |lean: bool| -> Vec<Vec<crate::lfm::instr::Instr>> {
                let plan = plan_of(&st, map.as_ref(), lean).expect(name);
                s2::SHAPES.with(|s| s.set(lean.then_some(table)));
                let made = match map {
                    None => vec![plan.closed_block_source_marked().expect(name).0],
                    Some(_) => (0..plan.partition().num_leaves())
                        .map(|leaf| range_leaf_source(&plan, leaf).expect(name).0)
                        .collect(),
                };
                s2::SHAPES.with(|s| s.set(None));
                made
            };
            let (full, lean) = (programs(false), programs(true));
            let sizes: Vec<usize> = full.iter().map(Vec::len).collect();
            assert!(full == lean, "{name}: another program");
            println!("LEAN PROGRAM {name}: {sizes:?} instructions, equal");
        }
    }
}
