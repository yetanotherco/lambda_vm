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
    let (_, f) = F::from_fixed_published(bytes, None)
        .or_else(|_| F::from_published(bytes, None))
        .or_else(|_| F::from_range_published(bytes, None))
        .map_err(|e| format!("not a block file: {e}"))?;
    let mut s = f.statement;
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
        "first plan (roots committed) {commit_s:.3}s | groups {} tables {} local groups {} ladder_caps {:?} route2_labels {} route2_leaf {}\n",
        first.groups.len(),
        first.frame.order.len(),
        local_groups,
        first.ladder_caps,
        first.commit_labels.is_some(),
        first.route2_leaf.is_some(),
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
            let _ = crate::block_whir::slot_plan::route2_admit(&frame, &format)?;
        }
        admit.push(t.elapsed().as_secs_f64());
        let t = Instant::now();
        let g = r2_governs_in(
            R2GovMode::Ladders,
            crate::block_whir::BlockProgram::loaded(elf, &parsed),
            &frame,
            &st,
            &format,
            &opts,
        );
        gov.push(t.elapsed().as_secs_f64());
        if let Err(e) = &g {
            if flaps.get("gov_reason").is_none() {
                out.push_str(&format!("governance: not governed: {e}\n"));
                flaps.insert("gov_reason", Vec::new());
            }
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
        "  route2_admit {:.1} ms, governance {:.1} ms\n",
        median(&mut admit) * 1e3,
        median(&mut gov) * 1e3
    ));
    Ok(out)
}

// ============================ the lean plan ============================

use crate::block_whir::{KeyedFrame, KindFacts};
use crate::lfm::route2_key::KindRecord;

/// The largest table height (in variables) the prototype's table enumerates.
const MAX_ENUM_VARS: usize = 26;

/// One table shape of the shape table: a kind at a width and a height.
type ShapeKey = (String, usize, usize);

/// What the lean plan reads of one (kind, width, height): the table's layout and bus shapes (for
/// the class split) and its local digest.
struct ShapeEntry {
    layout: TableLayout<'static, GoldilocksField, GoldilocksExtension>,
    buses: Vec<InteractionShape<GoldilocksExtension>>,
    digest: stark::multilinear_block::TableDigest,
    family: String,
}

/// The per-kind x per-height shape table, per release and ELF: each kind's record (route 2's
/// front end K facts), the ELF's pages by kind, and every (kind, width, height)'s layout, bus
/// shapes and digest. PROTOTYPE: filled from the AIR sets of training blocks' full frames
/// ([`Self::absorb`]), not yet by enumeration at release; the AIR sets are kept for the process.
#[derive(Default)]
pub struct ShapeTable {
    kinds: std::collections::BTreeMap<String, KindRecord>,
    facts: HashMap<String, KindFacts>,
    genesis: Vec<crate::tables::page::PageConfig>,
    shapes: HashMap<ShapeKey, ShapeEntry>,
    /// Kinds whose tables at one (width, height) were seen with two digests (an instance kind:
    /// its AIR carries per-block constants).
    pub instance_conflicts: std::collections::BTreeSet<String>,
}

impl ShapeTable {
    /// Absorb one statement's full frame (today's AIR set) into the table.
    pub fn absorb(&mut self, elf: &[u8], statement: &OwnedBlockStatement) -> Result<(), String> {
        let format = BlockFormat::DEFAULT;
        let opts = super::super::proof::block_base_options_under(&format.zf);
        let st = statement.view();
        let parsed = executor::elf::Elf::load(elf).map_err(|e| format!("{e}"))?;
        if self.genesis.is_empty() {
            self.genesis = crate::block_whir::light_page_configs(
                &crate::Traces::page_configs_from_elf(&parsed),
            );
        }
        let frame = crate::block_whir::block_frame_laps(
            st,
            crate::block_whir::BlockProgram::loaded(elf, &parsed),
            &opts,
            &format,
            None,
        )
        .map_err(|e| format!("{e:?}"))?;
        for r in super::super::route2_key_build::kind_records(&frame)? {
            self.kinds.entry(r.kind.clone()).or_insert(r);
        }
        self.facts = super::super::route2_admit::kind_facts(
            &self.kinds.values().cloned().collect::<Vec<_>>(),
        );
        let shapes = frame.shapes.clone();
        let order = frame.order.clone();
        let airs: &'static crate::VmAirs = Box::leak(Box::new(frame.airs));
        let refs = airs.air_refs();
        for &t in &order {
            let air: &'static DynAir<'static> = refs[t];
            let (w, v) = shapes[t];
            let kind = crate::block_whir::slot_plan::kind_of(air.name());
            let preprocessed = if air.is_preprocessed() {
                air.num_precomputed_columns()
            } else {
                0
            };
            let digest = stark::multilinear_block::table_digest::<
                GoldilocksExtension,
                multilinear::whir_hash::WhirSponge,
            >(v, w, preprocessed, air.bus_interactions());
            let key = (kind.clone(), w, v);
            if let Some(e) = self.shapes.get(&key) {
                if e.digest != digest {
                    self.instance_conflicts.insert(kind);
                }
                continue;
            }
            // Every height of this kind at this width (the release enumeration's stand-in: the
            // kind's AIR from this statement at each height a table may state). A height whose
            // layout the AIR refuses is left out: today's plan refuses it at `Shapes::build`.
            let name = air.name();
            for h in 0..=MAX_ENUM_VARS {
                let hk = (kind.clone(), w, h);
                if self.shapes.contains_key(&hk) {
                    continue;
                }
                let mut at = shapes.clone();
                at[t] = (w, h);
                let Ok(one) = Shapes::build(&refs, &at, &[t]) else {
                    continue;
                };
                let digest = stark::multilinear_block::table_digest::<
                    GoldilocksExtension,
                    multilinear::whir_hash::WhirSponge,
                >(h, w, preprocessed, air.bus_interactions());
                self.shapes.insert(
                    hk,
                    ShapeEntry {
                        layout: one.layouts.into_iter().next().unwrap(),
                        buses: one.buses.into_iter().next().unwrap(),
                        digest,
                        family: name.split('[').next().unwrap_or(name).to_string(),
                    },
                );
            }
        }
        Ok(())
    }

    /// Entries, kinds.
    pub fn size(&self) -> (usize, usize) {
        (self.shapes.len(), self.kinds.len())
    }
}

/// What the design-B host verifier reads of a statement's plan: the statement's checks passed,
/// the frame (names, kinds, shapes, order, group sizes, stack layouts and domains), route 2's
/// ladder caps and commit labels, and the local digests and class split.
pub struct LeanPlan {
    pub frame: KeyedFrame,
    pub ladder_caps: Vec<Option<usize>>,
    pub labels: Option<Vec<usize>>,
    pub digests: Vec<stark::multilinear_block::TableDigest>,
    pub classes: Vec<Option<std::sync::Arc<GroupClasses>>>,
}

thread_local! {
    static LEAN_LAPS: std::cell::RefCell<Vec<[f64; 5]>> = const { std::cell::RefCell::new(Vec::new()) };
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
    let (frame, desc) = super::super::route2_admit::Desc::of_statement_keyed(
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
    let desc = desc.with_pair(super::super::route2_routing::statement_pair(&statement));
    let ladder_caps = r2_rules_0_to_2(&format, statement.public_output, true, true)
        .ok()
        .and_then(|()| {
            super::super::route2_admit::admit(
                &desc,
                super::super::route2_admit::Enforce {
                    rule4: true,
                    rule5: false,
                },
                None,
            )
            .ok()
        })
        .map_or_else(Vec::new, |a| a.caps);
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
            for e in &entries {
                digests.push(if sends {
                    e.digest
                } else {
                    [0u8; multilinear::whir_hash::WHIR_DIGEST_BYTES]
                });
            }
            let local = entries.iter().any(|e| {
                e.layout
                    .statement()
                    .interactions
                    .iter()
                    .any(|i| buses.contains(&i.bus_id))
            });
            if !local {
                classes.push(None);
                continue;
            }
            let key: ClassKey = entries
                .iter()
                .map(|e| {
                    (
                        e.digest,
                        e.family.clone(),
                        e.layout.shape().degree(),
                        e.layout.kinds().len(),
                    )
                })
                .collect();
            if let Some((_, c)) = seen.iter().find(|(k, _)| *k == key) {
                classes.push(Some(c.clone()));
                continue;
            }
            let c = std::sync::Arc::new(lean_classes(&entries, &buses, planning)?);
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
                                            .map(|i| (i.bus_id.clone(), i.elements.len()))
                                            .collect::<Vec<_>>(),
                                        format!("{:?}", s.plan),
                                    )
                                };
                                (c.tables, side(&c.global), side(&c.local))
                            };
                            if sig(a) != sig(b) {
                                diffs.push(format!("group {g} class split"));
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
    let names = ["frame+desc", "labels", "governance", "local+classes"];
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

/// [`Shapes::classes`] over the shape table's entries: the same split and plans; each member's
/// class buses are its table's cached interaction shapes filtered to the class
/// (`interaction_shapes` maps interaction by interaction, and `split_by_class` keeps their order),
/// so no interaction is probed again.
fn lean_classes(
    entries: &[&ShapeEntry],
    buses: &[u64],
    planning: BatchedPlanning,
) -> Result<GroupClasses, String> {
    let statements: Vec<_> = entries.iter().map(|e| e.layout.statement()).collect();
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
                entries[t]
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
        tables: entries.len(),
        global: class(false)?,
        local: class(true)?,
    })
}
