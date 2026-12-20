//! Route-2 admission core (design D-ROUTE2-FIXED-ADMISSION, N2): governance rules 3, 4 and 5
//! computed from the statement's heights, its groups, its page bases and ONE template per table
//! (its width, its interaction counts on the local and the global buses, its batched-rule degree,
//! whether it reads a shifted row), without the AIR objects and without the plan machinery's
//! repeated layout passes.
//!
//! One core, two front ends (design 1.5):
//! - front end F ([`Desc::of_frame`]): every input read from the statement's own frame and AIRs
//!   (each table's template from its own layout). Governance (`whir_block::r2_leaf_governs`) calls
//!   the core through it, so the default verifier and the prover derive rules 3-5 here.
//! - front end K ([`Desc::of_frame_keyed`] today; the fixed-key verifier's ELF frame later): the
//!   templates from a per-ELF key ([`KindKey`], one template per record kind).
//!
//! D10's instance check is NOT here: it sits beside rule 8 (it compares AIRs).
#![allow(
    clippy::type_complexity,
    reason = "route-2 PoC: tuple shapes kept as written"
)]

use std::collections::HashMap;

use multilinear::whir_chain::{ArgueFormat, StackVars};
use stark::multilinear_table::{ArguePlan, ArgueShape, argue_plan_packed};

use crate::block_whir::BlockFrame;
use crate::block_whir::slot_plan::{self, SlotSchedule};
use crate::lfm::route2_counts::CountedBin;
use crate::lfm::route2_routing::{self, StreamRoute};

/// One table's template: what the per-statement rules read from its AIR at its height.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct KindTemplate {
    pub width: usize,
    pub local_m: usize,
    pub global_m: usize,
    pub degree: usize,
    pub shifted: bool,
}

/// The per-ELF key of front end K: a template per record kind.
#[derive(Clone, Debug, Default)]
pub(crate) struct KindKey {
    pub kinds: HashMap<String, KindTemplate>,
}

impl KindKey {
    /// Adds every table of `frame` (the key builder's job, once per ELF). Returns the kinds whose
    /// template disagrees with one already in the key.
    pub(crate) fn absorb(&mut self, frame: &BlockFrame) -> Result<Vec<String>, String> {
        let refs = frame.airs.air_refs();
        let tmpls = frame_templates(frame)?;
        let mut bad = Vec::new();
        for &air in &frame.order {
            let kind = slot_plan::kind_of(refs[air].name());
            let t = tmpls[air];
            match self.kinds.get(&kind) {
                Some(old) if *old != t => bad.push(format!("{kind}: {old:?} vs {t:?}")),
                Some(_) => {}
                None => {
                    self.kinds.insert(kind, t);
                }
            }
        }
        Ok(bad)
    }
}

/// Every table's template in AIR order, each from its own AIR at its stated shape (front end F).
/// A table outside the stated order keeps a zero template (the core reads only ordered tables).
pub(crate) fn frame_templates(frame: &BlockFrame) -> Result<Vec<KindTemplate>, String> {
    let refs = frame.airs.air_refs();
    let buses: &[u64] = if frame.local_base.is_some() {
        &crate::tables::local_bytes::LOCAL_BUSES
    } else {
        &[]
    };
    let zero = KindTemplate {
        width: 0,
        local_m: 0,
        global_m: 0,
        degree: 0,
        shifted: false,
    };
    let mut out = vec![zero; refs.len()];
    for &air in &frame.order {
        let (w, v) = *frame
            .shapes
            .get(air)
            .ok_or_else(|| format!("table {air}: no shape"))?;
        let layout = crate::multilinear_prove::layout_of(refs[air], w, v)
            .map_err(|e| format!("table {}: layout {e:?}", refs[air].name()))?;
        let st = layout.statement();
        let (on_local, rest) =
            stark::multilinear_table::batched::split_by_class(st.interactions, buses);
        let shape = ArgueShape::of(&st);
        if st.num_vars != v {
            return Err(format!(
                "table {}: its statement's rows are not its stated height",
                refs[air].name()
            ));
        }
        out[air] = KindTemplate {
            width: w,
            local_m: on_local.len(),
            global_m: rest.len(),
            degree: shape.degree,
            shifted: shape.shifted,
        };
    }
    Ok(out)
}

/// The statement as the core reads it: per table in AIR order its kind, stated height and
/// template; the proof's order and group sizes; the page bases (AIR order from `first_page`);
/// whether local lookups are on; the format's constants.
#[derive(Clone, Debug)]
pub(crate) struct Desc {
    pub kinds: Vec<String>,
    pub vars: Vec<usize>,
    pub tmpls: Vec<KindTemplate>,
    pub order: Vec<usize>,
    pub sizes: Vec<usize>,
    pub page_bases: Vec<u64>,
    pub first_page: usize,
    pub local: bool,
    pub argue: ArgueFormat,
    pub stack: StackVars,
    /// Route 2 pair: the statement carries a split ([`route2_routing::statement_pair`]); selects
    /// [`route2_routing::R2Profile::Pair`]. The frame front ends set it from the statement
    /// ([`Self::with_pair`]); the keyed front end from its own statement.
    pub pair: bool,
}

impl Desc {
    /// This description for a statement that is (`pair`) or is not a pair statement.
    pub(crate) fn with_pair(self, pair: bool) -> Self {
        Self { pair, ..self }
    }

    fn of_frame_with(frame: &BlockFrame, tmpls: Vec<KindTemplate>) -> Result<Self, String> {
        let refs = frame.airs.air_refs();
        Ok(Self {
            kinds: refs.iter().map(|a| slot_plan::kind_of(a.name())).collect(),
            vars: frame.shapes.iter().map(|s| s.1).collect(),
            tmpls,
            order: frame.order.clone(),
            sizes: frame.sizes.clone(),
            page_bases: frame.page_tables.iter().map(|t| t.base).collect(),
            first_page: crate::block_whir::first_page_index(&frame.airs)
                .map_err(|e| format!("{e:?}"))?,
            local: frame.local_base.is_some(),
            argue: frame.config.format.argue,
            stack: frame.config.format.stack,
            pair: false,
        })
    }

    /// Front end F: everything from the frame, each table's template from its own AIR.
    pub(crate) fn of_frame(frame: &BlockFrame) -> Result<Self, String> {
        Self::of_frame_with(frame, frame_templates(frame)?)
    }
}

/// Front end K's kind facts (the AIR-free frame's input) from the key's kind records: the width
/// and the local-receive flag as recorded; a kind sends on a local bus when it has local
/// interactions and does not receive (only LOCAL_BYTES receives, and the frame refuses any other
/// receiver).
pub(crate) fn kind_facts(
    kinds: &[crate::lfm::route2_key::KindRecord],
) -> HashMap<String, crate::block_whir::KindFacts> {
    kinds
        .iter()
        .map(|k| {
            (
                k.kind.clone(),
                crate::block_whir::KindFacts {
                    width: k.tmpl.width,
                    receives_local: k.receives_local,
                    sends_local: k.tmpl.local_m > 0 && !k.receives_local,
                },
            )
        })
        .collect()
}

impl Desc {
    /// Front end K end to end (design N3): the AIR-free frame of `statement` over the ELF's pages
    /// by kind (`genesis`, [`crate::block_whir::light_page_configs`]), then the core's
    /// description, every template from the key's kind records. No AIR is built.
    pub(crate) fn of_statement_keyed(
        statement: crate::block_whir::BlockStatement<'_>,
        genesis: &[crate::tables::page::PageConfig],
        format: &crate::block_whir::BlockFormat,
        kinds: &[crate::lfm::route2_key::KindRecord],
        facts: &HashMap<String, crate::block_whir::KindFacts>,
    ) -> Result<(crate::block_whir::KeyedFrame, Self), String> {
        let kf =
            crate::block_whir::keyed_frame(statement, genesis, format, &|k| facts.get(k).copied())
                .map_err(|e| format!("{e:?}"))?;
        let by_kind: HashMap<&str, KindTemplate> =
            kinds.iter().map(|k| (k.kind.as_str(), k.tmpl)).collect();
        let tmpls = kf
            .kinds
            .iter()
            .map(|k| {
                by_kind
                    .get(k.as_str())
                    .copied()
                    .ok_or_else(|| format!("kind {k} not in the key"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let first_page = if kf.counts.page_tables.is_empty() {
            kf.names.len()
        } else {
            let families = kf.counts.families(statement.table_counts);
            crate::family_start(crate::AirFamily::Page, |f| families.count(f))
        };
        let desc = Self {
            kinds: kf.kinds.clone(),
            vars: kf.shapes.iter().map(|s| s.1).collect(),
            tmpls,
            order: kf.stacks.order.clone(),
            sizes: kf.stacks.sizes.clone(),
            page_bases: kf.counts.page_tables.iter().map(|t| t.base).collect(),
            first_page,
            local: kf.local_base.is_some(),
            argue: kf.stacks.config.format.argue,
            stack: kf.stacks.config.format.stack,
            pair: route2_routing::statement_pair(&statement),
        };
        Ok((kf, desc))
    }
}

/// The core's answers: rule 3's schedule, rule 4's bins and caps, rule 5's routes, and each
/// group's class.
#[derive(Clone, Debug)]
pub(crate) struct AdmitOut {
    pub schedule: SlotSchedule,
    pub classes: Vec<Option<char>>,
    /// Each group's stack (its opening shape is `(n_stack, num_polys)`).
    pub layouts: Vec<multilinear::stacking::StackedLayout>,
    pub caps: Vec<Option<usize>>,
    pub routes: Vec<StreamRoute>,
    /// The statement's entry profile ([`route2_routing::R2Profile::select`]); rules 5, 6 and 9
    /// are enforced at its caps.
    pub profile: route2_routing::R2Profile,
}

/// Which rules the core enforces (tests' mutants leave rule 4 or 5 out, as governance's `skip`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Enforce {
    /// Rule 4: no bin over its class's step capacity.
    pub rule4: bool,
    /// Rule 5: kind degrees, full K, last-K senders, opening envelopes, the fixed routes, the
    /// local leaf's plan and the routed streams' caps. Off: every route is returned unchecked
    /// (`stream_routes_checked(.., false)`).
    pub rule5: bool,
}

impl Enforce {
    #[cfg(test)]
    pub(crate) const ALL: Self = Self {
        rule4: true,
        rule5: true,
    };
}

/// Per-part seconds of [`admit`] (stacks + classes, rule 3, rule 4, rule 5).
pub(crate) type Laps = [f64; 4];

/// A refusal: the rule (3, 4 or 5) and its reason.
pub(crate) type Refusal = (usize, String);

/// One class's ArgueShapes (local, global, or every interaction) of a group's members, with the
/// class members' indices ([`stark::multilinear_table::batched::ClassTables`] by counts).
fn class_shapes(
    members: &[(usize, KindTemplate)],
    which: Option<bool>,
) -> (Vec<usize>, Vec<ArgueShape>) {
    let mut idx = Vec::new();
    let mut shapes = Vec::new();
    for (t, &(vars, k)) in members.iter().enumerate() {
        let m = match which {
            None => k.local_m + k.global_m,
            Some(true) => {
                if k.local_m == 0 {
                    continue;
                }
                k.local_m
            }
            Some(false) => {
                if k.global_m == 0 && k.local_m > 0 {
                    continue;
                }
                k.global_m
            }
        };
        idx.push(t);
        shapes.push(ArgueShape {
            num_vars: vars,
            input_vars: multilinear::logup::input_layer_vars(m, vars),
            degree: k.degree,
            shifted: k.shifted,
            interactions: m,
        });
    }
    (idx, shapes)
}

/// D12 routes the native first-fit bins, with one tree per local member.
pub(crate) fn local_plan_fits_leaf(plan: &ArguePlan, members: usize) -> bool {
    let mut seen = vec![false; members];
    plan.chunks.len() == members
        && plan.chunks.iter().all(|c| c.count == 1)
        && plan.bins.iter().all(|bin| {
            !bin.is_empty()
                && bin.windows(2).all(|w| w[0] < w[1])
                && bin.iter().all(|&member| {
                    seen.get_mut(member)
                        .is_some_and(|used| !std::mem::replace(used, true))
                })
        })
        && seen.into_iter().all(|used| used)
}

/// ★ Governance rules 3, 4 and 5 (without D10's instance check, which sits beside rule 8): the
/// slot schedule and the statement rules, every bin's ladder and the class caps, the routes.
pub(crate) fn admit(
    d: &Desc,
    enforce: Enforce,
    laps: Option<&mut Laps>,
) -> Result<AdmitOut, Refusal> {
    let r3 = |e: String| (3usize, e);
    let t0 = std::time::Instant::now();
    let ArgueFormat::Batched {
        bin_log_cells,
        pack,
        ladder,
    } = d.argue
    else {
        return Err(r3("route 2 takes the batched argue".into()));
    };
    let tm = |air: usize| -> Result<KindTemplate, String> {
        d.tmpls
            .get(air)
            .copied()
            .ok_or_else(|| format!("table {air}: no template"))
    };
    let kind = |air: usize| -> Result<&str, String> {
        d.kinds
            .get(air)
            .map(String::as_str)
            .ok_or_else(|| format!("table {air}: no kind"))
    };
    let vars = |air: usize| -> Result<usize, String> {
        d.vars
            .get(air)
            .copied()
            .ok_or_else(|| format!("table {air}: no height"))
    };
    if d.sizes.iter().sum::<usize>() != d.order.len() {
        return Err(r3("the group sizes do not cover the stated order".into()));
    }
    // Per group: members (AIR ids), their (kind, height), the stack.
    let group_shapes: Vec<(usize, usize)> = d
        .order
        .iter()
        .map(|&a| Ok((tm(a)?.width, vars(a)?)))
        .collect::<Result<_, String>>()
        .map_err(r3)?;
    let layouts = stark::multilinear_table::global_layouts(&group_shapes, &d.sizes, d.stack)
        .map_err(|e| r3(format!("{e:?}")))?;
    let mut groups: Vec<&[usize]> = Vec::with_capacity(d.sizes.len());
    let mut at = 0usize;
    for &s in &d.sizes {
        groups.push(&d.order[at..at + s]);
        at += s;
    }
    let tables: Vec<Vec<(String, usize)>> = groups
        .iter()
        .map(|m| {
            m.iter()
                .map(|&a| Ok((kind(a)?.to_string(), vars(a)?)))
                .collect::<Result<_, String>>()
        })
        .collect::<Result<_, String>>()
        .map_err(r3)?;
    let classes: Vec<Option<char>> = tables
        .iter()
        .zip(&layouts)
        .map(|(t, l)| slot_plan::class_of(t, l.num_polys()))
        .collect();
    let t1 = std::time::Instant::now();

    // ---- Rule 3: the slot schedule and the statement rules (`slot_schedule`, `check_f_degrees`,
    // `check_no_shift`, `check_cpu_record_order`, `check_page_bases`).
    let mut class_str = String::new();
    let mut records = Vec::new();
    let mut member_slots = Vec::with_capacity(d.sizes.len());
    for (g, members) in groups.iter().enumerate() {
        let tables = &tables[g];
        let class = classes[g].ok_or_else(|| r3(format!("group {g}: no slot class admits it")))?;
        let own: Vec<&(String, usize)> = tables.iter().filter(|t| t.0 != "LOCAL_BYTES").collect();
        if own.windows(2).any(|w| w[0].1 < w[1].1) {
            return Err(r3(format!(
                "group {g}: not in canonical (height-descending) order"
            )));
        }
        if tables
            .iter()
            .position(|t| t.0 == "LOCAL_BYTES")
            .is_some_and(|p| p + 1 != tables.len())
        {
            return Err(r3(format!("group {g}: the closer is not last")));
        }
        class_str.push(class);
        let layout = &layouts[g];
        let mut column = 0usize;
        let mut firsts = Vec::with_capacity(members.len());
        for &air in members.iter() {
            let p = layout
                .placement(column)
                .ok_or_else(|| r3("a table past the stack's columns".into()))?;
            firsts.push(((p.poly as u64) << p.n_stack) + p.offset as u64);
            column += tm(air).map_err(r3)?.width;
        }
        let list = slot_plan::class_list(class);
        let mut used = vec![false; members.len()];
        let mut slot_of = vec![usize::MAX; members.len()];
        for (kind, slots) in list {
            let kind_id = slot_plan::RECORD_KINDS
                .iter()
                .position(|k| *k == kind)
                .map_or(255u8, |i| i as u8);
            let mut taken = 0usize;
            for (i, &air) in members.iter().enumerate() {
                if taken == slots {
                    break;
                }
                if used[i] || tables[i].0 != kind {
                    continue;
                }
                used[i] = true;
                slot_of[i] = records.len() / slot_plan::RECORD_BYTES;
                taken += 1;
                // Review R-ROUTE2-D10B I1: a page kind's aux is its page table's base >> 12; a
                // page AIR outside the page-table range is an error, never a silent 0.
                let aux = if kind.starts_with("PAGE") {
                    air.checked_sub(d.first_page)
                        .and_then(|i| d.page_bases.get(i))
                        .map(|b| (b >> 12) as u32)
                        .ok_or_else(|| r3("a page kind's AIR outside the page tables".into()))?
                } else {
                    0
                };
                let offset =
                    u32::try_from(firsts[i]).map_err(|_| r3("an offset past 2^32 cells".into()))?;
                records.extend_from_slice(&[kind_id, 1, tables[i].1 as u8, class as u8]);
                records.extend_from_slice(&offset.to_le_bytes());
                records.extend_from_slice(&aux.to_le_bytes());
            }
            for _ in taken..slots {
                records.extend_from_slice(&[kind_id, 0, 0, class as u8]);
                records.extend_from_slice(&[0u8; 8]);
            }
        }
        if let Some(i) = used.iter().position(|u| !u) {
            return Err(r3(format!(
                "group {g}: {} past its class {class} list",
                tables[i].0
            )));
        }
        member_slots.push(slot_of);
    }
    let rank = |c: char| slot_plan::CLASS_ORDER.iter().position(|&k| k == c);
    let ranks: Vec<Option<usize>> = class_str.chars().map(rank).collect();
    if ranks.windows(2).any(|w| w[0] > w[1]) {
        return Err(r3(format!(
            "the classes {class_str} are not in canonical order"
        )));
    }
    if class_str.matches('P').count() != 1 || !class_str.ends_with('P') {
        return Err(r3(format!(
            "the classes {class_str}: not one page group, last"
        )));
    }
    let digest = crate::statement::elf_digest(&records);
    let schedule = SlotSchedule {
        classes: class_str,
        records,
        digest,
        member_slots,
    };
    // The F certificate's degree premise.
    for (g, members) in groups.iter().enumerate() {
        if classes[g] != Some('F') {
            continue;
        }
        for &air in members.iter() {
            let degree = tm(air).map_err(r3)?.degree;
            if degree > slot_plan::F_CERT_DMAX {
                return Err(r3(format!(
                    "group {g}: table {air} at degree {degree}, past the F certificate's {}",
                    slot_plan::F_CERT_DMAX
                )));
            }
        }
    }
    // No table reads a shifted row.
    for &air in &d.order {
        if tm(air).map_err(r3)?.shifted {
            return Err(r3(format!(
                "route 2: table {air} (kind {}) reads a shifted row: a tuple program has no claim \
                 reduction",
                d.kinds[air]
            )));
        }
    }
    // The CPU tables in record order are the CPU AIR order (D10's `theta`).
    let mut by_record: Vec<(usize, usize)> = Vec::new();
    for (g, members) in groups.iter().enumerate() {
        for (m, &air) in members.iter().enumerate() {
            if d.kinds[air] == "CPU" {
                by_record.push((schedule.member_slots[g][m], air));
            }
        }
    }
    by_record.sort_unstable();
    let stated: Vec<usize> = by_record.iter().map(|&(_, a)| a).collect();
    let air_order: Vec<usize> = (0..d.kinds.len())
        .filter(|&a| d.kinds[a] == "CPU")
        .collect();
    if stated != air_order {
        return Err(r3(format!(
            "the CPU tables in record order are {stated:?}, not {air_order:?} (AIR order)"
        )));
    }
    for &b in &d.page_bases {
        slot_plan::page_base_admitted(b).map_err(r3)?;
    }
    let t2 = std::time::Instant::now();

    // ---- Rule 4: every bin's ladder, the class caps (`counted_bins`, `ladder_caps`).
    let r4 = |e: String| (4usize, e);
    let r5 = |e: String| (5usize, e);
    let last_k = slot_plan::last_k(&schedule.classes);
    let mut unsupported_local = None;
    let mut bins = Vec::new();
    let mut plans: Vec<Option<(Vec<usize>, stark::multilinear_table::ArguePlan)>> =
        (0..groups.len()).map(|_| None).collect();
    for (g, members) in groups.iter().enumerate() {
        let class = classes[g].ok_or_else(|| r4(format!("group {g}: no class")))?;
        let ms: Vec<(usize, KindTemplate)> = members
            .iter()
            .map(|&a| Ok((vars(a)?, tm(a)?)))
            .collect::<Result<_, String>>()
            .map_err(r4)?;
        let is_local = d.local && ms.iter().any(|(_, k)| k.local_m > 0);
        // KEY_VERSION 4 (review R-ROUTE2-PROFILE-L2 M2): W runs no local argue (`r2_local_capable`),
        // so a W group with a local sender is refused by name, never admitted with its local
        // interactions unargued. No walk kind sends locally (`check_walk_kinds_not_local`).
        if is_local && class == 'W' {
            return Err(r4(format!(
                "group {g}: class W with a local sender (W runs no local argue)"
            )));
        }
        let streams: &[(bool, Option<bool>)] = if is_local {
            &[(true, Some(true)), (false, Some(false))]
        } else {
            &[(false, None)]
        };
        for &(local, which) in streams {
            let (idx, shapes) = class_shapes(&ms, which);
            let plan = argue_plan_packed(&shapes, bin_log_cells, pack);
            if enforce.rule5
                && local
                && (class == 'F' || Some(g) == last_k)
                && unsupported_local.is_none()
                && !local_plan_fits_leaf(&plan, idx.len())
            {
                unsupported_local = Some(r5(format!(
                    "route 2 D12: group {g}'s native local plan is outside the one-tree-per-member \
                     route ({} members, bins {:?})",
                    idx.len(),
                    plan.bins
                )));
            }
            for (k, bin) in plan.bins.iter().enumerate() {
                let input_vars: Vec<usize> = bin
                    .iter()
                    .flat_map(|&t| std::iter::repeat_n(plan.tree_vars(t), plan.chunks[t].count))
                    .collect();
                let steps = multilinear::gkr_lockstep::ladder_steps(&input_vars, ladder);
                bins.push(CountedBin {
                    group: g,
                    class,
                    local,
                    bin: k,
                    input_vars,
                    steps,
                });
            }
            // Rule 5 routes the global stream (or the one stream): keep its plan.
            if !local {
                plans[g] = Some((idx, plan));
            }
        }
    }
    let cap_of = crate::lfm::route2_counts::cap_of;
    if enforce.rule4
        && let Some((b, cap)) = bins.iter().find_map(|b| {
            cap_of(b.class)
                .filter(|&cap| b.steps.len() > cap)
                .map(|cap| (b, cap))
        })
    {
        return Err(r4(format!(
            "route 2: group {} bin {} ({}) runs {} ladder steps, over the normal profile's {} \
             capacity {cap} (no overflow profile)",
            b.group,
            b.bin,
            b.class,
            b.steps.len(),
            b.class
        )));
    }
    let caps: Vec<Option<usize>> = classes.iter().map(|c| c.and_then(cap_of)).collect();
    let t3 = std::time::Instant::now();

    // ---- Rule 5: local plan, kind degrees, full K, last-K senders, opening shapes, routes.
    if let Some(refusal) = unsupported_local {
        return Err(refusal);
    }
    if enforce.rule5 {
        for &air in &d.order {
            let t = tm(air).map_err(r5)?;
            let kind = &d.kinds[air];
            if crate::lfm::route2_phase_c::kind_degree(kind) != Some(t.degree) {
                return Err(r5(format!(
                    "route 2: table {air} (kind {kind}) has degree {}, the kind's is {:?}",
                    t.degree,
                    crate::lfm::route2_phase_c::kind_degree(kind)
                )));
            }
            if t.shifted {
                return Err(r5(format!(
                    "route 2: table {air} (kind {kind}) reads a shifted row"
                )));
            }
        }
        route2_routing::check_full_k(&schedule).map_err(r5)?;
        route2_routing::check_last_k_senders(&schedule).map_err(r5)?;
        if d.stack.get() != crate::lfm::route2_open::OPENING_STACK_CAP {
            return Err(r5(format!(
                "route 2: a stack cap of {}, the openings' envelope is written for {}",
                d.stack.get(),
                crate::lfm::route2_open::OPENING_STACK_CAP
            )));
        }
        for (g, layout) in layouts.iter().enumerate() {
            let (h, t) = (layout.n_stack(), layout.num_polys());
            let class = classes[g].ok_or_else(|| r5(format!("route 2: group {g}: no class")))?;
            let ok = crate::lfm::route2_open::opening_allowed(class, Some(g) == last_k, h, t);
            if !ok {
                return Err(r5(format!(
                    "route 2: group {g} (class {class}) opens 2^{h} in {t} polynomials, outside \
                     the entry's envelope"
                )));
            }
        }
    }
    let mut routes = Vec::new();
    // Piece 2: the routed (not fixed) streams, every check but the caps passed; the profile is
    // selected over them, then rule 5's caps are checked at it.
    let mut routed = Vec::new();
    for (g, _) in groups.iter().enumerate() {
        let class = classes[g].ok_or_else(|| r5(format!("group {g}: no class")))?;
        let fixed = if class == 'K' && Some(g) != last_k {
            Some(route2_routing::full_k_route())
        } else {
            route2_routing::fixed_route(class)
        };
        let rcaps = route2_routing::route_caps(class);
        if rcaps.is_none() && fixed.is_none() {
            continue;
        }
        let (idx, plan) = plans[g]
            .as_ref()
            .ok_or_else(|| r5(format!("group {g}: no plan")))?;
        let route = route2_routing::route_of_plan(
            g,
            class,
            plan,
            idx,
            &schedule.member_slots[g],
            bin_log_cells,
        );
        if !enforce.rule5 {
            if fixed.is_none() {
                routed.push(route.clone());
            }
            routes.push(route);
            continue;
        }
        if let Some(f) = fixed {
            route2_routing::check_fixed_route(&route, &f).map_err(r5)?;
            continue;
        }
        rcaps.ok_or_else(|| r5("a routed class without caps".into()))?;
        route2_routing::check_route(&route).map_err(r5)?;
        routed.push(route);
    }
    let group_cols: Vec<Vec<usize>> = {
        let width = |air: usize| d.tmpls.get(air).map_or(0, |t| t.width);
        let mut at = 0usize;
        d.sizes
            .iter()
            .map(|&size| {
                let cols = d.order[at..at + size].iter().map(|&t| width(t)).collect();
                at += size;
                cols
            })
            .collect()
    };
    let profile = route2_routing::R2Profile::select(d.pair, &classes, &group_cols, &routed);
    if enforce.rule5 {
        for route in routed {
            let rcaps = (profile.rect_caps())(route.class)
                .ok_or_else(|| r5("a routed class without caps".into()))?;
            route2_routing::check_caps(&route, rcaps).map_err(r5)?;
            routes.push(route);
        }
    }
    let t4 = std::time::Instant::now();
    if let Some(l) = laps {
        *l = [
            (t1 - t0).as_secs_f64(),
            (t2 - t1).as_secs_f64(),
            (t3 - t2).as_secs_f64(),
            (t4 - t3).as_secs_f64(),
        ];
    }
    Ok(AdmitOut {
        schedule,
        classes,
        layouts,
        caps,
        routes,
        profile,
    })
}

/// Which late rules the core enforces (governance's mutants leave one out).
#[derive(Clone, Copy, Debug)]
pub(crate) struct EnforceLate {
    pub rule6: bool,
    pub rule7: bool,
    pub rule9: bool,
    pub rule10: bool,
}

/// ★ Governance rules 6, 7, 9 and 10 over the core's outputs: the carried caps (staircase), the
/// member record, the routed streams' arenas at the stair caps, the kind heights and REGISTER
/// present. Returns the member record (descriptor v5's input).
pub(crate) fn admit_late(
    d: &Desc,
    out: &AdmitOut,
    enforce: EnforceLate,
) -> Result<Vec<u64>, Refusal> {
    let width = |air: usize| d.tmpls.get(air).map_or(0, |t| t.width);
    if enforce.rule6 {
        let mut at = 0usize;
        let group_cols: Vec<Vec<usize>> = d
            .sizes
            .iter()
            .map(|&size| {
                let cols = d.order[at..at + size].iter().map(|&t| width(t)).collect();
                at += size;
                cols
            })
            .collect();
        crate::lfm::route2_open::carried_caps_at(&out.classes, &group_cols, out.profile)
            .map_err(|e| (6usize, e))?;
    }
    let shapes: Vec<(usize, usize)> = (0..d.vars.len()).map(|a| (width(a), d.vars[a])).collect();
    let members = if enforce.rule7 {
        crate::lfm::route2_open::member_record_of(
            &d.sizes,
            &d.order,
            &out.layouts,
            &shapes,
            &out.schedule,
        )
        .map_err(|e| (7usize, e))?
    } else {
        Vec::new()
    };
    if enforce.rule9 {
        for route in &out.routes {
            let caps = (out.profile.stair_caps())(route.class)
                .ok_or_else(|| (9usize, format!("class {} has no caps", route.class)))?;
            route2_routing::route_arena_at(route, caps).map_err(|e| (9usize, e))?;
        }
    }
    if enforce.rule10 {
        check_kind_heights(d).map_err(|e| (10usize, e))?;
    }
    Ok(members)
}

/// Rule 10 from kinds and heights (`whir_block::r2_check_kind_heights`' rule): REGISTER present;
/// every stated table's kind has a capacity, its log height within its kind's floor and
/// capacity, a fixed-height kind exactly at its capacity.
pub(crate) fn check_kind_heights(d: &Desc) -> Result<(), String> {
    if !d.order.iter().any(|&air| d.kinds[air] == "REGISTER") {
        return Err("no REGISTER table: the fixed program's REGISTER leg needs one".into());
    }
    for &air in &d.order {
        let kind = &d.kinds[air];
        let h = d.vars[air];
        let cap = crate::lfm::route2_phase_c::kind_capacity(kind)
            .ok_or_else(|| format!("table {air}: kind {kind} has no capacity"))?;
        if h > cap {
            return Err(format!(
                "table {air} ({kind}) at 2^{h} rows is above its kind's capacity 2^{cap}"
            ));
        }
        let lo = crate::lfm::route2_phase_c::kind_lo(kind);
        if h < lo {
            return Err(format!(
                "table {air} ({kind}) at 2^{h} rows is below its kind's floor 2^{lo}"
            ));
        }
        if crate::lfm::whir_block::R2_FIXED_HEIGHT_KINDS.contains(&kind.as_str()) && h != cap {
            return Err(format!(
                "table {air} ({kind}) at 2^{h} rows, not its kind's fixed height 2^{cap}"
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn route2_admits_production_dvrm_and_arith256_heights() {
    let config = crate::block_whir::BlockFormat::DEFAULT.group_chain_config(&[(30, 20)]);
    let mut desc = Desc {
        kinds: vec!["REGISTER".into(), String::new()],
        vars: vec![6, 0],
        tmpls: Vec::new(),
        order: vec![0, 1],
        sizes: Vec::new(),
        page_bases: Vec::new(),
        first_page: 2,
        local: true,
        argue: config.format.argue,
        stack: config.format.stack,
        pair: false,
    };
    let refusals: Vec<_> = [("DVRM", 17), ("ARITH256", 18)]
        .into_iter()
        .filter_map(|(kind, height)| {
            desc.kinds[1] = kind.into();
            desc.vars[1] = height;
            check_kind_heights(&desc).err()
        })
        .collect();
    assert!(refusals.is_empty(), "{refusals:?}");
}

#[cfg(all(test, not(feature = "blake2b-320")))]
pub(crate) mod tests {
    pub(crate) use super::census::census_statements;
    use super::*;
    use crate::block_whir::BlockFormat;

    /// KEY_VERSION 4, review M2 (default run): a synthetic statement of two walk tables (a W group
    /// below four polynomials) and a page group with one table's template given a local interaction is
    /// refused by rule 4 by name (W runs no local argue); the same statement without it is not
    /// refused by that rule.
    #[test]
    fn a_synthetic_w_group_with_a_local_sender_is_refused_by_name() {
        let config = BlockFormat::DEFAULT.group_chain_config(&[(30, 20)]);
        let tmpl = |local_m: usize| KindTemplate {
            width: 30,
            local_m,
            global_m: 2,
            degree: 3,
            shifted: false,
        };
        // The W group, then the one page group (a HALT table) that rule 3 requires last.
        let desc = |local_m: usize| Desc {
            kinds: vec!["MEMW_W".into(), "SHIFT".into(), "HALT".into()],
            vars: vec![20, 20, 4],
            tmpls: vec![tmpl(0), tmpl(local_m), tmpl(0)],
            order: vec![0, 1, 2],
            sizes: vec![2, 1],
            page_bases: Vec::new(),
            first_page: 3,
            local: true,
            argue: config.format.argue,
            stack: config.format.stack,
            pair: false,
        };
        let named = "group 0: class W with a local sender";
        match admit(&desc(0), Enforce::ALL, None) {
            Ok(_) => {}
            Err(e) => assert!(!e.1.contains(named), "{e:?}"),
        }
        let e = admit(&desc(1), Enforce::ALL, None).expect_err("a local W member");
        assert_eq!(e.0, 4, "{e:?}");
        assert!(e.1.contains(named), "{e:?}");
    }

    /// KEY_VERSION 4, review M2: on a census statement with a W group (25481021: two short walk
    /// groups), the honest description is admitted; the same description with one W member's
    /// template given a local interaction is refused by rule 4, by name (W runs no local argue).
    /// `CENSUS_ELF` and `CENSUS_FILES` (the first file must hold a W group).
    #[test]
    #[ignore = "needs CENSUS_ELF + CENSUS_FILES"]
    fn a_w_group_with_a_local_sender_is_refused_by_name() {
        let format = BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let (_, st) = census_statements().into_iter().next().expect("a statement");
        let frame = crate::block_whir::block_frame(st.view(), &elf, &opts, &format).expect("frame");
        let d = Desc::of_frame(&frame).expect("desc");
        assert!(d.local, "the default format runs local lookups");
        admit(&d, Enforce::ALL, None).expect("the honest statement is admitted");
        let classes = crate::block_whir::slot_plan::frame_classes(&frame);
        let g = classes
            .iter()
            .position(|&c| c == Some('W'))
            .expect("a W group");
        let first: usize = frame.sizes[..g].iter().sum();
        let air = frame.order[first];
        let mut bad = d.clone();
        bad.tmpls[air].local_m = 1;
        let e = admit(&bad, Enforce::ALL, None).expect_err("a local W member");
        assert_eq!(e.0, 4, "{e:?}");
        assert!(
            e.1.contains(&format!("group {g}: class W with a local sender")),
            "{e:?}"
        );
    }

    /// Front end K's frame and description equal front end F's on `frame`'s statement, the key's
    /// kind records taken from `kinds`. Returns a list of the parts that differ (empty: equal).
    pub(crate) fn keyed_differs(
        st: crate::block_whir::BlockStatement<'_>,
        elf: &[u8],
        frame: &BlockFrame,
        format: &BlockFormat,
        kinds: &[crate::lfm::route2_key::KindRecord],
        facts: &HashMap<String, crate::block_whir::KindFacts>,
    ) -> Vec<String> {
        let program = executor::elf::Elf::load(elf).expect("elf");
        let genesis = crate::block_whir::light_page_configs(
            &crate::tables::trace_builder::Traces::page_configs_from_elf(&program),
        );
        let (kf, dk) = match Desc::of_statement_keyed(st, &genesis, format, kinds, facts) {
            Ok(x) => x,
            Err(e) => return vec![format!("front end K refuses: {e}")],
        };
        let df = Desc::of_frame(frame).expect("front end F");
        let refs = frame.airs.air_refs();
        let names: Vec<String> = refs.iter().map(|a| a.name().to_string()).collect();
        let senders: Vec<bool> = refs
            .iter()
            .map(|a| crate::tables::local_bytes::sends_local(a.bus_interactions()))
            .collect();
        let mut out = Vec::new();
        let mut cmp = |part: &str, eq: bool| {
            if !eq {
                out.push(part.to_string());
            }
        };
        cmp("names", kf.names == names);
        cmp("kinds", dk.kinds == df.kinds);
        cmp("vars", dk.vars == df.vars);
        cmp("templates", dk.tmpls == df.tmpls);
        cmp("order", dk.order == df.order);
        cmp("sizes", dk.sizes == df.sizes);
        cmp("page bases", dk.page_bases == df.page_bases);
        cmp("first page", dk.first_page == df.first_page);
        cmp("local", dk.local == df.local);
        cmp("shapes", kf.shapes == frame.shapes);
        cmp(
            "stacks",
            format!("{:?}", kf.stacks.stack_layouts) == format!("{:?}", frame.stack_layouts),
        );
        cmp("local base", kf.local_base == frame.local_base);
        if frame.local_base.is_some() {
            let keyed: Vec<bool> = kf.kinds.iter().map(|k| facts[k].sends_local).collect();
            cmp("local senders", keyed == senders);
        }
        out
    }

    /// Design N3 on the laptop fixture: front end K (the AIR-free frame, no AIR built) gives the
    /// same table names, kinds, templates, shapes, group order and sizes, page bases and stacks
    /// as the AIR frame, with the key's kind records built from the fixture's own frame.
    #[test]
    fn the_keyed_frame_equals_the_air_frame_on_the_fixture() {
        let format = BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        for (cpus, alone) in [(2, false), (3, true)] {
            let (elf, st) =
                crate::lfm::whir_block::words_tests::route2_small_statement(cpus, alone);
            let frame = crate::block_whir::block_frame(st.view(), elf, &opts, &format)
                .expect("the AIR frame");
            let kinds = crate::lfm::route2_key_build::kind_records(&frame).expect("kind records");
            let facts = kind_facts(&kinds);
            let diff = keyed_differs(st.view(), elf, &frame, &format, &kinds, &facts);
            assert!(
                diff.is_empty(),
                "cpus {cpus}: front end K differs in {diff:?}"
            );
        }
    }

    /// Audit pin N4-1: `validate_heights` runs per proof on the AIR-free frame. A CPU table at
    /// 2^1 rows (the fixture's F group) is refused by front end K with the reason the AIR frame
    /// gives, the CPU-height rule's; rule 10's floor alone would not see it. Mutant: the keyed
    /// frame's steps without `check_air_inputs` admit the statement.
    #[test]
    fn a_cpu_table_at_two_rows_is_refused_by_front_end_k_too() {
        let format = BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let (elf, st) = crate::lfm::whir_block::words_tests::route2_small_statement(2, false);
        let frame =
            crate::block_whir::block_frame(st.view(), elf, &opts, &format).expect("the AIR frame");
        let kinds = crate::lfm::route2_key_build::kind_records(&frame).expect("kind records");
        let facts = kind_facts(&kinds);
        let cpu = frame
            .airs
            .air_refs()
            .iter()
            .position(|a| a.name() == "CPU[1]")
            .expect("CPU[1]");
        let mut low = st.clone();
        low.table_num_vars[cpu] = 1;
        let f = crate::block_whir::block_frame(low.view(), elf, &opts, &format)
            .err()
            .map(|e| format!("{e:?}"))
            .expect("the AIR frame refuses");
        let program = executor::elf::Elf::load(elf).expect("elf");
        let genesis = crate::block_whir::light_page_configs(
            &crate::tables::trace_builder::Traces::page_configs_from_elf(&program),
        );
        let k = Desc::of_statement_keyed(low.view(), &genesis, &format, &kinds, &facts)
            .err()
            .expect("front end K refuses");
        assert!(
            f.contains("CPU table height must be a power of two in [4,"),
            "the CPU-height rule refuses: {f}"
        );
        assert_eq!(k, f, "front end K refuses with the AIR frame's reason");
        // The mutant: steps 1-3 without the AIR inputs' rule; the keyed frame then admits.
        crate::block_whir::SKIP_AIR_INPUT_CHECK_FOR_TEST.with(|c| c.set(true));
        let m = Desc::of_statement_keyed(low.view(), &genesis, &format, &kinds, &facts);
        crate::block_whir::SKIP_AIR_INPUT_CHECK_FOR_TEST.with(|c| c.set(false));
        assert!(
            m.is_ok(),
            "without the rule the keyed frame admits: {:?}",
            m.err()
        );
    }
}

/// The census helpers (box CPU tests: `CENSUS_ELF` + `CENSUS_DIR` or `CENSUS_FILES`), compiled in
/// both suites, and the profile test that needs the 160-bit suite's two profiles.
#[cfg(test)]
pub(crate) mod census {

    /// The census statements without their frames (the N3 / N5 tests build one frame at a time:
    /// 51 frames with their AIRs held at once run a box out of memory).
    pub(crate) fn census_statements() -> Vec<(String, crate::block_whir::OwnedBlockStatement)> {
        let files: Vec<std::path::PathBuf> = if let Ok(f) = std::env::var("CENSUS_FILES") {
            f.split(':').map(Into::into).collect()
        } else {
            let dir = std::env::var("CENSUS_DIR").expect("CENSUS_DIR");
            let mut v: Vec<_> = std::fs::read_dir(dir)
                .expect("dir")
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    p.extension().is_some_and(|x| x == "proof")
                        && !p
                            .file_name()
                            .is_some_and(|n| n.to_string_lossy().starts_with("._"))
                })
                .collect();
            v.sort();
            v
        };
        files
            .iter()
            .filter_map(|path| {
                let bytes = std::fs::read(path).expect("proof");
                let st = crate::lfm::levels_file::BlockLevelsFile::from_published(&bytes, None)
                    .or_else(|_| {
                        crate::lfm::levels_file::BlockLevelsFile::from_range_published(&bytes, None)
                    })
                    .or_else(|_| {
                        crate::lfm::levels_file::BlockLevelsFile::from_fixed_published(&bytes, None)
                    })
                    .ok()?
                    .1
                    .statement;
                let name = path
                    .file_name()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_default();
                Some((name, st))
            })
            .collect()
    }
}
