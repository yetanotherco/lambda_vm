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

    /// Front end K over a frame (tests and the key builder's check): the templates from `key`
    /// by kind, the widths checked equal to the frame's stated ones.
    pub(crate) fn of_frame_keyed(frame: &BlockFrame, key: &KindKey) -> Result<Self, String> {
        let refs = frame.airs.air_refs();
        let mut tmpls = Vec::with_capacity(refs.len());
        for (air, a) in refs.iter().enumerate() {
            let kind = slot_plan::kind_of(a.name());
            let t = *key
                .kinds
                .get(&kind)
                .ok_or_else(|| format!("kind {kind} not in the key"))?;
            if frame.order.contains(&air) && frame.shapes[air].0 != t.width {
                return Err(format!("table {}: width is not its kind's", a.name()));
            }
            tmpls.push(t);
        }
        Self::of_frame_with(frame, tmpls)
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
    pub bins: Vec<CountedBin>,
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
            let ok = crate::lfm::route2_open::opening_envelope(class, Some(g) == last_k)
                .is_some_and(|(hs, ts)| hs.contains(&h) && ts.contains(&t));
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
        bins,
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

impl EnforceLate {
    pub(crate) const ALL: Self = Self {
        rule6: true,
        rule7: true,
        rule9: true,
        rule10: true,
    };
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
fn route2_admits_grouped_local_members() {
    let config = crate::block_whir::BlockFormat::DEFAULT.group_chain_config(&[(30, 20)]);
    let tmpl = |local_m| KindTemplate {
        width: 30,
        local_m,
        global_m: 2,
        degree: 3,
        shifted: false,
    };
    let desc = Desc {
        kinds: vec![
            "KECCAK_RND".into(),
            "EQ".into(),
            "LOCAL_BYTES".into(),
            "HALT".into(),
        ],
        vars: vec![16, 10, 16, 4],
        tmpls: vec![tmpl(1), tmpl(0), tmpl(1), tmpl(0)],
        order: vec![0, 1, 2, 3],
        sizes: vec![3, 1],
        page_bases: Vec::new(),
        first_page: 4,
        local: true,
        argue: config.format.argue,
        stack: config.format.stack,
        pair: false,
    };
    let ladders = admit(
        &desc,
        Enforce {
            rule4: true,
            rule5: false,
        },
        None,
    )
    .expect("the ordinary ladder path supports grouped local members");
    assert_eq!(ladders.schedule.classes, "FP");
    assert!(
        ladders
            .bins
            .iter()
            .any(|b| b.group == 0 && b.local && b.input_vars.len() == 2)
    );

    let local = [tmpl(1), tmpl(1)].map(|template| (16, template));
    let (_, shapes) = class_shapes(&local, Some(true));
    let ArgueFormat::Batched {
        bin_log_cells,
        pack,
        ..
    } = desc.argue
    else {
        panic!("the route uses the batched planner");
    };
    let plan = argue_plan_packed(&shapes, bin_log_cells, pack);
    assert_eq!(plan.bins, [vec![0, 1]]);
    assert!(local_plan_fits_leaf(&plan, 2));
    let mut malformed = plan;
    malformed.bins[0][1] = 0;
    assert!(!local_plan_fits_leaf(&malformed, 2));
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
    use super::census::census_kind_records;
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

    /// The committed machinery's answers for rules 3, 4 and 5 (the oracle until the emission side
    /// calls the core too): `r2_statement_checks` (D10 included), `counted_bins`, `ladder_caps`,
    /// `stream_routes` and the envelope loop.
    #[allow(clippy::type_complexity)]
    fn machinery(
        frame: &BlockFrame,
        format: &BlockFormat,
    ) -> Result<
        (
            SlotSchedule,
            Vec<CountedBin>,
            Vec<Option<usize>>,
            Vec<StreamRoute>,
        ),
        String,
    > {
        let schedule = slot_plan::r2_statement_checks(frame, format)?;
        let bins = crate::lfm::route2_counts::counted_bins(frame, format)?;
        let caps = crate::lfm::route2_counts::ladder_caps(frame, format)?;
        let routes = route2_routing::stream_routes(frame, &schedule)?;
        let classes = slot_plan::frame_classes(frame);
        let last_k = slot_plan::last_k_of(&classes);
        for (g, class) in classes.iter().enumerate() {
            class
                .and_then(|c| crate::lfm::route2_open::opening_envelope(c, Some(g) == last_k))
                .ok_or_else(|| format!("group {g}: no opening envelope"))?;
        }
        Ok((schedule, bins, caps, routes))
    }

    fn same(
        a: &Result<AdmitOut, Refusal>,
        m: &Result<
            (
                SlotSchedule,
                Vec<CountedBin>,
                Vec<Option<usize>>,
                Vec<StreamRoute>,
            ),
            String,
        >,
    ) -> bool {
        match (a, m) {
            (Ok(a), Ok((s, b, c, r))) => {
                a.schedule == *s
                    && format!("{:?}", a.bins) == format!("{b:?}")
                    && a.caps == *c
                    && a.routes == *r
            }
            (Err(_), Err(_)) => true,
            _ => false,
        }
    }

    fn median(v: &mut [f64]) -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    }

    /// The census statements (`CENSUS_FILES`, or every `.proof` in `CENSUS_DIR`) with their AIR
    /// frames.
    #[allow(clippy::type_complexity)]
    fn census_frames(
        elf: &[u8],
        opts: &crate::ProofOptions,
        format: &BlockFormat,
    ) -> Vec<(String, BlockFrame, crate::block_whir::OwnedBlockStatement)> {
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
        let mut frames = Vec::new();
        for path in &files {
            let bytes = std::fs::read(path).expect("proof");
            let st = crate::lfm::levels_file::BlockLevelsFile::from_published(&bytes, None)
                .or_else(|_| {
                    crate::lfm::levels_file::BlockLevelsFile::from_range_published(&bytes, None)
                });
            let st = match st {
                Ok(f) => f.1.statement,
                Err(e) => {
                    println!("R2ADMIT skip {}: not a block proof ({e:?})", path.display());
                    continue;
                }
            };
            let frame =
                crate::block_whir::block_frame_laps(st.view(), elf.into(), opts, format, None)
                    .expect("frame");
            let name = path
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            frames.push((name, frame, st));
        }
        frames
    }

    /// ★ N3 (box CPU; `CENSUS_ELF` + `CENSUS_DIR` or `CENSUS_FILES`): on every census statement
    /// the AIR-free frame (front end K: no AIR built, the kind records of one key merged over the
    /// census) equals `block_frame` (names, kinds, templates, shapes, order, sizes, page bases,
    /// stacks, local senders) and the core admits it with the same answer; the warm one-thread
    /// median of front end K end to end (steps 1-5 and the description) and of its steps 1-3 alone.
    /// Prints `R2N3` lines.
    #[test]
    #[ignore = "box CPU: needs CENSUS_ELF + CENSUS_DIR or CENSUS_FILES"]
    fn the_keyed_frame_equals_block_frame_on_census_statements() {
        let format = BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let iters: usize = std::env::var("ADMIT_ITERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(100);
        let sts = census_statements();
        let (merged, disagree) = census_kind_records(&elf, &opts, &format, &sts);
        // The lead's ruling on lane 34's census (option (a), KEY_VERSION 3): the key's records are
        // the canonical ones of every kind the format can produce; every census statement's own
        // records must be among them, equal.
        let decoded = crate::block_whir::block_frame(sts[0].1.view(), &elf, &opts, &format)
            .expect("frame")
            .decoded;
        let kinds = crate::lfm::route2_key_build::canonical_kind_records(&elf, &decoded, &format)
            .expect("canonical kind records");
        crate::lfm::route2_key_build::check_s0_records(&kinds, &merged)
            .expect("the census records are the canonical ones");
        let facts = kind_facts(&kinds);
        println!(
            "R2N3 key: {} canonical kinds ({} in the census); record disagreements: {}",
            kinds.len(),
            merged.len(),
            disagree.len()
        );
        let program = executor::elf::Elf::load(&elf).expect("elf");
        let genesis = crate::block_whir::light_page_configs(
            &crate::tables::trace_builder::Traces::page_configs_from_elf(&program),
        );
        let median = |v: &mut Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        let (mut equal, mut total) = (0usize, 0usize);
        let (mut worst_k, mut worst_c) = (0f64, 0f64);
        let mut diffs = Vec::new();
        for (name, st) in &sts {
            total += 1;
            let frame =
                &crate::block_whir::block_frame(st.view(), &elf, &opts, &format).expect("frame");
            let mut d = keyed_differs(st.view(), &elf, frame, &format, &kinds, &facts);
            let dk = Desc::of_statement_keyed(st.view(), &genesis, &format, &kinds, &facts);
            if let Ok((_, dk)) = &dk {
                let a = admit(dk, Enforce::ALL, None);
                let b = admit(&Desc::of_frame(frame).expect("F"), Enforce::ALL, None);
                let same = match (&a, &b) {
                    (Ok(a), Ok(b)) => {
                        a.schedule == b.schedule
                            && a.caps == b.caps
                            && a.routes == b.routes
                            && format!("{:?}", a.bins) == format!("{:?}", b.bins)
                    }
                    (Err(a), Err(b)) => a.0 == b.0,
                    _ => false,
                };
                if !same {
                    d.push("admission".into());
                }
            }
            let (mut lap_k, mut lap_c) = (Vec::with_capacity(iters), Vec::with_capacity(iters));
            for _ in 0..iters {
                let t = std::time::Instant::now();
                let _ = std::hint::black_box(crate::block_whir::frame_counts(
                    st.view(),
                    &mut || genesis.to_vec(),
                    &format,
                    &mut |_| {},
                ));
                lap_c.push(t.elapsed().as_secs_f64());
                let t = std::time::Instant::now();
                let _ = std::hint::black_box(Desc::of_statement_keyed(
                    st.view(),
                    &genesis,
                    &format,
                    &kinds,
                    &facts,
                ));
                lap_k.push(t.elapsed().as_secs_f64());
            }
            let (mk, mc) = (median(&mut lap_k), median(&mut lap_c));
            worst_k = worst_k.max(mk);
            worst_c = worst_c.max(mc);
            let ok = d.is_empty();
            if ok {
                equal += 1;
            } else {
                diffs.push(format!("{name}: {d:?}"));
            }
            println!(
                "R2N3 {name} equal {ok} | us (median of {iters}): front end K {:.1}, of which steps 1-3 {:.1}",
                mk * 1e6,
                mc * 1e6
            );
        }
        println!(
            "R2N3 summary: {equal} equal / {total} total; worst medians: front end K {:.1} us, steps 1-3 {:.1} us; threads {}",
            worst_k * 1e6,
            worst_c * 1e6,
            rayon::current_num_threads()
        );
        assert!(disagree.is_empty(), "{disagree:#?}");
        assert!(diffs.is_empty(), "{diffs:#?}");
    }

    /// ★ N5 (box CPU, run alone: sets `ZF_R2_LEAF` for the fixed plan it compares against): on
    /// every census statement the word builder on the DIRECT outputs (front end K's frame, the
    /// core, `admit_late`'s member record; no frame, no AIR) equals `tight_public_words` of the
    /// fixed plan; the zeroed descriptor words differ. Prints the warm one-thread median of the
    /// builder alone and of front end K + core + late rules + builder. `R2N5` lines.
    #[test]
    #[ignore = "box CPU, run alone (sets ZF_R2_LEAF): needs CENSUS_ELF + CENSUS_DIR or CENSUS_FILES"]
    fn direct_words_equal_the_fixed_plan_on_census_statements() {
        use crate::lfm::whir_block::{
            FixedWordsShape, fixed_public_words_direct, tight_public_words,
        };
        let format = BlockFormat::DEFAULT;
        let presets = crate::lfm::whir_block::verifier_presets(format);
        let opts = presets.base_options.clone();
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let iters: usize = std::env::var("ADMIT_ITERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(100);
        let sts = census_statements();
        let (kinds, _) = census_kind_records(&elf, &opts, &format, &sts);
        let facts = kind_facts(&kinds);
        let program = executor::elf::Elf::load(&elf).expect("elf");
        let genesis = crate::block_whir::light_page_configs(
            &crate::tables::trace_builder::Traces::page_configs_from_elf(&program),
        );
        let tag = crate::block_whir::block_format_tag(&format);
        // SAFETY: the test runs alone (ignored, exact filter); nothing else reads the env.
        unsafe { std::env::set_var("ZF_R2_LEAF", "stair-replace-chain") };
        let median = |v: &mut Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        let (mut equal, mut total) = (0usize, 0usize);
        let (mut worst_w, mut worst_all) = (0f64, 0f64);
        let mut diffs = Vec::new();
        for (name, st) in &sts {
            total += 1;
            let plan = crate::lfm::whir_block::verifier_plan(&elf, st.view(), &presets)
                .expect("the fixed plan");
            let elf_digest = crate::statement::elf_digest(&elf);
            assert!(plan.r2_fixed(), "{name}: the fixed leaf");
            let shape = FixedWordsShape {
                state_words: plan.top_layout().state_words,
                stair: true,
                profile: plan.r2_profile(),
            };
            let (want, want_state) = tight_public_words(&plan, &[]);
            let direct = |st: &crate::block_whir::OwnedBlockStatement| {
                let (kf, d) =
                    Desc::of_statement_keyed(st.view(), &genesis, &format, &kinds, &facts)?;
                let out = admit(&d, Enforce::ALL, None).map_err(|e| format!("{e:?}"))?;
                let members =
                    admit_late(&d, &out, EnforceLate::ALL).map_err(|e| format!("{e:?}"))?;
                Ok::<_, String>((kf, out, members))
            };
            let (kf, out, members) = direct(st).expect("front end K admits");
            let got = fixed_public_words_direct(
                st.view(),
                &tag,
                &elf_digest,
                &kf.stacks.config,
                &out,
                members.clone(),
                shape,
            )
            .expect("the words");
            let mut zeroed = got.0.clone();
            let dw = plan.top_layout().desc(0);
            zeroed[dw] = crate::lfm::word::base_word(crate::tables::types::FE::zero());
            zeroed[dw + 1] = crate::lfm::word::base_word(crate::tables::types::FE::zero());
            let ok = got.0 == want && got.1 == want_state && zeroed != want;
            let (mut lap_w, mut lap_all) = (Vec::with_capacity(iters), Vec::with_capacity(iters));
            for _ in 0..iters {
                let t = std::time::Instant::now();
                let _ = std::hint::black_box(fixed_public_words_direct(
                    st.view(),
                    &tag,
                    &elf_digest,
                    &kf.stacks.config,
                    &out,
                    members.clone(),
                    shape,
                ));
                lap_w.push(t.elapsed().as_secs_f64());
                let t = std::time::Instant::now();
                let (kf2, out2, m2) = direct(st).expect("K");
                let _ = std::hint::black_box(fixed_public_words_direct(
                    st.view(),
                    &tag,
                    &elf_digest,
                    &kf2.stacks.config,
                    &out2,
                    m2,
                    shape,
                ));
                lap_all.push(t.elapsed().as_secs_f64());
            }
            // The builder by part (where its time goes): the statement bytes and calls, the
            // identity, the FRONT seed, Keccak256(S), the v5 descriptor.
            let mut parts = [const { Vec::new() }; 5];
            let config = &kf.stacks.config;
            for _ in 0..iters {
                let t = std::time::Instant::now();
                let bytes =
                    crate::block_whir::block_statement_bytes(st.view(), &tag, &elf_digest, config);
                let calls = crate::block_whir::block_statement_calls_with_digest(
                    st.view(),
                    &tag,
                    &elf_digest,
                    config,
                )
                .expect("calls");
                parts[0].push(t.elapsed().as_secs_f64());
                let t = std::time::Instant::now();
                let id = crate::lfm::route2_routing::statement_identity(&calls);
                parts[1].push(t.elapsed().as_secs_f64());
                let t = std::time::Instant::now();
                let seed = crate::lfm::route2_front::front_seed(&bytes).expect("seed");
                parts[2].push(t.elapsed().as_secs_f64());
                let t = std::time::Instant::now();
                let legacy = crate::statement::elf_digest(&bytes);
                parts[3].push(t.elapsed().as_secs_f64());
                let openings: Vec<(usize, usize)> = out
                    .layouts
                    .iter()
                    .map(|l| (l.n_stack(), l.num_polys()))
                    .collect();
                let t = std::time::Instant::now();
                let _ = std::hint::black_box(crate::lfm::route2_front::descriptor_v5_with(
                    &id,
                    0,
                    &out.schedule,
                    &out.routes,
                    crate::lfm::route2_routing::route_caps_stair,
                    &openings,
                    &members,
                    &seed,
                    st.public_output.as_slice(),
                    &legacy,
                    &crate::block_whir::slot_plan::split_labels(
                        &out.schedule.classes.chars().map(Some).collect::<Vec<_>>(),
                        st.split.as_ref(),
                    )
                    .expect("labels"),
                ));
                parts[4].push(t.elapsed().as_secs_f64());
            }
            let bytes_len =
                crate::block_whir::block_statement_bytes(st.view(), &tag, &elf_digest, config)
                    .len();
            let p: Vec<String> = parts
                .iter_mut()
                .map(|v| format!("{:.1}", median(v) * 1e6))
                .collect();
            println!(
                "R2N5 {name} parts us: bytes+calls {} | identity {} | front seed {} | keccak {} | descriptor v5 {} | statement {bytes_len} B",
                p[0], p[1], p[2], p[3], p[4]
            );
            let (mw, ma) = (median(&mut lap_w), median(&mut lap_all));
            worst_w = worst_w.max(mw);
            worst_all = worst_all.max(ma);
            if ok {
                equal += 1;
            } else {
                diffs.push(name.clone());
            }
            println!(
                "R2N5 {name} equal {ok} | us (median of {iters}): words {:.1}, front end K + core + late + words {:.1}",
                mw * 1e6,
                ma * 1e6
            );
        }
        unsafe { std::env::remove_var("ZF_R2_LEAF") };
        println!(
            "R2N5 summary: {equal} equal / {total} total; worst medians: words {:.1} us, K + core + late + words {:.1} us; threads {}",
            worst_w * 1e6,
            worst_all * 1e6,
            rayon::current_num_threads()
        );
        assert!(diffs.is_empty(), "{diffs:#?}");
    }

    /// ★ N2 regression (box CPU; `CENSUS_ELF` + `CENSUS_DIR` or `CENSUS_FILES`): on every census
    /// statement the core through front end F equals the committed machinery (rules 3-5's
    /// schedule, bins, caps, routes and decision), front end K (one key absorbed over every
    /// statement) equals front end F, and the warm one-thread medians of front end F + the core
    /// (governance's rules 3-5 lap) and of the core alone. Prints `R2ADMIT` lines.
    #[test]
    #[ignore = "box CPU: needs CENSUS_ELF + CENSUS_DIR or CENSUS_FILES"]
    fn admit_core_equals_the_machinery_on_census_statements() {
        let format = BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let iters: usize = std::env::var("ADMIT_ITERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(100);
        let frames = census_frames(&elf, &opts, &format);
        let mut key = KindKey::default();
        let mut bad = Vec::new();
        for (_, f, _) in &frames {
            bad.extend(key.absorb(f).expect("templates"));
        }
        println!(
            "R2ADMIT key: {} kinds; template disagreements: {}",
            key.kinds.len(),
            bad.len()
        );
        assert!(bad.is_empty(), "a kind's template varies: {bad:#?}");
        let (mut equal, mut total) = (0usize, 0usize);
        let mut diffs = Vec::new();
        let (mut worst_f, mut worst_core, mut worst_gov) = (0f64, 0f64, 0f64);
        let mut default_unchanged = 0usize;
        for (name, frame, st) in &frames {
            total += 1;
            let df = Desc::of_frame(frame).expect("front end F");
            let dk = Desc::of_frame_keyed(frame, &key).expect("front end K");
            let f = admit(&df, Enforce::ALL, None);
            let k = admit(&dk, Enforce::ALL, None);
            let m = machinery(frame, &format);
            let fk = match (&f, &k) {
                (Ok(a), Ok(b)) => {
                    a.schedule == b.schedule
                        && format!("{:?}", a.bins) == format!("{:?}", b.bins)
                        && a.caps == b.caps
                        && a.routes == b.routes
                }
                (Err(a), Err(b)) => a.0 == b.0,
                _ => false,
            };
            // Rules 6, 7, 9 and 10 on the core's outputs equal the frame machinery's (the member
            // record, the kind heights) and accept the same statements, through both front ends.
            let late_ok = match (&f, &k) {
                (Ok(a), Ok(b)) => {
                    let lf = admit_late(&df, a, EnforceLate::ALL);
                    let lk = admit_late(&dk, b, EnforceLate::ALL);
                    let members = crate::lfm::route2_open::member_record(frame, &a.schedule);
                    let heights = crate::lfm::whir_block::r2_check_kind_heights(frame);
                    let eq = lf.as_ref().ok() == members.as_ref().ok()
                        && lf.as_ref().ok() == lk.as_ref().ok()
                        && heights.is_ok() == check_kind_heights(&df).is_ok();
                    if !eq {
                        println!(
                            "R2ADMIT {name} late differs: F {:?} K {:?} members {:?} heights {:?}",
                            lf.as_ref().err(),
                            lk.as_ref().err(),
                            members.as_ref().err(),
                            heights.as_ref().err()
                        );
                    }
                    eq
                }
                _ => true,
            };
            let ok = same(&f, &m) && fk && late_ok;
            if ok {
                equal += 1;
            } else {
                diffs.push(format!(
                    "{name}: F {} / K {} / machinery {} (F==K {fk})",
                    f.as_ref()
                        .map(|_| "ok".to_string())
                        .unwrap_or_else(|e| format!("{e:?}")),
                    k.as_ref()
                        .map(|_| "ok".to_string())
                        .unwrap_or_else(|e| format!("{e:?}")),
                    m.as_ref()
                        .map(|_| "ok".to_string())
                        .unwrap_or_else(|e| e.clone())
                ));
            }
            let mut lap_f = Vec::with_capacity(iters);
            let mut lap_core = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t = std::time::Instant::now();
                let d = Desc::of_frame(frame).expect("F");
                let t1 = std::time::Instant::now();
                let _ = std::hint::black_box(admit(&d, Enforce::ALL, None));
                let t2 = std::time::Instant::now();
                lap_f.push((t2 - t).as_secs_f64());
                lap_core.push((t2 - t1).as_secs_f64());
            }
            // The default verifier's governance (nested, B9: `Ladders`, rules 0-4) and the
            // route-2 leaf's (rules 0-10, rule 8 included) as the deriver calls them.
            let gov = |mode| {
                crate::lfm::whir_block::r2_governs_in(
                    mode,
                    elf.as_slice().into(),
                    frame,
                    &st.view(),
                    &format,
                    &opts,
                )
            };
            let ladders = gov(crate::lfm::whir_block::R2GovMode::Ladders);
            let leaf = gov(crate::lfm::whir_block::R2GovMode::Route2Leaf);
            let ladders_ok = ladders.is_ok();
            // B9's default-file condition: where the statement passes every rule (the old default
            // took the bounded ladders), the nested default takes the same caps, so its plan and
            // its file are the old ones.
            let unchanged = match (&ladders, &leaf) {
                (Ok(a), Ok(b)) => a.ladder_caps == b.ladder_caps,
                (Err(_), Err(_)) => true,
                (Ok(_), Err(e)) => {
                    println!("R2ADMIT {name} B9 moves it to the bounded ladders: {e}");
                    false
                }
                (Err(e), Ok(_)) => panic!("{name}: Ladders refuses what Route2Leaf governs: {e}"),
            };
            if unchanged {
                default_unchanged += 1;
            }
            let mut lap_gov = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t = std::time::Instant::now();
                let _ = std::hint::black_box(gov(crate::lfm::whir_block::R2GovMode::Ladders));
                lap_gov.push(t.elapsed().as_secs_f64());
            }
            let (mf, mc) = (median(&mut lap_f), median(&mut lap_core));
            let mg = median(&mut lap_gov);
            worst_f = worst_f.max(mf);
            worst_core = worst_core.max(mc);
            worst_gov = worst_gov.max(mg);
            println!(
                "R2ADMIT {name} equal {ok} | us (median of {iters}): front end F + core {:.1}, core {:.1}, default governance (Ladders, governed {ladders_ok}) {:.1}",
                mf * 1e6,
                mc * 1e6,
                mg * 1e6
            );
        }
        println!(
            "R2ADMIT summary: {equal} equal / {total} total; default plan unchanged {default_unchanged} / {total}; worst medians: F+core {:.1} us, core {:.1} us, gov {:.1} us; threads {}",
            worst_f * 1e6,
            worst_core * 1e6,
            worst_gov * 1e6,
            rayon::current_num_threads()
        );
        assert!(diffs.is_empty(), "{diffs:#?}");
    }
}

/// The census helpers (box CPU tests: `CENSUS_ELF` + `CENSUS_DIR` or `CENSUS_FILES`), compiled in
/// both suites, and the profile test that needs the 160-bit suite's two profiles.
#[cfg(test)]
pub(crate) mod census {
    use super::*;
    use crate::block_whir::BlockFormat;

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

    /// The key's kind records merged over the census (one frame at a time), and the statements
    /// whose records disagree with the first statement's of that kind.
    pub(crate) fn census_kind_records(
        elf: &[u8],
        opts: &crate::ProofOptions,
        format: &BlockFormat,
        sts: &[(String, crate::block_whir::OwnedBlockStatement)],
    ) -> (Vec<crate::lfm::route2_key::KindRecord>, Vec<String>) {
        let mut merged: std::collections::BTreeMap<String, crate::lfm::route2_key::KindRecord> =
            Default::default();
        let mut disagree = Vec::new();
        for (name, st) in sts {
            let frame =
                crate::block_whir::block_frame(st.view(), elf, opts, format).expect("frame");
            for r in crate::lfm::route2_key_build::kind_records(&frame).expect("kind records") {
                match merged.get(&r.kind) {
                    Some(old) if *old != r => disagree.push(format!("{name}: {}", r.kind)),
                    Some(_) => {}
                    None => {
                        merged.insert(r.kind.clone(), r);
                    }
                }
            }
        }
        (merged.into_values().collect(), disagree)
    }

    /// Review R-160-OVERFLOW L3 (box CPU; `CENSUS_ELF` + `CENSUS_DIR` or `CENSUS_FILES`): on every
    /// admitted census statement, an entry of the statement's OWN tuple at the other profile is
    /// refused by the profile checks, never by the tuple: the word builder
    /// ([`crate::lfm::whir_block::fixed_public_words_direct`]) and the fixed route
    /// ([`crate::lfm::route2_fixed::FixedRouteKey::fixed_route`]). At the statement's own profile
    /// the word builder accepts and the fixed route passes both checks (it stops later, at the
    /// test entry's prepared stack). Prints `R2L3` lines; asserts both profiles were seen when the
    /// suite has two.
    #[test]
    #[ignore = "box CPU: needs CENSUS_ELF + CENSUS_DIR or CENSUS_FILES"]
    fn a_flipped_profile_is_refused_on_the_same_tuple() {
        use crate::lfm::route2_routing::{R2_PROFILES, R2Profile};
        use crate::lfm::whir_block::{FixedWordsShape, fixed_public_words_direct};
        let format = BlockFormat::DEFAULT;
        let presets = crate::lfm::whir_block::verifier_presets(format);
        let opts = presets.base_options.clone();
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let sts = census_statements();
        assert!(!sts.is_empty(), "no census statement read");
        let (kinds, _) = census_kind_records(&elf, &opts, &format, &sts);
        let facts = kind_facts(&kinds);
        let program = executor::elf::Elf::load(&elf).expect("elf");
        let genesis = crate::block_whir::light_page_configs(
            &crate::tables::trace_builder::Traces::page_configs_from_elf(&program),
        );
        let tag = crate::block_whir::block_format_tag(&format);
        let elf_digest = crate::statement::elf_digest(&elf);
        let decode_prep = kinds
            .iter()
            .find(|k| k.kind == "DECODE")
            .expect("a DECODE kind")
            .prep;
        let pages = crate::lfm::route2_key_build::elf_frame_pages(&elf).expect("pages");
        // Every other profile of the suite (Tight <-> Overflow <-> Pair), each flip refused.
        let others = |p: R2Profile| -> Vec<R2Profile> {
            R2_PROFILES.iter().copied().filter(|&q| q != p).collect()
        };
        let mut seen = [0usize; 4];
        for (name, st) in &sts {
            let (kf, d) = Desc::of_statement_keyed(st.view(), &genesis, &format, &kinds, &facts)
                .expect("front end K");
            let Ok(out) = admit(&d, Enforce::ALL, None) else {
                println!("R2L3 {name} refused at rules 3-5 (skipped)");
                continue;
            };
            let Ok(members) = admit_late(&d, &out, EnforceLate::ALL) else {
                println!("R2L3 {name} refused at rules 6-10 (skipped)");
                continue;
            };
            seen[out.profile.byte() as usize] += 1;
            let tuple =
                crate::lfm::route2_descriptor::tuple_of(&out.schedule.classes).expect("tuple");
            // The word builder.
            let words = |p: R2Profile| {
                fixed_public_words_direct(
                    st.view(),
                    &tag,
                    &elf_digest,
                    &kf.stacks.config,
                    &out,
                    members.clone(),
                    FixedWordsShape::of_fixed_leaf().with_profile(p),
                )
            };
            words(out.profile).expect("the statement's own profile");
            let mut words_err = String::new();
            for flip in others(out.profile) {
                words_err = words(flip).unwrap_err();
                assert!(
                    words_err.contains("profile") && !words_err.contains("tuple"),
                    "{name}: the word builder at {flip:?}: {words_err}"
                );
            }
            // The fixed route: an entry of the statement's own tuple and ELF frame. A statement
            // with a call kind no slot lists is refused before the tuple (skipped).
            if let Err(e) =
                crate::lfm::route2_fixed::check_call_kinds_keyed(st.view().call_tables, &kinds)
            {
                println!("R2L3 {name} words ok; route skipped: {e}");
                continue;
            }
            let decode_log = st.view().table_num_vars[crate::lfm::route2_fixed::DECODE_TABLE];
            let entry_at = |p: R2Profile| crate::lfm::route2_key::FixedKeyEntry {
                elf_digest,
                kinds: kinds.clone(),
                tuple,
                profile: p,
                frame: crate::lfm::route2_key::ElfFrame {
                    decode_log,
                    decode_prep,
                    pages: pages.clone(),
                },
                ..crate::lfm::route2_key::tests::entry()
            };
            let route = |e: &crate::lfm::route2_key::FixedKeyEntry| {
                let gp = crate::lfm::route2_fixed::genesis_pages(&e.frame.pages);
                let gc = crate::lfm::route2_fixed::genesis_configs(&gp);
                let key = crate::lfm::route2_fixed::FixedRouteKey {
                    entry: e,
                    format: &format,
                    tag: &tag,
                    pages: &gp,
                    genesis: &gc,
                    facts: &facts,
                };
                key.fixed_route(st.view()).err()
            };
            let mut route_err = String::new();
            for flip in others(out.profile) {
                route_err = route(&entry_at(flip)).expect("another profile is refused");
                assert!(
                    route_err.contains("profile") && !route_err.contains("tuple"),
                    "{name}: the fixed route at {flip:?}: {route_err}"
                );
            }
            let own = route(&entry_at(out.profile)).unwrap_or_default();
            assert!(
                !own.contains("profile") && !own.contains("tuple"),
                "{name}: the fixed route at the own profile: {own}"
            );
            println!(
                "R2L3 {name} profile {:?} tuple {tuple:?}: words refuse ({words_err}); route \
                 refuses ({route_err}); own-profile route stops at: {}",
                out.profile,
                if own.is_empty() { "accepted" } else { &own }
            );
        }
        println!(
            "R2L3 seen tight {} overflow {} pair {} pair-six {}",
            seen[0], seen[1], seen[2], seen[3]
        );
        assert!(seen.iter().sum::<usize>() > 0, "an admitted statement");
        // The one-machine census exercises Tight and Overflow (a pair statement, once the port
        // states its split, Pair too); every flip above, Pair included, was refused by profile.
        if R2_PROFILES.contains(&R2Profile::Overflow) {
            assert!(
                seen[0] > 0 && seen[1] > 0,
                "both one-machine profiles exercised: {seen:?}"
            );
        }
    }
}
