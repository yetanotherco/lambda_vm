//! DIAGNOSTIC (lane 118, coverage piece 1 of D-160-R2-COVERAGE): a statement's full route-2
//! DEMAND before any admission rule short-circuits, and EVERY limit it would violate. Computed from
//! the admission core's description ([`super::route2_admit::Desc`], front end F) with the core's
//! own pieces (class shapes, packed argue plans, ladder steps, routes, caps), each rule evaluated
//! independently. Nothing here decides governance; the line is printed beside it.
//!
//! Also: whether the candidate overflow profile (Astra: F routing 48 units, 7 bins of 24 trees;
//! F carried caps at ranks 0 and 1 `max(tight, 8192)`; PAGE_Z 24 slots) resolves every violation.

use std::collections::BTreeMap;

use multilinear::whir_chain::ArgueFormat;
use stark::multilinear_table::argue_plan_packed;

use crate::block_whir::slot_plan;

use super::route2_admit::{Desc, class_shapes};
use super::route2_routing::{self, StreamRoute};

/// The overflow profile's F routing rectangle and carried floor, and PAGE_Z's slots (piece 2's
/// constants; the line's violations are the tight profile's).
const PROFILE_F_UNITS: usize = route2_routing::OVF_F_UNITS;
const PROFILE_F_BINS: usize = 7;
const PROFILE_F_TREES: usize = route2_routing::OVF_F_TREES;
const PROFILE_F_FLOOR: usize = super::route2_open::OVF_F_FLOOR;
const PROFILE_PAGE_Z: usize = slot_plan::PAGE_Z_SLOTS;

/// One group's demand.
struct GroupDemand {
    g: usize,
    class: char,
    n: usize,
    rank: usize,
    h: usize,
    t: usize,
    cols: usize,
    widest_member: usize,
    kinds: BTreeMap<String, usize>,
    route: Option<StreamRoute>,
    /// Per bin of every argued stream (local first when local): its ladder steps.
    ladder: Vec<usize>,
    carried_cap: Option<usize>,
}

/// The demand line: the tuple, the statement's bytes, every group's demand, every violated limit
/// (`rule:what`), the first one in admission order, and the candidate profile's verdict.
pub(crate) fn demand_line(d: &Desc, statement_bytes: usize) -> String {
    match demand(d, statement_bytes) {
        Ok(s) => s,
        Err(e) => format!("R2DEMAND error {e}"),
    }
}

fn demand(d: &Desc, statement_bytes: usize) -> Result<String, String> {
    let ArgueFormat::Batched {
        bin_log_cells,
        pack,
        ladder,
    } = d.argue
    else {
        return Err("not the batched argue".into());
    };
    let shapes: Vec<(usize, usize)> = d
        .order
        .iter()
        .map(|&a| (d.tmpls[a].width, d.vars[a]))
        .collect();
    let layouts = stark::multilinear_table::global_layouts(&shapes, &d.sizes, d.stack)
        .map_err(|e| format!("{e:?}"))?;
    let mut groups: Vec<&[usize]> = Vec::new();
    let mut at = 0usize;
    for &s in &d.sizes {
        groups.push(&d.order[at..at + s]);
        at += s;
    }
    let tables: Vec<Vec<(String, usize)>> = groups
        .iter()
        .map(|m| m.iter().map(|&a| (d.kinds[a].clone(), d.vars[a])).collect())
        .collect();
    let classes: Vec<Option<char>> = tables
        .iter()
        .zip(&layouts)
        .map(|(t, l)| slot_plan::class_of(t, l.num_polys()))
        .collect();
    let class_str: String = classes.iter().map(|c| c.unwrap_or('-')).collect();
    let mut violations: Vec<String> = Vec::new();
    // Rule 3: classes, canonical order, one page group last, class-list multiplicities.
    if classes.iter().any(Option::is_none) {
        violations.push("R3:a group with no class".into());
    }
    let rank_of = |c: char| slot_plan::CLASS_ORDER.iter().position(|&k| k == c);
    let ranks: Vec<Option<usize>> = class_str.chars().map(rank_of).collect();
    if ranks.windows(2).any(|w| w[0] > w[1]) {
        violations.push(format!("R3:classes {class_str} not canonical"));
    }
    if class_str.matches('P').count() != 1 || !class_str.ends_with('P') {
        violations.push("R3:not one page group last".into());
    }
    let last_k = slot_plan::last_k_of(&classes);
    let n_f = class_str.matches('F').count();
    let mut seen: BTreeMap<char, usize> = BTreeMap::new();
    let mut out: Vec<GroupDemand> = Vec::new();
    for (g, members) in groups.iter().enumerate() {
        let class = classes[g].unwrap_or('-');
        let n = class_str.chars().filter(|&c| c == class).count();
        let rank = *seen.entry(class).and_modify(|r| *r += 1).or_insert(0);
        let mut kinds: BTreeMap<String, usize> = BTreeMap::new();
        for (k, _) in &tables[g] {
            *kinds.entry(k.clone()).or_default() += 1;
        }
        // Class-list multiplicities (rule 3's slot assignment), every overflow named.
        let list = slot_plan::class_list(class);
        let mut slot_of = vec![usize::MAX; members.len()];
        let mut used = vec![false; members.len()];
        let mut rec = 0usize;
        for (kind, slots) in &list {
            let mut taken = 0usize;
            for i in 0..members.len() {
                if taken == *slots {
                    break;
                }
                if used[i] || tables[g][i].0 != *kind {
                    continue;
                }
                used[i] = true;
                slot_of[i] = rec + taken;
                taken += 1;
            }
            rec += slots;
        }
        for (k, &have) in &kinds {
            let slots = list.iter().find(|l| l.0 == k.as_str()).map_or(0, |l| l.1);
            if have > slots {
                violations.push(format!("R3:g{g} {class} {k} {have}>{slots}"));
            }
        }
        let cols: usize = members.iter().map(|&a| d.tmpls[a].width).sum();
        let widest_member = members
            .iter()
            .map(|&a| d.tmpls[a].width)
            .max()
            .unwrap_or(0);
        // Rule 4 / 5: the argued streams' bins and the global stream's route.
        let ms: Vec<(usize, super::route2_admit::KindTemplate)> =
            members.iter().map(|&a| (d.vars[a], d.tmpls[a])).collect();
        let is_local = d.local && ms.iter().any(|(_, k)| k.local_m > 0);
        let streams: &[Option<bool>] = if is_local {
            &[Some(true), Some(false)]
        } else {
            &[None]
        };
        let mut ladder_steps = Vec::new();
        let mut route = None;
        for &which in streams {
            let (idx, shapes) = class_shapes(&ms, which);
            let plan = argue_plan_packed(&shapes, bin_log_cells, pack);
            for bin in &plan.bins {
                let input_vars: Vec<usize> = bin
                    .iter()
                    .flat_map(|&t| {
                        std::iter::repeat_n(plan.tree_vars(t), plan.chunks[t].count)
                    })
                    .collect();
                ladder_steps
                    .push(multilinear::gkr_lockstep::ladder_steps(&input_vars, ladder).len());
            }
            if which != Some(true) && route2_routing::route_caps(class).is_some() {
                route = Some(route2_routing::route_of_plan(
                    g,
                    class,
                    &plan,
                    &idx,
                    &slot_of,
                    bin_log_cells,
                ));
            }
        }
        if let Some(cap) = super::route2_counts::cap_of(class)
            && let Some(s) = ladder_steps.iter().copied().max()
            && s > cap
        {
            violations.push(format!("R4:g{g} {class} ladder {s}>{cap}"));
        }
        // Rule 6: the carried cap (the staircase entry's tight F caps).
        let f_cap = if class == 'F' {
            super::route2_open::tight_f_column_cap(n_f, rank)
        } else {
            super::route2_open::column_cap('F').unwrap_or(0)
        };
        let widths: Vec<usize> = members.iter().map(|&a| d.tmpls[a].width).collect();
        let carried_cap =
            super::route2_open::replace_cap(class, Some(g) == last_k, &widths, f_cap);
        if let Some(nmax) = carried_cap {
            if cols > nmax {
                violations.push(format!("R6:g{g} {class} r{rank} cols {cols}>{nmax}"));
            }
            if widest_member > 2 * nmax {
                violations.push(format!("R6:g{g} {class} member {widest_member}>2*{nmax}"));
            }
        }
        out.push(GroupDemand {
            g,
            class,
            n,
            rank,
            h: layouts[g].n_stack(),
            t: layouts[g].num_polys(),
            cols,
            widest_member,
            kinds,
            route,
            ladder: ladder_steps,
            carried_cap,
        });
    }
    // Rules 5 (rectangle caps, route invariants) and 9 (the staircase's arenas), per route.
    for gd in &out {
        let Some(route) = &gd.route else { continue };
        if Some(gd.g) != last_k && gd.class == 'K' {
            continue;
        }
        if route2_routing::fixed_route(gd.class).is_some() {
            continue;
        }
        if let Some(caps) = route2_routing::route_caps(gd.class) {
            if let Err(e) = route2_routing::check_caps(route, caps) {
                violations.push(format!("R5:g{} {} {}", gd.g, gd.class, short(&e)));
            }
            if let Err(e) = route2_routing::check_route(route) {
                violations.push(format!("R5:g{} route {}", gd.g, short(&e)));
            }
        }
        if let Some(caps) = route2_routing::route_caps_stair(gd.class)
            && let Err(e) = route2_routing::route_arena_at(route, caps)
        {
            violations.push(format!("R9:g{} {} {}", gd.g, gd.class, short(&e)));
        }
    }
    // Rule 10.
    if let Err(e) = super::route2_admit::check_kind_heights(d) {
        violations.push(format!("R10:{}", short(&e)));
    }
    // The candidate profile: which violations remain.
    let mut remaining: Vec<String> = Vec::new();
    for v in &violations {
        let resolved = if v.starts_with("R3:") && v.contains(" P PAGE_Z ") {
            out.iter().all(|gd| {
                gd.class != 'P'
                    || gd.kinds.get("PAGE_Z").copied().unwrap_or(0) <= PROFILE_PAGE_Z
            })
        } else if (v.starts_with("R5:") || v.starts_with("R9:")) && v.contains(" F ") {
            out.iter().filter(|gd| gd.class == 'F').all(|gd| {
                gd.route.as_ref().is_none_or(|r| {
                    r.units.len() <= PROFILE_F_UNITS
                        && r.bins.len() <= PROFILE_F_BINS
                        && r.bins.iter().all(|b| b.len() <= PROFILE_F_TREES)
                })
            })
        } else if v.starts_with("R6:") && v.contains(" F ") {
            out.iter().filter(|gd| gd.class == 'F').all(|gd| {
                let tight = super::route2_open::tight_f_column_cap(n_f, gd.rank);
                let cap = if gd.rank <= 1 {
                    tight.max(PROFILE_F_FLOOR)
                } else {
                    tight
                };
                gd.cols <= cap && gd.widest_member <= 2 * cap
            })
        } else {
            false
        };
        if !resolved {
            remaining.push(v.clone());
        }
    }
    let mut line = format!(
        "R2DEMAND tuple={class_str} S={statement_bytes}B stack={} groups={} | ",
        d.stack.get(),
        out.len()
    );
    for gd in &out {
        if !matches!(gd.class, 'F' | 'W' | 'P') && Some(gd.g) != last_k {
            continue;
        }
        let route = gd.route.as_ref().map_or(String::from("-"), |r| {
            let trees: Vec<usize> = r.bins.iter().map(Vec::len).collect();
            let steps = r
                .units
                .iter()
                .map(|u| u.tree_vars.div_ceil(2))
                .max()
                .unwrap_or(0);
            format!("u{} b{} trees{trees:?} steps{steps}", r.units.len(), r.bins.len())
        });
        let kinds: String = if gd.class == 'P' {
            gd.kinds
                .iter()
                .filter(|(k, _)| k.starts_with("PAGE"))
                .map(|(k, v)| format!("{k}:{v}"))
                .collect::<Vec<_>>()
                .join(",")
        } else {
            format!("{} tables", gd.kinds.values().sum::<usize>())
        };
        line.push_str(&format!(
            "g{} {}{}/{} h{} t{} cols{} cap{} {route} ladder{} {kinds} ; ",
            gd.g,
            gd.class,
            gd.rank,
            gd.n,
            gd.h,
            gd.t,
            gd.cols,
            gd.carried_cap.map_or("-".into(), |c| c.to_string()),
            gd.ladder.iter().max().copied().unwrap_or(0),
        ));
    }
    // Piece 2: the admission core's own selection and verdict (rules 3-7, 9, 10).
    let select = match super::route2_admit::admit(d, super::route2_admit::Enforce::ALL, None) {
        Ok(o) => match super::route2_admit::admit_late(
            d,
            &o,
            super::route2_admit::EnforceLate::ALL,
        ) {
            Ok(_) => format!("{:?}", o.profile),
            Err((r, _)) => format!("refused-R{r}-{:?}", o.profile),
        },
        Err((r, _)) => format!("refused-R{r}"),
    };
    line.push_str(&format!(
        "| violations {} {:?} | profile {} remaining {:?} | select {select}",
        violations.len(),
        violations,
        if remaining.is_empty() {
            "COVERS"
        } else {
            "MISSES"
        },
        remaining
    ));
    Ok(line)
}

fn short(e: &str) -> String {
    e.replace("route 2: ", "")
        .replace("a routed stream past its caps ", "")
        .chars()
        .take(140)
        .collect()
}
