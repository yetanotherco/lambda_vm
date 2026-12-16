//! Lane 134 (PoC, scratch): whole-group masks for the route-2 fixed verifier.
//!
//! A CEILING leaf is the fixed level-1 program of a ceiling class sequence `T` in which every
//! maskable position ([`super::route2_front::maskable_groups`]: all but the page group and the
//! true-last K) carries a presence cell, bound by the descriptor's PRESENCE record. A statement
//! `B` whose tuple is at most `T`'s, class by class, is verified by it with its groups PLACED on
//! `T`'s positions ([`placement`]): B's groups of a class take that class's first positions in
//! order, and B's last K takes T's last K. Class sequences are `K*C*W*E*F*P`, so the present
//! positions keep B's native order and the front's projection onto them is B's native
//! transcript. Presence is derived HERE, by the host, from the admitted statement alone.
//!
//! [`lift`] carries B's admitted descriptor inputs (slot records, member record, routed streams,
//! openings, labels) onto T's positions: absent positions take canonical absent records, zero
//! members, an empty route and their envelope's least opening.

use crate::block_whir::slot_plan::{self, CLASS_ORDER, RECORD_BYTES, RECORD_KINDS, SlotSchedule};

/// B's groups placed on T's positions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Placement {
    /// B's group `g` sits at T's position `pos_of[g]`.
    pub pos_of: Vec<usize>,
    /// Per T position: present (one of B's groups) or absent.
    pub presence: Vec<bool>,
    /// Per T position: B's group there, if present.
    pub group_at: Vec<Option<usize>>,
}

/// The tuple `K-C-W-E-F-P` of a class sequence.
fn counts(classes: &str) -> [usize; 6] {
    core::array::from_fn(|i| classes.chars().filter(|&c| c == CLASS_ORDER[i]).count())
}

/// ★ Lane 134: the placement of B's class sequence on the ceiling's (the host's derivation).
/// Refuses a class sequence out of canonical order, a tuple over the ceiling in any class, and a
/// placement that would put a group on a position the ceiling does not let be absent.
pub(crate) fn placement(classes_b: &str, classes_t: &str) -> Result<Placement, String> {
    let canonical = |s: &str| {
        let r: Vec<Option<usize>> = s
            .chars()
            .map(|c| CLASS_ORDER.iter().position(|&k| k == c))
            .collect();
        r.iter().all(Option::is_some) && r.windows(2).all(|w| w[0] <= w[1])
    };
    if !canonical(classes_b) || !canonical(classes_t) {
        return Err(format!(
            "route 2 ceiling: {classes_b} or {classes_t} is not canonical"
        ));
    }
    let (b, t) = (counts(classes_b), counts(classes_t));
    if b.iter().zip(&t).any(|(x, y)| x > y) {
        return Err(format!(
            "route 2 ceiling: the statement's tuple {b:?} is over the ceiling's {t:?}"
        ));
    }
    let cb: Vec<char> = classes_b.chars().collect();
    let ct: Vec<char> = classes_t.chars().collect();
    let last_k_b = slot_plan::last_k(classes_b);
    let last_k_t = slot_plan::last_k(classes_t);
    let mut pos_of = Vec::with_capacity(cb.len());
    for (g, &c) in cb.iter().enumerate() {
        let pos = if Some(g) == last_k_b {
            last_k_t.ok_or("route 2 ceiling: a last K and no K in the ceiling")?
        } else {
            let rank = cb[..g].iter().filter(|&&x| x == c).count();
            ct.iter()
                .enumerate()
                .filter(|(_, x)| **x == c)
                .map(|(p, _)| p)
                .filter(|&p| Some(p) != last_k_t)
                .nth(rank)
                .ok_or_else(|| format!("route 2 ceiling: no position for group {g} ({c})"))?
        };
        pos_of.push(pos);
    }
    let mut group_at = vec![None; ct.len()];
    for (g, &p) in pos_of.iter().enumerate() {
        if group_at[p].replace(g).is_some() {
            return Err(format!("route 2 ceiling: position {p} placed twice"));
        }
    }
    let presence: Vec<bool> = group_at.iter().map(Option::is_some).collect();
    let maskable = super::route2_front::maskable_groups(classes_t);
    if let Some(p) = (0..ct.len()).find(|&p| !presence[p] && !maskable[p]) {
        return Err(format!(
            "route 2 ceiling: position {p} ({}) must be present",
            ct[p]
        ));
    }
    if pos_of.windows(2).any(|w| w[0] >= w[1]) {
        return Err("route 2 ceiling: the placement does not keep the native order".into());
    }
    Ok(Placement {
        pos_of,
        presence,
        group_at,
    })
}

/// Slots of one group of class `c`.
fn slots_of_class(c: char) -> usize {
    slot_plan::class_list(c).iter().map(|(_, n)| n).sum()
}

/// The canonical absent records of a group of class `c` (as [`slot_plan::slot_schedule`] writes
/// an absent slot).
fn absent_records(c: char) -> Vec<u8> {
    let mut out = Vec::new();
    for (kind, n) in slot_plan::class_list(c) {
        let kind_id = RECORD_KINDS
            .iter()
            .position(|k| *k == kind)
            .map_or(255u8, |i| i as u8);
        for _ in 0..n {
            out.extend_from_slice(&[kind_id, 0, 0, c as u8]);
            out.extend_from_slice(&[0u8; 8]);
        }
    }
    out
}

/// B's descriptor inputs on T's positions.
pub(crate) struct Lifted {
    pub schedule: SlotSchedule,
    pub routes: Vec<super::route2_routing::StreamRoute>,
    pub members: Vec<u64>,
    pub openings: Vec<(usize, usize)>,
    pub labels: Vec<usize>,
    pub placement: Placement,
}

/// ★ Lane 134: B's admitted descriptor inputs lifted onto the ceiling `classes_t`: the host's
/// derivation, the same for the prover's arena and the verifier's digest.
pub(crate) fn lift(
    classes_t: &str,
    schedule: &SlotSchedule,
    routes: &[super::route2_routing::StreamRoute],
    members: &[u64],
    openings: &[(usize, usize)],
    labels: &[usize],
) -> Result<Lifted, String> {
    use super::route2_open::MEMBER_RECORD_WORDS;
    let pl = placement(&schedule.classes, classes_t)?;
    let cb: Vec<char> = schedule.classes.chars().collect();
    let ct: Vec<char> = classes_t.chars().collect();
    let first = |cs: &[char]| {
        let mut out = Vec::with_capacity(cs.len() + 1);
        let mut at = 0usize;
        for &c in cs {
            out.push(at);
            at += slots_of_class(c);
        }
        out.push(at);
        out
    };
    let (fb, ft) = (first(&cb), first(&ct));
    if schedule.records.len() != fb[cb.len()] * RECORD_BYTES
        || members.len() != fb[cb.len()] * MEMBER_RECORD_WORDS
        || openings.len() != cb.len()
        || labels.len() != cb.len()
    {
        return Err("route 2 ceiling: B's descriptor inputs are not its class sequence's".into());
    }
    let last_k_t = slot_plan::last_k(classes_t);
    let canonical_labels = slot_plan::split_labels(&ct.iter().map(|&c| Some(c)).collect::<Vec<_>>(), None)?;
    let mut records = Vec::with_capacity(ft[ct.len()] * RECORD_BYTES);
    let mut lifted_members = Vec::with_capacity(ft[ct.len()] * MEMBER_RECORD_WORDS);
    let mut member_slots = Vec::with_capacity(ct.len());
    let mut lifted_openings = Vec::with_capacity(ct.len());
    let mut lifted_labels = Vec::with_capacity(ct.len());
    for (p, &c) in ct.iter().enumerate() {
        match pl.group_at[p] {
            Some(g) => {
                records.extend_from_slice(&schedule.records[fb[g] * RECORD_BYTES..fb[g + 1] * RECORD_BYTES]);
                lifted_members.extend_from_slice(
                    &members[fb[g] * MEMBER_RECORD_WORDS..fb[g + 1] * MEMBER_RECORD_WORDS],
                );
                let shift = |s: usize| s - fb[g] + ft[p];
                member_slots.push(
                    schedule
                        .member_slots
                        .get(g)
                        .ok_or("route 2 ceiling: no member slots")?
                        .iter()
                        .map(|&s| shift(s))
                        .collect(),
                );
                lifted_openings.push(openings[g]);
                lifted_labels.push(labels[g]);
            }
            None => {
                records.extend(absent_records(c));
                lifted_members.extend(std::iter::repeat_n(0u64, slots_of_class(c) * MEMBER_RECORD_WORDS));
                member_slots.push(Vec::new());
                let (hs, ts) = super::route2_open::opening_envelope(c, Some(p) == last_k_t)
                    .ok_or_else(|| format!("route 2 ceiling: class {c} has no envelope"))?;
                lifted_openings.push((*hs.start(), *ts.start()));
                lifted_labels.push(canonical_labels[p]);
            }
        }
    }
    let mut lifted_routes: Vec<super::route2_routing::StreamRoute> = Vec::new();
    for (p, &c) in ct.iter().enumerate() {
        if !matches!(c, 'W' | 'F') {
            continue;
        }
        match pl.group_at[p] {
            Some(g) => {
                let r = routes
                    .iter()
                    .find(|r| r.group == g)
                    .ok_or_else(|| format!("route 2 ceiling: group {g} has no route"))?;
                let mut r = r.clone();
                r.group = p;
                for u in &mut r.units {
                    u.slot = u.slot - fb[g] + ft[p];
                }
                lifted_routes.push(r);
            }
            None => lifted_routes.push(super::route2_routing::StreamRoute {
                group: p,
                class: c,
                units: Vec::new(),
                bins: Vec::new(),
                closed: Vec::new(),
            }),
        }
    }
    let digest = crate::statement::elf_digest(&records);
    Ok(Lifted {
        schedule: SlotSchedule {
            classes: classes_t.to_string(),
            records,
            digest,
            member_slots,
        },
        routes: lifted_routes,
        members: lifted_members,
        openings: lifted_openings,
        labels: lifted_labels,
        placement: pl,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ★ Lane 134: the placement on the named blocks' ceiling, and its refusals.
    #[test]
    fn placement_keeps_native_order_and_refuses_over_the_ceiling() {
        let t = "KKKKKKKKKKKKCCCCCCCCWWEFFFFFP"; // 12-8-2-1-5-1
        // 26427147: 6-8-2-1-5-1.
        let b = "KKKKKKCCCCCCCCWWEFFFFFP";
        let p = placement(b, t).expect("placed");
        assert_eq!(&p.pos_of[..6], &[0, 1, 2, 3, 4, 11], "the last K on the last K");
        assert_eq!(p.presence.iter().filter(|&&x| !x).count(), 6, "six masked K");
        assert!(!p.presence[5] && !p.presence[10] && p.presence[11]);
        // 25475471: 6-4-0-0-3-1.
        let p = placement("KKKKKKCCCCFFFP", t).expect("placed");
        assert_eq!(p.presence.iter().filter(|&&x| !x).count(), 15);
        // 25481021: 12-8-2-0-5-1: the E masked.
        let p = placement("KKKKKKKKKKKKCCCCCCCCWWFFFFFP", t).expect("placed");
        assert_eq!(p.presence.iter().position(|&x| !x), Some(22), "the E");
        // Over the ceiling in one class.
        let e = placement("KKKKKKCCCCCCCCCWWEFFFFFP", t).expect_err("nine C");
        assert!(e.contains("over the ceiling"), "{e}");
        assert!(placement("KKCKP", t).is_err(), "not canonical");
    }
}
