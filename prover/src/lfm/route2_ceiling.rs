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

/// The class sequence of a tuple `K-C-W-E-F-P`, canonical order.
pub(crate) fn classes_of_tuple(tuple: &[u8; 6]) -> String {
    CLASS_ORDER
        .iter()
        .zip(tuple)
        .flat_map(|(&c, &n)| std::iter::repeat_n(c, n as usize))
        .collect()
}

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
    let canonical_labels =
        slot_plan::split_labels(&ct.iter().map(|&c| Some(c)).collect::<Vec<_>>(), None)?;
    let mut records = Vec::with_capacity(ft[ct.len()] * RECORD_BYTES);
    let mut lifted_members = Vec::with_capacity(ft[ct.len()] * MEMBER_RECORD_WORDS);
    let mut member_slots = Vec::with_capacity(ct.len());
    let mut lifted_openings = Vec::with_capacity(ct.len());
    let mut lifted_labels = Vec::with_capacity(ct.len());
    for (p, &c) in ct.iter().enumerate() {
        match pl.group_at[p] {
            Some(g) => {
                records.extend_from_slice(
                    &schedule.records[fb[g] * RECORD_BYTES..fb[g + 1] * RECORD_BYTES],
                );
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
                lifted_members.extend(std::iter::repeat_n(
                    0u64,
                    slots_of_class(c) * MEMBER_RECORD_WORDS,
                ));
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
        match pl.group_at[p] {
            Some(g) => {
                // A present group keeps its own route, if it has one (W, F, the last K, P).
                let Some(r) = routes.iter().find(|r| r.group == g) else {
                    continue;
                };
                let mut r = r.clone();
                r.group = p;
                for u in &mut r.units {
                    u.slot = u.slot - fb[g] + ft[p];
                }
                lifted_routes.push(r);
            }
            None if !matches!(c, 'W' | 'F') => {}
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

/// Lane 134 (PoC): the prover's ceiling target, set by `cli prove --ceiling-key` from a ceiling
/// entry (its stated S0, the ceiling tuple's statement). While set, a fixed-chain prove runs level
/// 1 as the ceiling program with the block's groups placed on it. Never set from the environment.
pub(crate) struct CeilingTarget {
    s0: crate::block_whir::OwnedBlockStatement,
    plan: std::sync::OnceLock<Result<crate::lfm::whir_block::WhirBlockPlan, String>>,
}

static TARGET: std::sync::Mutex<Option<std::sync::Arc<CeilingTarget>>> =
    std::sync::Mutex::new(None);

/// ★ Lane 134: prove every later fixed-chain block under the ceiling entry `entry` (bytes);
/// returns the ceiling's tuple name.
pub fn set_ceiling_key(entry: &[u8], fixed: super::levels::FixedRequest) -> Result<String, String> {
    use super::levels::FixedRequest;
    let e = crate::lfm::route2_key::FixedKeyEntry::from_bytes(entry)?;
    if !e.ceiling {
        return Err("not a ceiling entry".into());
    }
    let required = if e.committed_final() {
        FixedRequest::RequireCommitted
    } else {
        FixedRequest::Require
    };
    if fixed != required {
        return Err(
            "the ceiling entry requires its matching --fixed=require or --fixed=require-committed"
                .into(),
        );
    }
    let s0 = crate::lfm::levels_file::statement_from_bytes(&e.last_level)?;
    *TARGET.lock().unwrap_or_else(|p| p.into_inner()) = Some(std::sync::Arc::new(CeilingTarget {
        s0,
        plan: std::sync::OnceLock::new(),
    }));
    Ok(crate::lfm::route2_key::tuple_name(&e.tuple))
}

/// The prover's ceiling target, when set.
pub(crate) fn target() -> Option<std::sync::Arc<CeilingTarget>> {
    TARGET.lock().unwrap_or_else(|p| p.into_inner()).clone()
}

impl CeilingTarget {
    /// The ceiling plan (derived once, under `with_ceiling`, as the key build derives it).
    pub(crate) fn plan(
        &self,
        program: crate::block_whir::BlockProgram<'_>,
        opts: &crate::ProofOptions,
        format: &crate::block_whir::BlockFormat,
    ) -> Result<&crate::lfm::whir_block::WhirBlockPlan, String> {
        self.plan
            .get_or_init(|| {
                crate::lfm::whir_block::with_ceiling(|| {
                    crate::lfm::levels::level_plan_with(
                        program,
                        opts,
                        format,
                        self.s0.view(),
                        crate::lfm::whir_block::PreparedRootsFrom::KeyBuild,
                        None,
                        false,
                    )
                })
            })
            .as_ref()
            .map_err(Clone::clone)
    }
}

/// ★ Lane 134: the ceiling front of B: its roots and answers (`answers_b`: B's plan's
/// `r2_front_answers`) on the ceiling's positions, zeros at absent ones, then `desc` (the lifted
/// descriptor arena).
pub(crate) fn ceiling_front(
    plan_t: &crate::lfm::whir_block::WhirBlockPlan,
    plan_b: &crate::lfm::whir_block::WhirBlockPlan,
    roots_b: &[multilinear::whir_commit::Commitment],
    answers_b: &[crate::tables::types::FEE],
    placement: &Placement,
    desc: &[u64],
) -> Result<Vec<crate::lfm::word::LfmWord>, String> {
    let nb = placement.pos_of.len();
    let (mut root_at, mut ans_at) = (vec![0usize; nb + 1], vec![0usize; nb + 1]);
    for g in 0..nb {
        let (r, a) = plan_b.ceiling_front_shape(g);
        root_at[g + 1] = root_at[g] + r;
        ans_at[g + 1] = ans_at[g] + a;
    }
    if root_at[nb] != roots_b.len() || ans_at[nb] != answers_b.len() {
        return Err("route 2 ceiling: B's front shapes are not its proof's".into());
    }
    let zero_root: multilinear::whir_commit::Commitment =
        [0u8; multilinear::whir_hash::WHIR_DIGEST_BYTES];
    let (mut roots, mut answers) = (Vec::new(), Vec::new());
    for p in 0..placement.presence.len() {
        let (rt, at) = plan_t.ceiling_front_shape(p);
        match placement.group_at[p] {
            Some(g) => {
                if plan_b.ceiling_front_shape(g) != (rt, at) {
                    return Err(format!(
                        "route 2 ceiling: position {p}'s front shape is not B's"
                    ));
                }
                roots.extend_from_slice(&roots_b[root_at[g]..root_at[g + 1]]);
                answers.extend_from_slice(&answers_b[ans_at[g]..ans_at[g + 1]]);
            }
            None => {
                roots.extend(std::iter::repeat_n(zero_root, rt));
                answers.extend(std::iter::repeat_n(crate::tables::types::FEE::zero(), at));
            }
        }
    }
    crate::lfm::whir_block::leaf_arena_under(&roots, &answers, desc, Vec::new(), plan_t.wrap_hash())
        .into_iter()
        .next()
        .ok_or_else(|| "no front".to_string())
}

/// An absent position's words: zeros of its arena length.
pub(crate) fn absent_words(marks: &[u32], p: usize) -> Vec<crate::lfm::word::LfmWord> {
    vec![
        crate::lfm::word::base_word(crate::tables::types::FE::zero());
        (marks[p + 1] - marks[p]) as usize
    ]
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
        assert_eq!(
            &p.pos_of[..6],
            &[0, 1, 2, 3, 4, 11],
            "the last K on the last K"
        );
        assert_eq!(
            p.presence.iter().filter(|&&x| !x).count(),
            6,
            "six masked K"
        );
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
        // Review R-160-FKINTEG M3(a): a statement with no page group leaves the ceiling's page
        // position absent, which no presence may mask. Mutation (scratch, reverted): the
        // must-be-present check removed admits this placement.
        let e = placement("KKKKKKCCCCCCCCWWEFFFFF", t).expect_err("no page group");
        assert!(e.contains("must be present"), "{e}");
    }
}

/// Lane 134, box test: real blocks under ONE ceiling level-1 program (CUDA box; env
/// `CENSUS_ELF`, `CEILING_FILE` = a fixed-chain file whose statement is the ceiling tuple's,
/// `CEILING_INPUTS` = colon list of block inputs). Per block: the base proof (production options),
/// its own fixed plan, its descriptor lifted onto the ceiling, the ceiling arena (absent positions
/// all zero words), the ceiling program EXECUTED on it, its public words compared with the
/// verifier's (the lifted host's). Then the refusals: a real group claimed absent, an absent group
/// claimed present, one word of a present group flipped. `CEIL` lines.
#[cfg(test)]
mod box_tests {
    use super::*;
    use crate::lfm::word::LfmWord;

    fn env(k: &str) -> String {
        std::env::var(k).unwrap_or_else(|_| panic!("{k}"))
    }

    /// The ceiling arena of B (`plan_b`, `base`) on `plan_t`'s positions: the front (roots,
    /// answers: B's at present positions, zeros elsewhere), the descriptor `desc`, then each
    /// position's words (B's group's, or zeros of the position's length).
    fn ceiling_arena(
        plan_t: &crate::lfm::whir_block::WhirBlockPlan,
        marks: &[u32],
        plan_b: &crate::lfm::whir_block::WhirBlockPlan,
        base: &crate::block_whir::BlockWhirProof,
        placement: &Placement,
        desc: &[u64],
    ) -> Result<Vec<Vec<LfmWord>>, String> {
        let nb = placement.pos_of.len();
        let nt = placement.presence.len();
        let answers_b = plan_b.r2_front_answers(&base.commit_ood)?;
        let (mut root_at, mut ans_at) = (vec![0usize; nb + 1], vec![0usize; nb + 1]);
        for g in 0..nb {
            let (r, a) = plan_b.ceiling_front_shape(g);
            root_at[g + 1] = root_at[g] + r;
            ans_at[g + 1] = ans_at[g] + a;
        }
        if root_at[nb] != base.proof.roots.len() || ans_at[nb] != answers_b.len() {
            return Err("B's front shapes are not its proof's".into());
        }
        let groups_b = crate::lfm::whir_block::block_leaf_groups(plan_b, base, 0)?;
        if groups_b.len() != nb {
            return Err(format!("{} groups' words for {nb} groups", groups_b.len()));
        }
        let mut roots = Vec::new();
        let mut answers = Vec::new();
        let mut groups = Vec::with_capacity(nt);
        let zero_root: multilinear::whir_commit::Commitment =
            [0u8; multilinear::whir_hash::WHIR_DIGEST_BYTES];
        for p in 0..nt {
            let (rt, at) = plan_t.ceiling_front_shape(p);
            let len = (marks[p + 1] - marks[p]) as usize;
            match placement.group_at[p] {
                Some(g) => {
                    let (rb, ab) = plan_b.ceiling_front_shape(g);
                    if (rb, ab) != (rt, at) {
                        return Err(format!(
                            "position {p}: front shape {:?} vs B's {:?}",
                            (rt, at),
                            (rb, ab)
                        ));
                    }
                    roots.extend_from_slice(&base.proof.roots[root_at[g]..root_at[g + 1]]);
                    answers.extend_from_slice(&answers_b[ans_at[g]..ans_at[g + 1]]);
                    if groups_b[g].len() != len {
                        return Err(format!(
                            "position {p}: {len} words, B's group {g} has {}",
                            groups_b[g].len()
                        ));
                    }
                    groups.push(groups_b[g].clone());
                }
                None => {
                    roots.extend(std::iter::repeat_n(zero_root, rt));
                    answers.extend(std::iter::repeat_n(crate::tables::types::FEE::zero(), at));
                    groups.push(vec![
                        crate::lfm::word::base_word(
                            crate::tables::types::FE::zero()
                        );
                        len
                    ]);
                }
            }
        }
        let arena = crate::lfm::whir_block::leaf_arena_under(
            &roots,
            &answers,
            desc,
            groups,
            plan_t.wrap_hash(),
        );
        if arena[0].len() != *marks.last().expect("marks") as usize {
            return Err(format!(
                "the ceiling arena has {} words, the program {}",
                arena[0].len(),
                marks.last().expect("marks")
            ));
        }
        Ok(arena)
    }

    /// Level 1 of `plan` proved over `arena` (the levels driver's build: prepared, committed,
    /// filled, proved streamed) and verified natively: the build's and the prove's seconds, rows.
    fn prove_level1(
        plan: &crate::lfm::whir_block::WhirBlockPlan,
        program: &crate::lfm::compiler::LfmProgram,
        arena: &[Vec<LfmWord>],
    ) -> Result<(f64, f64, usize), String> {
        let t = std::time::Instant::now();
        let pre = crate::lfm::levels::level1_share_prebuild(plan, program, &mut None, false)?;
        let build = crate::lfm::levels::commit_level(pre, 1)?;
        let build_s = t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        let filled = crate::lfm::wlfm::execute_and_fill(program, arena, build.artifacts.hasher)?;
        let proof = crate::lfm::wlfm::prove_wlfm_traces_as(
            &build,
            filled,
            crate::lfm::levels::prefix_check(),
            crate::lfm::wlfm::WlfmProving::Streamed,
        )?;
        let prove_s = t.elapsed().as_secs_f64();
        crate::lfm::wlfm::verify_wlfm(&build.artifacts, &proof, &proof.public_words)?;
        let rows = build
            .artifacts
            .table_num_vars
            .iter()
            .map(|&v| 1usize << v)
            .sum();
        Ok((build_s, prove_s, rows))
    }

    #[test]
    #[ignore = "CUDA box: proves real blocks' bases; CENSUS_ELF, CEILING_FILE, CEILING_INPUTS"]
    fn ceiling_masks_execute_on_real_blocks() {
        use crate::lfm::levels::level_plan_with;
        use crate::lfm::whir_block::{PreparedRootsFrom, with_ceiling};
        let elf = std::fs::read(env("CENSUS_ELF")).expect("elf");
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let s0_bytes = std::fs::read(env("CEILING_FILE")).expect("ceiling file");
        let (_, s0) =
            crate::lfm::levels_file::BlockLevelsFile::from_fixed_published(&s0_bytes, None)
                .expect("a fixed file");
        let t = std::time::Instant::now();
        let plan_t = with_ceiling(|| {
            level_plan_with(
                elf.as_slice().into(),
                &opts,
                &format,
                s0.statement.view(),
                PreparedRootsFrom::KeyBuild,
                None,
                false,
            )
        })
        .expect("the ceiling plan");
        let classes_t = plan_t.r2_classes().expect("a route-2 leaf").to_string();
        let (program_t, marks, _) = plan_t
            .closed_block_program_marked_timed(true)
            .expect("the ceiling program");
        println!(
            "CEIL plan T {} ({}) program {} instrs, arena {} words, {} groups, {:.1} s",
            crate::lfm::route2_key::tuple_name(
                &crate::lfm::route2_descriptor::tuple_of(&classes_t).expect("tuple")
            ),
            classes_t,
            program_t.instrs.len(),
            marks.last().expect("marks"),
            marks.len() - 1,
            t.elapsed().as_secs_f64()
        );
        let options = crate::block_whir::BlockOptions::production();
        for input_path in env("CEILING_INPUTS").split(':') {
            let input = std::fs::read(input_path).expect("input");
            let t = std::time::Instant::now();
            let (base, _) = crate::block_whir::prove_block_whir_local_with(
                &elf,
                &input,
                &opts,
                &format,
                &options,
                &crate::block_whir::Deviations::default(),
            )
            .expect("the base proves");
            let base_s = t.elapsed().as_secs_f64();
            let plan_b = level_plan_with(
                elf.as_slice().into(),
                &opts,
                &format,
                base.statement(),
                PreparedRootsFrom::KeyBuild,
                None,
                false,
            )
            .expect("B's fixed plan");
            let classes_b = plan_b.r2_classes().expect("B governed").to_string();
            let name = input_path.rsplit('/').next().unwrap_or(input_path);
            let (host, placement) = plan_b.ceiling_host(&classes_t, None).expect("B lifts");
            let absent: Vec<usize> = (0..placement.presence.len())
                .filter(|&p| !placement.presence[p])
                .collect();
            println!("CEIL {name} B {classes_b} base {base_s:.1} s, absent positions {absent:?}");
            let arena = ceiling_arena(&plan_t, &marks, &plan_b, &base, &placement, &host.arena)
                .expect("the ceiling arena");
            let t = std::time::Instant::now();
            let exec = crate::lfm::executor::execute(&program_t, &arena);
            let exec_s = t.elapsed().as_secs_f64();
            let exec = match exec {
                Ok(e) => e,
                Err(e) => {
                    let addr = match &e {
                        crate::lfm::executor::LfmExecError::NonBooleanBit(a) => Some(*a),
                        crate::lfm::executor::LfmExecError::DivByZero { addr } => Some(*addr),
                        crate::lfm::executor::LfmExecError::NotU32Half { addr, .. } => Some(*addr),
                        _ => None,
                    };
                    if let Some(a) = addr {
                        // The instruction touching `a`, and the group whose hints precede it.
                        let mut last_hint = 0u32;
                        for (i, ins) in program_t.instrs.iter().enumerate() {
                            if let crate::lfm::instr::Instr::Hint { index, .. } = ins {
                                last_hint = *index;
                            }
                            if ins
                                .reads()
                                .iter()
                                .chain(ins.writes().iter())
                                .any(|x| x.0 == a)
                            {
                                let p = marks
                                    .iter()
                                    .position(|&m| m > last_hint)
                                    .map(|k| k as i64 - 1);
                                println!(
                                    "CEIL {name} FAIL at instr {i} ({:?}) last hint {last_hint} position {p:?} classes {classes_t}",
                                    std::mem::discriminant(ins)
                                );
                                println!("CEIL {name} FAIL instr {ins:?}");
                                // The writer of the failing cell, when another instruction wrote it.
                                if let Some(w) = program_t
                                    .instrs
                                    .iter()
                                    .position(|x| x.writes().iter().any(|y| y.0 == a))
                                {
                                    println!(
                                        "CEIL {name} FAIL writer {w}: {:?}",
                                        program_t.instrs[w]
                                    );
                                }
                                break;
                            }
                        }
                    }
                    panic!("CEIL {name} the ceiling program REFUSED the honest arena: {e:?}")
                }
            };
            // The verifier's words: the statement's own, under the lifted host's digest.
            let (want, state) = plan_b
                .ceiling_fixed_words(base.statement(), &host)
                .expect("the verifier's words");
            let got: Vec<LfmWord> = exec.public_words.iter().map(|(_, w)| *w).collect();
            let mut same = got.len() == want.len();
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                if !state.contains(&i) && g != w {
                    println!("CEIL {name} public word {i} differs");
                    same = false;
                }
            }
            println!(
                "CEIL {name} HONEST executes in {exec_s:.1} s; public words match the verifier's: {same}"
            );
            assert!(same, "CEIL {name}: the published words are the verifier's");
            // The exact program of B (today's key), executed on its own arena: the comparison.
            let t = std::time::Instant::now();
            let (program_b, _, _) = plan_b
                .closed_block_program_marked_timed(true)
                .expect("B's program");
            let emit_b = t.elapsed().as_secs_f64();
            let arena_b =
                crate::lfm::whir_block::block_leaf_arena(&plan_b, &base, 0).expect("B's arena");
            let t = std::time::Instant::now();
            crate::lfm::executor::execute(&program_b, &arena_b).expect("B's exact program");
            println!(
                "CEIL {name} exact: {} instrs (ceiling {}), emit {emit_b:.1} s, executes in {:.1} s",
                program_b.instrs.len(),
                program_t.instrs.len(),
                t.elapsed().as_secs_f64()
            );
            if std::env::var("CEILING_PROVE").is_ok() {
                for (tag, plan, program, arena) in [
                    ("ceiling", &plan_t, &program_t, &arena),
                    ("exact", &plan_b, &program_b, &arena_b),
                ] {
                    match prove_level1(plan, program, arena) {
                        Ok((b, p, rows)) => println!(
                            "CEIL {name} L1 PROVE {tag}: build {b:.2} s, fill+prove {p:.2} s, {rows} rows, VERIFIED"
                        ),
                        Err(e) => println!("CEIL {name} L1 PROVE {tag}: FAILED {e}"),
                    }
                }
            }
            // Refusal 1: a real group claimed absent (the prover's presence, its own digest).
            let real = placement.pos_of[0];
            let mut forged = placement.presence.clone();
            forged[real] = false;
            let (fh, _) = plan_b
                .ceiling_host(&classes_t, Some(forged))
                .expect("forged host");
            let fa = ceiling_arena(&plan_t, &marks, &plan_b, &base, &placement, &fh.arena)
                .expect("arena");
            let r1 = crate::lfm::executor::execute(&program_t, &fa).map(|_| ());
            println!(
                "CEIL {name} REFUSAL real-claimed-absent (position {real}): executes={}",
                r1.is_ok()
            );
            assert!(r1.is_err(), "a real group claimed absent");
            // Refusal 2: an absent group claimed present.
            if let Some(&p) = absent.first() {
                let mut forged = placement.presence.clone();
                forged[p] = true;
                let (fh, _) = plan_b
                    .ceiling_host(&classes_t, Some(forged))
                    .expect("forged host");
                let fa = ceiling_arena(&plan_t, &marks, &plan_b, &base, &placement, &fh.arena)
                    .expect("arena");
                let r2 = crate::lfm::executor::execute(&program_t, &fa).map(|_| ());
                println!(
                    "CEIL {name} REFUSAL absent-claimed-present (position {p}): executes={}, digest is the verifier's={}",
                    r2.is_ok(),
                    fh.digest == host.digest
                );
                assert!(
                    r2.is_err() || fh.digest != host.digest,
                    "an absent group claimed present"
                );
            }
            // Refusal 3: one word of a present group flipped.
            let mut fa = arena.clone();
            let p = placement.pos_of[0];
            let at = marks[p] as usize + (marks[p + 1] - marks[p]) as usize / 2;
            fa[0][at][0] += crate::tables::types::FE::one();
            let r3 = crate::lfm::executor::execute(&program_t, &fa).map(|_| ());
            println!(
                "CEIL {name} REFUSAL flipped word {at}: executes={}",
                r3.is_ok()
            );
            assert!(r3.is_err(), "a flipped word");
        }
        // Refusal 4: over the ceiling.
        let over = format!("K{classes_t}");
        let e = placement(&over, &classes_t).expect_err("over the ceiling");
        println!("CEIL REFUSAL over-the-ceiling: {e}");
    }
}
