//! Design B's K / C replay, stage 1: the shared, fallible classifier of a group
//! ([`WhirBlockPlan::kc_classify`]). It gathers the admission facts ([`kc_shape::kc_admit`]) and,
//! for an admitted K or C group, its canonical structural key ([`KcShape`]) with every
//! value-dependent emission decision lifted into it, and the values the body's literal lanes take
//! (the commit label, the fork's native index, every affine literal source of the group's shapes).
//!
//! The key holds, in order: the class; the builder settings a body reads back (wrap hash, literal
//! form, pool, lean tables, cap check, gate); which shape source the body takes (the release shape
//! table or the AIRs); each table's kind, shape and route; the stack layout; the tree, answer and
//! digest counts and the ladder cap; the local classes (members, argue plan, every class bus's
//! decisions); every own bus's decisions ([`kc_shape::put_shape`]); the fork's entry transcript
//! structure ([`super::super::whir_transcript::WhirTranscript::kc_shape`]); and the release
//! prologue's digest. Values never enter it: they are literal lanes.

// Stage 1: the walk reads the admission ([`WhirBlockPlan::kc_facts`]); the key is the harness's
// until the replay (stage 4) reads it.
#![cfg_attr(not(test), allow(dead_code))]

use super::super::kc_shape::{self, AffId, KcFacts, KcShape, KeyW, RouteTag};
use super::*;

/// An admitted K or C group: its key and the values its literal lanes are built from.
pub(crate) struct KcCall {
    pub(crate) class: char,
    pub(crate) shape: KcShape,
    /// The commit label the group's commit-time prefix absorbs ([`WhirBlockPlan::commit_label`]).
    pub(crate) label: u64,
    /// The fork's native index (the group's plan index `g`, never its walk position).
    pub(crate) fork: u64,
    /// Every affine literal source of the group's shapes, read from the shapes the body takes
    /// (a CPU table's timestamp base, `cpu_start` included, is the AIR's own constant here).
    pub(crate) lanes: Vec<(AffId, [u64; 4])>,
}

/// The classifier's answer.
pub(crate) enum KcVerdict {
    Eligible(Box<KcCall>),
    /// Not a replay candidate: the group takes today's checked emission. The fact that excludes it.
    NotEligible(&'static str),
}

fn route_tag(r: &Route) -> RouteTag {
    match r {
        Route::None => RouteTag::None,
        Route::Bitwise => RouteTag::Bitwise,
        Route::ConstMle(_) => RouteTag::ConstMle,
        Route::Page(_) => RouteTag::Page,
        Route::Prepared { .. } => RouteTag::Prepared,
        Route::Timestamp => RouteTag::Timestamp,
        Route::LocalBytes => RouteTag::LocalBytes,
        Route::JumpdestStep => RouteTag::JumpdestStep,
    }
}

fn put_argue_plan(w: &mut KeyW, p: &stark::multilinear_table::ArguePlan) {
    w.usize(p.shapes.len());
    for s in &p.shapes {
        w.usize(s.num_vars);
        w.usize(s.input_vars);
        w.usize(s.degree);
        w.bool(s.shifted);
        w.usize(s.interactions);
    }
    w.usize(p.chunks.len());
    for c in &p.chunks {
        w.usize(c.slot_vars);
        w.usize(c.count);
    }
    w.usize(p.bins.len());
    for bin in &p.bins {
        w.usize(bin.len());
        for &u in bin {
            w.usize(u);
        }
    }
    w.usize(p.num_vars);
    w.usize(p.degree);
}

impl WhirBlockPlan {
    /// Group `g`'s admission facts ([`KcFacts`]), on the builder as its body would find it and
    /// the front it forks from: the classifier's first half, cheap (no shape is built). `class` is
    /// the plan's own class of `g` (`slot_plan::frame_classes`), which a walk holds already.
    pub(crate) fn kc_facts(
        &self,
        front: &LeafFront,
        g: usize,
        b: &LfmBuilder,
        class: Option<char>,
    ) -> Result<KcFacts, String> {
        let frame = &self.frame;
        let tables = self
            .groups
            .get(g)
            .ok_or_else(|| format!("group {g}: no such group"))?;
        let refs = frame.airs.air_refs();
        let kinds: Vec<String> = tables
            .iter()
            .map(|&t| crate::block_whir::slot_plan::kind_of(refs[t].name()))
            .collect();
        let routes: Vec<RouteTag> = tables
            .iter()
            .map(|&t| route_of(self, refs[t], t, front.first_page).map(|r| route_tag(&r)))
            .collect::<Result<_, _>>()?;
        let r2_front = front.r2_desc.is_some()
            || front.r2_out.is_some()
            || front.r2_digest.is_some()
            || front.r2_ts.is_some()
            || front.r2_page.is_some()
            || front.r2_labels.is_some()
            || front.r2_presence.is_some();
        Ok(KcFacts {
            class,
            kinds,
            routes,
            route2: self.route2_leaf.is_some() || self.routed(g).is_some() || r2_front,
            gated: b.gate().is_some(),
            uniform: b.uniform_literals(),
            pool_closed: b.pool_closed(),
            prepared: self.prepared.iter().any(|p| p.group == g),
        })
    }

    /// ★ The shared classifier of group `g` (stage 1): run on the builder as the group's body
    /// would find it (`b`, after the front, sealed) and the front it forks from. `prologue` is the
    /// release prologue's digest (its constants and addresses in order). `Err` only for a
    /// malformed plan; a group outside replay is [`KcVerdict::NotEligible`].
    pub(crate) fn kc_classify(
        &self,
        front: &LeafFront,
        g: usize,
        b: &LfmBuilder,
        prologue: &[u8; 32],
    ) -> Result<KcVerdict, String> {
        let class = crate::block_whir::slot_plan::frame_classes(&self.frame)
            .get(g)
            .copied()
            .flatten();
        let facts = self.kc_facts(front, g, b, class)?;
        let class = match kc_shape::kc_admit(&facts) {
            Ok(c) => c,
            Err(why) => return Ok(KcVerdict::NotEligible(why)),
        };
        let frame = &self.frame;
        let tables = &self.groups[g];
        let refs = frame.airs.air_refs();
        // The shapes as the body takes them (`emit_leaf_group_inner`).
        let (owned, from_table) = match s2::SHAPES.with(|s| s.get()) {
            Some(table) => (table.shapes_for(&refs, &frame.shapes, tables)?, true),
            None => (Shapes::build(&refs, &frame.shapes, tables)?, false),
        };
        let pool = |k: &[u64; 4]| b.pool_lookup(k);
        let mut w = KeyW::new();
        w.tag(1);
        w.tag(class as u8);
        w.tag(2);
        b.kc_settings(&mut w);
        w.tag(3);
        w.bool(from_table);
        w.tag(4);
        w.usize(tables.len());
        for (i, &t) in tables.iter().enumerate() {
            w.bytes(facts.kinds[i].as_bytes());
            let (a, h) = frame.shapes[t];
            w.usize(a);
            w.usize(h);
            w.tag(facts.routes[i].byte());
        }
        let layout = &frame.stack_layouts[g];
        w.tag(5);
        w.usize(layout.n_stack());
        w.usize(layout.num_polys());
        w.usize(layout.placements().len());
        for p in layout.placements() {
            w.usize(p.poly);
            w.usize(p.offset);
            w.usize(p.num_vars);
            w.usize(p.n_stack);
        }
        w.tag(6);
        w.usize(self.trees(layout).len());
        w.usize(self.answer_slots(g));
        w.usize(self.digest_words());
        w.opt_usize(self.ladder_cap(g));
        let mut lanes = Vec::new();
        w.tag(7);
        match self.local_classes(g) {
            None => w.bool(false),
            Some(c) => {
                w.bool(true);
                w.usize(c.tables);
                for (set, cs) in [(1u8, &c.global), (2u8, &c.local)] {
                    w.usize(cs.members.len());
                    for &m in &cs.members {
                        w.usize(m);
                    }
                    put_argue_plan(&mut w, &cs.plan);
                    w.usize(cs.buses.len());
                    for (k, bus) in cs.buses.iter().enumerate() {
                        w.usize(bus.len());
                        for s in bus {
                            kc_shape::put_shape(&mut w, s, &pool);
                        }
                        kc_shape::affine_lanes(set, k as u32, bus, &mut lanes);
                    }
                }
            }
        }
        w.tag(8);
        w.usize(owned.buses.len());
        for (i, bus) in owned.buses.iter().enumerate() {
            w.usize(bus.len());
            for s in bus {
                kc_shape::put_shape(&mut w, s, &pool);
            }
            kc_shape::affine_lanes(0, i as u32, bus, &mut lanes);
        }
        w.tag(9);
        front.front.transcript.kc_shape(&mut w);
        w.tag(10);
        w.bytes(prologue);
        Ok(KcVerdict::Eligible(Box::new(KcCall {
            class,
            shape: w.finish(),
            label: self.commit_label(g) as u64,
            fork: g as u64,
            lanes,
        })))
    }
}

impl WhirBlockPlan {
    /// Test only (the stage-2 port tests): each admitted K / C group of this plan's closed block,
    /// emitted after the front as the walk emits it: its class, its instructions and its scope
    /// marks.
    #[cfg(test)]
    #[allow(clippy::type_complexity)]
    pub(crate) fn kc_bodies(
        &self,
    ) -> Result<
        Vec<(
            char,
            u32,
            Vec<super::super::instr::Instr>,
            Vec<(usize, &'static str, bool)>,
        )>,
        String,
    > {
        use super::super::builder::census_hook;
        let classes = crate::block_whir::slot_plan::frame_classes(&self.frame);
        let mut b = self.closed_block_builder();
        let mut at = 0u32;
        let front = self.s2_emit_front_of(PartsOf::Closed, &mut b, &mut at)?;
        let _ = b.seal();
        let mut out = Vec::new();
        for g in 0..self.groups.len() {
            let facts = self.kc_facts(&front, g, &b, classes.get(g).copied().flatten())?;
            let Ok(class) = kc_shape::kc_admit(&facts) else {
                continue;
            };
            let first = b.next_addr();
            b.resume_at(first, 0, &[])?;
            let before = b.instrs().len();
            census_hook::ON.with(|o| o.set(true));
            census_hook::N.with(|n| n.set(0));
            census_hook::MARKS.with(|m| m.borrow_mut().clear());
            let mut at = 0u32;
            let body = self.s2_emit_group(&mut b, &front, g, &mut at);
            census_hook::ON.with(|o| o.set(false));
            let marks = census_hook::MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
            body?;
            out.push((class, at, b.instrs()[before..].to_vec(), marks));
            let _ = b.seal();
        }
        Ok(out)
    }

    /// Test only (the census tripwire, `lfm::kc_gates_tests`): each admitted K / C group of this
    /// plan's closed block, emitted after the front as the walk emits it, with every literal or
    /// pooled-constant request's call site ([`super::super::builder::census_hook::LIT_SITES`]).
    #[cfg(test)]
    pub(crate) fn kc_literal_sites(
        &self,
    ) -> Result<Vec<(char, super::super::builder::census_hook::LitSites)>, String> {
        use super::super::builder::census_hook::LIT_SITES;
        let classes = crate::block_whir::slot_plan::frame_classes(&self.frame);
        let mut b = self.closed_block_builder();
        let mut at = 0u32;
        let front = self.s2_emit_front_of(PartsOf::Closed, &mut b, &mut at)?;
        let _ = b.seal();
        let mut out = Vec::new();
        for g in 0..self.groups.len() {
            let facts = self.kc_facts(&front, g, &b, classes.get(g).copied().flatten())?;
            let verdict = kc_shape::kc_admit(&facts);
            println!(
                "KC TRIPWIRE group {g}: kinds {:?} class {:?} -> {verdict:?}",
                facts.kinds, facts.class
            );
            let Ok(class) = verdict else {
                continue;
            };
            let first = b.next_addr();
            b.resume_at(first, 0, &[])?;
            LIT_SITES.with(|m| *m.borrow_mut() = Some(Default::default()));
            let mut at = 0u32;
            let body = self.s2_emit_group(&mut b, &front, g, &mut at);
            let sites = LIT_SITES
                .with(|m| m.borrow_mut().take())
                .unwrap_or_default();
            body?;
            let _ = b.seal();
            out.push((class, sites));
        }
        Ok(out)
    }
}
