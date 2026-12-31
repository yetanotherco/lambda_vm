//! Test-only items of the K / C groups.

use super::*;
use crate::lfm::verifier_key::KEY_DIGEST_BYTES;

/// A group's pooled-request rows ([`super::super::KcRows`]) in the key's grammar (tag 13): each table's
/// fixed rows by digest ([`fixed_rows_digest`]), then the bus ids', the chain's and the codes'
/// rows, each list its count, then each row a presence byte and the row.
pub(crate) fn put_rows(w: &mut KeyW, rows: &super::super::KcRows) {
    let fixed: Vec<KeyDigest> = rows.fixed.iter().map(|r| fixed_rows_digest(r)).collect();
    put_rows_keyed(w, &fixed, rows);
}

impl WhirBlockPlan {
    /// Test only (the stage-2 port tests): each admitted K / C group of this plan's closed block,
    /// emitted after the front as the walk emits it: its class, its instructions and its scope
    /// marks.
    #[allow(clippy::type_complexity)]
    pub(crate) fn kc_bodies(
        &self,
    ) -> Result<
        Vec<(
            char,
            u32,
            Vec<super::super::super::instr::Instr>,
            Vec<(usize, &'static str, bool)>,
        )>,
        String,
    > {
        use super::super::super::builder::census_hook;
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

    /// Test only (`lfm::kc_gates_tests`): each admitted K / C group of this plan's closed block,
    /// its index and its key (the classifier on the builder after the front; a zero prologue).
    pub(crate) fn kc_keys(&self) -> Result<Vec<(usize, KcShape)>, String> {
        let mut b = self.closed_block_builder();
        let mut at = 0u32;
        let front = self.s2_emit_front_of(PartsOf::Closed, &mut b, &mut at)?;
        let _ = b.seal();
        let mut out = Vec::new();
        for g in 0..self.groups.len() {
            if let KcVerdict::Eligible(call) = self.kc_classify(&front, g, &b, &[0; KEY_DIGEST_BYTES])? {
                out.push((g, call.shape));
            }
        }
        Ok(out)
    }

    /// Test only (`lfm::kc_gates_tests`): each split's first local group and whether its split
    /// names a source, which must be [`ClassSrc::of`] its tables under the release table on this
    /// thread; and every group holding an instance-kind table whose shape that table holds (so
    /// only the instance rule keeps it out), with [`ClassSrc::of`] of its tables (`None` by the
    /// rule).
    #[allow(clippy::type_complexity)]
    pub(crate) fn kc_class_sources(&self) -> (Vec<(usize, bool)>, Vec<(usize, Option<ClassSrc>)>) {
        let refs = self.frame.airs.air_refs();
        let release = s2::SHAPES.with(|s| s.get());
        let buses = crate::tables::local_bytes::LOCAL_BUSES;
        let src_of =
            |g: usize| ClassSrc::of(release, &refs, &self.frame.shapes, &self.groups[g], &buses);
        let mut seen: Vec<*const GroupClasses> = Vec::new();
        let splits = (0..self.groups.len())
            .filter_map(|g| {
                let c = self.local_classes(g)?;
                if seen.contains(&std::sync::Arc::as_ptr(c)) {
                    return None;
                }
                seen.push(std::sync::Arc::as_ptr(c));
                assert_eq!(c.src, src_of(g), "group {g}: its split's source");
                Some((g, c.src.is_some()))
            })
            .collect();
        let instances = (0..self.groups.len())
            .filter(|&g| {
                self.groups[g].iter().any(|&t| {
                    let name = refs[t].name();
                    let kind = name.split(['[', ':']).next().unwrap_or(name);
                    let (w, h) = self.frame.shapes[t];
                    R2_INSTANCE_KINDS.contains(&kind)
                        && release.is_some_and(|r| r.holds(kind, w, h))
                })
            })
            .map(|g| (g, src_of(g)))
            .collect();
        (splits, instances)
    }

    /// Test only (`lfm::kc_gates_tests`): [`Self::kc_keys`] with each group's literal lanes.
    #[allow(clippy::type_complexity)]
    pub(crate) fn kc_calls(&self) -> Result<Vec<(usize, KcShape, Vec<(AffId, [u64; 4])>)>, String> {
        let mut b = self.closed_block_builder();
        let mut at = 0u32;
        let front = self.s2_emit_front_of(PartsOf::Closed, &mut b, &mut at)?;
        let _ = b.seal();
        let mut out = Vec::new();
        for g in 0..self.groups.len() {
            if let KcVerdict::Eligible(call) = self.kc_classify(&front, g, &b, &[0; KEY_DIGEST_BYTES])? {
                out.push((g, call.shape, call.lanes));
            }
        }
        Ok(out)
    }

    /// Test only (`lfm::kc_gates_tests`): [`Self::kc_keys`] with each table's constraint DAG
    /// digest ([`table_in_digest`]) from the shapes the body takes.
    #[allow(clippy::type_complexity)]
    pub(crate) fn kc_keys_with_irs(&self) -> Result<Vec<(usize, KcShape, Vec<KeyDigest>)>, String> {
        let refs = self.frame.airs.air_refs();
        self.kc_keys()?
            .into_iter()
            .map(|(g, key)| {
                let owned = Shapes::build(&refs, &self.frame.shapes, &self.groups[g])?;
                let digests = owned.table_shapes().iter().map(table_in_digest).collect();
                Ok((g, key, digests))
            })
            .collect()
    }

    /// Test only (`lfm::kc_gates_tests`): each admitted K / C group of this plan's closed block,
    /// emitted after the front as the walk emits it, with its body's pooled requests by form
    /// ([`super::super::super::kc_adapter::CONST_ASKS`]).
    pub(crate) fn kc_body_asks(&self) -> Result<Vec<(usize, char, [u64; 6])>, String> {
        use super::super::super::kc_adapter::CONST_ASKS;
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
            CONST_ASKS.with(|c| c.set([0; 6]));
            let mut at = 0u32;
            let body = self.s2_emit_group(&mut b, &front, g, &mut at);
            let asks = CONST_ASKS.with(std::cell::Cell::get);
            body?;
            let _ = b.seal();
            out.push((g, class, asks));
        }
        Ok(out)
    }

    /// Test only (the census tripwire, `lfm::kc_gates_tests`): each admitted K / C group of this
    /// plan's closed block, emitted after the front as the walk emits it, with every literal or
    /// pooled-constant request's call site ([`super::super::super::builder::census_hook::LIT_SITES`]).
    pub(crate) fn kc_literal_sites(
        &self,
    ) -> Result<Vec<(char, super::super::super::builder::census_hook::LitSites)>, String> {
        use super::super::super::builder::census_hook::LIT_SITES;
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

    /// Test only: group `g`'s stacked layout, digest words, ladder capacity and table count, as the
    /// K / C arm reads them off the plan (what its key's head must decode to).
    pub(crate) fn kc_head_expect(
        &self,
        g: usize,
    ) -> (
        multilinear::stacking::StackedLayout,
        usize,
        Option<usize>,
        usize,
    ) {
        (
            self.frame.stack_layouts[g].clone(),
            self.digest_words(),
            self.ladder_cap(g),
            self.groups[g].len(),
        )
    }
}
