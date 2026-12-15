//! The commit and opening boundary of a group committed and opened by its
//! owner: the in-process transport's, and the range levels' over TCP.

pub use super::inproc::{Challenges, Committed, GroupParts, GroupShape, SealedPlan};
use super::*;
use crypto::fiat_shamir::is_transcript::IsTranscript;

pub type ReplicaOpening<F, E> = (usize, GroupParts<F, E>, GroupStamps);

#[cfg(test)]
thread_local! {
    /// ⛔ A test's fault: the early local bin at this index fails after it
    /// ran ([`BlockCommitted::advance_group_local`]).
    pub(crate) static EARLY_FAIL_BIN: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

impl<'a, F, E> BlockCommitted<'a, F, E>
where
    F: IsFFTField + IsPrimeField + IsSubFieldOf<E> + Send + Sync + 'static,
    E: IsField + Send + Sync + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
    FieldElement<E>: AsBytes + Sync + Send,
{
    pub fn is_replica_group(&self, shapes: &[(usize, usize)], config: &ChainConfig) -> bool {
        let [stack] = self.groups.as_slice() else {
            return false;
        };
        let Ok(expected) = global_layout(shapes, config.format.stack) else {
            return false;
        };
        self.sizes == [shapes.len()]
            && self.tables.len() == shapes.len()
            && self
                .tables
                .iter()
                .zip(shapes)
                .all(|(table, &(width, vars))| {
                    table.num_committed_columns() == width && table.num_vars() == vars
                })
            && stack.layout().placements() == expected.placements()
    }

    pub fn replica_receipt(&self, prepared_roots: Vec<Commitment>) -> Committed<E> {
        debug_assert_eq!(self.sizes.len(), 1);
        Committed {
            roots: self.roots.clone(),
            answers: self.ood[0].answers.clone(),
            prepared_roots,
            local_digests: self.local_digests().unwrap_or_default().to_vec(),
        }
    }

    /// Runs this owner group's local bins left by phase A, one bin at a time,
    /// until `stop` says so (asked before every bin): its local argue begun
    /// at commit time ([`LocalStarted`]), on the group's own local transcript,
    /// which nothing after the commit feeds. Phase B runs the bins left at the
    /// group's turn, so the bytes are the ones phase B alone would send.
    ///
    /// For a worker waiting for Bind, when its card is idle until the seal.
    /// The group's columns go up for the bins and come down after; a store the
    /// card declines leaves every bin to phase B. A failed bin drops the argue
    /// begun whole, and phase B argues the group from its challenges again, as
    /// after a lane job that failed. Returns the bins run and their seconds.
    pub fn advance_local<T>(
        &mut self,
        config: &ChainConfig,
        stop: &(dyn Fn() -> bool + Sync),
    ) -> (usize, f64)
    where
        T: IsTranscript<E> + Default + Send + 'static,
    {
        self.advance_group_local::<T>(0, config, stop, false)
    }

    /// [`Self::advance_local`] for the group at `slot` of a block of one or
    /// more groups. `host`: a test without a card runs the bins on the host
    /// when the card declines the store (else they stay phase B's).
    pub(crate) fn advance_group_local<T>(
        &mut self,
        slot: usize,
        config: &ChainConfig,
        stop: &(dyn Fn() -> bool + Sync),
        host: bool,
    ) -> (usize, f64)
    where
        T: IsTranscript<E> + Default + Send + 'static,
    {
        let ArgueFormat::Batched {
            bin_log_cells,
            pack,
            ladder,
        } = config.format.argue
        else {
            return (0, 0.0);
        };
        let Some(&size) = self.sizes.get(slot) else {
            return (0, 0.0);
        };
        let first_table: usize = self.sizes[..slot].iter().sum();
        let Self {
            tables,
            local,
            local_started,
            ..
        } = self;
        let Some(local) = local.as_ref() else {
            return (0, 0.0);
        };
        let Some(Some(started)) = local_started.get_mut(slot) else {
            return (0, 0.0);
        };
        let Some(started) = started.downcast_mut::<LocalStarted<E, T>>() else {
            return (0, 0.0);
        };
        if started.prover.as_ref().is_some_and(|p| p.done()) || stop() {
            return (0, 0.0);
        }
        let tables = &mut tables[first_table..first_table + size];
        if tables.iter().any(CommittedTable::is_spilled) {
            return (0, 0.0);
        }
        let statements: Vec<TableStatement<'_, F, E>> =
            tables.iter().map(CommittedTable::statement).collect();
        let is_local = group_is_local(&statements, &local.buses);
        drop(statements);
        if !is_local {
            return (0, 0.0);
        }
        let store = upload_group(tables);
        let at = match &store {
            Some(store) => {
                let mut first = 0usize;
                for table in tables.iter_mut() {
                    table.set_resident(store.clone(), first);
                    first += table.num_committed_columns();
                }
                Where::Device
            }
            None if host => Where::Host,
            None => return (0, 0.0),
        };
        let tick = Instant::now();
        let mut ran = 0usize;
        let outcome = (|| {
            if started.prover.is_none() {
                // Bind may have come during the upload: ask before the plan
                // is built and the interactions lowered.
                if stop() {
                    return Ok(());
                }
                started.prover = Some(batched::LocalProver::new(
                    tables,
                    &local.buses,
                    &started.z,
                    &started.alpha,
                    bin_log_cells,
                    pack,
                    ladder,
                    ProverFaults::default(),
                )?);
            }
            let prover = started.prover.as_mut().expect("made above");
            while !prover.done() && !stop() {
                #[cfg(test)]
                let bin = prover.bins_run();
                prover.step(tables, &mut started.transcript, at)?;
                #[cfg(test)]
                if EARLY_FAIL_BIN.with(std::cell::Cell::get) == Some(bin) {
                    // A unit that fails after it ran: the transcript moved
                    // past what the bin sent, the argue partway.
                    started.transcript.append_bytes(b"a test's failed unit");
                    return Err(MlError::DeviceFailed {
                        stage: "a test's failed early local unit",
                    });
                }
                ran += 1;
            }
            Ok::<_, MlError>(())
        })();
        // Whatever ended the bins (all run, a stop, a failed bin): the device
        // factors, the store and any host widening of narrow or record
        // columns (a tree the card declined reads them on the host) go, so
        // nothing the bins made outlives them until the group's turn.
        for table in tables.iter_mut() {
            table.trace().release_device();
            if store.is_some() {
                table.clear_resident();
            }
            table.drop_widened();
        }
        drop(store);
        let secs = tick.elapsed().as_secs_f64();
        if let Err(error) = outcome {
            eprintln!(
                "BLOCK EARLY LOCAL: a bin failed ({error:?}); phase B argues the group whole"
            );
            local_started[slot] = None;
            return (0, secs);
        }
        (ran, secs)
    }

    /// Commit an owner's groups in the order fed, sharing phase A. Each is
    /// fed with its label (`group_label`), which its commit-time transcript
    /// is drawn for and which comes back beside it; the transport still sends
    /// one receipt per group.
    pub fn commit_replica_groups<T>(
        groups: impl Iterator<Item = (usize, Vec<CommittedTable<'a, F, E>>)>,
        config: &ChainConfig,
        drop_levels: multilinear::whir_commit::TreeDrop,
        narrow: Narrowing,
        local: Option<LocalPhaseA>,
    ) -> Result<Vec<(usize, Self)>, MlError>
    where
        T: IsTranscript<E> + Default + Send + 'static,
    {
        let mut indices = Vec::new();
        let block = Self::commit_indexed_probed::<T>(
            groups.inspect(|(index, _)| indices.push(*index)),
            config,
            drop_levels,
            narrow,
            true,
            None,
            None,
            CsProbe::default(),
            local,
            None,
        )?;
        let mut tables = block.tables.into_iter();
        let mut digests = block.local.as_ref().map(|local| local.digests.iter());
        let mut result = Vec::with_capacity(indices.len());
        for (((((index, size), stack), stamp), ood), started) in indices
            .into_iter()
            .zip(block.sizes)
            .zip(block.groups)
            .zip(block.stamps)
            .zip(block.ood)
            .zip(block.local_started)
        {
            result.push((
                index,
                Self {
                    tables: tables.by_ref().take(size).collect(),
                    sizes: vec![size],
                    roots: stack.roots(),
                    groups: vec![stack],
                    stamps: vec![stamp],
                    mem: None,
                    spill: None,
                    spilled: vec![None; size],
                    overlap: PhaseBOverlap::Off,
                    overlap_faults: OverlapFaults::default(),
                    upload_beside: true,
                    overlap_planned: false,
                    upload_once: false,
                    overlap_resident: false,
                    store_narrow: false,
                    overlap_next_columns: false,
                    sched: false,
                    ood: vec![ood],
                    labels: vec![index],
                    ood_unbound: false,
                    merge_probe: None,
                    local: block.local.as_ref().map(|local| BlockLocal {
                        buses: local.buses.clone(),
                        digests: digests.as_mut().unwrap().take(size).copied().collect(),
                    }),
                    local_started: vec![started],
                    two_card_split: None,
                    phase_b_commit_cards: false,
                    two_card_knob: TwoCardKnob::Split,
                    split_on_host: false,
                    indexed_level: false,
                    inproc: None,
                    owner_admission: false,
                    canon: None,
                    argued_hook: None,
                },
            ));
        }
        Ok(result)
    }

    /// Phase B of one owner's groups under `overlap`, the one-card base's
    /// policy plus an admission test. On (pinned or on), a transition opens a
    /// group beside the next group's argue when the ledger has room for it
    /// ([`super::OWNER_OVERLAP_ARGUE_BYTES`]; short, the group opens alone and
    /// the next transition is tested again), and a transition in which a
    /// counted refusal, device fallback or drain-and-trim rose turns the later
    /// openings serial. The
    /// count is compared after an overlapped turn that succeeded: it does not
    /// replay that turn, and an error in the opening or the argue returns
    /// before it (the owner's error). Off, every group opens alone. Either way
    /// the planned overlap ([`Self::with_phase_b_overlap_planned`]) is
    /// cleared: it is for retired prepared stacks, an owner retires none (its
    /// prepared stacks are held), and the plan's price of the next argue (its
    /// phase-A commit growth) refused about a third of the transitions the
    /// ledger admits. The proof is the same either way.
    pub(crate) fn set_owner_phase_b(&mut self, overlap: PhaseBOverlap) {
        self.overlap = overlap;
        self.overlap_planned = false;
        self.owner_admission = true;
    }

    /// Open one owner's groups using the common pipeline after Bind. Local
    /// slots index the tables and prepared stacks and the canonical indices
    /// select the transcript forks; each group's local transcript is
    /// rebuilt under the label it was committed with. Phase B runs under
    /// `overlap` ([`Self::set_owner_phase_b`]).
    #[allow(clippy::too_many_arguments)]
    pub fn open_replica_groups<T>(
        groups: Vec<(usize, Self)>,
        config: &ChainConfig,
        post: &T,
        challenges: Challenges<E>,
        prepared: &[BlockPrepared<'_, F>],
        card: Option<usize>,
        on_opened: &(dyn Fn(GroupOpened<'_, F, E>) + Sync),
        tail: Option<&mut OpeningTail>,
        overlap: PhaseBOverlap,
    ) -> Result<Vec<ReplicaOpening<F, E>>, MlError>
    where
        T: IsTranscript<E>
            + crypto::fiat_shamir::transcript_hash::HasTranscriptHash<
                Hash = multilinear::whir_hash::WhirTranscriptHash,
            > + Clone
            + Send
            + Default
            + 'static,
    {
        if groups.is_empty() {
            return Ok(Vec::new());
        }
        let (indices, groups): (Vec<_>, Vec<_>) = groups
            .into_iter()
            .map(|(g, block)| (g, Some(block)))
            .unzip();
        let mut block = Self::assemble_replica_groups(groups)?;
        block.set_owner_phase_b(overlap);
        let sizes = block.sizes.clone();
        let order: Vec<_> = (0..indices.len()).collect();
        let (proof, argues, prepared_proofs, stamps, _, locals) = block_prove_with_front::<F, E, T>(
            block,
            config,
            &mut post.clone(),
            prepared,
            &[],
            &|g| indices[g],
            &ArgueDeviation::default(),
            &|mut opened| {
                opened.group = indices[opened.group];
                on_opened(opened);
            },
            &order,
            None,
            Some(challenges),
            card,
            tail,
        )?;
        let mut tables = proof.tables.into_iter();
        let mut argues = argues.into_iter();
        let mut prepared_proofs = prepared_proofs.into_iter();
        let mut locals = locals.into_iter();
        Ok(indices
            .into_iter()
            .zip(proof.columns)
            .zip(sizes)
            .zip(stamps)
            .enumerate()
            .map(|(slot, (((index, opening), size), stamp))| {
                let parts = GroupParts {
                    tables: tables.by_ref().take(size).collect(),
                    argue: (config.format.argue != ArgueFormat::PerTable)
                        .then(|| argues.next().expect("one batched argue per group")),
                    local: locals.next().filter(|argue| !argue.is_empty()),
                    opening,
                    prepared: prepared.iter().any(|p| p.group == slot).then(|| {
                        prepared_proofs
                            .next()
                            .expect("one opening per prepared stack")
                    }),
                };
                (index, parts, stamp)
            })
            .collect())
    }

    /// Returns owned proof parts once the single-group lane, its stores and
    /// its prepared-opening scratch have all been released.
    pub fn open_replica_group<T>(
        self,
        index: usize,
        config: &ChainConfig,
        post: &T,
        challenges: Challenges<E>,
        prepared: &[BlockPrepared<'_, F>],
    ) -> Result<(GroupParts<F, E>, GroupStamps), MlError>
    where
        T: IsTranscript<E>
            + crypto::fiat_shamir::transcript_hash::HasTranscriptHash<
                Hash = multilinear::whir_hash::WhirTranscriptHash,
            > + Clone
            + Send
            + Default
            + 'static,
    {
        let (mut proof, argues, prepared, mut stamps, _, locals) = block_prove_with_front::<F, E, T>(
            self,
            config,
            &mut post.clone(),
            prepared,
            &[],
            &|_| index,
            &ArgueDeviation::default(),
            &|_| {},
            &[0],
            None,
            Some(challenges),
            None,
            None,
        )?;
        Ok((
            GroupParts {
                tables: proof.tables,
                argue: argues.into_iter().next(),
                local: locals.into_iter().find(|argue| !argue.is_empty()),
                opening: proof.columns.remove(0),
                prepared: prepared.into_iter().next(),
            },
            stamps.remove(0),
        ))
    }
}
