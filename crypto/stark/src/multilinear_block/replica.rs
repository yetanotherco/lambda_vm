//! The commit and opening boundary of a group committed and opened by its
//! owner: the in-process transport's, and the range levels' over TCP.

pub use super::inproc::{Challenges, Committed, GroupParts, GroupShape, SealedPlan};
use super::*;
use crypto::fiat_shamir::is_transcript::IsTranscript;

pub type ReplicaOpening<F, E> = (usize, GroupParts<F, E>, GroupStamps);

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

    /// Commit an owner's groups in the order fed, sharing phase A. Each is
    /// fed with its label (`group_label`), which its commit-time transcript
    /// is drawn for and which comes back beside it; the transport still sends
    /// one receipt per group.
    pub fn commit_replica_groups<H, T>(
        groups: impl Iterator<Item = (usize, Vec<CommittedTable<'a, F, E>>)>,
        config: &ChainConfig,
        drop_levels: multilinear::whir_commit::TreeDrop,
        narrow: Narrowing,
        local: Option<LocalPhaseA>,
    ) -> Result<Vec<(usize, Self)>, MlError>
    where
        H: WhirHash,
        T: IsTranscript<E> + Default + Send + 'static,
    {
        let mut indices = Vec::new();
        let block = Self::commit_indexed_probed::<H, T>(
            groups.inspect(|(index, _)| indices.push(*index)),
            config,
            drop_levels,
            narrow,
            true,
            None,
            None,
            CsProbe::default(),
            local,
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
                },
            ));
        }
        Ok(result)
    }

    /// Open one owner's groups using the common pipeline after Bind. Local
    /// slots index the tables and prepared stacks and the canonical indices
    /// select the transcript forks; each group's local transcript is
    /// rebuilt under the label it was committed with.
    #[allow(clippy::too_many_arguments)]
    pub fn open_replica_groups<H, T>(
        groups: Vec<(usize, Self)>,
        config: &ChainConfig,
        post: &T,
        challenges: Challenges<E>,
        prepared: &[BlockPrepared<'_, F, H>],
        card: Option<usize>,
        on_opened: &(dyn Fn(GroupOpened<'_, F, E>) + Sync),
        tail: Option<&mut OpeningTail>,
    ) -> Result<Vec<ReplicaOpening<F, E>>, MlError>
    where
        H: WhirHash,
        T: IsTranscript<E>
            + crypto::fiat_shamir::transcript_hash::HasTranscriptHash<Hash = H::Transcript>
            + Clone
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
        let block = Self::assemble_replica_groups(groups)?
            .with_phase_b_overlap_planned(true)
            .with_overlap_next_columns_priced(true);
        let sizes = block.sizes.clone();
        let order: Vec<_> = (0..indices.len()).collect();
        let (proof, argues, prepared_proofs, stamps, _, locals) =
            block_prove_with_front::<F, E, T, H>(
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
    pub fn open_replica_group<H, T>(
        self,
        index: usize,
        config: &ChainConfig,
        post: &T,
        challenges: Challenges<E>,
        prepared: &[BlockPrepared<'_, F, H>],
    ) -> Result<(GroupParts<F, E>, GroupStamps), MlError>
    where
        H: WhirHash,
        T: IsTranscript<E>
            + crypto::fiat_shamir::transcript_hash::HasTranscriptHash<Hash = H::Transcript>
            + Clone
            + Send
            + Default
            + 'static,
    {
        let (mut proof, argues, prepared, mut stamps, _, locals) =
            block_prove_with_front::<F, E, T, H>(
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
